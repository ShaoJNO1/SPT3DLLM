"""Training-free diagnostics for the current ScanRefer cap-only checkpoint.

Run from the SPT3DLLM root. To select a GPU, set CUDA_VISIBLE_DEVICES first.
"""

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from datasets.data_config import DatasetConfig
from datasets.dloader import collate_fn
from datasets.unified_densecap_scanrefer import Dataset
from main import build_args_parser
from models.p2sp.model_general import CaptionNet


DEFAULT_CHECKPOINT = Path(
    "ckpts/new_experiments/gaijin18/"
    "full2cm_l3_weighted_vp_separate_nogate_cap_only_restore/"
    "checkpoint_best.pth"
)
DEFAULT_ROOT_DIR = Path("/home/shaojie/data/scannet/preprocessing_data_full2cm")
MAX_LLM_OBJECTS = 256
KNN_K = 5

COLOR_WORDS = {
    "black": "black", "white": "white", "gray": "gray", "grey": "gray",
    "red": "red", "brown": "brown", "blue": "blue", "green": "green",
    "yellow": "yellow", "orange": "orange", "pink": "pink",
    "purple": "purple", "beige": "beige",
}
CATEGORY_WORDS = {
    "cabinet": ("cabinet", "wardrobe", "dresser"),
    "bed": ("bed",),
    "chair": ("chair", "stool"),
    "sofa": ("sofa", "couch"),
    "table": ("table",),
    "door": ("door",),
    "window": ("window",),
    "bookshelf": ("bookshelf", "bookcase", "shelf"),
    "picture": ("picture", "painting", "photo", "poster"),
    "counter": ("counter",),
    "desk": ("desk",),
    "curtain": ("curtain",),
    "refrigerator": ("refrigerator", "fridge"),
    "shower curtain": ("shower curtain",),
    "toilet": ("toilet",),
    "sink": ("sink",),
    "bathtub": ("bathtub", "tub"),
}


def rgb_to_lab(rgb):
    rgb = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = rgb @ np.array([
        [0.4124564, 0.2126729, 0.0193339],
        [0.3575761, 0.7151522, 0.1191920],
        [0.1804375, 0.0721750, 0.9503041],
    ])
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    delta = 6.0 / 29.0
    f = np.where(xyz > delta ** 3, np.cbrt(xyz), xyz / (3 * delta ** 2) + 4.0 / 29.0)
    return np.stack((116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]),
                     200 * (f[..., 1] - f[..., 2])), axis=-1)


def macro_f1(labels, predictions):
    scores = []
    for cls in np.unique(labels):
        tp = np.sum((labels == cls) & (predictions == cls))
        fp = np.sum((labels != cls) & (predictions == cls))
        fn = np.sum((labels == cls) & (predictions != cls))
        scores.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(scores))


def knn_diagnostics(features, labels, colors, k):
    features = np.asarray(features, dtype=np.float32)
    features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
    similarity = features @ features.T
    np.fill_diagonal(similarity, -np.inf)
    k = min(k, max(len(features) - 1, 1))
    neighbors = np.argpartition(-similarity, k - 1, axis=1)[:, :k]
    neighbors = np.take_along_axis(
        neighbors,
        np.argsort(-np.take_along_axis(similarity, neighbors, axis=1), axis=1),
        axis=1,
    )
    predictions = np.asarray([
        Counter(labels[row].tolist()).most_common(1)[0][0] for row in neighbors
    ])
    color_prediction = colors[neighbors].mean(axis=1)
    lab_error = np.linalg.norm(
        rgb_to_lab(color_prediction) - rgb_to_lab(colors), axis=1,
    )
    global_color = np.broadcast_to(colors.mean(axis=0), colors.shape)
    global_lab_error = np.linalg.norm(
        rgb_to_lab(global_color) - rgb_to_lab(colors), axis=1,
    )
    majority_count = Counter(labels.tolist()).most_common(1)[0][1]
    eye = np.eye(len(labels), dtype=bool)
    same = (labels[:, None] == labels[None, :]) & ~eye
    different = (labels[:, None] != labels[None, :])
    return {
        "majority_class_accuracy": float(majority_count / len(labels)),
        "knn_top1_accuracy": float(np.mean(labels[neighbors[:, 0]] == labels)),
        "knn_majority_accuracy": float(np.mean(predictions == labels)),
        "knn_macro_f1": macro_f1(labels, predictions),
        "same_class_cosine": float(similarity[same].mean()),
        "different_class_cosine": float(similarity[different].mean()),
        "cosine_gap": float(similarity[same].mean() - similarity[different].mean()),
        "color_rgb_mae": float(np.abs(color_prediction - colors).mean()),
        "color_delta_e76": float(lab_error.mean()),
        "global_mean_color_rgb_mae": float(np.abs(global_color - colors).mean()),
        "global_mean_color_delta_e76": float(global_lab_error.mean()),
    }


def color_set(text):
    words = re.findall(r"[a-z]+", text.lower())
    return {COLOR_WORDS[word] for word in words if word in COLOR_WORDS}


def has_category(text, category):
    text = " " + re.sub(r"[^a-z]+", " ", text.lower()).strip() + " "
    return any(" " + word + " " in text for word in CATEGORY_WORDS.get(category, (category,)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--root_dir", type=Path, default=DEFAULT_ROOT_DIR)
    parser.add_argument("--max_llm_objects", type=int, default=MAX_LLM_OBJECTS)
    cli = parser.parse_args()
    checkpoint_path = cli.checkpoint.resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not torch.cuda.is_available():
        raise RuntimeError("This diagnostic requires CUDA for the detector and Qwen2.5-3B.")

    print("[1/5] Loading checkpoint metadata...", flush=True)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    args = checkpoint.get("args")
    state_dict = checkpoint.get("model", checkpoint)
    if args is None:
        args = build_args_parser().parse_args([])
        args.use_color = True
        args.use_normal = False
        args.no_height = True
        args.use_height = False
        args.detector = "p2sp"
        args.captioner = "p2sp"
        args.freeze_detector = True
        args.freeze_llm = False
        args.lora_enable = True
        args.max_des_len = 128
        args.max_prompts = 1
        args.use_beam_search = True
        args.dataset = "unified_densecap_scanrefer"
        args.vocab = "Qwen/Qwen2.5-3B-Instruct"
    lora_layers = {
        int(name.split(".layers.", 1)[1].split(".", 1)[0])
        for name in state_dict
        if "lora_" in name and ".layers." in name
    }
    if lora_layers:
        args.lora_start_layer = min(lora_layers)
        args.lora_num_layers = len(lora_layers)
    args.root_dir = str(cli.root_dir.resolve())
    args.checkpoint_dir = str(checkpoint_path.parent)

    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")

    print("[2/5] Building ScanRefer validation dataset...", flush=True)
    dataset_config = DatasetConfig(args)
    dataset = Dataset(
        args, dataset_config, split_set="val",
        use_color=bool(getattr(args, "use_color", True)),
        use_normal=bool(getattr(args, "use_normal", False)),
        use_multiview=bool(getattr(args, "use_multiview", False)),
        use_height=bool(getattr(args, "use_height", not getattr(args, "no_height", False))),
        augment=False,
    )
    print("[3/5] Loading detector and Qwen2.5-3B on CPU...", flush=True)
    model = CaptionNet(args, dataset_config)
    print("[4/5] Loading cap-only checkpoint on CPU...", flush=True)
    load_result = model.load_state_dict(state_dict, strict=False)
    model_lora = {name for name, _ in model.named_parameters() if "lora_" in name}
    missing_lora = sorted(model_lora.intersection(load_result.missing_keys))
    if missing_lora:
        raise RuntimeError("Missing checkpoint LoRA tensors:\n" + "\n".join(missing_lora))
    print("[5/5] Moving the complete model to GPU...", flush=True)
    model = model.to(device).eval()
    print("Model ready; starting scene diagnostics.", flush=True)

    references = defaultdict(list)
    object_names = {}
    targets_by_scene = defaultdict(list)
    for item in dataset.scanrefer:
        key = (item["scene_id"], int(item["object_id"]))
        references[key].append(" ".join(item["token"]).lower())
        object_names[key] = item["object_name"].replace("_", " ")
    for key in sorted(references):
        targets_by_scene[key[0]].append(key)

    all_keys = sorted(references)
    if len(all_keys) <= cli.max_llm_objects:
        llm_keys = set(all_keys)
    else:
        llm_keys = {
            all_keys[i] for i in np.linspace(
                0, len(all_keys) - 1, cli.max_llm_objects, dtype=np.int64,
            )
        }

    keys = []
    raw_features = []
    llm_features = []
    raw_features_purity = []
    llm_features_purity = []
    category_labels = []
    target_colors = []
    binding_ap = []
    binding_recall8 = []
    binding_coverage8 = []
    top8_count_coverage = []
    top8_purity_coverage = []
    top8_count_precision = []
    top8_purity_precision = []
    target_weighted_sp_purity = []
    target_low_purity_fraction = []
    generation_records = []

    with torch.inference_mode():
        for scene_idx, scene_name in enumerate(dataset.scan_names):
            scene_targets = targets_by_scene.get(scene_name, [])
            if not scene_targets:
                continue
            batch = collate_fn([dataset[scene_idx]])
            batch = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in batch.items()
            }
            detector_output = model.detector(batch, is_eval=True)
            raw_enc = detector_output["enc_features"].permute(0, 2, 1)
            enc_tokens = model.captioner._project_enc_tokens(raw_enc)
            n = int(detector_output["enc_mask"][0].sum().item())
            if n <= 0:
                continue
            point_to_sp = detector_output["point_to_sp"][0]
            n_pts = min(point_to_sp.shape[0], batch["instance_labels"].shape[1])
            p2sp = point_to_sp[:n_pts]
            valid_sp = (p2sp >= 0) & (p2sp < n)
            instance_labels = batch["instance_labels"][0, :n_pts]
            sp_size = torch.zeros(
                n, device=device, dtype=batch["point_clouds"].dtype,
            )
            sp_size.scatter_add_(
                0,
                p2sp.clamp(min=0, max=max(n - 1, 0)),
                valid_sp.to(sp_size.dtype),
            )
            gt_ids = batch["gt_object_ids"][0]
            gt_present = batch["gt_box_present"][0] > 0
            gt_classes = batch["gt_box_sem_cls_label"][0]
            valid_slots = torch.nonzero(gt_present, as_tuple=True)[0]

            def make_vp(object_id):
                point_mask = instance_labels.eq(object_id + 1) & valid_sp
                hit_sp = torch.zeros(n, device=device, dtype=batch["point_clouds"].dtype)
                hit_sp.scatter_add_(
                    0, p2sp.clamp(min=0, max=max(n - 1, 0)), point_mask.to(hit_sp.dtype),
                )
                if float(hit_sp.sum()) == 0:
                    return None
                purity = hit_sp / sp_size.clamp_min(1)
                score = hit_sp * purity
                count_weight = hit_sp / hit_sp.sum()
                purity_weight = score / score.sum().clamp_min(1e-12)
                raw_vp = (
                    raw_enc[0, :n]
                    * count_weight.to(raw_enc.dtype).unsqueeze(-1)
                ).sum(0)
                llm_vp = model.captioner._project_vp_tokens(raw_vp)
                raw_vp_purity = (
                    raw_enc[0, :n]
                    * purity_weight.to(raw_enc.dtype).unsqueeze(-1)
                ).sum(0)
                llm_vp_purity = model.captioner._project_vp_tokens(raw_vp_purity)
                return (
                    raw_vp, llm_vp, raw_vp_purity, llm_vp_purity,
                    hit_sp, purity, score, point_mask,
                )

            for key in scene_targets:
                object_id = key[1]
                slot = valid_slots[gt_ids[valid_slots].eq(object_id)]
                if slot.numel() == 0:
                    continue
                category = int(gt_classes[int(slot[0])].item())
                result = make_vp(object_id)
                if result is None:
                    continue
                (
                    raw_vp, llm_vp, raw_vp_purity, llm_vp_purity,
                    hit_sp, purity, score, point_mask,
                ) = result
                rgb = batch["pcl_color"][0, :n_pts][point_mask].float()
                if rgb.numel() == 0:
                    continue
                if float(rgb.max()) > 1.5:
                    rgb = rgb / 255.0
                rgb = rgb.median(dim=0).values.clamp(0, 1)

                # Binding must be measured in one shared feature space.  The
                # scene and VP use different learned projectors, so comparing
                # their projected vectors directly is not a valid cosine test.
                similarity = F.cosine_similarity(
                    raw_enc[0, :n].float(), raw_vp.float().unsqueeze(0), dim=-1,
                )
                order = similarity.argsort(descending=True)
                positive = hit_sp > 0
                ranked_positive = positive[order].float()
                precision = ranked_positive.cumsum(0) / torch.arange(
                    1, n + 1, device=device, dtype=torch.float32,
                )
                top8 = order[:min(8, n)]

                keys.append(f"{scene_name}|{object_id}|{object_names[key]}")
                raw_features.append(raw_vp.float().cpu().numpy())
                llm_features.append(llm_vp.float().cpu().numpy())
                raw_features_purity.append(raw_vp_purity.float().cpu().numpy())
                llm_features_purity.append(llm_vp_purity.float().cpu().numpy())
                category_labels.append(category)
                target_colors.append(rgb.cpu().numpy())
                binding_ap.append(float(
                    (precision * ranked_positive).sum() / positive.sum().clamp_min(1)
                ))
                binding_recall8.append(float(
                    positive[top8].sum() / positive.sum().clamp_min(1)
                ))
                binding_coverage8.append(float(
                    hit_sp[top8].sum() / hit_sp.sum().clamp_min(1)
                ))
                target_sp = torch.nonzero(hit_sp > 0, as_tuple=True)[0]
                k = min(8, int(target_sp.numel()))
                count_top8 = target_sp[
                    torch.argsort(hit_sp[target_sp], descending=True)[:k]
                ]
                purity_top8 = target_sp[
                    torch.argsort(score[target_sp], descending=True)[:k]
                ]
                top8_count_coverage.append(float(
                    hit_sp[count_top8].sum() / hit_sp.sum().clamp_min(1)
                ))
                top8_purity_coverage.append(float(
                    hit_sp[purity_top8].sum() / hit_sp.sum().clamp_min(1)
                ))
                top8_count_precision.append(float(
                    hit_sp[count_top8].sum() / sp_size[count_top8].sum().clamp_min(1)
                ))
                top8_purity_precision.append(float(
                    hit_sp[purity_top8].sum() / sp_size[purity_top8].sum().clamp_min(1)
                ))
                target_weighted_sp_purity.append(float(
                    (hit_sp * purity).sum() / hit_sp.sum().clamp_min(1)
                ))
                target_low_purity_fraction.append(float(
                    hit_sp[purity < 0.5].sum() / hit_sp.sum().clamp_min(1)
                ))

                if key not in llm_keys:
                    continue
                text_tokens = model.captioner.transformer.get_input_embeddings()(
                    batch["instruction"]
                )
                scene_tokens = enc_tokens[:, :n]
                wrong_vp = None
                wrong_category = None
                fallback_wrong = None
                for wrong_key in scene_targets:
                    if wrong_key == key:
                        continue
                    wrong_slot = valid_slots[gt_ids[valid_slots].eq(wrong_key[1])]
                    wrong_result = make_vp(wrong_key[1])
                    if wrong_slot.numel() == 0 or wrong_result is None:
                        continue
                    candidate = (
                        wrong_result[1],
                        dataset_config.class2type[int(gt_classes[int(wrong_slot[0])].item())],
                    )
                    if fallback_wrong is None:
                        fallback_wrong = candidate
                    if candidate[1] != dataset_config.class2type[category]:
                        wrong_vp, wrong_category = candidate
                        break
                if wrong_vp is None and fallback_wrong is not None:
                    wrong_vp, wrong_category = fallback_wrong

                correct_prefix = torch.cat(
                    (llm_vp.view(1, 1, -1), scene_tokens, text_tokens), dim=1,
                )
                purity_prefix = torch.cat(
                    (
                        llm_vp_purity.view(1, 1, -1),
                        scene_tokens,
                        text_tokens,
                    ),
                    dim=1,
                )
                variant_names = ["count_vp", "purity_vp"]
                variant_prefixes = [correct_prefix, purity_prefix]
                if wrong_vp is not None:
                    variant_names.append("wrong_vp")
                    variant_prefixes.append(torch.cat(
                        (wrong_vp.view(1, 1, -1), scene_tokens, text_tokens),
                        dim=1,
                    ))
                prefix = torch.cat(variant_prefixes, dim=0)
                prefix_mask = torch.cat((
                    torch.ones(1, n + 1, device=device, dtype=torch.long),
                    batch["instruction_mask"].long(),
                ), dim=1).repeat(len(variant_prefixes), 1)
                valid_len = int(prefix_mask[0].sum().item())
                generated = model.captioner.transformer.generate(
                    inputs_embeds=prefix[:, :valid_len].to(model.captioner.dtype),
                    attention_mask=prefix_mask[:, :valid_len],
                    max_new_tokens=48,
                    do_sample=False,
                    num_beams=4,
                    early_stopping=True,
                    pad_token_id=model.captioner.tokenizer.pad_token_id,
                    eos_token_id=model.captioner.caption_config["eos_token_id"],
                    use_cache=True,
                )
                decoded = model.captioner.tokenizer.batch_decode(
                    generated, skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                scene_prefix = torch.cat((scene_tokens, text_tokens), dim=1)
                scene_mask = torch.cat((
                    torch.ones(1, n, device=device, dtype=torch.long),
                    batch["instruction_mask"].long(),
                ), dim=1)
                scene_valid_len = int(scene_mask.sum().item())
                scene_generated = model.captioner.transformer.generate(
                    inputs_embeds=scene_prefix[:, :scene_valid_len].to(model.captioner.dtype),
                    attention_mask=scene_mask[:, :scene_valid_len],
                    max_new_tokens=48,
                    do_sample=False,
                    num_beams=4,
                    early_stopping=True,
                    pad_token_id=model.captioner.tokenizer.pad_token_id,
                    eos_token_id=model.captioner.caption_config["eos_token_id"],
                    use_cache=True,
                )
                record = {
                    "key": keys[-1],
                    "category": dataset_config.class2type[category],
                    "reference": references[key],
                    "scene_only": model.captioner.tokenizer.decode(
                        scene_generated[0], skip_special_tokens=True,
                        clean_up_tokenization_spaces=False,
                    ).strip(),
                    "wrong_category": wrong_category,
                }
                record.update({
                    name: text.strip() for name, text in zip(variant_names, decoded)
                })
                generation_records.append(record)

            if (scene_idx + 1) % 20 == 0 or scene_idx + 1 == len(dataset.scan_names):
                print(
                    f"[{scene_idx + 1}/{len(dataset.scan_names)}] "
                    f"objects={len(keys)} llm_pairs={len(generation_records)}"
                )

    labels = np.asarray(category_labels, dtype=np.int64)
    colors = np.asarray(target_colors, dtype=np.float32)
    raw_features = np.asarray(raw_features, dtype=np.float32)
    llm_features = np.asarray(llm_features, dtype=np.float32)
    raw_features_purity = np.asarray(raw_features_purity, dtype=np.float32)
    llm_features_purity = np.asarray(llm_features_purity, dtype=np.float32)
    if len(labels) < 2:
        raise RuntimeError("Fewer than two valid target objects were extracted.")

    correct_category = []
    purity_category = []
    wrong_category_accuracy = []
    scene_category_accuracy = []
    wrong_mentions_wrong_category = []
    color_correct_tp = color_correct_fp = color_correct_fn = 0
    color_purity_tp = color_purity_fp = color_purity_fn = 0
    color_wrong_tp = color_wrong_fp = color_wrong_fn = 0
    color_scene_tp = color_scene_fp = color_scene_fn = 0
    color_samples = 0
    changed_count_purity = []
    changed_correct_wrong = []
    changed_correct_scene = []
    for record in generation_records:
        if record["category"] != "others":
            correct_category.append(has_category(record["count_vp"], record["category"]))
            purity_category.append(has_category(record["purity_vp"], record["category"]))
            scene_category_accuracy.append(
                has_category(record["scene_only"], record["category"])
            )
            if "wrong_vp" in record:
                wrong_category_accuracy.append(
                    has_category(record["wrong_vp"], record["category"])
                )
        if "wrong_vp" in record and record["wrong_category"] not in (None, "others"):
            wrong_mentions_wrong_category.append(
                has_category(record["wrong_vp"], record["wrong_category"])
            )
        changed_count_purity.append(
            record["count_vp"].strip() != record["purity_vp"].strip()
        )
        changed_correct_scene.append(
            record["count_vp"].strip() != record["scene_only"].strip()
        )
        if "wrong_vp" in record:
            changed_correct_wrong.append(
                record["count_vp"].strip() != record["wrong_vp"].strip()
            )
        reference_colors = set().union(*(color_set(text) for text in record["reference"]))
        if reference_colors:
            color_samples += 1
            color_variants = [
                (color_set(record["count_vp"]), "correct"),
                (color_set(record["purity_vp"]), "purity"),
                (color_set(record["scene_only"]), "scene"),
            ]
            if "wrong_vp" in record:
                color_variants.append((color_set(record["wrong_vp"]), "wrong"))
            for prediction, prefix in color_variants:
                tp = len(prediction & reference_colors)
                fp = len(prediction - reference_colors)
                fn = len(reference_colors - prediction)
                if prefix == "correct":
                    color_correct_tp += tp
                    color_correct_fp += fp
                    color_correct_fn += fn
                elif prefix == "purity":
                    color_purity_tp += tp
                    color_purity_fp += fp
                    color_purity_fn += fn
                elif prefix == "wrong":
                    color_wrong_tp += tp
                    color_wrong_fp += fp
                    color_wrong_fn += fn
                elif prefix == "scene":
                    color_scene_tp += tp
                    color_scene_fp += fp
                    color_scene_fn += fn

    def f1(tp, fp, fn):
        return 2 * tp / max(2 * tp + fp + fn, 1)

    count_category_array = np.asarray(correct_category, dtype=bool)
    purity_category_array = np.asarray(purity_category, dtype=bool)
    summary = {
        "checkpoint": str(checkpoint_path),
        "root_dir": str(cli.root_dir.resolve()),
        "objects": len(keys),
        "protocol": {
            "count_score": "h_i = target-mask points inside SP_i",
            "purity_aware_score": "h_i * (h_i / all points inside SP_i)",
            "vp": "weighted mean of final SPT tokens using normalized score",
            "top8": "up to 8 mask-hit SPs ranked by the corresponding score",
        },
        "feature_information": {
            "count_weighted": {
                "raw_spt_vp": knn_diagnostics(
                    raw_features, labels, colors, KNN_K,
                ),
                "projected_llm_vp": knn_diagnostics(
                    llm_features, labels, colors, KNN_K,
                ),
            },
            "purity_aware": {
                "raw_spt_vp": knn_diagnostics(
                    raw_features_purity, labels, colors, KNN_K,
                ),
                "projected_llm_vp": knn_diagnostics(
                    llm_features_purity, labels, colors, KNN_K,
                ),
            },
        },
        "target_binding": {
            "space": "raw SPT VP versus raw SPT superpoints",
            "raw_vp_to_sp_mean_ap": float(np.mean(binding_ap)),
            "raw_vp_to_sp_recall_at_8": float(np.mean(binding_recall8)),
            "target_point_coverage_at_8": float(np.mean(binding_coverage8)),
        },
        "superpoint_impurity": {
            "target_point_weighted_sp_purity": float(
                np.mean(target_weighted_sp_purity)
            ),
            "target_points_in_sp_purity_below_05": float(
                np.mean(target_low_purity_fraction)
            ),
        },
        "top8_selection": {
            "count_rank_target_point_coverage": float(
                np.mean(top8_count_coverage)
            ),
            "purity_rank_target_point_coverage": float(
                np.mean(top8_purity_coverage)
            ),
            "count_rank_selected_union_precision": float(
                np.mean(top8_count_precision)
            ),
            "purity_rank_selected_union_precision": float(
                np.mean(top8_purity_precision)
            ),
        },
        "count_vs_purity_generation": {
            "objects": len(generation_records),
            "caption_change_rate": float(
                np.mean(changed_count_purity)
            ) if changed_count_purity else 0.0,
            "category_objects": len(correct_category),
            "category_accuracy_count_vp": float(
                np.mean(correct_category)
            ) if correct_category else 0.0,
            "category_accuracy_purity_vp": float(
                np.mean(purity_category)
            ) if purity_category else 0.0,
            "category_purity_better_fraction": float(np.mean(
                (~count_category_array) & purity_category_array
            )) if len(count_category_array) else 0.0,
            "category_purity_worse_fraction": float(np.mean(
                count_category_array & (~purity_category_array)
            )) if len(count_category_array) else 0.0,
            "color_reference_objects": color_samples,
            "color_f1_count_vp": f1(
                color_correct_tp, color_correct_fp, color_correct_fn,
            ),
            "color_f1_purity_vp": f1(
                color_purity_tp, color_purity_fp, color_purity_fn,
            ),
        },
        "llm_causal_intervention": {
            "objects": len(generation_records),
            "caption_change_correct_vs_wrong_vp": float(
                np.mean(changed_correct_wrong)
            ) if changed_correct_wrong else None,
            "caption_change_correct_vs_scene_only": float(
                np.mean(changed_correct_scene)
            ) if changed_correct_scene else None,
            "category_objects": len(correct_category),
            "target_category_accuracy_correct_vp": float(
                np.mean(correct_category)
            ) if correct_category else None,
            "target_category_accuracy_wrong_vp": float(
                np.mean(wrong_category_accuracy)
            ) if wrong_category_accuracy else None,
            "target_category_accuracy_scene_only": float(
                np.mean(scene_category_accuracy)
            ) if scene_category_accuracy else None,
            "wrong_caption_mentions_wrong_vp_category": float(
                np.mean(wrong_mentions_wrong_category)
            ) if wrong_mentions_wrong_category else None,
            "color_reference_objects": color_samples,
            "color_f1_correct_vp": f1(
                color_correct_tp, color_correct_fp, color_correct_fn,
            ),
            "color_f1_wrong_vp": f1(
                color_wrong_tp, color_wrong_fp, color_wrong_fn,
            ),
            "color_f1_scene_only": f1(
                color_scene_tp, color_scene_fp, color_scene_fn,
            ),
        },
    }

    output_dir = checkpoint_path.parent
    with open(
        output_dir / "diagnostic_c_count_vs_purity_summary.json",
        "w", encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)
    with open(
        output_dir / "diagnostic_c_count_vs_purity_generations.json",
        "w", encoding="utf-8",
    ) as file:
        json.dump(generation_records, file, indent=2, ensure_ascii=False)
    np.savez_compressed(
        output_dir / "diagnostic_c_count_vs_purity_features.npz",
        keys=np.asarray(keys),
        raw_spt_vp_count=raw_features,
        projected_llm_vp_count=llm_features,
        raw_spt_vp_purity=raw_features_purity,
        projected_llm_vp_purity=llm_features_purity,
        category=labels,
        rgb=colors,
        top8_count_coverage=np.asarray(top8_count_coverage),
        top8_purity_coverage=np.asarray(top8_purity_coverage),
        top8_count_precision=np.asarray(top8_count_precision),
        top8_purity_precision=np.asarray(top8_purity_precision),
        target_weighted_sp_purity=np.asarray(target_weighted_sp_purity),
        target_low_purity_fraction=np.asarray(target_low_purity_fraction),
    )

    print("\n=== Cap-only count-vs-purity training-free diagnostic ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nSaved to: {output_dir}")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
