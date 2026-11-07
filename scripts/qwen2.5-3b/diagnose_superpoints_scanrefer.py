"""Training-free category/color diagnostics for every ScanRefer superpoint.

Run from the SPT3DLLM root. Select a GPU with CUDA_VISIBLE_DEVICES if needed.
"""

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge, SGDClassifier
from sklearn.metrics import accuracy_score, f1_score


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
TEST_SCENE_RATIO = 0.2
TOP_K = 8
PURITY_LEVELS = (0.0, 0.5, 0.7, 0.9)


def rgb_to_lab(rgb):
    rgb = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = rgb @ np.array([
        [0.4124564, 0.2126729, 0.0193339],
        [0.3575761, 0.7151522, 0.1191920],
        [0.1804375, 0.0721750, 0.9503041],
    ])
    xyz /= np.array([0.95047, 1.0, 1.08883])
    delta = 6.0 / 29.0
    f = np.where(
        xyz > delta ** 3,
        np.cbrt(xyz),
        xyz / (3 * delta ** 2) + 4.0 / 29.0,
    )
    return np.stack(
        (116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]),
         200 * (f[..., 1] - f[..., 2])),
        axis=-1,
    )


def classification_metrics(labels, predictions, train_labels):
    if len(labels) == 0:
        return {
            "samples": 0, "accuracy": None, "balanced_accuracy": None,
            "macro_f1": None, "train_majority_baseline": None,
        }
    majority = Counter(train_labels.tolist()).most_common(1)[0][0]
    balanced_accuracy = np.mean([
        np.mean(predictions[labels == cls] == cls) for cls in np.unique(labels)
    ])
    return {
        "samples": int(len(labels)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "train_majority_baseline": float(np.mean(labels == majority)),
    }


def color_metrics(colors, predictions, global_prediction, class_prediction):
    if len(colors) == 0:
        return {
            "samples": 0, "rgb_mae": None, "delta_e76": None,
            "global_mean_rgb_mae": None, "global_mean_delta_e76": None,
            "gt_nyu40_class_mean_rgb_mae": None,
            "gt_nyu40_class_mean_delta_e76": None,
        }
    return {
        "samples": int(len(colors)),
        "rgb_mae": float(np.abs(predictions - colors).mean()),
        "delta_e76": float(np.linalg.norm(
            rgb_to_lab(predictions) - rgb_to_lab(colors), axis=1,
        ).mean()),
        "global_mean_rgb_mae": float(np.abs(global_prediction - colors).mean()),
        "global_mean_delta_e76": float(np.linalg.norm(
            rgb_to_lab(global_prediction) - rgb_to_lab(colors), axis=1,
        ).mean()),
        "gt_nyu40_class_mean_rgb_mae": float(
            np.abs(class_prediction - colors).mean()
        ),
        "gt_nyu40_class_mean_delta_e76": float(np.linalg.norm(
            rgb_to_lab(class_prediction) - rgb_to_lab(colors), axis=1,
        ).mean()),
    }


def fit_and_evaluate_space(
    features, nyu40, labels18, colors, purity, is_test, target_records, feature_key,
):
    print(f"  [{feature_key}] standardizing {features.shape} features...", flush=True)
    train = ~is_test
    mean = features[train].mean(0, keepdims=True)
    std = features[train].std(0, keepdims=True)
    std[std < 1e-6] = 1.0
    scaled = (features - mean) / std

    valid40 = (nyu40 >= 1) & (nyu40 <= 40)
    train40 = train & valid40
    test40 = is_test & valid40
    classifier40 = SGDClassifier(
        loss="log_loss", class_weight="balanced", average=True,
        max_iter=100, tol=1e-2, n_jobs=-1, random_state=0,
    ).fit(scaled[train40], nyu40[train40])
    print(f"  [{feature_key}] NYU40 probe fitted.", flush=True)
    pred40 = classifier40.predict(scaled)

    valid18 = labels18 >= 0
    train18 = train & valid18
    test18 = is_test & valid18
    classifier18 = SGDClassifier(
        loss="log_loss", class_weight="balanced", average=True,
        max_iter=100, tol=1e-2, n_jobs=-1, random_state=0,
    ).fit(scaled[train18], labels18[train18])
    print(f"  [{feature_key}] ScanRefer18 probe fitted.", flush=True)
    pred18 = classifier18.predict(scaled)

    color_probe = Ridge(
        alpha=10.0, solver="lsqr", max_iter=100, tol=1e-2,
    ).fit(scaled[train40], colors[train40])
    print(f"  [{feature_key}] RGB probe fitted; evaluating...", flush=True)
    pred_color = np.clip(color_probe.predict(scaled), 0.0, 1.0)
    global_color = colors[train40].mean(0)
    class_colors = {
        int(label): colors[train40 & (nyu40 == label)].mean(0)
        for label in np.unique(nyu40[train40])
    }
    class_baseline = np.asarray([
        class_colors.get(int(label), global_color) for label in nyu40
    ])

    report = {
        "nyu40_all_superpoints": {},
        "scanrefer18_object_superpoints": {},
        "color_all_superpoints": {},
    }
    for threshold in PURITY_LEVELS:
        name = f"purity_ge_{threshold:.1f}"
        mask40 = test40 & (purity >= threshold)
        mask18 = test18 & (purity >= threshold)
        report["nyu40_all_superpoints"][name] = classification_metrics(
            nyu40[mask40], pred40[mask40], nyu40[train40],
        )
        report["scanrefer18_object_superpoints"][name] = classification_metrics(
            labels18[mask18], pred18[mask18], labels18[train18],
        )
        report["color_all_superpoints"][name] = color_metrics(
            colors[mask40], pred_color[mask40],
            np.broadcast_to(global_color, colors[mask40].shape),
            class_baseline[mask40],
        )

    all_logits = classifier18.decision_function(scaled)
    all_logits -= all_logits.max(axis=1, keepdims=True)
    all_probability = np.exp(all_logits)
    all_probability /= all_probability.sum(axis=1, keepdims=True)
    true_category = []
    true_color = []
    summary_category = []
    summary_color = []
    top8_category = []
    top8_color = []
    all_hit_category = []
    all_hit_color = []
    top8_coverage = []
    for record in target_records:
        if not record["is_test"]:
            continue
        true_category.append(record["category18"])
        true_color.append(record["color"])

        summary = (record[feature_key] - mean[0]) / std[0]
        summary_category.append(int(classifier18.predict(summary[None])[0]))
        summary_color.append(np.clip(color_probe.predict(summary[None])[0], 0.0, 1.0))

        indices = record["sp_indices"]
        weights = record["hit_counts"]
        order = np.argsort(-weights, kind="stable")
        top = order[:min(TOP_K, len(order))]
        top_indices = indices[top]
        top_weights = weights[top] / weights[top].sum()
        all_weights = weights / weights.sum()

        top_probability = (all_probability[top_indices] * top_weights[:, None]).sum(0)
        all_hit_probability = (all_probability[indices] * all_weights[:, None]).sum(0)
        top8_category.append(int(classifier18.classes_[top_probability.argmax()]))
        all_hit_category.append(int(classifier18.classes_[all_hit_probability.argmax()]))
        top8_color.append((pred_color[top_indices] * top_weights[:, None]).sum(0))
        all_hit_color.append((pred_color[indices] * all_weights[:, None]).sum(0))
        top8_coverage.append(float(weights[top].sum() / weights.sum()))

    true_category = np.asarray(true_category, dtype=np.int64)
    true_color = np.asarray(true_color, dtype=np.float32)
    aggregation = {
        "test_objects": int(len(true_category)),
        "mean_top8_target_point_coverage": float(np.mean(top8_coverage)),
    }
    for name, cat_pred, color_pred in (
        ("weighted_summary_1_token", summary_category, summary_color),
        ("top8_hit_superpoints", top8_category, top8_color),
        ("all_hit_superpoints", all_hit_category, all_hit_color),
    ):
        cat_pred = np.asarray(cat_pred, dtype=np.int64)
        color_pred = np.asarray(color_pred, dtype=np.float32)
        aggregation[name] = {
            "category_accuracy": float(accuracy_score(true_category, cat_pred)),
            "category_macro_f1": float(f1_score(
                true_category, cat_pred, average="macro", zero_division=0,
            )),
            "color_rgb_mae": float(np.abs(color_pred - true_color).mean()),
            "color_delta_e76": float(np.linalg.norm(
                rgb_to_lab(color_pred) - rgb_to_lab(true_color), axis=1,
            ).mean()),
        }
    report["target_aggregation"] = aggregation
    report["probe_train_classes"] = {
        "nyu40": [int(x) for x in classifier40.classes_],
        "scanrefer18": [int(x) for x in classifier18.classes_],
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--root_dir", type=Path, default=DEFAULT_ROOT_DIR)
    cli = parser.parse_args()
    checkpoint_path = cli.checkpoint.resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not torch.cuda.is_available():
        raise RuntimeError("This diagnostic requires CUDA for SPT and Qwen2.5-3B.")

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

    scenes = np.asarray(sorted(dataset.scan_names))
    shuffled = np.random.RandomState(0).permutation(len(scenes))
    test_count = max(1, int(round(len(scenes) * TEST_SCENE_RATIO)))
    test_scenes = set(scenes[shuffled[:test_count]].tolist())

    targets_by_scene = defaultdict(list)
    seen_targets = set()
    for item in dataset.scanrefer:
        key = (item["scene_id"], int(item["object_id"]))
        if key not in seen_targets:
            targets_by_scene[key[0]].append(key[1])
            seen_targets.add(key)

    print("[3/5] Loading cap-only model/checkpoint on CPU...", flush=True)
    model = CaptionNet(args, dataset_config)
    load_result = model.load_state_dict(state_dict, strict=False)
    model_lora = {name for name, _ in model.named_parameters() if "lora_" in name}
    missing_lora = sorted(model_lora.intersection(load_result.missing_keys))
    if missing_lora:
        raise RuntimeError("Missing checkpoint LoRA tensors:\n" + "\n".join(missing_lora))
    print("[4/5] Moving model to GPU...", flush=True)
    model = model.to(device).eval()

    raw_features = []
    projected_features = []
    nyu40_labels = []
    labels18 = []
    colors = []
    purities = []
    scene_test_flags = []
    target_records = []
    nyu_to_18 = np.full(41, -1, dtype=np.int64)
    for nyu_id, class_id in dataset_config.nyu40id2class.items():
        if 0 <= int(nyu_id) <= 40:
            nyu_to_18[int(nyu_id)] = int(class_id)

    print("[5/5] Extracting every superpoint and target aggregation...", flush=True)
    with torch.inference_mode():
        for scene_idx, scene_name in enumerate(dataset.scan_names):
            batch = collate_fn([dataset[scene_idx]])
            batch = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in batch.items()
            }
            output = model.detector(batch, is_eval=True)
            n = int(output["enc_mask"][0].sum().item())
            if n <= 0:
                continue
            raw = output["enc_features"].permute(0, 2, 1)[0, :n]
            projected = model.captioner._project_enc_tokens(raw[None])[0]
            p2sp = output["point_to_sp"][0]
            n_pts = min(
                p2sp.shape[0], batch["semantic_labels"].shape[1],
                batch["pcl_color"].shape[1], batch["instance_labels"].shape[1],
            )
            p2sp = p2sp[:n_pts]
            valid_sp = (p2sp >= 0) & (p2sp < n)
            local_sp = p2sp[valid_sp].long()
            semantic = batch["semantic_labels"][0, :n_pts][valid_sp].long()
            rgb = batch["pcl_color"][0, :n_pts][valid_sp].float()
            if rgb.numel() and float(rgb.max()) > 1.5:
                rgb = rgb / 255.0
            rgb = rgb.clamp(0, 1)

            point_counts = torch.bincount(local_sp, minlength=n).float()
            color_sum = torch.zeros(n, 3, device=device, dtype=torch.float32)
            color_sum.index_add_(0, local_sp, rgb)
            sp_color = color_sum / point_counts.clamp_min(1).unsqueeze(1)

            valid_sem = (semantic >= 1) & (semantic <= 40)
            flat = local_sp[valid_sem] * 41 + semantic[valid_sem]
            sem_counts = torch.bincount(flat, minlength=n * 41).reshape(n, 41)
            majority_count, majority_label = sem_counts[:, 1:].max(1)
            majority_label = majority_label + 1
            has_semantic = majority_count > 0
            majority_label = torch.where(
                has_semantic, majority_label, torch.full_like(majority_label, -1),
            )
            purity = majority_count.float() / point_counts.clamp_min(1)

            offset = sum(x.shape[0] for x in raw_features)
            raw_features.append(raw.float().cpu().numpy())
            projected_features.append(projected.float().cpu().numpy())
            local_nyu40 = majority_label.cpu().numpy().astype(np.int64)
            nyu40_labels.append(local_nyu40)
            local18 = np.full(n, -1, dtype=np.int64)
            valid_id = (local_nyu40 >= 0) & (local_nyu40 <= 40)
            local18[valid_id] = nyu_to_18[local_nyu40[valid_id]]
            labels18.append(local18)
            colors.append(sp_color.cpu().numpy())
            purities.append(purity.cpu().numpy())
            scene_test_flags.append(np.full(n, scene_name in test_scenes, dtype=bool))

            gt_ids = batch["gt_object_ids"][0]
            gt_present = batch["gt_box_present"][0] > 0
            gt_classes = batch["gt_box_sem_cls_label"][0]
            valid_slots = torch.nonzero(gt_present, as_tuple=True)[0]
            instances = batch["instance_labels"][0, :n_pts]
            for object_id in targets_by_scene.get(scene_name, []):
                slot = valid_slots[gt_ids[valid_slots].eq(object_id)]
                point_mask = instances.eq(object_id + 1) & valid_sp
                if slot.numel() == 0 or not bool(point_mask.any()):
                    continue
                hit = torch.bincount(p2sp[point_mask].long(), minlength=n).float()
                hit_indices = torch.nonzero(hit > 0, as_tuple=True)[0]
                if hit_indices.numel() == 0:
                    continue
                weights = hit[hit_indices]
                weights = weights / weights.sum()
                target_rgb = batch["pcl_color"][0, :n_pts][point_mask].float()
                if float(target_rgb.max()) > 1.5:
                    target_rgb = target_rgb / 255.0
                target_records.append({
                    "is_test": scene_name in test_scenes,
                    "category18": int(gt_classes[int(slot[0])].item()),
                    "color": target_rgb.mean(0).clamp(0, 1).cpu().numpy(),
                    "sp_indices": offset + hit_indices.cpu().numpy(),
                    "hit_counts": hit[hit_indices].cpu().numpy(),
                    "raw_summary": (
                        raw[hit_indices] * weights.to(raw.dtype).unsqueeze(1)
                    ).sum(0).float().cpu().numpy(),
                    "projected_summary": (
                        projected[hit_indices] * weights.to(projected.dtype).unsqueeze(1)
                    ).sum(0).float().cpu().numpy(),
                })

            if (scene_idx + 1) % 20 == 0 or scene_idx + 1 == len(dataset.scan_names):
                print(
                    f"[{scene_idx + 1}/{len(dataset.scan_names)}] "
                    f"superpoints={sum(x.shape[0] for x in raw_features)} "
                    f"targets={len(target_records)}",
                    flush=True,
                )

    raw_features = np.concatenate(raw_features).astype(np.float32, copy=False)
    projected_features = np.concatenate(projected_features).astype(np.float32, copy=False)
    nyu40_labels = np.concatenate(nyu40_labels)
    labels18 = np.concatenate(labels18)
    colors = np.concatenate(colors).astype(np.float32, copy=False)
    purities = np.concatenate(purities).astype(np.float32, copy=False)
    scene_test_flags = np.concatenate(scene_test_flags)

    del model, checkpoint, state_dict
    torch.cuda.empty_cache()
    print("Fitting scene-disjoint linear probes on CPU...", flush=True)
    summary = {
        "checkpoint": str(checkpoint_path),
        "root_dir": str(cli.root_dir.resolve()),
        "protocol": {
            "probe": "linear classifier/regressor; train/test split by scene",
            "train_scenes": int(len(scenes) - len(test_scenes)),
            "test_scenes": int(len(test_scenes)),
            "all_superpoints": int(len(nyu40_labels)),
            "target_objects": int(len(target_records)),
            "semantic_purity": "majority semantic points / all points in the superpoint",
            "color_target": "mean RGB of all points in the superpoint/object",
            "warning": "detector sem_cls_logits are not used because they are built from GT labels",
        },
        "raw_spt_superpoints": fit_and_evaluate_space(
            raw_features, nyu40_labels, labels18, colors, purities,
            scene_test_flags, target_records, "raw_summary",
        ),
        "projected_llm_superpoints": fit_and_evaluate_space(
            projected_features, nyu40_labels, labels18, colors, purities,
            scene_test_flags, target_records, "projected_summary",
        ),
    }

    output = checkpoint_path.parent / "diagnostic_superpoints_summary.json"
    with open(output, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)
    print("\n=== All-superpoint training-free diagnostic ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nSaved to: {output}")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
