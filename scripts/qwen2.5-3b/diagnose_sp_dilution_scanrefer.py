#!/usr/bin/env python3
"""Test whether full-scene SPs hurt because of attention dilution.

Loads a trained Qwen2.5-3B checkpoint and, without
retraining, feeds the SAME VP + text under four scene-token views:

  full                 all L3 superpoints
  half_nearest         mask∩box SPs, then nearest SPs up to 50%  (old keep rule)
  half_random          a deterministic random 50%
  half_nearest_masked  same SPs as half_nearest, but in the full-length sequence
                       with the other scene SPs attention-masked

How to read the verdict
-----------------------
Dilution (extra visible SPs steal mass from the object):
  full NLL > masked NLL, and full target-attn-share << half target-attn-share.

Selection (need the object-centric SPs, not merely fewer tokens):
  half_nearest beats full, but half_random does not.

Length / position (shorter prefix is easier, independent of content):
  compact half_nearest and half_nearest_masked disagree on NLL.

Run on Linux:

  CUDA_VISIBLE_DEVICES=0 python scripts/qwen2.5-3b/diagnose_sp_dilution_scanrefer.py \\
      --checkpoint ckpts/new_experiments/gaijin18/\\
experiment15_ablation_lora_last8_attn_all/checkpoint_best.pth \\
      --vocab Qwen/Qwen2.5-3B-Instruct --no_height
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import sys
from collections import OrderedDict, defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

HELPER_PATH = Path(__file__).with_name("diagnose_full_vs_half_sp_scanrefer.py")
SPEC = importlib.util.spec_from_file_location("full_vs_half_helper", HELPER_PATH)
helper = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(helper)

from datasets.data_config import DatasetConfig
from datasets.dloader import collate_fn
from datasets.unified_densecap_scanrefer import Dataset
from eval_utils.evaluate_densecap import score_captions
from libs.box_util import flip_axis_to_depth_tensor


DEFAULT_CHECKPOINT = (
    "ckpts/new_experiments/gaijin18/"
    "experiment15_ablation_lora_last8_attn_all/checkpoint_best.pth"
)
DEFAULT_VOCAB = "Qwen/Qwen2.5-3B-Instruct"
CONDITIONS = (
    "full",
    "half_nearest",
    "half_random",
    "half_nearest_masked",
    "target_only",
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Is full-scene SP worse than keep-half because of dilution?",
    )
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--vocab", default=DEFAULT_VOCAB)
    parser.add_argument("--output_dir", default="outputs/sp_dilution")
    parser.add_argument("--num_objects", type=int, default=64)
    parser.add_argument("--num_generate", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--use_normal", action="store_true", default=True)
    parser.add_argument("--no_normal", action="store_true")
    parser.add_argument("--no_height", action="store_true")
    return parser.parse_args()


def make_args(cli):
    args = helper.make_model_args(cli)
    args.vocab = cli.vocab
    args.use_normal = bool(cli.use_normal) and not bool(cli.no_normal)
    args.use_height = not bool(cli.no_height)
    args.no_height = bool(cli.no_height)
    return args


def add_target_only(variants, prefix, prefix_mask, text_start, n_sp, target_weight):
    prompt_len = text_start - n_sp
    keep = torch.nonzero(target_weight > 0, as_tuple=True)[0]
    if keep.numel() == 0:
        return variants
    prompt = prefix[:, :prompt_len]
    scene = prefix[:, prompt_len:text_start]
    text = prefix[:, text_start:]
    text_mask = prefix_mask[:, text_start:]
    variants["target_only"] = {
        "prefix": torch.cat((prompt, scene[:, keep], text), dim=1),
        "mask": torch.cat((
            torch.ones(1, prompt_len, device=prefix.device, dtype=torch.long),
            torch.ones(1, keep.numel(), device=prefix.device, dtype=torch.long),
            text_mask.long(),
        ), dim=1),
        "text_start": prompt_len + int(keep.numel()),
        "target_weight": target_weight[keep],
        "scene_ids": keep,
    }
    return variants


def generate_caption(model, variant, max_new_tokens=48):
    captioner = model.captioner
    valid = variant["mask"].bool().any(dim=0)
    last = int(torch.nonzero(valid, as_tuple=True)[0][-1].item()) + 1
    cfg = getattr(captioner.transformer, "config", None)
    cache_was = getattr(cfg, "use_cache", None) if cfg is not None else None
    if cfg is not None:
        cfg.use_cache = True
    try:
        generated = captioner.transformer.generate(
            inputs_embeds=variant["prefix"][:, :last].to(captioner.dtype),
            attention_mask=variant["mask"][:, :last],
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=4,
            early_stopping=True,
            pad_token_id=captioner.tokenizer.pad_token_id,
            eos_token_id=captioner.caption_config["eos_token_id"],
            use_cache=True,
        )[0]
    finally:
        if cfg is not None and cache_was is not None:
            cfg.use_cache = cache_was
    if generated.shape[0] > last:
        generated = generated[last:]
    return captioner.tokenizer.decode(
        generated, skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ).strip()


def mean_key(rows, key):
    values = [row[key] for row in rows if key in row and row[key] is not None]
    if not values:
        return None
    return float(np.mean(values))


def decide(rows, generation):
    """Turn the four-way comparison into a short verdict."""
    full_nll = mean_key(rows, "full_nll")
    near_nll = mean_key(rows, "half_nearest_nll")
    rand_nll = mean_key(rows, "half_random_nll")
    mask_nll = mean_key(rows, "half_nearest_masked_nll")
    tgt_nll = mean_key(rows, "target_only_nll")
    full_share = mean_key(rows, "full_target_share")
    near_share = mean_key(rows, "half_nearest_target_share")
    removed = mean_key(rows, "full_removed_scene_mass")
    full_ent = mean_key(rows, "full_scene_entropy")
    near_ent = mean_key(rows, "half_nearest_scene_entropy")

    n = len(rows)
    near_beats_full = float(np.mean([
        row["half_nearest_nll"] < row["full_nll"] for row in rows
    ]))
    rand_beats_full = float(np.mean([
        row["half_random_nll"] < row["full_nll"] for row in rows
    ]))
    mask_beats_full = float(np.mean([
        row["half_nearest_masked_nll"] < row["full_nll"] for row in rows
    ]))
    compact_vs_mask = abs((near_nll or 0) - (mask_nll or 0))

    cider = {
        name: (generation.get(name) or {}).get("CiDEr")
        for name in CONDITIONS
    }

    hypotheses = []
    if (
        full_nll is not None and mask_nll is not None and full_nll > mask_nll
        and full_share is not None and near_share is not None
        and full_share + 0.05 < near_share
    ):
        hypotheses.append(
            "dilution: extra visible SPs lower target attention share and raise NLL "
            "(full vs same-SPs-but-masked)"
        )
    if near_beats_full > 0.6 and rand_beats_full < 0.55:
        hypotheses.append(
            "selection: object-centric half helps, random half does not, "
            "so it is not 'fewer tokens' alone"
        )
    if rand_beats_full > 0.6 and near_beats_full > 0.6:
        hypotheses.append(
            "count: both halves beat full, so token count / softmax support size matters"
        )
    if compact_vs_mask < 0.02:
        hypotheses.append(
            "not length: compact half and masked-full-length half have similar NLL"
        )
    elif near_nll is not None and mask_nll is not None:
        hypotheses.append(
            "length/position also matters: compact half and masked half disagree "
            f"by {compact_vs_mask:.3f} NLL"
        )

    return {
        "n_objects": n,
        "mean_nll": {
            "full": full_nll,
            "half_nearest": near_nll,
            "half_random": rand_nll,
            "half_nearest_masked": mask_nll,
            "target_only": tgt_nll,
        },
        "mean_target_attn_share": {
            "full": full_share,
            "half_nearest": near_share,
        },
        "mean_scene_entropy": {
            "full": full_ent,
            "half_nearest": near_ent,
        },
        "mean_attn_mass_on_dropped_sps": removed,
        "fraction_half_nearest_lower_nll_than_full": near_beats_full,
        "fraction_half_random_lower_nll_than_full": rand_beats_full,
        "fraction_masked_lower_nll_than_full": mask_beats_full,
        "generation_cider": cider,
        "hypotheses_supported": hypotheses,
    }


def print_verdict(verdict):
    nll = verdict["mean_nll"]
    share = verdict["mean_target_attn_share"]
    print("\n========== 稀释假设判定 ==========")
    print(f"样本数: {verdict['n_objects']}")
    print("Teacher-forced NLL (越低越好):")
    for name, value in nll.items():
        if value is not None:
            print(f"  {name:22s} {value:.4f}")
    print("目标超点注意力占比 (last answer token):")
    for name, value in share.items():
        if value is not None:
            print(f"  {name:22s} {value:.4f}")
    if verdict["mean_attn_mass_on_dropped_sps"] is not None:
        print(
            "全场景里、keep-half 会丢掉的那些超点分到的注意力质量: "
            f"{verdict['mean_attn_mass_on_dropped_sps']:.4f}"
        )
    print(
        "half_nearest 比 full NLL 更低的比例: "
        f"{verdict['fraction_half_nearest_lower_nll_than_full']:.2%}"
    )
    print(
        "half_random  比 full NLL 更低的比例: "
        f"{verdict['fraction_half_random_lower_nll_than_full']:.2%}"
    )
    print(
        "masked half  比 full NLL 更低的比例: "
        f"{verdict['fraction_masked_lower_nll_than_full']:.2%}"
    )
    cider = verdict["generation_cider"]
    if any(value is not None for value in cider.values()):
        print("生成 CIDEr:")
        for name, value in cider.items():
            if value is not None:
                print(f"  {name:22s} {value:.4f}")
    print("支持的假设:")
    if verdict["hypotheses_supported"]:
        for item in verdict["hypotheses_supported"]:
            print(f"  - {item}")
    else:
        print("  - 这组对照里看不到稳定的稀释/筛选信号，需要看 per_object.csv")
    print("判读口诀:")
    print("  1) full 差、masked 接近 nearest → 多出来的可见超点在抢注意力（稀释/干扰）")
    print("  2) nearest 好、random 接近 full → 不是 token 数量，是选了哪一半")
    print("  3) nearest 和 masked 差很多 → 还有序列长度/位置的影响")
    print("  4) target_only 最好 → 连目标附近的上下文都在帮倒忙")
    print("==================================\n")


def main():
    cli = parse_args()
    checkpoint = Path(cli.checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not torch.cuda.is_available():
        raise RuntimeError("This diagnostic needs CUDA.")

    output_dir = Path(cli.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(cli.seed)
    np.random.seed(cli.seed)
    torch.manual_seed(cli.seed)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")

    args = make_args(cli)
    dataset_config = DatasetConfig(args)
    print("[1/4] ScanRefer val targets...", flush=True)
    dataset = Dataset(
        args, dataset_config, split_set="val",
        use_color=True,
        use_normal=args.use_normal,
        use_multiview=False,
        use_height=args.use_height,
        augment=False,
    )
    dataset.annotations = dataset.scanrefer
    dataset._tag_dataset(dataset.annotations, "densecap")
    dataset.split = "train"
    selected = helper.choose_unique_targets(dataset, cli.num_objects)
    n_generate = min(max(int(cli.num_generate), 1), len(selected))
    generation_set = {
        selected[int(i)] for i in np.linspace(
            0, len(selected) - 1, n_generate, dtype=np.int64,
        )
    }

    references = defaultdict(list)
    object_names = {}
    for item in dataset.scanrefer:
        key = (item["scene_id"], int(item["object_id"]))
        references[key].append("sos " + " ".join(item["token"]).lower() + " eos")
        object_names[key] = item["object_name"]

    print(f"[2/4] Loading {checkpoint} ...", flush=True)
    model = helper.load_model(checkpoint, args, dataset_config, device)
    rows = []
    generated = {name: OrderedDict() for name in CONDITIONS}
    corpus = OrderedDict()

    print("[3/4] full vs half vs masked vs target-only...", flush=True)
    with torch.inference_mode():
        for order, sample_idx in enumerate(selected, 1):
            seed = cli.seed + sample_idx
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            annotation = dataset.annotations[sample_idx]
            batch = collate_fn([dataset[sample_idx]])
            batch = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in batch.items()
            }
            detector_output = model.detector(batch, is_eval=True)
            captioner = model.captioner
            prefix_list, mask_list, text_starts, num_sp, obj_p = \
                captioner._get_instruction_response(
                    detector_output=detector_output,
                    inputs=batch,
                    box_query=batch.get("box_query"),
                    box_qmask=batch.get("box_mask"),
                    click_query=batch.get("click_query"),
                    click_qmask=batch.get("click_mask"),
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                )
            n_sp = int(num_sp[0].item())
            text_start = int(text_starts[0].item())
            prompt_len = text_start - n_sp
            p2sp = detector_output["point_to_sp"][0]
            xyz = batch["point_clouds"][0, :, :3]
            n_pts = min(
                int(p2sp.shape[0]), int(xyz.shape[0]),
                int(batch["proposal_mask"].shape[1]),
            )
            p2sp = p2sp[:n_pts]
            xyz = xyz[:n_pts]
            valid_point = (p2sp >= 0) & (p2sp < n_sp)
            object_id = int(batch["target_obj_id"][0].reshape(-1)[0].item())
            gt_ids = batch["gt_object_ids"][0].reshape(-1)
            gt_present = batch["gt_box_present"][0].reshape(-1) > 0
            slot = torch.nonzero(
                (gt_ids == object_id) & gt_present, as_tuple=True,
            )[0]
            if slot.numel() == 0 or prompt_len <= 0 or obj_p is None:
                continue
            corners = flip_axis_to_depth_tensor(
                batch["gt_box_corners"][0, int(slot[0])].unsqueeze(0)
            )[0]
            box_center = corners.mean(dim=0)
            box_min, box_max = corners.min(dim=0).values, corners.max(dim=0).values
            in_box = ((xyz >= box_min) & (xyz <= box_max)).all(dim=-1)
            target_points = (
                batch["proposal_mask"][0, :n_pts].bool()
                & in_box & valid_point
            )
            target_weight = torch.zeros(n_sp, device=device, dtype=torch.float32)
            target_weight.scatter_add_(
                0,
                p2sp.clamp(min=0, max=max(n_sp - 1, 0)),
                target_points.float(),
            )
            if float(target_weight.sum()) <= 0:
                continue
            random_keep, nearest_keep = helper.select_half(
                n_sp, target_weight, detector_output["enc_xyz"][0, :n_sp],
                box_center, seed,
            )
            variants = helper.make_variants(
                prefix_list[0], mask_list[0], text_start, n_sp,
                target_weight, random_keep, nearest_keep,
            )
            add_target_only(
                variants, prefix_list[0], mask_list[0], text_start, n_sp,
                target_weight,
            )

            row = {
                "sample_idx": sample_idx,
                "scene_id": annotation["scene_id"],
                "object_id": int(annotation["object_id"]),
                "object_name": annotation["object_name"],
                "num_sp": n_sp,
                "num_target_sp": int((target_weight > 0).sum()),
                "nearest_half_actual_ratio": float(nearest_keep.numel() / n_sp),
            }
            for condition in CONDITIONS:
                if condition not in variants:
                    continue
                metrics = helper.teacher_forced(
                    model, variants[condition], batch["input_ids"],
                    batch["gradient_mask"],
                    int(batch["answer_last_token_idx"][0].reshape(-1)[0].item()),
                    prompt_len,
                    output_attentions=condition in {
                        "full", "half_nearest", "half_nearest_masked",
                    },
                )
                for name, value in metrics.items():
                    row[f"{condition}_{name}"] = value
            row["full_minus_nearest_nll"] = row["full_nll"] - row["half_nearest_nll"]
            row["full_minus_masked_nll"] = (
                row["full_nll"] - row["half_nearest_masked_nll"]
            )
            row["random_minus_nearest_nll"] = (
                row["half_random_nll"] - row["half_nearest_nll"]
            )
            rows.append(row)

            if sample_idx in generation_set:
                prompt_list, prompt_masks, prompt_starts, prompt_num_sp, _ = \
                    captioner._get_instruction_response(
                        detector_output=detector_output,
                        inputs=batch,
                        box_query=batch.get("box_query"),
                        box_qmask=batch.get("box_mask"),
                        click_query=batch.get("click_query"),
                        click_qmask=batch.get("click_mask"),
                        input_ids=batch["instruction"],
                        attention_mask=batch["instruction_mask"],
                    )
                prompt_variants = helper.make_variants(
                    prompt_list[0], prompt_masks[0], int(prompt_starts[0]),
                    int(prompt_num_sp[0]), target_weight,
                    random_keep, nearest_keep,
                )
                add_target_only(
                    prompt_variants, prompt_list[0], prompt_masks[0],
                    int(prompt_starts[0]), int(prompt_num_sp[0]), target_weight,
                )
                key_pair = (annotation["scene_id"], int(annotation["object_id"]))
                key = f"{key_pair[0]}|{key_pair[1]}|{object_names[key_pair]}"
                corpus[key] = references[key_pair]
                for condition in CONDITIONS:
                    if condition not in prompt_variants:
                        continue
                    caption = generate_caption(model, prompt_variants[condition])
                    generated[condition][key] = [f"sos {caption} eos"]

            if order % 10 == 0 or order == len(selected):
                print(
                    f"[{order}/{len(selected)}] {annotation['scene_id']}|"
                    f"{annotation['object_id']} n={n_sp} "
                    f"full={row['full_nll']:.3f} "
                    f"nearest={row['half_nearest_nll']:.3f} "
                    f"random={row['half_random_nll']:.3f} "
                    f"masked={row['half_nearest_masked_nll']:.3f}",
                    flush=True,
                )
            del detector_output, variants, prefix_list
            torch.cuda.empty_cache()

    if not rows:
        raise RuntimeError("No valid objects. Check checkpoint / proposal_mask / GT boxes.")

    generation_metrics = {}
    for condition in CONDITIONS:
        if not generated[condition]:
            continue
        _, message, metrics = score_captions(corpus, generated[condition])
        generation_metrics[condition] = metrics
        print(f"\n--- {condition} generation ---\n{message}")

    verdict = decide(rows, generation_metrics)
    print_verdict(verdict)

    import csv
    with open(output_dir / "per_object.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(output_dir / "generated_captions.json", "w", encoding="utf-8") as file:
        json.dump(generated, file, indent=2, ensure_ascii=False)
    with open(output_dir / "verdict.json", "w", encoding="utf-8") as file:
        json.dump(
            {
                "checkpoint": str(checkpoint),
                "vocab": cli.vocab,
                "verdict": verdict,
            },
            file, indent=2, ensure_ascii=False,
        )
    print(f"Saved to: {output_dir}")


if __name__ == "__main__":
    main()
