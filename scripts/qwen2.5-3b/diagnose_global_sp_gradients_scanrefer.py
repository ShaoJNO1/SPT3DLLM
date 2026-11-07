#!/usr/bin/env python3
"""Diagnose training-side effects of using every scene superpoint.

This script does not change the model and does not propose dropping scene tokens.
For each target it measures:

1. where the caption-loss gradient goes in the full-SP input;
2. whether the current attention loss agrees with the caption loss;
3. how the caption gradient changes under a nearest-half counterfactual.

The half input is only a diagnostic control.  Attention supervision in the full
condition is computed over every scene SP exactly as in Captioner.forward_training.
"""

import argparse
import csv
import importlib.util
import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from datasets.data_config import DatasetConfig
from datasets.dloader import collate_fn
from datasets.unified_densecap_scanrefer import Dataset


HELPER_PATH = Path(__file__).with_name("diagnose_full_vs_half_sp_scanrefer.py")
SPEC = importlib.util.spec_from_file_location("full_vs_half_helper", HELPER_PATH)
helper = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(helper)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Gradient diagnosis for full-scene superpoint training",
    )
    parser.add_argument("--checkpoint", default=str(helper.CHECKPOINT))
    parser.add_argument("--output_dir", default="outputs/global_sp_gradients")
    parser.add_argument("--num_objects", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def pair_stats(left, right):
    """Norms and cosine for two equally structured gradient lists."""
    dot = 0.0
    left_sq = 0.0
    right_sq = 0.0
    used = 0
    for grad_left, grad_right in zip(left, right):
        if grad_left is None or grad_right is None:
            continue
        grad_left = grad_left.detach().float()
        grad_right = grad_right.detach().float()
        dot += float((grad_left * grad_right).sum())
        left_sq += float(grad_left.square().sum())
        right_sq += float(grad_right.square().sum())
        used += grad_left.numel()
    left_norm = left_sq ** 0.5
    right_norm = right_sq ** 0.5
    cosine = dot / max(left_norm * right_norm, 1e-12)
    return {
        "left_norm": left_norm,
        "right_norm": right_norm,
        "cosine": cosine,
        "elements": used,
    }


def prefix_stats(gradient, prompt_len, text_start, target_mask,
                 nearest_keep=None):
    """Mean per-token gradient and total gradient share for prefix groups."""
    token_gradient = gradient.detach().float()[0]
    token_norm = token_gradient.norm(dim=-1)
    scene_gradient = token_gradient[prompt_len:text_start]
    scene_norm = token_norm[prompt_len:text_start]
    result = {}

    groups = {
        "prompt": torch.arange(prompt_len, device=gradient.device),
        "scene_target": torch.nonzero(target_mask, as_tuple=True)[0],
        "scene_context": torch.nonzero(~target_mask, as_tuple=True)[0],
    }
    if nearest_keep is not None:
        near = torch.zeros_like(target_mask)
        near[nearest_keep] = True
        groups["scene_near_context"] = torch.nonzero(
            near & ~target_mask, as_tuple=True,
        )[0]
        groups["scene_far_context"] = torch.nonzero(
            ~near & ~target_mask, as_tuple=True,
        )[0]

    total = token_norm.sum().clamp_min(1e-12)
    for name, indices in groups.items():
        values = token_norm[indices] if name == "prompt" else scene_norm[indices]
        vectors = (
            token_gradient[indices]
            if name == "prompt" else scene_gradient[indices]
        )
        if values.numel() == 0:
            result[f"{name}_tokens"] = 0
            result[f"{name}_grad_mean"] = 0.0
            result[f"{name}_grad_sum"] = 0.0
            result[f"{name}_grad_share"] = 0.0
            result[f"{name}_grad_coherence"] = 0.0
        else:
            value_sum = values.sum()
            result[f"{name}_tokens"] = int(values.numel())
            result[f"{name}_grad_mean"] = float(values.mean())
            result[f"{name}_grad_sum"] = float(value_sum)
            result[f"{name}_grad_share"] = float(value_sum / total)
            # 1 means group gradients point in the same direction; values
            # near 0 mean strong within-group cancellation/noise.
            result[f"{name}_grad_coherence"] = float(
                vectors.sum(dim=0).norm() / value_sum.clamp_min(1e-12)
            )

    text = token_norm[text_start:]
    result["text_tokens"] = int(text.numel())
    result["text_grad_mean"] = float(text.mean()) if text.numel() else 0.0
    result["text_grad_sum"] = float(text.sum())
    result["text_grad_share"] = float(text.sum() / total)
    result["text_grad_coherence"] = float(
        token_gradient[text_start:].sum(dim=0).norm()
        / text.sum().clamp_min(1e-12)
    ) if text.numel() else 0.0
    result["all_token_grad_sum"] = float(total)
    return result


def forward_losses(model, variant, input_ids, gradient_mask, answer_last,
                   prompt_len, need_attention):
    """Forward from a leaf prefix so its incoming gradient can be inspected."""
    captioner = model.captioner
    prefix = variant["prefix"].detach().to(captioner.dtype).requires_grad_(True)
    outputs = captioner.transformer(
        inputs_embeds=prefix,
        attention_mask=variant["mask"].long(),
        output_attentions=need_attention,
        use_cache=False,
        return_dict=True,
    )
    text_start = int(variant["text_start"])
    text_len = int(input_ids.shape[1])
    logits = outputs.logits[:, text_start - 1:text_start - 1 + text_len]
    token_loss = F.cross_entropy(
        logits.float().permute(0, 2, 1).contiguous(),
        input_ids,
        reduction="none",
    )
    cap_loss = (
        (token_loss * gradient_mask).sum()
        / gradient_mask.sum().clamp_min(1)
    )

    attn_loss = None
    if need_attention and outputs.attentions is not None:
        n_sp = int(variant["target_weight"].numel())
        target = variant["target_weight"].float()
        if n_sp > 0 and float(target.sum()) > 0:
            target = target / target.sum().clamp_min(1e-12)
            query_position = text_start + int(answer_last)
            layer_losses = []
            for layer_idx in captioner.attn_layers:
                if layer_idx >= len(outputs.attentions):
                    continue
                attention = outputs.attentions[layer_idx]
                if attention is None or attention.dim() != 4:
                    continue
                row = attention[
                    0, :, query_position, prompt_len:prompt_len + n_sp
                ].mean(dim=0).float().clamp_min(0)
                if row.numel() != n_sp:
                    continue
                distribution = row / row.sum().clamp_min(1e-12)
                layer_losses.append(F.kl_div(
                    (distribution + 1e-12).log(), target, reduction="sum",
                ))
            if layer_losses:
                attn_loss = torch.stack(layer_losses).mean()
    return prefix, outputs, cap_loss, attn_loss


def cpu_gradients(gradients):
    return [
        None if gradient is None else gradient.detach().float().cpu()
        for gradient in gradients
    ]


def mean_or_none(rows, key):
    values = [float(row[key]) for row in rows if key in row]
    return float(np.mean(values)) if values else None


def median_or_none(rows, key):
    values = [float(row[key]) for row in rows if key in row]
    return float(np.median(values)) if values else None


def main():
    cli = parse_args()
    checkpoint = Path(cli.checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")

    output_dir = Path(cli.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(cli.seed)
    np.random.seed(cli.seed)
    torch.manual_seed(cli.seed)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")

    args = helper.make_model_args(cli)
    dataset_config = DatasetConfig(args)
    print("[1/4] Building target-level ScanRefer validation data...", flush=True)
    dataset = Dataset(
        args, dataset_config, split_set="val", use_color=True,
        use_normal=True, use_multiview=False, use_height=True, augment=False,
    )
    dataset.annotations = dataset.scanrefer
    dataset._tag_dataset(dataset.annotations, "densecap")
    dataset.split = "train"
    selected = helper.choose_unique_targets(dataset, cli.num_objects)

    print("[2/4] Loading checkpoint...", flush=True)
    model = helper.load_model(checkpoint, args, dataset_config, device)
    lora_parameters = [
        parameter for name, parameter in model.captioner.transformer.named_parameters()
        if "lora_" in name and parameter.requires_grad
    ]
    if not lora_parameters:
        raise RuntimeError("No trainable LoRA parameters were found.")
    print(
        f"LoRA tensors={len(lora_parameters)}, "
        f"attention layers={model.captioner.attn_layers}",
        flush=True,
    )

    rows = []
    print("[3/4] Measuring gradients (half is diagnostic only)...", flush=True)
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

        # Detector/SPT is frozen in training.  Detaching here reproduces that
        # boundary and leaves only the captioner/LoRA gradient under study.
        with torch.no_grad():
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
        target_weight = obj_p[0, :n_sp].float()
        if prompt_len <= 0 or float(target_weight.sum()) <= 0:
            print(
                f"[{order}/{len(selected)}] skip "
                f"{annotation['scene_id']}|{annotation['object_id']}: no target SP",
                flush=True,
            )
            continue

        # Trim padded text.  The last supervised lexical token is retained.
        valid_text = int(batch["attention_mask"][0].sum().item())
        valid_text = max(valid_text, 1)
        full_prefix = prefix_list[0][:, :text_start + valid_text]
        full_mask = mask_list[0][:, :text_start + valid_text]
        input_ids = batch["input_ids"][:, :valid_text]
        gradient_mask = batch["gradient_mask"][:, :valid_text].float()
        answer_last = int(
            batch["answer_last_token_idx"][0].reshape(-1)[0].item()
        )

        # Nearest-half is a counterfactual probe only.  All mask-hit SPs are
        # retained, then nearby context fills half of the scene.
        xyz = detector_output["enc_xyz"][0, :n_sp]
        # Use the target-SP centre so the control is identical for box and
        # click prompts (box_query is deliberately empty for click samples).
        box_center = (
            xyz * (target_weight / target_weight.sum()).unsqueeze(-1)
        ).sum(dim=0)
        _, nearest_keep = helper.select_half(
            n_sp, target_weight, xyz, box_center, seed,
        )
        dummy_random = nearest_keep
        variants = helper.make_variants(
            full_prefix, full_mask, text_start, n_sp, target_weight,
            dummy_random, nearest_keep,
        )

        model.captioner.transformer.zero_grad(set_to_none=True)
        prefix, outputs, cap_loss, attn_loss = forward_losses(
            model, variants["full"], input_ids, gradient_mask,
            answer_last, prompt_len, need_attention=True,
        )
        if attn_loss is None:
            raise RuntimeError("Attention tensors/loss are unavailable.")
        full_cap_gradients = torch.autograd.grad(
            cap_loss, [prefix] + lora_parameters,
            retain_graph=True, allow_unused=True,
        )
        full_attn_gradients = torch.autograd.grad(
            attn_loss, [prefix] + lora_parameters,
            allow_unused=True,
        )
        cap_attn_prefix = pair_stats(
            [full_cap_gradients[0]], [full_attn_gradients[0]],
        )
        cap_attn_lora = pair_stats(
            full_cap_gradients[1:], full_attn_gradients[1:],
        )
        full_cap_lora_cpu = cpu_gradients(full_cap_gradients[1:])
        cap_prefix_metrics = prefix_stats(
            full_cap_gradients[0], prompt_len, text_start,
            target_weight > 0, nearest_keep,
        )
        attn_prefix_metrics = prefix_stats(
            full_attn_gradients[0], prompt_len, text_start,
            target_weight > 0, nearest_keep,
        )

        row = {
            "sample_idx": sample_idx,
            "scene_id": annotation["scene_id"],
            "object_id": int(annotation["object_id"]),
            "object_name": annotation["object_name"],
            "num_sp": n_sp,
            "num_target_sp": int((target_weight > 0).sum()),
            "prompt_len": prompt_len,
            "caption_loss_full": float(cap_loss.detach()),
            "attention_loss_full": float(attn_loss.detach()),
            "cap_attn_prefix_cosine": cap_attn_prefix["cosine"],
            "cap_attn_lora_cosine": cap_attn_lora["cosine"],
            "weighted_attn_to_cap_prefix_norm_ratio": (
                captioner.attn_match_weight
                * cap_attn_prefix["right_norm"]
                / max(cap_attn_prefix["left_norm"], 1e-12)
            ),
            "weighted_attn_to_cap_lora_norm_ratio": (
                captioner.attn_match_weight
                * cap_attn_lora["right_norm"]
                / max(cap_attn_lora["left_norm"], 1e-12)
            ),
        }
        row.update({f"cap_full_{key}": value
                    for key, value in cap_prefix_metrics.items()})
        row.update({f"attn_full_{key}": value
                    for key, value in attn_prefix_metrics.items()})

        del outputs, prefix, full_cap_gradients, full_attn_gradients
        del cap_loss, attn_loss
        torch.cuda.empty_cache()

        model.captioner.transformer.zero_grad(set_to_none=True)
        half = variants["half_nearest"]
        half_prefix, half_outputs, half_cap_loss, _ = forward_losses(
            model, half, input_ids, gradient_mask,
            answer_last, prompt_len, need_attention=False,
        )
        half_cap_gradients = torch.autograd.grad(
            half_cap_loss, [half_prefix] + lora_parameters,
            allow_unused=True,
        )
        half_target = half["target_weight"] > 0
        half_prefix_metrics = prefix_stats(
            half_cap_gradients[0], prompt_len, int(half["text_start"]),
            half_target,
        )
        full_half_lora = pair_stats(
            full_cap_lora_cpu, cpu_gradients(half_cap_gradients[1:]),
        )
        row.update({
            "caption_loss_half_control": float(half_cap_loss.detach()),
            "full_minus_half_caption_loss": (
                row["caption_loss_full"] - float(half_cap_loss.detach())
            ),
            "full_half_cap_lora_cosine": full_half_lora["cosine"],
            "full_to_half_cap_lora_norm_ratio": (
                full_half_lora["left_norm"]
                / max(full_half_lora["right_norm"], 1e-12)
            ),
        })
        row.update({f"cap_half_{key}": value
                    for key, value in half_prefix_metrics.items()})
        row["full_to_half_prompt_grad_mean_ratio"] = (
            row["cap_full_prompt_grad_mean"]
            / max(row["cap_half_prompt_grad_mean"], 1e-12)
        )
        row["full_to_half_target_sp_grad_mean_ratio"] = (
            row["cap_full_scene_target_grad_mean"]
            / max(row["cap_half_scene_target_grad_mean"], 1e-12)
        )
        rows.append(row)

        print(
            f"[{order}/{len(selected)}] {annotation['scene_id']}|"
            f"{annotation['object_id']} SP={n_sp} "
            f"cap={row['caption_loss_full']:.3f} "
            f"attn={row['attention_loss_full']:.3f} "
            f"cos(cap,attn)={row['cap_attn_lora_cosine']:.3f} "
            f"target-grad full/half="
            f"{row['full_to_half_target_sp_grad_mean_ratio']:.3f}",
            flush=True,
        )

        del half_outputs, half_prefix, half_cap_loss, half_cap_gradients
        del detector_output, variants, prefix_list, mask_list
        del full_cap_lora_cpu
        model.captioner.transformer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

    if not rows:
        raise RuntimeError("No valid target was diagnosed.")

    print("[4/4] Aggregating evidence...", flush=True)
    csv_path = output_dir / "per_object.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    report_keys = (
        "caption_loss_full",
        "caption_loss_half_control",
        "full_minus_half_caption_loss",
        "attention_loss_full",
        "cap_attn_prefix_cosine",
        "cap_attn_lora_cosine",
        "weighted_attn_to_cap_prefix_norm_ratio",
        "weighted_attn_to_cap_lora_norm_ratio",
        "full_half_cap_lora_cosine",
        "full_to_half_cap_lora_norm_ratio",
        "full_to_half_prompt_grad_mean_ratio",
        "full_to_half_target_sp_grad_mean_ratio",
        "cap_full_prompt_grad_share",
        "cap_full_scene_target_grad_share",
        "cap_full_scene_context_grad_share",
        "cap_full_scene_near_context_grad_share",
        "cap_full_scene_far_context_grad_share",
        "cap_full_scene_target_grad_mean",
        "cap_full_scene_near_context_grad_mean",
        "cap_full_scene_far_context_grad_mean",
        "cap_full_scene_target_grad_coherence",
        "cap_full_scene_near_context_grad_coherence",
        "cap_full_scene_far_context_grad_coherence",
        "attn_full_scene_target_grad_share",
        "attn_full_scene_context_grad_share",
    )
    summary = {
        "checkpoint": str(checkpoint),
        "objects": len(rows),
        "note": (
            "The nearest-half condition is a counterfactual gradient probe only; "
            "full-SP attention uses all scene SPs and the current point-count target."
        ),
        "mean": {key: mean_or_none(rows, key) for key in report_keys},
        "median": {key: median_or_none(rows, key) for key in report_keys},
        "fractions": {
            "cap_attn_lora_conflict": float(np.mean([
                row["cap_attn_lora_cosine"] < 0 for row in rows
            ])),
            "cap_attn_prefix_conflict": float(np.mean([
                row["cap_attn_prefix_cosine"] < 0 for row in rows
            ])),
            "full_target_gradient_lower_than_half": float(np.mean([
                row["full_to_half_target_sp_grad_mean_ratio"] < 1 for row in rows
            ])),
            "full_prompt_gradient_lower_than_half": float(np.mean([
                row["full_to_half_prompt_grad_mean_ratio"] < 1 for row in rows
            ])),
            "full_caption_loss_higher_than_half": float(np.mean([
                row["full_minus_half_caption_loss"] > 0 for row in rows
            ])),
        },
        "correlations_with_num_sp": {
            key: helper.safe_corr(
                [row["num_sp"] for row in rows],
                [row[key] for row in rows],
            )
            for key in (
                "full_minus_half_caption_loss",
                "full_to_half_target_sp_grad_mean_ratio",
                "cap_full_scene_far_context_grad_share",
                "cap_full_scene_far_context_grad_coherence",
                "cap_attn_lora_cosine",
            )
        },
    }
    json_path = output_dir / "summary.json"
    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    print("\n=== Full-SP training-gradient diagnostic ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print(f"Saved to: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
