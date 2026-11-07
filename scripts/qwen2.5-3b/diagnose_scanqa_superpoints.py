#!/usr/bin/env python3
"""Diagnose whether the current HiSP L3 representation is suitable for ScanQA.

The script keeps the training/evaluation code untouched and tests three links:

1. Structural evidence: how compactly each ScanQA-related GT object is covered
   by L3 superpoints, including oracle mass recall at fixed token budgets.
2. Feature evidence: a scene-disjoint linear probe tests whether frozen L3
   features retain ScanNet semantic classes.
3. Model use: teacher-forced answer NLL is measured after replacing related
   L3 tokens, the same number of random context tokens, or every visual token.
   Last-answer-token attention to related L3 tokens is also reported.

The results distinguish representation loss, excessive fragmentation, and a
language-model fusion/utilization problem.  GT related-object IDs are used only
for diagnosis; no reported value is a fair test-time ScanQA metric.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AttentionInterface, AttentionMaskInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import sdpa_mask


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.data_config import DatasetConfig
from datasets.dloader import collate_fn
from datasets.unified_scanqa import Dataset
from main import build_args_parser, upgrade_legacy_vp_projection_state_dict
from models.p2sp.model_general import CaptionNet


def diagnostic_sdpa_attention_forward(
    module, query, key, value, attention_mask, dropout=0.0,
    scaling=None, is_causal=None, **kwargs,
):
    """Run normal SDPA and reconstruct only its final query row."""
    capture = kwargs.get("output_attentions", False)
    sdpa_kwargs = dict(kwargs)
    sdpa_kwargs["output_attentions"] = False
    output, _ = sdpa_attention_forward(
        module, query, key, value, attention_mask,
        dropout=dropout, scaling=scaling, is_causal=is_causal, **sdpa_kwargs,
    )
    if not capture:
        return output, None
    if key.shape[1] != query.shape[1]:
        key = key.repeat_interleave(query.shape[1] // key.shape[1], dim=1)
    q = query[:, :, -1:, :]
    scale = scaling if scaling is not None else module.scaling
    scores = torch.matmul(q, key.transpose(-2, -1)) * scale
    if attention_mask is not None:
        row_mask = attention_mask[..., -1:, :key.shape[-2]]
        if row_mask.dtype == torch.bool:
            scores = scores.masked_fill(
                ~row_mask, torch.finfo(scores.dtype).min,
            )
        else:
            scores = scores + row_mask
    elif is_causal:
        scores[..., -1, key.shape[-2]:] = torch.finfo(scores.dtype).min
    attention = torch.softmax(scores, dim=-1, dtype=torch.float32)
    return output, attention


AttentionInterface.register("p2sp_scanqa_diagnostic", diagnostic_sdpa_attention_forward)
AttentionMaskInterface.register("p2sp_scanqa_diagnostic", sdpa_mask)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnose L3 superpoints, ScanQA evidence, and model use.",
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--root_dir",
        default="/home/shaojie/data/scannet/preprocessing_data_full2cm",
    )
    parser.add_argument(
        "--output_dir", default="outputs/scanqa_superpoint_diagnosis",
    )
    parser.add_argument("--vocab", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument(
        "--ezsp_partition_ckpt",
        default="ckpts/preprocessing_ckpt/panoptic_weights/ezsp_partition.pth",
    )
    parser.add_argument(
        "--ezsp_semantic_ckpt",
        default="ckpts/preprocessing_ckpt/panoptic_weights/ezsp_panoptic.pth",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--max_scenes", type=int, default=0,
        help="0 uses every ScanQA validation scene.",
    )
    parser.add_argument(
        "--max_model_samples", type=int, default=512,
        help="Questions used for expensive LLM causal tests; 0 uses all.",
    )
    parser.add_argument("--probe_epochs", type=int, default=40)
    parser.add_argument("--probe_batch_size", type=int, default=4096)
    parser.add_argument(
        "--projected_probe_tokens_per_scene", type=int, default=64,
        help=(
            "Sampled L3 tokens per scene for 2048-D projected-token probes; "
            "keeps host memory bounded."
        ),
    )
    return parser.parse_args()


def resolve_file(path: str, name: str) -> str:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = ROOT / candidate
    if not candidate.is_file():
        raise FileNotFoundError(f"{name} not found: {candidate}")
    return str(candidate)


def infer_lora_layers(state_dict: dict) -> list[int]:
    layers = set()
    for name in state_dict:
        if "lora_" not in name:
            continue
        match = re.search(r"\.layers\.(\d+)\.", name)
        if match:
            layers.add(int(match.group(1)))
    return sorted(layers)


def make_model_args(cli: argparse.Namespace, state_dict: dict) -> argparse.Namespace:
    args = build_args_parser().parse_args([])
    args.root_dir = cli.root_dir
    args.use_color = True
    args.use_normal = False
    args.no_height = True
    args.use_height = False
    args.detector = "p2sp"
    args.captioner = "p2sp"
    args.freeze_detector = True
    args.freeze_llm = True
    args.no_gradient_checkpointing = True
    args.max_des_len = 256
    args.max_prompts = 1
    args.dataset = "unified_scanqa"
    args.vocab = cli.vocab
    args.ezsp_partition_ckpt = resolve_file(
        cli.ezsp_partition_ckpt, "EZ-SP partition checkpoint",
    )
    args.ezsp_semantic_ckpt = resolve_file(
        cli.ezsp_semantic_ckpt, "EZ-SP semantic checkpoint",
    )
    args.spt_preset = "ezsp_scannet"
    lora_layers = infer_lora_layers(state_dict)
    args.lora_enable = bool(lora_layers)
    if lora_layers:
        expected = list(range(min(lora_layers), max(lora_layers) + 1))
        if lora_layers != expected:
            raise RuntimeError(
                f"Checkpoint LoRA layers are not consecutive: {lora_layers}"
            )
        args.lora_start_layer = lora_layers[0]
        args.lora_num_layers = len(lora_layers)
    return args


def load_model(cli: argparse.Namespace, device: torch.device):
    checkpoint_path = resolve_file(cli.checkpoint, "ScanQA checkpoint")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("model", checkpoint)
    state_dict = upgrade_legacy_vp_projection_state_dict(state_dict)
    args = make_model_args(cli, state_dict)
    config = DatasetConfig(args)
    model = CaptionNet(args, config)
    result = model.load_state_dict(state_dict, strict=False)
    model_lora = {name for name, _ in model.named_parameters() if "lora_" in name}
    saved_lora = {name for name in state_dict if "lora_" in name}
    if model_lora != saved_lora:
        raise RuntimeError(
            "Checkpoint/model LoRA tensors do not match. "
            f"checkpoint={len(saved_lora)}, model={len(model_lora)}"
        )
    critical = {
        name for name, _ in model.named_parameters()
        if name.startswith("captioner.proj") or "lora_" in name
    }
    missing = sorted(critical.intersection(result.missing_keys))
    if missing:
        raise RuntimeError(
            "Checkpoint is missing active ScanQA tensors:\n" + "\n".join(missing)
        )
    model = model.to(device).eval()
    model.captioner.transformer.config.use_cache = False
    model.captioner.transformer.config._attn_implementation = \
        "p2sp_scanqa_diagnostic"
    print(
        f"Loaded {checkpoint_path}; LoRA layers={infer_lora_layers(state_dict)}; "
        f"missing non-critical={len(result.missing_keys)}; "
        f"unexpected={len(result.unexpected_keys)}",
        flush=True,
    )
    return model, config, args


def to_device(sample: dict, device: torch.device) -> dict:
    batch = collate_fn([sample])
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > 0 else 0.0


def compactness_metrics(
    object_ids: list[int], instance_labels: np.ndarray,
    point_to_sp: np.ndarray, num_sp: int,
) -> dict:
    valid = (point_to_sp >= 0) & (point_to_sp < num_sp)
    p2sp = point_to_sp[valid]
    inst = instance_labels[valid]
    sp_sizes = np.bincount(p2sp, minlength=num_sp).astype(np.float64)
    related = np.isin(inst, np.asarray(object_ids, dtype=np.int64) + 1)
    present = [int(obj) for obj in object_ids if bool((inst == obj + 1).any())]
    missing = sorted(set(int(x) for x in object_ids) - set(present))
    target_counts = np.bincount(p2sp[related], minlength=num_sp).astype(np.float64)
    target_points = float(target_counts.sum())
    touched = target_counts > 0
    sorted_mass = np.sort(target_counts[touched])[::-1]

    row = {
        "num_related_objects": len(object_ids),
        "num_present_related_objects": len(present),
        "missing_related_object_ids": ";".join(map(str, missing)),
        "num_scene_superpoints": int(num_sp),
        "num_target_points": int(target_points),
        "num_target_superpoints": int(touched.sum()),
        "target_token_fraction": safe_div(float(touched.sum()), float(num_sp)),
        "expanded_target_mask_precision": safe_div(
            target_points, float(sp_sizes[touched].sum()),
        ),
    }
    cumulative = np.cumsum(sorted_mass)
    for fraction in (0.50, 0.90):
        key = f"num_superpoints_for_{int(fraction * 100)}pct_target_mass"
        row[key] = (
            int(np.searchsorted(cumulative, fraction * target_points) + 1)
            if target_points > 0 else 0
        )
    for k in (1, 4, 8, 16, 32):
        row[f"oracle_target_mass_recall_at_{k}"] = safe_div(
            float(sorted_mass[:k].sum()), target_points,
        )
    if target_points > 0:
        proportions = sorted_mass / target_points
        row["effective_target_superpoints"] = float(
            1.0 / np.square(proportions).sum()
        )
        row["weighted_target_sp_purity"] = float(
            np.sum(target_counts[touched] ** 2 / np.maximum(sp_sizes[touched], 1))
            / target_points
        )
    else:
        row["effective_target_superpoints"] = 0.0
        row["weighted_target_sp_purity"] = 0.0

    per_object_k90 = []
    per_object_effective = []
    for object_id in present:
        mask = inst == object_id + 1
        counts = np.bincount(p2sp[mask], minlength=num_sp).astype(np.float64)
        mass = np.sort(counts[counts > 0])[::-1]
        total = float(mass.sum())
        per_object_k90.append(
            int(np.searchsorted(np.cumsum(mass), 0.9 * total) + 1)
        )
        proportions = mass / total
        per_object_effective.append(float(1.0 / np.square(proportions).sum()))
    row["mean_object_superpoints_for_90pct"] = (
        float(np.mean(per_object_k90)) if per_object_k90 else 0.0
    )
    row["max_object_superpoints_for_90pct"] = (
        int(np.max(per_object_k90)) if per_object_k90 else 0
    )
    row["mean_effective_object_superpoints"] = (
        float(np.mean(per_object_effective)) if per_object_effective else 0.0
    )
    row["target_sp_indices"] = np.flatnonzero(touched)
    return row


def majority_semantic_labels(
    semantic_labels: np.ndarray, point_to_sp: np.ndarray,
    num_sp: int, config: DatasetConfig,
) -> tuple[np.ndarray, np.ndarray]:
    # Wall/floor are not object classes in the ScanNet-18 protocol.  Do not
    # collapse them into ``others``: that would make a semantic probe look
    # artificially strong because structural background dominates the scene.
    mapped = np.asarray([
        config.nyu40id2class.get(int(label), -1) for label in semantic_labels
    ], dtype=np.int64)
    valid = (
        (point_to_sp >= 0) & (point_to_sp < num_sp)
        & (semantic_labels >= 0) & (mapped >= 0)
    )
    table = np.zeros((num_sp, config.num_semcls), dtype=np.int64)
    np.add.at(table, (point_to_sp[valid], mapped[valid]), 1)
    sizes = table.sum(axis=1)
    labels = table.argmax(axis=1)
    labels[sizes == 0] = -1
    return labels, sizes


def answer_nll(
    model: CaptionNet, prefix: torch.Tensor, prefix_mask: torch.Tensor,
    text_start: int, input_ids: torch.Tensor, gradient_mask: torch.Tensor,
    capture_attention: bool,
) -> tuple[float, list[torch.Tensor] | None]:
    text_len = int((prefix_mask[0, text_start:] > 0).sum().item())
    total_len = text_start + text_len
    outputs = model.captioner.transformer(
        inputs_embeds=prefix[:, :total_len].to(model.captioner.dtype),
        attention_mask=prefix_mask[:, :total_len].long(),
        output_attentions=capture_attention,
        use_cache=False,
        logits_to_keep=text_len + 1,
    )
    logits = outputs.logits[:, :text_len]
    token_loss = F.cross_entropy(
        logits.float().permute(0, 2, 1).contiguous(),
        input_ids[:, :text_len], reduction="none",
    )
    mask = gradient_mask[:, :text_len].float()
    nll = float((token_loss * mask).sum() / mask.sum().clamp_min(1))
    return nll, outputs.attentions if capture_attention else None


def causal_model_metrics(
    model: CaptionNet, detector_output: dict, batch: dict,
    target_indices: np.ndarray, seed: int,
) -> dict:
    valid_text_len = int(batch["attention_mask"][0].sum().item())
    input_ids = batch["input_ids"][:, :valid_text_len]
    input_mask = batch["attention_mask"][:, :valid_text_len]
    gradient_mask = batch["gradient_mask"][:, :valid_text_len]
    prefixes, masks, text_starts, num_sps = model.captioner._get_instruction_response(
        detector_output=detector_output,
        inputs=batch,
        box_query=batch.get("box_query"),
        box_qmask=batch.get("box_mask"),
        click_query=batch.get("click_query"),
        click_qmask=batch.get("click_mask"),
        input_ids=input_ids,
        attention_mask=input_mask,
    )
    prefix = prefixes[0]
    prefix_mask = masks[0]
    n_sp = int(num_sps[0].item())
    text_start = int(text_starts[0].item())
    scene_start = text_start - n_sp
    target = torch.as_tensor(target_indices, device=prefix.device, dtype=torch.long)
    target = target[(target >= 0) & (target < n_sp)] + scene_start
    if target.numel() == 0:
        raise RuntimeError("No target L3 token is available for causal diagnosis")
    all_scene = torch.arange(
        scene_start, text_start, device=prefix.device, dtype=torch.long,
    )
    target_local = target - scene_start
    is_target = torch.zeros(n_sp, device=prefix.device, dtype=torch.bool)
    is_target[target_local] = True
    context = all_scene[~is_target]
    context_mean = prefix[:, context].mean(dim=1, keepdim=True)

    baseline, attentions = answer_nll(
        model, prefix, prefix_mask, text_start,
        input_ids, gradient_mask, capture_attention=True,
    )
    target_removed = prefix.clone()
    target_removed[:, target] = context_mean
    nll_target_removed, _ = answer_nll(
        model, target_removed, prefix_mask, text_start,
        input_ids, gradient_mask, capture_attention=False,
    )

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    random_count = min(int(target.numel()), int(context.numel()))
    perm = torch.randperm(int(context.numel()), generator=generator)[:random_count]
    random_indices = context[perm.to(context.device)]
    random_removed = prefix.clone()
    random_removed[:, random_indices] = context_mean
    nll_random_removed, _ = answer_nll(
        model, random_removed, prefix_mask, text_start,
        input_ids, gradient_mask, capture_attention=False,
    )

    all_removed = prefix.clone()
    scene_mean = prefix[:, all_scene].mean(dim=1, keepdim=True)
    all_removed[:, all_scene] = scene_mean
    nll_all_removed, _ = answer_nll(
        model, all_removed, prefix_mask, text_start,
        input_ids, gradient_mask, capture_attention=False,
    )

    layer_shares = []
    for layer_attention in attentions or []:
        if layer_attention is None:
            continue
        row = layer_attention[0, :, -1, scene_start:text_start].float().mean(0)
        scene_mass = row.sum().clamp_min(1e-12)
        layer_shares.append(float(row[is_target].sum() / scene_mass))
    target_fraction = float(is_target.float().mean())
    attention_share = float(np.mean(layer_shares)) if layer_shares else 0.0
    return {
        "answer_nll": baseline,
        "answer_nll_target_replaced": nll_target_removed,
        "answer_nll_random_replaced": nll_random_removed,
        "answer_nll_all_visual_replaced": nll_all_removed,
        "delta_nll_target_replaced": nll_target_removed - baseline,
        "delta_nll_random_replaced": nll_random_removed - baseline,
        "delta_nll_all_visual_replaced": nll_all_removed - baseline,
        "target_specific_nll_delta": (
            nll_target_removed - nll_random_removed
        ),
        "attention_target_share": attention_share,
        "attention_target_token_fraction": target_fraction,
        "attention_target_enrichment": safe_div(
            attention_share, target_fraction,
        ),
        "per_layer_attention_target_share": layer_shares,
    }


def train_linear_probe(
    features: np.ndarray, labels: np.ndarray, weights: np.ndarray,
    scene_ids: np.ndarray, num_classes: int, cli: argparse.Namespace,
    device: torch.device,
) -> dict:
    unique_scenes = np.unique(scene_ids)
    if unique_scenes.size < 4 or cli.probe_epochs <= 0:
        return {"status": "skipped: fewer than four scenes or zero epochs"}
    rng = np.random.default_rng(cli.seed)
    rng.shuffle(unique_scenes)
    split = max(1, int(round(0.8 * unique_scenes.size)))
    split = min(split, unique_scenes.size - 1)
    train_scenes = set(unique_scenes[:split].tolist())
    train_mask = np.asarray([scene in train_scenes for scene in scene_ids])
    valid_mask = ~train_mask

    features = features.astype(np.float32, copy=False)
    mean = features[train_mask].mean(axis=0, keepdims=True)
    std = features[train_mask].std(axis=0, keepdims=True).clip(min=1e-5)
    x_train = torch.from_numpy((features[train_mask] - mean) / std).float()
    y_train = torch.from_numpy(labels[train_mask]).long()
    x_valid = torch.from_numpy((features[valid_mask] - mean) / std).float()
    y_valid = torch.from_numpy(labels[valid_mask]).long()
    w_valid = torch.from_numpy(weights[valid_mask]).float()

    counts = torch.bincount(y_train, minlength=num_classes).float()
    class_weight = counts.sum() / counts.clamp_min(1)
    class_weight = class_weight / class_weight.mean()
    classifier = torch.nn.Linear(features.shape[1], num_classes).to(device)
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=1e-2, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(cli.seed)
    for _ in range(cli.probe_epochs):
        order = torch.randperm(x_train.shape[0], generator=generator)
        for start in range(0, order.numel(), cli.probe_batch_size):
            indices = order[start:start + cli.probe_batch_size]
            logits = classifier(x_train[indices].to(device))
            loss = F.cross_entropy(
                logits, y_train[indices].to(device),
                weight=class_weight.to(device),
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    predictions = []
    classifier.eval()
    with torch.inference_mode():
        for start in range(0, x_valid.shape[0], cli.probe_batch_size):
            predictions.append(
                classifier(x_valid[start:start + cli.probe_batch_size].to(device))
                .argmax(dim=-1).cpu()
            )
    pred = torch.cat(predictions)
    correct = pred.eq(y_valid)
    accuracy = float(correct.float().mean())
    weighted_accuracy = float(
        (correct.float() * w_valid).sum() / w_valid.sum().clamp_min(1)
    )
    recalls = []
    for class_id in range(num_classes):
        mask = y_valid == class_id
        if bool(mask.any()):
            recalls.append(float(correct[mask].float().mean()))
    return {
        "status": "ok",
        "train_scenes": int(len(train_scenes)),
        "validation_scenes": int(unique_scenes.size - len(train_scenes)),
        "train_superpoints": int(train_mask.sum()),
        "validation_superpoints": int(valid_mask.sum()),
        "accuracy": accuracy,
        "point_weighted_accuracy": weighted_accuracy,
        "macro_recall": float(np.mean(recalls)) if recalls else 0.0,
        "chance_accuracy": float(1.0 / num_classes),
    }


def train_regression_probe(
    features: np.ndarray, targets: np.ndarray, scene_ids: np.ndarray,
    cli: argparse.Namespace, device: torch.device,
) -> dict:
    """Scene-disjoint linear decoding of RGB or scene-normalized XYZ."""
    unique_scenes = np.unique(scene_ids)
    if unique_scenes.size < 4 or cli.probe_epochs <= 0:
        return {"status": "skipped: fewer than four scenes or zero epochs"}
    rng = np.random.default_rng(cli.seed)
    rng.shuffle(unique_scenes)
    split = max(1, int(round(0.8 * unique_scenes.size)))
    split = min(split, unique_scenes.size - 1)
    train_scenes = set(unique_scenes[:split].tolist())
    train_mask = np.asarray([scene in train_scenes for scene in scene_ids])
    valid_mask = ~train_mask

    features = features.astype(np.float32, copy=False)
    targets = targets.astype(np.float32, copy=False)
    x_mean = features[train_mask].mean(axis=0, keepdims=True)
    x_std = features[train_mask].std(axis=0, keepdims=True).clip(min=1e-5)
    y_mean = targets[train_mask].mean(axis=0, keepdims=True)
    y_std = targets[train_mask].std(axis=0, keepdims=True).clip(min=1e-5)
    x_train = torch.from_numpy((features[train_mask] - x_mean) / x_std).float()
    y_train = torch.from_numpy((targets[train_mask] - y_mean) / y_std).float()
    x_valid = torch.from_numpy((features[valid_mask] - x_mean) / x_std).float()
    y_valid = torch.from_numpy(targets[valid_mask]).float()

    regressor = torch.nn.Linear(features.shape[1], targets.shape[1]).to(device)
    optimizer = torch.optim.AdamW(regressor.parameters(), lr=1e-2, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(cli.seed)
    for _ in range(cli.probe_epochs):
        order = torch.randperm(x_train.shape[0], generator=generator)
        for start in range(0, order.numel(), cli.probe_batch_size):
            indices = order[start:start + cli.probe_batch_size]
            prediction = regressor(x_train[indices].to(device))
            loss = F.mse_loss(prediction, y_train[indices].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    predictions = []
    regressor.eval()
    with torch.inference_mode():
        for start in range(0, x_valid.shape[0], cli.probe_batch_size):
            pred_norm = regressor(
                x_valid[start:start + cli.probe_batch_size].to(device)
            ).cpu().numpy()
            predictions.append(pred_norm * y_std + y_mean)
    prediction = torch.from_numpy(np.concatenate(predictions, axis=0)).float()
    residual = torch.square(prediction - y_valid).sum(dim=0)
    total = torch.square(y_valid - y_valid.mean(dim=0, keepdim=True)).sum(dim=0)
    r2_per_dim = 1.0 - residual / total.clamp_min(1e-12)
    mae_per_dim = torch.abs(prediction - y_valid).mean(dim=0)
    return {
        "status": "ok",
        "train_scenes": int(len(train_scenes)),
        "validation_scenes": int(unique_scenes.size - len(train_scenes)),
        "train_superpoints": int(train_mask.sum()),
        "validation_superpoints": int(valid_mask.sum()),
        "mean_r2": float(r2_per_dim.mean()),
        "r2_per_dimension": [float(x) for x in r2_per_dim],
        "mean_absolute_error": float(mae_per_dim.mean()),
        "mae_per_dimension": [float(x) for x in mae_per_dim],
    }


def numeric_summary(rows: list[dict], keys: list[str]) -> dict:
    summary = {}
    for key in keys:
        values = np.asarray(
            [row[key] for row in rows if key in row and np.isfinite(row[key])],
            dtype=np.float64,
        )
        if values.size:
            summary[key] = {
                "mean": float(values.mean()),
                "median": float(np.median(values)),
                "p10": float(np.percentile(values, 10)),
                "p90": float(np.percentile(values, 90)),
            }
    return summary


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(values.size, dtype=np.float64)
    return ranks


def correlation(rows: list[dict], key_a: str, key_b: str) -> dict:
    pairs = [(row[key_a], row[key_b]) for row in rows
             if key_a in row and key_b in row
             and np.isfinite(row[key_a]) and np.isfinite(row[key_b])]
    if len(pairs) < 3:
        return {"n": len(pairs), "pearson": 0.0, "spearman": 0.0}
    array = np.asarray(pairs, dtype=np.float64)
    if array[:, 0].std() == 0 or array[:, 1].std() == 0:
        return {"n": len(pairs), "pearson": 0.0, "spearman": 0.0}
    return {
        "n": len(pairs),
        "pearson": float(np.corrcoef(array[:, 0], array[:, 1])[0, 1]),
        "spearman": float(np.corrcoef(
            rankdata(array[:, 0]), rankdata(array[:, 1]),
        )[0, 1]),
    }


def diagnosis(
    structural: dict, raw_probe: dict, projected_probe: dict,
    raw_color_probe: dict, projected_color_probe: dict,
    raw_xyz_probe: dict, projected_xyz_probe: dict, causal: dict,
) -> list[str]:
    findings = []
    k90 = structural.get("num_superpoints_for_90pct_target_mass", {}).get("median")
    recall16 = structural.get("oracle_target_mass_recall_at_16", {}).get("mean")
    purity = structural.get("expanded_target_mask_precision", {}).get("mean")
    if k90 is not None and recall16 is not None:
        if k90 > 16 or recall16 < 0.85:
            findings.append(
                "GT-related evidence is highly fragmented at L3; a small evidence "
                "budget cannot recover most target points."
            )
        else:
            findings.append(
                "GT-related evidence is compact enough for a 16-token oracle budget; "
                "fragmentation alone is unlikely to explain the ScanQA gap."
            )
    if purity is not None and purity < 0.70:
        findings.append(
            "Target-touching L3 tokens contain substantial non-target leakage."
        )
    if raw_probe.get("status") == "ok":
        if raw_probe.get("point_weighted_accuracy", 0.0) < 0.65:
            findings.append(
                "Frozen L3 features have weak linearly decodable semantic content; "
                "the representation itself is a likely bottleneck."
            )
        else:
            findings.append(
                "Frozen L3 features retain strong semantic-class information."
            )
    if raw_probe.get("status") == "ok" and projected_probe.get("status") == "ok":
        raw_acc = raw_probe.get("point_weighted_accuracy", 0.0)
        projected_acc = projected_probe.get("point_weighted_accuracy", 0.0)
        if projected_acc + 0.10 < raw_acc:
            findings.append(
                "Semantic decodability drops substantially after the scene projector; "
                "the 128-to-2048 projection/alignment is a likely bottleneck."
            )
    if raw_color_probe.get("status") == "ok" \
            and projected_color_probe.get("status") == "ok":
        raw_r2 = raw_color_probe.get("mean_r2", 0.0)
        projected_r2 = projected_color_probe.get("mean_r2", 0.0)
        if raw_r2 < 0.30:
            findings.append(
                "Raw L3 features weakly encode mean RGB, which can directly hurt "
                "ScanQA color questions."
            )
        elif projected_r2 + 0.15 < raw_r2:
            findings.append(
                "Mean-RGB decodability drops after projection into Qwen space."
            )
    if raw_xyz_probe.get("status") == "ok" \
            and projected_xyz_probe.get("status") == "ok":
        raw_r2 = raw_xyz_probe.get("mean_r2", 0.0)
        projected_r2 = projected_xyz_probe.get("mean_r2", 0.0)
        if raw_r2 < 0.30:
            findings.append(
                "Raw L3 features weakly encode scene-relative position; no explicit "
                "XYZ reaches the LLM, so spatial-relation questions are at risk."
            )
        elif projected_r2 + 0.15 < raw_r2:
            findings.append(
                "Scene-relative position is decodable before projection but is "
                "substantially weakened in the Qwen-space scene tokens."
            )
    visual_delta = causal.get("delta_nll_all_visual_replaced", {}).get("mean")
    specific_delta = causal.get("target_specific_nll_delta", {}).get("mean")
    enrichment = causal.get("attention_target_enrichment", {}).get("mean")
    if visual_delta is not None:
        if visual_delta <= 0.01:
            findings.append(
                "Replacing all visual tokens barely changes answer NLL: the trained "
                "model is largely language-biased or fails to use the 3D prefix."
            )
        elif specific_delta is not None and specific_delta <= 0.01:
            findings.append(
                "The model uses some visual information but is not specifically "
                "sensitive to GT-related L3 tokens; cross-modal retrieval/fusion is "
                "the likely bottleneck."
            )
        else:
            findings.append(
                "Removing GT-related L3 tokens hurts more than a matched random "
                "removal, so the trained model causally uses relevant evidence."
            )
    if enrichment is not None and enrichment <= 1.1:
        findings.append(
            "Answer-token attention is not enriched on GT-related superpoints."
        )
    return findings


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = []
    for row in rows:
        for key in row:
            if key not in keys and key != "target_sp_indices" \
                    and key != "per_layer_attention_target_share":
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    cli = parse_args()
    if cli.projected_probe_tokens_per_scene < 1:
        raise ValueError("--projected_probe_tokens_per_scene must be >= 1")
    random.seed(cli.seed)
    np.random.seed(cli.seed)
    torch.manual_seed(cli.seed)
    if cli.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    device = torch.device(cli.device)
    model, config, model_args = load_model(cli, device)
    dataset = Dataset(
        model_args, config, split_set="val",
        use_color=True, use_normal=False, use_multiview=False,
        use_height=False, augment=False,
    )

    by_scene = defaultdict(list)
    for index, annotation in enumerate(dataset.annotations):
        by_scene[annotation["scene_id"]].append(index)
    scene_ids = sorted(by_scene)
    if cli.max_scenes > 0:
        scene_ids = scene_ids[:cli.max_scenes]
    selected_questions = [idx for scene in scene_ids for idx in by_scene[scene]]
    rng = np.random.default_rng(cli.seed)
    if 0 < cli.max_model_samples < len(selected_questions):
        causal_indices = set(
            rng.choice(
                selected_questions, size=cli.max_model_samples, replace=False,
            ).tolist()
        )
    else:
        causal_indices = set(selected_questions)

    output_dir = Path(cli.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    question_rows = []
    probe_features = []
    probe_labels = []
    probe_weights = []
    probe_scenes = []
    projected_probe_features = []
    matched_raw_probe_features = []
    projected_probe_labels = []
    projected_probe_weights = []
    projected_probe_xyz = []
    projected_probe_rgb = []
    projected_probe_scenes = []
    with torch.inference_mode():
        for scene_order, scene_id in enumerate(scene_ids, 1):
            first_index = by_scene[scene_id][0]
            scene_batch = to_device(dataset[first_index], device)
            detector_output = model.detector(scene_batch, is_eval=True)
            num_sp = int(detector_output["enc_mask"][0].sum().item())
            point_to_sp = detector_output["point_to_sp"][0].detach().cpu().numpy()
            instance_labels = scene_batch["instance_labels"][0].detach().cpu().numpy()
            semantic_labels = scene_batch["semantic_labels"][0].detach().cpu().numpy()
            valid_points = instance_labels >= 0
            instance_labels = instance_labels[valid_points]
            semantic_labels = semantic_labels[valid_points]
            if point_to_sp.shape[0] != instance_labels.shape[0]:
                raise RuntimeError(
                    f"{scene_id}: point_to_sp={point_to_sp.shape[0]} but "
                    f"valid labels={instance_labels.shape[0]}"
                )

            labels, sizes = majority_semantic_labels(
                semantic_labels, point_to_sp, num_sp, config,
            )
            valid_sp = labels >= 0
            features = detector_output["enc_features"][0, :, :num_sp] \
                .transpose(0, 1).detach().float().cpu().numpy()
            probe_features.append(features[valid_sp])
            probe_labels.append(labels[valid_sp])
            probe_weights.append(sizes[valid_sp].astype(np.float32))
            probe_scenes.extend([scene_id] * int(valid_sp.sum()))

            # Probe the representation that actually reaches Qwen as well as
            # raw 128-D SPT features.  Sampling bounds the 2048-D host memory.
            valid_ids = np.flatnonzero(valid_sp)
            scene_rng = np.random.default_rng(cli.seed + scene_order)
            sample_count = min(
                cli.projected_probe_tokens_per_scene, valid_ids.size,
            )
            sampled_ids = (
                scene_rng.choice(valid_ids, size=sample_count, replace=False)
                if sample_count < valid_ids.size else valid_ids
            )
            raw_tensor = detector_output["enc_features"] \
                .permute(0, 2, 1)[:, :num_sp]
            projected = model.captioner._project_enc_tokens(raw_tensor)[0]
            sampled_tensor = torch.as_tensor(
                sampled_ids, device=projected.device, dtype=torch.long,
            )
            projected_probe_features.append(
                projected[sampled_tensor].detach().float().cpu().numpy().astype(np.float16)
            )
            matched_raw_probe_features.append(features[sampled_ids].astype(np.float32))
            projected_probe_labels.append(labels[sampled_ids])
            projected_probe_weights.append(sizes[sampled_ids].astype(np.float32))
            projected_probe_scenes.extend([scene_id] * int(sampled_ids.size))

            sp_xyz = detector_output["enc_xyz"][0, :num_sp] \
                .detach().float().cpu().numpy()
            xyz_min = sp_xyz.min(axis=0, keepdims=True)
            xyz_scale = (sp_xyz.max(axis=0, keepdims=True) - xyz_min).clip(min=1e-5)
            projected_probe_xyz.append((sp_xyz[sampled_ids] - xyz_min) / xyz_scale)
            point_cloud = scene_batch["point_clouds"][0].detach().cpu().numpy()[valid_points]
            rgb_sum = np.zeros((num_sp, 3), dtype=np.float64)
            rgb_count = np.zeros(num_sp, dtype=np.float64)
            mapped_points = (point_to_sp >= 0) & (point_to_sp < num_sp)
            np.add.at(
                rgb_sum, point_to_sp[mapped_points],
                point_cloud[mapped_points, 3:6],
            )
            np.add.at(rgb_count, point_to_sp[mapped_points], 1)
            mean_rgb = rgb_sum / np.maximum(rgb_count[:, None], 1)
            projected_probe_rgb.append(mean_rgb[sampled_ids].astype(np.float32))

            minimal_output = {
                "enc_features": detector_output["enc_features"],
                "enc_mask": detector_output["enc_mask"],
                "point_to_sp": detector_output["point_to_sp"],
            }
            for question_index in by_scene[scene_id]:
                annotation = dataset.annotations[question_index]
                row = {
                    "sample_idx": question_index,
                    "scene_id": scene_id,
                    "question": annotation["question"],
                    "answers": " | ".join(annotation["answers"]),
                }
                metrics = compactness_metrics(
                    [int(x) for x in annotation["object_ids"]],
                    instance_labels, point_to_sp, num_sp,
                )
                row.update(metrics)
                if question_index in causal_indices and metrics["num_target_points"] > 0:
                    question_batch = to_device(dataset[question_index], device)
                    row.update(causal_model_metrics(
                        model, minimal_output, question_batch,
                        metrics["target_sp_indices"],
                        seed=cli.seed + question_index,
                    ))
                question_rows.append(row)

            print(
                f"[{scene_order}/{len(scene_ids)}] {scene_id}: "
                f"L3={num_sp}, questions={len(by_scene[scene_id])}",
                flush=True,
            )
            del scene_batch, detector_output, minimal_output
            if device.type == "cuda":
                torch.cuda.empty_cache()

    raw_probe = train_linear_probe(
        np.concatenate(probe_features, axis=0),
        np.concatenate(probe_labels, axis=0),
        np.concatenate(probe_weights, axis=0),
        np.asarray(probe_scenes), config.num_semcls, cli, device,
    )
    projected_features = np.concatenate(projected_probe_features, axis=0)
    matched_raw_features = np.concatenate(matched_raw_probe_features, axis=0)
    projected_labels = np.concatenate(projected_probe_labels, axis=0)
    projected_weights = np.concatenate(projected_probe_weights, axis=0)
    projected_scenes = np.asarray(projected_probe_scenes)
    projected_probe = train_linear_probe(
        projected_features, projected_labels, projected_weights,
        projected_scenes, config.num_semcls, cli, device,
    )
    matched_raw_probe = train_linear_probe(
        matched_raw_features, projected_labels, projected_weights,
        projected_scenes, config.num_semcls, cli, device,
    )
    rgb_targets = np.concatenate(projected_probe_rgb, axis=0)
    xyz_targets = np.concatenate(projected_probe_xyz, axis=0)
    raw_color_probe = train_regression_probe(
        matched_raw_features, rgb_targets, projected_scenes, cli, device,
    )
    projected_color_probe = train_regression_probe(
        projected_features, rgb_targets,
        projected_scenes, cli, device,
    )
    raw_xyz_probe = train_regression_probe(
        matched_raw_features, xyz_targets, projected_scenes, cli, device,
    )
    projected_xyz_probe = train_regression_probe(
        projected_features, xyz_targets,
        projected_scenes, cli, device,
    )
    structural_keys = [
        "num_scene_superpoints", "num_related_objects", "num_target_superpoints",
        "target_token_fraction", "expanded_target_mask_precision",
        "weighted_target_sp_purity", "num_superpoints_for_50pct_target_mass",
        "num_superpoints_for_90pct_target_mass", "effective_target_superpoints",
        "mean_object_superpoints_for_90pct", "max_object_superpoints_for_90pct",
        "mean_effective_object_superpoints",
        "oracle_target_mass_recall_at_1", "oracle_target_mass_recall_at_4",
        "oracle_target_mass_recall_at_8", "oracle_target_mass_recall_at_16",
        "oracle_target_mass_recall_at_32",
    ]
    causal_keys = [
        "answer_nll", "delta_nll_target_replaced",
        "delta_nll_random_replaced", "delta_nll_all_visual_replaced",
        "target_specific_nll_delta", "attention_target_share",
        "attention_target_token_fraction", "attention_target_enrichment",
    ]
    structural_summary = numeric_summary(question_rows, structural_keys)
    causal_summary = numeric_summary(question_rows, causal_keys)
    correlations = {
        "fragmentation_vs_answer_nll": correlation(
            question_rows, "num_superpoints_for_90pct_target_mass", "answer_nll",
        ),
        "purity_vs_answer_nll": correlation(
            question_rows, "expanded_target_mask_precision", "answer_nll",
        ),
        "fragmentation_vs_target_specific_use": correlation(
            question_rows, "num_superpoints_for_90pct_target_mass",
            "target_specific_nll_delta",
        ),
    }
    summary = {
        "protocol": {
            "split": "ScanQA validation",
            "checkpoint": str(Path(cli.checkpoint).expanduser()),
            "scenes": len(scene_ids),
            "questions": len(question_rows),
            "causal_model_questions": sum("answer_nll" in row for row in question_rows),
            "gt_usage": (
                "ScanQA object_ids and ScanNet instance labels are used only to "
                "identify diagnostic evidence; these are oracle analyses."
            ),
        },
        "structural_evidence": structural_summary,
        "raw_l3_semantic_probe_all_tokens": raw_probe,
        "raw_l3_semantic_probe_matched_subset": matched_raw_probe,
        "projected_token_semantic_probe": projected_probe,
        "raw_l3_color_probe": raw_color_probe,
        "projected_token_color_probe": projected_color_probe,
        "raw_l3_relative_xyz_probe": raw_xyz_probe,
        "projected_token_relative_xyz_probe": projected_xyz_probe,
        "causal_model_use": causal_summary,
        "correlations": correlations,
    }
    summary["diagnosis"] = diagnosis(
        structural_summary, matched_raw_probe, projected_probe,
        raw_color_probe, projected_color_probe,
        raw_xyz_probe, projected_xyz_probe, causal_summary,
    )
    write_csv(output_dir / "per_question.csv", question_rows)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)
    print("\n=== ScanQA superpoint diagnosis ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Results written to: {output_dir}")


if __name__ == "__main__":
    main()
