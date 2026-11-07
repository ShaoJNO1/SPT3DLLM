#!/usr/bin/env python3
"""Training-free diagnosis of why all scene SP tokens may underperform 50% SPs.

The same checkpoint and target are evaluated under four controlled inputs:
  full:               all scene SPs;
  half_random:        a deterministic random half;
  half_nearest:       mask-and-box-hit SPs, then nearest SPs up to half;
  half_nearest_masked:same physical sequence as full, but removed SPs are masked.

The script compares teacher-forced caption NLL, last-answer-token attention and
generation metrics. It does not modify or retrain the model.
"""

import argparse
import csv
import json
import os
import random
import re
import sys
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from datasets.data_config import DatasetConfig
from datasets.dloader import collate_fn
from datasets.unified_densecap_scanrefer import Dataset
from eval_utils.evaluate_densecap import score_captions
from libs.box_util import flip_axis_to_depth_tensor, in_hull
from main import build_args_parser
from models.p2sp.model_general import CaptionNet


CHECKPOINT = Path(
    "ckpts/"
    "ablation_EF_Qwen2.5-3B_VPFirst_targetSP8_attn01_sem01/"
    "p2sp_scanrefer/checkpoint.pth"
)
VOCAB = "Qwen/Qwen2.5-3B-Instruct"
EZSP_PARTITION = Path(
    "ckpts/preprocessing_ckpt/"
    "panoptic_weights/ezsp_partition.pth"
)
EZSP_SEMANTIC = Path(
    "ckpts/preprocessing_ckpt/"
    "panoptic_weights/ezsp_panoptic.pth"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Controlled full-SP versus half-SP ScanRefer diagnosis",
    )
    parser.add_argument("--checkpoint", default=str(CHECKPOINT))
    parser.add_argument("--vocab", default=VOCAB)
    parser.add_argument("--output_dir", default="outputs/full_vs_half_sp")
    parser.add_argument("--num_objects", type=int, default=128)
    parser.add_argument("--num_generate", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--use_normal", action="store_true", default=True)
    parser.add_argument("--no_normal", action="store_true")
    parser.add_argument("--no_height", action="store_true")
    return parser.parse_args()


def make_model_args(cli):
    args = build_args_parser().parse_args([])
    args.use_color = True
    args.use_normal = bool(getattr(cli, "use_normal", True)) and not bool(
        getattr(cli, "no_normal", False)
    )
    args.use_height = not bool(getattr(cli, "no_height", False))
    args.no_height = not args.use_height
    args.detector = "p2sp"
    args.captioner = "p2sp"
    args.freeze_detector = True
    args.freeze_llm = False
    args.lora_enable = True
    args.attn_match_weight = 0.1
    args.max_des_len = 128
    args.max_prompts = 1
    args.use_beam_search = True
    args.dataset = "unified_densecap_scanrefer"
    args.vocab = getattr(cli, "vocab", VOCAB)
    args.ezsp_partition_ckpt = str(EZSP_PARTITION)
    args.ezsp_semantic_ckpt = str(EZSP_SEMANTIC)
    args.checkpoint_dir = str(Path(cli.checkpoint).parent)
    return args


def choose_unique_targets(dataset, count):
    unique = []
    seen = set()
    for idx, item in enumerate(dataset.scanrefer):
        key = (item["scene_id"], int(item["object_id"]))
        if key not in seen:
            seen.add(key)
            unique.append(idx)
    count = min(max(int(count), 1), len(unique))
    positions = np.linspace(0, len(unique) - 1, count, dtype=np.int64)
    return [unique[int(position)] for position in positions]


def unwrap_state_dict(checkpoint):
    obj = checkpoint
    for _ in range(4):
        if not isinstance(obj, dict):
            break
        tensors = {
            str(key): value for key, value in obj.items()
            if torch.is_tensor(value)
        }
        if tensors:
            if all(key.startswith("module.") for key in tensors):
                tensors = {key[7:]: value for key, value in tensors.items()}
            return tensors
        nested = None
        for key in ("model", "state_dict", "module", "model_state_dict"):
            if key in obj and isinstance(obj[key], dict):
                nested = obj[key]
                break
        if nested is None:
            break
        obj = nested
    raise RuntimeError("Could not find a tensor state_dict in the checkpoint.")


def checkpoint_lora_layer_ids(state_dict):
    layer_ids = set()
    for key in state_dict:
        if "lora_" not in key:
            continue
        match = re.search(r"\.layers\.(\d+)\.", key)
        if match:
            layer_ids.add(int(match.group(1)))
    return sorted(layer_ids)


def historical_knn_vp(captioner, detector_output, inputs):
    """57.3 VP: nearest-16 point features + RGB + XYZ through vp_proj."""
    point_feats = detector_output.get("point_feats")
    if point_feats is None or getattr(captioner, "vp_proj", None) is None:
        return None
    n_sp = int(detector_output["enc_mask"][0].sum().item())
    point_to_sp = detector_output["point_to_sp"][0]
    n_pts = min(
        point_to_sp.shape[0], inputs["instance_labels"].shape[1],
        point_feats.shape[0],
    )
    p2sp = point_to_sp[:n_pts]
    valid = (p2sp >= 0) & (p2sp < n_sp)
    proposal_mask = inputs.get("proposal_mask")
    if proposal_mask is not None:
        target_mask = proposal_mask[0, :n_pts].bool() & valid
    else:
        object_id = int(inputs["target_obj_id"][0].reshape(-1)[0].item())
        target_mask = inputs["instance_labels"][0, :n_pts].eq(object_id + 1) & valid
    xyz = inputs["point_clouds"][0, :n_pts, :3]
    box_query = inputs["box_query"][0, 0]
    click_query = inputs["click_query"][0, 0]
    box_ok = (
        bool(box_query.abs().sum() > 0)
        and bool(inputs["box_mask"][0, 0] > 0)
    )
    click_ok = (
        not box_ok
        and bool(click_query.abs().sum() > 0)
        and bool(inputs["click_mask"][0, 0] > 0)
    )
    corners = None
    if box_ok:
        corners = flip_axis_to_depth_tensor(
            box_query.unsqueeze(0).unsqueeze(0)
        )[0, 0]
        center = corners.mean(dim=0)
    elif click_ok:
        center = click_query
        object_id = int(inputs["target_obj_id"][0].reshape(-1)[0].item())
        gt_ids = inputs["gt_object_ids"][0].reshape(-1)
        present = inputs["gt_box_present"][0].reshape(-1) > 0.5
        slot = (gt_ids == object_id) & present
        if bool(slot.any()):
            corners = flip_axis_to_depth_tensor(
                inputs["gt_box_corners"][0].reshape(-1, 8, 3)[slot][:1]
            )[0]
    else:
        center = xyz[target_mask].mean(dim=0) if bool(target_mask.any()) else xyz.mean(dim=0)

    in_box = torch.ones(n_pts, device=xyz.device, dtype=torch.bool)
    if corners is not None:
        box_min, box_max = corners.min(0).values, corners.max(0).values
        try:
            in_box = torch.as_tensor(
                in_hull(
                    xyz.detach().cpu().numpy(),
                    corners.detach().cpu().numpy(),
                ),
                device=xyz.device,
                dtype=torch.bool,
            )
        except Exception:
            in_box = ((xyz >= box_min) & (xyz <= box_max)).all(dim=-1)

    if box_ok:
        candidates = target_mask & in_box & valid
    elif click_ok:
        click_sp = int(p2sp[(xyz - center).pow(2).sum(-1).argmin()].item())
        candidates = target_mask & in_box & valid & p2sp.eq(click_sp)
        if not bool(candidates.any()):
            candidates = target_mask & in_box & valid
        if not bool(candidates.any()):
            candidates = target_mask & valid
    else:
        candidates = target_mask & valid
    candidate_idx = torch.where(candidates)[0]
    k = min(int(getattr(captioner, "obj_k", 16)), int(candidate_idx.numel()))
    if k <= 0:
        return None
    distance = (xyz[candidate_idx] - center.unsqueeze(0)).pow(2).sum(-1)
    selected = candidate_idx[distance.topk(k, largest=False).indices]
    rgb = (
        inputs["point_clouds"][0, :n_pts, 3:6]
        if inputs["point_clouds"].shape[-1] >= 6
        else xyz.new_zeros(n_pts, 3)
    )
    xyz_min, xyz_max = xyz.min(0).values, xyz.max(0).values
    xyz_norm = (xyz - xyz_min) / (xyz_max - xyz_min).clamp_min(1e-6)
    point_feature = point_feats[0, selected].to(captioner.dtype)
    feature_dim = captioner.encoder_hidden_size
    if point_feature.shape[-1] < feature_dim:
        point_feature = torch.cat((
            point_feature,
            point_feature.new_zeros(
                point_feature.shape[0], feature_dim - point_feature.shape[-1],
            ),
        ), dim=-1)
    elif point_feature.shape[-1] > feature_dim:
        point_feature = point_feature[:, :feature_dim]
    vp_input = torch.cat((
        point_feature,
        rgb[selected].to(captioner.dtype),
        xyz_norm[selected].to(captioner.dtype),
    ), dim=-1).mean(dim=0).view(1, 1, -1)
    return captioner.vp_proj(vp_input)


def attach_historical_vp(captioner):
    original = captioner._get_instruction_response

    def wrapped(detector_output, inputs, **kwargs):
        prefix_list, mask_list, text_start, num_sp, obj_p = original(
            detector_output, inputs, **kwargs,
        )
        vp = historical_knn_vp(captioner, detector_output, inputs)
        if vp is None:
            return prefix_list, mask_list, text_start, num_sp, obj_p
        for idx, prefix in enumerate(prefix_list):
            n_tokens = int(num_sp[idx].item())
            start = int(text_start[idx].item())
            prompt_len = start - n_tokens
            if prompt_len > 0:
                prefix = prefix.clone()
                prefix[:, :1] = vp.to(prefix.dtype)
                prefix_list[idx] = prefix
            else:
                prefix_list[idx] = torch.cat((vp.to(prefix.dtype), prefix), dim=1)
                mask_list[idx] = torch.cat((
                    torch.ones(
                        1, 1, device=prefix.device, dtype=mask_list[idx].dtype,
                    ),
                    mask_list[idx],
                ), dim=1)
                text_start[idx] = start + 1
        return prefix_list, mask_list, text_start, num_sp, obj_p

    captioner._get_instruction_response = wrapped


def load_model(checkpoint_path, args, dataset_config, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = unwrap_state_dict(checkpoint)
    lora_layers = checkpoint_lora_layer_ids(state_dict)
    ckpt_lora = [name for name in state_dict if "lora_" in name]
    sample_keys = list(state_dict.keys())[:12]
    print(
        f"[load] tensors={len(state_dict)} lora={len(ckpt_lora)} "
        f"vp_proj={sum(name.startswith('captioner.vp_proj.') for name in state_dict)} "
        f"layers={lora_layers}",
        flush=True,
    )
    if not ckpt_lora:
        raise RuntimeError(
            "Checkpoint has no LoRA tensors. The previous run loaded the "
            "base LLM only (CIDEr ~0). Sample keys:\n"
            + "\n".join(sample_keys)
        )

    from peft import LoraConfig, get_peft_model

    args.lora_enable = False
    model = CaptionNet(args, dataset_config)
    args.lora_enable = True
    captioner = model.captioner
    if any(name.startswith("captioner.vp_proj.") for name in state_dict):
        captioner.obj_k = 16
        captioner.vp_proj = nn.Sequential(
            nn.Linear(
                captioner.encoder_hidden_size + 6,
                captioner.n_embd // 4,
            ),
            nn.GELU(),
            nn.Linear(captioner.n_embd // 4, captioner.n_embd),
        )
        attach_historical_vp(captioner)
        print("[load] attached historical vp_proj (KNN obj_k=16)", flush=True)

    captioner.lora_layers = lora_layers
    captioner.attn_layers = list(range(
        int(captioner.transformer.config.num_hidden_layers)
    ))
    captioner.transformer = get_peft_model(
        captioner.transformer,
        LoraConfig(
            r=32,
            lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj"],
            layers_to_transform=lora_layers,
            lora_dropout=0,
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    result = model.load_state_dict(state_dict, strict=False)
    model_lora = {name for name, _ in model.named_parameters() if "lora_" in name}
    missing_lora = sorted(model_lora.intersection(result.missing_keys))
    loaded = sorted(name for name in ckpt_lora if name in model_lora)
    print(
        f"[load] loaded {len(loaded)}/{len(ckpt_lora)} LoRA tensors from checkpoint",
        flush=True,
    )
    if missing_lora:
        raise RuntimeError(
            "Checkpoint does not match the rebuilt LoRA layout:\n"
            + "\n".join(missing_lora[:20])
        )
    missing_vp = [
        name for name in result.missing_keys if name.startswith("captioner.vp_proj.")
    ]
    if missing_vp:
        raise RuntimeError(
            "Checkpoint does not match the historical VP projector:\n"
            + "\n".join(missing_vp)
        )
    model = model.to(device).eval()
    captioner.transformer.config.use_cache = False
    captioner.transformer.config._attn_implementation = "eager"
    return model


def select_half(n_sp, target_weight, sp_xyz, box_center, seed):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    permutation = torch.randperm(n_sp, generator=generator).to(target_weight.device)
    half = max(1, int(n_sp * 0.5))
    random_keep = permutation[:half].sort().values

    protected = torch.nonzero(target_weight > 0, as_tuple=True)[0]
    distance_order = torch.argsort(
        (sp_xyz[:n_sp].float() - box_center.float()).pow(2).sum(dim=-1)
    )
    if protected.numel() >= half:
        nearest_keep = protected
    else:
        is_protected = torch.zeros(n_sp, device=sp_xyz.device, dtype=torch.bool)
        is_protected[protected] = True
        nearest_context = distance_order[~is_protected[distance_order]]
        need = min(half - int(protected.numel()), int(nearest_context.numel()))
        nearest_keep = torch.cat((protected, nearest_context[:need]))
    return random_keep.sort().values, nearest_keep.sort().values


def make_variants(prefix, prefix_mask, text_start, n_sp, target_weight,
                  random_keep, nearest_keep):
    prompt_len = text_start - n_sp
    prompt = prefix[:, :prompt_len]
    scene = prefix[:, prompt_len:text_start]
    text = prefix[:, text_start:]
    text_mask = prefix_mask[:, text_start:]

    variants = {}
    full_scene_mask = torch.ones(1, n_sp, device=prefix.device, dtype=torch.long)
    variants["full"] = {
        "prefix": prefix,
        "mask": prefix_mask.long(),
        "text_start": text_start,
        "target_weight": target_weight,
        "scene_ids": torch.arange(n_sp, device=prefix.device),
        "diagnostic_removed": ~torch.isin(
            torch.arange(n_sp, device=prefix.device), nearest_keep,
        ),
    }
    for name, keep in (("half_random", random_keep), ("half_nearest", nearest_keep)):
        variants[name] = {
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

    scene_mask = torch.zeros_like(full_scene_mask)
    scene_mask[:, nearest_keep] = 1
    variants["half_nearest_masked"] = {
        "prefix": prefix,
        "mask": torch.cat((
            torch.ones(1, prompt_len, device=prefix.device, dtype=torch.long),
            scene_mask,
            text_mask.long(),
        ), dim=1),
        "text_start": text_start,
        "target_weight": target_weight,
        "scene_ids": torch.arange(n_sp, device=prefix.device),
        "active_scene": scene_mask[0].bool(),
    }
    return variants


def attention_metrics(row, variant, prompt_len, gradient_mask):
    text_start = variant["text_start"]
    scene = row[prompt_len:text_start].float()
    active = variant.get(
        "active_scene",
        torch.ones(scene.numel(), device=scene.device, dtype=torch.bool),
    )
    target = variant["target_weight"] > 0
    active_target = active & target
    active_context = active & ~target
    scene_mass = scene[active].sum()
    target_mass = scene[active_target].sum()
    context_mass = scene[active_context].sum()
    q = scene[active] / scene_mass.clamp_min(1e-12)
    entropy = -(q * q.clamp_min(1e-12).log()).sum()
    text = row[text_start:text_start + gradient_mask.numel()].float()
    answer = gradient_mask > 0
    metrics = {
        "visual_mass": float(row[:text_start].sum()),
        "prompt_mass": float(row[:prompt_len].sum()),
        "scene_mass": float(scene_mass),
        "target_mass": float(target_mass),
        "context_mass": float(context_mass),
        "target_share": float(target_mass / scene_mass.clamp_min(1e-12)),
        "scene_entropy": float(entropy),
        "scene_effective_tokens": float(entropy.exp()),
        "instruction_mass": float(text[~answer].sum()),
        "answer_mass": float(text[answer].sum()),
    }
    removed = variant.get("diagnostic_removed")
    if removed is not None:
        metrics["removed_scene_mass"] = float(scene[removed].sum())
        metrics["removed_context_mass"] = float(
            scene[removed & ~target].sum()
        )
    return metrics


def teacher_forced(model, variant, input_ids, gradient_mask, answer_last,
                   prompt_len, output_attentions):
    captioner = model.captioner
    outputs = captioner.transformer(
        inputs_embeds=variant["prefix"].to(captioner.dtype),
        attention_mask=variant["mask"],
        output_attentions=output_attentions,
        use_cache=False,
        return_dict=True,
    )
    text_start = variant["text_start"]
    text_len = int(input_ids.shape[1])
    logits = outputs.logits[:, text_start - 1:text_start - 1 + text_len]
    token_loss = F.cross_entropy(
        logits.float().permute(0, 2, 1).contiguous(),
        input_ids,
        reduction="none",
    )
    nll = (token_loss * gradient_mask).sum() / gradient_mask.sum().clamp_min(1)
    metrics = {"nll": float(nll), "perplexity": float(nll.exp())}

    if output_attentions and outputs.attentions is not None:
        rows = []
        for layer_idx in captioner.attn_layers:
            if layer_idx < len(outputs.attentions):
                rows.append(
                    outputs.attentions[layer_idx][
                        0, :, text_start + answer_last
                    ].mean(0).float()
                )
        if rows:
            row = torch.stack(rows).mean(0)
            metrics.update(attention_metrics(
                row, variant, prompt_len, gradient_mask[0],
            ))
    del outputs
    return metrics


def generate_caption(model, variant, max_new_tokens=48):
    captioner = model.captioner
    valid = variant["mask"].bool().any(dim=0)
    last = int(torch.nonzero(valid, as_tuple=True)[0][-1].item()) + 1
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
    return captioner.tokenizer.decode(
        generated, skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ).strip()


def safe_corr(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 3 or x.std() < 1e-12 or y.std() < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def main():
    cli = parse_args()
    checkpoint = Path(cli.checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for SPT and Qwen attention extraction.")

    output_dir = Path(cli.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(cli.seed)
    np.random.seed(cli.seed)
    torch.manual_seed(cli.seed)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")

    args = make_model_args(cli)
    dataset_config = DatasetConfig(args)
    print("[1/4] Building target-level ScanRefer validation data...", flush=True)
    dataset = Dataset(
        args, dataset_config, split_set="val", use_color=True,
        use_normal=True, use_multiview=False, use_height=True, augment=False,
    )
    # Reuse the dataset's training branch only to build a target-specific GT
    # prompt/response from validation annotations. Geometry remains val/no-augment.
    dataset.annotations = dataset.scanrefer
    dataset._tag_dataset(dataset.annotations, "densecap")
    dataset.split = "train"
    selected = choose_unique_targets(dataset, cli.num_objects)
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

    print("[2/4] Loading checkpoint...", flush=True)
    model = load_model(checkpoint, args, dataset_config, device)
    conditions = ("full", "half_random", "half_nearest", "half_nearest_masked")
    rows = []
    generated = {condition: OrderedDict() for condition in conditions}
    corpus = OrderedDict()

    print("[3/4] Running controlled interventions...", flush=True)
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
            mask_only_weight = obj_p[0, :n_sp].float()

            # Historical 57-point rule: protect every SP containing at least
            # one point in (target instance mask ∩ GT box), then supplement
            # by SP-centre distance to the GT-box centre until reaching 50%.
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
            if slot.numel() == 0:
                print(
                    f"[{order}/{len(selected)}] skip {annotation['scene_id']}|"
                    f"{annotation['object_id']}: GT box not found",
                    flush=True,
                )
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
            if prompt_len <= 0 or float(target_weight.sum()) <= 0:
                print(
                    f"[{order}/{len(selected)}] skip {annotation['scene_id']}|"
                    f"{annotation['object_id']}: no mask-and-box SP intersection",
                    flush=True,
                )
                continue
            random_keep, nearest_keep = select_half(
                n_sp, target_weight, detector_output["enc_xyz"][0, :n_sp],
                box_center, seed,
            )
            variants = make_variants(
                prefix_list[0], mask_list[0], text_start, n_sp,
                target_weight, random_keep, nearest_keep,
            )

            row = {
                "sample_idx": sample_idx,
                "scene_id": annotation["scene_id"],
                "object_id": int(annotation["object_id"]),
                "object_name": annotation["object_name"],
                "num_sp": n_sp,
                "num_target_sp": int((target_weight > 0).sum()),
                "num_mask_only_target_sp": int((mask_only_weight > 0).sum()),
                "random_target_point_coverage": float(
                    target_weight[random_keep].sum() / target_weight.sum().clamp_min(1)
                ),
                "nearest_half_target_point_coverage": float(
                    target_weight[nearest_keep].sum() / target_weight.sum().clamp_min(1)
                ),
                "nearest_half_actual_ratio": float(nearest_keep.numel() / n_sp),
            }
            for condition in conditions:
                metrics = teacher_forced(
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

            full_scene = variants["full"]["prefix"][:, prompt_len:text_start].float()
            vp = variants["full"]["prefix"][:, 0].float()
            similarity = F.cosine_similarity(full_scene[0], vp[0].unsqueeze(0), dim=-1)
            target_mask = target_weight > 0
            removed = torch.ones(n_sp, device=device, dtype=torch.bool)
            removed[nearest_keep] = False
            row["target_vp_cosine"] = float(similarity[target_mask].mean())
            row["context_vp_cosine"] = float(similarity[~target_mask].mean())
            row["removed_context_vp_cosine"] = float(
                similarity[removed & ~target_mask].mean()
            )
            row["full_minus_nearest_half_nll"] = (
                row["full_nll"] - row["half_nearest_nll"]
            )
            row["compact_minus_masked_nll"] = (
                row["half_nearest_nll"] - row["half_nearest_masked_nll"]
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
                prompt_variants = make_variants(
                    prompt_list[0], prompt_masks[0], int(prompt_starts[0]),
                    int(prompt_num_sp[0]), target_weight,
                    random_keep, nearest_keep,
                )
                key_pair = (annotation["scene_id"], int(annotation["object_id"]))
                key = f"{key_pair[0]}|{key_pair[1]}|{object_names[key_pair]}"
                corpus[key] = references[key_pair]
                for condition in conditions:
                    caption = generate_caption(model, prompt_variants[condition])
                    generated[condition][key] = [f"sos {caption} eos"]

            if order % 10 == 0 or order == len(selected):
                print(
                    f"[{order}/{len(selected)}] {annotation['scene_id']}|"
                    f"{annotation['object_id']} SP={n_sp} "
                    f"NLL full={row['full_nll']:.3f} "
                    f"nearest-half={row['half_nearest_nll']:.3f}",
                    flush=True,
                )
            del detector_output, variants, prefix_list, mask_list
            torch.cuda.empty_cache()

    print("[4/4] Aggregating evidence...", flush=True)
    with open(output_dir / "per_object.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "checkpoint": str(checkpoint),
        "objects": len(rows),
        "generated_objects": len(corpus),
        "protocol": {
            "full": "one weighted VP + all scene SPs + text",
            "half_random": "same prompt, deterministic random int(N*0.5) scene SPs",
            "half_nearest": (
                "keep every SP hit by target-mask points inside the GT box, "
                "then add SPs from near to far by SP-centre/box-centre distance "
                "until int(N*0.5); may exceed 50% only when protected SPs alone do"
            ),
            "half_nearest_masked": (
                "same selected SPs as half_nearest; full-length positions, "
                "but the other scene SPs are masked"
            ),
            "nll": "teacher-forced mean loss over answer tokens; lower is better",
            "attention": "last answer token, averaged over LoRA layers and heads",
        },
        "mean": {},
        "paired": {},
        "correlation_with_full_minus_nearest_half_nll": {},
        "generation": {},
    }
    numeric = [
        key for key, value in rows[0].items()
        if isinstance(value, (int, float)) and key not in {"sample_idx", "object_id"}
    ]
    for name in numeric:
        summary["mean"][name] = float(np.mean([row[name] for row in rows]))

    delta = np.asarray([row["full_minus_nearest_half_nll"] for row in rows])
    summary["paired"] = {
        "nearest_half_lower_nll_fraction": float(np.mean(delta > 0)),
        "random_half_lower_nll_fraction": float(np.mean([
            row["half_random_nll"] < row["full_nll"] for row in rows
        ])),
        "masked_nearest_half_lower_nll_fraction": float(np.mean([
            row["half_nearest_masked_nll"] < row["full_nll"] for row in rows
        ])),
        "mean_full_minus_nearest_half_nll": float(delta.mean()),
        "mean_abs_compact_minus_masked_nll": float(np.mean(np.abs([
            row["compact_minus_masked_nll"] for row in rows
        ]))),
    }
    for name in (
        "num_sp", "num_target_sp", "full_scene_mass", "full_context_mass",
        "full_removed_scene_mass", "full_removed_context_mass",
        "full_target_share", "full_scene_entropy", "full_scene_effective_tokens",
        "context_vp_cosine", "removed_context_vp_cosine",
    ):
        summary["correlation_with_full_minus_nearest_half_nll"][name] = safe_corr(
            [row[name] for row in rows], delta,
        )

    for condition in conditions:
        _, message, metrics = score_captions(corpus, generated[condition])
        summary["generation"][condition] = metrics
        print(f"\n--- {condition} generation ---\n{message}")

    with open(output_dir / "generated_captions.json", "w", encoding="utf-8") as file:
        json.dump(generated, file, indent=2, ensure_ascii=False)
    with open(output_dir / "summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    print("\n=== Full-vs-half SP diagnostic ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nSaved to: {output_dir}")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
