# Copyright (c) Facebook, Inc. and its affiliates.
import os
import random
import hashlib
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError

import torch
import numpy as np
from collections import deque
from typing import List
from libs.dist import is_distributed, barrier, all_reduce_sum, is_primary


def save_checkpoint(
        checkpoint_dir,
        model_no_ddp,
        optimizer,
        epoch,
        args,
        best_val_metrics,
        filename=None,
        scaler=None,
):
    if not is_primary():
        return
    if filename is None:
        filename = f"checkpoint_{epoch:04d}.pth"
    checkpoint_name = os.path.join(checkpoint_dir, filename)

    weight_ckpt = model_no_ddp.state_dict()
    trainable_parameters = {
        name for name, param in model_no_ddp.named_parameters()
        if param.requires_grad
    }
    parameter_names = list(weight_ckpt.keys())
    for name in parameter_names:
        if (
                args.filter_name is not None
                and args.filter_name in name
                and name not in trainable_parameters
                and "lora_" not in name
                and "modules_to_save" not in name
        ):
            weight_ckpt.pop(name)

    missing_trainable = sorted(trainable_parameters.difference(weight_ckpt))
    if missing_trainable:
        raise RuntimeError(
            "Trainable parameters were removed from the checkpoint:\n"
            + "\n".join(missing_trainable)
        )

    sd = {
        "model": weight_ckpt,
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "args": args,
        "best_val_metrics": best_val_metrics,
    }
    if scaler is not None:
        sd["scaler"] = scaler.state_dict()
    # Record the code/environment that actually produced these weights.
    # Inspecting today's source cannot establish how an old run was trained.
    root = Path(__file__).resolve().parents[1]
    sources = [root/'main.py']
    for folder in ('models/p2sp', 'datasets', 'eval_utils', 'libs'):
        sources.extend(p for p in (root/folder).rglob('*.py')
                       if not any(part in ('__pycache__', 'build') for part in p.parts))
    packages = {}
    for package in ('torch', 'transformers', 'peft', 'tokenizers'):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    sd['training_metadata'] = {
        'packages': packages,
        'trainable_parameters': sorted(trainable_parameters),
        'llm_dtype': str(getattr(getattr(model_no_ddp, 'captioner', None), 'dtype', None)),
        'source_sha256': {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(set(sources)) if p.is_file()},
    }
    torch.save(sd, checkpoint_name)


def resume_if_possible(checkpoint_dir, model_no_ddp, optimizer, scaler=None):
    """
    Resume if checkpoint is available.
    Return
    - epoch of loaded checkpoint.
    """
    epoch = -1
    best_val_metrics = {}
    if not os.path.isdir(checkpoint_dir):
        return epoch, best_val_metrics

    last_checkpoint = os.path.join(checkpoint_dir, "checkpoint.pth")
    if not os.path.isfile(last_checkpoint):
        return epoch, best_val_metrics

    sd = torch.load(last_checkpoint, map_location=torch.device("cpu"), weights_only=False)
    epoch = sd["epoch"]
    best_val_metrics = sd["best_val_metrics"]
    print(f"Found checkpoint at {epoch}. Resuming.")

    load_result = model_no_ddp.load_state_dict(sd["model"], strict=False)
    model_lora = {
        name for name, _ in model_no_ddp.named_parameters()
        if "lora_" in name
    }
    saved_lora = {name for name in sd["model"] if "lora_" in name}
    if saved_lora and not model_lora:
        raise RuntimeError(
            "The checkpoint contains LoRA weights, but the model has no LoRA layers. "
            "Resume with --lora_enable and the same LoRA configuration."
        )
    if saved_lora != model_lora:
        raise RuntimeError(
            "Checkpoint/model LoRA layers do not match. Resume with the same "
            "--lora_num_layers value used for training."
        )
    trainable = {
        name for name, param in model_no_ddp.named_parameters()
        if param.requires_grad
    }
    missing_trainable = sorted(trainable.intersection(load_result.missing_keys))
    if missing_trainable:
        raise RuntimeError(
            "Trainable parameters are missing from the resume checkpoint:\n"
            + "\n".join(missing_trainable)
        )
    optimizer.load_state_dict(sd["optimizer"])
    if scaler is not None and scaler.is_enabled():
        if sd.get("scaler"):
            scaler.load_state_dict(sd["scaler"])
            print(f"Restored GradScaler scale={scaler.get_scale():g}.")
        else:
            print("Checkpoint has no FP16 GradScaler state; calibrating a fresh scale.")
    print(
        f"Loaded model and optimizer state at {epoch}. Loaded best val metrics so far."
    )
    return epoch, best_val_metrics

def my_worker_init_fn(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


@torch.jit.ignore
def to_list_1d(arr) -> List[float]:
    arr = arr.detach().cpu().numpy().tolist()
    return arr


@torch.jit.ignore
def to_list_3d(arr) -> List[List[List[float]]]:
    arr = arr.detach().cpu().numpy().tolist()
    return arr


def huber_loss(error, delta=1.0):
    """
    Ref: https://github.com/charlesq34/frustum-pointnets/blob/master/models/model_util.py
    x = error = pred - gt or dist(pred,gt)
    0.5 * |x|^2                 if |x|<=d
    0.5 * d^2 + d * (|x|-d)     if |x|>d
    """
    abs_error = torch.abs(error)
    quadratic = torch.clamp(abs_error, max=delta)
    linear = abs_error - quadratic
    loss = 0.5 * quadratic ** 2 + delta * linear
    return loss


# From https://github.com/facebookresearch/detr/blob/master/util/misc.py
class SmoothedValue(object):
    """Track a series of values and provide access to smoothed values over a
    window or the global series average.
    """

    def __init__(self, window_size=20, fmt=None):
        if fmt is None:
            fmt = "{median:.4f} ({global_avg:.4f})"
        self.deque = deque(maxlen=window_size)
        self.total = 0.0
        self.count = 0
        self.fmt = fmt

    def update(self, value, n=1):
        self.deque.append(value)
        self.count += n
        self.total += value * n

    def synchronize_between_processes(self):
        """
        Warning: does not synchronize the deque!
        """
        if not is_distributed():
            return
        t = torch.tensor([self.count, self.total], dtype=torch.float64, device="cuda")
        barrier()
        all_reduce_sum(t)
        t = t.tolist()
        self.count = int(t[0])
        self.total = t[1]

    @property
    def median(self):
        d = torch.tensor(list(self.deque))
        return d.median().item()

    @property
    def avg(self):
        d = torch.tensor(list(self.deque), dtype=torch.float32)
        return d.mean().item()

    @property
    def global_avg(self):
        return self.total / self.count

    @property
    def max(self):
        return max(self.deque)

    @property
    def value(self):
        return self.deque[-1]

    def __str__(self):
        return self.fmt.format(
            median=self.median,
            avg=self.avg,
            global_avg=self.global_avg,
            max=self.max,
            value=self.value,
        )
