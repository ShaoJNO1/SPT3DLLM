import datetime
import math
import os
import time

import torch
import torch.distributed as dist
from torch.amp import GradScaler

from libs.dist import (
    is_distributed,
    is_primary,
    barrier,
    all_reduce_average
)
from libs.misc import SmoothedValue, save_checkpoint


class Logger:
    def __init__(self, args):
        exp_name = os.path.split(args.checkpoint_dir)[-1]
        # Only rank 0 owns the shared log file.  Opening it from every DDP rank
        # creates competing file handles and keeps resources alive needlessly.
        self.logger = (
            open(os.path.join(args.checkpoint_dir, f'{exp_name}-logger.log'), 'a')
            if is_primary() else None
        )

    def __call__(self, info_str):
        if self.logger is not None:
            self.logger.write(info_str + "\n")
            self.logger.flush()
        print(info_str)


def compute_learning_rate(args, curr_epoch_normalized):
    assert 1.0 >= curr_epoch_normalized >= 0.0
    if (
            curr_epoch_normalized <= (args.warm_lr_epochs / args.max_epoch)
            and args.warm_lr_epochs > 0
    ):
        # Linear Warmup
        curr_lr = args.warm_lr + curr_epoch_normalized * args.max_epoch * (
                (args.base_lr - args.warm_lr) / args.warm_lr_epochs
        )
    else:
        # Cosine Learning Rate Schedule
        curr_lr = args.final_lr + 0.5 * (args.base_lr - args.final_lr) * (
                1 + math.cos(math.pi * curr_epoch_normalized)
        )
    return curr_lr


def adjust_learning_rate(args, optimizer, curr_epoch):
    curr_lr = compute_learning_rate(args, curr_epoch)
    for param_group in optimizer.param_groups:
        param_group["lr"] = curr_lr
    return curr_lr


def do_train(
        args,
        model,
        model_no_ddp,
        optimizer,
        dataset_config,
        dataloaders,
        best_val_metrics=None,
        scaler=None,
):
    if best_val_metrics is None:
        best_val_metrics = {}
    logout = Logger(args)

    if is_primary():
        logout(f"call with args: {args}")
        logout(f"{model}")

    curr_iter = args.start_epoch * len(dataloaders['train'])
    max_iters = args.max_epoch * len(dataloaders['train'])
    net_device = next(model.parameters()).device

    time_delta = SmoothedValue(window_size=10)
    loss_avg = SmoothedValue(window_size=10)
    cap_loss_avg = SmoothedValue(window_size=10)
    attn_loss_avg = SmoothedValue(window_size=10)

    model.train()
    barrier()

    if scaler is None:
        scaler = GradScaler(enabled=(
            getattr(getattr(model_no_ddp, 'captioner', None), 'dtype', torch.float16)
            == torch.float16
        ))
    skipped_steps = 0
    consecutive_skips = 0
    successful_steps = 0

    max_tolerant_nan = 4
    curr_nan_times = 0
    if args.start_epoch >= args.max_epoch:
        if is_primary():
            logout(
                f"Training is already complete: start_epoch={args.start_epoch}, "
                f"max_epoch={args.max_epoch}."
            )
        return
    for curr_epoch in range(args.start_epoch, args.max_epoch):

        if is_distributed():
            dataloaders["train_sampler"].set_epoch(curr_epoch)

        for batch_idx, batch_data_label in enumerate(dataloaders['train']):

            curr_time = time.time()

            curr_iter = curr_epoch * len(dataloaders['train']) + batch_idx
            curr_lr = adjust_learning_rate(args, optimizer, curr_iter / max_iters)
            for key in batch_data_label:
                v = batch_data_label[key]
                if torch.is_tensor(v):
                    batch_data_label[key] = v.to(net_device)

            # Forward pass
            optimizer.zero_grad(set_to_none=True)

            batch_data_label['_curr_iter'] = curr_iter
            batch_data_label['_iters_per_epoch'] = len(dataloaders['train'])
            outputs = model(batch_data_label, is_eval=False)
            loss = outputs['loss']
            # g_loss = all_reduce_average(outputs['g_loss'])

            # DDP-safe finite check: all ranks must take the same branch.
            local_loss_is_finite = math.isfinite(loss.item())
            local_is_finite = torch.tensor(
                1 if local_loss_is_finite else 0, device=net_device, dtype=torch.int32
            )
            if is_distributed():
                dist.all_reduce(local_is_finite, op=dist.ReduceOp.MIN)
            global_is_finite = bool(local_is_finite.item())

            # 当loss不finite时，可能是偶尔的fp16溢出导致的，暂时先跳过这个step，允许一定次数的nan出现，超过则终止训练避免参数污染
            if not global_is_finite:
                if not local_loss_is_finite:
                    values = []
                    for name, key in (
                        ("Total", "loss"), ("Cap", "cap_loss"),
                        ("Attn", "attn_loss"),
                    ):
                        value = outputs.get(key)
                        if torch.is_tensor(value):
                            values.append(f"{name}={value.detach().float().item()}")
                    rank = dist.get_rank() if is_distributed() else 0
                    print(
                        f"[Rank {rank}] Non-finite loss at iter {curr_iter}: "
                        + "; ".join(values),
                        flush=True,
                    )
                optimizer.zero_grad(set_to_none=True)
                del loss, outputs
                del batch_data_label
                torch.cuda.empty_cache()
                if curr_nan_times < max_tolerant_nan:
                    if is_primary():
                        logout("Loss is not finite. Skip this training step.")
                    curr_nan_times += 1
                    continue
                else:
                    if is_primary():
                        logout("Loss is not finite. Terminate training.")
                    exit(-1)
            curr_nan_times = 0

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            # Do not repair individual NaN/Inf elements or clamp values before
            # norm clipping: that hides failures and changes gradient direction.
            # All DDP ranks must agree whether an optimizer update is valid.
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                args.clip_gradient if args.clip_gradient > 0 else float('inf'),
            )
            grad_finite = torch.isfinite(grad_norm).to(dtype=torch.int32)
            if is_distributed():
                dist.all_reduce(grad_finite, op=dist.ReduceOp.MIN)
            if bool(grad_finite.item()):
                scaler.step(optimizer)
                scaler.update()
                successful_steps += 1
                consecutive_skips = 0
            else:
                optimizer.zero_grad(set_to_none=True)
                if not scaler.is_enabled():
                    raise RuntimeError(f'Non-finite unscaled gradient at iter {curr_iter}; no optimizer update was applied.')
                # update(new_scale) also resets unscale bookkeeping. This
                # handles a non-finite norm even when individual grads are finite.
                scaler.update(new_scale=scaler.get_scale() * scaler.get_backoff_factor())
                skipped_steps += 1
                consecutive_skips += 1
                if is_primary():
                    logout(f'Gradient overflow at iter {curr_iter}; update skipped; scale={scaler.get_scale():g}.')
                if consecutive_skips >= 20:
                    raise RuntimeError('20 consecutive optimizer updates were skipped; refusing to continue without learning.')

            time_delta.update(time.time() - curr_time)
            if is_distributed():
                loss_avg.update(all_reduce_average(loss.detach()).item())
                if 'cap_loss' in outputs:
                    cap_loss_avg.update(all_reduce_average(outputs['cap_loss']).item())
                if 'attn_loss' in outputs:
                    attn_loss_avg.update(all_reduce_average(outputs['attn_loss']).item())
            else:
                loss_avg.update(loss.item())
                if 'cap_loss' in outputs:
                    cap_loss_avg.update(outputs['cap_loss'].item())
                if 'attn_loss' in outputs:
                    attn_loss_avg.update(outputs['attn_loss'].item())

            # logging
            attention_diagnostics = None
            if curr_iter % args.log_every == 0 and 'attn_diagnostics' in outputs:
                attention_diagnostics = outputs['attn_diagnostics'].detach().clone()
                if is_distributed():
                    dist.all_reduce(attention_diagnostics, op=dist.ReduceOp.SUM)
            if is_primary() and curr_iter % args.log_every == 0:
                mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
                eta_seconds = (max_iters - curr_iter) * time_delta.avg
                eta_str = str(datetime.timedelta(seconds=int(eta_seconds)))
                logout(
                    f"Epoch [{curr_epoch}/{args.max_epoch}]; "
                    f"Iter [{curr_iter}/{max_iters}]; "
                    f"Loss {loss_avg.avg:0.2f}; "
                    f"Cap {cap_loss_avg.avg:0.2f}; "
                    f"Attn {attn_loss_avg.avg:0.2f}; "
                    f"AttnW {outputs.get('attn_weight', 0.0):0.3f}; "
                    f"Scale {scaler.get_scale():g}; Skipped {skipped_steps}; "
                    f"Updates {successful_steps}; GradNorm {grad_norm.item():.3g}; "
                    f"LR {curr_lr:0.2e}; Iter time {time_delta.avg:0.2f}; "
                    f"ETA {eta_str}; Mem {mem_mb:0.2f}MB"
                )
                skipped_steps = 0
                if attention_diagnostics is not None and attention_diagnostics[0] > 0:
                    valid = int(attention_diagnostics[0].item())
                    diagnostic_means = (attention_diagnostics[1:] / valid).cpu().tolist()
                    uniform, target_share, scene_mass = diagnostic_means[:3]
                    layer_kl = diagnostic_means[3:]
                    mean_kl = sum(layer_kl) / len(layer_kl)
                    layer_ids = model_no_ddp.captioner.attn_layers
                    logout(
                        f'AttnDiag (current global batch): valid={valid}; '
                        f'KL={mean_kl:.3f}; UniformKL={uniform:.3f}; '
                        f'Gain={uniform-mean_kl:+.3f}; TargetShare={target_share:.3f}; '
                        f'SceneMass={scene_mass:.6f}; '
                        f'WeightedKL={outputs.get("attn_weight", 0.0)*mean_kl:.3f}; '
                        f'Layers={list(zip(layer_ids, (round(x, 3) for x in layer_kl)))}'
                    )

            del loss, outputs
            barrier()
            # save ckpt
            if is_primary() and (curr_iter + 1) % args.save_every == 0:
                save_checkpoint(
                    args.checkpoint_dir,
                    model_no_ddp,
                    optimizer,
                    curr_epoch,
                    args,
                    best_val_metrics,
                    filename=f"checkpoint_{(curr_iter + 1) // 1000}k.pth",
                    scaler=scaler,
                )

            # All ranks enter evaluation together.  Do not catch a local
            # exception and then start another collective: peers may still be
            # inside an evaluator collective, which would deadlock shutdown.
            if (curr_iter + 1) % args.eval_every_iteration == 0 \
                    and (curr_iter + 1) > args.start_eval_after:

                optimizer.zero_grad(set_to_none=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                barrier()

                eval_metrics = {}
                model.eval()
                try:
                    for test_loader in dataloaders['test']:
                        task_metrics = test_loader.dataset.eval_func(
                            args,
                            curr_epoch,
                            model,
                            dataset_config,
                            test_loader,
                            logout,
                            curr_train_iter=curr_iter
                        )
                        eval_metrics.update(task_metrics)
                finally:
                    model.train()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                barrier()

                if args.criterion not in eval_metrics:
                    raise KeyError(
                        f"Criterion {args.criterion!r} was not returned by evaluation. "
                        f"Available metrics: {sorted(eval_metrics)}"
                    )
                if best_val_metrics.get(args.criterion, float("-inf")) < eval_metrics[args.criterion]:
                    best_val_metrics = eval_metrics
                    filename = "checkpoint_best.pth"
                    save_checkpoint(
                        args.checkpoint_dir,
                        model_no_ddp,
                        optimizer,
                        curr_epoch,
                        args,
                        best_val_metrics,
                        filename="checkpoint_best.pth",
                        scaler=scaler,
                    )
                    if is_primary():
                        logout(
                            f"Epoch [{curr_epoch}/{args.max_epoch}] "
                            f"saved current best val checkpoint at {filename}; "
                            f"{args.criterion} {eval_metrics[args.criterion]}"
                        )
            # end of an iteration

        # end of an epoch
        save_checkpoint(
            args.checkpoint_dir,
            model_no_ddp,
            optimizer,
            curr_epoch,
            args,
            best_val_metrics,
            filename="checkpoint.pth",
            scaler=scaler,
        )

    # end of training
    optimizer.zero_grad(set_to_none=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    barrier()
    eval_metrics = {}
    model.eval()
    for test_loader in dataloaders['test']:
        task_metrics = test_loader.dataset.eval_func(
            args,
            curr_epoch,
            model,
            dataset_config,
            test_loader,
            logout,
            curr_train_iter=curr_iter
        )
        eval_metrics.update(task_metrics)
    if args.criterion not in eval_metrics:
        raise KeyError(
            f"Criterion {args.criterion!r} was not returned by evaluation. "
            f"Available metrics: {sorted(eval_metrics)}"
        )
    if best_val_metrics.get(args.criterion, float("-inf")) < eval_metrics[args.criterion]:
        save_checkpoint(
            args.checkpoint_dir,
            model_no_ddp,
            optimizer,
            curr_epoch,
            args,
            eval_metrics,
            filename="checkpoint_best.pth",
            scaler=scaler,
        )
        if is_primary():
            logout(
                f"Final evaluation saved checkpoint_best.pth; "
                f"{args.criterion} {eval_metrics[args.criterion]}"
            )
    return
