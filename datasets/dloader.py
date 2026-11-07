import importlib
import os
import sys
from copy import copy

import numpy as np
import torch

cwd = os.getcwd()
sys.path.append(cwd)
sys.path.append(os.path.join(cwd, 'libs'))
sys.path.append(os.path.join(cwd, 'datasets'))

from libs.dist import is_distributed
from datasets.data_config import DatasetConfig
from libs.misc import my_worker_init_fn


def collate_fn(batch):
    nmax = max(int(x["point_clouds"].shape[0]) for x in batch)
    out = {}
    for k in batch[0]:
        if k in ('qa_answer_mask', 'caption_token_mask'):
            continue  # Optional task fields, handled below for either batch order.
        vs = [x[k] for x in batch]
        if k in (
            "point_clouds", "pcl_color", "instance_labels", "semantic_labels",
            "proposal_mask",
            "vote_label", "vote_label_mask",
        ):
            stacked = []
            for v in vs:
                n = int(v.shape[0])
                if n < nmax:
                    pad = nmax - n
                    if v.ndim == 1:
                        extra = np.full(
                            pad,
                            -1 if k in ("instance_labels", "semantic_labels") else 0,
                            dtype=v.dtype,
                        )
                    else:
                        extra = np.zeros((pad,) + v.shape[1:], dtype=v.dtype)
                    v = np.concatenate([v, extra], axis=0)
                stacked.append(torch.from_numpy(np.ascontiguousarray(v)))
            out[k] = stacked[0].unsqueeze(0) if len(stacked) == 1 else torch.stack(stacked, 0)
        elif isinstance(vs[0], np.ndarray):
            tensors = [torch.from_numpy(np.ascontiguousarray(v)) for v in vs]
            stacked = tensors[0].unsqueeze(0) if len(tensors) == 1 else torch.stack(tensors, 0)
            # 0-d / (1,) 的 scan_idx stack 成 [B,1] 后，.tolist() 会变成 [[i],...]
            if k in ("scan_idx", "target_obj_id") and stacked.ndim > 1:
                stacked = stacked.reshape(len(vs), -1)[:, 0]
            out[k] = stacked
        else:
            out[k] = torch.as_tensor(vs)
    for k in ('qa_answer_mask', 'caption_token_mask'):
        if any(k in x for x in batch):
            out[k] = torch.stack([
                torch.from_numpy(x.get(k, np.zeros_like(x['input_ids'], dtype=np.bool_)))
                for x in batch
            ])
    return out


def build_dataloader_func(args, dataset, split):
    if is_distributed():
        sampler = torch.utils.data.DistributedSampler(
            dataset,
            shuffle=(split == 'train')
        )
    else:
        if split == "train":
            sampler = torch.utils.data.RandomSampler(dataset)
        else:
            sampler = torch.utils.data.SequentialSampler(dataset)
    # Validation is dominated by autoregressive generation and does not benefit
    # enough from extra workers to justify creating nested child processes on
    # every DDP rank.  Training keeps its configured workers, but pins them to
    # the spawn context so that they can never inherit an initialized CUDA
    # context from the rank process.
    num_workers = args.dataset_num_workers if split == "train" else 0
    loader_kwargs = {}
    if num_workers > 0:
        loader_kwargs["multiprocessing_context"] = "spawn"
    batch_size = args.batchsize_per_gpu
    if (
        split != "train"
        and getattr(dataset, "mask3d_root", None)
        and getattr(dataset, "task_name", None) in ("scanrefer", "nr3d")
    ):
        # Mask3D proposal masks follow each scene's unpadded 2 cm voxels.
        # Keeping one scene per validation batch avoids treating padded zeros
        # as real points without exposing GT instance labels to the encoder.
        batch_size = 1
    dataloader = torch.utils.data.DataLoader(
        dataset,
        sampler=sampler,
        batch_size=batch_size,
        num_workers=num_workers,
        worker_init_fn=my_worker_init_fn,
        collate_fn=collate_fn,
        **loader_kwargs,
    )
    return sampler, dataloader


def build_dataset(args):
    dataset_config = DatasetConfig(args)
    datasets = {'train': None, 'test': []}

    # Mask3D is an inference-only proposal source.  Training and the
    # validation performed inside training must both keep the GT proposal
    # path, even if a training launcher accidentally supplies mask3d_root.
    eval_args = args
    if not getattr(args, "test_only", False) and getattr(args, "mask3d_root", None):
        eval_args = copy(args)
        eval_args.mask3d_root = None

    train_datasets = []
    for dataset in args.dataset.split(','):
        dataset_module = importlib.import_module(f'datasets.{dataset}')
        test_args = eval_args
        if (
            getattr(args, "test_only", False)
            and getattr(args, "mask3d_root", None)
            and dataset not in (
                "unified_densecap_scanrefer", "unified_densecap_nr3d",
            )
        ):
            test_args = copy(args)
            test_args.mask3d_root = None
        # A test-only launch must not instantiate the training split.  Besides
        # wasting memory, the old behavior made evaluation depend on training
        # annotations that are never read by the evaluator.
        if not getattr(args, "test_only", False):
            train_datasets.append(
                dataset_module.Dataset(
                    args,
                    dataset_config,
                    split_set="train",
                    use_color=args.use_color,
                    use_normal=args.use_normal,
                    use_multiview=args.use_multiview,
                    use_height=args.use_height,
                    augment=True
                )
            )
        datasets['test'].append(
            dataset_module.Dataset(
                test_args,
                dataset_config,
                split_set="val",
                use_color=args.use_color,
                use_normal=args.use_normal,
                use_multiview=args.use_multiview,
                use_height=args.use_height,
                augment=False
            )
        )
    train_sampler = None
    train_loader = None
    if train_datasets:
        datasets['train'] = torch.utils.data.ConcatDataset(train_datasets)
        train_sampler, train_loader = build_dataloader_func(
            args, datasets['train'], split='train'
        )
    dataloaders = {
        'train': train_loader,
        'test': [],
        'train_sampler': train_sampler,
    }
    for dataset in datasets['test']:
        _, test_loader = build_dataloader_func(args, dataset, split='test')
        dataloaders['test'].append(test_loader)

    return dataset_config, datasets, dataloaders
