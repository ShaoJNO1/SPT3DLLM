import argparse
import multiprocessing as mp
import os, sys
import random
import signal

import numpy as np
import torch
from torch.multiprocessing import set_start_method

# 返回当前工作目录
cwd = os.getcwd()
sys.path.append(cwd)

sys.path.append(os.path.join(cwd, 'datasets'))
sys.path.append(os.path.join(cwd, 'models'))
sys.path.append(os.path.join(cwd, 'libs'))

from datasets.dloader import build_dataset
from models.p2sp.engine import do_train
from models.p2sp.model_general import CaptionNet
from libs.dist import init_distributed, is_distributed, get_rank
from libs.misc import resume_if_possible


def upgrade_legacy_vp_projection_state_dict(state_dict):
    """Make legacy VP-projector keys compatible with the current layout.

    Older checkpoints stored ``LayerNorm -> Linear -> ReLU -> Linear`` in one
    ``captioner.vp_proj`` Sequential.  The current model keeps the same
    computation but names the LayerNorm ``captioner.vp_proj_norm``.  Remap the
    six tensors in memory; current-format checkpoints are returned unchanged.
    """
    first_weight = "captioner.vp_proj.0.weight"
    if first_weight not in state_dict:
        return state_dict

    # Current format: vp_proj.0 is Linear(128, 1024), hence a 2-D weight.
    # Legacy format: vp_proj.0 is LayerNorm(128), hence a 1-D weight.
    if state_dict[first_weight].ndim != 1:
        return state_dict

    key_map = {
        "captioner.vp_proj.0.weight": "captioner.vp_proj_norm.weight",
        "captioner.vp_proj.0.bias": "captioner.vp_proj_norm.bias",
        "captioner.vp_proj.1.weight": "captioner.vp_proj.0.weight",
        "captioner.vp_proj.1.bias": "captioner.vp_proj.0.bias",
        "captioner.vp_proj.3.weight": "captioner.vp_proj.2.weight",
        "captioner.vp_proj.3.bias": "captioner.vp_proj.2.bias",
    }
    missing = [name for name in key_map if name not in state_dict]
    if missing:
        raise RuntimeError(
            "Detected a legacy VP projector, but its checkpoint is incomplete:\n"
            + "\n".join(missing)
        )
    norm_keys = (
        "captioner.vp_proj_norm.weight",
        "captioner.vp_proj_norm.bias",
    )
    existing_new = [name for name in norm_keys if name in state_dict]
    if existing_new:
        raise RuntimeError(
            "Checkpoint mixes legacy and current VP-projector keys:\n"
            + "\n".join(existing_new)
        )

    # Stage all values before updating because two destination keys reuse the
    # legacy ``vp_proj.0`` names.
    migrated = {
        new_name: state_dict.pop(old_name)
        for old_name, new_name in key_map.items()
    }
    state_dict.update(migrated)
    print(
        "[P2SP] Migrated legacy VP-projector checkpoint keys to the current "
        "equivalent layout."
    )
    return state_dict


def build_args_parser():
    parser = argparse.ArgumentParser("P2SP", add_help=False)
    ##### Optimizer #####
    parser.add_argument("--base_lr", default=5e-4, type=float)
    parser.add_argument("--final_lr", default=1e-6, type=float)
    parser.add_argument("--lr_scheduler", default="cosine", type=str)
    parser.add_argument("--weight_decay", default=0.1, type=float)
    parser.add_argument("--optimizer", default="AdamW", type=str)
    parser.add_argument(
        "--clip_gradient", default=0.1, type=float,
        help="Max L2 norm of the gradient"
    )
    # Learning-rate warmup
    parser.add_argument("--warm_lr", default=1e-6, type=float)
    parser.add_argument("--warm_lr_epochs", default=9, type=int)
    # only ACTIVATE during dense caption training
    parser.add_argument("--pretrained_params_lr", default=None, type=float)
    parser.add_argument("--pretrained_weights", default=None, type=str)
    parser.add_argument(
        "--vote2cap_weights", default=None, type=str,
        help="PerLA vote2cap ckpt for detector decoder/heads (SPT loaded separately)",
    )
    parser.add_argument(
        "--ezsp_partition_ckpt", default=None, type=str,
        help="EZ-SP stage-1 partition Lightning ckpt (loads net.first_stage CNN)",
    )
    parser.add_argument(
        "--ezsp_semantic_ckpt", default=None, type=str,
        help="Semantic/panoptic SPT state_dict exported from a Lightning ckpt",
    )
    parser.add_argument(
        "--spt_preset", default="default", type=str,
        choices=["default", "ezsp_scannet"],
        help="SPT architecture/partition preset.",
    )
    parser.add_argument(
        "--p2sp_reg", nargs=3, type=float,
        default=[2e-2, 2e-2, 2e-2],
        metavar=("L1", "L2", "L3"),
        help="Greedy partition regularization for the three hierarchy transitions.",
    )
    parser.add_argument(
        "--p2sp_min_size", nargs=3, type=int,
        default=[5, 30, 90],
        metavar=("L1", "L2", "L3"),
        help="Minimum component sizes for the three hierarchy transitions.",
    )
    parser.add_argument("--p2sp_knn", default=8, type=int)
    parser.add_argument("--p2sp_k_isolated", default=0, type=int)
    parser.add_argument(
        "--p2sp_edge_weight_mode", default="unit",
        choices=[
            "unit", "inverse_distance", "exp_neg_distance",
            "exp_neg_latent_distance",
        ],
    )
    parser.add_argument(
        "--p2sp_edge_reduce", default="add",
        choices=["add", "mean", "max", "min", "mul"],
    )

    ##### Model #####
    # input based parameters
    parser.add_argument("--use_color", default=False, action="store_true")
    parser.add_argument("--use_normal", default=False, action="store_true")
    parser.add_argument("--no_height", default=False, action="store_true")
    parser.add_argument("--use_multiview", default=False, action="store_true")

    parser.add_argument("--detector", default="p2sp", help="folder of the detector")
    parser.add_argument("--captioner", default=None, type=str, help="folder of the captioner")
    # training strategy
    parser.add_argument(
        "--freeze_detector", default=False, action='store_true',
        help="freeze the pretrained 3D detector/SPT",
    )
    parser.add_argument(
        "--freeze_llm", default=False, action='store_true',
        help=(
            "freeze the base LLM weights; with --lora_enable, the LoRA "
            "adapter remains trainable"
        )
    )
    parser.add_argument(
        "--lora_enable", default=False, action='store_true',
        help="instantiate LLM q_proj/k_proj/v_proj LoRA adapters"
    )
    parser.add_argument(
        "--lora_start_layer", default=0, type=int,
        help="First zero-based LLM layer receiving LoRA.",
    )
    parser.add_argument(
        "--lora_num_layers", default=4, type=int,
        help="Number of consecutive LLM layers receiving LoRA.",
    )
    parser.add_argument(
        "--no_gradient_checkpointing", default=False, action="store_true",
        help="Disable LLM gradient checkpointing to trade more memory for speed.",
    )
    parser.add_argument("--attn_start_layer", default=0, type=int)
    parser.add_argument(
        "--llm_dtype", default="auto", choices=["auto", "float16", "bfloat16"],
        help="LLM precision only; auto uses native BF16 where available, FP16 on V100. The 3D encoder stays FP32.",
    )
    # caption related hyper parameters
    parser.add_argument(
        "--use_beam_search", default=False, action='store_true',
        help='whether use beam search during caption generation.'
    )
    parser.add_argument(
        "--max_des_len", default=128, type=int,
        help="maximum length of object descriptions."
    )
    parser.add_argument(
        "--max_gen_len", default=32, type=int,
        help="maximum number of generated QA answer tokens (ScanQA/SQA3D)."
    )

    ##### Dataset #####
    parser.add_argument("--max_prompts", default=16, type=int, help="number of visual interactions")
    parser.add_argument("--dataset", default='scannet', help="dataset list split by ','")
    
    parser.add_argument(
        "--root_dir",
        default=os.environ.get(
            "P2SP_DATA_DIR", "data/scannet/scannet_data"
        ),
        help="ScanNet preprocessing root (or set P2SP_DATA_DIR)",
    )
    parser.add_argument(
        "--mask3d_root", default=None, type=str,
        help="Mask3D data root used only for independent ScanRefer/Nr3D testing.",
    )
    parser.add_argument("--grid_size_3d", default=255, type=int, help="grid size of the 3D scene")
    parser.add_argument(
        '--vocab', default="Qwen/Qwen3-8B", type=str,
        help=(
            "Supported Qwen2/Qwen2.5 or Qwen3 checkpoint name, or a local "
            "snapshot directory (default: Qwen/Qwen3-8B)"
        ),
    )
    parser.add_argument('--qformer_vocab', default="bert-base-uncased", type=str, help="The QFormer backend")

    # Keep loading in each DDP rank by default.  This avoids nested worker
    # processes surviving a rank failure; users may still opt in explicitly.
    parser.add_argument("--dataset_num_workers", default=0, type=int)
    parser.add_argument("--batchsize_per_gpu", default=8, type=int)

    ##### Training #####
    parser.add_argument("--start_epoch", default=-1, type=int)
    parser.add_argument("--max_epoch", default=1080, type=int)
    parser.add_argument("--start_eval_after", default=-1, type=int)
    parser.add_argument("--eval_every_iteration", default=4000, type=int)
    parser.add_argument("--seed", default=0, type=int)

    ##### Testing #####
    parser.add_argument("--test_only", default=False, action="store_true")
    parser.add_argument(
        "--test_min_iou", default=0.50, type=float,
        help='minimum iou for evaluating dense caption performance'
    )
    parser.add_argument(
        "--criterion", default='CiDEr', type=str,
        help='metrics for saving the best model'
    )
    parser.add_argument("--test_ckpt", default="", type=str)

    ##### I/O #####
    parser.add_argument("--checkpoint_dir", default=None, type=str)
    parser.add_argument("--save_every", default=4000, type=int)
    parser.add_argument("--log_every", default=10, type=int)
    parser.add_argument("--filter_name", default='captioner.transformer.', type=str)

    ##### Distributed #####
    parser.add_argument("--ngpus", default=1, type=int, help='number of gpus')
    parser.add_argument("--dist_url", default='tcp://localhost:12345', type=str)

    return parser


def make_args_parser():
    parser = build_args_parser()
    args = parser.parse_args()
    args.use_height = not args.no_height
    return args


def _main(local_rank, args):
    if args.ngpus > 1:
        init_distributed(
            local_rank,
            global_rank=local_rank,
            world_size=args.ngpus,
            dist_url=args.dist_url,
            dist_backend="nccl",
        )

    torch.cuda.set_device(local_rank)
    random.seed(args.seed + get_rank())
    np.random.seed(args.seed + get_rank())
    rank_seed = args.seed + get_rank()
    # torch.manual_seed()/manual_seed_all() touch every visible CUDA device.
    # In DDP each rank must initialize only its own device; otherwise every
    # process opens handles on every GPU.
    torch.random.default_generator.manual_seed(rank_seed)
    torch.cuda.manual_seed(rank_seed)

    if args.checkpoint_dir is not None:
        pass
    elif args.test_ckpt:
        args.checkpoint_dir = os.path.dirname(args.test_ckpt)
        print(f'testing directory: {args.checkpoint_dir}')
    else:
        raise AssertionError(
            'Either checkpoint_dir or test_ckpt should be presented!'
        )
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # build datasets and dataloaders
    dataset_config, datasets, dataloaders = build_dataset(args)
    model = CaptionNet(args, dataset_config)

    # testing phase
    if args.test_only:
        ckpt = torch.load(args.test_ckpt, map_location="cpu", weights_only=False)
        state_dict = ckpt.get("model", ckpt)
        state_dict = upgrade_legacy_vp_projection_state_dict(state_dict)
        load_result = model.load_state_dict(state_dict, strict=False)
        model_lora = {
            name for name, _ in model.named_parameters()
            if "lora_" in name
        }
        saved_lora = {name for name in state_dict if "lora_" in name}
        if saved_lora and not model_lora:
            raise RuntimeError(
                "The checkpoint contains LoRA weights, but the model has no LoRA layers. "
                "Test with --lora_enable and the same LoRA configuration."
            )
        if saved_lora != model_lora:
            raise RuntimeError(
                "Checkpoint/model LoRA layers do not match. Use the same "
                "--lora_start_layer and --lora_num_layers values used for training."
            )
        trainable = {
            name for name, param in model.named_parameters()
            if param.requires_grad
        }
        missing_trainable = sorted(trainable.intersection(load_result.missing_keys))
        if missing_trainable:
            raise RuntimeError(
                "Trainable parameters are missing from the test checkpoint:\n"
                + "\n".join(missing_trainable)
            )
        print(
            f"Loaded checkpoint {args.test_ckpt}; "
            f"loaded {len(saved_lora)} LoRA tensors."
        )

        # model_no_ddp = model.cuda()
        model = model.cuda(local_rank)

        if is_distributed():
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
            model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[local_rank],
                find_unused_parameters=False,
            )

        for test_loader in dataloaders['test']:
            test_loader.dataset.eval_func(
                args,
                -1,
                model,
                dataset_config,
                test_loader
            )

    # training phase
    else:
        assert (
                args.checkpoint_dir is not None
        ), "Please specify a checkpoint dir using --checkpoint_dir"
        os.makedirs(args.checkpoint_dir, exist_ok=True)
        # whether or not use pretrained weights
        if args.pretrained_weights is not None:
            checkpoint = torch.load(
                args.pretrained_weights,
                map_location=torch.device("cpu"),
                weights_only=False,
            )
            # strict=False permits deliberately new task-specific tensors, but
            # must not silently discard a generalist checkpoint's LoRA state.
            state_dict = checkpoint.get('model', checkpoint)
            state_dict = upgrade_legacy_vp_projection_state_dict(state_dict)
            load_result = model.load_state_dict(state_dict, strict=False)
            # These are the trained scene/VP interfaces, not optional task heads.
            # A partial checkpoint must not silently leave either projector random.
            missing_projectors = [name for name in load_result.missing_keys
                                  if name.startswith(('captioner.proj', 'captioner.vp_proj'))]
            if missing_projectors:
                raise RuntimeError('Pretrained checkpoint is missing scene/VP projection tensors:\n'
                                   + '\n'.join(missing_projectors))
            model_lora = {
                name for name, _ in model.named_parameters()
                if "lora_" in name
            }
            saved_lora = {name for name in state_dict if "lora_" in name}
            if saved_lora and saved_lora != model_lora:
                raise RuntimeError(
                    "The pretrained checkpoint contains LoRA weights that do "
                    "not match the current model. Generalist-to-specialist "
                    "training must use the same LoRA layer configuration, or "
                    "an explicitly merged full-LLM checkpoint; refusing to "
                    "silently drop the adapters."
                )
            print('=' * 10, 'Loading Pre-trained Parameters', '=' * 10)
            print(
                f"Loaded {len(state_dict) - len(load_result.unexpected_keys)}/"
                f"{len(state_dict)} checkpoint tensors from {args.pretrained_weights}"
            )
            print(f"Missing active tensors: {len(load_result.missing_keys)}")
            for name in load_result.missing_keys:
                print(f"\t[MISSING] {name}")
            print(f"Unexpected checkpoint tensors: {len(load_result.unexpected_keys)}")
            for name in load_result.unexpected_keys:
                print(f"\t[UNEXPECTED] {name}")
        else:
            print(
                "No optional whole-model --pretrained_weights checkpoint was provided; "
                "Qwen and EZ-SP pretrained weights are loaded and reported separately."
            )

        model_no_ddp = model.cuda()
        model = model.cuda(local_rank)

        if is_distributed():
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
            dataset_names = set(args.dataset.split(','))
            model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[local_rank],
                # QA/scene-level samples have no target VP, so vp_proj is
                # intentionally unused in those single- or mixed-task runs.
                find_unused_parameters=(
                    len(dataset_names) > 1
                    or 'unified_scanqa' in dataset_names
                    or 'unified_sqa3d' in dataset_names
                    or any(name.startswith('unified_3dllm') for name in dataset_names)
                ),
            )

        if args.optimizer == 'AdamW':
            optimizer = torch.optim.AdamW(
                filter(lambda params: params.requires_grad, model_no_ddp.parameters()),
                lr=args.base_lr,
                weight_decay=args.weight_decay
            )
        elif args.optimizer == 'SGD':
            optimizer = torch.optim.SGD(
                filter(lambda params: params.requires_grad, model_no_ddp.parameters()),
                lr=args.base_lr,
                weight_decay=args.weight_decay
            )
        else:
            raise NotImplementedError

        if get_rank() == 0:
            all_parameters = list(model_no_ddp.named_parameters())
            trainable_parameters = [
                (name, param) for name, param in all_parameters
                if param.requires_grad
            ]
            total_elements = sum(param.numel() for _, param in all_parameters)
            trainable_elements = sum(
                param.numel() for _, param in trainable_parameters
            )
            print('====                                          ====')
            print('====  Only training the following parameters  ====')
            print('====                                          ====')
            print(
                f"Trainable tensors: {len(trainable_parameters)}/"
                f"{len(all_parameters)}; parameters: {trainable_elements:,}/"
                f"{total_elements:,} ({100.0 * trainable_elements / max(total_elements, 1):.4f}%)"
            )
            for name, param in trainable_parameters:
                print('\t[TRAINABLE]', name, tuple(param.shape))

        scaler = torch.amp.GradScaler(
            enabled=(getattr(model_no_ddp.captioner, 'dtype', None) == torch.float16),
        )
        loaded_epoch, best_val_metrics = resume_if_possible(
            args.checkpoint_dir, model_no_ddp, optimizer, scaler=scaler,
        )
        args.start_epoch = loaded_epoch + 1
        do_train(
            args,
            model,
            model_no_ddp,
            optimizer,
            dataset_config,
            dataloaders,
            best_val_metrics,
            scaler=scaler,
        )

def main(local_rank, args):
    # torch.multiprocessing.spawn terminates sibling ranks with SIGTERM when
    # one rank fails.  Turn it into a Python exit so the finally block can reap
    # DataLoader children instead of leaving orphan processes behind.
    previous_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(
        signal.SIGTERM,
        lambda signum, frame: sys.exit(128 + signum),
    )
    try:
        return _main(local_rank, args)
    finally:
        children = mp.active_children()
        for child in children:
            try:
                if child.is_alive():
                    child.terminate()
            except (OSError, ValueError):
                pass
        for child in children:
            try:
                child.join(timeout=5)
                if child.is_alive():
                    child.kill()
                    child.join(timeout=1)
            except (OSError, ValueError):
                pass

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            try:
                torch.distributed.destroy_process_group()
            except Exception:
                # Preserve the original training/evaluation exception.  The
                # process is exiting, so the OS will release the local NCCL
                # resources even if the peer ranks have already disappeared.
                pass
        signal.signal(signal.SIGTERM, previous_sigterm)


def launch_distributed(args):
    world_size = args.ngpus
    if world_size < 1:
        raise ValueError("--ngpus must be at least 1.")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "P2SP requires CUDA, but this PyTorch installation cannot access a GPU."
        )
    if args.test_only and not args.test_ckpt:
        raise ValueError("--test_only requires --test_ckpt.")
    if args.test_only and not os.path.isfile(args.test_ckpt):
        raise FileNotFoundError(f"Test checkpoint not found: {args.test_ckpt}")
    visible_gpus = torch.cuda.device_count()
    if visible_gpus < world_size:
        raise RuntimeError(
            f"Requested --ngpus {world_size}, but only {visible_gpus} CUDA "
            "device(s) are visible. Check CUDA_VISIBLE_DEVICES."
        )
    if world_size == 1:
        main(local_rank=0, args=args)
    else:
        # Create a temporary directory
        torch.multiprocessing.spawn(main, nprocs=world_size, args=(args,), join=True)


if __name__ == "__main__":
    args = make_args_parser()

    # Resolve a Hub model ID once in the parent process.  Dataset/tokenizer
    # construction then receives a real local directory, so DDP ranks never
    # perform concurrent Hugging Face HTTP requests.  Prefer an existing
    # cache; only the parent downloads when the cache is absent.
    if args.vocab and not os.path.isdir(args.vocab):
        from huggingface_hub import snapshot_download
        hub_id = args.vocab
        try:
            args.vocab = snapshot_download(hub_id, local_files_only=True)
        except Exception:
            print(f"Hugging Face cache miss for {hub_id}; downloading once before DDP spawn.")
            args.vocab = snapshot_download(hub_id)
        print(f"Using local Hugging Face snapshot: {args.vocab}")

    torch.backends.cudnn.benchmark = True

    # Do not silently fall back to Linux fork after CUDA-capable modules have
    # been imported.  DataLoader also specifies spawn explicitly.
    set_start_method("spawn", force=True)
    launch_distributed(args)
