#!/usr/bin/env bash
SPT3DLLM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd -- "$SPT3DLLM_ROOT"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONWARNINGS='ignore:semaphore_tracker:UserWarning'
export MKL_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export OMP_NUM_THREADS=2

python scripts/qwen2.5-3b/diagnose_scanqa_superpoints.py \
    --checkpoint ckpts/new_experiments/gaijin18/experiment11_to_scanqa_gt/checkpoint_best.pth \
    --root_dir "${P2SP_DATA_DIR:-/home/shaojie/data/scannet/preprocessing_data_full2cm}" \
    --ezsp_partition_ckpt ckpts/preprocessing_ckpt/panoptic_weights/ezsp_partition.pth \
    --ezsp_semantic_ckpt ckpts/preprocessing_ckpt/panoptic_weights/ezsp_panoptic.pth \
    --output_dir outputs/scanqa_superpoint_diagnosis \
    --max_model_samples 512 \
    --probe_epochs 40 \
    --device cuda
