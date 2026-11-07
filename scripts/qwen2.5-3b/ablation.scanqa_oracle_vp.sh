#!/usr/bin/env bash
SPT3DLLM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd -- "$SPT3DLLM_ROOT"

export PYTHONWARNINGS='ignore:semaphore_tracker:UserWarning'
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export MKL_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export OMP_NUM_THREADS=2
NGPUS="${NGPUS:-2}"
BATCHSIZE_PER_GPU="${BATCHSIZE_PER_GPU:-4}"

python main.py \
    --root_dir "${P2SP_DATA_DIR:-/home/shaojie/data/scannet/preprocessing_data_full2cm}" \
    --base_lr 1e-4 \
    --final_lr 1e-6 \
    --warm_lr_epochs 1 \
    --use_color --no_height \
    --detector p2sp \
    --captioner p2sp \
    --freeze_detector \
    --freeze_llm \
    --use_beam_search \
    --max_des_len 256 \
    --max_prompts 32 \
    --dataset unified_scanqa_oracle_vp \
    --vocab Qwen/Qwen2.5-3B-Instruct \
    --max_epoch 32 \
    --start_eval_after 19999 \
    --eval_every_iteration 10000 \
    --criterion 'scanqa_CiDEr' \
    --ezsp_partition_ckpt ckpts/preprocessing_ckpt/panoptic_weights/ezsp_partition.pth \
    --ezsp_semantic_ckpt ckpts/preprocessing_ckpt/panoptic_weights/ezsp_panoptic.pth \
    --checkpoint_dir ckpts/new_experiments/scanqa_oracle_vp \
    --save_every 10000 \
    --batchsize_per_gpu "$BATCHSIZE_PER_GPU" \
    --ngpus "$NGPUS" \
    --dist_url tcp://localhost:11882
