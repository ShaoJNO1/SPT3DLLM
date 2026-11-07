#!/usr/bin/env bash
SPT3DLLM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd -- "$SPT3DLLM_ROOT"

export PYTHONWARNINGS='ignore:semaphore_tracker:UserWarning'
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS=1
NGPUS="${NGPUS:-4}"
BATCHSIZE_PER_GPU="${BATCHSIZE_PER_GPU:-1}"

python main.py \
    --root_dir "${P2SP_DATA_DIR:-/home/shaojie/data/scannet/preprocessing_data_full2cm}" \
    --use_color --no_height \
    --detector p2sp \
    --captioner p2sp \
    --lora_enable \
    --lora_start_layer 0 \
    --lora_num_layers 8 \
    --freeze_detector \
    --freeze_llm \
    --checkpoint_dir ckpts/new_experiments/gaijin18/experiment11_to_scanqa_gt \
    --test_ckpt ckpts/new_experiments/gaijin18/experiment11_to_scanqa_gt/checkpoint_best.pth \
    --ezsp_partition_ckpt ckpts/preprocessing_ckpt/panoptic_weights/ezsp_partition.pth \
    --ezsp_semantic_ckpt ckpts/preprocessing_ckpt/panoptic_weights/ezsp_panoptic.pth \
    --dataset unified_scanqa \
    --vocab Qwen/Qwen2.5-3B-Instruct \
    --dist_url tcp://localhost:34567 \
    --criterion 'scanqa_CiDEr' \
    --batchsize_per_gpu "$BATCHSIZE_PER_GPU" --ngpus "$NGPUS" \
    --max_des_len 256 \
    --max_prompts 1 \
    --use_beam_search \
    --test_only

