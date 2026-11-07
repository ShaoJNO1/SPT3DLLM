#!/usr/bin/env bash
SPT3DLLM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd -- "$SPT3DLLM_ROOT"

export PYTHONWARNINGS='ignore:semaphore_tracker:UserWarning'
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python main.py \
    --root_dir "${P2SP_DATA_DIR:-/home/shaojie/data/scannet/preprocessing_data_full2cm}" \
    --base_lr 3e-5 \
    --final_lr 3e-6 \
    --warm_lr_epochs 1 \
    --use_color --no_height \
    --detector p2sp \
    --captioner p2sp \
    --lora_enable \
    --lora_start_layer 0 \
    --lora_num_layers 8 \
    --no_gradient_checkpointing \
    --attn_start_layer 0 \
    --freeze_detector \
    --max_des_len 1024 \
    --use_beam_search \
    --max_prompts 1 \
    --dataset unified_scanqa,unified_sqa3d,unified_densecap_nr3d,unified_densecap_scanrefer \
    --vocab Qwen/Qwen2.5-3B-Instruct \
    --max_epoch 32 \
    --start_eval_after -1 \
    --eval_every_iteration 30443 \
    --criterion 'scanrefer_CiDEr@0.5' \
    --checkpoint_dir ckpts/new_experiments/gaijin18/experiment11_train_generalist \
    --ezsp_partition_ckpt ckpts/preprocessing_ckpt/panoptic_weights/ezsp_partition.pth \
    --ezsp_semantic_ckpt ckpts/preprocessing_ckpt/panoptic_weights/ezsp_panoptic.pth \
    --save_every 30443 \
    --batchsize_per_gpu 1 \
    --ngpus 4 \
    --dist_url tcp://localhost:12345
