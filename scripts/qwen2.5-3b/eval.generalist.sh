#!/usr/bin/env bash
SPT3DLLM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd -- "$SPT3DLLM_ROOT"

export PYTHONWARNINGS='ignore:semaphore_tracker:UserWarning'
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export MKL_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export OMP_NUM_THREADS=2

# Default parameter values
CHECKPOINT_DIR="ckpts/new_experiments/gaijin18/experiment11_train_generalist"
BATCHSIZE_PER_GPU=1
NGPUS=4

# Parse command-line arguments
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --checkpoint_dir) CHECKPOINT_DIR="$2"; shift ;;
        --batchsize_per_gpu) BATCHSIZE_PER_GPU="$2"; shift ;;
        --ngpus) NGPUS="$2"; shift ;;
        *) echo "Unknown parameter passed: $1"; exit 1 ;;
    esac
    shift
done

# Run the Python script with the provided parameters
python main.py \
    --root_dir "${P2SP_DATA_DIR:-/home/shaojie/data/scannet/preprocessing_data_full2cm}" \
    --mask3d_root /home/shaojie/data/Mask3D \
    --use_color --no_height \
    --detector p2sp \
    --captioner p2sp \
    --lora_enable \
    --lora_start_layer 0 \
    --lora_num_layers 8 \
    --no_gradient_checkpointing \
    --attn_start_layer 0 \
    --freeze_detector \
    --checkpoint_dir "$CHECKPOINT_DIR" \
    --test_ckpt "$CHECKPOINT_DIR/checkpoint_best.pth" \
    --ezsp_partition_ckpt ckpts/preprocessing_ckpt/panoptic_weights/ezsp_partition.pth \
    --ezsp_semantic_ckpt ckpts/preprocessing_ckpt/panoptic_weights/ezsp_panoptic.pth \
    --dataset unified_scanqa,unified_sqa3d,unified_densecap_nr3d,unified_densecap_scanrefer \
    --vocab Qwen/Qwen2.5-3B-Instruct \
    --dist_url tcp://localhost:34567 \
    --criterion 'scanrefer_CiDEr@0.5' \
    --batchsize_per_gpu "$BATCHSIZE_PER_GPU" --ngpus "$NGPUS" \
    --max_des_len 256 \
    --max_prompts 1 \
    --use_beam_search \
    --test_only
