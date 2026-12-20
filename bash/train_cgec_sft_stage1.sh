#!/bin/bash
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
fi

model_name_or_path="${CGEC_BASE_MODEL:-/home/s202507015/workspace/models/modelscope/models/qwen/Qwen2___5-7B-Instruct}"
dataset="my_cgec_stage1"
lr=3e-5
output_dir="qwen7b-my-cgec-stage1"

mkdir -p "../saves/${output_dir}"
cp "$0" "../saves/${output_dir}/"

accelerate launch --num_processes 1 ../src/train_bash.py \
    --stage sft \
    --model_name_or_path "${model_name_or_path}" \
    --do_train \
    --dataset_dir "${CGEC_DATASET_DIR:-../data}" \
    --dataset "${dataset}" \
    --val_dataset my_cgec_valid \
    --preprocessing_num_workers "${CGEC_PREPROCESS_WORKERS:-8}" \
    --cutoff_len 200 \
    --template cgec \
    --finetuning_type lora \
    --lora_rank 32 \
    --lora_target all \
    --output_dir "../saves/${output_dir}" \
    --overwrite_cache \
    --overwrite_output_dir \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 8 \
    --evaluation_strategy "steps" \
    --eval_steps 0.05 \
    --save_strategy "steps" \
    --save_steps 0.05 \
    --save_only_model True \
    --num_train_epochs 5 \
    --warmup_ratio 0.1 \
    --report_to "tensorboard" \
    --learning_rate "${lr}" \
    --lr_scheduler_type cosine \
    --logging_steps 10 \
    --plot_loss \
    --bf16 \
    --log_level info \
    2>&1 | tee "../saves/${output_dir}/${output_dir}.log"
