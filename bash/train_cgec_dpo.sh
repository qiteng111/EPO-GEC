#!/bin/bash
set -euo pipefail

# Standard DPO baseline: reuse the EPO model, preference data and training budget.
# custom_dpo_pair reduces to standard sigmoid DPO with edit masks off and margin 0.
# Reuse existing SFT weights and sampled data; do not resample for this comparison.
# Run from EPO-GEC/bash: bash train_cgec_dpo.sh

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
fi

model_name_or_path="${CGEC_SFT_MODEL:-../saves/qwen7b-my-cgec-stage1-full}"
dataset="my_cgec_epo"
pref_loss=sigmoid
use_length_normalized=false
beta=0.5
ftx=0.0
use_edit_mask=false
pivot_token_weight=10
edit_token_weight=5
normal_token_weight=1
pref_margin=0.0
warmup_ratio=0.1
lr=5e-7
output_dir="qwen7b-my-cgec-dpo-stage2"

mkdir -p "../saves/${output_dir}"
cp "$0" "../saves/${output_dir}/"

accelerate launch --num_processes 1 ../src/train_bash.py \
    --stage custom_dpo_pair \
    --pref_loss "${pref_loss}" \
    --pref_beta "${beta}" \
    --pref_ftx "${ftx}" \
    --use_edit_mask "${use_edit_mask}" \
    --use_length_normalized "${use_length_normalized}" \
    --pivot_token_weight "${pivot_token_weight}" \
    --edit_token_weight "${edit_token_weight}" \
    --normal_token_weight "${normal_token_weight}" \
    --pref_margin "${pref_margin}" \
    --model_name_or_path "${model_name_or_path}" \
    --do_train \
    --dataset_dir "${CGEC_DATASET_DIR:-../data}" \
    --dataset "${dataset}" \
    --val_dataset my_cgec_epo_valid \
    --preprocessing_num_workers "${CGEC_PREPROCESS_WORKERS:-8}" \
    --cutoff_len 200 \
    --template cgec \
    --finetuning_type lora \
    --lora_rank 32 \
    --lora_target all \
    --output_dir "../saves/${output_dir}" \
    --overwrite_cache \
    --overwrite_output_dir \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --evaluation_strategy "steps" \
    --eval_steps 0.125 \
    --save_strategy "steps" \
    --save_steps 0.125 \
    --save_only_model True \
    --num_train_epochs 3 \
    --report_to "tensorboard" \
    --learning_rate "${lr}" \
    --lr_scheduler_type cosine \
    --logging_steps 1 \
    --plot_loss \
    --bf16 \
    --warmup_ratio "${warmup_ratio}" \
    --log_level info \
    2>&1 | tee "../saves/${output_dir}/${output_dir}.log"
