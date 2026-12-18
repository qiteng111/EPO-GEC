#!/bin/bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

base_model="${BASE_MODEL:-path2}"
lora_model="${LORA_MODEL:-../saves/qwen7b-my-cgec-stage1}"
export_dir="${EXPORT_DIR:-../saves/qwen7b-my-cgec-stage1-full}"
template="${TEMPLATE:-cgec}"

echo "----------------------------merge lora weight----------------------------"
python ../src/export_model.py \
    --model_name_or_path "${base_model}" \
    --adapter_name_or_path "${lora_model}" \
    --template "${template}" \
    --finetuning_type lora \
    --export_dir "${export_dir}" \
    --export_size 2 \
    --export_legacy_format False
