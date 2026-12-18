#!/bin/bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

base_model="path2"
lora_model="../saves/qwen7b-my-cgec-stage1"
full_model_dir="../saves/qwen7b-my-cgec-stage1-full"
train_data="path/a.json"
epo_output="../data/my_cgec_stage1_multi_predict.json"

if [ ! -f "${full_model_dir}/config.json" ]; then
    echo "----------------------------merge stage1 lora weight----------------------------"
    python ../src/export_model.py \
        --model_name_or_path "${base_model}" \
        --adapter_name_or_path "${lora_model}" \
        --template cgec \
        --finetuning_type lora \
        --export_dir "${full_model_dir}" \
        --export_size 2 \
        --export_legacy_format False
else
    echo "----------------------------stage1 full model already exists----------------------------"
fi

echo "--------------using vllm to infer train for output multi seqs----------------------"
python ../utils/cgec_vllm_output_multi_seqs.py \
    --data_dir "${train_data}" \
    --output_dir "${epo_output}" \
    --model_name "${full_model_dir}"
