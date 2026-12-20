#!/bin/bash
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
fi

base_model="${CGEC_BASE_MODEL:-/home/s202507015/workspace/models/modelscope/models/qwen/Qwen2___5-7B-Instruct}"
lora_model="../saves/qwen7b-my-cgec-stage1"
full_model_dir="${CGEC_SFT_MODEL:-../saves/qwen7b-my-cgec-stage1-full}"
train_data="${CGEC_TRAIN_DATA:-../data/prepared/train.json}"
valid_data="${CGEC_VALID_DATA:-../data/prepared/valid.json}"
epo_output="${CGEC_PAIR_DATA:-../data/my_cgec_stage1_multi_predict.json}"
valid_output="${CGEC_VALID_PAIR_DATA:-../data/my_cgec_valid_multi_predict.json}"
mkdir -p "$(dirname "$epo_output")"
mkdir -p "$(dirname "$valid_output")"
[[ -f "$train_data" && -f "$valid_data" ]] || { echo 'Run python utils/prepare_cgec_data.py from the project root first.' >&2; exit 2; }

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

echo "--------------sampling validation preferences (no test data)----------------------"
python ../utils/cgec_vllm_output_multi_seqs.py \
    --data_dir "${valid_data}" \
    --output_dir "${valid_output}" \
    --model_name "${full_model_dir}"
