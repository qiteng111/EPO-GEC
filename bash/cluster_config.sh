#!/bin/bash
# Run: conda activate epo
export CGEC_CONDA_PREFIX="${CGEC_CONDA_PREFIX:-/home/s202507015/.conda/envs/epo}"
export CGEC_PROJECT_DIR="${CGEC_PROJECT_DIR:-/home/s202507015/workspace/EPO-GEC}"
export CGEC_BASE_MODEL="${CGEC_BASE_MODEL:-/home/s202507015/workspace/models/modelscope/models/qwen/Qwen2___5-7B-Instruct}"
export CGEC_TRAIN_DATA="${CGEC_TRAIN_DATA:-${CGEC_PROJECT_DIR}/data/prepared/train.json}"
export CGEC_VALID_DATA="${CGEC_VALID_DATA:-${CGEC_PROJECT_DIR}/data/prepared/valid.json}"
export CGEC_TEST_DATA="${CGEC_TEST_DATA:-${CGEC_PROJECT_DIR}/data/prepared/test.json}"
export CGEC_SFT_MODEL="${CGEC_SFT_MODEL:-${CGEC_PROJECT_DIR}/saves/qwen7b-my-cgec-stage1-full}"
export CGEC_PAIR_DATA="${CGEC_PAIR_DATA:-${CGEC_PROJECT_DIR}/data/my_cgec_stage1_multi_predict.json}"
export CGEC_VALID_PAIR_DATA="${CGEC_VALID_PAIR_DATA:-${CGEC_PROJECT_DIR}/data/my_cgec_valid_multi_predict.json}"
