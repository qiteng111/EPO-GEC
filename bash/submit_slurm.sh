#!/bin/bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/cluster_config.sh"
stage="${1:-check}"
if (( $# > 0 )); then shift; fi
case "$stage" in
    check|sft|sample|epo|dpo|full) ;;
    *) echo 'Usage: bash bash/submit_slurm.sh {check|sft|sample|epo|dpo|full} [sbatch options]' >&2; exit 2 ;;
esac
command -v sbatch >/dev/null
if [[ "${CONDA_PREFIX:-}" != "$CGEC_CONDA_PREFIX" ]]; then
    echo "Activate the training environment first: conda activate $CGEC_CONDA_PREFIX" >&2
    exit 2
fi
export CGEC_PYTHON="${CGEC_CONDA_PREFIX}/bin/python"
[[ -x "$CGEC_PYTHON" ]]
[[ -d "$CGEC_PROJECT_DIR/bash" ]]
if [[ "$stage" == sft || "$stage" == sample || "$stage" == full ]]; then
    if [[ "$CGEC_TRAIN_DATA" != /* || ! -f "$CGEC_TRAIN_DATA" ]]; then
        echo 'Set CGEC_TRAIN_DATA to the absolute path of your source/target JSON file.' >&2
        exit 2
    fi
    [[ -f "$CGEC_BASE_MODEL/config.json" ]] || { echo "Model config missing: $CGEC_BASE_MODEL/config.json" >&2; exit 2; }
    [[ "$CGEC_VALID_DATA" == /* && -f "$CGEC_VALID_DATA" ]] || { echo 'Validation data missing; run python utils/prepare_cgec_data.py.' >&2; exit 2; }
fi
if [[ "$stage" == sample ]]; then
    [[ -f "$CGEC_SFT_MODEL/config.json" || -f "$CGEC_PROJECT_DIR/saves/qwen7b-my-cgec-stage1/adapter_config.json" ]] || {
        echo 'SFT adapter missing; complete the sft stage before sampling.' >&2
        exit 2
    }
fi
if [[ "$stage" == epo || "$stage" == dpo ]]; then
    [[ -f "$CGEC_SFT_MODEL/config.json" ]] || { echo 'Run SFT and sample/export first.' >&2; exit 2; }
    [[ -f "$CGEC_PAIR_DATA" ]] || { echo 'Preference data missing; run sample first.' >&2; exit 2; }
    [[ -f "$CGEC_VALID_PAIR_DATA" ]] || { echo 'Validation preference data missing; run sample first.' >&2; exit 2; }
fi
mkdir -p "$CGEC_PROJECT_DIR/logs/slurm"
cd "$CGEC_PROJECT_DIR"
# Slurm sets GPU visibility for the allocation; do not export a login-node GPU choice.
unset CUDA_VISIBLE_DEVICES
sbatch --export=ALL --job-name="cgec-${stage}" \
    --output="$CGEC_PROJECT_DIR/logs/slurm/%x-%j.out" \
    --error="$CGEC_PROJECT_DIR/logs/slurm/%x-%j.err" \
    "$@" "$CGEC_PROJECT_DIR/bash/cgec.slurm" "$stage"
