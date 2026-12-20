#!/bin/bash
#SBATCH --partition=global
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00

set -euo pipefail
: "${SLURM_JOB_ID:?Submit using bash bash/submit_slurm.sh}"
: "${CGEC_PROJECT_DIR:?Missing project path}"
: "${CGEC_PYTHON:?Missing training Python}"
stage="${1:-check}"
export PATH="$(dirname "$CGEC_PYTHON"):$PATH"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export CGEC_PREPROCESS_WORKERS="${SLURM_CPUS_PER_TASK:-8}"
export CGEC_DATASET_DIR="$CGEC_PROJECT_DIR/logs/slurm/${SLURM_JOB_ID}-data"
mkdir -p "$CGEC_DATASET_DIR"
cd "$CGEC_PROJECT_DIR/bash"
printf 'Job: %s\nNode: %s\nStage: %s\nPython: %s\nCUDA_VISIBLE_DEVICES: %s\n' \
    "$SLURM_JOB_ID" "$(hostname)" "$stage" "$CGEC_PYTHON" "${CUDA_VISIBLE_DEVICES:-unset}"

# Verify the assigned GPU inside a Slurm job step before expensive training.
srun --ntasks=1 "$CGEC_PYTHON" -c '
import torch
print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda)
assert torch.cuda.is_available(), "CUDA is unavailable in this environment"
assert torch.cuda.device_count() == 1, "This launcher expects exactly one visible GPU"
print("GPU:", torch.cuda.get_device_name(0))
print("VRAM GiB:", torch.cuda.get_device_properties(0).total_memory / 2**30)
print("BF16:", torch.cuda.is_bf16_supported())
'
if [[ "$stage" == check ]]; then exit 0; fi

# Per-job registry: avoid modifying the shared dataset_info.json while jobs run.
"$CGEC_PYTHON" - <<'PY'
import json
import os
from pathlib import Path
root = Path(os.environ['CGEC_PROJECT_DIR'])
info = json.loads((root / 'data/dataset_info.json').read_text(encoding='utf-8'))
info['my_cgec_stage1']['file_name'] = os.environ.get('CGEC_TRAIN_DATA', '')
info['my_cgec_valid']['file_name'] = os.environ['CGEC_VALID_DATA']
info['my_cgec_test']['file_name'] = os.environ['CGEC_TEST_DATA']
info['my_cgec_epo']['file_name'] = os.environ['CGEC_PAIR_DATA']
info['my_cgec_epo_valid']['file_name'] = os.environ['CGEC_VALID_PAIR_DATA']
destination = Path(os.environ['CGEC_DATASET_DIR']) / 'dataset_info.json'
destination.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
PY
case "$stage" in
    sft) script=train_cgec_sft_stage1.sh ;;
    sample) script=cgec_pairwise_sampling.sh ;;
    epo) script=train_cgec_epo.sh ;;
    dpo) script=train_cgec_dpo.sh ;;
    full) script=run_my_cgec_stage1_epo_stage2.sh ;;
    *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
srun --ntasks=1 bash "$script"
