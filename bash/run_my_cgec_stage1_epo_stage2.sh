#!/bin/bash
set -euo pipefail

echo "==================== Stage 1: SFT ===================="
bash train_cgec_sft_stage1.sh

echo "==================== EPO data preparation ===================="
bash cgec_pairwise_sampling.sh

echo "==================== Stage 2: EPO ===================="
bash train_cgec_epo.sh

echo "Done."
