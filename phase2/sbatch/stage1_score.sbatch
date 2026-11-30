#!/bin/bash
# Stage 1 test scoring + reproduction report. Runs after training (submit_stage1.sh adds the dependency).
# Classification is scored on CPU (it was trained on CPU); generation scoring uses CPU too (~10 min).
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --job-name=bs-p2-s1-score
set -euo pipefail
source "$PHASE2_DIR/env.sh"
brainswap_require_carc_config
cd "$PHASE2_DIR"
echo "host $(hostname)  job ${SLURM_JOB_ID}  git $(git rev-parse HEAD)"
$PY scripts/run_all.py --stage 1 --part score --device cpu --paths carc
$PY scripts/run_all.py --stage 1 --part compare --paths carc
