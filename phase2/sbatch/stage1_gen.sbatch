#!/bin/bash
# Stage 1 generation training on ONE GPU type: 9 runs (attn, bank0+beta, bank64 x 3 seeds), ~5 min each on a P100.
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --job-name=bs-p2-s1-gen
set -euo pipefail
source "$PHASE2_DIR/env.sh"
brainswap_require_carc_config
cd "$PHASE2_DIR"
echo "host $(hostname)  job ${SLURM_JOB_ID}  git $(git rev-parse HEAD)"; nvidia-smi --query-gpu=name --format=csv,noheader
$PY scripts/run_all.py --stage 1 --part gen --device cuda --paths carc
