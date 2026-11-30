#!/bin/bash
# Stage 1 classification training on CPU: 64 runs split into 16 array shards (4 runs each).
# Submit with sbatch/submit_stage1.sh (it fills in account, partition and log paths from env.sh).
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --array=1-16
#SBATCH --job-name=bs-p2-s1-cls
set -euo pipefail
source "$PHASE2_DIR/env.sh"
brainswap_require_carc_config
cd "$PHASE2_DIR"
echo "host $(hostname)  job ${SLURM_JOB_ID}  task ${SLURM_ARRAY_TASK_ID}/${SLURM_ARRAY_TASK_COUNT}  git $(git rev-parse HEAD)"
$PY scripts/run_all.py --stage 1 --part cls --device cpu --paths carc \
    --shard "${SLURM_ARRAY_TASK_ID}/${SLURM_ARRAY_TASK_COUNT}"
