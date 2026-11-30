#!/bin/bash
# Slurm array task: runs line $SLURM_ARRAY_TASK_ID of the configs file given as $1.
#SBATCH --account=xiangren_1987
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
source scripts/env.sh
cd "$ROOT"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
nvidia-smi -L || true
"$PY" src/run.py --configs "$1"
