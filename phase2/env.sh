# Source this before running anything on CARC (optional elsewhere):   source phase2/env.sh
# Every value can be overridden by exporting it first. The four TODO values must be set
# for YOUR account before the first CARC job; on a laptop or Colab you can ignore them.
#
# Phase 1 used a teammate's folders. They are kept here ONLY as a record; do not write there:
#   ROOT = /project2/xiangren_1987/athota/brainswap-p2           (Anuvik's project folder)
#   PY   = /project2/xiangren_1987/rshashid/group27-brainswap/env/bin/python   (Roshan's env)
#   original checkpoints: /project2/xiangren_1987/athota/brainswap-p2/results/  (read-only)

_PHASE2_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"

# TODO(1) where Phase 2 data/results/logs live on CARC (your own folder under the project)
export BRAINSWAP_ROOT="${BRAINSWAP_ROOT:-TODO_SET_ME/project2/xiangren_1987/<your-netid>/brainswap-phase2}"
# TODO(2) python with torch (create with: python -m venv $BRAINSWAP_ROOT/.venv && pip install -r phase2/requirements.txt)
export PY="${PY:-TODO_SET_ME/$BRAINSWAP_ROOT/.venv/bin/python}"
# TODO(3) Slurm account and (4) partitions; confirm with the TA / `sacctmgr show assoc user=$USER`
export SLURM_ACCOUNT="${SLURM_ACCOUNT:-TODO_SET_ME_xiangren_1987}"
export CPU_PARTITION="${CPU_PARTITION:-main}"
export GPU_PARTITION="${GPU_PARTITION:-gpu}"
export GPU_GRES="${GPU_GRES:-gpu:p100:1}"          # pin ONE GPU type for every paired comparison

# Not secrets, just defaults
export PHASE2_DIR="$_PHASE2_DIR"
export BRAINSWAP_PATHS="${BRAINSWAP_PATHS:-auto}"   # local | colab | carc | auto | <yaml>
export HF_HOME="${HF_HOME:-${BRAINSWAP_ROOT/#TODO_SET_ME*/$_PHASE2_DIR}/.hf_cache}"
export PYTORCH_ENABLE_MPS_FALLBACK=1                # Apple MPS: run missing ops on CPU
export PYTHONUNBUFFERED=1
# Login nodes limit threads: 1 there, the job's CPU count inside Slurm
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-${OMP_NUM_THREADS:-1}}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"

# Refuse to run a CARC job with placeholders still in place
brainswap_require_carc_config() {
  local bad=0
  for v in BRAINSWAP_ROOT PY SLURM_ACCOUNT; do
    eval "val=\"\$$v\""                          # portable (bash + zsh) indirect expansion
    case "$val" in TODO_SET_ME*) echo "env.sh: $v is not set (still TODO)" >&2; bad=1;; esac
  done
  [ $bad -eq 0 ] || return 1
  [ -x "$PY" ] || { echo "env.sh: PY=$PY is not executable" >&2; return 1; }
}
