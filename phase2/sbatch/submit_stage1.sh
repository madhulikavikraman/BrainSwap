#!/bin/bash
# Submit all of Stage 1 on CARC:  bash phase2/sbatch/submit_stage1.sh
# Classification array (CPU) + generation (GPU), then scoring once both finish.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../env.sh"
brainswap_require_carc_config
mkdir -p "$BRAINSWAP_ROOT/logs/slurm"
common=(--account="$SLURM_ACCOUNT" --export=ALL,PHASE2_DIR="$PHASE2_DIR"
        --output="$BRAINSWAP_ROOT/logs/slurm/%x-%A_%a.out")
cls=$(sbatch --parsable "${common[@]}" --partition="$CPU_PARTITION" "$HERE/stage1_cls.sbatch")
gen=$(sbatch --parsable "${common[@]}" --partition="$GPU_PARTITION" --gres="$GPU_GRES" "$HERE/stage1_gen.sbatch")
score=$(sbatch --parsable "${common[@]}" --partition="$CPU_PARTITION" \
        --dependency=afterany:${cls}:${gen} "$HERE/stage1_score.sbatch")
echo "submitted: classification $cls (16 tasks), generation $gen, scoring $score (after both)"
echo "watch: squeue -u \$USER    progress: \$PY $PHASE2_DIR/scripts/run_all.py --stage 1 --list --paths carc"
