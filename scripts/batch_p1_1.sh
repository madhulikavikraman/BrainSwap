#!/bin/bash
# Plan 1 batch 1: Dev capability gate, retrieval diagnostic and full-stream timing pilot.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$ROOT"
if ! git diff --quiet HEAD -- src scripts manifests requirements.txt; then
    echo "tracked sources are modified; commit or discard before a scored batch" >&2
    exit 1
fi
"$PY" src/make_batch.py p1_1
configs=results/batch_p1_1/configs.jsonl
n=$(wc -l < "$configs")
echo "jobs: $n array tasks, each 1 GPU, requested wall time 0.5 h (upper bound $((n / 2)) GPU-hours requested)"
echo "runtime is unmeasured on CARC; this batch is the measurement"
mkdir -p logs
job=$(sbatch --parsable --array=0-$((n - 1)) --job-name=bs-p1-1 scripts/job.sh "$configs")
echo "$job" >> results/batch_p1_1/job_ids.txt
echo "submitted job $job"
