#!/bin/bash
# Gather scheduler states and logs for every submitted batch, then rebuild results/ledger.jsonl.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$ROOT"
for ids in results/batch_*/job_ids.txt; do
    dir=$(dirname "$ids")
    mkdir -p "$dir/logs"
    : > "$dir/sacct.txt"
    while read -r job; do
        sacct -j "$job" -P -n --format=JobID,State,Elapsed,ExitCode >> "$dir/sacct.txt"
        cp logs/*-"$job"_*.out "$dir/logs/" 2>/dev/null || true
    done < "$ids"
done
"$PY" src/collect.py
echo "review results/ before committing; this script does not commit or push"
