# Running BrainSwap on CARC

USC's CARC cluster runs scored experiments. The agent writing code has no CARC access. It prepares reviewable scripts; the user commits/pushes them, runs jobs on CARC and transfers results back. The agent commits or pushes only when explicitly asked. This document specifies the round trip and job interface implemented in `scripts/`; it does not claim current cluster access.

[Plan 1](../research/next-steps.md#plan-1-benchmark-baselines-and-the-carc-round-trip) provides `scripts/setup.sh`, `scripts/job.sh` (the Slurm array task), `scripts/batch_p1_1.sh` (the Dev pilot) and `scripts/collect.sh`. These scripts have only been checked locally; they have not run on CARC.

## What is known about the cluster

These historical settings come from the group's midterm scripts/logs at commit [`1e5f89b`](https://github.com/madhulikavikraman/BrainSwap/tree/1e5f89b/CSCI-544%20Project-27/brainswap-phase2-code). Confirm current account, partition, environment and allocation before submission; no live cluster verification has been performed for this research review.

| Item | Value |
|---|---|
| Slurm account | `xiangren_1987` |
| CPU partition | `main` |
| GPU partition | `gpu`, requested with `--gres=gpu:1`; the midterm jobs got a Tesla P100 16 GB |
| Project storage | `/project2/xiangren_1987/<user>/`; the home directory quota is small |
| Internet | Available on login nodes only. Downloads (pip packages, Hugging Face models, datasets) happen during setup, not inside jobs. |
| Login nodes | Light work only. Thread counts are limited there; anything heavy goes through Slurm. |
| Python | The group shares an environment with PyTorch at `/project2/xiangren_1987/rshashid/group27-brainswap/env`. Extra packages go into a private `pylib/` with `pip install --target`, never into the shared environment. |

The midterm notes say the group's GPU hours were nearly used up. Check the remaining allocation before the first GPU batch.

## One-time setup (user, on CARC)

1. Log in to CARC.
2. Make sure `git push` to the GitHub repository works from CARC, with an SSH key or a token.
3. Clone the repository into project storage:
   ```bash
   cd /project2/xiangren_1987/<user>/
   git clone git@github.com:madhulikavikraman/BrainSwap.git brainswap
   cd brainswap && git checkout research/brain-inspired-llm-review
   ```
4. Copy `scripts/env.example.sh` to `scripts/env.sh` and fill in the placeholders: your `ROOT` and the Python path. `env.sh` is gitignored, so personal paths stay off GitHub.
5. Run the setup once, on the login node:
   ```bash
   bash scripts/setup.sh
   ```
   It prints the existing Python/PyTorch/CUDA/numpy versions and supported GPU architectures, installs the pinned `requirements.txt` into the private `pylib/` without dependencies (torch and numpy stay those of the shared environment), downloads the pinned model revisions into `$ROOT/.hf_cache`, verifies `manifests/SHA256SUMS` and runs one short smoke stream on CPU. The code needs Python 3.10 or later. The text distractors are embedded in the committed manifests, so no dataset is downloaded. Record the printed versions; `peft` is added only for the approved consolidation extension. Alternative models require an explicit development decision within the plan cap. Time a complete stream in a scheduled job, not on the login node.

## Each round trip

| Step | Who | What |
|---|---|---|
| 1 | Agent, then user | Agent prepares `scripts/batch_<plan>_<n>.sh`, exact run command, job count and cost projection from a measured pilot; user reviews, commits and pushes |
| 2 | User | `git pull && bash scripts/batch_<plan>_<n>.sh`, which submits the Slurm jobs and prints their ids |
| 3 | User | Waits until `squeue -u $USER` shows none of the batch's jobs |
| 4 | User | `bash scripts/collect.sh`, review collected results/logs, then commit and push those artifacts |
| 5 | Agent | Fetches/inspects transferred artifacts without overwriting local changes, checks completeness, writes `results/status.md`, and prepares a fix or next batch within the current plan |

If a job fails, still run step 4. The agent diagnoses the failure from the pushed logs.

The test script, `scripts/test_<plan>.sh`, follows the same steps after the current plan's configuration is frozen on validation. It accepts only that plan's untouched test partition (`Test-P1`, `Test-P2` or `Test-P3`). A completed plan is a boundary: report the result and wait for approval before starting the next.

## Conventions for job scripts (agent)

- **Header.** Every job sets:
  - `--account=xiangren_1987`, and `--partition=gpu --gres=gpu:1` or `--partition=main`
  - explicit `--cpus-per-task`, `--mem` and `--time`
  - `--job-name=bs-<plan>-<batch>`
  - `--output=logs/%x-%A_%a.out`
- **Job arrays.** A batch is one or a few Slurm job arrays. The task id maps to a configuration through a config file the batch script writes, `results/batch_<plan>_<n>/configs.jsonl`, not through shell arithmetic.
- **Environment.** Jobs `source scripts/env.sh`, use the pinned private packages and set `HF_HUB_OFFLINE=1`. Thread variables come from `SLURM_CPUS_PER_TASK`. Check supported dtype/device settings rather than assuming BF16 support on a historical P100.
- **Provenance.** Each job records config/hash, source commit, dependency/model/tokenizer revisions, split hash and seeds; GPU jobs also record device name. Scored jobs reject modified tracked source/config inputs. Generated run configurations are individually hashed; logs/cache/output directories are not source inputs. Smoke runs are explicitly labeled and cannot enter efficacy summaries.
- **Test lock.** Validation entry points reject test paths. Test entry points verify partition/content hashes, the frozen policy/metric/source/configuration manifest and the expected plan identity before loading test streams. The freeze lists every planned seed and primary contrast. A mismatch stops the job. Infrastructure retries preserve the original attempt and cannot silently alter scientific settings.
- **Outputs.** Each run writes `results/batch_<plan>_<n>/<run_id>/summary.json` and `metrics.jsonl`. Checkpoints and adapters stay on CARC under `$ROOT/checkpoints/` and are never committed.
- **Cost.** Print job count, requested GPU hours, measured runtime projection and declared headroom before submission. Check the remaining plan cap, including failed attempts and pilot jobs. Log actual elapsed time; requested wall time is not measured consumption.
- **Pre-flight.** Before handover, run the entry point on a tiny local CPU configuration. A full-stream pilot on the actual CARC device is required before projecting a sweep; local smoke time is not its substitute.

## What `collect.sh` collects for user transfer

- `results/ledger.jsonl`, with one line per run attempt: provenance/configuration, stream/training seeds, metrics, Slurm job id, device and status. Stable run/attempt IDs make collection idempotent and prevent duplicate resubmissions from counting as extra seeds.
- Each run's `summary.json` and `metrics.jsonl`.
- `logs/` for the batch's jobs, including failed ones.
- The `sacct` state of each job: completed, failed or timed out, with elapsed time.

An efficacy aggregate includes a run only if scheduler state is `COMPLETED`, the success marker/summary is valid, all expected events/queries/seeds are present and hashes match. Partial, failed or timed-out attempts remain in the ledger with their status and logs, never as successful zero scores or silently missing replicates. `collect.sh` prepares files and does not commit or push them.

Nothing larger than a few megabytes is committed.
