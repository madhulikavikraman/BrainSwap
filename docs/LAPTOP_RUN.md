# Laptop run: instructions for Claude

You're Claude, running on the user's laptop with an RTX 5060 (8 GB). **Your job is to run the real Phase 2 experiments and write the final results and summary.** The code is already built. Don't rebuild or redesign it.

To start, the user says: *"Read docs/LAPTOP_RUN.md and follow it."* That lets you run Steps 1–7 without asking for approval between plans, except at the stop points below. It doesn't let you commit or push anything.

## Before you start

Read these files in full:
1. `PLAN.md`: the goal, shared rules, what each plan needs to be done, and its Learnings
2. `docs/PREDICTIONS.md`: predictions and verdict rules, including the Amendments
3. `docs/PIVOTS.md`: rules for reruns
4. `README.md`: setup and every command
5. `docs/PROVENANCE.md`, "Spiking model": the known differences from the original

The user can't ask teammates questions and can't use CARC. Work things out from the files, and explain them simply, without jargon.

## Rules

- **Never make up, guess or copy in a number.** Every result must come from a saved result file.
- **Never use test results to choose a setting, a checkpoint or what to rerun.**
- Never edit `phase1/`, the earlier text in `PREDICTIONS.md`, or the thresholds in `PIVOTS.md`. Never rename run folders.
- Never use `--smoke` or `--allow_mixed_hardware` for real runs. Smoke-test numbers aren't results.
- Use this laptop's GPU for every training, scoring and benchmark job. Every command that takes `--device` must use `--device cuda`. Never fall back to the CPU.
- Never run two jobs on the GPU at once.
- Report negative results and ties as they are. They're valid results.
- If a run stops, run the same command again. Don't delete a run folder or result file unless the user says yes.
- Don't change code, settings or packages once real runs have started. If you find a bug, use the stop points below.
- Never commit or push unless the user asks. Don't add AI attribution to commits.

## When to stop and ask the user

Stop, show the exact output, explain it in plain words and recommend what to do if:
1. any setup check, GPU test or smoke test fails, or any GPU test is skipped;
2. the learning check fails, or an AG News result is outside its range (Step 4);
3. a job fails twice, or runs out of GPU memory. S3 is the exception, because it records that as a result;
4. fixing a problem would mean changing code, settings or packages. Say which finished runs would need redoing. After the fix, run every test, the affected smoke test and a code review. The user must approve a commit before you continue, so each run records the exact code it used;
5. any Stage 1 reproduction check fails (Step 3);
6. a comparison is "not reported (mixed hardware)";
7. the remaining required work won't fit in the time the user has, or an extra task should be dropped. **Required tasks can't be dropped** (H1, H2, H5, S1, S2 and S5).

Otherwise, keep going. After each stage, send the user a short update on what finished, what failed, how long it took and what's next.

## Running long jobs

- Work in WSL2 (or Linux), with the repo in the Linux home folder, not under `/mnt/c`. Work from the repo's main folder with the virtual environment active.
- Ask the user to keep the laptop plugged in, awake and well ventilated. Windows must not sleep, because that stops WSL.
- Run long commands in `tmux`, one at a time, so they keep going if Claude closes:
  ```bash
  mkdir -p logs
  tmux new -d -s brainswap "set -o pipefail; <command> 2>&1 | tee -a logs/laptop.log; echo \"exit \$?\" >> logs/laptop.log"
  ```
  If this gives a "duplicate session" error, the last command is still running. Wait for it to finish.
- When a command finishes, check that the log's last line says `exit 0`. Then run the same command with `--list`. **Everything must say `done`, except report jobs (`compare/` and `report/`), which always say `todo`.** The launcher can exit with 0 while jobs are still waiting for inputs, so the exit code alone isn't enough.
- If a job fails, read its log in `logs/stage<N>/`. Run the command once more before using stop point 3.
- If this conversation ends, read this file again, check `logs/laptop.log`, and use `--list` to see what's done. Then continue.

These steps cover Stages 1–7. For Stage 8 (the exploratory extras), follow "Exploratory extras" in `README.md` and the 2026-12-01 amendment in `PREDICTIONS.md`.

## Step 1: Set up the laptop

1. Get the code and note the current commit:
   ```bash
   git fetch
   git checkout phase2-final
   git pull --ff-only
   git status --short
   git rev-parse HEAD
   ```
   `git status` must show nothing. If it does show something, ask the user and don't delete anything.
2. Follow "Setup" in `README.md`, and prepare **all eight** datasets. The PyTorch check must show the RTX 5060 and CUDA 12.8 or newer.
3. Save the package versions and GPU details:
   ```bash
   mkdir -p results
   python -m pip freeze > results/laptop-packages.txt
   nvidia-smi > results/laptop-gpu.txt
   ```

## Step 2: Check everything before training

```bash
python -m pytest
python -m pytest tests/test_gpu.py -v -s
python src/smoke.py --stage 0
python src/smoke.py --stage 1
python src/smoke.py --stage 7
```

- `test_gpu.py` must show **11 passed and none skipped**. Four tests print peak memory, and each must be under 80% of the GPU's total.
- In the full test run, only tests that need an Apple chip should be skipped.
- Before training, run `git status --short -- src configs requirements.txt`. It must show nothing.

## Step 3: Run Stages 1–3

Run these in order. After each stage, do the rerun check below.

```bash
python src/run_all.py --stage 1 --part gen --device cuda
python src/run_all.py --stage 1 --device cuda
python src/run_all.py --stage 2 --device cuda
python src/run_all.py --stage 3 --device cuda
```

After the first run finishes, use its time to estimate how long the rest of Stage 1 will take, and tell the user. Update the estimate at each new kind of task. Earlier estimates were rough, and nothing has been timed on this laptop.

After Stage 1, read `results/stage1/REPRO_REPORT.md`. Every row must say `PASS`. If any says `FAIL`, use stop point 5. Suggest likely causes, such as different hardware or package versions, and say which ones the evidence supports. Don't change the pass limits.

### Rerun check (after every stage except 6 and 7)

```bash
python src/decide_pivot.py
python src/run_all.py --stage <N> --pivots --list
python src/run_all.py --stage <N> --pivots --device cuda
```

1. Run the last two commands for **every stage that has finished training** (1, 2, 4 or 5), not just the latest one. One rule can need reruns from several stages. For example, Stages 1 and 2 share comparisons. Finished jobs are skipped.
2. Run `decide_pivot.py` again and repeat until every `--pivots --list` shows no unfinished jobs. A spiking failure can take three rounds: 27 test settings, then reruns with the best one, then possibly longer training.
3. Copy each new row from `results/PIVOT_DECISIONS.md` into the log in `docs/PIVOTS.md`, with the date. Don't change older rows.

Estimate how long large reruns will take before starting them. Reruns required by a rule count as required work.

## Step 4: Run Stage 4, starting with its two checks

```bash
python src/run_all.py --stage 4 --part check --device cuda
python src/run_all.py --stage 4 --dataset agnews --device cuda
```

**Don't start the rest of Stage 4 until you've looked at both results.** The launcher only checks that AG News has been scored, not whether the score is in range.

1. `results/stage4/recurrent-check.json` must exist. If `recurrent-check-failed.json` exists instead, stop.
2. In `results/stage4/lowdata-test-agnews.json`, compare each model's test accuracy with these ranges. The file stores accuracy as a percentage in `mean_acc`:

   | Model | Expected range | Original seed 27 result |
   | --- | --- | --- |
   | Non-spiking twin (`analog`) | 88.99 ± 0.16% | 88.82% |
   | Spiking network (`spiking`) | 89.05 ± 0.48% | 89.59% |

   **This check uses only seed 27. Both original seed 27 results fall just outside these three-seed ranges**, so a small miss doesn't prove the model is wrong. If either result is outside its range, stop and show the user both comparisons. Use the training logs to explain the difference, and recommend whether to continue. **Don't tune the model to match these test scores.** If the user decides to continue, write down the explanation for the final summary.

When both checks pass, or the user decides to continue after an AG News result outside its range, run:

```bash
python src/run_all.py --stage 4 --device cuda
```

Then do the rerun check.

## Step 5: Run Stage 5

Run the required tasks, then do the rerun check:

```bash
python src/run_all.py --stage 5 --task H1 H2 S2 --device cuda
```

If there's time, run the extras **in this order**: H3, H4, S3, S4. Do the rerun check after each one:

```bash
python src/run_all.py --stage 5 --task H3 --device cuda
python src/run_all.py --stage 5 --task H4 --device cuda
python src/run_all.py --stage 5 --task S3 --part bench --device cuda
```

**Don't start S3's accuracy training yet.** Use the times in `results/stage5/scaling.json` to estimate it. Multiply `seconds_per_example` by 22,500 training texts for each model and length, then add time for validation and test scoring. These times use batches of 4, so shorter lengths may run faster than the estimate. Training may be far too slow at 2,048 and 4,096 tokens.

Show the user the estimate and ask whether to run it or leave it out. S3's main results are its time and memory measurements, so **it can have a verdict without the accuracy runs**. If they're left out, say so in S3's explanation and the final summary. Don't list S3 as dropped.

```bash
python src/run_all.py --stage 5 --task S3 --device cuda   # only if the user says yes
python src/run_all.py --stage 5 --task S4 --device cuda
```

If the user drops a whole extra task, add it to `dropped` in `docs/report_notes.yaml` with the date and reason.

## Step 6: Benchmark and create the results

Close other programs that use the GPU, then run:

```bash
python src/run_all.py --stage 6 --device cuda
python src/run_all.py --stage 7
```

Check these before writing anything:
- Use `--list` to check that every job in Stages 1–6 is `done`, except for dropped tasks or S3 accuracy runs the user left out. Check the `--pivots --list` output for Stages 1, 2, 4 and 5 too.
- In `final-results/PLANNED_VS_COMPLETED.md`, every required task must say `completed`. Each extra task must say `completed` or `dropped`.
- In `final-results/MAIN_TABLE.md`, only dropped tasks can have `pending` or `not reported` results. If anything else does, find out why and fix the missing run. Never fill it in by hand.
- `EFFICIENCY.md` must list one GPU, and it must be the laptop's RTX 5060.
- Open every figure, and check that it's readable and matches its table. Check at least one number from each task against its source file.
- Every `run_config.json` in a run folder that's part of the results must have `"git_dirty": false` inside `run_info`, and the same `device_name`. If there's more than one `git_hash`, explain why.

## Step 7: Explain the results and write the final summary

1. **Explain each task.** Read `final-results/<task>.md`, then add an entry for each completed task to `explanations` in `docs/report_notes.yaml`. In 3–6 plain sentences, cover:
   - what we tested and what happened;
   - what the controls rule out;
   - what the diagnostics show about why, and how sure we can be. Say "this suggests" unless a control or diagnostic directly tests the cause. If nothing explains it, say so;
   - an analogy, if it helps.
2. **Add the explanations to the results.** Run `python src/run_all.py --stage 7` again, then check that `RESULTS_SUMMARY.md` includes them.
3. **Write `docs/FINAL_SUMMARY.md`.** Keep it to about two pages, so someone new to the project can understand it. Stage 7 doesn't create or overwrite this file. Use the plain names from `docs/NAMES.md`, define every term, and include:
   - **The short answer:** where each idea helped, where it didn't, and where the results are unclear. This is the project's main contribution, and its response to the "not novel enough" feedback.
   - **What we did:** the two ideas, the matched comparisons, and the difference between standard and targeted tests.
   - **Main results:** one row per task (all 10), with the prediction, key result with its 95% interval, verdict and source file. Where a task has several main comparisons, summarize them all instead of picking the best one. Include dropped tasks and why they were dropped. For H2, state the comparison with nearest-neighbor lookup, because beating 0% isn't a win on its own.
   - **Memory vs sharpness:** answer this directly using H5, because the feedback asked for it.
   - **Why:** what the controls and diagnostics show for the memory and spiking ideas.
   - **Accuracy, size, speed and memory use**, plus estimated energy. Always say that energy was estimated, not measured.
   - **Compared with Phase 1 and the midterm:** the reproduction results, and whether each promise listed in `PLAN.md` was kept.
   - **Limitations:** the number of seeds, tie margins, that nothing was corrected for multiple comparisons, reruns, anything left out, differences in the rebuilt spiking model (including the AG News result), and the limits of the energy estimates.
   - **How to reproduce it:** the git commit(s), GPU, package versions and command for recreating the tables and figures.
   - **AI use:** say that AI helped with the code, experiments and writing. Remind the user that the course requires the prompts to be disclosed, and ask which ones to include. The setup prompts are in `final_implementation/` at commit `6ba4f42`. Never add private chat history without the user's approval.
4. **Check the summary.** Compare every number and verdict with its source file. Never call "not supported" a tie: only a supported tie prediction (≈) shows a tie. Call small differences "negligible" where `PREDICTIONS.md` says to. Label unplanned analyses "exploratory". Never cite the old "27% better" result.
5. **Update the statuses in `PLAN.md`**, then report to the user with:
   - the short answer and a table of verdicts;
   - anything unexpected, missing or uncertain;
   - links to `docs/FINAL_SUMMARY.md`, `final-results/RESULTS_SUMMARY.md` and `final-results/MAIN_TABLE.md`;
   - a question asking whether to commit and push the results. If they say yes, include `results/`, `final-results/` and the updated files in `docs/` and `PLAN.md`. Don't include datasets, checkpoints or logs. Check for large or private files first, because run records include the computer's name and folder paths.

**You're done when** every required task is complete, each extra task is complete or dropped with a reason, every number in the summary matches a result file, and the user has the final report.
