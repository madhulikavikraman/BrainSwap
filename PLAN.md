# BrainSwap Phase 2 plan

This is the only implementation plan for Phase 2. Setup and run commands are in [`README.md`](README.md).

## Goal

Find out where two brain-inspired mechanisms help NLP models and where they don't, using matched comparisons:

- **Memory (Hopfield):** models with stored or learned memory vs a standard transformer.
- **Spiking:** a spiking network vs an identical non-spiking twin, with a same-size transformer for reference.

Phase 2 is finished when every required task has:

- a prediction written before its results;
- test-set numbers with paired 95% intervals over seeds;
- at least one control and one diagnostic that helps explain the result;
- a plain-language explanation, whether the result is positive or negative.

## Plans at a glance

Work on one plan at a time. Report the result and get approval before starting the next. "Stage" is the number used by `run_all.py`, `smoke.py` and `registry.py`.

| Plan | Outcome | Stage | Status |
| --- | --- | --- | --- |
| 1. Make training safe on the laptop | Interrupted GPU runs resume, and training fits in 8 GB | 0–1 | Code done; GPU check on the laptop pending |
| 2. Reproduce Phase 1 and score it on the test set | Final memory-model results | 1 | Runs can be launched; table, figure and pivot script not built |
| 3. Add controls and separate memory from sharpness | Fair memory comparisons, and task H5 | 2 and part of 5 | Partly built |
| 4. Explain the memory results | Diagnostics | 3 | Not built |
| 5. Build and test the spiking network | Tasks S1 and S5 | 4 and part of 5 | Firing-rate and energy tools only |
| 6. Run the remaining required tasks | CLINC150 (H1), H2 and S2 | Part of 5 | Not built |
| 7. Run the extra tasks if time allows | H3, H4, S3 and S4, in that order | Part of 5 | Not built |
| 8. Measure efficiency and collect the results | Final tables, figures and summary | 6–7 | Benchmark and energy tools only |

**If time runs short:** H1, H2, H5, S1, S2 and S5 are required. Plan 7 can be dropped; Plan 8 can't. Log each drop and its reason under rule P5 in `PIVOTS.md`.

**Promised in the midterm report:**

- test-set scoring, extra seeds and lookup controls;
- the no-memory, fixed-sharpness control and memory-slot ablations;
- spiking experiments on 20 Newsgroups and Banking77;
- accuracy, size and speed comparisons.

Plans 2, 3, 5 and 8 cover these. The rest explains the results or responds to the "not novel enough" feedback.

## Files that define the work

| File | What it defines |
| --- | --- |
| `docs/PREDICTIONS.md` | Setup, predictions, controls and decision rules for H1–H5 and S1–S5 |
| `docs/PIVOTS.md` | What to do when a run fails or a result meets a fixed rule |
| `src/registry.py` | Model names, settings and plain names; it generates `docs/NAMES.md` |
| `docs/PROVENANCE.md` | Sources for the code and data, and the spiking model's parameter breakdown |
| `docs/spiking-work-log.pdf` | Original spiking design and AG News results |
| `docs/midterm-report.pdf` | Hypotheses, reported results and promised work |
| `phase1/` | Read-only Phase 1 code and results used by the tests and reproduction report |

## Shared rules

**Results**
- Headline tables use test-set results only. Choose checkpoints and settings on validation data, and score each frozen configuration on the test set once.
- Never invent a number. Leave a placeholder until the run finishes.
- Never cite the early "27% better" generation result. It was a false positive.
- Once results exist, only add dated amendments to `PREDICTIONS.md`. Log every triggered pivot in `PIVOTS.md`.
- Report targeted tests (H2–H4 and S2–S4) alongside the standard benchmarks (H1, H5, S1 and S5), not instead of them.
- Say where each mechanism helps and where it doesn't. This is the project's contribution and its response to the "not novel enough" feedback.
- Use the plain names from `NAMES.md` in every table and figure. Define every acronym, and keep technical detail in an appendix.
- Add no other new mechanisms. After Plan 8, two exploratory extras are allowed: a k-winners-take-all sparsity sweep and one sparse-encoder + memory 2×2 comparison.

**Code and hardware**
- Use one codebase. `run_all.py` launches every experiment, and notebooks only call scripts.
- Every training script must support exact resume. Record the device, GPU name, hostname and git commit for each run.
- Run on the RTX 5060 laptop. Use Colab only if a whole comparison can run on one GPU type. Never mix hardware within a comparison, and run all benchmarks on one GPU type.
- If a task doesn't fit in 8 GB, use smaller micro-batches with gradient accumulation for **every** model in that comparison. Keep the effective batch size the same. Record out-of-memory points for S3.
- Set paths with flags or `configs/`. Never edit or rename run folders.
- Each plan that adds experiments must also add its launcher jobs, a CPU smoke test under 15 minutes, exact run commands in `README.md`, and a results table and figure. Tests, the smoke test and a high-effort code review must pass before real training starts. The table and figure code can be written while training runs. Commit the code before training, so each run records the exact version used.
- After intentionally editing a copied file, run `python scripts/provenance.py mark <file> "<reason>"`.
- Load only checkpoints created by this project, because they are pickle files.
- Save the AI prompts used, because the course requires AI use to be disclosed with prompts. The Phase 2 setup prompts are in `final_implementation/` at commit `6ba4f42`.

## Shared setup

| Item | Setting |
| --- | --- |
| 20 Newsgroups | 10,191 train / 1,123 validation / 7,532 test; by-date split; headers, footers and quotes removed |
| Banking77 | 9,038 train / 965 validation / 3,080 test; CSV source |
| AG News (Plan 5 check) | 108,000 train / 12,000 validation / 7,600 test; record source-file hashes |
| Validation data | Keep existing splits; otherwise use a stratified 10% of train with seed 544 |
| Data records | Log each dataset's source, version, split sizes and content hash |
| Tokenizer | Lowercase `[a-z]+` words or single punctuation marks; drop digits; up to 20,000 words from training text; pad 0, unknown 1; 128 tokens. AG News follows the work log; S3 uses bytes and longer inputs |
| Training subsets | `make_nested_subsets`: 10 and 25 per class, with the 10 included in the 25 |
| Seeds | 27–29; also 30–31 for the transformer vs `hmem` comparison |
| Transformer | 4 pre-norm layers, width 256, 4 heads, 1,024-wide GELU feed-forward, learned positions, dropout 0.1 |
| Classifier | Masked mean pooling and a linear output layer |
| Next-word model | Same backbone with causal attention and a separate output layer |
| Memory model (`hmem`) | Refresh every 200 steps and at each evaluation. Hide each example's own memory during training, but not at test time |
| Sharpness (β) | Starts at 0.125; either fixed or learned per head |
| Low-label classification training | AdamW, learning rate 3e-4, weight decay 0.01, batch 64, gradient clip 1.0; up to 1,500 steps; evaluate every 50; patience 10 |
| Next-word training | AdamW, learning rate 3e-4, weight decay 0.01, batch 64, gradient clip 1.0; up to 20 epochs; patience 2 |
| Lookup controls | k from {1, 3, 5, 10, 20}; readout β from {0.5, 1, 2, 5, 10, 20, 50}; choose both on validation |
| Classification metrics | Accuracy and macro-F1, with the paired statistics in `PREDICTIONS.md` |
| Next-word metrics | Perplexity with and without unknown-word targets, and the unknown-word rate in 64-token greedy outputs from 16-token prompts taken from the first 50 validation articles |

**Known Phase 1 results**
- **Attention check:** a one-step Hopfield lookup over the current input is the same as attention. Predictions matched on all 12,000 AG News validation examples.
- **Memory classification (validation):** `hmem` roughly ties the transformer. `hpool` is worse and less stable, and `hpool+hmem` doesn't beat the transformer overall.
- **20 Newsgroups next-word perplexity (validation, lower is better):** `attn` 125.05, `bank0+beta` 132.85 and `bank64` 144.89. Memory, sharpness and starting weights changed together, so their effects can't be separated.
- **AG News (test):** non-spiking vs spiking accuracy is 88.99% vs 89.05%, and perplexity is 152.36 vs 167.96.

---

## Plan 1: Make training safe on the laptop

**Outcome:** training can stop and resume on a GPU, and the largest next-word model fits in 8 GB.

**Work**
- Load resume checkpoints on the CPU (`ckpt.py`). Model and optimizer state is then copied to the training device, while random-number states stay on the CPU.
- Use a next-word validation batch of 64.
- Add `tests/test_gpu.py`. It checks resume for both training scripts, GPU random-state recovery, and peak memory for the largest next-word model.

**Done when**
- The tests and Stage 0 and 1 smoke tests pass on CPU.
- Validation scores match those from a batch size of 256, apart from rounding.
- `python -m pytest tests/test_gpu.py -v -s` passes on the laptop with no tests skipped, and peak memory stays below 80% of the GPU's total.

**Learnings**
- CPU tests can't catch device-placement bugs. Test every new training script's resume on a GPU before starting long runs.
- Next-word scores need batch × length × 20,000 values, so validation can use more memory than training. Set evaluation batch sizes with this in mind.

## Plan 2: Reproduce Phase 1 and score it on the test set

**Outcome:** final test results for the Phase 1 memory models, with any difference from Phase 1 explained.

**Needs:** Plan 1's GPU check passing on the laptop.

**Work**
- Complete a high-effort review of the Stage 1 code and fix any problems.
- Run the 77 Stage 1 jobs:
  - 64 classification runs: 48 for the four Phase 1 models and 16 for the two extra seeds;
  - 9 next-word runs: `attn`, `bank0+beta` and `bank64`, with three seeds each;
  - 3 test-scoring jobs and 1 reproduction report.
- While training runs, add `scripts/decide_pivot.py` to apply the rules in `PIVOTS.md`. Later plans add the rules for their own tasks.
- Add the Stage 1 results table and figure, including macro-F1 and paired intervals.
- Apply the pivot rules, including reruns for models that reached their training limit.

**Done when**
- All 77 jobs finish, and each comparison uses one type of hardware.
- `REPRO_REPORT.md` explains every failed check. A check passes if the mean is within the larger of 1 SD or 1 percentage point for classification, or 1 SD or 2% for perplexity.
- Test scores, the table, the figure and all pivot decisions are saved.

## Plan 3: Add controls and separate memory from sharpness

**Outcome:** show whether differences come from memory, model size, sharpness or starting weights.

**Needs:** Plan 2's trained transformers and next-word runs.

**Work**
- **Lookup controls:** choose k and β on validation, then score nearest-neighbor and soft lookup on the test set. Cover 2 datasets × 2 sizes × 3 seeds.
- **TF-IDF (`tfidf_lr`):** train `TfidfVectorizer` + `LogisticRegression` on the same subsets and seeds. Report test accuracy and macro-F1.
- **Larger transformer (`baseline_wide`):** run 2 datasets × 2 sizes × 3 seeds. Its parameter count must be within 0.1% of `hpool+hmem`.
- **Memory vs sharpness:** train `bank0`, `bank64+beta` and `bank0+mhainit` with three seeds each. Use Plan 2's results for the other models.
  - Memory effect: `bank64 − bank0` and `bank64+beta − bank0+beta`.
  - Sharpness effect: `bank0+beta − bank0` and `bank64+beta − bank64`.
  - Code and starting-weight effect: `bank0 − attn`. Use `bank0+mhainit − attn` to check the part caused by starting weights.
- **Memory-slot ablations:** train `bank16`, `bank256` and `bank64+steps2` with three seeds each.

**Done when:** every control has test results, H5 has a verdict based on `PREDICTIONS.md`, and the results table and figure show each effect separately.

## Plan 4: Explain the memory results

**Outcome:** show whether the models use their memory and why it helps or doesn't.

**Needs:** Plan 2 and 3 checkpoints. This plan doesn't need new training.

**Work**
- **`hmem` retrieval on Banking77 and 20 Newsgroups:** recompute attention from `q_proj`, `k_proj` and `log_beta`, then average it across heads. Report:
  - how often the top result's label matches the true label and the prediction;
  - how widely attention is spread (entropy);
  - three worked examples.
- **Memory changes at test time:** clear the memory, shuffle its labels, and swap two categories' labels.
- **Next-word memory slots:** report attention to slots vs text, use of each slot, and unused slots.

**Done when:** the H1 and H5 diagnostics are complete and the write-up says whether each model uses its memory. Make the memory-change checks reusable for `hmem_open` in Plan 6.

## Plan 5: Build and test the spiking network

**Outcome:** a checked spiking network and non-spiking twin, plus S1 and S5 results.

**Needs:** Plan 2's transformer results, and Plan 3's TF-IDF results for S1.

**Model**
- Build both modes in `src/` from `docs/spiking-work-log.pdf`. Use the parameter breakdown in `PROVENANCE.md`, and record any detail the work log leaves unclear.
- Use 4 layers and process one token per step:
  1. Set the potential to 0.9 × the previous potential + input projection + recurrent projection.
  2. Normalize it and add a 5×-wide GELU feed-forward output to get the drive.
  3. In spiking mode, output 1 if drive ≥ θ, otherwise 0. Use the derivative of `sigmoid(5(drive − θ))` as the surrogate gradient. In non-spiking mode, output `sigmoid(5(drive − θ))`. The default θ is 1.
  4. Subtract the output from the potential.
- Padding must leave the state unchanged and be excluded from pooling. Don't use dropout.
- Cut gradients every 8 tokens but carry the state forward. Without this, gradients reached about 1e13 and training collapsed.
- Give both modes the same weight shapes, starting weights, data order and parameter count.

**Work**
- Add AG News to `prepare_data.py`. Follow the work log, record source-file hashes, and check the 108,000 / 12,000 / 7,600 split.
- Test for binary spikes, nonzero surrogate gradients, equal parameter counts, correct padding and gradient cuts, and exact resume. The AG News classifier must have 8,309,252 parameters.
- Check that both modes reach 100% training accuracy on 128 examples.
- Train both modes on AG News with seed 27 for 5 epochs. Use AdamW, learning rate 3e-4, weight decay 0.01, batch 64, gradient clip 1.0 and FP32. Compare test accuracy with 88.99 ± 0.16% for the non-spiking twin and 89.05 ± 0.48% for spiking.
- **S1:** run 2 datasets × 2 sizes × 3 seeds × 2 modes with the H1 training settings.
- **S5:** run 3 seeds × 2 modes on 20 Newsgroups.
- Save firing rates by layer without padding, and log gradient norms. For S5, also save loss by text position.

**Done when:** all checks pass before S1 or S5 starts, any AG News result outside the reference range is explained, and both tasks have test results, verdicts and diagnostics.

## Plan 6: Run the remaining required tasks

**Outcome:** finish H1, H2 and S2, the remaining required tasks.

**Needs:** Plans 3–5 for the controls, memory-change checks and spiking models.

**Work**
- **H1 on CLINC150:** use 5 examples per class. Prepare the data and run the H1 models, controls and diagnostics.
- **H2, new categories without retraining:** on Banking77, train on 50 categories and hold out 27. Add 1, 5 or 10 examples of each held-out category to memory.
  - Build `hmem_open`, which can predict labels added to memory after training.
  - Build the `prototype` and `finetune_k` controls. Compare them with nearest-neighbor lookup at each k.
  - Report seen, unseen and harmonic-mean accuracy, plus the rank of retrieved examples from new categories.
- **S2, accuracy vs estimated energy:** prepare SST-2 and IMDB, then run the comparison and θ ∈ {0.5, 1, 1.5, 2}. Use the work-log optimizer settings. Before training, record the training limit, stopping rule and threshold-sweep seeds in `PREDICTIONS.md`.
  - Label every energy value as an estimate.
  - Keep the energy calculation unchanged. `PREDICTIONS.md` explains why this design can save at most about 15%.

**Done when:** H1, H2 and S2 each have test results, controls, diagnostics and a verdict.

## Plan 7: Run the extra tasks if time allows

**Outcome:** complete as many extra targeted tests as time allows, in this order.

**Needs:** Plan 6. Each task can be completed or dropped separately.

**Work**
1. **H3, messy or incomplete text:** remove words, add typos or shorten the text by 0%, 10%, 30% and 60%. Use the same changes for every model, and don't retrain.
2. **H4, key–value recall:** use 4, 16, 64 and 256 pairs to compare `attn`, `bank64` and `bank64+steps2` at matched parameter counts.
3. **S3, long inputs:** use byte-level Long Range Arena text at lengths 512, 1k, 2k and 4k. Measure accuracy, time, peak memory and out-of-memory points. Cite the data source and version.
4. **S4, early decisions:** score IMDB and Banking77 after 10%, 25%, 50%, 75% and 100% of each input, along with the compute cost. Reuse trained models.

**Done when:** each task is complete with a verdict, or logged as dropped with a reason. Test that the H3 text changes are repeatable.

## Plan 8: Measure efficiency and collect the results

**Outcome:** final results ready for the report.

**Needs:** Plans 2–6. Plan 7 tasks must be complete or logged as dropped.

**Work**
- Benchmark every model used in the final results on one GPU. Record parameter count, examples per second and peak memory. Use batch size 64, one warm-up pass and the mean of three timed passes.
- Create a firing-rate and estimated-energy table.
- Add `scripts/collect.py` to create these files in `final-results/`:
  - one table and one figure per task;
  - one main table with each task's prediction, result, difference and interval, and verdict;
  - `RESULTS_SUMMARY.md`, with a plain-language explanation, control, diagnostic and source file for each task. Say what was tested, what happened and why, and add an analogy where helpful;
  - `PLANNED_VS_COMPLETED.md`, including every dropped task and the reason.
- Make `collect.py` reject comparisons that mix hardware or use validation scores as headline results.

**Done when:** one command recreates every final table and figure from saved results, and each reported number links to its source file. Freeze the results before writing the report.
