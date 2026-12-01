# Exploratory run: k-winners-take-all sparsity and sparse-encoder + memory hybrid

You're Claude, running on the user's laptop with an RTX 5060 (8 GB), on branch `phase2-k-hybrid` (a copy of `phase2-final`). **Your job is to build and run the two exploratory extras that `docs/PIVOTS.md` allows after the main work, within about 12 hours, and write up the results.** Everything in `final-results/` is frozen. Nothing here changes a Phase 2 verdict.

To start, the user says: *"Read docs/PROMPT_K_HYBRID.md and follow it."* That lets you work through Steps 1–7 without asking between steps, except at the stop points. It doesn't let you commit or push.

## Before you start

Read in full: `PLAN.md`, `docs/PREDICTIONS.md` (with Amendments), `docs/PIVOTS.md`, `docs/LAPTOP_RUN.md`, `README.md`, `final-results/RESULTS_SUMMARY.md` (H1 section) and `src/model.py`, `src/train_lowdata.py`, `src/registry.py`, `src/energy.py`.

**Why these two experiments.** In H1 the memory model tied the transformer because it learned to ignore its memory: retrieval spread its weight almost evenly over every stored example, the top retrieved example had the right label only at chance level, and wiping the memory changed nothing. One plausible reason is that dense encoder features make every stored example look about equally similar. Sparse features (only a few units active per token) are a brain-inspired way to make representations more distinct. So we test (A) whether sparsity alone costs accuracy and how much computation it saves, and (B) whether a sparse encoder makes the memory actually get used.

## Rules (same as `LAPTOP_RUN.md`, plus these)

- **Exploratory only.** Label every number "exploratory" in every table and sentence. Never edit `final-results/`, earlier text in `PREDICTIONS.md`, `PIVOTS.md` thresholds, `phase1/`, or any existing run folder.
- **Pre-register first.** Before any real (non-smoke) run, append the dated amendment from Step 2 to `docs/PREDICTIONS.md`. Then show it to the user and wait for their OK. This is the only planned stop besides the ones below.
- **Validation for choices, test for reporting.** Never use test numbers to choose k, a checkpoint or what to rerun.
- GPU only (`--device cuda`), one job at a time, no `--smoke` for real runs, never mix hardware in a comparison.
- Report ties and losses as they are. Never make up or copy in a number; every number must come from a saved result file.
- Add no other mechanisms (no liquid networks, STDP, dendrites, new memory designs or removing the memory's skip connection).
- Never commit or push unless the user asks. Don't add AI attribution to commits.

## What to build

### k-winners-take-all (kWTA) feed-forward layer

- In `PreNormTransformerBlock` (`src/model.py`), after the GELU in the feed-forward block, keep the **k largest activations per token** across the `ffn_dim` units and set the rest to 0. k = ⌈f · ffn_dim⌉ for f ∈ {0.05, 0.10, 0.25, 0.50}. Gradients flow through the kept units only (a plain mask, no straight-through trick). Padding tokens are masked as usual.
- Make it an option (`kwta_frac`, default `None` = unchanged), so existing variants are untouched.
- New classifier variants in `src/registry.py`: `kwta50`, `kwta25`, `kwta10`, `kwta05` (transformer + kWTA) and `kwta_best+hmem` (memory model on a kWTA encoder, k from Step 4). Add plain names to `docs/NAMES.md`: "sparse transformer (top X% of units)" and "sparse transformer + memory of labeled examples".
- Parameter counts are identical to `baseline` / `hmem`, because kWTA adds no weights.

### Measurements

- **Accuracy:** test accuracy and macro-F1 from the best-validation checkpoint, as in H1.
- **Active fraction:** measure the actual share of nonzero feed-forward units per token (padding excluded) over the full test set, per layer. It should equal f.
- **Estimated computation:** use `energy.py`'s operation counting. With kWTA, the **second** feed-forward linear only needs to read the k active units, so its multiply-accumulates scale by f. The first linear stays dense, because all activations must be computed to pick the top k. Report the estimated energy ratio sparse ÷ dense for the whole encoder, labelled "estimated".
- **Memory diagnostics** for every memory model in Experiment B, using `src/memory_diagnostics.py` unchanged: top-retrieved true-label rate, effective number of items retrieved, and accuracy with memory zeroed, labels shuffled and two intents swapped.

## Step 1. Build and test (about 1 hour)

Add tests in `tests/` and make them pass, along with the whole existing test suite:
1. `kwta_frac=None` gives bit-identical outputs and gradients to the current baseline for a fixed seed and batch;
2. exactly k units are nonzero per non-padding token, in every layer;
3. kept units get gradients and dropped units get zero gradient;
4. exact resume works for a kWTA run (same check as `tests/test_resume.py`);
5. `kwta_best+hmem` builds, refreshes its memory and saves/loads correctly;
6. the operation count for f = 1.0 equals the dense count.

Then run a smoke test of every new variant and a high-effort code review. **Stop if anything fails.** Time one real Banking77 run at 10 per class and use that time for the budget check in Step 3.

## Step 2. Pre-register (stop and ask)

Append a dated entry under "Amendments" in `docs/PREDICTIONS.md`, titled "Exploratory: kWTA sweep and sparse-encoder + memory 2×2". It must contain everything below, filled in before any real result exists.

**Arithmetic written before results.** Per layer at 128 tokens, d = 256, ffn = 1024: feed-forward 67.1M multiply-accumulates (half in each linear), attention projections 33.6M, attention scores 8.4M. Only the second feed-forward linear (33.6M, about 31% of the layer) can shrink. So the estimated saving at fraction f is about 0.31 × (1 − f): about 15% at f = 0.5, 23% at 0.25, 28% at 0.10 and 29% at 0.05. **No setting can save more than about 31%.** Verify these with `energy.py` and write the exact values in the amendment.

**Experiment A: kWTA sweep.**
- Data: Banking77 at 10 and 25 per class, seeds 27–29, same subsets, budget, optimizer and early stopping as H1. Reuse the existing H1 `baseline` runs as the dense reference. Same GPU, same code path, which test 1 guarantees.
- Prediction: sparse − dense test accuracy is within ±2.0 points (tie, same δ as S1) at f = 0.25 and f = 0.10.
- Main cells: 4 (2 sizes × f ∈ {0.25, 0.10}). f = 0.50 and 0.05 are descriptive.
- Verdict rule: the existing `metrics.cell_verdict` and `overall_verdict`, 95% paired-t over seeds. With 3 seeds a tie is hard to show; say so rather than calling it a tie.

**Experiment B: sparse encoder × memory 2×2.**
- Data: Banking77, 10 per class, seeds 27–29. The four cells are `baseline` (existing), `hmem` (existing), `kwta_best` and `kwta_best+hmem`.
- k choice (validation only): `kwta_best` is the f with the highest mean validation accuracy at 10 per class in Experiment A. If several are within 0.5 points of the best, take the smallest f. Record the choice in the `PIVOTS.md` log before training any `kwta_best+hmem` run.
- Main cell: the interaction (`kwta_best+hmem − kwta_best`) − (`hmem − baseline`), test accuracy, direction ">".
- Secondary cell: `kwta_best+hmem − kwta_best`, direction ">".
- Mechanism check (descriptive, but the headline of the write-up): in `kwta_best+hmem`, is the top-retrieved true-label rate above chance (1.3%), and does wiping or shuffling the memory lower accuracy by at least 1 point? Compare with `hmem`'s H1 values (1.1%, no change).

**Reruns.** P1 and P3 from `PIVOTS.md` apply, with the same thresholds. P2 doesn't apply (no spiking).

## Step 3. Budget check

From the timed run, estimate the total. Priority order, dropping from the end if it won't fit in about 10 hours of GPU time:
1. Experiment A, 10 per class (12 runs);
2. Experiment B (3 `kwta_best+hmem` runs; the other cells already exist);
3. Experiment A, 25 per class (12 runs);
4. Optional, only if time remains: B repeated at 25 per class, or Experiment A on CLINC150 at 5 per class (descriptive only).

Log any drop with its date and reason. **Stop and ask** if items 1–2 won't fit.

## Steps 4–5. Run

Use the existing launcher (`src/run_all.py` / `stage_jobs.py`) with new job entries, so finished work is skipped and partial runs resume. Score the test set once per frozen configuration. Run `src/decide_pivot.py` after each group and act on what it says.

## Step 6. Results

Write to `final-results/exploratory/` (new folder):
- `KWTA.md`, `KWTA-scores.csv`, `KWTA.png`: accuracy vs active fraction with error bars, next to estimated energy ratio vs active fraction;
- `HYBRID.md`, `HYBRID-scores.csv`, `HYBRID.png`: the 2×2 table, the interaction with its interval, and the memory diagnostics next to the H1 `hmem` values;
- `EXPLORATORY_SUMMARY.md`: for each experiment, say what was tested, what happened and why, in plain words with no jargon, as in `RESULTS_SUMMARY.md`. Cite a source file for every number. State clearly that these are exploratory and change no Phase 2 verdict.

Report the same statistics as the main results: paired differences, paired-t and bootstrap 95% intervals, and Wilcoxon p.

## Step 7. Handoff

Run the full test suite again. Then tell the user: what ran, what was dropped, the main numbers with their verdicts, how long it took, and anything open. Save this prompt's use in `docs/AI_PROMPTS.md` under a new heading "Exploratory extras", because the course requires prompts to be disclosed.

## When to stop and ask the user

Use the same stop points as `LAPTOP_RUN.md` (failed tests, a job failing twice, out of GPU memory, a needed code change after real runs started, mixed hardware), plus:
- after writing the Step 2 amendment;
- if test 1 (bit-identical baseline) fails, because then the existing baseline runs can't be reused as the dense reference;
- if items 1–2 of the budget won't fit.
