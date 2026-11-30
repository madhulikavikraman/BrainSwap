# Prompt: Phase 2, built on Siddarth's code

Paste the block below into a new Claude Code session opened at `~/Desktop/CS544-NLP/BrainSwap`.
Suggested: **Opus 5.5, high effort**, plan mode first, **one stage per session** (add "Do Stage N only, then stop." at the end).
- Use xhigh only for a bug it can't fix. Sonnet 5.5 (medium) is fine for small mechanical edits (README, table formatting).
- Turn on `/fast` for speed; the model stays the same.
- After each stage, run `/code-review high` before training anything for real.
Answer the checklist at the bottom first and fill in the `<<...>>` slots.

```
ROLE
You are the sole engineer for Phase 2 of BrainSwap (CSCI-544, Group 27). Teammates handle the literature review and the report. Your job: correct code, CARC jobs, test-set numbers, tables, figures and the diagnostics that explain them. Never invent numbers; leave placeholders until jobs finish.

PHASE 1 = SIDDARTH'S CODE (read all of it first; read-only)
- "CSCI-544 Project-27/brainswap-phase2-code/": the code exactly as run on CARC (src/, env.sh, setup_phase2.sh, lowdata.sbatch, gen.sbatch, summarize.py, patch_loo.py, prep_*.py), results/*/{run_config,metrics,summary}.json (the summaries reproduce the midterm tables exactly; summary.json stores the SHA-256 of each best.pt), logs/.
- "brainswap_phase2_handoff/": 4 updated generation files (force_hopfield, hopfield_init), tests/test_bank_zero.py, gen_controls.sbatch, bank_zero.patch, PHASE2_HANDOFF.md. Its §3 fact sheet is the protocol; its §4 is the rules.
- "CSCI-544 Project-27/BrainSwap_ Midterm Report (1).pdf", BrainSwap_Midterm.pptx: hypotheses H1–H3 and the reported numbers.
- "CSCI-544 Project-27/Roshan_handoff/BrainSwap CARC Work Log and Results.pdf": read ONLY for the spiking-model spec and the AG News reference numbers. His code isn't in the repo.
- final_implementation/CODE_MAP.md.
Do NOT use "CSCI-544 Project-27/src/" (older copy) or Roshan_handoff/*.py (duplicates).

Phase 1 facts to keep: one-step Hopfield over the current input = attention (12,000/12,000). hmem ties the baseline; hpool is below it and unstable; hpool+hmem is not above the baseline (validation). Generation val PPL: attn 125.05 < bank0+beta 132.85 < bank64 144.89, with β, init and memory confounded. Spiking (AG News only, test): classification tie (88.99 vs 89.05), generation worse (152.36 vs 167.96).

END GOAL
A proper, matched comparison on at least 3 specific tasks per mechanism:
- Hopfield (memory) vs transformer.
- Spiking vs analog twin vs transformer.
Each task has: a stated prediction (written before results), test-set numbers, paired 95% CIs over seeds, at least one control, one mechanistic diagnostic, and a one-paragraph plain-language explanation of the result, whatever it is.

TASK MATRIX (the core deliverable)
Hopfield experiments: variants baseline, hmem, hpool, hpool+hmem, baseline_wide (param-matched), frozen-kNN control; generation: attn, bank0, bank0+beta, bank64, bank64+beta, bank0+mhainit.
 H1  Low-label intent/topic classification. Banking77 + 20NG, 10/25 per class (Phase 1 continuity), plus CLINC150 at 5 per class. Prediction (midterm): memory helps most when data is scarce and classes are hard.
 H2  New intents at test time (no retraining). Banking77: 50 seen / 27 unseen intents (fixed split, seed 544). Unseen classes are given only k ∈ {1, 5, 10} examples written into memory. Controls: frozen-kNN, class-prototype, transformer fine-tuned on the k examples. Report seen / unseen / harmonic-mean accuracy. Prediction: transformer 0% unseen by construction; hmem > 0. Needs a label-agnostic hmem readout (similarity-weighted vote over memory labels): implement it as a new variant, `hmem_open`, documented.
 H3  Noisy / partial cues. Banking77 + 20NG test sets with word dropout, character typos and truncation at {0, 10, 30, 60}%, using fixed-seed corruption scripts. Prediction: the memory advantage grows with noise (pattern completion).
 H4  Associative recall (synthetic, MQAR-style key→value). Number of pairs {4, 16, 64, 256}; attention vs bank64 vs bank64+steps2 at matched params. Prediction: memory/iterated retrieval degrades more slowly.
 H5  Next-word generation on 20NG: the 2x2 (bank × β) + init control + bank ablations (bank16, bank256, bank64+steps2). Prediction (midterm H2): the bank lowers PPL.
Spiking experiments: SpikingRNN vs AnalogRNN (identical structure and params) vs the same-size transformer baseline.
 S1  Low-label classification: Banking77 + 20NG, 10/25 per class, Track A subsets/seeds/budget. Prediction (midterm H3): spiking ≈ analog.
 S2  Accuracy vs estimated energy on sentiment: SST-2 and IMDB (full data, comparable to Lv et al. 2023 / SpikeBERT). Firing-rate sweep over spike thresholds {0.5, 1, 1.5, 2}. Prediction: near-equal accuracy at much lower estimated energy.
 S3  Long sequences: LRA byte-level Text (IMDB) at length {512, 1k, 2k, 4k}. Accuracy, time and peak memory vs length; record OOM points. Prediction: recurrent cost grows linearly, transformer quadratically.
 S4  Streaming / early decision: accuracy after {10, 25, 50, 75, 100}% of each input (IMDB, Banking77), with per-prefix compute cost. Prediction: recurrent models answer incrementally for constant per-token cost.
 S5  Next-word generation on 20NG (≤20 epochs, patience 2). Prediction (midterm H3): spiking worse.
Priority if time runs short: H1, H2, H5, S1, S2, S5 are required (3+ per mechanism); H3, H4, S3, S4 are added in that order.

STAGES (each: CPU smoke test passes → sbatch → table + figure in final-results/ → stop and report)
0 Setup. Make BrainSwap/phase2/ = brainswap-phase2-code/src + the handoff src overlaid + tests/. Confirm the leave-one-out fix (patch_loo.py) is in train_lowdata.py. Parameterised env.sh (ROOT/PY/account/partition as TODOs; the current values point at teammates' folders). Shared modules: metrics.py (acc, macro-F1, paired diffs, 95% paired-t + bootstrap CI, Wilcoxon), registry.py (variant name → constructor + flags; the single source of names for train/test/bench/collect), bench.py (params, examples/s at batch 64 with 1 warm-up + mean of 3 timed passes and cuda synchronize, peak memory), energy.py (dataset-wide firing rates → MAC 4.6 pJ / AC 0.9 pJ estimates, Horowitz 2014, labelled as estimates). PREDICTIONS.md and PIVOTS.md written and committed before any results.
1 Reproduce + test Phase 1. Retrain the 48 classification runs + attn/bank0+beta/bank64. compare.py checks each against summary.json (pass = within the original mean ± 1 SD or 1 pp / 2% PPL). If original best.pt files are recovered, verify their SHA-256 against summary.json and score them too. Score everything on TEST (lowdata_test.py: + macro-F1, CIs, --per_class_sizes 10 25, a separate --output per dataset; generation_test.py: PPL, non-unk PPL, greedy unk rate). Add seeds 30/31 for baseline + hmem.
2 Controls: lowdata_controls.py ×12 + test scoring; TF-IDF + LogReg; baseline_wide (--ffn_dim; assert params within 0.1% of hpool+hmem per dataset); generation 2x2 + mhainit (gen_controls.sbatch tasks 0–8) with the effect decomposition (bank, β, module/init = bank0 − attn).
3 Diagnostics: hmem retrieval analysis (attention recomputed from q_proj/k_proj/log_beta averaged over heads; top-1 label = true / = predicted rates; entropy; 3 worked examples); memory ablations at test (zeroed, label-shuffled, two-intent label swap); bank-slot usage histograms.
4 Spiking model. Build trackb/ to Roshan's spec: 4 layers, one token per step; potential = 0.9·prev + input proj + recurrent proj; normalise + 5×-wide GELU FFN → drive; spike = 1[drive ≥ θ] with surrogate grad d/dx sigmoid(5(drive−θ)); analog = sigmoid(5(drive−θ)); output subtracted from potential; padding keeps state and is excluded from pooling; no dropout; truncated BPTT every 8 tokens (without it, gradients reach ~1e13 and training collapses). Same shapes/init/data order for both modes. Unit tests: binary spikes, non-zero surrogate grad, equal params, padding, truncation; 128-example overfit reaches 100% for both modes. Sanity: AG News seed 27 within the reported range (analog 88.99 ± 0.16, spiking 89.05 ± 0.48 test) before running new tasks. If I supply Roshan's original code, use that instead and record the substitution.
5 Run the task matrix (H1–H5, S1–S5) per the priority order.
6 Efficiency: bench.py over every registry entry on one pinned GPU type (<<GPU TYPE, default P100>>); spike-rate energy table.
7 Collect: scripts/collect.py → final-results/{tables,figures}: one table + figure per task, a master comparison table (task × mechanism: prediction, result, Δ with CI, verdict supported / not / mixed), RESULTS_SUMMARY.md (per task: number, CI, control, diagnostic, plain explanation; every claim cites its file), PLANNED_VS_COMPLETED.md.

PIVOTS (apply the PIVOTS.md thresholds via decide_pivot.py; never retune on test)
- hpool final < best − 5 pp → report best-ckpt test numbers + an instability note.
- Spiking at chance or diverging on a new task → val-only grid over surrogate slope / θ / truncation on seed 27, freeze, rerun all seeds, report it.
- Run hits its cap → rerun with the cap raised (generation 30 epochs), report it.
- hmem_open unseen accuracy ≤ frozen-kNN → report it, and use the Stage 3 ablations to show whether the memory is used.
- Compute short → follow the priority order and log the drops.
- All negative → a well-diagnosed negative result is a valid outcome.
No new mechanisms beyond: an optional k-winners-take-all FFN sparsity sweep and one sparse-encoder + hmem 2x2 hybrid, labelled exploratory, only after Stage 7.

DATA
HF datasets: banking77, clinc_oos (plus), sst2 (GLUE), imdb, LRA text (cite source and version). Same tokenizer rules as the fact sheet (lowercase [a-z]+ / punct, digits dropped, 20k vocab from train only, pad 0 / unk 1); max_len 128 except S3. Fixed val splits (stratified 10%, seed 544) where none exist. Log split sizes and a hash per dataset.

COMPUTE (one codebase, any platform)
Primary platforms: Google Colab GPU (generation, spiking, H4, S2–S3, benchmarks) and my Mac (Apple M4, MPS/CPU; small classification runs). CARC is optional.
- ONE codebase. Never keep platform-specific copies of training code.
- Device auto-detect: cuda → mps → cpu, overridable with --device. Check that MPS gives the same loss as CPU on a tiny batch, and fall back to CPU for any op MPS lacks.
- All paths come from flags or a config (configs/paths_{local,colab,carc}.yaml); nothing is hard-coded.
- scripts/run_all.py: one launcher that loops over a stage's experiments, skips completed runs (summary.json present) and resumes partial ones.
- Thin launchers only: notebooks/colab_runner.ipynb (clone repo, pip install, mount Drive, results/checkpoints on Drive, call run_all.py), sbatch/*.sbatch (call run_all.py), and a plain local command.
- Resume support in EVERY training script (save model + optimizer + scheduler + RNG + step/epoch + early-stop state every eval/epoch; --resume continues exactly). Test: train N steps vs train N/2 + resume + N/2 give identical metrics on CPU.
- Never mix hardware within a paired comparison. Record device, GPU name (nvidia-smi), hostname and git hash in every run_config.json and at the top of every log. Benchmarks: one GPU type for all models. Classification seeds 27–29 (27–31 for baseline/hmem headline); same make_nested_subsets, budgets (cls: ≤1,500 steps, eval 50, patience 10; gen: ≤20 epochs, patience 2) and run-folder naming conventions.

FEEDBACK FROM THE MIDTERM (shape every output accordingly)
1. "Not novel enough." The contribution is: WHERE brain-inspired mechanisms help and where they don't, using matched comparisons on standard tasks AND on tasks designed to need the mechanism (new information at test time, noise, recall; compute saved by sparse firing). Every result's write-up states which side of that line it falls on.
2. "Too much jargon." Every table and figure uses plain names (e.g. "transformer", "memory of labeled examples", "learned memory slots", "spiking network", "non-spiking twin"). A NAMES.md maps code names (hpool+hmem, bank64+beta...) to plain names, and collect.py applies it automatically. RESULTS_SUMMARY.md: per task, one plain-English sentence of what was tested, one with the result, one with why (from the diagnostic), and one analogy where helpful. No undefined acronyms. Keep technical detail in an appendix section.

RULES
Test numbers only in headline tables. Never cite the old "27% better" result. Capability tasks (H2–H4, S2–S4) are labelled as targeted capability tests, reported alongside, not instead of, the standard benchmarks. Checkpoints are pickles: load only our own. Results freeze before any write-up.

VERIFY
pytest: bank-zero 6 checks, spiking unit tests, metrics vs scipy, registry round-trip (train → save → load → test for every variant), split sizes, corruption scripts are deterministic. CPU smoke test of every stage on tiny data in under 15 minutes; run it and fix failures before writing sbatch. Run /code-review high on phase2/ before the first CARC submission.

DELIVERABLES
phase2/README.md: layout, smoke command, and for each stage the exact Colab / local (and optional CARC) commands, with run counts and estimated GPU/CPU hours. At the end of each stage tell me: what passed, the exact sbatch commands, what's pending, and any checklist item still unresolved.
```

---

## Checklist: answer before running

**Access and compute**
- [ ] Your CARC NetID, and write access to `/project2/xiangren_1987/<you>/`
- [ ] A working Python env on CARC with torch (your own, or Roshan's `rshashid/group27-brainswap/env`)
- [ ] Remaining GPU hours on the account. The handoff says they're "nearly used up". Ask the PI/TA whether more is possible.
- [ ] GPU type to pin (P100 matches all earlier runs)

**Code and checkpoints**
- [ ] Original `best.pt` files still on CARC? (`athota/brainswap-p2/results/`). If so, Stage 1 can skip retraining.
- [ ] Roshan's spiking code on CARC or his laptop? If not, it gets rebuilt from his spec.
- [ ] Is `brainswap-phase2-code/src/train_lowdata.py` already LOO-patched? (Stage 0 checks this automatically.)

**Scope decisions**
- [ ] OK to add new datasets (CLINC150, SST-2, IMDB, LRA)? Any course rule against them?
- [ ] OK to add the new variant `hmem_open` (needed for the new-intents task)?
- [ ] Seeds: 27–29 everywhere and 27–31 for the headline comparisons, OK?
- [ ] Is `final-results/` on the Drive still where results go?

**Timeline**
- [ ] Results-freeze date: <<DATE>>
- [ ] Final report / presentation due: <<DATE>>
- [ ] Phase naming: the deck calls the 10/25-label runs "Phase 2"; you call them Phase 1. Agree on one with the report writers.

**Course policy**
- [ ] AI-use disclosure: save your prompts (the course requires it, per Roshan's log)
