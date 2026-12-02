# AI prompts (combined)

**This is an edited, combined version, not the exact text of any prompt.** It merges the three setup prompts in `final_implementation/` at commit `6ba4f42` (one for reproducing Phase 1 and two versions for Phase 2) with the request that started the laptop run. AI (Claude) wrote this combined version.

- **What changed:** repeated instructions appear once and many are shortened. Account names, a shared project folder and teammates' names are left out.
- **Where the prompts differ:** the differences are listed after the combined prompt.
- **What was asked isn't always what was done.** It includes work we later changed or didn't run. [`PLAN.md`](../PLAN.md) has the final plan, [`PREDICTIONS.md`](PREDICTIONS.md) the final setup, and [`FINAL_SUMMARY.md`](FINAL_SUMMARY.md) the results.
- **What this doesn't show:** this file doesn't say which setup prompts were run, or when. Other chat messages aren't included.

## The combined prompt

### Role and goal

You are the only engineer for BrainSwap (CSCI-544, Group 27). Teammates handle the literature review and the report. Produce correct code, experiments, test results, tables and figures, plus diagnostics that explain the results. Correctness and traceability matter more than speed. **Never invent numbers.** Leave placeholders until jobs finish.

1. Reproduce Phase 1 and check it against the original results.
2. Compare each mechanism in matched experiments on at least three tasks: memory (Hopfield) vs a transformer, and spiking vs a non-spiking (analog) twin vs a transformer.
3. For each task, include a prediction written before its results, test-set numbers, paired 95% intervals over seeds, at least one control, one diagnostic, and a plain-language explanation, whatever the result.

One-step Hopfield retrieval over the current input is the same as attention, so any benefit must come from persistent memory. Ask when memory helps, how much computation sparse spiking saves, and what it costs in accuracy.

The midterm hypotheses are: memory helps with little data and hard classes; a memory bank lowers perplexity; and spiking matches its twin on classification but is worse at generation.

### Read first

Read these without editing them: the code map; the original Phase 1 code, settings, results and logs; the Phase 2 handoff (its method fact sheet, rules and updated generation files); the midterm report and slides; and a teammate's work log, which has the spiking design and AG News reference results. Don't use older or duplicate copies of the code. For the full Phase 2 prompt, also read the Phase 1 reproduction code and report, and stop if they don't exist. Never edit the reproduction folder.

### Reproduce Phase 1

- Retrain every Phase 1 setup with its original settings. Each result must be within the original mean ± 1 SD, or within 1 percentage point or 2% perplexity, whichever is looser. If the original checkpoints can be recovered, check their hashes and score them too.
- Put the code, setup script, job scripts and README in their own reproduction folder. Add the updated generation code and its tests, with defaults that keep the old behavior. Check that the leave-one-out fix is in the classifier training code; if not, apply it and say so. Set the paths, account and partition as parameters, with no personal paths hard-coded. The setup script should check the environment, install missing packages, prepare the data, check split sizes and record dataset hashes.
- **Classification:** train `baseline`, `hpool`, `hmem` and `hpool+hmem` on 20 Newsgroups and Banking77, with 10 and 25 examples per class and seeds 27–29. Use up to 1,500 steps, evaluate every 50 and use patience 10. Refresh memory every 200 steps and hide each example's own memory. Run 12 CPU array jobs, each training all four models.
- **Generation on 20 Newsgroups:** train `attn`, `bank0+beta` and `bank64` with seeds 27–29, for up to 20 epochs with patience 2, on a GPU.
- **AG News:** use the original source code unchanged if it can be recovered. Otherwise, rebuild it from the work log:
  - **Data:** a stratified 108k/12k train/validation split (seed 544), the official 7.6k test set, lowercase word and punctuation tokens, a 20k vocabulary from training text only, padding 0, unknown 1, length 128, and source-file hashes.
  - **Transformer classifier:** 4 pre-norm layers, width 256, 4 heads of 64, a 1,024-wide GELU feed-forward layer, learned positions, dropout 0.1 and masked mean pooling (8,313,348 parameters). Use AdamW (learning rate 3e-4, weight decay 0.01), batch 64, gradient clip 1.0 and FP32 for 5 epochs, choosing the best by validation accuracy.
  - **Hopfield equivalence:** load the transformer checkpoint into an explicit Hopfield lookup. At temperature 1, all 12,000 validation predictions must match. Report the largest logit difference in default FP32, the math backend and float64.
  - **Temperature:** train with 0.5, 1 and 2 on seeds 27–29, with the same starting weights and batch order for each seed. Choose on validation, then test 0.5 against 1.
  - **Recurrent models:** build the spiking network and its twin as described below (8,309,252 parameters each). Train each for 5 epochs with seeds 27–29.
  - **Generation:** train transformer, Hopfield (temperature 0.5), non-spiking and spiking models for 5 epochs with seeds 27–29, choosing the best by validation loss. Use causal models, a separate 20k-word output layer (13,452,320 parameters for the decoders) and the same seeded data loader. Inputs are tokens 1–127 and targets are shifted by one. Ignore padding and keep unknown words.
  - **Testing and speed:** score the 7,600 test articles (347,244 tokens, 2.23% unknown). Time batches of 64 × 128 on one GPU type: 5 warm-ups, then 3 rounds of 20 passes. Report the median and peak memory.
- Write one job script per AG News part or classification/generation group. Print the hostname, GPU details and commit at the start of each job. Use the original GPU type if possible; otherwise, record which one was used. In a reproduction report, list the original and new mean ± SD, the difference and pass/fail, and explain every failure. Cite the source of every AG News target. Exact CUDA reproducibility isn't expected.
- **Classification targets (validation accuracy %, mean ± SD), in the order `baseline`, `hpool`, `hmem`, `hpool+hmem`:**
  - 20 Newsgroups, 10 per class: 19.7±1.5, 17.4±1.4, 19.5±1.6, 19.4±2.3
  - 20 Newsgroups, 25 per class: 31.0±1.0, 27.0±1.4, 31.0±1.3, 29.4±0.6
  - Banking77, 10 per class: 67.9±0.6, 63.0±2.3, 67.4±1.0, 66.1±0.5
  - Banking77, 25 per class: 79.7±0.8, 74.0±0.4, 79.6±1.8, 77.9±0.6
- **20 Newsgroups generation targets (validation perplexity):** `attn` 125.05±1.44, `bank0+beta` 132.85±0.44, `bank64` 144.89±2.12.
- **AG News targets (test):**
  - Accuracy (%): transformer 90.57±0.43, Hopfield (temperature 0.5) 90.55±0.06, non-spiking 88.99±0.16, spiking 89.05±0.48.
  - Perplexity, in the same order: 54.10±0.11, 54.10±0.08, 152.36±3.76, 167.96±2.45.

### Tasks and predictions

**Memory**

- **H1, few labels:** Banking77 and 20 Newsgroups with 10 and 25 examples per class, plus CLINC150 with 5. Memory should help most with little data and hard classes.
- **H2, new intents without retraining:** split Banking77 into 50 seen and 27 unseen intents (seed 544). Add only 1, 5 or 10 examples of each unseen intent to memory. Build `hmem_open`, which predicts with a similarity-weighted vote over the stored labels. Compare it with nearest-neighbor lookup on frozen features, class averages and a transformer fine-tuned on the new examples. Report seen, unseen and harmonic-mean accuracy. The transformer should score 0% on unseen intents by design, and memory should score above 0%.
- **H3, damaged text:** remove words, add typos or shorten Banking77 and 20 Newsgroups test texts by 0%, 10%, 30% and 60%, with fixed seeds. Memory's advantage should grow with damage.
- **H4, associative recall:** use made-up key–value lists with 4, 16, 64 and 256 pairs. Compare attention, 64 memory slots and 64 slots with two lookup steps, at matched parameter counts. Memory or repeated lookup should lose accuracy more slowly.
- **H5, 20 Newsgroups generation:** vary memory slots and learned sharpness in a 2×2 test, with a starting-weight control and tests of 16 slots, 256 slots and two lookup steps. Memory slots should lower perplexity.

**Spiking**, with a matched non-spiking twin and a same-size transformer for reference:

- **S1, few labels:** use Banking77 and 20 Newsgroups with 10 and 25 examples per class, and H1's subsets, seeds and training limits. Spiking should be about as accurate as its twin.
- **S2, accuracy vs estimated energy:** use all of SST-2 and IMDB and test spike thresholds 0.5, 1, 1.5 and 2. Accuracy should be nearly equal, at much lower estimated energy.
- **S3, long text:** use Long Range Arena byte-level IMDB at 512, 1k, 2k and 4k tokens. Measure accuracy, time and peak memory, and record when models run out of memory. Cost should grow linearly for recurrent models and quadratically for the transformer.
- **S4, early decisions:** score IMDB and Banking77 after 10%, 25%, 50%, 75% and 100% of each text, along with the cost. Recurrent models should have a constant cost per token.
- **S5, 20 Newsgroups generation:** train for up to 20 epochs with patience 2. Spiking should be worse than its twin.

If time is short, H1, H2, H5, S1, S2 and S5 are required. Add H3, H4, S3 and S4 in that order.

**Also requested in the other Phase 2 prompt:**

- few-label tests with 1, 3 and 5 examples per class on Banking77, CLINC150 and HWU64;
- a second new-intent test on CLINC150 (100 seen and 50 unseen intents);
- different sequence lengths for associative recall, and the ListOps long-input task;
- full-data AG News, a Hopfield temperature test on 20 Newsgroups and Banking77, and a three-way spiking, twin and transformer comparison;
- cached generation speed, if time allows.

### Stages

Finish one stage at a time. For each one, pass a small CPU smoke test, then run the jobs and add a table and figure to `final-results/`. Then stop and report. These stages follow the shorter Phase 2 prompt; the other is numbered differently.

0. **Setup:** combine the original and updated code and add tests. Write shared code for model names, metrics, speed and energy. Write predictions and rerun rules before any results.
1. **Reproduce and test Phase 1:** retrain the 48 classification runs and the three generation models, check them against the originals, then score them on the test set. Report accuracy, macro-F1, intervals, perplexity with and without unknown words, and unknown-word rates in greedy output. Add seeds 30 and 31 for `baseline` and `hmem`.
2. **Controls:** choose nearest-neighbor and Hopfield readout settings on validation, then test them. Add TF-IDF with logistic regression and a wider transformer within 0.1% of `hpool+hmem`'s parameters. Run the generation tests and separate the effects of memory slots, sharpness and code or starting weights.
3. **Diagnostics:** check how often the top retrieved label matches the true label and the prediction. Measure retrieval entropy and show three examples. Clear the memory, shuffle its labels and swap two intents' labels. Check memory-slot use. Show whether the model uses its memory.
4. **Spiking model:** use 4 layers and process one token at a time.
   - Potential = 0.9 × previous potential + input projection + recurrent projection. Normalize it, then add a 5×-wide GELU feed-forward output to get the drive.
   - Spiking units output 1 when the drive reaches the threshold (1 by default), otherwise 0. Their surrogate gradient is the derivative of `sigmoid(5(drive − threshold))`. The twin outputs `sigmoid(5(drive − threshold))`. Subtract the output from the potential.
   - Padding must keep the state unchanged and be left out of pooling. Use no dropout. Cut gradients every 8 tokens but carry the state forward; without this, they grow to about 1e13 and training collapses.
   - Give both models the same shapes, starting weights and data order. Test for binary spikes, nonzero surrogate gradients, equal parameter counts, and correct padding and gradient cuts. Both must reach 100% on 128 examples (by about step 60 in the Phase 1 prompt).
   - Check that AG News with seed 27 is in the reported range before new tasks. If the original spiking code is found, use it and record the change. Measure spike rates over the full test set.
5. **Tasks:** run H1–H5 and S1–S5 in priority order.
6. **Efficiency:** test every model on one GPU type, with batch 64, one warm-up and the mean of three timed passes, synchronizing CUDA. Report parameters, examples per second and peak memory. Estimate energy from full-test spike rates and 45 nm costs (4.6 pJ per multiply-accumulate and 0.9 pJ per accumulate; Horowitz, 2014). Label it as estimated.
7. **Results:** create one table and figure per task, plus a main table with each prediction, result, interval and verdict. Add `RESULTS_SUMMARY.md` and `PLANNED_VS_COMPLETED.md`. Cite a source file for every claim, and use figures with error bars.

### Rules

- **Feedback:** the project was "not novel enough" and had "too much jargon". The contribution is showing **where these mechanisms help and where they don't**, on standard tasks and on targeted tests designed to need them. Say which kind each result is, and never use targeted tests in place of standard ones. Use plain model names, define acronyms and keep technical detail in an appendix. For each task, explain what was tested, what happened and why, with an analogy where helpful.
- **Results:** use test results only for headline tables, and validation results for choices. **Never retune on test data.** Never cite the old "27% better" result. Freeze results before writing about them. Negative results are valid if they're well explained.
- **Reruns:** set thresholds in advance.
  - If pooling's final score is more than 5 points below its best, report the best checkpoint's test score and note the instability.
  - If spiking stays at chance or diverges, choose its slope, threshold and gradient-cut length using validation data from seed 27 only. Fix that choice, rerun every seed and report the search.
  - If a run reaches its training limit, rerun it with a higher one (30 epochs for generation) and report it.
  - If `hmem_open` is no better than nearest-neighbor lookup on unseen intents, report that and use the memory changes to show whether it uses its memory.
  - If computing time runs short, follow the priority order and record what was dropped.
- **Metrics:** report accuracy, macro-F1, paired differences, paired-t and bootstrap 95% intervals, and Wilcoxon p-values. Use seeds 27–29, plus 30–31 for headline comparisons.
- **Data:** record dataset sources, versions, split sizes and hashes. Keep the same nested training subsets, training limits and run-folder names. Use the Phase 1 tokenizer (lowercase words and punctuation, no digits, up to 20k words from training text) and 128 tokens, except in S3. When a dataset has no validation split, use a stratified 10% with seed 544.
- **Code:** use one codebase for every computer, with paths in settings or command-line options. Add a launcher that skips finished work and resumes partial runs. Every training script must resume exactly, and tests must prove it. Keep notebooks and job scripts small, choose the device automatically (with an override), and check Apple GPU results against the CPU. Load only checkpoints made by the project, because they're pickle files.
- **Hardware:** never mix hardware in a paired comparison, and benchmark every model on one GPU type. Record the device, GPU, hostname, seed, parameters, dataset hash and Git commit.
- **Optional experiments:** only after the main work, try a k-winners-take-all sparsity test (5%, 10%, 25% and 50% of feed-forward units) and one sparse-encoder + memory 2×2 test (Banking77, 10 examples per class, 3 seeds). Label both exploratory. Add no other new mechanisms, such as liquid neural networks, STDP or dendritic models.
- **Checks:** test the memory code (including six bank-zero checks), spiking model, statistics against SciPy, saving and loading every model, split sizes and repeatable text damage. The Phase 1 smoke test must take under 10 minutes, and the Phase 2 test of every stage under 15. Run a high-effort code review before real training.
- **Handoff:** in the README, explain the layout, smoke test, exact commands, number of jobs and expected time. At the end of each stage, report what passed, what to run next, what's pending and any open questions. Also say which Phase 1 parts depend on recovering the original code.
- **Before starting:** confirm access, computing time, GPU type, whether the original code and checkpoints exist, new datasets and models, seeds, where results go, deadlines and phase names. **Save the AI prompts, because the course requires them to be disclosed.**

### Run and finish the experiments

This is the exact request that started the laptop run:

> Read docs/LAPTOP_RUN.md and follow it and finish it

The detailed instructions it refers to are in [`LAPTOP_RUN.md`](LAPTOP_RUN.md).

## Where the prompts differ

| Topic | Phase 1 reproduction | Phase 2, shorter version | Phase 2, full version |
| --- | --- | --- | --- |
| **Starting point** | Original Phase 1 code, plus recovered or rebuilt AG News code | Original Phase 1 code with updated files | The finished Phase 1 reproduction |
| **Where to run** | CARC (USC's computing cluster): CPU for classification, GPU for generation | Mainly Colab and a Mac; CARC is optional | CPU (CARC or a Mac) for classification; CARC GPU for generation, long text and speed tests |
| **Tasks** | Phase 1 tasks only | H1–H5 and S1–S5 | Broader targeted tests, including HWU64, extra CLINC150 tests and ListOps |
| **Work order** | Parts A and B | Stages 0–7 | Stages 1–8, with optional experiments (Stage 6) before speed tests and final results |
| **Optional experiments** | None | Only after Stage 7 | Only after Stages 1–5 |
| **If time is short** | Not specified | Required tasks first, then H3, H4, S3 and S4 | Test Phase 1, then run the generation controls, spiking experiments, new-intent and sentiment tests, then everything else |

The setup prompts also suggested Claude models, effort settings, planning first and working on one stage per session. The laptop run used one GPU and followed `LAPTOP_RUN.md`.

## Exploratory extras (Stage 8)

Stage 8 used a separate prompt, which isn't merged into the combined prompt above. **An exact copy is in [`PROMPT_K_HYBRID.md`](PROMPT_K_HYBRID.md).**

- **Source:** `phase2_k_hybrid/docs/PROMPT_K_HYBRID.md` at commit `fa2b07f` on the `phase2-implementation` branch. Its first part is the original prompt, `final_implementation/PROMPT_PHASE2_K_HYBRID.md` from commit `7ff16f3`, with small edits.
- **Its run instructions are out of date here:** they describe the branch's layout (a separate Stage 9, `configs/paths_kwta.yaml` and `src/kwta_analysis.py`). We moved the code into this branch's Stage 8 instead, so use "Exploratory extras (Stage 8)" in [`README.md`](../README.md).
- **What it asked for:** a k-winners-take-all sweep (top 50%, 25%, 10% and 5% of feed-forward units) on Banking77, and one sparse-encoder + memory 2×2, both labeled exploratory, with predictions written before training, validation-only choices, the Phase 2 rerun rules, and every result reported.
- **How it was used:** the user asked Claude to move the branch's code into this branch's structure as Stage 8, then run it with the prompt and write it up as in Stage 7. Claude did that in one Claude Code session. That request isn't quoted here, and no other chat messages are included.
- **Where we didn't follow it:** the prompt asked Claude to show the user the new predictions and wait for approval before training, and to do a high-effort code review. Claude didn't wait. Before training, it only checked its own changes; the high-effort review ran after the results were in. The user accepted both deviations afterwards (dated note in [`PREDICTIONS.md`](PREDICTIONS.md)). [`FINAL_SUMMARY.md`](FINAL_SUMMARY.md) (**Exploratory extras (Stage 8)**) has the details.
