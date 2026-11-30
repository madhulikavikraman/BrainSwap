# Predictions (pre-registered)

Written on 2026-11-29 and committed **before any Phase 2 result exists** (the git history shows this file predating every Phase 2 run folder). After the first result lands, this file only gets additions under "Amendments", each dated and saying why. Earlier text is never edited.

**What was already known when this was written.** Phase 1 *validation* results: the memory of labeled examples ties the transformer on classification; learned-query pooling is below it and unstable; next-word models with memory slots have higher (worse) perplexity than the transformer, with sharpness and memory confounded; the spiking network ties its non-spiking twin on AG News classification and is worse at next-word prediction (all listed in `PHASE2_HANDOFF.md` §3 and the midterm report). We keep the midterm predictions **unchanged** even where Phase 1 points against them, because rewriting a prediction after seeing data would defeat its purpose.

**What the project claims to contribute.** We map *where* two brain-inspired mechanisms help and where they don't, using matched comparisons on two kinds of task:

- **Standard benchmarks**: H1, H5, S1, S5.
- **Targeted capability tests**: H2, H3, H4, S2, S3, S4. These are tasks designed so the mechanism *should* matter: new information at test time, noise, recall, compute saved by sparse firing, long inputs, early decisions.

Capability tests are reported alongside the standard benchmarks, never instead of them. Every write-up says which kind of task a result comes from.

Plain names are used below, with code names in brackets (see `NAMES.md`).

---

## Decision rule (same for every task)

1. **Numbers.** Test-set numbers only, from checkpoints chosen on validation. The test set is scored once per frozen configuration and is never used for any choice.
2. **Pairing.** Every comparison pairs models that share seed, data subset, batch order, training budget and hardware type. Seeds are 27–29. The transformer vs memory-of-labeled-examples headline in H1 also uses seeds 30 and 31.
3. **Interval.** The primary interval is the **95% paired-t interval over seeds** of the difference A − B (`metrics.paired_t_ci`). Alongside it we report:
   - a 95% paired bootstrap over test examples (10,000 resamples, seed 544);
   - a Wilcoxon signed-rank test. With 3 seeds its smallest possible p-value is 0.25, so it never decides a verdict.
4. **Cell verdict** (`metrics.cell_verdict`). For a predicted direction A > B:
   - **supported**: the interval lies above 0;
   - **opposite**: it lies below 0;
   - **not supported**: otherwise.

   For a predicted tie (A ≈ B with margin δ):
   - **supported**: the whole interval lies inside ±δ;
   - **opposite**: it lies entirely outside ±δ;
   - **not supported**: otherwise. A tie can't be shown with too few seeds, and we say so rather than call it a tie.
5. **Task verdict** (`metrics.overall_verdict`):
   - **supported**: every primary cell is supported;
   - **not supported**: no primary cell is supported;
   - **mixed**: otherwise.

   Secondary analyses never change a task verdict.
6. **Tie margins** (fixed now):
   - δ = 2.0 percentage points for low-label classification (S1), where seed-to-seed spread is 1–2 points;
   - δ = 1.0 point for full-data sentiment (S2).
7. **No correction for multiple comparisons.** Every cell is shown, so the reader sees how many were tested. Anything not listed here is labelled *exploratory*.
8. **Practical size.** Differences under 1 point of accuracy, or under 2% relative perplexity, are called "negligible" in the text even if their interval excludes 0.

---

## Memory experiments (Hopfield)

### H1. Few labeled examples (standard benchmark)

- **Question.** Does a transformer that can look up its labeled training examples classify better when labels are scarce?
- **Prediction** (midterm H1). The memory helps most when data is scarce and classes are hard to tell apart:
  - a bigger gain on Banking77 than on 20 Newsgroups;
  - a bigger gain at 10 than at 25 examples per class.
- **Primary cells.** Transformer + memory of labeled examples (`hmem`) minus transformer (`baseline`), test accuracy, direction ">". Five cells:
  - Banking77 at 10 and at 25 per class;
  - 20 Newsgroups at 10 and at 25 per class;
  - CLINC150 at 5 per class (150 in-scope intents, official splits, out-of-scope examples removed).
- **Secondary cells** (direction ">"). These test the "most" part:
  - the gain at 10 per class minus the gain at 25 per class, per dataset;
  - the Banking77 gain minus the 20 Newsgroups gain, per size.
- **Controls.** Each control must also be beaten for the memory to count as the reason for a gain:
  - size-matched wider transformer (`baseline_wide`, parameters within 0.1% of the largest memory model). This rules out "it's just more parameters";
  - nearest-neighbour lookup and soft lookup on frozen transformer features (`knn`, `hopfield_readout`, k and sharpness picked on validation). These show what retrieval alone does without joint training;
  - word-frequency features + logistic regression (`tfidf_lr`).
- **Reported without a prediction.** Learned-query pooling (`hpool`) and its combination with the memory (`hpool+hmem`).
- **Diagnostics.**
  - How often the most-retrieved memory item has the true label, and how often it has the predicted label.
  - Retrieval entropy, plus 3 worked examples.
  - The test-time memory ablations described under "Diagnostics" below.

### H2. New intents at test time, no retraining (targeted capability test)

- **Question.** Can the memory model recognise intents it never trained on, just by having a few examples of each written into its memory?
- **Setup** (fixed now).
  - Banking77 classes are split 50 seen / 27 unseen with `random.Random(544).sample(range(77), 27)` as the unseen set.
  - Models train on seen classes only, at 25 per class with the Phase 1 budget.
  - At test time each unseen intent gets k ∈ {1, 5, 10} examples, drawn per seed and nested 1 ⊂ 5 ⊂ 10. They are written into memory; no weights change.
  - Evaluation uses the full test set with all 77 labels possible.
  - We report seen accuracy, unseen accuracy and their harmonic mean.
- **The model.** The open-label memory model (`hmem_open`) reads its answer as a similarity-weighted vote over the labels stored in memory. This lets it output labels it never trained on.
- **Prediction** (as given in the Phase 2 brief).
  - (a) The transformer gets 0% on unseen intents by construction. Its output layer has no slot for them, so this is a sanity check, not evidence.
  - (b) The open-label memory model gets more than 0% on unseen intents at every k. This is the primary cell, direction ">" against 0.
- **The informative comparison.** (b) is close to guaranteed whenever retrieval works at all, so a "supported" verdict on (b) alone is not reported as a win. The informative comparison (secondary, direction ">") is open-label memory minus nearest-neighbour lookup on frozen features, unseen accuracy, at each k.
- **Controls** (all at the same k).
  - Nearest-neighbour lookup and class-average lookup on frozen transformer features (`knn`, `prototype`).
  - Transformer fine-tuned on the new examples (`finetune_k`): the output layer is extended to 77 classes, then the model is fine-tuned for a fixed 100 steps at learning rate 3e-4. Each step mixes the k unseen examples with an equal number of seen-class examples. Nothing is tuned on test.
- **Diagnostic.** For each unseen-intent test query: is an unseen-class example among the top retrieved items, and at what rank?
- **Default to confirm.** Stage 5 may refine the setup choices above only before any H2 number exists. Any change is logged in `PIVOTS.md`.

### H3. Noisy or partial inputs (targeted capability test)

- **Question.** Does looking up stored examples make the model more robust when the input is damaged? This is the "pattern completion" idea.
- **Setup.**
  - Banking77 and 20 Newsgroups test sets.
  - Three damage types, each at 0, 10, 30 and 60%:
    - word dropout (each word removed with probability p);
    - character typos (each word gets one random edit with probability p: substitute, delete, insert or swap);
    - truncation (keep the first ⌈(1 − p)·L⌉ of the L real tokens, at least 1).
  - Damage is applied with a fixed seed per example index and only at test time. The checkpoints are the H1 checkpoints, trained on clean text.
- **Prediction** (Phase 2 brief). The memory's advantage grows with noise.
- **Primary cells.** For each dataset × damage type (6 cells), at 25 per class: (memory − transformer gap at 60%) minus (gap at 0%), direction ">". The same comparison at 10 per class is secondary.
- **Control.** The size-matched wider transformer under the same damage.
- **Diagnostic.** How often the most-retrieved item has the true label, as a function of damage level.

### H4. Associative recall, synthetic key→value lookup (targeted capability test)

- **Question.** When a sequence lists many key→value pairs and then asks for some keys, do memory slots or repeated lookups recall better as the number of pairs grows?
- **Setup.**
  - Multi-query associative recall with {4, 16, 64, 256} pairs; keys and values come from separate token ranges.
  - Accuracy is measured on the answer positions of a fixed-seed synthetic test set.
  - Models: transformer (`attn`), 64 learned memory slots (`bank64`), and 64 slots with two lookup rounds (`bank64+steps2`). The transformer's feed-forward width is raised so its parameters match the slot models.
- **Prediction** (Phase 2 brief). The memory / repeated-lookup models degrade more slowly.
- **Primary cells** (direction "<" on the drop). The drop in accuracy from 4 to 256 pairs:
  - for 64 learned memory slots, compared with the transformer's drop;
  - for 64 slots with two lookup rounds, compared with the transformer's drop.
- **Note written before results.** Learned memory slots are fixed after training, so they can't hold the key→value pairs of a new sequence. Recall must go through attention over the sequence in all three models, and the slots could help only indirectly. Two lookup rounds act on the in-sequence keys themselves, so they are the more plausible winner. We expect the slots-only cell to be the weaker of the two.

### H5. Next-word prediction on 20 Newsgroups (standard benchmark)

- **Question.** Do learned memory slots make a next-word model better?
- **Prediction** (midterm H2). The memory slots lower perplexity.
- **Primary cells** (direction "<", test perplexity). These isolate the slots from the sharpness (inverse temperature) setting:
  - 64 learned memory slots (`bank64`) minus no memory slots (`bank0`), both at fixed sharpness;
  - 64 slots with learned sharpness (`bank64+beta`) minus no slots with learned sharpness (`bank0+beta`).
- **Secondary (decomposition).**
  - Sharpness effect: `bank0+beta − bank0` and `bank64+beta − bank64`.
  - Code / starting-weight effect: `bank0 − attn`.
  - Starting weights alone: `bank0+mhainit − attn` versus `bank0 − attn`.
- **Exploratory ablations.** 16 and 256 slots, and 64 slots with two lookup rounds: does perplexity fall as slots are added?
- **Also reported.** Perplexity without unknown-word targets, and the unknown-word rate in greedy decodes.
- **Diagnostic.** Memory-slot usage: share of attention on slots vs on the text, per-slot usage histogram, and unused slots.

---

## Spiking experiments

The spiking network (`spiking`) and its non-spiking twin (`analog`) have identical structure, parameters, starting weights and data order (Roshan's spec; built in Stage 4). The same-size transformer (`baseline` / `attn`) is reported as the reference.

### S1. Few labeled examples (standard benchmark)

- **Prediction** (midterm H3). The spiking network is about as accurate as its non-spiking twin on classification.
- **Primary cells.** Spiking minus non-spiking test accuracy, direction "≈" with δ = 2.0 points. Four cells: Banking77 and 20 Newsgroups, each at 10 and 25 per class. Same subsets, seeds and budget as H1.
- **Reported as reference.** Transformer and word-frequency baseline.
- **Diagnostic.** Firing rate over the whole dataset, per layer (padding excluded), and gradient norms during training.

### S2. Accuracy vs estimated energy, sentiment (targeted capability test)

- **Data.**
  - SST-2 (GLUE): its test labels are not public, so the official validation set is our test set, and validation is a stratified 10% of train (seed 544).
  - IMDB: the official test set, with validation a stratified 10% of train (seed 544).
  - Inputs are 128 tokens, cut identically for every model.
- **Prediction** (Phase 2 brief). Near-equal accuracy at much lower estimated energy.
- **Primary cells.**
  - (i) Spiking minus non-spiking test accuracy, direction "≈" with δ = 1.0 point, per dataset (2 cells).
  - (ii) Spiking estimated energy per example ÷ non-spiking estimated energy < 0.5, per dataset (2 cells). "Much lower" means at least 50% lower, fixed now. The interval is over seeds, where firing rates vary.
- **Sweep.** Spike thresholds θ ∈ {0.5, 1, 1.5, 2}, reported as an accuracy-vs-estimated-energy curve (descriptive).
- **How energy is estimated.** Operation counts × 45 nm costs (Horowitz 2014): 4.6 pJ per multiply-accumulate, 0.9 pJ per accumulate (`energy.py`). These are labelled as estimates everywhere.
- **Note written before results (arithmetic, not data).** Under the spec, only the input and recurrent projections read spikes. The 5×-wide feed-forward block reads the real-valued membrane potential, so it costs full multiplies in both modes. Spike-driven operations are therefore only 14.6% of the total (`tests/test_energy.py`), and the estimated saving can't exceed about 15% at any firing rate. Unless the architecture changes, cell (ii) is expected to be **not supported**. We won't change the energy accounting after seeing results; any architecture change would be a new, labelled exploratory variant.

### S3. Long inputs (targeted capability test)

- **Setup.**
  - Long Range Arena byte-level text classification (IMDB as bytes) at lengths {512, 1k, 2k, 4k}.
  - Tokens are bytes rather than words, a documented exception to the shared tokenizer.
  - We measure accuracy, time per example and peak GPU memory against length, and record out-of-memory points.
  - The batch protocol is fixed in Stage 5 before any S3 number. Every model uses the same micro-batch at a given length, with an effective batch of 64.
- **Prediction** (Phase 2 brief). Recurrent cost grows linearly with length, transformer cost quadratically.
- **Primary cells.**
  - Log-log slope of time and of peak memory against length, from 1k to 4k: inside [0.8, 1.2] for each recurrent model;
  - the same slopes above 1.5 for the transformer, or the transformer runs out of memory.
- **Accuracy.** Descriptive; no direction predicted.

### S4. Early decisions on partial input (targeted capability test)

- **Setup.**
  - Models trained on full inputs (IMDB, Banking77) are scored on the first {10, 25, 50, 75, 100}% of each input, with no retraining.
  - We measure accuracy against prefix length, and compute cost per decision.
- **Prediction** (Phase 2 brief). Recurrent models answer incrementally at constant cost per new token.
- **Primary cells.**
  - Recurrent cost to update a decision by one token: at 100% vs at 10% of the input, the ratio is inside [0.8, 1.25];
  - the transformer's cost per decision, at 100% vs at 10% of the input, is more than 5×. It must re-read the whole prefix.
  - Each cell is checked both by wall-clock (`bench.py` protocol) and by operation counts.
- **Accuracy vs prefix.** Descriptive; no direction predicted.

### S5. Next-word prediction on 20 Newsgroups (standard benchmark)

- **Prediction** (midterm H3). The spiking network is worse at next-word prediction than its non-spiking twin.
- **Primary cell.** Spiking minus non-spiking test perplexity, direction ">". Budget: up to 20 epochs, patience 2.
- **Reference.** Transformer.
- **Diagnostics.** Firing rate per layer, loss by position in the text, and unknown-word rate in greedy decodes.

---

## Diagnostics (shared, Stage 3)

Memory ablations at test time, on the H1 memory checkpoints:

- memory zeroed;
- memory labels shuffled;
- two intents' labels swapped in memory.

If accuracy doesn't move under these, the model is not using its memory, whatever its headline number. This is stated before results so a tie can be explained, not explained away.

## Amendments

*(none yet; append dated entries below, never edit the text above)*
