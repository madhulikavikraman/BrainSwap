# Prompt: full Phase 2 implementation

Run this **after** `PROMPT_PHASE1_REPRODUCE.md` (Phase 2 builds on the `reproduce_phase1/` folder and its checkpoints). Paste the block into a new Claude Code session opened at `~/Desktop/CS544-NLP/BrainSwap`. Suggested: Opus, high effort, plan mode, **one stage per session**.

```
ROLE
You are the sole engineer for Phase 2 of BrainSwap (CSCI-544, Group 27). Teammates handle the literature review (branch research/brain-inspired-llm-review) and the report. Your job is results: correct code, CARC jobs, numbers, tables, figures, and the diagnostics that explain them. Never invent numbers.

READ FIRST
final_implementation/CODE_MAP.md, reproduce_phase1/ (code + REPRO_REPORT.md), the midterm report PDF, Roshan's work-log PDF (CSCI-544 Project-27/Roshan_handoff/), brainswap_phase2_handoff/PHASE2_HANDOFF.md (fact sheet §3, rules §4). If reproduce_phase1/ doesn't exist yet, stop and tell me.

RESEARCH FRAMING (drives every design choice)
Two mechanisms, each tested against a matched transformer under the same data, seeds and budget:
- Hopfield experiments (Track A). One-step Hopfield retrieval over the current input IS attention (Ramsauer et al. 2021; confirmed 12,000/12,000 in Phase 1). Any advantage must come from persistent memory: labeled-example memory (hmem), learned pattern banks (bankN), iterated retrieval. Q: when, if ever, does memory help?
- Spiking experiments (Track B). Spiking vs a parameter-matched analog twin. Q: how much computation does brain-like sparse firing save, and at what accuracy cost? Main deliverable: accuracy-vs-estimated-energy curves.
Hypotheses H1 (memory helps low-data / hard classes), H2 (memory bank lowers PPL), H3 (spiking ≈ analog on classification, worse on generation). Each gets a verdict backed by test numbers, controls and a mechanistic diagnostic.

SETUP
BrainSwap/phase2/ = copy of reproduce_phase1/src (never edit reproduce_phase1). Layout: src/, tests/, sbatch/, configs/, scripts/, results/, final-results/{tables,figures}/, README.md, PIVOTS.md.
Shared modules:
- metrics.py: accuracy, macro-F1, paired per-seed differences with 95% paired-t interval AND bootstrap CI over test examples, Wilcoxon p.
- bench.py: params, examples/s (batch 64; 1 warm-up + mean of 3 timed passes; cuda synchronize), peak GPU memory, one pinned GPU type.
- energy.py: per-layer firing rates measured over the whole test set → estimated energy (MAC 4.6 pJ, AC 0.9 pJ, 45 nm, Horowitz 2014), labelled as estimates.
- registry.py: one place listing every variant name → constructor + flags, so test/bench/collect scripts never drift from the training scripts.
Write PIVOTS.md (thresholds, written down before results) first.
Seeds 27–31 for headline comparisons (27–29 everywhere else). Same nested subsets, budgets and run-folder names as Phase 1.

STAGES, in priority order. Each stage ends with: smoke test passes → sbatch files → a table + figure in final-results/. Stop after each stage and report.

Stage 1: Phase 1 on the TEST set (closes the midterm gap)
- lowdata_test.py: macro-F1, 95% intervals, --per_class_sizes 10 25, a separate --output per dataset. Score all A1 runs on test, seeds 27–31 (add the 30/31 sbatch array for baseline + hmem).
- generation_test.py on all A2 runs: test PPL, PPL without unk targets, greedy unk rate.
- Main table: classification (acc, F1, Δ vs baseline with CI) and generation.

Stage 2: Controls that make the result trustworthy
- Frozen-encoder kNN and Hopfield readout (k/β chosen on val; score on test): 12 calls.
- TF-IDF + LogisticRegression on the same subsets/seeds.
- baseline_wide: --ffn_dim so params match hpool+hmem (1252 for 20NG; recompute for Banking77 via count_params; assert within 0.1%).
- Generation 2x2 from the handoff: bank0, bank0+beta, bank64, bank64+beta, bank0+mhainit (gen_controls.sbatch tasks 0–8). Effect decomposition: bank effect, β effect, module/init effect (bank0 − attn).

Stage 3: Mechanism diagnostics (explains WHY)
- Retrieval analysis for hmem on Banking77 (+20NG): recompute attention from q_proj/k_proj/log_beta averaged over heads; top-1 retrieved label = true label rate, = prediction rate; retrieval entropy; 3 worked examples.
- Memory ablations at test time: zero memory; shuffle memory labels; swap two intents' labels. Do predictions follow the memory? This tells us whether hmem actually uses its memory.
- Generation bank ablations: bank16, bank256, bank64+steps2 (add to VARIANT_PREFIXES); bank-slot usage histogram.
- Hopfield temperature sweep (Roshan's m ∈ {0.5, 1, 2}) on 20NG/Banking77 for continuity.

Stage 4: Spiking experiments on the real datasets
- Port the AG News recurrent analog/spiking model from reproduce_phase1 (same spec; truncated BPTT 8).
- Classification: {20ng, banking77} × n {10, 25} × seeds 27–29, Track A budget. Test acc, macro-F1, paired spiking − analog CI. Also full-data AG News for continuity.
- Generation on 20NG: ≤20 epochs, patience 2 (Roshan's runs stopped at 5 epochs while still improving).
- Firing-rate diagnostics over the full test set; accuracy-vs-energy points.
- Sparsity sweep: spike threshold ∈ {0.5, 1, 1.5, 2} → accuracy vs firing rate vs energy (the "how much activity can we cut" curve).
- Three-way comparison: spiking vs analog vs transformer at matched params.

Stage 5: Tasks where each mechanism SHOULD shine (capability tests; label them as such)
Hopfield:
- H-T1 new intents at test time: Banking77 50 seen / 27 unseen intents (fixed split, seed 544), plus CLINC150 (in-scope; 100 seen / 50 unseen). Unseen classes are injected only via k ∈ {1, 5, 10} memory examples, with no gradient updates. Baselines: transformer (0% on unseen by construction), frozen-encoder kNN, prototype (nearest class mean), and the transformer fine-tuned on the k examples (the fair competitor). Report seen/unseen/harmonic-mean accuracy.
- H-T2 associative recall: MQAR-style synthetic key→value recall (generate locally, Zoology-style). Vary number of pairs {4, 16, 64, 256} and sequence length. Compare attention-only vs bankN vs multi-step retrieval at matched params.
- H-T3 noisy cues: Banking77/20NG test with word dropout, typos (char swaps) and truncation at {0, 10, 30, 60}% noise. Plot accuracy vs noise per variant.
- Extreme few-shot: 1, 3, 5 per class on Banking77, CLINC150, HWU64 (HF datasets; same tokenizer rules; per-dataset vocab from train).
Spiking:
- S-T1 sentiment accuracy vs energy: SST-2 and IMDB (comparable to Lv et al. 2023 / SpikeBERT).
- S-T2 long sequences: LRA Text (byte-level IMDB, length 1k–4k) and ListOps. Measure time and memory vs length for transformer vs analog vs spiking; record OOM points.
- S-T3 streaming / early decision: accuracy after reading {10, 25, 50, 75, 100}% of each input (IMDB, Banking77), with per-prefix cost for each model (the transformer reruns the prefix; recurrent models carry state).

Stage 6: Exploratory extensions (only if Stages 1–5 are done)
- k-winners-take-all activation sparsity in the transformer FFN (k ∈ {5, 10, 25, 50}%): accuracy vs active-neuron fraction vs estimated MACs.
- Hybrid: sparse/spiking encoder + hmem on Banking77 n = 10, as a 2x2 (dense/sparse × no-mem/mem), 3 seeds. Labelled exploratory.
No other new mechanisms (no LNNs, STDP or dendritic models).

Stage 7: Efficiency benchmark
bench.py over every model in the registry: params, throughput, peak memory, on one pinned GPU type (P100), and the CPU-on-Mac numbers separately if run there. Add KV-cache / recurrent-state-reuse decoding throughput if time allows (Roshan's timings were uncached).

Stage 8: Collect
scripts/collect.py → final-results/: master CSV + Markdown tables per stage; figures with error bars (paired-diff forest plot, generation 2x2, bank ablation, retrieval diagnostics, unseen-intent accuracy vs k, MQAR recall vs #pairs, accuracy vs noise, accuracy vs energy / firing rate, cost vs sequence length, accuracy vs prefix). RESULTS_SUMMARY.md: one paragraph per hypothesis and capability test, each giving the number, the CI, the diagnostic and the plain-language explanation. Each claim cites its table and file.

CONTINGENCY (decide_pivot.py applies the PIVOTS.md thresholds)
- hpool unstable (final > 5 pp below best ckpt) → report best-ckpt test numbers + an instability note; don't retune after the freeze.
- Spiking at chance / diverging on a new dataset → val-only grid over surrogate slope, threshold and truncation length on seed 27, freeze, rerun all seeds, report the tuning.
- A run hits its step/epoch cap → rerun with the cap raised (generation 30 epochs) and report it.
- hmem fails H-T1 (unseen accuracy ≈ frozen-kNN or worse) → report it; run the memory ablations to show whether the memory is used.
- CARC GPU hours short → priority: Stage 1 > Stage 2 generation 2x2 > Stage 4 > Stage 5 (H-T1, S-T1 first) > the rest. Log anything dropped in PLANNED_VS_COMPLETED.md.
- Everything negative → that's a valid outcome: a well-diagnosed negative result with controls and diagnostics as evidence.

COMPUTE
Classification on the CARC CPU partition or locally (Apple M4, MPS/CPU). Generation, long sequences and benchmarks on CARC GPU. Never mix hardware inside one paired comparison; record the device in every run_config.json. Each sbatch prints hostname, nvidia-smi and the git commit hash.

RULES
Test numbers only in headline tables. Never cite the old "27% better" result. Keep run-folder naming consistent; the registry is the single source of variant names. Every result JSON records seed, git hash, device, params and dataset hash. Results freeze before any write-up.

VERIFY
pytest suite: bank-zero (6 checks), spiking unit tests, metrics (CI against scipy), registry round-trip (train→save→load→test for every variant), data-split sizes. A CPU smoke test runs every stage's scripts on tiny data in under 15 minutes; run it and fix all failures before writing any sbatch. Then run /code-review high on phase2/.

DELIVERABLES
phase2/README.md (layout, local smoke run, ordered CARC commands with job counts and estimated GPU/CPU hours per stage), final-results/, RESULTS_SUMMARY.md, PLANNED_VS_COMPLETED.md. At the end of each stage tell me: what passed locally, the exact sbatch commands, and what's still pending.
```
