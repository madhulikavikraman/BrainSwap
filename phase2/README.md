# BrainSwap Phase 2

This is one codebase for every platform: an Apple-silicon laptop (CPU/MPS), Google Colab (GPU) and, optionally, USC CARC.

Phase 2 tests where two brain-inspired mechanisms help a transformer and where they don't:
- a **memory** (modern Hopfield retrieval);
- **spiking** units.

The comparisons are matched, and they cover two kinds of task: standard benchmarks, and capability tests designed so the mechanism should matter. Predictions and pivot rules were fixed before any result: see [`PREDICTIONS.md`](PREDICTIONS.md) and [`PIVOTS.md`](PIVOTS.md). Plain names for every variant are in [`NAMES.md`](NAMES.md), and where every file came from is in [`PROVENANCE.md`](PROVENANCE.md).

## Status

| Stage | What | Status |
| --- | --- | --- |
| 0 | Setup: code overlay, shared modules, data, tests, predictions | **done** |
| 1 | Reproduce + test-score Phase 1 (48 classification + 3×3 generation runs, seeds 30/31) | next |
| 2 | Controls (kNN / soft lookup, TF-IDF, size-matched transformer, generation 2×2) | |
| 3 | Diagnostics (retrieval analysis, memory ablations, slot usage) | |
| 4 | Spiking network + non-spiking twin (rebuilt from Roshan's spec) | |
| 5 | Task matrix H1–H5, S1–S5 | |
| 6 | Efficiency benchmark + estimated-energy table | |
| 7 | Collect: tables, figures, RESULTS_SUMMARY.md | |

## Layout

```
phase2/
├── README.md  PREDICTIONS.md  PIVOTS.md  NAMES.md  PROVENANCE.md
├── env.sh                     # CARC/shell settings; TODOs for ROOT / PY / account / partition
├── requirements.txt  pytest.ini
├── configs/paths_{local,colab,carc}.yaml   # every path comes from here (or --paths)
├── src/
│   │  Phase 1 code (byte-identical copies; see PROVENANCE.md)
│   ├── data_pipeline.py  data_pipeline_banking77.py  prep_real_data.py  lowdata_subsets.py
│   ├── model.py  hopfield_layers.py  generation_models.py
│   ├── train_lowdata.py  lowdata_test.py  lowdata_controls.py
│   ├── train_generation.py  generation_test.py  train.py
│   │  Phase 2 shared modules
│   ├── registry.py   # variant name -> constructor, flags, run-folder name, plain name (single source)
│   ├── metrics.py    # accuracy, macro-F1, paired-t / bootstrap intervals, Wilcoxon, verdict rule
│   ├── bench.py      # params, examples/s (batch 64, 1 warm-up + mean of 3), peak memory
│   ├── energy.py     # firing rates -> estimated energy (MAC 4.6 pJ / AC 0.9 pJ, Horowitz 2014)
│   ├── device.py     # cuda -> mps -> cpu, --device override, sync, peak memory
│   ├── runinfo.py    # device, GPU name, hostname, git hash -> every run_config.json / log header
│   └── paths.py      # loads configs/paths_*.yaml
├── scripts/
│   ├── prepare_data.py   # prepare + verify a dataset, write data_manifest.json
│   ├── smoke.py          # CPU smoke test per stage (< 15 min)
│   ├── make_tiny_data.py gen_names.py provenance.py
├── tests/                # pytest: 105 checks (see "Tests")
├── notebooks/colab_runner.ipynb   # thin launcher: clone, install, mount Drive, call scripts
└── provenance/           # provenance.json, reference data manifests
```

These are git-ignored: `data/`, `*.pt`, `.hf_cache/`. Results JSON files are small and get committed, as in Phase 1.

## Setup

**Local (macOS / Linux):**
```bash
cd BrainSwap
python3.12 -m venv .venv && .venv/bin/pip install -r phase2/requirements.txt
cd phase2
../.venv/bin/python scripts/prepare_data.py --dataset 20ng        # ~1 min, needs internet
../.venv/bin/python scripts/prepare_data.py --dataset banking77   # CSV source = what Phase 1 used
```

**Colab:** open `notebooks/colab_runner.ipynb` and run all cells. It does the following:
1. mounts Drive;
2. clones this branch;
3. installs the requirements;
4. prepares the data on Drive;
5. runs `pytest` and the smoke test.

**CARC (optional):** edit the four `TODO` values in `env.sh`. Then, on the login node:
```bash
source phase2/env.sh && brainswap_require_carc_config      # fails loudly if a TODO is left
$PY -m venv $BRAINSWAP_ROOT/.venv   # or point PY at an existing env with torch
$PY -m pip install -r phase2/requirements.txt
$PY phase2/scripts/prepare_data.py --dataset 20ng --paths carc
$PY phase2/scripts/prepare_data.py --dataset banking77 --paths carc
```

## Tests and smoke test

```bash
cd phase2
../.venv/bin/python -m pytest                    # 105 checks, ~15 s
../.venv/bin/python scripts/smoke.py --stage 0   # every Phase 1 script end to end on tiny data, CPU, ~4 min
```

What `pytest` checks:
- the bank-zero control (6 checks from the handoff);
- metrics against scipy and scikit-learn;
- the registry:
  - parameter counts match all 57 Phase 1 `run_config.json` files;
  - the size-matched transformer is within 0.1% of its target;
  - train → save → load → test works for every buildable variant;
- the leave-one-out fix: present, and masking equals removing the slot;
- MPS gives the same loss and gradient norm as CPU for every variant;
- energy arithmetic, and that firing rates exclude padding;
- the bench protocol;
- path profiles;
- data: split sizes, and that freshly prepared data is identical to the reference manifests;
- provenance: the read-only Phase 1 folders are unchanged;
- `NAMES.md` is in sync with the registry, and the `PIVOTS.md` YAML parses.

## Commands per stage

Only Stage 0's commands exist yet. Later stages list what will be run and how much. Each stage fills in its exact Colab / local / CARC commands here when its code is built, and must pass its smoke test before any real run.

| Stage | Runs | Estimated compute | Basis |
| --- | --- | --- | --- |
| 0 | none | ~4 min CPU (smoke) | measured |
| 1 | 48 classification (12 seed×size×dataset × 4 variants) + 16 extra-seed runs (seeds 30/31 × baseline/hmem × 2 sizes × 2 datasets) + 9 generation (attn, bank0+beta, bank64 × 3 seeds); test scoring of all | classification ≈ 21 h CPU or ≈ 10 h MPS on the M4 (≈ 20 / 9 min per run); generation ≈ 0.6 GPU-h (P100) | M4 timing: 0.9 s (CPU) / 0.4 s (MPS) per full-size step at batch 64, ~1,150 steps per run; Phase 1 logs: 15.8 s per epoch on P100, 10–14 epochs |
| 2 | 12 lookup controls, 12 TF-IDF fits, 12 size-matched transformer runs, 9 generation runs (bank0, bank64+beta, bank0+mhainit × 3) | ≈ 4 h CPU (≈ 2 h MPS) + ≈ 0.6 GPU-h | as above |
| 3 | inference-only diagnostics | < 1 h CPU | |
| 4 | unit tests, 128-example overfit, AG News seed-27 sanity (both modes, 5 epochs) | ≈ 3 GPU-h (V100-class), maybe 4–6 h on a T4 | Roshan's log: 1.4–1.6 h per mode per seed on V100 |
| 5 | H1 CLINC150 (15), H2 (≈ 9 + controls), H3 (inference), H4 (36), H5 ablations (9), S1 (24), S2 (12 + 8-run threshold sweep), S3 (8+), S4 (inference), S5 (6) | rough: ≈ 10 h CPU + ≈ 40–60 GPU-h, with S3 the largest (sequential 4k-step recurrence) | rough; refined per task before it runs |
| 6 | benchmark every registry entry on one GPU type | ≈ 0.5 GPU-h | |

Run order if compute runs short (rule P5 in `PIVOTS.md`): H1, H2, H5, S1, S2 and S5 are required; then H3, H4, S3, S4, in that order.

## Conventions (unchanged from Phase 1)

- **Variants.** Names come only from `src/registry.py`. Run folders are `lowdata-{variant}-n{per_class}-seed{seed}-{job}` and `gen-{variant}-seed{seed}-{job}`, where job is `$SLURM_JOB_ID` or `local`. Never rename them: the test scripts find runs by name.
- **Seeds.** 27–29 for every configuration; 27–31 for the baseline vs hmem headline. Subsets come from `make_nested_subsets`, so 10 ⊂ 25 within a seed.
- **Budgets.**
  - Classification: AdamW 3e-4, ≤ 1,500 steps, evaluate every 50, patience 10, hmem memory refreshed every 200 steps, leave-one-out mask.
  - Generation: ≤ 20 epochs, patience 2.
- **Hardware.** Never mix hardware inside a paired comparison. Every run records its device, GPU name, hostname and git hash. Benchmarks use one GPU type for every model.
- **Test set.** Scored once per frozen configuration, and never used for choices. Headline tables show test numbers only. Never cite the old local "27% better" generation result.
- **Checkpoints.** They are pickles: load only our own. Verify SHA-256 against `summary.json` before scoring a recovered original.

## Open questions (need a decision from the team)

- Original Phase 1 `best.pt` files: are they still on CARC (`athota/brainswap-p2/results/`)? If so, Stage 1 also scores them after checking their hashes.
- Roshan's spiking code: if it can be recovered, Stage 4 uses it instead of the rebuild and records the substitution.
- Hardware for the Stage 1 classification reruns: one device type for all 64 runs. MPS is about 2× faster than CPU here and matches CPU in the parity test, but its results won't be bit-identical to CPU. Phase 1 used CARC CPUs.
- Defaults in `PREDICTIONS.md` that the brief left open:
  - H2: the seen classes train at 25 per class, and the details of the fine-tuned control;
  - S2: the "much lower" threshold (≥ 50%) and the tie margins (2.0 / 1.0 points).
