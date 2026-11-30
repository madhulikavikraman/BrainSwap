# Prompt: reproduce Phase 1 on CARC

Paste everything in the block below into a new Claude Code session opened at `~/Desktop/CS544-NLP/BrainSwap`. Suggested: Opus, high effort, plan mode first.

```
ROLE
You are the sole engineer reproducing the Phase 1 results of BrainSwap (CSCI-544, Group 27) on USC CARC, before Phase 2 begins. Correctness and traceability matter more than speed. Never invent numbers.

READ FIRST (all read-only; never edit these folders)
1. final_implementation/CODE_MAP.md: which code produced which result. Read this before anything else.
2. "CSCI-544 Project-27/BrainSwap_ Midterm Report (1).pdf": the numbers to reproduce.
3. "CSCI-544 Project-27/Roshan_handoff/BrainSwap CARC Work Log and Results.pdf": the AG News pilot (Hopfield temperature + all spiking experiments). Exact protocols, job log, per-seed test numbers, CARC paths, known bugs.
4. brainswap_phase2_handoff/PHASE2_HANDOFF.md: method fact sheet (§3), validation tables, rules (§4).
5. "CSCI-544 Project-27/brainswap-phase2-code/": the code exactly as run for expanded Phase 1 (src/, env.sh, setup_phase2.sh, lowdata.sbatch, gen.sbatch, summarize.py, patch_loo.py, prep_*.py), plus results/*/run_config.json and summary.json (the original settings and best-val scores of every run) and logs/.
Do NOT use "CSCI-544 Project-27/src/" (older copy) or the .py files in Roshan_handoff/ (duplicates of the handoff).

GOAL
Retrain every Phase 1 configuration from scratch on CARC, using the original settings, and check that each one lands within the original mean ± 1 SD (or within 1 pp / 2% PPL, whichever is looser). The original checkpoints are not in this repo. If they can be recovered from CARC (athota/brainswap-p2/results, rshashid/group27-brainswap/results), add a script that scores them too, as a cross-check.

BUILD
Create BrainSwap/reproduce_phase1/ containing:
- src/: copy of brainswap-phase2-code/src with the 4 brainswap_phase2_handoff/src files overlaid (their defaults reproduce the old behaviour), plus tests/test_bank_zero.py. Confirm patch_loo.py's leave-one-out fix is present in train_lowdata.py. If not, apply it and say so.
- env.sh: parameterised ROOT/PY/account/partition with clear TODOs (current values point at teammates' folders: athota/brainswap-p2 and rshashid/group27-brainswap env). Never hard-code personal paths of mine.
- setup.sh (login node): env check, install missing packages to a local pylib, prepare data/20ng, data/banking77, data/agnews. Verify split sizes against the fact sheet (20NG 10,191/1,123/7,532; Banking77 9,038/965/3,080; AG News 108,000/12,000/7,600 with split seed 544) and log dataset hashes.
- Part A: expanded Phase 1 (Siddarth's code)
  * A1 classification: baseline, hpool, hmem, hpool+hmem × {20ng, banking77} × n ∈ {10, 25} × seeds {27, 28, 29}. One sbatch array of 12 tasks, each training all 4 variants (as in lowdata.sbatch). CPU partition. Budget: ≤1,500 steps, eval every 50, patience 10, hmem refresh every 200, LOO mask.
  * A2 generation (20ng): attn, bank0+beta, bank64 × seeds 27–29. GPU partition, ≤20 epochs, patience 2.
- Part B: AG News pilot (Roshan's experiments)
  * First, check on CARC whether rshashid/group27-brainswap/src/ exists. If it does, copy it in under src_agnews/ and use it unchanged.
  * Otherwise rebuild from the work-log spec, in src_agnews/:
    - Data: AG News, stratified 108k/12k split of the 120k train (seed 544), official 7.6k test, lowercase word/punct regex, 20k vocab from train only, pad 0 / unk 1, length 128, SHA-256 of the source CSVs.
    - B1 transformer classifier (4 pre-norm layers, width 256, 4×64 heads, GELU FFN 1024, learned positions, dropout 0.1, masked mean pooling; 8,313,348 params). AdamW 3e-4, wd 0.01, batch 64, clip 1.0, FP32, 5 epochs, best by val acc.
    - B2 Hopfield equivalence check: explicit softmax(m·QKᵀ/√d)·V that loads the B1 checkpoint. At m = 1, 100% prediction agreement on 12,000 val; max logit diff in default FP32, math backend and float64.
    - B3 temperature training: m ∈ {0.5, 1.0, 2.0} × seeds 27–29, same init and batch order per seed. Select m on val, test m = 0.5 vs m = 1.0.
    - B4 recurrent analog vs spiking (custom, NOT textbook LIF): 4 layers, one token per step; potential = 0.9·prev + input proj + recurrent proj; normalise, add a 5×-wide GELU FFN → drive. Spike = 1[drive ≥ 1] with surrogate grad d/dx sigmoid(5(drive−1)); analog outputs sigmoid(5(drive−1)). Output subtracted from potential (reset); padding keeps state and is excluded from pooling; no dropout; same shapes/init/data order for both modes; 8,309,252 params. TRUNCATED BPTT EVERY 8 TOKENS (forward state carried); without it, gradients explode to ~1e13 and training collapses to the majority class. 5 epochs, seeds 27–29.
    - B5 generation: transformer decoder (m = 1), Hopfield decoder (m = 0.5), analog, spiking. Causal, untied 20k head, 13,452,320 params for the decoders. Inputs tokens 1–127, targets shifted by one, pad ignored, unk kept. 5 epochs, best by val loss, seeds 27–29, shared seeded loader.
    - B6 test scoring (7,600 articles; 347,244 test tokens of which 2.23% unk) and the inference benchmark (batch 64 × 128, 5 warm-ups, 3 rounds of 20 timed passes, median, peak memory, one GPU type).
- sbatch/: one script per part, with hostname + nvidia-smi + git commit hash printed at the top of every job. Pin the GPU type (P100, as in the original runs) via --constraint if CARC supports it. Log the GPU type otherwise.
- compare.py: reads the new results and the originals (Part A: brainswap-phase2-code/results/*/summary.json; Part B: per-seed numbers from the work log, typed into targets_agnews.json with their source cited). Outputs REPRO_REPORT.md: per config, original vs reproduced mean ± SD, difference, PASS/FAIL against the tolerance, and a note for every FAIL (hardware, nondeterminism, code drift).

TARGETS
Part A (validation, mean ± SD over 3 seeds):
  20NG 10: baseline 19.7±1.5, hpool 17.4±1.4, hmem 19.5±1.6, hpool+hmem 19.4±2.3
  20NG 25: 31.0±1.0, 27.0±1.4, 31.0±1.3, 29.4±0.6
  B77 10:  67.9±0.6, 63.0±2.3, 67.4±1.0, 66.1±0.5
  B77 25:  79.7±0.8, 74.0±0.4, 79.6±1.8, 77.9±0.6
  Generation val PPL: attn 125.05±1.44, bank0+beta 132.85±0.44, bank64 144.89±2.12
Part B (test): accuracy transformer 90.57±0.43, Hopfield m=0.5 90.55±0.06, analog 88.99±0.16, spiking 89.05±0.48. PPL 54.10±0.11, 54.10±0.08, 152.36±3.76, 167.96±2.45.

VERIFY BEFORE ANY CARC SUBMISSION
- Run tests/test_bank_zero.py (6 checks).
- CPU smoke test (make_smoke_data.py or tiny real subsets, 2 seeds, a few steps) that runs every training, test and compare script end to end in under 10 minutes. Fix all failures.
- Spiking unit tests: binary spikes, non-zero surrogate gradient, identical parameter counts across modes, padding excluded from pooling, truncation every 8 tokens.
- Overfit check: both recurrent modes reach 100% on 128 fixed examples by about step 60.

RULES
Same seeds, splits, subsets (make_nested_subsets), budgets and run-folder names as the originals (summarize.py and the test scripts find runs by name). Never cite the old "27% better" local generation result. Checkpoints are pickles: only load our own. Bitwise CUDA reproducibility isn't expected; the tolerance above is the criterion.

DELIVERABLES
reproduce_phase1/README.md with the exact ordered CARC commands, job counts and estimated wall-time, plus the smoke-test output. Finish by telling me: what passed locally, the exact sbatch commands to run now, and which parts depend on recovering Roshan's src/ from CARC.
```
