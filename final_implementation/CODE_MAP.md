# Which code produced which result

Phase 1 had **two separate code lines**. Neither one is "better": they ran different experiments, and the midterm report uses results from both.

| | Roshan's code | Siddarth's code |
|---|---|---|
| Phase 1 part | **Initial pilot** (23 CARC jobs, Oct 9–12) | **Expanded Phase 1** (48 classification + generation runs) |
| Dataset | AG News (full data, 108k train) | 20 Newsgroups + Banking77 (10 / 25 per class) |
| Hopfield experiments | Temperature only: `hopfield_control.py`, m ∈ {0.5, 1, 2}; proved Hopfield = attention (12,000/12,000 identical predictions) | `hpool`, `hmem`, `hpool+hmem` classifiers; `bank0+beta`, `bank64` decoders |
| Spiking experiments | **All of them.** Analog vs spiking recurrent model, classification + generation | None |
| Midterm numbers | 90.57 / 90.55 / 88.99 / 89.05 acc; PPL 54.10 / 54.10 / 152.36 / 167.96 (**test**) | Classification table and PPL 125.05 / 132.85 / 144.89 (**validation**) |
| Code location | CARC only: `/project2/xiangren_1987/rshashid/group27-brainswap/src/`. **Not in this repo.** The backup's `src/` came back empty. | This repo: `CSCI-544 Project-27/brainswap-phase2-code/src/` (as run on CARC) |
| Checkpoints | CARC: `rshashid/group27-brainswap/results/...` | CARC: `athota/brainswap-p2/results/...` |
| Write-up | `Roshan_handoff/BrainSwap CARC Work Log and Results.pdf` | `brainswap_phase2_handoff/PHASE2_HANDOFF.md` |

**Note:** the 4 `.py` files in `Roshan_handoff/` are byte-for-byte identical to Siddarth's `brainswap_phase2_handoff/src/`. They are **not** Roshan's own code. Only the PDF there is his.

## Decision

- **Base Phase 2 on Siddarth's code.** It's complete, in the repo, has unit tests, covers the datasets the report centres on, and already includes the bank-zero control.
- **Get the spiking model from Roshan's CARC folder** (`rshashid/group27-brainswap/src/`; look for the recurrent/spiking model and its train script). If it's gone, rebuild it from the exact spec in his work log (copied into `PROMPT_PHASE1_REPRODUCE.md`).
- Roshan's AG News pilot is a reproduction target, not the base for Phase 2.

## Copies of the code in this repo

| Folder | Status |
|---|---|
| `CSCI-544 Project-27/src/` | Older local copy. **Don't use** (may lack the leave-one-out fix). |
| `CSCI-544 Project-27/brainswap-phase2-code/src/` | Exactly what ran on CARC for expanded Phase 1. **Use this.** |
| `brainswap_phase2_handoff/src/` | 4 generation files updated for Phase 2. Copy over the above. |
| `CSCI-544 Project-27/Roshan_handoff/*.py` | Duplicate of the handoff. Ignore. |
