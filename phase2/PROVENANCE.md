# Provenance: where Phase 2's code and data come from

Machine-checked record: `provenance/provenance.json` (run `python scripts/provenance.py check`, also part of `pytest`).

## Code

`phase2/src/` was built in Stage 0 from two sources:

1. `CSCI-544 Project-27/brainswap-phase2-code/src/`. This is the code exactly as run on CARC for expanded Phase 1.
2. The 4 updated generation files from `brainswap_phase2_handoff/src/` were copied over it: `generation_models.py`, `train_generation.py`, `generation_test.py`, `hopfield_layers.py`. Their defaults reproduce the old behaviour, and `bank_zero.patch` shows the real changes.

Also copied: `tests/test_bank_zero.py` from the handoff, which passes 6 of 6 checks on torch 2.15 CPU.

At Stage 0, all 14 copied files are byte-identical to their origins. Two files were not copied:
- `make_smoke_data.py`: it hard-codes `data/`. It is replaced by `scripts/make_tiny_data.py`.
- `train_lowdata.py.orig`: the backup from before the leave-one-out patch. It is untracked in git.

Not used, per `final_implementation/CODE_MAP.md`:
- `CSCI-544 Project-27/src/`, an older copy that may lack the leave-one-out fix;
- `Roshan_handoff/*.py`, which duplicate the handoff files.

The two Phase 1 folders are read-only. Their git-tracked files are hash-snapshotted, so `pytest` fails if one changes.

New Phase 2 modules (no Phase 1 origin): `device.py`, `runinfo.py`, `paths.py`, `metrics.py`, `registry.py`, `bench.py`, `energy.py`.

## Leave-one-out fix: confirmed present

`patch_loo.py`'s four edits are all in `src/train_lowdata.py`:
- the `IndexedDataset` class;
- the indexed train loader;
- the 4-tuple batch;
- `query_positions=batch_idx`.

Running `patch_loo.py` on a copy prints "already patched". `tests/test_loo.py` also checks that the fix works:
- masking a query's own memory slot gives the same output as removing that slot;
- the batch positions line up with the memory slots under a shuffled loader.

## Data

| Dataset | Source used | Why | Train / val / test | Vocab |
| --- | --- | --- | --- | --- |
| 20 Newsgroups | scikit-learn `fetch_20newsgroups`, bydate, headers/footers/quotes removed (`prep_real_data.py`) | What `setup_phase2.sh` runs. The mirror fallback downloads the same archive (checksum-verified) | 10,191 / 1,123 / 7,532 ✓ | 20,000 ✓ |
| Banking77 | PolyAI GitHub CSVs, label ids = sorted category names (`prep_banking77_csv.py`) | **This is what Phase 1 used.** See the evidence below | 9,038 / 965 / 3,080 ✓ | 2,260 ✓ |

**Banking77 source: evidence.** Phase 1's Banking77 classifier has 3,790,669 parameters. With the fixed architecture, that implies a vocabulary of exactly 2,260 words. The two sources give different results:
- The CSV route gives 2,260.
- The Hugging Face Hub route (`PolyAI/banking77`) gives 2,254. Its label order is not sorted: `Refund_not_showing_up` is id 51 there but id 0 when sorted. A different label order changes the stratified validation split and the per-seed subsets.

The legacy `load_dataset("banking77")` id that `data_pipeline_banking77.py` calls no longer resolves with `datasets` 5.x. That is consistent with the CSV fallback having been needed on CARC. So `scripts/prepare_data.py` defaults to the CSV source. The Hub manifest is kept, marked as rejected, in `provenance/banking77-hf_manifest_REJECTED.json`.

Reference manifests (split sizes, content hashes, vocabulary hash) are in `provenance/data_manifests/`. `tests/test_splits.py` fails if a fresh preparation on Colab or CARC produces different data. For 20 Newsgroups this catches scikit-learn cleaning drift across versions; the reference was made with scikit-learn 1.9.1.

## Spiking model (for Stage 4)

Roshan's code is not in the repo, so Stage 4 rebuilds it from his work log. His logged classification parameter count, 8,309,252 (AG News: 4 classes, 20k vocabulary), breaks down **exactly** as follows:

| Part | Parameters |
| --- | --- |
| Word table (20,000 × 256) | 5,120,000 |
| Learned positions (128 × 256) | 32,768 |
| 4 layers × [input projection 256×256 + bias, recurrent projection 256×256 without bias, LayerNorm, 5× GELU feed-forward 256→1280→256] | 4 × 788,736 = 3,154,944 |
| Final LayerNorm | 512 |
| Output layer (256 × 4 + 4) | 1,028 |
| **Total** | **8,309,252** |

This is a consistent reading of the spec, not proof of it. Stage 4 uses it as the parameter-count target and records any other reading that also fits.

## Original checkpoints

The Phase 1 `best.pt` files are on CARC only, under `athota/brainswap-p2/results/` and `rshashid/group27-brainswap/results/`. Their SHA-256 hashes are in each `summary.json`. If they are recovered, Stage 1 verifies those hashes before loading anything. Checkpoints are pickles, so we only load our own.
