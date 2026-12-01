# Provenance: where Phase 2's code and data come from

Machine-checked record: `checksums/provenance.json` (run `python src/provenance.py check`, also part of `pytest`).

## Code

`src/` was built in Stage 0 from two sources:

1. `phase1/code/`. This is the code exactly as run on CARC for expanded Phase 1.
2. The 4 updated generation files from `phase1/code_update/` were copied over it: `generation_models.py`, `train_generation.py`, `generation_test.py`, `hopfield_layers.py`. Their defaults reproduce the old behaviour.

Also copied: `tests/test_bank_zero.py` from the handoff, which passes 6 of 6 checks on torch 2.15 CPU.

At Stage 0, all 14 copied files were byte-identical to their origins. Phase 2 never used `train.py`, so its copy was removed after the results were final. The original is still in `phase1/code/`. Two files were not copied:
- `make_smoke_data.py`: it hard-codes `data/`. It is replaced by `src/make_tiny_data.py`.
- `train_lowdata.py.orig`: the backup from before the leave-one-out patch. It is untracked in git.

Everything in `phase1/` is read-only. Its git-tracked files are hash-snapshotted, so `pytest` fails if one changes.

Copied files that Phase 2 changed on purpose are marked in `checksums/provenance.json`. On CPU, `tests/test_resume.py` checks that the changed training scripts still give the same scores and weights as the Phase 1 code.

Every other file in `src/` is new in Phase 2.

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
| 20 Newsgroups | scikit-learn `fetch_20newsgroups`, bydate, headers/footers/quotes removed (`prep_real_data.py`) | Phase 1's main source. The mirror fallback downloads the same archive (checksum-verified) | 10,191 / 1,123 / 7,532 ✓ | 20,000 ✓ |
| Banking77 | PolyAI GitHub CSVs, label ids = sorted category names | **This is what Phase 1 used.** See the evidence below | 9,038 / 965 / 3,080 ✓ | 2,260 ✓ |
| AG News | `mhjabreel/CharCnn_Keras` CSVs on GitHub | Matches all three token counts in the work log (below) | 108,000 / 12,000 / 7,600 ✓ | 20,000 ✓ |
| CLINC150 | `clinc/oos-eval` `data_full.json` | Official splits without the out-of-scope examples | 15,000 / 3,000 / 4,500 | 4,865 |
| SST-2 | GLUE download | Official test labels are hidden, so the official validation set is our test set | 60,615 / 6,734 / 872 | 13,636 |
| IMDB | Stanford `aclImdb_v1` | Official test set; unlabeled reviews ignored | 22,500 / 2,500 / 25,000 | 20,000 |
| IMDB as bytes (S3) | The IMDB data above | Long Range Arena's text task (Tay et al., 2021) is byte-level IMDB. This uses our IMDB validation split, so scores aren't comparable with published ones | 22,500 / 2,500 / 25,000 | 258 |
| Banking77, seen intents (H2) | The Banking77 data above | The 50 seen intents, relabeled 0–49 | 6,025 / 646 / 2,000 | 2,260 |

`prepare_data.py` checks the SHA-256 hash of every raw download for the new datasets.

**AG News: evidence.** The work log doesn't give the exact preparation steps, but the steps below match all three of its counts:

| Count | Work log | This preparation |
| --- | --- | --- |
| Test target tokens | 347,244 | 347,244 |
| Training target tokens | 4,978,657 | 4,978,657 |
| Unknown-word test targets | 7,734 | 7,734 |

- **Text:** title, a space, then description, in lowercase.
- **Tokens:** `\w+|[^\w\s]`, which keeps digits.
- **Split:** the same seed-544 stratified rule as the other datasets.
- **Vocabulary:** the 19,998 most common training words, with ties broken alphabetically, plus padding and unknown.

**Banking77 source: evidence.** Phase 1's Banking77 classifier has 3,790,669 parameters. With the fixed architecture, that implies a vocabulary of exactly 2,260 words. The two sources give different results:
- The CSV route gives 2,260.
- The Hugging Face Hub route (`PolyAI/banking77`) gives 2,254. Its label order is not sorted: `Refund_not_showing_up` is id 51 there but id 0 when sorted. A different label order changes the stratified validation split and the per-seed subsets.

The legacy `load_dataset("banking77")` id that `data_pipeline_banking77.py` calls no longer resolves with `datasets` 5.x. That is consistent with the CSV fallback having been needed on CARC. So `src/prepare_data.py` defaults to the CSV source. The Hub manifest is kept, marked as rejected, in `checksums/banking77-hf_manifest_REJECTED.json`.

Reference manifests (split sizes, content hashes, vocabulary hash) are in `checksums/data_manifests/`. `tests/test_splits.py` fails if a fresh preparation on another machine produces different data. For 20 Newsgroups this catches scikit-learn cleaning drift across versions; the reference was made with scikit-learn 1.9.1.

## Spiking model

The original spiking code is not available, so `src/recurrent_models.py` rebuilds it from `docs/spiking-work-log.pdf`. The logged classification parameter count, 8,309,252 (AG News: 4 classes, 20k vocabulary), breaks down **exactly** as follows:

| Part | Parameters |
| --- | --- |
| Word table (20,000 × 256) | 5,120,000 |
| Learned positions (128 × 256) | 32,768 |
| 4 layers × [input projection 256×256 + bias, recurrent projection 256×256 without bias, LayerNorm, 5× GELU feed-forward 256→1280→256] | 4 × 788,736 = 3,154,944 |
| Final LayerNorm | 512 |
| Output layer (256 × 4 + 4) | 1,028 |
| **Total** | **8,309,252** |

This is a consistent reading of the spec, not proof of it. `tests/test_recurrent.py` checks that both modes have exactly this many parameters.

**Details the work log leaves open, and what the code does**

| Detail | Choice |
| --- | --- |
| What gets normalised | A normalised copy of the potential. The potential carried to the next token isn't normalised |
| Drive | Normalised potential + feed-forward output |
| Recurrent input | The layer's own output from the previous token |
| Input to each layer | The output of the layer below; there are no skip connections between layers |
| Padding | Both the potential and the last output stay the same |
| Final step | Normalise the top layer's outputs, average the real tokens, then apply the output layer |
| Starting weights | Word and position tables and output weights: normal, standard deviation 0.02. Output bias: 0. Everything else: PyTorch defaults |
| Gradient cuts | Before tokens 8, 16, 24 and so on, counting from 0, in every layer |

**How this compares with the log on CPU.** Neither check uses validation or test scores.
- **Without gradient cuts:** we tried nine versions on 128 AG News training examples. They combined three kinds of starting weights with three ways of using the normalised potential. In the version used here, the non-spiking twin's first gradient norm was about 3.7e13, close to the logged maximum of 1.1e13. The other eight stayed below 1e9. The spiking network reached 57 in two steps. The logged maximum is 4.4e7, so this short test doesn't confirm the match for the spiking network.
- **With gradient cuts:** `check_recurrent.py` **passed on CPU**. It uses 128 examples (32 per class). The non-spiking twin reached 100% after 142 steps and the spiking network after 158. Their largest gradient norms were 20.3 and 5.0. In the log, both reached 100% by step 60, with gradient norms of about 10–400. The log doesn't give this check's learning rate, batch or starting weights. Both models can learn, but **more slowly than the log reports, so the rebuilt model doesn't fully match**. The AG News test is the main check of whether it matches the original results.

## Original checkpoints

The Phase 1 `best.pt` files are not available, so Phase 2 retrains those models. Each original `summary.json` keeps its checkpoint's SHA-256 hash.
