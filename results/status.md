# Results status

## Plan 1: local Dev capability pilot (smoke, 2026-11-26)

These are local CPU smoke runs on Dev with uncommitted sources. They select the configuration for the first CARC batch and are not results of record; `batch_p1_1` regenerates them on CARC.

| Backbone / prompt | Oracle canonical | Oracle paraphrase | Full context, short uncorrected | No-memory balanced | FIFO canonical, short |
|---|---|---|---|---|---|
| 160m / canonical | 79–84% | 98% | 53% | 4–9% | 12% |
| 160m / context demos + framed | 100% | 100% | 74% | 10–13% | 62% |
| 410m / context demos + framed | 100% | 94–100% | 91% | 12–16% | 85–91% |

Gate thresholds: oracle ≥85% canonical and ≥75% paraphrase, full context ≥80%, no-memory within 5 points of 12.5%. Short-stream rows use 4 streams and 34 canonical queries per cell, so they are imprecise.

Pythia-160M fails the full-context check under all five prompt formats tried. With the latest record present in a four-entry read, it often fails to bind a nonce subject to its value among same-relation records, even when the target is the last line. Pythia-410M with two context demonstrations and an `Answer:` frame passes every check, so `batch_p1_1` uses `pythia-410m` and `context_demos_framed`.

Retrieval diagnostic (160m keys, 8 stores of 32 entries), paraphrased questions: exact key 100% recall@4 and 0% top-1 collisions; BM25 86.5% and 36.5%; pooled payload embeddings 63.5% and 69%. Exact-key recall is 100% by construction.

Full-stream CARC runtime is unmeasured; `batch_p1_1` measures it.
