# BrainSwap: brain-inspired memory writing for LLMs

CSCI-544 (Applied NLP) course project, Group 27.

BrainSwap tests whether surprise-based **memory writing** helps a frozen language model retain changing facts beyond cheap novelty filtering and recency. The core study isolates admission on public structured records, with shared update/retrieval rules, causal write quotas, and paired correction/clutter regimes. Write-all policies are separate capacity-matched references. Consolidation is a conditional extension outside the presentation critical path.

The candidate contribution is a measured interaction or failure boundary, not a new mechanism or guaranteed positive result. [Prior work](research/prior-work.md) identifies direct overlaps and review limits; [learnings](research/learnings.md) records the methodological decisions from five Gemini Hydrogen judges. The branch contains the research, the plans and the Plan 1 benchmark code; no CARC experiment has run yet.

The midterm tested read-only Hopfield memory and found that it ties or trails ordinary attention in the reported configurations. See the [midterm results](docs/midterm-results.md). The [literature review](research/findings.md) identifies writing and interference as untested by those experiments. It does not establish an unstudied gap in the field.

## Repository layout

```
README.md
docs/
  carc.md                how experiments run on CARC: setup, round trip, job conventions
  midterm-results.md     corrected midterm summary, with validation/test labels
  course/               historical course artifacts and an unvalidated report draft
research/
  next-steps.md          the current plans (Plans 1–3), rules and schedule
  ideas.md               unscheduled directions, each with its deciding control
  findings.md            literature synthesis and reading ledger
  learnings.md           scientific and review-method lessons
  prior-work.md          closest overlaps, evidence limits and claim boundaries
  *-review.md            topic reviews: memory, spiking, learning rules, architecture
  sources/               local paper cache (gitignored)
```

[Plan 1](research/next-steps.md#plan-1-benchmark-baselines-and-the-carc-round-trip) code:

```
src/
  constants.py           model/data pins, schema, candidate values, split templates, sizes
  records.py             public events, evaluator-only labels, store entries, configs
  stream.py              split manifests, paired regime streams, ground truth
  memory.py              exact-key store, read path, BM25, write-all/LRU/reservoir references
  lm.py                  frozen backbone: candidate scoring, token caps, pooled keys
  evaluate.py            per-query scoring, metrics, retrieval diagnostic
  provenance.py          hashes, git state, versions, test-split lock
  run.py                 job entry point: one config line -> summary.json, metrics.jsonl
  make_manifests.py      builds manifests/ from the pinned text source
  make_batch.py          writes a development batch's configs.jsonl
  collect.py             rebuilds results/ledger.jsonl
manifests/               split manifests and SHA256SUMS (test splits are generated, never evaluated)
scripts/                 CARC setup, job, batch and collect scripts
tests/                   pytest contracts: run with PYTHONPATH=src python -m pytest tests
requirements.txt         pinned packages installed into pylib/ on CARC
```

Run results are written to `results/`.

The midterm code, run configs and logs are at commit [`1e5f89b`](https://github.com/madhulikavikraman/BrainSwap/tree/1e5f89b) and on `main`.

`docs/course/report.docx` is an unvalidated historical draft containing the overturned local −27% bank64 claim. Use the corrected [midterm summary](docs/midterm-results.md) for results and the [current plans](research/next-steps.md) for intended work.
