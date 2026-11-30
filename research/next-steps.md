# Next steps: when selective memory writing earns its cost

## Objective and contribution

BrainSwap tests whether surprise helps a frozen language model choose what to retain under limited memory, beyond ordinary redundancy suppression and recency. The result is a controlled comparison with uncertainty and computational costs. A new mechanism, a positive result and scientific novelty are not guaranteed.

The candidate contribution is a **write-policy-by-clutter interaction on corrected facts**: does memory-conditioned surprise select useful observations beyond a cheap novelty rule, and does that advantage change when fluent clutter is replaced by high-entropy clutter? The [prior-work comparison](prior-work.md) identifies direct overlaps. Surprise attracting noise and replay restoring stale answers are known failure modes; reproducing either alone is not a novelty claim. A new empirical claim needs a precise held-out interaction or boundary that the inspected work does not already establish. Report the tested scope even if that gap closes.

Plans 1–2 are the presentation core. Plan 1 delivers a validated benchmark and audited baselines. Plan 2 delivers the write-selection study. Plan 3 is a conditional consolidation extension outside the presentation critical path. Plan 1 code, manifests and CARC scripts are implemented; no CARC experiment has run yet. [Learnings](learnings.md) records the methodological decisions from the five-judge review.

## Rules for all plans

### Execution and evidence

- Execute only the current numbered plan. Read [learnings](learnings.md) first. Report its deliverable and wait for explicit approval at each plan boundary.
- Before submitting experiments, confirm team alignment, presentation date, current CARC allocation/device availability and a GPU-hour cap for the current plan. Historical P100 logs are not a current allocation check.
- Leave changes for user review and commit. The agent does not commit or push unless explicitly asked. The user runs CARC jobs and transfers results through [the CARC protocol](../docs/carc.md).
- A stopped or inconclusive experiment is reportable. Do not simplify a task after inspecting test results to obtain a win.

### Splits and frozen evaluation

- Use development (`Dev`), selection (`Val`), and separate `Test-P1`, `Test-P2`, `Test-P3` partitions. Entities, natural-text passages and paraphrase template families are disjoint across partitions. A canonical structured rendering is explicitly shared; only the paraphrase families are held out.
- Generate and hash test manifests in Plan 1. Development jobs receive only Dev/Val paths. Before opening its test partition, each plan freezes hypotheses, metrics, source/configuration hashes, model/tokenizer revisions, policies, thresholds, stream counts and seeds in a machine-readable manifest.
- Plan 2 reruns all its comparators on Test-P2; Plan 1 results are not its control group. Plan 3 uses Test-P3. Later decisions may use earlier results but never the later plan's test data.
- Run one frozen test batch per plan. Infrastructure retries preserve failed records and identical configurations/seeds. A scientifically changed rerun needs untouched test data and labels the exposed analysis exploratory. Do not tune on an exposed partition.
- Hashes and separate entry points provide procedural protection, not proof that a file owner cannot access local data.

### Budgets and causality

- Distinguish **capacity-matched references** (write-all FIFO/LRU, ordinary reservoir) from **quota-matched admission comparisons**. Write-all cannot share a smaller write count with selective policies. Reservoir replacements also count as writes.
- Primary comparisons share backbone, public information, capacity, representation, upsert/eviction rule, read budget, event order and admission quota. Report actual writes/replacements, stored text/index/metadata bytes, prompt tokens, encoding/scoring work, latency and peak device memory. Equal writes do not imply equal compute.
- Bound capacity by entries and serialized bytes. Cap each observation at a common token/byte limit and account for keys/metadata separately. Reads share a token cap and never truncate the query/answer. Log actual lengths; a shared upper limit is not exact token parity.
- Queries at time t use truth at t and only observed events. For an observation, score against the pre-write store, decide admission, then update. No current-event self-retrieval, future quantiles or matching to a future realized write count.
- Reset stores/adaptive state between independent streams. Queries and answers never become training observations. Core reads do not refresh strength or alter eviction.

### Statistics and decisions

- Pair policies on identical streams, query schedules and candidate assignments. The independent replicate is a stream, not its individual queries. Retain per-query logs for diagnosis.
- Use Dev to measure runtime and SD of paired stream differences. Target 20 independent test streams per plan for Plans 1–2; freeze the affordable count before testing. Increase the count within the declared cap if the pilot indicates poor precision for a 3-percentage-point effect; otherwise label the result a precision-limited pilot. Three streams are smoke testing.
- Report per-stream results, mean paired effects and prespecified 95% paired t intervals over streams. Add a stream-bootstrap sensitivity analysis when feasible. Entity resampling cannot replace independent streams. Any power estimate must state its pilot SD assumptions.
- Plan 2 has two confirmatory contrasts below. Use Holm control at family-wise alpha 0.05, reporting adjusted p-values and simultaneous 97.5% Bonferroni intervals for these two effects. All other contrasts/ablations are descriptive or exploratory, labeled before testing.
- Equivalence requires the entire simultaneous interval inside ±3 points; nonsignificance alone is inconclusive. Useful benefit requires its lower bound above +3 points, meaningful harm its upper bound below −3. Otherwise report the interval without forcing a yes/no answer. These are project decision margins, not prior-paper thresholds.

## Plan 1: Benchmark, baselines and the CARC round trip

**Scope and outcome.** Implement the benchmark, validate answer extraction/retrieval, and return audited baselines through CARC. Deliver reusable code/manifests even if a capability or resource gate stops the program. This plan does not execute the Plan 2 sweep.

### Shared benchmark

- **Backbone.** Start with frozen `EleutherAI/pythia-160m-deduped`. On Dev, try a fixed canonical cloze prompt, then the same prompt with two fixed format demonstrations. If both fail the capability gate, try `pythia-410m-deduped` only if a measured pilot fits the cap. Freeze one model/tokenizer before Val selection. If neither works, stop the LM claim and deliver a clearly labeled store-retention diagnostic.
- **Information contract.** Core observations have public `(subject, relation, text)` fields; queries have public `(subject, relation, question)` fields. Every policy receives these fields. Payloads contain the observed value, but no event-type, relevance, truth, correction or future-query labels. The evaluator alone maintains current ground truth. Structured identity is a task assumption, not a discovered conflict detector or a general free-text capability.
- **Size.** Dev defaults: 400 observation events, 64 task subjects plus a fixed nuisance-subject pool, three relations, capacity C=32, retrieval k=4, and at most 32 backbone tokens per observation plus a declared byte bound. Subjects have indistinguishable naming distributions and policies do not receive pool membership. Live distinct pairs must exceed C. Query events are additional and do not consume write quotas. Freeze final sizes after measuring cost/capability; no broad capacity-by-length sweep is required.
- **Four paired regimes.** Cross correction rate {0%, 30% of task-fact events} with high-entropy share {0%, 50% of distractor events}. Distractors occupy 50% of observation positions in every cell. Pair event positions, subjects, repetition schedules, query delays and lengths where possible; record unavoidable token/entropy differences. Corrections reference existing pairs and change the current value; repeated corrections are permitted. Manifest the new/repeated-event proportions in remaining task-fact slots.
- **Clutter.** Fluent distractors include unrelated factual records and bounded natural-text payloads. The high-entropy cell replaces some clutter with random-string payloads on nuisance subject–relation records of the same public schema. Policies receive no nuisance/target label or syntax flag identifying noise. All observations consume gate work and can consume writes. All task-fact updates are authoritative in this synthetic world; this is not a veracity benchmark.
- **Queries.** Probe both corrected and uncorrected pairs with delays drawn from a fixed Dev-selected schedule (initial candidates: 1, 20, 80 observations), independent of policy state. Ensure each corrected-regime stream contains at least 40 scored corrected-current queries; record realized counts. Probe a fixed cohort, rather than selecting questions from each policy's surviving store.
- **Scoring.** Use M=8 public candidate values per relation, fixed before streaming independently of future realized answers. Enforce equal tokenizer lengths with the exact leading-space/delimiter context, preferring single-token values. Counterbalance candidate assignment and true-answer frequency. Rank summed candidate continuation log probabilities with a fixed tie rule. A public vocabulary is not obtained from future events. Do not require a scan of the Pile or claim proven pretraining absence from nonce names.
- **Store/read path.** Main-track keys are public `(subject, relation)` pairs. Every admitted observation performs the same exact-key upsert: replace that pair if present, otherwise insert and evict FIFO by the stored record's latest write time at capacity. Nuisance records follow the same rule. Store raw bounded payloads/timestamps. Reads rank exact-key matches first, fill remaining slots by one frozen lexical rule, then order entries by arrival time in the prompt. Observation-time reads use the current observation's public key and payload only; query-time reads use public query fields. Token caps and tie rules are identical across policies. This isolates admission, rather than combining it with unsupported contradiction detection.
- **Representation diagnostic.** On Dev/Val, compare BM25, whole-observation pooled base-LM keys and public subject–relation prefix keys on an identical supplied store. Include confusable subjects, multiple relations and paraphrases; measure latest-record recall@k and cross-key collisions. Dense similarity never controls destructive overwrite in the core. Findings concern these representations/backbone, not all dense retrieval.

### Work and gates

1. Create `src/stream.py`, `src/memory.py`, `src/evaluate.py`, `tests/` and CARC scripts. Pin package/model/data revisions and log complete configuration and source hashes. Implement chronology, budget and metric contracts before efficacy scoring.
2. Add no-memory, oracle-latest-record context, short full chronological context, write-all FIFO/LRU, and ordinary reservoir baselines. Oracle context uses evaluator annotations and is a diagnostic only. LRU refreshes actually read entries and is a separate conventional reference.
3. **Capability gate on Dev:** oracle-latest-record accuracy ≥85% on canonical questions and ≥75% on Dev paraphrases; balanced no-memory accuracy within 5 points of 1/M with candidate-frequency diagnostics; full-context accuracy ≥80% on short uncorrected canonical streams. Diagnose failure rather than selecting lucky seeds. Report full-context correction accuracy separately: proactive interference can be an observation, not a pipeline bug.
4. Require latest-record recall@k ≥95% when the record is present in the supplied diagnostic store. Distinguish absence due to admission/eviction from retrieval misses. Public exact keys should make this straightforward; failure stops policy-efficacy claims.
5. Measure one complete stream on the actual CARC device, including every candidate score. Project jobs/hours with declared overhead/headroom. Freeze stream count from measured runtime and paired variance. No fixed GPU-hour claim follows from parameter count alone.
6. Verify deterministic streams, split separation, causal scores, same-time truth, multiple corrections, candidate balance/tokenization, byte limits, write accounting and validation jobs refusing test paths. Return successful and failed runs through the [CARC protocol](../docs/carc.md).

### Metrics and acceptance

Report current-value accuracy overall; corrected-current accuracy (queries after at least one correction); stale-answer rate (among those same corrected queries, choosing any superseded candidate other than the current value); latest-record presence/recall@k; accuracy by age/correction count; occupancy; writes/replacements; bytes; latency and scoring work. A value that becomes current again is not stale. Compare raw stale rate with no-memory stale rate rather than interpreting every stale guess as active interference.

Acceptance requires passing task/chronology/capability tests, an affordable measured batch, frozen Test-P1 baselines with all declared seeds (or an explicit stopped/pilot outcome), an updated [claim-to-source matrix](prior-work.md), and one complete CARC round trip. Leave the repository usable, report outcomes and wait for Plan 2 approval.

## Plan 2: Isolate write selection under corrections and clutter

**Scope and outcome.** Estimate whether conditional surprise adds useful admission beyond ordinary novelty at equal quotas, and whether high-entropy clutter changes the effect. A precise null, harm or failed gate is reportable; positive results are not an acceptance requirement.

### Causal quota protocol

Use the frozen Plan 1 backbone, task/read path, exact-key upsert and FIFO eviction. Divide observations into known blocks B=20 with w=5 admissions each; manifest the proportional final-block rule. At arrival, score against the pre-write store and admit a threshold-passing observation if slots remain. If remaining observations equal remaining slots, force admission; otherwise reject threshold failures. Never buffer a block to rank future observations. Log threshold-driven/forced admissions and write positions. This defines a **quota-constrained policy**, not a pure threshold gate.

The random comparator admits with probability `remaining_slots / remaining_observations`, sampling a uniform subset of positions causally. Every policy knows the same block schedule. A high forced-admission share limits interpretation and must be reported. These quotas equalize total writes, not their timing or computational cost.

### Policies and selection

| Quota policy | Admission signal before the common quota wrapper |
|---|---|
| Random | Causal uniform subset of block positions |
| Novelty | Maximum token-set Jaccard similarity to stored payloads below a threshold; empty-store similarity is zero |
| Raw surprise | Mean token NLL of the rendered observation under the base model without memory |
| Conditional surprise | Mean token NLL conditioned on the pre-write store read using the common path |
| Band-pass | Conditional NLL above a lower threshold and raw NLL below an upper cutoff |

Conditional surprise measures novelty under a particular read path, not truth or future utility. The band-pass rule is a conventional noise filter, not a new mechanism or proven learnability detector.

Use three prespecified Dev-derived quantiles for each lower/similarity threshold; fix the band-pass upper cutoff at the 99th percentile of fluent Dev observations. Dev annotations may calibrate this fixed cutoff, but no per-event fluency/noise label is exposed to any test policy. Select thresholds on Val macro-averaged current accuracy across the four cells, breaking ties by lower compute. Record the entire grid and selection budget. Never select separate thresholds for test cells.

Show write-all FIFO/LRU and ordinary reservoir as capacity-matched, unequal-write references. Core effects compare quota policies only. A Val-first novelty-plus-LRU diagnostic can test recency; a decay/overwrite factorial is not required for the core. Extra ablations freeze before Test-P2 and remain exploratory.

### Confirmatory questions and acceptance

On Test-P2, define both contrasts using corrected-current queries in the 30%-correction regime:

- **Selection value:** conditional-surprise accuracy minus novelty-quota accuracy, averaging the two clutter cells equally.
- **Clutter interaction:** the conditional-minus-novelty effect in high-entropy clutter minus that effect in fluent clutter.

Use the shared multiplicity and ±3-point rules. A negative interaction means relative loss under this perturbation, not a universal crossover threshold. The 0%-correction cells, raw-surprise comparison, band-pass rescue, noise-write share, forced-write share, score distributions and stale errors are explanatory outcomes. A crossover claim needs opposite-sign cell effects with adequate uncertainty; two points do not establish a phase transition.

Acceptance requires every frozen policy on Test-P2, paired intervals, resource/cost tables and an error breakdown separating admission, eviction, retrieval and answer-extraction loss. State whether results extend [prior work](prior-work.md), reproduce it or remain inconclusive. Leave reviewable code/results and wait at the plan boundary.

## Plan 3: Conditional consolidation and stale-answer interference

**Scope and outcome.** After the core, test surprise-prioritized versus uniform replay from the same store for current-fact acquisition and stale-answer harm. This is a single-adapter study, not a SuRe reproduction or general CLS test.

### Entry gate

Start only after Plan 2 completion and explicit approval, with fresh Test-P3, a measured training pilot and confirmed resources for validation, the whole frozen batch and reporting. Default to deferral beyond the presentation. A neutral Plan 2 result does not itself prohibit an identifiable consolidation question.

On Dev, require a small LoRA adapter trained on isolated facts to exceed the base's no-read accuracy by 20 points and reach 50% on held-out Dev paraphrases. Stop if this extraction gate fails. Freeze run count from pilot variance/cost; fewer than five independently initialized paired stream/training runs is exploratory. Record stream and training seeds separately.

### Controlled experiment

- Freeze one admission policy on Val. Replay arms receive identical stores at identical event times. Base weights with LoRA disabled always compute gate scores and retrieval features; only sleep training and answer scoring activate the adapter. The gate therefore cannot notice adapter learning; disclose this limitation.
- Compare no consolidation, uniform-store replay and surprise-prioritized replay. Rank entries once per sleep by frozen-base NLL, accounting for scoring cost. Sleep every 50 observations. Entries evicted before sleep are not retroactively replayable.
- Use rank-8 LoRA on an explicit validated list of attention/MLP projections. Freeze alpha, dropout, learning rate, active tokens, batch size and update count on Val. Initialize identical fresh adapters per paired run, carry weights and optimizer state between sleep phases, reset both between streams.
- Train on public payload text with a fixed rendering. Any QA/cloze view uses only public record fields and training-only templates, and is identical across replay arms. No evaluator-only correction labels enter training. Use a fixed 25% active-token generic-text share in all trained arms, disjoint from distractors and held-out perplexity text; do not claim it guarantees retention.
- Match actual non-padding replay tokens and optimizer steps; log distinct examples/repetition. Use the same repetition rule for small buffers; defer empty-buffer sleep consistently. Padding is not equivalent learning data.
- No extra reservoir is added to a store-selection ablation. A reservoir extension must replace the replay pool within the total external-byte budget and is a separate pool-selection question. Recent-only, dynamic rescoring and dual-adapter EMA are unscheduled extensions.

### Evaluation and acceptance

Measure current-value accuracy with reads on/off, stale-answer rate, general-text perplexity drift, latency, adapter/optimizer bytes and update work. No-read accuracy measures accessibility through the adapter under that prompt, not complete fact storage. Compare identical probes. Separate still-valid capacity evictions, obsolete overwritten values and never-replayed facts; report cohort sizes and avoid treating policy-selected cohorts as randomized groups.

Uniform versus surprise replay on no-read current accuracy is the primary contrast. For a useful gain require its paired lower 95% bound above +3 points, plus reads-enabled accuracy lower bound above −2 points, stale-rate upper bound below +3 points and perplexity-ratio upper bound below 1.05 relative to uniform replay. Otherwise report tradeoffs/uncertainty. A complete controlled negative result still meets scientific acceptance.

Include a no-adapter external-store reference given the same additional serialized bytes as the adapter, with optimizer/device-training memory reported separately. An arbitrary 2C/4C cap is not byte matching. This is a resource tradeoff reference, not a replay-selection ablation.

## Schedule and fallback

Day 1 is 2026-11-25; the presentation is approximately 2026-12-02 and needs confirmation. Days 1–2 target Plan 1, days 3–5 Plan 2 subject to boundary approval, and remaining time frozen figures/slides. Reserve time for queues, user transfers and one failed batch. Plan 3 is outside this critical path.

If Plan 1's LM gate fails, deliver a labeled store diagnostic and capability failure. If Plan 2 cannot finish its frozen batch within the cap, deliver Plan 1 plus Val results labeled exploratory. No test-driven sweep expansion, hidden seed additions or promised novelty replace completed evaluation. Broader directions remain in [ideas](ideas.md).
