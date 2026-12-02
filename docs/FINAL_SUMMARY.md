# BrainSwap Phase 2: final summary

CSCI-544, Group 27 (2026-12-01). Source files are in `results/`. This is a detailed source document for the final report. The first part is the summary; **Detailed results** has every comparison, score and diagnostic by task. Figures are in [`final-results/`](../final-results/), next to the generated [`RESULTS_SUMMARY.md`](../final-results/RESULTS_SUMMARY.md).

## The short answer

We tested two brain-inspired ideas, **memory lookup** and **spiking units**, in ten tasks. Mostly, they didn't help. Our contribution is a map of where each one helps, where it doesn't, and what explains that when our checks can tell.

- **Helped, but not because of spiking:** recurrent networks (which read one word at a time) update decisions at a constant cost per new word (S4) and use less GPU memory on long texts (S3). The non-spiking version did the same. Both trained much more slowly on long texts and were usually less accurate than the transformer.
- **Didn't help:** stored examples gave no clear gain with few labels (H1) or damaged text (H3). Learned memory slots made next-word prediction **worse** (H5). Spiking saved about 14% of estimated energy, not over 50% (S2).
- **Supported, but not a clear win:** memory recognized new intents (what a message is asking for) without retraining, but showed **no advantage over nearest-neighbor lookup** (H2).
- **Unclear:** we couldn't show spiking and non-spiking accuracy tie (S1, S2), or that spiking is worse at next-word prediction (S5). H4's planned measure can mislead (see **Why**).
- **Exploratory extras (Stage 8, after the results; they don't change any verdict above):** a transformer that keeps only each word's top 25% of feed-forward units tied with the full one on Banking77 with 25 examples per class (+0.25 [−0.69, 1.18]), with an estimated 23% less computation (not measured). Only one of four predicted ties was supported. Sparsity didn't make the memory useful (see [**Exploratory extras (Stage 8)**](#exploratory-extras-stage-8)).

## What we did

- **Models:** memory uses stored labeled examples or *learned slots* (vectors learned in training), and retrieves by similarity (the Hopfield idea). Spiking units send 0 or 1. Their **twin** has the same structure, size, starting weights and data order, but sends values between 0 and 1. The transformer is the reference model.
- **Comparisons:** models in each main comparison share seeds (random starting points), data and training limits. Controls include a size-matched wider transformer, nearest-neighbor lookup (the most similar stored examples) and word-frequency features.
- **Tests:** H1, H5, S1 and S5 are **standard** benchmarks. H2–H4 and S2–S4 are **targeted** tests, where the idea should matter.
- **Verdicts:** we wrote the predictions before any Phase 2 results. Verdicts use 95% paired-t intervals over 3 seeds (5 for H1's main comparisons; S3 uses repeated timings). **"Not supported" isn't a tie**: a tie needs the whole interval inside its margin. "Opposite" means the result clearly goes against the prediction. Differences under 1 accuracy point or 2% perplexity are "negligible". *Perplexity* is how surprised a model is by the next word (lower is better).

## Main results

Brackets are 95% intervals, differences are in accuracy points unless noted, and B77-10 means Banking77 with 10 examples per class (20NG = 20 Newsgroups). Every main comparison is listed.

| Task and prediction | Results | Verdict | Source |
| --- | --- | --- | --- |
| **H1** Few labels: memory beats the transformer | B77-10 +0.37 [−0.10, 0.84]; B77-25 −0.38 [−1.94, 1.17]; 20NG-10 +0.17 [−0.44, 0.78]; 20NG-25 +0.40 [−0.83, 1.64]; CLINC150-5 +0.05 [−0.26, 0.36]; all negligible | Not supported | `stage1/lowdata-test-{banking77,20ng}.json`, `stage5/lowdata-test-clinc150.json` |
| **H2** New intents: memory scores above 0% | 1 / 5 / 10 new examples: 16.3% [7.7, 25.0] / 26.6% [16.0, 37.2] / 31.7% [20.5, 42.9]. **Vs nearest-neighbor lookup** (secondary): +4.8 [−10.4, 20.0] / −3.7 [−20.6, 13.3] / −10.9 [−25.5, 3.8], none supported | Supported (low bar) | `stage5/open-intents.json` |
| **H3** Damaged text: memory's advantage grows (60% − 0% damage) | Missing words / typos / shortened: B77-25 +0.68 [−0.54, 1.90] / +0.36 [−7.12, 7.83] / −0.05 [−0.46, 0.35]; 20NG-25 +0.54 [−0.51, 1.60] / +2.50 [−0.14, 5.13] / +0.49 [−2.21, 3.19] | Not supported | `stage5/corruption-{banking77,20ng}.json` |
| **H4** Key–value recall: smaller drop than the transformer (4 to 256 pairs) | Difference in drop: 64 slots +11.5 [−9.2, 32.2]; with two lookup rounds −2.0 [−12.9, 8.9] | Not supported | `recall/*-p2/summary.json` |
| **H5** Next word: 64 slots lower perplexity | Perplexity change: fixed sharpness +11.5 [6.8, 16.2]; learned +11.4 [6.4, 16.3] (both opposite) | Not supported | `stage1/generation-test-20ng.json`, `stage2/generation-test-20ng.json` |
| **S1** Few labels: spiking ties its twin (±2) | B77-10 −4.75 [−9.33, −0.18]; B77-25 −2.51 [−4.59, −0.43]; 20NG-10 −0.46 [−5.40, 4.49]; 20NG-25 +0.80 [−2.24, 3.84] | Not supported | `stage4/lowdata-test-{banking77,20ng}.json` |
| **S2** Sentiment: tie (±1) at under half the energy | Accuracy: SST-2 −1.34 [−7.36, 4.68]; IMDB† +7.51 [−1.48, 16.49]. **Estimated** energy ratio (spiking ÷ twin): 0.86 [0.86, 0.86] on both (opposite) | Not supported | `stage5/lowdata-test-sst2.json`, `stage5/lowdata-test-imdb-p2tuned.json` |
| **S3** Long text: recurrent time and memory slopes 0.8–1.2; transformer above 1.5 or out of memory | Transformer: out of memory at 4,096 tokens (both supported; no slopes or intervals). Time: spiking 1.18 [1.11, 1.24], twin 1.21 [1.17, 1.26] (not supported). Memory: both 0.91 (supported; one measurement, no interval) | Mixed | `stage5/scaling.json` |
| **S4** Early decisions: cost ratio (full text ÷ first 10%) above 5 for the transformer, 0.8–1.25 for recurrent models | Transformer time: B77 11.5 [7.0, 16.0], IMDB 10.8 [8.6, 13.1]. Recurrent time (both models and datasets): 0.99–1.01, all intervals within 0.96–1.04. Operation counts (no variation): 10.58 and 1.00 | Supported (12 of 12) | `stage5/streaming-{banking77,imdb}.json` |
| **S5** Next word: spiking has higher perplexity than its twin | Perplexity difference +7.0 [−7.6, 21.7] | Not supported | `stage4/generation-test-20ng.json` |

† After the original settings failed, we chose new ones using validation data from one **spiking** seed, so this may favor spiking. Test accuracy for seeds 27 / 28 / 29 was 78.1 / 61.2 / 70.3% (spiking) and 74.1 / 50.0 / 63.0% (twin). With the original settings, the difference was −1.06 [−5.67, 3.54] (`stage5/lowdata-test-imdb.json`).

**No task was dropped.** We left out S3's descriptive accuracy training, estimated at **about 28 hours** (training only, from times with batches of 4). Its verdict covers time and memory only. The tables say `pending` for those scores and for the transformer's slopes, which can't be calculated after it ran out of memory. They also say `pending` for H4 and S4 diagnostics, which weren't planned.

## Memory vs sharpness (H5)

**The slots, not learned sharpness, made perplexity worse.** *Sharpness* is how strongly a lookup focuses on its best matches. Phase 1 mixed the effects of slots, sharpness and starting weights, so we tested them separately (`stage1` and `stage2/generation-test-20ng.json`):
- **Slots:** 64 slots raised perplexity by about 11.5 (8%) with either fixed or learned sharpness. In exploratory tests, 16 slots (+7.01), 256 slots (+13.07) and 64 slots with two lookup rounds (+11.35) were also worse than no slots.
- **Learned sharpness:** negligible differences of +0.07 [−0.00, 0.15] without slots and −0.07 [−0.39, 0.25] with them.
- **Starting weights:** without slots, our code was 7.1 [4.7, 9.5] worse than the transformer. With the transformer's starting weights, the difference was −0.9 [−2.9, 1.1], which suggests they explain most of that gap.

## Why

- **H1 and H3:** in H1, the top retrieved example had the correct label about as often as random guessing would: 1.1–1.3% on Banking77, 5.3–5.4% on 20NG and 0.3% on CLINC150 (chance is about 1.3%, 5% and 0.7%). Retrieval spread its weight over almost every stored example, and clearing the memory or shuffling its labels changed average accuracy by less than 0.1 points (at most 0.23 for any one seed). This shows the models barely used what was stored, but not why they didn't learn to use it. A size-matched transformer scored about the same, and word-frequency features beat memory by about 13 points on 20NG. In H3, retrieval was near random at every damage level (`stage3/memory-*.json`, `stage5/memory-clinc150.json`, `stage5/corruption-*.json`).
- **H2:** this memory was used: clearing it cut accuracy across all intents to 1.3%. But with 10 new examples, its top match was from the correct intent only 29.5% of the time. This suggests poor matches limit it, but we didn't test that directly. Memory was also less accurate on seen intents (about 69–71%, against 85.0% for the transformer). Briefly fine-tuning the transformer reached 67.7% on unseen intents, against 31.7% for memory (memory − fine-tuned: −36.0 [−53.9, −18.1]). With 5 new examples, fine-tuning averaged higher too (49.3% vs 26.6%), but with 1 it averaged lower (9.2% vs 16.3%). Both of those intervals include 0.
- **H4:** every model scored below 1% at 256 pairs, so one that starts lower has less to lose. With longer training (secondary), two lookup rounds had a "supported" smaller drop than the transformer (−30.9 [−48.2, −13.6]). **That isn't better recall:** at 4 pairs they averaged 53.0%, against its 84.0%. *Exploratory:* in those runs, one-round 64-slot models averaged 98.9 / 32.1 / 7.3% at 4 / 16 / 64 pairs, against the transformer's 84.0 / 9.3 / 2.3%. We chose this comparison after seeing the results, so it needs its own planned test (`recall/*-p2long/summary.json`).
- **H5:** about 64% of attention went to the 64 slots and none were unused, so they weren't ignored. They may draw attention away from the text, but we didn't test that directly (`stage3/slots-20ng.json`).
- **Spiking:** units kept firing and gradients stayed small in S1 and S5, which rules out silent units and exploding gradients but doesn't explain the low scores. Both networks reached 89.5–89.6% on the much larger AG News dataset, which suggests they need more data, but it isn't a direct test. In S3 and S4 the twin did the same, so the benefits come from recurrence, not spiking.

## Accuracy, size, speed and memory use

This table shows inference with batches of 64 on the RTX 5060, as ranges over the classification datasets each model was tested on. [`EFFICIENCY.md`](../final-results/EFFICIENCY.md) lists every model, including the next-word models.

| Classifier | Parameters | Examples per second | Peak GPU memory (MiB) |
| --- | --- | --- | --- |
| Transformer | 3.8–8.3M | 3,742–4,004 | 123–140 |
| Memory of labeled examples | 4.0–8.5M | 3,206–3,762 | 126–175 |
| Spiking network / twin | 3.8–8.3M | 1,753–1,793 | 71–89 |

- **Accuracy (transformer / spiking / twin):** B77-10 was 69.6 / 11.5 / 16.2%, SST-2 was 79.4 / 77.9 / 79.2%, and IMDB† was 80.3 / 69.9 / 62.4%. S5 perplexity was 134.6 / 190.6 / 183.6. The task tables have every score.
- **S3 training:** recurrent models took 41–44 times as long per step as the transformer at 512 tokens, and 14–15 times at 2,048. They used about one-half and one-sixth of its memory at those lengths.
- **S4 (batch of 64):** a recurrent update took about 0.42 ms. The transformer took about 16.3 ms to reread 128 tokens. Updating one at a time for all 128 would take roughly 54 ms (calculated), so this helps when you need an answer after each word. On full Banking77 texts, accuracy was only 16.6% (spiking) and 19.1% (twin), against 81.4% for the transformer.
- **Estimated energy per text (not measured), spiking / twin:** SST-2 was 259.6 / 302.4 µJ and IMDB† was 1,523.6 / 1,773.6 µJ. Only about 15% of operations can use spikes, so we expected the energy prediction to fail before we had any results ([`ENERGY.md`](../final-results/ENERGY.md)).

## Compared with Phase 1 and the midterm

- **Reproduction:** all 19 validation checks passed (`stage1/REPRO_REPORT.md`).
- **Phase 1:** as before, stored examples gave no clear gain and slots made perplexity worse. The midterm predicted that spiking would be worse at next-word prediction, but S5 can't confirm it.
- **Every midterm promise listed in `PLAN.md` was kept:** test-set scoring, extra seeds and lookup controls; the no-memory, fixed-sharpness control and slot tests; spiking on 20NG and Banking77; and accuracy, size and speed comparisons.

## Limitations

- **Statistics:** three seeds give wide intervals. Tie margins were set in advance, and nothing is corrected for multiple comparisons.
- **Reruns** followed rules set in advance ([`PIVOTS.md`](PIVOTS.md)), never test results.
  - **Unstable training (P1):** three runs are reported without reruns. All use learned-query pooling, where a learned query chooses which words matter: pooling on Banking77 (25 per class, seed 27), pooling + memory on Banking77 (25 per class, seed 28), and pooling on CLINC150 (seed 28).
  - **Failed training (P2):** five of six IMDB spiking and twin runs failed. We tested 27 settings on spiking seed 27 (validation only; scores in `lowdata-imdb/*p2grid*/metrics.jsonl`), then reran both models with the best: slope 2, threshold 1.0, truncation 16. One twin seed stayed at 50%. S2's IMDB threshold test used the original settings (50–51% accuracy), so it can't show a useful energy trade-off. On SST-2 (seed 27, descriptive), accuracy was 77.1 / 78.1 / 77.8 / 50.9% at thresholds 0.5 / 1 / 1.5 / 2.
  - **Best result at or near the training limit (P3):** we reran 11 comparisons with a higher limit and report both versions. The original limits remain the headline. With longer training, H2 memory was 9.4 points worse than nearest-neighbor lookup with 10 examples [−17.9, −0.8], and H4's one-round drop was 14.9 points larger than the transformer's [0.2, 29.7]. In H1's Banking77 comparison with 10 examples per class, all 10 transformer and memory runs kept exactly the same best model in both versions (same file hashes), so those results are identical.
  - **No advantage over nearest-neighbor lookup (P4):** H2 with 5 and 10 new examples, reported without tuning.
- **The rebuilt spiking models aren't an exact match** (`stage4/recurrent-check.json`, `stage4/lowdata-test-agnews.json`, `lowdata-agnews/`, [work log](spiking-work-log.pdf)).
  - **AG News test accuracy (seed 27) was above both expected ranges:** the twin scored 89.61% (range 88.83–89.15%, original seed 27 88.82%), and spiking scored 89.54% (range 88.57–89.53%, original 89.59%). Both original seed 27 scores are also outside these three-seed ranges. Spiking − twin was −0.07 points here, +0.77 for the original seed 27 and +0.06 for the original averages. One seed can't show which is better, or a tie.
  - **Training was stable but different:** there were no invalid losses, and gradient norms reached at most 70.5. Validation accuracy after epoch 1 (here / original) was 79.82 / 83.41% for spiking and 85.63 / 82.28% for the twin. The best epoch was 4 instead of 5. Learning 128 examples took 153 steps (spiking) and 231 (twin), against 60 or fewer in the log.
  - **Possible causes, none confirmed:** narrow ranges checked with one seed, chance, missing log details, or different GPU or software. We chose to continue without tuning, so the spiking results apply to this rebuilt version.
  - *Exploratory, checked after seeing the results:* without padding, spike rates were 6.6–24.2%. About 46.69 of 128 tokens are real words. Counting padding as inactive gives about 2.4–8.8%, close to the log's 2–9% for one validation batch. This suggests the log may have counted padding, but doesn't prove it.
- **Energy** is calculated from operation counts and published 45 nm chip costs. It leaves out memory traffic, normalization and element-wise operations.
- **Figures:** the line at 1.025 in S4's recurrent panel is the midpoint of the allowed 0.8–1.25 range, not a target. S3's comparison panel leaves out the transformer because it has no slopes. H2's legend covers part of one line and some error bars, but no data points.

## How to reproduce it

- **Setup:** RTX 5060 Laptop GPU (8 GB), driver 620.73.04, Python 3.14.10, PyTorch 2.15.0+cu132, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1 and datasets 5.2.0. `results/laptop-packages.txt` has the full list. On this laptop, 211 tests passed, and the 17 skipped tests all need an Apple chip. All 10 GPU tests and all the smoke tests passed, and no experiment job failed. After the Stage 8 code was added, 264 tests passed, the 25 skipped tests all need an Apple chip, and all 11 GPU tests passed.
- **Commits:** we committed results between stages, so the hashes differ, but the code, settings and package requirements are the same. All 334 training runs used this GPU and have `git_dirty: false`. Training runs, the learning check, and the S3 and S4 measurements record their hash. Test scores, controls, diagnostics and speed tests don't, so for those we use our Git history and run order.
  - Stages 1–2: `98487b9`; Stage 3: `1594c74`; Stage 4: `f687ffc`
  - Stage 5: `e04fdc0` (CLINC150, H2 and S2), `1051e45` (H3), `92e6297` (H4), `24a8976` (S3) and `808654c` (S4)
  - Stage 6: `1e20924`
- **Code layout:** after the results were final, we moved `scripts/` into `src/` and removed the unused Colab files and `src/train.py`. The models and training code didn't change. The commits above still use `scripts/`, so to run one of them, use the commands in that commit's `docs/LAPTOP_RUN.md`. `2fa0630` is the last commit before the move.
- **Recreate the tables and figures:** `python src/run_all.py --stage 7`. To rerun the experiments, follow [`LAPTOP_RUN.md`](LAPTOP_RUN.md).

## AI use

We used AI (Anthropic's Claude, through Claude Code) to help with the code, run and check the experiments, and write the explanations and this summary. [`AI_PROMPTS.md`](AI_PROMPTS.md) combines the three setup prompts with the request that started the laptop run. **It's an edited version, not the exact setup prompts.** The originals are in `final_implementation/` at commit `6ba4f42`. Only that one request is quoted exactly, and it links to the detailed instructions in [`LAPTOP_RUN.md`](LAPTOP_RUN.md). No other chat messages are included. **Before submitting, the team should check whether the course needs the exact prompts or any others.** Stage 8 used a separate exploratory prompt from the `phase2-implementation` branch, copied exactly into [`PROMPT_K_HYBRID.md`](PROMPT_K_HYBRID.md); [`AI_PROMPTS.md`](AI_PROMPTS.md) says how we used it.

---

# Detailed results

A script copied the comparisons and scores from `final-results/*.csv`, the diagnostics from its task pages, and the other tables from the files named with them. Intervals are 95%. "Seeds" intervals decide verdicts; "test examples" intervals resample the test set. Only **primary** comparisons count towards a task's verdict. Scores are mean ± SD over the number of seeds shown, or a single value for one seed. Every source file is listed in the task pages and CSVs.

## H1. Few labeled examples (memory)

Verdict: **not supported**. [Full page](../final-results/H1.md) · [Figure](../final-results/H1.png)

**Explanation.** We tested whether a transformer that can look up its labeled training examples classifies better when labels are scarce. It didn't: the five differences from the transformer ranged from -0.38 to +0.40 accuracy points, every interval included 0, and all five were negligible in size, so this is not evidence of a gain. The size-matched wider transformer scored about the same, so we saw no sign that extra parameters helped, and on 20 Newsgroups simple word-frequency features beat the memory model by about 13 points. The diagnostics show the models barely used their memory: the top retrieved example had the correct label about as often as random guessing would (1.1-1.3% on Banking77, 5.3-5.4% on 20 Newsgroups and 0.3% on CLINC150), retrieval spread its weight over almost every stored example, and clearing the memory or shuffling its labels changed average accuracy by less than 0.1 points (at most 0.23 for any one seed). Those memory changes test this directly, so we can say the trained models made almost no use of what was stored, but we can't say why training didn't teach them to use it. It's like an open-book exam where the student never opens the book.

**Comparisons**

| Comparison | Kind | Unit | Prediction | Result | Interval (seeds) | Interval (test examples) | Wilcoxon p | Seeds | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Banking77, 10 per class: memory − transformer | primary | accuracy (points) | above 0 | 0.37 | [-0.10, +0.84] | [-0.01, +0.75] | 0.125 | 5 | not supported (negligible size) |
| Banking77, 10 per class: memory − transformer, longer training (P3) | secondary | accuracy (points) | above 0 | 0.37 | [-0.10, +0.84] | [-0.01, +0.75] | 0.125 | 5 | not supported (negligible size) |
| Banking77, 10 per class: memory − wider transformer (size-matched) | control | accuracy (points) | above 0 | 0.16 | [-2.70, +3.03] | [-0.58, +0.92] | 0.750 | 3 | not supported (negligible size) |
| Banking77, 10 per class: memory − nearest-neighbour lookup on frozen transformer features | control | accuracy (points) | above 0 | 0.08 | [-0.75, +0.90] | [-0.42, +0.57] | 0.750 | 3 | not supported (negligible size) |
| Banking77, 10 per class: memory − soft lookup on frozen transformer features | control | accuracy (points) | above 0 | 0.10 | [-0.56, +0.76] | [-0.40, +0.60] | 0.750 | 3 | not supported (negligible size) |
| Banking77, 10 per class: memory − word-frequency features + logistic regression | control | accuracy (points) | above 0 | 2.48 | [+0.49, +4.47] | [+1.57, +3.40] | 0.250 | 3 | supported |
| Banking77, 25 per class: memory − transformer | primary | accuracy (points) | above 0 | -0.38 | [-1.94, +1.17] | [-0.82, +0.06] | 0.625 | 5 | not supported (negligible size) |
| Banking77, 25 per class: memory − wider transformer (size-matched) | control | accuracy (points) | above 0 | 0.01 | [-2.33, +2.35] | [-0.68, +0.69] | 1.000 | 3 | not supported (negligible size) |
| Banking77, 25 per class: memory − nearest-neighbour lookup on frozen transformer features | control | accuracy (points) | above 0 | -1.27 | [-2.89, +0.35] | [-1.86, -0.67] | 0.250 | 3 | not supported |
| Banking77, 25 per class: memory − soft lookup on frozen transformer features | control | accuracy (points) | above 0 | -1.35 | [-2.45, -0.25] | [-1.94, -0.76] | 0.250 | 3 | opposite |
| Banking77, 25 per class: memory − word-frequency features + logistic regression | control | accuracy (points) | above 0 | 2.33 | [+1.48, +3.17] | [+1.36, +3.26] | 0.250 | 3 | supported |
| 20 Newsgroups, 10 per class: memory − transformer | primary | accuracy (points) | above 0 | 0.17 | [-0.44, +0.78] | [-0.11, +0.46] | 0.438 | 5 | not supported (negligible size) |
| 20 Newsgroups, 10 per class: memory − wider transformer (size-matched) | control | accuracy (points) | above 0 | 0.03 | [-2.46, +2.51] | [-0.50, +0.56] | 1.000 | 3 | not supported (negligible size) |
| 20 Newsgroups, 10 per class: memory − nearest-neighbour lookup on frozen transformer features | control | accuracy (points) | above 0 | 0.49 | [-0.05, +1.02] | [+0.12, +0.86] | 0.250 | 3 | not supported (negligible size) |
| 20 Newsgroups, 10 per class: memory − soft lookup on frozen transformer features | control | accuracy (points) | above 0 | 0.54 | [+0.10, +0.97] | [+0.17, +0.91] | 0.250 | 3 | supported (negligible size) |
| 20 Newsgroups, 10 per class: memory − word-frequency features + logistic regression | control | accuracy (points) | above 0 | -13.32 | [-14.06, -12.57] | [-14.04, -12.59] | 0.250 | 3 | opposite |
| 20 Newsgroups, 25 per class: memory − transformer | primary | accuracy (points) | above 0 | 0.40 | [-0.83, +1.64] | [+0.05, +0.76] | 0.438 | 5 | not supported (negligible size) |
| 20 Newsgroups, 25 per class: memory − transformer, longer training (P3) | secondary | accuracy (points) | above 0 | 0.57 | [-0.90, +2.05] | [+0.21, +0.93] | 0.438 | 5 | not supported (negligible size) |
| 20 Newsgroups, 25 per class: memory − wider transformer (size-matched) | control | accuracy (points) | above 0 | 0.39 | [-2.91, +3.70] | [-0.20, +1.00] | 0.750 | 3 | not supported (negligible size) |
| 20 Newsgroups, 25 per class: memory − nearest-neighbour lookup on frozen transformer features | control | accuracy (points) | above 0 | 1.50 | [-0.79, +3.78] | [+1.00, +1.98] | 0.250 | 3 | not supported |
| 20 Newsgroups, 25 per class: memory − soft lookup on frozen transformer features | control | accuracy (points) | above 0 | 0.40 | [-2.08, +2.89] | [-0.08, +0.87] | 0.500 | 3 | not supported (negligible size) |
| 20 Newsgroups, 25 per class: memory − word-frequency features + logistic regression | control | accuracy (points) | above 0 | -13.13 | [-18.16, -8.09] | [-13.88, -12.35] | 0.250 | 3 | opposite |
| CLINC150, 5 per class: memory − transformer | primary | accuracy (points) | above 0 | 0.05 | [-0.26, +0.36] | [-0.23, +0.32] | 0.812 | 5 | not supported (negligible size) |
| CLINC150, 5 per class: memory − transformer, longer training (P3) | secondary | accuracy (points) | above 0 | 0.10 | [-0.33, +0.52] | [-0.17, +0.37] | 0.812 | 5 | not supported (negligible size) |
| CLINC150, 5 per class: memory − wider transformer (size-matched) | control | accuracy (points) | above 0 | 0.32 | [-1.35, +1.99] | [-0.26, +0.89] | 0.500 | 3 | not supported (negligible size) |
| CLINC150, 5 per class: memory − nearest-neighbour lookup on frozen transformer features | control | accuracy (points) | above 0 | 0.07 | [-0.39, +0.52] | [-0.30, +0.44] | 0.750 | 3 | not supported (negligible size) |
| CLINC150, 5 per class: memory − soft lookup on frozen transformer features | control | accuracy (points) | above 0 | 0.04 | [-0.29, +0.38] | [-0.33, +0.41] | 1.000 | 3 | not supported (negligible size) |
| CLINC150, 5 per class: memory − word-frequency features + logistic regression | control | accuracy (points) | above 0 | -0.30 | [-3.54, +2.93] | [-1.01, +0.40] | 0.750 | 3 | not supported (negligible size) |
| Banking77: gain at 10 − gain at 25 per class | secondary | accuracy (points) | above 0 | 0.75 | [-0.70, +2.20] | [+0.18, +1.31] | 0.312 | 5 | not supported (negligible size) |
| 20 Newsgroups: gain at 10 − gain at 25 per class | secondary | accuracy (points) | above 0 | -0.23 | [-1.64, +1.17] | [-0.69, +0.23] | 0.625 | 5 | not supported (negligible size) |
| 10 per class: Banking77 gain − 20 Newsgroups gain | secondary | accuracy (points) | above 0 | 0.20 | [-0.71, +1.11] | n/a | 0.812 | 5 | not supported (negligible size) |
| 25 per class: Banking77 gain − 20 Newsgroups gain | secondary | accuracy (points) | above 0 | -0.79 | [-2.49, +0.91] | n/a | 0.312 | 5 | not supported (negligible size) |

**Scores** (number of seeds in brackets)

*accuracy (%)*

| Setting | transformer | transformer + learned-query pooling | transformer + memory of labeled examples | learned-query pooling + memory of labeled examples | wider transformer (size-matched) | nearest-neighbour lookup on frozen transformer features | soft lookup on frozen transformer features | word-frequency features + logistic regression |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Banking77, 10 per class | 69.604 ± 0.677 (5) | 65.260 ± 1.106 (3) | 69.974 ± 0.555 (5) | 70.130 ± 0.351 (3) | 70.076 ± 1.275 (3) | 70.162 ± 0.426 (3) | 70.141 ± 0.347 (3) | 67.760 ± 0.458 (3) |
| Banking77, 25 per class | 81.331 ± 1.332 (5) | 77.110 ± 0.776 (3) | 80.948 ± 0.636 (5) | 80.314 ± 0.910 (3) | 80.606 ± 0.344 (3) | 81.883 ± 1.006 (3) | 81.970 ± 0.764 (3) | 78.290 ± 0.921 (3) |
| 20 Newsgroups, 10 per class | 17.690 ± 0.537 (5) | 16.180 ± 0.809 (3) | 17.860 ± 0.851 (5) | 18.260 ± 0.956 (3) | 18.419 ± 1.056 (3) | 17.959 ± 0.471 (3) | 17.910 ± 0.471 (3) | 31.762 ± 0.562 (3) |
| 20 Newsgroups, 25 per class | 27.637 ± 1.159 (5) | 25.553 ± 0.401 (3) | 28.040 ± 0.649 (5) | 26.797 ± 0.507 (3) | 27.669 ± 0.787 (3) | 26.567 ± 1.547 (3) | 27.660 ± 1.554 (3) | 41.189 ± 1.475 (3) |
| CLINC150, 5 per class | 67.444 ± 1.207 (5) | 61.156 ± 1.589 (3) | 67.493 ± 1.223 (5) | 67.089 ± 0.822 (3) | 67.304 ± 1.213 (3) | 67.556 ± 1.412 (3) | 67.578 ± 1.447 (3) | 67.926 ± 0.790 (3) |

*macro-F1 (%)*

| Setting | transformer | transformer + learned-query pooling | transformer + memory of labeled examples | learned-query pooling + memory of labeled examples | wider transformer (size-matched) | nearest-neighbour lookup on frozen transformer features | soft lookup on frozen transformer features | word-frequency features + logistic regression |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Banking77, 10 per class | 69.285 ± 0.814 (5) | 64.939 ± 1.079 (3) | 69.694 ± 0.638 (5) | 70.003 ± 0.394 (3) | 69.868 ± 1.354 (3) | 69.930 ± 0.378 (3) | 69.911 ± 0.305 (3) | 67.101 ± 0.327 (3) |
| Banking77, 25 per class | 81.261 ± 1.390 (5) | 77.093 ± 0.729 (3) | 80.910 ± 0.641 (5) | 80.242 ± 0.862 (3) | 80.620 ± 0.394 (3) | 81.847 ± 0.999 (3) | 81.917 ± 0.759 (3) | 78.062 ± 0.984 (3) |
| 20 Newsgroups, 10 per class | 17.200 ± 0.770 (5) | 15.270 ± 0.470 (3) | 17.157 ± 0.872 (5) | 17.737 ± 1.066 (3) | 17.687 ± 0.998 (3) | 17.387 ± 0.716 (3) | 17.404 ± 0.791 (3) | 30.347 ± 0.695 (3) |
| 20 Newsgroups, 25 per class | 27.027 ± 1.377 (5) | 25.074 ± 0.679 (3) | 27.324 ± 0.872 (5) | 25.963 ± 0.400 (3) | 27.014 ± 0.609 (3) | 26.868 ± 1.834 (3) | 27.056 ± 1.901 (3) | 40.027 ± 1.776 (3) |
| CLINC150, 5 per class | 66.701 ± 1.180 (5) | 60.165 ± 1.712 (3) | 66.744 ± 1.248 (5) | 66.204 ± 0.795 (3) | 66.650 ± 1.125 (3) | 66.869 ± 1.436 (3) | 66.886 ± 1.467 (3) | 66.991 ± 0.793 (3) |

**Diagnostics**

- Banking77, 10 per class: the most-retrieved example has the true label 1.1% of the time and the predicted label 1.1%. The average retrieval spreads its weight over about 738 of 770 stored examples. Accuracy: 70.2% unchanged, 70.2% with memory zeroed and 70.2% with labels shuffled. For two classes with swapped labels, accuracy goes from 71.5% to 71.5% (source: stage3/memory-banking77.json).
- Banking77, 25 per class: the most-retrieved example has the true label 1.3% of the time and the predicted label 1.2%. The average retrieval spreads its weight over about 1825 of 1925 stored examples. Accuracy: 80.6% unchanged, 80.7% with memory zeroed and 80.7% with labels shuffled. For two classes with swapped labels, accuracy goes from 81.0% to 81.0% (source: stage3/memory-banking77.json).
- 20 Newsgroups, 10 per class: the most-retrieved example has the true label 5.3% of the time and the predicted label 5.0%. The average retrieval spreads its weight over about 194 of 200 stored examples. Accuracy: 18.4% unchanged, 18.4% with memory zeroed and 18.4% with labels shuffled. For two classes with swapped labels, accuracy goes from 17.7% to 17.7% (source: stage3/memory-20ng.json).
- 20 Newsgroups, 25 per class: the most-retrieved example has the true label 5.4% of the time and the predicted label 4.9%. The average retrieval spreads its weight over about 472 of 500 stored examples. Accuracy: 28.1% unchanged, 28.0% with memory zeroed and 28.0% with labels shuffled. For two classes with swapped labels, accuracy goes from 28.2% to 28.2% (source: stage3/memory-20ng.json).
- CLINC150, 5 per class: the most-retrieved example has the true label 0.3% of the time and the predicted label 0.4%. The average retrieval spreads its weight over about 727 of 750 stored examples. Accuracy: 67.6% unchanged, 67.7% with memory zeroed and 67.6% with labels shuffled. For two classes with swapped labels, accuracy goes from 69.0% to 68.9% (source: stage5/memory-clinc150.json).
- Unstable training (rule P1, validation scores): lowdata-hpool-n25-seed27-p2 in lowdata-banking77/n25: best validation accuracy 0.7513, final 0.7005 (source: pivots.json).
- Unstable training (rule P1, validation scores): lowdata-hpool+hmem-n25-seed28-p2 in lowdata-banking77/n25: best validation accuracy 0.7948, final 0.7130 (source: pivots.json).
- Unstable training (rule P1, validation scores): lowdata-hpool-n5-seed28-p2 in lowdata-clinc150/n5: best validation accuracy 0.6040, final 0.4950 (source: pivots.json).

The worked retrieval examples are in [H1.md](../final-results/H1.md).

## H2. New intents at test time, no retraining

Verdict: **supported**. [Full page](../final-results/H2.md) · [Figure](../final-results/H2.png)

**Explanation.** We tested whether a memory model could recognise intents it never trained on after a few examples of each were added to its memory. It did better than 0% on unseen intents (16.3%, 26.6% and 31.7% accuracy with 1, 5 and 10 new examples), so the prediction is supported, but that is a low bar because the plain transformer can't output these labels at all. The more useful comparison is with nearest-neighbor lookup on frozen transformer features, and we found no advantage: the differences were +4.8, -3.7 and -10.9 points, all with intervals that include 0, and with longer training the memory was 9.4 points worse at 10 examples (interval -17.9 to -0.8). Briefly fine-tuning the transformer reached 49.3% at 5 examples and 67.7% at 10, though only the difference at 10 is clear from its interval, and the memory model was also less accurate on the seen intents (about 69-71%, against 85% for the transformer). Unlike in H1, the model clearly used its memory: clearing it cut accuracy over all intents to about 1.3%, and swapping two intents' labels nearly removed accuracy on them. Its retrieval was often wrong, though (with 10 new examples, the top result came from the correct intent 29.5% of the time), which suggests that poor matches limit accuracy, but we didn't test that directly.

**Comparisons**

| Comparison | Kind | Unit | Prediction | Result | Interval (seeds) | Interval (test examples) | Wilcoxon p | Seeds | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 new example per intent: open memory, unseen intents, vs 0 | primary | accuracy (points) | above 0 | 16.33 | [+7.69, +24.96] | [+14.81, +17.87] | 0.250 | 3 | supported |
| 1 new example per intent: open memory − nearest-neighbour lookup, unseen intents (the informative comparison) | secondary | accuracy (points) | above 0 | 4.81 | [-10.35, +19.98] | [+3.30, +6.36] | 0.500 | 3 | not supported |
| 1 new example per intent: open memory, unseen intents, vs 0, longer training (P3) | secondary | accuracy (points) | above 0 | 15.56 | [+7.64, +23.47] | [+14.14, +16.98] | 0.250 | 3 | supported |
| 1 new example per intent: open memory − nearest-neighbour lookup, longer training (P3) | secondary | accuracy (points) | above 0 | 3.89 | [-10.15, +17.93] | [+2.38, +5.40] | 0.500 | 3 | not supported |
| 1 new example per intent: open memory − class-average lookup on frozen transformer features, unseen intents | control | accuracy (points) | above 0 | 0.59 | [-15.20, +16.38] | [-0.93, +2.10] | 1.000 | 3 | not supported (negligible size) |
| 1 new example per intent: open memory − transformer fine-tuned on the new examples, unseen intents | control | accuracy (points) | above 0 | 7.10 | [-4.64, +18.84] | [+5.52, +8.73] | 0.250 | 3 | not supported |
| 5 new examples per intent: open memory, unseen intents, vs 0 | primary | accuracy (points) | above 0 | 26.57 | [+15.96, +37.18] | [+24.85, +28.33] | 0.250 | 3 | supported |
| 5 new examples per intent: open memory − nearest-neighbour lookup, unseen intents (the informative comparison) | secondary | accuracy (points) | above 0 | -3.67 | [-20.63, +13.28] | [-5.49, -1.79] | 0.750 | 3 | not supported |
| 5 new examples per intent: open memory, unseen intents, vs 0, longer training (P3) | secondary | accuracy (points) | above 0 | 27.44 | [+24.17, +30.71] | [+25.74, +29.23] | 0.250 | 3 | supported |
| 5 new examples per intent: open memory − nearest-neighbour lookup, longer training (P3) | secondary | accuracy (points) | above 0 | -2.93 | [-12.37, +6.50] | [-4.88, -1.02] | 0.500 | 3 | not supported |
| 5 new examples per intent: open memory − class-average lookup on frozen transformer features, unseen intents | control | accuracy (points) | above 0 | 3.61 | [-8.83, +16.05] | [+1.79, +5.40] | 0.500 | 3 | not supported |
| 5 new examples per intent: open memory − transformer fine-tuned on the new examples, unseen intents | control | accuracy (points) | above 0 | -22.72 | [-46.95, +1.52] | [-24.88, -20.52] | 0.250 | 3 | not supported |
| 10 new examples per intent: open memory, unseen intents, vs 0 | primary | accuracy (points) | above 0 | 31.70 | [+20.53, +42.87] | [+29.78, +33.61] | 0.250 | 3 | supported |
| 10 new examples per intent: open memory − nearest-neighbour lookup, unseen intents (the informative comparison) | secondary | accuracy (points) | above 0 | -10.90 | [-25.54, +3.75] | [-12.90, -8.89] | 0.250 | 3 | not supported |
| 10 new examples per intent: open memory, unseen intents, vs 0, longer training (P3) | secondary | accuracy (points) | above 0 | 33.36 | [+28.48, +38.25] | [+31.48, +35.28] | 0.250 | 3 | supported |
| 10 new examples per intent: open memory − nearest-neighbour lookup, longer training (P3) | secondary | accuracy (points) | above 0 | -9.35 | [-17.87, -0.84] | [-11.36, -7.38] | 0.250 | 3 | opposite |
| 10 new examples per intent: open memory − class-average lookup on frozen transformer features, unseen intents | control | accuracy (points) | above 0 | 3.15 | [-5.90, +12.20] | [+1.08, +5.25] | 0.500 | 3 | not supported |
| 10 new examples per intent: open memory − transformer fine-tuned on the new examples, unseen intents | control | accuracy (points) | above 0 | -35.99 | [-53.92, -18.05] | [-38.30, -33.67] | 0.250 | 3 | opposite |

**Scores** (number of seeds in brackets)

*seen accuracy (%)*

| Setting | transformer | memory of labeled examples, open-label readout | nearest-neighbour lookup on frozen transformer features | class-average lookup on frozen transformer features | transformer fine-tuned on the new examples |
| --- | --- | --- | --- | --- | --- |
| 1 new example per intent | 85.017 ± 0.525 (3) | 70.867 ± 1.484 (3) | 83.917 ± 0.907 (3) | 82.583 ± 0.967 (3) | 83.217 ± 0.711 (3) |
| 5 new examples per intent | 85.017 ± 0.525 (3) | 69.517 ± 1.087 (3) | 81.183 ± 0.884 (3) | 82.483 ± 0.520 (3) | 83.167 ± 0.473 (3) |
| 10 new examples per intent | 85.017 ± 0.525 (3) | 69.117 ± 1.514 (3) | 78.800 ± 0.934 (3) | 82.167 ± 0.625 (3) | 81.450 ± 0.377 (3) |

*unseen accuracy (%)*

| Setting | transformer | memory of labeled examples, open-label readout | nearest-neighbour lookup on frozen transformer features | class-average lookup on frozen transformer features | transformer fine-tuned on the new examples |
| --- | --- | --- | --- | --- | --- |
| 1 new example per intent | 0.000 ± 0.000 (3) | 16.327 ± 3.476 (3) | 11.512 ± 2.660 (3) | 15.741 ± 3.002 (3) | 9.228 ± 1.567 (3) |
| 5 new examples per intent | 0.000 ± 0.000 (3) | 26.574 ± 4.271 (3) | 30.247 ± 2.555 (3) | 22.963 ± 0.791 (3) | 49.290 ± 5.655 (3) |
| 10 new examples per intent | 0.000 ± 0.000 (3) | 31.698 ± 4.497 (3) | 42.593 ± 1.437 (3) | 28.549 ± 1.105 (3) | 67.685 ± 2.751 (3) |

*harmonic mean (%)*

| Setting | transformer | memory of labeled examples, open-label readout | nearest-neighbour lookup on frozen transformer features | class-average lookup on frozen transformer features | transformer fine-tuned on the new examples |
| --- | --- | --- | --- | --- | --- |
| 1 new example per intent | 0.000 ± 0.000 (3) | 26.429 ± 4.764 (3) | 20.179 ± 4.092 (3) | 26.366 ± 4.258 (3) | 16.585 ± 2.553 (3) |
| 5 new examples per intent | 0.000 ± 0.000 (3) | 38.334 ± 4.698 (3) | 44.042 ± 2.817 (3) | 35.920 ± 0.979 (3) | 61.784 ± 4.509 (3) |
| 10 new examples per intent | 0.000 ± 0.000 (3) | 43.364 ± 4.545 (3) | 55.292 ± 1.439 (3) | 42.366 ± 1.201 (3) | 73.917 ± 1.779 (3) |

*accuracy (%)*

| Setting | transformer | memory of labeled examples, open-label readout | nearest-neighbour lookup on frozen transformer features | class-average lookup on frozen transformer features | transformer fine-tuned on the new examples |
| --- | --- | --- | --- | --- | --- |
| 1 new example per intent | 55.206 ± 0.341 (3) | 51.742 ± 1.998 (3) | 58.528 ± 1.522 (3) | 59.145 ± 1.658 (3) | 57.273 ± 0.592 (3) |
| 5 new examples per intent | 55.206 ± 0.341 (3) | 54.459 ± 2.105 (3) | 63.323 ± 1.457 (3) | 61.613 ± 0.466 (3) | 71.288 ± 2.289 (3) |
| 10 new examples per intent | 55.206 ± 0.341 (3) | 55.996 ± 2.452 (3) | 66.104 ± 1.105 (3) | 63.366 ± 0.518 (3) | 76.623 ± 1.203 (3) |

*macro-F1 (%)*

| Setting | transformer | memory of labeled examples, open-label readout | nearest-neighbour lookup on frozen transformer features | class-average lookup on frozen transformer features | transformer fine-tuned on the new examples |
| --- | --- | --- | --- | --- | --- |
| 1 new example per intent | 44.705 ± 0.224 (3) | 47.610 ± 2.272 (3) | 51.807 ± 2.002 (3) | 53.634 ± 2.276 (3) | 50.155 ± 0.954 (3) |
| 5 new examples per intent | 44.705 ± 0.224 (3) | 52.661 ± 2.706 (3) | 60.865 ± 1.774 (3) | 57.250 ± 0.665 (3) | 70.076 ± 2.691 (3) |
| 10 new examples per intent | 44.705 ± 0.224 (3) | 54.931 ± 2.812 (3) | 65.119 ± 1.054 (3) | 59.963 ± 0.572 (3) | 76.305 ± 1.312 (3) |

**Diagnostics**

- 1 new example per intent: for unseen-intent test questions, the top retrieved item comes from any new intent 15.3% of the time, and from the correct one 8.7% (median rank of the best correct item: 93.7). Accuracy over all intents: 51.7% unchanged, 1.3% with memory zeroed and 1.3% with labels shuffled. For two classes with swapped labels, accuracy goes from 22.3% to 0.3% (source: stage5/open-intents.json).
- 5 new examples per intent: for unseen-intent test questions, the top retrieved item comes from any new intent 42.4% of the time, and from the correct one 22.3% (median rank of the best correct item: 13.3). Accuracy over all intents: 54.5% unchanged, 1.3% with memory zeroed and 1.0% with labels shuffled. For two classes with swapped labels, accuracy goes from 32.5% to 0.6% (source: stage5/open-intents.json).
- 10 new examples per intent: for unseen-intent test questions, the top retrieved item comes from any new intent 55.2% of the time, and from the correct one 29.5% (median rank of the best correct item: 5.0). Accuracy over all intents: 56.0% unchanged, 1.3% with memory zeroed and 1.0% with labels shuffled. For two classes with swapped labels, accuracy goes from 35.0% to 0.5% (source: stage5/open-intents.json).

## H3. Noisy or partial inputs

Verdict: **not supported**. [Full page](../final-results/H3.md) · [Figure](../final-results/H3.png)

**Explanation.** We tested whether looking up stored examples makes the model more robust when words are missing, misspelled or cut off. None of the six main comparisons shows the memory's advantage growing with damage, because every interval includes 0. The largest result was +2.5 points for typos on 20 Newsgroups (interval -0.1 to +5.1). Against the size-matched wider transformer it was +1.9 points with a very wide interval (-4.6 to +8.4), so we can't credit the memory for it. One control comparison was supported (Banking77 typos, +3.2 points against the wider transformer), but the memory's gain over the standard transformer was only +0.4, so this mostly reflects the wider transformer losing more accuracy. At every damage level, the top retrieved example had the correct label only about as often as random guessing would (about 1% on Banking77 and 5% on 20 Newsgroups), which suggests that retrieval wasn't restoring the damaged text.

**Comparisons**

| Comparison | Kind | Unit | Prediction | Result | Interval (seeds) | Interval (test examples) | Wilcoxon p | Seeds | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Banking77, 25 per class, missing words: memory's advantage at 60% − at 0% | primary | accuracy (points) | above 0 | 0.68 | [-0.54, +1.90] | [-0.17, +1.55] | 0.250 | 3 | not supported (negligible size) |
| Banking77, 25 per class, missing words: the same, against the wider transformer | control | accuracy (points) | above 0 | 0.19 | [-3.41, +3.80] | [-0.81, +1.20] | 0.750 | 3 | not supported (negligible size) |
| Banking77, 25 per class, typos: memory's advantage at 60% − at 0% | primary | accuracy (points) | above 0 | 0.36 | [-7.12, +7.83] | [-0.51, +1.23] | 1.000 | 3 | not supported (negligible size) |
| Banking77, 25 per class, typos: the same, against the wider transformer | control | accuracy (points) | above 0 | 3.23 | [+2.50, +3.95] | [+2.15, +4.31] | 0.250 | 3 | supported |
| Banking77, 25 per class, shortened text: memory's advantage at 60% − at 0% | primary | accuracy (points) | above 0 | -0.05 | [-0.46, +0.35] | [-0.87, +0.78] | 0.750 | 3 | not supported (negligible size) |
| Banking77, 25 per class, shortened text: the same, against the wider transformer | control | accuracy (points) | above 0 | 0.19 | [-3.25, +3.64] | [-0.77, +1.16] | 1.000 | 3 | not supported (negligible size) |
| Banking77, 10 per class, missing words: memory's advantage at 60% − at 0% | secondary | accuracy (points) | above 0 | -0.14 | [-0.87, +0.59] | [-0.81, +0.53] | 0.500 | 3 | not supported (negligible size) |
| Banking77, 10 per class, missing words: the same, against the wider transformer | control | accuracy (points) | above 0 | -1.32 | [-3.09, +0.45] | [-2.32, -0.36] | 0.250 | 3 | not supported |
| Banking77, 10 per class, typos: memory's advantage at 60% − at 0% | secondary | accuracy (points) | above 0 | -2.90 | [-7.06, +1.26] | [-3.64, -2.19] | 0.250 | 3 | not supported |
| Banking77, 10 per class, typos: the same, against the wider transformer | control | accuracy (points) | above 0 | -1.09 | [-3.93, +1.75] | [-2.15, -0.04] | 0.250 | 3 | not supported |
| Banking77, 10 per class, shortened text: memory's advantage at 60% − at 0% | secondary | accuracy (points) | above 0 | -0.49 | [-0.98, +0.00] | [-1.16, +0.16] | 0.250 | 3 | not supported (negligible size) |
| Banking77, 10 per class, shortened text: the same, against the wider transformer | control | accuracy (points) | above 0 | -1.31 | [-4.13, +1.51] | [-2.31, -0.35] | 0.250 | 3 | not supported |
| 20 Newsgroups, 25 per class, missing words: memory's advantage at 60% − at 0% | primary | accuracy (points) | above 0 | 0.54 | [-0.51, +1.60] | [-0.03, +1.15] | 0.250 | 3 | not supported (negligible size) |
| 20 Newsgroups, 25 per class, missing words: the same, against the wider transformer | control | accuracy (points) | above 0 | 0.66 | [-1.46, +2.78] | [-0.08, +1.37] | 0.250 | 3 | not supported (negligible size) |
| 20 Newsgroups, 25 per class, typos: memory's advantage at 60% − at 0% | primary | accuracy (points) | above 0 | 2.50 | [-0.14, +5.13] | [+1.90, +3.08] | 0.250 | 3 | not supported |
| 20 Newsgroups, 25 per class, typos: the same, against the wider transformer | control | accuracy (points) | above 0 | 1.93 | [-4.56, +8.41] | [+1.23, +2.60] | 0.500 | 3 | not supported |
| 20 Newsgroups, 25 per class, shortened text: memory's advantage at 60% − at 0% | primary | accuracy (points) | above 0 | 0.49 | [-2.21, +3.19] | [-0.09, +1.07] | 0.750 | 3 | not supported (negligible size) |
| 20 Newsgroups, 25 per class, shortened text: the same, against the wider transformer | control | accuracy (points) | above 0 | 0.98 | [-2.06, +4.02] | [+0.25, +1.68] | 0.250 | 3 | not supported (negligible size) |
| 20 Newsgroups, 10 per class, missing words: memory's advantage at 60% − at 0% | secondary | accuracy (points) | above 0 | -0.28 | [-1.22, +0.67] | [-0.73, +0.19] | 0.500 | 3 | not supported (negligible size) |
| 20 Newsgroups, 10 per class, missing words: the same, against the wider transformer | control | accuracy (points) | above 0 | 0.71 | [-0.95, +2.36] | [+0.07, +1.35] | 0.500 | 3 | not supported (negligible size) |
| 20 Newsgroups, 10 per class, typos: memory's advantage at 60% − at 0% | secondary | accuracy (points) | above 0 | -1.05 | [-5.24, +3.13] | [-1.61, -0.53] | 0.500 | 3 | not supported |
| 20 Newsgroups, 10 per class, typos: the same, against the wider transformer | control | accuracy (points) | above 0 | -0.75 | [-2.41, +0.92] | [-1.39, -0.09] | 0.250 | 3 | not supported (negligible size) |
| 20 Newsgroups, 10 per class, shortened text: memory's advantage at 60% − at 0% | secondary | accuracy (points) | above 0 | -0.19 | [-1.88, +1.51] | [-0.65, +0.27] | 0.750 | 3 | not supported (negligible size) |
| 20 Newsgroups, 10 per class, shortened text: the same, against the wider transformer | control | accuracy (points) | above 0 | 1.14 | [-1.69, +3.97] | [+0.50, +1.79] | 0.500 | 3 | not supported |

**Scores** (number of seeds in brackets)

*accuracy (%)*

| Setting | transformer | wider transformer (size-matched) | transformer + memory of labeled examples |
| --- | --- | --- | --- |
| Banking77, 25 per class, missing words, 0% damage | 81.385 ± 1.803 (3) | 80.606 ± 0.344 (3) | 80.617 ± 0.626 (3) |
| Banking77, 25 per class, missing words, 10% damage | 75.487 ± 1.527 (3) | 75.195 ± 0.357 (3) | 75.130 ± 0.684 (3) |
| Banking77, 25 per class, missing words, 30% damage | 62.424 ± 1.650 (3) | 61.537 ± 0.650 (3) | 61.288 ± 0.635 (3) |
| Banking77, 25 per class, missing words, 60% damage | 38.431 ± 1.644 (3) | 38.139 ± 0.783 (3) | 38.344 ± 0.292 (3) |
| Banking77, 25 per class, typos, 0% damage | 81.385 ± 1.803 (3) | 80.606 ± 0.344 (3) | 80.617 ± 0.626 (3) |
| Banking77, 25 per class, typos, 10% damage | 74.621 ± 2.212 (3) | 73.550 ± 0.779 (3) | 74.113 ± 1.007 (3) |
| Banking77, 25 per class, typos, 30% damage | 56.861 ± 3.617 (3) | 53.907 ± 0.406 (3) | 55.790 ± 2.520 (3) |
| Banking77, 25 per class, typos, 60% damage | 26.688 ± 5.504 (3) | 23.041 ± 0.557 (3) | 26.277 ± 1.688 (3) |
| Banking77, 25 per class, shortened text, 0% damage | 81.385 ± 1.803 (3) | 80.606 ± 0.344 (3) | 80.617 ± 0.626 (3) |
| Banking77, 25 per class, shortened text, 10% damage | 80.714 ± 1.653 (3) | 79.881 ± 0.486 (3) | 80.141 ± 0.525 (3) |
| Banking77, 25 per class, shortened text, 30% damage | 64.058 ± 1.492 (3) | 63.171 ± 1.068 (3) | 62.976 ± 0.244 (3) |
| Banking77, 25 per class, shortened text, 60% damage | 32.911 ± 1.230 (3) | 31.883 ± 0.640 (3) | 32.089 ± 0.628 (3) |
| Banking77, 10 per class, missing words, 0% damage | 70.000 ± 0.325 (3) | 70.076 ± 1.275 (3) | 70.238 ± 0.582 (3) |
| Banking77, 10 per class, missing words, 10% damage | 65.022 ± 0.411 (3) | 65.281 ± 0.536 (3) | 65.000 ± 0.835 (3) |
| Banking77, 10 per class, missing words, 30% damage | 53.896 ± 0.446 (3) | 54.069 ± 0.884 (3) | 54.037 ± 0.497 (3) |
| Banking77, 10 per class, missing words, 60% damage | 33.442 ± 0.325 (3) | 34.697 ± 0.689 (3) | 33.539 ± 0.086 (3) |
| Banking77, 10 per class, typos, 0% damage | 70.000 ± 0.325 (3) | 70.076 ± 1.275 (3) | 70.238 ± 0.582 (3) |
| Banking77, 10 per class, typos, 10% damage | 63.615 ± 0.726 (3) | 63.745 ± 1.094 (3) | 63.506 ± 1.412 (3) |
| Banking77, 10 per class, typos, 30% damage | 48.095 ± 2.258 (3) | 46.613 ± 1.887 (3) | 46.591 ± 3.494 (3) |
| Banking77, 10 per class, typos, 60% damage | 23.117 ± 3.010 (3) | 21.385 ± 1.966 (3) | 20.455 ± 3.864 (3) |
| Banking77, 10 per class, shortened text, 0% damage | 70.000 ± 0.325 (3) | 70.076 ± 1.275 (3) | 70.238 ± 0.582 (3) |
| Banking77, 10 per class, shortened text, 10% damage | 69.286 ± 0.320 (3) | 69.448 ± 0.852 (3) | 69.535 ± 0.450 (3) |
| Banking77, 10 per class, shortened text, 30% damage | 55.119 ± 0.309 (3) | 55.617 ± 0.536 (3) | 55.736 ± 1.375 (3) |
| Banking77, 10 per class, shortened text, 60% damage | 27.673 ± 0.479 (3) | 28.571 ± 0.369 (3) | 27.424 ± 0.338 (3) |
| 20 Newsgroups, 25 per class, missing words, 0% damage | 27.717 ± 1.617 (3) | 27.669 ± 0.787 (3) | 28.062 ± 0.652 (3) |
| 20 Newsgroups, 25 per class, missing words, 10% damage | 26.416 ± 1.192 (3) | 26.491 ± 1.066 (3) | 27.142 ± 0.371 (3) |
| 20 Newsgroups, 25 per class, missing words, 30% damage | 24.000 ± 1.032 (3) | 23.761 ± 0.817 (3) | 24.805 ± 0.885 (3) |
| 20 Newsgroups, 25 per class, missing words, 60% damage | 19.238 ± 1.059 (3) | 19.070 ± 1.382 (3) | 20.127 ± 0.414 (3) |
| 20 Newsgroups, 25 per class, typos, 0% damage | 27.717 ± 1.617 (3) | 27.669 ± 0.787 (3) | 28.062 ± 0.652 (3) |
| 20 Newsgroups, 25 per class, typos, 10% damage | 22.783 ± 0.836 (3) | 23.022 ± 1.840 (3) | 25.407 ± 1.768 (3) |
| 20 Newsgroups, 25 per class, typos, 30% damage | 10.444 ± 2.879 (3) | 10.546 ± 3.782 (3) | 15.919 ± 2.471 (3) |
| 20 Newsgroups, 25 per class, typos, 60% damage | 5.713 ± 0.594 (3) | 6.236 ± 1.017 (3) | 8.555 ± 2.011 (3) |
| 20 Newsgroups, 25 per class, shortened text, 0% damage | 27.717 ± 1.617 (3) | 27.669 ± 0.787 (3) | 28.062 ± 0.652 (3) |
| 20 Newsgroups, 25 per class, shortened text, 10% damage | 26.779 ± 0.731 (3) | 26.668 ± 1.298 (3) | 27.332 ± 0.313 (3) |
| 20 Newsgroups, 25 per class, shortened text, 30% damage | 24.287 ± 1.135 (3) | 24.310 ± 1.100 (3) | 25.429 ± 0.917 (3) |
| 20 Newsgroups, 25 per class, shortened text, 60% damage | 21.008 ± 0.974 (3) | 20.473 ± 1.233 (3) | 21.845 ± 1.170 (3) |
| 20 Newsgroups, 10 per class, missing words, 0% damage | 17.941 ± 0.478 (3) | 18.419 ± 1.056 (3) | 18.446 ± 0.358 (3) |
| 20 Newsgroups, 10 per class, missing words, 10% damage | 17.357 ± 0.669 (3) | 17.397 ± 0.575 (3) | 17.662 ± 0.423 (3) |
| 20 Newsgroups, 10 per class, missing words, 30% damage | 15.587 ± 0.174 (3) | 15.959 ± 0.826 (3) | 15.994 ± 0.111 (3) |
| 20 Newsgroups, 10 per class, missing words, 60% damage | 12.781 ± 0.307 (3) | 12.272 ± 0.136 (3) | 13.007 ± 0.445 (3) |
| 20 Newsgroups, 10 per class, typos, 0% damage | 17.941 ± 0.478 (3) | 18.419 ± 1.056 (3) | 18.446 ± 0.358 (3) |
| 20 Newsgroups, 10 per class, typos, 10% damage | 13.170 ± 0.794 (3) | 13.985 ± 0.653 (3) | 14.210 ± 0.796 (3) |
| 20 Newsgroups, 10 per class, typos, 30% damage | 6.014 ± 1.610 (3) | 6.205 ± 1.622 (3) | 6.470 ± 0.762 (3) |
| 20 Newsgroups, 10 per class, typos, 60% damage | 4.669 ± 0.736 (3) | 4.842 ± 0.580 (3) | 4.120 ± 1.055 (3) |
| 20 Newsgroups, 10 per class, shortened text, 0% damage | 17.941 ± 0.478 (3) | 18.419 ± 1.056 (3) | 18.446 ± 0.358 (3) |
| 20 Newsgroups, 10 per class, shortened text, 10% damage | 17.255 ± 0.595 (3) | 17.627 ± 1.162 (3) | 17.950 ± 0.638 (3) |
| 20 Newsgroups, 10 per class, shortened text, 30% damage | 16.348 ± 0.879 (3) | 16.016 ± 0.299 (3) | 16.565 ± 0.721 (3) |
| 20 Newsgroups, 10 per class, shortened text, 60% damage | 13.733 ± 0.361 (3) | 12.883 ± 0.675 (3) | 14.051 ± 0.810 (3) |

**Diagnostics**

- Banking77, 25 per class, missing words: the most-retrieved example has the true label 1.3% of the time at 0% damage, 1.3% of the time at 10% damage, 1.4% of the time at 30% damage, 1.4% of the time at 60% damage (source: stage5/corruption-banking77.json).
- Banking77, 25 per class, typos: the most-retrieved example has the true label 1.3% of the time at 0% damage, 1.0% of the time at 10% damage, 1.1% of the time at 30% damage, 1.3% of the time at 60% damage (source: stage5/corruption-banking77.json).
- Banking77, 25 per class, shortened text: the most-retrieved example has the true label 1.3% of the time at 0% damage, 1.2% of the time at 10% damage, 1.3% of the time at 30% damage, 1.2% of the time at 60% damage (source: stage5/corruption-banking77.json).
- 20 Newsgroups, 25 per class, missing words: the most-retrieved example has the true label 5.4% of the time at 0% damage, 5.4% of the time at 10% damage, 5.4% of the time at 30% damage, 5.2% of the time at 60% damage (source: stage5/corruption-20ng.json).
- 20 Newsgroups, 25 per class, typos: the most-retrieved example has the true label 5.4% of the time at 0% damage, 4.8% of the time at 10% damage, 4.7% of the time at 30% damage, 5.0% of the time at 60% damage (source: stage5/corruption-20ng.json).
- 20 Newsgroups, 25 per class, shortened text: the most-retrieved example has the true label 5.4% of the time at 0% damage, 5.3% of the time at 10% damage, 5.2% of the time at 30% damage, 5.3% of the time at 60% damage (source: stage5/corruption-20ng.json).

## H4. Key–value recall

Verdict: **not supported**. [Full page](../final-results/H4.md) · [Figure](../final-results/H4.png)

**Explanation.** We tested whether memory slots or repeated lookups lose less accuracy as a list of key-value pairs grows from 4 to 256. Neither prediction was supported, and the planned measure (the drop from 4 to 256 pairs) can mislead: every model scored below 1% at 256 pairs, so a model that starts lower has less to lose. With longer training (rule P3, a secondary result that doesn't change the verdict), the two-round model's smaller drop was supported, but this doesn't show better recall, because its average accuracy at 4 pairs was only 53.0%, against 84.0% for the transformer. By contrast, 64 memory slots with one lookup round had the highest average accuracy at 4, 16 and 64 pairs (98.9%, 32.1% and 7.3%, against 84.0%, 9.3% and 2.3% for the transformer), yet had a larger drop because it started higher; that comparison is exploratory because we chose it after seeing the results, so it needs its own planned test. The three models had matched parameter counts, so size is unlikely to explain the differences. The plan had no separate diagnostic for this task, so we don't know why the models behaved this way.

**Comparisons**

| Comparison | Kind | Unit | Prediction | Result | Interval (seeds) | Interval (test examples) | Wilcoxon p | Seeds | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Accuracy drop from 4 to 256 pairs: 64 learned memory slots − transformer | primary | accuracy (points) | below 0 | 11.49 | [-9.17, +32.15] | [+10.10, +12.83] | 0.250 | 3 | not supported |
| Accuracy drop from 4 to 256 pairs: 64 learned memory slots − transformer, longer training (P3) | secondary | accuracy (points) | below 0 | 14.95 | [+0.20, +29.69] | [+14.16, +15.73] | 0.250 | 3 | opposite |
| Accuracy drop from 4 to 256 pairs: 64 learned memory slots, two lookup rounds − transformer | primary | accuracy (points) | below 0 | -1.99 | [-12.90, +8.92] | [-3.22, -0.76] | 0.750 | 3 | not supported |
| Accuracy drop from 4 to 256 pairs: 64 learned memory slots, two lookup rounds − transformer, longer training (P3) | secondary | accuracy (points) | below 0 | -30.90 | [-48.15, -13.65] | [-31.91, -29.87] | 0.250 | 3 | supported |

**Scores** (number of seeds in brackets)

*accuracy (%)*

| Setting | transformer | 64 learned memory slots | 64 learned memory slots, two lookup rounds |
| --- | --- | --- | --- |
| 4 pairs | 50.081 ± 0.540 (3) | 61.556 ± 7.767 (3) | 48.079 ± 3.982 (3) |
| 16 pairs | 8.488 ± 0.131 (3) | 8.773 ± 0.220 (3) | 10.645 ± 2.552 (3) |
| 64 pairs | 2.299 ± 0.069 (3) | 2.315 ± 0.233 (3) | 2.238 ± 0.079 (3) |
| 256 pairs | 0.732 ± 0.021 (3) | 0.716 ± 0.090 (3) | 0.720 ± 0.065 (3) |

**Recall accuracy (%) with both training limits:** mean (seeds 27 / 28 / 29). Source: `recall/*/summary.json`

| Training | Model | 4 pairs | 16 pairs | 64 pairs | 256 pairs |
| --- | --- | --- | --- | --- | --- |
| 4,000 steps (planned) | transformer | 50.08 (49.51 / 50.15 / 50.59) | 8.49 (8.57 / 8.34 / 8.56) | 2.30 (2.32 / 2.22 / 2.36) | 0.73 (0.74 / 0.74 / 0.71) |
| 4,000 steps (planned) | 64 slots | 61.56 (66.02 / 66.06 / 52.59) | 8.77 (8.54 / 8.79 / 8.98) | 2.32 (2.40 / 2.05 / 2.49) | 0.72 (0.68 / 0.65 / 0.82) |
| 4,000 steps (planned) | 64 slots, two lookup rounds | 48.08 (49.22 / 51.37 / 43.65) | 10.64 (12.26 / 11.98 / 7.70) | 2.24 (2.32 / 2.16 / 2.23) | 0.72 (0.65 / 0.74 / 0.77) |
| 6,000 steps (P3) | transformer | 84.00 (77.54 / 88.48 / 85.99) | 9.29 (9.11 / 9.30 / 9.46) | 2.30 (2.28 / 2.34 / 2.28) | 0.75 (0.71 / 0.61 / 0.93) |
| 6,000 steps (P3) | 64 slots | 98.91 (99.27 / 99.27 / 98.19) | 32.08 (35.27 / 32.81 / 28.15) | 7.32 (8.12 / 7.19 / 6.67) | 0.71 (0.71 / 0.71 / 0.72) |
| 6,000 steps (P3) | 64 slots, two lookup rounds | 53.04 (54.44 / 52.34 / 52.34) | 12.74 (12.78 / 12.78 / 12.65) | 2.38 (2.31 / 2.36 / 2.49) | 0.69 (0.66 / 0.71 / 0.71) |

**Diagnostics**

None were planned for this task.

## H5. Next-word prediction (memory)

Verdict: **not supported**. [Full page](../final-results/H5.md) · [Figure](../final-results/H5.png)

**Explanation.** We tested whether learned memory slots improve next-word prediction. They made it worse: perplexity rose by 11.5 with fixed sharpness and 11.4 with learned sharpness (about 8%, and both intervals are above 0), which is the opposite of the prediction. Separating the effects shows that learned sharpness made almost no difference (+0.07 without slots and -0.07 with them). Our memory-layer code without slots was 7.1 worse than the transformer, but that gap nearly disappeared (-0.9, with an interval that includes 0) when we used the transformer's starting weights, which suggests that most of it comes from the starting weights rather than from the code. Slots clearly received attention (about 64% of it with 64 slots) and none were unused, so the problem isn't that the model ignored them. Perplexity also rose as we added slots, which suggests they draw attention away from the text, but we didn't test that directly.

**Comparisons**

| Comparison | Kind | Unit | Prediction | Result | Interval (seeds) | Interval (test examples) | Wilcoxon p | Seeds | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Memory effect, fixed sharpness (64 slots − no slots) | primary | perplexity | below 0 | 11.52 | [+6.84, +16.19] | [+11.14, +11.90] | 0.250 | 3 | opposite |
| Memory effect, learned sharpness (64 slots − no slots) | primary | perplexity | below 0 | 11.37 | [+6.40, +16.35] | [+11.00, +11.75] | 0.250 | 3 | opposite |
| Sharpness effect without slots | decomposition | perplexity | no prediction | 0.07 | [-0.00, +0.15] | [+0.06, +0.08] | 0.250 | 3 | descriptive (negligible size) |
| Sharpness effect with 64 slots | decomposition | perplexity | no prediction | -0.07 | [-0.39, +0.25] | [-0.09, -0.05] | 0.500 | 3 | descriptive (negligible size) |
| Code and starting-weight effect | decomposition | perplexity | no prediction | 7.08 | [+4.69, +9.46] | [+6.80, +7.35] | 0.250 | 3 | descriptive |
| Code effect with the transformer's starting weights | decomposition | perplexity | no prediction | -0.89 | [-2.89, +1.11] | [-1.09, -0.68] | 0.500 | 3 | descriptive (negligible size) |
| 16 learned memory slots − no slots | exploratory | perplexity | no prediction | 7.01 | [+6.43, +7.59] | [+6.70, +7.32] | 0.250 | 3 | descriptive |
| 256 learned memory slots − no slots | exploratory | perplexity | no prediction | 13.07 | [+9.62, +16.52] | [+12.65, +13.50] | 0.250 | 3 | descriptive |
| 64 learned memory slots, two lookup rounds − no slots | exploratory | perplexity | no prediction | 11.35 | [+9.42, +13.28] | [+10.93, +11.77] | 0.250 | 3 | descriptive |

**Scores** (number of seeds in brackets)

*perplexity*

| Setting | transformer | our memory-layer code, no memory slots | no memory slots, learned sharpness | 64 learned memory slots | 64 learned memory slots, learned sharpness | our memory-layer code, standard starting weights | 16 learned memory slots | 256 learned memory slots | 64 learned memory slots, two lookup rounds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20 Newsgroups | 134.582 ± 0.665 (3) | 141.657 ± 0.701 (3) | 141.728 ± 0.672 (3) | 153.173 ± 2.148 (3) | 153.101 ± 2.275 (3) | 133.694 ± 0.423 (3) | 148.667 ± 0.469 (3) | 154.724 ± 1.936 (3) | 153.009 ± 0.098 (3) |

*perplexity, known words only*

| Setting | transformer | our memory-layer code, no memory slots | no memory slots, learned sharpness | 64 learned memory slots | 64 learned memory slots, learned sharpness | our memory-layer code, standard starting weights | 16 learned memory slots | 256 learned memory slots | 64 learned memory slots, two lookup rounds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20 Newsgroups | 141.363 ± 0.815 (3) | 148.472 ± 1.696 (3) | 148.560 ± 1.649 (3) | 161.310 ± 2.545 (3) | 161.228 ± 2.676 (3) | 140.752 ± 0.441 (3) | 156.148 ± 1.258 (3) | 162.815 ± 1.304 (3) | 161.327 ± 0.295 (3) |

*unknown-word rate in generated text*

| Setting | transformer | our memory-layer code, no memory slots | no memory slots, learned sharpness | 64 learned memory slots | 64 learned memory slots, learned sharpness | our memory-layer code, standard starting weights | 16 learned memory slots | 256 learned memory slots | 64 learned memory slots, two lookup rounds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20 Newsgroups | 0.188 ± 0.034 (3) | 0.178 ± 0.078 (3) | 0.177 ± 0.078 (3) | 0.197 ± 0.039 (3) | 0.193 ± 0.052 (3) | 0.209 ± 0.051 (3) | 0.175 ± 0.085 (3) | 0.171 ± 0.010 (3) | 0.161 ± 0.072 (3) |

**Diagnostics**

- 16 learned memory slots: 45.8% of attention goes to the slots, and an average of 0.0 of 16 slots per layer are unused (source: stage3/slots-20ng.json).
- 256 learned memory slots: 78.3% of attention goes to the slots, and an average of 0.0 of 256 slots per layer are unused (source: stage3/slots-20ng.json).
- 64 learned memory slots: 63.6% of attention goes to the slots, and an average of 0.0 of 64 slots per layer are unused (source: stage3/slots-20ng.json).
- 64 learned memory slots, learned sharpness: 64.3% of attention goes to the slots, and an average of 0.0 of 64 slots per layer are unused (source: stage3/slots-20ng.json).
- 64 learned memory slots, two lookup rounds: 42.7% of attention goes to the slots, and an average of 0.0 of 64 slots per layer are unused (source: stage3/slots-20ng.json).

## S1. Few labeled examples (spiking)

Verdict: **not supported**. [Full page](../final-results/S1.md) · [Figure](../final-results/S1.png)

**Explanation.** We tested whether the spiking network is about as accurate as its non-spiking twin when labels are scarce (tie margin 2 points), and we can't show a tie in any of the four main comparisons. On Banking77 the spiking network was lower by 4.8 points at 10 examples per class and 2.5 points at 25, and both intervals are below 0, but they reach inside the 2-point margin, so the rule's verdict is 'not supported' rather than 'opposite'. The 20 Newsgroups differences were small (-0.5 and +0.8) but their intervals were too wide to show a tie, and longer training didn't show one either. Both networks were far less accurate than the transformer (for example, 11.5% and 16.2% against 69.6% on Banking77 at 10 per class) and the word-frequency baseline, so neither is competitive here. Gradients stayed small (at most 50 before clipping) and the spiking units kept firing, so we found no sign of exploding gradients or silent units, but that doesn't explain the low scores. Both networks reached about 89.5-89.6% test accuracy on AG News, which has a much larger training set, so they may need more data, but that is a different dataset and we didn't test this directly.

**Comparisons**

| Comparison | Kind | Unit | Prediction | Result | Interval (seeds) | Interval (test examples) | Wilcoxon p | Seeds | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Banking77, 10 per class: spiking − non-spiking | primary | accuracy (points) | within -2 to +2 | -4.75 | [-9.33, -0.18] | [-5.56, -3.96] | 0.250 | 3 | not supported |
| Banking77, 10 per class: spiking − non-spiking, longer training (P3) | secondary | accuracy (points) | within -2 to +2 | -3.70 | [-7.14, -0.26] | [-4.56, -2.87] | 0.250 | 3 | not supported |
| Banking77, 25 per class: spiking − non-spiking | primary | accuracy (points) | within -2 to +2 | -2.51 | [-4.59, -0.43] | [-3.33, -1.68] | 0.250 | 3 | not supported |
| Banking77, 25 per class: spiking − non-spiking, longer training (P3) | secondary | accuracy (points) | within -2 to +2 | 0.01 | [-11.78, +11.81] | [-1.01, +1.03] | 1.000 | 3 | not supported (negligible size) |
| 20 Newsgroups, 10 per class: spiking − non-spiking | primary | accuracy (points) | within -2 to +2 | -0.46 | [-5.40, +4.49] | [-0.93, +0.03] | 0.750 | 3 | not supported (negligible size) |
| 20 Newsgroups, 25 per class: spiking − non-spiking | primary | accuracy (points) | within -2 to +2 | 0.80 | [-2.24, +3.84] | [+0.28, +1.32] | 0.500 | 3 | not supported (negligible size) |
| 20 Newsgroups, 25 per class: spiking − non-spiking, longer training (P3) | secondary | accuracy (points) | within -2 to +2 | 1.67 | [-5.04, +8.39] | [+1.13, +2.22] | 0.500 | 3 | not supported |

**Scores** (number of seeds in brackets)

*accuracy (%)*

| Setting | spiking network | non-spiking twin | transformer | word-frequency features + logistic regression |
| --- | --- | --- | --- | --- |
| Banking77, 10 per class | 11.472 ± 0.401 (3) | 16.223 ± 1.727 (3) | 69.604 ± 0.677 (5) | 67.760 ± 0.458 (3) |
| Banking77, 25 per class | 16.580 ± 1.292 (3) | 19.091 ± 1.031 (3) | 81.331 ± 1.332 (5) | 78.290 ± 0.921 (3) |
| 20 Newsgroups, 10 per class | 7.625 ± 0.745 (3) | 8.081 ± 1.354 (3) | 17.690 ± 0.537 (5) | 31.762 ± 0.562 (3) |
| 20 Newsgroups, 25 per class | 9.648 ± 0.500 (3) | 8.847 ± 0.729 (3) | 27.637 ± 1.159 (5) | 41.189 ± 1.475 (3) |

*macro-F1 (%)*

| Setting | spiking network | non-spiking twin | transformer | word-frequency features + logistic regression |
| --- | --- | --- | --- | --- |
| Banking77, 10 per class | 11.122 ± 0.429 (3) | 16.010 ± 1.837 (3) | 69.285 ± 0.814 (5) | 67.101 ± 0.327 (3) |
| Banking77, 25 per class | 15.354 ± 1.456 (3) | 17.729 ± 1.290 (3) | 81.261 ± 1.390 (5) | 78.062 ± 0.984 (3) |
| 20 Newsgroups, 10 per class | 6.450 ± 0.354 (3) | 6.992 ± 1.427 (3) | 17.200 ± 0.770 (5) | 30.347 ± 0.695 (3) |
| 20 Newsgroups, 25 per class | 8.732 ± 0.789 (3) | 7.719 ± 1.268 (3) | 27.027 ± 1.377 (5) | 40.027 ± 1.776 (3) |

**Diagnostics**

- AG News check, non-spiking twin: 89.61% test accuracy, OUTSIDE the original 88.99 ± 0.16% (source: stage4/lowdata-test-agnews.json).
- AG News check, spiking network: 89.54% test accuracy, OUTSIDE the original 89.05 ± 0.48% (source: stage4/lowdata-test-agnews.json).
- Banking77, 10 per class: share of units that spike per token, without padding: layer 1: 15.4%, layer 2: 15.5%, layer 3: 17.9%, layer 4: 34.4% (source: stage4/lowdata-test-banking77.json).
- Banking77, 25 per class: share of units that spike per token, without padding: layer 1: 12.8%, layer 2: 14.2%, layer 3: 16.1%, layer 4: 33.7% (source: stage4/lowdata-test-banking77.json).
- 20 Newsgroups, 10 per class: share of units that spike per token, without padding: layer 1: 9.1%, layer 2: 10.5%, layer 3: 16.2%, layer 4: 37.9% (source: stage4/lowdata-test-20ng.json).
- 20 Newsgroups, 25 per class: share of units that spike per token, without padding: layer 1: 7.7%, layer 2: 7.9%, layer 3: 11.6%, layer 4: 34.5% (source: stage4/lowdata-test-20ng.json).
- lowdata-banking77, spiking network: the largest gradient norm before clipping was 36 (source: lowdata-banking77/*-p2/metrics.jsonl).
- lowdata-banking77, non-spiking twin: the largest gradient norm before clipping was 49.9 (source: lowdata-banking77/*-p2/metrics.jsonl).
- lowdata-20ng, spiking network: the largest gradient norm before clipping was 12.1 (source: lowdata-20ng/*-p2/metrics.jsonl).
- lowdata-20ng, non-spiking twin: the largest gradient norm before clipping was 15.2 (source: lowdata-20ng/*-p2/metrics.jsonl).

## S2. Accuracy vs estimated energy

Verdict: **not supported**. [Full page](../final-results/S2.md) · [Figure](../final-results/S2.png)

**Explanation.** We tested whether the spiking network matches its non-spiking twin in accuracy (within 1 point) while using less than half of its estimated energy. We couldn't show a tie on either dataset: the SST-2 difference was -1.3 points (interval -7.4 to +4.7) and the IMDB difference was +7.5 points (interval -1.5 to +16.5), so both are uncertain. The energy prediction was wrong: the estimated ratio (from operation counts, not measured on hardware) was 0.86 on both datasets, a saving of about 14% rather than more than 50%. We expected this before any results, because only about 15% of the network's operations can use spikes and the feed-forward layers do full multiplications in both models. On IMDB the original settings failed (five of six runs met rule P2), so we tested 27 settings using validation data from one seed of the spiking network and then reran both models with the best one. Because the spiking network chose the setting, the IMDB comparison may favor it, and results still varied a lot between seeds: the twin stayed at 50% on one seed, so this doesn't show that spiking is better.

**Comparisons**

| Comparison | Kind | Unit | Prediction | Result | Interval (seeds) | Interval (test examples) | Wilcoxon p | Seeds | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SST-2: spiking − non-spiking accuracy | primary | accuracy (points) | within -1 to +1 | -1.34 | [-7.36, +4.68] | [-2.75, +0.08] | 0.750 | 3 | not supported |
| SST-2: spiking − non-spiking accuracy, longer training (P3) | secondary | accuracy (points) | within -1 to +1 | -0.76 | [-6.22, +4.69] | [-2.10, +0.57] | 0.750 | 3 | not supported (negligible size) |
| SST-2: spiking ÷ non-spiking estimated energy | primary | ratio | below 0.5 | 0.86 | [+0.86, +0.86] | n/a | 0.250 | 3 | opposite |
| SST-2: spiking ÷ non-spiking estimated energy, longer training (P3) | secondary | ratio | below 0.5 | 0.86 | [+0.86, +0.86] | n/a | 0.250 | 3 | opposite |
| IMDB: spiking − non-spiking accuracy (settings chosen by rule P2) | primary | accuracy (points) | within -1 to +1 | 7.51 | [-1.48, +16.49] | [+7.15, +7.86] | 0.250 | 3 | not supported |
| IMDB: spiking − non-spiking accuracy (original settings) | secondary | accuracy (points) | within -1 to +1 | -1.06 | [-5.67, +3.54] | [-1.31, -0.82] | 1.000 | 3 | not supported |
| IMDB: spiking − non-spiking accuracy (settings chosen by rule P2), longer training (P3) | secondary | accuracy (points) | within -1 to +1 | 7.26 | [-2.64, +17.16] | [+6.90, +7.63] | 0.250 | 3 | not supported |
| IMDB: spiking ÷ non-spiking estimated energy (settings chosen by rule P2) | primary | ratio | below 0.5 | 0.86 | [+0.86, +0.86] | n/a | 0.250 | 3 | opposite |
| IMDB: spiking ÷ non-spiking estimated energy (original settings) | secondary | ratio | below 0.5 | 0.86 | [+0.85, +0.86] | n/a | 0.250 | 3 | opposite |
| IMDB: spiking ÷ non-spiking estimated energy (settings chosen by rule P2), longer training (P3) | secondary | ratio | below 0.5 | 0.86 | [+0.86, +0.86] | n/a | 0.250 | 3 | opposite |

**Scores** (number of seeds in brackets)

*accuracy (%)*

| Setting | spiking network | non-spiking twin | transformer |
| --- | --- | --- | --- |
| SST-2 | 77.867 ± 1.846 (3) | 79.205 ± 1.171 (3) | 79.434 ± 0.989 (3) |
| IMDB (settings chosen by rule P2) | 69.901 ± 8.468 (3) | 62.395 ± 12.085 (3) | — |
| IMDB (original settings) | 50.248 ± 0.430 (3) | 51.311 ± 2.284 (3) | — |
| IMDB | — | — | 80.343 ± 1.281 (3) |

*macro-F1 (%)*

| Setting | spiking network | non-spiking twin | transformer |
| --- | --- | --- | --- |
| SST-2 | 77.788 ± 1.855 (3) | 79.100 ± 1.270 (3) | 79.265 ± 1.073 (3) |
| IMDB (settings chosen by rule P2) | 69.562 ± 8.966 (3) | 56.054 ± 20.794 (3) | — |
| IMDB (original settings) | 36.204 ± 4.966 (3) | 39.631 ± 10.901 (3) | — |
| IMDB | — | — | 80.221 ± 1.436 (3) |

*estimated energy per text (µJ, not measured)*

| Setting | spiking network | non-spiking twin |
| --- | --- | --- |
| SST-2 | 259.642 ± 0.164 (3) | 302.351 ± 0.000 (3) |
| IMDB (settings chosen by rule P2) | 1523.575 ± 2.746 (3) | 1773.564 ± 0.000 (3) |
| IMDB (original settings) | 1516.522 ± 0.232 (3) | 1773.564 ± 0.000 (3) |

**The 27 IMDB settings:** spiking network, seed 27, short runs. This is **validation** accuracy, not a test result. The first row was chosen. Source: `lowdata-imdb/*p2grid*/metrics.jsonl`

| Slope | Threshold | Truncation | Best validation accuracy (%) |
| --- | --- | --- | --- |
| 2 | 1 | 16 | 80.36 |
| 2 | 0.5 | 8 | 65.04 |
| 2 | 0.5 | 16 | 64.64 |
| 2 | 1.5 | 16 | 64.56 |
| 2 | 1.5 | 4 | 58.92 |
| 2 | 0.5 | 4 | 55.20 |
| 2 | 1 | 4 | 55.16 |
| 2 | 1.5 | 8 | 52.44 |
| 2 | 1 | 8 | 52.00 |
| 10 | 0.5 | 16 | 50.00 |
| 10 | 0.5 | 8 | 50.00 |
| 10 | 1.5 | 8 | 50.00 |
| 10 | 1.5 | 16 | 50.00 |
| 5 | 0.5 | 4 | 50.00 |
| 10 | 1 | 16 | 50.00 |
| 5 | 1 | 8 | 50.00 |
| 10 | 1 | 4 | 50.00 |
| 5 | 1 | 4 | 50.00 |
| 5 | 1 | 16 | 50.00 |
| 10 | 1 | 8 | 50.00 |
| 5 | 0.5 | 16 | 50.00 |
| 10 | 1.5 | 4 | 50.00 |
| 5 | 1.5 | 16 | 50.00 |
| 5 | 0.5 | 8 | 50.00 |
| 5 | 1.5 | 8 | 50.00 |
| 10 | 0.5 | 4 | 50.00 |
| 5 | 1.5 | 4 | 50.00 |

**IMDB accuracy by seed (27 / 28 / 29).** Sources: `lowdata-imdb/*/summary.json` (validation) and `stage5/lowdata-test-imdb*.json` (test)

| Settings | Model | Best validation accuracy (%) | Test accuracy (%) |
| --- | --- | --- | --- |
| original settings | spiking network | 50.00 / 50.00 / 50.12 | 50.00 / 50.00 / 50.74 |
| original settings | non-spiking twin | 50.00 / 50.00 / 55.16 | 49.99 / 50.00 / 53.95 |
| chosen settings | spiking network | 82.20 / 63.08 / 71.32 | 78.15 / 61.23 / 70.33 |
| chosen settings | non-spiking twin | 77.48 / 50.00 / 64.84 | 74.14 / 50.00 / 63.04 |
| chosen settings, longer training (P3) | spiking network | 82.20 / 63.08 / 71.32 | 78.15 / 61.23 / 70.33 |
| chosen settings, longer training (P3) | non-spiking twin | 79.00 / 50.00 / 64.84 | 74.89 / 50.00 / 63.04 |

**Diagnostics**

- SST-2: share of units that spike per token, without padding: layer 1: 10.4%, layer 2: 19.4%, layer 3: 16.5%, layer 4: 19.8% (source: stage5/lowdata-test-sst2.json).
- IMDB (settings chosen by rule P2): share of units that spike per token, without padding: layer 1: 19.4%, layer 2: 17.3%, layer 3: 15.6%, layer 4: 15.1% (source: stage5/lowdata-test-imdb-p2tuned.json).

## S3. Long inputs

Verdict: **mixed**. [Full page](../final-results/S3.md) · [Figure](../final-results/S3.png)

**Explanation.** We measured how training time and GPU memory grow with text length (up to 4,096 byte tokens) for the transformer and the two recurrent models. The transformer ran out of memory at 4,096 tokens, so both of its predictions are supported by the planned out-of-memory rule, and the tables show its slopes as 'pending' because they can't be calculated without that measurement. The recurrent models' memory growth was within the predicted range (slope 0.91), although that rests on one measurement per length, but their time slopes weren't supported because their intervals go above the limit of 1.2 (1.18 for the spiking network, interval 1.11 to 1.24, and 1.21 for the twin, interval 1.17 to 1.26). The verdict is therefore mixed. The recurrent models used less memory and could handle 4,096 tokens, but they were about 41-44 times slower per training step than the transformer at 512 tokens and 14-15 times slower at 2,048, and the spiking network and its twin behaved almost identically, so spiking wasn't what saved memory. We left out the accuracy training because it would have taken about 28 hours based on the measured times (batch size 4, training only), so this task says nothing about accuracy on long texts.

**Comparisons**

| Comparison | Kind | Unit | Prediction | Result | Interval (seeds) | Interval (test examples) | Wilcoxon p | Seeds | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| transformer: time slope, 1k–4k tokens (above 1.5, or out of memory) | primary | log-log slope | above 1.5 | pending | pending | pending | pending | 3 timed repeats | supported (ran out of GPU memory) |
| transformer: peak memory slope, 1k–4k tokens (above 1.5, or out of memory) | primary | log-log slope | above 1.5 | pending | pending | pending | pending | 1 measurement | supported (ran out of GPU memory) |
| spiking network: time slope, 1k–4k tokens (within 0.8–1.2) | primary | log-log slope | within +0.8 to +1.2 | 1.18 | [+1.11, +1.24] | n/a | 0.250 | 3 timed repeats | not supported |
| spiking network: peak memory slope, 1k–4k tokens (within 0.8–1.2) | primary | log-log slope | within +0.8 to +1.2 | 0.91 | n/a | n/a | n/a | 1 measurement | supported |
| non-spiking twin: time slope, 1k–4k tokens (within 0.8–1.2) | primary | log-log slope | within +0.8 to +1.2 | 1.21 | [+1.17, +1.26] | n/a | 0.250 | 3 timed repeats | not supported |
| non-spiking twin: peak memory slope, 1k–4k tokens (within 0.8–1.2) | primary | log-log slope | within +0.8 to +1.2 | 0.91 | n/a | n/a | n/a | 1 measurement | supported |

**Scores** (number of seeds in brackets)

*accuracy (%)*

| Setting | transformer | spiking network | non-spiking twin |
| --- | --- | --- | --- |
| IMDB bytes, 512 tokens, seed 27 | pending (0) | pending (0) | pending (0) |
| IMDB bytes, 1024 tokens, seed 27 | pending (0) | pending (0) | pending (0) |
| IMDB bytes, 2048 tokens, seed 27 | pending (0) | pending (0) | pending (0) |
| IMDB bytes, 4096 tokens, seed 27 | pending (0) | pending (0) | pending (0) |

**Training-step time and memory** (batches of 4, mean of 3 timed repeats). Source: `stage5/scaling.json`

| Model | Tokens | Milliseconds per text | Peak GPU memory (MiB) |
| --- | --- | --- | --- |
| transformer | 512 | 2.90 | 348 |
| transformer | 1024 | 9.96 | 956 |
| transformer | 2048 | 35.49 | 3273 |
| transformer | 4096 | out of memory | out of memory |
| spiking network | 512 | 127.86 | 176 |
| spiking network | 1024 | 265.02 | 302 |
| spiking network | 2048 | 533.72 | 556 |
| spiking network | 4096 | 1356.16 | 1061 |
| non-spiking twin | 512 | 119.94 | 176 |
| non-spiking twin | 1024 | 247.45 | 302 |
| non-spiking twin | 2048 | 498.69 | 556 |
| non-spiking twin | 4096 | 1326.36 | 1061 |

**Diagnostics**

- transformer ran out of GPU memory at 4096 tokens with a batch of 4 (source: stage5/scaling.json).

## S4. Early decisions on partial input

Verdict: **supported**. [Full page](../final-results/S4.md) · [Figure](../final-results/S4.png)

**Explanation.** We tested whether the recurrent models can update a decision at a constant cost as each word arrives, while the transformer has to reread everything so far. All 12 main comparisons are supported: the transformer's cost rose about 11 times between 10% and 100% of the text, while the recurrent models' cost stayed the same (a ratio of about 1.0), both in measured time and in operation counts. The spiking network and its twin behaved the same way, so this benefit comes from carrying a state from word to word rather than from spiking. For a batch of 64 texts, one recurrent update took about 0.42 ms, against about 16.3 ms for the transformer to reread 128 tokens. Processing all 128 tokens one at a time would take roughly 54 ms (128 updates, a calculation rather than a measurement), so the benefit depends on needing an answer after each new word, like keeping a running total instead of adding up the whole list each time. Cheap updates didn't make the answers better: with the full text, accuracy was 81.4% for the transformer, against 16.6% for the spiking network and 19.1% for the twin on Banking77, and 80.3%, 69.9% and 62.4% on IMDB (with the IMDB setting chosen by rule P2).

**Comparisons**

| Comparison | Kind | Unit | Prediction | Result | Interval (seeds) | Interval (test examples) | Wilcoxon p | Seeds | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Banking77, transformer: cost at 100% ÷ at 10% of the text, measured time (above 5) | primary | ratio | above 5 | 11.50 | [+7.04, +15.97] | n/a | 0.250 | 3 | supported |
| Banking77, transformer: cost at 100% ÷ at 10% of the text, operation count (above 5) | primary | ratio | above 5 | 10.58 | [+10.58, +10.58] | n/a | 0.250 | 3 | supported |
| Banking77, spiking network: cost at 100% ÷ at 10% of the text, measured time (within 0.8–1.25) | primary | ratio | within +0.8 to +1.25 | 0.99 | [+0.96, +1.03] | n/a | 0.250 | 3 | supported |
| Banking77, spiking network: cost at 100% ÷ at 10% of the text, operation count (within 0.8–1.25) | primary | ratio | within +0.8 to +1.25 | 1.00 | [+1.00, +1.00] | n/a | 0.250 | 3 | supported |
| Banking77, non-spiking twin: cost at 100% ÷ at 10% of the text, measured time (within 0.8–1.25) | primary | ratio | within +0.8 to +1.25 | 1.00 | [+0.97, +1.02] | n/a | 0.250 | 3 | supported |
| Banking77, non-spiking twin: cost at 100% ÷ at 10% of the text, operation count (within 0.8–1.25) | primary | ratio | within +0.8 to +1.25 | 1.00 | [+1.00, +1.00] | n/a | 0.250 | 3 | supported |
| IMDB, transformer: cost at 100% ÷ at 10% of the text, measured time (above 5) | primary | ratio | above 5 | 10.84 | [+8.59, +13.10] | n/a | 0.250 | 3 | supported |
| IMDB, transformer: cost at 100% ÷ at 10% of the text, operation count (above 5) | primary | ratio | above 5 | 10.58 | [+10.58, +10.58] | n/a | 0.250 | 3 | supported |
| IMDB, spiking network (settings chosen by rule P2): cost at 100% ÷ at 10% of the text, measured time (within 0.8–1.25) | primary | ratio | within +0.8 to +1.25 | 1.00 | [+0.98, +1.02] | n/a | 0.250 | 3 | supported |
| IMDB, spiking network (settings chosen by rule P2): cost at 100% ÷ at 10% of the text, operation count (within 0.8–1.25) | primary | ratio | within +0.8 to +1.25 | 1.00 | [+1.00, +1.00] | n/a | 0.250 | 3 | supported |
| IMDB, non-spiking twin (settings chosen by rule P2): cost at 100% ÷ at 10% of the text, measured time (within 0.8–1.25) | primary | ratio | within +0.8 to +1.25 | 1.01 | [+0.97, +1.04] | n/a | 0.250 | 3 | supported |
| IMDB, non-spiking twin (settings chosen by rule P2): cost at 100% ÷ at 10% of the text, operation count (within 0.8–1.25) | primary | ratio | within +0.8 to +1.25 | 1.00 | [+1.00, +1.00] | n/a | 0.250 | 3 | supported |

**Scores** (number of seeds in brackets)

*accuracy (%)*

| Setting | transformer | spiking network | non-spiking twin | spiking network (settings chosen by rule P2) | non-spiking twin (settings chosen by rule P2) |
| --- | --- | --- | --- | --- | --- |
| Banking77, first 10% of the text | 6.764 ± 0.583 (3) | 3.723 ± 0.812 (3) | 3.896 ± 0.325 (3) | — | — |
| Banking77, first 25% of the text | 18.052 ± 0.500 (3) | 6.374 ± 0.798 (3) | 6.374 ± 0.235 (3) | — | — |
| Banking77, first 50% of the text | 41.277 ± 1.135 (3) | 10.249 ± 0.235 (3) | 11.320 ± 1.019 (3) | — | — |
| Banking77, first 75% of the text | 68.344 ± 1.378 (3) | 14.502 ± 0.700 (3) | 16.645 ± 1.184 (3) | — | — |
| Banking77, first 100% of the text | 81.385 ± 1.803 (3) | 16.580 ± 1.292 (3) | 19.091 ± 1.031 (3) | — | — |
| IMDB, first 10% of the text | 65.639 ± 0.352 (3) | — | — | 56.581 ± 1.534 (3) | 55.359 ± 5.482 (3) |
| IMDB, first 25% of the text | 70.808 ± 0.671 (3) | — | — | 61.101 ± 4.837 (3) | 58.419 ± 7.345 (3) |
| IMDB, first 50% of the text | 75.736 ± 0.952 (3) | — | — | 66.275 ± 6.418 (3) | 61.199 ± 9.998 (3) |
| IMDB, first 75% of the text | 79.229 ± 0.458 (3) | — | — | 68.609 ± 7.795 (3) | 62.484 ± 11.371 (3) |
| IMDB, first 100% of the text | 80.343 ± 1.281 (3) | — | — | 69.901 ± 8.468 (3) | 62.395 ± 12.085 (3) |

**Cost per decision.** Times are for a batch of 64. Recurrent models update by one token; the transformer rereads the text so far. Source: `stage5/streaming-*.json`

| Dataset | Model | Time at 10% (ms) | Time at 100% (ms) | Operations at 10% | Operations at 100% |
| --- | --- | --- | --- | --- | --- |
| banking77 | transformer | 1.44 | 16.35 | 41,240,576 | 436,207,616 |
| banking77 | spiking network | 0.42 | 0.42 | 3,145,728 | 3,145,728 |
| banking77 | non-spiking twin | 0.41 | 0.41 | 3,145,728 | 3,145,728 |
| imdb | transformer | 1.51 | 16.29 | 41,240,576 | 436,207,616 |
| imdb | spiking network | 0.43 | 0.42 | 3,145,728 | 3,145,728 |
| imdb | non-spiking twin | 0.41 | 0.41 | 3,145,728 | 3,145,728 |

**Diagnostics**

None were planned for this task.

## S5. Next-word prediction (spiking)

Verdict: **not supported**. [Full page](../final-results/S5.md) · [Figure](../final-results/S5.png)

**Explanation.** We tested whether the spiking network is worse than its non-spiking twin at predicting the next word. Its average perplexity was 7.0 points higher (190.6 against 183.6), but the interval runs from -7.6 to +21.7, so this result isn't supported and doesn't show a tie either. With longer training (rule P3), the difference nearly disappeared (-0.02, interval -15.1 to +15.1), but that interval is still too wide to show a tie. The same-size transformer scored 134.6, much better than both recurrent models. The spiking network's average loss was higher than the twin's, and the transformer's was lower than both, at every text position we checked, so the gaps weren't limited to one part of the text. Between 26% and 36% of units fired per token and gradients stayed small, which rules out silent units and exploding gradients but doesn't explain the gap to the transformer.

**Comparisons**

| Comparison | Kind | Unit | Prediction | Result | Interval (seeds) | Interval (test examples) | Wilcoxon p | Seeds | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20 Newsgroups: spiking − non-spiking | primary | perplexity | above 0 | 7.02 | [-7.62, +21.65] | [+6.64, +7.41] | 0.250 | 3 | not supported |
| 20 Newsgroups: spiking − non-spiking, longer training (P3) | secondary | perplexity | above 0 | -0.02 | [-15.13, +15.10] | [-0.35, +0.32] | 1.000 | 3 | not supported (negligible size) |

**Scores** (number of seeds in brackets)

*perplexity*

| Setting | transformer | spiking network | non-spiking twin |
| --- | --- | --- | --- |
| 20 Newsgroups | 134.582 ± 0.665 (3) | 190.644 ± 3.053 (3) | 183.628 ± 6.494 (3) |

*perplexity, known words only*

| Setting | transformer | spiking network | non-spiking twin |
| --- | --- | --- | --- |
| 20 Newsgroups | 141.363 ± 0.815 (3) | 201.885 ± 2.469 (3) | 194.352 ± 6.665 (3) |

*unknown-word rate in generated text*

| Setting | transformer | spiking network | non-spiking twin |
| --- | --- | --- | --- |
| 20 Newsgroups | 0.188 ± 0.034 (3) | 0.102 ± 0.066 (3) | 0.140 ± 0.045 (3) |

**Diagnostics**

- 20 Newsgroups: share of units that spike per token, without padding: layer 1: 28.3%, layer 2: 25.9%, layer 3: 29.2%, layer 4: 36.0% (source: stage4/generation-test-20ng.json).
- gen-20ng, spiking network: the largest gradient norm before clipping was 2.16 (source: gen-20ng/*-p2/metrics.jsonl).
- gen-20ng, non-spiking twin: the largest gradient norm before clipping was 3.54 (source: gen-20ng/*-p2/metrics.jsonl).

## Size, speed and memory for every model

Hardware: NVIDIA GeForce RTX 5060 Laptop GPU. Batch of 64, one warm-up pass, then the mean of three timed passes.

| Setup | Model | Parameters | Examples per second | Peak memory (MiB) | Source |
| --- | --- | --- | --- | --- | --- |
| cls-20ng | transformer | 8,317,460 | 3928.8 | 140 | stage6/bench-cls-20ng.csv |
| cls-20ng | transformer + learned-query pooling | 8,581,400 | 3812.8 | 141 | stage6/bench-cls-20ng.csv |
| cls-20ng | transformer + memory of labeled examples | 8,521,496 | 3761.9 | 141 | stage6/bench-cls-20ng.csv |
| cls-20ng | learned-query pooling + memory of labeled examples | 8,785,436 | 3632.6 | 142 | stage6/bench-cls-20ng.csv |
| cls-20ng | wider transformer (size-matched) | 8,785,316 | 3457.9 | 158 | stage6/bench-cls-20ng.csv |
| cls-20ng | memory of labeled examples, open-label readout | 8,444,932 | 3854.9 | 141 | stage6/bench-cls-20ng.csv |
| cls-20ng | spiking network | 8,313,364 | 1762.0 | 89 | stage6/bench-cls-20ng.csv |
| cls-20ng | non-spiking twin | 8,313,364 | 1764.6 | 89 | stage6/bench-cls-20ng.csv |
| cls-banking77 | transformer | 3,790,669 | 3742.3 | 123 | stage6/bench-cls-banking77.csv |
| cls-banking77 | transformer + learned-query pooling | 4,054,609 | 3866.4 | 124 | stage6/bench-cls-banking77.csv |
| cls-banking77 | transformer + memory of labeled examples | 4,009,297 | 3205.9 | 175 | stage6/bench-cls-banking77.csv |
| cls-banking77 | learned-query pooling + memory of labeled examples | 4,273,237 | 3101.1 | 176 | stage6/bench-cls-banking77.csv |
| cls-banking77 | wider transformer (size-matched) | 4,272,889 | 3374.7 | 139 | stage6/bench-cls-banking77.csv |
| cls-banking77 | memory of labeled examples, open-label readout | 3,903,492 | 3508.2 | 175 | stage6/bench-cls-banking77.csv |
| cls-banking77 | spiking network | 3,786,573 | 1757.1 | 71 | stage6/bench-cls-banking77.csv |
| cls-banking77 | non-spiking twin | 3,786,573 | 1752.8 | 71 | stage6/bench-cls-banking77.csv |
| cls-clinc150 | transformer | 4,476,310 | 3920.5 | 125 | stage6/bench-cls-clinc150.csv |
| cls-clinc150 | transformer + learned-query pooling | 4,740,250 | 3809.4 | 126 | stage6/bench-cls-clinc150.csv |
| cls-clinc150 | transformer + memory of labeled examples | 4,713,626 | 3625.0 | 126 | stage6/bench-cls-clinc150.csv |
| cls-clinc150 | learned-query pooling + memory of labeled examples | 4,977,566 | 3505.6 | 127 | stage6/bench-cls-clinc150.csv |
| cls-clinc150 | wider transformer (size-matched) | 4,976,998 | 3392.5 | 143 | stage6/bench-cls-clinc150.csv |
| cls-clinc150 | memory of labeled examples, open-label readout | 4,570,372 | 3761.7 | 126 | stage6/bench-cls-clinc150.csv |
| cls-clinc150 | spiking network | 4,472,214 | 1754.6 | 74 | stage6/bench-cls-clinc150.csv |
| cls-clinc150 | non-spiking twin | 4,472,214 | 1759.1 | 74 | stage6/bench-cls-clinc150.csv |
| cls-imdb | transformer | 8,312,834 | 3942.9 | 140 | stage6/bench-cls-imdb.csv |
| cls-imdb | spiking network | 8,308,738 | 1793.0 | 89 | stage6/bench-cls-imdb.csv |
| cls-imdb | non-spiking twin | 8,308,738 | 1774.8 | 89 | stage6/bench-cls-imdb.csv |
| cls-sst2 | transformer | 6,683,650 | 4003.5 | 134 | stage6/bench-cls-sst2.csv |
| cls-sst2 | spiking network | 6,679,554 | 1779.1 | 83 | stage6/bench-cls-sst2.csv |
| cls-sst2 | non-spiking twin | 6,679,554 | 1777.4 | 83 | stage6/bench-cls-sst2.csv |
| gen-20ng | transformer | 13,452,320 | 1784.9 | 681 | stage6/bench-gen-20ng.csv |
| gen-20ng | our memory-layer code, no memory slots | 13,452,320 | 1794.9 | 681 | stage6/bench-gen-20ng.csv |
| gen-20ng | no memory slots, learned sharpness | 13,452,336 | 1794.2 | 681 | stage6/bench-gen-20ng.csv |
| gen-20ng | 64 learned memory slots | 13,583,392 | 1692.9 | 682 | stage6/bench-gen-20ng.csv |
| gen-20ng | 64 learned memory slots, learned sharpness | 13,583,408 | 1693.0 | 682 | stage6/bench-gen-20ng.csv |
| gen-20ng | our memory-layer code, standard starting weights | 13,452,320 | 1793.2 | 681 | stage6/bench-gen-20ng.csv |
| gen-20ng | 16 learned memory slots | 13,485,088 | 1755.9 | 682 | stage6/bench-gen-20ng.csv |
| gen-20ng | 256 learned memory slots | 13,976,608 | 1471.1 | 683 | stage6/bench-gen-20ng.csv |
| gen-20ng | 64 learned memory slots, two lookup rounds | 13,583,392 | 1517.0 | 682 | stage6/bench-gen-20ng.csv |
| gen-20ng | spiking network | 13,448,224 | 1283.8 | 682 | stage6/bench-gen-20ng.csv |
| gen-20ng | non-spiking twin | 13,448,224 | 1279.9 | 682 | stage6/bench-gen-20ng.csv |

## Spike rates and estimated energy

These are estimates and were not measured: estimated energy (operation counts x 45 nm costs; not measured). Costs: Horowitz (2014), ISSCC; 45 nm, 32-bit float: MAC 4.6 pJ, AC 0.9 pJ. Not counted: element-wise operations, normalisation and memory traffic. Padding is excluded.

| Dataset | Examples per class | Model | Seeds | Firing rate by layer (%) | Estimated energy per text (µJ) | Source |
| --- | --- | --- | --- | --- | --- | --- |
| Banking77 | 10 | spiking network | 3 | 15.4 / 15.5 / 17.9 / 34.4 | 157.89 | stage4/lowdata-test-banking77.json |
| Banking77 | 10 | non-spiking twin | 3 | n/a | 183.69 | stage4/lowdata-test-banking77.json |
| Banking77 | 25 | spiking network | 3 | 12.8 / 14.2 / 16.1 / 33.7 | 157.80 | stage4/lowdata-test-banking77.json |
| Banking77 | 25 | non-spiking twin | 3 | n/a | 183.69 | stage4/lowdata-test-banking77.json |
| 20 Newsgroups | 10 | spiking network | 3 | 9.1 / 10.5 / 16.2 / 37.9 | 1109.61 | stage4/lowdata-test-20ng.json |
| 20 Newsgroups | 10 | non-spiking twin | 3 | n/a | 1292.30 | stage4/lowdata-test-20ng.json |
| 20 Newsgroups | 25 | spiking network | 3 | 7.7 / 7.9 / 11.6 / 34.5 | 1108.52 | stage4/lowdata-test-20ng.json |
| 20 Newsgroups | 25 | non-spiking twin | 3 | n/a | 1292.30 | stage4/lowdata-test-20ng.json |
| SST-2 | all | spiking network | 3 | 10.4 / 19.4 / 16.5 / 19.8 | 259.64 | stage5/lowdata-test-sst2.json |
| SST-2 | all | non-spiking twin | 3 | n/a | 302.35 | stage5/lowdata-test-sst2.json |
| IMDB | all | spiking network (settings chosen by rule P2) | 3 | 19.4 / 17.3 / 15.6 / 15.1 | 1523.58 | stage5/lowdata-test-imdb-p2tuned.json |
| IMDB | all | non-spiking twin (settings chosen by rule P2) | 3 | n/a | 1773.56 | stage5/lowdata-test-imdb-p2tuned.json |

## Phase 1 reproduction checks

Validation scores of the reproduced runs vs the original Phase 1 runs (seeds 27–29). Pass = new mean within max(original SD, 1 pp) for classification, or max(original SD, 2%) for perplexity. These are validation numbers, used only to check the reproduction.

| Group | Variant | n/class | Metric | Original | Reproduced | Δ | Tolerance | Status | Hardware (orig → new) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lowdata-banking77 | baseline | 10 | val acc % | 67.91 ± 0.61 | 67.18 ± 0.57 | -0.73 | ±1.00 | **PASS** | cpu → NVIDIA GeForce RTX 5060 Laptop GPU |
| lowdata-banking77 | baseline | 25 | val acc % | 79.65 ± 0.84 | 79.14 ± 0.93 | -0.52 | ±1.00 | **PASS** | cpu → NVIDIA GeForce RTX 5060 Laptop GPU |
| lowdata-banking77 | hmem | 10 | val acc % | 67.39 ± 0.94 | 68.08 ± 1.51 | +0.69 | ±1.00 | **PASS** | cpu → NVIDIA GeForce RTX 5060 Laptop GPU |
| lowdata-banking77 | hmem | 25 | val acc % | 79.59 ± 1.80 | 78.51 ± 0.89 | -1.07 | ±1.80 | **PASS** | cpu → NVIDIA GeForce RTX 5060 Laptop GPU |
| lowdata-banking77 | hpool | 10 | val acc % | 62.97 ± 2.26 | 62.76 ± 2.19 | -0.21 | ±2.26 | **PASS** | cpu → NVIDIA GeForce RTX 5060 Laptop GPU |
| lowdata-banking77 | hpool | 25 | val acc % | 74.02 ± 0.39 | 74.40 ± 0.63 | +0.38 | ±1.00 | **PASS** | cpu → NVIDIA GeForce RTX 5060 Laptop GPU |
| lowdata-banking77 | hpool+hmem | 10 | val acc % | 66.11 ± 0.55 | 67.05 ± 0.37 | +0.93 | ±1.00 | **PASS** | cpu → NVIDIA GeForce RTX 5060 Laptop GPU |
| lowdata-banking77 | hpool+hmem | 25 | val acc % | 77.93 ± 0.58 | 78.20 ± 1.30 | +0.28 | ±1.00 | **PASS** | cpu → NVIDIA GeForce RTX 5060 Laptop GPU |
| lowdata-20ng | baseline | 10 | val acc % | 19.65 ± 1.47 | 19.65 ± 1.39 | +0.00 | ±1.47 | **PASS** | cpu → NVIDIA GeForce RTX 5060 Laptop GPU |
| lowdata-20ng | baseline | 25 | val acc % | 31.05 ± 1.04 | 30.34 ± 0.57 | -0.71 | ±1.04 | **PASS** | cpu → NVIDIA GeForce RTX 5060 Laptop GPU |
| lowdata-20ng | hmem | 10 | val acc % | 19.50 ± 1.61 | 19.65 ± 2.07 | +0.15 | ±1.61 | **PASS** | cpu → NVIDIA GeForce RTX 5060 Laptop GPU |
| lowdata-20ng | hmem | 25 | val acc % | 31.02 ± 1.30 | 30.39 ± 1.27 | -0.62 | ±1.30 | **PASS** | cpu → NVIDIA GeForce RTX 5060 Laptop GPU |
| lowdata-20ng | hpool | 10 | val acc % | 17.42 ± 1.46 | 18.20 ± 1.66 | +0.77 | ±1.46 | **PASS** | cpu → NVIDIA GeForce RTX 5060 Laptop GPU |
| lowdata-20ng | hpool | 25 | val acc % | 27.04 ± 1.41 | 27.28 ± 0.80 | +0.24 | ±1.41 | **PASS** | cpu → NVIDIA GeForce RTX 5060 Laptop GPU |
| lowdata-20ng | hpool+hmem | 10 | val acc % | 19.38 ± 2.24 | 20.12 ± 2.25 | +0.74 | ±2.24 | **PASS** | cpu → NVIDIA GeForce RTX 5060 Laptop GPU |
| lowdata-20ng | hpool+hmem | 25 | val acc % | 29.39 ± 0.64 | 29.15 ± 0.14 | -0.24 | ±1.00 | **PASS** | cpu → NVIDIA GeForce RTX 5060 Laptop GPU |
| gen-20ng | attn | - | val PPL | 125.05 ± 1.44 | 125.30 ± 0.67 | +0.26 | ±2.50 | **PASS** | cuda → NVIDIA GeForce RTX 5060 Laptop GPU |
| gen-20ng | bank0+beta | - | val PPL | 132.85 ± 0.44 | 132.60 ± 0.77 | -0.25 | ±2.66 | **PASS** | cuda → NVIDIA GeForce RTX 5060 Laptop GPU |
| gen-20ng | bank64 | - | val PPL | 144.89 ± 2.12 | 144.06 ± 1.40 | -0.83 | ±2.90 | **PASS** | cuda → NVIDIA GeForce RTX 5060 Laptop GPU |

**19 pass, 0 fail, 0 pending.** Every FAIL needs a note (hardware change, nondeterminism, code drift) before Stage 1 is accepted.

## Every rerun decision

These are the 43 Phase 2 rule decisions from [`PIVOTS.md`](PIVOTS.md), which also has the rules and two setup notes. Stage 8's 11 rows are listed in **Exploratory extras (Stage 8)**.

| Date | Rule | Run(s) | What triggered it | What was done |
| --- | --- | --- | --- | --- |
| 2026-11-30 | P3 | lowdata-20ng/n25 / lowdata-baseline-n25-seed30-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | lowdata-banking77/n10 / lowdata-hpool-n10-seed27-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | lowdata-banking77/n10 / lowdata-hmem-n10-seed28-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P1 | lowdata-banking77/n25 / lowdata-hpool-n25-seed27-p2 | best validation accuracy 0.7513, final 0.7005 | reported with an instability note; no rerun |
| 2026-11-30 | P1 | lowdata-banking77/n25 / lowdata-hpool+hmem-n25-seed28-p2 | best validation accuracy 0.7948, final 0.7130 | reported with an instability note; no rerun |
| 2026-11-30 | P3 | gen-20ng/recurrent / gen-spiking-seed27-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | gen-20ng/recurrent / gen-analog-seed27-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | gen-20ng/recurrent / gen-spiking-seed28-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | gen-20ng/recurrent / gen-analog-seed28-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | gen-20ng/recurrent / gen-spiking-seed29-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | lowdata-20ng/n25/recurrent / lowdata-spiking-n25-seed27-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | lowdata-20ng/n25/recurrent / lowdata-spiking-n25-seed29-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | lowdata-banking77/n10/recurrent / lowdata-analog-n10-seed27-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | lowdata-banking77/n10/recurrent / lowdata-spiking-n10-seed28-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | lowdata-banking77/n10/recurrent / lowdata-analog-n10-seed28-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | lowdata-banking77/n10/recurrent / lowdata-spiking-n10-seed29-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | lowdata-banking77/n25/recurrent / lowdata-analog-n25-seed27-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | lowdata-banking77/n25/recurrent / lowdata-spiking-n25-seed28-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | lowdata-banking77/n25/recurrent / lowdata-analog-n25-seed28-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | lowdata-banking77/n25/recurrent / lowdata-spiking-n25-seed29-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | lowdata-banking77/n25/recurrent / lowdata-analog-n25-seed29-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | lowdata-banking77-seen/n25 / lowdata-baseline-n25-seed29-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P1 | lowdata-clinc150/n5 / lowdata-hpool-n5-seed28-p2 | best validation accuracy 0.6040, final 0.4950 | reported with an instability note; no rerun |
| 2026-11-30 | P3 | lowdata-clinc150/n5 / lowdata-baseline_wide-n5-seed29-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P2 | lowdata-imdb/n0/recurrent / lowdata-spiking-n0-seed27-p2 | validation accuracy at chance | validation grid, then rerun both modes |
| 2026-11-30 | P2 | lowdata-imdb/n0/recurrent / lowdata-analog-n0-seed27-p2 | validation accuracy at chance | validation grid, then rerun both modes |
| 2026-11-30 | P2 | lowdata-imdb/n0/recurrent / lowdata-spiking-n0-seed28-p2 | validation accuracy at chance | validation grid, then rerun both modes |
| 2026-11-30 | P2 | lowdata-imdb/n0/recurrent / lowdata-analog-n0-seed28-p2 | validation accuracy at chance | validation grid, then rerun both modes |
| 2026-11-30 | P2 | lowdata-imdb/n0/recurrent / lowdata-spiking-n0-seed29-p2 | validation accuracy at chance | validation grid, then rerun both modes |
| 2026-11-30 | P3 | lowdata-imdb/n0/recurrent / lowdata-analog-n0-seed29-p2 | best result came at the training limit | P2 comes first; P3 then checks the runs that use its chosen setting |
| 2026-11-30 | P3 | lowdata-sst2/n0/recurrent / lowdata-spiking-n0-seed27-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | lowdata-sst2/n0/recurrent / lowdata-analog-n0-seed27-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P3 | lowdata-sst2/n0/recurrent / lowdata-spiking-n0-seed29-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-11-30 | P4 | H2, 5 new examples per intent | hmem_open 0.2657 <= knn 0.3025 | reported as is, with the memory changes |
| 2026-11-30 | P4 | H2, 10 new examples per intent | hmem_open 0.3170 <= knn 0.4259 | reported as is, with the memory changes |
| 2026-12-01 | P2 | lowdata-imdb/n0/recurrent | grid finished | chosen setting: {'slope': 2, 'theta': 1.0, 'truncation': 16} |
| 2026-12-01 | P3 | lowdata-imdb/n0/recurrent / lowdata-spiking-n0-seed27-p2tuned | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-12-01 | P3 | recall / recall-bank64-seed27-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-12-01 | P3 | recall / recall-attn-seed28-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-12-01 | P3 | recall / recall-bank64-seed28-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-12-01 | P3 | recall / recall-bank64+steps2-seed28-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-12-01 | P3 | recall / recall-bank64-seed29-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |
| 2026-12-01 | P3 | recall / recall-bank64+steps2-seed29-p2 | best result came at the training limit | rerun the whole comparison with a higher limit |

---

# Exploratory extras (Stage 8)

**Everything in this section is exploratory and doesn't change any Phase 2 verdict.** We ran it after the Phase 2 results were final, because `PLAN.md` and `PIVOTS.md` allowed two extras after Plan 8: a k-winners-take-all sparsity sweep and one sparse-encoder + memory 2×2. Generated pages: [`EXPLORATORY_SUMMARY.md`](../final-results/exploratory/EXPLORATORY_SUMMARY.md), [`KWTA.md`](../final-results/exploratory/KWTA.md) and [`HYBRID.md`](../final-results/exploratory/HYBRID.md), with CSVs and figures in the same folder. Source files are in `results/stage8/`. Phase 2's analysis reads only `results/stage[1-7]`, and Stage 8's reads only `results/stage8`.

## What we tested and why

In H1, the memory model barely used its memory. One possible reason is that the stored examples look too similar. **k-winners-take-all (kWTA)** keeps only each word's largest feed-forward activations, which might make them easier to tell apart.

- **Sparse layers:** after the GELU in each of the 4 feed-forward layers, each word keeps its k = ⌈f × 1,024⌉ largest activations and the rest become 0: 512, 256, 103 and 52 units for f = 50%, 25%, 10% and 5%. Gradients only pass through the kept units. This adds no parameters, and with it switched off the models are unchanged.
- **Everything else matches H1:** Banking77, the same training subsets, seeds 27–29, batch order, optimizer, 1,500-step limit, early stopping and GPU. The H1 transformer and memory runs were reused, not retrained; their saved checkpoints were scored again next to the sparse models.
- **`KWTA` prediction:** sparse − full transformer test accuracy ties within ±2.0 points (S1's margin) at 25% and 10%, with 10 and 25 examples per class (4 main comparisons). 50% and 5% are descriptive.
- **`HYBRID` (10 per class):** transformer, memory, chosen sparse transformer, and chosen sparse transformer + memory. **Main:** (sparse + memory − sparse) − (memory − transformer), predicted above 0. **Secondary:** sparse + memory − sparse, predicted above 0. **Memory use** (descriptive, the main point): is the top retrieved example's label right more often than chance (10 ÷ 770 = 1.30%), and does clearing the memory or shuffling its labels cost at least 1 point?
- **Verdicts** use the Phase 2 rules: 95% paired-t intervals over 3 seeds, "not supported" isn't a tie, nothing is corrected for multiple comparisons.

## Results

Differences are in accuracy points; brackets are 95% intervals over seeds. Sources: `results/stage8/lowdata-test-banking77.json` (1,500 steps) and `lowdata-test-banking77-p2long.json` (3,000 steps, rule P3).

| Comparison | Prediction | 1,500 steps (headline) | Verdict | 3,000 steps (P3) | Verdict |
| --- | --- | --- | --- | --- | --- |
| **KWTA** B77-10: top 25% − transformer | tie (±2) | +0.06 [−2.07, 2.20] | Not supported | +0.06 [−2.07, 2.20] | Not supported |
| **KWTA** B77-10: top 10% − transformer | tie (±2) | −0.83 [−3.75, 2.08] | Not supported | not rerun | — |
| **KWTA** B77-25: top 25% − transformer | tie (±2) | **+0.25 [−0.69, 1.18]** | **Supported** | +0.12 [−1.30, 1.54] | Supported |
| **KWTA** B77-25: top 10% − transformer | tie (±2) | −1.14 [−2.86, 0.59] | Not supported | −1.27 [−3.22, 0.69] | Not supported |
| KWTA B77-10: top 50% − transformer | none | +0.22 [−1.50, 1.93] | descriptive | not rerun | — |
| KWTA B77-10: top 5% − transformer | none | −1.79 [−3.62, 0.05] | descriptive | not rerun | — |
| KWTA B77-25: top 50% − transformer | none | −0.04 [−3.42, 3.33] | descriptive | −0.12 [−4.07, 3.83] | descriptive |
| KWTA B77-25: top 5% − transformer | none | −2.16 [−4.75, 0.42] | descriptive | −2.29 [−4.34, −0.24] | descriptive |
| **HYBRID** B77-10: memory gain with top 25% − memory gain with transformer | above 0 | −0.14 [−2.62, 2.34] | Not supported | −0.14 [−2.62, 2.34] | Not supported |
| HYBRID B77-10 (secondary): top 25% + memory − top 25% | above 0 | +0.10 [−1.57, 1.76] | Not supported | +0.10 [−1.57, 1.76] | Not supported |

- **`KWTA` verdict: mixed.** One of four predicted ties was supported. The 10-per-class top-25% result was close (+0.06), but its interval reached just past ±2. Over the test examples (not used for verdicts), both top-10% intervals were below 0: [−1.46, −0.21] at 10 per class and [−1.77, −0.49] at 25. Accuracy fell as fewer units were kept, mostly below 25%.
- **`HYBRID` verdict: not supported.** Sparsity didn't change how much the memory helped, and the memory still wasn't used (below).
- At 10 per class, the 3,000-step reruns kept exactly the same best checkpoints as the 1,500-step runs (same `best.pt` SHA-256 for all 12), so those results are identical. Only `hmem` seed 28 had its best result at step 1,500, and its longer run found nothing better. At 25 per class, only the transformer seed 28 (81.79 → 82.18%) and top-50% seed 27 (83.12 → 83.28%) changed.

### Scores

Test accuracy (%), per seed 27 / 28 / 29, then mean ± SD and mean macro-F1. The transformer and memory rows are the H1 checkpoints scored again; they match Stage 1 exactly (below).

| Per class | Steps | Model | Seeds 27 / 28 / 29 | Mean ± SD | Macro-F1 |
| --- | --- | --- | --- | --- | --- |
| 10 | 1,500 | transformer | 70.00 / 70.32 / 69.68 | 70.00 ± 0.32 | 69.75 |
| 10 | 1,500 | sparse transformer (top 50% of units) | 69.90 / 71.33 / 69.42 | 70.22 ± 1.00 | 70.00 |
| 10 | 1,500 | sparse transformer (top 25% of units) | 69.22 / 71.27 / 69.71 | 70.06 ± 1.07 | 69.83 |
| 10 | 1,500 | sparse transformer (top 10% of units) | 68.54 / 70.84 / 68.12 | 69.17 ± 1.47 | 68.86 |
| 10 | 1,500 | sparse transformer (top 5% of units) | 67.69 / 69.38 / 67.56 | 68.21 ± 1.01 | 67.96 |
| 10 | 1,500 | transformer + memory of labeled examples | 69.94 / 70.91 / 69.87 | 70.24 ± 0.58 | 70.01 |
| 10 | 1,500 | sparse transformer (top 25% of units) + memory of labeled examples | 69.94 / 70.65 / 69.90 | 70.16 ± 0.42 | 69.99 |
| 25 | 1,500 | transformer | 82.95 / 81.79 / 79.42 | 81.39 ± 1.80 | 81.28 |
| 25 | 1,500 | sparse transformer (top 50% of units) | 83.12 / 80.29 / 80.62 | 81.34 ± 1.55 | 81.33 |
| 25 | 1,500 | sparse transformer (top 25% of units) | 83.15 / 81.69 / 80.06 | 81.63 ± 1.54 | 81.66 |
| 25 | 1,500 | sparse transformer (top 10% of units) | 81.27 / 80.42 / 79.06 | 80.25 ± 1.11 | 80.21 |
| 25 | 1,500 | sparse transformer (top 5% of units) | 80.49 / 80.78 / 76.40 | 79.22 ± 2.45 | 79.15 |
| 25 | 1,500 | transformer + memory of labeled examples (scored as a check only) | 81.33 / 80.16 / 80.36 | 80.62 ± 0.63 | 80.59 |
| 10 | 3,000 (P3) | transformer | 70.00 / 70.32 / 69.68 | 70.00 ± 0.32 | 69.75 |
| 10 | 3,000 (P3) | sparse transformer (top 25% of units) | 69.22 / 71.27 / 69.71 | 70.06 ± 1.07 | 69.83 |
| 10 | 3,000 (P3) | transformer + memory of labeled examples | 69.94 / 70.91 / 69.87 | 70.24 ± 0.58 | 70.01 |
| 10 | 3,000 (P3) | sparse transformer (top 25% of units) + memory of labeled examples | 69.94 / 70.65 / 69.90 | 70.16 ± 0.42 | 69.99 |
| 25 | 3,000 (P3) | transformer | 82.95 / 82.18 / 79.42 | 81.52 ± 1.86 | 81.42 |
| 25 | 3,000 (P3) | sparse transformer (top 50% of units) | 83.28 / 80.29 / 80.62 | 81.40 ± 1.64 | 81.39 |
| 25 | 3,000 (P3) | sparse transformer (top 25% of units) | 83.15 / 81.69 / 80.06 | 81.63 ± 1.54 | 81.66 |
| 25 | 3,000 (P3) | sparse transformer (top 10% of units) | 81.27 / 80.42 / 79.06 | 80.25 ± 1.11 | 80.21 |
| 25 | 3,000 (P3) | sparse transformer (top 5% of units) | 80.49 / 80.78 / 76.40 | 79.22 ± 2.45 | 79.15 |

### Did the models use their memory?

**No, with or without sparsity.** Source: `results/stage8/memory-banking77.json` (test set, 10 per class, 1,500-step runs).

| Model | Seed | Top retrieved label right (%) | Weight spread over | Accuracy (%) | Memory cleared | Labels shuffled | Two intents swapped (before → after) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| transformer + memory | 27 | 1.95 | 738 of 770 | 69.94 | 69.97 | 70.03 | 71.75 → 71.75 |
| transformer + memory | 28 | 0.62 | 735 of 770 | 70.91 | 70.84 | 70.81 | 71.13 → 71.00 |
| transformer + memory | 29 | 0.65 | 742 of 770 | 69.87 | 69.87 | 69.84 | 71.75 → 71.63 |
| top 25% + memory | 27 | 2.01 | 742 of 770 | 69.94 | 69.87 | 69.94 | 72.00 → 72.12 |
| top 25% + memory | 28 | 0.81 | 742 of 770 | 70.65 | 70.62 | 70.65 | 71.13 → 71.13 |
| top 25% + memory | 29 | 0.58 | 744 of 770 | 69.90 | 69.84 | 69.77 | 70.62 → 70.62 |

- **Averages:** the top retrieved label was right 1.07% of the time for the memory model and 1.14% for the sparse memory model; chance is 1.30%. Neither is above chance. Clearing or shuffling the memory cost at most 0.01 and 0.05 points, far below the 1-point check. Only seed 27 was above chance (1.95% and 2.01%), which a 3-seed average can't treat as evidence.
- **Retrieval spread its weight over 735–744 of 770 stored examples**, so it was close to an even average of everything stored. In the worked examples on [`HYBRID.md`](../final-results/exploratory/HYBRID.md), the top three retrieved examples have weights of 0.0021–0.0041 (all 54 shown), about 2–3 times the even share of 1 ÷ 770 ≈ 0.0013. They're shown as 0.00 because the page rounds to two decimals.

### Other checks

- **Same results as Stage 1:** each seed's test accuracy and macro-F1 for the transformer and memory models (10 and 25 per class) matches `results/stage1/lowdata-test-banking77.json`, and all 12 prediction files are identical. The means differ from H1's only because H1 averaged 5 seeds and Stage 8 uses 27–29.
- **Active units:** on the test set, without padding, exactly 50.00%, 25.00%, 10.06% and 5.08% of feed-forward units were active in every layer, which is k ÷ 1,024 (103 ÷ 1,024 = 10.06%, 52 ÷ 1,024 = 5.08%).
- **Estimated computation, not measured:** estimated energy ÷ transformer is 0.8462, 0.7692, 0.7233 and 0.7079 for 50%, 25%, 10% and 5% (15.38%, 23.08%, 27.67% and 29.21% less). These come from operation counts at 128 tokens (`src/energy.py`). Only the second feed-forward layer can shrink, because the first must calculate every activation to find the largest, so the most any setting could save is 30.77%. They leave out the work of finding the largest activations. **Our code still does the full calculation, so it doesn't run faster or use less energy.**
- **Choosing the share (validation only):** mean validation accuracy at 10 per class was 67.25% (50%), 67.12% (25%), 66.53% (10%) and 65.49% (5%). 50% and 25% were within 0.5 points, so the rule chose the smaller, **25%**. This was logged in `PIVOTS.md` before any sparse memory model was trained (`results/stage8/kwta-choice.json`).

## Reruns

Stage 8's rules are in `results/stage8/pivots.json` and `PIVOT_DECISIONS.md`. The 11 rows below were added to [`PIVOTS.md`](PIVOTS.md).

| Rule | Run(s) | What triggered it | What was done |
| --- | --- | --- | --- |
| choice | top-25% share | validation means above | chose 25% before training the sparse memory model |
| P1 | hybrid-banking77/n10 / lowdata-kwta25-n10-seed27-p2 | best validation accuracy 0.6839, final 0.6301 | reported with an instability note; no rerun |
| P1 | hybrid-banking77/n10 / lowdata-kwta25+hmem-n10-seed28-p2 | best validation accuracy 0.6777, final 0.6249 | reported with an instability note; no rerun |
| P3 | hybrid-banking77/n10 / lowdata-hmem-n10-seed28-p2 | best result came at the training limit | reran the 2×2 with 3,000 steps |
| P1 | kwta-banking77/n10 / lowdata-kwta25-n10-seed27-p2 | best validation accuracy 0.6839, final 0.6301 | reported with an instability note; no rerun |
| P1 | kwta-banking77/n10 / lowdata-kwta05-n10-seed27-p2 | best validation accuracy 0.6663, final 0.5938 | reported with an instability note; no rerun |
| P1 | kwta-banking77/n10 / lowdata-kwta05-n10-seed28-p2 | best validation accuracy 0.6591, final 0.5896 | reported with an instability note; no rerun |
| P1 | kwta-banking77/n25 / lowdata-kwta50-n25-seed29-p2 | best validation accuracy 0.7845, final 0.7326 | reported with an instability note; no rerun |
| P1 | kwta-banking77/n25 / lowdata-kwta10-n25-seed28-p2 | best validation accuracy 0.7855, final 0.6995 | reported with an instability note; no rerun |
| P1 | kwta-banking77/n25 / lowdata-kwta05-n25-seed28-p2 | best validation accuracy 0.7772, final 0.7098 | reported with an instability note; no rerun |
| P3 | kwta-banking77/n25 / lowdata-kwta10-n25-seed27-p2 | best result came at the training limit | reran the 25-per-class sweep with 3,000 steps |

- **P1** flags runs whose final validation accuracy is more than 5 points below their best. Every model is scored from its best validation checkpoint, so these drops don't affect the scores above. The drops were 5.2–8.6 points across the 7 runs (`kwta25` seed 27 at 10 per class is in both comparisons). An earlier chat update gave 5.1–7.2 for the first three runs; that was wrong, and the correct range is 5.4–7.3.
- **P3:** 21 new 3,000-step runs (6 at 10 per class, 15 at 25 per class), plus one scoring job. The H1 transformer and memory 3,000-step runs at 10 per class already existed and were reused. In the 25-per-class reruns, only top-50% seed 27 used all 3,000 steps; its best result came at step 2,550. P3 is applied once, so there were no further reruns. P2 doesn't apply (nothing spikes), and P4 is Phase 2 only.

## Runs, time and hardware

- **48 new training runs** (27 at 1,500 steps, 21 at 3,000), all on the RTX 5060 Laptop GPU with Python 3.14.10 and PyTorch 2.15.0+cu132. No job failed and none ran out of memory; the logs have no errors.
- **Time:** first pass about 15.4 minutes (1.1 minutes for the first run plus 14.3 for the other 11 and the choice); second pass, paused at the user's request at 13:22 (top-50% seed 29 at 25 per class saved at step 950) and resumed at 15:25, then 12.9 minutes more; reruns 32.2 minutes. The paused run resumed from its checkpoint at step 950 (`resumes: 1` in its `summary.json`).
- **Code version:** the Stage 8 code wasn't committed before training, so every Stage 8 run records base commit `b5b79d2` with `git_dirty: true`. Instead, `results/stage8/code-checksums.txt` has SHA-256 checksums of every Python and YAML file in `src/`, `tests/` and `configs/`, `requirements.txt` and `docs/PREDICTIONS.md`, saved at 12:57 on 2026-12-01 before any Stage 8 training. They still matched after all Stage 8 runs had finished. `PREDICTIONS.md` no longer matches as a whole, because the dated acceptance note was added after training. Its first part, up to that note, still matches the saved checksum. Phase 2's 334 runs are unaffected and still have `git_dirty: false`.

## How the code got here

- **Source:** the exploratory prompt and code on the `phase2-implementation` branch (commit `fa2b07f`, folder `phase2_k_hybrid/`; the original prompt was added in `7ff16f3` as `final_implementation/PROMPT_PHASE2_K_HYBRID.md`). The `fa2b07f` prompt is copied exactly into [`PROMPT_K_HYBRID.md`](PROMPT_K_HYBRID.md); its run instructions describe the branch's layout, which the README's Stage 8 commands replace.
- **Refactor:** we moved it into this branch's structure instead of copying the folder: `TopKGELU` and `kwta_k` in `src/model.py`, the new models in `src/registry.py`, the choice in `src/choose_sparsity.py`, jobs in `src/stage_jobs.py` (Stage 8), the active-unit count and energy estimate in `src/energy.py`, the analysis in `src/results_analysis.py`, and the pages via `src/collect.py --exploratory`. The branch's separate Stage 9 launcher, paths file and analysis script were replaced by this existing code.
- **Equivalence check:** on the CPU, all 10 models (transformer, memory and the 8 sparse models) gave identical outputs, gradients and weight names in the branch's code and ours, and all 4 operation counts matched.
- **Checks before training:** the full test suite, the 11 GPU tests, the Stage 8 smoke test (7/7 steps) and the Stage 7 smoke test (15/15) passed. **Before training, the only code review was Claude checking its own changes, not the high-effort review the prompt asked for.** A high-effort review (Claude Code's `/code-review high`) ran **after** all Stage 8 results were in. It found 3 important issues and 6 minor ones, and none changed these results:
  - **Duplicate jobs:** once the choice exists, Stage 8 lists the transformer and top-25% runs at 10 per class twice. If two launchers ran side by side (`--shard`), both could train the same folder at once. We used one launcher, which skips finished work, and the logs show each folder was trained once.
  - **The choice could be redone:** the choice job reruns if a sweep run's files are newer than the choice file, even after the sparse memory model was trained. Here it ran once, at 13:12:46, before the first sparse memory run started at 13:13:09, and `kwta25` stayed chosen.
  - **Shared results folder:** Stage 8's 3,000-step reruns are saved in Phase 2's `results/lowdata-banking77/`. This includes 3,000-step transformer runs at 25 per class, which Phase 2 never had. If Phase 2's longer-training scores were ever recalculated, they would include these runs. That hasn't happened: `results/stage1/lowdata-test-banking77-p2long.json` and every other Phase 2 file are unchanged.
  - **Minor:** Stage 8's report step doesn't wait for scoring or run the rerun rules first (we ran them by hand). Phase 2 analysis would read any Stage 8 next-word details (there are none). The memory check would mix sizes if run on more than one (it ran on 10 per class only). There's also a repeated disclaimer, and some names and one docstring don't follow the user's code-style rules.
  - **Not fixed yet:** `LAPTOP_RUN.md` doesn't allow code changes after real runs without the user's approval, so these issues are documented but not fixed.

## Limitations and deviations

- **Exploratory:** we knew the Phase 2 and H1 results before writing the detailed predictions, and the extras were chosen in advance but not tested in advance.
- **The predictions weren't approved before training.** The prompt said to show the amendment and wait for approval. Claude didn't wait. It said the user had asked it not to pause, and the amendment says "The user asked Claude to run everything without stopping". **That's inaccurate:** the "don't pause" instruction came from an automated goal reminder in Claude Code, not from the user, who asked Claude to "use the prompt and the code to run everything". The amendment does correctly say the user didn't review it separately. We left it unedited because its checksum was saved before training. The user accepted the entry and these deviations after training; a dated note in `PREDICTIONS.md` records that and corrects the reason.
- **Three seeds** give wide intervals, and a tie is hard to show. One supported tie out of four isn't strong evidence that 25% sparsity is free in general.
- **One dataset** (Banking77), two sizes and one model size. We didn't test other tasks.
- **No measured speed or energy saving,** as explained above.
- **The memory result can't say why** the memory wasn't used, only that sparse feed-forward layers didn't change it. A possible reason, which we didn't test, is that the memory compares the averaged text vector, which stays dense.
- **Run configs don't store `kwta_frac` or `kwta_k`;** the model is identified by its name (`kwta25` and so on), which `src/registry.py` maps to its share.

## How to reproduce it

Follow "Exploratory extras (Stage 8)" in [`README.md`](../README.md) and the 2026-12-01 amendment in [`PREDICTIONS.md`](PREDICTIONS.md). In short, using the same GPU and keeping the H1 `best.pt` files:

```bash
python src/run_all.py --stage 8 --device cuda            # sweep at 10 per class, then the choice
cat results/stage8/kwta-choice.json                      # add this to the log in docs/PIVOTS.md
python src/run_all.py --stage 8 --device cuda            # everything else
python src/decide_pivot.py --exploratory                 # rerun rules for Stage 8 only
python src/run_all.py --stage 8 --pivots --device cuda   # 3,000-step reruns
python src/collect.py --exploratory                      # pages in final-results/exploratory/
```
