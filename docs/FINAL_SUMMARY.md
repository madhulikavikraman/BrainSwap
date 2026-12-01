# BrainSwap Phase 2: final summary

CSCI-544, Group 27 (2026-12-01). Source files are in `results/`. For full explanations, controls and scores, see [`RESULTS_SUMMARY.md`](../final-results/RESULTS_SUMMARY.md).

## The short answer

We tested two brain-inspired ideas, **memory lookup** and **spiking units**, in ten tasks. Mostly, they didn't help. Our contribution is a map of where each one helps, where it doesn't, and what explains that when our checks can tell.

- **Helped, but not because of spiking:** recurrent networks (which read one word at a time) update decisions at a constant cost per new word (S4) and use less GPU memory on long texts (S3). The non-spiking version did the same. Both trained much more slowly on long texts and were usually less accurate than the transformer.
- **Didn't help:** stored examples gave no clear gain with few labels (H1) or damaged text (H3). Learned memory slots made next-word prediction **worse** (H5). Spiking saved about 14% of estimated energy, not over 50% (S2).
- **Supported, but not a clear win:** memory recognized new intents (what a message is asking for) without retraining, but showed **no advantage over nearest-neighbor lookup** (H2).
- **Unclear:** we couldn't show spiking and non-spiking accuracy tie (S1, S2), or that spiking is worse at next-word prediction (S5). H4's planned measure can mislead (see **Why**).

## What we did

- **Two ideas:** memory looks up stored labeled examples or *learned slots* (vectors learned in training) by similarity, the idea behind Hopfield networks. Spiking units send 0 or 1. Their **twin** is identical, but its units send values between 0 and 1. The transformer is the reference model.
- **Matched comparisons:** models in each main comparison share seeds (random starting points), data and training limits. Controls include a size-matched transformer, nearest-neighbor lookup (the most similar stored examples) and word-frequency features.
- **Tests:** H1, H5, S1 and S5 are **standard** benchmarks. H2–H4 and S2–S4 are **targeted** tests, where the idea should matter.
- **Verdicts:** we wrote the predictions before any Phase 2 results. Verdicts use 95% paired-t intervals over 3 seeds (5 for H1; S3 uses repeated timings). **"Not supported" isn't a tie**: a tie needs the whole interval inside its margin. "Opposite" means clearly against the prediction. "Negligible" means under 1 accuracy point or 2% perplexity. *Perplexity* is how surprised a model is by the next word (lower is better).

## Main results

Brackets are 95% intervals. Differences are in accuracy points unless noted. B77-10 means Banking77 with 10 examples per class; 20NG is 20 Newsgroups. Every main comparison is listed.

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

† The original settings failed, so we used validation data from one **spiking** seed to choose new ones. This may favor spiking (Appendix A).

**No task was dropped.** We left out only S3's descriptive accuracy training, estimated at about 28 hours, so S3's verdict covers time and memory only.

## Memory vs sharpness (H5)

**The slots, not learned sharpness, made perplexity worse**, by about 8% with either fixed or learned sharpness. *Sharpness* is how strongly a lookup focuses on its best matches. Learning it made a negligible difference with or without slots. Without slots, our code was also worse than the transformer. Starting weights seem to explain most of that gap (Appendix B).

## Why

- **Memory:** clearing H1's memory or shuffling its labels barely changed accuracy, so the models made almost no use of it. We don't know why they didn't learn to use it. H3's retrieval was near random at every damage level. H2's memory was used, but its matches were often wrong, which may limit it. H5's slots were used, and may draw attention away from the text. We didn't test either explanation directly. H1's memory also didn't clearly beat the size-matched transformer, and fine-tuning beat H2's memory with 10 new examples.
- **H4 can mislead:** every model scored below 1% at 256 pairs, so one that starts lower has less to lose. With longer training, two lookup rounds had a "supported" smaller drop, but **not better recall**.
- **Spiking:** S1 and S5 showed no silent units or exploding gradients, but that doesn't explain the low scores. The twin had the same benefits in S3 and S4, so they come from recurrence, not spiking. Appendix B has the details.

## Accuracy, size, speed and memory use

These are ranges across the classification datasets tested, for inference with batches of 64 on the RTX 5060. [`EFFICIENCY.md`](../final-results/EFFICIENCY.md) lists every model.

| Classifier | Parameters | Examples per second | Peak GPU memory (MiB) |
| --- | --- | --- | --- |
| Transformer | 3.8–8.3M | 3,742–4,004 | 123–140 |
| Memory of labeled examples | 4.0–8.5M | 3,206–3,762 | 126–175 |
| Spiking network / twin | 3.8–8.3M | 1,753–1,793 | 71–89 |

Recurrent models were usually less accurate than the transformer. They used less memory on long texts, but trained 14–44 times more slowly at 512–2,048 tokens. They're useful when you need an answer after every word. Spiking's energy saving was **estimated, not measured**. Appendix C has accuracy, timing and energy numbers.

## Compared with Phase 1 and the midterm

- **Phase 1:** all 19 reproduction checks passed (`stage1/REPRO_REPORT.md`). As before, stored examples gave no clear gain and slots made perplexity worse. S5 can't confirm the midterm prediction that spiking is worse at next-word prediction.
- **Every midterm promise listed in `PLAN.md` was kept:** test-set scoring, extra seeds and lookup controls; the no-memory, fixed-sharpness control and slot tests; spiking on 20NG and Banking77; and accuracy, size and speed comparisons.

## Limitations

- **Statistics:** three seeds give wide intervals. Tie margins (±2 points for S1, ±1 for S2) were set in advance. Nothing is corrected for multiple comparisons.
- **Reruns** followed rules set in advance, never test results. IMDB needed new settings and is still unstable. We reran 11 comparisons with longer training and report both versions (Appendix A).
- **The rebuilt spiking models aren't an exact match.** On AG News (seed 27), the twin scored 89.61% (expected 88.83–89.15%) and spiking scored 89.54% (expected 88.57–89.53%). Both are above their ranges. The cause isn't confirmed, so the spiking results apply to this rebuilt version (Appendix D).
- **Energy estimates** use operation counts and published 45 nm chip costs. They leave out memory traffic, normalization and element-wise operations.

## How to reproduce it

- **Setup:** RTX 5060 Laptop GPU (8 GB), driver 620.73.04, Python 3.14.10, PyTorch 2.15.0+cu132, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1 and datasets 5.2.0. `results/laptop-packages.txt` has the full list.
- **Commits:** we committed results between stages, so the hashes differ, but the code, settings and package requirements are the same. All 334 training runs used this GPU and have `git_dirty: false`. Training runs, the learning check, and the S3 and S4 measurements record their hash. Test scores, controls, diagnostics and speed tests don't, so for those we use our Git history and run order.
  - Stages 1–2: `98487b9`; Stage 3: `1594c74`; Stage 4: `f687ffc`
  - Stage 5: `e04fdc0` (CLINC150, H2 and S2), `1051e45` (H3), `92e6297` (H4), `24a8976` (S3) and `808654c` (S4)
  - Stage 6: `1e20924`
- **Recreate the tables and figures:** `python scripts/run_all.py --stage 7`. To rerun the experiments, follow [`LAPTOP_RUN.md`](LAPTOP_RUN.md).

## AI use

We used AI (Anthropic's Claude, through Claude Code) to help with the code, run and check the experiments, and write the explanations and this summary. [`AI_PROMPTS.md`](AI_PROMPTS.md) combines the three setup prompts with the request that started the laptop run. **It's an edited version, not the exact setup prompts.** The originals are in `final_implementation/` at commit `6ba4f42`. Only that one request is quoted exactly, and it links to the detailed instructions in [`LAPTOP_RUN.md`](LAPTOP_RUN.md). No other chat messages are included. **Before submitting, the team should check whether the course needs the exact prompts or any others.**

---

# Appendix

## A. Settings, reruns and missing values

† After the original settings failed, we chose new ones using validation data from one **spiking** seed, so this may favor spiking. Test accuracy for seeds 27 / 28 / 29 was 78.1 / 61.2 / 70.3% (spiking) and 74.1 / 50.0 / 63.0% (twin). With the original settings, the difference was −1.06 [−5.67, 3.54] (`stage5/lowdata-test-imdb.json`).

We left out S3's descriptive accuracy training, estimated at **about 28 hours** (training only, from times with batches of 4). Its verdict covers time and memory only. The tables say `pending` for those scores and for the transformer's slopes, which can't be calculated after it ran out of memory. They also say `pending` for H4 and S4 diagnostics, which weren't planned.

Rerun rules are in [`PIVOTS.md`](PIVOTS.md):

- **Unstable training (P1):** three learned-query pooling runs, one of them with memory, are reported without reruns.
- **Failed training (P2):** five of six IMDB spiking and twin runs failed. We tested 27 settings on spiking seed 27 (validation only; scores in `lowdata-imdb/*p2grid*/metrics.jsonl`), then reran both models with the best: slope 2, threshold 1.0, truncation 16. One twin seed stayed at 50%. S2's IMDB threshold test used the original settings (50–51% accuracy), so it can't show a useful energy trade-off.
- **Best result at or near the training limit (P3):** we reran 11 comparisons with a higher limit and report both versions. The original limits remain the headline. With longer training, H2 memory was 9.4 points worse than nearest-neighbor lookup with 10 examples [−17.9, −0.8], and H4's one-round drop was 14.9 points larger than the transformer's [0.2, 29.7].
- **No advantage over nearest-neighbor lookup (P4):** H2 with 5 and 10 new examples, reported without tuning.

## B. Details behind the explanations

**H5: memory vs sharpness.** Phase 1 mixed the effects of slots, sharpness and starting weights, so we tested them separately (`stage1` and `stage2/generation-test-20ng.json`):

- **Slots:** 64 slots raised perplexity by about 11.5 (8%) with either fixed or learned sharpness. In exploratory tests, 16 slots, 256 slots and two lookup rounds were also worse than no slots.
- **Learned sharpness:** negligible differences of +0.07 [−0.00, 0.15] without slots and −0.07 [−0.39, 0.25] with them.
- **Starting weights:** without slots, our code was 7.1 [4.7, 9.5] worse than the transformer. With the transformer's starting weights, the difference was −0.9 [−2.9, 1.1], which suggests they explain most of that gap.

**Controls and diagnostics:**

- **H1 and H3:** in H1, retrieved labels were about as accurate as random guesses, and clearing the memory or shuffling its labels changed average accuracy by less than 0.1 points (at most 0.23 for any one seed). This shows the models barely used what was stored, but not why they didn't learn to use it. A size-matched transformer scored about the same, and word-frequency features beat memory by about 13 points on 20NG. In H3, retrieval was near random at every damage level (`stage3/memory-*.json`, `stage5/memory-clinc150.json`, `stage5/corruption-*.json`).
- **H2:** this memory was used: clearing it cut accuracy across all intents to 1.3%. But with 10 new examples, its top match was from the correct intent only 29.5% of the time. This suggests poor matches limit it, but we didn't test that directly. Briefly fine-tuning the transformer reached 67.7% on unseen intents, against 31.7% for memory (memory − fine-tuned: −36.0 [−53.9, −18.1]).
- **H4:** every model scored below 1% at 256 pairs, so one that starts lower has less to lose. With longer training (secondary), two lookup rounds had a "supported" smaller drop than the transformer (−30.9 [−48.2, −13.6]). **That isn't better recall:** at 4 pairs they averaged 53.0%, against its 84.0%. *Exploratory:* in those runs, one-round 64-slot models averaged 98.9 / 32.1 / 7.3% at 4 / 16 / 64 pairs, against the transformer's 84.0 / 9.3 / 2.3%. We chose this comparison after seeing the results, so it needs its own planned test (`recall/*-p2long/summary.json`).
- **H5:** about 64% of attention went to the 64 slots and none were unused, so they weren't ignored. They may draw attention away from the text, but we didn't test that directly (`stage3/slots-20ng.json`).
- **Spiking:** units kept firing and gradients stayed small in S1 and S5, which rules out silent units and exploding gradients but doesn't explain the low scores. Both networks reached 89.5–89.6% on the much larger AG News dataset, which suggests they need more data, but it isn't a direct test. In S3 and S4 the twin did the same, so the benefits come from recurrence, not spiking.

## C. Accuracy, timing and energy

- **Accuracy (transformer / spiking / twin):** B77-10 was 69.6 / 11.5 / 16.2%, SST-2 was 79.4 / 77.9 / 79.2%, and IMDB† was 80.3 / 69.9 / 62.4%. S5 perplexity was 134.6 / 190.6 / 183.6. The task tables have every score.
- **S3 training:** recurrent models took 41–44 times as long per step as the transformer at 512 tokens, and 14–15 times at 2,048. They used about one-half and one-sixth of its memory at those lengths.
- **S4 (batch of 64):** a recurrent update took about 0.42 ms. The transformer took about 16.3 ms to reread 128 tokens. Updating one at a time for all 128 would take roughly 54 ms (calculated), so this helps when you need an answer after each word. On full Banking77 texts, accuracy was only 16.6% (spiking) and 19.1% (twin), against 81.4% for the transformer.
- **Estimated energy per text (not measured), spiking / twin:** SST-2 was 259.6 / 302.4 µJ and IMDB† was 1,523.6 / 1,773.6 µJ. Only about 15% of operations can use spikes, so we expected the energy prediction to fail before we had any results ([`ENERGY.md`](../final-results/ENERGY.md)).

## D. AG News check and figure notes

Sources: `stage4/recurrent-check.json`, `stage4/lowdata-test-agnews.json`, `lowdata-agnews/` and the [work log](spiking-work-log.pdf).

- **AG News test accuracy (seed 27) was above both expected ranges:** the twin scored 89.61% (range 88.83–89.15%, original seed 27 88.82%), and spiking scored 89.54% (range 88.57–89.53%, original 89.59%). Both original seed 27 scores are also outside these three-seed ranges. Spiking − twin was −0.07 points here, +0.77 for the original seed 27 and +0.06 for the original averages. One seed can't show which is better, or a tie.
- **Training was stable but different:** there were no invalid losses, and gradient norms reached at most 70.5. Validation accuracy after epoch 1 (here / original) was 79.82 / 83.41% for spiking and 85.63 / 82.28% for the twin. The best epoch was 4 instead of 5. Learning 128 examples took 153 steps (spiking) and 231 (twin), against 60 or fewer in the log.
- **Possible causes, none confirmed:** narrow ranges checked with one seed, chance, missing log details, or different GPU or software. We chose to continue without tuning, so the spiking results apply to this rebuilt version.
- *Exploratory, checked after seeing the results:* without padding, spike rates were 6.6–24.2%. About 46.69 of 128 tokens are real words. Counting padding as inactive gives about 2.4–8.8%, close to the log's 2–9% for one validation batch. This suggests the log may have counted padding, but doesn't prove it.

- **Figures:** the line at 1.025 in S4's recurrent panel is the midpoint of the allowed 0.8–1.25 range, not a target. S3's comparison panel leaves out the transformer because it has no slopes.
