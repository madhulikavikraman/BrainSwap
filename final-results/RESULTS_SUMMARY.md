# Results summary

Every task that wasn't dropped has a verdict.

## H1. Few labeled examples: intent / topic classification

This is a standard benchmark. Verdict: **not supported**

**What happened**

- Banking77, 10 per class: memory − transformer: 0.37 accuracy (points), 95% interval [-0.10, +0.84]. not supported (negligible size). Source: stage1/lowdata-test-banking77.json
- Banking77, 25 per class: memory − transformer: -0.38 accuracy (points), 95% interval [-1.94, +1.17]. not supported (negligible size). Source: stage1/lowdata-test-banking77.json
- 20 Newsgroups, 10 per class: memory − transformer: 0.17 accuracy (points), 95% interval [-0.44, +0.78]. not supported (negligible size). Source: stage1/lowdata-test-20ng.json
- 20 Newsgroups, 25 per class: memory − transformer: 0.40 accuracy (points), 95% interval [-0.83, +1.64]. not supported (negligible size). Source: stage1/lowdata-test-20ng.json
- CLINC150, 5 per class: memory − transformer: 0.05 accuracy (points), 95% interval [-0.26, +0.36]. not supported (negligible size). Source: stage5/lowdata-test-clinc150.json

**Controls**

- Banking77, 10 per class: memory − wider transformer (size-matched): 0.16 accuracy (points), 95% interval [-2.70, +3.03]. not supported (negligible size). Source: stage1/lowdata-test-banking77.json, stage2/lowdata-test-banking77.json
- Banking77, 10 per class: memory − nearest-neighbour lookup on frozen transformer features: 0.08 accuracy (points), 95% interval [-0.75, +0.90]. not supported (negligible size). Source: controls-banking77/controls-n10-seed27-p2/summary.json, controls-banking77/controls-n10-seed28-p2/summary.json, controls-banking77/controls-n10-seed29-p2/summary.json, stage1/lowdata-test-banking77.json
- Banking77, 10 per class: memory − soft lookup on frozen transformer features: 0.10 accuracy (points), 95% interval [-0.56, +0.76]. not supported (negligible size). Source: controls-banking77/controls-n10-seed27-p2/summary.json, controls-banking77/controls-n10-seed28-p2/summary.json, controls-banking77/controls-n10-seed29-p2/summary.json, stage1/lowdata-test-banking77.json
- Banking77, 10 per class: memory − word-frequency features + logistic regression: 2.48 accuracy (points), 95% interval [+0.49, +4.47]. supported. Source: controls-banking77/controls-n10-seed27-p2/summary.json, controls-banking77/controls-n10-seed28-p2/summary.json, controls-banking77/controls-n10-seed29-p2/summary.json, stage1/lowdata-test-banking77.json
- Banking77, 25 per class: memory − wider transformer (size-matched): 0.01 accuracy (points), 95% interval [-2.33, +2.35]. not supported (negligible size). Source: stage1/lowdata-test-banking77.json, stage2/lowdata-test-banking77.json
- Banking77, 25 per class: memory − nearest-neighbour lookup on frozen transformer features: -1.27 accuracy (points), 95% interval [-2.89, +0.35]. not supported. Source: controls-banking77/controls-n25-seed27-p2/summary.json, controls-banking77/controls-n25-seed28-p2/summary.json, controls-banking77/controls-n25-seed29-p2/summary.json, stage1/lowdata-test-banking77.json
- Banking77, 25 per class: memory − soft lookup on frozen transformer features: -1.35 accuracy (points), 95% interval [-2.45, -0.25]. opposite. Source: controls-banking77/controls-n25-seed27-p2/summary.json, controls-banking77/controls-n25-seed28-p2/summary.json, controls-banking77/controls-n25-seed29-p2/summary.json, stage1/lowdata-test-banking77.json
- Banking77, 25 per class: memory − word-frequency features + logistic regression: 2.33 accuracy (points), 95% interval [+1.48, +3.17]. supported. Source: controls-banking77/controls-n25-seed27-p2/summary.json, controls-banking77/controls-n25-seed28-p2/summary.json, controls-banking77/controls-n25-seed29-p2/summary.json, stage1/lowdata-test-banking77.json
- 20 Newsgroups, 10 per class: memory − wider transformer (size-matched): 0.03 accuracy (points), 95% interval [-2.46, +2.51]. not supported (negligible size). Source: stage1/lowdata-test-20ng.json, stage2/lowdata-test-20ng.json
- 20 Newsgroups, 10 per class: memory − nearest-neighbour lookup on frozen transformer features: 0.49 accuracy (points), 95% interval [-0.05, +1.02]. not supported (negligible size). Source: controls-20ng/controls-n10-seed27-p2/summary.json, controls-20ng/controls-n10-seed28-p2/summary.json, controls-20ng/controls-n10-seed29-p2/summary.json, stage1/lowdata-test-20ng.json
- 20 Newsgroups, 10 per class: memory − soft lookup on frozen transformer features: 0.54 accuracy (points), 95% interval [+0.10, +0.97]. supported (negligible size). Source: controls-20ng/controls-n10-seed27-p2/summary.json, controls-20ng/controls-n10-seed28-p2/summary.json, controls-20ng/controls-n10-seed29-p2/summary.json, stage1/lowdata-test-20ng.json
- 20 Newsgroups, 10 per class: memory − word-frequency features + logistic regression: -13.32 accuracy (points), 95% interval [-14.06, -12.57]. opposite. Source: controls-20ng/controls-n10-seed27-p2/summary.json, controls-20ng/controls-n10-seed28-p2/summary.json, controls-20ng/controls-n10-seed29-p2/summary.json, stage1/lowdata-test-20ng.json
- 20 Newsgroups, 25 per class: memory − wider transformer (size-matched): 0.39 accuracy (points), 95% interval [-2.91, +3.70]. not supported (negligible size). Source: stage1/lowdata-test-20ng.json, stage2/lowdata-test-20ng.json
- 20 Newsgroups, 25 per class: memory − nearest-neighbour lookup on frozen transformer features: 1.50 accuracy (points), 95% interval [-0.79, +3.78]. not supported. Source: controls-20ng/controls-n25-seed27-p2/summary.json, controls-20ng/controls-n25-seed28-p2/summary.json, controls-20ng/controls-n25-seed29-p2/summary.json, stage1/lowdata-test-20ng.json
- 20 Newsgroups, 25 per class: memory − soft lookup on frozen transformer features: 0.40 accuracy (points), 95% interval [-2.08, +2.89]. not supported (negligible size). Source: controls-20ng/controls-n25-seed27-p2/summary.json, controls-20ng/controls-n25-seed28-p2/summary.json, controls-20ng/controls-n25-seed29-p2/summary.json, stage1/lowdata-test-20ng.json
- 20 Newsgroups, 25 per class: memory − word-frequency features + logistic regression: -13.13 accuracy (points), 95% interval [-18.16, -8.09]. opposite. Source: controls-20ng/controls-n25-seed27-p2/summary.json, controls-20ng/controls-n25-seed28-p2/summary.json, controls-20ng/controls-n25-seed29-p2/summary.json, stage1/lowdata-test-20ng.json
- CLINC150, 5 per class: memory − wider transformer (size-matched): 0.32 accuracy (points), 95% interval [-1.35, +1.99]. not supported (negligible size). Source: stage5/lowdata-test-clinc150.json
- CLINC150, 5 per class: memory − nearest-neighbour lookup on frozen transformer features: 0.07 accuracy (points), 95% interval [-0.39, +0.52]. not supported (negligible size). Source: controls-clinc150/controls-n5-seed27-p2/summary.json, controls-clinc150/controls-n5-seed28-p2/summary.json, controls-clinc150/controls-n5-seed29-p2/summary.json, stage5/lowdata-test-clinc150.json
- CLINC150, 5 per class: memory − soft lookup on frozen transformer features: 0.04 accuracy (points), 95% interval [-0.29, +0.38]. not supported (negligible size). Source: controls-clinc150/controls-n5-seed27-p2/summary.json, controls-clinc150/controls-n5-seed28-p2/summary.json, controls-clinc150/controls-n5-seed29-p2/summary.json, stage5/lowdata-test-clinc150.json
- CLINC150, 5 per class: memory − word-frequency features + logistic regression: -0.30 accuracy (points), 95% interval [-3.54, +2.93]. not supported (negligible size). Source: controls-clinc150/controls-n5-seed27-p2/summary.json, controls-clinc150/controls-n5-seed28-p2/summary.json, controls-clinc150/controls-n5-seed29-p2/summary.json, stage5/lowdata-test-clinc150.json

**Other comparisons**

- Banking77, 10 per class: memory − transformer, longer training (P3): 0.37 accuracy (points), 95% interval [-0.10, +0.84]. not supported (negligible size). Source: stage1/lowdata-test-banking77-p2long.json
- 20 Newsgroups, 25 per class: memory − transformer, longer training (P3): 0.57 accuracy (points), 95% interval [-0.90, +2.05]. not supported (negligible size). Source: stage1/lowdata-test-20ng-p2long.json
- CLINC150, 5 per class: memory − transformer, longer training (P3): 0.10 accuracy (points), 95% interval [-0.33, +0.52]. not supported (negligible size). Source: stage5/lowdata-test-clinc150-p2long.json
- Banking77: gain at 10 − gain at 25 per class: 0.75 accuracy (points), 95% interval [-0.70, +2.20]. not supported (negligible size). Source: stage1/lowdata-test-banking77.json
- 20 Newsgroups: gain at 10 − gain at 25 per class: -0.23 accuracy (points), 95% interval [-1.64, +1.17]. not supported (negligible size). Source: stage1/lowdata-test-20ng.json
- 10 per class: Banking77 gain − 20 Newsgroups gain: 0.20 accuracy (points), 95% interval [-0.71, +1.11]. not supported (negligible size). Source: stage1/lowdata-test-20ng.json, stage1/lowdata-test-banking77.json
- 25 per class: Banking77 gain − 20 Newsgroups gain: -0.79 accuracy (points), 95% interval [-2.49, +0.91]. not supported (negligible size). Source: stage1/lowdata-test-20ng.json, stage1/lowdata-test-banking77.json

**Diagnostics**

- Banking77, 10 per class: the most-retrieved example has the true label 1.1% of the time and the predicted label 1.1%. The average retrieval spreads its weight over about 738 of 770 stored examples. Accuracy: 70.2% unchanged, 70.2% with memory zeroed and 70.2% with labels shuffled. For two classes with swapped labels, accuracy goes from 71.5% to 71.5% (source: stage3/memory-banking77.json).
- Banking77, 25 per class: the most-retrieved example has the true label 1.3% of the time and the predicted label 1.2%. The average retrieval spreads its weight over about 1825 of 1925 stored examples. Accuracy: 80.6% unchanged, 80.7% with memory zeroed and 80.7% with labels shuffled. For two classes with swapped labels, accuracy goes from 81.0% to 81.0% (source: stage3/memory-banking77.json).
- Worked example (Banking77, 10 per class, seed 27): "Why is there a random withdrawal in my app?" is cash_withdrawal_not_recognised, and the model said cash_withdrawal_not_recognised. Top retrieved examples: "I purchased something and already received it, why hasn't the money taken out?" (reverted_card_payment?, weight 0.00); "I just found out from the seller that my money didn't go through. I checked my account and it was deducted at first b..." (reverted_card_payment?, weight 0.00); "I already got my item but just got my money back" (reverted_card_payment?, weight 0.00).
- Worked example (Banking77, 10 per class, seed 27): "Can the card be mailed and used in Europe?" is country_support, and the model said transfer_timing. Top retrieved examples: "How can I find out where the funds are flow?" (verify_source_of_funds, weight 0.00); "What is my source of funds?" (verify_source_of_funds, weight 0.00); "How do I find out where my funds came from?" (verify_source_of_funds, weight 0.00).
- Worked example (Banking77, 10 per class, seed 27): "how can i change my details" is edit_personal_details, and the model said edit_personal_details. Top retrieved examples: "Why did you charge me extra?" (extra_charge_on_statement, weight 0.00); "Is it okay to hold money in multiple currencies?" (fiat_currency_support, weight 0.00); "Why do I see an extra €1 charge on my statement?" (extra_charge_on_statement, weight 0.00).
- 20 Newsgroups, 10 per class: the most-retrieved example has the true label 5.3% of the time and the predicted label 5.0%. The average retrieval spreads its weight over about 194 of 200 stored examples. Accuracy: 18.4% unchanged, 18.4% with memory zeroed and 18.4% with labels shuffled. For two classes with swapped labels, accuracy goes from 17.7% to 17.7% (source: stage3/memory-20ng.json).
- 20 Newsgroups, 25 per class: the most-retrieved example has the true label 5.4% of the time and the predicted label 4.9%. The average retrieval spreads its weight over about 472 of 500 stored examples. Accuracy: 28.1% unchanged, 28.0% with memory zeroed and 28.0% with labels shuffled. For two classes with swapped labels, accuracy goes from 28.2% to 28.2% (source: stage3/memory-20ng.json).
- Worked example (20 Newsgroups, 10 per class, seed 27): "Do I assume correctly from the above aricle that your mother has a historyy of cancer? I was just wondeing, since you..." is sci.med, and the model said rec.motorcycles. Top retrieved examples: "First off, let me congratulate you for not posting a flame about "You sick perverts, you are immoral, you are all goi..." (talk.religion.misc, weight 0.01); "There is a rite like this described in Joseph Campbell's _Occidental_Mythology_. He also described levels of initiati..." (talk.religion.misc, weight 0.01); "DROPLET VOL 1, No 11, Part 3 D R O P L E T From The Vast Ocean Of The Miraculous Qur'an Translations from the Arabic ..." (talk.religion.misc, weight 0.01).
- Worked example (20 Newsgroups, 10 per class, seed 27): "Hah. Newbie bait. Everyone knows the first motorcycle wasn't built until 1893 - there _were_ no pre-'80's motorcycles..." is rec.motorcycles, and the model said comp.windows.x. Top retrieved examples: "and bill james is not? yeah. sure. do you own "the bill james players rating book"?" (rec.sport.baseball, weight 0.01); "Yeah Valentine, how many rings does Clemens have? Nothin' like good old fashioned Canadian logic... BTW: The only goo..." (rec.sport.baseball, weight 0.01); "You probably need an X server running on top of MS DOS. I use Desqview/X but any MS-DOS X server should do. --" (comp.graphics, weight 0.01).
- Worked example (20 Newsgroups, 10 per class, seed 27): "I believe it's legal to send DES code or equipment from the US to Canada with no export license. I think this is the ..." is sci.crypt, and the model said comp.os.ms-windows.misc. Top retrieved examples: "My family has never been particularly religious - singing Christmas carols is about the limit for them. Thus I've nev..." (soc.religion.christian, weight 0.01); "Frank, I got your mailing on early historical references to Christianity. I'd like to respond, but I lost your addres..." (soc.religion.christian, weight 0.01); "I've sent the article. In terms of the group discussion, I wanted to point out that "non-liberal education" (head in ..." (soc.religion.christian, weight 0.01).
- CLINC150, 5 per class: the most-retrieved example has the true label 0.3% of the time and the predicted label 0.4%. The average retrieval spreads its weight over about 727 of 750 stored examples. Accuracy: 67.6% unchanged, 67.7% with memory zeroed and 67.6% with labels shuffled. For two classes with swapped labels, accuracy goes from 69.0% to 68.9% (source: stage5/memory-clinc150.json).
- Worked example (CLINC150, 5 per class, seed 27): "where do i go to get that work tax form thing" is w2, and the model said taxes. Top retrieved examples: "is it going to rain today" (weather, weight 0.00); "is sparks experiencing bad weather right now" (weather, weight 0.00); "what is today's high temperature predicted to be" (weather, weight 0.00).
- Worked example (CLINC150, 5 per class, seed 27): "who is the person that brought you to life" is who_made_you, and the model said who_made_you. Top retrieved examples: "how would they say say goodbye in hawaii" (translate, weight 0.00); "can you translate where's the bar into irish for me" (translate, weight 0.00); "how do they say hello in germany" (translate, weight 0.00).
- Worked example (CLINC150, 5 per class, seed 27): "what type of fuel does this car utilize" is gas_type, and the model said gas_type. Top retrieved examples: "does bar tartine in san francisco take reservations" (accept_reservations, weight 0.00); "does the zen garden in la take reservations" (accept_reservations, weight 0.00); "do they take reservations at bar tartine" (accept_reservations, weight 0.00).
- Unstable training (rule P1, validation scores): lowdata-hpool-n25-seed27-p2 in lowdata-banking77/n25: best validation accuracy 0.7513, final 0.7005 (source: pivots.json).
- Unstable training (rule P1, validation scores): lowdata-hpool+hmem-n25-seed28-p2 in lowdata-banking77/n25: best validation accuracy 0.7948, final 0.7130 (source: pivots.json).
- Unstable training (rule P1, validation scores): lowdata-hpool-n5-seed28-p2 in lowdata-clinc150/n5: best validation accuracy 0.6040, final 0.4950 (source: pivots.json).

**Why:** We tested whether a transformer that can look up its labeled training examples classifies better when labels are scarce. It didn't: the five differences from the transformer ranged from -0.38 to +0.40 accuracy points, every interval included 0, and all five were negligible in size, so this is not evidence of a gain. The size-matched wider transformer scored about the same, so we saw no sign that extra parameters helped, and on 20 Newsgroups simple word-frequency features beat the memory model by about 13 points. The diagnostics show the models barely used their memory: the top retrieved example had the correct label about as often as random guessing would (1.1-1.3% on Banking77, 5.3-5.4% on 20 Newsgroups and 0.3% on CLINC150), retrieval spread its weight over almost every stored example, and clearing the memory or shuffling its labels changed average accuracy by less than 0.1 points (at most 0.23 for any one seed). Those memory changes test this directly, so we can say the trained models made almost no use of what was stored, but we can't say why training didn't teach them to use it. It's like an open-book exam where the student never opens the book.

Full results: [H1.md](H1.md)

## H2. New intents at test time, no retraining

This is a targeted capability test. Verdict: **supported**

**What happened**

- 1 new example per intent: open memory, unseen intents, vs 0: 16.33 accuracy (points), 95% interval [+7.69, +24.96]. supported. Source: stage5/open-intents.json
- 5 new examples per intent: open memory, unseen intents, vs 0: 26.57 accuracy (points), 95% interval [+15.96, +37.18]. supported. Source: stage5/open-intents.json
- 10 new examples per intent: open memory, unseen intents, vs 0: 31.70 accuracy (points), 95% interval [+20.53, +42.87]. supported. Source: stage5/open-intents.json

**Controls**

- 1 new example per intent: open memory − class-average lookup on frozen transformer features, unseen intents: 0.59 accuracy (points), 95% interval [-15.20, +16.38]. not supported (negligible size). Source: stage5/open-intents.json
- 1 new example per intent: open memory − transformer fine-tuned on the new examples, unseen intents: 7.10 accuracy (points), 95% interval [-4.64, +18.84]. not supported. Source: stage5/open-intents.json
- 5 new examples per intent: open memory − class-average lookup on frozen transformer features, unseen intents: 3.61 accuracy (points), 95% interval [-8.83, +16.05]. not supported. Source: stage5/open-intents.json
- 5 new examples per intent: open memory − transformer fine-tuned on the new examples, unseen intents: -22.72 accuracy (points), 95% interval [-46.95, +1.52]. not supported. Source: stage5/open-intents.json
- 10 new examples per intent: open memory − class-average lookup on frozen transformer features, unseen intents: 3.15 accuracy (points), 95% interval [-5.90, +12.20]. not supported. Source: stage5/open-intents.json
- 10 new examples per intent: open memory − transformer fine-tuned on the new examples, unseen intents: -35.99 accuracy (points), 95% interval [-53.92, -18.05]. opposite. Source: stage5/open-intents.json

**Other comparisons**

- 1 new example per intent: open memory − nearest-neighbour lookup, unseen intents (the informative comparison): 4.81 accuracy (points), 95% interval [-10.35, +19.98]. not supported. Source: stage5/open-intents.json
- 1 new example per intent: open memory, unseen intents, vs 0, longer training (P3): 15.56 accuracy (points), 95% interval [+7.64, +23.47]. supported. Source: stage5/open-intents-p2long.json
- 1 new example per intent: open memory − nearest-neighbour lookup, longer training (P3): 3.89 accuracy (points), 95% interval [-10.15, +17.93]. not supported. Source: stage5/open-intents-p2long.json
- 5 new examples per intent: open memory − nearest-neighbour lookup, unseen intents (the informative comparison): -3.67 accuracy (points), 95% interval [-20.63, +13.28]. not supported. Source: stage5/open-intents.json
- 5 new examples per intent: open memory, unseen intents, vs 0, longer training (P3): 27.44 accuracy (points), 95% interval [+24.17, +30.71]. supported. Source: stage5/open-intents-p2long.json
- 5 new examples per intent: open memory − nearest-neighbour lookup, longer training (P3): -2.93 accuracy (points), 95% interval [-12.37, +6.50]. not supported. Source: stage5/open-intents-p2long.json
- 10 new examples per intent: open memory − nearest-neighbour lookup, unseen intents (the informative comparison): -10.90 accuracy (points), 95% interval [-25.54, +3.75]. not supported. Source: stage5/open-intents.json
- 10 new examples per intent: open memory, unseen intents, vs 0, longer training (P3): 33.36 accuracy (points), 95% interval [+28.48, +38.25]. supported. Source: stage5/open-intents-p2long.json
- 10 new examples per intent: open memory − nearest-neighbour lookup, longer training (P3): -9.35 accuracy (points), 95% interval [-17.87, -0.84]. opposite. Source: stage5/open-intents-p2long.json

**Diagnostics**

- 1 new example per intent: for unseen-intent test questions, the top retrieved item comes from any new intent 15.3% of the time, and from the correct one 8.7% (median rank of the best correct item: 93.7). Accuracy over all intents: 51.7% unchanged, 1.3% with memory zeroed and 1.3% with labels shuffled. For two classes with swapped labels, accuracy goes from 22.3% to 0.3% (source: stage5/open-intents.json).
- 5 new examples per intent: for unseen-intent test questions, the top retrieved item comes from any new intent 42.4% of the time, and from the correct one 22.3% (median rank of the best correct item: 13.3). Accuracy over all intents: 54.5% unchanged, 1.3% with memory zeroed and 1.0% with labels shuffled. For two classes with swapped labels, accuracy goes from 32.5% to 0.6% (source: stage5/open-intents.json).
- 10 new examples per intent: for unseen-intent test questions, the top retrieved item comes from any new intent 55.2% of the time, and from the correct one 29.5% (median rank of the best correct item: 5.0). Accuracy over all intents: 56.0% unchanged, 1.3% with memory zeroed and 1.0% with labels shuffled. For two classes with swapped labels, accuracy goes from 35.0% to 0.5% (source: stage5/open-intents.json).

**Why:** We tested whether a memory model could recognise intents it never trained on after a few examples of each were added to its memory. It did better than 0% on unseen intents (16.3%, 26.6% and 31.7% accuracy with 1, 5 and 10 new examples), so the prediction is supported, but that is a low bar because the plain transformer can't output these labels at all. The more useful comparison is with nearest-neighbor lookup on frozen transformer features, and we found no advantage: the differences were +4.8, -3.7 and -10.9 points, all with intervals that include 0, and with longer training the memory was 9.4 points worse at 10 examples (interval -17.9 to -0.8). Briefly fine-tuning the transformer reached 49.3% at 5 examples and 67.7% at 10, though only the difference at 10 is clear from its interval, and the memory model was also less accurate on the seen intents (about 69-71%, against 85% for the transformer). Unlike in H1, the model clearly used its memory: clearing it cut accuracy over all intents to about 1.3%, and swapping two intents' labels nearly removed accuracy on them. Its retrieval was often wrong, though (with 10 new examples, the top result came from the correct intent 29.5% of the time), which suggests that poor matches limit accuracy, but we didn't test that directly.

Full results: [H2.md](H2.md)

## H3. Noisy or partial inputs

This is a targeted capability test. Verdict: **not supported**

**What happened**

- Banking77, 25 per class, missing words: memory's advantage at 60% − at 0%: 0.68 accuracy (points), 95% interval [-0.54, +1.90]. not supported (negligible size). Source: stage5/corruption-banking77.json
- Banking77, 25 per class, typos: memory's advantage at 60% − at 0%: 0.36 accuracy (points), 95% interval [-7.12, +7.83]. not supported (negligible size). Source: stage5/corruption-banking77.json
- Banking77, 25 per class, shortened text: memory's advantage at 60% − at 0%: -0.05 accuracy (points), 95% interval [-0.46, +0.35]. not supported (negligible size). Source: stage5/corruption-banking77.json
- 20 Newsgroups, 25 per class, missing words: memory's advantage at 60% − at 0%: 0.54 accuracy (points), 95% interval [-0.51, +1.60]. not supported (negligible size). Source: stage5/corruption-20ng.json
- 20 Newsgroups, 25 per class, typos: memory's advantage at 60% − at 0%: 2.50 accuracy (points), 95% interval [-0.14, +5.13]. not supported. Source: stage5/corruption-20ng.json
- 20 Newsgroups, 25 per class, shortened text: memory's advantage at 60% − at 0%: 0.49 accuracy (points), 95% interval [-2.21, +3.19]. not supported (negligible size). Source: stage5/corruption-20ng.json

**Controls**

- Banking77, 25 per class, missing words: the same, against the wider transformer: 0.19 accuracy (points), 95% interval [-3.41, +3.80]. not supported (negligible size). Source: stage5/corruption-banking77.json
- Banking77, 25 per class, typos: the same, against the wider transformer: 3.23 accuracy (points), 95% interval [+2.50, +3.95]. supported. Source: stage5/corruption-banking77.json
- Banking77, 25 per class, shortened text: the same, against the wider transformer: 0.19 accuracy (points), 95% interval [-3.25, +3.64]. not supported (negligible size). Source: stage5/corruption-banking77.json
- Banking77, 10 per class, missing words: the same, against the wider transformer: -1.32 accuracy (points), 95% interval [-3.09, +0.45]. not supported. Source: stage5/corruption-banking77.json
- Banking77, 10 per class, typos: the same, against the wider transformer: -1.09 accuracy (points), 95% interval [-3.93, +1.75]. not supported. Source: stage5/corruption-banking77.json
- Banking77, 10 per class, shortened text: the same, against the wider transformer: -1.31 accuracy (points), 95% interval [-4.13, +1.51]. not supported. Source: stage5/corruption-banking77.json
- 20 Newsgroups, 25 per class, missing words: the same, against the wider transformer: 0.66 accuracy (points), 95% interval [-1.46, +2.78]. not supported (negligible size). Source: stage5/corruption-20ng.json
- 20 Newsgroups, 25 per class, typos: the same, against the wider transformer: 1.93 accuracy (points), 95% interval [-4.56, +8.41]. not supported. Source: stage5/corruption-20ng.json
- 20 Newsgroups, 25 per class, shortened text: the same, against the wider transformer: 0.98 accuracy (points), 95% interval [-2.06, +4.02]. not supported (negligible size). Source: stage5/corruption-20ng.json
- 20 Newsgroups, 10 per class, missing words: the same, against the wider transformer: 0.71 accuracy (points), 95% interval [-0.95, +2.36]. not supported (negligible size). Source: stage5/corruption-20ng.json
- 20 Newsgroups, 10 per class, typos: the same, against the wider transformer: -0.75 accuracy (points), 95% interval [-2.41, +0.92]. not supported (negligible size). Source: stage5/corruption-20ng.json
- 20 Newsgroups, 10 per class, shortened text: the same, against the wider transformer: 1.14 accuracy (points), 95% interval [-1.69, +3.97]. not supported. Source: stage5/corruption-20ng.json

**Other comparisons**

- Banking77, 10 per class, missing words: memory's advantage at 60% − at 0%: -0.14 accuracy (points), 95% interval [-0.87, +0.59]. not supported (negligible size). Source: stage5/corruption-banking77.json
- Banking77, 10 per class, typos: memory's advantage at 60% − at 0%: -2.90 accuracy (points), 95% interval [-7.06, +1.26]. not supported. Source: stage5/corruption-banking77.json
- Banking77, 10 per class, shortened text: memory's advantage at 60% − at 0%: -0.49 accuracy (points), 95% interval [-0.98, +0.00]. not supported (negligible size). Source: stage5/corruption-banking77.json
- 20 Newsgroups, 10 per class, missing words: memory's advantage at 60% − at 0%: -0.28 accuracy (points), 95% interval [-1.22, +0.67]. not supported (negligible size). Source: stage5/corruption-20ng.json
- 20 Newsgroups, 10 per class, typos: memory's advantage at 60% − at 0%: -1.05 accuracy (points), 95% interval [-5.24, +3.13]. not supported. Source: stage5/corruption-20ng.json
- 20 Newsgroups, 10 per class, shortened text: memory's advantage at 60% − at 0%: -0.19 accuracy (points), 95% interval [-1.88, +1.51]. not supported (negligible size). Source: stage5/corruption-20ng.json

**Diagnostics**

- Banking77, 25 per class, missing words: the most-retrieved example has the true label 1.3% of the time at 0% damage, 1.3% of the time at 10% damage, 1.4% of the time at 30% damage, 1.4% of the time at 60% damage (source: stage5/corruption-banking77.json).
- Banking77, 25 per class, typos: the most-retrieved example has the true label 1.3% of the time at 0% damage, 1.0% of the time at 10% damage, 1.1% of the time at 30% damage, 1.3% of the time at 60% damage (source: stage5/corruption-banking77.json).
- Banking77, 25 per class, shortened text: the most-retrieved example has the true label 1.3% of the time at 0% damage, 1.2% of the time at 10% damage, 1.3% of the time at 30% damage, 1.2% of the time at 60% damage (source: stage5/corruption-banking77.json).
- 20 Newsgroups, 25 per class, missing words: the most-retrieved example has the true label 5.4% of the time at 0% damage, 5.4% of the time at 10% damage, 5.4% of the time at 30% damage, 5.2% of the time at 60% damage (source: stage5/corruption-20ng.json).
- 20 Newsgroups, 25 per class, typos: the most-retrieved example has the true label 5.4% of the time at 0% damage, 4.8% of the time at 10% damage, 4.7% of the time at 30% damage, 5.0% of the time at 60% damage (source: stage5/corruption-20ng.json).
- 20 Newsgroups, 25 per class, shortened text: the most-retrieved example has the true label 5.4% of the time at 0% damage, 5.3% of the time at 10% damage, 5.2% of the time at 30% damage, 5.3% of the time at 60% damage (source: stage5/corruption-20ng.json).

**Why:** We tested whether looking up stored examples makes the model more robust when words are missing, misspelled or cut off. None of the six main comparisons shows the memory's advantage growing with damage, because every interval includes 0. The largest result was +2.5 points for typos on 20 Newsgroups (interval -0.1 to +5.1). Against the size-matched wider transformer it was +1.9 points with a very wide interval (-4.6 to +8.4), so we can't credit the memory for it. One control comparison was supported (Banking77 typos, +3.2 points against the wider transformer), but the memory's gain over the standard transformer was only +0.4, so this mostly reflects the wider transformer losing more accuracy. At every damage level, the top retrieved example had the correct label only about as often as random guessing would (about 1% on Banking77 and 5% on 20 Newsgroups), which suggests that retrieval wasn't restoring the damaged text.

Full results: [H3.md](H3.md)

## H4. Associative recall (synthetic key-value lookup)

This is a targeted capability test. Verdict: **not supported**

**What happened**

- Accuracy drop from 4 to 256 pairs: 64 learned memory slots − transformer: 11.49 accuracy (points), 95% interval [-9.17, +32.15]. not supported. Source: recall/recall-attn-seed27-p2/summary.json, recall/recall-attn-seed28-p2/summary.json, recall/recall-attn-seed29-p2/summary.json, recall/recall-bank64-seed27-p2/summary.json, recall/recall-bank64-seed28-p2/summary.json, recall/recall-bank64-seed29-p2/summary.json
- Accuracy drop from 4 to 256 pairs: 64 learned memory slots, two lookup rounds − transformer: -1.99 accuracy (points), 95% interval [-12.90, +8.92]. not supported. Source: recall/recall-attn-seed27-p2/summary.json, recall/recall-attn-seed28-p2/summary.json, recall/recall-attn-seed29-p2/summary.json, recall/recall-bank64+steps2-seed27-p2/summary.json, recall/recall-bank64+steps2-seed28-p2/summary.json, recall/recall-bank64+steps2-seed29-p2/summary.json

**Other comparisons**

- Accuracy drop from 4 to 256 pairs: 64 learned memory slots − transformer, longer training (P3): 14.95 accuracy (points), 95% interval [+0.20, +29.69]. opposite. Source: recall/recall-attn-seed27-p2long/summary.json, recall/recall-attn-seed28-p2long/summary.json, recall/recall-attn-seed29-p2long/summary.json, recall/recall-bank64-seed27-p2long/summary.json, recall/recall-bank64-seed28-p2long/summary.json, recall/recall-bank64-seed29-p2long/summary.json
- Accuracy drop from 4 to 256 pairs: 64 learned memory slots, two lookup rounds − transformer, longer training (P3): -30.90 accuracy (points), 95% interval [-48.15, -13.65]. supported. Source: recall/recall-attn-seed27-p2long/summary.json, recall/recall-attn-seed28-p2long/summary.json, recall/recall-attn-seed29-p2long/summary.json, recall/recall-bank64+steps2-seed27-p2long/summary.json, recall/recall-bank64+steps2-seed28-p2long/summary.json, recall/recall-bank64+steps2-seed29-p2long/summary.json

**Diagnostics**

pending

**Why:** We tested whether memory slots or repeated lookups lose less accuracy as a list of key-value pairs grows from 4 to 256. Neither prediction was supported, and the planned measure (the drop from 4 to 256 pairs) can mislead: every model scored below 1% at 256 pairs, so a model that starts lower has less to lose. With longer training (rule P3, a secondary result that doesn't change the verdict), the two-round model's smaller drop was supported, but this doesn't show better recall, because its average accuracy at 4 pairs was only 53.0%, against 84.0% for the transformer. By contrast, 64 memory slots with one lookup round had the highest average accuracy at 4, 16 and 64 pairs (98.9%, 32.1% and 7.3%, against 84.0%, 9.3% and 2.3% for the transformer), yet had a larger drop because it started higher; that comparison is exploratory because we chose it after seeing the results, so it needs its own planned test. The three models had matched parameter counts, so size is unlikely to explain the differences. The plan had no separate diagnostic for this task, so we don't know why the models behaved this way.

Full results: [H4.md](H4.md)

## H5. Next-word prediction on 20 Newsgroups

This is a standard benchmark. Verdict: **not supported**

**What happened**

- Memory effect, fixed sharpness (64 slots − no slots): 11.52 perplexity, 95% interval [+6.84, +16.19]. opposite. Source: stage1/generation-test-20ng.json, stage2/generation-test-20ng.json
- Memory effect, learned sharpness (64 slots − no slots): 11.37 perplexity, 95% interval [+6.40, +16.35]. opposite. Source: stage1/generation-test-20ng.json, stage2/generation-test-20ng.json

**Other comparisons**

- Sharpness effect without slots: 0.07 perplexity, 95% interval [-0.00, +0.15]. descriptive (negligible size). Source: stage1/generation-test-20ng.json, stage2/generation-test-20ng.json
- Sharpness effect with 64 slots: -0.07 perplexity, 95% interval [-0.39, +0.25]. descriptive (negligible size). Source: stage1/generation-test-20ng.json, stage2/generation-test-20ng.json
- Code and starting-weight effect: 7.08 perplexity, 95% interval [+4.69, +9.46]. descriptive. Source: stage1/generation-test-20ng.json, stage2/generation-test-20ng.json
- Code effect with the transformer's starting weights: -0.89 perplexity, 95% interval [-2.89, +1.11]. descriptive (negligible size). Source: stage1/generation-test-20ng.json, stage2/generation-test-20ng.json
- 16 learned memory slots − no slots: 7.01 perplexity, 95% interval [+6.43, +7.59]. descriptive. Source: stage2/generation-test-20ng.json
- 256 learned memory slots − no slots: 13.07 perplexity, 95% interval [+9.62, +16.52]. descriptive. Source: stage2/generation-test-20ng.json
- 64 learned memory slots, two lookup rounds − no slots: 11.35 perplexity, 95% interval [+9.42, +13.28]. descriptive. Source: stage2/generation-test-20ng.json

**Diagnostics**

- 16 learned memory slots: 45.8% of attention goes to the slots, and an average of 0.0 of 16 slots per layer are unused (source: stage3/slots-20ng.json).
- 256 learned memory slots: 78.3% of attention goes to the slots, and an average of 0.0 of 256 slots per layer are unused (source: stage3/slots-20ng.json).
- 64 learned memory slots: 63.6% of attention goes to the slots, and an average of 0.0 of 64 slots per layer are unused (source: stage3/slots-20ng.json).
- 64 learned memory slots, learned sharpness: 64.3% of attention goes to the slots, and an average of 0.0 of 64 slots per layer are unused (source: stage3/slots-20ng.json).
- 64 learned memory slots, two lookup rounds: 42.7% of attention goes to the slots, and an average of 0.0 of 64 slots per layer are unused (source: stage3/slots-20ng.json).

**Why:** We tested whether learned memory slots improve next-word prediction. They made it worse: perplexity rose by 11.5 with fixed sharpness and 11.4 with learned sharpness (about 8%, and both intervals are above 0), which is the opposite of the prediction. Separating the effects shows that learned sharpness made almost no difference (+0.07 without slots and -0.07 with them). Our memory-layer code without slots was 7.1 worse than the transformer, but that gap nearly disappeared (-0.9, with an interval that includes 0) when we used the transformer's starting weights, which suggests that most of it comes from the starting weights rather than from the code. Slots clearly received attention (about 64% of it with 64 slots) and none were unused, so the problem isn't that the model ignored them. Perplexity also rose as we added slots, which suggests they draw attention away from the text, but we didn't test that directly.

Full results: [H5.md](H5.md)

## S1. Few labeled examples: classification

This is a standard benchmark. Verdict: **not supported**

**What happened**

- Banking77, 10 per class: spiking − non-spiking: -4.75 accuracy (points), 95% interval [-9.33, -0.18]. not supported. Source: stage4/lowdata-test-banking77.json
- Banking77, 25 per class: spiking − non-spiking: -2.51 accuracy (points), 95% interval [-4.59, -0.43]. not supported. Source: stage4/lowdata-test-banking77.json
- 20 Newsgroups, 10 per class: spiking − non-spiking: -0.46 accuracy (points), 95% interval [-5.40, +4.49]. not supported (negligible size). Source: stage4/lowdata-test-20ng.json
- 20 Newsgroups, 25 per class: spiking − non-spiking: 0.80 accuracy (points), 95% interval [-2.24, +3.84]. not supported (negligible size). Source: stage4/lowdata-test-20ng.json

**Other comparisons**

- Banking77, 10 per class: spiking − non-spiking, longer training (P3): -3.70 accuracy (points), 95% interval [-7.14, -0.26]. not supported. Source: stage4/lowdata-test-banking77-p2long.json
- Banking77, 25 per class: spiking − non-spiking, longer training (P3): 0.01 accuracy (points), 95% interval [-11.78, +11.81]. not supported (negligible size). Source: stage4/lowdata-test-banking77-p2long.json
- 20 Newsgroups, 25 per class: spiking − non-spiking, longer training (P3): 1.67 accuracy (points), 95% interval [-5.04, +8.39]. not supported. Source: stage4/lowdata-test-20ng-p2long.json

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

**Why:** We tested whether the spiking network is about as accurate as its non-spiking twin when labels are scarce (tie margin 2 points), and we can't show a tie in any of the four main comparisons. On Banking77 the spiking network was lower by 4.8 points at 10 examples per class and 2.5 points at 25, and both intervals are below 0, but they reach inside the 2-point margin, so the rule's verdict is 'not supported' rather than 'opposite'. The 20 Newsgroups differences were small (-0.5 and +0.8) but their intervals were too wide to show a tie, and longer training didn't show one either. Both networks were far less accurate than the transformer (for example, 11.5% and 16.2% against 69.6% on Banking77 at 10 per class) and the word-frequency baseline, so neither is competitive here. Gradients stayed small (at most 50 before clipping) and the spiking units kept firing, so we found no sign of exploding gradients or silent units, but that doesn't explain the low scores. Both networks reached about 89.5-89.6% test accuracy on AG News, which has a much larger training set, so they may need more data, but that is a different dataset and we didn't test this directly.

Full results: [S1.md](S1.md)

## S2. Accuracy vs estimated energy (sentiment)

This is a targeted capability test. Verdict: **not supported**

**What happened**

- SST-2: spiking − non-spiking accuracy: -1.34 accuracy (points), 95% interval [-7.36, +4.68]. not supported. Source: stage5/lowdata-test-sst2.json
- SST-2: spiking ÷ non-spiking estimated energy: 0.86 ratio, 95% interval [+0.86, +0.86]. opposite. Source: stage5/lowdata-test-sst2.json
- IMDB: spiking − non-spiking accuracy (settings chosen by rule P2): 7.51 accuracy (points), 95% interval [-1.48, +16.49]. not supported. Source: stage5/lowdata-test-imdb-p2tuned.json
- IMDB: spiking ÷ non-spiking estimated energy (settings chosen by rule P2): 0.86 ratio, 95% interval [+0.86, +0.86]. opposite. Source: stage5/lowdata-test-imdb-p2tuned.json

**Other comparisons**

- SST-2: spiking − non-spiking accuracy, longer training (P3): -0.76 accuracy (points), 95% interval [-6.22, +4.69]. not supported (negligible size). Source: stage5/lowdata-test-sst2-p2long.json
- SST-2: spiking ÷ non-spiking estimated energy, longer training (P3): 0.86 ratio, 95% interval [+0.86, +0.86]. opposite. Source: stage5/lowdata-test-sst2-p2long.json
- IMDB: spiking − non-spiking accuracy (original settings): -1.06 accuracy (points), 95% interval [-5.67, +3.54]. not supported. Source: stage5/lowdata-test-imdb.json
- IMDB: spiking − non-spiking accuracy (settings chosen by rule P2), longer training (P3): 7.26 accuracy (points), 95% interval [-2.64, +17.16]. not supported. Source: stage5/lowdata-test-imdb-p2tunedlong.json
- IMDB: spiking ÷ non-spiking estimated energy (original settings): 0.86 ratio, 95% interval [+0.85, +0.86]. opposite. Source: stage5/lowdata-test-imdb.json
- IMDB: spiking ÷ non-spiking estimated energy (settings chosen by rule P2), longer training (P3): 0.86 ratio, 95% interval [+0.86, +0.86]. opposite. Source: stage5/lowdata-test-imdb-p2tunedlong.json

**Diagnostics**

- SST-2: share of units that spike per token, without padding: layer 1: 10.4%, layer 2: 19.4%, layer 3: 16.5%, layer 4: 19.8% (source: stage5/lowdata-test-sst2.json).
- IMDB (settings chosen by rule P2): share of units that spike per token, without padding: layer 1: 19.4%, layer 2: 17.3%, layer 3: 15.6%, layer 4: 15.1% (source: stage5/lowdata-test-imdb-p2tuned.json).

**Why:** We tested whether the spiking network matches its non-spiking twin in accuracy (within 1 point) while using less than half of its estimated energy. We couldn't show a tie on either dataset: the SST-2 difference was -1.3 points (interval -7.4 to +4.7) and the IMDB difference was +7.5 points (interval -1.5 to +16.5), so both are uncertain. The energy prediction was wrong: the estimated ratio (from operation counts, not measured on hardware) was 0.86 on both datasets, a saving of about 14% rather than more than 50%. We expected this before any results, because only about 15% of the network's operations can use spikes and the feed-forward layers do full multiplications in both models. On IMDB the original settings failed (five of six runs met rule P2), so we tested 27 settings using validation data from one seed of the spiking network and then reran both models with the best one. Because the spiking network chose the setting, the IMDB comparison may favor it, and results still varied a lot between seeds: the twin stayed at 50% on one seed, so this doesn't show that spiking is better.

Full results: [S2.md](S2.md)

## S3. Long inputs: accuracy, time and memory vs length

This is a targeted capability test. Verdict: **mixed**

**What happened**

- transformer: time slope, 1k–4k tokens (above 1.5, or out of memory): pending log-log slope, 95% interval pending. supported (ran out of GPU memory). Source: stage5/scaling.json
- transformer: peak memory slope, 1k–4k tokens (above 1.5, or out of memory): pending log-log slope, 95% interval pending. supported (ran out of GPU memory). Source: stage5/scaling.json
- spiking network: time slope, 1k–4k tokens (within 0.8–1.2): 1.18 log-log slope, 95% interval [+1.11, +1.24]. not supported. Source: stage5/scaling.json
- spiking network: peak memory slope, 1k–4k tokens (within 0.8–1.2): 0.91 log-log slope, 95% interval n/a. supported. Source: stage5/scaling.json
- non-spiking twin: time slope, 1k–4k tokens (within 0.8–1.2): 1.21 log-log slope, 95% interval [+1.17, +1.26]. not supported. Source: stage5/scaling.json
- non-spiking twin: peak memory slope, 1k–4k tokens (within 0.8–1.2): 0.91 log-log slope, 95% interval n/a. supported. Source: stage5/scaling.json

**Diagnostics**

- transformer ran out of GPU memory at 4096 tokens with a batch of 4 (source: stage5/scaling.json).

**Why:** We measured how training time and GPU memory grow with text length (up to 4,096 byte tokens) for the transformer and the two recurrent models. The transformer ran out of memory at 4,096 tokens, so both of its predictions are supported by the planned out-of-memory rule, and the tables show its slopes as 'pending' because they can't be calculated without that measurement. The recurrent models' memory growth was within the predicted range (slope 0.91), although that rests on one measurement per length, but their time slopes weren't supported because their intervals go above the limit of 1.2 (1.18 for the spiking network, interval 1.11 to 1.24, and 1.21 for the twin, interval 1.17 to 1.26). The verdict is therefore mixed. The recurrent models used less memory and could handle 4,096 tokens, but they were about 41-44 times slower per training step than the transformer at 512 tokens and 14-15 times slower at 2,048, and the spiking network and its twin behaved almost identically, so spiking wasn't what saved memory. We left out the accuracy training because it would have taken about 28 hours based on the measured times (batch size 4, training only), so this task says nothing about accuracy on long texts.

Full results: [S3.md](S3.md)

## S4. Early decisions on partial input (streaming)

This is a targeted capability test. Verdict: **supported**

**What happened**

- Banking77, transformer: cost at 100% ÷ at 10% of the text, measured time (above 5): 11.50 ratio, 95% interval [+7.04, +15.97]. supported. Source: stage5/streaming-banking77.json
- Banking77, transformer: cost at 100% ÷ at 10% of the text, operation count (above 5): 10.58 ratio, 95% interval [+10.58, +10.58]. supported. Source: stage5/streaming-banking77.json
- Banking77, spiking network: cost at 100% ÷ at 10% of the text, measured time (within 0.8–1.25): 0.99 ratio, 95% interval [+0.96, +1.03]. supported. Source: stage5/streaming-banking77.json
- Banking77, spiking network: cost at 100% ÷ at 10% of the text, operation count (within 0.8–1.25): 1.00 ratio, 95% interval [+1.00, +1.00]. supported. Source: stage5/streaming-banking77.json
- Banking77, non-spiking twin: cost at 100% ÷ at 10% of the text, measured time (within 0.8–1.25): 1.00 ratio, 95% interval [+0.97, +1.02]. supported. Source: stage5/streaming-banking77.json
- Banking77, non-spiking twin: cost at 100% ÷ at 10% of the text, operation count (within 0.8–1.25): 1.00 ratio, 95% interval [+1.00, +1.00]. supported. Source: stage5/streaming-banking77.json
- IMDB, transformer: cost at 100% ÷ at 10% of the text, measured time (above 5): 10.84 ratio, 95% interval [+8.59, +13.10]. supported. Source: stage5/streaming-imdb.json
- IMDB, transformer: cost at 100% ÷ at 10% of the text, operation count (above 5): 10.58 ratio, 95% interval [+10.58, +10.58]. supported. Source: stage5/streaming-imdb.json
- IMDB, spiking network (settings chosen by rule P2): cost at 100% ÷ at 10% of the text, measured time (within 0.8–1.25): 1.00 ratio, 95% interval [+0.98, +1.02]. supported. Source: stage5/streaming-imdb.json
- IMDB, spiking network (settings chosen by rule P2): cost at 100% ÷ at 10% of the text, operation count (within 0.8–1.25): 1.00 ratio, 95% interval [+1.00, +1.00]. supported. Source: stage5/streaming-imdb.json
- IMDB, non-spiking twin (settings chosen by rule P2): cost at 100% ÷ at 10% of the text, measured time (within 0.8–1.25): 1.01 ratio, 95% interval [+0.97, +1.04]. supported. Source: stage5/streaming-imdb.json
- IMDB, non-spiking twin (settings chosen by rule P2): cost at 100% ÷ at 10% of the text, operation count (within 0.8–1.25): 1.00 ratio, 95% interval [+1.00, +1.00]. supported. Source: stage5/streaming-imdb.json

**Diagnostics**

pending

**Why:** We tested whether the recurrent models can update a decision at a constant cost as each word arrives, while the transformer has to reread everything so far. All 12 main comparisons are supported: the transformer's cost rose about 11 times between 10% and 100% of the text, while the recurrent models' cost stayed the same (a ratio of about 1.0), both in measured time and in operation counts. The spiking network and its twin behaved the same way, so this benefit comes from carrying a state from word to word rather than from spiking. For a batch of 64 texts, one recurrent update took about 0.42 ms, against about 16.3 ms for the transformer to reread 128 tokens. Processing all 128 tokens one at a time would take roughly 54 ms (128 updates, a calculation rather than a measurement), so the benefit depends on needing an answer after each new word, like keeping a running total instead of adding up the whole list each time. Cheap updates didn't make the answers better: with the full text, accuracy was 81.4% for the transformer, against 16.6% for the spiking network and 19.1% for the twin on Banking77, and 80.3%, 69.9% and 62.4% on IMDB (with the IMDB setting chosen by rule P2).

Full results: [S4.md](S4.md)

## S5. Next-word prediction on 20 Newsgroups

This is a standard benchmark. Verdict: **not supported**

**What happened**

- 20 Newsgroups: spiking − non-spiking: 7.02 perplexity, 95% interval [-7.62, +21.65]. not supported. Source: stage4/generation-test-20ng.json

**Other comparisons**

- 20 Newsgroups: spiking − non-spiking, longer training (P3): -0.02 perplexity, 95% interval [-15.13, +15.10]. not supported (negligible size). Source: stage4/generation-test-20ng-p2long.json

**Diagnostics**

- 20 Newsgroups: share of units that spike per token, without padding: layer 1: 28.3%, layer 2: 25.9%, layer 3: 29.2%, layer 4: 36.0% (source: stage4/generation-test-20ng.json).
- gen-20ng, spiking network: the largest gradient norm before clipping was 2.16 (source: gen-20ng/*-p2/metrics.jsonl).
- gen-20ng, non-spiking twin: the largest gradient norm before clipping was 3.54 (source: gen-20ng/*-p2/metrics.jsonl).

**Why:** We tested whether the spiking network is worse than its non-spiking twin at predicting the next word. Its average perplexity was 7.0 points higher (190.6 against 183.6), but the interval runs from -7.6 to +21.7, so this result isn't supported and doesn't show a tie either. With longer training (rule P3), the difference nearly disappeared (-0.02, interval -15.1 to +15.1), but that interval is still too wide to show a tie. The same-size transformer scored 134.6, much better than both recurrent models. The spiking network's average loss was higher than the twin's, and the transformer's was lower than both, at every text position we checked, so the gaps weren't limited to one part of the text. Between 26% and 36% of units fired per token and gradients stayed small, which rules out silent units and exploding gradients but doesn't explain the gap to the transformer.

Full results: [S5.md](S5.md)

## Terms

- **β (beta):** sharpness of a lookup (inverse temperature): higher = focuses on fewer items
- **PPL:** perplexity: how surprised the model is by the next word on average (lower is better)
- **macro-F1:** per-class F1 score averaged over classes, so rare classes count as much as common ones
- **CI:** 95% confidence interval
- **MAC / AC:** multiply-accumulate / accumulate-only operation (energy estimates, Horowitz 2014)
- **kNN:** k-nearest-neighbour lookup
- **TF-IDF:** word counts weighted by how rare each word is across documents
