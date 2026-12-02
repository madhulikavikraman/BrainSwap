# Exploratory summary

These results are exploratory and don't change any Phase 2 verdict. Scores come from the test set. Energy values are estimates and were not measured. Nothing is corrected for multiple comparisons.

## KWTA. Exploratory: sparse feed-forward layers (k-winners-take-all)

These results are exploratory and don't change any Phase 2 verdict. Scores come from the test set. Energy values are estimates and were not measured. Nothing is corrected for multiple comparisons. Verdict: **mixed**

**What happened**

- Exploratory, Banking77, 10 per class: sparse transformer (top 25% of units) − transformer: 0.06 accuracy (points), 95% interval [-2.07, +2.20]. not supported (negligible size). Source: stage8/lowdata-test-banking77.json
- Exploratory, Banking77, 10 per class: sparse transformer (top 10% of units) − transformer: -0.83 accuracy (points), 95% interval [-3.75, +2.08]. not supported (negligible size). Source: stage8/lowdata-test-banking77.json
- Exploratory, Banking77, 25 per class: sparse transformer (top 25% of units) − transformer: 0.25 accuracy (points), 95% interval [-0.69, +1.18]. supported (negligible size). Source: stage8/lowdata-test-banking77.json
- Exploratory, Banking77, 25 per class: sparse transformer (top 10% of units) − transformer: -1.14 accuracy (points), 95% interval [-2.86, +0.59]. not supported. Source: stage8/lowdata-test-banking77.json

**Other comparisons**

- Exploratory, Banking77, 10 per class: sparse transformer (top 50% of units) − transformer: 0.22 accuracy (points), 95% interval [-1.50, +1.93]. descriptive (negligible size). Source: stage8/lowdata-test-banking77.json
- Exploratory, Banking77, 10 per class: sparse transformer (top 25% of units) − transformer, longer training (P3): 0.06 accuracy (points), 95% interval [-2.07, +2.20]. not supported (negligible size). Source: stage8/lowdata-test-banking77-p2long.json
- Exploratory, Banking77, 10 per class: sparse transformer (top 5% of units) − transformer: -1.79 accuracy (points), 95% interval [-3.62, +0.05]. descriptive. Source: stage8/lowdata-test-banking77.json
- Exploratory, Banking77, 25 per class: sparse transformer (top 50% of units) − transformer: -0.04 accuracy (points), 95% interval [-3.42, +3.33]. descriptive (negligible size). Source: stage8/lowdata-test-banking77.json
- Exploratory, Banking77, 25 per class: sparse transformer (top 50% of units) − transformer, longer training (P3): -0.12 accuracy (points), 95% interval [-4.07, +3.83]. descriptive (negligible size). Source: stage8/lowdata-test-banking77-p2long.json
- Exploratory, Banking77, 25 per class: sparse transformer (top 25% of units) − transformer, longer training (P3): 0.12 accuracy (points), 95% interval [-1.30, +1.54]. supported (negligible size). Source: stage8/lowdata-test-banking77-p2long.json
- Exploratory, Banking77, 25 per class: sparse transformer (top 10% of units) − transformer, longer training (P3): -1.27 accuracy (points), 95% interval [-3.22, +0.69]. not supported. Source: stage8/lowdata-test-banking77-p2long.json
- Exploratory, Banking77, 25 per class: sparse transformer (top 5% of units) − transformer: -2.16 accuracy (points), 95% interval [-4.75, +0.42]. descriptive. Source: stage8/lowdata-test-banking77.json
- Exploratory, Banking77, 25 per class: sparse transformer (top 5% of units) − transformer, longer training (P3): -2.29 accuracy (points), 95% interval [-4.34, -0.24]. descriptive. Source: stage8/lowdata-test-banking77-p2long.json

**Diagnostics**

- Exploratory, Banking77, 10 per class, sparse transformer (top 50% of units): 50.00 / 50.00 / 50.00 / 50.00% of feed-forward units were active by layer, without padding (source: stage8/lowdata-test-banking77.json).
- Exploratory, Banking77, 10 per class, sparse transformer (top 25% of units): 25.00 / 25.00 / 25.00 / 25.00% of feed-forward units were active by layer, without padding (source: stage8/lowdata-test-banking77.json).
- Exploratory, Banking77, 10 per class, sparse transformer (top 10% of units): 10.06 / 10.06 / 10.06 / 10.06% of feed-forward units were active by layer, without padding (source: stage8/lowdata-test-banking77.json).
- Exploratory, Banking77, 10 per class, sparse transformer (top 5% of units): 5.08 / 5.08 / 5.08 / 5.08% of feed-forward units were active by layer, without padding (source: stage8/lowdata-test-banking77.json).
- Exploratory, Banking77, 25 per class, sparse transformer (top 50% of units): 50.00 / 50.00 / 50.00 / 50.00% of feed-forward units were active by layer, without padding (source: stage8/lowdata-test-banking77.json).
- Exploratory, Banking77, 25 per class, sparse transformer (top 25% of units): 25.00 / 25.00 / 25.00 / 25.00% of feed-forward units were active by layer, without padding (source: stage8/lowdata-test-banking77.json).
- Exploratory, Banking77, 25 per class, sparse transformer (top 10% of units): 10.06 / 10.06 / 10.06 / 10.06% of feed-forward units were active by layer, without padding (source: stage8/lowdata-test-banking77.json).
- Exploratory, Banking77, 25 per class, sparse transformer (top 5% of units): 5.08 / 5.08 / 5.08 / 5.08% of feed-forward units were active by layer, without padding (source: stage8/lowdata-test-banking77.json).
- Exploratory, sparse transformer (top 50% of units): estimated energy ÷ transformer = 0.8462. This is calculated from operation counts at 128 tokens, not measured (source: src/energy.py).
- Exploratory, sparse transformer (top 25% of units): estimated energy ÷ transformer = 0.7692. This is calculated from operation counts at 128 tokens, not measured (source: src/energy.py).
- Exploratory, sparse transformer (top 10% of units): estimated energy ÷ transformer = 0.7233. This is calculated from operation counts at 128 tokens, not measured (source: src/energy.py).
- Exploratory, sparse transformer (top 5% of units): estimated energy ÷ transformer = 0.7079. This is calculated from operation counts at 128 tokens, not measured (source: src/energy.py).
- Unstable training (rule P1, validation scores): lowdata-kwta25-n10-seed27-p2 in hybrid-banking77/n10: best validation accuracy 0.6839, final 0.6301 (source: stage8/pivots.json).
- Unstable training (rule P1, validation scores): lowdata-kwta25+hmem-n10-seed28-p2 in hybrid-banking77/n10: best validation accuracy 0.6777, final 0.6249 (source: stage8/pivots.json).
- Unstable training (rule P1, validation scores): lowdata-kwta25-n10-seed27-p2 in kwta-banking77/n10: best validation accuracy 0.6839, final 0.6301 (source: stage8/pivots.json).
- Unstable training (rule P1, validation scores): lowdata-kwta05-n10-seed27-p2 in kwta-banking77/n10: best validation accuracy 0.6663, final 0.5938 (source: stage8/pivots.json).
- Unstable training (rule P1, validation scores): lowdata-kwta05-n10-seed28-p2 in kwta-banking77/n10: best validation accuracy 0.6591, final 0.5896 (source: stage8/pivots.json).
- Unstable training (rule P1, validation scores): lowdata-kwta50-n25-seed29-p2 in kwta-banking77/n25: best validation accuracy 0.7845, final 0.7326 (source: stage8/pivots.json).
- Unstable training (rule P1, validation scores): lowdata-kwta10-n25-seed28-p2 in kwta-banking77/n25: best validation accuracy 0.7855, final 0.6995 (source: stage8/pivots.json).
- Unstable training (rule P1, validation scores): lowdata-kwta05-n25-seed28-p2 in kwta-banking77/n25: best validation accuracy 0.7772, final 0.7098 (source: stage8/pivots.json).

**Why:** Exploratory. We tested whether a transformer that keeps only each word's largest feed-forward activations scores within 2 points of the full transformer on Banking77. Only one of the four predicted ties was supported: keeping the top 25% of units with 25 examples per class (+0.25 points, interval -0.69 to +1.18, and +0.12 with longer training). With 10 examples per class the same setting scored about the same (+0.06), but with 3 seeds the interval (-2.07 to +2.20) was slightly too wide to show a tie. Keeping only 10% or 5% of units cost about 1-2 points on average, so accuracy started to fall below about a quarter of the units. The top 25% setting has an estimated 23% lower energy, but that comes from operation counts; our code still does the full calculation, so nothing was measured or saved.

Full results: [KWTA.md](KWTA.md)

## HYBRID. Exploratory: sparse encoder × memory of labeled examples

These results are exploratory and don't change any Phase 2 verdict. Scores come from the test set. Energy values are estimates and were not measured. Nothing is corrected for multiple comparisons. Verdict: **not supported**

**What happened**

- Exploratory, Banking77, 10 per class: memory gain with the sparse transformer (top 25% of units) − memory gain with the transformer: -0.14 accuracy (points), 95% interval [-2.62, +2.34]. not supported (negligible size). Source: stage8/lowdata-test-banking77.json

**Other comparisons**

- Exploratory, Banking77, 10 per class: sparse transformer (top 25% of units) + memory of labeled examples − sparse transformer (top 25% of units): 0.10 accuracy (points), 95% interval [-1.57, +1.76]. not supported (negligible size). Source: stage8/lowdata-test-banking77.json
- Exploratory, Banking77, 10 per class: memory gain with the sparse transformer (top 25% of units) − memory gain with the transformer, longer training (P3): -0.14 accuracy (points), 95% interval [-2.62, +2.34]. not supported (negligible size). Source: stage8/lowdata-test-banking77-p2long.json
- Exploratory, Banking77, 10 per class: sparse transformer (top 25% of units) + memory of labeled examples − sparse transformer (top 25% of units), longer training (P3): 0.10 accuracy (points), 95% interval [-1.57, +1.76]. not supported (negligible size). Source: stage8/lowdata-test-banking77-p2long.json

**Diagnostics**

- Exploratory: the share of units was chosen on validation accuracy (sparse transformer (top 50% of units) 67.25%, sparse transformer (top 25% of units) 67.12%, sparse transformer (top 10% of units) 66.53%, sparse transformer (top 5% of units) 65.49%). Chosen: sparse transformer (top 25% of units) (source: stage8/kwta-choice.json).
- Exploratory, memory use in transformer + memory of labeled examples: the top retrieved example has the true label 1.07% of the time on average (1.95 / 0.62 / 0.65% by seed; chance is 1.30%). Above chance: no. Wiping or shuffling the memory costs up to 0.01 points. At least 1 point: no (source: stage8/memory-banking77.json).
- Exploratory, transformer + memory of labeled examples: Banking77, 10 per class: the most-retrieved example has the true label 1.1% of the time and the predicted label 1.1%. The average retrieval spreads its weight over about 738 of 770 stored examples. Accuracy: 70.2% unchanged, 70.2% with memory zeroed and 70.2% with labels shuffled. For two classes with swapped labels, accuracy goes from 71.5% to 71.5% (source: stage8/memory-banking77.json).
- Exploratory, transformer + memory of labeled examples: Worked example (Banking77, 10 per class, seed 27): "Why is there a random withdrawal in my app?" is cash_withdrawal_not_recognised, and the model said cash_withdrawal_not_recognised. Top retrieved examples: "I purchased something and already received it, why hasn't the money taken out?" (reverted_card_payment?, weight 0.00); "I just found out from the seller that my money didn't go through. I checked my account and it was deducted at first b..." (reverted_card_payment?, weight 0.00); "I already got my item but just got my money back" (reverted_card_payment?, weight 0.00).
- Exploratory, transformer + memory of labeled examples: Worked example (Banking77, 10 per class, seed 27): "Can the card be mailed and used in Europe?" is country_support, and the model said transfer_timing. Top retrieved examples: "How can I find out where the funds are flow?" (verify_source_of_funds, weight 0.00); "What is my source of funds?" (verify_source_of_funds, weight 0.00); "How do I find out where my funds came from?" (verify_source_of_funds, weight 0.00).
- Exploratory, transformer + memory of labeled examples: Worked example (Banking77, 10 per class, seed 27): "how can i change my details" is edit_personal_details, and the model said edit_personal_details. Top retrieved examples: "Why did you charge me extra?" (extra_charge_on_statement, weight 0.00); "Is it okay to hold money in multiple currencies?" (fiat_currency_support, weight 0.00); "Why do I see an extra €1 charge on my statement?" (extra_charge_on_statement, weight 0.00).
- Exploratory, memory use in sparse transformer (top 25% of units) + memory of labeled examples: the top retrieved example has the true label 1.14% of the time on average (2.01 / 0.81 / 0.58% by seed; chance is 1.30%). Above chance: no. Wiping or shuffling the memory costs up to 0.05 points. At least 1 point: no (source: stage8/memory-banking77.json).
- Exploratory, sparse transformer (top 25% of units) + memory of labeled examples: Banking77, 10 per class: the most-retrieved example has the true label 1.1% of the time and the predicted label 1.1%. The average retrieval spreads its weight over about 743 of 770 stored examples. Accuracy: 70.2% unchanged, 70.1% with memory zeroed and 70.1% with labels shuffled. For two classes with swapped labels, accuracy goes from 71.2% to 71.3% (source: stage8/memory-banking77.json).
- Exploratory, sparse transformer (top 25% of units) + memory of labeled examples: Worked example (Banking77, 10 per class, seed 27): "Why is there a random withdrawal in my app?" is cash_withdrawal_not_recognised, and the model said cash_withdrawal_not_recognised. Top retrieved examples: "I purchased something and already received it, why hasn't the money taken out?" (reverted_card_payment?, weight 0.00); "Was my transaction reverted with my card?" (reverted_card_payment?, weight 0.00); "I just found out from the seller that my money didn't go through. I checked my account and it was deducted at first b..." (reverted_card_payment?, weight 0.00).
- Exploratory, sparse transformer (top 25% of units) + memory of labeled examples: Worked example (Banking77, 10 per class, seed 27): "Can the card be mailed and used in Europe?" is country_support, and the model said transfer_timing. Top retrieved examples: "Why have I not yet received my virtual card?" (getting_virtual_card, weight 0.00); "Where's my virtual card" (getting_virtual_card, weight 0.00); "Why have I not received a virtual card yet?" (getting_virtual_card, weight 0.00).
- Exploratory, sparse transformer (top 25% of units) + memory of labeled examples: Worked example (Banking77, 10 per class, seed 27): "how can i change my details" is edit_personal_details, and the model said edit_personal_details. Top retrieved examples: "When I topped up the app has seemed to reverted it." (top_up_reverted, weight 0.00); "I thought crypto top up with something you offer. This is not working. The money has been deducted from my account. C..." (top_up_reverted, weight 0.00); "I wanted to know why a top-up I made has been reverted." (top_up_reverted, weight 0.00).
- Unstable training (rule P1, validation scores): lowdata-kwta25-n10-seed27-p2 in hybrid-banking77/n10: best validation accuracy 0.6839, final 0.6301 (source: stage8/pivots.json).
- Unstable training (rule P1, validation scores): lowdata-kwta25+hmem-n10-seed28-p2 in hybrid-banking77/n10: best validation accuracy 0.6777, final 0.6249 (source: stage8/pivots.json).
- Unstable training (rule P1, validation scores): lowdata-kwta25-n10-seed27-p2 in kwta-banking77/n10: best validation accuracy 0.6839, final 0.6301 (source: stage8/pivots.json).
- Unstable training (rule P1, validation scores): lowdata-kwta05-n10-seed27-p2 in kwta-banking77/n10: best validation accuracy 0.6663, final 0.5938 (source: stage8/pivots.json).
- Unstable training (rule P1, validation scores): lowdata-kwta05-n10-seed28-p2 in kwta-banking77/n10: best validation accuracy 0.6591, final 0.5896 (source: stage8/pivots.json).
- Unstable training (rule P1, validation scores): lowdata-kwta50-n25-seed29-p2 in kwta-banking77/n25: best validation accuracy 0.7845, final 0.7326 (source: stage8/pivots.json).
- Unstable training (rule P1, validation scores): lowdata-kwta10-n25-seed28-p2 in kwta-banking77/n25: best validation accuracy 0.7855, final 0.6995 (source: stage8/pivots.json).
- Unstable training (rule P1, validation scores): lowdata-kwta05-n25-seed28-p2 in kwta-banking77/n25: best validation accuracy 0.7772, final 0.7098 (source: stage8/pivots.json).

**Why:** Exploratory. We tested whether a sparse transformer helps the memory model use its stored examples. It didn't: adding memory to the sparse transformer changed accuracy by +0.10 points, and the extra gain compared with adding memory to the full transformer was -0.14 (interval -2.62 to +2.34). The memory was still unused: the top retrieved example had the right label 1.14% of the time (chance is 1.30%), and clearing the memory or shuffling its labels cost at most 0.05 points. A likely reason, which we didn't test, is that sparsity only applies inside each word's feed-forward layer, while the memory compares the averaged text vector, which stays dense. It's like sorting each page's notes more neatly when the library only reads the cover.

Full results: [HYBRID.md](HYBRID.md)

## Terms

- **β (beta):** sharpness of a lookup (inverse temperature): higher = focuses on fewer items
- **PPL:** perplexity: how surprised the model is by the next word on average (lower is better)
- **macro-F1:** per-class F1 score averaged over classes, so rare classes count as much as common ones
- **CI:** 95% confidence interval
- **MAC / AC:** multiply-accumulate / accumulate-only operation (energy estimates, Horowitz 2014)
- **kNN:** k-nearest-neighbour lookup
- **TF-IDF:** word counts weighted by how rare each word is across documents
