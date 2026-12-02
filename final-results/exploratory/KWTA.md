# KWTA. Exploratory: sparse feed-forward layers (k-winners-take-all)

These results are exploratory and don't change any Phase 2 verdict. Scores come from the test set. Energy values are estimates and were not measured. Nothing is corrected for multiple comparisons. Verdict: **mixed**

![KWTA. Exploratory: sparse feed-forward layers (k-winners-take-all)](KWTA.png)

## Comparisons

| Comparison | Kind | Unit | Prediction | Result | 95% interval (seeds) | 95% interval (test examples) | Wilcoxon p | Seeds | Verdict | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Exploratory, Banking77, 10 per class: sparse transformer (top 50% of units) − transformer | exploratory | accuracy (points) | no prediction | 0.22 | [-1.50, +1.93] | [-0.19, +0.63] | 1.000 | 3 | descriptive (negligible size) | stage8/lowdata-test-banking77.json |
| Exploratory, Banking77, 10 per class: sparse transformer (top 25% of units) − transformer | primary | accuracy (points) | within -2 to +2 | 0.06 | [-2.07, +2.20] | [-0.44, +0.57] | 0.750 | 3 | not supported (negligible size) | stage8/lowdata-test-banking77.json |
| Exploratory, Banking77, 10 per class: sparse transformer (top 25% of units) − transformer, longer training (P3) | secondary | accuracy (points) | within -2 to +2 | 0.06 | [-2.07, +2.20] | [-0.44, +0.57] | 0.750 | 3 | not supported (negligible size) | stage8/lowdata-test-banking77-p2long.json |
| Exploratory, Banking77, 10 per class: sparse transformer (top 10% of units) − transformer | primary | accuracy (points) | within -2 to +2 | -0.83 | [-3.75, +2.08] | [-1.46, -0.21] | 0.500 | 3 | not supported (negligible size) | stage8/lowdata-test-banking77.json |
| Exploratory, Banking77, 10 per class: sparse transformer (top 5% of units) − transformer | exploratory | accuracy (points) | no prediction | -1.79 | [-3.62, +0.05] | [-2.47, -1.14] | 0.250 | 3 | descriptive | stage8/lowdata-test-banking77.json |
| Exploratory, Banking77, 25 per class: sparse transformer (top 50% of units) − transformer | exploratory | accuracy (points) | no prediction | -0.04 | [-3.42, +3.33] | [-0.58, +0.52] | 1.000 | 3 | descriptive (negligible size) | stage8/lowdata-test-banking77.json |
| Exploratory, Banking77, 25 per class: sparse transformer (top 50% of units) − transformer, longer training (P3) | exploratory | accuracy (points) | no prediction | -0.12 | [-4.07, +3.83] | [-0.66, +0.43] | 1.000 | 3 | descriptive (negligible size) | stage8/lowdata-test-banking77-p2long.json |
| Exploratory, Banking77, 25 per class: sparse transformer (top 25% of units) − transformer | primary | accuracy (points) | within -2 to +2 | 0.25 | [-0.69, +1.18] | [-0.34, +0.83] | 0.500 | 3 | supported (negligible size) | stage8/lowdata-test-banking77.json |
| Exploratory, Banking77, 25 per class: sparse transformer (top 25% of units) − transformer, longer training (P3) | secondary | accuracy (points) | within -2 to +2 | 0.12 | [-1.30, +1.54] | [-0.45, +0.69] | 0.750 | 3 | supported (negligible size) | stage8/lowdata-test-banking77-p2long.json |
| Exploratory, Banking77, 25 per class: sparse transformer (top 10% of units) − transformer | primary | accuracy (points) | within -2 to +2 | -1.14 | [-2.86, +0.59] | [-1.77, -0.49] | 0.250 | 3 | not supported | stage8/lowdata-test-banking77.json |
| Exploratory, Banking77, 25 per class: sparse transformer (top 10% of units) − transformer, longer training (P3) | secondary | accuracy (points) | within -2 to +2 | -1.27 | [-3.22, +0.69] | [-1.89, -0.62] | 0.250 | 3 | not supported | stage8/lowdata-test-banking77-p2long.json |
| Exploratory, Banking77, 25 per class: sparse transformer (top 5% of units) − transformer | exploratory | accuracy (points) | no prediction | -2.16 | [-4.75, +0.42] | [-2.80, -1.49] | 0.250 | 3 | descriptive | stage8/lowdata-test-banking77.json |
| Exploratory, Banking77, 25 per class: sparse transformer (top 5% of units) − transformer, longer training (P3) | exploratory | accuracy (points) | no prediction | -2.29 | [-4.34, -0.24] | [-2.93, -1.63] | 0.250 | 3 | descriptive | stage8/lowdata-test-banking77-p2long.json |

## Scores

| Setting | Model | Metric | Mean | SD | Seeds | Source |
| --- | --- | --- | --- | --- | --- | --- |
| Exploratory, Banking77, 10 per class | transformer | accuracy (%) | 70.000 | 0.325 | 3 | stage8/lowdata-test-banking77.json |
| Exploratory, Banking77, 10 per class | transformer | macro-F1 (%) | 69.753 | 0.283 | 3 | stage8/lowdata-test-banking77.json |
| Exploratory, Banking77, 10 per class | sparse transformer (top 50% of units) | accuracy (%) | 70.216 | 0.996 | 3 | stage8/lowdata-test-banking77.json |
| Exploratory, Banking77, 10 per class | sparse transformer (top 50% of units) | macro-F1 (%) | 70.002 | 1.001 | 3 | stage8/lowdata-test-banking77.json |
| Exploratory, Banking77, 10 per class | sparse transformer (top 25% of units) | accuracy (%) | 70.065 | 1.068 | 3 | stage8/lowdata-test-banking77.json |
| Exploratory, Banking77, 10 per class | sparse transformer (top 25% of units) | macro-F1 (%) | 69.831 | 1.066 | 3 | stage8/lowdata-test-banking77.json |
| Exploratory, Banking77, 10 per class | sparse transformer (top 10% of units) | accuracy (%) | 69.167 | 1.468 | 3 | stage8/lowdata-test-banking77.json |
| Exploratory, Banking77, 10 per class | sparse transformer (top 10% of units) | macro-F1 (%) | 68.858 | 1.483 | 3 | stage8/lowdata-test-banking77.json |
| Exploratory, Banking77, 10 per class | sparse transformer (top 5% of units) | accuracy (%) | 68.214 | 1.014 | 3 | stage8/lowdata-test-banking77.json |
| Exploratory, Banking77, 10 per class | sparse transformer (top 5% of units) | macro-F1 (%) | 67.955 | 1.046 | 3 | stage8/lowdata-test-banking77.json |
| Exploratory, Banking77, 25 per class | transformer | accuracy (%) | 81.385 | 1.803 | 3 | stage8/lowdata-test-banking77.json |
| Exploratory, Banking77, 25 per class | transformer | macro-F1 (%) | 81.281 | 1.881 | 3 | stage8/lowdata-test-banking77.json |
| Exploratory, Banking77, 25 per class | sparse transformer (top 50% of units) | accuracy (%) | 81.342 | 1.546 | 3 | stage8/lowdata-test-banking77.json |
| Exploratory, Banking77, 25 per class | sparse transformer (top 50% of units) | macro-F1 (%) | 81.333 | 1.546 | 3 | stage8/lowdata-test-banking77.json |
| Exploratory, Banking77, 25 per class | sparse transformer (top 25% of units) | accuracy (%) | 81.634 | 1.543 | 3 | stage8/lowdata-test-banking77.json |
| Exploratory, Banking77, 25 per class | sparse transformer (top 25% of units) | macro-F1 (%) | 81.657 | 1.475 | 3 | stage8/lowdata-test-banking77.json |
| Exploratory, Banking77, 25 per class | sparse transformer (top 10% of units) | accuracy (%) | 80.249 | 1.114 | 3 | stage8/lowdata-test-banking77.json |
| Exploratory, Banking77, 25 per class | sparse transformer (top 10% of units) | macro-F1 (%) | 80.209 | 1.112 | 3 | stage8/lowdata-test-banking77.json |
| Exploratory, Banking77, 25 per class | sparse transformer (top 5% of units) | accuracy (%) | 79.221 | 2.451 | 3 | stage8/lowdata-test-banking77.json |
| Exploratory, Banking77, 25 per class | sparse transformer (top 5% of units) | macro-F1 (%) | 79.146 | 2.500 | 3 | stage8/lowdata-test-banking77.json |

## Diagnostics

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
