# Names used in tables and figures

Generated from `src/registry.py` by `src/gen_names.py`. Do not edit by hand.
Every table and figure uses the **plain name**; code names appear only in file names and the technical appendix.

## Classifiers (memory experiments)

| Code name | Plain name | What is different | Tasks | Status |
| --- | --- | --- | --- | --- |
| `baseline` | transformer | Standard transformer classifier: averages its word representations, then a linear layer picks the class. | H1, H2, H3, S1, S2, S3, S4 | ready |
| `hpool` | transformer + learned-query pooling | Replaces the plain average with one learned query that decides which words to summarise (Hopfield pooling). | H1 | ready |
| `hmem` | transformer + memory of labeled examples | Looks up the most similar labeled training examples and mixes their labels into the decision. | H1, H3 | ready |
| `hpool+hmem` | learned-query pooling + memory of labeled examples | Both additions above together. | H1 | ready |
| `baseline_wide` | wider transformer (size-matched) | Transformer with a wider feed-forward layer so its parameter count matches the largest memory model. | H1 | ready |
| `hmem_open` | memory of labeled examples, open-label readout | Reads the answer straight off the labels of the retrieved examples, so new labels can be added at test time without retraining. | H2 | ready |
| `kwta50` | sparse transformer (top 50% of units) | Transformer whose feed-forward layers keep only the 50% most active units per word and set the rest to 0 (k-winners-take-all). |  | ready |
| `kwta25` | sparse transformer (top 25% of units) | Transformer whose feed-forward layers keep only the 25% most active units per word and set the rest to 0 (k-winners-take-all). |  | ready |
| `kwta10` | sparse transformer (top 10% of units) | Transformer whose feed-forward layers keep only the 10% most active units per word and set the rest to 0 (k-winners-take-all). |  | ready |
| `kwta05` | sparse transformer (top 5% of units) | Transformer whose feed-forward layers keep only the 5% most active units per word and set the rest to 0 (k-winners-take-all). |  | ready |
| `kwta50+hmem` | sparse transformer (top 50% of units) + memory of labeled examples | The memory of labeled examples on top of a transformer that keeps only the 50% most active feed-forward units per word. |  | ready |
| `kwta25+hmem` | sparse transformer (top 25% of units) + memory of labeled examples | The memory of labeled examples on top of a transformer that keeps only the 25% most active feed-forward units per word. |  | ready |
| `kwta10+hmem` | sparse transformer (top 10% of units) + memory of labeled examples | The memory of labeled examples on top of a transformer that keeps only the 10% most active feed-forward units per word. |  | ready |
| `kwta05+hmem` | sparse transformer (top 5% of units) + memory of labeled examples | The memory of labeled examples on top of a transformer that keeps only the 5% most active feed-forward units per word. |  | ready |

## Next-word models (memory experiments)

| Code name | Plain name | What is different | Tasks | Status |
| --- | --- | --- | --- | --- |
| `attn` | transformer | Standard transformer next-word model (PyTorch attention). | H4, H5, S5 | ready |
| `bank0` | our memory-layer code, no memory slots | Same maths as the transformer but run through our memory-layer code with fixed sharpness; isolates code and starting-weight differences. | H5 | ready |
| `bank0+beta` | no memory slots, learned sharpness | As above, but each attention head learns how sharply to focus (inverse temperature). | H5 | ready |
| `bank64` | 64 learned memory slots | Every layer can also look up 64 learned memory slots, with fixed sharpness. | H4, H5 | ready |
| `bank64+beta` | 64 learned memory slots, learned sharpness | 64 learned memory slots and learned sharpness together. | H5 | ready |
| `bank0+mhainit` | our memory-layer code, standard starting weights | bank0 started from PyTorch's attention starting weights; separates a starting-weight effect from a code effect. | H5 | ready |
| `bank16` | 16 learned memory slots | Bank-size ablation: 16 slots per layer. | H5 | ready |
| `bank256` | 256 learned memory slots | Bank-size ablation: 256 slots per layer. | H5 | ready |
| `bank64+steps2` | 64 learned memory slots, two lookup rounds | Looks up twice per layer, so the result can settle on one stored pattern (iterated retrieval). | H4, H5 | ready |

## Spiking experiments

| Code name | Plain name | What is different | Tasks | Status |
| --- | --- | --- | --- | --- |
| `spiking` | spiking network | Recurrent network whose units send all-or-nothing pulses (0 or 1). | S1, S2, S3, S4, S5 | ready |
| `analog` | non-spiking twin | Identical recurrent network whose units send a graded value instead of a pulse. | S1, S2, S3, S4, S5 | ready |

## Controls and reference baselines

| Code name | Plain name | What is different | Tasks | Status |
| --- | --- | --- | --- | --- |
| `knn` | nearest-neighbour lookup on frozen transformer features | Takes a trained transformer, freezes it, and labels each input by its most similar labeled examples (k picked on validation). | H1, H2 | ready |
| `hopfield_readout` | soft lookup on frozen transformer features | Like nearest-neighbour lookup, but averages all labeled examples weighted by similarity (sharpness picked on validation). | H1 | ready |
| `prototype` | class-average lookup on frozen transformer features | Labels each input by the closest class average of the labeled examples. | H2 | ready |
| `finetune_k` | transformer fine-tuned on the new examples | Adds outputs for the new intents, then briefly trains the whole transformer on new and seen examples. | H2 | ready |
| `tfidf_lr` | word-frequency features + logistic regression | Classic non-neural baseline: word counts weighted by rarity (TF-IDF), then logistic regression. | H1, S1 | ready |

## Tasks

| Id | Plain description |
| --- | --- |
| H1 | Few labeled examples: intent / topic classification |
| H2 | New intents at test time, no retraining |
| H3 | Noisy or partial inputs |
| H4 | Associative recall (synthetic key-value lookup) |
| H5 | Next-word prediction on 20 Newsgroups |
| S1 | Few labeled examples: classification |
| S2 | Accuracy vs estimated energy (sentiment) |
| S3 | Long inputs: accuracy, time and memory vs length |
| S4 | Early decisions on partial input (streaming) |
| S5 | Next-word prediction on 20 Newsgroups |

## Terms

| Term | Plain meaning |
| --- | --- |
| β (beta) | sharpness of a lookup (inverse temperature): higher = focuses on fewer items |
| PPL | perplexity: how surprised the model is by the next word on average (lower is better) |
| macro-F1 | per-class F1 score averaged over classes, so rare classes count as much as common ones |
| CI | 95% confidence interval |
| MAC / AC | multiply-accumulate / accumulate-only operation (energy estimates, Horowitz 2014) |
| kNN | k-nearest-neighbour lookup |
| TF-IDF | word counts weighted by how rare each word is across documents |
