# Firing rates and estimated energy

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
