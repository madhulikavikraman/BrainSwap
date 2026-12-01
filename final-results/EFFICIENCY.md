# Size, speed and memory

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
