# Stage 1 reproduction report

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
