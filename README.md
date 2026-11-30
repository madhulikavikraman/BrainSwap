# BrainSwap

CSCI-544 (Applied NLP), Group 27. BrainSwap tests whether two brain-inspired ideas, **Hopfield memory** and **spiking networks**, help NLP models in matched comparisons.

**Start with [`PLAN.md`](PLAN.md).** It lists the Phase 2 work, its current status and what comes next.

## Repository layout

```
PLAN.md           the only implementation plan
src/              models, training, scoring, metrics, benchmark and energy tools
scripts/          launcher (run_all.py), data preparation, reports and smoke tests
tests/            automated tests
configs/          local and Colab paths
notebooks/        Colab launcher
checksums/        file and data checksums used by the tests
docs/
├── PREDICTIONS.md          task setup, predictions and decision rules
├── PIVOTS.md               rules for failed runs and certain results
├── NAMES.md                plain names for every model (generated from src/registry.py)
├── PROVENANCE.md           where the code and data came from
├── midterm-report.pdf
└── spiking-work-log.pdf    original spiking design and results
phase1/           read-only files used by Phase 2 tests and reports
├── code/         original training code
├── code_update/  updated next-word code, and its test
├── results/      original settings and scores
└── patch_loo.py  fix that stops the memory model from seeing its own answers
```

Git ignores datasets and checkpoints (`*.pt`). The small result files can be committed.

## Setup

Use Linux, or **WSL2 on Windows**. An RTX 50-series GPU needs a PyTorch build with CUDA 12.8 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())"
python scripts/prepare_data.py --dataset 20ng
python scripts/prepare_data.py --dataset banking77
```

Run all commands from the main project folder with the virtual environment active. On an Apple laptop, skip the CUDA check, run `export PYTORCH_ENABLE_MPS_FALLBACK=1`, and replace `cuda` with `mps` below.

## Check the machine before real training

```bash
python -m pytest
python -m pytest tests/test_gpu.py -v -s   # NVIDIA: every test must pass, with none skipped
python scripts/smoke.py --stage 0
python scripts/smoke.py --stage 1
```

`test_gpu.py` checks that interrupted runs resume and reports the largest next-word model's peak memory. On Apple laptops, the peak-memory test is skipped. Smoke tests use tiny CPU models, so their scores aren't real results.

## Run Stage 1

Before starting, make sure Plan 1's GPU tests pass, finish the code review in Plan 2 of `PLAN.md`, and commit the code. Stage 1 has 64 classification runs, 9 next-word runs, 3 scoring jobs and 1 reproduction report.

```bash
python scripts/run_all.py --stage 1 --list
python scripts/run_all.py --stage 1 --part gen --device cuda
python scripts/run_all.py --stage 1 --part cls --device cuda
python scripts/run_all.py --stage 1 --part score --device cuda
python scripts/run_all.py --stage 1 --part compare
```

- **Use one type of hardware for all classification runs and one GPU type for all next-word runs.** The launcher checks each results folder separately, so you need to make sure the two classification datasets match.
- If a run stops, run the same command again. Finished runs are skipped. Interrupted runs resume from their last checkpoint, or restart if they hadn't saved one.
- Keep the laptop plugged in and awake, with good airflow.
- To redo a run, delete its folder and run the same command. Never rename run folders.

Classification may take about 3–5 GPU-hours and next-word training about 1 GPU-hour. These are rough estimates, not RTX 5060 measurements.

Results are saved in `results/stage1/`:
- `lowdata-test-{banking77,20ng}.json`
- `generation-test-20ng.json`
- `REPRO_REPORT.md`

## Use Colab instead

Open `notebooks/colab_runner.ipynb` from the `phase2-final` branch on GitHub. Choose a GPU and run the setup cells before starting training. Results and checkpoints are saved to Google Drive. The branch must be on GitHub first.
