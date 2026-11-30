# BrainSwap

CSCI-544 (Applied NLP), Group 27. BrainSwap tests whether two brain-inspired ideas, **Hopfield memory** and **spiking networks**, help NLP models in matched comparisons.

**Start with [`PLAN.md`](PLAN.md).** It lists the Phase 2 work, its current status and what comes next. To have Claude run everything on the laptop, follow [`docs/LAPTOP_RUN.md`](docs/LAPTOP_RUN.md).

## Repository layout

```
PLAN.md           the only implementation plan
src/              models, training, scoring, metrics, benchmark and energy tools
scripts/          launcher (run_all.py), job list (stage_jobs.py), data preparation,
                  rerun rules (decide_pivot.py), final results (collect.py) and smoke tests
tests/            automated tests
configs/          local and Colab paths
notebooks/        Colab launcher
checksums/        file and data checksums used by the tests
docs/
├── PREDICTIONS.md          task setup, predictions and decision rules
├── PIVOTS.md               rules for failed runs and certain results
├── NAMES.md                plain names for every model (generated from src/registry.py)
├── LAPTOP_RUN.md           instructions for Claude on the laptop: run everything, then report
├── PROVENANCE.md           where the code and data came from
├── report_notes.yaml       your explanations and any dropped tasks, used by collect.py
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
for d in 20ng banking77 agnews clinc150 sst2 imdb imdb-bytes banking77-seen; do
  python scripts/prepare_data.py --dataset $d
done
```

Run all commands from the main project folder with the virtual environment active. On an Apple laptop, skip the CUDA check, run `export PYTORCH_ENABLE_MPS_FALLBACK=1`, and replace `cuda` with `mps` below.

## Check the machine before real training

```bash
python -m pytest
python -m pytest tests/test_gpu.py -v -s   # NVIDIA: every test must pass, with none skipped
python scripts/smoke.py --stage 0
python scripts/smoke.py --stage 1
python scripts/smoke.py --stage 7          # tiny versions of Stages 1-7 (about 15-25 min)
```

`test_gpu.py` checks that every training script can resume, and reports peak memory for the models that use the most. On Apple laptops, the peak-memory tests are skipped. To test one later stage, use `--stage 2` to `--stage 6`. It also runs tiny versions of any earlier stages it needs. Smoke tests use tiny CPU models, so their scores aren't real results.

## Run the experiments

Before starting, make sure the GPU tests pass and commit the code. Run the stages in order. Add `--list` to any command to see its jobs without running them.

```bash
# Stage 1: Phase 1 memory models (77 jobs)
python scripts/run_all.py --stage 1 --part gen --device cuda
python scripts/run_all.py --stage 1 --device cuda

# Stage 2: controls, and memory vs sharpness (45 jobs)
python scripts/run_all.py --stage 2 --device cuda

# Stage 3: what the memories do; no training (3 jobs)
python scripts/run_all.py --stage 3 --device cuda

# Stage 4: spiking network (37 jobs). Run these two checks first.
python scripts/run_all.py --stage 4 --part check --device cuda
python scripts/run_all.py --stage 4 --dataset agnews --device cuda
python scripts/run_all.py --stage 4 --device cuda

# Stage 5: required tasks first (93 jobs in total)
python scripts/run_all.py --stage 5 --task H1 H2 S2 --device cuda
# Extras, in this order, if there's time
python scripts/run_all.py --stage 5 --task H3 --device cuda
python scripts/run_all.py --stage 5 --task H4 --device cuda
python scripts/run_all.py --stage 5 --task S3 --part bench --device cuda
python scripts/run_all.py --stage 5 --task S3 --device cuda
python scripts/run_all.py --stage 5 --task S4 --device cuda

# Stage 6: speed, size and memory use (6 jobs)
python scripts/run_all.py --stage 6 --device cuda

# Stage 7: rerun decisions, then every final table and figure (2 jobs)
python scripts/run_all.py --stage 7
```

- S1 and S5 training won't start until both Stage 4 checks have finished and the learning check has passed. You still need to judge the AG News result yourself.
- **Stop after the Stage 4 checks and look at the results.** `results/stage4/recurrent-check.json` must exist. If you see `recurrent-check-failed.json` instead, stop: the check failed. `lowdata-test-agnews.json` should show about 88.99 ± 0.16% for the non-spiking twin and 89.05 ± 0.48% for the spiking network. Explain any result outside those ranges before running S1 or S5.
- **S3 accuracy training is very slow.** The recurrent models read up to 4,096 tokens one at a time. Run the quick `--part bench` command first, then use its times to decide whether to continue.
- **Use the same GPU for everything.** The launcher won't mix hardware within a results folder. If two folders are compared, `collect.py` won't report a comparison that mixes hardware.
- If a run stops, run the same command again. Finished work is skipped. Interrupted runs resume from their last checkpoint, or restart if they hadn't saved one. Full-dataset runs save a checkpoint every 50 steps, and S3 runs every 5. Scores, controls and diagnostics are recalculated if one of their runs finishes later.
- Keep the laptop plugged in and awake, with good airflow.
- To redo a run, delete its folder and run the same command. Never rename run folders.

### Reruns

After each stage, check whether `docs/PIVOTS.md` requires any reruns:

```bash
python scripts/decide_pivot.py
python scripts/run_all.py --stage 1 --pivots --device cuda   # use the stage you just ran
```

Copy new rows from `results/PIVOT_DECISIONS.md` into the log in `docs/PIVOTS.md`. If a spiking model fails to train, the first `--pivots` command tests 27 settings. Run both commands again to rerun both modes with the best one. Reruns use separate folders and never replace the original runs.

### Final results

Stage 7 writes everything to `final-results/`. **Start with `MAIN_TABLE.md` and `RESULTS_SUMMARY.md`.** You can run Stage 7 at any time, and anything unfinished will say "pending".

Put your explanations and any dropped tasks in `docs/report_notes.yaml`, then run Stage 7 again to add them to the final files.

## Use Colab instead

Open `notebooks/colab_runner.ipynb` from the `phase2-final` branch on GitHub. The notebook runs Stage 1. For later stages, use the commands above with `--paths colab`. Choose a GPU and run the setup cells before starting training. Results and checkpoints are saved to Google Drive. The branch must be on GitHub first.
