"""Exact resume: train N vs train part, stop, resume, finish -> identical metrics and weights (CPU)."""
import json
import os
import subprocess
import sys

import pytest
import torch

from conftest import ROOT
from make_tiny_data import make

TINY = ["--embed_dim", "32", "--num_heads", "4", "--num_layers", "1", "--ffn_dim", "64"]
ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
       "PYTHONDONTWRITEBYTECODE": "1"}   # never write .pyc into the read-only Phase 1 folder


def _run(args):
    r = subprocess.run([sys.executable, *args], cwd=ROOT, env=ENV, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return r.stdout


def _same_weights(a, b):
    sa = torch.load(a, weights_only=True); sb = torch.load(b, weights_only=True)
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    make(str(d), num_classes=5, per_class_train=12)
    return str(d) + "/"


@pytest.mark.parametrize("variant", ["hmem", "baseline", "spiking", "kwta10", "kwta10+hmem"])
def test_classification_resume_is_exact(tiny, tmp_path, variant):
    # 4 batches of 16 per pass over 50 examples: stopping at step 90 is mid-pass, and the
    # resumed half crosses the step-200 memory refresh.
    steps = "120" if variant == "spiking" else "240"   # the recurrent loop is slow on CPU
    base = ["src/train_lowdata.py", "--variant", variant, "--per_class", "10", "--seed", "27",
            "--data_dir", tiny, "--max_steps", steps, "--eval_every", "30", "--patience", "100",
            "--batch_size", "16", "--device", "cpu", "--run_tag", "t", *TINY]
    _run(base + ["--results_base", str(tmp_path / "full") + "/"])
    _run(base + ["--results_base", str(tmp_path / "split") + "/", "--stop_after_steps", "90"])
    rd = tmp_path / "split" / f"lowdata-{variant}-n10-seed27-t"
    assert not (rd / "summary.json").exists() and (rd / "ckpt.pt").exists()
    out = _run(base + ["--results_base", str(tmp_path / "split") + "/", "--resume"])
    assert "resumed at step 90" in out
    fd = tmp_path / "full" / f"lowdata-{variant}-n10-seed27-t"
    assert (fd / "metrics.jsonl").read_text() == (rd / "metrics.jsonl").read_text()
    assert _same_weights(fd / "best.pt", rd / "best.pt")
    assert _same_weights(fd / "last.pt", rd / "last.pt")
    sf, sr = json.loads((fd / "summary.json").read_text()), json.loads((rd / "summary.json").read_text())
    assert sf["best_val_acc"] == sr["best_val_acc"] and sr["resumes"] == 1
    assert not (rd / "ckpt.pt").exists()


@pytest.mark.parametrize("variant", ["baseline", "spiking"])
def test_resume_between_evaluations_is_exact(tiny, tmp_path, variant):
    base = ["src/train_lowdata.py", "--variant", variant, "--per_class", "0", "--seed", "27",
            "--data_dir", tiny, "--max_steps", "20", "--eval_every", "10", "--save_every", "3",
            "--batch_size", "16", "--micro_batch", "8", "--device", "cpu", "--run_tag", "t", *TINY]
    _run(base + ["--results_base", str(tmp_path / "full") + "/"])
    _run(base + ["--results_base", str(tmp_path / "split") + "/", "--stop_after_steps", "11"])
    out = _run(base + ["--results_base", str(tmp_path / "split") + "/", "--resume"])
    assert "resumed at step 12" in out
    fd, rd = (tmp_path / x / f"lowdata-{variant}-n0-seed27-t" for x in ("full", "split"))
    assert (fd / "metrics.jsonl").read_text() == (rd / "metrics.jsonl").read_text()
    assert _same_weights(fd / "last.pt", rd / "last.pt")


def test_generation_resume_is_exact(tiny, tmp_path):
    base = ["src/train_generation.py", "--seed", "27", "--bank_size", "64", "--learn_beta",
            "--data_dir", tiny, "--max_epochs", "3", "--patience", "5", "--num_workers", "0",
            "--device", "cpu", "--run_tag", "t", *TINY]
    _run(base + ["--results_base", str(tmp_path / "full") + "/"])
    _run(base + ["--results_base", str(tmp_path / "split") + "/", "--stop_after_epochs", "1"])
    out = _run(base + ["--results_base", str(tmp_path / "split") + "/", "--resume"])
    assert "resumed after epoch 1" in out
    fd, rd = tmp_path / "full" / "gen-bank64+beta-seed27-t", tmp_path / "split" / "gen-bank64+beta-seed27-t"
    strip = lambda p: [{k: v for k, v in json.loads(l).items() if k != "elapsed_s"}
                       for l in p.read_text().splitlines()]
    assert strip(fd / "metrics.jsonl") == strip(rd / "metrics.jsonl")
    assert _same_weights(fd / "best.pt", rd / "best.pt")


def test_resume_after_the_stop_decision_does_not_train_further(tiny, tmp_path):
    import ckpt
    base = ["src/train_lowdata.py", "--variant", "baseline", "--per_class", "10", "--data_dir", tiny,
            "--max_steps", "40", "--eval_every", "10", "--patience", "1", "--device", "cpu",
            "--run_tag", "t", "--results_base", str(tmp_path) + "/", *TINY]
    _run(base + ["--stop_after_steps", "10"])
    rd = tmp_path / "lowdata-baseline-n10-seed27-t"
    saved = ckpt.load(str(rd))
    saved["state"]["no_improve"] = 1               # as if killed before writing summary.json
    ckpt.atomic_save(saved, str(rd / ckpt.CKPT_NAME))
    _run(base + ["--resume"])
    assert json.loads((rd / "summary.json").read_text())["steps_trained"] == 10


def test_diverged_next_word_run_still_finishes(tiny, tmp_path):
    _run(["src/train_generation.py", "--recurrent", "analog", "--lr", "1e6", "--max_epochs", "2",
          "--num_workers", "0", "--data_dir", tiny, "--device", "cpu", "--run_tag", "t",
          "--results_base", str(tmp_path) + "/", *TINY])
    rd = tmp_path / "gen-analog-seed27-t"
    assert (rd / "best.pt").exists() and json.loads((rd / "summary.json").read_text())["best_epoch"] >= 1


def test_recall_resume_is_exact(tmp_path):
    base = ["src/train_recall.py", "--variant", "bank64", "--seed", "27", "--max_steps", "6",
            "--eval_every", "2", "--eval_texts", "4", "--batch_size", "4", "--device", "cpu",
            "--run_tag", "t", *TINY]
    _run(base + ["--results_base", str(tmp_path / "full")])
    _run(base + ["--results_base", str(tmp_path / "split"), "--stop_after_steps", "2"])
    assert "resumed at step 2" in _run(base + ["--results_base", str(tmp_path / "split"), "--resume"])
    fd, rd = (tmp_path / x / "recall-bank64-seed27-t" for x in ("full", "split"))
    assert (fd / "metrics.jsonl").read_text() == (rd / "metrics.jsonl").read_text()
    assert _same_weights(fd / "best.pt", rd / "best.pt")


def test_completed_run_is_skipped(tiny, tmp_path):
    base = ["src/train_lowdata.py", "--variant", "baseline", "--per_class", "10", "--data_dir", tiny,
            "--max_steps", "20", "--eval_every", "10", "--device", "cpu", "--run_tag", "t",
            "--results_base", str(tmp_path) + "/", *TINY]
    _run(base)
    assert "already complete" in _run(base + ["--resume"])


P1_SRC = os.path.join(ROOT, "phase1", "code")
HANDOFF_SRC = os.path.join(ROOT, "phase1", "code_update")


def test_classification_identical_to_phase1_code(tiny, tmp_path):
    """The Phase 2 loop (device, resume, registry) must not change training at all."""
    common = ["--variant", "hpool+hmem", "--per_class", "10", "--seed", "28", "--data_dir", tiny,
              "--max_steps", "60", "--eval_every", "20", "--batch_size", "16", *TINY]
    ENV1 = {**ENV, "SLURM_JOB_ID": "t"}
    r = subprocess.run([sys.executable, os.path.join(P1_SRC, "train_lowdata.py"), *common,
                        "--results_base", str(tmp_path / "p1") + "/"], env=ENV1, capture_output=True,
                       text=True, cwd=str(tmp_path))
    assert r.returncode == 0, r.stderr[-2000:]
    _run(["src/train_lowdata.py", *common, "--device", "cpu", "--run_tag", "t",
          "--results_base", str(tmp_path / "p2") + "/"])
    name = "lowdata-hpool+hmem-n10-seed28-t"
    assert (tmp_path / "p1" / name / "metrics.jsonl").read_text() == \
           (tmp_path / "p2" / name / "metrics.jsonl").read_text()
    assert _same_weights(tmp_path / "p1" / name / "best.pt", tmp_path / "p2" / name / "best.pt")


def test_generation_identical_to_handoff_code(tiny, tmp_path):
    common = ["--seed", "29", "--bank_size", "0", "--force_hopfield", "--data_dir", tiny,
              "--max_epochs", "2", *TINY]
    # the handoff script imports its siblings from its own folder; Phase 1's model.py and
    # data_pipeline.py live in phase1/code, so put both on the path
    env = {**ENV, "SLURM_JOB_ID": "t", "PYTHONPATH": f"{HANDOFF_SRC}:{P1_SRC}"}
    r = subprocess.run([sys.executable, os.path.join(HANDOFF_SRC, "train_generation.py"), *common,
                        "--results_base", str(tmp_path / "p1") + "/"], env=env, capture_output=True,
                       text=True, cwd=str(tmp_path))
    assert r.returncode == 0, r.stderr[-2000:]
    _run(["src/train_generation.py", *common, "--device", "cpu", "--run_tag", "t",
          "--results_base", str(tmp_path / "p2") + "/"])
    strip = lambda p: [{k: v for k, v in json.loads(l).items() if k != "elapsed_s"}
                       for l in p.read_text().splitlines()]
    name = "gen-bank0-seed29-t"
    assert strip(tmp_path / "p1" / name / "metrics.jsonl") == strip(tmp_path / "p2" / name / "metrics.jsonl")
