"""Exact resume: train N vs train part, stop, resume, finish -> identical metrics and weights (CPU)."""
import json
import os
import subprocess
import sys

import pytest
import torch

from conftest import PHASE2
from make_tiny_data import make

TINY = ["--embed_dim", "32", "--num_heads", "4", "--num_layers", "1", "--ffn_dim", "64"]
ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
       "PYTHONDONTWRITEBYTECODE": "1"}   # never write .pyc into the read-only Phase 1 folders


def _run(args):
    r = subprocess.run([sys.executable, *args], cwd=PHASE2, env=ENV, capture_output=True, text=True)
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


@pytest.mark.parametrize("variant", ["hmem", "baseline"])
def test_classification_resume_is_exact(tiny, tmp_path, variant):
    # 4 batches of 16 per pass over 50 examples: stopping at step 90 is mid-pass, and the
    # resumed half crosses the step-200 memory refresh.
    base = ["src/train_lowdata.py", "--variant", variant, "--per_class", "10", "--seed", "27",
            "--data_dir", tiny, "--max_steps", "240", "--eval_every", "30", "--patience", "100",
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


def test_completed_run_is_skipped(tiny, tmp_path):
    base = ["src/train_lowdata.py", "--variant", "baseline", "--per_class", "10", "--data_dir", tiny,
            "--max_steps", "20", "--eval_every", "10", "--device", "cpu", "--run_tag", "t",
            "--results_base", str(tmp_path) + "/", *TINY]
    _run(base)
    assert "already complete" in _run(base + ["--resume"])


P1_SRC = os.path.join(os.path.dirname(PHASE2), "CSCI-544 Project-27", "brainswap-phase2-code", "src")
HANDOFF_SRC = os.path.join(os.path.dirname(PHASE2), "brainswap_phase2_handoff", "src")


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
    # data_pipeline.py live in the CARC src, so put both on the path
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
