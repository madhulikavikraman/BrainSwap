"""GPU checks to run before real training: resume works, and the largest models fit in memory.

Run on the training machine:  python -m pytest tests/test_gpu.py -v -s
"""
import json
import os
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

import ckpt
import registry
import train_generation
import train_recall
from conftest import ROOT
from device import mps_available, peak_memory_mib, reset_peak_memory
from make_tiny_data import make

_DEVICE = "cuda" if torch.cuda.is_available() else "mps" if mps_available() else None
_TINY = ("--embed_dim", "32", "--num_heads", "4", "--num_layers", "1", "--ffn_dim", "64")
_VOCAB_SIZE, _SEQ_LEN, _TRAIN_BATCH = 20000, 128, 64
_MEMORY_LIMIT = 0.8   # share of the GPU's memory

pytestmark = pytest.mark.skipif(_DEVICE is None, reason="no GPU on this machine")


def _run(args):
    r = subprocess.run([sys.executable, *args], cwd=ROOT, env=dict(os.environ),
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return r.stdout


@pytest.mark.parametrize("script,flags,stop,run_name", [
    ("train_lowdata.py",
     ("--variant", "hmem", "--per_class", "10", "--max_steps", "60", "--eval_every", "10",
      "--patience", "100", "--batch_size", "16"),
     ("--stop_after_steps", "30"), "lowdata-hmem-n10-seed27-t"),
    ("train_lowdata.py",
     ("--variant", "kwta10+hmem", "--per_class", "10", "--max_steps", "60", "--eval_every", "10",
      "--patience", "100", "--batch_size", "16"),
     ("--stop_after_steps", "30"), "lowdata-kwta10+hmem-n10-seed27-t"),
    ("train_generation.py",
     ("--bank_size", "64", "--learn_beta", "--max_epochs", "3", "--patience", "5",
      "--num_workers", "0"),
     ("--stop_after_epochs", "1"), "gen-bank64+beta-seed27-t"),
    ("train_lowdata.py",
     ("--variant", "spiking", "--per_class", "0", "--max_steps", "8", "--eval_every", "2",
      "--patience", "100", "--batch_size", "16"),
     ("--stop_after_steps", "4"), "lowdata-spiking-n0-seed27-t"),
    ("train_generation.py",
     ("--recurrent", "spiking", "--max_epochs", "2", "--patience", "5", "--num_workers", "0"),
     ("--stop_after_epochs", "1"), "gen-spiking-seed27-t"),
])
def test_stopped_run_resumes_on_gpu(tmp_path, script, flags, stop, run_name):
    data = tmp_path / "data"
    make(str(data), num_classes=5, per_class_train=12)
    base = [f"src/{script}", "--seed", "27", *flags, "--data_dir", f"{data}/", "--run_tag", "t",
            "--device", _DEVICE, "--results_base", f"{tmp_path}/results/", *_TINY]
    _run(base + list(stop))
    run_dir = tmp_path / "results" / run_name
    assert (run_dir / "ckpt.pt").exists() and not (run_dir / "summary.json").exists()
    assert "resumed" in _run(base + ["--resume"])
    assert json.loads((run_dir / "summary.json").read_text())["resumes"] == 1


def test_gpu_random_state_is_restored(tmp_path):
    torch.manual_seed(27)
    ckpt.save(str(tmp_path))
    expected = torch.rand(8), torch.rand(8, device=_DEVICE)
    ckpt.set_rng_state(ckpt.load(str(tmp_path))["rng"])
    assert torch.equal(torch.rand(8), expected[0])
    assert torch.equal(torch.rand(8, device=_DEVICE), expected[1])


def test_stopped_recall_run_resumes_on_gpu(tmp_path):
    base = ["src/train_recall.py", "--variant", "bank64+steps2", "--seed", "27", "--max_steps", "4",
            "--eval_every", "2", "--eval_texts", "4", "--batch_size", "4", "--run_tag", "t",
            "--device", _DEVICE, "--results_base", f"{tmp_path}/", *_TINY]
    _run(base + ["--stop_after_steps", "2"])
    assert "resumed at step 2" in _run(base + ["--resume"])
    summary = tmp_path / "recall-bank64+steps2-seed27-t" / "summary.json"
    assert json.loads(summary.read_text())["resumes"] == 1


def _check_peak(name):
    peak = peak_memory_mib(_DEVICE)
    total = torch.cuda.get_device_properties(_DEVICE).total_memory / 2**20
    print(f"\n{name}: peak GPU memory {peak:.0f} of {total:.0f} MiB")
    assert peak < _MEMORY_LIMIT * total


@pytest.fixture
def clean_gpu():
    torch.cuda.empty_cache()
    reset_peak_memory(_DEVICE)


@pytest.mark.skipif(_DEVICE != "cuda", reason="peak memory is only measured on CUDA")
@pytest.mark.parametrize("name", ["bank256", "spiking", "analog"])
def test_largest_decoders_fit_in_memory(name, clean_gpu):
    model = registry.build(name, vocab_size=_VOCAB_SIZE).to(_DEVICE).train()
    optimizer = torch.optim.AdamW(model.parameters())
    tokens = torch.randint(2, _VOCAB_SIZE, (_TRAIN_BATCH, _SEQ_LEN), device=_DEVICE)
    for _ in range(2):
        optimizer.zero_grad()
        logits = model(tokens[:, :-1])
        F.cross_entropy(logits.reshape(-1, _VOCAB_SIZE), tokens[:, 1:].reshape(-1)).backward()
        optimizer.step()
    batch = torch.randint(2, _VOCAB_SIZE, (train_generation.VAL_BATCH_SIZE, _SEQ_LEN))
    train_generation.compute_perplexity(model, [(batch, None, None)], _DEVICE, _VOCAB_SIZE)
    _check_peak(name)


@pytest.mark.skipif(_DEVICE != "cuda", reason="peak memory is only measured on CUDA")
def test_largest_recall_model_fits_in_memory(clean_gpu):
    model, _ = train_recall.build_model("bank64+steps2", max_len=train_recall.MAX_LEN)
    model = model.to(_DEVICE).train()
    optimizer = torch.optim.AdamW(model.parameters())
    tokens, is_answer = train_recall.make_batch(_TRAIN_BATCH, max(train_recall.PAIR_COUNTS),
                                                torch.Generator().manual_seed(0))
    for _ in range(2):
        optimizer.zero_grad()
        train_recall.backward(model, tokens.to(_DEVICE), is_answer.to(_DEVICE))
        optimizer.step()
    _check_peak("bank64+steps2 recall")
