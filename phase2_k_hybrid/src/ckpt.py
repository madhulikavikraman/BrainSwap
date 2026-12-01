"""
Exact-resume checkpoints shared by every training script.

A resume checkpoint (ckpt.pt in the run folder) holds model + optimizer (+ scheduler) state,
every RNG (python, numpy, torch CPU, CUDA, MPS), the data-loader generator state at the start
of the current pass and how many batches of that pass were used, the step/epoch, and the
early-stopping state. Restoring it continues the run exactly: on CPU, "train N steps" and
"train N/2, stop, resume, train N/2" give identical metrics (tests/test_resume.py).

Saves are atomic (write to .tmp, then rename), so a kill mid-save never corrupts ckpt.pt.
Result files use atomic_open() for the same reason: their existence means a job is finished.
Checkpoints are pickles: only load files this project wrote.
"""
import contextlib
import os
import random

import numpy as np
import torch

CKPT_NAME = "ckpt.pt"


def rng_state() -> dict:
    s = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        s["mps"] = torch.mps.get_rng_state()
    return s


def set_rng_state(s: dict) -> None:
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])
    if "mps" in s and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        torch.mps.set_rng_state(s["mps"])


def atomic_save(obj, path: str) -> None:
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


@contextlib.contextmanager
def atomic_open(path: str, **kwargs):
    """Text file that appears at `path` only once it is completely written."""
    tmp = path + ".tmp"
    with open(tmp, "w", **kwargs) as f:
        yield f
    os.replace(tmp, path)


def save(run_dir: str, **state) -> None:
    state["rng"] = rng_state()
    atomic_save(state, os.path.join(run_dir, CKPT_NAME))


def load(run_dir: str):
    path = os.path.join(run_dir, CKPT_NAME)
    if not os.path.exists(path):
        return None
    # our own file; contains RNG tuples, so weights_only=False is required
    # RNG states must stay on CPU
    return torch.load(path, map_location="cpu", weights_only=False)


def truncate_metrics(path: str, key: str, last_value) -> None:
    """Drop metrics.jsonl rows written after the checkpoint (they will be re-written)."""
    import json
    if not os.path.exists(path):
        return
    rows = [l for l in open(path) if l.strip()]
    keep = [l for l in rows if json.loads(l)[key] <= last_value]
    if len(keep) != len(rows):
        with open(path, "w") as f:
            f.writelines(keep)


def is_complete(run_dir: str) -> bool:
    return os.path.exists(os.path.join(run_dir, "summary.json"))
