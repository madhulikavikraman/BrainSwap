"""
Device selection shared by every Phase 2 script.

    from device import add_device_arg, get_device, sync
    add_device_arg(parser)                    # adds --device {auto,cuda,mps,cpu}
    dev = get_device(args.device)             # auto: cuda -> mps -> cpu

MPS notes
- PYTORCH_ENABLE_MPS_FALLBACK=1 makes an op MPS lacks run on CPU instead of raising. torch
  reads it when it is first imported, so the reliable way is to export it in the shell
  (env.sh does). Setting it below only helps if this module is imported before torch;
  get_device("mps"/"auto") warns when torch was imported first without it.
- tests/test_device.py checks that MPS gives the same loss as CPU on a tiny batch for
  every registry family before MPS is used for real runs.
- Never mix devices inside a paired comparison: the device is recorded in every
  run_config.json (see runinfo.py) and collect.py refuses to pair runs across devices.
"""
import os
import sys
import warnings

_FALLBACK_EFFECTIVE = ("torch" not in sys.modules) or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1"
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch  # noqa: E402

DEVICE_CHOICES = ("auto", "cuda", "mps", "cpu")


def mps_available() -> bool:
    return bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_available()


def get_device(pref: str = "auto") -> torch.device:
    """Resolve a device preference. Explicit choices fail loudly if unavailable."""
    pref = (pref or "auto").lower()
    if pref not in DEVICE_CHOICES:
        raise ValueError(f"--device must be one of {DEVICE_CHOICES}, got {pref!r}")
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if mps_available():
            _warn_fallback()
            return torch.device("mps")
        return torch.device("cpu")
    if pref == "mps":
        _warn_fallback()
    if pref == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available")
    if pref == "mps" and not mps_available():
        raise RuntimeError("--device mps requested but MPS is not available")
    return torch.device(pref)


def _warn_fallback():
    if not _FALLBACK_EFFECTIVE:
        warnings.warn("torch was imported before PYTORCH_ENABLE_MPS_FALLBACK=1 was set, so ops "
                      "missing on MPS will raise instead of falling back to CPU. "
                      "Export it in the shell (source phase2/env.sh).", RuntimeWarning)


def add_device_arg(parser, default: str = "auto"):
    parser.add_argument("--device", choices=DEVICE_CHOICES, default=default,
                        help="auto = cuda -> mps -> cpu")
    return parser


def sync(device) -> None:
    """Block until queued work on `device` is done (needed around timers)."""
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elif dev.type == "mps":
        torch.mps.synchronize()


def reset_peak_memory(device) -> None:
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)


def peak_memory_mib(device):
    """Peak allocated memory in MiB on CUDA. MPS/CPU have no peak counter: returns None."""
    dev = torch.device(device)
    if dev.type == "cuda":
        return torch.cuda.max_memory_allocated(dev) / 2**20
    return None


def seed_everything(seed: int) -> None:
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)   # also seeds CUDA and MPS generators
