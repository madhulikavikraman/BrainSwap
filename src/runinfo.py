"""
Run metadata recorded in every run_config.json and printed at the top of every log.

    from runinfo import collect_run_info, log_header
    info = collect_run_info(device)     # dict, JSON-serialisable
    log_header(info)                    # prints one block at the top of a log

Fields: device, gpu_name (torch, cross-checked with nvidia-smi), hostname, git hash +
dirty flag (uncommitted code or settings; results don't count), platform, python / torch /
numpy versions, Slurm job id, Colab flag, UTC time.
"""
import datetime as _dt
import json
import os
import platform
import socket
import subprocess
import sys

import torch

CODE_PATHS = ("src", "scripts", "configs", "requirements.txt")
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # git runs from here


def _run(cmd, cwd=None):
    try:
        out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def git_info(repo_dir: str = ROOT_DIR) -> dict:
    sha = _run(["git", "rev-parse", "HEAD"], cwd=repo_dir)
    # saved results must not mark later runs as dirty
    status = _run(["git", "status", "--porcelain", "--", *CODE_PATHS], cwd=repo_dir)
    return {
        "git_hash": sha,
        "git_dirty": None if status is None else bool(status),
        "git_branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_dir),
    }


def gpu_name(device=None):
    dev = torch.device(device) if device is not None else None
    if dev is not None and dev.type == "mps":
        return "Apple MPS (" + (platform.processor() or platform.machine()) + ")"
    if torch.cuda.is_available() and (dev is None or dev.type == "cuda"):
        idx = dev.index if (dev is not None and dev.index is not None) else 0
        return torch.cuda.get_device_name(idx)
    return None


def nvidia_smi_name():
    out = _run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
    return out.splitlines()[0].strip() if out else None


def is_colab() -> bool:
    return "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ


def collect_run_info(device=None) -> dict:
    import numpy as np
    info = {
        "device": str(device) if device is not None else None,
        "gpu_name": gpu_name(device),
        "nvidia_smi": nvidia_smi_name(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "colab": is_colab(),
        "utc_time": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "argv": sys.argv,
    }
    info.update(git_info())
    return info


def log_header(info: dict, stream=None) -> None:
    stream = stream or sys.stdout
    keys = ["utc_time", "hostname", "device", "gpu_name", "nvidia_smi", "git_hash",
            "git_dirty", "git_branch", "torch", "python", "slurm_job_id", "colab"]
    print("=" * 72, file=stream)
    for k in keys:
        print(f"# {k:13s}: {info.get(k)}", file=stream)
    print("=" * 72, file=stream, flush=True)


if __name__ == "__main__":
    from device import get_device
    i = collect_run_info(get_device("auto"))
    log_header(i)
    print(json.dumps(i, indent=2))
