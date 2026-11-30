"""Shared helpers: source/config hashing, git state, package versions and the test lock."""

import hashlib
import importlib.metadata
import json
import os
import subprocess

import constants

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE_DIRS = ("src", "scripts", "manifests")
_PACKAGES = ("torch", "transformers", "tokenizers", "numpy", "huggingface-hub")


def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout


def tracked_sources() -> list[str]:
    return sorted(p for p in _git("ls-files", *SOURCE_DIRS).splitlines() if not p.endswith("env.sh"))


def source_hash() -> str:
    digest = hashlib.sha256()
    for path in tracked_sources():
        digest.update(path.encode())
        with open(os.path.join(REPO, path), "rb") as f:
            digest.update(hashlib.sha256(f.read()).digest())
    return digest.hexdigest()


def dirty_sources() -> list[str]:
    return [line[3:] for line in _git("status", "--porcelain", "--", *SOURCE_DIRS).splitlines()]


def record(device_name: str, model: str) -> dict:
    versions = {}
    for package in _PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "commit": _git("rev-parse", "HEAD").strip(),
        "dirty_sources": dirty_sources(),
        "source_sha256": source_hash(),
        "packages": versions,
        "model": constants.MODELS[model][0],
        "model_revision": constants.MODELS[model][1],
        "device": device_name,
        "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
    }


def check_split_access(split: str, manifest_sha: str, config_sha: str, freeze_path: str | None,
                       source_sha: str) -> None:
    """Allow development splits; allow a test split only under its plan's matching freeze."""
    if split in constants.DEVELOPMENT_SPLITS:
        return
    if split not in constants.TEST_SPLIT_PLANS:
        raise PermissionError(f"unknown split {split}")
    if freeze_path is None:
        raise PermissionError(f"{split} requires a freeze manifest")
    with open(freeze_path) as f:
        freeze = json.load(f)
    expected = {"plan": constants.TEST_SPLIT_PLANS[split], "split": split,
                "manifest_sha256": manifest_sha, "source_sha256": source_sha}
    for field, value in expected.items():
        if freeze.get(field) != value:
            raise PermissionError(f"freeze mismatch on {field}")
    if config_sha not in freeze.get("config_sha256", []):
        raise PermissionError("config is not in the freeze manifest")
