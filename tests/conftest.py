"""Pytest setup: import modules from src/ and share a Dev-manifest fixture."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import stream  # noqa: E402


@pytest.fixture(scope="session")
def dev_manifest():
    manifest, _ = stream.load_manifest(os.path.join(os.path.dirname(__file__), "..", "manifests", "dev.json"))
    return manifest
