"""Split lock: development entry points refuse test partitions without a matching freeze."""

import json

import pytest

import provenance


def test_development_splits_pass():
    provenance.check_split_access("dev", "m", "c", None, "s")


def test_test_split_requires_freeze():
    with pytest.raises(PermissionError):
        provenance.check_split_access("test-p1", "m", "c", None, "s")


def test_freeze_must_match_plan_and_hashes(tmp_path):
    freeze = {"plan": "p1", "split": "test-p1", "manifest_sha256": "m", "source_sha256": "s",
              "config_sha256": ["c"]}
    path = tmp_path / "freeze.json"
    path.write_text(json.dumps(freeze))
    provenance.check_split_access("test-p1", "m", "c", str(path), "s")
    for split, manifest, config, source in (("test-p2", "m", "c", "s"), ("test-p1", "x", "c", "s"),
                                            ("test-p1", "m", "x", "s"), ("test-p1", "m", "c", "x")):
        with pytest.raises(PermissionError):
            provenance.check_split_access(split, manifest, config, str(path), source)
