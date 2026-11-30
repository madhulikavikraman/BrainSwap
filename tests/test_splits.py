"""Prepared datasets match the Phase 1 fact sheet (skipped if a dataset is not prepared)."""
import json
import os

import pytest

from paths import load_paths
from prepare_data import EXPECTED, EXPECTED_VOCAB, content_hash

P = load_paths("auto")      # local or Colab (Drive): whichever this machine is


@pytest.mark.parametrize("ds", sorted(EXPECTED))
def test_split_sizes_and_manifest(ds):
    d = P.dataset_dir(ds)
    man_path = os.path.join(d, "data_manifest.json")
    if not os.path.exists(man_path):
        pytest.skip(f"{ds} not prepared (python scripts/prepare_data.py --dataset {ds})")
    from data_pipeline import load_split, load_vocab
    man = json.load(open(man_path))
    sizes = tuple(len(load_split(d, s)[0]) for s in ("train", "val", "test"))
    assert sizes == EXPECTED[ds]
    assert len(load_vocab(d)) == EXPECTED_VOCAB[ds]
    for s in ("train", "val", "test"):                  # data on disk = data in the manifest
        t, l, _ = load_split(d, s)
        assert content_hash(t, l) == man["splits"][s]["content_sha256"]
    # splits are disjoint (ids index the original train file for train/val)
    if ds != "clinc150":                                # official files number their own rows
        tr, va = set(load_split(d, "train")[2]), set(load_split(d, "val")[2])
        assert not (tr & va)


def test_banking77_source_is_the_one_phase1_used():
    man_path = os.path.join(P.dataset_dir("banking77"), "data_manifest.json")
    if not os.path.exists(man_path):
        pytest.skip("banking77 not prepared")
    assert json.load(open(man_path))["source"] == "csv"


def test_nested_subsets_are_nested_and_seeded():
    d = P.dataset_dir("banking77")
    if not os.path.exists(os.path.join(d, "config.json")):
        pytest.skip("banking77 not prepared")
    from data_pipeline import load_split
    from lowdata_subsets import make_nested_subsets
    t, l, ids = load_split(d, "train")
    a = make_nested_subsets(t, l, ids, per_class_sizes=[10, 25], seed=27)
    b = make_nested_subsets(t, l, ids, per_class_sizes=[10, 25], seed=27)
    c = make_nested_subsets(t, l, ids, per_class_sizes=[10], seed=27)
    assert a[10][2] == b[10][2] == c[10][2]           # same seed -> same subset, any size list
    assert set(a[10][2]) <= set(a[25][2])
    assert len(a[10][2]) == 770 and len(a[25][2]) == 1925   # = Phase 1 run_config n_subset


@pytest.mark.parametrize("ds", sorted(EXPECTED))
def test_prepared_data_identical_to_reference(ds):
    """A fresh clone (laptop or Colab) that re-prepares data must get byte-identical splits."""
    from conftest import ROOT
    man_path = os.path.join(P.dataset_dir(ds), "data_manifest.json")
    if not os.path.exists(man_path):
        pytest.skip(f"{ds} not prepared")
    ref = json.load(open(os.path.join(ROOT, "checksums", "data_manifests", f"{ds}.json")))
    got = json.load(open(man_path))
    for s in ("train", "val", "test"):
        assert got["splits"][s] == ref["splits"][s], f"{ds}/{s} differs from the reference data"
    assert got["vocab_sha256"] == ref["vocab_sha256"] and got["classes_sha256"] == ref["classes_sha256"]
