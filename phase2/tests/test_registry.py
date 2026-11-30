"""Registry: names, flags, param counts vs Phase 1 run configs, and a train->save->load->test
round trip for every buildable variant."""
import glob
import json
import os

import pytest
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset

import registry as R
from conftest import PHASE2

PHASE1_RESULTS = os.path.join(os.path.dirname(PHASE2), "CSCI-544 Project-27",
                              "brainswap-phase2-code", "results")
# vocab sizes of the Phase 1 data (20NG: capped at 20k; Banking77: 2,260, which the CSV
# source reproduces and which the Phase 1 parameter counts imply)
PHASE1_DATA = {"lowdata-20ng": (20000, 20), "lowdata-banking77": (2260, 77), "gen-20ng": (20000, None)}
TINY = dict(embed_dim=32, num_heads=4, num_layers=1, ffn_dim=64, max_len=16, dropout=0.1)
V, C, T = 60, 5, 12


def test_names_unique_and_plain_names_present():
    assert len(set(R.REGISTRY)) == len(R.REGISTRY)
    for fam in ("cls", "gen", "rnn", "control"):   # "transformer" names one model per family
        plains = [v.plain for v in R.REGISTRY.values() if v.family == fam]
        assert len(set(plains)) == len(plains), f"two {fam} variants share a plain name"
    for v in R.REGISTRY.values():
        assert v.plain and v.what and v.family in ("cls", "gen", "rnn", "control")
        assert v.status == "ready" or v.status.startswith("planned:")
        assert set(v.tasks) <= set(R.TASKS)


def test_phase1_variant_lists_are_in_registry():
    import train_lowdata, lowdata_test
    assert set(train_lowdata.VARIANTS) <= set(R.names("cls"))
    assert set(lowdata_test.VARIANTS) <= set(R.names("cls"))


def test_gen_names_round_trip_through_train_generation():
    """train_generation names its run folders from flags; they must equal registry names."""
    from train_generation import _variant_name
    for n in R.names("gen"):
        f = R.get(n).flags
        assert _variant_name(f.get("bank_size", 0), f.get("learn_beta", False), f.get("steps", 1),
                             f.get("force_hopfield", False), f.get("hopfield_init", "xavier")) == n


def test_train_flags_parse_back_to_same_variant():
    import argparse
    from train_generation import _variant_name
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank_size", type=int); ap.add_argument("--learn_beta", action="store_true")
    ap.add_argument("--steps", type=int, default=1); ap.add_argument("--force_hopfield", action="store_true")
    ap.add_argument("--hopfield_init", default="xavier")
    for n in R.names("gen"):
        a = ap.parse_args(R.train_flags(n))
        assert _variant_name(a.bank_size, a.learn_beta, a.steps, a.force_hopfield, a.hopfield_init) == n


def test_param_counts_match_every_phase1_run_config():
    cfgs = sorted(glob.glob(os.path.join(PHASE1_RESULTS, "*", "*", "run_config.json")))
    assert len(cfgs) == 57, f"expected 48 classification + 9 generation run configs, found {len(cfgs)}"
    for path in cfgs:
        cfg = json.load(open(path))
        group = os.path.basename(os.path.dirname(os.path.dirname(path)))
        vocab, classes = PHASE1_DATA[group]
        got = R.count_params(cfg["variant"], vocab_size=vocab, num_classes=classes)
        assert got == cfg["n_params"], f"{path}: registry {got:,} vs Phase 1 {cfg['n_params']:,}"


@pytest.mark.parametrize("vocab,classes", [(20000, 20), (2260, 77)])
def test_baseline_wide_within_tolerance(vocab, classes):
    tgt = R.count_params(R.WIDE_TARGET, vocab_size=vocab, num_classes=classes)
    wide = R.count_params("baseline_wide", vocab_size=vocab, num_classes=classes)
    assert abs(wide - tgt) / tgt < R.PARAM_MATCH_TOL
    if vocab == 20000:   # the handoff's arithmetic
        assert R.matched_ffn_dim(vocab, classes) == 1252 and wide == 8_785_316
    wide_ffn = R.matched_ffn_dim(vocab, classes)
    R.build("baseline_wide", vocab_size=V, num_classes=C, **TINY)          # tiny base width works
    with torch.device("meta"):
        R.build("baseline_wide", vocab_size=vocab, num_classes=classes, wide_ffn_dim=wide_ffn)
        with pytest.raises(ValueError):
            R.build("baseline_wide", vocab_size=vocab, num_classes=classes, wide_ffn_dim=wide_ffn + 1)
        with pytest.raises(ValueError):
            R.build("baseline", vocab_size=vocab, num_classes=classes, wide_ffn_dim=wide_ffn)


def test_planned_variants_refuse_to_build():
    for n in R.names(ready_only=False):
        v = R.get(n)
        if not v.ready:
            with pytest.raises(NotImplementedError):
                R.build(n, vocab_size=V, num_classes=C)


def test_run_prefixes_follow_phase1_naming():
    assert R.run_prefix("hpool+hmem", 27, 10) == "lowdata-hpool+hmem-n10-seed27"
    assert R.run_prefix("bank0+beta", 28) == "gen-bank0+beta-seed28"
    # glob for bank0 must not catch bank0+beta folders
    import fnmatch
    assert not fnmatch.fnmatch("gen-bank0+beta-seed27-13233328", R.run_prefix("bank0", 27) + "-*")


def _tiny_cls_data(n=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    tok = torch.randint(2, V, (n, T), generator=g)
    pad = torch.zeros(n, T, dtype=torch.bool)
    pad[::3, -4:] = True
    tok[pad] = 0
    y = torch.arange(n) % C
    return TensorDataset(tok, pad, y)


def _train_few_steps(model, name, ds, steps=4):
    from train_lowdata import refresh_memory
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model.train()
    for s in range(steps):
        if R.get(name).family == "cls":
            if R.get(name).needs_memory:
                refresh_memory(model, ds, "cpu")
            idx = torch.arange(s * 8, s * 8 + 8) % len(ds)
            tok, pad, y = ds[idx]
            kw = {"query_positions": idx} if R.get(name).needs_memory else {}
            loss = nn.functional.cross_entropy(model(tok, pad, **kw), y)
        else:
            tok = ds.tensors[0][:8]
            logits = model(tok[:, :-1])
            loss = nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), tok[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    return loss.item()


@pytest.mark.parametrize("name", R.names("cls") + R.names("gen"))
def test_round_trip_train_save_load_test(name, tmp_path):
    from train_lowdata import refresh_memory
    ds = _tiny_cls_data()
    torch.manual_seed(0)
    m = R.build(name, vocab_size=V, num_classes=C, **TINY)
    loss = _train_few_steps(m, name, ds)
    assert loss == loss, "NaN loss"
    path = tmp_path / "best.pt"
    torch.save(m.state_dict(), path)

    torch.manual_seed(123)                          # different init: load must overwrite all of it
    m2 = R.build(name, vocab_size=V, num_classes=C, **TINY)
    m2.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    m.eval(); m2.eval()
    if R.get(name).needs_memory:                     # test-time memory: labeled subset, no mask
        refresh_memory(m, ds, "cpu"); refresh_memory(m2, ds, "cpu")
    tok, pad, _ = ds.tensors
    with torch.no_grad():
        out1 = m(tok, pad) if R.get(name).family == "cls" else m(tok[:, :-1])
        out2 = m2(tok, pad) if R.get(name).family == "cls" else m2(tok[:, :-1])
    assert torch.equal(out1, out2)
    assert R.count_params(name, vocab_size=V, num_classes=C, **TINY) == sum(
        p.numel() for p in m2.parameters() if p.requires_grad)


@pytest.mark.parametrize("name", R.names("cls") + R.names("gen"))
def test_example_batch_and_random_memory_run(name):
    torch.manual_seed(0)
    m = R.build(name, vocab_size=V, num_classes=C, **TINY).eval()
    R.fill_random_memory(m, name, memory_size=2 * C, num_classes=C, embed_dim=TINY["embed_dim"])
    b = R.example_batch(name, 3, TINY["max_len"], V)
    with torch.no_grad():
        out = R.forward(m, b)
    assert out.shape[0] == 3 and torch.isfinite(out).all()
