"""Exploratory k-winners-take-all (kWTA) and sparse-encoder + memory (docs/PROMPT_K_HYBRID.md)."""
import json
import math
import os
import subprocess
import sys

import pytest
import torch
import torch.nn as nn

import energy
import registry as R
from conftest import ROOT
from model import PreNormTransformerBlock, TransformerEncoder, kwta, kwta_k

TINY = dict(embed_dim=32, num_heads=4, num_layers=2, ffn_dim=64, max_len=16, dropout=0.1)
V, C = 60, 5
KWTA = [f"kwta{p:02d}" for p in R.KWTA_PERCENTS]
P1_SRC = os.path.join(ROOT, "phase1", "code")
ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
       "PYTHONDONTWRITEBYTECODE": "1"}


class OriginalBlock(nn.Module):
    """PreNormTransformerBlock exactly as it was before kWTA was added (phase2-final)."""

    def __init__(self, embed_dim, num_heads, ffn_dim, dropout, attn_cls, attn_kwargs):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = attn_cls(embed_dim, num_heads, dropout=dropout, **attn_kwargs)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ff = nn.Sequential(nn.Linear(embed_dim, ffn_dim), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(ffn_dim, embed_dim), nn.Dropout(dropout))

    def forward(self, x, key_padding_mask=None, attn_mask=None):
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed, key_padding_mask=key_padding_mask,
                                attn_mask=attn_mask)
        x = x + attn_out
        x = x + self.ff(self.norm2(x))
        return x


def _batch(seed=0, B=3, T=10):
    g = torch.Generator().manual_seed(seed)
    tok = torch.randint(2, V, (B, T), generator=g)
    pad = torch.zeros(B, T, dtype=torch.bool)
    pad[0, 7:] = True                           # some padding
    tok[pad] = 0
    return tok, pad


# ── 1. off = unchanged ───────────────────────────────────────────────────────

@pytest.mark.parametrize("use_meter", [False, True])
def test_kwta_off_is_bit_identical_to_the_original_block(use_meter):
    args = (32, 4, 64, 0.1, nn.MultiheadAttention, {"batch_first": True})
    torch.manual_seed(0)
    old = OriginalBlock(*args)
    torch.manual_seed(0)
    new = PreNormTransformerBlock(*args)
    assert list(old.state_dict()) == list(new.state_dict())          # same names, same order
    assert all(torch.equal(a, b) for a, b in zip(old.state_dict().values(), new.state_dict().values()))
    if use_meter:                                 # measuring activity must not change anything
        new.meter, new.meter_name = energy.FiringRateMeter(), "layer1"
    x = torch.randn(3, 10, 32)
    pad = _batch()[1]
    outs, grads = [], []
    for m in (old, new):                         # train mode: dropout draws must match too
        m.train()
        torch.manual_seed(1)
        xi = x.clone().requires_grad_(True)
        y = m(xi, key_padding_mask=pad)
        y.pow(2).sum().backward()
        outs.append(y.detach())
        grads.append([xi.grad] + [p.grad for p in m.parameters()])
    assert torch.equal(outs[0], outs[1])
    assert all(torch.equal(a, b) for a, b in zip(*grads))


def test_baseline_training_identical_to_phase1_code(tmp_path):
    """End to end: the Phase 2 loop with the kWTA-aware model trains the transformer exactly
    as the original Phase 1 code did (same metrics, same weights)."""
    from make_tiny_data import make
    data = tmp_path / "data"
    make(str(data), num_classes=5, per_class_train=12)
    common = ["--variant", "baseline", "--per_class", "10", "--seed", "28",
              "--data_dir", str(data) + "/", "--max_steps", "40", "--eval_every", "20",
              "--batch_size", "16", "--embed_dim", "32", "--num_heads", "4", "--num_layers", "1",
              "--ffn_dim", "64"]
    r = subprocess.run([sys.executable, os.path.join(P1_SRC, "train_lowdata.py"), *common,
                        "--results_base", str(tmp_path / "p1") + "/"],
                       env={**ENV, "SLURM_JOB_ID": "t"}, capture_output=True, text=True,
                       cwd=str(tmp_path))
    assert r.returncode == 0, r.stderr[-2000:]
    r = subprocess.run([sys.executable, "src/train_lowdata.py", *common, "--device", "cpu",
                        "--run_tag", "t", "--results_base", str(tmp_path / "p2") + "/"],
                       env=ENV, capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    name = "lowdata-baseline-n10-seed28-t"
    assert (tmp_path / "p1" / name / "metrics.jsonl").read_text() == \
           (tmp_path / "p2" / name / "metrics.jsonl").read_text()
    a = torch.load(tmp_path / "p1" / name / "best.pt", weights_only=True)
    b = torch.load(tmp_path / "p2" / name / "best.pt", weights_only=True)
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_old_checkpoints_load_into_sparse_models():
    """kWTA adds no weights: a transformer checkpoint loads into every sparse variant."""
    torch.manual_seed(0)
    state = R.build("baseline", vocab_size=V, num_classes=C, **TINY).state_dict()
    for name in KWTA:
        m = R.build(name, vocab_size=V, num_classes=C, **TINY)
        m.load_state_dict(state)                  # strict: same keys and shapes
        assert R.count_params(name, vocab_size=V, num_classes=C, **TINY) == \
            R.count_params("baseline", vocab_size=V, num_classes=C, **TINY)
    assert R.count_params("kwta10+hmem", vocab_size=V, num_classes=C, **TINY) == \
        R.count_params("hmem", vocab_size=V, num_classes=C, **TINY)


# ── 2. exactly k active units per real word ──────────────────────────────────

@pytest.mark.parametrize("frac", [0.5, 0.25, 0.10, 0.05])
def test_k_is_the_rounded_up_share(frac):
    assert kwta_k(1024, frac) == math.ceil(frac * 1024)
    assert kwta_k(64, frac) == max(1, math.ceil(frac * 64))


def test_kwta_keeps_exactly_the_k_largest():
    h = torch.randn(4, 7, 50)
    out = kwta(h, 6)
    assert ((out != 0).sum(-1) == 6).all()
    kept = out != 0
    smallest_kept = torch.where(kept, h, torch.full_like(h, math.inf)).amin(-1)
    largest_dropped = torch.where(kept, torch.full_like(h, -math.inf), h).amax(-1)
    assert (smallest_kept > largest_dropped).all()
    assert torch.equal(out[kept], h[kept])
    assert torch.equal(kwta(h, 50), h) and torch.equal(kwta(h, 99), h)


@pytest.mark.parametrize("name", KWTA)
def test_every_layer_has_k_active_units_per_real_word(name):
    torch.manual_seed(0)
    m = R.build(name, vocab_size=V, num_classes=C, **TINY).eval()
    meter = energy.FiringRateMeter()
    for i, block in enumerate(m.encoder.layers, 1):
        block.meter, block.meter_name = meter, f"layer{i}"
    tok, pad = _batch()
    with torch.no_grad():
        m(tok, pad)
    k = kwta_k(TINY["ffn_dim"], R.get(name).flags["kwta_frac"])
    rates = meter.rates()
    assert set(rates) == {f"layer{i}" for i in range(1, TINY["num_layers"] + 1)}
    for r in rates.values():
        assert r == pytest.approx(k / TINY["ffn_dim"], abs=1e-9)
    # padding is left out of the count
    assert meter.slots["layer1"] == (~pad).sum().item() * TINY["ffn_dim"]


# ── 3. gradients only through kept units ─────────────────────────────────────

def test_gradient_flows_through_kept_units_only():
    h = torch.randn(2, 5, 40, requires_grad=True)
    w = torch.randn(2, 5, 40)
    out = kwta(h, 8)
    (out * w).sum().backward()
    kept = out.detach() != 0
    assert torch.equal(h.grad[kept], w[kept])
    assert (h.grad[~kept] == 0).all()


@pytest.mark.parametrize("name", ["kwta10", "kwta10+hmem"])
def test_sparse_models_learn(name):
    from train_lowdata import refresh_memory
    from torch.utils.data import TensorDataset
    g = torch.Generator().manual_seed(0)
    tok = torch.randint(2, V, (20, 12), generator=g)
    pad = torch.zeros(20, 12, dtype=torch.bool)
    y = torch.arange(20) % C
    ds = TensorDataset(tok, pad, y)
    torch.manual_seed(0)
    m = R.build(name, vocab_size=V, num_classes=C, **{**TINY, "dropout": 0.0})
    if R.get(name).needs_memory:
        refresh_memory(m, ds, "cpu")
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    losses = []
    for _ in range(40):
        kw = {"query_positions": torch.arange(20)} if R.get(name).needs_memory else {}
        loss = nn.functional.cross_entropy(m(tok, pad, **kw), y)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
        lin1 = m.encoder.layers[0].ff[0]
        assert lin1.weight.grad is not None and lin1.weight.grad.abs().sum() > 0
    assert losses[-1] < 0.5 * losses[0]


# ── 4. exact resume ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("variant", ["kwta10", "kwta10+hmem"])
def test_sparse_resume_is_exact(tmp_path, variant):
    from make_tiny_data import make
    data = tmp_path / "data"
    make(str(data), num_classes=5, per_class_train=12)
    base = [sys.executable, "src/train_lowdata.py", "--variant", variant, "--per_class", "10",
            "--seed", "27", "--data_dir", str(data) + "/", "--max_steps", "240", "--eval_every", "30",
            "--patience", "100", "--batch_size", "16", "--device", "cpu", "--run_tag", "t",
            "--embed_dim", "32", "--num_heads", "4", "--num_layers", "1", "--ffn_dim", "64"]

    def run(*extra):
        r = subprocess.run(base + list(extra), cwd=ROOT, env=ENV, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        return r.stdout

    run("--results_base", str(tmp_path / "full") + "/")
    run("--results_base", str(tmp_path / "split") + "/", "--stop_after_steps", "90")
    assert "resumed at step 90" in run("--results_base", str(tmp_path / "split") + "/", "--resume")
    fd, rd = (tmp_path / x / f"lowdata-{variant}-n10-seed27-t" for x in ("full", "split"))
    assert (fd / "metrics.jsonl").read_text() == (rd / "metrics.jsonl").read_text()
    for f in ("best.pt", "last.pt"):
        a, b = (torch.load(d / f, weights_only=True) for d in (fd, rd))
        assert all(torch.equal(a[k], b[k]) for k in a)
    cfg = json.loads((fd / "run_config.json").read_text())
    assert cfg["kwta_frac"] == 0.10 and cfg["kwta_k"] == kwta_k(64, 0.10)


# ── 5. sparse + memory: build, memory, save and load ─────────────────────────

def test_sparse_memory_model_saves_loads_and_uses_memory(tmp_path):
    from torch.utils.data import TensorDataset
    from train_lowdata import HMemClassifier, refresh_memory
    g = torch.Generator().manual_seed(0)
    tok = torch.randint(2, V, (15, 12), generator=g)
    pad = torch.zeros(15, 12, dtype=torch.bool)
    ds = TensorDataset(tok, pad, torch.arange(15) % C)
    torch.manual_seed(0)
    m = R.build("kwta25+hmem", vocab_size=V, num_classes=C, **TINY)
    assert isinstance(m, HMemClassifier)
    assert all(b.kwta_k == kwta_k(TINY["ffn_dim"], 0.25) for b in m.encoder.layers)
    refresh_memory(m, ds, "cpu")
    assert m.hmem.mem_embeddings.shape == (15, TINY["embed_dim"])
    torch.save(m.state_dict(), tmp_path / "best.pt")
    torch.manual_seed(5)
    m2 = R.build("kwta25+hmem", vocab_size=V, num_classes=C, **TINY)
    m2.load_state_dict(torch.load(tmp_path / "best.pt", weights_only=True))
    m.eval(); m2.eval()
    refresh_memory(m, ds, "cpu"); refresh_memory(m2, ds, "cpu")
    with torch.no_grad():
        assert torch.equal(m(tok, pad), m2(tok, pad))


def test_memory_diagnostics_accept_the_sparse_memory_model():
    import memory_diagnostics as MD
    torch.manual_seed(0)
    m = R.build("kwta10+hmem", vocab_size=V, num_classes=C, **TINY).eval()
    R.fill_random_memory(m, "kwta10+hmem", memory_size=10, num_classes=C, embed_dim=TINY["embed_dim"])
    z = torch.randn(8, TINY["embed_dim"])
    labels = torch.arange(8) % C
    out = MD.memory_changes(m, z, labels, "cpu")
    assert set(out) == {"unchanged", "zeroed", "shuffled", "swapped"}


# ── 6. operation counts ──────────────────────────────────────────────────────

def test_full_share_counts_the_same_as_the_dense_transformer():
    for T in (13, 128):
        assert energy.kwta_encoder_ops(T)["total"] == energy.transformer_encoder_ops(T)
        assert energy.kwta_encoder_ops(T, kwta_frac=1.0)["total"] == energy.transformer_encoder_ops(T)


def test_pre_registered_saving_arithmetic():
    """docs/PREDICTIONS.md amendment: saving ~0.31 x (1 - share), never above ~31% at T=128."""
    dense = energy.transformer_encoder_ops(128)
    expected = {0.5: 0.1538, 0.25: 0.2308, 0.10: 0.2767, 0.05: 0.2921}
    for f, saving in expected.items():
        assert 1 - energy.kwta_encoder_ops(128, kwta_frac=f)["total"] / dense == pytest.approx(saving, abs=1e-4)
    parts = energy.kwta_encoder_ops(128)["per_layer"]
    assert parts["ffn_out"] / sum(parts.values()) == pytest.approx(0.3077, abs=1e-4)


# ── choice of k and the launcher ─────────────────────────────────────────────

def _fake_runs(base, accs, per_class=10, tag="p2"):
    for v, by_seed in accs.items():
        for s, a in by_seed.items():
            d = base / f"{R.run_prefix(v, s, per_class)}-{tag}"
            d.mkdir(parents=True)
            (d / "summary.json").write_text(json.dumps({"best_val_acc": a}))


def test_choice_prefers_fewer_units_within_half_a_point(tmp_path):
    import kwta_analysis as KA
    _fake_runs(tmp_path, {"kwta50": {27: .700, 28: .700, 29: .700},
                          "kwta25": {27: .703, 28: .703, 29: .703},     # best
                          "kwta10": {27: .699, 28: .699, 29: .699},     # 0.4 below: tied
                          "kwta05": {27: .690, 28: .690, 29: .690}})    # 1.3 below: not tied
    out = KA.choose(str(tmp_path), KWTA, 10, [27, 28, 29], 0.5, "p2")
    assert out["chosen"] == "kwta10" and set(out["tied"]) == {"kwta50", "kwta25", "kwta10"}
    assert out["split"] == "validation"


def test_choice_refuses_with_a_missing_run(tmp_path):
    import kwta_analysis as KA
    _fake_runs(tmp_path, {v: {27: .7, 28: .7} for v in KWTA})
    with pytest.raises(SystemExit):
        KA.choose(str(tmp_path), KWTA, 10, [27, 28, 29], 0.5, "p2")


def test_launcher_stages(tmp_path):
    import stage_jobs
    from paths import load_paths
    cfg = tmp_path / "paths.yaml"
    cfg.write_text(f"data_dir: {tmp_path}/data\nresults_dir: {tmp_path}/results\n"
                   f"final_results_dir: {tmp_path}/final\nlogs_dir: {tmp_path}/logs\n"
                   f"hf_cache: {tmp_path}/hf\n")
    P = load_paths(str(cfg), create=True)
    s8 = stage_jobs.jobs_for(8, P, "cpu")
    train = [j for j in s8 if j.part == "cls"]
    assert len(train) == 15 and {j.per_class for j in train} == {10}
    assert {j.comparison for j in train} == {"kwta-banking77/n10"}
    # reused transformer runs keep the H1 folder names, so finished ones are skipped
    assert P.results("lowdata-banking77", "lowdata-baseline-n10-seed27-p2") in {j.run_dir for j in train}
    s9 = stage_jobs.jobs_for(9, P, "cpu")
    assert [j.part for j in s9] == ["check"]          # no choice yet
    os.makedirs(os.path.dirname(stage_jobs.kwta_choice_path(P)), exist_ok=True)
    with open(stage_jobs.kwta_choice_path(P), "w") as f:
        json.dump({"chosen": "kwta25"}, f)
    s9 = stage_jobs.jobs_for(9, P, "cpu")
    order = [j.name for j in s9]
    first25 = next(i for i, j in enumerate(s9) if j.part == "cls" and j.per_class == 25)
    hybrid = [i for i, j in enumerate(s9) if j.variant == "kwta25+hmem"]
    assert len(hybrid) == 3 and max(hybrid) < first25              # Experiment B comes first
    assert order.index("score/exploratory-n10") < first25
    # all four 2x2 cells form one comparison (P3 reruns the whole 2x2, P7 checks it all)
    b_jobs = [j for j in s9 if j.comparison == "hybrid-banking77/n10"]
    assert sorted({j.variant for j in b_jobs}) == ["baseline", "hmem", "kwta25", "kwta25+hmem"]
    assert len(b_jobs) == 12
    report = s9[-1]
    assert report.name == "report/exploratory-tables"
    assert P.results("exploratory", "lowdata-test-banking77-n25.json") in report.needs
    assert stage_jobs.pivots_path(P, 9) == P.results("exploratory", "pivots.json")
    assert stage_jobs.pivots_path(P, 1) == P.results("pivots.json")


def test_exploratory_variants_stay_out_of_phase2_listings():
    """bench.py, lowdata_test.py and the H1 tables list variants with names(): unchanged."""
    assert not any("kwta" in n for n in R.names("cls"))
    assert set(KWTA) <= set(R.names("cls", exploratory=True))
    assert R.names("cls") == ["baseline", "hpool", "hmem", "hpool+hmem", "baseline_wide", "hmem_open"]


def test_decide_pivot_keeps_exploratory_reruns_separate(tmp_path):
    cfg = tmp_path / "paths.yaml"
    cfg.write_text(f"data_dir: {tmp_path}/data\nresults_dir: {tmp_path}/results\n"
                   f"final_results_dir: {tmp_path}/final\nlogs_dir: {tmp_path}/logs\n"
                   f"hf_cache: {tmp_path}/hf\n")
    r = subprocess.run([sys.executable, "src/decide_pivot.py", "--exploratory", "--paths", str(cfg)],
                       cwd=ROOT, env=ENV, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    assert (tmp_path / "results" / "exploratory" / "pivots.json").exists()
    assert (tmp_path / "results" / "exploratory" / "PIVOT_DECISIONS.md").exists()
    assert not (tmp_path / "results" / "pivots.json").exists()     # Phase 2 log untouched


def test_choice_tie_boundary_is_float_safe(tmp_path):
    import kwta_analysis as KA
    _fake_runs(tmp_path, {"kwta50": {27: .703}, "kwta25": {27: .698}})   # exactly 0.5 apart
    out = KA.choose(str(tmp_path), ["kwta50", "kwta25"], 10, [27], 0.5, "p2")
    assert out["chosen"] == "kwta25"
