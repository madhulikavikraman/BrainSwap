"""Stage 8: sparse feed-forward layers (k-winners-take-all) and the sparse encoder + memory test."""
import json
import os

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import choose_sparsity
import collect
import decide_pivot
import energy
import lowdata_test
import memory_diagnostics
import registry as R
import results_analysis as RA
import stage_jobs
from model import PreNormTransformerBlock, TopKGELU, kwta_k
from paths import Paths

TINY = dict(embed_dim=32, num_heads=4, num_layers=2, ffn_dim=64, max_len=16, dropout=0.1)
VOCAB, CLASSES = 60, 5
SHARES = {"kwta50": 512, "kwta25": 256, "kwta10": 103, "kwta05": 52}


@pytest.fixture
def P(tmp_path):
    folders = {k: str(tmp_path / k) for k in
               ("data_dir", "results_dir", "final_results_dir", "logs_dir", "hf_cache")}
    return Paths(_profile="test", _config_file="paths.yaml", **folders)


def build(name, **changes):
    torch.manual_seed(0)
    return R.build(name, vocab_size=VOCAB, num_classes=CLASSES, **{**TINY, **changes})


def padded_batch():
    tokens = torch.randint(2, VOCAB, (3, 10), generator=torch.Generator().manual_seed(0))
    padding = torch.zeros(3, 10, dtype=torch.bool)
    padding[0, 7:] = True
    tokens[padding] = 0
    return tokens, padding


def save_choice(P, chosen):
    path = stage_jobs.kwta_choice_path(P)
    os.makedirs(os.path.dirname(path))
    with open(path, "w") as f:
        json.dump({"chosen": chosen, "mean_val_acc": {v: 70.0 for v in R.KWTA_VARIANTS}}, f)


# ── model ────────────────────────────────────────────────────────────────────

class OriginalFeedForwardBlock(PreNormTransformerBlock):
    """The feed-forward layers exactly as they were before the sparse option."""

    def __init__(self, embed_dim, num_heads, ffn_dim, dropout, attn_cls, attn_kwargs):
        nn.Module.__init__(self)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = attn_cls(embed_dim, num_heads, dropout=dropout, **attn_kwargs)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ff = nn.Sequential(nn.Linear(embed_dim, ffn_dim), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(ffn_dim, embed_dim), nn.Dropout(dropout))


def test_without_kwta_outputs_and_gradients_are_bit_identical():
    args = (32, 4, 64, 0.1, nn.MultiheadAttention, {"batch_first": True})
    inputs, results = torch.randn(3, 10, 32), []
    for block_class in (OriginalFeedForwardBlock, PreNormTransformerBlock):
        torch.manual_seed(0)
        block = block_class(*args).train()
        x = inputs.clone().requires_grad_(True)
        output = block(x, key_padding_mask=padded_batch()[1])
        output.pow(2).sum().backward()
        results.append([output.detach(), x.grad, *(p.grad for p in block.parameters())])
        results[-1] += block.state_dict().values()
    assert len(results[0]) == len(results[1])
    assert all(torch.equal(a, b) for a, b in zip(*results))


@pytest.mark.parametrize("name", R.KWTA_VARIANTS)
def test_sparse_models_load_dense_weights(name):
    for sparse, dense in ((name, "baseline"), (f"{name}+hmem", "hmem")):
        build(sparse).load_state_dict(build(dense).state_dict())


def test_kept_share_is_rounded_up_and_checked():
    assert {v: kwta_k(1024, R.get(v).flags["kwta_frac"]) for v in R.KWTA_VARIANTS} == SHARES
    assert kwta_k(64, 1.0) == 64
    for bad in (0, -0.1, 1.1):
        with pytest.raises(ValueError):
            kwta_k(64, bad)


def test_only_the_largest_units_are_kept_and_get_gradients():
    x = torch.randn(4, 7, 50, requires_grad=True)
    weights = torch.randn(4, 7, 50)
    output = TopKGELU(6)(x)
    (output * weights).sum().backward()
    dense_input = x.detach().clone().requires_grad_(True)
    dense = F.gelu(dense_input)
    (dense * weights).sum().backward()
    kept = output != 0
    assert (kept.sum(-1) == 6).all() and torch.equal(output[kept], dense[kept])
    assert (dense.masked_fill(~kept, torch.inf).amin(-1) > dense.masked_fill(kept, -torch.inf).amax(-1)).all()
    assert torch.equal(x.grad[kept], dense_input.grad[kept]) and (x.grad[~kept] == 0).all()


@pytest.mark.parametrize("name", [n for n in R.names("cls", exploratory=True) if R.get(n).exploratory])
def test_exactly_k_units_are_active_on_each_real_word(name):
    model, meter = build(name).eval(), energy.FiringRateMeter()
    R.fill_random_memory(model, name, memory_size=10, num_classes=CLASSES, embed_dim=32)
    tokens, padding = padded_batch()
    active = []
    for block in model.encoder.layers:
        block.ff[1].register_forward_hook(lambda _, inputs, output: active.append((output != 0).sum(-1)))
    energy.record_active_units(model.encoder, meter)
    with torch.no_grad():
        model(tokens, padding)
    k = kwta_k(TINY["ffn_dim"], R.get(name).flags["kwta_frac"])
    assert len(active) == 2 and all((counts[~padding] == k).all() for counts in active)
    assert meter.rates() == {layer: pytest.approx(k / TINY["ffn_dim"]) for layer in ("layer1", "layer2")}
    assert meter.slots["layer1"] == (~padding).sum().item() * TINY["ffn_dim"]


def test_memory_diagnostics_work_on_the_sparse_memory_model():
    model = build("kwta10+hmem").eval()
    R.fill_random_memory(model, "kwta10+hmem", memory_size=10, num_classes=CLASSES, embed_dim=32)
    changes = memory_diagnostics.memory_changes(model, torch.randn(8, 32), torch.arange(8) % CLASSES, "cpu")
    assert set(changes) == {"unchanged", "zeroed", "shuffled", "swapped"}


def test_scoring_saves_the_active_share(tmp_path, monkeypatch):
    config = {"variant": "kwta25", "arch": TINY, "device_name": "cpu"}
    monkeypatch.setattr(lowdata_test, "load_run", lambda *a: (build("kwta25").eval(), config, "hash"))
    monkeypatch.setattr(lowdata_test, "load_config", lambda path: {"num_classes": CLASSES})
    tokens = torch.randint(2, VOCAB, (6, TINY["max_len"]))
    data = torch.utils.data.TensorDataset(tokens, tokens == 0, torch.arange(6) % CLASSES)
    monkeypatch.setattr(lowdata_test, "load_dataset", lambda *a: data)
    result = lowdata_test.evaluate_run(str(tmp_path), "data", "cpu")
    assert result["activity_rates"] == {"layer1": 0.25, "layer2": 0.25}


# ── estimated computation ────────────────────────────────────────────────────

def test_keeping_every_unit_costs_the_same_as_the_transformer():
    assert energy.transformer_encoder_ops(128, kept_units=kwta_k(1024, 1.0)) == energy.transformer_encoder_ops(128)


def test_registered_energy_ratios():
    expected = {"kwta50": 0.8462, "kwta25": 0.7692, "kwta10": 0.7233, "kwta05": 0.7079}
    assert {v: round(RA.estimated_compute_ratio(v), 4) for v in R.KWTA_VARIANTS} == expected
    nothing_kept = energy.transformer_encoder_ops(128, kept_units=0) / energy.transformer_encoder_ops(128)
    assert 1 - nothing_kept == pytest.approx(0.3077, abs=1e-4)


# ── choosing the share, jobs and reruns ──────────────────────────────────────

def test_choice_prefers_fewer_units_within_half_a_point():
    accuracy = {"kwta50": 70.0, "kwta25": 70.3, "kwta10": 69.8, "kwta05": 69.79}
    assert choose_sparsity.choose(accuracy) == ("kwta10", ["kwta50", "kwta25", "kwta10"])


def test_choice_needs_every_run(P):
    with pytest.raises(FileNotFoundError):
        choose_sparsity.validation_accuracy(P, "kwta50", 27)


def test_later_jobs_wait_for_the_choice(P):
    first = stage_jobs.jobs_for(8, P)
    assert [j.part for j in first].count("cls") == 15 and first[-1].name == "report/kwta-choice"
    assert len(first[-1].needs) == 12 and not any("baseline" in run for run in first[-1].needs)
    save_choice(P, "kwta25")
    jobs = stage_jobs.jobs_for(8, P)
    assert len({j.run_dir for j in jobs if j.part == "cls"}) == 36
    groups = {}
    for job in jobs:
        groups.setdefault(job.comparison, set()).add(job.variant)
    assert groups["hybrid-banking77/n10"] == {"baseline", "hmem", "kwta25", "kwta25+hmem"}
    assert groups["kwta-banking77/n10"] == groups["kwta-banking77/n25"] == {"baseline", *R.KWTA_VARIANTS}
    order = [j.name for j in jobs]
    assert order.index("banking77/lowdata-kwta25+hmem-n10-seed29-p2") < order.index(
        "banking77/lowdata-kwta50-n25-seed27-p2")
    entry = {"comparison": "hybrid-banking77/n10", "tag": "p2long", "flags": ["--max_steps", "3000"],
             "seeds": None, "variants": None, "score": True}
    reruns = stage_jobs.pivot_jobs(jobs, [entry])
    assert [j.part for j in reruns].count("cls") == 12
    assert reruns[-1].run_dir == P.results("stage8", "lowdata-test-banking77-p2long.json")


def test_reused_runs_keep_their_phase2_commands(P):
    save_choice(P, "kwta25")
    original = {j.run_dir: j.cmd for j in stage_jobs.jobs_for(1, P) if j.part == "cls"}
    reused = [j for j in stage_jobs.jobs_for(8, P) if j.variant in ("baseline", "hmem")]
    assert reused and all(j.cmd == original[j.run_dir] for j in reused)


def test_exploratory_models_stay_out_of_phase2():
    assert R.names("cls") == ["baseline", "hpool", "hmem", "hpool+hmem", "baseline_wide", "hmem_open"]


def test_exploratory_reruns_do_not_touch_phase2(P, monkeypatch, tmp_path):
    monkeypatch.setattr(decide_pivot, "load_paths", lambda *a, **k: P)
    monkeypatch.setattr("sys.argv", ["decide_pivot.py", "--exploratory"])
    decide_pivot.main()
    assert sorted(x.name for x in (tmp_path / "results_dir" / "stage8").iterdir()) == [
        "PIVOT_DECISIONS.md", "pivots.json"]
    assert not (tmp_path / "results_dir" / "pivots.json").exists()


def test_instability_rule_covers_sparse_models(P, monkeypatch):
    run = {"config": {"max_steps": 1500, "eval_every": 50}, "rows": [],
           "summary": {"best_val_acc": 0.7, "final_val_acc": 0.6, "best_step": 100}}
    monkeypatch.setattr(decide_pivot, "load_run", lambda path: run)
    notes, reruns, _ = decide_pivot.decide(stage_jobs.jobs_for(8, P), P["results_dir"])
    assert [n["rule"] for n in notes] == ["P1"] * 12 and not reruns
    assert not any("baseline" in n["run"] for n in notes)


# ── results ──────────────────────────────────────────────────────────────────

def save_scores(P, stage, accuracy_by_size, tag=""):
    blocks = {}
    for n, accuracy in accuracy_by_size.items():
        blocks[str(n)] = {"variants": {v: {"runs": {str(s): {
            "acc": acc + s / 1e4, "macro_f1": acc, "device_name": "gpu", "run_dir": f"{v}-{s}",
            "activity_rates": {"layer1": 0.25}} for s in (27, 28, 29)}} for v, acc in accuracy.items()}}
    folder = P.results(stage)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, f"lowdata-test-banking77{tag}.json"), "w") as f:
        json.dump({"split": "test", "by_per_class": blocks}, f)


def test_interaction_verdicts_and_separate_scores(P):
    sweep = {"baseline": 0.70, **{v: 0.71 for v in R.KWTA_VARIANTS}}
    save_choice(P, "kwta25")
    save_scores(P, "stage8", {10: {**sweep, "hmem": 0.69, "kwta25+hmem": 0.75}, 25: sweep})
    reports = RA.analyse_exploratory(P)
    assert reports["KWTA"]["verdict"] == "supported"
    kinds = [c["kind"] for c in reports["KWTA"]["cells"]]
    assert kinds.count("primary") == kinds.count("exploratory") == 4
    interaction, gain = reports["HYBRID"]["cells"]
    assert interaction["kind"] == "primary" and gain["kind"] == "secondary"
    assert np.allclose([interaction["diff"], gain["diff"]], [5.0, 4.0])
    assert not RA.Results(P).classifier("banking77", "baseline", 10).values
    save_scores(P, "stage1", {10: {"baseline": 0.5}})
    assert RA.analyse_exploratory(P)["HYBRID"]["cells"][0]["mean_b"] == pytest.approx(-1.0)


def test_verdict_waits_for_both_sizes(P):
    save_scores(P, "stage8", {10: {"baseline": 0.70, **{v: 0.71 for v in R.KWTA_VARIANTS}}})
    reports = RA.analyse_exploratory(P)
    assert reports["KWTA"]["verdict"] == reports["HYBRID"]["verdict"] == RA.PENDING


@pytest.mark.parametrize("hit,wiped,answers", [(0.05, 0.68, ("yes", "yes")), (0.01, 0.695, ("no", "no"))])
def test_memory_use_check(P, hit, wiped, answers):
    os.makedirs(P.results("stage8"))
    run = {"variant": "hmem", "per_class": 10,
           "retrieval": {"memory_size": 770, "top_label_is_true": hit},
           "changes": {"unchanged": 0.70, "zeroed": wiped, "shuffled": 0.70}}
    with open(P.results("stage8", "memory-banking77.json"), "w") as f:
        json.dump({"split": "test", "runs": [run]}, f)
    fact = RA._memory_use_fact(RA.Results(P), "hmem")[0]
    assert f"Above chance: {answers[0]}" in fact and f"At least 1 point: {answers[1]}" in fact


def test_exploratory_report_only_writes_its_own_folder(P, monkeypatch, tmp_path):
    monkeypatch.setattr(collect, "load_paths", lambda *a, **k: P)
    monkeypatch.setattr("sys.argv", ["collect.py", "--exploratory"])
    sweep = {"baseline": 0.70, **{v: 0.71 for v in R.KWTA_VARIANTS}}
    save_choice(P, "kwta25")
    save_scores(P, "stage8", {10: {**sweep, "hmem": 0.69, "kwta25+hmem": 0.75}, 25: sweep})
    collect.main()
    out = tmp_path / "final_results_dir"
    assert [x.name for x in out.iterdir()] == ["exploratory"]
    files = {x.name for x in (out / "exploratory").iterdir()}
    assert {"KWTA.md", "KWTA-scores.csv", "KWTA.png", "HYBRID.md", "HYBRID-scores.csv",
            "HYBRID.png", "EXPLORATORY_SUMMARY.md"} <= files
    assert collect.EXPLORATORY_NOTE in (out / "exploratory" / "KWTA.md").read_text()
