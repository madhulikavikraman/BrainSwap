"""Pivot rules, reruns, the comparison rule and final outputs, on small made-up results."""
import json
import math
import os

import numpy as np
import pytest

import collect
import decide_pivot
import metrics
import results_analysis as RA
import stage_jobs
from paths import Paths


@pytest.fixture
def P(tmp_path):
    folders = {k: str(tmp_path / k) for k in
               ("data_dir", "results_dir", "final_results_dir", "logs_dir", "hf_cache")}
    return Paths(_profile="test", _config_file="paths.yaml", **folders)


def measure(values, device="gpu", **kwargs):
    return RA.Measure(dict(zip((27, 28, 29), values)), {device}, {"source.json"}, **kwargs)


# ── jobs ─────────────────────────────────────────────────────────────────────

def test_job_counts_and_unique_outputs(P):
    jobs = {n: stage_jobs.jobs_for(n, P) for n in stage_jobs.STAGES}
    # 8: exploratory sweep at 10 per class + choice; 9: one check job until stage 8's choice exists
    assert {n: len(j) for n, j in jobs.items()} == {1: 77, 2: 45, 3: 3, 4: 37, 5: 93, 6: 6, 7: 2,
                                                     8: 16, 9: 1}
    main = [j.run_dir for n, stage in jobs.items() if n <= 7 for j in stage if j.run_dir]
    assert len(main) == len(set(main))
    # exploratory stages reuse the H1 transformer / memory runs by folder name (never retrain a
    # finished one); every other exploratory output is new and unique
    explo = [j.run_dir for n, stage in jobs.items() if n > 7 for j in stage if j.run_dir]
    new = [d for d in explo if d not in set(main)]
    assert len(new) == len(set(new))
    for n in (8, 9):                         # no job listed twice inside one stage
        outs = [j.run_dir for j in jobs[n] if j.run_dir]
        assert len(outs) == len(set(outs))
    reused = {d for d in explo if d in set(main)}
    assert reused and all(os.path.basename(d).startswith(("lowdata-baseline-", "lowdata-hmem-"))
                          for d in reused)


def test_every_input_is_made_by_the_same_or_an_earlier_stage(P):
    made = set()
    for stage in stage_jobs.STAGES:
        jobs = stage_jobs.jobs_for(stage, P)
        made |= {j.run_dir for j in jobs}
        for job in jobs:
            assert set(job.needs) <= made, f"stage {stage}: {job.name}"


def test_each_comparison_has_one_training_limit(P):
    limits = {}
    for stage in stage_jobs.STAGES:
        for job in stage_jobs.jobs_for(stage, P):
            if job.comparison:
                limits.setdefault(job.comparison, set()).add((job.budget, job.cap))
    assert all(len(x) == 1 for x in limits.values())


def test_controls_go_stale_when_their_transformer_is_redone(tmp_path):
    import os
    source, controls = tmp_path / "run", tmp_path / "controls"
    for folder, when in ((source, 100), (controls, 200)):
        folder.mkdir()
        (folder / "summary.json").write_text("{}")
        os.utime(folder / "summary.json", (when, when))
    job = stage_jobs.Job("control", "x", [], str(controls), needs=[str(source)])
    train = stage_jobs.Job("cls", "x", [], str(controls), needs=[str(source)])
    tuned = stage_jobs.Job("bench", "x", [], str(controls), optional=[str(source)])
    assert job.status() == train.status() == tuned.status() == "done"
    os.utime(source / "summary.json", (300, 300))
    assert (job.status(), train.status(), tuned.status()) == ("stale", "done", "stale")


def test_result_files_only_appear_when_complete(tmp_path):
    import ckpt
    path = tmp_path / "summary.json"
    with pytest.raises(RuntimeError):
        with ckpt.atomic_open(str(path)) as f:
            f.write("{")
            raise RuntimeError
    assert not path.exists()


def test_streaming_uses_tuned_runs_only_when_complete(tmp_path):
    from types import SimpleNamespace

    import cost_tests
    a = SimpleNamespace(results_base=str(tmp_path), per_class=0, seeds=[27], run_tag="p2",
                        tuned_tag="p2tuned")
    for variant, expected in (("spiking", "p2"), ("analog", "p2tuned")):
        folder = tmp_path / f"lowdata-{variant}-n0-seed27-p2tuned"
        folder.mkdir()
        (folder / "summary.json").write_text("{}")
        assert cost_tests._recurrent_tag(a) == expected


def test_wilcoxon_tests_the_target():
    row = RA.cell("x", measure([0.45, 0.49, 0.52]), direction="<", unit=RA.RATIO, target=0.5)
    assert row["wilcoxon_p"] == pytest.approx(0.75)


def test_out_of_memory_counts_as_finished(tmp_path):
    assert not stage_jobs.is_finished(str(tmp_path))
    (tmp_path / "oom.json").write_text("{}")
    assert stage_jobs.is_finished(str(tmp_path))


# ── pivot rules ──────────────────────────────────────────────────────────────

def test_pivots_md_matches_the_coded_rules():
    decide_pivot._check_rules()


def spiking_run(**changes):
    row = {"nonfinite_losses": 0, "huge_grad_steps": 0, "window_steps": 50, "train_loss": 0.5,
           "initial_loss": 1.0, **changes}
    return {"rows": [row], "summary": {"best_val_acc": 0.8}}


def test_spiking_failure_reasons():
    assert decide_pivot.spiking_failure(spiking_run(), 0.5) is None
    assert "chance" in decide_pivot.spiking_failure(spiking_run(), 0.79)
    assert "non-finite" in decide_pivot.spiking_failure(spiking_run(nonfinite_losses=1))
    assert decide_pivot.spiking_failure(spiking_run(huge_grad_steps=5)) is None
    assert "huge" in decide_pivot.spiking_failure(spiking_run(huge_grad_steps=6))
    assert "did not fall" in decide_pivot.spiking_failure(spiking_run(train_loss=1.0))


@pytest.mark.parametrize("budget,best,expected", [
    ("classification", 1400, False), ("classification", 1450, True), ("classification", 1500, True),
    ("other", 1450, False), ("other", 1500, True)])
def test_step_limits(budget, best, expected):
    run = {"config": {"max_steps": 1500, "eval_every": 50}, "summary": {"best_step": best}}
    assert decide_pivot.hit_budget(run, budget) is expected


def test_epoch_limit():
    for best, expected in ((18, False), (19, True), (20, True)):
        run = {"config": {"max_epochs": 20}, "summary": {"best_epoch": best}}
        assert decide_pivot.hit_budget(run, "generation") is expected


def test_reruns_get_their_own_folders_and_scoring(P):
    jobs = stage_jobs.jobs_for(1, P)
    entry = {"comparison": "lowdata-banking77/n10", "tag": "p2long", "flags": ["--max_steps", "3000"],
             "seeds": None, "variants": None, "score": True}
    reruns = stage_jobs.pivot_jobs(jobs, [entry])
    train, score = [j for j in reruns if j.part == "cls"], [j for j in reruns if j.part == "score"]
    assert len(train) == 16 and len(score) == 1
    assert all(j.run_dir.endswith("-p2long") and "-n10-" in j.run_dir for j in train)
    assert all(j.cmd[-4:] == ["--max_steps", "3000", "--run_tag", "p2long"] for j in train)
    assert set(score[0].needs) == {j.run_dir for j in train}
    assert score[0].run_dir.endswith("lowdata-test-banking77-p2long.json")
    only = stage_jobs.pivot_jobs(jobs, [{**entry, "seeds": [27], "variants": ["hmem"], "score": False}])
    assert len(only) == 1 and "hmem-n10-seed27" in only[0].run_dir


def test_failed_spiking_run_asks_for_the_grid_then_the_choice(P, monkeypatch):
    job = next(j for j in stage_jobs.jobs_for(4, P) if j.comparison == "lowdata-20ng/n25/recurrent")
    monkeypatch.setattr(decide_pivot, "load_run", lambda path: None)
    entries, grid = decide_pivot.spiking_grid(job.comparison, {"spiking": job}, job)
    assert len(entries) == 27 and grid["choice"] is None
    assert entries[0]["flags"][-2:] == ["--max_steps", "375"]
    jobs = stage_jobs.jobs_for(4, P)
    assert all(len(stage_jobs.pivot_jobs(jobs, [e])) == 1 for e in entries)

    def fake(path):
        return {"summary": {"best_val_acc": 0.9 if "slope5-theta0.5-truncation16" in path else 0.4}}
    monkeypatch.setattr(decide_pivot, "load_run", fake)
    entries, grid = decide_pivot.spiking_grid(job.comparison, {"spiking": job}, job)
    assert grid["choice"] == {"slope": 5, "theta": 0.5, "truncation": 16}
    assert entries[-1]["tag"] == decide_pivot.TUNED_TAG and entries[-1]["seeds"] is None


def capped_run(best_step):
    return {"config": {"max_steps": 1500, "eval_every": 50, "data_dir": "d"},
            "rows": spiking_run()["rows"], "summary": {"best_val_acc": 0.1, "best_step": best_step}}


def test_training_limit_rule_still_applies_after_the_spiking_grid(P, monkeypatch):
    jobs = [j for j in stage_jobs.jobs_for(4, P) if j.comparison == "lowdata-20ng/n25/recurrent"]
    monkeypatch.setattr(decide_pivot, "majority_rate", lambda data_dir: 0.5)
    runs = {"-p2": capped_run(1500), "p2grid": capped_run(100), "p2tuned": None}
    monkeypatch.setattr(decide_pivot, "load_run", lambda path: next(
        run for key, run in runs.items() if (path.endswith(key) if key != "p2grid" else key in path)))
    notes, reruns, _ = decide_pivot.decide(jobs, P["results_dir"])
    assert {n["action"] for n in notes if n["rule"] == "P3"} == {
        "P2 comes first; P3 then checks the runs that use its chosen setting"}
    assert [e["tag"] for e in reruns].count(decide_pivot.TUNED_TAG) == 1
    assert not any(e["rule"] == "P3" for e in reruns)
    runs["p2tuned"] = capped_run(1500)
    _, reruns, _ = decide_pivot.decide(jobs, P["results_dir"])
    assert reruns[-1]["tag"] == decide_pivot.TUNED_LONG_TAG
    assert reruns[-1]["flags"][-2:] == ["--max_steps", "3000"] and "--theta" in reruns[-1]["flags"]


def test_analysis_and_pivots_use_the_same_tags():
    assert RA.TUNED_TAG == decide_pivot.TUNED_TAG
    assert RA.LONG_TAGS == {RA.TAG: decide_pivot.LONG_TAG, RA.TUNED_TAG: decide_pivot.TUNED_LONG_TAG}


def test_spiking_training_waits_for_both_checks(P):
    jobs = stage_jobs.jobs_for(4, P)
    check, score = (next(j.run_dir for j in jobs if j.run_dir.endswith(name))
                    for name in ("recurrent-check.json", "lowdata-test-agnews.json"))
    for job in jobs:
        if job.part in stage_jobs.TRAIN_PARTS:
            expected = [check] if "agnews" in job.datasets else [check, score]
            assert job.needs == expected


# ── comparisons ──────────────────────────────────────────────────────────────

def test_cell_is_pending_until_every_seed_is_there():
    a, b = measure([80, 81]), measure([70, 70, 70])
    row = RA.cell("x", a, b)
    assert row["verdict"] == RA.PENDING and "diff" not in row


def test_cell_refuses_mixed_hardware():
    assert RA.cell("x", measure([1, 2, 3]), measure([1, 2, 3], device="cpu"))["verdict"] == RA.MIXED


def test_cell_verdicts_targets_and_negligible_size():
    a, b = measure([80.5, 80.6, 80.7]), measure([80, 80, 80])
    row = RA.cell("x", a, b)
    assert row["verdict"] == "supported" and row["negligible"]
    assert row["diff"] == pytest.approx(0.6)
    assert RA.cell("x", a, b, "≈", 2.0)["verdict"] == "supported"
    ratio = measure([0.88, 0.89, 0.90])
    assert RA.cell("x", ratio, direction="<", unit=RA.RATIO, target=0.5)["verdict"] == "opposite"


def test_gain_differences_are_bootstrapped_only_on_shared_test_sets():
    hits = {s: np.array([100.0, 0.0, 100.0, 100.0]) for s in (27, 28, 29)}
    same = measure([75] * 3, examples=hits)
    other = measure([75] * 3, examples={s: np.array([100.0, 0.0]) for s in hits})
    assert len(same.minus(same).examples) == 3 and not same.minus(other).examples
    assert RA.cell("x", same.minus(other))["boot_lo"] is None


def test_perplexity_bootstrap_matches_the_exact_difference():
    rng = np.random.default_rng(0)
    n = rng.integers(5, 20, 40)
    a, b = (rng.uniform(1, 2, (3, 40)) * n for _ in range(2))
    out = metrics.perplexity_bootstrap_ci(a, b, n, n_boot=500)
    exact = np.mean(np.exp(a.sum(1) / n.sum()) - np.exp(b.sum(1) / n.sum()))
    assert out["mean"] == pytest.approx(exact) and out["lo"] < exact < out["hi"]


def test_tuned_runs_replace_the_originals_only_when_complete():
    done, partial = measure([1, 2, 3]), measure([1, 2])
    assert RA.recurrent_tag(lambda v, tag: done) == RA.TUNED_TAG
    assert RA.recurrent_tag(lambda v, tag: partial if v == "analog" else done) == RA.TAG
    values = {RA.TUNED_TAG: done, RA.TAG: measure([4, 5, 6]), "p2tunedlong": measure([7, 8, 9])}
    load = lambda v, tag: values.get(tag, RA.Measure())
    labels = [c["label"] for c in RA._spiking_cells("x", load, RA.TUNED_TAG, ">")]
    assert len(labels) == 3 and "rule P2" in labels[0] and "original" in labels[1] and "P3" in labels[2]
    rows = RA._recurrent_scores("x", load, RA.TUNED_TAG, "accuracy (%)")
    assert [r["mean"] for r in rows] == [2, 2, 5, 5]


def test_unstable_pooling_note_reaches_the_report(P, tmp_path):
    (tmp_path / "results_dir").mkdir()
    (tmp_path / "results_dir" / "pivots.json").write_text(json.dumps({"notes": [
        {"rule": "P1", "comparison": "lowdata-20ng/n10", "run": "hpool-run", "what": "best 0.6"}]}))
    assert any("hpool-run" in fact for fact in RA.h1(RA.Results(P))["facts"])


def test_validation_results_are_rejected(P, tmp_path):
    folder = tmp_path / "results_dir" / "stage5"
    folder.mkdir(parents=True)
    (folder / "open-intents.json").write_text(json.dumps({"split": "val", "per_seed": {}}))
    with pytest.raises(ValueError, match="not a test-set result"):
        RA.h2(RA.Results(P))


def test_out_of_memory_supports_the_transformer_scaling_prediction(P, tmp_path):
    folder = tmp_path / "results_dir" / "stage5"
    folder.mkdir(parents=True)
    rows = []
    for variant in ("baseline", "spiking", "analog"):
        for n in (512, 1024, 2048, 4096):
            oom = variant == "baseline" and n == 4096
            rows.append({"variant": variant, "length": n, "batch_size": 4, "oom": oom} | (
                {} if oom else {"seconds_per_example": [n / 1e3, n / 1e3, n / 1e3], "peak_mem_mib": n}))
    (folder / "scaling.json").write_text(json.dumps({"rows": rows, "device_name": "gpu"}))
    report = RA.s3(RA.Results(P))
    assert report["verdict"] == "supported" and any("ran out" in x for x in report["facts"])


def test_collect_marks_missing_results_pending(P, monkeypatch, tmp_path):
    (tmp_path / "final_results_dir").mkdir()
    (tmp_path / "results_dir").mkdir()
    monkeypatch.setattr(collect, "load_paths", lambda *a, **k: P)
    monkeypatch.setattr("sys.argv", ["collect.py"])
    collect.main()
    out = tmp_path / "final_results_dir"
    for name in ("MAIN_TABLE", "RESULTS_SUMMARY", "PLANNED_VS_COMPLETED", "EFFICIENCY", "ENERGY", "H1"):
        assert "pending" in (out / f"{name}.md").read_text()
    assert not list(out.glob("*.png"))


def test_required_tasks_cannot_be_dropped(tmp_path):
    path = tmp_path / "notes.yaml"
    path.write_text("explanations: {}\ndropped: {H1: {date: x, reason: y}}\n")
    with pytest.raises(SystemExit, match="required"):
        collect.load_notes(path)


def test_all_negative_overview_follows_rule_p6():
    reports = {t: {"verdict": "not supported"} for t in ("H1", "S1")}
    notes = {"dropped": {}, "explanations": {}}
    assert "P6" in collect._overview(reports, notes)
    reports["S1"] = {"verdict": "supported"}
    assert "P6" not in collect._overview(reports, notes)


def test_estimated_energy_saving_stays_within_the_registered_limit():
    run = {"arch": {"embed_dim": 256, "num_layers": 4}, "mean_tokens": 50,
           "activity_rates": {f"layer{i}": 0.0 for i in range(1, 5)}}
    ratio = RA.estimated_energy(run, "spiking") / RA.estimated_energy(run, "analog")
    assert math.isclose(1 - ratio, 0.1458, abs_tol=1e-4)
