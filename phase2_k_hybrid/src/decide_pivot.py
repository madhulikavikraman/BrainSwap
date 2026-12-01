"""
Apply the rules in docs/PIVOTS.md to the finished runs.

    python src/decide_pivot.py

Writes results/pivots.json, with notes plus the reruns that `run_all.py --pivots` launches, and
results/PIVOT_DECISIONS.md, with rows to copy into the PIVOTS.md log. Only validation numbers
and training logs trigger reruns. P4 reads test numbers because it only changes what we report.

Stops if a rule in PIVOTS.md no longer matches the version coded here. P5 (not enough compute)
is decided by hand. collect.py applies P6 (every result negative).
"""
import argparse
import itertools
import json
import os
import re
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

import ckpt  # noqa: E402
import data_pipeline  # noqa: E402
import stage_jobs  # noqa: E402
from paths import add_paths_arg, load_paths  # noqa: E402

PIVOTS_MD = os.path.join(ROOT, "docs", "PIVOTS.md")
POOLING_DROP = 0.05
CHANCE_MARGIN = 0.02
HUGE_GRAD_FRACTION = 0.10
GRID = {"slope": (2, 5, 10), "theta": (0.5, 1.0, 1.5), "truncation": (4, 8, 16)}
GRID_SEED = 27
GRID_BUDGET = 0.25
TUNED_TAG = stage_jobs.TUNED_TAG
LONG_TAG, TUNED_LONG_TAG = "p2long", "p2tunedlong"
LONG_CLS_STEPS, LONG_GEN_EPOCHS, LONG_OTHER = 3000, 30, 1.5

# the trigger text these functions implement; _check_rules() compares it with PIVOTS.md
IMPLEMENTED = {
    "P1_unstable_pooling": "final_val_acc < best_val_acc - 0.05",
    "P2_spiking_fails": ["best_val_acc <= majority_class_rate + 0.02", "any non-finite loss",
                         "pre-clip grad norm > 1e6 on more than 10% of steps",
                         "final train loss >= initial train loss"],
    "P3_budget_cap": {
        "classification": "best checkpoint is at one of the last 2 evaluations before max_steps (1,500)",
        "generation": "best epoch >= 19 of 20",
        "other_tasks": "best evaluation is the last one before the cap"},
    "P4_open_memory_not_better_than_lookup":
        "mean unseen-intent test accuracy of hmem_open <= that of knn, at a given k",
    "P7_mixed_hardware":
        "two runs in one paired comparison have different device or GPU names in run_config.json",
}


def _check_rules():
    import yaml
    with open(PIVOTS_MD) as f:
        rules = yaml.safe_load(re.search(r"```yaml\n(.*?)```", f.read(), re.S).group(1))["pivots"]
    for name, expected in IMPLEMENTED.items():
        rule = rules[name]
        if name == "P3_budget_cap":
            found = {kind: rule[kind]["trigger"] for kind in expected}
        else:
            found = rule.get("trigger") or rule.get("trigger_any")
        if found != expected:
            sys.exit(f"{name} in PIVOTS.md no longer matches decide_pivot.py:\n{found}\n{expected}")


def _read_json(path):
    with open(path) as f:
        return json.load(f)


def load_run(run_dir):
    """Config, summary and evaluation rows of a finished run, or None."""
    files = [os.path.join(run_dir, n) for n in ("run_config.json", "summary.json", "metrics.jsonl")]
    if not all(map(os.path.exists, files)):
        return None
    with open(files[2]) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {"config": _read_json(files[0]), "summary": _read_json(files[1]), "rows": rows}


def majority_rate(data_dir):
    _, labels, _ = data_pipeline.load_split(data_dir, "val")
    return max(Counter(labels).values()) / len(labels)


# ── triggers ─────────────────────────────────────────────────────────────────

def pooling_unstable(run):
    s = run["summary"]
    return s["final_val_acc"] < s["best_val_acc"] - POOLING_DROP


def spiking_failure(run, majority=None):
    """Reason the spiking network or its twin failed to train, or None."""
    rows, summary = run["rows"], run["summary"]
    if majority is not None and summary["best_val_acc"] <= majority + CHANCE_MARGIN:
        return "validation accuracy at chance"
    if any(r["nonfinite_losses"] for r in rows):
        return "non-finite loss"
    if sum(r["huge_grad_steps"] for r in rows) > HUGE_GRAD_FRACTION * sum(r["window_steps"] for r in rows):
        return "huge gradients on more than 10% of steps"
    if rows[-1]["train_loss"] >= rows[0]["initial_loss"]:
        return "training loss did not fall"
    return None


def hit_budget(run, budget):
    config, summary = run["config"], run["summary"]
    if budget == "generation":
        return summary["best_epoch"] >= config["max_epochs"] - 1
    if budget == "classification":
        return summary["best_step"] >= config["max_steps"] - config["eval_every"]
    return summary["best_step"] >= config["max_steps"]


def _longer_flags(budget, cap):
    if budget == "generation":
        return ["--max_epochs", str(LONG_GEN_EPOCHS)]
    steps = LONG_CLS_STEPS if budget == "classification" else int(cap * LONG_OTHER)
    return ["--max_steps", str(steps)]


def _entry(rule, comparison, tag, flags, seeds=None, variants=None, score=True):
    return {"rule": rule, "comparison": comparison, "tag": tag, "flags": flags,
            "seeds": seeds, "variants": variants, "score": score}


# ── P2: grid search, then the chosen setting ─────────────────────────────────

def _grid_tag(setting):
    return "p2grid-" + "-".join(f"{k}{v}" for k, v in setting.items())


def _setting_flags(setting):
    return [x for k, v in setting.items() for x in (f"--{k}", str(v))]


def _best_score(run):
    """Higher is better for both accuracy and (negated) perplexity."""
    s = run["summary"]
    return s["best_val_acc"] if "best_val_acc" in s else -s["best_val_ppl"]


def tuned_longer(comparison, choice, members):
    """Rule P3 for the runs that use P2's chosen setting: (notes, reruns)."""
    notes = []
    for job in members:
        run_dir = job.run_dir[:-len(stage_jobs.RUN_TAG)] + TUNED_TAG
        run = load_run(run_dir)
        if run and hit_budget(run, job.budget):
            notes.append(_capped_note(comparison, run_dir))
    if not notes:
        return [], []
    flags = _setting_flags(choice) + _longer_flags(members[0].budget, members[0].cap)
    return notes, [_entry("P3", comparison, TUNED_LONG_TAG, flags)]


def _capped_note(comparison, run_dir, action="rerun the whole comparison with a higher limit"):
    return {"rule": "P3", "comparison": comparison, "run": os.path.basename(run_dir),
            "what": "best result came at the training limit", "action": action}


def spiking_grid(comparison, failed, job):
    """Entries for the 27-run grid; once those finish, also the chosen setting."""
    variant = "spiking" if "spiking" in failed else "analog"
    generation = job.budget == "generation"
    short = ["--max_epochs" if generation else "--max_steps", str(int(job.cap * GRID_BUDGET))]
    settings = [dict(zip(GRID, values)) for values in itertools.product(*GRID.values())]
    entries = [_entry("P2", comparison, _grid_tag(s), _setting_flags(s) + short, [GRID_SEED],
                      [variant], score=False) for s in settings]
    base = stage_jobs.R.run_prefix(variant, GRID_SEED, None if generation else job.per_class)
    runs = [load_run(os.path.join(job.group, f"{base}-{_grid_tag(s)}")) for s in settings]
    grid = [{**s, "validation": _best_score(r)} for s, r in zip(settings, runs) if r]
    choice = None
    if len(grid) == len(settings):
        choice = settings[max(range(len(settings)), key=lambda i: grid[i]["validation"])]
        entries.append(_entry("P2", comparison, TUNED_TAG, _setting_flags(choice)))
    return entries, {"variant": variant, "grid": grid, "choice": choice}


# ── all rules ────────────────────────────────────────────────────────────────

def decide(jobs, results):
    """Return (notes, reruns, grids)."""
    notes, reruns, grids = [], [], {}
    groups, majorities = defaultdict(list), {}
    for job in jobs:
        if job.comparison:
            groups[job.comparison].append(job)
    for comparison, members in sorted(groups.items()):
        runs = [(job, run) for job in members if (run := load_run(job.run_dir))]
        devices = {run["config"].get("device_name") for _, run in runs}
        if len(devices) > 1:
            notes.append({"rule": "P7", "comparison": comparison,
                          "what": f"mixed hardware: {sorted(map(str, devices))}",
                          "action": "not reported until the odd runs are redone"})
        failed, capped = {}, []
        for job, run in runs:
            name = os.path.basename(job.run_dir)
            if job.variant in ("hpool", "hpool+hmem") and pooling_unstable(run):
                s = run["summary"]
                notes.append({"rule": "P1", "comparison": comparison, "run": name,
                              "what": f"best validation accuracy {s['best_val_acc']:.4f}, "
                                      f"final {s['final_val_acc']:.4f}",
                              "action": "reported with an instability note; no rerun"})
            if job.variant in stage_jobs.RNN_VARIANTS:
                data_dir = run["config"]["data_dir"]
                if job.budget != "generation" and data_dir not in majorities:
                    majorities[data_dir] = majority_rate(data_dir)
                reason = spiking_failure(
                    run, None if job.budget == "generation" else majorities[data_dir])
                if reason:
                    failed[job.variant] = job
                    notes.append({"rule": "P2", "comparison": comparison, "run": name,
                                  "what": reason, "action": "validation grid, then rerun both modes"})
            if hit_budget(run, job.budget):
                capped.append(job)
        if failed:
            entries, grids[comparison] = spiking_grid(comparison, failed, next(iter(failed.values())))
            reruns += entries
            notes += [_capped_note(comparison, job.run_dir, "P2 comes first; P3 then checks the "
                                   "runs that use its chosen setting") for job in capped]
            choice = grids[comparison]["choice"]
            if choice:
                tuned_notes, tuned_reruns = tuned_longer(comparison, choice, members)
                notes, reruns = notes + tuned_notes, reruns + tuned_reruns
        elif capped:
            notes += [_capped_note(comparison, job.run_dir) for job in capped]
            # every job in a comparison has the same limit
            reruns.append(_entry("P3", comparison, LONG_TAG,
                                 _longer_flags(capped[0].budget, capped[0].cap)))
    notes += _open_memory_notes(os.path.join(results, "stage5", "open-intents.json"))
    return notes, reruns, grids


def _open_memory_notes(path):
    if not os.path.exists(path):
        return []
    per_seed, notes = _read_json(path)["per_seed"], []
    for shots in next(iter(per_seed.values()))["shots"]:
        means = {name: sum(s["shots"][shots]["scores"][name]["unseen_acc"]
                           for s in per_seed.values()) / len(per_seed) for name in ("hmem_open", "knn")}
        if means["hmem_open"] <= means["knn"]:
            notes.append({"rule": "P4", "comparison": f"H2, {shots} new examples per intent",
                          "what": f"hmem_open {means['hmem_open']:.4f} <= knn {means['knn']:.4f}",
                          "action": "reported as is, with the memory changes"})
    return notes


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exploratory", action="store_true",
                    help="the exploratory kWTA stages (8, 9) only, written to results/exploratory/; "
                         "without it, the Phase 2 stages 1-7 as before")
    add_paths_arg(ap)
    a = ap.parse_args()
    _check_rules()
    P = load_paths(a.paths, create=True)
    stages = stage_jobs.EXPLORATORY_STAGES if a.exploratory else stage_jobs.MAIN_STAGES
    jobs = [j for stage in stages for j in stage_jobs.jobs_for(stage, P)]
    notes, reruns, grids = decide(jobs, P["results_dir"])
    if a.exploratory:
        # H2's open-memory note belongs to the Phase 2 log; a run shared by two exploratory
        # comparisons (e.g. the transformer in the sweep and in the 2x2) is noted once
        seen, kept = set(), []
        for n in notes:
            key = (n["rule"], n.get("run"), n["what"])
            if n["rule"] != "P4" and key not in seen:
                seen.add(key)
                kept.append(n)
        notes = kept
    out_dir = os.path.dirname(stage_jobs.pivots_path(P, stages[0]))
    os.makedirs(out_dir, exist_ok=True)
    with ckpt.atomic_open(os.path.join(out_dir, "pivots.json")) as f:
        json.dump({"notes": notes, "reruns": reruns, "grids": grids}, f, indent=2)
    lines = ["# Pivot decisions", "", "Copy new rows into the log in `docs/PIVOTS.md` and add the date.",
             "", "| Rule | Run(s) | What triggered it | What to do |", "| --- | --- | --- | --- |"]
    lines += [f"| {n['rule']} | {n['comparison']}{' / ' + n['run'] if 'run' in n else ''} | "
              f"{n['what']} | {n['action']} |" for n in notes]
    lines += [f"| P2 | {comparison} | grid finished | chosen setting: {grid['choice']} |"
              for comparison, grid in grids.items() if grid["choice"]]
    if not notes:
        lines.append("| none | | | |")
    with open(os.path.join(out_dir, "PIVOT_DECISIONS.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n{len(reruns)} rerun entries. For each stage that has runs listed above, run:\n"
          "  python src/run_all.py --stage <N> --pivots" if reruns else "\nNo reruns needed.")
    print(f"written to {out_dir}/pivots.json and PIVOT_DECISIONS.md")


if __name__ == "__main__":
    main()
