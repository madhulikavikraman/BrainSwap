"""
Exploratory k-winners-take-all (kWTA) sweep and sparse-encoder + memory 2x2 (docs/PROMPT_K_HYBRID.md).
Nothing here changes a Phase 2 verdict. Every table says "exploratory".

    # validation only: which share of units the 2x2 uses (stage 8)
    python src/kwta_analysis.py choose --results_base results/lowdata-banking77/ --per_class 10 \\
        --variants kwta50 kwta25 kwta10 kwta05 --output results/exploratory/kwta-choice.json
    # share of feed-forward units active per word on the test set, and estimated energy (stage 9)
    python src/kwta_analysis.py activity --results_base results/lowdata-banking77/ \\
        --data_dir data/banking77/ --per_class 10 --variants baseline kwta50 ... \\
        --output results/exploratory/activity-banking77-n10.json
    # tables, figures and verdicts (stage 9, last)
    python src/kwta_analysis.py report --results_dir results --out_dir final-results/exploratory

Pre-registered rules (docs/PREDICTIONS.md, amendment "Exploratory: kWTA sweep and sparse-encoder
+ memory 2x2"):
  Experiment A  main cells: sparse - dense test accuracy at 25% and 10% of units, 10 and 25 per
                class, tie within +-2.0 points (95% paired-t over seeds). 50% and 5%: descriptive.
  Experiment B  main cell: interaction (sparse+memory - sparse) - (memory - transformer), ">".
                secondary: sparse+memory - sparse, ">". Mechanism check is descriptive.
  Choice of k   highest mean validation accuracy at 10 per class; any share within 0.5 points of
                the best counts as tied, and the smallest tied share wins.
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ckpt  # noqa: E402
import energy  # noqa: E402
import metrics as M  # noqa: E402
import registry as R  # noqa: E402

DATASET = "banking77"
SIZES = (10, 25)
MAIN_FRACS = ("kwta25", "kwta10")      # Experiment A main cells
TIE_MARGIN = 2.0                       # points, same as S1
USE_DROP = 0.01                        # mechanism check: wiping the memory costs >= 1 point
LONG_SUFFIX = "-p2long"                 # rule P3 reruns, scored by run_all.py --pivots


# ── choose ───────────────────────────────────────────────────────────────────

def choose(results_base, variants, per_class, seeds, near, run_tag):
    """Validation-only choice of k. Fails if any run is missing, so the rule sees every share."""
    means = {}
    for v in variants:
        vals = []
        for s in seeds:
            d = os.path.join(results_base, f"{R.run_prefix(v, s, per_class)}-{run_tag}")
            path = os.path.join(d, "summary.json")
            if not os.path.exists(path):
                sys.exit(f"missing {path}: every run of the sweep must finish before the choice")
            with open(path) as f:
                vals.append(100 * json.load(f)["best_val_acc"])
        means[v] = float(np.mean(vals))
    best = max(means.values())
    tied = [v for v in variants if means[v] >= best - near - 1e-9]   # float-safe "within 0.5"
    chosen = min(tied, key=lambda v: R.get(v).flags["kwta_frac"])
    return {"chosen": chosen, "kwta_frac": R.get(chosen).flags["kwta_frac"],
            "mean_val_acc": means, "best": best, "tied_within": near, "tied": tied,
            "per_class": per_class, "seeds": list(seeds), "run_tag": run_tag,
            "rule": "highest mean validation accuracy; shares within `tied_within` points of the "
                    "best are tied and the smallest tied share is chosen",
            "split": "validation"}


# ── activity ─────────────────────────────────────────────────────────────────

def measure_activity(run_dir, data_dir, device):
    """Share of feed-forward units that are non-zero per real word (test set, padding left out)."""
    import torch
    from torch.utils.data import DataLoader
    import lowdata_test
    model, cfg, sha = lowdata_test.load_run(run_dir, data_dir, device)
    meter = energy.FiringRateMeter()
    blocks = model.encoder.layers
    for i, block in enumerate(blocks, 1):
        block.meter, block.meter_name = meter, f"layer{i}"
    test_ds = lowdata_test.load_dataset(data_dir, "test", lowdata_test.run_max_len(cfg))
    try:
        with torch.no_grad():
            for tokens, pad_mask, _ in DataLoader(test_ds, batch_size=256, shuffle=False):
                model(tokens.to(device), pad_mask.to(device))
    finally:
        for block in blocks:
            block.meter = block.meter_name = None
    arch = {**R.DEFAULT_ARCH, **cfg.get("arch", {})}
    frac = R.get(cfg["variant"]).flags.get("kwta_frac")
    T, d, ffn, layers = arch["max_len"], arch["embed_dim"], arch["ffn_dim"], arch["num_layers"]
    sparse = energy.kwta_encoder_ops(T, d, ffn, layers, frac)
    dense = energy.kwta_encoder_ops(T, d, ffn, layers, None)
    rates = meter.rates()
    return {"run_dir": run_dir, "ckpt_sha256": sha, "device_name": cfg.get("device_name"),
            "kwta_frac": frac, "kwta_k": sparse["k"], "active_share": rates,
            "mean_active_share": float(np.mean(list(rates.values()))),
            "estimated_ops": sparse["total"], "dense_ops": dense["total"],
            "estimated_energy_ratio": sparse["total"] / dense["total"],
            "ops_note": f"per example at T={T} tokens (padded length, as for the transformer "
                        "in S3 and S4); " + energy.LABEL}


# ── report ───────────────────────────────────────────────────────────────────

def _load(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _correct(test_json_path, run):
    """Per-example 1/0 correctness of one scored run (saved by lowdata_test.py)."""
    preds_dir = os.path.splitext(test_json_path)[0] + "_preds"
    saved = np.load(os.path.join(preds_dir, os.path.basename(run["run_dir"]) + ".npz"))
    return (saved["preds"] == saved["labels"]).astype(float)


def _pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _fmt(x, digits=2, sign=True):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    return f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"


def _cell(name, unit, prediction, diffs_by_seed, boot, direction, margin=None, main=True):
    seeds = sorted(diffs_by_seed)
    t = M.paired_t_ci([diffs_by_seed[s] for s in seeds])
    w = M.wilcoxon_signed_rank([diffs_by_seed[s] for s in seeds])
    verdict = M.cell_verdict(t["lo"], t["hi"], direction, margin) if main else "descriptive"
    small = abs(t["mean"]) < 1.0
    return {"comparison": name, "unit": unit, "prediction": prediction, "main": main,
            "seeds": seeds, "per_seed": [diffs_by_seed[s] for s in seeds],
            "mean": t["mean"], "lo": t["lo"], "hi": t["hi"],
            "boot_lo": boot["lo"] if boot else None, "boot_hi": boot["hi"] if boot else None,
            "wilcoxon_p": w["p"], "verdict": verdict + (" (negligible size)" if small and direction != "≈" else "")}


def _scores(test_json, n):
    block = test_json["by_per_class"][str(n)]["variants"]
    return {v: {int(s): r for s, r in b["runs"].items()} for v, b in block.items()}


def experiment_a(results_dir, suffix=""):
    rows, cells = [], []
    for n in SIZES:
        path = os.path.join(results_dir, "exploratory", f"lowdata-test-{DATASET}-n{n}{suffix}.json")
        test = _load(path)
        if test is None:
            continue
        runs = _scores(test, n)
        activity = (_load(os.path.join(results_dir, "exploratory", f"activity-{DATASET}-n{n}.json"))
                    if not suffix else None) or {}
        act = {(r["variant"], r["seed"]): r for r in activity.get("runs", [])}
        for v in ["baseline"] + [f"kwta{p:02d}" for p in R.KWTA_PERCENTS]:
            if v not in runs:
                continue
            accs = [100 * runs[v][s]["acc"] for s in sorted(runs[v])]
            f1s = [100 * runs[v][s]["macro_f1"] for s in sorted(runs[v])]
            a = [act[(v, s)] for s in sorted(runs[v]) if (v, s) in act]
            rows.append({"per_class": n, "variant": v, "plain": R.plain(v), "seeds": sorted(runs[v]),
                         "mean_acc": M.mean_sd(accs)[0], "sd_acc": M.mean_sd(accs)[1],
                         "mean_macro_f1": M.mean_sd(f1s)[0],
                         "active_share": float(np.mean([x["mean_active_share"] for x in a])) if a else None,
                         "estimated_energy_ratio": a[0]["estimated_energy_ratio"] if a else None})
            if v == "baseline" or "baseline" not in runs:
                continue
            seeds = sorted(set(runs[v]) & set(runs["baseline"]))
            diffs = {s: 100 * (runs[v][s]["acc"] - runs["baseline"][s]["acc"]) for s in seeds}
            boot = M.paired_bootstrap_ci(np.stack([_correct(path, runs[v][s]) for s in seeds]),
                                         np.stack([_correct(path, runs["baseline"][s]) for s in seeds]))
            boot = {k: 100 * boot[k] for k in ("lo", "hi")}
            main = v in MAIN_FRACS
            cells.append({"per_class": n, **_cell(
                f"Banking77, {n} per class: {R.plain(v)} − transformer", "accuracy (points)",
                f"within ±{TIE_MARGIN}" if main else "descriptive", diffs, boot, "≈",
                TIE_MARGIN, main)})
    main_cells = [c["verdict"].split(" (")[0] for c in cells if c["main"]]
    # the task verdict needs all pre-registered main cells (2 sizes x 2 shares), never a subset
    complete = len(main_cells) == len(SIZES) * len(MAIN_FRACS)
    return rows, cells, (M.overall_verdict(main_cells) if complete else "pending")


def experiment_b(results_dir, suffix=""):
    choice = _load(os.path.join(results_dir, "exploratory", "kwta-choice.json"))
    path = os.path.join(results_dir, "exploratory", f"lowdata-test-{DATASET}-n10{suffix}.json")
    test = _load(path)
    if choice is None or test is None:
        return None
    k, kh = choice["chosen"], f"{choice['chosen']}+hmem"
    runs = _scores(test, 10)
    if not all(v in runs for v in ("baseline", "hmem", k, kh)):
        return None
    seeds = sorted(set.intersection(*(set(runs[v]) for v in ("baseline", "hmem", k, kh))))
    acc = {v: {s: 100 * runs[v][s]["acc"] for s in seeds} for v in ("baseline", "hmem", k, kh)}
    c = {v: np.stack([_correct(path, runs[v][s]) for s in seeds]) for v in ("baseline", "hmem", k, kh)}
    inter = {s: (acc[kh][s] - acc[k][s]) - (acc["hmem"][s] - acc["baseline"][s]) for s in seeds}
    # interaction per example: (kh - k) - (h - b) = (kh + b) - (k + h)
    boot_i = M.paired_bootstrap_ci(c[kh] + c["baseline"], c[k] + c["hmem"])
    boot_s = M.paired_bootstrap_ci(c[kh], c[k])
    cells = [
        _cell(f"Interaction: (sparse + memory − sparse) − (memory − transformer), {R.get(k).flags['kwta_frac']:.0%} of units",
              "accuracy (points)", "above 0", inter, {x: 100 * boot_i[x] for x in ("lo", "hi")}, ">"),
        _cell(f"{R.plain(kh)} − {R.plain(k)}", "accuracy (points)", "above 0 (secondary)",
              {s: acc[kh][s] - acc[k][s] for s in seeds}, {x: 100 * boot_s[x] for x in ("lo", "hi")},
              ">", main=False),
    ]
    cells[1]["verdict"] = M.cell_verdict(cells[1]["lo"], cells[1]["hi"], ">") + " (secondary)"
    table = {v: {"plain": R.plain(v), "mean_acc": M.mean_sd(acc[v].values())[0],
                 "sd_acc": M.mean_sd(acc[v].values())[1]} for v in acc}
    memory = (_load(os.path.join(results_dir, "exploratory", f"memory-{DATASET}-n10.json"))
              if not suffix else None) or {"runs": []}
    mech = {}
    for v in ("hmem", kh):
        rs = [r for r in memory["runs"] if r["variant"] == v]
        if not rs:
            continue
        mech[v] = {"plain": R.plain(v), "seeds": [r["seed"] for r in rs],
                   "top_label_is_true": float(np.mean([r["retrieval"]["top_label_is_true"] for r in rs])),
                   "effective_items": float(np.mean([r["retrieval"]["effective_items"] for r in rs])),
                   "memory_size": rs[0]["retrieval"]["memory_size"],
                   # balanced memory: a random stored example has the true label with chance
                   # (examples per class) / (memory size), 1/77 for Banking77
                   "chance": rs[0]["per_class"] / rs[0]["retrieval"]["memory_size"],
                   "unchanged": float(np.mean([r["changes"]["unchanged"] for r in rs])),
                   "zeroed": float(np.mean([r["changes"]["zeroed"] for r in rs])),
                   "shuffled": float(np.mean([r["changes"]["shuffled"] for r in rs])),
                   "swap_before": float(np.mean([r["changes"]["swapped"]["accuracy_before"] for r in rs])),
                   "swap_after": float(np.mean([r["changes"]["swapped"]["accuracy_after"] for r in rs]))}
    check = None
    if kh in mech:
        m = mech[kh]
        check = {"top_label_above_chance": m["top_label_is_true"] > m["chance"],
                 "wiping_costs_1_point": m["unchanged"] - min(m["zeroed"], m["shuffled"]) >= USE_DROP}
    return {"choice": choice, "chosen": k, "hybrid": kh, "seeds": seeds, "table": table,
            "cells": cells, "verdict": cells[0]["verdict"].split(" (")[0],
            "mechanism": mech, "mechanism_check": check}


def _write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})


def _cell_table(cells):
    lines = ["| Comparison | Prediction | Result | 95% interval (seeds) | 95% interval (test examples) | Wilcoxon p | Verdict |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for c in cells:
        lines.append(f"| {c['comparison']} | {c['prediction']} | {_fmt(c['mean'])} | "
                     f"[{_fmt(c['lo'])}, {_fmt(c['hi'])}] | [{_fmt(c['boot_lo'])}, {_fmt(c['boot_hi'])}] | "
                     f"{_fmt(c['wilcoxon_p'], 3, False)} | {c['verdict']} |")
    return lines


def _figures(out_dir, rows, b):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if rows:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        for n in SIZES:
            rs = sorted((r for r in rows if r["per_class"] == n),
                        key=lambda r: R.get(r["variant"]).flags.get("kwta_frac") or 1.0)
            if not rs:
                continue
            x = [100 * (R.get(r["variant"]).flags.get("kwta_frac") or 1.0) for r in rs]
            ax1.errorbar(x, [r["mean_acc"] for r in rs], yerr=[r["sd_acc"] for r in rs],
                         marker="o", capsize=3, label=f"{n} per class")
            ax2.plot(x, [r["estimated_energy_ratio"] if r["estimated_energy_ratio"] is not None else np.nan
                         for r in rs], marker="o", label=f"{n} per class")
        for ax in (ax1, ax2):
            ax.set_xscale("log")
            ax.set_xticks([5, 10, 25, 50, 100])
            ax.set_xticklabels(["5", "10", "25", "50", "100\n(transformer)"])
            ax.set_xlabel("Feed-forward units kept per word (%)")
            ax.legend()
        ax1.set_ylabel("Test accuracy (%), mean ± SD over seeds")
        ax2.set_ylabel("Estimated energy ÷ transformer")
        ax1.set_title("Exploratory: accuracy (Banking77)")
        ax2.set_title("Exploratory: estimated energy (not measured)")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "KWTA.png"), dpi=150)
        plt.close(fig)
    if b:
        fig, ax = plt.subplots(figsize=(5, 4))
        order = ["baseline", "hmem", b["chosen"], b["hybrid"]]
        ax.bar(range(4), [b["table"][v]["mean_acc"] for v in order],
               yerr=[b["table"][v]["sd_acc"] for v in order], capsize=3)
        ax.set_xticks(range(4))
        ax.set_xticklabels(["transformer", "+ memory", "sparse", "sparse\n+ memory"])
        ax.set_ylabel("Test accuracy (%), mean ± SD over seeds")
        ax.set_title("Exploratory: sparse encoder × memory (Banking77, 10 per class)")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "HYBRID.png"), dpi=150)
        plt.close(fig)


def report(results_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    rows, cells, a_verdict = experiment_a(results_dir)
    b = experiment_b(results_dir)
    long_rows, long_cells, _ = experiment_a(results_dir, LONG_SUFFIX)
    long_b = experiment_b(results_dir, LONG_SUFFIX)
    long_note = ("Rule P3 reran these comparisons for 3,000 steps because a run's best checkpoint "
                 "was at its training limit. Secondary: the 1,500-step results above stay the headline "
                 f"(source: results/exploratory/lowdata-test-{DATASET}-n*{LONG_SUFFIX}.json).")
    _write_csv(os.path.join(out_dir, "KWTA-scores.csv"), rows)
    _write_csv(os.path.join(out_dir, "KWTA-comparisons.csv"), cells)
    note = ("**Exploratory.** Planned after the main results and pre-registered in `docs/PREDICTIONS.md` "
            "(amendment \"Exploratory: kWTA sweep and sparse-encoder + memory 2×2\"). It changes no "
            "Phase 2 verdict. Test-set numbers from checkpoints chosen on validation. Energy values are "
            "estimates from operation counts, not measurements.")
    lines = ["# Exploratory A. Sparse feed-forward layers (k-winners-take-all)", "", note, "",
             f"Task verdict (main cells only): **{a_verdict}**", "", "## Scores", "",
             "| Per class | Model | Seeds | Accuracy (%) | Macro-F1 (%) | Active units per word | Estimated energy ÷ transformer |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        lines.append(f"| {r['per_class']} | {r['plain']} | {len(r['seeds'])} | {r['mean_acc']:.2f} ± {r['sd_acc']:.2f} | "
                     f"{r['mean_macro_f1']:.2f} | {_pct(r['active_share'])} | "
                     f"{_fmt(r['estimated_energy_ratio'], 3, False)} |")
    lines += ["", "## Comparisons with the transformer", ""] + _cell_table(cells)
    if long_cells:
        lines += ["", "## Longer training (rule P3, secondary)", "", long_note, ""] + _cell_table(long_cells)
    lines += ["", "Ties use a ±2.0-point margin (as in S1). With 3 seeds a tie is hard to show; "
              "\"not supported\" then means the interval is too wide, not that the models differ.",
              "", "![accuracy and estimated energy](KWTA.png)", ""]
    with open(os.path.join(out_dir, "KWTA.md"), "w") as f:
        f.write("\n".join(lines))
    out = {"A": {"rows": rows, "cells": cells, "verdict": a_verdict}, "B": b,
           "A_longer_training": {"rows": long_rows, "cells": long_cells}, "B_longer_training": long_b}
    if b:
        _write_csv(os.path.join(out_dir, "HYBRID-scores.csv"),
                   [{"variant": v, **t} for v, t in b["table"].items()])
        _write_csv(os.path.join(out_dir, "HYBRID-comparisons.csv"), b["cells"])
        frac = b["choice"]["kwta_frac"]
        lines = ["# Exploratory B. Sparse encoder × memory of labeled examples (2×2)", "", note, "",
                 f"Share of units chosen on validation: **{frac:.0%}** (`{b['chosen']}`; mean validation "
                 f"accuracy per share: " + ", ".join(f"{v} {x:.2f}" for v, x in b["choice"]["mean_val_acc"].items())
                 + "; source: results/exploratory/kwta-choice.json).", "",
                 f"Main cell verdict: **{b['verdict']}**", "", "## 2×2 (Banking77, 10 per class, test accuracy %)", "",
                 "| | No memory | Memory |", "| --- | --- | --- |",
                 f"| Dense | {b['table']['baseline']['mean_acc']:.2f} ± {b['table']['baseline']['sd_acc']:.2f} | "
                 f"{b['table']['hmem']['mean_acc']:.2f} ± {b['table']['hmem']['sd_acc']:.2f} |",
                 f"| Sparse ({frac:.0%}) | {b['table'][b['chosen']]['mean_acc']:.2f} ± {b['table'][b['chosen']]['sd_acc']:.2f} | "
                 f"{b['table'][b['hybrid']]['mean_acc']:.2f} ± {b['table'][b['hybrid']]['sd_acc']:.2f} |",
                 "", "## Comparisons", ""] + _cell_table(b["cells"])
        lines += ["", "## Does the memory get used? (descriptive)", "",
                  "| Model | Top retrieved example has the true label | Items sharing the weight | Accuracy | Memory zeroed | Labels shuffled | Two intents swapped (before → after) |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for v, m in b["mechanism"].items():
            lines.append(f"| {m['plain']} | {100 * m['top_label_is_true']:.1f}% (chance {100 * m['chance']:.1f}%) | "
                         f"{m['effective_items']:.0f} of {m['memory_size']} | {100 * m['unchanged']:.1f}% | "
                         f"{100 * m['zeroed']:.1f}% | {100 * m['shuffled']:.1f}% | "
                         f"{100 * m['swap_before']:.1f}% → {100 * m['swap_after']:.1f}% |")
        if b["mechanism_check"]:
            mc = b["mechanism_check"]
            lines += ["", f"Mechanism check for the sparse + memory model: top retrieved label above chance: "
                      f"**{'yes' if mc['top_label_above_chance'] else 'no'}**; wiping or shuffling the memory "
                      f"costs at least 1 point: **{'yes' if mc['wiping_costs_1_point'] else 'no'}**."]
        if long_b:
            lines += ["", "## Longer training (rule P3, secondary)", "", long_note, ""] + _cell_table(long_b["cells"])
        lines += ["", "Source: results/exploratory/lowdata-test-banking77-n10.json, "
                  "results/exploratory/memory-banking77-n10.json.", "", "![2x2](HYBRID.png)", ""]
        with open(os.path.join(out_dir, "HYBRID.md"), "w") as f:
            f.write("\n".join(lines))
    _figures(out_dir, rows, b)
    with ckpt.atomic_open(os.path.join(out_dir, "exploratory.json")) as f:
        json.dump(out, f, indent=2, default=float)
    print(f"wrote {out_dir}: A {a_verdict}" + (f", B {b['verdict']}" if b else ", B pending"))


# ── CLI ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("choose")
    c.add_argument("--results_base", required=True)
    c.add_argument("--variants", nargs="+", required=True)
    c.add_argument("--per_class", type=int, default=10)
    c.add_argument("--seeds", nargs="+", type=int, default=[27, 28, 29])
    c.add_argument("--near", type=float, default=0.5)
    c.add_argument("--run_tag", default="p2")
    c.add_argument("--output", required=True)
    a = sub.add_parser("activity")
    a.add_argument("--results_base", required=True)
    a.add_argument("--data_dir", required=True)
    a.add_argument("--variants", nargs="+", required=True)
    a.add_argument("--per_class", type=int, required=True)
    a.add_argument("--seeds", nargs="+", type=int, default=[27, 28, 29])
    a.add_argument("--run_tag", default="p2")
    a.add_argument("--output", required=True)
    a.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    r = sub.add_parser("report")
    r.add_argument("--results_dir", required=True)
    r.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    if args.cmd == "choose":
        out = choose(args.results_base, args.variants, args.per_class, args.seeds, args.near, args.run_tag)
        print(json.dumps(out, indent=2))
    elif args.cmd == "activity":
        from device import get_device
        import lowdata_test
        device = get_device(args.device)
        runs = []
        for v in args.variants:
            for s in args.seeds:
                d = lowdata_test._find_run_dir(args.results_base, v, args.per_class, s, args.run_tag)
                if d is None:
                    continue
                runs.append({"variant": v, "seed": s, **measure_activity(d, args.data_dir, device)})
                print(f"  {v} seed={s}: active {runs[-1]['mean_active_share']:.3f}, "
                      f"estimated energy ratio {runs[-1]['estimated_energy_ratio']:.3f}", flush=True)
        if not runs:
            sys.exit("no finished runs found")
        out = {"split": "test", "per_class": args.per_class, "runs": runs}
    else:
        report(args.results_dir, args.out_dir)
        return
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with ckpt.atomic_open(args.output) as f:
        json.dump(out, f, indent=2)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
