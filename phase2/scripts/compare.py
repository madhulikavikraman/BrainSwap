"""
Stage 1 check: do the reproduced runs land where Phase 1's did?

Compares the VALIDATION scores in each run's summary.json (best_val_acc / best_val_ppl) with the
original Phase 1 summaries (brainswap-phase2-code/results). Pass rule, per configuration:
    classification: |mean_new - mean_orig| <= max(SD_orig, 1.0 percentage point)
    generation:     |mean_new - mean_orig| <= max(SD_orig, 2% of mean_orig)
(the brief: "within the original mean ± 1 SD or 1 pp / 2% PPL", whichever is looser).

    python scripts/compare.py --results_dir results --out results/stage1/REPRO_REPORT.md
"""
import argparse
import glob
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PHASE2 = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PHASE2, "src"))
ORIG = os.path.join(os.path.dirname(PHASE2), "CSCI-544 Project-27", "brainswap-phase2-code", "results")
GROUPS = ["lowdata-banking77", "lowdata-20ng", "gen-20ng"]


def _collect(base, group, tag=None):
    """{(variant, per_class or '-'): {seed: (value, device_name)}} from finished runs."""
    out = {}
    for d in sorted(glob.glob(os.path.join(base, group, "*"))):
        if tag and not d.endswith(f"-{tag}"):
            continue
        try:
            cfg = json.load(open(os.path.join(d, "run_config.json")))
            sm = json.load(open(os.path.join(d, "summary.json")))
        except FileNotFoundError:
            continue
        key = (cfg["variant"], cfg.get("per_class", "-"))
        val = 100 * sm["best_val_acc"] if "best_val_acc" in sm else sm["best_val_ppl"]
        out.setdefault(key, {})[cfg["seed"]] = (val, cfg.get("device_name", cfg.get("device")))
    return out


def _ms(xs):
    return (st.mean(xs), st.stdev(xs) if len(xs) > 1 else 0.0)


def compare(results_dir, orig_dir=ORIG, tag="p2", seeds=(27, 28, 29)):
    rows = []
    for g in GROUPS:
        is_gen = g.startswith("gen")
        o, n = _collect(orig_dir, g), _collect(results_dir, g, tag)
        for key in sorted(o, key=str):
            ov = [o[key][s][0] for s in seeds if s in o[key]]
            nv = [n.get(key, {})[s][0] for s in seeds if s in n.get(key, {})]
            mo, so = _ms(ov)
            row = {"group": g, "variant": key[0], "per_class": key[1], "orig_mean": mo, "orig_sd": so,
                   "orig_per_seed": ov, "new_per_seed": nv, "n_new": len(nv),
                   "new_devices": sorted({str(n[key][s][1]) for s in seeds if s in n.get(key, {})}),
                   "orig_devices": sorted({str(o[key][s][1]) for s in seeds if s in o[key]})}
            tol = max(so, 0.02 * mo) if is_gen else max(so, 1.0)
            row["tolerance"] = tol
            if len(nv) < len(ov):
                row.update(new_mean=_ms(nv)[0] if nv else None, diff=None, status="PENDING")
            else:
                mn = _ms(nv)[0]
                row.update(new_mean=mn, new_sd=_ms(nv)[1], diff=mn - mo,
                           status="PASS" if abs(mn - mo) <= tol else "FAIL")
            rows.append(row)
    return rows


def render(rows):
    unit = lambda r: "val PPL" if r["group"].startswith("gen") else "val acc %"
    lines = ["# Stage 1 reproduction report", "",
             "Validation scores of the reproduced runs vs the original Phase 1 runs (seeds 27–29). "
             "Pass = new mean within max(original SD, 1 pp) for classification, or max(original SD, 2%) "
             "for perplexity. These are validation numbers, used only to check the reproduction.", "",
             "| Group | Variant | n/class | Metric | Original | Reproduced | Δ | Tolerance | Status | Hardware (orig → new) |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        new = f"{r['new_mean']:.2f} ± {r.get('new_sd', 0):.2f}" if r.get("new_mean") is not None else "—"
        d = f"{r['diff']:+.2f}" if r["diff"] is not None else "—"
        lines.append(f"| {r['group']} | {r['variant']} | {r['per_class']} | {unit(r)} | "
                     f"{r['orig_mean']:.2f} ± {r['orig_sd']:.2f} | {new} | {d} | ±{r['tolerance']:.2f} | "
                     f"**{r['status']}** | {', '.join(r['orig_devices'])} → {', '.join(r['new_devices']) or '—'} |")
    n = {s: sum(r["status"] == s for r in rows) for s in ("PASS", "FAIL", "PENDING")}
    lines += ["", f"**{n['PASS']} pass, {n['FAIL']} fail, {n['PENDING']} pending.** Every FAIL needs a "
              "note (hardware change, nondeterminism, code drift) before Stage 1 is accepted.", ""]
    return "\n".join(lines)


def main():
    from paths import add_paths_arg, load_paths
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default=None, help="default: results_dir of the paths profile")
    ap.add_argument("--orig_dir", default=ORIG)
    ap.add_argument("--tag", default="p2")
    ap.add_argument("--out", default=None)
    add_paths_arg(ap)
    a = ap.parse_args()
    res = a.results_dir or load_paths(a.paths)["results_dir"]
    rows = compare(res, a.orig_dir, a.tag)
    text = render(rows)
    out = a.out or os.path.join(res, "stage1", "REPRO_REPORT.md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w").write(text)
    json.dump(rows, open(os.path.splitext(out)[0] + ".json", "w"), indent=2)
    print(text)
    print(f"written: {out}")


if __name__ == "__main__":
    main()
