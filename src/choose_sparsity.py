"""Choose Experiment B's share of feed-forward units, using validation accuracy only (Stage 8)."""
import argparse
import json
import os

import numpy as np

import ckpt
import registry as R
import stage_jobs
from paths import add_paths_arg, load_paths

TIED_WITHIN = 0.5   # points below the best mean validation accuracy
ROUNDING = 1e-9


def choose(mean_val_acc):
    """The smallest share that ties the best mean accuracy, and every tied variant."""
    best = max(mean_val_acc.values())
    tied = [v for v, acc in mean_val_acc.items() if best - acc <= TIED_WITHIN + ROUNDING]
    return min(tied, key=lambda v: R.get(v).flags["kwta_frac"]), tied


def validation_accuracy(P, variant, seed):
    run = f"{R.run_prefix(variant, seed, stage_jobs.HYBRID_SIZE)}-{stage_jobs.RUN_TAG}"
    path = P.results(f"lowdata-{stage_jobs.EXPLORATORY_DATASET}", run, "summary.json")
    with open(path) as f:
        return 100 * json.load(f)["best_val_acc"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_paths_arg(ap)
    P = load_paths(ap.parse_args().paths, create=True)
    per_seed = {v: {s: validation_accuracy(P, v, s) for s in stage_jobs.SEEDS}
                for v in R.KWTA_VARIANTS}
    means = {v: float(np.mean(list(by_seed.values()))) for v, by_seed in per_seed.items()}
    chosen, tied = choose(means)
    out = stage_jobs.kwta_choice_path(P)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with ckpt.atomic_open(out) as f:
        json.dump({"split": "val", "chosen": chosen, "tied": tied, "tied_within": TIED_WITHIN,
                   "mean_val_acc": means, "val_acc": per_seed}, f, indent=2)
    print(f"chosen on validation: {chosen} (tied: {tied}; means: {means})\nSaved to {out}")


if __name__ == "__main__":
    main()
