"""
Test-set evaluation for the low-label classifiers (run once per frozen configuration).

  - scores accuracy and macro-F1 over a fixed set of labels;
  - compares each variant with the transformer, and the size-matched one if present: per-seed
    differences, 95% paired-t interval, Wilcoxon, and a 95% bootstrap over test examples;
  - checks each checkpoint's SHA-256 against its summary.json before loading it;
  - saves each example's prediction, plus firing rates for the spiking network and its twin,
    and the share of active feed-forward units for the sparse transformers;
  - records each run's device and flags pairs that mix hardware.

Usage:
    python src/lowdata_test.py --results_base results/lowdata-banking77/ --data_dir data/banking77/ \
        --seeds 27 28 29 30 31 --per_class_sizes 10 25 --output results/lowdata-test-banking77.json
"""
import argparse
import glob
import hashlib
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ckpt  # noqa: E402
from data_pipeline import load_split, load_vocab, load_config  # noqa: E402
from train_lowdata import labeled_subset, refresh_memory  # noqa: E402
import energy  # noqa: E402
import text_data  # noqa: E402
import metrics as M  # noqa: E402
import registry as R  # noqa: E402
from device import add_device_arg, get_device  # noqa: E402

REFERENCES = ["baseline", "baseline_wide"]   # every variant is compared with each present reference


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_run_dir(results_base, variant, per_class, seed, run_tag=None):
    pattern = os.path.join(results_base, f"lowdata-{variant}-n{per_class}-seed{seed}-*")
    matches = sorted(d for d in glob.glob(pattern) if os.path.exists(os.path.join(d, "summary.json")))
    if run_tag is not None:
        matches = [d for d in matches if d.endswith(f"-{run_tag}")]
    return matches[-1] if matches else None   # latest (Phase 1 rule); 'p2' sorts after job ids


def _load_model(run_dir, vocab_size, num_classes, device):
    cfg = json.load(open(os.path.join(run_dir, "run_config.json")))
    summ = json.load(open(os.path.join(run_dir, "summary.json")))
    variant = cfg["variant"]
    arch = {**R.DEFAULT_ARCH, **cfg.get("arch", {})}   # Phase 1 configs have no arch: defaults
    kw = {"wide_ffn_dim": cfg["wide_ffn_dim"]} if "wide_ffn_dim" in cfg else {}
    model = R.build(variant, vocab_size=vocab_size, num_classes=num_classes, **arch, **kw)
    ckpt_path = os.path.join(run_dir, "best.pt")
    sha = sha256_file(ckpt_path)
    if summ.get("best_pt_sha256") and summ["best_pt_sha256"] != sha:
        raise RuntimeError(f"{ckpt_path}: SHA-256 {sha} does not match summary.json "
                           f"({summ['best_pt_sha256']}); refusing to load")
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    return model.to(device).eval(), cfg, sha


def run_max_len(cfg):
    return cfg.get("arch", {}).get("max_len", R.DEFAULT_ARCH["max_len"])


def load_run(run_dir, data_dir, device):
    """Load a finished classifier; a memory model gets its own labeled subset as memory."""
    vocab, dcfg = load_vocab(data_dir), load_config(data_dir)
    model, cfg, sha = _load_model(run_dir, len(vocab), dcfg["num_classes"], device)
    if R.get(cfg["variant"]).needs_memory:
        # test-time memory = the run's own labeled subset, no leave-one-out mask
        sub_t, sub_l = labeled_subset(*load_split(data_dir, "train"), cfg["per_class"], cfg["seed"])
        refresh_memory(model, text_data.make_dataset(sub_t, sub_l, vocab, dcfg, run_max_len(cfg)),
                       device)
    return model, cfg, sha


def load_dataset(data_dir, split, max_len=R.DEFAULT_ARCH["max_len"]):
    texts, labels, _ = load_split(data_dir, split)
    return text_data.make_dataset(texts, labels, load_vocab(data_dir), load_config(data_dir), max_len)


@torch.no_grad()
def predict(model, dataset, device, batch_size=256, **kwargs):
    """Predicted and true labels for a whole dataset, as numpy arrays."""
    preds, labels = [], []
    for tokens, pad_mask, y in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        preds.append(model(tokens.to(device), pad_mask.to(device), **kwargs).argmax(-1).cpu())
        labels.append(y)
    return torch.cat(preds).numpy(), torch.cat(labels).numpy()


def evaluate_run(run_dir, data_dir, device, test_ds=None):
    model, cfg, sha = load_run(run_dir, data_dir, device)
    num_classes = load_config(data_dir)["num_classes"]
    max_len = run_max_len(cfg)
    if test_ds is None or max_len != R.DEFAULT_ARCH["max_len"]:
        test_ds = load_dataset(data_dir, "test", max_len)
    extra, kwargs, sparse_meter = {}, {}, None
    if R.get(cfg["variant"]).family == "rnn":
        kwargs["meter"] = energy.FiringRateMeter()
    elif "kwta_frac" in R.get(cfg["variant"]).flags:
        sparse_meter = energy.FiringRateMeter()
        energy.record_active_units(model.encoder, sparse_meter)
    p, y = predict(model, test_ds, device, cfg.get("micro_batch") or 256, **kwargs)
    if kwargs:
        # every layer sees the same real tokens, so layer 1's slots give the token count
        tokens = kwargs["meter"].slots["layer1"] / cfg["arch"]["embed_dim"]
        extra = {"activity_rates": kwargs["meter"].rates(), "mean_tokens": tokens / len(y),
                 "arch": cfg["arch"]}
    if sparse_meter:
        extra = {"activity_rates": sparse_meter.rates(), "arch": cfg["arch"]}
    return {
        **extra,
        "acc": M.accuracy(y, p), "macro_f1": M.macro_f1(y, p, num_classes=num_classes),
        "correct": int((p == y).sum()), "total": int(len(y)),
        "ckpt_sha256": sha, "run_dir": run_dir, "device_name": cfg.get("device_name", cfg.get("device")),
        "_preds": p, "_labels": y,
    }


def _paired(a_runs, b_runs):
    """a_runs / b_runs: {seed: result}. Accuracy and macro-F1 in percentage points."""
    seeds = sorted(set(a_runs) & set(b_runs))
    out = {}
    for key in ("acc", "macro_f1"):
        pc = M.paired_compare({s: 100 * a_runs[s][key] for s in seeds},
                              {s: 100 * b_runs[s][key] for s in seeds})
        out[key] = pc
    ca = np.stack([(a_runs[s]["_preds"] == a_runs[s]["_labels"]).astype(float) for s in seeds])
    cb = np.stack([(b_runs[s]["_preds"] == b_runs[s]["_labels"]).astype(float) for s in seeds])
    boot = M.paired_bootstrap_ci(ca, cb)
    out["acc_bootstrap_pp"] = {k: (100 * v if k in ("mean", "lo", "hi") else v) for k, v in boot.items()}
    devs = {a_runs[s]["device_name"] for s in seeds} | {b_runs[s]["device_name"] for s in seeds}
    out["mixed_hardware"] = len(devs) > 1
    out["device_names"] = sorted(map(str, devs))
    return out


def collect_results(seeds, per_class_sizes, results_base, data_dir, device, variants=None,
                    run_tag=None, preds_dir=None):
    variants = variants or R.names("cls") + R.names("rnn")
    test_ds = load_dataset(data_dir, "test")
    output = {}
    for pc in per_class_sizes:
        runs = {}
        for v in variants:
            for s in seeds:
                d = _find_run_dir(results_base, v, pc, s, run_tag)
                if d is None:
                    continue
                r = evaluate_run(d, data_dir, device, test_ds)
                runs.setdefault(v, {})[s] = r
                print(f"  {v:13s} n={pc} seed={s}: acc={r['acc']:.4f} macro-F1={r['macro_f1']:.4f}", flush=True)
                if preds_dir:
                    os.makedirs(preds_dir, exist_ok=True)
                    np.savez_compressed(os.path.join(preds_dir, os.path.basename(d) + ".npz"),
                                        preds=r["_preds"], labels=r["_labels"])
        block = {}
        for v, by_seed in runs.items():
            accs = [100 * by_seed[s]["acc"] for s in sorted(by_seed)]
            f1s = [100 * by_seed[s]["macro_f1"] for s in sorted(by_seed)]
            ma, sa = M.mean_sd(accs)
            mf, sf = M.mean_sd(f1s)
            block[v] = {
                "plain_name": R.plain(v),
                "seeds": sorted(by_seed),
                "per_seed_acc": accs, "mean_acc": ma, "std_acc": sa,
                "per_seed_macro_f1": f1s, "mean_macro_f1": mf, "std_macro_f1": sf,
                "runs": {s: {k: x for k, x in r.items() if not k.startswith("_")} for s, r in by_seed.items()},
                "vs": {ref: _paired(by_seed, runs[ref]) for ref in REFERENCES
                       if ref in runs and ref != v and set(by_seed) & set(runs[ref])},
            }
        # only variants with at least one run: e.g. seeds 30/31 exist for baseline and hmem only
        missing = [f"{v} seed {s}" for v in runs for s in seeds if s not in runs[v]]
        output[str(pc)] = {"variants": block, "missing": missing}
    return output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_base", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[27, 28, 29, 30, 31])
    ap.add_argument("--per_class_sizes", nargs="+", type=int, default=[10, 25])
    ap.add_argument("--variants", nargs="*", default=None)
    ap.add_argument("--run_tag", default=None, help="only score run folders ending in -<tag>")
    ap.add_argument("--output", default=None, help="default results/lowdata-test-<dataset>.json")
    add_device_arg(ap)
    args = ap.parse_args()
    device = get_device(args.device)
    ds_name = os.path.basename(os.path.normpath(args.data_dir))
    out_path = args.output or os.path.join("results", f"lowdata-test-{ds_name}.json")
    preds_dir = os.path.splitext(out_path)[0] + "_preds"

    results = collect_results(args.seeds, args.per_class_sizes, args.results_base, args.data_dir,
                              device, args.variants, args.run_tag, preds_dir)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with ckpt.atomic_open(out_path) as f:
        json.dump({"data_dir": args.data_dir, "results_base": args.results_base, "split": "test",
                   "by_per_class": results}, f, indent=2)
    print(f"\nResults saved to {out_path}")
    for pc, blk in results.items():
        print(f"\n== {ds_name}, {pc} per class (TEST; accuracy and macro-F1 in %)")
        for v, r in blk["variants"].items():
            line = (f"  {r['plain_name'][:44]:44s} n={len(r['seeds'])}  acc {r['mean_acc']:6.2f} ± {r['std_acc']:.2f}"
                    f"  F1 {r['mean_macro_f1']:6.2f} ± {r['std_macro_f1']:.2f}")
            if "baseline" in r["vs"]:
                t = r["vs"]["baseline"]["acc"]["t"]
                line += f"   Δ vs transformer {t['mean']:+.2f} [{t['lo']:+.2f}, {t['hi']:+.2f}]"
                if r["vs"]["baseline"]["mixed_hardware"]:
                    line += "  (MIXED HARDWARE: do not report)"
            print(line)
        if blk["missing"]:
            print(f"  missing: {', '.join(blk['missing'])}")


if __name__ == "__main__":
    main()
