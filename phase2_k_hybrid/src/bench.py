"""
Efficiency benchmark: parameters, inference throughput and peak memory per variant.

Protocol (Phase 2 handoff §2, "Roshan: efficiency benchmark"):
  - batch 64, full-length inputs (128 tokens for classifiers, 127 for decoders);
  - one warm-up pass, then 3 timed passes; report the mean (and each pass);
  - a "pass" = ceil(n_examples / batch) forward batches under torch.no_grad(), eval mode;
  - device synchronised before and after every timed pass (cuda / mps);
  - peak memory: torch.cuda.reset_peak_memory_stats() then max_memory_allocated() (CUDA only;
    MPS/CPU report None, because no comparable peak counter exists there);
  - hmem variants get a random memory of the labeled subset's size (per_class x classes),
    since cost depends only on the memory size;
  - ONE GPU type for every row of a table: bench_table() records the device name per row
    and collect.py refuses to mix them.

CLI:
    python src/bench.py --family cls --vocab_size 2260 --num_classes 77 --per_class 10 \
        --n_examples 3080 --out results/bench/bench-banking77.csv
    python src/bench.py --family gen --vocab_size 20000 --n_examples 7532 --out ...
"""
import argparse
import csv
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ckpt  # noqa: E402
import registry as R  # noqa: E402
from device import add_device_arg, get_device, peak_memory_mib, reset_peak_memory, sync  # noqa: E402
from model import count_params  # noqa: E402
from runinfo import gpu_name  # noqa: E402

BATCH = 64
WARMUP = 1
REPS = 3


@torch.no_grad()
def time_passes(model, batch, n_batches: int, device, warmup: int = WARMUP, reps: int = REPS):
    """Return list of seconds for each timed pass (each pass = n_batches forwards)."""
    model.eval()
    for _ in range(warmup):
        for _ in range(n_batches):
            R.forward(model, batch)
    sync(device)
    times = []
    for _ in range(reps):
        sync(device)
        t0 = time.perf_counter()
        for _ in range(n_batches):
            R.forward(model, batch)
        sync(device)
        times.append(time.perf_counter() - t0)
    return times


def bench_variant(name: str, vocab_size: int, num_classes=None, device="cpu",
                  batch_size: int = BATCH, seq_len: int = 128, n_examples: int = 1024,
                  per_class: int = 10, warmup: int = WARMUP, reps: int = REPS,
                  seed: int = 27, **arch) -> dict:
    device = torch.device(device)
    torch.manual_seed(seed)
    classifier = num_classes is not None
    model = R.build(name, vocab_size=vocab_size, num_classes=num_classes, **arch).to(device)
    if R.get(name).needs_memory:
        R.fill_random_memory(model, name, per_class * num_classes, num_classes,
                             embed_dim=arch.get("embed_dim", R.DEFAULT_ARCH["embed_dim"]))
    batch = R.example_batch(name, batch_size, seq_len, vocab_size, device=device,
                            classifier=classifier)
    n_batches = max(1, math.ceil(n_examples / batch_size))
    reset_peak_memory(device)
    times = time_passes(model, batch, n_batches, device, warmup, reps)
    ex = n_batches * batch_size
    mean_t = sum(times) / len(times)
    return {
        "variant": name,
        "plain_name": R.plain(name),
        "n_params": count_params(model),
        "examples_per_s": ex / mean_t,
        "pass_seconds": [round(t, 6) for t in times],
        "ms_per_batch": 1000 * mean_t / n_batches,
        "peak_mem_mib": peak_memory_mib(device),
        "batch_size": batch_size, "seq_len": seq_len, "examples_per_pass": ex,
        "warmup": warmup, "reps": reps,
        "memory_size": per_class * num_classes if R.get(name).needs_memory else 0,
        "device": str(device), "device_name": gpu_name(device) or "cpu",
    }


def count_outputs(family, num_classes):
    """Next-word models have no classes; this also decides which recurrent model is built."""
    if family == "cls" and num_classes is None:
        raise ValueError("--family cls needs --num_classes")
    return num_classes if family == "cls" else None


def bench_table(family: str, out_csv: str = None, variants=None, **kw):
    kw["num_classes"] = count_outputs(family, kw.get("num_classes"))
    rows = []
    for name in (variants or R.names(family) + R.names("rnn")):
        r = bench_variant(name, **kw)
        print(f"  {name:15s} params={r['n_params']:>11,}  {r['examples_per_s']:9.1f} ex/s  "
              f"peak={r['peak_mem_mib']}  [{r['device_name']}]", flush=True)
        rows.append(r)
    if len({r["device_name"] for r in rows}) > 1:
        raise RuntimeError("benchmark rows ran on different devices; refuse to tabulate")
    if out_csv:
        os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
        with ckpt.atomic_open(out_csv, newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            for r in rows:
                w.writerow({k: (";".join(map(str, v)) if isinstance(v, list) else v) for k, v in r.items()})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["cls", "gen"], required=True)
    ap.add_argument("--variants", nargs="*", default=None)
    ap.add_argument("--vocab_size", type=int, required=True)
    ap.add_argument("--num_classes", type=int, default=None)
    ap.add_argument("--per_class", type=int, default=10, help="hmem memory = per_class x classes")
    ap.add_argument("--n_examples", type=int, default=1024, help="examples per timed pass")
    ap.add_argument("--batch_size", type=int, default=BATCH)
    ap.add_argument("--seq_len", type=int, default=128)
    ap.add_argument("--out", default=None)
    add_device_arg(ap)
    a = ap.parse_args()
    bench_table(a.family, a.out, a.variants, vocab_size=a.vocab_size, num_classes=a.num_classes,
                device=get_device(a.device), batch_size=a.batch_size, seq_len=a.seq_len,
                n_examples=a.n_examples, per_class=a.per_class)


if __name__ == "__main__":
    main()
