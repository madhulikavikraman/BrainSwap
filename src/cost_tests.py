"""
Time and memory measurements for S3 (long inputs), and early decisions for S4.

    python src/cost_tests.py scaling --device cuda --output results/stage5/scaling.json
    python src/cost_tests.py streaming --results_base results/lowdata-imdb/ \\
        --data_dir data/imdb/ --per_class 0 --output results/stage5/streaming-imdb.json

scaling    one training step (forward + backward) at each length, with the same small batch
           everywhere. It does one warm-up, then three timed repeats, and records
           out-of-memory points.
streaming  accuracy on the first 10-100% of each text, plus the cost of one decision. The
           recurrent models read one new token and the transformer re-reads the whole prefix.
           It uses bench.py's batch, warm-up and timed passes.
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ckpt  # noqa: E402
import bench  # noqa: E402
import energy  # noqa: E402
import lowdata_test  # noqa: E402
import registry  # noqa: E402
import text_data  # noqa: E402
from data_pipeline import PAD_ID  # noqa: E402
from device import add_device_arg, get_device, peak_memory_mib, reset_peak_memory, sync  # noqa: E402
from runinfo import collect_run_info, gpu_name  # noqa: E402

VARIANTS = ("baseline", "spiking", "analog")
LENGTHS = (512, 1024, 2048, 4096)
SCALING_BATCH = 4
FRACTIONS = (0.1, 0.25, 0.5, 0.75, 1.0)
PASS_STEPS = 10   # timed calls per pass


def prefix_length(length, fraction):
    # rounding first avoids an extra token when the product should be whole
    return max(1, math.ceil(round(fraction * length, 9)))


# ── S3: cost vs length ───────────────────────────────────────────────────────

def _training_step(model, tokens, labels):
    model.zero_grad(set_to_none=True)
    F.cross_entropy(model(tokens, tokens == PAD_ID), labels).backward()


def measure_length(name, length, batch_size, device, **arch):
    torch.manual_seed(0)
    model = tokens = labels = None
    row = {"variant": name, "length": length, "batch_size": batch_size, "oom": False}
    try:
        model = registry.build(name, vocab_size=text_data.BYTE_VOCAB_SIZE, num_classes=2,
                               max_len=length, **arch).to(device).train()
        tokens = torch.randint(2, text_data.BYTE_VOCAB_SIZE, (batch_size, length), device=device)
        labels = torch.arange(batch_size, device=device) % 2
        reset_peak_memory(device)
        seconds = []
        for _ in range(bench.WARMUP + bench.REPS):
            sync(device)
            start = time.perf_counter()
            _training_step(model, tokens, labels)
            sync(device)
            seconds.append(time.perf_counter() - start)
        row.update(seconds_per_example=[s / batch_size for s in seconds[bench.WARMUP:]],
                   peak_mem_mib=peak_memory_mib(device))
    except torch.cuda.OutOfMemoryError:
        row["oom"] = True
    del model, tokens, labels
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return row


def scaling(a, device):
    arch = {"embed_dim": a.embed_dim, "num_layers": a.num_layers}
    rows = []
    for name in VARIANTS:
        for length in a.lengths:
            rows.append(measure_length(name, length, a.batch_size, device, **arch))
            print(f"  {rows[-1]}", flush=True)
    return {"rows": rows}


# ── S4: early decisions ──────────────────────────────────────────────────────

class PrefixDataset(torch.utils.data.Dataset):
    """The first part of each text's real tokens; the rest becomes padding."""

    def __init__(self, dataset, fraction):
        self.dataset, self.fraction = dataset, fraction

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, i):
        tokens, pad_mask, label = self.dataset[i]
        tokens = tokens.clone()
        tokens[prefix_length(int((~pad_mask).sum()), self.fraction):] = PAD_ID
        return tokens, tokens == PAD_ID, label


def _time_call(call, device):
    with torch.no_grad():
        for _ in range(bench.WARMUP * PASS_STEPS):
            call()
        passes = []
        for _ in range(bench.REPS):
            sync(device)
            start = time.perf_counter()
            for _ in range(PASS_STEPS):
                call()
            sync(device)
            passes.append((time.perf_counter() - start) / PASS_STEPS)
    return passes


def decision_cost(model, variant, arch, vocab_size, device):
    """Seconds per decision (a batch of 64) and operations per text, at 10% and 100%."""
    max_len = arch["max_len"]
    tokens = torch.randint(2, vocab_size, (bench.BATCH, max_len), device=device)
    out = {}
    for fraction in (FRACTIONS[0], FRACTIONS[-1]):
        length = prefix_length(max_len, fraction)
        prefix = tokens[:, :length]
        if registry.get(variant).family == "rnn":
            cache = None
            with torch.no_grad():
                for t in range(length - 1):
                    _, cache = model.stream_step(prefix[:, t], cache)
            passes = _time_call(lambda: model.stream_step(prefix[:, -1], cache), device)
            ops = sum(op.ops_per_step for op in energy.recurrent_layer_ops(
                d=arch["embed_dim"], layers=arch["num_layers"], spiking=variant == "spiking"))
        else:
            pad = torch.zeros_like(prefix, dtype=torch.bool)
            passes = _time_call(lambda: model(prefix, pad), device)
            ops = energy.transformer_encoder_ops(length, arch["embed_dim"], arch["ffn_dim"],
                                                 arch["num_layers"])
        out[str(fraction)] = {"tokens": length, "seconds": passes, "operations": ops}
    return out


def _recurrent_tag(a):
    """Rule P2's tuned runs if both modes have every seed, otherwise the original runs."""
    names = [v for v in VARIANTS if registry.get(v).family == "rnn"]
    complete = a.tuned_tag and all(
        lowdata_test._find_run_dir(a.results_base, v, a.per_class, seed, a.tuned_tag)
        for v in names for seed in a.seeds)
    return a.tuned_tag if complete else a.run_tag


def streaming(a, device):
    runs, recurrent_tag = [], _recurrent_tag(a)
    for seed in a.seeds:
        for variant in VARIANTS:
            tag = recurrent_tag if registry.get(variant).family == "rnn" else a.run_tag
            run_dir = lowdata_test._find_run_dir(a.results_base, variant, a.per_class, seed, tag)
            if run_dir is None:
                sys.exit(f"no finished {variant} run for seed {seed} in {a.results_base}")
            model, cfg, sha = lowdata_test.load_run(run_dir, a.data_dir, device)
            dataset = lowdata_test.load_dataset(a.data_dir, "test", lowdata_test.run_max_len(cfg))
            accuracy = {}
            for fraction in FRACTIONS:
                predicted, labels = lowdata_test.predict(model, PrefixDataset(dataset, fraction), device)
                accuracy[str(fraction)] = float((predicted == labels).mean())
            runs.append({"variant": variant, "seed": seed, "ckpt_sha256": sha,
                         "train_device_name": cfg.get("device_name"), "accuracy": accuracy,
                         "cost": decision_cost(model, variant, cfg["arch"], cfg["vocab_size"], device)})
            print(f"  {variant} seed={seed}: {accuracy}", flush=True)
    return {"per_class": a.per_class, "recurrent_tag": recurrent_tag, "runs": runs}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["scaling", "streaming"])
    ap.add_argument("--output", required=True)
    ap.add_argument("--lengths", nargs="+", type=int, default=list(LENGTHS))
    ap.add_argument("--batch_size", type=int, default=SCALING_BATCH, help="scaling only")
    ap.add_argument("--embed_dim", type=int, default=256, help="scaling only")
    ap.add_argument("--num_layers", type=int, default=4, help="scaling only")
    ap.add_argument("--results_base")
    ap.add_argument("--data_dir")
    ap.add_argument("--per_class", type=int, default=25)
    ap.add_argument("--seeds", nargs="+", type=int, default=[27, 28, 29])
    ap.add_argument("--run_tag", default="p2")
    ap.add_argument("--tuned_tag", default=None,
                    help="streaming only: use these recurrent runs instead once they are complete")
    add_device_arg(ap)
    a = ap.parse_args()
    if a.kind == "streaming" and not (a.results_base and a.data_dir):
        ap.error("streaming needs --results_base and --data_dir")
    device = get_device(a.device)
    result = {"scaling": scaling, "streaming": streaming}[a.kind](a, device)
    os.makedirs(os.path.dirname(a.output) or ".", exist_ok=True)
    with ckpt.atomic_open(a.output) as f:
        json.dump({**result, "device_name": gpu_name(device) or "cpu",
                   "run_info": collect_run_info(device)}, f, indent=2)
    print(f"Saved to {a.output}")


if __name__ == "__main__":
    main()
