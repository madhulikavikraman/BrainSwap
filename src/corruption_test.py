"""
H3 test scoring: the H1 checkpoints on damaged test text. Nothing is retrained.

    python src/corruption_test.py --results_base results/lowdata-20ng/ --data_dir data/20ng/ \\
        --output results/stage5/corruption-20ng.json

Damage is applied to the (at most 128) tokens the models see. The random numbers depend only
on the seed, the kind of damage and the example, so every model sees the same damaged text,
and a higher level always damages the same words plus more:
  dropout   each word removed with probability p (at least one word is kept)
  typos     each word gets one random edit with probability p (substitute, delete, insert, swap)
  truncate  only the first ceil((1 - p) * L) of L tokens are kept
"""
import argparse
import json
import math
import os
import random
import string
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ckpt  # noqa: E402
import lowdata_test  # noqa: E402
import memory_diagnostics  # noqa: E402
import registry  # noqa: E402
from data_pipeline import MAX_LEN, PAD_ID, UNK_ID, load_split, load_vocab, tokenize  # noqa: E402
from device import add_device_arg, get_device  # noqa: E402
from lowdata_controls import extract_embeddings  # noqa: E402

SEED = 544
KINDS = ("dropout", "typos", "truncate")
LEVELS = (0.0, 0.1, 0.3, 0.6)
VARIANTS = ("baseline", "baseline_wide", "hmem")
_EDITS = ("substitute", "delete", "insert", "swap")


def _edit(word, kind, position, letter):
    i = int(position * len(word))
    if kind == "substitute":
        return word[:i] + letter + word[i + 1:]
    if kind == "insert":
        return word[:i] + letter + word[i:]
    if len(word) < 2:              # deleting or swapping would change nothing or empty it
        return letter
    if kind == "delete":
        return word[:i] + word[i + 1:]
    i = min(i, len(word) - 2)
    return word[:i] + word[i + 1] + word[i] + word[i + 2:]


def damage(words, kind, level, index):
    """Return a damaged copy of one text's tokens."""
    if not words or level == 0:
        return list(words)
    if kind == "truncate":
        # rounding first keeps (1 - 0.1) * 10 at 9, not 10
        return list(words[:max(1, math.ceil(round((1 - level) * len(words), 9)))])
    rng = random.Random(f"{SEED}-{kind}-{index}")
    if kind == "dropout":
        draws = [rng.random() for _ in words]
        kept = [w for w, u in zip(words, draws) if u >= level]
        return kept or [words[max(range(len(words)), key=draws.__getitem__)]]
    out = []
    for word in words:
        u, edit = rng.random(), rng.choice(_EDITS)
        position, letter = rng.random(), rng.choice(string.ascii_lowercase)
        out.append(_edit(word, edit, position, letter) if u < level else word)
    return out


def damaged_dataset(texts, labels, vocab, kind, level):
    rows = torch.full((len(texts), MAX_LEN), PAD_ID, dtype=torch.long)
    for i, text in enumerate(texts):
        words = damage(tokenize(text)[:MAX_LEN], kind, level, i)
        ids = [vocab.get(w, UNK_ID) for w in words] or [UNK_ID]
        rows[i, :len(ids)] = torch.tensor(ids)
    return torch.utils.data.TensorDataset(rows, rows == PAD_ID, torch.tensor(labels))


def score_run(run_dir, data_dir, datasets, device, correct):
    """Scores one run; adds each test example's 1/0 score to `correct`."""
    model, cfg, sha = lowdata_test.load_run(run_dir, data_dir, device)
    has_memory = registry.get(cfg["variant"]).needs_memory
    cells = {}
    for (kind, level), dataset in datasets.items():
        if has_memory:
            z, labels = extract_embeddings(model, dataset, device)
            predicted = memory_diagnostics.predict_embeddings(model, z, device)
            weights = memory_diagnostics.retrieval_weights(model, z, device)
            top_label = model.hmem.mem_labels[weights.argmax(-1)]
            cell = {"top_label_is_true": (top_label == labels).float().mean().item()}
        else:
            predicted, labels = map(torch.from_numpy, lowdata_test.predict(model, dataset, device))
            cell = {}
        hits = predicted == labels
        cell["acc"] = hits.float().mean().item()
        correct[f"{os.path.basename(run_dir)}/{kind}/{level}"] = hits.numpy()
        cells[f"{kind}/{level}"] = cell
    return {"ckpt_sha256": sha, "device_name": cfg.get("device_name"), "cells": cells}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_base", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[27, 28, 29])
    ap.add_argument("--per_class_sizes", nargs="+", type=int, default=[10, 25])
    ap.add_argument("--run_tag", default="p2")
    ap.add_argument("--output", required=True)
    add_device_arg(ap)
    a = ap.parse_args()
    device, vocab = get_device(a.device), load_vocab(a.data_dir)
    texts, labels, _ = load_split(a.data_dir, "test")
    datasets = {(kind, level): damaged_dataset(texts, labels, vocab, kind, level)
                for kind in KINDS for level in LEVELS}
    runs, correct = [], {}
    for per_class in a.per_class_sizes:
        for seed in a.seeds:
            for variant in VARIANTS:
                run_dir = lowdata_test._find_run_dir(a.results_base, variant, per_class, seed, a.run_tag)
                if run_dir is None:
                    sys.exit(f"no finished {variant} run for n={per_class}, seed {seed}")
                runs.append({"variant": variant, "per_class": per_class, "seed": seed,
                             "run": os.path.basename(run_dir),
                             **score_run(run_dir, a.data_dir, datasets, device, correct)})
                print(f"  {variant} n={per_class} seed={seed}: done", flush=True)
    os.makedirs(os.path.dirname(a.output) or ".", exist_ok=True)
    correct = {key.replace("/", "|"): hits for key, hits in correct.items()}
    np.savez_compressed(os.path.splitext(a.output)[0] + "_correct.npz", **correct)
    with ckpt.atomic_open(a.output) as f:
        json.dump({"split": "test", "kinds": KINDS, "levels": LEVELS, "runs": runs}, f, indent=2)
    print(f"Saved to {a.output}")


if __name__ == "__main__":
    main()
