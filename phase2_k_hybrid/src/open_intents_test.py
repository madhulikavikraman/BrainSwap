"""
H2 test scoring: recognise the 27 unseen Banking77 intents from 1, 5 or 10 examples each.

    python src/open_intents_test.py --results_base results/lowdata-banking77-seen/ \\
        --seen_dir data/banking77-seen/ --full_dir data/banking77/ \\
        --output results/stage5/open-intents.json

Inputs are the transformer and hmem_open, both trained on the 50 seen intents only. Every
method gets the same examples and is scored on the full test set with all 77 answers possible:
  baseline    no change; it has no output for unseen intents, so it gets 0% on them
  hmem_open   the new examples are written into memory; no weights change
  knn         nearest neighbours on frozen transformer features (k picked on validation)
  prototype   class averages on the same features
  finetune_k  output layer extended to 77, then 100 steps on new + seen examples
"""
import argparse
import copy
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ckpt  # noqa: E402
import lowdata_controls  # noqa: E402
import lowdata_test  # noqa: E402
import memory_diagnostics  # noqa: E402
import metrics  # noqa: E402
import open_intents  # noqa: E402
import text_data  # noqa: E402
from data_pipeline import load_config, load_split, load_vocab  # noqa: E402
from device import add_device_arg, get_device  # noqa: E402
from train_lowdata import _accumulate, labeled_subset, refresh_memory  # noqa: E402

FINETUNE_STEPS = 100
FINETUNE_LR = 3e-4
FINETUNE_MICRO_BATCH = 64


def draw_new_examples(texts, labels, unseen, seed):
    """Nested draws: {shots: (texts, labels)} for the unseen classes."""
    rng = random.Random(seed)
    order = {}
    for c in unseen:
        order[c] = [i for i, label in enumerate(labels) if label == c]
        rng.shuffle(order[c])
    return {k: ([texts[i] for c in unseen for i in order[c][:k]],
                [c for c in unseen for _ in order[c][:k]]) for k in open_intents.SHOTS}


def score(predicted, labels, unseen):
    predicted, labels = np.asarray(predicted), np.asarray(labels)
    is_unseen = np.isin(labels, unseen)
    seen_acc = metrics.accuracy(labels[~is_unseen], predicted[~is_unseen])
    unseen_acc = metrics.accuracy(labels[is_unseen], predicted[is_unseen])
    return {"seen_acc": seen_acc, "unseen_acc": unseen_acc,
            "harmonic_mean": open_intents.harmonic_mean(seen_acc, unseen_acc),
            "acc": metrics.accuracy(labels, predicted),
            "macro_f1": metrics.macro_f1(labels, predicted, num_classes=int(labels.max()) + 1)}


def finetune(model, seen_classes, num_classes, new_ds, seen_ds, device, seed, steps=FINETUNE_STEPS):
    """Copy the transformer, add outputs for the new classes and train briefly."""
    model = copy.deepcopy(model)
    torch.manual_seed(seed)
    old = model.encoder.head
    head = nn.Linear(old.in_features, num_classes).to(device)
    nn.init.normal_(head.weight, 0.0, 0.02)
    nn.init.zeros_(head.bias)
    with torch.no_grad():
        head.weight[seen_classes] = old.weight
        head.bias[seen_classes] = old.bias
    model.encoder.head = head
    optimizer = torch.optim.AdamW(model.parameters(), lr=FINETUNE_LR, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()
    new = [torch.stack(x) for x in zip(*new_ds)]
    seen = [torch.stack(x) for x in zip(*seen_ds)]
    rng = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(steps):
        rows = torch.randperm(len(seen_ds), generator=rng)[:len(new_ds)]
        batch = [torch.cat([a, b[rows]]).to(device) for a, b in zip(new, seen)]
        optimizer.zero_grad()
        _accumulate(model, criterion, *batch, FINETUNE_MICRO_BATCH)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    return model.eval()


def retrieval_ranks(weights, memory_labels, labels, unseen):
    """For unseen-intent queries: where do the new examples appear in the ranking?"""
    unseen_ids = torch.tensor(unseen)
    rows = torch.isin(labels, unseen_ids)
    weights, labels = weights[rows], labels[rows]
    any_rank = open_intents.first_unseen_rank(weights, torch.isin(memory_labels, unseen_ids))
    own = memory_labels.unsqueeze(0) == labels.unsqueeze(1)
    best_own = weights.masked_fill(~own, -1.0).max(1).values
    own_rank = (weights > best_own.unsqueeze(1)).sum(1) + 1
    return {f"{name}_{stat}": value
            for name, rank in (("any_new_example", any_rank), ("own_class", own_rank))
            for stat, value in (("top1", (rank == 1).float().mean().item()),
                                ("median_rank", rank.float().median().item()))}


def _run_dir(a, variant, seed):
    run_dir = lowdata_test._find_run_dir(a.results_base, variant, a.per_class, seed, a.run_tag)
    if run_dir is None:
        sys.exit(f"no finished {variant} run for seed {seed} in {a.results_base}")
    return run_dir


def evaluate_seed(a, seed, device, predictions):
    vocab = load_vocab(a.full_dir)
    full_cfg, seen_cfg = load_config(a.full_dir), load_config(a.seen_dir)
    seen, unseen = seen_cfg["seen_classes"], seen_cfg["unseen_classes"]
    num_classes = full_cfg["num_classes"]
    baseline, base_cfg, base_sha = lowdata_test.load_run(_run_dir(a, "baseline", seed), a.seen_dir, device)
    memory, mem_cfg, mem_sha = lowdata_test.load_run(_run_dir(a, "hmem_open", seed), a.seen_dir, device)
    memory.hmem.num_labels = num_classes

    def dataset(texts, labels):
        return text_data.make_dataset(texts, labels, vocab, full_cfg)

    seen_texts, seen_labels = labeled_subset(*load_split(a.seen_dir, "train"), a.per_class, seed)
    seen_labels = [seen[c] for c in seen_labels]
    new = draw_new_examples(*load_split(a.full_dir, "train")[:2], unseen, seed)
    test_ds = lowdata_test.load_dataset(a.full_dir, "test")
    val_ds = lowdata_test.load_dataset(a.full_dir, "val")
    test_z, labels = lowdata_controls.extract_embeddings(baseline, test_ds, device)
    val_z, val_labels = lowdata_controls.extract_embeddings(baseline, val_ds, device)
    memory_test_z, _ = lowdata_controls.extract_embeddings(memory, test_ds, device)

    out = {"devices": sorted({base_cfg["device_name"], mem_cfg["device_name"]}),
           "ckpt_sha256": {"baseline": base_sha, "hmem_open": mem_sha}, "shots": {}}
    seen_lookup = torch.tensor(seen)
    base_pred = seen_lookup[lowdata_test.predict(baseline, test_ds, device)[0]]
    for shots, (new_texts, new_labels) in new.items():
        stored = dataset(seen_texts + new_texts, seen_labels + new_labels)
        stored_z, stored_labels = lowdata_controls.extract_embeddings(baseline, stored, device)
        k, _ = lowdata_controls.pick(lowdata_controls.K_OPTIONS, lambda option: score(
            lowdata_controls.knn_predict(stored_z, stored_labels, val_z, num_classes, option),
            val_labels, unseen)["harmonic_mean"])
        refresh_memory(memory, stored, device)
        weights = memory_diagnostics.retrieval_weights(memory, memory_test_z, device)
        tuned = finetune(baseline, seen, num_classes, dataset(new_texts, new_labels),
                         dataset(seen_texts, seen_labels), device, seed, a.finetune_steps)
        predicted = {
            "baseline": base_pred,
            "hmem_open": memory_diagnostics.predict_embeddings(memory, memory_test_z, device),
            "knn": lowdata_controls.knn_predict(stored_z, stored_labels, test_z, num_classes, k),
            "prototype": open_intents.prototype_predict(stored_z, stored_labels, test_z),
            "finetune_k": lowdata_test.predict(tuned, test_ds, device)[0],
        }
        out["shots"][shots] = {
            "scores": {name: score(p, labels, unseen) for name, p in predicted.items()},
            "knn_k": k,
            "ranks": retrieval_ranks(weights, stored_labels, labels, unseen),
            "changes": memory_diagnostics.memory_changes(memory, memory_test_z, labels, device),
        }
        for name, p in predicted.items():
            predictions[f"{name}__k{shots}__seed{seed}"] = np.asarray(p)
        print(f"  seed {seed}, {shots} new examples per class: " + ", ".join(
            f"{n} {s['unseen_acc']:.3f}" for n, s in out["shots"][shots]["scores"].items()), flush=True)
    predictions["labels"] = labels.numpy()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_base", required=True)
    ap.add_argument("--seen_dir", required=True)
    ap.add_argument("--full_dir", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[27, 28, 29])
    ap.add_argument("--per_class", type=int, default=25)
    ap.add_argument("--run_tag", default="p2")
    ap.add_argument("--finetune_steps", type=int, default=FINETUNE_STEPS)
    ap.add_argument("--output", required=True)
    add_device_arg(ap)
    a = ap.parse_args()
    device, predictions = get_device(a.device), {}
    per_seed = {seed: evaluate_seed(a, seed, device, predictions) for seed in a.seeds}
    os.makedirs(os.path.dirname(a.output) or ".", exist_ok=True)
    np.savez_compressed(os.path.splitext(a.output)[0] + "_preds.npz", **predictions)
    with ckpt.atomic_open(a.output) as f:
        json.dump({"split": "test", "unseen_classes": load_config(a.seen_dir)["unseen_classes"],
                   "per_seed": per_seed}, f, indent=2)
    print(f"Saved to {a.output}")


if __name__ == "__main__":
    main()
