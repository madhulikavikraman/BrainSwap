"""
What the trained memories do (H1, H2, H5): retrieval analysis, memory changes, slot usage.

    python src/memory_diagnostics.py labeled --results_base results/lowdata-banking77/ \\
        --data_dir data/banking77/ --per_class_sizes 10 25 --output results/stage3/memory-banking77.json
    python src/memory_diagnostics.py slots --results_base results/gen-20ng/ \\
        --data_dir data/20ng/ --output results/stage3/slots-20ng.json

No training. Memory changes at test time (PREDICTIONS.md, "Diagnostics"):
  zeroed    every stored vector set to 0, so each stored example gets the same weight
  shuffled  stored labels shuffled (seed 544)
  swapped   two classes' stored labels exchanged; mean over 10 fixed pairs, scored on
            the test examples of those two classes only
"""
import argparse
import json
import os
import random
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ckpt  # noqa: E402
import generation_test  # noqa: E402
import lowdata_test  # noqa: E402
import registry  # noqa: E402
from data_pipeline import PAD_ID, NewsgroupDataset, load_config, load_split, load_vocab  # noqa: E402
from device import add_device_arg, get_device  # noqa: E402
from lowdata_controls import extract_embeddings  # noqa: E402
from train_lowdata import labeled_subset  # noqa: E402

CHANGE_SEED = 544
SWAP_PAIRS = 10
WORKED_EXAMPLES = 3
TOP_RETRIEVED = 3
UNUSED_SHARE = 0.1   # below 10% of an equal share
_BATCH = 256


def _batched(function, z, device):
    with torch.no_grad():
        return torch.cat([function(part.to(device)).cpu() for part in z.split(_BATCH)])


def predict_embeddings(model, z, device):
    return _batched(lambda part: model.from_embeddings(part).argmax(-1), z, device)


def retrieval_weights(model, z, device):
    """(Q, N) weight on each stored example, averaged over heads."""
    return _batched(lambda part: model.hmem.attention(part).mean(1), z, device)


def retrieval_summary(weights, memory_labels, labels, predictions):
    top_label = memory_labels[weights.argmax(-1)]
    entropy = -(weights * weights.clamp(min=1e-12).log()).sum(-1)
    return {"top_label_is_true": (top_label == labels).float().mean().item(),
            "top_label_is_predicted": (top_label == predictions).float().mean().item(),
            "entropy_nats": entropy.mean().item(),
            "effective_items": entropy.exp().mean().item(),
            "memory_size": len(memory_labels)}


def memory_changes(model, z, labels, device):
    """Accuracy after each test-time change. The original memory is restored at the end."""
    hmem = model.hmem
    original = hmem.mem_embeddings, hmem.mem_labels, hmem.mem_indices
    emb, stored, index = original

    def predict(new_emb, new_labels, queries=z):
        hmem.set_memory(new_emb, new_labels, index)
        return predict_embeddings(model, queries, device)

    def accuracy(predicted, truth=labels):
        return (predicted == truth).float().mean().item()

    try:
        before = predict(emb, stored)
        order = torch.randperm(len(stored), generator=torch.Generator().manual_seed(CHANGE_SEED))
        out = {"unchanged": accuracy(before),
               "zeroed": accuracy(predict(torch.zeros_like(emb), stored)),
               "shuffled": accuracy(predict(emb, stored[order]))}
        rng, classes = random.Random(CHANGE_SEED), sorted(set(stored.tolist()))
        swaps = []
        for _ in range(SWAP_PAIRS):
            a, b = rng.sample(classes, 2)
            swapped = stored.clone()
            swapped[stored == a], swapped[stored == b] = b, a
            rows = (labels == a) | (labels == b)
            if not rows.any():
                continue
            truth, after = labels[rows], predict(emb, swapped, z[rows])
            other = torch.where(truth == a, b, a)
            swaps.append((accuracy(before[rows], truth), accuracy(after, truth),
                          accuracy(before[rows], other), accuracy(after, other)))
        keys = ("accuracy_before", "accuracy_after", "other_class_before", "other_class_after")
        out["swapped"] = {k: sum(v) / len(v) for k, v in zip(keys, zip(*swaps))}
        return out
    finally:
        hmem.set_memory(*original)


def _worked_examples(weights, memory_texts, memory_labels, texts, labels, predictions, classes):
    rows = random.Random(CHANGE_SEED).sample(range(len(texts)), min(WORKED_EXAMPLES, len(texts)))
    out = []
    for i in rows:
        top = weights[i].topk(min(TOP_RETRIEVED, len(memory_texts)))
        out.append({"text": texts[i][:300], "true": classes[labels[i]],
                    "predicted": classes[predictions[i]],
                    "retrieved": [{"text": memory_texts[j][:300],
                                   "label": classes[memory_labels[j]], "weight": w}
                                  for w, j in zip(top.values.tolist(), top.indices.tolist())]})
    return out


def analyse_labeled_run(run_dir, data_dir, device):
    model, cfg, sha = lowdata_test.load_run(run_dir, data_dir, device)
    classes = load_config(data_dir)["classes"]
    test_ds = lowdata_test.load_dataset(data_dir, "test", lowdata_test.run_max_len(cfg))
    z, labels = extract_embeddings(model, test_ds, device)
    predictions = predict_embeddings(model, z, device)
    weights = retrieval_weights(model, z, device)
    memory_texts, _ = labeled_subset(*load_split(data_dir, "train"), cfg["per_class"], cfg["seed"])
    return {"run_dir": run_dir, "ckpt_sha256": sha, "device_name": cfg.get("device_name"),
            "retrieval": retrieval_summary(weights, model.hmem.mem_labels, labels, predictions),
            "changes": memory_changes(model, z, labels, device),
            "examples": _worked_examples(weights, memory_texts, model.hmem.mem_labels.tolist(),
                                         load_split(data_dir, "test")[0], labels.tolist(),
                                         predictions.tolist(), classes)}


class SlotUsage:
    """Collects attention on learned slots vs the text, for every layer of a next-word model."""

    def __init__(self, model):
        self.model = model
        self.totals = [None] * len(model.layers)
        self.queries = 0
        self.valid = None
        self.hooks = []

    def __enter__(self):
        for i, layer in enumerate(self.model.layers):
            self.hooks.append(layer.attn.register_forward_pre_hook(
                lambda module, args, kwargs: (args, {**kwargs, "need_weights": True}),
                with_kwargs=True))
            self.hooks.append(layer.attn.register_forward_hook(
                lambda module, args, output, i=i: self._add(i, output[1], module.bank_size)))
        return self

    def __exit__(self, *exc):
        for hook in self.hooks:
            hook.remove()

    def _add(self, i, weights, bank_size):
        per_slot = (weights[..., -bank_size:] * self.valid.unsqueeze(-1)).sum((0, 1)).cpu().double()
        self.totals[i] = per_slot if self.totals[i] is None else self.totals[i] + per_slot

    @torch.no_grad()
    def read(self, tokens):
        self.valid = tokens != PAD_ID
        self.queries += int(self.valid.sum())
        self.model(tokens)

    def summary(self):
        out = []
        for total in self.totals:
            share = total / max(total.sum().item(), 1e-12)
            out.append({"attention_on_slots": total.sum().item() / self.queries,
                        "share_per_slot": share.tolist(),
                        "unused_slots": int((share < UNUSED_SHARE / len(share)).sum())})
        return out


def analyse_slots(run_dir, data_dir, device):
    vocab = load_vocab(data_dir)
    model, _ = generation_test.load_model_from_dir(run_dir, len(vocab), device)
    model.eval()
    texts, _, _ = load_split(data_dir, "test")
    loader = DataLoader(NewsgroupDataset(texts, [0] * len(texts), vocab),
                        batch_size=generation_test.VAL_BATCH_SIZE)
    with SlotUsage(model) as usage:
        for tokens, _, _ in loader:
            usage.read(tokens[:, :-1].to(device))
    return {"run_dir": run_dir, "layers": usage.summary()}


def _labeled(a, device):
    runs = []
    for per_class in a.per_class_sizes:
        for seed in a.seeds:
            for variant in a.variants:
                run_dir = lowdata_test._find_run_dir(a.results_base, variant, per_class, seed, a.run_tag)
                if run_dir:
                    runs.append({"variant": variant, "per_class": per_class, "seed": seed,
                                 **analyse_labeled_run(run_dir, a.data_dir, device)})
                    print(f"  {variant} n={per_class} seed={seed}: {runs[-1]['changes']}", flush=True)
    return runs


def _slots(a, device):
    runs = []
    for variant in registry.names("gen"):
        if not registry.get(variant).flags["bank_size"]:
            continue
        for seed in a.seeds:
            for run_dir in generation_test._find_run_dirs(a.results_base, variant, seed, a.run_tag):
                runs.append({"variant": variant, "seed": seed,
                             **analyse_slots(run_dir, a.data_dir, device)})
                print(f"  {variant} seed={seed}: done", flush=True)
    return runs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["labeled", "slots"])
    ap.add_argument("--results_base", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[27, 28, 29])
    ap.add_argument("--per_class_sizes", nargs="+", type=int, default=[10, 25])
    ap.add_argument("--variants", nargs="+", default=["hmem", "hpool+hmem"],
                    help="labeled only: the memory models to check")
    ap.add_argument("--run_tag", default="p2")
    ap.add_argument("--output", required=True)
    add_device_arg(ap)
    a = ap.parse_args()
    runs = {"labeled": _labeled, "slots": _slots}[a.kind](a, get_device(a.device))
    if not runs:
        sys.exit("no finished runs found")
    os.makedirs(os.path.dirname(a.output) or ".", exist_ok=True)
    with ckpt.atomic_open(a.output) as f:
        json.dump({"split": "test", "runs": runs}, f, indent=2)
    print(f"Saved to {a.output}")


if __name__ == "__main__":
    main()
