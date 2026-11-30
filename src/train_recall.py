"""
H4: key-value recall. A text lists N key-value pairs, then asks for some of the keys.

    python src/train_recall.py --variant bank64 --seed 27 --results_base results/recall/

Layout: k1 v1 ... kN vN, then q1 a1 ... qQ aQ, where Q = min(N, 16). The model predicts each
answer from the question before it, and only those positions count. Keys and values use
separate token ranges, and pairings are random in every text. Each training batch uses one N
from {4, 16, 64, 256}, in rotation, so one model is scored at every N.

Batches depend only on (seed, step), so a resumed run sees exactly the same data. The
checkpoint with the best mean validation accuracy over N is scored once on the test texts.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ckpt  # noqa: E402
import registry  # noqa: E402
from device import add_device_arg, get_device  # noqa: E402
from model import count_params  # noqa: E402
from runinfo import collect_run_info, log_header  # noqa: E402
from train_lowdata import sha256_file  # noqa: E402

PAIR_COUNTS = (4, 16, 64, 256)
MAX_QUESTIONS = 16
VARIANTS = ("attn", "bank64", "bank64+steps2")
MATCH_TARGET = "bank64"
NUM_KEYS = NUM_VALUES = 512
FIRST_KEY = 2
FIRST_VALUE = FIRST_KEY + NUM_KEYS
VOCAB_SIZE = FIRST_VALUE + NUM_VALUES
MAX_LEN = 2 * max(PAIR_COUNTS) + 2 * MAX_QUESTIONS
VAL_SEED, TEST_SEED = 544, 545
_SEED_STRIDE = 1_000_003
MICRO_BATCH = 32   # fits an 8 GB GPU


def make_batch(n_texts, n_pairs, generator):
    """Return (tokens, answer positions mask), both (n_texts, length)."""
    questions = min(n_pairs, MAX_QUESTIONS)
    keys = torch.rand(n_texts, NUM_KEYS, generator=generator).argsort(1)[:, :n_pairs] + FIRST_KEY
    values = torch.randint(FIRST_VALUE, VOCAB_SIZE, (n_texts, n_pairs), generator=generator)
    asked = torch.rand(n_texts, n_pairs, generator=generator).argsort(1)[:, :questions]
    pairs = torch.stack([keys, values], dim=2).flatten(1)
    answers = torch.stack([keys.gather(1, asked), values.gather(1, asked)], dim=2).flatten(1)
    tokens = torch.cat([pairs, answers], dim=1)
    is_answer = torch.zeros_like(tokens, dtype=torch.bool)
    is_answer[:, 2 * n_pairs + 1::2] = True
    return tokens, is_answer


def build_model(variant, **arch):
    """The transformer gets a wider feed-forward layer to match the slot models' size."""
    if variant == "attn":
        arch["ffn_dim"] = registry.matched_ffn_dim(
            VOCAB_SIZE, None, target=MATCH_TARGET, base="attn", **arch)
    return registry.build(variant, vocab_size=VOCAB_SIZE, **arch), arch


def _answer_logits(model, tokens, is_answer):
    return model(tokens[:, :-1])[is_answer[:, 1:]], tokens[:, 1:][is_answer[:, 1:]]


def backward(model, tokens, is_answer):
    """Backward in small pieces; every text has the same number of answers."""
    total = 0.0
    for tok, mask in zip(tokens.split(MICRO_BATCH), is_answer.split(MICRO_BATCH)):
        loss = F.cross_entropy(*_answer_logits(model, tok, mask)) * (len(tok) / len(tokens))
        loss.backward()
        total += loss.item()
    return total


@torch.no_grad()
def evaluate(model, seed, n_texts, device):
    """Each text's accuracy at each N on a fixed synthetic set: {"N": array}."""
    model.eval()
    out = {}
    for n_pairs in PAIR_COUNTS:
        generator = torch.Generator().manual_seed(seed * _SEED_STRIDE + n_pairs)
        hits = []
        tokens, is_answer = make_batch(n_texts, n_pairs, generator)
        for tok, mask in zip(tokens.split(MICRO_BATCH), is_answer.split(MICRO_BATCH)):
            logits, target = _answer_logits(model, tok.to(device), mask.to(device))
            hits.append((logits.argmax(-1) == target).view(len(tok), -1).float().mean(1).cpu())
        out[str(n_pairs)] = torch.cat(hits).numpy()
    return out


def _means(per_text):
    return {n: float(x.mean()) for n, x in per_text.items()}


def train(a):
    run_dir = os.path.join(a.results_base, f"recall-{a.variant}-seed{a.seed}-{a.run_tag}")
    os.makedirs(run_dir, exist_ok=True)
    if ckpt.is_complete(run_dir):
        print(f"already complete: {run_dir}")
        return
    device = get_device(a.device)
    info = collect_run_info(device)
    log_header(info)
    torch.manual_seed(a.seed)
    model, arch = build_model(a.variant, embed_dim=a.embed_dim, num_heads=a.num_heads,
                              num_layers=a.num_layers, ffn_dim=a.ffn_dim, max_len=MAX_LEN,
                              dropout=a.dropout)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    config = {"variant": a.variant, "seed": a.seed, "arch": arch, "n_params": count_params(model),
              "max_steps": a.max_steps, "eval_every": a.eval_every, "batch_size": a.batch_size,
              "micro_batch": MICRO_BATCH,
              "lr": a.lr, "eval_texts": a.eval_texts, "device_name": info["gpu_name"] or "cpu",
              "run_info": info}
    config_path = os.path.join(run_dir, "run_config.json")
    metrics_path = os.path.join(run_dir, "metrics.jsonl")
    state = {"step": 0, "best": -1.0, "best_step": 0, "resumes": 0}
    saved = ckpt.load(run_dir) if a.resume else None
    if saved is not None:
        with open(config_path) as f:
            old = json.load(f)
        if old["device_name"] != config["device_name"]:
            raise RuntimeError(f"refusing to resume on {config['device_name']}: run started on "
                               f"{old['device_name']} (never mix hardware within a run)")
        config = {**old, "resumed": old.get("resumed", []) + [info]}
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        state.update(saved["state"])
        state["resumes"] += 1
        ckpt.set_rng_state(saved["rng"])
        ckpt.truncate_metrics(metrics_path, "step", state["step"])
        print(f"  resumed at step {state['step']}")
    elif os.path.exists(metrics_path):
        os.remove(metrics_path)
    with ckpt.atomic_open(config_path) as f:
        json.dump(config, f, indent=2)

    best_path = os.path.join(run_dir, "best.pt")
    for step in range(state["step"] + 1, a.max_steps + 1):
        model.train()
        generator = torch.Generator().manual_seed(a.seed * _SEED_STRIDE + step)
        tokens, is_answer = make_batch(a.batch_size, PAIR_COUNTS[step % len(PAIR_COUNTS)], generator)
        optimizer.zero_grad()
        loss = backward(model, tokens.to(device), is_answer.to(device))
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % a.eval_every and step != a.max_steps:
            continue
        val = _means(evaluate(model, VAL_SEED, a.eval_texts, device))
        mean = sum(val.values()) / len(val)
        print(f"  step {step:5d} | loss {loss:.4f} | val {val}", flush=True)
        with open(metrics_path, "a") as f:
            f.write(json.dumps({"step": step, "loss": loss, "val_acc": mean,
                                "val_by_pairs": val}) + "\n")
        if mean > state["best"]:
            state.update(best=mean, best_step=step)
            ckpt.atomic_save(model.state_dict(), best_path)
        state["step"] = step
        ckpt.save(run_dir, model=model.state_dict(), optimizer=optimizer.state_dict(), state=state)
        if a.stop_after_steps is not None and a.stop_after_steps <= step < a.max_steps:
            print(f"  stopping at step {step} (--stop_after_steps); resume with --resume")
            return

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    test = evaluate(model, TEST_SEED, a.eval_texts, device)
    np.savez_compressed(os.path.join(run_dir, "test_per_text.npz"), **test)
    with ckpt.atomic_open(os.path.join(run_dir, "summary.json")) as f:
        json.dump({"best_val_acc": state["best"], "best_step": state["best_step"],
                   "steps_trained": a.max_steps, "resumes": state["resumes"],
                   "best_pt_sha256": sha256_file(best_path), "device_name": config["device_name"],
                   "split": "test", "test_by_pairs": _means(test)}, f, indent=2)
    os.remove(os.path.join(run_dir, ckpt.CKPT_NAME))
    print(f"Done: {run_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=VARIANTS, required=True)
    ap.add_argument("--seed", type=int, default=27)
    ap.add_argument("--results_base", required=True)
    ap.add_argument("--run_tag", default="local")
    ap.add_argument("--max_steps", type=int, default=4000)
    ap.add_argument("--eval_every", type=int, default=200)
    ap.add_argument("--eval_texts", type=int, default=512, help="validation/test texts per N")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--embed_dim", type=int, default=256)
    ap.add_argument("--num_heads", type=int, default=4)
    ap.add_argument("--num_layers", type=int, default=4)
    ap.add_argument("--ffn_dim", type=int, default=1024, help="the width the transformer is matched from")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--stop_after_steps", type=int, default=None, help="simulate an interruption")
    add_device_arg(ap)
    train(ap.parse_args())


if __name__ == "__main__":
    main()
