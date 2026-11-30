"""
Test-set evaluation for Track B generation models.

Computes:
  - test perplexity (all tokens)
  - test perplexity excluding unk targets
  - unk rate in greedy decodes from the first 50 val articles
  - loss by position in the text, and loss per test article (for the bootstrap)

Usage:
    python src/generation_test.py \\
        --results_base results/ --data_dir data/ \\
        --seeds 27 28 29

Output: results/generation-test-results.json
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
import ckpt as CK
import energy
from data_pipeline import NewsgroupDataset, load_split, load_vocab, load_config
from generation_models import RetrievalDecoder
from model import count_params
from train_generation import VAL_BATCH_SIZE, perplexity

PAD_ID = 0
UNK_ID = 1
DECODE_SAMPLES = 50
DECODE_LEN = 64


def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_run_dirs(results_base, variant_prefix, seed, run_tag=None):
    pattern = os.path.join(results_base, f"gen-{variant_prefix}-seed{seed}-{run_tag or '*'}")
    return sorted(glob.glob(pattern))


@torch.no_grad()
def loss_details(model, loader, device, **kwargs):
    """Summed loss and token count for each position, and for each text."""
    model.eval()
    position_nll, position_n, text_nll, text_n = 0.0, 0, [], []
    for tokens, _, _ in loader:
        tokens = tokens.to(device)
        target = tokens[:, 1:]
        logits = model(tokens[:, :-1], **kwargs)
        nll = F.cross_entropy(logits.transpose(1, 2), target, ignore_index=PAD_ID,
                              reduction="none").cpu().double()
        valid = (target != PAD_ID).cpu()
        position_nll = position_nll + nll.sum(0)
        position_n = position_n + valid.sum(0)
        text_nll.append(nll.sum(1))
        text_n.append(valid.sum(1))
    return {"position_nll": position_nll.numpy(), "position_n": position_n.numpy(),
            "text_nll": torch.cat(text_nll).numpy(), "text_n": torch.cat(text_n).numpy()}


def compute_perplexity(model, loader, device):
    model.eval()
    total_nll = total_toks = 0
    nonunk_nll = nonunk_toks = 0
    crit = nn.CrossEntropyLoss(ignore_index=PAD_ID, reduction="sum")
    with torch.no_grad():
        for tokens, _, _ in loader:
            tokens = tokens.to(device)
            inp, tgt = tokens[:, :-1], tokens[:, 1:]
            logits = model(inp)
            B, Tm, V = logits.shape
            flat_l = logits.reshape(-1, V)
            flat_t = tgt.reshape(-1)
            nll = crit(flat_l, flat_t)
            total_nll += nll.item()
            total_toks += (flat_t != PAD_ID).sum().item()

            nu_mask = (flat_t != UNK_ID) & (flat_t != PAD_ID)
            if nu_mask.any():
                nonunk_nll += F.cross_entropy(
                    flat_l[nu_mask], flat_t[nu_mask], reduction="sum"
                ).item()
                nonunk_toks += nu_mask.sum().item()

    ppl = perplexity(total_nll, total_toks)
    nu_ppl = perplexity(nonunk_nll, nonunk_toks)
    return ppl, nu_ppl


def greedy_unk_rate(model, tokens_prefix, device, steps=DECODE_LEN):
    """Generate greedily from a prefix; return fraction of unk tokens generated."""
    model.eval()
    inp = tokens_prefix.to(device)    # (N, T)
    unk_count = total = 0
    with torch.no_grad():
        for _ in range(steps):
            logits = model(inp)                            # (N, T+i, V)
            next_tok = logits[:, -1, :].argmax(-1, keepdim=True)  # (N, 1)
            unk_count += (next_tok == UNK_ID).sum().item()
            total += next_tok.numel()
            inp = torch.cat([inp, next_tok], dim=1)
    return unk_count / max(total, 1)


def load_model_from_dir(run_dir, vocab_size, device):
    cfg_path = os.path.join(run_dir, "run_config.json")
    with open(cfg_path) as f:
        cfg = json.load(f)
    import registry as R
    if cfg.get("recurrent"):
        model = R.build(cfg["variant"], vocab_size=vocab_size,
                        **{k: cfg[k] for k in R.RNN_ARCH_KEYS}).to(device)
    else:
        model = _build_retrieval_decoder(cfg, vocab_size).to(device)
    ckpt_path = os.path.join(run_dir, "best.pt")
    summ_path = os.path.join(run_dir, "summary.json")
    want = json.load(open(summ_path)).get("best_pt_sha256") if os.path.exists(summ_path) else None
    if want and sha256_file(ckpt_path) != want:
        raise RuntimeError(f"{ckpt_path}: SHA-256 does not match summary.json; refusing to load")
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    return model, ckpt_path


def _build_retrieval_decoder(cfg, vocab_size):
    return RetrievalDecoder(
        vocab_size=vocab_size,
        embed_dim=cfg.get("embed_dim", 256),
        num_heads=cfg.get("num_heads", 4),
        num_layers=cfg.get("num_layers", 4),
        ffn_dim=cfg.get("ffn_dim", 1024),
        max_len=cfg.get("max_len", 128),
        dropout=cfg.get("dropout", 0.1),
        bank_size=cfg.get("bank_size", 0),
        learn_beta=cfg.get("learn_beta", False),
        steps=cfg.get("steps", 1),
        force_hopfield=cfg.get("force_hopfield", False),
        hopfield_init=cfg.get("hopfield_init", "xavier"),
    )


def evaluate_seed(seed, results_base, data_dir, device, variants=None, run_tag=None,
                  details_dir=None):
    vocab = load_vocab(data_dir)
    dcfg = load_config(data_dir)
    vocab_size = len(vocab)

    test_texts, _, _ = load_split(data_dir, "test")
    val_texts, _, _ = load_split(data_dir, "val")
    dummy_lbl = [0] * len(test_texts)    # per-text, not reused across splits
    dummy_val_lbl = [0] * len(val_texts)

    test_ds = NewsgroupDataset(test_texts, dummy_lbl, vocab)
    val_ds = NewsgroupDataset(val_texts, dummy_val_lbl, vocab)
    test_loader = DataLoader(test_ds, batch_size=VAL_BATCH_SIZE, shuffle=False, num_workers=2)

    # Prefix for greedy decode: first DECODE_SAMPLES val articles, first 16 tokens
    val_prefixes = torch.stack([val_ds[i][0][:16] for i in range(
        min(DECODE_SAMPLES, len(val_ds))
    )])

    import registry as R
    VARIANT_PREFIXES = variants or R.names("gen") + R.names("rnn")
    results = {}
    for vpfx in VARIANT_PREFIXES:
        dirs = [d for d in _find_run_dirs(results_base, vpfx, seed, run_tag)
                if os.path.exists(os.path.join(d, "summary.json"))]   # finished runs only
        if not dirs:
            continue
        run_dir = dirs[-1]
        model, ckpt = load_model_from_dir(run_dir, vocab_size, device)
        ppl, nu_ppl = compute_perplexity(model, test_loader, device)
        unk_rate = greedy_unk_rate(model, val_prefixes, device)
        kwargs = {"meter": energy.FiringRateMeter()} if R.get(vpfx).family == "rnn" else {}
        if details_dir:
            os.makedirs(details_dir, exist_ok=True)
            np.savez_compressed(os.path.join(details_dir, os.path.basename(run_dir) + ".npz"),
                                **loss_details(model, test_loader, device, **kwargs))
        rates = {"activity_rates": kwargs["meter"].rates()} if kwargs else {}
        results[vpfx] = {
            **rates,
            "device_name": json.load(open(os.path.join(run_dir, "run_config.json")))
            .get("device_name"),
            "test_ppl": ppl,
            "test_nonunk_ppl": nu_ppl,
            "greedy_unk_rate": unk_rate,
            "n_params": count_params(model),
            "ckpt_sha256": sha256_file(ckpt),
            "run_dir": run_dir,
        }
        print(f"  seed={seed} {vpfx:20s}: ppl={ppl:.2f} nu_ppl={nu_ppl:.2f} "
              f"unk_rate={unk_rate:.3f}")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_base", default="results/")
    ap.add_argument("--data_dir", default="data/")
    ap.add_argument("--seeds", nargs="+", type=int, default=[27, 28, 29])
    ap.add_argument("--output", default="results/generation-test-20ng.json")
    ap.add_argument("--variants", nargs="*", default=None)
    ap.add_argument("--run_tag", default=None, help="only score run folders ending in -<tag>")
    from device import add_device_arg
    add_device_arg(ap)
    args = ap.parse_args()

    from device import get_device
    device = get_device(args.device)
    details_dir = os.path.splitext(args.output)[0] + "_details"

    all_results = {}
    for seed in args.seeds:
        all_results[seed] = evaluate_seed(
            seed, args.results_base, args.data_dir, device, args.variants, args.run_tag,
            details_dir)

    # Aggregate across seeds
    variants = set(v for r in all_results.values() for v in r)
    summary = {}
    for v in sorted(variants):
        ppls = [all_results[s][v]["test_ppl"] for s in args.seeds if v in all_results[s]]
        nu_ppls = [all_results[s][v]["test_nonunk_ppl"] for s in args.seeds if v in all_results[s]]
        unks = [all_results[s][v]["greedy_unk_rate"] for s in args.seeds if v in all_results[s]]
        if ppls:
            summary[v] = {
                "per_seed_ppl": ppls,
                "mean_ppl": float(np.mean(ppls)),
                "std_ppl": float(np.std(ppls, ddof=1)) if len(ppls) > 1 else 0.0,
                "mean_nonunk_ppl": float(np.mean(nu_ppls)),
                "mean_greedy_unk_rate": float(np.mean(unks)),
            }

    # Paired differences vs the transformer (attn), perplexity, over common seeds
    import metrics as M
    import registry as R
    for v in summary:
        summary[v]["plain_name"] = R.plain(v)
        if v != "attn" and "attn" in summary:
            a = {s: all_results[s][v]["test_ppl"] for s in args.seeds if v in all_results[s]}
            b = {s: all_results[s]["attn"]["test_ppl"] for s in args.seeds if "attn" in all_results[s]}
            if set(a) & set(b):
                summary[v]["vs_attn"] = M.paired_compare(a, b)
    output = {"per_seed": all_results, "summary": summary, "split": "test"}
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with CK.atomic_open(args.output) as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved to {args.output}")
    print(f"\nSummary:")
    for v, s in summary.items():
        print(f"  {v:25s}: ppl={s['mean_ppl']:.2f}±{s['std_ppl']:.2f} "
              f"nu_ppl={s['mean_nonunk_ppl']:.2f} "
              f"unk_rate={s['mean_greedy_unk_rate']:.3f}")


if __name__ == "__main__":
    main()
