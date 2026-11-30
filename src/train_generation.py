"""
Generation (language model) training for Track B.

Trains to convergence (up to --max_epochs) with early stopping on val
perplexity (patience --patience epochs).

Usage:
    python src/train_generation.py --seed 27 --data_dir data/ \\
        --results_base results/ --bank_size 0          # attn (baseline)
    python src/train_generation.py --seed 27 --data_dir data/ \\
        --results_base results/ --bank_size 64         # bank64
    python src/train_generation.py --seed 27 --data_dir data/ \\
        --results_base results/ --bank_size 64 --learn_beta  # bank64+beta
    python src/train_generation.py --seed 27 --data_dir data/ \\
        --results_base results/ --bank_size 0 --force_hopfield  # bank0 (fixed beta)

The variant name is inferred from --bank_size / --learn_beta / --steps /
--force_hopfield / --hopfield_init. The 2x2 that separates memory from
temperature is: bank0, bank0+beta, bank64, bank64+beta (attn is the reference).
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from data_pipeline import NewsgroupDataset, load_split, load_vocab, load_config
from generation_models import RetrievalDecoder, build_decoder
import recurrent_models as RM
from model import count_params

VAL_BATCH_SIZE = 64   # fits an 8 GB GPU
HUGE_GRAD_NORM = 1e6   # PIVOTS.md rule P2


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def perplexity(total_nll, n_tokens):
    """exp(mean loss); infinite if the loss is not finite or too large."""
    mean = total_nll / max(n_tokens, 1)
    try:
        return math.exp(mean) if math.isfinite(mean) else float("inf")
    except OverflowError:
        return float("inf")


def compute_perplexity(model, loader, device, vocab_size, unk_id=1, pad_id=0):
    """Return (all_ppl, nonunk_ppl, unk_rate_in_greedy)."""
    model.eval()
    total_nll = 0.0
    total_toks = 0
    nonunk_nll = 0.0
    nonunk_toks = 0
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id, reduction="sum")

    with torch.no_grad():
        for tokens, pad_mask, _ in loader:
            tokens = tokens.to(device)              # (B, T)
            inp = tokens[:, :-1]                    # positions 1..T-1 as context
            tgt = tokens[:, 1:]                     # positions 2..T as targets
            tgt_pad = (tgt == pad_id)

            logits = model(inp)                     # (B, T-1, vocab)
            B, Tm1, V = logits.shape

            # Flat for cross-entropy
            flat_logits = logits.reshape(-1, V)
            flat_tgt = tgt.reshape(-1)

            nll = criterion(flat_logits, flat_tgt)
            valid_toks = (~tgt_pad).sum().item()
            total_nll += nll.item()
            total_toks += valid_toks

            # Non-unk targets
            non_unk_mask = (flat_tgt != unk_id) & (flat_tgt != pad_id)
            if non_unk_mask.any():
                nll_nu = nn.functional.cross_entropy(
                    flat_logits[non_unk_mask],
                    flat_tgt[non_unk_mask],
                    reduction="sum"
                )
                nonunk_nll += nll_nu.item()
                nonunk_toks += non_unk_mask.sum().item()

    ppl = perplexity(total_nll, total_toks)
    nu_ppl = perplexity(nonunk_nll, nonunk_toks)
    return ppl, nu_ppl


def _variant_name(bank_size, learn_beta, steps, force_hopfield=False,
                  hopfield_init="xavier"):
    if bank_size == 0 and not learn_beta and steps == 1 and not force_hopfield:
        return "attn"
    name = f"bank{bank_size}"
    if learn_beta:
        name += "+beta"
    if steps > 1:
        name += f"+steps{steps}"
    if hopfield_init == "mha":
        name += "+mhainit"
    return name


def train(args):
    import ckpt as CK
    from device import get_device
    from runinfo import collect_run_info, log_header

    variant = args.recurrent or _variant_name(args.bank_size, args.learn_beta, args.steps,
                            args.force_hopfield, args.hopfield_init)
    job_id = args.run_tag or os.environ.get("SLURM_JOB_ID", "local")
    run_dir = os.path.join(
        args.results_base,
        f"gen-{variant}-seed{args.seed}-{job_id}"
    )
    os.makedirs(run_dir, exist_ok=True)
    if CK.is_complete(run_dir):
        print(f"[gen-{variant}] already complete: {run_dir}")
        return run_dir
    device = get_device(args.device)
    info = collect_run_info(device)
    log_header(info)

    torch.manual_seed(args.seed)

    vocab = load_vocab(args.data_dir)
    dcfg = load_config(args.data_dir)

    train_texts, _, _ = load_split(args.data_dir, "train")
    val_texts, _, _ = load_split(args.data_dir, "val")

    # For generation: labels don't matter — we use all tokens as language model data
    train_ds = NewsgroupDataset(train_texts, [0] * len(train_texts), vocab)
    val_ds = NewsgroupDataset(val_texts, [0] * len(val_texts), vocab)

    pin = device.type == "cuda"
    g = torch.Generator(); g.manual_seed(args.seed + 3000)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=pin, generator=g
    )
    val_loader = DataLoader(val_ds, batch_size=VAL_BATCH_SIZE, shuffle=False, num_workers=args.num_workers)

    torch.manual_seed(args.seed)
    # Pass vocab_size as an attribute for build_decoder
    args.vocab_size = len(vocab)
    if args.recurrent:
        import registry as R
        for name in ("theta", "slope", "truncation"):
            if getattr(args, name) is None:
                setattr(args, name, getattr(RM, name.upper()))
        model = R.build(variant, vocab_size=len(vocab),
                        **{k: getattr(args, k) for k in R.RNN_ARCH_KEYS}).to(device)
    else:
        model = build_decoder(args).to(device)
    n_params = count_params(model)
    print(f"[gen-{variant}] seed={args.seed}, params={n_params:,}, device={device}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    criterion = nn.CrossEntropyLoss(ignore_index=0)   # ignore padding

    cfg_path = os.path.join(run_dir, "run_config.json")
    skip = {"device", "resume", "stop_after_epochs", "num_workers", "run_tag"}
    run_cfg = {**{k: v for k, v in vars(args).items() if k not in skip},
               "n_params": n_params, "variant": variant,
               "device": str(device), "job_id": job_id,
               "device_name": info["gpu_name"] or "cpu", "run_info": info}
    metrics_path = os.path.join(run_dir, "metrics.jsonl")

    st = {"epoch": 0, "best_val_ppl": float("inf"), "no_improve": 0, "resumes": 0}
    saved = CK.load(run_dir) if args.resume else None
    if saved is not None:
        old = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
        if old.get("device_name") not in (None, run_cfg["device_name"]):
            raise RuntimeError(f"refusing to resume on {run_cfg['device_name']}: run started on "
                               f"{old['device_name']} (never mix hardware within a run)")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        st.update(saved["state"])
        st["resumes"] += 1
        g.set_state(saved["loader_gen"])
        CK.set_rng_state(saved["rng"])
        CK.truncate_metrics(metrics_path, "epoch", st["epoch"])
        run_cfg = {**old, "resumed": old.get("resumed", []) + [info]}
        print(f"  resumed after epoch {st['epoch']} (best val ppl {st['best_val_ppl']:.2f})")
    elif os.path.exists(metrics_path):
        os.remove(metrics_path)
    with CK.atomic_open(cfg_path) as f:
        json.dump(run_cfg, f, indent=2)

    finished = st["no_improve"] >= args.patience   # interrupted after the stop decision
    for epoch in range(st["epoch"] + 1, args.max_epochs + 1):
        if finished:
            break
        model.train()
        grad_norms, nonfinite_losses = [], 0
        t0 = time.time()
        total_loss = 0.0
        n_batches = 0
        for tokens, pad_mask, _ in train_loader:
            tokens = tokens.to(device)
            inp, tgt = tokens[:, :-1], tokens[:, 1:]
            optimizer.zero_grad()
            logits = model(inp)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1
            if args.recurrent:
                grad_norms.append(grad_norm.item())
                nonfinite_losses += not math.isfinite(loss.item())
                st.setdefault("initial_loss", loss.item())

        avg_loss = total_loss / max(n_batches, 1)
        val_ppl, val_nu_ppl = compute_perplexity(model, val_loader, device, len(vocab))
        elapsed = time.time() - t0
        print(f"Epoch {epoch:3d} | loss {avg_loss:.4f} | "
              f"val_ppl {val_ppl:.2f} | val_nu_ppl {val_nu_ppl:.2f} | {elapsed:.1f}s", flush=True)

        row = {"epoch": epoch, "train_loss": avg_loss,
               "val_ppl": val_ppl, "val_nonunk_ppl": val_nu_ppl,
               "elapsed_s": elapsed}
        if args.recurrent:
            finite = [x for x in grad_norms if math.isfinite(x)]
            row.update(initial_loss=st["initial_loss"], window_steps=n_batches,
                       nonfinite_losses=nonfinite_losses,
                       grad_norm_mean=sum(finite) / len(finite) if finite else None,
                       grad_norm_max=max(finite) if finite else None,
                       huge_grad_steps=sum(not x <= HUGE_GRAD_NORM for x in grad_norms))
        with open(metrics_path, "a") as f:
            f.write(json.dumps(row) + "\n")

        torch.save(model.state_dict(), os.path.join(run_dir, "last.pt"))
        # the first epoch always saves, so a diverged run still finishes
        if val_ppl < st["best_val_ppl"] or epoch == 1:
            st["best_val_ppl"] = val_ppl
            CK.atomic_save(model.state_dict(), os.path.join(run_dir, "best.pt"))
            st["no_improve"] = 0
            print(f"  → new best val ppl: {st['best_val_ppl']:.2f}")
        else:
            st["no_improve"] += 1
            if st["no_improve"] >= args.patience:
                print(f"  Early stop (patience {args.patience})")
                finished = True
        st["epoch"] = epoch
        CK.save(run_dir, model=model.state_dict(), optimizer=optimizer.state_dict(),
                state=dict(st), loader_gen=g.get_state())
        if finished:
            break
        if args.stop_after_epochs is not None and epoch >= args.stop_after_epochs:
            print(f"  stopping after epoch {epoch} (--stop_after_epochs); resume with --resume")
            return None

    rows = [json.loads(l) for l in open(metrics_path) if l.strip()]
    best_epoch = min(rows, key=lambda r: r["val_ppl"])["epoch"]
    best_sha = sha256_file(os.path.join(run_dir, "best.pt"))
    last_sha = sha256_file(os.path.join(run_dir, "last.pt"))
    with CK.atomic_open(os.path.join(run_dir, "summary.json")) as f:
        json.dump({"best_val_ppl": st["best_val_ppl"], "variant": variant,
                   "best_pt_sha256": best_sha, "last_pt_sha256": last_sha,
                   "best_epoch": best_epoch, "epochs_trained": st["epoch"],
                   "hit_cap": best_epoch >= args.max_epochs - 1,
                   "resumes": st["resumes"], "device_name": run_cfg.get("device_name")},
                  f, indent=2)
    os.remove(os.path.join(run_dir, CK.CKPT_NAME))
    print(f"Done. best_val_ppl={st['best_val_ppl']:.2f}, run_dir={run_dir}")
    return run_dir


def main():
    from device import add_device_arg
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=27)
    ap.add_argument("--data_dir", default="data/")
    ap.add_argument("--results_base", default="results/")
    ap.add_argument("--bank_size", type=int, default=0)
    ap.add_argument("--learn_beta", action="store_true")
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--force_hopfield", action="store_true",
                    help="use the Hopfield module even when bank_size=0, "
                         "fixed beta, 1 step (the bank0 control)")
    ap.add_argument("--hopfield_init", choices=["xavier", "mha"], default="xavier",
                    help="xavier = what earlier runs used; mha = PyTorch attention's init")
    ap.add_argument("--recurrent", choices=["spiking", "analog"], default=None,
                    help="train the spiking network or its non-spiking twin instead")
    ap.add_argument("--theta", type=float, default=None, help="spike threshold")
    ap.add_argument("--slope", type=float, default=None, help="surrogate slope")
    ap.add_argument("--truncation", type=int, default=None, help="tokens between gradient cuts")
    ap.add_argument("--max_epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--embed_dim", type=int, default=256)
    ap.add_argument("--num_heads", type=int, default=4)
    ap.add_argument("--num_layers", type=int, default=4)
    ap.add_argument("--ffn_dim", type=int, default=1024)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--run_tag", default=None,
                    help="run-folder suffix (default $SLURM_JOB_ID or 'local'; run_all.py uses 'p2')")
    ap.add_argument("--resume", action="store_true", help="continue from ckpt.pt (epoch boundary)")
    ap.add_argument("--stop_after_epochs", type=int, default=None,
                    help="simulate a preemption after this epoch")
    add_device_arg(ap)
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
