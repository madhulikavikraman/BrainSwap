"""
Work-log learning check: can both recurrent modes reach 100% on 128 AG News examples?

    python scripts/check_recurrent.py --device cuda

Uses 32 examples per class, the full-size models, AdamW at 3e-4 and a gradient clip of 1.0,
for up to 300 steps. PROVENANCE.md compares the speed with the work log.
Accuracy is checked at every step. If both modes pass, this writes recurrent-check.json to
results/stage4/. Otherwise it writes recurrent-check-failed.json and exits 1, so run_all.py
tries the check again next time.
"""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import ckpt  # noqa: E402
import data_pipeline  # noqa: E402
import registry  # noqa: E402
import text_data  # noqa: E402
import train_lowdata  # noqa: E402
from device import add_device_arg, get_device  # noqa: E402
from paths import add_paths_arg, load_paths  # noqa: E402
from runinfo import collect_run_info  # noqa: E402

_PER_CLASS, _STEPS, _PRINT_EVERY, _SEED = 32, 300, 5, 27


def overfit(name, tokens, pad, labels, config, steps=_STEPS, **arch):
    """Train on one fixed batch; return (first step at 100%, best accuracy, largest gradient)."""
    torch.manual_seed(_SEED)
    model = registry.build(name, vocab_size=config["vocab_size"],
                           num_classes=config["num_classes"], **arch).to(tokens.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    best, largest = 0.0, 0.0
    for step in range(steps + 1):      # accuracy after `step` updates
        optimizer.zero_grad()
        logits = model(tokens, pad)
        accuracy = (logits.argmax(-1) == labels).float().mean().item()
        best = max(best, accuracy)
        if accuracy == 1.0:
            print(f"  {name} reached 100% after {step} steps", flush=True)
            return step, best, largest
        F.cross_entropy(logits, labels).backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        largest = max(largest, norm.item())
        optimizer.step()
        if step % _PRINT_EVERY == 0:
            print(f"  {name} step {step:3d}: accuracy {accuracy:.3f}, gradient norm {norm:.1f}",
                  flush=True)
    return None, best, largest


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=_STEPS)
    ap.add_argument("--embed_dim", type=int, default=256)
    ap.add_argument("--num_layers", type=int, default=4)
    ap.add_argument("--report_only", action="store_true", help="never exit 1 (smoke test)")
    add_device_arg(ap)
    add_paths_arg(ap)
    a = ap.parse_args()
    device, paths = get_device(a.device), load_paths(a.paths)
    data_dir = paths.dataset_dir("agnews")
    config = data_pipeline.load_config(data_dir)
    texts, labels = train_lowdata.labeled_subset(
        *data_pipeline.load_split(data_dir, "train"), _PER_CLASS, _SEED)
    dataset = text_data.make_dataset(texts, labels, data_pipeline.load_vocab(data_dir), config)
    tokens, pad, y = (torch.stack(x).to(device) for x in zip(*dataset))
    results = {}
    for name in registry.names("rnn"):
        step, best, largest = overfit(name, tokens, pad, y, config, a.steps,
                                      embed_dim=a.embed_dim, num_layers=a.num_layers)
        results[name] = {"step_at_100": step, "best_accuracy": best, "max_grad_norm": largest}
    passed = all(r["step_at_100"] is not None for r in results.values())
    name = "recurrent-check.json" if passed or a.report_only else "recurrent-check-failed.json"
    out = paths.results("stage4", name)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with ckpt.atomic_open(out) as f:
        json.dump({"passed": passed, "models": results, "run_info": collect_run_info(device)},
                  f, indent=2)
    print(f"{'PASS' if passed else 'FAIL'}: {out}")
    sys.exit(0 if passed or a.report_only else 1)


if __name__ == "__main__":
    main()
