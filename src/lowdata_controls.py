"""
Low-label controls that need no neural training (H1, S1), tuned on validation, scored on test.

  knn               cosine nearest neighbours on frozen transformer features (k picked on val)
  hopfield_readout  softmax(beta * cosine) vote over the same features (beta picked on val)
  tfidf_lr          TF-IDF word features + logistic regression (scikit-learn defaults)

All three use the same labeled subset as the transformer run they are paired with.

    python src/lowdata_controls.py --baseline_dir results/lowdata-20ng/lowdata-baseline-n25-seed27-p2 \\
        --seed 27 --per_class 25 --data_dir data/20ng/ --results_base results/controls-20ng/

Writes controls-n<size>-seed<seed>-<tag>/summary.json and test_predictions.npz.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ckpt  # noqa: E402
import lowdata_test  # noqa: E402
import metrics  # noqa: E402
import text_data  # noqa: E402
from data_pipeline import load_config, load_split, load_vocab  # noqa: E402
from device import add_device_arg, get_device  # noqa: E402
from lowdata_subsets import make_val_subset  # noqa: E402
from train_lowdata import VAL_PER_CLASS, labeled_subset  # noqa: E402

K_OPTIONS = (1, 3, 5, 10, 20)
BETA_OPTIONS = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0)


@torch.no_grad()
def extract_embeddings(model, dataset, device, batch_size=256):
    """Pooled features and labels, on CPU."""
    features, labels = [], []
    model.eval()
    for tokens, pad_mask, y in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        features.append(model.get_embeddings(tokens.to(device), pad_mask.to(device)).cpu())
        labels.append(y)
    return torch.cat(features), torch.cat(labels)


def cosine_similarity(queries, memory):
    """(Q, d) and (N, d) -> (Q, N)."""
    return F.normalize(queries, dim=-1) @ F.normalize(memory, dim=-1).T


def knn_predict(train_emb, train_lbl, query_emb, num_classes, k):
    """Similarity-weighted vote of the k most similar labeled examples."""
    top_sim, top_idx = cosine_similarity(query_emb, train_emb).topk(min(k, len(train_emb)), dim=-1)
    votes = torch.zeros(len(query_emb), num_classes)
    return votes.scatter_add_(1, train_lbl[top_idx], top_sim).argmax(-1)


def hopfield_readout_predict(train_emb, train_lbl, query_emb, num_classes, beta):
    """softmax(beta * cosine) vote over every labeled example."""
    weights = torch.softmax(beta * cosine_similarity(query_emb, train_emb), dim=-1)
    return (weights @ F.one_hot(train_lbl, num_classes).float()).argmax(-1)


def pick(options, score):
    """The option with the best validation score; the first one wins ties."""
    scores = [score(option) for option in options]
    best = max(range(len(options)), key=lambda i: scores[i])
    return options[best], scores[best]


def tfidf_predict(train_texts, train_labels, *query_texts):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    vectorizer = TfidfVectorizer()
    model = LogisticRegression(max_iter=1000)
    model.fit(vectorizer.fit_transform(train_texts), train_labels)
    return [model.predict(vectorizer.transform(texts)) for texts in query_texts]


def run_controls(baseline_dir, seed, per_class, data_dir, results_base, device, run_tag):
    run_dir = os.path.join(results_base, f"controls-n{per_class}-seed{seed}-{run_tag}")
    os.makedirs(run_dir, exist_ok=True)
    vocab, dcfg = load_vocab(data_dir), load_config(data_dir)
    num_classes = dcfg["num_classes"]
    model, cfg, sha = lowdata_test.load_run(baseline_dir, data_dir, device)
    if (cfg["variant"], cfg["seed"], cfg["per_class"]) != ("baseline", seed, per_class):
        raise ValueError(f"{baseline_dir} is not the transformer for seed {seed}, n={per_class}")

    texts, labels = {}, {}
    texts["train"], labels["train"] = labeled_subset(*load_split(data_dir, "train"), per_class, seed)
    texts["val"], labels["val"], _ = make_val_subset(*load_split(data_dir, "val"),
                                                     per_class=VAL_PER_CLASS)
    texts["test"], labels["test"], _ = load_split(data_dir, "test")
    emb, lbl = {}, {}
    for split in texts:
        dataset = text_data.make_dataset(texts[split], labels[split], vocab, dcfg,
                                         lowdata_test.run_max_len(cfg))
        emb[split], lbl[split] = extract_embeddings(model, dataset, device)

    results, predictions = {}, {}
    for name, predict, options, setting in (
            ("knn", knn_predict, K_OPTIONS, "k"),
            ("hopfield_readout", hopfield_readout_predict, BETA_OPTIONS, "beta")):
        def run(split, option):
            return predict(emb["train"], lbl["train"], emb[split], num_classes, option)
        best, val_acc = pick(options, lambda o: metrics.accuracy(lbl["val"], run("val", o)))
        predictions[name] = run("test", best).numpy()
        results[name] = {setting: best, "val_acc": val_acc}
    val_pred, predictions["tfidf_lr"] = tfidf_predict(
        texts["train"], labels["train"], texts["val"], texts["test"])
    results["tfidf_lr"] = {"val_acc": metrics.accuracy(labels["val"], val_pred)}

    truth = np.asarray(labels["test"])
    for name, predicted in predictions.items():
        results[name].update(acc=metrics.accuracy(truth, predicted),
                             macro_f1=metrics.macro_f1(truth, predicted, num_classes=num_classes))
        print(f"  {name}: {results[name]}", flush=True)
    np.savez_compressed(os.path.join(run_dir, "test_predictions.npz"), labels=truth, **predictions)
    with ckpt.atomic_open(os.path.join(run_dir, "summary.json")) as f:
        json.dump({"seed": seed, "per_class": per_class, "baseline_dir": baseline_dir,
                   "baseline_sha256": sha, "device_name": cfg.get("device_name"),
                   "split": "test", "controls": results}, f, indent=2)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline_dir", required=True)
    ap.add_argument("--seed", type=int, default=27)
    ap.add_argument("--per_class", type=int, default=25)
    ap.add_argument("--data_dir", default="data/")
    ap.add_argument("--results_base", default="results/")
    ap.add_argument("--run_tag", default="local")
    add_device_arg(ap)
    a = ap.parse_args()
    run_controls(a.baseline_dir, a.seed, a.per_class, a.data_dir, a.results_base,
                 get_device(a.device), a.run_tag)


if __name__ == "__main__":
    main()
