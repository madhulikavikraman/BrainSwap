"""
Tiny synthetic dataset in Phase 1's on-disk format, for CPU smoke tests only.

Unlike Phase 1's make_smoke_data.py (random words, fixed path data/), each class here draws
most of its words from its own slice of the vocabulary, so a model can actually learn it and
a smoke run shows loss going down. Never used for any reported number.

    python scripts/make_tiny_data.py --out_dir /tmp/tiny --num_classes 5 --per_class_train 30
"""
import argparse
import json
import os
import pickle
import random

PAD_ID, UNK_ID, MAX_LEN = 0, 1, 128


def make(out_dir: str, num_classes: int = 5, per_class_train: int = 30, per_class_val: int = 6,
         per_class_test: int = 8, vocab_words: int = 300, seed: int = 0) -> dict:
    rng = random.Random(seed)
    os.makedirs(out_dir, exist_ok=True)
    words = [f"w{chr(97 + i // 26 % 26)}{chr(97 + i % 26)}" for i in range(vocab_words)]
    span = vocab_words // num_classes

    def text(c):
        n = rng.randint(8, 40)
        own = words[c * span:(c + 1) * span]
        return " ".join(rng.choice(own) if rng.random() < 0.7 else rng.choice(words) for _ in range(n))

    def split(per_class, start):
        t, l, ids = [], [], []
        for c in range(num_classes):
            for _ in range(per_class):
                t.append(text(c)); l.append(c); ids.append(start + len(ids))
        order = list(range(len(t))); rng.shuffle(order)
        return [t[i] for i in order], [l[i] for i in order], [ids[i] for i in order]

    parts = {"train": split(per_class_train, 0), "val": split(per_class_val, 10_000),
             "test": split(per_class_test, 20_000)}
    for s, (t, l, ids) in parts.items():
        for name, obj in (("texts", t), ("labels", l), ("ids", ids)):
            with open(os.path.join(out_dir, f"{s}_{name}.pkl"), "wb") as f:
                pickle.dump(obj, f)
    vocab = {"<pad>": PAD_ID, "<unk>": UNK_ID}
    for w in words:
        vocab[w] = len(vocab)
    with open(os.path.join(out_dir, "vocab.json"), "w") as f:
        json.dump(vocab, f)
    cfg = {"dataset": "tiny-synthetic", "split_seed": 544, "val_fraction": None,
           "vocab_size": len(vocab), "max_len": MAX_LEN, "num_classes": num_classes,
           "classes": [f"class{c}" for c in range(num_classes)],
           "n_train": len(parts["train"][0]), "n_val": len(parts["val"][0]),
           "n_test": len(parts["test"][0])}
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    return cfg


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--num_classes", type=int, default=5)
    ap.add_argument("--per_class_train", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print(make(a.out_dir, a.num_classes, a.per_class_train, seed=a.seed))
