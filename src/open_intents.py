"""
New intents at test time (H2): class split, example draws and lookups for unseen classes.
"""
import os
import random
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SPLIT_SEED = 544
NUM_UNSEEN = 27
SHOTS = (1, 5, 10)


def split_classes(num_classes=77, num_unseen=NUM_UNSEEN):
    """Return (seen, unseen) class ids; fixed in PREDICTIONS.md."""
    unseen = sorted(random.Random(SPLIT_SEED).sample(range(num_classes), num_unseen))
    return [c for c in range(num_classes) if c not in set(unseen)], unseen


def prototype_predict(memory, labels, queries):
    """Label each query by the class average with the highest cosine similarity."""
    classes = labels.unique()
    averages = torch.stack([memory[labels == c].mean(0) for c in classes])
    similarity = F.normalize(queries, dim=-1) @ F.normalize(averages, dim=-1).T
    return classes[similarity.argmax(-1)]


def harmonic_mean(a, b):
    return 2 * a * b / (a + b) if a + b else 0.0


def first_unseen_rank(scores, is_unseen):
    """1-based rank of the best-scored unseen-class memory item for each query."""
    best = scores[:, is_unseen].max(dim=1).values
    return (scores > best.unsqueeze(1)).sum(1) + 1
