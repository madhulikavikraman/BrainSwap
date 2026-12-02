"""
Variant registry: the ONE place that defines variant names.

Every train / test / bench / collect script gets names, constructors, CLI flags, run-folder
patterns and plain-language names from here, so a name can't drift between scripts.

    import registry as R
    R.names("cls")                                   # ready classification variants
    m = R.build("hmem", vocab_size=2260, num_classes=77)
    R.train_flags("bank64+beta")                     # ['--bank_size', '64', '--learn_beta']
    R.run_glob("hmem", "results/lowdata-banking77", seed=27, per_class=10)
    R.plain("hpool+hmem")                            # name used in every table / figure
    R.count_params("baseline_wide", vocab_size=20000, num_classes=20)

Families
    cls      transformer classifiers (Hopfield experiments H1-H3; transformer in S1)
    gen      decoders (H4, H5; transformer in S5)
    rnn      spiking network / non-spiking twin (S1-S5); classifier if num_classes is given,
             next-word model otherwise
    control  non-trainable or post-hoc baselines (kNN, prototype, TF-IDF, ...)

status "ready" = constructible now; "planned:<stage>" = name reserved, built in that stage.
NAMES.md is generated from this file (src/gen_names.py); a test keeps them in sync.
"""
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DEFAULT_ARCH = dict(embed_dim=256, num_heads=4, num_layers=4, ffn_dim=1024,
                    max_len=128, dropout=0.1)
RNN_ARCH_KEYS = ("embed_dim", "num_layers", "max_len", "theta", "slope", "truncation")
PARAM_MATCH_TOL = 0.001          # baseline_wide must be within 0.1% of its target
WIDE_TARGET = "hpool+hmem"       # the largest Hopfield classifier
KWTA_PERCENTS = (50, 25, 10, 5)  # feed-forward units kept per word (k-winners-take-all)
KWTA_VARIANTS = tuple(f"kwta{p:02d}" for p in KWTA_PERCENTS)


@dataclass(frozen=True)
class Variant:
    name: str
    family: str
    mechanism: str               # "none" | "hopfield" | "spiking" | "sparsity" | "sparsity+hopfield"
    plain: str                   # plain-language name for tables and figures
    what: str                    # one plain sentence: what is different
    flags: Dict = field(default_factory=dict)
    status: str = "ready"
    tasks: Tuple[str, ...] = ()
    needs_memory: bool = False   # cls: must call refresh_memory / set_memory before forward
    exploratory: bool = False    # Stage 8 only: names() leaves it out unless asked

    @property
    def ready(self) -> bool:
        return self.status == "ready"


_V: List[Variant] = [
    # ── classification (Hopfield experiments) ────────────────────────────────
    Variant("baseline", "cls", "none", "transformer",
            "Standard transformer classifier: averages its word representations, then a linear layer picks the class.",
            tasks=("H1", "H2", "H3", "S1", "S2", "S3", "S4")),
    Variant("hpool", "cls", "hopfield", "transformer + learned-query pooling",
            "Replaces the plain average with one learned query that decides which words to summarise (Hopfield pooling).",
            tasks=("H1",)),
    Variant("hmem", "cls", "hopfield", "transformer + memory of labeled examples",
            "Looks up the most similar labeled training examples and mixes their labels into the decision.",
            tasks=("H1", "H3"), needs_memory=True),
    Variant("hpool+hmem", "cls", "hopfield", "learned-query pooling + memory of labeled examples",
            "Both additions above together.", tasks=("H1",), needs_memory=True),
    Variant("baseline_wide", "cls", "none", "wider transformer (size-matched)",
            "Transformer with a wider feed-forward layer so its parameter count matches the largest memory model.",
            flags={"ffn_dim": "match:" + WIDE_TARGET}, tasks=("H1",)),
    Variant("hmem_open", "cls", "hopfield", "memory of labeled examples, open-label readout",
            "Reads the answer straight off the labels of the retrieved examples, so new labels can be added at test time without retraining.",
            tasks=("H2",), needs_memory=True),

    # ── exploratory extras (Stage 8) ─────────────────────────────────────────
    *[Variant(name, "cls", "sparsity", f"sparse transformer (top {p}% of units)",
              f"Transformer whose feed-forward layers keep only each word's {p}% most active units (k-winners-take-all).",
              flags={"base": "baseline", "kwta_frac": p / 100}, tasks=("KWTA", "HYBRID"),
              exploratory=True)
      for name, p in zip(KWTA_VARIANTS, KWTA_PERCENTS)],
    *[Variant(f"{name}+hmem", "cls", "sparsity+hopfield",
              f"sparse transformer (top {p}% of units) + memory of labeled examples",
              f"The memory of labeled examples on top of the sparse transformer that keeps {p}% of units.",
              flags={"base": "hmem", "kwta_frac": p / 100}, tasks=("HYBRID",),
              needs_memory=True, exploratory=True)
      for name, p in zip(KWTA_VARIANTS, KWTA_PERCENTS)],

    # ── generation (Hopfield experiments) ────────────────────────────────────
    Variant("attn", "gen", "none", "transformer",
            "Standard transformer next-word model (PyTorch attention).",
            flags={"bank_size": 0}, tasks=("H4", "H5", "S5")),
    Variant("bank0", "gen", "hopfield", "our memory-layer code, no memory slots",
            "Same maths as the transformer but run through our memory-layer code with fixed sharpness; isolates code and starting-weight differences.",
            flags={"bank_size": 0, "force_hopfield": True}, tasks=("H5",)),
    Variant("bank0+beta", "gen", "hopfield", "no memory slots, learned sharpness",
            "As above, but each attention head learns how sharply to focus (inverse temperature).",
            flags={"bank_size": 0, "learn_beta": True}, tasks=("H5",)),
    Variant("bank64", "gen", "hopfield", "64 learned memory slots",
            "Every layer can also look up 64 learned memory slots, with fixed sharpness.",
            flags={"bank_size": 64}, tasks=("H4", "H5")),
    Variant("bank64+beta", "gen", "hopfield", "64 learned memory slots, learned sharpness",
            "64 learned memory slots and learned sharpness together.",
            flags={"bank_size": 64, "learn_beta": True}, tasks=("H5",)),
    Variant("bank0+mhainit", "gen", "hopfield", "our memory-layer code, standard starting weights",
            "bank0 started from PyTorch's attention starting weights; separates a starting-weight effect from a code effect.",
            flags={"bank_size": 0, "force_hopfield": True, "hopfield_init": "mha"}, tasks=("H5",)),
    Variant("bank16", "gen", "hopfield", "16 learned memory slots",
            "Bank-size ablation: 16 slots per layer.", flags={"bank_size": 16}, tasks=("H5",)),
    Variant("bank256", "gen", "hopfield", "256 learned memory slots",
            "Bank-size ablation: 256 slots per layer.", flags={"bank_size": 256}, tasks=("H5",)),
    Variant("bank64+steps2", "gen", "hopfield", "64 learned memory slots, two lookup rounds",
            "Looks up twice per layer, so the result can settle on one stored pattern (iterated retrieval).",
            flags={"bank_size": 64, "steps": 2}, tasks=("H4", "H5")),

    # ── spiking experiments ─────────────────────────────────────────────────
    Variant("spiking", "rnn", "spiking", "spiking network",
            "Recurrent network whose units send all-or-nothing pulses (0 or 1).",
            flags={"mode": "spike"}, tasks=("S1", "S2", "S3", "S4", "S5")),
    Variant("analog", "rnn", "none", "non-spiking twin",
            "Identical recurrent network whose units send a graded value instead of a pulse.",
            flags={"mode": "analog"}, tasks=("S1", "S2", "S3", "S4", "S5")),

    # ── controls (no new trainable model) ────────────────────────────────────
    Variant("knn", "control", "none", "nearest-neighbour lookup on frozen transformer features",
            "Takes a trained transformer, freezes it, and labels each input by its most similar labeled examples (k picked on validation).",
            tasks=("H1", "H2")),
    Variant("hopfield_readout", "control", "hopfield", "soft lookup on frozen transformer features",
            "Like nearest-neighbour lookup, but averages all labeled examples weighted by similarity (sharpness picked on validation).",
            tasks=("H1",)),
    Variant("prototype", "control", "none", "class-average lookup on frozen transformer features",
            "Labels each input by the closest class average of the labeled examples.",
            tasks=("H2",)),
    Variant("finetune_k", "control", "none", "transformer fine-tuned on the new examples",
            "Adds outputs for the new intents, then briefly trains the whole transformer on new and seen examples.",
            tasks=("H2",)),
    Variant("tfidf_lr", "control", "none", "word-frequency features + logistic regression",
            "Classic non-neural baseline: word counts weighted by rarity (TF-IDF), then logistic regression.",
            tasks=("H1", "S1")),
]

REGISTRY: Dict[str, Variant] = {v.name: v for v in _V}
assert len(REGISTRY) == len(_V), "duplicate variant name"

TASKS = {
    "H1": "Few labeled examples: intent / topic classification",
    "H2": "New intents at test time, no retraining",
    "H3": "Noisy or partial inputs",
    "H4": "Associative recall (synthetic key-value lookup)",
    "H5": "Next-word prediction on 20 Newsgroups",
    "S1": "Few labeled examples: classification",
    "S2": "Accuracy vs estimated energy (sentiment)",
    "S3": "Long inputs: accuracy, time and memory vs length",
    "S4": "Early decisions on partial input (streaming)",
    "S5": "Next-word prediction on 20 Newsgroups",
}

# Extras allowed after Stage 7. They never change a Phase 2 verdict.
EXPLORATORY_TASKS = {
    "KWTA": "Exploratory: sparse feed-forward layers (k-winners-take-all)",
    "HYBRID": "Exploratory: sparse encoder × memory of labeled examples",
}

# Plain-language glossary used by NAMES.md and collect.py (no undefined acronyms).
GLOSSARY = {
    "β (beta)": "sharpness of a lookup (inverse temperature): higher = focuses on fewer items",
    "PPL": "perplexity: how surprised the model is by the next word on average (lower is better)",
    "macro-F1": "per-class F1 score averaged over classes, so rare classes count as much as common ones",
    "CI": "95% confidence interval",
    "MAC / AC": "multiply-accumulate / accumulate-only operation (energy estimates, Horowitz 2014)",
    "kNN": "k-nearest-neighbour lookup",
    "TF-IDF": "word counts weighted by how rare each word is across documents",
}


# ── lookups ──────────────────────────────────────────────────────────────────

def get(name: str) -> Variant:
    try:
        return REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown variant {name!r}; known: {sorted(REGISTRY)}") from None


def names(family: Optional[str] = None, ready_only: bool = True,
          exploratory: bool = False) -> List[str]:
    return [v.name for v in _V
            if (family is None or v.family == family) and (v.ready or not ready_only)
            and (exploratory or not v.exploratory)]


def plain(name: str) -> str:
    return get(name).plain


def _require_ready(v: Variant):
    if not v.ready:
        raise NotImplementedError(f"variant {v.name!r} is {v.status}; not built yet")


# ── constructors ─────────────────────────────────────────────────────────────

def matched_ffn_dim(vocab_size: int, num_classes: Optional[int], target: str = WIDE_TARGET,
                    base: str = "baseline", **arch) -> int:
    """ffn_dim that brings `base` (the transformer) to `target`'s parameter count (rounded)."""
    a = {**DEFAULT_ARCH, **arch}
    start = count_params(base, vocab_size=vocab_size, num_classes=num_classes, **a)
    tgt = count_params(target, vocab_size=vocab_size, num_classes=num_classes, **a)
    per_unit = a["num_layers"] * (2 * a["embed_dim"] + 1)   # W1 column + b1 + W2 row
    return a["ffn_dim"] + round((tgt - start) / per_unit)


def _build_cls(v: Variant, vocab_size: int, num_classes: int, **arch) -> nn.Module:
    from model import TransformerEncoder
    import train_lowdata as TL
    arch = dict(arch)
    wide_check = arch.pop("wide_ffn_dim", None)
    a = {**DEFAULT_ARCH, **arch}
    if v.name == "baseline_wide":
        # Width is a pure function of (dataset, base architecture). For this variant `ffn_dim`
        # always means the BASE width being matched (default 1024), never the wide width.
        # A width read back from a run_config.json goes in `wide_ffn_dim` and must agree.
        wide = matched_ffn_dim(vocab_size, num_classes, **a)
        if wide_check is not None and int(wide_check) != wide:
            raise ValueError(f"baseline_wide: recorded width {wide_check} != matched width {wide}")
        a["ffn_dim"] = wide
    elif wide_check is not None:
        raise ValueError("wide_ffn_dim only applies to baseline_wide")
    enc = TransformerEncoder(vocab_size=vocab_size, num_classes=num_classes,
                             kwta_frac=v.flags.get("kwta_frac"), **a)
    E, H = a["embed_dim"], a["num_heads"]
    base = v.flags.get("base", v.name)
    if base in ("baseline", "baseline_wide"):
        return TL.BaselineClassifier(enc)
    if v.name == "hpool":
        return TL.HPoolClassifier(enc, H, E)
    if base == "hmem":
        return TL.HMemClassifier(enc, H, E, num_classes)
    if v.name == "hpool+hmem":
        return TL.HPoolMemClassifier(enc, H, E, num_classes)
    if v.name == "hmem_open":
        return TL.HMemOpenClassifier(enc, H, E, num_classes)
    raise NotImplementedError(v.name)


def _build_gen(v: Variant, vocab_size: int, **arch) -> nn.Module:
    from generation_models import RetrievalDecoder
    a = {**DEFAULT_ARCH, **arch}
    return RetrievalDecoder(vocab_size=vocab_size, **a, **v.flags)


def _build_rnn(v: Variant, vocab_size: int, num_classes: Optional[int], **arch) -> nn.Module:
    import recurrent_models as RM
    a = {k: x for k, x in {**DEFAULT_ARCH, **arch}.items() if k in RNN_ARCH_KEYS}
    if num_classes is None:
        return RM.RecurrentDecoder(vocab_size, **a, **v.flags)
    return RM.RecurrentClassifier(vocab_size, num_classes, **a, **v.flags)


def build(name: str, vocab_size: int, num_classes: Optional[int] = None, **arch) -> nn.Module:
    """Build a fresh model for `name`. Seed with torch.manual_seed before calling."""
    v = get(name)
    _require_ready(v)
    if v.family == "cls":
        if num_classes is None:
            raise ValueError("classification variants need num_classes")
        return _build_cls(v, vocab_size, num_classes, **arch)
    if v.family == "gen":
        return _build_gen(v, vocab_size, **arch)
    if v.family == "rnn":
        return _build_rnn(v, vocab_size, num_classes, **arch)
    raise NotImplementedError(f"{name!r} ({v.family}) has no model constructor")


def count_params(name: str, vocab_size: int, num_classes: Optional[int] = None, **arch) -> int:
    """Trainable parameter count, built on the meta device (no memory, no init cost)."""
    from model import count_params as _cp
    with torch.device("meta"):
        m = build(name, vocab_size=vocab_size, num_classes=num_classes, **arch)
    return _cp(m)


# ── CLI flags and run folders ────────────────────────────────────────────────

def train_flags(name: str, classifier: bool = False) -> List[str]:
    """Flags for the training script that produces `name` (train_lowdata / train_generation).

    baseline_wide needs no width flag: the training script builds it through build(), which
    derives the matched width from the dataset, and records it as `wide_ffn_dim`.
    """
    v = get(name)
    _require_ready(v)
    if v.family == "cls" or (v.family == "rnn" and classifier):
        return ["--variant", name]
    if v.family == "rnn":
        return ["--recurrent", name]
    if v.family == "gen":
        f = v.flags
        out = ["--bank_size", str(f.get("bank_size", 0))]
        if f.get("learn_beta"):
            out.append("--learn_beta")
        if f.get("steps", 1) != 1:
            out += ["--steps", str(f["steps"])]
        if f.get("force_hopfield"):
            out.append("--force_hopfield")
        if f.get("hopfield_init", "xavier") != "xavier":
            out += ["--hopfield_init", f["hopfield_init"]]
        return out
    raise NotImplementedError(f"{name!r} is not trained by a Phase 1 script")


def run_prefix(name: str, seed: int, per_class: Optional[int] = None) -> str:
    """Run-folder name without the job id (Phase 1 naming, unchanged)."""
    v = get(name)
    if v.family == "cls" and per_class is None:
        raise ValueError("classification runs need per_class")
    if v.family == "cls" or (v.family == "rnn" and per_class is not None):
        return f"lowdata-{name}-n{per_class}-seed{seed}"
    if v.family in ("gen", "rnn"):
        return f"gen-{name}-seed{seed}"
    raise NotImplementedError(f"no run-folder convention for {v.family!r} yet")


def run_glob(name: str, results_base: str, seed: int, per_class: Optional[int] = None) -> str:
    return os.path.join(results_base, run_prefix(name, seed, per_class) + "-*")


# ── inputs for benchmarking / smoke tests ────────────────────────────────────

def example_batch(name: str, batch_size: int, seq_len: int, vocab_size: int,
                  device="cpu", generator: Optional[torch.Generator] = None,
                  classifier: bool = False):
    """A full-length random batch (cost does not depend on token values)."""
    v = get(name)
    g = generator or torch.Generator().manual_seed(0)
    if v.family == "cls" or (v.family == "rnn" and classifier):
        tok = torch.randint(2, vocab_size, (batch_size, seq_len), generator=g)
        pad = torch.zeros(batch_size, seq_len, dtype=torch.bool)
        return tok.to(device), pad.to(device)
    if v.family in ("gen", "rnn"):
        tok = torch.randint(2, vocab_size, (batch_size, seq_len - 1), generator=g)
        return (tok.to(device),)
    raise NotImplementedError(v.family)


def fill_random_memory(model: nn.Module, name: str, memory_size: int, num_classes: int,
                       embed_dim: int = DEFAULT_ARCH["embed_dim"], seed: int = 0) -> None:
    """For benchmarks: fill an hmem memory with random vectors (cost depends only on size)."""
    if not get(name).needs_memory:
        return
    g = torch.Generator().manual_seed(seed)
    emb = torch.randn(memory_size, embed_dim, generator=g)
    lbl = torch.arange(memory_size) % num_classes
    model.hmem.set_memory(emb, lbl, torch.arange(memory_size))


def forward(model: nn.Module, batch):
    return model(*batch)
