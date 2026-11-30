"""
Shared metrics and paired statistics for every Phase 2 table.

Point metrics
    accuracy(y_true, y_pred)
    macro_f1(y_true, y_pred, num_classes=None)     # sklearn, fixed label set, zero_division=0
    mean_sd(values)                                  # sample SD (ddof=1)

Paired comparisons (model A vs model B, same seeds / same test examples)
    paired_t_ci(diffs)                 # 95% paired-t interval over seeds (df = n-1)
    paired_bootstrap_ci(a, b)          # 95% percentile bootstrap over TEST EXAMPLES
    perplexity_bootstrap_ci(a, b, n)   # the same for perplexity, from each text's summed loss
    wilcoxon_signed_rank(diffs)        # exact signed-rank test over seeds
    paired_compare(a_by_seed, b_by_seed)   # all of the above from {seed: value} dicts

Verdicts (the rule pre-registered in PREDICTIONS.md)
    cell_verdict(lo, hi, direction, margin)  -> "supported" | "not supported" | "opposite"
    overall_verdict(cell_verdicts)           -> "supported" | "not supported" | "mixed"

Conventions: differences are A - B. Accuracy values are fractions in [0, 1] internally;
tables convert to percentage points. With 3 seeds the paired-t critical value is 4.30 and
the smallest possible two-sided Wilcoxon p-value is 0.25, so the example-level bootstrap is
reported next to the seed-level interval; neither replaces the other.
"""
import math
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

CONF = 0.95
N_BOOT = 10_000
BOOT_SEED = 544


# ── point metrics ────────────────────────────────────────────────────────────

def accuracy(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("y_true and y_pred must be non-empty and the same shape")
    return float((y_true == y_pred).mean())


def macro_f1(y_true, y_pred, num_classes: Optional[int] = None, labels=None) -> float:
    """Macro-F1 over a FIXED label set so every variant/seed averages over the same classes.

    labels: explicit label list (e.g. only the unseen intents for H2); otherwise
    range(num_classes); otherwise the labels present in y_true (sklearn default is
    true ∪ pred, which would change the denominator between models).
    """
    from sklearn.metrics import f1_score
    if labels is None:
        labels = list(range(num_classes)) if num_classes is not None else sorted(set(np.asarray(y_true).tolist()))
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def mean_sd(values: Iterable[float]):
    v = np.asarray(list(values), dtype=float)
    if v.size == 0:
        return float("nan"), float("nan")
    sd = float(v.std(ddof=1)) if v.size > 1 else 0.0
    return float(v.mean()), sd


# ── paired statistics ────────────────────────────────────────────────────────

def paired_t_ci(diffs: Sequence[float], conf: float = CONF) -> dict:
    """Paired t interval for the mean of per-seed differences (A - B)."""
    from scipy import stats
    d = np.asarray(diffs, dtype=float)
    n = int(d.size)
    out = {"n": n, "mean": float(d.mean()) if n else float("nan"), "conf": conf}
    if n < 2:
        out.update(sd=float("nan"), se=float("nan"), t_crit=float("nan"),
                   lo=float("nan"), hi=float("nan"), t=float("nan"), p=float("nan"))
        return out
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.5 + conf / 2, df=n - 1))
    if se == 0.0:
        # all differences identical: zero-width interval; p is 0 unless the mean is 0
        t_stat = math.copysign(math.inf, out["mean"]) if out["mean"] != 0 else float("nan")
        p = 0.0 if out["mean"] != 0 else 1.0
    else:
        t_stat = out["mean"] / se
        p = float(2 * stats.t.sf(abs(t_stat), df=n - 1))
    out.update(sd=sd, se=se, t_crit=t_crit, lo=out["mean"] - t_crit * se,
               hi=out["mean"] + t_crit * se, t=float(t_stat), p=p)
    return out


def paired_bootstrap_ci(a, b, n_boot: int = N_BOOT, conf: float = CONF,
                        seed: int = BOOT_SEED) -> dict:
    """Percentile bootstrap over test examples for mean(a - b).

    a, b: per-example scores (e.g. 1/0 correctness or per-example loss), shape (N,) or
    (n_seeds, N). With 2-D input the same example indices are resampled for every seed
    and the statistic is the mean over seeds and examples, so seed variation stays in.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    d = a - b
    if d.ndim == 1:
        d = d[None, :]
    n_ex = d.shape[1]
    per_ex = d.mean(axis=0)                      # average over seeds first: same statistic
    rng = np.random.default_rng(seed)
    # resample in chunks: a single (n_boot x n_ex) index matrix is ~600 MB for 20NG's test set
    chunk = max(1, min(n_boot, 2_000_000 // max(n_ex, 1)))
    boots = np.empty(n_boot)
    for s in range(0, n_boot, chunk):
        e = min(n_boot, s + chunk)
        boots[s:e] = per_ex[rng.integers(0, n_ex, size=(e - s, n_ex))].mean(axis=1)
    alpha = (1 - conf) / 2
    lo, hi = np.quantile(boots, [alpha, 1 - alpha])
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return {"n_examples": int(n_ex), "n_seeds": int(d.shape[0]), "mean": float(per_ex.mean()),
            "lo": float(lo), "hi": float(hi), "p": float(min(1.0, p)),
            "n_boot": n_boot, "conf": conf, "seed": seed}


def perplexity_bootstrap_ci(a, b, n_tokens, n_boot: int = N_BOOT, conf: float = CONF,
                            seed: int = BOOT_SEED) -> dict:
    """Percentile bootstrap over test texts for perplexity(a) - perplexity(b).

    a, b: summed loss per text, (n_seeds, N). n_tokens: target tokens per text, (N,). Every
    seed uses the same resampled texts, and the differences are averaged over seeds.
    """
    a, b, n_tokens = (np.asarray(x, dtype=float) for x in (a, b, n_tokens))
    if a.shape != b.shape or a.shape[1:] != n_tokens.shape:
        raise ValueError(f"shape mismatch {a.shape}, {b.shape}, {n_tokens.shape}")
    n_text = len(n_tokens)
    rng = np.random.default_rng(seed)

    def difference(counts):
        total = counts @ n_tokens
        return (np.exp((counts @ a.T) / total[:, None])
                - np.exp((counts @ b.T) / total[:, None])).mean(axis=1)

    chunk = max(1, min(n_boot, 2_000_000 // n_text))
    boots = np.concatenate([
        difference(rng.multinomial(n_text, np.full(n_text, 1 / n_text), size=min(chunk, n_boot - s))
                   .astype(float)) for s in range(0, n_boot, chunk)])
    alpha = (1 - conf) / 2
    lo, hi = np.quantile(boots, [alpha, 1 - alpha])
    return {"n_examples": n_text, "n_seeds": int(a.shape[0]),
            "mean": float(difference(np.ones((1, n_text)))[0]), "lo": float(lo), "hi": float(hi),
            "n_boot": n_boot, "conf": conf, "seed": seed}


def wilcoxon_signed_rank(diffs: Sequence[float]) -> dict:
    """Two-sided exact Wilcoxon signed-rank test over seeds (zero differences dropped)."""
    from scipy import stats
    d = np.asarray(diffs, dtype=float)
    nz = d[d != 0]
    n = int(nz.size)
    min_p = float(2 * 0.5 ** n) if n else 1.0   # all signs equal: best case
    if n == 0:
        return {"n_nonzero": 0, "stat": float("nan"), "p": 1.0, "min_possible_p": 1.0}
    res = stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided", method="exact")
    return {"n_nonzero": n, "stat": float(res.statistic), "p": float(res.pvalue),
            "min_possible_p": min(1.0, min_p)}


def paired_compare(a_by_seed: Dict[int, float], b_by_seed: Dict[int, float],
                   conf: float = CONF) -> dict:
    """Align on common seeds and return per-seed diffs (A - B), t interval, Wilcoxon, W/L/T."""
    seeds = sorted(set(a_by_seed) & set(b_by_seed))
    if not seeds:
        raise ValueError("no common seeds")
    diffs = [float(a_by_seed[s]) - float(b_by_seed[s]) for s in seeds]
    return {
        "seeds": seeds,
        "diffs": diffs,
        "t": paired_t_ci(diffs, conf),
        "wilcoxon": wilcoxon_signed_rank(diffs),
        "wins": int(sum(x > 0 for x in diffs)),
        "losses": int(sum(x < 0 for x in diffs)),
        "ties": int(sum(x == 0 for x in diffs)),
        "missing_a": sorted(set(b_by_seed) - set(a_by_seed)),
        "missing_b": sorted(set(a_by_seed) - set(b_by_seed)),
    }


# ── verdicts ─────────────────────────────────────────────────────────────────

def cell_verdict(lo: float, hi: float, direction: str, margin: Optional[float] = None) -> str:
    """Pre-registered rule for one comparison cell.

    direction ">"  : prediction is A > B.   supported if lo > 0;  opposite if hi < 0.
    direction "<"  : prediction is A < B.   supported if hi < 0;  opposite if lo > 0.
    direction "≈"  : prediction is A ≈ B.   supported if -margin <= lo and hi <= margin;
                     opposite if the interval lies entirely outside ±margin.
    Anything else is "not supported" (the interval is too wide or straddles the line).
    """
    if any(math.isnan(x) for x in (lo, hi)):
        return "not supported"
    if direction == ">":
        return "supported" if lo > 0 else ("opposite" if hi < 0 else "not supported")
    if direction == "<":
        return "supported" if hi < 0 else ("opposite" if lo > 0 else "not supported")
    if direction in ("≈", "~", "="):
        if margin is None or margin <= 0:
            raise ValueError("an equivalence prediction needs a positive margin")
        if -margin <= lo and hi <= margin:
            return "supported"
        if lo > margin or hi < -margin:
            return "opposite"
        return "not supported"
    raise ValueError(f"unknown direction {direction!r}")


def overall_verdict(cells: List[str]) -> str:
    """All cells supported -> supported; none -> not supported; otherwise mixed."""
    if not cells:
        return "not supported"
    n_sup = sum(c == "supported" for c in cells)
    if n_sup == len(cells):
        return "supported"
    if n_sup == 0:
        return "not supported"
    return "mixed"
