"""metrics.py against scipy / sklearn reference implementations."""
import math

import numpy as np
import pytest
from scipy import stats

import metrics as M


def test_accuracy_and_macro_f1_match_sklearn():
    from sklearn.metrics import accuracy_score, f1_score
    rng = np.random.default_rng(0)
    y = rng.integers(0, 7, 500)
    p = np.where(rng.random(500) < 0.6, y, rng.integers(0, 7, 500))
    assert M.accuracy(y, p) == pytest.approx(accuracy_score(y, p))
    assert M.macro_f1(y, p, num_classes=7) == pytest.approx(
        f1_score(y, p, labels=list(range(7)), average="macro", zero_division=0))


def test_macro_f1_uses_fixed_label_set():
    # class 3 never predicted nor present: with num_classes=4 it counts as F1 0
    y = [0, 1, 2, 0, 1, 2]
    p = [0, 1, 2, 0, 1, 2]
    assert M.macro_f1(y, p) == 1.0
    assert M.macro_f1(y, p, num_classes=4) == pytest.approx(0.75)
    assert M.macro_f1(y, p, labels=[0, 1]) == 1.0


def test_paired_t_matches_scipy():
    rng = np.random.default_rng(1)
    for n in (3, 5, 12):
        a = rng.normal(0.7, 0.02, n)
        b = a - rng.normal(0.01, 0.01, n)
        r = M.paired_t_ci(a - b)
        ref = stats.ttest_rel(a, b)
        assert r["t"] == pytest.approx(ref.statistic, rel=1e-10)
        assert r["p"] == pytest.approx(ref.pvalue, rel=1e-10)
        lo, hi = stats.t.interval(0.95, df=n - 1, loc=np.mean(a - b), scale=stats.sem(a - b))
        assert (r["lo"], r["hi"]) == (pytest.approx(lo, rel=1e-10), pytest.approx(hi, rel=1e-10))
        ci = ref.confidence_interval(0.95)
        assert r["lo"] == pytest.approx(ci.low, rel=1e-10) and r["hi"] == pytest.approx(ci.high, rel=1e-10)


def test_paired_t_three_seed_critical_value():
    r = M.paired_t_ci([0.01, 0.02, 0.03])
    assert r["t_crit"] == pytest.approx(4.302652729911275)


def test_paired_t_degenerate_cases():
    r = M.paired_t_ci([0.02, 0.02, 0.02])
    assert r["lo"] == r["hi"] == pytest.approx(0.02) and r["p"] == 0.0
    r0 = M.paired_t_ci([0.0, 0.0, 0.0])
    assert r0["p"] == 1.0
    r1 = M.paired_t_ci([0.5])
    assert math.isnan(r1["lo"]) and r1["mean"] == 0.5


def test_bootstrap_close_to_scipy_bootstrap():
    rng = np.random.default_rng(2)
    n = 2000
    a = (rng.random(n) < 0.80).astype(float)
    b = (rng.random(n) < 0.78).astype(float)
    r = M.paired_bootstrap_ci(a, b, n_boot=20000)
    ref = stats.bootstrap((a, b), lambda x, y: np.mean(x - y), paired=True, vectorized=False,
                          n_resamples=20000, method="percentile", confidence_level=0.95,
                          random_state=np.random.default_rng(3))
    assert r["mean"] == pytest.approx(np.mean(a - b))
    assert r["lo"] == pytest.approx(ref.confidence_interval.low, abs=0.003)
    assert r["hi"] == pytest.approx(ref.confidence_interval.high, abs=0.003)


def test_bootstrap_deterministic_and_2d():
    rng = np.random.default_rng(4)
    a = rng.random((3, 300)); b = rng.random((3, 300))
    r1 = M.paired_bootstrap_ci(a, b); r2 = M.paired_bootstrap_ci(a, b)
    assert r1 == r2
    assert r1["n_seeds"] == 3 and r1["n_examples"] == 300
    assert r1["mean"] == pytest.approx((a - b).mean())


def test_wilcoxon_matches_scipy_and_reports_floor():
    d = [0.012, -0.004, 0.02, 0.015, 0.007, -0.001]
    r = M.wilcoxon_signed_rank(d)
    ref = stats.wilcoxon(d, method="exact")
    assert r["p"] == pytest.approx(ref.pvalue) and r["stat"] == pytest.approx(ref.statistic)
    r3 = M.wilcoxon_signed_rank([0.01, 0.02, 0.03])
    assert r3["p"] == pytest.approx(0.25) and r3["min_possible_p"] == pytest.approx(0.25)
    assert M.wilcoxon_signed_rank([0, 0, 0])["p"] == 1.0


def test_paired_compare_aligns_seeds():
    a = {27: 0.70, 28: 0.72, 29: 0.71, 30: 0.69}
    b = {27: 0.69, 28: 0.70, 29: 0.71}
    r = M.paired_compare(a, b)
    assert r["seeds"] == [27, 28, 29]
    assert r["diffs"] == pytest.approx([0.01, 0.02, 0.0])
    assert (r["wins"], r["losses"], r["ties"]) == (2, 0, 1)
    assert r["missing_b"] == [30]


@pytest.mark.parametrize("lo,hi,direction,margin,expected", [
    (0.01, 0.03, ">", None, "supported"),
    (-0.01, 0.03, ">", None, "not supported"),
    (-0.03, -0.01, ">", None, "opposite"),
    (-0.03, -0.01, "<", None, "supported"),
    (-0.005, 0.008, "≈", 0.01, "supported"),
    (-0.005, 0.015, "≈", 0.01, "not supported"),
    (0.02, 0.03, "≈", 0.01, "opposite"),
])
def test_cell_verdict(lo, hi, direction, margin, expected):
    assert M.cell_verdict(lo, hi, direction, margin) == expected


def test_overall_verdict():
    assert M.overall_verdict(["supported", "supported"]) == "supported"
    assert M.overall_verdict(["supported", "not supported"]) == "mixed"
    assert M.overall_verdict(["opposite", "not supported"]) == "not supported"
    with pytest.raises(ValueError):
        M.cell_verdict(0, 1, "≈", None)
