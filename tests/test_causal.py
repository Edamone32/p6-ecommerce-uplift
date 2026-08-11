"""Tests for the causal and statistical machinery.

These check the things that would be *silently* wrong: an uplift metric that
does not actually measure uplift, a feature that leaks the outcome, a power
calculation that disagrees with simulation.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ab_test import (cuped, mde, sample_size, simulate_peeking,  # noqa: E402
                     two_proportion_test)
from features import FEATURE_COLS, FORBIDDEN                     # noqa: E402
from uplift import auuc, qini_coefficient, qini_curve            # noqa: E402


# ------------------------------------------------------------------- leakage
def test_no_outcome_or_treatment_in_the_feature_list():
    """The single most important test in this project. `_true_tau` as a feature
    would give a perfect Qini and a meaningless project."""
    for f in FORBIDDEN:
        assert f not in FEATURE_COLS
    assert not any(f.startswith("_") for f in FEATURE_COLS)


def test_features_are_computed_before_the_campaign():
    import features as F
    assert "order_purchase_day < 730" in F.FEATURE_SQL.replace("  ", " ") or \
        f"order_purchase_day < {F.CUTOFF_DAY}" in F.FEATURE_SQL


# --------------------------------------------------------------------- qini
def test_qini_of_random_targeting_is_about_zero():
    rng = np.random.default_rng(0)
    n = 20000
    t = rng.binomial(1, 0.5, n)
    y = rng.binomial(1, 0.1 + 0.05 * t)
    assert abs(qini_coefficient(rng.random(n), t, y)) < 0.15


def test_qini_of_a_perfect_ranking_beats_random():
    rng = np.random.default_rng(0)
    n = 20000
    tau = rng.random(n) ** 3                    # a few strong responders
    t = rng.binomial(1, 0.5, n)
    y = rng.binomial(1, np.clip(0.1 + tau * t, 0, 1))
    assert qini_coefficient(tau, t, y) > qini_coefficient(rng.random(n), t, y) + 0.2


def test_qini_curve_ends_at_the_total_incremental_conversions():
    rng = np.random.default_rng(1)
    n = 10000
    t = rng.binomial(1, 0.5, n)
    y = rng.binomial(1, 0.2 + 0.1 * t)
    _, q = qini_curve(rng.random(n), t, y)
    n1, n0 = (t == 1).sum(), (t == 0).sum()
    expected = y[t == 1].sum() - y[t == 0].sum() * n1 / n0
    assert q[-1] == pytest.approx(expected, rel=0.02)


def test_reversing_a_ranking_reverses_the_sign_of_qini():
    rng = np.random.default_rng(2)
    n = 20000
    tau = rng.random(n)
    t = rng.binomial(1, 0.5, n)
    y = rng.binomial(1, np.clip(0.1 + 0.4 * tau * t, 0, 1))
    assert qini_coefficient(tau, t, y) > 0
    assert qini_coefficient(-tau, t, y) < 0


# ---------------------------------------------------------------- power ---
def test_sample_size_matches_a_simulation():
    """The formula and a Monte-Carlo power simulation must agree. If they do
    not, one of them is wrong and it is usually the formula's continuity
    correction."""
    rng = np.random.default_rng(0)
    p, lift = 0.10, 0.20
    n = sample_size(p, lift, power=0.80)
    hits = 0
    for _ in range(600):
        c = rng.binomial(1, p, n)
        t = rng.binomial(1, p * (1 + lift), n)
        hits += two_proportion_test(c, t)["p_value"] < 0.05
    assert 0.72 < hits / 600 < 0.88, f"achieved power {hits / 600:.2f} at n={n}"


def test_mde_and_sample_size_are_inverses():
    p = 0.12
    n = sample_size(p, 0.10)
    assert mde(n, p) == pytest.approx(0.10, rel=0.03)


def test_sample_size_scales_as_the_inverse_square_of_the_effect():
    p = 0.10
    assert sample_size(p, 0.05) / sample_size(p, 0.10) == pytest.approx(4, rel=0.15)


# --------------------------------------------------------------- peeking --
def test_peeking_inflates_the_false_positive_rate():
    r = simulate_peeking(n_sims=400, n_looks=10, seed=3)
    assert r["fixed_horizon_fp_rate"] < 0.09
    assert r["peeking_fp_rate"] > 0.12


# ----------------------------------------------------------------- cuped --
def test_cuped_reduces_variance_without_moving_the_estimate():
    rng = np.random.default_rng(0)
    n = 40000
    x_pre = rng.normal(0, 1, n)                    # pre-experiment covariate
    t = rng.binomial(1, 0.5, n)
    base = 0.2 + 0.08 * x_pre
    y = rng.binomial(1, np.clip(base + 0.03 * t, 0, 1))
    c = cuped(y.astype(float), x_pre, t)
    assert c["se_cuped"] < c["se_plain"]
    assert abs(c["effect_cuped"] - c["effect_plain"]) < 0.004
    # theory: se ratio = sqrt(1 - rho^2)
    assert c["se_reduction"] == pytest.approx(c["predicted_reduction"], abs=0.03)


def test_cuped_theta_is_the_regression_coefficient():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 2, 20000)
    y = 3 * x + rng.normal(0, 1, 20000)
    t = rng.binomial(1, 0.5, 20000)
    assert cuped(y, x, t)["theta"] == pytest.approx(3.0, rel=0.05)


# -------------------------------------------------------------- inference --
def test_two_proportion_ci_covers_the_truth_at_the_nominal_rate():
    rng = np.random.default_rng(0)
    covered = 0
    for _ in range(400):
        c = rng.binomial(1, 0.10, 4000)
        t = rng.binomial(1, 0.13, 4000)
        r = two_proportion_test(c, t)
        covered += r["ci_low"] <= 0.03 <= r["ci_high"]
    assert 0.90 < covered / 400 < 0.99
