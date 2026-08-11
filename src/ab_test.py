"""Experiment design: power, MDE, sample size, the peeking problem, and CUPED.

This is the half of "product data science" that has nothing to do with models,
and it is what a Meesho/Flipkart interview will actually probe. Four things,
each demonstrated by simulation rather than asserted from a formula.

  1. POWER AND MDE. For a two-proportion test,
         n per arm = (z_{1-a/2} + z_{1-b})^2 * (p1(1-p1) + p2(1-p2)) / (p2-p1)^2
     The interesting direction is inverted: given the traffic you have, what is
     the smallest effect you could detect? Most experiments that "failed" were
     simply underpowered, and the MDE tells you that BEFORE you run them.

  2. THE PEEKING PROBLEM. Checking a fixed-horizon test daily and stopping at
     the first p < 0.05 inflates the false-positive rate far above 5%. Simulated
     here under a true null, so the number is measured.

  3. SEQUENTIAL TESTING. An always-valid alternative (alpha spending) that lets
     you look continuously without inflating alpha, at the cost of power.

  4. CUPED. Variance reduction using a pre-experiment covariate:
         Y_adj = Y - theta*(X - E[X]),   theta = cov(X,Y)/var(X)
     Unbiased for the treatment effect, and it cuts the standard error by
     sqrt(1 - rho^2). At rho = 0.5 that is a 13% narrower CI for free — or
     equivalently ~25% less traffic for the same power.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


# --------------------------------------------------------------------------- #
def sample_size(p_control: float, mde_relative: float, alpha: float = 0.05,
                power: float = 0.80, two_sided: bool = True) -> int:
    """Per-arm sample size for a two-proportion z-test."""
    p1 = p_control
    p2 = p_control * (1 + mde_relative)
    za = stats.norm.ppf(1 - alpha / (2 if two_sided else 1))
    zb = stats.norm.ppf(power)
    num = (za * np.sqrt(2 * p1 * (1 - p1)) + zb * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return int(np.ceil(num / (p2 - p1) ** 2))


def mde(n_per_arm: int, p_control: float, alpha: float = 0.05,
        power: float = 0.80) -> float:
    """Smallest *relative* lift detectable with the traffic you actually have."""
    za = stats.norm.ppf(1 - alpha / 2)
    zb = stats.norm.ppf(power)
    se = np.sqrt(2 * p_control * (1 - p_control) / n_per_arm)
    return float((za + zb) * se / p_control)


def two_proportion_test(y_c: np.ndarray, y_t: np.ndarray) -> dict:
    n_c, n_t = len(y_c), len(y_t)
    p_c, p_t = y_c.mean(), y_t.mean()
    p_pool = (y_c.sum() + y_t.sum()) / (n_c + n_t)
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / n_c + 1 / n_t))
    z = (p_t - p_c) / se if se > 0 else 0.0
    se_diff = np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    return {"p_control": p_c, "p_treatment": p_t, "absolute_lift": p_t - p_c,
            "relative_lift": (p_t - p_c) / p_c if p_c else np.nan,
            "z": z, "p_value": 2 * (1 - stats.norm.cdf(abs(z))),
            "ci_low": (p_t - p_c) - 1.96 * se_diff,
            "ci_high": (p_t - p_c) + 1.96 * se_diff}


# --------------------------------------------------------------------------- #
def simulate_peeking(p: float = 0.10, n_final: int = 20_000, n_looks: int = 20,
                     n_sims: int = 2000, alpha: float = 0.05,
                     seed: int = 0) -> dict:
    """False-positive rate when you stop at the first significant look.

    Simulated under a TRUE NULL (both arms identical), so every rejection is a
    false positive by construction.
    """
    rng = np.random.default_rng(seed)
    checkpoints = np.linspace(n_final // n_looks, n_final, n_looks).astype(int)
    fixed_fp = peek_fp = 0
    for _ in range(n_sims):
        c = rng.binomial(1, p, n_final)
        t = rng.binomial(1, p, n_final)      # NO true effect
        stopped = False
        for k in checkpoints:
            if two_proportion_test(c[:k], t[:k])["p_value"] < alpha:
                stopped = True
                break
        peek_fp += stopped
        fixed_fp += two_proportion_test(c, t)["p_value"] < alpha
    return {"n_looks": n_looks, "nominal_alpha": alpha,
            "fixed_horizon_fp_rate": fixed_fp / n_sims,
            "peeking_fp_rate": peek_fp / n_sims,
            "inflation_factor": (peek_fp / max(fixed_fp, 1))}


def alpha_spending_bound(k: int, n_looks: int, alpha: float = 0.05) -> float:
    """O'Brien-Fleming-style boundary: very strict early, approaching alpha at
    the end. Lets you stop early for a large effect without inflating alpha."""
    t = k / n_looks
    z = stats.norm.ppf(1 - alpha / 2) / np.sqrt(max(t, 1e-9))
    return float(2 * (1 - stats.norm.cdf(z)))


def simulate_sequential(p: float = 0.10, n_final: int = 20_000, n_looks: int = 20,
                        n_sims: int = 2000, alpha: float = 0.05,
                        seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    checkpoints = np.linspace(n_final // n_looks, n_final, n_looks).astype(int)
    fp = 0
    for _ in range(n_sims):
        c = rng.binomial(1, p, n_final)
        t = rng.binomial(1, p, n_final)
        for i, k in enumerate(checkpoints, start=1):
            if two_proportion_test(c[:k], t[:k])["p_value"] < alpha_spending_bound(i, n_looks, alpha):
                fp += 1
                break
    return {"sequential_fp_rate": fp / n_sims, "nominal_alpha": alpha}


# --------------------------------------------------------------------------- #
def cuped(y: np.ndarray, x_pre: np.ndarray, t: np.ndarray) -> dict:
    """CUPED variance reduction. `x_pre` MUST be pre-experiment.

    Using a post-treatment covariate here would be a textbook collider/mediator
    bug: it absorbs part of the treatment effect and biases the estimate towards
    zero. The 'pre' in pre-experiment covariate is the whole assumption.
    """
    theta = np.cov(x_pre, y)[0, 1] / np.var(x_pre)
    y_adj = y - theta * (x_pre - x_pre.mean())
    plain = two_proportion_test(y[t == 0], y[t == 1])
    d_adj = y_adj[t == 1].mean() - y_adj[t == 0].mean()
    se_adj = np.sqrt(y_adj[t == 1].var() / (t == 1).sum()
                     + y_adj[t == 0].var() / (t == 0).sum())
    se_plain = (plain["ci_high"] - plain["ci_low"]) / (2 * 1.96)
    rho = float(np.corrcoef(x_pre, y)[0, 1])
    return {"theta": float(theta), "corr_pre_post": rho,
            "effect_plain": plain["absolute_lift"], "se_plain": se_plain,
            "effect_cuped": float(d_adj), "se_cuped": float(se_adj),
            "se_reduction": 1 - se_adj / se_plain,
            "predicted_reduction": 1 - np.sqrt(1 - rho ** 2),
            "traffic_saving": 1 - (se_adj / se_plain) ** 2}


# --------------------------------------------------------------------------- #
def main() -> None:
    import json
    from pathlib import Path

    import pandas as pd

    from features import build

    REPORTS = Path(__file__).resolve().parents[1] / "reports"
    df = build()
    y = df["converted"].to_numpy()
    t = df["treated"].to_numpy()
    out = {}

    print("=" * 78)
    print("1. DESIGN — how big does the experiment need to be?")
    print("=" * 78)
    p_c = float(y[t == 0].mean())
    print(f"   baseline conversion (control) = {p_c:.4f}")
    rows = []
    for lift in [0.02, 0.05, 0.10, 0.20, 0.50]:
        n = sample_size(p_c, lift)
        rows.append({"relative_lift": lift, "n_per_arm": n, "total_n": 2 * n})
        print(f"   to detect a {lift:>5.0%} relative lift at 80% power: "
              f"{n:>10,} per arm ({2 * n:,} total)")
    out["sample_size"] = rows
    n_have = int((t == 0).sum())
    print(f"\n   with the {n_have:,} customers per arm actually available,")
    print(f"   the MDE is {mde(n_have, p_c):.2%} relative "
          f"({mde(n_have, p_c) * p_c:.4f} absolute)")
    out["mde_at_current_n"] = float(mde(n_have, p_c))

    print("\n" + "=" * 78)
    print("2. RESULT — the campaign as a fixed-horizon test")
    print("=" * 78)
    r = two_proportion_test(y[t == 0], y[t == 1])
    out["result"] = r
    print(f"   control {r['p_control']:.4f}   treatment {r['p_treatment']:.4f}")
    print(f"   absolute lift {r['absolute_lift']:+.4f}  "
          f"95% CI [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]")
    print(f"   relative lift {r['relative_lift']:+.2%}   "
          f"z = {r['z']:.2f}   p = {r['p_value']:.2e}")
    print("   guardrails to check before shipping: unsubscribe rate, margin per")
    print("   order, support-ticket rate. A conversion win that raises")
    print("   unsubscribes is not a win.")

    print("\n" + "=" * 78)
    print("3. THE PEEKING PROBLEM (simulated under a TRUE NULL)")
    print("=" * 78)
    pk = simulate_peeking()
    sq = simulate_sequential()
    out["peeking"] = {**pk, **sq}
    print(f"   fixed horizon, one look at the end : false positives "
          f"{pk['fixed_horizon_fp_rate']:.1%}  (nominal 5%)")
    print(f"   peeking {pk['n_looks']}x, stop at first p<0.05  : false positives "
          f"{pk['peeking_fp_rate']:.1%}  <- {pk['peeking_fp_rate'] / 0.05:.1f}x the nominal rate")
    print(f"   O'Brien-Fleming alpha spending      : false positives "
          f"{sq['sequential_fp_rate']:.1%}  (controlled)")
    print("\n   This is why 'we stopped the test early because it hit")
    print("   significance' is a red flag, not good judgement.")

    print("\n" + "=" * 78)
    print("4. CUPED — variance reduction with a pre-experiment covariate")
    print("=" * 78)
    # pre-period frequency: computed strictly before the campaign in features.py
    x_pre = df["frequency"].to_numpy(dtype=float)
    c = cuped(y, x_pre, t)
    out["cuped"] = c
    print(f"   covariate: pre-period order frequency, corr with outcome "
          f"{c['corr_pre_post']:+.3f}")
    print(f"   theta = {c['theta']:.4f}")
    print(f"   effect  plain {c['effect_plain']:+.4f} (se {c['se_plain']:.5f})")
    print(f"   effect  CUPED {c['effect_cuped']:+.4f} (se {c['se_cuped']:.5f})")
    print(f"   se reduction {c['se_reduction']:.1%}  "
          f"(theory predicts {c['predicted_reduction']:.1%} at this correlation)")
    print(f"   equivalent traffic saving for the same power: "
          f"{c['traffic_saving']:.1%}")
    print("   the point estimate barely moves — CUPED reduces VARIANCE, it does")
    print("   not change the estimand. If it moved the estimate a lot, the")
    print("   covariate is not really pre-experiment.")

    (REPORTS / "ab_test.json").write_text(json.dumps(out, indent=2, default=float))
    pd.DataFrame(rows).to_csv(REPORTS / "sample_size.csv", index=False)
    print(f"\nwrote {REPORTS / 'ab_test.json'}")


if __name__ == "__main__":
    main()
