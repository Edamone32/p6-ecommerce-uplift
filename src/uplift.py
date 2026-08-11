"""Uplift modelling: four meta-learners, evaluated against ground truth.

THE PROBLEM WITH A CHURN MODEL
------------------------------
A propensity model answers "who will convert?" and you send the discount to the
top decile. But the top decile is full of **sure things** — people who would have
converted anyway — so the discount is pure margin loss. Worse, it contains
**sleeping dogs**, whom the email actively puts off.

Uplift answers the different question "who converts *because of* the discount?":
    tau(x) = E[Y | do(T=1), x] - E[Y | do(T=0), x]

THE FOUR LEARNERS
-----------------
  S-learner   one model on (X, T); tau = f(X,1) - f(X,0).
              Cheap, and shares statistical strength across arms. Its known
              failure: with many features the tree rarely splits on T at all,
              and tau collapses towards 0. Watch for that in the results.
  T-learner   two independent models, one per arm; tau = f1(X) - f0(X).
              No shrinkage towards zero, but each model sees half the data and
              their independent errors ADD into the difference — noisy when the
              true effect is small relative to the baseline.
  X-learner   T-learner, then impute each unit's counterfactual, then regress
              the imputed effect on X in each arm, then blend by propensity.
              Designed for unbalanced arms; here the arms are 50/50 so its
              advantage should be modest — a prediction worth stating in advance.
  Class-transformation (Lai / Jaskowski): relabel
              Z = 1 if (T=1,Y=1) or (T=0,Y=0), else 0
              and fit ONE ordinary classifier. Under 50/50 randomisation
              tau = 2*P(Z=1|X) - 1 exactly. Elegant, and it turns an uplift
              problem into a plain classification problem.

EVALUATION
----------
Qini and AUUC are the standard, and both are computed here. But this dataset
carries the oracle `_true_tau`, so the honest checks are also available:
  * Spearman correlation between estimated and true uplift
  * how much of the ORACLE's targeting profit each model captures
That combination — the indirect metric everyone reports, plus the direct one
almost nobody can — is the point of the project.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from features import FEATURE_COLS

SEED = 11


def _model(**kw):
    import lightgbm as lgb
    return lgb.LGBMClassifier(
        n_estimators=kw.pop("n_estimators", 300), learning_rate=0.05,
        num_leaves=31, min_child_samples=60, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, verbose=-1, n_jobs=-1, random_state=SEED, **kw)


# --------------------------------------------------------------------------- #
def s_learner(Xtr, ttr, ytr, Xte):
    Xa = np.column_stack([Xtr, ttr])
    m = _model().fit(Xa, ytr)
    p1 = m.predict_proba(np.column_stack([Xte, np.ones(len(Xte))]))[:, 1]
    p0 = m.predict_proba(np.column_stack([Xte, np.zeros(len(Xte))]))[:, 1]
    return p1 - p0


def t_learner(Xtr, ttr, ytr, Xte):
    m1 = _model().fit(Xtr[ttr == 1], ytr[ttr == 1])
    m0 = _model().fit(Xtr[ttr == 0], ytr[ttr == 0])
    return m1.predict_proba(Xte)[:, 1] - m0.predict_proba(Xte)[:, 1]


def x_learner(Xtr, ttr, ytr, Xte):
    from sklearn.ensemble import GradientBoostingRegressor
    m1 = _model().fit(Xtr[ttr == 1], ytr[ttr == 1])
    m0 = _model().fit(Xtr[ttr == 0], ytr[ttr == 0])
    # impute each unit's missing potential outcome with the other arm's model
    d1 = ytr[ttr == 1] - m0.predict_proba(Xtr[ttr == 1])[:, 1]
    d0 = m1.predict_proba(Xtr[ttr == 0])[:, 1] - ytr[ttr == 0]
    g1 = GradientBoostingRegressor(random_state=SEED, max_depth=3,
                                   n_estimators=200).fit(Xtr[ttr == 1], d1)
    g0 = GradientBoostingRegressor(random_state=SEED, max_depth=3,
                                   n_estimators=200).fit(Xtr[ttr == 0], d0)
    # blend by the propensity score e(x). With 50/50 randomisation e(x)=0.5 and
    # this is a simple average; the weighting matters when the arms are
    # unbalanced, which is the case X-learner was built for.
    e = _model(n_estimators=150).fit(Xtr, ttr).predict_proba(Xte)[:, 1]
    return e * g0.predict(Xte) + (1 - e) * g1.predict(Xte)


def class_transformation(Xtr, ttr, ytr, Xte):
    z = ((ttr == 1) & (ytr == 1)) | ((ttr == 0) & (ytr == 0))
    m = _model().fit(Xtr, z.astype(int))
    return 2 * m.predict_proba(Xte)[:, 1] - 1


def propensity_baseline(Xtr, ttr, ytr, Xte):
    """The model a team without a causal framing would actually build:
    P(convert | treated). Included so the comparison is against what people
    really do, not a straw man."""
    m = _model().fit(Xtr[ttr == 1], ytr[ttr == 1])
    return m.predict_proba(Xte)[:, 1]


LEARNERS = {
    "propensity (not causal)": propensity_baseline,
    "s_learner": s_learner,
    "t_learner": t_learner,
    "x_learner": x_learner,
    "class_transformation": class_transformation,
}


# --------------------------------------------------------------------------- #
def qini_curve(score: np.ndarray, t: np.ndarray, y: np.ndarray, n_points: int = 100):
    """Qini curve: incremental conversions gained by targeting the top-k.

        Qini(k) = Y1(k) - Y0(k) * N1(k)/N0(k)

    The N1/N0 rescaling is what makes it valid: within the top-k by score the
    treated and control counts differ by chance, so the control conversions must
    be scaled up to the treated group's size before subtracting.
    """
    order = np.argsort(-score)
    t, y = t[order], y[order]
    n = len(t)
    ks = np.unique(np.linspace(1, n, n_points).astype(int))
    ct1 = np.cumsum(t == 1)
    ct0 = np.cumsum(t == 0)
    cy1 = np.cumsum((t == 1) * y)
    cy0 = np.cumsum((t == 0) * y)
    q = []
    for k in ks:
        n1, n0 = ct1[k - 1], ct0[k - 1]
        q.append(cy1[k - 1] - (cy0[k - 1] * n1 / n0 if n0 > 0 else 0.0))
    return ks / n, np.array(q)


def qini_coefficient(score, t, y) -> float:
    """Area between the Qini curve and the random-targeting diagonal,
    normalised by the total incremental conversions. Higher is better; 0 means
    the ranking is no better than random."""
    x, q = qini_curve(score, t, y)
    total = q[-1]
    if abs(total) < 1e-12:
        return 0.0
    random_line = x * total
    return float(np.trapezoid(q - random_line, x) / abs(total))


def auuc(score, t, y) -> float:
    """Area under the uplift curve, normalised the same way. Differs from Qini
    only in using the average uplift rather than the incremental count, so it is
    less sensitive to the size of the targeted group."""
    x, q = qini_curve(score, t, y)
    return float(np.trapezoid(q, x) / (abs(q[-1]) + 1e-12))


def targeting_profit(score, true_tau, value: float = 100.0,
                     cost: float = 12.0, frac: float = 0.3) -> float:
    """Profit from targeting the top `frac` by score, using the ORACLE effect.

        profit = sum over targeted of (true_tau * value - cost)

    This is the number a business cares about, and it is only computable because
    the simulator carries both potential outcomes.
    """
    k = max(int(frac * len(score)), 1)
    idx = np.argsort(-score)[:k]
    return float((true_tau[idx] * value - cost).sum())


# --------------------------------------------------------------------------- #
def main() -> None:
    from features import build
    from pathlib import Path
    from scipy.stats import spearmanr

    REPORTS = Path(__file__).resolve().parents[1] / "reports"
    REPORTS.mkdir(exist_ok=True)

    df = build()
    X = df[FEATURE_COLS].to_numpy(dtype=float)
    X = np.nan_to_num(X, nan=-1.0)
    t = df["treated"].to_numpy()
    y = df["converted"].to_numpy()
    tau_true = df["_true_tau"].to_numpy()

    # Stratify on the treatment so both splits keep the 50/50 randomisation.
    itr, ite = train_test_split(np.arange(len(df)), test_size=0.3,
                                random_state=SEED, stratify=t)
    print(f"train {len(itr):,}  test {len(ite):,}   "
          f"treated share {t.mean():.3f}\n")

    ate = y[t == 1].mean() - y[t == 0].mean()
    se = np.sqrt(y[t == 1].var() / (t == 1).sum() + y[t == 0].var() / (t == 0).sum())
    print(f"ATE (difference in means) = {ate:+.4f}  +/- {1.96 * se:.4f} (95% CI)")
    print(f"true ATE (oracle)         = {tau_true.mean():+.4f}")
    print(f"customers with true tau < 0 = {(tau_true < 0).mean():.1%}\n")

    rows, curves = [], {}
    for name, fn in LEARNERS.items():
        s = fn(X[itr], t[itr], y[itr], X[ite])
        rho = spearmanr(s, tau_true[ite]).statistic
        rows.append({
            "learner": name,
            "qini": qini_coefficient(s, t[ite], y[ite]),
            "auuc": auuc(s, t[ite], y[ite]),
            "spearman_vs_true_tau": rho,
            "pearson_vs_true_tau": float(np.corrcoef(s, tau_true[ite])[0, 1]),
            "mean_pred_tau": float(s.mean()),
            "std_pred_tau": float(s.std()),
            "profit_top30pct": targeting_profit(s, tau_true[ite]),
            "true_tau_of_targeted": float(tau_true[ite][np.argsort(-s)[:int(0.3 * len(ite))]].mean()),
        })
        curves[name] = qini_curve(s, t[ite], y[ite])

    # oracle and random reference points
    rows.append({"learner": "ORACLE (true tau)",
                 "qini": qini_coefficient(tau_true[ite], t[ite], y[ite]),
                 "auuc": auuc(tau_true[ite], t[ite], y[ite]),
                 "spearman_vs_true_tau": 1.0, "pearson_vs_true_tau": 1.0,
                 "mean_pred_tau": float(tau_true[ite].mean()),
                 "std_pred_tau": float(tau_true[ite].std()),
                 "profit_top30pct": targeting_profit(tau_true[ite], tau_true[ite]),
                 "true_tau_of_targeted": float(
                     tau_true[ite][np.argsort(-tau_true[ite])[:int(0.3 * len(ite))]].mean())})
    rng = np.random.default_rng(SEED)
    r = rng.random(len(ite))
    rows.append({"learner": "random targeting",
                 "qini": qini_coefficient(r, t[ite], y[ite]), "auuc": auuc(r, t[ite], y[ite]),
                 "spearman_vs_true_tau": float(spearmanr(r, tau_true[ite]).statistic),
                 "pearson_vs_true_tau": float(np.corrcoef(r, tau_true[ite])[0, 1]),
                 "mean_pred_tau": np.nan, "std_pred_tau": np.nan,
                 "profit_top30pct": targeting_profit(r, tau_true[ite]),
                 "true_tau_of_targeted": float(tau_true[ite][np.argsort(-r)[:int(0.3 * len(ite))]].mean())})

    res = pd.DataFrame(rows)
    res["pct_of_oracle_profit"] = 100 * res["profit_top30pct"] / \
        res.loc[res.learner == "ORACLE (true tau)", "profit_top30pct"].iloc[0]
    res = res.sort_values("qini", ascending=False)
    res.to_csv(REPORTS / "uplift_results.csv", index=False)

    print("=" * 96)
    print("UPLIFT LEARNERS — test set")
    print("=" * 96)
    print(res[["learner", "qini", "auuc", "spearman_vs_true_tau", "mean_pred_tau",
               "std_pred_tau", "true_tau_of_targeted", "pct_of_oracle_profit"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    prop = res[res.learner == "propensity (not causal)"].iloc[0]
    best = res[~res.learner.isin(["ORACLE (true tau)", "random targeting",
                                  "propensity (not causal)"])].iloc[0]
    print(f"\n>>> targeting the top 30% by PROPENSITY reaches customers whose mean")
    print(f"    true uplift is {prop['true_tau_of_targeted']:+.4f}")
    print(f">>> targeting by {best['learner']} reaches mean true uplift "
          f"{best['true_tau_of_targeted']:+.4f}")
    print(f"    -> {best['pct_of_oracle_profit']:.0f}% of the oracle's profit "
          f"vs {prop['pct_of_oracle_profit']:.0f}% for the propensity model")

    # save the Qini curves for plotting
    cd = pd.DataFrame({"fraction": curves["t_learner"][0]})
    for k, (x, q) in curves.items():
        cd[k] = q
    cd.to_csv(REPORTS / "qini_curves.csv", index=False)

    # ---- who does each model target? --------------------------------------
    s_best = LEARNERS[best["learner"]](X[itr], t[itr], y[itr], X[ite])
    s_prop = propensity_baseline(X[itr], t[itr], y[itr], X[ite])
    k = int(0.3 * len(ite))
    seg = df.iloc[ite]["_true_segment"].to_numpy()
    comp = pd.DataFrame({
        "targeted_by_uplift": pd.Series(seg[np.argsort(-s_best)[:k]]).value_counts(normalize=True),
        "targeted_by_propensity": pd.Series(seg[np.argsort(-s_prop)[:k]]).value_counts(normalize=True),
        "population": pd.Series(seg).value_counts(normalize=True),
    }).fillna(0)
    comp.to_csv(REPORTS / "targeting_composition.csv")
    print("\nWHO GETS TARGETED (top 30%), by true response type:")
    print(comp.to_string(float_format=lambda v: f"{v:.1%}"))


if __name__ == "__main__":
    main()
