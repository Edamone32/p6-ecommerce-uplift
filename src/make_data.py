"""Olist-schema e-commerce data, plus a randomised marketing campaign.

THE ONE THING THIS GENERATOR BUYS THAT REAL DATA CANNOT
--------------------------------------------------------
Uplift modelling estimates an individual treatment effect
tau(x) = E[Y | do(T=1), x] - E[Y | do(T=0), x].
It is fundamentally unverifiable on real data, because for any one customer you
observe exactly one of the two outcomes — the fundamental problem of causal
inference. Every real-world uplift evaluation is therefore indirect (Qini, AUUC),
and those curves can look fine for a model that has learned nothing causal.

Here BOTH potential outcomes are simulated, so `true_tau` is a column. That lets
`src/uplift.py` report the thing no Kaggle notebook can: the actual correlation
between estimated and true uplift, and how far the Qini-based ranking is from the
oracle ranking. Being able to say "my Qini said 0.041 and the true correlation
was 0.62" is a much stronger claim than a Qini number alone.

FOUR RESPONSE TYPES (the standard uplift taxonomy)
--------------------------------------------------
  persuadables   buy only if treated            <- the ONLY group worth a discount
  sure things    buy either way                 <- discount is pure margin loss
  lost causes    buy neither way                <- discount is wasted
  sleeping dogs  buy only if NOT treated        <- discount actively loses money
A churn/propensity model ranks by P(buy | treated) and therefore promotes sure
things. An uplift model ranks by the difference. That distinction is the entire
point of the project, and the sleeping-dogs group is what makes it more than a
rhetorical one.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
DATA.mkdir(parents=True, exist_ok=True)

STATES = ["SP", "RJ", "MG", "RS", "PR", "SC", "BA", "GO", "PE", "CE"]
CATEGORIES = ["bed_bath_table", "health_beauty", "sports_leisure", "furniture_decor",
              "computers_accessories", "housewares", "watches_gifts", "telephony",
              "garden_tools", "auto", "toys", "cool_stuff"]


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def main(n_customers: int = 40_000, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)

    # ---------------- customers --------------------------------------------
    cust = pd.DataFrame({
        "customer_id": [f"C{i:06d}" for i in range(n_customers)],
        "customer_state": rng.choice(STATES, n_customers,
                                     p=np.array([42, 13, 12, 5.5, 5, 3.6, 3.4,
                                                 2.2, 1.8, 1.5]) / 90.0),
        "signup_day": rng.integers(0, 700, n_customers),
    })

    # latent engagement drives how many orders a customer places
    engagement = rng.normal(0, 1, n_customers)
    n_orders = rng.poisson(np.clip(np.exp(0.95 + 0.55 * engagement), 0.35, 18))
    n_orders = np.clip(n_orders, 0, 25)

    # ---------------- orders + items + payments + reviews -------------------
    owner = np.repeat(cust["customer_id"].to_numpy(), n_orders)
    eng_o = np.repeat(engagement, n_orders)
    m = len(owner)
    order_ids = np.array([f"O{i:07d}" for i in range(m)])
    signup = np.repeat(cust["signup_day"].to_numpy(), n_orders)
    purchase_day = signup + rng.integers(0, 700, m)
    purchase_day = np.clip(purchase_day, 0, 730)

    n_items = rng.choice([1, 2, 3, 4, 5], m, p=[0.70, 0.18, 0.07, 0.03, 0.02])
    price_per = np.exp(rng.normal(4.2 + 0.10 * eng_o, 0.85, m))
    freight = price_per * rng.uniform(0.05, 0.30, m)

    # delivery time drives the review score, which drives churn — the causal
    # chain that makes this dataset interesting rather than a table of numbers
    approved = purchase_day + rng.exponential(0.6, m)
    est_delivery = purchase_day + rng.integers(8, 30, m)
    actual_delivery = purchase_day + rng.gamma(3.2, 3.4, m) + \
        np.where(np.isin(np.repeat(cust["customer_state"].to_numpy(), n_orders),
                         ["SP", "RJ", "MG"]), 0, 4.5)
    late_days = actual_delivery - est_delivery
    review = np.clip(np.round(
        5 - 0.16 * np.maximum(late_days, 0) + rng.normal(0, 0.75, m)), 1, 5)

    orders = pd.DataFrame({
        "order_id": order_ids, "customer_id": owner, "order_status": "delivered",
        "order_purchase_day": purchase_day.round(2),
        "order_approved_day": approved.round(2),
        "order_estimated_delivery_day": est_delivery,
        "order_delivered_customer_day": actual_delivery.round(2),
    })
    items = pd.DataFrame({
        "order_id": np.repeat(order_ids, n_items),
        "order_item_id": np.concatenate([np.arange(1, k + 1) for k in n_items]),
        "product_id": [f"P{i:05d}" for i in rng.integers(0, 5000, n_items.sum())],
        "seller_id": [f"S{i:04d}" for i in rng.integers(0, 800, n_items.sum())],
        "price": np.round(np.repeat(price_per, n_items) *
                          rng.uniform(0.8, 1.2, n_items.sum()), 2),
        "freight_value": np.round(np.repeat(freight, n_items) /
                                  np.repeat(n_items, n_items), 2),
    })
    payments = pd.DataFrame({
        "order_id": order_ids,
        "payment_type": rng.choice(["credit_card", "boleto", "voucher", "debit_card"],
                                   m, p=[0.74, 0.19, 0.05, 0.02]),
        "payment_installments": rng.choice([1, 2, 3, 4, 6, 8, 10], m,
                                           p=[.50, .12, .12, .08, .09, .05, .04]),
        "payment_value": np.round(price_per * n_items + freight, 2),
    })
    reviews = pd.DataFrame({
        "order_id": order_ids, "review_score": review.astype(int),
        "review_creation_day": (actual_delivery + rng.uniform(0, 5, m)).round(2),
    })
    products = pd.DataFrame({
        "product_id": [f"P{i:05d}" for i in range(5000)],
        "product_category_name": rng.choice(CATEGORIES, 5000),
        "product_weight_g": rng.gamma(2, 900, 5000).round(0),
    })

    # ---------------- the campaign experiment -------------------------------
    # Randomised 50/50. Randomisation is what makes the naive difference in
    # means an unbiased ATE estimate; on observational data every model below
    # would need a propensity adjustment first, and none of the uplift learners
    # would be identified without an unconfoundedness assumption.
    treated = rng.binomial(1, 0.5, n_customers)

    recency = np.full(n_customers, 999.0)
    last = orders.groupby("customer_id")["order_purchase_day"].max()
    recency[cust["customer_id"].isin(last.index)] = (
        730 - last.reindex(cust["customer_id"]).to_numpy())[
        cust["customer_id"].isin(last.index)]
    recency = np.nan_to_num(recency, nan=999.0)
    freq = n_orders.astype(float)
    monetary = np.zeros(n_customers)
    spend = payments.merge(orders[["order_id", "customer_id"]], on="order_id") \
        .groupby("customer_id")["payment_value"].sum()
    monetary[:] = spend.reindex(cust["customer_id"]).fillna(0).to_numpy()
    mean_review = reviews.merge(orders[["order_id", "customer_id"]], on="order_id") \
        .groupby("customer_id")["review_score"].mean() \
        .reindex(cust["customer_id"]).fillna(3.0).to_numpy()

    # price sensitivity: a SECOND latent, only weakly related to engagement.
    # Customers who split payments into many installments and tolerate high
    # freight-to-price ratios are the ones a discount actually moves.
    inst = payments.merge(orders[["order_id", "customer_id"]], on="order_id")         .groupby("customer_id")["payment_installments"].mean()         .reindex(cust["customer_id"]).fillna(1.0).to_numpy()
    frr = items.merge(orders[["order_id", "customer_id"]], on="order_id")         .groupby("customer_id").apply(
            lambda g: g["freight_value"].sum() / max(g["price"].sum(), 1e-9),
            include_groups=False)         .reindex(cust["customer_id"]).fillna(0.15).to_numpy()
    aov = np.divide(monetary, np.maximum(freq, 1))

    # ---- the four response types -------------------------------------------
    # THE KEY DESIGN DECISION. Persuadability and baseline propensity are driven
    # by DIFFERENT latents:
    #
    #   z_engage  (recent, frequent, happy)      -> sure things + baseline buying
    #   z_price   (many installments, high       -> persuadables
    #              freight tolerance, low AOV)
    #
    # This is what makes the project non-trivial. If persuadability were just a
    # monotone function of propensity, ranking by P(buy | treated) would give
    # the same answer as ranking by uplift and the whole exercise would be
    # rhetorical. In real campaigns they genuinely come apart — the people most
    # likely to buy are often the people who would have bought anyway.
    def z(a):
        return (a - a.mean()) / (a.std() + 1e-12)

    z_engage = z(0.9 * _sigmoid(-(recency - 180) / 120)
                 + 0.6 * _sigmoid((freq - 3) / 2)
                 + 0.5 * _sigmoid((mean_review - 3.5) / 0.8))
    z_price = z(0.7 * z(inst) + 0.6 * z(frr) - 0.5 * z(np.log1p(aov))
                + 0.5 * rng.normal(0, 1, n_customers))

    p_persuadable = _sigmoid(1.6 * z_price + 0.25 * z_engage - 0.9)
    p_sure = _sigmoid(2.1 * z_engage - 1.5)
    # sleeping dogs: high-frequency, high-value, price-INsensitive customers.
    # A discount email tells them they have been overpaying, and some churn.
    p_dog = _sigmoid(1.0 * z_engage - 0.9 * z_price
                     + 0.9 * (monetary > np.quantile(monetary, 0.85)) - 2.2)

    u = rng.random(n_customers)
    seg = np.where(u < p_dog, "sleeping_dog",
          np.where(u < p_dog + p_sure, "sure_thing",
          np.where(u < p_dog + p_sure + p_persuadable, "persuadable", "lost_cause")))

    y0 = np.isin(seg, ["sure_thing", "sleeping_dog"]).astype(int)
    y1 = np.isin(seg, ["sure_thing", "persuadable"]).astype(int)
    # a little independent noise so the outcome is not a deterministic function
    # of the segment (real conversions are noisy)
    flip = rng.random(n_customers) < 0.05
    y0 = np.where(flip, 1 - y0, y0)
    y1 = np.where(rng.random(n_customers) < 0.05, 1 - y1, y1)

    campaign = pd.DataFrame({
        "customer_id": cust["customer_id"],
        "treated": treated,
        "converted": np.where(treated == 1, y1, y0),   # only ONE is observed
        # ---- oracle columns, for evaluation only. src/uplift.py never uses
        # them as features; tests/ asserts that.
        "_true_segment": seg,
        "_y0": y0, "_y1": y1, "_true_tau": (y1 - y0).astype(float),
    })

    for name, df in [("customers", cust), ("orders", orders), ("order_items", items),
                     ("order_payments", payments), ("order_reviews", reviews),
                     ("products", products), ("campaign", campaign)]:
        df.to_csv(DATA / f"olist_{name}.csv", index=False)
        print(f"  olist_{name:16s} {len(df):>8,} rows")

    ate = campaign.loc[campaign.treated == 1, "converted"].mean() - \
        campaign.loc[campaign.treated == 0, "converted"].mean()
    print(f"\n  segment mix: " +
          "  ".join(f"{k} {v:.1%}" for k, v in
                    pd.Series(seg).value_counts(normalize=True).items()))
    print(f"  observed ATE (difference in means) = {ate:+.4f}")
    print(f"  true ATE (oracle mean of tau)      = {campaign['_true_tau'].mean():+.4f}")
    print(f"  share with NEGATIVE true uplift    = {(campaign['_true_tau'] < 0).mean():.1%}"
          f"   <- the customers a propensity model would happily target")


if __name__ == "__main__":
    main()
