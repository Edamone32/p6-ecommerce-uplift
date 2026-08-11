"""Join the seven tables into one customer table: RFM + behaviour + service.

All of it as SQL over DuckDB, for the same reason as P1 — multi-table
aggregation written in SQL is the thing an e-commerce DS interview actually
probes, and Meesho's own feedback names "comfortable writing SQL without
assistance".

THE CUT-OFF DATE MATTERS. Every feature is computed from data strictly BEFORE
`CUTOFF_DAY`; the campaign and its outcome happen after. Computing RFM over the
whole history — including the period in which the campaign ran — would let a
customer's post-treatment purchase leak into their own pre-treatment features,
and the uplift models would look brilliant. This is the time-based equivalent of
P1's leakage audit.
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
CUTOFF_DAY = 730          # campaign is sent on day 730; features use day < 730

FEATURE_SQL = f"""
WITH o AS (
    SELECT * FROM read_csv_auto('{(DATA / 'olist_orders.csv').as_posix()}')
    WHERE order_purchase_day < {CUTOFF_DAY}
),
it AS (SELECT * FROM read_csv_auto('{(DATA / 'olist_order_items.csv').as_posix()}')),
pay AS (SELECT * FROM read_csv_auto('{(DATA / 'olist_order_payments.csv').as_posix()}')),
rev AS (SELECT * FROM read_csv_auto('{(DATA / 'olist_order_reviews.csv').as_posix()}')),
prod AS (SELECT * FROM read_csv_auto('{(DATA / 'olist_products.csv').as_posix()}')),
cust AS (SELECT * FROM read_csv_auto('{(DATA / 'olist_customers.csv').as_posix()}')),

order_level AS (
    SELECT
        o.order_id, o.customer_id, o.order_purchase_day,
        o.order_delivered_customer_day - o.order_estimated_delivery_day AS delivery_delay,
        o.order_delivered_customer_day - o.order_purchase_day            AS delivery_days,
        pay.payment_value, pay.payment_type, pay.payment_installments,
        rev.review_score,
        it.n_items, it.gross_price, it.freight, it.n_categories
    FROM o
    LEFT JOIN pay USING (order_id)
    LEFT JOIN rev USING (order_id)
    LEFT JOIN (
        SELECT i.order_id,
               COUNT(*)                       AS n_items,
               SUM(i.price)                   AS gross_price,
               SUM(i.freight_value)           AS freight,
               COUNT(DISTINCT p.product_category_name) AS n_categories
        FROM it i LEFT JOIN prod p USING (product_id)
        GROUP BY i.order_id
    ) it USING (order_id)
)

SELECT
    c.customer_id,
    c.customer_state,

    -- ---- RFM, the three axes every retail CRM is built on -----------------
    -- R: days since the last order at the cut-off. The single strongest
    --    predictor of whether someone buys again, in almost every catalogue.
    COALESCE({CUTOFF_DAY} - MAX(ol.order_purchase_day), 9999) AS recency_days,
    COUNT(ol.order_id)                                        AS frequency,
    COALESCE(SUM(ol.payment_value), 0)                        AS monetary,
    COALESCE(AVG(ol.payment_value), 0)                        AS avg_order_value,
    COALESCE(STDDEV_POP(ol.payment_value), 0)                 AS std_order_value,

    -- ---- tenure and cadence ------------------------------------------------
    COALESCE({CUTOFF_DAY} - MIN(ol.order_purchase_day), 0)    AS tenure_days,
    CASE WHEN COUNT(ol.order_id) > 1
         THEN (MAX(ol.order_purchase_day) - MIN(ol.order_purchase_day))
              / (COUNT(ol.order_id) - 1) END                  AS avg_days_between_orders,
    COUNT(CASE WHEN ol.order_purchase_day > {CUTOFF_DAY} - 90  THEN 1 END) AS orders_last_90d,
    COUNT(CASE WHEN ol.order_purchase_day > {CUTOFF_DAY} - 180 THEN 1 END) AS orders_last_180d,

    -- ---- basket ------------------------------------------------------------
    COALESCE(AVG(ol.n_items), 0)                              AS avg_items_per_order,
    COALESCE(SUM(ol.n_items), 0)                              AS total_items,
    COALESCE(AVG(ol.n_categories), 0)                         AS avg_categories,
    COALESCE(SUM(ol.freight) / NULLIF(SUM(ol.gross_price), 0), 0) AS freight_ratio,
    COALESCE(AVG(ol.payment_installments), 1)                 AS avg_installments,
    AVG(CASE WHEN ol.payment_type = 'credit_card' THEN 1.0 ELSE 0.0 END) AS credit_card_share,

    -- ---- service experience: the causal driver of churn in this data -------
    COALESCE(AVG(ol.review_score), 3.0)                       AS avg_review,
    COALESCE(MIN(ol.review_score), 3)                         AS min_review,
    AVG(CASE WHEN ol.review_score <= 2 THEN 1.0 ELSE 0.0 END) AS bad_review_rate,
    COALESCE(AVG(ol.delivery_days), 0)                        AS avg_delivery_days,
    COALESCE(AVG(ol.delivery_delay), 0)                       AS avg_delivery_delay,
    AVG(CASE WHEN ol.delivery_delay > 0 THEN 1.0 ELSE 0.0 END) AS late_delivery_rate

FROM cust c
LEFT JOIN order_level ol USING (customer_id)
GROUP BY c.customer_id, c.customer_state;
"""


def build() -> pd.DataFrame:
    con = duckdb.connect()
    feats = con.execute(FEATURE_SQL).df()
    camp = pd.read_csv(DATA / "olist_campaign.csv")
    df = feats.merge(camp, on="customer_id", how="inner")
    con.close()

    # RFM scores: quintiles, with recency reversed so 5 is always "best".
    # Deciles would be finer but 5x5x5 = 125 cells is already the practical
    # limit for a segmentation a marketing team will actually act on.
    df["R"] = pd.qcut(df["recency_days"].rank(method="first"), 5,
                      labels=[5, 4, 3, 2, 1]).astype(int)
    df["F"] = pd.qcut(df["frequency"].rank(method="first"), 5,
                      labels=[1, 2, 3, 4, 5]).astype(int)
    df["M"] = pd.qcut(df["monetary"].rank(method="first"), 5,
                      labels=[1, 2, 3, 4, 5]).astype(int)
    df["rfm_score"] = df["R"] * 100 + df["F"] * 10 + df["M"]
    df["rfm_segment"] = df.apply(_segment, axis=1)
    return df


def _segment(r) -> str:
    """The standard CRM segment names. Rules, not clustering, on purpose:
    a marketing team has to be able to read the definition, and k-means on RFM
    produces segments whose boundaries move every time you refit."""
    R, F, M = r["R"], r["F"], r["M"]
    if R >= 4 and F >= 4:
        return "champions"
    if R >= 3 and F >= 3:
        return "loyal"
    if R >= 4 and F <= 2:
        return "new_or_promising"
    if R <= 2 and F >= 4:
        return "at_risk"
    if R <= 2 and F <= 2 and M >= 4:
        return "cant_lose_them"
    if R <= 2:
        return "hibernating"
    return "needs_attention"


FEATURE_COLS = [
    "recency_days", "frequency", "monetary", "avg_order_value", "std_order_value",
    "tenure_days", "avg_days_between_orders", "orders_last_90d", "orders_last_180d",
    "avg_items_per_order", "total_items", "avg_categories", "freight_ratio",
    "avg_installments", "credit_card_share", "avg_review", "min_review",
    "bad_review_rate", "avg_delivery_days", "avg_delivery_delay",
    "late_delivery_rate", "R", "F", "M",
]

# Columns that must NEVER be used as features. `_`-prefixed ones are the oracle
# columns from the simulator; `converted` is the outcome; `treated` is the
# treatment, which the meta-learners handle explicitly rather than as a feature.
FORBIDDEN = ["converted", "treated", "_true_segment", "_y0", "_y1", "_true_tau",
             "customer_id"]


if __name__ == "__main__":
    df = build()
    print(f"{len(df):,} customers x {len(FEATURE_COLS)} features")
    print(f"\nRFM segments:")
    seg = df.groupby("rfm_segment").agg(
        n=("customer_id", "size"),
        recency=("recency_days", "median"),
        frequency=("frequency", "median"),
        monetary=("monetary", "median"),
        conversion=("converted", "mean"),
        true_uplift=("_true_tau", "mean"),
    ).sort_values("true_uplift", ascending=False)
    print(seg.to_string(float_format=lambda v: f"{v:,.3f}"))
    print("\n  note the ordering: the segment with the HIGHEST conversion rate is")
    print("  not the segment with the highest uplift. That gap is the project.")
