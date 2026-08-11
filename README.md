# P6 — E-commerce Analytics & Uplift Modelling

RFM segmentation over a 7-table Olist-schema database, then the question a churn
model cannot answer: **not "who will buy?" but "who buys *because of* the
discount?"** Four uplift meta-learners, evaluated against simulated ground truth,
plus a full experiment-design section.

```bash
pip install -r requirements.txt
python src/run_all.py     # ~4 minutes
pytest tests/ -q          # 13 tests
```

---

## The headline result

Targeting the top 30% of 12,000 held-out customers:

| ranked by | Qini | Spearman vs true τ | mean **true** uplift of targeted | % of oracle profit |
|---|---|---|---|---|
| ORACLE (true τ) | 2.476 | 1.000 | +0.929 | 100% |
| **X-learner** | **0.759** | **0.289** | **+0.266** | **18.1%** |
| S-learner | 0.754 | 0.281 | +0.257 | 16.9% |
| T-learner | 0.711 | 0.265 | +0.255 | 16.7% |
| class transformation | 0.689 | 0.257 | +0.242 | 15.1% |
| **propensity model (what most teams build)** | 0.381 | 0.154 | **+0.155** | **4.4%** |
| random | −0.009 | 0.000 | +0.081 | −4.8% |

**Targeting by uplift instead of by propensity reaches customers with 72% more
true uplift and captures 4× the profit** — from the same data, the same features,
and a model that is no more complex.

The mechanism is visible in who each model picks:

| true response type | targeted by uplift | targeted by propensity | population |
|---|---|---|---|
| **persuadable** (buys only if treated) | **41.1%** | 35.4% | 28.1% |
| sure thing (buys either way) | 24.4% | **34.2%** | 28.2% |
| **sleeping dog** (buys only if *not* treated) | **11.6%** | **18.9%** | 19.9% |
| lost cause | 22.9% | 11.5% | 23.8% |

The propensity model does exactly what it was asked to: it finds people likely to
convert. A third of them would have converted anyway (wasted margin) and a fifth
are sleeping dogs the email actively puts off. **20.2% of this customer base has
a negative true treatment effect.**

---

## Why this project can say something a Kaggle notebook cannot

Individual treatment effects are fundamentally unverifiable on real data: for any
one customer you observe exactly one of the two potential outcomes. So every
real-world uplift evaluation is *indirect* (Qini, AUUC), and those curves can look
respectable for a model that has learned nothing causal.

The simulator here generates **both** potential outcomes, so `_true_tau` exists as
a column. That makes three otherwise-impossible checks available:

1. **Spearman correlation between estimated and true uplift.** The best learner
   reaches 0.289 — a genuinely modest number, and worth reporting as such.
   Individual effects are hard; the value comes from ranking, not point accuracy.
2. **Percentage of the oracle's profit captured.** 18% sounds low until you see
   the propensity model's 4%.
3. **A leakage guard with teeth.** `tests/` asserts no `_`-prefixed oracle column
   ever appears in `FEATURE_COLS`.

The generative design is the other half of it: **persuadability and propensity are
driven by different latents.** Engagement (recency, frequency, review score)
drives who buys anyway; price sensitivity (payment installments, freight
tolerance, low basket value) drives who is movable. If persuadability were just a
monotone function of propensity, ranking by either would give the same answer and
the whole exercise would be rhetorical.

---

## RFM segmentation

Rules, not clustering — a marketing team has to be able to read the definition,
and k-means boundaries move on every refit.

| segment | n | median recency | median freq | conversion | **true uplift** |
|---|---|---|---|---|---|
| hibernating | 14,893 | never ordered | 0 | 0.438 | **+0.187** |
| needs attention | 972 | 220d | 1 | 0.475 | +0.169 |
| at risk | 986 | 396d | 2 | 0.340 | +0.149 |
| can't lose them | 121 | 433d | 1 | 0.281 | +0.124 |
| loyal | 10,968 | 166d | 1 | 0.518 | +0.073 |
| new / promising | 1,365 | 61d | 1 | 0.539 | +0.070 |
| **champions** | 10,695 | 53d | 3 | **0.647** | **−0.093** |

Read the last row. Champions have by far the **highest conversion rate and a
negative treatment effect** — discounting them loses money twice, once on the
margin and once on the sleeping dogs. That single row is the argument for the
whole project.

---

## Experiment design

Everything below is simulated, not quoted from a formula.

**Power / MDE.** Baseline conversion 0.4835. With the 20,106 customers per arm
actually available, the **MDE is 2.89% relative**. Detecting a 2% lift would need
41,923 per arm — more than twice the traffic. Most "failed" experiments were
underpowered, and this is the calculation that tells you *before* you run one.
`tests/` cross-checks the closed-form sample size against a Monte-Carlo power
simulation.

**The campaign result.** Control 0.4835 → treatment 0.5513, absolute lift
+0.0677, 95% CI [+0.0580, +0.0775], relative +14.0%, z = 13.6.

**The peeking problem**, simulated under a true null (both arms identical, so
every rejection is a false positive):

| protocol | false-positive rate |
|---|---|
| fixed horizon, one look | 4.7% (nominal 5%) |
| **check 20 times, stop at first p < 0.05** | **23.8% — 4.8× the nominal rate** |
| O'Brien-Fleming alpha spending | 7.5% |

"We stopped the test early because it hit significance" is a red flag, not good
judgement.

**CUPED.** Pre-period order frequency as the covariate (ρ = +0.137 with the
outcome). Standard error falls 0.9%, and **theory predicts 1 − √(1−ρ²) = 0.9%** —
the implementation matching the closed form to the decimal is the check that it is
right. The point estimate does not move (+0.0677 → +0.0677), which is the defining
property: CUPED reduces variance, it does not change the estimand. At a stronger
covariate (ρ = 0.5) the same code gives a 13% SE reduction, worth ~25% of traffic.

The `pre` in "pre-experiment covariate" is the entire assumption — using a
post-treatment covariate is a textbook mediator bug that biases the effect toward
zero.

---

## Files

| file | what |
|---|---|
| `src/make_data.py` | 7 Olist-schema tables + a randomised campaign with oracle columns |
| `src/features.py` | DuckDB SQL: RFM + basket + service features, all pre-cutoff |
| `src/uplift.py` | S / T / X / class-transformation learners, Qini, AUUC, oracle checks |
| `src/ab_test.py` | power, MDE, peeking simulation, alpha spending, CUPED |
| `tests/test_causal.py` | leakage, Qini correctness, power-vs-simulation, CUPED theory |

## Data

Synthetic, in the Olist schema. For the real thing:
```bash
kaggle datasets download -d olistbr/brazilian-ecommerce -p data
```
The SQL in `src/features.py` reads the same filenames. Note that the real Olist
data has **no randomised campaign**, so the uplift half of this project would need
either an observational design (propensity weighting plus an unconfoundedness
assumption, which is a much weaker claim) or a real A/B test.

## Known limitations

- Synthetic. The *relative* ordering of learners should transfer; the absolute
  Qini values will not.
- The 50/50 randomisation is what makes the naive difference in means an unbiased
  ATE. On observational data every learner here would need propensity adjustment
  first, and none would be identified without unconfoundedness.
- X-learner's advantage over T-learner is small here, as predicted — it is
  designed for *unbalanced* arms, and these are 50/50.
- "Hibernating" is 37% of the base and includes customers who never ordered, which
  is an artefact of simulating signups without purchases. On real CRM data that
  group would be split into never-purchasers and lapsed.
- No multi-armed or budget-constrained targeting yet: the natural extension is a
  knapsack over predicted uplift subject to a campaign budget.
