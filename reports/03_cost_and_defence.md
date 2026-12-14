# 03 · Cost matrix, thresholds and the two-layer defence

> Simulated preview: numbers come from the built-in PaySim-style simulator.

## Cost matrix (`src/fraudcost/config.py`)

| Decision | Fraud | Genuine |
|---|---|---|
| Pass | lose the amount (loss rate 100%) | 0 |
| Manual review (150) | analyst stops 95%; the rest is lost | 150 + 10% complain × 2,000 |
| Block | 0 | 2,000 (call centre ≈ 300 + churn risk ≈ 2% × 85,000) |

Operational limits: reviews ≤ 1% of scored volume; genuine customers blocked ≤ 0.5%.
All assumptions are sliders in the dashboard.

## Choosing the threshold by money

![Cost curve](figures/07_cost_curve.png)

On validation, total cost falls steeply as the model blocks the riskiest
transactions, bottoms out, and then rises as genuine customers pay the price.
Thresholds are picked there and applied unchanged to test.

## Policies on the test period (`tables/policy_comparison.csv`)

| Policy | Frauds stopped | Money stopped | Genuine blocked | Reviews / day | Cost saved |
|---|---:|---:|---:|---:|---:|
| Naive rule: review every TRANSFER > 200k | 36% | 47% | 0% | 571 | 46% |
| Rules only (layer 1) | 70% | 69% | 0.16% | 53 | 69% |
| Logistic regression, cost-optimal block | 96% | 93% | 0.87% | 0 | 93% |
| LightGBM, block at default 0.5 | 73% | 76% | 0.05% | 0 | 76% |
| LightGBM, cost-optimal block | 99% | 99.8% | 0.99% | 0 | 99.5% |
| LightGBM, block + review band | 99% | 99.9% | 0.78% | 31 | 99.6% |
| **Two-layer: BLOCK rules + LightGBM zones** | **99%** | **99.6%** | **0.45%** | **45** | **99.4%** |
| LightGBM, expected loss per transaction | 99% | 99.9% | 0.49% | 38 | 99.7% |

![Policies](figures/08_policy_comparison.png)

Takeaways:

1. **The default 0.5 threshold is arbitrary**: it lets a quarter of fraud through.
2. **Cost alone over-blocks.** A stolen balance is worth hundreds of false blocks,
   so the pure optimum blocks about 1% of genuine customers, and the guardrail
   chosen on validation is slightly exceeded on test as the fraud rate rises. The
   review band and the hard rules bring false blocks under 0.5% for a negligible
   loss in savings. The price is about 45 reviews a day, a little above the 1%
   review capacity (about 40 a day) on this test period. The customer-experience
   limit is a business decision, not a modelling detail.
3. **Rules and model complement each other.** The two hard rules are precise and
   explainable (R2 never fires on a genuine transaction in test); the model
   catches the frauds that do not fit them, as the SHAP case in figure 11 shows.
4. **Amount matters.** Blocking when calibrated probability × amount exceeds the
   cost of a false block gives the best saving: a 5M transfer deserves scrutiny
   at a much lower score than a 5k one.

![Zones](figures/09_decision_zones.png)

## Why was it stopped? (SHAP)

![SHAP summary](figures/10_shap_summary.png)
![SHAP cases](figures/11_shap_local_examples.png)

`tables/top_block_reasons.csv` lists the top reason code across all blocked
test transactions: moving the whole balance, a same-amount transfer in the last
hour and amount ÷ balance cover almost every block, so customer service can give
a clear answer in nearly every case.

## Monitoring

![Monitoring](figures/12_monitoring.png)

Score PSI stays low (train vs test 0.05) even though volume falls and the fraud
rate rises in the second half of the month. Count features (payments received in
7 days) do drift (`tables/psi_features.csv`) because volume drops; in production
that would trigger a check of whether thresholds still meet the review capacity
and false-block cap, which on this test period they slightly do not.
