# 03 · Cost matrix, thresholds and the two-layer defence

Real data: Kaggle PaySim. The trade-offs are clearer in the stress test
(`stress_test/`), covered in the second half.

## Cost matrix (`src/fraudcost/config.py`)

| Decision | Fraud | Genuine |
|---|---|---|
| Pass | lose the amount (loss rate 100%) | 0 |
| Manual review (150) | analyst stops 95%; the rest is lost | 150 + 10% complain × 2,000 |
| Block | 0 | 2,000 (call centre ≈ 300 + churn risk ≈ 2% × 85,000) |

Operational limits: reviews ≤ 1% of scored volume; genuine customers blocked ≤
0.5%. Thresholds are chosen on validation and applied unchanged to test. All
assumptions are sliders in the dashboard.

## Real data: test period (days 16–31, `tables/policy_comparison.csv`)

390,510 transfers and cash-outs, 3,993 frauds worth 6.32B.

| Policy | Frauds stopped | Money stopped | Genuine blocked | Reviews / day | Cost saved |
|---|---:|---:|---:|---:|---:|
| Naive rule: review every TRANSFER > 200k | 32.5% | 47.2% | 0 | 3,757 | 46.9% |
| Rules only (layer 1) | 98.1% | 88.0% | 0 | 7 | 88.0% |
| Logistic regression, cost-optimal block | 99.95% | 99.8% | 20 | 0 | 99.8% |
| LightGBM, block at 0.5, at the cost optimum, two-layer or expected loss | 99.95% | 99.9% | 0 | 0 | 99.9% |

![Policies](figures/08_policy_comparison.png)

- **The rules do most of the work.** R1 (whole balance to a new payee) and R2
  (cash-out matching a transfer in the last hour) are each 100% precise on test
  and together stop 97.5% of fraud (`tables/rule_performance.csv`).
- **The model adds the money.** The frauds the rules miss are 2% of cases but 12%
  of the amount. Missed fraud falls from 760M with rules only to 7.7M with
  LightGBM: 2 frauds, including a 399,045 remainder from an account emptied in
  pieces (figure 11).
- **Every threshold gives the same answer**, because frauds and genuine
  transactions do not overlap in score (the cost curve below drops straight to 0).
  On the real data, the threshold choice cannot be shown; the stress test shows it.

![Cost curve](figures/07_cost_curve.png)

## Stress test: where the threshold matters (`stress_test/tables/policy_comparison.csv`)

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

![Stress cost curve](stress_test/figures/07_cost_curve.png)

1. **The default 0.5 threshold is arbitrary**: it lets a quarter of fraud through.
2. **Limits set on validation do not hold by themselves.** Every threshold was
   chosen on validation under both limits (at most 0.5% of genuine customers
   blocked, at most 1% of volume reviewed), and every policy met them there:
   the single cost-optimal block threshold blocked 0.46% of genuine customers.
   On the test period, which has more fraud and different payee behaviour, the
   same threshold blocks 0.99%, twice the limit, and the review band 0.78%. The
   two-layer defence stays under the false-block limit (0.45%) but needs about
   45 reviews a day against a capacity of about 40. A bank would re-check these
   limits on live data every week, which is what the monitoring step is for.
3. **Rules and model complement each other**: the rules are transparent, the model
   catches the frauds that do not fit them.
4. **Amount matters.** Blocking when calibrated probability × amount exceeds the
   cost of a false block gives the best saving, and here it is the only policy
   that stays inside both limits on test (0.49% blocked, 38 reviews a day): a 5M
   transfer deserves scrutiny at a much lower score than a 5k one.

![Zones](stress_test/figures/09_decision_zones.png)

## Why was it stopped? (SHAP, real data)

![SHAP summary](figures/10_shap_summary.png)
![SHAP cases](figures/11_shap_local_examples.png)

On the real data, 97.5% of blocked test transactions have "moves the whole
balance" as their top reason and 2.5% "amount" (`tables/top_block_reasons.csv`).
The three single cases:

- **Caught by the model, missed by the rules:** a TRANSFER of exactly 10,000,000
  from an account holding 10.39M to a payee with a zero balance.
- **Worst false alarm:** a genuine CASH_OUT of 50,787 from an account with a zero
  balance to a payee with a zero balance. Its score is only 0.043, so it was not
  blocked: no genuine customer was.
- **Missed fraud:** a TRANSFER of 399,045 from an account holding 10,399,045,
  exactly what is left after a 10,000,000 transfer. Small and partial, it scores
  almost 0; a rule linking it to the earlier 10M transfer from the same account
  would catch it.

## Monitoring (real data)

![Monitoring](figures/12_monitoring.png)

The score is stable (PSI train vs test 0.009) even though volume falls by about
90% and the fraud rate rises from 0.16% to 1.0%. Payee-activity inputs drift
(payments received in 7 days PSI 0.68, hours since last received 0.63) because
there are fewer transactions to count; in production that would trigger a check
of whether the review volume and thresholds still fit.
