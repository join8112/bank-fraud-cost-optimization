# 03 · Cost matrix, thresholds and the two-layer defence

Real data: Kaggle PaySim. The trade-offs are clearer in the stress test
(`stress_test/`), covered in the second half.

## Cost matrix (`src/fraudcost/config.py`)

| Decision | Fraud | Genuine |
|---|---|---|
| Pass | lose the amount (loss rate 100%) | 0 |
| Manual review (150) | analyst stops 95%; the rest is lost | 150 + 10% complain × 2,000 |
| Block | 0 | 2,000 (call centre ≈ 300 + churn risk ≈ 2% × 85,000) |

**One theft, one loss.** A takeover is logged as a TRANSFER to a mule and a CASH_OUT
of the same amount. Both rows are fraud, but only one sum of money is lost, so the
loss is counted once per case, and a case is stopped when either leg is stopped.
Counting rows instead would double the money at stake and give a policy only half
the credit for a case it stopped at one leg. Reviews and wrongly blocked customers
are counted per transaction, because each one is work or friction.

This assumes that money still in the mule account can be frozen when the cash-out is
held. Where that fails (a mule at another bank), only the transfer counts; the
real-data section shows what that does to the comparison.

Operational limits: reviews ≤ 1% of scored volume; genuine customers blocked ≤
0.5%. Thresholds are chosen on validation and applied unchanged to test. All
assumptions are sliders in the dashboard.

## Real data: test period (days 16–31, `tables/policy_comparison.csv`)

390,510 transfers and cash-outs, 3,993 fraud rows, 2,003 fraud cases worth 3.20B.

| Policy | Cases stopped | Money stopped | Genuine blocked | Reviews / day | Cost saved |
|---|---:|---:|---:|---:|---:|
| Naive rule: review every TRANSFER > 200k | 64.8% | 93.4% | 0 | 3,952 | 92.8% |
| Rules only (BLOCK + REVIEW) | 99.7% | 98.5% | 0 | 7 | 98.5% |
| LightGBM without balance fields, cost-optimal block | 99.5% | 99.2% | 702 | 0 | 99.2% |
| Logistic regression, cost-optimal block | 99.9% | 99.7% | 0 | 0 | 99.7% |
| LightGBM, block at 0.5, at the cost optimum, two-layer or expected loss | 99.9% | 99.8% | 0 | 0 | 99.8% |

![Policies](figures/08_policy_comparison.png)

- **The rules do nearly all of the work.** R1 (whole balance to a new payee) and R2
  (cash-out matching a transfer in the last hour) are each 100% precise on test. R1
  alone stops 95.0% of cases, R2 alone 99.4%, both together 99.7%
  (`tables/rule_performance.csv`). The REVIEW rules add 7 reviews a day and no
  further case.
- **The model closes a small gap.** The rules miss 6 cases worth 47.3M; LightGBM
  stops 4 of them and leaves 7.7M. Both misses (7,316,255 and 399,045) are exactly
  what a 10,000,000 transfer leaves of the sender's recorded balance: an account
  emptied in two pieces. The log shows no earlier transaction for these senders, so
  sender history cannot link the pieces. What they share is the balance before the
  transfer (10,399,045 for both the caught and the missed piece), so "another
  transfer from the same balance" is the next feature to try.
- **The model stops the money earlier.** R1 is the only BLOCK rule on transfers and
  stops 68.8% of the money at that point; R2 has to wait for the cash-out. LightGBM
  misses only two fraud rows in total, so it stops 99.8% at the transfer. If money
  in a mule account cannot be frozen, that is the difference between losing 31% and
  losing 0.2%.
- **Any sensible threshold gives the same answer.** Between 0.5 and 0.98 no test
  transaction changes sides (the cost curve below drops straight to 0). On the real
  data the threshold choice cannot be shown; the stress test shows it.
- **Without balance fields the result survives, at a price.** The dataset's
  description warns against the balance columns (02). A model without them still
  stops 99.5% of cases but blocks 702 genuine customers.

![Cost curve](figures/07_cost_curve.png)

## Stress test: where the threshold matters

One simulated month has about 118 fraud cases in its test period (105–137), worth
about 145M, and one missed transfer can be worth millions. One month therefore cannot
rank policies. `make stress-seeds` draws 20 months with different random seeds and repeats
the whole procedure on each: features and rules, model fitted on train, thresholds
chosen on validation, everything scored on test (`stress_test/tables/seed_summary.csv`,
every month in `seed_policies.csv`).

| Policy | Fraud cost saved, mean (worst month) | Cost left, mean | Genuine customers blocked | Reviews per day | Months within both limits | Months cheapest |
|---|---:|---:|---:|---:|---:|---:|
| Naive rule: review every TRANSFER > 200k | 91.7% (90.3%) | 11.9M | 0% | 656 | 0 of 20 | 0 |
| Rules only (BLOCK + REVIEW) | 90.1% (79.4%) | 14.5M | 0.21% | 58 | 0 of 20 | 0 |
| LightGBM, default 0.5 threshold | 97.3% (93.1%) | 4.0M | 0.07% | 0 | 20 of 20 | 0 |
| LightGBM, cost-optimal threshold | 99.0% (94.9%) | 1.6M | 0.45% | 0 | 12 of 20 | 2 |
| **LightGBM, block + review band** | 99.3% (95.1%) | 1.1M | 0.18% | 20 | **18 of 20** | **8** |
| **Two-layer: BLOCK rules + LightGBM zones** | 99.2% (95.0%) | 1.3M | 0.31% | 13 | 16 of 20 | 7 |
| LightGBM, expected loss per transaction | **99.5% (98.9%)** | **0.7M** | 0.56% | 76 | 2 of 20 | 3 |

![Twenty simulated months](stress_test/figures/13_seed_stability.png)

1. **Rules alone are the weak option.** Every cost-based policy built on the model is
   cheaper than rules only in all 20 months. The rules miss every fraud that does not
   empty the account, and one of those can cost millions.
2. **The default 0.5 threshold is arbitrary.** It keeps both limits but leaves 4.0M on
   average. The cost-optimal threshold is cheaper in 16 of 20 months, and the two-layer
   defence in 19. How much cheaper varies a lot: 1 to 28 times, median 5.
3. **A second line of defence helps; which one is open.** Against the single threshold
   the two-layer defence wins 16 months and the review band 13. Against each other they
   split 9 to 11, so the choice should rest on other grounds: rules are easier to explain
   to a customer, a review band blocks fewer genuine ones (0.18% against 0.31%).
4. **What holds on validation drifts on test.** Every threshold met both limits on
   validation. On test the single threshold breaks the false-block limit in 8 of 20
   months, the two-layer defence breaks one of the limits in 4 and the review band in 2.
   A bank would re-check these numbers on live data every week.
5. **Amount matters.** Blocking when calibrated probability × amount exceeds the cost of
   a false block has the lowest average cost (0.7M) and by far the best worst month
   (1.3M; the others reach 7M or more), because a 5M transfer deserves scrutiny at a much
   lower score than a 5k one. It pays with 76 reviews a day against a capacity of about
   45, and keeps both limits in only 2 months.

**Why the bad months happen.** The thresholds rest on few cases. In the month shown
below, only 9 of the 97 validation cases get past the BLOCK rules, so the two-layer
thresholds are fitted to 9 cases. Choosing thresholds over several validation periods
is the first thing I would add with more data.

An earlier version of this report used one month and concluded that the two-layer
defence was clearly the cheapest. The repeat does not support that.

### One month in detail (seed 42, `stress_test/tables/policy_comparison.csv`)

116 fraud cases worth 113M; this is also the month in the dashboard.

| Policy | Cases stopped | Money stopped | Genuine blocked | Reviews / day | Cost saved |
|---|---:|---:|---:|---:|---:|
| Naive rule: review every TRANSFER > 200k | 70% | 92% | 0% | 639 | 90.6% |
| Rules only (BLOCK + REVIEW) | 92% | 96% | 0.21% | 57 | 96.0% |
| Logistic regression, cost-optimal block | 99% | 99.9% | 0.41% | 0 | 99.6% |
| LightGBM without balance fields, cost-optimal block | 95% | 97% | 0.69% | 0 | 96.2% |
| LightGBM, block at default 0.5 | 96% | 97% | 0.03% | 0 | 97.3% |
| LightGBM, cost-optimal block | 99% | 99.9% | 0.53% | 0 | 99.5% |
| LightGBM, block + review band | 99% | 99.8% | 0.14% | 20 | 99.7% |
| Two-layer: BLOCK rules + LightGBM zones | 99% | 99.9% | 0.28% | 0 | 99.7% |
| LightGBM, expected loss per transaction | 99% | 99.9% | 0.46% | 65 | 99.4% |

![Stress cost curve](stress_test/figures/07_cost_curve.png)
![Zones](stress_test/figures/09_decision_zones.png)

## Why was it stopped? (SHAP, real data)

![SHAP summary](figures/10_shap_summary.png)
![SHAP cases](figures/11_shap_local_examples.png)

Every blocked transaction gets a reason. The rules act first, so on the real data
97.5% of blocks are explained by a rule (R2 50%, R1 48%); the other 2.5% are model
blocks whose top SHAP reason is "amount" (`tables/top_block_reasons.csv`). In the
stress test the model explains 24% of blocks. The three single cases:

- **Caught by the model, no rule blocks any leg:** a TRANSFER of exactly 10,000,000
  from an account holding 10.40M to a payee with a zero balance.
- **Worst false alarm:** a genuine CASH_OUT of 249,762 from an account with a zero
  balance to a payee with a zero balance. Its score is only 0.026, so it was not
  blocked: no genuine customer was.
- **Got through both layers:** a TRANSFER of 7,316,255 from an account holding
  17,316,255, exactly what is left after a 10,000,000 transfer. It moves 42% of the
  recorded balance and scores 0.001.

## Monitoring (real data)

![Monitoring](figures/12_monitoring.png)

Over the whole test period the score looks stable (PSI train vs test 0.02), even
though volume falls by about 90% and the fraud rate rises from 0.16% to 1.0%. That
average hides the end of the month, when fraud is a larger share of a much smaller day:
daily score PSI is above 0.10 (watch) from day 22 and passes 0.25 on day 27 and on day
31, which holds only 269 transactions, all fraud. Payee-activity inputs drift more
(hours since last received PSI 0.58, payments received in 7 days 0.57) because there
are fewer transactions to count. In production both would trigger a
check of whether the review volume and thresholds still fit.
