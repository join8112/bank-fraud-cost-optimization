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
| Naive rule: review every TRANSFER > 200k | 64.8% | 93.4% | 0 | 3,757 | 92.8% |
| Rules only (BLOCK + REVIEW) | 99.7% | 98.5% | 0 | 7 | 98.5% |
| LightGBM without balance fields, cost-optimal block | 99.4% | 99.2% | 521 | 0 | 99.2% |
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
  stops 99.4% of cases but blocks 521 genuine customers.

![Cost curve](figures/07_cost_curve.png)

## Stress test: where the threshold matters (`stress_test/tables/policy_comparison.csv`)

The test period has 116 fraud cases worth 113M. One case is almost a percentage
point, so small gaps between policies are not a ranking.

| Policy | Cases stopped | Money stopped | Genuine blocked | Reviews / day | Cost saved |
|---|---:|---:|---:|---:|---:|
| Naive rule: review every TRANSFER > 200k | 70% | 92% | 0% | 571 | 90.6% |
| Rules only (BLOCK + REVIEW) | 92% | 96% | 0.16% | 53 | 96.1% |
| Logistic regression, cost-optimal block | 99% | 99.9% | 0.42% | 0 | 99.6% |
| LightGBM without balance fields, cost-optimal block | 95% | 97% | 0.61% | 0 | 96.3% |
| LightGBM, block at default 0.5 | 96% | 97% | 0.05% | 0 | 97.3% |
| LightGBM, cost-optimal block | 98% | 98.5% | 0.40% | 0 | 98.3% |
| LightGBM, block + review band | 98% | 98.5% | 0.10% | 15 | 98.4% |
| **Two-layer: BLOCK rules + LightGBM zones** | **99%** | **99.9%** | **0.17%** | **5** | **99.7%** |
| LightGBM, expected loss per transaction | 99.96% | 99.99% | 0.44% | 43 | 99.6% |

![Stress cost curve](stress_test/figures/07_cost_curve.png)

1. **The default 0.5 threshold is arbitrary.** It leaves 3.1M of fraud cost, against
   0.3M for the two-layer defence.
2. **Rules and model complement each other.** Rules only leave 4.4M, the model with
   its own best threshold 2.0M, both together 0.3M with 5 reviews a day and 0.17% of
   genuine customers blocked.
3. **What holds on validation drifts on test.** On validation the single
   cost-optimal threshold missed no case and blocked 0.16% of genuine customers. On
   test, with more fraud and different payee behaviour, it misses two cases and
   blocks 0.40%, close to the 0.5% limit. The expected-loss policy needs 43 reviews
   a day against a capacity of about 40. A bank would re-check these numbers on live
   data every week, which is what the monitoring step is for.
4. **Amount matters.** Blocking when calibrated probability × amount exceeds the
   cost of a false block stops the most money (99.99%), because a 5M transfer
   deserves scrutiny at a much lower score than a 5k one. It pays for that with more
   reviews and more genuine customers blocked.

![Zones](stress_test/figures/09_decision_zones.png)

## Why was it stopped? (SHAP, real data)

![SHAP summary](figures/10_shap_summary.png)
![SHAP cases](figures/11_shap_local_examples.png)

Every blocked transaction gets a reason. The rules act first, so on the real data
97.5% of blocks are explained by a rule (R2 50%, R1 48%); the other 2.5% are model
blocks whose top SHAP reason is "amount" (`tables/top_block_reasons.csv`). In the
stress test the model explains 18% of blocks. The three single cases:

- **Caught by the model, no rule blocks any leg:** a TRANSFER of exactly 10,000,000
  from an account holding 10.40M to a payee with a zero balance.
- **Worst false alarm:** a genuine CASH_OUT of 50,787 from an account with a zero
  balance to a payee with a zero balance. Its score is only 0.042, so it was not
  blocked: no genuine customer was.
- **Got through both layers:** a TRANSFER of 7,316,255 from an account holding
  17,316,255, exactly what is left after a 10,000,000 transfer. It moves 42% of the
  recorded balance and scores 0.002.

## Monitoring (real data)

![Monitoring](figures/12_monitoring.png)

Over the whole test period the score looks stable (PSI train vs test 0.008), even
though volume falls by about 90% and the fraud rate rises from 0.16% to 1.0%. That
average hides the end of the month: daily score PSI passes 0.25 on six of the last
seven days, when fraud is a larger share of a much smaller day. Payee-activity inputs
drift as well (payments received in 7 days PSI 0.68, hours since last received 0.63)
because there are fewer transactions to count. In production both would trigger a
check of whether the review volume and thresholds still fit.
