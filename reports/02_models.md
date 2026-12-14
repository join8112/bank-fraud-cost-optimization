# 02 · Models, class imbalance and leakage

> Simulated preview: numbers come from the built-in PaySim-style simulator.

## Set-up

- Scored transactions: TRANSFER and CASH_OUT after the 7-day warm-up.
- Time split: train → validation (model choice, thresholds) → test (reported).
- Every learned step (median imputation, scaling, under-sampling, SMOTE) is part
  of a scikit-learn / imbalanced-learn Pipeline fitted on the training period
  only; samplers act only during `fit`.
- Metrics: **PR-AUC**, and recall / precision if the top 0.5% or 1% of scores were
  alerted. Accuracy is not reported: approving everything is 99.8% accurate.

## Results (`tables/model_comparison.csv`, test period)

| Model | PR-AUC | Recall, top 1% | Precision, top 1% |
|---|---:|---:|---:|
| Logistic regression, class weights (baseline) | 0.911 | 92.9% | 58.7% |
| LightGBM, no weighting | 0.915 | 93.4% | 58.9% |
| LightGBM, class weights | 0.912 | 93.8% | 59.2% |
| LightGBM, under-sample 1:20 | 0.884 | 96.5% | 60.9% |
| LightGBM, under-sample + SMOTE | 0.866 | 96.9% | 61.2% |
| LightGBM + post-settlement fields (**leaky**, reference) | 0.950 | 96.0% | 60.6% |

The champion is picked by **validation** PR-AUC, excluding the leaky reference.
At a 1% alert rate precision is capped near 60% because fraud is only about 0.6%
of the test period: even a perfect ranking fills the other alerts with genuine
transactions, which is why the review band and costs matter more than another
0.01 of PR-AUC.

![PR curves](figures/05_pr_curves.png)

## Imbalance strategies

Re-weighting or re-sampling changes the score scale more than the ranking:
LightGBM without weighting ranks as well as with class weights, and SMOTE does
not help. Synthetic frauds interpolated between real ones create transactions
that never happen (half a "moves the whole balance" flag) and blur exactly the
behaviour that separates fraud. Because thresholds are chosen on a cost curve
anyway, calibrated scores are not required for the block / review decision; the
amount-aware policy in 03 recalibrates on validation with isotonic regression.

## Leakage check

![Leakage](figures/06_leakage_check.png)

PaySim records balances after settlement, and for fraud the payee's balance is
often not updated. A model given those fields scores higher, but they do not
exist when the transfer is authorised. It is kept as a reference only, as a
reminder that a suspiciously good score is a reason to check the data, not to
celebrate.
