# 02 · Models, class imbalance and leakage

Real data: Kaggle PaySim. Stress-test tables: [`stress_test/tables/`](stress_test/tables/).

## Set-up

- Scored transactions: TRANSFER and CASH_OUT after the 7-day warm-up.
- Time split: train → validation (model choice, thresholds) → test (reported).
- Every learned step (median imputation, scaling, under-sampling, SMOTE) is part
  of a scikit-learn / imbalanced-learn Pipeline fitted on the training period
  only; samplers act only during `fit`.
- Metrics: **PR-AUC**, and recall / precision if the top 0.5% or 1% of scores were
  alerted. Accuracy is not reported: approving everything is 99.87% accurate.

## Results on the real data (`tables/model_comparison.csv`)

| Model | Valid PR-AUC | Test PR-AUC |
|---|---:|---:|
| Logistic regression, class weights (baseline) | 0.9995 | 1.000 |
| LightGBM, no weighting (champion) | 1.000 | 1.000 |
| LightGBM, class weights | 1.000 | 1.000 |
| LightGBM, under-sample 1:20 | 1.000 | 1.000 |
| LightGBM, under-sample + SMOTE | 1.000 | 1.000 |
| LightGBM + post-settlement fields (**leaky**, reference) | 1.000 | 1.000 |

Every model ranks all test frauds above almost every genuine transaction. Recall
at the top 1% is 97.8% only because fraud is 1.02% of the test period, so the top
1% cannot hold all of it; precision there is 100%.

![PR curves](figures/05_pr_curves.png)

## Is a PR-AUC of 1.000 real?

A perfect score is a reason to check the data, not to celebrate. Three checks:

1. **Timing.** Every input exists when the transfer is authorised (amount and
   balances *before* the transaction, and history strictly earlier); the
   no-future unit test passes.
2. **Leakage reference.** Adding balances recorded *after* settlement, which the
   bank would not have, gives no further gain (figure 06). If the good score came
   from leakage, removing those fields would have hurt.
3. **Where the signal comes from.** SHAP puts 42% of the model's attention on
   "moves the whole balance" (figure 10), and in the data that flag alone covers
   98% of fraud with 99.9% precision (01).

So the separation is genuine but comes from how PaySim generates fraud. It says
nothing about how a model would do on a real bank's transfers, which is why the
pipeline is also run on a noisier simulation.

## Stress test (`stress_test/tables/model_comparison.csv`, test period)

| Model | PR-AUC | Recall, top 1% | Precision, top 1% |
|---|---:|---:|---:|
| Logistic regression, class weights (baseline) | 0.911 | 92.9% | 58.7% |
| LightGBM, no weighting (champion) | 0.915 | 93.4% | 58.9% |
| LightGBM, class weights | 0.912 | 93.8% | 59.2% |
| LightGBM, under-sample 1:20 | 0.884 | 96.5% | 60.9% |
| LightGBM, under-sample + SMOTE | 0.866 | 96.9% | 61.2% |
| LightGBM + post-settlement fields (**leaky**) | 0.950 | 96.0% | 60.6% |

Here the choices matter:

- **Re-weighting or re-sampling changes the score scale more than the ranking.**
  Unweighted LightGBM ranks as well as with class weights, and SMOTE hurts:
  synthetic frauds interpolated between real ones create transactions that never
  happen (half a "moves the whole balance" flag) and blur exactly the behaviour
  that separates fraud. Thresholds are chosen on a cost curve anyway (03).
- **Leakage shows up as a better score**: post-settlement balances lift PR-AUC
  from 0.92 to 0.95. The model is excluded because those fields do not exist at
  authorisation time.
