# 02 · Models, class imbalance and leakage

Data: Kaggle PaySim (public, simulated). Stress-test tables: [`stress_test/tables/`](stress_test/tables/).

## Set-up

- Scored transactions: TRANSFER and CASH_OUT after the 7-day warm-up.
- Time split: train → validation (model choice, thresholds) → test (reported).
- Every learned step (median imputation, scaling, under-sampling, SMOTE) is part
  of a scikit-learn / imbalanced-learn Pipeline fitted on the training period
  only; samplers act only during `fit`.
- Metrics: **PR-AUC**, and recall / precision if the top 0.5% or 1% of scores were
  alerted. Accuracy is not reported: approving everything is 99.87% accurate.

## Results on PaySim (`tables/model_comparison.csv`)

| Model | Valid PR-AUC | Test PR-AUC |
|---|---:|---:|
| Logistic regression, class weights (baseline) | 0.9999 | 1.000 |
| LightGBM, no weighting (champion) | 1.000 | 1.000 |
| LightGBM, class weights | 1.000 | 1.000 |
| LightGBM, under-sample 1:20 | 1.000 | 1.000 |
| LightGBM, under-sample + SMOTE | 1.000 | 1.000 |
| LightGBM without any balance field (reference) | 0.680 | 0.741 |
| LightGBM + post-settlement fields (**leaky**, reference) | 1.000 | 1.000 |

Every model that sees the balances ranks all test frauds above almost every genuine transaction. Recall
at the top 1% is 97.8% only because fraud is 1.02% of the test period, so the top
1% cannot hold all of it; precision there is 100%.

![PR curves](figures/05_pr_curves.png)

## Is a PR-AUC of 1.000 real?

A perfect score is a reason to check the data, not to celebrate. Four checks:

1. **Timing.** Every input exists when the transfer is authorised (amount and
   balances *before* the transaction, and history strictly earlier); the
   no-future unit test passes.
2. **Leakage reference.** Adding balances recorded *after* settlement, which the
   bank would not have, gives no further gain (figure 06). If the good score came
   from leakage, removing those fields would have hurt.
3. **Where the signal comes from.** SHAP puts 44% of the model's attention on
   "moves the whole balance" (figure 10), and in the data that flag alone covers
   98% of fraud with 99.9% precision (01).
4. **Without the balance fields.** PaySim's description warns that the four balance
   columns should not be used for fraud detection, because transactions detected as
   fraud are cancelled and the balances can carry a trace of that. The two "after"
   columns are never used here. The two "before" columns exist when a real bank
   decides, so I keep them, but the warning is fair: payee balance before, for
   example, takes 13% of the SHAP attention. A reference model without the six
   features built on balances drops to PR-AUC 0.741. It still stops 99.5% of fraud
   cases, most likely through the cash-out that repeats a transfer's amount, but
   blocks 702 genuine customers to do it (03).

So the separation is genuine but comes from how PaySim generates fraud. It says
nothing about how a model would do on a real bank's transfers, which is why the
pipeline is also run on a noisier simulation.

## Stress test (`stress_test/tables/model_comparison.csv`, test period)

| Model | PR-AUC | Recall, top 1% | Precision, top 1% |
|---|---:|---:|---:|
| Logistic regression, class weights (baseline) | 0.872 | 89.8% | 56.7% |
| LightGBM, no weighting (champion) | 0.894 | 91.2% | 57.5% |
| LightGBM, class weights | 0.892 | 92.5% | 58.4% |
| LightGBM, under-sample 1:20 | 0.864 | 95.6% | 60.3% |
| LightGBM, under-sample + SMOTE | 0.829 | 93.4% | 58.9% |
| LightGBM without any balance field (reference) | 0.583 | 55.3% | 34.9% |
| LightGBM + post-settlement fields (**leaky**) | 0.943 | 95.6% | 60.3% |

Here the choices matter:

- **Re-weighting or re-sampling changes the score scale more than the ranking.**
  Unweighted LightGBM ranks as well as with class weights, and SMOTE does not help.
  It is given a fair chance: neighbours are found on scaled columns, flags are copied
  rather than averaged, and counts are rounded (`FraudSMOTE`). But a synthetic fraud
  still breaks the links between columns that give real fraud away, such as amount =
  balance. Thresholds are chosen on a cost curve anyway (03).
- **Leakage shows up as a better score**: post-settlement balances lift PR-AUC
  from 0.89 to 0.94. The model is excluded because those fields do not exist at
  authorisation time.
