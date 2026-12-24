# Bank Fraud Cost Optimization

**An end-to-end fraud defence for mobile-money transfers: DuckDB SQL features, a
rule layer plus LightGBM, thresholds chosen by money instead of accuracy, SHAP
reason codes, drift monitoring and a Streamlit cost simulator.**

[![Open the live dashboard](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://bank-fraud-cost-optimization.streamlit.app/)
**Live demo:** [bank-fraud-cost-optimization.streamlit.app](https://bank-fraud-cost-optimization.streamlit.app/): move the block and review
thresholds and the cost assumptions, and switch between the PaySim data and the stress test.

[![Dashboard](reports/figures/dashboard.png)](https://bank-fraud-cost-optimization.streamlit.app/)

> **中文摘要**
> 這是我的第二個銀行數據分析作品集專案（第一個是 [信用風險評分卡](https://github.com/join8112/home-credit-risk-scorecard)），主題是**防詐交易偵測與成本最佳化**。
> 資料來自 Kaggle **PaySim** 行動支付交易模擬資料（約 636 萬筆、31 天、詐欺約 0.13%）。
> 流程：用 **DuckDB SQL**（CTE、CASE WHEN、視窗函數）做帳戶行為特徵 → 依時間切分訓練／驗證／測試 → Logistic Regression 基準模型對照 **LightGBM**，比較 class weight、欠採樣、SMOTE 等不平衡處理（全部放在 Pipeline 內，只對訓練期 fit）→ 用 **PR-AUC、Recall、Precision** 評估，不看 Accuracy →
> 建立**成本矩陣**（漏掉詐欺的損失、誤擋客戶的客服與流失成本、人工審核成本；同一筆錢的「轉帳＋提領」只算一次損失），在審核量與誤擋率上限下找最省錢的閾值 →
> 設計「**規則先擋明顯案例，模型處理灰色地帶**」的雙層防線，分成放行／人工審核／攔截三區 → SHAP 說明「為什麼這筆被攔」→ PSI 漂移監控 → Streamlit 儀表板用滑桿即時看攔截率、誤擋率、審核量與省下的金額。
> 結果：測試期 2,003 起詐欺、32 億。兩條 SQL 攔截規則零誤擋，擋下 99.7% 的案件與 98.5% 的金額；LightGBM 提高到 99.9% 與 99.8%，而且幾乎都在第一步「轉帳」就攔下，規則在這一步只攔得下 69% 的金額。因為 PaySim 的詐欺幾乎可以完美分開，我另外做了加入雜訊的**壓力測試**，用來展示門檻、審核量與誤擋率之間的取捨。
> 面試講稿（1 分鐘與 3 分鐘版）在 [reports/executive_summary.md](reports/executive_summary.md)。

![Rules and model on the PaySim data](reports/figures/08_policy_comparison.png)

## Why this project

A fraud model is only useful once someone decides what to do with its score.
Block too little and the bank refunds stolen money; block too much and genuine
customers are stuck on the phone with the call centre, and some of them leave.
This project treats fraud detection as a **cost decision under operational
limits** (review-team capacity, a cap on genuine customers blocked) rather than as
a classification contest, and shows every step a bank would ask about: where the
features come from, how leakage was ruled out, why a transfer was stopped and how
to know when the model goes stale.

## Results on the public dataset (Kaggle PaySim)

6,362,620 transactions over 31 days, 8,213 of them fraud (0.13%), all in
TRANSFER and CASH_OUT. The test period is days 16–31: 390,510 transfers and
cash-outs with 2,003 fraud cases worth 3.2B. Thresholds were chosen on the
validation period and applied unchanged.

**A case is one theft, counted once.** PaySim logs a takeover as a TRANSFER to a
mule and a CASH_OUT of the same amount in the same hour: 3,993 fraud rows here, but
2,003 thefts. A case is stopped when either leg is stopped.

| Policy on the test period | Fraud cases stopped | Money stopped | Genuine customers blocked | Reviews per day | Fraud cost saved |
|---|---:|---:|---:|---:|---:|
| Naive rule: review every TRANSFER > 200k | 64.8% | 93.4% | 0 | 3,952 | 92.8% |
| **Rules only** (SQL, layer 1) | **99.7%** | **98.5%** | **0** | **7** | **98.5%** |
| LightGBM without any balance field | 99.5% | 99.2% | 702 | 0 | 99.2% |
| Logistic regression, cost-optimal threshold | 99.9% | 99.7% | 0 | 0 | 99.7% |
| **LightGBM, any threshold from 0.5 to the cost optimum** | **99.9%** | **99.8%** | **0** | **0** | **99.8%** |

What the PaySim data says:

- **One SQL feature nearly solves PaySim.** "Moves the whole balance" fires on
  0.15% of transactions, covers 98% of fraud rows and is fraud 99.9% of the time.
  The two hard BLOCK rules built on it stop 1,997 of 2,003 cases with no genuine
  customer blocked.
- **The model adds little on top of the rules, and it adds it earlier.** The rules
  miss 6 cases worth 47M; LightGBM stops 4 of them, such as a 10.4M balance emptied
  with a transfer of exactly 10,000,000. The bigger difference is timing: rule R2
  only fires at the cash-out. If the money can no longer be frozen once it has
  reached the mule (say, an account at another bank), the BLOCK rules save 69% of
  it and LightGBM still saves 99.8%, because it stops the transfer itself.
- **PR-AUC 1.000 is a property of the simulator, not a production claim.** Every
  feature exists at authorisation time, the no-future test passes, and adding
  post-settlement balances gives no further gain. Real bank fraud is far noisier.
- **It leans on balance fields the dataset's author warns about.** PaySim's
  description says the balance columns should not be used for fraud detection,
  because detected frauds are cancelled. I only use balances from *before* the
  transaction, which a bank does have, but I also report a model without any of
  them: PR-AUC falls from 1.000 to 0.741, and it still stops 99.5% of cases at the
  price of 702 genuine customers blocked (0.18%).
- **That is why there is a stress test.** The same pipeline on a deliberately
  noisier simulation (below) is where the threshold, review band and false-block
  guardrail actually matter.
- **Monitoring catches a real shift.** Daily volume falls by about 90% after day 17
  while fraud keeps arriving, so the test fraud rate is 1.0% against 0.16% in
  training. Over the whole test period the score looks stable (PSI 0.02), but day by
  day it is on watch from day 22 (PSI above 0.10) and passes 0.25 on days 27 and 31.
  Payee-activity inputs move more (PSI 0.4–0.6) and are flagged for investigation.

| | |
|---|---|
| ![Behaviour lift](reports/figures/04_behaviour_lift.png) | ![SHAP cases](reports/figures/11_shap_local_examples.png) |
| ![SHAP](reports/figures/10_shap_summary.png) | ![Monitoring](reports/figures/12_monitoring.png) |

## Stress test: where the trade-offs show

`make stress-test` runs the identical pipeline on the built-in PaySim-style
simulator with realistic noise: only about 72% of frauds drain the balance,
legitimate customers sometimes do, and new payees and night activity are common
among genuine customers too. Outputs live in
[`reports/stress_test/`](reports/stress_test/) and in the dashboard's dataset switch.

Thresholds were chosen on validation under two limits: at most 1% of volume
reviewed (about 45 a day here) and at most 0.5% of genuine customers blocked.

**One simulated month is not enough.** Its test period has only about 118 fraud cases,
and a few large ones decide which policy looks best. So `make stress-seeds` repeats
everything, from the raw log to the thresholds, on 20 simulated months:

| Policy | Fraud cost saved, mean (worst month) | Cost left, mean | Genuine customers blocked | Reviews per day | Months within both limits | Months cheapest |
|---|---:|---:|---:|---:|---:|---:|
| Naive rule: review every TRANSFER > 200k | 91.7% (90.3%) | 11.9M | 0% | 656 | 0 of 20 | 0 |
| Rules only (BLOCK + REVIEW) | 90.1% (79.4%) | 14.5M | 0.21% | 58 | 0 of 20 | 0 |
| LightGBM, default 0.5 threshold | 97.3% (93.1%) | 4.0M | 0.07% | 0 | 20 of 20 | 0 |
| LightGBM, cost-optimal threshold | 99.0% (94.9%) | 1.6M | 0.45% | 0 | 12 of 20 | 2 |
| **LightGBM, block + review band** | 99.3% (95.1%) | 1.1M | 0.18% | 20 | **18 of 20** | **8** |
| **Two-layer: BLOCK rules + LightGBM zones** | 99.2% (95.0%) | 1.3M | 0.31% | 13 | 16 of 20 | 7 |
| LightGBM, expected loss per transaction | **99.5% (98.9%)** | **0.7M** | 0.56% | 76 | 2 of 20 | 3 |

- **The model beats rules on their own every time.** Every cost-based use of the score
  costs less than rules only in all 20 months, and even the arbitrary 0.5 threshold
  does in 19.
- **Choosing the threshold by cost pays.** It costs less than 0.5 in 16 of 20 months;
  with a review band or the BLOCK rules added, in 18 and 19.
- **A second line of defence helps, but which one is a tie.** Adding the BLOCK rules
  beats the single threshold in 16 months and a review band does in 13; against each
  other they split 9 to 11.
- **Limits met on validation do not hold by themselves.** The single threshold blocks
  too many genuine customers in 8 of 20 months. A bank has to re-check its limits on
  live data.
- **Amount-aware decisions are the safest on money and the hardest to staff.** Expected
  loss per transaction has the best worst month, but keeps both limits in only 2.

![Twenty simulated months](reports/stress_test/figures/13_seed_stability.png)

The figures, SHAP cases and dashboard view of the stress test show one of these months
(seed 42).

Full write-ups (PaySim and stress test): [01 data and EDA](reports/01_data_and_eda.md) ·
[02 models](reports/02_models.md) · [03 cost and two-layer defence](reports/03_cost_and_defence.md) ·
[executive summary and interview scripts](reports/executive_summary.md).

## Method in one screen

1. **SQL feature layer** (`sql/`, DuckDB): cleaning and data-quality counts,
   then account behaviour with window functions that only look backwards on an
   event clock (`step`, then file order): sender and payee activity in the last
   1h / 24h / 7d (whole clock hours, as in the log), amount against the sender's
   7-day average, "payee received nothing in 7 days", "moves the whole balance",
   "a transfer of the same amount in the last hour". Deposits (CASH_IN) move money
   the other way, so they do not count as paid or received. Tests cut the log in half to check that no earlier feature
   changes, and check that each window reaches exactly as far back as it says
   (`tests/test_pipeline.py`).
2. **Rules** (`sql/rules/03_rule_engine.sql`): four transparent rules, two of them
   hard BLOCK rules, with precision and recall per period.
3. **Models** (`src/fraudcost/train_evaluate.py`): logistic regression baseline and
   LightGBM with no weighting, class weights, under-sampling and under-sampling +
   SMOTE, plus two reference models that never compete: one without balance fields
   and one with leaky post-settlement fields. Every learned step sits inside a
   scikit-learn / imbalanced-learn Pipeline fitted on the training period only. Metrics: PR-AUC, recall and
   precision at the top 0.5% / 1%; accuracy is never reported.
4. **Cost matrix and thresholds** (`src/fraudcost/cost.py`, `policy.py`): missed
   fraud costs its amount, once per case, a wrongly blocked customer 2,000
   (call-centre time plus churn risk), a manual review 150, analysts stop 95% of reviewed fraud. Block
   and review thresholds are grid-searched on validation under a review capacity
   (1% of volume) and a false-block cap (0.5% of genuine customers), then applied
   unchanged to test. An amount-aware variant (calibrated probability × amount)
   is included.
5. **Explainability** (`explainability.py`): SHAP global importance, a reason code
   for every blocked transaction (the rule for a rule block, the top SHAP feature
   for a model block), and three single cases: fraud the rules missed but the model
   caught, the worst false alarm, and the fraud that got away.
6. **Repeated stress test** (`stress_seeds.py`): the whole simulation on 20 random
   months, to see which conclusions are more than luck.
7. **Monitoring** (`monitor.py`): PSI of the score daily and of every input over the
   test period.
8. **Dashboard** (`dashboard/app.py`): sliders for the thresholds and every cost
   assumption, and a switch between the PaySim data and the stress test; it reads
   aggregated score-bin counts and the report tables.

## Interactive demo

**Live:** [https://bank-fraud-cost-optimization.streamlit.app/](https://bank-fraud-cost-optimization.streamlit.app/)

A Streamlit app ([`dashboard/app.py`](dashboard/app.py)) lets you move the block
and review thresholds, switch the rule layer on or off and change every cost
assumption, and immediately see fraud cases stopped, money stopped, genuine customers
blocked, reviews per day and the net saving; it also shows the SHAP reason codes
for single transactions and the drift monitor. A switch in the sidebar moves
between the PaySim results and the stress test.

```bash
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

The app reads only the files in `dashboard/data/`: score-bin counts of the test
period, the report tables, and three single transactions as SHAP examples (amounts
and features, no account names). It needs **no Kaggle data** and can be deployed as-is on
[Streamlit Community Cloud](https://streamlit.io/cloud) (*New app* → this
repository → main file `dashboard/app.py`).

## Model risk, monitoring, privacy and fairness

- **Monitoring after launch:** daily PSI of the score and of every input
  (< 0.10 stable, 0.10–0.25 watch, > 0.25 investigate), the alert rate and the
  review queue against capacity, and confirmed-fraud labels fed back weekly to
  re-check precision and recall. Fraudsters adapt, so the rules and thresholds
  are reviewed monthly and the model retrained when PSI or recall moves.
- **Personal data (個資法):** the model needs no name, ID number or address;
  account IDs are only used inside the SQL layer to build behaviour counts and
  never leave it. The published files hold aggregates, plus three example
  transactions without account IDs; with real customers those would be made up.
  Kaggle credentials live in GitHub Secrets and never touch the code or logs.
- **Explainability and fairness:** each block comes with reason codes in business
  terms, which customer service can tell the customer and an auditor can check,
  in line with the FSC's 2024 guidelines on AI in finance (金管會《金融業運用人工智慧(AI)指引》:
  fairness, transparency and explainability, privacy, robustness, accountability).
  PaySim has no demographic fields, so group fairness cannot be measured here; in
  production I would test block rates by age group and region, watch proxies such
  as night-time activity (shift workers), and keep a human in the loop for every
  block a customer disputes.

## Repository layout

```
sql/
  staging/01_data_cleaning.sql     data-quality counts, de-duplication, clean table
  features/02_feature_eng.sql      CTEs + window functions, time split
  rules/03_rule_engine.sql         layer-1 rules and their precision / recall
src/fraudcost/
  simulate.py          PaySim-style data with the same schema (no Kaggle needed)
  build_features.py    load into DuckDB, run the SQL, checks, export parquet
  eda.py               SQL-driven EDA tables and figures
  preprocessing.py     feature lists and leakage-safe pipelines
  train_evaluate.py    baseline vs LightGBM, imbalance strategies, leakage check
  policy.py            cost matrix (one loss per case), pass / review / block policy, threshold search
  cost.py              thresholds on validation, policies compared on test
  stress_seeds.py      the stress test repeated on 20 simulated months
  explainability.py    SHAP global, reason codes, single transactions
  monitor.py           PSI of score and inputs, daily
  export_dashboard.py  aggregated dashboard inputs
dashboard/  app.py + data/ (aggregates and three example transactions)
reports/    01-03 write-ups, executive_summary.md, figures/ and tables/ (PaySim),
            stress_test/ (noisier simulation)
tests/      schema, no-future-leakage, windows, cost maths, PSI, SHAP, dashboard
constraints.txt  exact package versions behind the published results
.github/workflows/  ci.yml (simulated, every push), real-data.yml (Kaggle, manual)
```

## Reproduce

Requirements: Python 3.11+. `make setup` installs the exact versions in
`constraints.txt` that produced the published results.

```bash
make setup        # pip install
make stress-test  # simulator -> SQL -> EDA -> models -> cost -> SHAP -> PSI -> dashboard data,
                  # written to reports/stress_test (~2 min, no Kaggle account needed)
make stress-seeds # the same on 20 simulated months (~2 min on 4 cores, after stress-test)
make test         # unit tests incl. the no-future-leakage check
make app          # Streamlit dashboard
```

### Reproduce with the Kaggle data

The public dataset is [PaySim on Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1)
(`ealaxi/paysim1`). It is not redistributed here: `data/` is git-ignored.

- **On GitHub, without your key ever leaving GitHub:** add two repository secrets,
  `KAGGLE_USERNAME` and `KAGGLE_KEY` (Settings → Secrets and variables → Actions),
  then run the **Real data (Kaggle PaySim)** workflow from the Actions tab. It
  downloads the data on a temporary runner, runs the pipeline and commits only the
  aggregated figures, tables and dashboard inputs.
- **On your own machine:** put your `kaggle.json` in `~/.kaggle/` and run
  `make all` (download ≈ 180 MB, pipeline ≈ 10–20 minutes).

`make all-sim` runs the simulator into the default folders (even if the Kaggle file
is there) and overwrites the PaySim results; use `make stress-test` instead.
