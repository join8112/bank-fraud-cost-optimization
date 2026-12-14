# Bank Fraud Cost Optimization

**An end-to-end fraud defence for mobile-money transfers: DuckDB SQL features, a
rule layer plus LightGBM, thresholds chosen by money instead of accuracy, SHAP
reason codes, drift monitoring and a Streamlit cost simulator.**

[![Open the live dashboard](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://bank-fraud-cost-optimization.streamlit.app/)
**Live demo:** [bank-fraud-cost-optimization.streamlit.app](https://bank-fraud-cost-optimization.streamlit.app/): move the block and review
thresholds and the cost assumptions, and switch between the real data and the stress test.

[![Dashboard](reports/figures/dashboard.png)](https://bank-fraud-cost-optimization.streamlit.app/)

> **中文摘要**
> 這是我的第二個銀行數據分析作品集專案（第一個是 [信用風險評分卡](https://github.com/join8112/home-credit-risk-scorecard)），主題是**防詐交易偵測與成本最佳化**。
> 資料來自 Kaggle **PaySim** 行動支付交易模擬資料（約 636 萬筆、31 天、詐欺約 0.13%）。
> 流程：用 **DuckDB SQL**（CTE、CASE WHEN、視窗函數）做帳戶行為特徵 → 依時間切分訓練／驗證／測試 → Logistic Regression 基準模型對照 **LightGBM**，比較 class weight、欠採樣、SMOTE 等不平衡處理（全部放在 Pipeline 內，只對訓練期 fit）→ 用 **PR-AUC、Recall、Precision** 評估，不看 Accuracy →
> 建立**成本矩陣**（漏掉詐欺的損失、誤擋客戶的客服與流失成本、人工審核成本），在審核量與誤擋率上限下找最省錢的閾值 →
> 設計「**規則先擋明顯案例，模型處理灰色地帶**」的雙層防線，分成放行／人工審核／攔截三區 → SHAP 說明「為什麼這筆被攔」→ PSI 漂移監控 → Streamlit 儀表板用滑桿即時看攔截率、誤擋率、審核量與省下的金額。
> 結果：在真實 PaySim 資料上，一個 SQL 特徵「把帳戶餘額全部轉走」就涵蓋 98% 的詐欺，規則層零誤擋即擋下 98% 詐欺；LightGBM 補上規則漏掉、但金額很大的 1,000 萬分段轉帳，擋下 99.95% 詐欺與 99.9% 金額。因為 PaySim 的詐欺幾乎可以完美分開，我另外做了加入雜訊的**壓力測試**，用來展示門檻、審核量與誤擋率之間的取捨。
> 面試講稿（1 分鐘與 3 分鐘版）在 [reports/executive_summary.md](reports/executive_summary.md)。

![Rules and model on the real data](reports/figures/08_policy_comparison.png)

## Why this project

A fraud model is only useful once someone decides what to do with its score.
Block too little and the bank refunds stolen money; block too much and genuine
customers are stuck on the phone with the call centre, and some of them leave.
This project treats fraud detection as a **cost decision under operational
limits** (review-team capacity, a cap on genuine customers blocked) rather than as
a classification contest, and shows every step a bank would ask about: where the
features come from, how leakage was ruled out, why a transfer was stopped and how
to know when the model goes stale.

## Results on the real data (Kaggle PaySim)

6,362,620 transactions over 31 days, 8,213 of them fraud (0.13%), all in
TRANSFER and CASH_OUT. The test period is days 16–31: 390,510 transfers and
cash-outs with 3,993 frauds worth 6.3B. Thresholds were chosen on the validation
period and applied unchanged.

| Policy on the test period | Frauds stopped | Money stopped | Genuine customers blocked | Reviews per day | Fraud cost saved |
|---|---:|---:|---:|---:|---:|
| Naive rule: review every TRANSFER > 200k | 32.5% | 47.2% | 0 | 3,757 | 46.9% |
| **Rules only** (SQL, layer 1) | **98.1%** | **88.0%** | **0** | **7** | **88.0%** |
| Logistic regression, cost-optimal threshold | 99.95% | 99.8% | 20 | 0 | 99.8% |
| **LightGBM, any threshold from 0.5 to the cost optimum** | **99.95%** | **99.9%** | **0** | **0** | **99.9%** |

What the real data says:

- **One SQL feature nearly solves PaySim.** "Moves the whole balance" fires on
  0.15% of transactions, covers 98% of fraud and is fraud 99.9% of the time. The
  two hard BLOCK rules built on it stop 98% of fraud with no genuine customer
  blocked.
- **The model earns its place on the money, not the count.** The frauds the rules
  miss are only 2% of cases but 12% of the stolen amount, such as a 10.4M balance
  emptied with a transfer of exactly 10,000,000, so no single transfer moves the
  whole balance. LightGBM catches them (figure 11); 2 of 3,993 frauds get through.
- **PR-AUC 1.000 is a property of the simulator, not a production claim.** I
  checked it is not leakage: every feature exists at authorisation time, the
  no-future test passes, and adding post-settlement balances gives no further gain.
  Real bank fraud is far noisier, so every threshold looks the same here.
- **That is why there is a stress test.** The same pipeline on a deliberately
  noisier simulation (below) is where the threshold, review band and false-block
  guardrail actually matter.
- **Monitoring catches a real shift.** Daily volume falls by about 90% after day 17
  while fraud keeps arriving, so the test fraud rate is 1.0% against 0.16% in
  training. The score stays stable (PSI 0.009), but payee-activity inputs move
  (PSI 0.4–0.7) and are flagged for investigation.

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
reviewed (about 40 a day here) and at most 0.5% of genuine customers blocked.
Every policy below met both limits on validation.

| Policy on the stress-test period | Frauds stopped | Genuine customers blocked | Reviews per day | Fraud cost saved |
|---|---:|---:|---:|---:|
| Rules only (layer 1) | 70% | 0.16% | 53 | 69% |
| LightGBM, default 0.5 threshold | 73% | 0.05% | 0 | 76% |
| LightGBM, cost-optimal threshold | 99% | 0.99% (over the limit) | 0 | 99.5% |
| **Two-layer: BLOCK rules + LightGBM pass / review / block** | **99%** | **0.45%** | **45 (over the limit)** | **99.4%** |
| LightGBM, expected loss per transaction | 99% | 0.49% | 38 | 99.7% |

- **The default 0.5 threshold leaves a quarter of fraud through**; the cost curve
  stops almost all of it.
- **Limits set on validation drift in production.** The single cost-optimal
  threshold blocked 0.46% of genuine customers on validation but 0.99% on test,
  twice the limit, because the test period has more fraud and different payee
  behaviour. The two-layer defence keeps false blocks under 0.5% but needs about
  45 reviews a day against a capacity of about 40. Only the amount-aware
  expected-loss policy stays inside both limits, with the best saving. The
  lesson for a bank: re-check threshold limits on live data, not only once.
- **A leaky model looks better**: post-settlement balances lift PR-AUC from 0.92
  to 0.95, and that model is excluded.

![Stress-test cost curve](reports/stress_test/figures/07_cost_curve.png)

Full write-ups (real data and stress test): [01 data and EDA](reports/01_data_and_eda.md) ·
[02 models](reports/02_models.md) · [03 cost and two-layer defence](reports/03_cost_and_defence.md) ·
[executive summary and interview scripts](reports/executive_summary.md).

## Method in one screen

1. **SQL feature layer** (`sql/`, DuckDB): cleaning and data-quality counts,
   then account behaviour with window functions that only look backwards on an
   event clock (`step`, then file order): sender and payee activity in the last
   1h / 24h / 7d, amount against the sender's 7-day average, "payee received
   nothing in 7 days", "moves the whole balance", "a transfer of the same amount
   in the last hour". A test cuts the log in half and checks that no earlier
   feature changes (`tests/test_pipeline.py`).
2. **Rules** (`sql/rules/03_rule_engine.sql`): four transparent rules, two of them
   hard BLOCK rules, with precision and recall per period.
3. **Models** (`src/fraudcost/train_evaluate.py`): logistic regression baseline and
   LightGBM with no weighting, class weights, under-sampling and under-sampling +
   SMOTE. Every learned step sits inside a scikit-learn / imbalanced-learn
   Pipeline fitted on the training period only. Metrics: PR-AUC, recall and
   precision at the top 0.5% / 1%; accuracy is never reported.
4. **Cost matrix and thresholds** (`src/fraudcost/cost.py`, `policy.py`): missed
   fraud costs its amount, a wrongly blocked customer 2,000 (call-centre time plus
   churn risk), a manual review 150, analysts stop 95% of reviewed fraud. Block
   and review thresholds are grid-searched on validation under a review capacity
   (1% of volume) and a false-block cap (0.5% of genuine customers), then applied
   unchanged to test. An amount-aware variant (calibrated probability × amount)
   is included.
5. **Explainability** (`explainability.py`): SHAP global importance, reason codes
   for every blocked transaction, and three single cases: fraud the rules missed
   but the model caught, the worst false alarm, and the fraud that got away.
6. **Monitoring** (`monitor.py`): PSI of the score and every input, daily.
7. **Dashboard** (`dashboard/app.py`): sliders for the thresholds and every cost
   assumption, and a switch between the real data and the stress test; it reads
   only aggregated score-bin counts.

## Interactive demo

**Live:** [https://bank-fraud-cost-optimization.streamlit.app/](https://bank-fraud-cost-optimization.streamlit.app/)

A Streamlit app ([`dashboard/app.py`](dashboard/app.py)) lets you move the block
and review thresholds, switch the rule layer on or off and change every cost
assumption, and immediately see frauds stopped, money stopped, genuine customers
blocked, reviews per day and the net saving; it also shows the SHAP reason codes
for single transactions and the drift monitor. A switch in the sidebar moves
between the real PaySim results and the stress test.

```bash
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

The app reads only the aggregated files in `dashboard/data/` (score-bin counts of
the test period and report tables, no transaction rows or account names), so it
needs **no Kaggle data** and can be deployed as-is on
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
  never leave it. The dashboard and every published file hold aggregates only.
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
  policy.py            cost matrix, pass / review / block policy, threshold search
  cost.py              thresholds on validation, policies compared on test
  explainability.py    SHAP global, reason codes, single transactions
  monitor.py           PSI of score and inputs, daily
  export_dashboard.py  aggregated dashboard inputs
dashboard/  app.py + data/ (aggregates only)
reports/    01-03 write-ups, executive_summary.md, figures/ and tables/ (real data),
            stress_test/ (noisier simulation)
tests/      schema, no-future-leakage, cost maths, PSI
.github/workflows/  ci.yml (simulated, every push), real-data.yml (Kaggle, manual)
```

## Reproduce

Requirements: Python 3.10+.

```bash
make setup        # pip install
make stress-test  # simulator -> SQL -> EDA -> models -> cost -> SHAP -> PSI -> dashboard data,
                  # written to reports/stress_test (~2 min, no Kaggle account needed)
make test         # unit tests incl. the no-future-leakage check
make app          # Streamlit dashboard
```

### Reproduce with the real data

The real data is [PaySim on Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1)
(`ealaxi/paysim1`). It is not redistributed here: `data/` is git-ignored.

- **On GitHub, without your key ever leaving GitHub:** add two repository secrets,
  `KAGGLE_USERNAME` and `KAGGLE_KEY` (Settings → Secrets and variables → Actions),
  then run the **Real data (Kaggle PaySim)** workflow from the Actions tab. It
  downloads the data on a temporary runner, runs the pipeline and commits only the
  aggregated figures, tables and dashboard inputs.
- **On your own machine:** put your `kaggle.json` in `~/.kaggle/` and run
  `make all` (download ≈ 180 MB, pipeline ≈ 10–20 minutes).

`make all-sim` runs the simulator into the default folders and overwrites the
real-data results there; use `make stress-test` instead.
