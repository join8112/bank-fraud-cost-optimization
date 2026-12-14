# 01 · Data, SQL feature layer and EDA

> Simulated preview: numbers come from the built-in PaySim-style simulator and
> will be replaced by the Kaggle run.

## Data

[PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) simulates a mobile-money
service from real transaction logs: 744 hourly steps (31 days), five transaction
types, origin and destination accounts with balances before and after, and the
label `isFraud`. In the data, fraud is an account takeover: the victim's balance
is transferred to a mule account and then cashed out.

| Check (`sql/staging/01_data_cleaning.sql`) | Result |
|---|---|
| Rows, non-positive amounts, missing accounts, negative balances | see `tables/dq_summary.csv` |
| Exact duplicate records | removed with `ROW_NUMBER() ... QUALIFY` |
| Destination balances that do not add up | common, a known PaySim artefact (see 02, leakage) |
| Legacy flag `isFlaggedFraud` | fires almost never: a useless rule on its own |

## What the data says

![Fraud by type](figures/01_fraud_by_type.png)

**Fraud only happens in TRANSFER and CASH_OUT**, so those are the transactions the
model scores (about 40% of volume). The other types still feed account history.

![Hourly](figures/02_hourly_pattern.png)

**Customers sleep, fraudsters do not.** Genuine volume collapses at night while
fraud keeps arriving, so the fraud rate between midnight and 6 am is several
times the daytime rate.

![Behaviour lift](figures/04_behaviour_lift.png)

**Behaviour gives fraud away** (training period only): a transfer of the same
amount in the previous hour, moving the whole balance and paying an account that
received nothing in 7 days each multiply the fraud rate many times over.

![Daily](figures/03_daily_volume_split.png)

**Volume and fraud rate move over the month**, so a random split would mix
future patterns into training. The split follows time: days 1–7 are a warm-up
used only as history, then the remaining scored transactions are cut at whole
hours into 60% train, 20% validation, 20% test (`tables/split_summary.csv`).

## SQL feature layer (`sql/features/02_feature_eng.sql`)

Every feature only uses what the bank knows when the transaction is authorised:
the request itself and rows strictly earlier on the event clock
`event_t = step × 10,000,000 + file position`. Windows end at `1 PRECEDING`.

| Group | Features | SQL |
|---|---|---|
| Request | amount, balances before, amount ÷ balance, moves the whole balance, hour, night | `CASE WHEN` |
| Sender history | transactions and amount in the last 24h / 7d, amount ÷ 7-day average | `COUNT/SUM/AVG OVER (RANGE ... PRECEDING)` |
| Payee history | payments received in 1h / 24h / 7d, transfers received in 24h, hours since last received, new payee | windows + conditional aggregation |
| Pattern | earlier TRANSFER of the same amount in the last hour | `PARTITION BY amount` window |
| Post-settlement (excluded) | balance mismatches after settlement | kept only for the leakage demo |

A unit test (`tests/test_pipeline.py::test_features_use_only_the_past`) builds
the features on the full log and on the log cut at step 400 and checks that every
earlier row gets exactly the same features.

**Lesson learned.** The first version used "all history so far" counts. In a
31-day extract those grow with the calendar, so the model would learn the date
and the inputs drifted with PSI above 7. Bounded 1h / 24h / 7d windows plus the
7-day warm-up fixed it.
