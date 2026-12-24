# 01 · Data, SQL feature layer and EDA

Data: Kaggle PaySim, a public simulated dataset, run on GitHub Actions. The same analysis on the noisier
simulation is in [`stress_test/`](stress_test/figures/).

## Data

[PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) simulates a mobile-money
service from real transaction logs: 744 hourly steps (31 days), five transaction
types, origin and destination accounts with balances before and after, and the
label `isFraud`. Fraud is an account takeover: the victim's balance is transferred
to a mule account and then cashed out.

| Check (`sql/staging/01_data_cleaning.sql`, `tables/dq_summary.csv`) | Result |
|---|---:|
| Rows | 6,362,620 |
| Frauds | 8,213 (0.13%) |
| Sender accounts / payee accounts | 6,353,307 / 2,722,362 |
| Non-positive amounts | 16 |
| Missing accounts, negative balances, exact duplicates | 0 |
| Counterparty balances that do not add up after settlement | 640,410 (a known PaySim artefact, see 02) |
| Legacy flag `isFlaggedFraud` | fires 16 times: a useless rule on its own |

Almost every sender appears once, so sender history is thin; the payee side
(2.7M accounts, many receiving repeatedly) carries the behaviour signal.

## What the data says

![Fraud by type](figures/01_fraud_by_type.png)

**Fraud only happens in TRANSFER (4,097) and CASH_OUT (4,100)**, so those 2.77M
transactions are scored. The other types still feed account history.

**A deposit runs the other way.** For every other type the counterparty (`nameDest`)
receives the money. For a CASH_IN its recorded balance falls in 85% of rows and rises in
3%, while the customer's own balance rises every time (`tables/dq_balance_direction.csv`).
So the 1.4M CASH_IN rows count neither as money a payee received nor as money a sender
paid.

**Two fraud rows are usually one theft.** Almost every fraud TRANSFER is followed by
a fraud CASH_OUT of the same amount in the same hour; the two channels hold nearly
the same fraud money (6.07B and 5.99B) because it is the same money. The SQL layer
pairs them (`fraud_incidents`): 8,197 scored fraud rows are 4,122 cases. Features,
models and rates per type stay per transaction; money lost is counted per case (03).

![Hourly](figures/02_hourly_pattern.png)

**Customers sleep, fraudsters do not.** Fraud arrives at the same pace around the
clock while genuine volume collapses at night: between 2 and 4 am, 42–58% of
transfers and cash-outs are fraud, against about 0.2% in office hours.

![Behaviour lift](figures/04_behaviour_lift.png)

**One behaviour almost gives fraud away** (training period only):

| Flag | Share of transactions | Share of fraud | Fraud rate when true |
|---|---:|---:|---:|
| Moves the whole balance | 0.15% | 98.2% | 99.9% |
| Same-amount transfer in the last hour | 0.27% | 50.6% | 29.3% |
| Between midnight and 6 am | 0.33% | 24.6% | 11.5% |
| Payee received nothing in 7 days | 18.4% | 68.3% | 0.6% |

This is how PaySim generates fraud, and it makes the dataset close to
perfectly separable (see 02 and 03).

![Daily](figures/03_daily_volume_split.png)

**Volume collapses in the second half of the month while fraud keeps coming.**
Most days up to day 17 carry 150–250k transfers and cash-outs (days 3–5 are
almost empty); from day 18 on there are at most 25k a day, while fraud stays at
about 220–320 a day throughout. A random split would hide this. The split
follows time: days 1–7 are a warm-up used only as history, then the scored rows
are cut at whole hours into 60% train, 20% validation, 20% test:

| Split | Steps | Transactions | Fraud rows | Fraud cases | Fraud rate |
|---|---|---:|---:|---:|---:|
| warm-up | 1–168 | 847,796 | 1,904 | 965 | 0.22% |
| train | 169–326 | 1,141,999 | 1,770 | 889 | 0.16% |
| validation | 327–378 | 390,088 | 530 | 265 | 0.14% |
| test | 379–743 | 390,510 | 3,993 | 2,003 | 1.02% |

## SQL feature layer (`sql/features/02_feature_eng.sql`)

Every feature only uses what the bank knows when the transaction is authorised:
the request itself and rows strictly earlier on the event clock
`event_t = step × 10,000,000 + file position`. Windows end at `1 PRECEDING`.
The log only has whole hours, so "the last N hours" means earlier rows of the same
clock hour plus the N clock hours before it.

| Group | Features | SQL |
|---|---|---|
| Request | amount, balances before, amount ÷ balance, moves the whole balance, hour, night | `CASE WHEN` |
| Sender history (money paid) | payments and amount in the last 24h / 7d, amount ÷ 7-day average | `COUNT/SUM/AVG OVER (RANGE ... PRECEDING)` |
| Payee history (money received) | payments received in 1h / 24h / 7d, transfers received in 24h, hours since last received, new payee | windows + conditional aggregation |
| Pattern | earlier TRANSFER of the same amount in the last hour | `PARTITION BY amount` window |
| Post-settlement (excluded) | balance mismatches after settlement | kept only for the leakage check |

A unit test (`tests/test_pipeline.py::test_features_use_only_the_past`) builds
the features on the full log and on the log cut at step 400 and checks that every
earlier row gets exactly the same features. A second test checks that every window
reaches the Nth hour back and no further.

**Lessons learned.** An early version cut the windows at exactly N × 10,000,000. The
Nth hour back has smaller file positions, so it was always just out of reach: the
"last hour" saw only the current clock hour, and a cash-out at 14:00 did not match a
transfer at 13:59. PaySim puts both legs in the same hour, so its results barely
moved, but a real bank would have missed cases.

The first version used "all history so far" counts. In a
31-day extract those grow with the calendar, so the model would learn the date
and the inputs drifted with PSI above 7. Bounded 1h / 24h / 7d windows plus the
7-day warm-up fixed it.
