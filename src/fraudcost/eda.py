"""Stage 1b: exploratory analysis, run as SQL against the DuckDB warehouse.

    python -m fraudcost.eda

Every table here is one SQL query (shown in the code), so the analysis can be
re-run by anyone with the .duckdb file. Behaviour lifts use the TRAIN period
only, so nothing about the test period shapes the rules or features.
Writes
    reports/tables/eda_type_summary.csv, eda_hourly.csv, eda_daily.csv, eda_flag_lift.csv
    reports/figures/01_fraud_by_type.png ... 04_behaviour_lift.png
"""
import duckdb
import matplotlib.pyplot as plt
import numpy as np

from .config import DB_PATH
from .utils import AQUA, BLUE, GRID, INK2, ORANGE, money, save_table, savefig

Q_TYPE = """
SELECT
    tx_type,
    COUNT(*)                                        AS n_transactions,
    SUM(is_fraud)                                   AS n_fraud,
    AVG(is_fraud)                                   AS fraud_rate,
    SUM(amount)                                     AS total_amount,
    SUM(CASE WHEN is_fraud = 1 THEN amount END)     AS fraud_amount,
    MEDIAN(CASE WHEN is_fraud = 0 THEN amount END)  AS median_amount_genuine,
    MEDIAN(CASE WHEN is_fraud = 1 THEN amount END)  AS median_amount_fraud
FROM stg_transactions
GROUP BY tx_type
ORDER BY n_transactions DESC
"""

Q_HOURLY = """
SELECT
    hour_of_day,
    COUNT(*)                                        AS n_transactions,
    SUM(is_fraud)                                   AS n_fraud,
    AVG(is_fraud)                                   AS fraud_rate
FROM features
GROUP BY hour_of_day
ORDER BY hour_of_day
"""

Q_DAILY = """
SELECT
    f.day,
    MODE(s.split)                                   AS split,   -- a day cut in two: the larger part
    COUNT(*)                                        AS n_transactions,
    SUM(f.is_fraud)                                 AS n_fraud,
    AVG(f.is_fraud)                                 AS fraud_rate,
    -- 7-day moving average of the daily fraud rate
    AVG(AVG(f.is_fraud)) OVER (ORDER BY f.day ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS fraud_rate_7d_avg
FROM features f
JOIN split_by_step s USING (step)
GROUP BY f.day
ORDER BY f.day
"""

# fraud rate with and without each behaviour flag, training period only
Q_LIFT = """
WITH train AS (
    SELECT f.*
    FROM features f
    JOIN split_by_step s USING (step)
    WHERE s.split = 'train'
),
flags AS (
    SELECT 'Moves the whole balance' AS flag, drains_full_balance = 1 AS on_, is_fraud FROM train
    UNION ALL SELECT 'Payee received nothing in 7 days', is_new_payee = 1, is_fraud FROM train
    UNION ALL SELECT 'Same-amount transfer in the last hour', n_same_amount_transfer_prev_1h > 0, is_fraud FROM train
    UNION ALL SELECT 'Between midnight and 6 am', is_night = 1, is_fraud FROM train
    UNION ALL SELECT 'Sender balance is zero', orig_balance_zero = 1, is_fraud FROM train
)
SELECT
    flag,
    AVG(CASE WHEN on_ THEN is_fraud END)            AS fraud_rate_when_true,
    AVG(CASE WHEN NOT on_ THEN is_fraud END)        AS fraud_rate_when_false,
    AVG(CASE WHEN on_ THEN is_fraud END)
      / NULLIF(AVG(is_fraud), 0)                    AS lift_vs_average,
    AVG(CASE WHEN on_ THEN 1.0 ELSE 0 END)          AS share_of_transactions,
    SUM(CASE WHEN on_ THEN is_fraud ELSE 0 END) * 1.0 / NULLIF(SUM(is_fraud), 0) AS share_of_fraud
FROM flags
GROUP BY flag
ORDER BY lift_vs_average DESC
"""


def main():
    con = duckdb.connect(str(DB_PATH), read_only=True)
    typ = con.execute(Q_TYPE).df()
    hourly = con.execute(Q_HOURLY).df()
    daily = con.execute(Q_DAILY).df()
    lift = con.execute(Q_LIFT).df()
    con.close()
    for d, n in ((typ, "eda_type_summary.csv"), (hourly, "eda_hourly.csv"),
                 (daily, "eda_daily.csv"), (lift, "eda_flag_lift.csv")):
        save_table(d.round(6), n)

    # 1. fraud lives only in two channels
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    a1.barh(typ.tx_type, typ.n_transactions, color=GRID, edgecolor=INK2, lw=0.4)
    a1.set_title("Transactions by type")
    a1.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: money(x)))
    a1.xaxis.set_major_locator(plt.MaxNLocator(4))
    a1.invert_yaxis()
    a2.barh(typ.tx_type, typ.fraud_rate * 100, color=[ORANGE if r > 0 else GRID for r in typ.fraud_rate])
    for i, (r, n) in enumerate(zip(typ.fraud_rate, typ.n_fraud.fillna(0))):
        a2.text(r * 100, i, f"  {r:.2%}  ({int(n):,} frauds)", va="center", fontsize=8)
    a2.set_title("Fraud rate by type: only TRANSFER and CASH_OUT")
    a2.set_xlim(0, typ.fraud_rate.max() * 100 * 1.8)
    a2.set_xlabel("Fraud rate (%)")
    a2.invert_yaxis()
    savefig(fig, "01_fraud_by_type.png")

    # 2. fraud does not sleep
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.bar(hourly.hour_of_day, hourly.n_transactions / hourly.n_transactions.sum() * 100, color=BLUE, alpha=0.6,
           label="Share of all transfers & cash-outs")
    ax.set_ylabel("Share of transactions (%)")
    ax.set_xlabel("Hour of day")
    t = ax.twinx()
    t.plot(hourly.hour_of_day, hourly.fraud_rate * 100, color=ORANGE, lw=2, marker="o", ms=3, label="Fraud rate")
    t.set_ylabel("Fraud rate (%)", color=ORANGE)
    t.grid(False)
    ax.set_title("Customers sleep at night, fraudsters do not: fraud rate peaks in the small hours")
    ax.set_xticks(range(0, 24, 2))
    savefig(fig, "02_hourly_pattern.png")

    # 3. the split must follow time
    fig, ax = plt.subplots(figsize=(9, 3.6))
    colors = {"warmup": GRID, "train": BLUE, "valid": AQUA, "test": ORANGE}
    ax.bar(daily.day, daily.n_transactions, color=[colors[s] for s in daily.split])
    ax.set_ylabel("Transfers & cash-outs per day")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: money(x)))
    t = ax.twinx()
    busy = daily[daily.n_transactions >= 1000]  # a rate on a handful of rows is noise
    t.plot(busy.day, busy.fraud_rate * 100, color="#0b0b0b", lw=1.6, marker="o", ms=3)
    t.set_ylabel("Fraud rate (%), days with 1,000+ rows")
    t.set_ylim(bottom=0)
    t.grid(False)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Patch(color=c, label=s) for s, c in colors.items()]
    handles.append(Line2D([], [], color="#0b0b0b", lw=1.6, marker="o", ms=3, label="fraud rate"))
    ax.set_ylim(top=daily.n_transactions.max() * 1.25)  # room for the legend
    t.set_ylim(top=busy.fraud_rate.max() * 100 * 1.25)
    ax.legend(handles=handles, loc="upper right", ncol=5)
    ax.set_xlabel("Day")
    ax.set_title("Time-based split: warm-up, train, validation, test (volume and fraud rate both move)")
    savefig(fig, "03_daily_volume_split.png")

    # 4. behaviour flags
    fig, ax = plt.subplots(figsize=(9, 3.4))
    y = np.arange(len(lift))
    ax.barh(y, lift.lift_vs_average, color=ORANGE)
    for i, r in lift.iterrows():
        ax.text(r.lift_vs_average, i, f"  ×{r.lift_vs_average:,.0f}   on {r.share_of_transactions:.1%} of transactions, "
                f"{r.share_of_fraud:.0%} of fraud", va="center", fontsize=8)
    ax.set_yticks(y, lift.flag)
    ax.invert_yaxis()
    ax.set_xlim(0, lift.lift_vs_average.max() * 2.2)
    ax.set_xlabel("Fraud rate when the flag is on ÷ average fraud rate (training period)")
    ax.set_title("Behaviour, not amount, gives fraud away")
    savefig(fig, "04_behaviour_lift.png")


if __name__ == "__main__":
    main()
