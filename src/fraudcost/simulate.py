"""PaySim-style transaction simulator.

Writes data/raw/PS_simulated_log.csv with exactly the columns of the Kaggle
PaySim file (ealaxi/paysim1), so every later stage runs without the real data:

    step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig,
    nameDest, oldbalanceDest, newbalanceDest, isFraud, isFlaggedFraud

The patterns copied from PaySim:
- 744 hourly steps (31 days); genuine volume follows a day/night cycle and
  drops in the second half of the month, while fraud arrives at a steady rate.
- Fraud only appears as TRANSFER and CASH_OUT: a taken-over account is emptied
  by a transfer to a mule account, then the same amount is cashed out within
  the hour.
- Most frauds move the victim's whole balance; merchants ("M...") carry no
  balances; the recorded destination balances of fraud are often not updated
  (a simulator artefact that a careless model learns as "leakage").

Noise is added on purpose (genuine transfers that drain an account, go to a new
payee or happen at night) so the problem is not trivially separable.

    python -m fraudcost.simulate --rows 600000 --fraud-rate 0.0015
"""
import argparse

import numpy as np
import pandas as pd

from .config import RAW_DIR, SEED

N_STEPS = 744
TYPE_MIX = {"CASH_OUT": 0.352, "PAYMENT": 0.338, "CASH_IN": 0.220, "TRANSFER": 0.084, "DEBIT": 0.006}
# (median amount, log-sd) of genuine amounts by type
AMOUNT = {"PAYMENT": (9_000, 1.0), "CASH_IN": (120_000, 0.9), "CASH_OUT": (140_000, 1.0),
          "TRANSFER": (450_000, 1.2), "DEBIT": (4_000, 0.9)}
MAX_AMOUNT = 10_000_000


def _ids(prefix, n, rng, digits=9):
    nums = rng.choice(10 ** digits - 10 ** (digits - 1), size=n, replace=False) + 10 ** (digits - 1)
    return np.array([f"{prefix}{x}" for x in nums])


def _step_weights():
    hour = np.arange(N_STEPS) % 24
    hourly = np.interp(hour, [0, 5, 8, 11, 19, 22, 23], [0.12, 0.08, 0.45, 1.0, 1.0, 0.45, 0.2])
    month = np.where(np.arange(N_STEPS) < 400, 1.0, 0.35)
    w = hourly * month
    return w / w.sum()


def _lognormal(rng, median, sd, n):
    return np.round(np.exp(rng.normal(np.log(median), sd, n)), 2)


def simulate(rows=600_000, fraud_rate=0.0015, seed=SEED):
    rng = np.random.default_rng(seed)
    n_fraud_rows = int(rows * fraud_rate)
    n_events = max(n_fraud_rows // 2, 10)
    n_legit = rows - 2 * n_events

    customers = _ids("C", max(rows // 3, 1000), rng)
    payees = customers[rng.choice(len(customers), size=max(len(customers) // 8, 200), replace=False)]
    merchants = _ids("M", max(rows // 20, 500), rng)

    # ---- genuine transactions ---------------------------------------------------
    types = rng.choice(list(TYPE_MIX), size=n_legit, p=np.array(list(TYPE_MIX.values())) / sum(TYPE_MIX.values()))
    step = rng.choice(N_STEPS, size=n_legit, p=_step_weights()) + 1
    # 5% of genuine transfers / cash-outs happen at any hour (night owls, abroad)
    night = np.isin(types, ["TRANSFER", "CASH_OUT"]) & (rng.random(n_legit) < 0.05)
    step[night] = rng.integers(1, N_STEPS + 1, night.sum())

    amount = np.zeros(n_legit)
    for t, (med, sd) in AMOUNT.items():
        m = types == t
        amount[m] = _lognormal(rng, med, sd, m.sum())
    amount = np.clip(amount, 1, MAX_AMOUNT)

    orig = customers[rng.integers(0, len(customers), n_legit)]
    old_o = np.where(rng.random(n_legit) < 0.33, 0.0, _lognormal(rng, 60_000, 1.6, n_legit))
    big = types == "TRANSFER"
    old_o[big] = np.where(rng.random(big.sum()) < 0.25, 0.0, _lognormal(rng, 250_000, 1.4, big.sum()))
    # a few genuine customers move their whole balance (closing an account,
    # paying a deposit) - the look-alikes that keep rules honest
    drain = ((types == "TRANSFER") & (rng.random(n_legit) < 0.03)) | \
            ((types == "CASH_OUT") & (rng.random(n_legit) < 0.008))
    old_o[drain] = amount[drain]
    cash_in = types == "CASH_IN"
    new_o = np.where(cash_in, old_o + amount, np.maximum(old_o - amount, 0.0))

    to_merchant = types == "PAYMENT"
    dest = np.where(to_merchant, merchants[rng.integers(0, len(merchants), n_legit)],
                    payees[rng.integers(0, len(payees), n_legit)])
    # 12% of genuine transfers go to a brand-new payee (rent, a new landlord...)
    new_payee = (types == "TRANSFER") & (rng.random(n_legit) < 0.12)
    dest[new_payee] = _ids("C", new_payee.sum(), rng, digits=11)
    old_d = np.where(to_merchant | (rng.random(n_legit) < 0.2), 0.0, _lognormal(rng, 500_000, 1.3, n_legit))
    new_d = np.where(cash_in, np.maximum(old_d - amount, 0.0), old_d + amount)
    new_d[to_merchant] = 0.0
    glitch = (~to_merchant) & (rng.random(n_legit) < 0.04)     # genuine recording glitches
    new_d[glitch] = old_d[glitch]

    legit = pd.DataFrame({
        "step": step, "type": types, "amount": amount, "nameOrig": orig,
        "oldbalanceOrg": old_o, "newbalanceOrig": new_o, "nameDest": dest,
        "oldbalanceDest": old_d, "newbalanceDest": new_d, "isFraud": 0,
        "_key": rng.random(n_legit),
    })

    # ---- fraud: transfer to mule, then cash-out of the same amount -------------
    e_step = rng.integers(1, N_STEPS + 1, n_events)               # steady, any hour
    victim = customers[rng.integers(0, len(customers), n_events)]
    balance = np.minimum(_lognormal(rng, 600_000, 1.3, n_events), 30_000_000)
    full = (rng.random(n_events) < 0.72) & (balance <= MAX_AMOUNT)
    f_amt = np.where(full, balance, np.minimum(balance * rng.uniform(0.5, 0.95, n_events), MAX_AMOUNT)).round(2)
    mule_pool = _ids("C", 400, rng, digits=10)
    fresh_mule = rng.random(n_events) < 0.55
    mule = np.where(fresh_mule, _ids("C", n_events, rng, digits=10), mule_pool[rng.integers(0, 400, n_events)])
    mule_old = np.where(fresh_mule, 0.0, _lognormal(rng, 80_000, 1.0, n_events))
    not_updated = rng.random(n_events) < 0.6                     # recording artefact
    key = rng.random(n_events)
    transfers = pd.DataFrame({
        "step": e_step, "type": "TRANSFER", "amount": f_amt, "nameOrig": victim,
        "oldbalanceOrg": balance.round(2), "newbalanceOrig": np.maximum(balance - f_amt, 0).round(2),
        "nameDest": mule, "oldbalanceDest": mule_old,
        "newbalanceDest": np.where(not_updated, mule_old, mule_old + f_amt), "isFraud": 1, "_key": key,
    })
    has_cashout = rng.random(n_events) < 0.92
    co_orig = np.where(rng.random(n_events) < 0.5, mule, customers[rng.integers(0, len(customers), n_events)])
    co_old = np.where(rng.random(n_events) < 0.65, f_amt, f_amt * rng.uniform(1.0, 1.5, n_events)).round(2)
    agent = payees[rng.integers(0, len(payees), n_events)]
    agent_old = _lognormal(rng, 500_000, 1.3, n_events)
    cashouts = pd.DataFrame({
        "step": e_step, "type": "CASH_OUT", "amount": f_amt, "nameOrig": co_orig,
        "oldbalanceOrg": co_old, "newbalanceOrig": np.maximum(co_old - f_amt, 0).round(2),
        "nameDest": agent, "oldbalanceDest": agent_old,
        "newbalanceDest": np.where(rng.random(n_events) < 0.3, agent_old, agent_old + f_amt),
        "isFraud": 1, "_key": key + 1e-9,
    })[has_cashout]

    df = pd.concat([legit, transfers, cashouts], ignore_index=True)
    df = df.sort_values(["step", "_key"], kind="stable").drop(columns="_key").reset_index(drop=True)
    df["isFlaggedFraud"] = ((df.type == "TRANSFER") & (df.isFraud == 1) & (df.amount >= 9_990_000)).astype(int)
    for c in ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]:
        df[c] = df[c].round(2)
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rows", type=int, default=600_000)
    ap.add_argument("--fraud-rate", type=float, default=0.0015)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    df = simulate(a.rows, a.fraud_rate, a.seed)
    out = RAW_DIR / "PS_simulated_log.csv"
    df.to_csv(out, index=False)
    print(f"wrote {out} rows={len(df):,} fraud={df.isFraud.sum():,} ({df.isFraud.mean():.3%})")


if __name__ == "__main__":
    main()
