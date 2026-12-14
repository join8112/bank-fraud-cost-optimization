"""Stage 3c: post-launch monitoring. PSI on the score and the inputs, by day.

    python -m fraudcost.monitor

PSI (population stability index) compares a distribution with the one the
model was trained on. Common bank rule of thumb:
    < 0.10 stable · 0.10-0.25 watch · > 0.25 investigate / consider retraining
Writes
    reports/tables/psi_summary.csv, psi_features.csv, psi_daily.csv
    reports/figures/12_monitoring.png
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .preprocessing import FEATURES, LABELS
from .utils import (BLUE, INK2, ORANGE, YELLOW, load_features, load_json, load_scores,
                    save_table, savefig)


def psi(expected, actual, bins=10):
    """PSI with quantile bins of the expected (training) distribution.
    Missing values get their own bin; empty bins are floored at 1e-4."""
    e, a = pd.Series(expected, dtype=float), pd.Series(actual, dtype=float)
    edges = np.unique(np.nanquantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:                         # (near-)constant or binary feature
        cats = np.union1d(e.dropna().unique(), a.dropna().unique())
        pe = np.array([(e == c).mean() for c in cats] + [e.isna().mean()])
        pa = np.array([(a == c).mean() for c in cats] + [a.isna().mean()])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        pe = np.append(np.histogram(e.dropna(), edges)[0] / len(e), e.isna().mean())
        pa = np.append(np.histogram(a.dropna(), edges)[0] / len(a), a.isna().mean())
    pe, pa = np.clip(pe, 1e-4, None), np.clip(pa, 1e-4, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def main():
    champ = load_json("champion.json")
    df = load_features()
    df = df.merge(load_scores()[["tx_id", champ["champion"]]].rename(columns={champ["champion"]: "score"}), on="tx_id")
    train = df[df.split == "train"]

    summary = pd.DataFrame([{"comparison": f"train vs {s}", "score_psi": psi(train.score, df[df.split == s].score),
                             "fraud_rate": df[df.split == s].is_fraud.mean()} for s in ("valid", "test")])
    save_table(summary.round(4), "psi_summary.csv")

    test = df[df.split == "test"]
    feat = pd.DataFrame([{"feature": c, "label": LABELS.get(c, c), "psi_train_vs_test": psi(train[c], test[c])}
                         for c in FEATURES]).sort_values("psi_train_vs_test", ascending=False)
    feat["status"] = pd.cut(feat.psi_train_vs_test, [-1, 0.1, 0.25, np.inf], labels=["stable", "watch", "investigate"])
    save_table(feat.round(4), "psi_features.csv")

    daily = (df.groupby("day").agg(split=("split", "first"), n=("is_fraud", "size"),
                                   fraud_rate=("is_fraud", "mean")).reset_index())
    daily["score_psi_vs_train"] = [psi(train.score, df[df.day == d].score) for d in daily.day]
    save_table(daily.round(5), "psi_daily.csv")
    print(summary.to_string(index=False))
    print(feat.head(6).to_string(index=False))
    _figure(daily)


def _figure(daily):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
    a1.bar(daily.day, daily.n, color=BLUE, alpha=0.7, label="Scored transactions")
    a1.set_ylabel("Transactions per day")
    t = a1.twinx()
    t.plot(daily.day, daily.fraud_rate * 100, color=ORANGE, lw=1.8, marker="o", ms=3, label="Fraud rate")
    t.set_ylabel("Fraud rate (%)", color=ORANGE)
    t.grid(False)
    a1.set_title("Volume falls while fraud keeps coming: the fraud rate is not stable over time")
    a2.plot(daily.day, daily.score_psi_vs_train, color=INK2, lw=1.8, marker="o", ms=3)
    a2.axhspan(0.1, 0.25, color=YELLOW, alpha=0.15, label="watch (0.10-0.25)")
    a2.axhspan(0.25, max(0.3, daily.score_psi_vs_train.max() * 1.1), color=ORANGE, alpha=0.12,
               label="investigate (> 0.25)")
    a2.set_ylabel("Score PSI vs training")
    a2.set_xlabel("Day")
    a2.set_title("Daily score drift (PSI) against the training period")
    a2.legend(loc="upper left")
    for split, g in daily.groupby("split"):
        a2.axvline(g.day.min() - 0.5, color=INK2, lw=0.6, ls=":")
        a2.text(g.day.min(), a2.get_ylim()[1] * 0.9, split, fontsize=8, color=INK2)
    savefig(fig, "12_monitoring.png")


if __name__ == "__main__":
    main()
