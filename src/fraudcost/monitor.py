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
    """PSI with about `bins` bins of equal mass in the expected (training) data.
    Missing values get their own bin; empty bins are floored at 1e-4.

    Quantiles cannot split a value that repeats: with 85% zeros the lowest bin would
    be "zero up to the 90th percentile" and hide a move from zero to non-zero. So a
    value that holds at least one bin's worth of the training data (a flag, a zero)
    gets a bin of its own, and quantiles share out what is left."""
    e, a = pd.Series(expected, dtype=float), pd.Series(actual, dtype=float)
    share = e.value_counts(normalize=True)                        # share of the non-missing values
    own = share.index[share >= 1 / bins].sort_values()
    rest = e[e.notna() & ~e.isin(own)]
    n_rest = max(int(np.ceil(bins * (1 - share[own].sum()) - 1e-9)), 1)
    inner = np.unique(rest.quantile(np.linspace(0, 1, n_rest + 1)[1:-1])) if len(rest) else np.array([])

    def shares(x):
        v = x[x.notna() & ~x.isin(own)]
        counts = [x.isna().sum(), *((x == value).sum() for value in own),
                  *np.bincount(np.searchsorted(inner, v, side="right"), minlength=len(inner) + 1)]
        return np.clip(np.array(counts) / len(x), 1e-4, None)

    pe, pa = shares(e), shares(a)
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

    daily = (df.groupby("day").agg(split=("split", lambda s: s.mode().iloc[0]),   # larger part of the day
                                   n=("is_fraud", "size"), fraud_rate=("is_fraud", "mean")).reset_index())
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
    top = 1.0           # one tiny day can reach a PSI of 8 and flatten the rest: cut it off and label it
    shown = daily.score_psi_vs_train.clip(upper=top)
    a2.plot(daily.day, shown, color=INK2, lw=1.8, marker="o", ms=3)
    for d, v in zip(daily.day, daily.score_psi_vs_train):
        if v > top:
            a2.annotate(f"{v:.1f}", (d, top), xytext=(-6, -4), textcoords="offset points", ha="right", fontsize=8,
                        color=INK2)
    ymax = max(0.35, shown.max() * 1.15)
    a2.set_ylim(0, ymax)
    a2.axhspan(0.1, 0.25, color=YELLOW, alpha=0.15, label="watch (0.10-0.25)")
    a2.axhspan(0.25, ymax, color=ORANGE, alpha=0.12, label="investigate (> 0.25)")
    a2.set_ylabel("Score PSI vs training")
    a2.set_xlabel("Day")
    a2.set_title("Daily score drift (PSI) against the training period")
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    for split, g in daily.groupby("split"):
        a2.axvline(g.day.min() - 0.5, color=INK2, lw=0.6, ls=":")
        a2.text(g.day.min(), a2.get_ylim()[1] * 0.9, split, fontsize=8, color=INK2)
    savefig(fig, "12_monitoring.png")


if __name__ == "__main__":
    main()
