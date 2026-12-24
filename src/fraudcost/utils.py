"""Plot style, data loading and metric helpers shared by the stages."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import FIG_DIR, PROCESSED_DIR, TABLE_DIR

# same palette as the home-credit-risk-scorecard repo, so the two read as a series
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, YELLOW, PINK, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"
SERIES = [BLUE, ORANGE, AQUA, YELLOW, PINK, VIOLET]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "font.family": "DejaVu Sans",
    "savefig.dpi": 160, "savefig.bbox": "tight", "legend.frameon": False,
    "legend.fontsize": 8,
})


def savefig(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / name)
    plt.close(fig)
    print(f"  figure  {name}")


def save_table(df, name, **kw):
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLE_DIR / name, index=kw.pop("index", False), **kw)
    print(f"  table   {name}")


def save_json(obj, name):
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    (TABLE_DIR / name).write_text(json.dumps(obj, indent=2, default=float))
    print(f"  json    {name}")


def load_json(name):
    return json.loads((TABLE_DIR / name).read_text())


def data_source():
    try:
        return load_json("data_source.json")["source"]
    except FileNotFoundError:
        return "unknown"


def load_features():
    return pd.read_parquet(PROCESSED_DIR / "features.parquet")


def load_scores():
    return pd.read_parquet(PROCESSED_DIR / "scores.parquet")


def period_days(step):
    """Length of a period in days, from its hourly steps. Splits start and end inside a
    day, so counting calendar days would make every per-day figure too small."""
    return (step.max() - step.min() + 1) / 24


def money(x):
    """Compact money label: 1.2M, 35.4k."""
    x = float(x)
    for unit, div in (("B", 1e9), ("M", 1e6), ("k", 1e3)):
        if abs(x) >= div:
            return f"{x / div:,.1f}{unit}"
    return f"{x:,.0f}"


def ranking_metrics(y, score, amount, top_shares=(0.005, 0.01)):
    """Threshold-free metrics plus 'what if we alert on the top x%' metrics, all per
    transaction (the money in cost.py is per fraud incident instead).
    Accuracy is deliberately absent: at 0.2% fraud, 'approve everything' is 99.8% accurate."""
    y = np.asarray(y)
    out = {"pr_auc": average_precision_score(y, score), "roc_auc": roc_auc_score(y, score),
           "base_rate": y.mean()}
    order = np.argsort(-np.asarray(score), kind="stable")
    ys, amts = y[order], np.asarray(amount)[order]
    for s in top_shares:
        k = max(int(round(len(y) * s)), 1)
        tag = f"top{s * 100:g}pct"
        out[f"recall_{tag}"] = ys[:k].sum() / max(y.sum(), 1)
        out[f"precision_{tag}"] = ys[:k].mean()
        out[f"amount_recall_{tag}"] = (amts[:k] * ys[:k]).sum() / max((amts * ys).sum(), 1)
    return out
