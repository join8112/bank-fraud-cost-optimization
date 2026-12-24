"""Stage 2: baseline vs gradient boosting, imbalance strategies, leakage check.

    python -m fraudcost.train_evaluate

Fits every pipeline in preprocessing.build_models() on the TRAIN period only,
picks the champion by validation PR-AUC (the two reference models are excluded), and
reports threshold-free metrics on validation and test. Writes
    data/models/*.joblib, data/processed/scores.parquet
    reports/tables/model_comparison.csv, champion.json
    reports/figures/05_pr_curves.png, 06_leakage_check.png
"""
import time

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import precision_recall_curve

from .config import MODELS_DIR, PROCESSED_DIR
from .preprocessing import NO_BALANCE, build_models, xy
from .utils import (AQUA, BLUE, GRID, INK2, ORANGE, load_features, ranking_metrics, save_json,
                    save_table, savefig)

BASELINE = "LogReg (balanced)"
LEAKY_TAG = "LEAKY"


def main():
    df = load_features()
    parts = {s: df[df.split == s] for s in ("train", "valid", "test")}
    print({k: (len(v), int(v.is_fraud.sum())) for k, v in parts.items()})
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    rows, scores = [], {"tx_id": df.tx_id.to_numpy(), "split": df.split.to_numpy()}
    for name, (cols, pipe, desc) in build_models().items():
        t0 = time.time()
        X, y = xy(parts["train"], cols)
        pipe.fit(X, y)
        fit_s = time.time() - t0
        scores[name] = pipe.predict_proba(df[cols])[:, 1]
        joblib.dump({"pipeline": pipe, "features": cols}, MODELS_DIR / f"{_slug(name)}.joblib")
        for split in ("valid", "test"):
            m = parts[split]
            sc = scores[name][df.split.to_numpy() == split]
            r = ranking_metrics(m.is_fraud.to_numpy(), sc, m.amount.to_numpy())
            rows.append({"model": name, "split": split, "description": desc,
                         "fit_seconds": round(fit_s, 1), **{k: round(v, 4) for k, v in r.items()}})
        v = rows[-2]
        print(f"  {name:<44} valid PR-AUC {v['pr_auc']:.3f}  ROC-AUC {v['roc_auc']:.3f}  ({fit_s:.0f}s)")

    comp = pd.DataFrame(rows)
    save_table(comp, "model_comparison.csv")
    sc = pd.DataFrame(scores)
    sc.to_parquet(PROCESSED_DIR / "scores.parquet", index=False)

    leaky = [m for m in comp.model.unique() if LEAKY_TAG in m][0]
    valid = comp[(comp.split == "valid") & ~comp.model.isin([BASELINE, NO_BALANCE, leaky])]
    champion = valid.sort_values("pr_auc", ascending=False, kind="stable").iloc[0].model
    save_json({"champion": champion, "baseline": BASELINE, "leaky_reference": leaky,
               "no_balance_reference": NO_BALANCE,
               "champion_file": f"{_slug(champion)}.joblib"}, "champion.json")
    print(f"  champion: {champion}")

    _pr_figure(df, sc, champion)
    _leakage_figure(comp, champion, leaky)


def _slug(name):
    return "".join(c if c.isalnum() else "_" for c in name.lower()).strip("_").replace("__", "_")


def _pr_figure(df, sc, champion):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, split in zip(axes, ("valid", "test")):
        mask = (df.split == split).to_numpy()
        y = df.is_fraud.to_numpy()[mask]
        for name, color, ls in ((BASELINE, BLUE, "-"), (champion, ORANGE, "-")):
            p, r, _ = precision_recall_curve(y, sc[name].to_numpy()[mask])
            ax.plot(r, p, color=color, ls=ls, lw=1.8, label=name)
        ax.axhline(y.mean(), color=INK2, lw=0.8, ls=":", label=f"random ({y.mean():.2%} fraud)")
        ax.set_title(f"Precision-recall, {split} period")
        ax.set_xlabel("Recall (share of fraud caught)")
        ax.set_xlim(0, 1), ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("Precision (share of alerts that are fraud)")
    axes[0].legend(loc="lower left")
    savefig(fig, "05_pr_curves.png")


def _leakage_figure(comp, champion, leaky):
    t = comp[comp.split == "test"].set_index("model")
    names = [NO_BALANCE, BASELINE, champion, leaky]
    vals = [t.loc[n, "pr_auc"] for n in names]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    colors = [AQUA, BLUE, ORANGE, GRID]
    bars = ax.barh(["LightGBM without any\nbalance feature", "Baseline\nlogistic regression", "Champion\nLightGBM", "LightGBM + fields recorded\nAFTER settlement (leaky)"],
                   vals, color=colors, edgecolor=[AQUA, BLUE, ORANGE, INK2], hatch=["", "", "", "//"])
    for b, v in zip(bars, vals):
        ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("PR-AUC on the test period")
    ax.set_title("What the score depends on: account balances, before and after the transaction")
    savefig(fig, "06_leakage_check.png")


if __name__ == "__main__":
    main()
