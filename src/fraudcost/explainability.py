"""Stage 3b: SHAP explanations, globally and for single transactions.

    python -m fraudcost.explainability

Writes
    reports/tables/shap_importance.csv, shap_local_examples.csv, top_block_reasons.csv
    reports/figures/10_shap_summary.png, 11_shap_local_examples.png
"""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import warnings

import shap

warnings.filterwarnings("ignore", message=".*shap values output has changed.*")

from .config import MODELS_DIR, SEED
from .preprocessing import LABELS
from .utils import (BLUE, INK2, ORANGE, load_features, load_json, load_scores, save_table,
                    savefig)

CASES = {
    "caught_by_model": "Fraud the hard rules let through, stopped by the model",
    "false_alarm": "Genuine transaction with the highest score (a false alarm)",
    "missed_fraud": "Fraud with the lowest score (missed)",
}


def _shap_values(model, X):
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X)
    if isinstance(sv, list):            # older shap: one array per class
        sv = sv[1]
    base = explainer.expected_value
    base = float(base[1] if np.ndim(base) else base)
    return np.asarray(sv), base


def main():
    champ = load_json("champion.json")
    thr = load_json("thresholds.json")
    bundle = joblib.load(MODELS_DIR / champ["champion_file"])
    pipe, cols = bundle["pipeline"], bundle["features"]
    model = pipe.named_steps["clf"]
    df = load_features()
    sc = load_scores()[["tx_id", champ["champion"]]].rename(columns={champ["champion"]: "score"})
    test = df[df.split == "test"].merge(sc, on="tx_id")
    X_all = pipe.named_steps["prep"].transform(test[cols])
    X_all = pd.DataFrame(X_all, columns=cols, index=test.index)

    # ---- global: all test fraud + a sample of genuine -------------------------------
    rng = np.random.default_rng(SEED)
    legit_idx = test.index[test.is_fraud == 0]
    sample = np.concatenate([test.index[test.is_fraud == 1],
                             rng.choice(legit_idx, size=min(20_000, len(legit_idx)), replace=False)])
    sv, base = _shap_values(model, X_all.loc[sample])
    imp = pd.DataFrame({"feature": cols, "label": [LABELS.get(c, c) for c in cols],
                        "mean_abs_shap": np.abs(sv).mean(0)}).sort_values("mean_abs_shap", ascending=False)
    imp["share"] = imp.mean_abs_shap / imp.mean_abs_shap.sum()
    save_table(imp.round(5), "shap_importance.csv")

    shap.summary_plot(sv, X_all.loc[sample].rename(columns=LABELS), max_display=15, show=False,
                      plot_size=(8, 5.5))
    fig = plt.gcf()
    fig.axes[0].set_title("What drives the fraud score (SHAP, test period)")
    fig.axes[0].set_xlabel("Contribution to the score (log-odds); right = more likely fraud")
    savefig(fig, "10_shap_summary.png")

    # ---- reason codes for every blocked transaction ---------------------------------
    blocked = test.index[test.score >= thr["block_layered"]]
    if len(blocked):
        svb, _ = _shap_values(model, X_all.loc[blocked])
        top = pd.Series(np.array(cols)[np.argmax(svb, axis=1)])
        reasons = (top.value_counts(normalize=True).rename_axis("feature").reset_index(name="share_of_blocks"))
        reasons["label"] = reasons.feature.map(LABELS)
        save_table(reasons.round(4), "top_block_reasons.csv")

    # ---- three single transactions -----------------------------------------------------
    picks = {
        "caught_by_model": test[(test.is_fraud == 1) & (test.rule_action != "BLOCK")].score.idxmax(),
        "false_alarm": test[test.is_fraud == 0].score.idxmax(),
        "missed_fraud": test[test.is_fraud == 1].score.idxmin(),
    }
    rows = []
    for case, i in picks.items():
        s, _ = _shap_values(model, X_all.loc[[i]])
        for c, v in zip(cols, s[0]):
            rows.append({"case": case, "case_label": CASES[case], "score": round(float(test.at[i, "score"]), 5),
                         "tx_type": test.at[i, "tx_type"], "amount": float(test.at[i, "amount"]),
                         "rule_action": test.at[i, "rule_action"], "is_fraud": int(test.at[i, "is_fraud"]),
                         "feature": c, "label": LABELS.get(c, c), "value": X_all.at[i, c],
                         "shap": float(v), "base_value": base})
    local = pd.DataFrame(rows)
    save_table(local, "shap_local_examples.csv")
    _local_figure(local)


def fmt_value(v):
    if pd.isna(v):
        return "n/a"
    v = float(v)
    if v.is_integer() and abs(v) < 1e5:
        return f"{int(v)}"
    return f"{v:,.2f}" if abs(v) < 1e3 else f"{v:,.0f}"


def _local_figure(local):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (case, g) in zip(axes, local.groupby("case", sort=False)):
        g = g.reindex(g.shap.abs().sort_values(ascending=False).index).head(8)[::-1]
        ax.barh([f"{l} = {fmt_value(v)}" for l, v in zip(g.label, g.value)], g.shap,
                color=[ORANGE if x > 0 else BLUE for x in g.shap])
        ax.axvline(0, color=INK2, lw=0.6)
        r = g.iloc[0]
        ax.set_title(f"{CASES[case]}\n{r.tx_type} {fmt_value(r.amount)}, score {r.score:.3f}", fontsize=9)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_xlabel("SHAP (log-odds)")
    fig.suptitle("Why the model scored three single transactions the way it did", fontweight="bold")
    fig.tight_layout()
    savefig(fig, "11_shap_local_examples.png")


if __name__ == "__main__":
    main()
