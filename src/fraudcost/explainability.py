"""Stage 3b: SHAP explanations, globally and for single transactions.

    python -m fraudcost.explainability

Writes
    reports/tables/shap_importance.csv, shap_local_examples.csv, top_block_reasons.csv
    reports/figures/10_shap_summary.png, 11_shap_local_examples.png
"""
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

warnings.filterwarnings("ignore", message=".*shap values output has changed.*")

from .config import MODELS_DIR, SEED
from .preprocessing import LABELS
from .utils import (BLUE, INK2, ORANGE, load_features, load_json, load_scores, save_table,
                    savefig)

CASES = {
    "caught_by_model": "Fraud no hard rule blocks, stopped by the model",
    "false_alarm": "Genuine transaction with the highest score (a false alarm)",
    "missed_fraud": "Fraud that got through both layers",
}
# reason given when a layer-1 rule blocks before the model is asked
RULE_REASONS = {
    "r1_drain_to_new_payee": "R1: whole balance to a new payee",
    "r2_matched_cashout": "R2: cash-out matching a transfer in the last hour",
}


def model_inputs(pipe, X):
    """What the classifier inside `pipe` sees: every fitted transformer applied in
    order. Samplers (under-sampling, SMOTE) have no transform and act in fit only."""
    cols = list(X.columns)
    out = X
    for _, step in pipe.steps[:-1]:
        if hasattr(step, "transform"):
            out = step.transform(out)
    return pd.DataFrame(np.asarray(out), columns=cols, index=X.index)


def block_reasons(blocked, top_feature):
    """One reason per blocked transaction. The rules act first, so a rule block is
    explained by its rule and a model block by the feature that pushed its score up
    most. Returns the share of blocks per reason."""
    layer = pd.Series("model", index=blocked.index)
    reason = pd.Series(top_feature, index=blocked.index, dtype=object)
    for col in RULE_REASONS:
        hit = (blocked[col] == 1) & (layer == "model")
        layer[hit], reason[hit] = "rule", col
    t = pd.DataFrame({"layer": layer, "feature": reason}).value_counts().reset_index(name="n_blocks")
    t["share_of_blocks"] = t.n_blocks / max(len(blocked), 1)
    t["label"] = t.feature.map({**LABELS, **RULE_REASONS})
    return t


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
    X_all = model_inputs(pipe, test[cols])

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

    # ---- reason codes for every transaction the two-layer defence blocks ------------
    by_rule = test.rule_action == "BLOCK"
    blocked = test[by_rule | (test.score >= thr["block_layered"])]
    top = []
    if len(blocked):
        svb, _ = _shap_values(model, X_all.loc[blocked.index])
        top = np.array(cols)[np.argmax(svb, axis=1)]
    save_table(block_reasons(blocked, top).round(4), "top_block_reasons.csv")

    # ---- up to three single transactions -----------------------------------------------
    # judged per incident: a transfer whose cash-out is stopped was not missed
    fraud = test[test.is_fraud == 1]
    legs = fraud.assign(rule_block=by_rule).groupby("incident_id")
    past_rules = fraud[~legs.rule_block.transform("any")]
    top_score = legs.score.transform("max")
    picks = {
        "caught_by_model": past_rules[past_rules.score >= thr["block_layered"]].score,
        "false_alarm": test[test.is_fraud == 0].score,
        "missed_fraud": past_rules[top_score[past_rules.index] < thr["review_layered"]].score,
    }
    picks = {case: s.idxmax() for case, s in picks.items() if len(s)}      # highest score = closest call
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
    n = local.case.nunique()
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.2), squeeze=False)
    for ax, (case, g) in zip(axes[0], local.groupby("case", sort=False)):
        g = g.reindex(g.shap.abs().sort_values(ascending=False).index).head(8)[::-1]
        ax.barh([f"{l} = {fmt_value(v)}" for l, v in zip(g.label, g.value)], g.shap,
                color=[ORANGE if x > 0 else BLUE for x in g.shap])
        ax.axvline(0, color=INK2, lw=0.6)
        r = g.iloc[0]
        ax.set_title(f"{CASES[case]}\n{r.tx_type} {fmt_value(r.amount)}, score {r.score:.3f}", fontsize=9)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_xlabel("SHAP (log-odds)")
    fig.suptitle("Why the model scored these single transactions the way it did", fontweight="bold")
    fig.tight_layout()
    savefig(fig, "11_shap_local_examples.png")


if __name__ == "__main__":
    main()
