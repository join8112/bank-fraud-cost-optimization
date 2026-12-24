"""Stage 4 data: aggregated, publishable inputs for the Streamlit dashboard.

    python -m fraudcost.export_dashboard

The dashboard ships with score-bin counts for the test period and the report
tables. The only single transactions in it are the three SHAP examples (amount,
balances and history features, no account names); everything else is aggregated.
"""
import json
import shutil

import numpy as np

from .config import COSTS, DASH_DIR, MAX_FALSE_BLOCK_RATE, PROCESSED_DIR, REVIEW_CAPACITY_SHARE, TABLE_DIR
from .policy import bin_table
from .utils import load_features, load_json, load_scores, period_days

COPY = ["policy_comparison.csv", "model_comparison.csv", "rule_performance.csv", "shap_importance.csv",
        "shap_local_examples.csv", "psi_daily.csv", "psi_features.csv", "psi_summary.csv",
        "split_summary.csv", "top_block_reasons.csv", "eda_flag_lift.csv"]


def main():
    DASH_DIR.mkdir(parents=True, exist_ok=True)
    champ = load_json("champion.json")
    thr = load_json("thresholds.json")
    df = load_features()[["tx_id", "split", "step", "day", "amount", "is_fraud", "incident_id", "rule_action"]]
    df = df.merge(load_scores()[["tx_id", champ["champion"]]].rename(columns={champ["champion"]: "score"}), on="tx_id")
    test = df[df.split == "test"]
    edges = np.load(PROCESSED_DIR / "bin_edges.npy")
    bins = bin_table(test.score, test.is_fraud, test.amount, test.rule_action, edges, test.incident_id)
    bins.to_csv(DASH_DIR / "bins_test.csv", index=False)

    meta = {
        "data_source": load_json("data_source.json")["source"],
        "champion": champ["champion"], "baseline": champ["baseline"],
        "n_test": int(len(test)), "n_fraud_test": int(test.is_fraud.sum()),
        "n_incidents_test": int(bins.n_incidents.sum()),
        "fraud_amount_test": float(bins.incident_amount.sum()),     # one loss per incident
        "test_days": round(period_days(test.step), 3), "first_test_day": int(test.day.min()),
        "last_test_day": int(test.day.max()),
        "costs": COSTS, "review_capacity_share": REVIEW_CAPACITY_SHARE,
        "max_false_block_rate": MAX_FALSE_BLOCK_RATE,
        "thresholds": {k: v for k, v in thr.items() if k.startswith(("block", "review_"))},
        "edges": [float(e) for e in edges],
    }
    (DASH_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    tables = [f for f in COPY if (TABLE_DIR / f).exists()]
    for f in tables:
        shutil.copy(TABLE_DIR / f, DASH_DIR / f)
    print(f"  dashboard data: {len(bins)} bins, {len(tables)} tables -> {DASH_DIR}")


if __name__ == "__main__":
    main()
