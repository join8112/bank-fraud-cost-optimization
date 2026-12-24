"""Paths and business assumptions shared by every stage.

All cost figures are in the dataset's currency unit (PaySim does not name one;
read them as NT$ for the Taiwan-bank framing). Change them here, or move the
sliders in the dashboard, to see how the optimal threshold reacts.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _path(var, default):
    """Folder from an environment variable (relative to the repo root) or the default.
    `make stress-test` uses these to keep its outputs apart from the real-data run."""
    return ROOT / os.getenv(var, default)


RAW_DIR = _path("FRAUD_RAW_DIR", "data/raw")
DB_PATH = _path("FRAUD_DB_PATH", "data/fraud.duckdb")
PROCESSED_DIR = _path("FRAUD_PROCESSED_DIR", "data/processed")
MODELS_DIR = _path("FRAUD_MODELS_DIR", "data/models")
SQL_DIR = ROOT / "sql"
REPORTS_DIR = _path("FRAUD_REPORTS_DIR", "reports")
FIG_DIR = REPORTS_DIR / "figures"
TABLE_DIR = REPORTS_DIR / "tables"
DASH_DIR = _path("FRAUD_DASH_DIR", "dashboard/data")

KAGGLE_DATASET = "ealaxi/paysim1"
# Which csv in RAW_DIR to use: "auto" takes the real Kaggle file when it is there
# and the simulated one otherwise; "kaggle" or "simulated" insists on that one
# (`make all-sim` sets "simulated"). build_features writes what it used to
# reports/tables/data_source.json.
RAW_SOURCE = os.getenv("FRAUD_SOURCE", "auto")

SEED = 42

# ---- split -------------------------------------------------------------------
# PaySim only has fraud on TRANSFER and CASH_OUT, so sql/features scores those
# two; history features still use every type.
# Time-based split on the cumulative share of scored transactions, cut at
# whole hours (steps): first 60% train, next 20% validation, last 20% test.
SPLIT_SHARES = (0.60, 0.20, 0.20)

# ---- cost matrix ---------------------------------------------------------------
COSTS = {
    # share of a missed fraud's amount the bank ends up absorbing
    # (reimbursement, chargeback, regulator pressure on refunds); a transfer and
    # the cash-out of the same money are one loss, see policy.py
    "loss_rate_missed_fraud": 1.0,
    # cost of wrongly blocking a genuine transfer: call-centre time and
    # complaint handling (~300) plus churn risk (~2% x ~85,000 customer value)
    "cost_false_block": 2000.0,
    # analyst time for one manual review (about 5 minutes)
    "cost_review": 150.0,
    # share of fraud sent to review that the analyst confirms and stops
    "review_catch_rate": 0.95,
    # share of genuine transfers sent to review that the customer abandons
    # or complains about (friction cost = this share × cost_false_block)
    "review_friction_rate": 0.10,
}
# manual-review capacity as a share of scored transactions (1% ≈ what a
# small fraud-ops team clears in a day at PaySim volumes); caps the review band
REVIEW_CAPACITY_SHARE = 0.01
# customer-experience guardrail: never block more than this share of genuine
# transactions, whatever the cost model says
MAX_FALSE_BLOCK_RATE = 0.005
