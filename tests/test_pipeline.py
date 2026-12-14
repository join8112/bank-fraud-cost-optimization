"""Fast checks that run on a small simulated sample (no Kaggle data needed)."""
import duckdb
import numpy as np
import pandas as pd
import pytest

from fraudcost.config import SQL_DIR
from fraudcost.monitor import psi
from fraudcost.policy import bin_table, evaluate
from fraudcost.preprocessing import FEATURES
from fraudcost.simulate import simulate

SQL = ["staging/01_data_cleaning.sql", "features/02_feature_eng.sql", "rules/03_rule_engine.sql"]


@pytest.fixture(scope="module")
def raw():
    return simulate(rows=40_000, fraud_rate=0.003, seed=7)


def run_sql(raw_df):
    con = duckdb.connect()
    con.register("raw_df", raw_df.reset_index(drop=True).assign(tx_id=lambda d: np.arange(1, len(d) + 1)))
    con.execute("CREATE TABLE raw_transactions AS SELECT * FROM raw_df")
    for f in SQL:
        sql = (SQL_DIR / f).read_text().replace("{train_share}", "0.6").replace("{valid_share}", "0.2")
        con.execute(sql)
    return con.execute("SELECT * FROM features ORDER BY tx_id").df()


def test_simulator_matches_paysim_schema(raw):
    assert list(raw.columns) == ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
                                 "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud"]
    assert set(raw[raw.isFraud == 1].type) <= {"TRANSFER", "CASH_OUT"}
    assert raw.step.between(1, 744).all() and raw.step.is_monotonic_increasing
    assert 0.001 < raw.isFraud.mean() < 0.01


def test_features_use_only_the_past(raw):
    """Cut the log at step 400: features of every earlier transaction must not
    change, i.e. no feature looks at a later row."""
    full = run_sql(raw).set_index("tx_id")
    cut = run_sql(raw[raw.step <= 400]).set_index("tx_id")
    cols = FEATURES + ["is_fraud"]
    pd.testing.assert_frame_equal(full.loc[cut.index, cols], cut[cols], check_dtype=False)


def test_feature_table_grain(raw):
    f = run_sql(raw)
    assert f.tx_id.is_unique
    assert set(f.tx_type) == {"TRANSFER", "CASH_OUT"}
    assert f[FEATURES].shape[1] == len(FEATURES)


def test_policy_costs():
    costs = {"loss_rate_missed_fraud": 1.0, "cost_false_block": 100.0, "cost_review": 10.0,
             "review_catch_rate": 1.0, "review_friction_rate": 0.0}
    score = np.array([0.1, 0.2, 0.8, 0.9])
    y = np.array([0, 0, 1, 1])
    amt = np.array([50.0, 60.0, 1000.0, 2000.0])
    t = bin_table(score, y, amt, ["NONE"] * 4, [0.0, 0.5])
    assert evaluate(t, costs, use_model=False)["total_cost"] == 3000.0          # no control: all fraud lost
    blk = evaluate(t, costs, t_block=0.5)
    assert blk["loss_missed_fraud"] == 0 and blk["genuine_blocked"] == 0 and blk["net_saving"] == 3000.0
    rev = evaluate(t, costs, t_block=1.0, t_review=0.5)
    assert rev["n_reviewed"] == 2 and rev["total_cost"] == 20.0


def test_psi_is_zero_for_same_distribution():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) < 1e-9
    assert psi(x, x + 1) > 0.25
