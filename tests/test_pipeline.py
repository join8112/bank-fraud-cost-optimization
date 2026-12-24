"""Fast checks that run on a small simulated sample (no Kaggle data needed)."""
import duckdb
import numpy as np
import pandas as pd
import pytest

from fraudcost.build_features import SQL_FILES, find_raw_file
from fraudcost.config import SQL_DIR
from fraudcost.explainability import _shap_values, block_reasons, model_inputs
from fraudcost.monitor import psi
from fraudcost.policy import bin_table, evaluate, optimise
from fraudcost.preprocessing import BINARY, COUNTS, FEATURES, FraudSMOTE, build_models, xy
from fraudcost.simulate import simulate
from fraudcost.stress_seeds import one_sample, summarise
from fraudcost.utils import period_days

COSTS = {"loss_rate_missed_fraud": 1.0, "cost_false_block": 100.0, "cost_review": 10.0,
         "review_catch_rate": 1.0, "review_friction_rate": 0.0}


@pytest.fixture(scope="module")
def raw():
    return simulate(rows=40_000, fraud_rate=0.003, seed=7)


def run_sql(raw_df):
    """The warehouse after every SQL file, built from a raw PaySim-style frame."""
    con = duckdb.connect()
    con.register("raw_df", raw_df.reset_index(drop=True).assign(tx_id=lambda d: np.arange(1, len(d) + 1)))
    con.execute("CREATE TABLE raw_transactions AS SELECT * FROM raw_df")
    for f in SQL_FILES:
        con.execute((SQL_DIR / f).read_text().replace("{train_share}", "0.6").replace("{valid_share}", "0.2"))
    return con


def features(raw_df):
    return run_sql(raw_df).execute("SELECT * FROM features ORDER BY tx_id").df()


@pytest.fixture(scope="module")
def full(raw):
    return features(raw)


def tx(step, kind, amount, orig, dest, balance=None, fraud=0):
    return {"step": step, "type": kind, "amount": amount, "nameOrig": orig,
            "oldbalanceOrg": amount if balance is None else balance, "newbalanceOrig": 0.0,
            "nameDest": dest, "oldbalanceDest": 0.0, "newbalanceDest": 0.0,
            "isFraud": fraud, "isFlaggedFraud": 0}


# ---- data and features ------------------------------------------------------------

def test_simulator_matches_paysim_schema(raw):
    assert list(raw.columns) == ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
                                 "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud"]
    assert set(raw[raw.isFraud == 1].type) <= {"TRANSFER", "CASH_OUT"}
    assert raw.step.between(1, 744).all() and raw.step.is_monotonic_increasing
    assert 0.001 < raw.isFraud.mean() < 0.01


def test_features_use_only_the_past(raw, full):
    """Cut the log at step 400: features of every earlier transaction must not
    change, i.e. no feature looks at a later row."""
    cut = features(raw[raw.step <= 400]).set_index("tx_id")
    cols = FEATURES + ["is_fraud"]
    pd.testing.assert_frame_equal(full.set_index("tx_id").loc[cut.index, cols], cut[cols], check_dtype=False)


def test_feature_table_grain(full):
    assert full.tx_id.is_unique
    assert set(full.tx_type) == {"TRANSFER", "CASH_OUT"}
    assert full[FEATURES].shape[1] == len(FEATURES)


def test_windows_reach_the_nth_hour_back():
    """'Last N hours' = this clock hour plus the N before it, and nothing older."""
    log = [tx(200, "TRANSFER", 777.0, "C1", "C2"),
           tx(201, "CASH_OUT", 777.0, "C2", "C9"),          # one clock hour later: a match
           tx(300, "TRANSFER", 555.0, "C3", "C4"),
           tx(302, "CASH_OUT", 555.0, "C4", "C8")]          # two hours later: too old
    for base, hours in ((400, 24), (450, 168)):
        for i, gap in enumerate((0, hours, hours + 1)):      # payments to one payee
            log.append(tx(base if gap == 0 else base - gap, "TRANSFER", 10.0 + i, f"C{base}{i}", f"P{base}"))
    df = pd.DataFrame(log).sort_values("step", kind="stable")
    con = run_sql(df)
    f = con.execute("""SELECT f.*, r.r2_matched_cashout AS r2, t.dest_account
                       FROM features f JOIN rule_hits r USING (tx_id) JOIN stg_transactions t USING (tx_id)""").df()
    cash = f[f.tx_type == "CASH_OUT"].set_index("step")
    assert cash.loc[201, "n_same_amount_transfer_prev_1h"] == 1 and cash.loc[201, "r2"] == 1
    assert cash.loc[302, "n_same_amount_transfer_prev_1h"] == 0 and cash.loc[302, "r2"] == 0
    last = f[f.dest_account.str.startswith("P")].sort_values("step").groupby("dest_account").last()
    assert last.loc["P400", "dest_n_in_prev_24h"] == 1
    assert last.loc["P450", "dest_n_in_prev_7d"] == 1 and last.loc["P450", "dest_hours_since_last_in"] == 168


def test_deposits_are_not_payments():
    """A CASH_IN raises the balance of nameOrig and lowers that of nameDest, so it is neither
    money the payee received nor money the payer spent."""
    deposit = {**tx(200, "CASH_IN", 900.0, "C1", "C2", balance=0.0), "newbalanceOrig": 900.0,
               "oldbalanceDest": 5000.0, "newbalanceDest": 4100.0}
    con = run_sql(pd.DataFrame([deposit, tx(201, "TRANSFER", 700.0, "C1", "C2"), tx(202, "TRANSFER", 50.0, "C1", "C2")]))
    first, second = con.execute("SELECT * FROM features ORDER BY tx_id").df().to_dict("records")
    assert first["is_new_payee"] == 1 and first["dest_n_in_prev_7d"] == 0 and first["dest_hours_since_last_in"] == 168
    assert first["orig_n_prev_7d"] == 0 and np.isnan(first["amount_vs_orig_avg"])
    assert second["dest_n_in_prev_7d"] == second["dest_n_in_prev_24h"] == second["dest_n_in_prev_1h"] == 1
    assert second["dest_amount_in_prev_24h"] == second["orig_amount_prev_24h"] == 700.0
    assert con.execute("SELECT rule_action FROM rule_hits ORDER BY tx_id").fetchall()[0] == ("BLOCK",)   # R1
    direction = con.execute("SELECT * FROM dq_balance_direction WHERE tx_type = 'CASH_IN'").df().iloc[0]
    assert direction.dest_balance_falls == 1 and direction.orig_balance_rises == 1
    # 4100 = 5000 - 900 adds up; the two transfers left the payee's balance at 0 and do not
    assert con.execute("SELECT n_dest_balance_mismatch FROM dq_summary").fetchone()[0] == 2


def test_fraud_incidents_pair_the_two_legs(raw):
    con = run_sql(pd.DataFrame([
        tx(200, "TRANSFER", 777.0, "C1", "C2", fraud=1), tx(200, "CASH_OUT", 777.0, "C2", "C3", fraud=1),
        tx(200, "TRANSFER", 777.0, "C4", "C5", fraud=1), tx(200, "CASH_OUT", 777.0, "C5", "C6", fraud=1),
        tx(200, "CASH_OUT", 777.0, "C7", "C8"),                                   # genuine, same amount
        tx(201, "TRANSFER", 888.0, "C9", "C10", fraud=1)]))                       # no cash-out logged
    inc = dict(con.execute("SELECT tx_id, incident_id FROM fraud_incidents").fetchall())
    assert inc[1] == inc[2] and inc[3] == inc[4] and len({inc[1], inc[3], inc[6]}) == 3 and 5 not in inc

    con = run_sql(raw)      # every fraud row belongs to exactly one incident of at most two rows
    n, distinct = con.execute("SELECT COUNT(*), COUNT(DISTINCT tx_id) FROM fraud_incidents").fetchone()
    assert n == distinct == con.execute("SELECT SUM(is_fraud) FROM features").fetchone()[0]
    assert con.execute("SELECT MAX(c) FROM (SELECT COUNT(*) c FROM fraud_incidents GROUP BY incident_id)").fetchone()[0] == 2


def test_raw_file_choice(tmp_path):
    with pytest.raises(SystemExit):
        find_raw_file(tmp_path, "auto")
    sim, real = tmp_path / "PS_simulated_log.csv", tmp_path / "PS_real.csv"
    sim.touch()
    assert find_raw_file(tmp_path, "auto") == (sim, "simulated")
    real.touch()
    assert find_raw_file(tmp_path, "auto") == (real, "kaggle")
    assert find_raw_file(tmp_path, "simulated") == (sim, "simulated")


# ---- cost model -------------------------------------------------------------------

def test_policy_costs():
    score = np.array([0.1, 0.2, 0.8, 0.9])
    y = np.array([0, 0, 1, 1])
    amt = np.array([50.0, 60.0, 1000.0, 2000.0])
    t = bin_table(score, y, amt, ["NONE"] * 4, [0.0, 0.5])
    assert evaluate(t, COSTS, use_model=False)["total_cost"] == 3000.0          # no control: all fraud lost
    blk = evaluate(t, COSTS, t_block=0.5)
    assert blk["loss_missed_fraud"] == 0 and blk["genuine_blocked"] == 0 and blk["net_saving"] == 3000.0
    rev = evaluate(t, COSTS, t_block=1.0, t_review=0.5)
    assert rev["n_reviewed"] == 2 and rev["total_cost"] == 20.0


def test_stolen_money_is_counted_once():
    """Transfer 1000 -> cash-out 1000 is one loss, and stopping either leg saves it."""
    legs = dict(is_fraud=[1, 1, 0], amount=[1000.0, 1000.0, 70.0], edges=[0.0, 0.5], incident=[7, 7, np.nan])
    t = bin_table([0.1, 0.9, 0.2], rule_action=["NONE"] * 3, **legs)
    none = evaluate(t, COSTS, use_model=False)
    assert none["no_control_cost"] == 1000.0 and none["n_incidents"] == 1
    model = evaluate(t, COSTS, t_block=0.5)                                      # only the cash-out is blocked
    assert model["net_saving"] == 1000.0 and model["incident_recall"] == 1.0 and model["fraud_recall"] == 0.5
    t = bin_table([0.1, 0.1, 0.2], rule_action=["BLOCK", "NONE", "NONE"], **legs)   # only the transfer, by a rule
    assert evaluate(t, COSTS, use_model=False, use_rules="block")["net_saving"] == 1000.0


def test_optimise_matches_brute_force():
    rng = np.random.default_rng(3)
    costs = {**COSTS, "review_catch_rate": 0.9, "review_friction_rate": 0.1}
    for trial in range(12):
        n = 400
        y = (rng.random(n) < 0.15).astype(int)
        score = np.round(np.clip(rng.normal(0.3 + 0.35 * y, 0.2), 0, 1), 2)
        t = bin_table(score, y, rng.integers(10, 2000, n), rng.choice(["NONE", "REVIEW", "BLOCK"], n, p=[.9, .06, .04]),
                      np.linspace(0, 1, 26), rng.integers(0, 200, n))
        th = np.linspace(0, 1, 26)[1:]
        kw = dict(use_rules=(False, "block", "all")[trial % 3])
        review, max_review, max_fb = trial % 2 == 0, 80, 0.12
        best = None
        for tb in th:
            for tr in (th[th <= tb] if review else [tb]):
                o = evaluate(t, costs, tb, tr, **kw)
                if o["n_reviewed"] <= max_review and o["false_block_rate"] <= max_fb and \
                        (best is None or o["total_cost"] < best[2]["total_cost"] - 1e-6):
                    best = (tb, tr, o)
        got = optimise(t, costs, th, review=review, max_review=max_review, max_false_block_rate=max_fb, **kw)
        assert got[:2] == best[:2] and got[2]["total_cost"] == pytest.approx(best[2]["total_cost"])
    with pytest.raises(ValueError):
        optimise(t, costs, th, use_rules="all", max_review=0, max_false_block_rate=0)


def test_per_day_figures_use_elapsed_hours():
    assert period_days(pd.Series([379, 500, 743])) == pytest.approx(365 / 24)      # 15.2 days, not 16 dates


def test_smote_makes_possible_transactions(full):
    X = full[FEATURES].fillna(0)
    new, y = FraudSMOTE(FEATURES, sampling_strategy=0.1).fit_resample(X, full.is_fraud.to_numpy())
    np.testing.assert_array_equal(new[:len(X)], X.to_numpy())
    made = pd.DataFrame(new[len(X):], columns=FEATURES)
    assert len(made) > 0 and y[len(X):].all()
    assert set(np.unique(made[BINARY])) <= {0.0, 1.0} and made.hour_of_day.isin(range(24)).all()
    assert (made[COUNTS] % 1 == 0).all().all()
    fraud = X[full.is_fraud == 1]
    assert made.amount.between(fraud.amount.min() - 1, fraud.amount.max() + 1).all()     # back on the original scale


def test_stress_test_can_be_repeated():
    runs = pd.concat([one_sample(s, "LightGBM (no weighting)", rows=60_000) for s in (1, 2)])
    s = summarise(runs)
    assert (s.samples == 2).all() and s.cheapest_in.sum() >= 2 and "No fraud control" not in set(s.policy)
    pd.testing.assert_frame_equal(runs[runs.seed == 1], one_sample(1, "LightGBM (no weighting)", rows=60_000))


# ---- monitoring and explanations --------------------------------------------------

def test_psi_is_zero_for_same_distribution():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) < 1e-9
    assert psi(x, x + 1) > 0.25


def test_psi_sees_drift_in_mostly_zero_features():
    """95% zeros -> 70% zeros is a large shift (two-bin PSI about 0.5) even though
    every quantile up to the 90th is 0."""
    rng = np.random.default_rng(0)

    def amounts(share, n=50_000):
        return np.where(rng.random(n) < share, rng.lognormal(10, 1, n), 0)

    base = amounts(0.05)
    assert psi(base, amounts(0.05)) < 0.01
    assert 0.45 < psi(base, amounts(0.30)) < 0.6
    # 85% zeros -> 70%: the 90th percentile is above zero, yet zero needs its own bin (0.13)
    assert 0.11 < psi(amounts(0.15), amounts(0.30)) < 0.16
    flag = np.repeat([0.0, 1.0], [900, 100])
    assert psi(flag, flag) == 0 and psi(flag, 1 - flag) > 1
    assert np.isfinite(psi(np.zeros(100), np.arange(100))) and np.isfinite(psi([np.nan] * 5, [1.0] * 5))


@pytest.mark.parametrize("name", ["LightGBM (no weighting)", "LightGBM (under-sample + SMOTE)"])
def test_shap_explains_the_score_the_pipeline_gives(full, name):
    """SHAP values must add up to the model's own score, also when the pipeline has
    steps (imputation) between the column selection and the classifier."""
    cols, pipe, _ = build_models()[name]
    X, y = xy(full, cols)
    pipe.set_params(clf__n_estimators=30).fit(X, y)
    X = X.head(1500)
    sv, base = _shap_values(pipe.named_steps["clf"], model_inputs(pipe, X))
    np.testing.assert_allclose(1 / (1 + np.exp(-(sv.sum(1) + base))), pipe.predict_proba(X)[:, 1], atol=1e-6)


def test_every_block_has_a_reason():
    blocked = pd.DataFrame({"r1_drain_to_new_payee": [1, 0, 0, 0], "r2_matched_cashout": [0, 1, 0, 0]})
    r = block_reasons(blocked, ["amount", "amount", "amount", "is_night"]).set_index("feature")
    assert r.n_blocks.sum() == 4 and r.share_of_blocks.sum() == 1 and r.label.notna().all()
    assert r.loc["r1_drain_to_new_payee", "layer"] == "rule" and r.loc["amount", "n_blocks"] == 1
    assert block_reasons(blocked.head(0), []).empty
