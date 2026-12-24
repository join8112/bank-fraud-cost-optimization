"""Stress test, repeated: do the policy conclusions survive another random sample?

    make stress-seeds          (after make stress-test)

One simulated month has only about 115 fraud cases in its test period, and a handful
of them decide which policy looks best. So this draws the whole simulation again with
other random seeds, and for each one repeats the same steps: features and rules, fit
the champion on train, choose thresholds on validation, score them on test. The first
seed is the one behind the detailed stress-test report. Writes
    reports/stress_test/tables/seed_policies.csv, seed_summary.csv
    reports/stress_test/figures/13_seed_stability.png
"""
import argparse
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .build_features import SQL_FILES, run_sql
from .config import DASH_DIR, SEED, TABLE_DIR
from .cost import champion_policies, policy_table
from .preprocessing import build_models, xy
from .simulate import simulate
from .utils import BLUE, GRID, INK2, ORANGE, load_json, money, save_table, savefig

KEEP = ["policy", "total_cost", "saving_pct", "incident_recall", "amount_recall", "false_block_rate",
        "reviews_per_day", "within_review_capacity", "within_false_block_cap"]


def one_sample(seed, model, rows=600_000):
    """The pipeline from raw log to test-period policy table for one simulated month."""
    raw = simulate(rows, seed=seed)
    raw.insert(0, "tx_id", np.arange(1, len(raw) + 1))
    con = duckdb.connect()
    con.execute("SET threads = 1; SET enable_progress_bar = false")
    con.register("raw_df", raw)
    con.execute("CREATE TABLE raw_transactions AS SELECT * FROM raw_df")
    for f in SQL_FILES:
        run_sql(con, f, quiet=True)
    df = con.execute("""SELECT f.*, s.split, r.incident_id, r.rule_action
                        FROM features f JOIN split_by_step s USING (step) JOIN rule_hits r USING (tx_id)
                        ORDER BY f.tx_id""").df()
    con.close()
    cols, pipe, _ = build_models()[model]
    pipe.set_params(clf__n_jobs=1).fit(*xy(df[df.split == "train"], cols))
    df["score"] = pipe.predict_proba(df[cols])[:, 1]
    v, t = df[df.split == "valid"], df[df.split == "test"]
    out = policy_table(champion_policies(v, t)[0], t)[KEEP]
    out.insert(0, "seed", seed)
    out.insert(1, "n_test_cases", t.incident_id.nunique())
    return out


def summarise(runs):
    """One row per policy over all samples. `cheapest_in` counts the samples in which the
    policy left the lowest cost; `within_limits_in` those where it kept both limits."""
    runs = runs[runs.policy != "No fraud control"]
    best = runs.groupby("seed").total_cost.transform("min")
    runs = runs.assign(cheapest=runs.total_cost <= best + 1e-6,
                       within=runs.within_review_capacity & runs.within_false_block_cap)
    g = runs.groupby("policy", sort=False)
    return pd.DataFrame({
        "samples": g.size(),
        "saving_mean": g.saving_pct.mean(), "saving_min": g.saving_pct.min(), "saving_max": g.saving_pct.max(),
        "cost_left_mean": g.total_cost.mean(), "cost_left_median": g.total_cost.median(),
        "cost_left_max": g.total_cost.max(),
        "false_block_rate_mean": g.false_block_rate.mean(), "reviews_per_day_mean": g.reviews_per_day.mean(),
        "within_limits_in": g.within.sum(), "cheapest_in": g.cheapest.sum(),
    }).reset_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--rows", type=int, default=600_000)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    model = load_json("champion.json")["champion"]
    seeds = [SEED, *[s for s in range(1, a.samples + 1) if s != SEED][:a.samples - 1]]
    with ProcessPoolExecutor(a.jobs, mp_context=get_context("spawn")) as pool:
        runs = pd.concat(pool.map(one_sample, seeds, [model] * len(seeds), [a.rows] * len(seeds)))
    summary = summarise(runs)
    save_table(runs.round(5), "seed_policies.csv")
    save_table(summary.round(5), "seed_summary.csv")
    shutil.copy(TABLE_DIR / "seed_summary.csv", DASH_DIR / "seed_summary.csv")
    print(summary.to_string(index=False))
    _figure(runs, summary)


def _figure(runs, summary):
    names = list(summary.policy)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for y, name in enumerate(names):
        r = runs[runs.policy == name]
        ax.scatter(r.total_cost, np.full(len(r), y) + np.linspace(-0.22, 0.22, len(r)), s=16, color=GRID,
                   edgecolor=INK2, lw=0.4, zorder=2)
        first = r[r.seed == SEED]
        ax.scatter(first.total_cost, [y], s=46, color=ORANGE, zorder=4)
        ax.plot([r.total_cost.mean()] * 2, [y - 0.33, y + 0.33], color=BLUE, lw=2.4, zorder=3)
    ax.scatter([], [], s=16, color=GRID, edgecolor=INK2, lw=0.4, label="one simulated month")
    ax.scatter([], [], s=46, color=ORANGE, label=f"the month in the detailed report (seed {SEED})")
    ax.plot([], [], color=BLUE, lw=2.4, label="mean")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: money(x)))
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlabel("Fraud cost left in the test period (log scale; lower is better)")
    ax.set_title(f"One month is not enough to rank policies: {runs.seed.nunique()} simulated months")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.16), ncol=3)
    savefig(fig, "13_seed_stability.png")


if __name__ == "__main__":
    main()
