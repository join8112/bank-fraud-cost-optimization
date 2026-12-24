"""Stage 3: from scores to money. Cost matrix, thresholds and the two-layer defence.

    python -m fraudcost.cost

All thresholds are chosen on the VALIDATION period and then applied unchanged
to the TEST period, which is what the reported savings are based on.
Writes
    reports/tables/policy_comparison.csv, thresholds.json, cost_curve.csv
    reports/figures/07_cost_curve.png, 08_policy_comparison.png, 09_decision_zones.png
    data/processed/bin_edges.npy (reused by the dashboard export)
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from .config import COSTS, MAX_FALSE_BLOCK_RATE, PROCESSED_DIR, REVIEW_CAPACITY_SHARE
from .policy import bin_table, evaluate, optimise, outcome
from .utils import (AQUA, BLUE, GRID, INK2, ORANGE, YELLOW, load_features, load_json,
                    load_scores, money, period_days, save_json, save_table, savefig)


def score_edges(valid_scores):
    """Bin edges dense where alerts happen: fine quantiles of the top of the
    validation distribution plus a coarse 0-1 grid. Built from validation only."""
    top = np.quantile(valid_scores, 1 - np.geomspace(1e-5, 0.3, 160))
    return np.unique(np.round(np.concatenate([[0.0], np.linspace(0, 1, 51), top]), 6))


def expected_loss_actions(p, amount, costs):
    """Per transaction, pick the action with the lowest expected cost given a
    calibrated fraud probability p. Big transfers get stopped at lower p. Each row
    is decided on its own, as if no later leg could still save the money, because
    that is all the bank knows at that moment."""
    L, fb, rv = costs["loss_rate_missed_fraud"], costs["cost_false_block"], costs["cost_review"]
    c_pass = p * L * amount
    c_review = rv + p * (1 - costs["review_catch_rate"]) * L * amount + (1 - p) * costs["review_friction_rate"] * fb
    c_block = (1 - p) * fb
    return np.argmin(np.column_stack([c_pass, c_review, c_block]), axis=1)


def champion_policies(v, t):
    """Choose every threshold of the champion on validation `v`, apply it to test `t`.
    Both need: step, tx_type, amount, is_fraud, incident_id, rule_action, score.
    Returns ([(policy name, outcome, block threshold, review threshold)], thresholds, edges)."""
    edges = score_edges(v.score.to_numpy())
    tab_v, tab_t = _bins(v, "score", edges), _bins(t, "score", edges)
    thr = edges[edges > 0]
    g = dict(max_false_block_rate=MAX_FALSE_BLOCK_RATE)
    band = dict(review=True, max_review=REVIEW_CAPACITY_SHARE * len(v))
    tb_single, _, _ = optimise(tab_v, COSTS, thr, review=False, **g)
    tb_two, tr_two, _ = optimise(tab_v, COSTS, thr, **band, **g)
    tb_lyr, tr_lyr, _ = optimise(tab_v, COSTS, thr, use_rules="block", **band, **g)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(v.score, v.is_fraud)

    naive = np.where((t.tx_type == "TRANSFER") & (t.amount > 200_000), 1, 0)
    el_act = expected_loss_actions(iso.predict(t.score), t.amount.to_numpy(), COSTS)
    rows = [
        ("No fraud control", evaluate(tab_t, COSTS, use_model=False), "-", "-"),
        ("Naive rule: review every TRANSFER > 200k", _row_outcome(t, naive), "-", "-"),
        ("Rules only (BLOCK + REVIEW rules)", evaluate(tab_t, COSTS, use_model=False, use_rules="all"), "-", "-"),
        ("LightGBM, block at default 0.5", evaluate(tab_t, COSTS, 0.5), 0.5, "-"),
        ("LightGBM, block at cost-optimal threshold", evaluate(tab_t, COSTS, tb_single), tb_single, "-"),
        ("LightGBM, block + review band", evaluate(tab_t, COSTS, tb_two, tr_two), tb_two, tr_two),
        ("Two-layer: BLOCK rules + LightGBM zones", evaluate(tab_t, COSTS, tb_lyr, tr_lyr, use_rules="block"), tb_lyr, tr_lyr),
        ("LightGBM, expected-loss per transaction", _row_outcome(t, el_act), "amount-aware", "amount-aware"),
    ]
    return rows, {"block_single": tb_single, "block_two": tb_two, "review_two": tr_two,
                  "block_layered": tb_lyr, "review_layered": tr_lyr}, edges


def policy_table(policies, t):
    """One row per policy, with the daily workload and whether it kept both limits."""
    days, cap = period_days(t.step), REVIEW_CAPACITY_SHARE * len(t)
    return pd.DataFrame([{"policy": name, "block_threshold": tb, "review_threshold": tr, **o,
                          "reviews_per_day": o["n_reviewed"] / days,
                          "within_review_capacity": o["n_reviewed"] <= cap,
                          "within_false_block_cap": o["false_block_rate"] <= MAX_FALSE_BLOCK_RATE}
                         for name, o, tb, tr in policies])


def main():
    champ = load_json("champion.json")
    df = load_features()[["tx_id", "split", "step", "tx_type", "amount", "is_fraud", "incident_id", "rule_action"]]
    names = {champ["champion"]: "score", champ["baseline"]: "score_baseline",
             champ["no_balance_reference"]: "score_no_balance"}
    df = df.merge(load_scores()[["tx_id", *names]].rename(columns=names), on="tx_id")
    v, t = df[df.split == "valid"], df[df.split == "test"]
    policies, thr, edges = champion_policies(v, t)
    np.save(PROCESSED_DIR / "bin_edges.npy", edges)

    # baseline and no-balance models with their own cost-optimal thresholds, for a fair comparison
    def own_threshold(col):
        e = score_edges(v[col].to_numpy())
        tb, _, _ = optimise(_bins(v, col, e), COSTS, e[e > 0], review=False, max_false_block_rate=MAX_FALSE_BLOCK_RATE)
        return tb, evaluate(_bins(t, col, e), COSTS, tb)

    tb_base, o_base = own_threshold("score_baseline")
    tb_nobal, o_nobal = own_threshold("score_no_balance")
    policies[3:3] = [("LogReg, block at cost-optimal threshold", o_base, tb_base, "-"),
                     ("LightGBM without balance fields, cost-optimal", o_nobal, tb_nobal, "-")]

    pol = policy_table(policies, t)
    save_table(pol.round(5), "policy_comparison.csv")
    save_json({**thr, "baseline_block": tb_base, "no_balance_block": tb_nobal,
               "review_capacity_share": REVIEW_CAPACITY_SHARE, "max_false_block_rate": MAX_FALSE_BLOCK_RATE,
               "test_days": round(period_days(t.step), 3), "costs": COSTS}, "thresholds.json")
    print(pol[["policy", "fraud_recall", "incident_recall", "amount_recall", "false_block_rate", "n_reviewed",
               "net_saving", "saving_pct"]].to_string(index=False))

    _cost_curve(_bins(v, "score", edges), edges[edges > 0])
    _policy_figure(pol)
    _zones_figure(t, thr["block_layered"], thr["review_layered"])


def _bins(d, score, edges):
    return bin_table(d[score], d.is_fraud, d.amount, d.rule_action, edges, d.incident_id)


def _row_outcome(d, act):
    """Outcome of a policy that decides row by row: bin on the action itself."""
    tab = bin_table(act, d.is_fraud, d.amount, np.full(len(d), "NONE"), [0, 1, 2], d.incident_id)
    return outcome(tab, tab.lo, COSTS)


def _cost_curve(tab_v, thr):
    rows = []
    for tb in thr:
        o = evaluate(tab_v, COSTS, tb)
        rows.append({"threshold": tb, "share_blocked": o["n_blocked"] / o["n_transactions"], **o})
    cc = pd.DataFrame(rows).sort_values("threshold")
    save_table(cc[["threshold", "share_blocked", "fraud_recall", "incident_recall", "false_block_rate",
                   "loss_missed_fraud", "cost_false_blocks", "total_cost", "net_saving"]].round(6), "cost_curve.csv")
    cc = cc[cc.share_blocked > 0]
    fig, ax = plt.subplots(figsize=(8, 4))
    # total underneath, the two parts on top (they overlap it where the other part is zero)
    ax.plot(cc.share_blocked * 100, cc.total_cost, color="#c9c8c3", lw=5, label="Total cost")
    ax.plot(cc.share_blocked * 100, cc.loss_missed_fraud, color=ORANGE, lw=1.6, label="Fraud losses not stopped")
    ax.plot(cc.share_blocked * 100, cc.cost_false_blocks, color=BLUE, lw=1.6, ls="--",
            label="Cost of blocking genuine customers")
    best = cc.loc[cc.total_cost.idxmin()]
    ax.scatter([best.share_blocked * 100], [best.total_cost], color=AQUA, s=60, zorder=5)
    ax.annotate(f"lowest cost: block top {best.share_blocked:.2%}\nscore threshold {best.threshold:.4g}",
                (best.share_blocked * 100, best.total_cost), xytext=(12, 22), textcoords="offset points",
                fontsize=8, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=1e4)  # log scale that can still show a cost of 0
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Transactions blocked (%, log scale)")
    ax.set_ylabel("Cost in the validation period (log scale)")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: money(x)))
    ax.set_title("Choosing the threshold by money, not by accuracy")
    ax.legend(loc="lower left")
    savefig(fig, "07_cost_curve.png")


def _policy_figure(pol):
    p = pol[pol.policy != "No fraud control"].copy()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, gridspec_kw={"width_ratios": [3, 2]})
    y = np.arange(len(p))
    colors = [ORANGE if "Two-layer" in n else (BLUE if "LightGBM" in n else GRID) for n in p.policy]
    a1.barh(y, p.saving_pct * 100, color=colors, edgecolor=INK2, lw=0.4)
    for yi, (s, ns) in enumerate(zip(p.saving_pct, p.net_saving)):
        a1.text(max(s * 100, 0) + 1, yi, f"{s:.1%}  ({money(ns)})", va="center", fontsize=8)
    a1.set_yticks(y, p.policy)
    a1.invert_yaxis()
    a1.set_xlim(min(0, p.saving_pct.min() * 100 - 5), 125)
    a1.set_xlabel("Fraud cost saved vs no control (%)")
    a1.set_title("Test period: money saved")
    a2.barh(y, p.reviews_per_day, color=YELLOW, edgecolor=INK2, lw=0.4)
    a2.set_xlabel("Manual reviews per day")
    a2.set_title("…and the work it creates")
    savefig(fig, "08_policy_comparison.png")


def _zones_figure(t, tb, tr):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bins = np.concatenate([[0], np.geomspace(1e-4, 1, 60)])
    for lab, color, name in ((0, BLUE, "Genuine"), (1, ORANGE, "Fraud")):
        ax.hist(np.clip(t.score[t.is_fraud == lab], 1e-4, 1), bins=bins, color=color, alpha=0.6, label=name, log=True)
    ax.set_xscale("log")
    ax.axvspan(tr, tb, color=YELLOW, alpha=0.15)
    ax.axvspan(tb, 1, color=ORANGE, alpha=0.12)
    ymax = ax.get_ylim()[1]
    for x, lab in ((np.sqrt(1e-4 * tr), "PASS"), (np.sqrt(tr * tb), "REVIEW"), (np.sqrt(tb), "BLOCK")):
        if lab == "REVIEW" and tr == tb:      # no review band
            continue
        ax.text(x, ymax * 0.4, lab, ha="center", fontsize=9, fontweight="bold", color=INK2)
    ax.set_xlabel("LightGBM fraud score (log scale)")
    ax.set_ylabel("Transactions (log scale)")
    ax.set_title("Test period: three decision zones (BLOCK rules act before the model)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    savefig(fig, "09_decision_zones.png")


if __name__ == "__main__":
    main()
