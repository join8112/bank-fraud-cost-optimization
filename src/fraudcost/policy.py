"""Cost matrix and the pass / review / block decision policy.

Pure numpy + pandas so the Streamlit dashboard can import it without the
modelling stack. Everything works on a *bin table*: transactions grouped by
model-score bin and rule action, with counts and fraud amounts only (no rows,
no account names), which is also what the dashboard ships with.

Actions: 0 = pass, 1 = manual review, 2 = block.

Cost of one decision (all in the dataset's currency unit):
    fraud passed      loss_rate × amount
    fraud reviewed    cost_review + (1 − review_catch_rate) × loss_rate × amount
    fraud blocked     0
    genuine passed    0
    genuine reviewed  cost_review + review_friction_rate × cost_false_block
    genuine blocked   cost_false_block
"""
import numpy as np
import pandas as pd

RULE_LEVEL = {"NONE": 0, "REVIEW": 1, "BLOCK": 2}


def bin_table(score, is_fraud, amount, rule_action, edges):
    """Aggregate transactions by score bin (lower edge `lo`) and rule action."""
    edges = np.asarray(edges)
    idx = np.clip(np.searchsorted(edges, score, side="right") - 1, 0, len(edges) - 1)
    d = pd.DataFrame({"lo": edges[idx], "rule_action": rule_action,
                      "fraud": np.asarray(is_fraud), "amount": np.asarray(amount, dtype=float)})
    d["fraud_amount"] = d.amount * d.fraud
    t = d.groupby(["lo", "rule_action"], as_index=False).agg(
        n=("fraud", "size"), n_fraud=("fraud", "sum"), fraud_amount=("fraud_amount", "sum"))
    t["n_legit"] = t.n - t.n_fraud
    return t[["lo", "rule_action", "n_legit", "n_fraud", "fraud_amount"]]


def actions(table, t_block, t_review=None, use_model=True, use_rules=False):
    """use_rules: False = model only; "block" = hard BLOCK rules first, then the
    model decides everything else (the two-layer defence); "all" = BLOCK and
    REVIEW rules both enforced."""
    t_review = t_block if t_review is None else min(t_review, t_block)
    lo = table["lo"].to_numpy()
    a = np.where(lo >= t_block, 2, np.where(lo >= t_review, 1, 0)) if use_model else np.zeros(len(table), int)
    if use_rules:
        r = table["rule_action"].map(RULE_LEVEL).fillna(0).to_numpy().astype(int)
        if use_rules == "block":
            r = np.where(r == 2, 2, 0)
        a = np.maximum(a, r)
    return a


def outcome(table, act, costs):
    """Totals for one action vector over the bin table."""
    a = np.asarray(act)
    nl, nf, fa = (table[c].to_numpy(dtype=float) for c in ("n_legit", "n_fraud", "fraud_amount"))
    L, fb, rv = costs["loss_rate_missed_fraud"], costs["cost_false_block"], costs["cost_review"]
    catch, fric = costs["review_catch_rate"], costs["review_friction_rate"]
    blk, rev, pas = a == 2, a == 1, a == 0

    loss_missed = L * (fa[pas].sum() + (1 - catch) * fa[rev].sum())
    cost_fb = fb * nl[blk].sum()
    cost_rev = rv * (nl[rev].sum() + nf[rev].sum())
    cost_fric = fric * fb * nl[rev].sum()
    total = loss_missed + cost_fb + cost_rev + cost_fric
    no_control = L * fa.sum()
    n_fraud, n_legit = nf.sum(), nl.sum()
    caught = nf[blk].sum() + catch * nf[rev].sum()
    return {
        "n_transactions": n_fraud + n_legit,
        "n_blocked": nl[blk].sum() + nf[blk].sum(),
        "n_reviewed": nl[rev].sum() + nf[rev].sum(),
        "fraud_caught": caught,
        "fraud_recall": caught / max(n_fraud, 1),
        "fraud_amount_stopped": fa[blk].sum() + catch * fa[rev].sum(),
        "amount_recall": (fa[blk].sum() + catch * fa[rev].sum()) / max(fa.sum(), 1),
        "genuine_blocked": nl[blk].sum(),
        "false_block_rate": nl[blk].sum() / max(n_legit, 1),
        "block_precision": nf[blk].sum() / max(nf[blk].sum() + nl[blk].sum(), 1),
        "alert_precision": (nf[blk].sum() + nf[rev].sum()) / max(nf[~pas].sum() + nl[~pas].sum(), 1),
        "loss_missed_fraud": loss_missed,
        "cost_false_blocks": cost_fb,
        "cost_reviews": cost_rev + cost_fric,
        "total_cost": total,
        "no_control_cost": no_control,
        "net_saving": no_control - total,
        "saving_pct": (no_control - total) / max(no_control, 1),
    }


def evaluate(table, costs, t_block=np.inf, t_review=None, use_model=True, use_rules=False):
    return outcome(table, actions(table, t_block, t_review, use_model, use_rules), costs)


def optimise(table, costs, thresholds, use_rules=False, review=True, max_review=None,
             max_false_block_rate=None):
    """Grid-search block (and review) thresholds for the lowest total cost,
    subject to review capacity and a cap on genuine customers blocked.
    Returns (t_block, t_review, outcome)."""
    th = np.unique(np.asarray(thresholds))
    best = None
    for tb in th:
        for tr in (th[th <= tb] if review else [tb]):
            o = evaluate(table, costs, tb, tr, True, use_rules)
            if max_review is not None and o["n_reviewed"] > max_review:
                continue
            if max_false_block_rate is not None and o["false_block_rate"] > max_false_block_rate:
                continue
            if best is None or o["total_cost"] < best[2]["total_cost"]:
                best = (float(tb), float(tr), o)
    if best is None:
        raise ValueError("no threshold pair meets the review-capacity and false-block limits")
    return best
