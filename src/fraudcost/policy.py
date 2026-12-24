"""Cost matrix and the pass / review / block decision policy.

Pure numpy + pandas so the Streamlit dashboard can import it without the
modelling stack. Everything works on a *bin table*: transactions grouped by
model-score bin and rule action, with counts and fraud amounts only (no rows,
no account names), which is also what the dashboard ships with.

Actions: 0 = pass, 1 = manual review, 2 = block.

Fraud losses are counted per *incident*, not per row. A takeover is logged as a
TRANSFER to a mule and a CASH_OUT of the same amount: two fraud rows, one loss.
An incident gets the strongest action taken on any of its rows, because stopping
either leg keeps the money in the bank (assumption: when the cash-out is held,
the balance is still in the mule account and can be frozen and returned).
Work and customer friction are still counted per transaction.

Cost of one decision (all in the dataset's currency unit):
    incident passed      loss_rate × amount
    incident reviewed    (1 − review_catch_rate) × loss_rate × amount
    incident blocked     0
    any row reviewed     cost_review
    genuine passed       0
    genuine reviewed     cost_review + review_friction_rate × cost_false_block
    genuine blocked      cost_false_block
"""
import numpy as np
import pandas as pd

RULE_LEVEL = {"NONE": 0, "REVIEW": 1, "BLOCK": 2}
LEVEL_RULE = {v: k for k, v in RULE_LEVEL.items()}
COUNTS = ["n_legit", "n_fraud", "n_incidents", "incident_amount"]


def bin_table(score, is_fraud, amount, rule_action, edges, incident=None):
    """Aggregate transactions by score bin (lower edge `lo`) and rule action.

    n_legit / n_fraud count transactions. n_incidents / incident_amount count each
    fraud incident once, in the bin of its highest score and strongest rule: every
    policy here takes the maximum of the two layers and rises with the score, so
    that bin's action is the strongest action on any of the incident's rows.
    `incident` is the incident id per row (ignored for genuine rows); without it
    every fraud row is its own incident."""
    edges = np.asarray(edges, dtype=float)
    fraud = np.asarray(is_fraud).astype(int)
    d = pd.DataFrame({
        "bin": np.clip(np.searchsorted(edges, np.asarray(score), side="right") - 1, 0, len(edges) - 1),
        "level": pd.Series(np.asarray(rule_action)).map(RULE_LEVEL).to_numpy(),
        "n_fraud": fraud, "n_legit": 1 - fraud, "amount": np.asarray(amount, dtype=float),
        "incident": np.arange(len(fraud)) if incident is None else np.asarray(incident)})
    f = d[d.n_fraud == 1]
    if f.incident.isna().any():
        raise ValueError("every fraud row needs an incident id")
    key = ["bin", "level"]
    inc = f.groupby("incident").agg(bin=("bin", "max"), level=("level", "max"), amount=("amount", "max"))
    t = (d.groupby(key)[["n_legit", "n_fraud"]].sum()
         .join(inc.groupby(key).agg(n_incidents=("amount", "size"), incident_amount=("amount", "sum")), how="outer")
         .fillna(0).reset_index())
    t["lo"], t["rule_action"] = edges[t.bin], t.level.map(LEVEL_RULE)
    t[COUNTS[:3]] = t[COUNTS[:3]].astype(int)
    return t[["lo", "rule_action", *COUNTS]]


def _rule_levels(table, use_rules):
    """Minimum action the rule layer forces on each bin row."""
    if not use_rules:
        return np.zeros(len(table), int)
    r = table["rule_action"].map(RULE_LEVEL).fillna(0).to_numpy().astype(int)
    return np.where(r == 2, 2, 0) if use_rules == "block" else r


def actions(table, t_block, t_review=None, use_model=True, use_rules=False):
    """use_rules: False = model only; "block" = hard BLOCK rules first, then the
    model decides everything else (the two-layer defence); "all" = BLOCK and
    REVIEW rules both enforced."""
    t_review = t_block if t_review is None else min(t_review, t_block)
    lo = table["lo"].to_numpy()
    a = np.where(lo >= t_block, 2, np.where(lo >= t_review, 1, 0)) if use_model else np.zeros(len(table), int)
    return np.maximum(a, _rule_levels(table, use_rules))


def outcome(table, act, costs):
    """Totals for one action vector over the bin table."""
    a = np.asarray(act)
    nl, nf, ni, amt = (table[c].to_numpy(dtype=float) for c in COUNTS)
    L, fb, rv = costs["loss_rate_missed_fraud"], costs["cost_false_block"], costs["cost_review"]
    catch, fric = costs["review_catch_rate"], costs["review_friction_rate"]
    blk, rev, pas = a == 2, a == 1, a == 0

    loss_missed = L * (amt[pas].sum() + (1 - catch) * amt[rev].sum())
    cost_fb = fb * nl[blk].sum()
    cost_rev = rv * (nl[rev].sum() + nf[rev].sum())
    cost_fric = fric * fb * nl[rev].sum()
    total = loss_missed + cost_fb + cost_rev + cost_fric
    no_control = L * amt.sum()
    n_fraud, n_legit, n_inc = nf.sum(), nl.sum(), ni.sum()
    caught = nf[blk].sum() + catch * nf[rev].sum()
    stopped = ni[blk].sum() + catch * ni[rev].sum()
    amount_stopped = amt[blk].sum() + catch * amt[rev].sum()
    return {
        "n_transactions": n_fraud + n_legit,
        "n_blocked": nl[blk].sum() + nf[blk].sum(),
        "n_reviewed": nl[rev].sum() + nf[rev].sum(),
        "fraud_caught": caught,
        "fraud_recall": caught / max(n_fraud, 1),
        "n_incidents": n_inc,
        "incidents_stopped": stopped,
        "incident_recall": stopped / max(n_inc, 1),
        "fraud_amount_stopped": amount_stopped,
        "amount_recall": amount_stopped / max(amt.sum(), 1),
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
    subject to review capacity and a cap on genuine customers blocked. Ties go to
    the lowest block threshold, then the lowest review threshold.
    Returns (t_block, t_review, outcome).

    Every total is a sum over bin rows, so with the rows sorted by score a pair
    (block, review) is: pass-totals below `review`, review-totals between the two,
    block-totals above `block`. Prefix sums give all pairs at once."""
    th = np.unique(np.asarray(thresholds, dtype=float))
    t = table.sort_values("lo", kind="stable")
    nl, nf, _, amt = (t[c].to_numpy(dtype=float) for c in COUNTS)
    L, fb, rv = costs["loss_rate_missed_fraud"], costs["cost_false_block"], costs["cost_review"]
    # columns = actions 0, 1, 2; one row per bin row
    cost = np.column_stack([L * amt,
                            L * (1 - costs["review_catch_rate"]) * amt + rv * (nl + nf)
                            + costs["review_friction_rate"] * fb * nl,
                            fb * nl])
    zero = np.zeros_like(nl)
    reviewed = np.column_stack([zero, nl + nf, zero])
    false_blocks = np.column_stack([zero, zero, nl])
    rule = _rule_levels(t, use_rules)
    row = np.arange(len(t))
    pos = np.searchsorted(t["lo"].to_numpy(), th, side="left")    # rows below each threshold

    def totals(m):
        """[i, j] = total when blocking at th[i] and reviewing from th[j]."""
        below, band, above = (np.append(0.0, np.cumsum(m[row, np.maximum(rule, a)])) for a in (0, 1, 2))
        return (above[-1] - above[pos] + band[pos])[:, None] + (below[pos] - band[pos])[None, :]

    total = totals(cost)
    ok = np.tri(len(th), dtype=bool) if review else np.eye(len(th), dtype=bool)
    if max_review is not None:
        ok &= totals(reviewed) <= max_review
    if max_false_block_rate is not None:
        ok &= totals(false_blocks) / max(nl.sum(), 1) <= max_false_block_rate
    if not ok.any():
        raise ValueError("no threshold pair meets the review-capacity and false-block limits")
    tolerance = 1e-12 * cost.max(axis=1).sum()                    # rounding noise of the prefix sums
    i, j = np.unravel_index(np.argmax(ok & (total <= total[ok].min() + tolerance)), ok.shape)
    tb, tr = float(th[i]), float(th[j])
    return tb, tr, evaluate(table, costs, tb, tr, True, use_rules)
