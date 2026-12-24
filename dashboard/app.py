"""Fraud defence cost simulator: interactive demo.

    streamlit run dashboard/app.py

Runs only on the aggregated files in dashboard/data (exported by
`python -m fraudcost.export_dashboard`): score-bin counts for the test period
and report tables, plus three single transactions as SHAP examples. It needs no
Kaggle data.
dashboard/data holds the Kaggle PaySim run; dashboard/data/stress_test the
noisier simulation from `make stress-test`, where the trade-offs are visible.
"""
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fraudcost.policy import evaluate, optimise  # noqa: E402  (pure numpy/pandas)

DATA = Path(__file__).parent / "data"
BLUE, ORANGE, AQUA, YELLOW, INK2, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#52514e", "#e4e3df"

st.set_page_config(page_title="Fraud Defence Cost Simulator", page_icon="🛡️", layout="wide")


DATASETS = {"Kaggle PaySim (public dataset)": DATA, "Stress test (noisier simulation)": DATA / "stress_test"}
DATASETS = {k: v for k, v in DATASETS.items() if (v / "meta.json").exists()}


@st.cache_data
def load(folder):
    folder = Path(folder)
    d = {f.stem: pd.read_csv(f) for f in folder.glob("*.csv")}
    d["meta"] = json.loads((folder / "meta.json").read_text())
    return d


def _reset_thresholds():
    for k in ("t_block", "t_review_w"):
        st.session_state.pop(k, None)


def money(x):
    x = float(x)
    for unit, div in (("B", 1e9), ("M", 1e6), ("k", 1e3)):
        if abs(x) >= div:
            return f"{x / div:,.1f}{unit}"
    return f"{x:,.0f}"


def number(v):
    """A feature value the way a person would write it: 10,399,045 or 0.96, not 1.04e+07."""
    if pd.isna(v):
        return "n/a"
    return f"{v:,.0f}" if abs(v) >= 1000 or float(v).is_integer() else f"{v:,.2f}"


st.sidebar.header("Data")
dataset = st.sidebar.radio("Dataset", list(DATASETS), key="dataset", on_change=_reset_thresholds,
                           help="On the PaySim data one SQL feature almost separates fraud perfectly, so "
                                "every threshold looks the same. The stress test adds realistic noise so the "
                                "cost trade-offs show.")
D = load(str(DATASETS[dataset]))
meta, bins = D["meta"], D["bins_test"]
edges = [e for e in meta["edges"] if e > 0]
days = meta["test_days"]

# ---- sidebar: policy and cost assumptions -----------------------------------
st.sidebar.header("Decision policy")
if "t_block" not in st.session_state:
    st.session_state.t_block = min(edges, key=lambda e: abs(e - meta["thresholds"]["block_layered"]))
    st.session_state.t_review_w = min(edges, key=lambda e: abs(e - meta["thresholds"]["review_layered"]))
if "rules" not in st.session_state:
    st.session_state.rules = True

rules = st.sidebar.toggle("Layer 1: hard BLOCK rules act first", key="rules",
                          help="R1 whole balance to a new payee, R2 cash-out matching a transfer in this or the last hour")
st.sidebar.caption("Layer 2: the LightGBM score sorts everything else into pass / review / block.")
fmt = lambda x: f"{x:.4g}"  # noqa: E731
t_block = st.sidebar.select_slider("Block if score ≥", options=edges, key="t_block", format_func=fmt)
if st.session_state.t_review_w > t_block:
    st.session_state.t_review_w = t_block
t_review = st.sidebar.select_slider("Send to review if score ≥", options=[e for e in edges if e <= t_block],
                                    key="t_review_w", format_func=fmt)

st.sidebar.header("Cost assumptions")
c0 = meta["costs"]
costs = {
    "loss_rate_missed_fraud": st.sidebar.slider("Share of a missed fraud the bank absorbs", 0.0, 1.0,
                                                float(c0["loss_rate_missed_fraud"]), 0.05),
    "cost_false_block": st.sidebar.number_input("Cost of blocking a genuine customer", 0.0, 100_000.0,
                                                float(c0["cost_false_block"]), 100.0),
    "cost_review": st.sidebar.number_input("Cost of one manual review", 0.0, 10_000.0, float(c0["cost_review"]), 10.0),
    "review_catch_rate": st.sidebar.slider("Share of reviewed fraud the analyst stops", 0.0, 1.0,
                                           float(c0["review_catch_rate"]), 0.05),
    "review_friction_rate": st.sidebar.slider("Share of reviewed genuine customers who complain", 0.0, 1.0,
                                              float(c0["review_friction_rate"]), 0.05),
}
cap = meta["review_capacity_share"] * meta["n_test"]


def _optimise(costs, rules):
    try:
        tb, tr, _ = optimise(bins, costs, edges, use_rules="block" if rules else False, review=True,
                             max_review=cap, max_false_block_rate=meta["max_false_block_rate"])
        st.session_state.t_block, st.session_state.t_review_w = tb, tr
    except ValueError as e:
        st.session_state.opt_error = str(e)


st.sidebar.button("Find the cost-optimal thresholds", type="primary", on_click=_optimise, args=(costs, rules))
if st.session_state.pop("opt_error", None):
    st.sidebar.error("No thresholds meet the review-capacity and false-block limits with these costs.")
st.sidebar.caption(f"Search limits: at most {meta['review_capacity_share']:.0%} of transactions reviewed "
                   f"and {meta['max_false_block_rate']:.1%} of genuine customers blocked. "
                   "Thresholds in the report were chosen on the validation period; "
                   "this button searches the test period, so treat it as a what-if.")

# ---- header ------------------------------------------------------------------
st.title("🛡️ Fraud defence cost simulator")
st.markdown("Move the thresholds and cost assumptions on the left to see how many frauds are stopped, "
            "how many genuine customers are blocked, how much review work it creates and what it saves. "
            f"Test period: days {meta['first_test_day']}–{meta['last_test_day']}, {meta['n_test']:,} transfers and "
            f"cash-outs, {meta['n_incidents_test']:,} fraud cases worth {money(meta['fraud_amount_test'])} "
            f"({meta['n_fraud_test']:,} fraud rows: a transfer and the cash-out of the same money are one case).")
if meta["data_source"] != "kaggle":
    st.info("Stress test: these numbers come from the built-in, deliberately noisier PaySim-style "
            f"**simulator**, not the Kaggle data. It is one simulated month with {meta['n_incidents_test']:,} fraud "
            "cases, so small gaps between settings are chance; *Models & rules* repeats it on more months.")
else:
    st.info("Kaggle PaySim, a public simulated dataset. One feature, *moves the whole balance*, separates almost all fraud, "
            "so most thresholds give nearly the same result. Switch to the stress test to see the trade-offs.")

tab1, tab2, tab3, tab4 = st.tabs(["🎛️ Threshold simulator", "🔍 Why was it flagged?",
                                  "📊 Models & rules", "📈 Monitoring"])

with tab1:
    cur = evaluate(bins, costs, t_block, t_review, True, "block" if rules else False)
    rules_only = evaluate(bins, costs, use_model=False, use_rules="all")
    k = st.columns(5)
    k[0].metric("Fraud cases stopped", f"{cur['incident_recall']:.1%}",
                f"{cur['incidents_stopped']:,.0f} of {meta['n_incidents_test']:,}", delta_color="off")
    k[1].metric("Fraud money stopped", f"{cur['amount_recall']:.1%}", money(cur["fraud_amount_stopped"]), delta_color="off")
    k[2].metric("Genuine customers blocked", f"{cur['false_block_rate']:.2%}", f"{cur['genuine_blocked']:,.0f} customers",
                delta_color="off")
    k[3].metric("Manual reviews per day", f"{cur['n_reviewed'] / days:,.0f}",
                f"capacity {cap / days:,.0f}/day", delta_color="off")
    k[4].metric("Net saving vs no control", money(cur["net_saving"]),
                f"{money(cur['net_saving'] - rules_only['net_saving'])} vs rules alone")

    left, right = st.columns([3, 2])
    with left:
        rows = []
        for tb in edges:
            o = evaluate(bins, costs, tb, min(t_review, tb), True, "block" if rules else False)
            rows.append((o["n_blocked"] / o["n_transactions"] * 100, o["total_cost"], o["loss_missed_fraud"],
                         o["cost_false_blocks"] + o["cost_reviews"], tb))
        cc = pd.DataFrame(rows, columns=["blocked_pct", "total", "missed", "ops", "tb"]).query("blocked_pct > 0")
        fig = go.Figure()
        fig.add_scatter(x=cc.blocked_pct, y=cc.missed, name="Fraud losses not stopped", line=dict(color=ORANGE))
        fig.add_scatter(x=cc.blocked_pct, y=cc.ops, name="False blocks + reviews", line=dict(color=BLUE))
        fig.add_scatter(x=cc.blocked_pct, y=cc.total, name="Total cost", line=dict(color="#0b0b0b", width=3),
                        customdata=cc.tb, hovertemplate="block ≥ %{customdata:.4g}<br>total %{y:,.0f}<extra></extra>")
        fig.add_scatter(x=[cur["n_blocked"] / cur["n_transactions"] * 100], y=[cur["total_cost"]], mode="markers",
                        marker=dict(size=13, color=AQUA), name="Your setting")
        fig.update_layout(title="Total cost as the block threshold moves (review band kept)", height=420,
                          xaxis=dict(title="Transactions blocked (%)", type="log"),
                          yaxis=dict(title="Cost in the test period", type="log"),
                          legend=dict(orientation="h", y=-0.25), margin=dict(t=50, b=10))
        st.plotly_chart(fig, width="stretch")
    with right:
        comp = pd.DataFrame([
            ("No fraud control", evaluate(bins, costs, use_model=False)),
            ("Rules only", rules_only),
            ("Your setting", cur),
        ], columns=["policy", "o"])
        fig = go.Figure()
        for key, name, color in (("loss_missed_fraud", "Fraud not stopped", ORANGE),
                                 ("cost_false_blocks", "Genuine customers blocked", BLUE),
                                 ("cost_reviews", "Manual reviews", YELLOW)):
            fig.add_bar(x=comp.policy, y=[o[key] for o in comp.o], name=name, marker_color=color)
        fig.update_layout(barmode="stack", title="Where the cost comes from", height=420,
                          yaxis=dict(title="Cost in the test period"), legend=dict(orientation="h", y=-0.2),
                          margin=dict(t=50, b=10))
        st.plotly_chart(fig, width="stretch")

    st.caption("A fraud case is stopped when either its transfer or its cash-out is stopped, so its money counts once. "
               "Fraud reviewed is stopped at the analyst catch rate; genuine customers sent to review cost the review "
               "plus a complaint share of the false-block cost. All money is in the dataset's currency unit.")
    with st.expander("How the zones work"):
        st.markdown(f"""
1. **Layer 1, hard rules** {'(on)' if rules else '(off)'}: R1 and R2 block immediately; they are transparent and
   easy to explain to a customer.
2. **Layer 2, LightGBM** scores everything else: score ≥ **{t_block:.4g}** → block,
   **{t_review:.4g}** ≤ score < {t_block:.4g} → manual review, below → pass.
3. The cost of a policy = fraud money not stopped + genuine customers blocked + review work.
""")

with tab2:
    loc = D["shap_local_examples"]
    labels = dict(zip(loc.case, loc.case_label))
    case = st.radio("Pick a transaction from the test period", list(labels), format_func=labels.get, horizontal=True)
    g = loc[loc.case == case].copy()
    r = g.iloc[0]
    a, b = st.columns([1, 2])
    a.metric("Fraud score", f"{r.score:.3f}")
    a.markdown(f"**{r.tx_type}** of **{money(r.amount)}**  \nRule layer: **{r.rule_action}**  \n"
               f"Actually fraud: **{'yes' if r.is_fraud else 'no'}**")
    top = g[g.shap > 0].nlargest(3, "shap")
    a.markdown("**Top reasons pushing the score up**")
    for _, t in top.iterrows():
        a.markdown(f"- {t.label} = {number(t.value)}")
    g = g.reindex(g.shap.abs().sort_values(ascending=False).index).head(10)[::-1]
    fig = go.Figure(go.Bar(x=g.shap, y=[f"{l} = {number(v)}" for l, v in zip(g.label, g.value)],
                           orientation="h", marker_color=[ORANGE if x > 0 else BLUE for x in g.shap]))
    fig.update_layout(title="SHAP contributions (log-odds): orange pushes towards fraud", height=430,
                      margin=dict(t=50, l=10))
    b.plotly_chart(fig, width="stretch")
    st.caption("These reason codes are what an analyst or a customer-service agent sees: "
               "why a transfer was held, in plain business terms.")

with tab3:
    st.subheader("Policies on the test period (thresholds chosen on validation)")
    pol = D["policy_comparison"]
    show = pol[["policy", "incident_recall", "amount_recall", "false_block_rate", "reviews_per_day", "net_saving", "saving_pct"]]
    st.dataframe(show.style.format({"incident_recall": "{:.1%}", "amount_recall": "{:.1%}", "false_block_rate": "{:.2%}",
                                    "reviews_per_day": "{:,.0f}", "net_saving": "{:,.0f}", "saving_pct": "{:.1%}"}),
                 hide_index=True, width="stretch")
    if "seed_summary" in D:
        sd = D["seed_summary"]
        st.subheader(f"The same policies on {sd.samples.max()} simulated months")
        st.dataframe(sd[["policy", "saving_mean", "saving_min", "false_block_rate_mean", "reviews_per_day_mean",
                         "within_limits_in", "cheapest_in"]].style.format(
                             {"saving_mean": "{:.1%}", "saving_min": "{:.1%}", "false_block_rate_mean": "{:.2%}",
                              "reviews_per_day_mean": "{:,.0f}"}), hide_index=True, width="stretch")
        st.caption("within_limits_in and cheapest_in count months. No policy is cheapest every time.")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Models (no accuracy: PR-AUC and recall)")
        mc = D["model_comparison"].query("split == 'test'")[["model", "pr_auc", "roc_auc", "recall_top1pct",
                                                              "precision_top1pct"]]
        st.dataframe(mc.style.format({c: "{:.3f}" for c in mc.columns if c != "model"}), hide_index=True,
                     width="stretch")
        st.subheader("Rule layer, test period")
        rp = D["rule_performance"].query("split == 'test'")[["rule_name", "n_hits", "precision", "recall",
                                                                "incident_recall"]]
        st.dataframe(rp, hide_index=True, width="stretch")
    with c2:
        imp = D["shap_importance"].head(12)[::-1]
        fig = go.Figure(go.Bar(x=imp.mean_abs_shap, y=imp.label, orientation="h", marker_color=BLUE))
        fig.update_layout(title="Global feature importance (mean |SHAP|)", height=480, margin=dict(t=50, l=10))
        st.plotly_chart(fig, width="stretch")

with tab4:
    dd = D["psi_daily"]
    fig = go.Figure()
    fig.add_scatter(x=dd.day, y=dd.score_psi_vs_train, name="Score PSI vs training", line=dict(color=INK2))
    fig.add_hrect(y0=0.1, y1=0.25, fillcolor=YELLOW, opacity=0.15, line_width=0, annotation_text="watch")
    fig.add_hrect(y0=0.25, y1=max(0.3, dd.score_psi_vs_train.max() * 1.1), fillcolor=ORANGE, opacity=0.12,
                  line_width=0, annotation_text="investigate")
    fig.add_scatter(x=dd.day, y=dd.fraud_rate * 100, name="Fraud rate (%)", yaxis="y2", line=dict(color=ORANGE, dash="dot"))
    fig.update_layout(title="Daily score drift and fraud rate", height=420, xaxis_title="Day",
                      yaxis=dict(title="PSI"), yaxis2=dict(title="Fraud rate (%)", overlaying="y", side="right"),
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch")
    st.subheader("Input drift, training vs test")
    st.dataframe(D["psi_features"][["label", "psi_train_vs_test", "status"]], hide_index=True, width="stretch")
    st.caption("PSI < 0.10 stable · 0.10–0.25 watch · > 0.25 investigate. Count features drift when volume "
               "changes, even if the score itself stays stable.")
