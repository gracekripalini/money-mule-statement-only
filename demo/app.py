"""
Review-2 demo:  upload bank statements  ->  Stage 1 (LightGBM) flags accounts  ->  Stage 2 (TAGCN) flags their transfers.
Run:  streamlit run demo/app.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import demo_core as dc                                           # noqa: E402
import replay_tab                                                # noqa: E402

st.set_page_config(page_title="Mule detection - statement demo", layout="wide")
NAVY, GOLD, RED, GREEN, GREY = "#12203D", "#C9A227", "#B23A48", "#1F7A5C", "#9AA3B2"
st.markdown(f"""<style>
h1,h2,h3{{color:{NAVY}}} .step{{background:{NAVY};color:white;border-radius:50%;padding:2px 10px;margin-right:8px;font-weight:700}}
.card{{border:1px solid #e3e6ec;border-radius:10px;padding:14px 18px;background:#fafbfc}}
.flag{{color:{RED};font-weight:700}} .ok{{color:{GREEN};font-weight:700}}
</style>""", unsafe_allow_html=True)

LABELS = {
    "cp_hhi_in": ("Money comes in from very few senders", "{:.2f}  (1.0 = a single sender)"),
    "cp_top_share_in": ("Biggest single sender's share of money in", "{:.0%}"),
    "cp_hhi_out": ("Money goes out to very few receivers", "{:.2f}"),
    "cp_top_share_out": ("Biggest single receiver's share of money out", "{:.0%}"),
    "quick_turnover": ("Money in is sent out again within 3 days", "{:.0%} of it"),
    "quick_turnover_big": ("Big deposits (> Rs 20,000) passed on within 3 days", "{:.0%} of it"),
    "pass_through": ("Money out is close to money in (pass-through)", "{:.2f}  (1.0 = identical)"),
    "max_in_one_day": ("Largest amount received in a single day", "Rs {:,.0f}"),
    "max_out_one_day": ("Largest amount sent in a single day", "Rs {:,.0f}"),
    "max_in": ("Largest single credit", "Rs {:,.0f}"), "max_out": ("Largest single debit", "Rs {:,.0f}"),
    "median_in": ("Typical size of a credit", "Rs {:,.0f}"), "median_out": ("Typical size of a debit", "Rs {:,.0f}"),
    "std_in": ("How uneven credit amounts are", "Rs {:,.0f}"),
    "n_in": ("Number of credits in the year", "{:.0f}"), "n_out": ("Number of debits in the year", "{:.0f}"),
    "account_age_days": ("Account age", "{:,.0f} days"), "kyc_risk": ("Bank's KYC risk rating", "{:.2f}"),
    "ch_NEFT_share": ("Share of lines that are NEFT", "{:.0%}"), "ch_ATM_share": ("Share of lines that are ATM withdrawals", "{:.0%}"),
    "ch_UPI_share": ("Share of lines that are UPI", "{:.0%}"), "ch_IMPS_share": ("Share of lines that are IMPS", "{:.0%}"),
    "busiest_week_share": ("Share of all activity in the single busiest week", "{:.0%}"),
    "near_limit_share": ("Transfers just under the Rs 50,000 reporting limit", "{:.1%}"),
    "xbank_share": ("Share of transfers to/from other banks", "{:.0%}"),
    "uniq_cp_in": ("Different senders", "{:.0f}"), "uniq_cp_out": ("Different receivers", "{:.0f}"),
    "salary_months": ("Months with a salary credit", "{:.0f}"), "burstiness": ("Activity comes in bursts", "{:.1f}"),
    "bal_over_monthly_flow": ("Average balance vs monthly inflow", "{:.2f}"), "is_business": ("Business account", "{:.0f}"),
}


def nice(feature, value):
    lab, fmt = LABELS.get(feature, (feature.replace("_", " "), "{:,.3g}"))
    try:
        return lab, fmt.format(value)
    except Exception:
        return lab, str(value)


@st.cache_resource
def get_demo():
    return dc.Demo()


try:
    D = get_demo()
except Exception as ex:
    st.error(f"Models not found ({ex}). Run  python demo/build_demo_bundle.py  once first.")
    st.stop()

st.title("Money-mule detection from bank statements")
st.caption("Input = bank statement files only (what police can actually obtain from a bank, one account at a time). "
           "Stage 1 screens accounts. Stage 2 examines their transfers.")

tab_r, tab_u = st.tabs(["Replay a test case (see the results)", "Try it on statements (upload)"])
with tab_r:
    replay_tab.render(D.tau, D.meta["tagcn_threshold"])
tab_u.__enter__()

# ------------------------------------------------------------------------------------------ 1. statements
st.markdown("### <span class='step'>1</span>Bank statements", unsafe_allow_html=True)
packs = sorted(p.name for p in (HERE / "sample_statements").glob("*") if p.is_dir())
c1, c2 = st.columns([1, 1])
with c1:
    up = st.file_uploader("Upload statement files (one CSV per account)", type="csv", accept_multiple_files=True)
with c2:
    pick = st.selectbox("...or use a sample set the bank portal handed over", ["(none)"] + packs)
    st.caption("Case packs = the accounts of one laundering case + a few of their frequent counterparties. "
               "'ordinary_customers' = normal people, to show nothing is flagged.")

statements, errors = [], []
if up:
    for f in up:
        try:
            statements.append(dc.read_statement_file(f))
        except Exception as ex:
            errors.append(f"{f.name}: {ex}")
elif pick != "(none)":
    for f in sorted((HERE / "sample_statements" / pick).glob("*.csv")):
        statements.append(dc.read_statement_file(f))
for e in errors:
    st.error(e)
if not statements:
    st.info("Choose a sample set or upload statements to begin.")
    st.stop()
seen = {}
for df, m in statements:
    seen[m["account_no"]] = (df, m)
statements = list(seen.values())
st.write(f"**{len(statements)} statements loaded**  |  " + f"{sum(len(d) for d, _ in statements):,} statement lines")
if any(np.isnan(m["kyc_risk_score"]) for _, m in statements):
    st.warning("Some statements have no 'KYC Risk Rating' line; the typical value from training was used for them.")

with st.spinner("Analysing ..."):
    acc, edges = D.run(statements)

# ------------------------------------------------------------------------------------------ 2. stage 1
st.markdown("### <span class='step'>2</span>Stage 1 -- LightGBM screens each account", unsafe_allow_html=True)
st.caption(f"Each account is judged ONLY from its own statement (behaviour measures worked out from the statement). "
           f"An account is flagged when its risk score reaches {D.tau:.2f}, a cut-off chosen so that about 95% of real mules are caught.")
a1, a2, a3 = st.columns(3)
a1.metric("Accounts screened", len(acc)); a2.metric("Flagged as suspected mule", int(acc["flagged"].sum()))
a3.metric("Cleared", int((~acc["flagged"]).sum()))
view = acc.sort_values("score", ascending=False).reset_index()
view["verdict"] = np.where(view["flagged"], "FLAGGED", "ok")
st.dataframe(view[["account_no", "holder", "bank", "n_lines", "score", "verdict"]], hide_index=True, use_container_width=True,
             column_config={"score": st.column_config.ProgressColumn("risk score", min_value=0.0, max_value=1.0, format="%.2f"),
                            "n_lines": "statement lines"})

# ------------------------------------------------------------------------------------------ 3. one account
st.markdown("### <span class='step'>3</span>Look at one account", unsafe_allow_html=True)
sel = st.selectbox("Pick an account", view["account_no"].tolist(), index=0,
                   format_func=lambda a: f"{a}  --  {acc.loc[a, 'holder']}  (score {acc.loc[a, 'score']:.2f}, {'FLAGGED' if acc.loc[a, 'flagged'] else 'ok'})")
cA, cB = st.columns([1, 1])
with cA:
    f = D.F.loc[sel]
    st.markdown(f"**{acc.loc[sel, 'holder']}** -- {acc.loc[sel, 'bank']}  \nRisk score **{acc.loc[sel, 'score']:.2f}** "
                f"({'<span class=flag>flagged</span>' if acc.loc[sel, 'flagged'] else '<span class=ok>not flagged</span>'}, cut-off {D.tau:.2f})",
                unsafe_allow_html=True)
    s1, s2 = st.columns(2)
    s1.metric("Money in (year)", f"Rs {f['total_in']:,.0f}"); s2.metric("Money out (year)", f"Rs {f['total_out']:,.0f}")
    s3, s4 = st.columns(2)
    s3.metric("Different senders", f"{f['uniq_cp_in']:.0f}"); s4.metric("Passed on within 3 days", f"{f['quick_turnover']:.0%}")
with cB:
    l = D.lines[D.lines["account_no"] == sel].copy()
    l["day"] = pd.to_datetime(l["txn_date"])
    st.markdown("**Money in vs out over the year**")
    m = l.assign(month=l["day"].dt.to_period("M").astype(str)).groupby("month")[["credit", "debit"]].sum()
    st.bar_chart(m, color=[GREEN, RED])

# ------------------------------------------------------------------------------------------ 4. stage 2
st.markdown("### <span class='step'>4</span>Stage 2 -- TAGCN examines the transfers", unsafe_allow_html=True)
st.caption("Only the statements of accounts Stage 1 FLAGGED are used here. A debit on one statement and the matching credit on another "
           "share a reference number, so each transfer becomes one arrow between two accounts. TAGCN looks at each transfer, the two accounts, and "
           "their neighbours up to 3 steps away in both directions. Accounts with no statement (including accounts Stage 1 cleared) count as an 'average account'.")
fl = edges[edges["flagged"].astype(bool)].sort_values("tagcn_prob", ascending=False) if len(edges) else edges
b1, b2, b3 = st.columns(3)
b1.metric("Statements Stage 2 used", int(acc["flagged"].sum()), help="Only the accounts Stage 1 flagged")
b2.metric("Transfers examined", f"{len(edges):,}", help="Transfers on those statements")
b3.metric("Flagged as laundering", len(fl))

n_flag_acc = int(acc["flagged"].sum())
if len(fl):
    show = fl.copy()
    show["from"] = show["src"].map(lambda a: f"{a}" + (f" ({acc.loc[a,'holder']})" if a in acc.index else " (no statement)"))
    show["to"] = show["dst"].map(lambda a: f"{a}" + (f" ({acc.loc[a,'holder']})" if a in acc.index else " (no statement)"))
    st.dataframe(show[["date", "from", "to", "amount", "channel", "tagcn_prob"]], hide_index=True, use_container_width=True,
                 column_config={"amount": st.column_config.NumberColumn("amount (Rs)", format="%.0f"),
                                "tagcn_prob": st.column_config.ProgressColumn("TAGCN probability", min_value=0.0, max_value=1.0, format="%.3f")})
elif n_flag_acc == 0:
    st.success("No accounts were flagged by Stage 1, so there is nothing to trace in these statements.")
else:
    st.warning(f"Stage 1 flagged {n_flag_acc} account(s), but TAGCN cannot confirm any transfer yet. TAGCN judges a transfer from BOTH ends, "
               "and the other accounts in these transfers have no statement here (they count as an 'average account'). "
               "Upload the statements of the accounts suggested below. Any of them that Stage 1 flags are then used by TAGCN, and the transfers between flagged accounts can be confirmed.")

# ---- preview of Review 3: which statements to request next
if n_flag_acc and len(edges):
    cand = edges[~edges["src"].isin(acc.index) | ~edges["dst"].isin(acc.index)].copy()
    cand["other"] = np.where(cand["src"].isin(acc.index), cand["dst"], cand["src"])
    cand = cand[~cand["other"].isin(acc.index)]
    if len(cand):
        nxt = cand.groupby("other").agg(transfers=("amount", "size"), total_amount=("amount", "sum"), tagcn_prob=("tagcn_prob", "max"))
        nxt = nxt.sort_values(["tagcn_prob", "total_amount"], ascending=False).head(8).reset_index().rename(columns={"other": "account to request"})
        st.markdown("**Suggested next statements to request** (a preview of Review 3: accounts on flagged statements that we have no statement for, "
                    "ranked by the TAGCN score of their transfers, then by amount)")
        st.dataframe(nxt, hide_index=True, use_container_width=True,
                     column_config={"total_amount": st.column_config.NumberColumn("total amount (Rs)", format="%.0f"),
                                    "tagcn_prob": st.column_config.ProgressColumn("highest TAGCN probability", min_value=0.0, max_value=1.0, format="%.3f")})

with st.expander("What this demo is and is not"):
    st.markdown(
        "- **Stage 1** is evaluated on 1,800 held-out accounts (ROC-AUC 0.99). **Stage 2** is trained and tested on the staged setting "
        "(only flagged accounts' statements) on 90 held-out laundering cases; see the first tab. "
        "Those honest numbers come from the training scripts, not from this screen.\n"
        "- The data is **simulated** (a made-up bank vault with planted laundering cases), so scores are higher than real life would give.\n"
        "- The sample sets include accounts from cases the models did not train on, but some accounts may have been seen by Stage 1 in training; "
        "this screen is for *showing how it works*, not for measuring accuracy.\n"
        "- Accounts without a statement are treated as an average account. More statements = a better picture.")
