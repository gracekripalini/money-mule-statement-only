"""The 'Replay a test case' tab: shows, for laundering cases the models never trained on, what each stage found."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

M = Path(__file__).resolve().parent / "models"


def render(tau, tagcn_thr):
    need = ["replay_transfers.csv", "replay_accounts.csv", "replay_cases.csv", "staged_results.json"]
    if not all((M / n).exists() for n in need):
        st.info("Replay data not found. Run  python review2/stage2_staged.py  and then  python demo/build_demo_bundle.py.")
        return
    T = pd.read_csv(M / "replay_transfers.csv"); A = pd.read_csv(M / "replay_accounts.csv").set_index("account_no")
    C = pd.read_csv(M / "replay_cases.csv").set_index("case_id"); SR = json.load(open(M / "staged_results.json"))
    s = SR["staged"]; n_all, n_seen = s["test_transfers_total"], s["test_transfers_scored"]
    R = json.load(open(M / "combined_results.json")) if (M / "combined_results.json").exists() else None

    st.markdown("#### The result in one line")
    st.write(f"On **{n_all:,} transfers from cases the models never saw** ({s['tp'] + s['fn']} of them real laundering), "
             f"the system raised **{s['alerts']} alerts: {s['tp']} real, {s['fp']} false alarms** "
             f"(precision {s['precision']:.0%}, recall {s['recall']:.0%}). Stage 2 only ever used the statements of accounts that Stage 1 flagged.")
    k = st.columns(4)
    k[0].metric("Precision", f"{s['precision']:.0%}", help="Of the transfers flagged, how many were really laundering")
    k[1].metric("Recall", f"{s['recall']:.0%}", help="Of the real laundering transfers, how many were found")
    k[2].metric("False alarms", s["fp"], help="Ordinary transfers wrongly flagged")
    k[3].metric("Transfers Stage 2 saw", f"{100 * n_seen / n_all:.0f}%", help="Share of transfers that appear on a flagged account's statement")
    rows = []
    if R:
        names = {"Stage 1 only (any transfer of a flagged account)": "Stage 1 alone (flag every transfer of a flagged account)",
                 "Stage 2 only (TAGCN on all transfers)": "TAGCN on all transfers (needs every statement)",
                 "Stage 1 + Stage 2 (this project)": "TAGCN on all transfers, then Stage 1 filter (needs every statement)"}
        rows += [{"system": names[n], "precision": v["precision"], "recall": v["recall"], "F1": v["f1"], "false alarms": v["fp"]}
                 for n, v in R["systems"].items() if n in names]
    rows.append({"system": "STAGED: Stage 1, then TAGCN on flagged accounts' statements only (this project)", "precision": s["precision"],
                 "recall": s["recall"], "F1": s["f1"], "false alarms": s["fp"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                 column_config={c: st.column_config.NumberColumn(c, format="%.2f") for c in ["precision", "recall", "F1"]})

    st.markdown("#### Replay one laundering case")
    st.caption("Each case is a made-up crime: a victim's money moves through mule accounts to a cash-out account. "
               "Below you see what Stage 1 and Stage 2 said about every account and every hop.")
    T["caught"] = T["comb"].astype(bool)
    summ = T.groupby("case_id").agg(n=("y", "size"), caught=("caught", "sum"))
    ids = list(summ.index)

    def lab(c):
        r = C.loc[c]
        return f"Case {c}  |  {int(r['n_hops'])} hops  |  Rs {r['principal']:,.0f}  |  caught {int(summ.loc[c,'caught'])} of {int(summ.loc[c,'n'])} transfers"
    c = st.selectbox("Choose a test case", ids, format_func=lab)
    r = C.loc[c]; t = T[T["case_id"] == c].sort_values(["hop", "date"]).copy()

    roles = {r["victim_account_no"]: "victim"}
    for a in str(r["mule_account_nos"]).split():
        roles[a] = "mule"
    roles[r["cashout_account_no"]] = "cash-out"
    if isinstance(r["alt_cashout_account_no"], str) and r["alt_cashout_account_no"]:
        roles[r["alt_cashout_account_no"]] = "alternate cash-out"
    st.markdown(f"**The story:** the victim ({r['victim_account_no']}) loses about Rs {r['principal']:,.0f}. It is passed through "
                f"{len(str(r['mule_account_nos']).split())} mule account(s) in {int(r['n_hops'])} hops and ends in a cash-out account "
                f"({r['cashout_account_no']}).")

    st.markdown("**Step 1 -- Stage 1 looked at each account's own statement**")
    acc = pd.DataFrame({"account": list(roles), "role": list(roles.values())})
    acc["risk score"] = acc["account"].map(A["oof_score"])
    acc["Stage 1 verdict"] = acc["risk score"].apply(lambda v: "FLAGGED" if v >= tau else "not flagged")
    st.dataframe(acc, hide_index=True, use_container_width=True,
                 column_config={"risk score": st.column_config.ProgressColumn("risk score", min_value=0.0, max_value=1.0, format="%.2f")})
    st.caption(f"Flag cut-off = {tau:.2f}. A victim is an ordinary customer, so it is fine if it is not flagged -- "
               "a transfer is sent to Stage 2 as soon as EITHER end is flagged.")

    st.markdown("**Step 2 -- TAGCN judged each hop of the trail (using only the statements of the accounts Stage 1 flagged)**")

    def verdict(x):
        if x["caught"]:
            return "CAUGHT"
        if not x["touches_flagged"]:
            return "missed (Stage 1 flagged neither)"
        return "missed (TAGCN unsure)"
    t["result"] = t.apply(verdict, axis=1)
    t["from"] = t["src"].map(lambda a: f"{a} ({roles[a]})" if a in roles else a)
    t["to"] = t["dst"].map(lambda a: f"{a} ({roles[a]})" if a in roles else a)
    t["hop"] = t["hop"].astype(int) + 1
    st.dataframe(t[["hop", "date", "from", "to", "amount", "channel", "prob", "result"]], hide_index=True, use_container_width=True,
                 column_config={"amount": st.column_config.NumberColumn("amount (Rs)", format="%.0f"),
                                "prob": st.column_config.ProgressColumn("TAGCN probability", min_value=0.0, max_value=1.0, format="%.3f"),
                                "hop": "hop no."})
    st.caption(f"TAGCN flags a transfer at probability >= {tagcn_thr:.3f}.")
    n, k = len(t), int(t["caught"].sum())
    (st.success if k == n else st.warning if k else st.error)(
        f"{k} of {n} laundering transfers in this case were caught" + (" -- the whole trail is visible." if k == n else
        ". The missing hops are what Review 3's Bidirectional BFS will go and find by requesting statements along the trail."))
    st.caption("This tab shows the laundering transfers of each case. False alarms (ordinary transfers wrongly flagged) are counted in the totals above.")
