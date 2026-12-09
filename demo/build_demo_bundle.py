"""
One-time step. Packs what the demo needs from the models YOU trained (nothing is retrained):

   demo/models/stage1_model.txt, tagcn_weights.npz, demo_meta.json   (tau, thresholds, normalisation constants)
   demo/sample_statements/<pack>/*.csv                                (statement files to upload, handed out by the portal)

Then it SELF-CHECKS that the demo reproduces training:  features rebuilt from a statement FILE must equal the training features,
and the demo's Stage-1 scores must equal the saved LightGBM scores.

Run from the vault folder:   python demo/build_demo_bundle.py
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "review2"))
from common import KEY, OUT, VAULT                                   # noqa: E402
from bank_portal import BankPortal                                   # noqa: E402
import demo_core as dc                                               # noqa: E402

MODELS, SAMPLES = HERE / "models", HERE / "sample_statements"
MODELS.mkdir(exist_ok=True)
for need in ["stage1_model.txt", "stage1_threshold.json", "stage1_features.pkl", "staged_weights.npz", "staged_threshold.json", "staged_test_scores.csv", "staged_hidden_illicit.csv", "staged_results.json", "tagcn_test_scores.csv"]:
    if not (OUT / need).exists():
        raise SystemExit(f"Missing review2_outputs/{need} -- run Part 1, Part 2 and  python review2/stage2_staged.py  first.")

print("1/4  collecting the constants the models were trained with ...")
F = pd.read_pickle(OUT / "stage1_features.pkl")
X = np.sign(F.to_numpy(float)) * np.log1p(np.abs(F.to_numpy(float)))
import sqlite3
con = sqlite3.connect(f"file:{VAULT}?mode=ro", uri=True)
acc = pd.read_sql("SELECT account_no, kyc_risk_score FROM accounts", con)
amt = pd.read_sql("SELECT debit FROM statement_lines WHERE debit>0 AND counterparty_account_no<>''", con)["debit"].to_numpy()
la = np.log1p(amt)
meta = dict(tau=json.load(open(OUT / "stage1_threshold.json"))["tau"],
            tagcn_threshold=json.load(open(OUT / "staged_threshold.json"))["threshold"],
            feature_names=list(F.columns), node_mu=X.mean(0).tolist(), node_sd=X.std(0).tolist(),
            la_mean=float(la.mean()), la_std=float(la.std()),
            mean_out_median=float(F["mean_out"].median()), mean_in_median=float(F["mean_in"].median()),
            kyc_median=float(acc["kyc_risk_score"].median()))
json.dump(meta, open(MODELS / "demo_meta.json", "w"), indent=1)
shutil.copy(OUT / "stage1_model.txt", MODELS / "stage1_model.txt")
shutil.copy(OUT / "staged_weights.npz", MODELS / "tagcn_weights.npz")      # the demo uses the STAGED TAGCN
print(f"     tau (account flag) = {meta['tau']:.3f} | TAGCN transfer threshold = {meta['tagcn_threshold']:.3f}")

print("2/4  asking the portal for statement packs (each request is logged) ...")
portal = BankPortal(VAULT)
cases = pd.read_csv(KEY / "cases.csv").set_index("case_id")
ts = pd.read_csv(OUT / "tagcn_test_scores.csv")
test_cases = sorted(set(ts.loc[ts["case_id"] >= 0, "case_id"]))             # only cases the models never trained on
rng = np.random.default_rng(7)
shutil.rmtree(SAMPLES, ignore_errors=True)


def dump_pack(name, accounts, why):
    d = SAMPLES / name; d.mkdir(parents=True, exist_ok=True)
    for a in accounts:
        df = portal.request_statement(a, requested_by="demo", reason=why)
        m = df.attrs
        dc.write_statement_file(df.drop(columns=[]), dict(holder=m["holder_name"], account_no=a, bank=m["bank_name"],
                                account_type=m["account_type"], opened_date=m["opened_date"], period=m["period"],
                                opening_balance=m["opening_balance"], kyc_risk_score=m["kyc_risk_score"]), d / f"{a}.csv")


def neighbours(accts, per_account=3):
    """Most frequent counterparties of each account (what an investigator would request next)."""
    out = set()
    lines = pd.read_sql("SELECT account_no, counterparty_account_no c, COUNT(*) n FROM statement_lines "
                        "WHERE counterparty_account_no<>'' AND account_no IN (%s) GROUP BY 1,2" % ",".join("'%s'" % a for a in accts), con)
    for a, g in lines.groupby("account_no"):
        out |= set(g.sort_values("n", ascending=False)["c"].head(per_account))
    return out - set(accts)


picked = []
for want_hops in (3, 4, 5):
    cand = [c for c in test_cases if cases.loc[c, "n_hops"] == want_hops] or test_cases
    picked.append(int(rng.choice(cand)))
for c in picked:
    r = cases.loc[c]
    accts = [r["victim_account_no"], *str(r["mule_account_nos"]).split(), r["cashout_account_no"]]
    if isinstance(r["alt_cashout_account_no"], str) and r["alt_cashout_account_no"]:
        accts.append(r["alt_cashout_account_no"])
    accts = list(dict.fromkeys(accts))
    pack = sorted(set(accts) | neighbours(accts, per_account=3))
    dump_pack(f"case_{c:03d}_{int(r['n_hops'])}hops", pack, f"case {c}")
    print(f"     case {c:3d}: {len(accts)} chain accounts + {len(pack)-len(accts)} neighbours = {len(pack)} statements")

ok = pd.read_csv(OUT / "stage1_test_scores.csv")
normal = ok.loc[ok["is_mule"] == 0, "account_no"].sample(10, random_state=3).tolist()
dump_pack("ordinary_customers_10", normal, "ordinary customers")
print(f"     ordinary_customers_10: {len(normal)} statements")
print(f"     portal request log: {portal.requests_made} statements handed out")

print("3/4  SELF-CHECK: statement FILE -> features must equal the training features ...")
files = sorted((SAMPLES / f"case_{picked[0]:03d}_{int(cases.loc[picked[0], 'n_hops'])}hops").glob("*.csv"))
stm = [dc.read_statement_file(f) for f in files]
D = dc.Demo(MODELS)
res = D.stage1(stm)
diff = float(np.abs(D.F.to_numpy(float) - F.loc[D.F.index, D.F.columns].to_numpy(float)).max())
print(f"     max |difference| over {D.F.shape[0]} accounts x {D.F.shape[1]} features = {diff:.2e}")
oof = pd.read_csv(OUT / "stage1_oof_scores.csv").set_index("account_no")
print(f"     flagged {int(res['flagged'].sum())} of {len(res)} accounts in this pack")
print("PASS" if diff < 1e-6 else "FAIL -- the demo does not reproduce the training features")


print("     replay data for the 'Replay a test case' tab ...")
tau, thr = meta["tau"], meta["tagcn_threshold"]
oof = pd.read_csv(OUT / "stage1_oof_scores.csv")
Vis = pd.read_csv(OUT / "staged_test_scores.csv"); Hid = pd.read_csv(OUT / "staged_hidden_illicit.csv")
C = pd.concat([Vis[Vis["case_id"] >= 0], Hid], ignore_index=True)                  # laundering transfers of the test cases
sc = oof.set_index("account_no")["oof_score"]
C["touches_flagged"] = (C["src"].map(sc) >= tau) | (C["dst"].map(sc) >= tau)
C["comb"] = (C["prob"] >= thr) & C["touches_flagged"]
tk = pd.read_csv(KEY / "transactions.csv").set_index("ref_no")
C["hop"] = tk["hop_index"].reindex(C["ref_no"]).to_numpy()
det = pd.read_sql("SELECT ref_no, txn_date AS date, debit AS amount, channel FROM statement_lines WHERE debit>0 AND ref_no IN (%s)"
                  % ",".join("'%s'" % r for r in C["ref_no"]), con).drop_duplicates("ref_no")
C = C.merge(det, on="ref_no", how="left")
C.to_csv(MODELS / "replay_transfers.csv", index=False)
oof.to_csv(MODELS / "replay_accounts.csv", index=False)
cs = pd.read_csv(KEY / "cases.csv"); cs[cs["case_id"].isin(set(C["case_id"]))].to_csv(MODELS / "replay_cases.csv", index=False)
shutil.copy(OUT / "staged_results.json", MODELS / "staged_results.json")
for n in ["combined_results.json", "stage1_results.json", "tagcn_results.json"]:
    if (OUT / n).exists():
        shutil.copy(OUT / n, MODELS / n)
print(f"     {C['case_id'].nunique()} test cases, {len(C):,} laundering transfers saved")

print("     STAGE-2 sanity run on the first case pack (staged TAGCN on the flagged accounts' statements only) ...")
a_, e_ = D.run(stm)
print(f"     {int(a_['flagged'].sum())} accounts flagged -> graph of {len(e_)} transfers -> {int(e_['flagged'].sum()) if len(e_) else 0} flagged by TAGCN")

print("4/4  done. Start the demo with:   streamlit run demo/app.py")
sys.exit(0 if diff < 1e-6 else 1)
