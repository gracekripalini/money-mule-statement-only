"""
PART 4 -- the two stages working together, on the held-out TEST laundering cases.

  Stage 1 (LightGBM) screens ACCOUNTS from their own statements.
  Stage 2 (TAGCN) then judges only the TRANSFERS that touch a flagged account.
  A transfer is reported as laundering when:   TAGCN probability >= its threshold   AND   it touches a flagged account.

Fairness: every account score is an OUT-OF-FOLD score (the model that scored an account never saw that account's label),
the thresholds (tau for accounts, TAGCN threshold for transfers) were fixed on validation data BEFORE this step,
and the transfers are the same held-out test transfers as in Part 2. Nothing is re-tuned here.

Run:  python review2/stage3_combined.py        (needs Part 1 and Part 2 outputs; takes seconds)
Writes review2_outputs/combined_results.json, combined_test_scores.csv, combined_plots.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import KEY, OUT

tau = json.load(open(OUT / "stage1_threshold.json"))["tau"]
res2 = json.load(open(OUT / "tagcn_results.json"))
thr = res2["tuned_threshold"]
base_thr = res2.get("baseline_edge_lightgbm_no_graph", {}).get("tuned", {}).get("threshold")

oof = pd.read_csv(OUT / "stage1_oof_scores.csv").set_index("account_no")["oof_score"]
T = pd.read_csv(OUT / "tagcn_test_scores.csv")
T["touches_flagged"] = (T["src"].map(oof) >= tau) | (T["dst"].map(oof) >= tau)
y = T["y"].to_numpy()


def m(pred):
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(precision=P, recall=R, f1=2 * P * R / max(P + R, 1e-12), tp=tp, fp=fp, fn=fn, tn=tn, alerts=tp + fp)


tf = T["touches_flagged"].to_numpy()
tg = (T["prob"] >= thr).to_numpy()
systems = {"Stage 1 only (any transfer of a flagged account)": m(tf),
           "Stage 2 only (TAGCN on all transfers)": m(tg),
           "Stage 1 + Stage 2 (this project)": m(tg & tf)}
if "baseline_prob" in T and base_thr is not None:
    bg = (T["baseline_prob"] >= base_thr).to_numpy()
    systems["Stage 1 + no-graph LightGBM (comparison)"] = m(bg & tf)

# did the screening step throw away any real laundering transfers before TAGCN even saw them?
lost = int(((y == 1) & ~tf).sum())

# case-level: is the WHOLE laundering chain (every hop) caught?
tk = pd.read_csv(KEY / "transactions.csv").set_index("ref_no")
T["hop"] = tk["hop_index"].reindex(T["ref_no"]).to_numpy()
T["comb"] = tg & tf
cases = T[T["case_id"] >= 0].groupby("case_id").agg(n_hops=("y", "size"), caught=("comb", "sum"), caught_s2=("prob", lambda s: int((s >= thr).sum())))
chain = dict(n_cases=int(len(cases)),
             any_hop_caught=int((cases["caught"] > 0).sum()),
             every_hop_caught=int((cases["caught"] == cases["n_hops"]).sum()),
             at_least_80pct_hops=int((cases["caught"] >= 0.8 * cases["n_hops"]).sum()))

out = dict(tau=tau, tagcn_threshold=thr, n_test_transfers=int(len(T)), n_test_illicit=int(y.sum()),
           accounts_flagged_by_stage1_pct=float((oof >= tau).mean() * 100),
           transfers_forwarded_to_stage2_pct=float(tf.mean() * 100),
           real_laundering_transfers_lost_at_stage1=lost, systems=systems, chains=chain)
json.dump(out, open(OUT / "combined_results.json", "w"), indent=2)
T.to_csv(OUT / "combined_test_scores.csv", index=False)

print(f"Stage 1 flags {out['accounts_flagged_by_stage1_pct']:.1f}% of accounts -> {out['transfers_forwarded_to_stage2_pct']:.1f}% of test transfers go on to Stage 2")
print(f"Real laundering transfers that never reached Stage 2 (neither end flagged): {lost} of {int(y.sum())}\n")
print(f"{'system':52s} {'precision':>9s} {'recall':>7s} {'F1':>6s} {'alerts':>7s} {'false alarms':>12s}")
for k, v in systems.items():
    print(f"{k:52s} {v['precision']:9.3f} {v['recall']:7.3f} {v['f1']:6.3f} {v['alerts']:7d} {v['fp']:12d}")
print(f"\nLaundering cases in the test set: {chain['n_cases']} | at least one hop caught: {chain['any_hop_caught']} | "
      f"80%+ of hops caught: {chain['at_least_80pct_hops']} | every hop caught: {chain['every_hop_caught']}")

# ------------------------------------------------------------------ plot
NAVY, GOLD, GREEN, GREY, RED = "#12203D", "#C9A227", "#1F7A5C", "#9AA3B2", "#B23A48"
names = list(systems)
short = ["Stage 1\nonly", "Stage 2\nonly", "Stage 1 + 2", "Stage 1 + no-graph\nLightGBM"][:len(names)]
cols = [GREY, GOLD, GREEN, "#D5D9E0"][:len(names)]
fig, ax = plt.subplots(1, 3, figsize=(16, 4.4), gridspec_kw=dict(width_ratios=[1.5, 1, 1]))
x = np.arange(3); w = 0.8 / len(names)
for i, (k, v) in enumerate(systems.items()):
    vals = [v["precision"], v["recall"], v["f1"]]
    b = ax[0].bar(x + (i - (len(names) - 1) / 2) * w, vals, w * 0.9, color=cols[i], label=short[i].replace("\n", " "))
    for r, val in zip(b, vals):
        ax[0].text(r.get_x() + r.get_width() / 2, val + 0.01, f"{val:.2f}", ha="center", fontsize=7.5, color=NAVY)
ax[0].set_xticks(x); ax[0].set_xticklabels(["precision", "recall", "F1"]); ax[0].set_ylim(0, 1.12)
ax[0].set_title("Held-out test transfers"); ax[0].legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
fa = [v["fp"] for v in systems.values()]
ax[1].bar(range(len(names)), fa, color=cols, width=0.65)
for i, v in enumerate(fa):
    ax[1].text(i, v + max(fa) * 0.01, f"{v:,}", ha="center", fontsize=8, color=NAVY)
ax[1].set_xticks(range(len(names))); ax[1].set_xticklabels(short, fontsize=7.5); ax[1].set_title("False alarms (ordinary transfers flagged)")
nt = len(T); nf = int(tf.sum()); ng = int((tg & tf).sum())
ax[2].barh([2, 1, 0], [nt, nf, ng], color=[GREY, GOLD, GREEN], height=0.55)
for yy, v, lab in [(2, nt, "all test transfers"), (1, nf, "touch a flagged account (go to Stage 2)"), (0, ng, "flagged as laundering")]:
    ax[2].text(v * 1.02, yy, f"{v:,}  {lab}", va="center", fontsize=8, color=NAVY)
ax[2].set_xscale("log"); ax[2].set_xlim(1, nt * 40); ax[2].set_yticks([]); ax[2].set_xticks([]); ax[2].set_xlabel("(bar length on a log scale)", fontsize=8); ax[2].set_title("How the stages narrow things down")
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "combined_plots.png", dpi=150)
print("\nWrote review2_outputs/combined_results.json, combined_test_scores.csv, combined_plots.png")
