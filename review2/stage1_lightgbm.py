"""
PART 1 -- LightGBM account screener (statement-only).

Reads each account's own statement -> ~86 features -> LightGBM -> risk score in [0,1].
Honest evaluation: accounts are split 70/15/15 (train / validation / test), stratified on mules.
The test accounts are never touched until the very end.

Run:   python review2/stage1_lightgbm.py        (about 1-2 minutes)
Writes review2_outputs/: stage1_model.txt, stage1_threshold.json, stage1_results.json,
                         stage1_features.pkl, stage1_oof_scores.csv, stage1_plots.png
"""
import json
import time

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split

from common import KEY, OUT, load_archive
from statement_features import account_features

SEED = 0
TARGET_RECALL = 0.95
t0 = time.time()

print("1/5  reading the bank archive ...")
lines, acct, hdr = load_archive()
print(f"     {len(lines):,} statement lines, {len(acct):,} accounts")

print("2/5  building features from each account's own statement ...")
F = account_features(lines, acct, hdr)
key = pd.read_csv(KEY / "accounts.csv").set_index("account_no").loc[F.index]
y = key["is_mule"].to_numpy()
mtype = key["mule_type"].to_numpy()
F.to_pickle(OUT / "stage1_features.pkl")
print(f"     {F.shape[1]} features x {len(F):,} accounts  |  mules: {y.sum():,} ({100*y.mean():.1f}%)  ({time.time()-t0:.0f}s)")

params = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_child_samples=20, feature_fraction=0.7,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, scale_pos_weight=(1 - y.mean()) / y.mean(),
              verbose=-1, seed=SEED)


def fit(Xa, ya, Xb, yb):
    return lgb.train(params, lgb.Dataset(Xa, ya), num_boost_round=2000, valid_sets=[lgb.Dataset(Xb, yb)],
                     callbacks=[lgb.early_stopping(60, verbose=False)])


print("3/5  training on 70% of accounts, tuning stopping point on 15%, testing on the last 15% ...")
idx = np.arange(len(F))
tr_all, te = train_test_split(idx, test_size=0.15, stratify=y, random_state=SEED)
tr, va = train_test_split(tr_all, test_size=0.15 / 0.85, stratify=y[tr_all], random_state=SEED)
model = fit(F.iloc[tr], y[tr], F.iloc[va], y[va])
p_va = model.predict(F.iloc[va], num_iteration=model.best_iteration)
p_te = model.predict(F.iloc[te], num_iteration=model.best_iteration)

# threshold tau: highest cut-off that still keeps >= 95% of mules on the VALIDATION accounts
cands = np.sort(np.unique(p_va))[::-1]
tau = float(cands[-1])
for c in cands:
    if ((p_va >= c) & (y[va] == 1)).sum() / y[va].sum() >= TARGET_RECALL:
        tau = float(c); break
pred = p_te >= tau
yt = y[te]
tp, fp = int((pred & (yt == 1)).sum()), int((pred & (yt == 0)).sum())
fn, tn = int((~pred & (yt == 1)).sum()), int((~pred & (yt == 0)).sum())
k = int(yt.sum())
order = np.argsort(-p_te)
res = dict(n_features=int(F.shape[1]), best_iteration=int(model.best_iteration), tau=tau, target_recall_on_validation=TARGET_RECALL,
           split=dict(train=int(len(tr)), validation=int(len(va)), test=int(len(te))),
           test=dict(n_accounts=int(len(te)), n_mules=k, roc_auc=float(roc_auc_score(yt, p_te)),
                     pr_auc=float(average_precision_score(yt, p_te)), precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
                     tp=tp, fp=fp, fn=fn, tn=tn, pct_flagged=float(pred.mean() * 100),
                     precision_at_k=float(yt[order[:k]].mean()),
                     recall_by_type={t: float(pred[mtype[te] == t].mean()) for t in ["complicit", "unwitting", "cashout_hub"] if (mtype[te] == t).any()}))
# context: how much does a single obvious signal tell us?
res["single_feature_auc"] = {c: float(roc_auc_score(y, F[c])) for c in ["kyc_risk", "account_age_days", "pass_through", "quick_turnover_big", "max_in"]}
print(json.dumps(res["test"], indent=2))

print("4/5  5-fold cross-fit so every account has an out-of-fold score (used when combining with Part 2) ...")
oof = np.zeros(len(F))
for f, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(F, y)):
    a2, v = train_test_split(a, test_size=0.15, stratify=y[a], random_state=SEED + f)
    m = fit(F.iloc[a2], y[a2], F.iloc[v], y[v])
    oof[b] = m.predict(F.iloc[b], num_iteration=m.best_iteration)
res["oof_roc_auc"] = float(roc_auc_score(y, oof))
print(f"     out-of-fold ROC-AUC over all accounts: {res['oof_roc_auc']:.4f}")

# explanation: mean |SHAP| on the test accounts (TreeSHAP built into LightGBM)
contrib = model.predict(F.iloc[te], pred_contrib=True, num_iteration=model.best_iteration)[:, :-1]
shap = pd.Series(np.abs(contrib).mean(0), index=F.columns).sort_values(ascending=False)
res["top_features_shap"] = {k_: float(v) for k_, v in shap.head(15).items()}

model.save_model(str(OUT / "stage1_model.txt"))
json.dump({"tau": tau}, open(OUT / "stage1_threshold.json", "w"))
json.dump(res, open(OUT / "stage1_results.json", "w"), indent=2)
pd.DataFrame({"account_no": F.index, "oof_score": oof, "is_mule": y}).to_csv(OUT / "stage1_oof_scores.csv", index=False)
pd.DataFrame({"account_no": F.index[te], "score": p_te, "is_mule": yt}).to_csv(OUT / "stage1_test_scores.csv", index=False)

print("5/5  plots ...")
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
fpr, tpr, _ = roc_curve(yt, p_te)
ax[0].plot(fpr, tpr, color="#C9A227", lw=2.4, label=f"LightGBM  AUC={res['test']['roc_auc']:.3f}")
ax[0].plot([0, 1], [0, 1], "k--", alpha=.4); ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate")
ax[0].set_title("ROC -- held-out test accounts"); ax[0].legend(loc="lower right")
pr, rc, _ = precision_recall_curve(yt, p_te)
ax[1].plot(rc, pr, color="#12203D", lw=2.4, label=f"PR-AUC={res['test']['pr_auc']:.3f}")
ax[1].axhline(yt.mean(), color="k", ls="--", alpha=.4, label=f"random = {yt.mean():.2f}")
ax[1].plot(res["test"]["recall"], res["test"]["precision"], "o", color="#B23A48", ms=9, label=f"chosen tau={tau:.2f}")
ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].set_title("Precision-Recall"); ax[1].legend()
top = shap.head(12)[::-1]
ax[2].barh(top.index, top.values, color="#12203D"); ax[2].set_title("What drives the score (mean |SHAP|)")
ax[2].tick_params(axis="y", labelsize=8)
fig.tight_layout(); fig.savefig(OUT / "stage1_plots.png", dpi=150)
print(f"\nDONE in {time.time()-t0:.0f}s.  Files are in review2_outputs/")
