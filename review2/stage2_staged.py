"""
STAGED variant of Part 2 -- TAGCN only ever sees what the bank would have handed over AFTER Stage 1:
  * statements of the accounts Stage 1 flagged (out-of-fold score >= tau)
  * so the graph = only transfers that appear on a flagged account's statement
  * counterparties that were NOT flagged are known only as an account number (no statement) -> zero ('average account') features
TAGCN is TRAINED and TESTED in that restricted world.  Transfers touching no flagged account are never scored (= predicted normal).

Run:  python review2/stage2_staged.py [--steps 3000] [--engine auto|torch|numpy]
Writes review2_outputs/staged_results.json, staged_test_scores.csv
"""
import argparse, json, time
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from common import OUT
from sampler import sample_batch_subgraph, GraphIndex
from tagcn_data import build_graph
from tagcn_engine import make_engine

ap = argparse.ArgumentParser(); ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--engine", default="auto", choices=["auto", "torch", "numpy"]); args = ap.parse_args()
K_HOPS, FANOUT, MAX_NODES, HALF, SEED = 3, 8, 1200, 24, 0
t0 = time.time()
G = build_graph(seed=SEED)
tau = json.load(open(OUT / "stage1_threshold.json"))["tau"]
oof = pd.read_csv(OUT / "stage1_oof_scores.csv").set_index("account_no")["oof_score"].reindex(G.accounts).to_numpy()
flag = oof >= tau
keep = flag[G.src] | flag[G.dst]                                  # transfers visible on a flagged account's statement
print(f"     Stage 1 flags {flag.mean()*100:.1f}% of accounts -> {keep.mean()*100:.1f}% of transfers visible; "
      f"illicit visible {int(G.y[keep].sum())}/{int(G.y.sum())}")
newid = -np.ones(len(keep), int); newid[keep] = np.arange(keep.sum())
S, D = G.src[keep], G.dst[keep]
nf = G.node_feats.copy(); nf[~flag] = 0.0                         # no statement -> 'average account'
ef = G.edge_feats[keep].copy(); y = G.y[keep]; case = G.case[keep]
# edge features 3 and 4 compare the amount with the account's usual in/out amount -> that needs the account's statement.
# For accounts Stage 1 did not flag we have no statement, so use the typical value (exactly what the demo does).
F_ = pd.read_pickle(OUT / "stage1_features.pkl").reindex(G.accounts)
mo = np.where(flag, F_["mean_out"].to_numpy(), F_["mean_out"].median()); mi = np.where(flag, F_["mean_in"].to_numpy(), F_["mean_in"].median())
la_ = np.log1p(G.amount[keep]); ef[:, 3] = la_ - np.log1p(mo[G.src[keep]]); ef[:, 4] = la_ - np.log1p(mi[G.dst[keep]])
gidx = GraphIndex(S, D, len(G.accounts))
rem = lambda a: newid[a][newid[a] >= 0]
tr_ill, tr_leg, tr_hard = rem(G.train_ill), rem(G.train_leg), rem(G.train_leg_hard)
va, te = rem(G.val_idx), rem(G.test_idx)
print(f"     train illicit {len(tr_ill)}, train ordinary {len(tr_leg)}, val {len(va)}, test {len(te)} ({int(y[te].sum())} illicit)")

eng = make_engine(args.engine, nf.shape[1], ef.shape[1], hidden=64, k_hops=K_HOPS, lr=0.01, seed=SEED)
def make_batch(rows, rng):
    ids, mps, mpd, _, ls, ld = sample_batch_subgraph(S[rows], D[rows], gidx, k_hops=K_HOPS, fanout=FANOUT, max_nodes=MAX_NODES, rng=rng)
    return dict(feats=nf[ids], mp_src=mps, mp_dst=mpd, n_local=len(ids), seed_src=ls, seed_dst=ld, edge_feats=ef[rows], labels=y[rows].astype(np.float32))
def score(rows, seed, chunk=150):
    rng = np.random.default_rng(seed)
    return np.concatenate([eng.predict(make_batch(rows[s:s + chunk], rng)) for s in range(0, len(rows), chunk)])
def metrics(p, yy, thr, extra_fn=0):
    pr = p >= thr; tp = int((pr & (yy == 1)).sum()); fp = int((pr & (yy == 0)).sum()); fn = int((~pr & (yy == 1)).sum()) + extra_fn
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(threshold=float(thr), precision=P, recall=R, f1=2 * P * R / max(P + R, 1e-12), tp=tp, fp=fp, fn=fn, alerts=tp + fp)

rng = np.random.default_rng(SEED + 1)
mon = np.concatenate([va[y[va] == 1], rng.choice(va[y[va] == 0], min(1500, (y[va] == 0).sum()), replace=False)])
best = (-1, None, 0)
for step in range(1, args.steps + 1):
    rows = np.concatenate([rng.choice(tr_ill, HALF, replace=False), rng.choice(tr_hard, HALF // 2, replace=False), rng.choice(tr_leg, HALF // 2, replace=False)])
    eng.set_lr(0.01 * (1 - 0.9 * step / args.steps)); loss = eng.train_step(make_batch(rows, rng))
    if step % 250 == 0 or step == args.steps:
        p = score(mon, 5); pr = average_precision_score(y[mon], p)
        if pr > best[0]: best = (pr, eng.snapshot(), step)
        print(f"     step {step:5d} loss={loss:.4f} val AUC={roc_auc_score(y[mon], p):.4f} PR-AUC={pr:.3f} ({time.time()-t0:.0f}s)", flush=True)
eng.restore(best[1]); print(f"     best checkpoint: step {best[2]}")
pv = score(va, 7); cands = np.unique(np.round(pv, 3))
thr = float(cands[int(np.argmax([metrics(pv, y[va], c)["f1"] for c in cands]))])
pt = score(te, 999)
lost = int(G.y[G.test_idx].sum() - y[te].sum())                   # illicit transfers Stage 1 never exposed -> missed
n_te_all = len(G.test_idx)
m = metrics(pt, y[te], thr, extra_fn=lost)
m.update(roc_auc_visible=float(roc_auc_score(y[te], pt)), pr_auc_visible=float(average_precision_score(y[te], pt)),
         test_transfers_scored=int(len(te)), test_transfers_total=int(n_te_all), illicit_lost_at_stage1=lost,
         tn=int(n_te_all - m["tp"] - m["fp"] - m["fn"]))
res = dict(engine=eng.name, steps=args.steps, best_step=int(best[2]), staged=m)
json.dump(res, open(OUT / "staged_results.json", "w"), indent=2); print(json.dumps(res, indent=2))
np.savez(OUT / "staged_weights.npz", **eng.weights()); json.dump({"threshold": thr}, open(OUT / "staged_threshold.json", "w"))
pd.DataFrame(dict(ref_no=G.ref_no[keep][te], src=G.accounts[S[te]], dst=G.accounts[D[te]], case_id=case[te], y=y[te], prob=pt)).to_csv(OUT / "staged_test_scores.csv", index=False)
# the illicit test transfers Stage 1 never exposed (needed by the demo's replay): saved so the replay can show them as 'missed'
hid = G.test_idx[~keep[G.test_idx]]; hid = hid[G.y[hid] == 1]
pd.DataFrame(dict(ref_no=G.ref_no[hid], src=G.accounts[G.src[hid]], dst=G.accounts[G.dst[hid]], case_id=G.case[hid], y=1, prob=0.0)).to_csv(OUT / "staged_hidden_illicit.csv", index=False)
print(f"DONE {time.time()-t0:.0f}s")
