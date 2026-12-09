"""
PART 2 -- TAGCN transaction classifier (graph neural network, statements only).

For a transfer u -> v, TAGCN looks at the money-flow neighbourhood (3 hops, both directions) around u and v,
mixes the neighbours' statement features, and outputs P(this transfer is part of a laundering chain).

Run:   python review2/stage2_tagcn.py                (PyTorch if installed, otherwise the numpy engine)
       python review2/stage2_tagcn.py --steps 1500   (quicker)
Writes review2_outputs/: tagcn_weights.npz, tagcn_results.json, tagcn_threshold.json,
                         tagcn_test_scores.csv, tagcn_val_scores.csv, tagcn_plots.png
"""
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from common import OUT
from sampler import sample_batch_subgraph
from tagcn_data import build_graph
from tagcn_engine import make_engine

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--engine", default="auto", choices=["auto", "torch", "numpy"])
args = ap.parse_args()
K_HOPS, FANOUT, MAX_NODES, HALF = 3, 8, 1200, 24
SEED = 0
t0 = time.time()

print("1/6  building the transaction graph from the statements ...")
G = build_graph(seed=SEED)
eng = make_engine(args.engine, G.node_feats.shape[1], G.edge_feats.shape[1], hidden=64, k_hops=K_HOPS, lr=0.01, seed=SEED)
print(f"     engine: {eng.name} | node features {G.node_feats.shape[1]} | edge features {G.edge_feats.shape[1]}")


def make_batch(rows, rng):
    ids, mps, mpd, _, ls, ld = sample_batch_subgraph(G.src[rows], G.dst[rows], G.gindex, k_hops=K_HOPS, fanout=FANOUT,
                                                    max_nodes=MAX_NODES, rng=rng)
    return dict(feats=G.node_feats[ids], mp_src=mps, mp_dst=mpd, n_local=len(ids), seed_src=ls, seed_dst=ld,
                edge_feats=G.edge_feats[rows], labels=G.y[rows].astype(np.float32))


def score(rows, seed, chunk=150):
    rng = np.random.default_rng(seed)
    return np.concatenate([eng.predict(make_batch(rows[s:s + chunk], rng)) for s in range(0, len(rows), chunk)])


def metrics(p, y, thr=0.5):
    pred = p >= thr
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(threshold=float(thr), precision=P, recall=R, f1=2 * P * R / max(P + R, 1e-12), tp=tp, fp=fp, fn=fn, tn=tn,
                roc_auc=float(roc_auc_score(y, p)), pr_auc=float(average_precision_score(y, p)))


print(f"2/6  training {args.steps} steps (each step = 24 illicit + 24 ordinary transfers, half of them 'hard' ones, with their 3-hop neighbourhoods) ...")
rng = np.random.default_rng(SEED + 1)
mon = np.concatenate([G.val_idx[G.y[G.val_idx] == 1],
                      rng.choice(G.val_idx[G.y[G.val_idx] == 0], 1500, replace=False)])
hist = dict(step=[], loss=[], val_auc=[], val_prauc=[])
best = (-1, None, 0)
for step in range(1, args.steps + 1):
    rows = np.concatenate([rng.choice(G.train_ill, HALF, replace=False),
                           rng.choice(G.train_leg_hard, HALF // 2, replace=False),     # hard negatives: ordinary transfers of mule accounts
                           rng.choice(G.train_leg, HALF // 2, replace=False)])
    eng.set_lr(0.01 * (1 - 0.9 * step / args.steps))                   # learning rate decays 0.01 -> 0.001
    loss = eng.train_step(make_batch(rows, rng))
    if step % 250 == 0 or step == args.steps:
        p = score(mon, 5)
        hist["step"].append(step); hist["loss"].append(loss)
        hist["val_auc"].append(float(roc_auc_score(G.y[mon], p))); hist["val_prauc"].append(float(average_precision_score(G.y[mon], p)))
        if hist["val_prauc"][-1] > best[0]:
            best = (hist["val_prauc"][-1], eng.snapshot(), step)             # keep the best checkpoint (chosen on validation only)
        print(f"     step {step:5d}  loss={loss:.4f}  val AUC={hist['val_auc'][-1]:.4f}  val PR-AUC={hist['val_prauc'][-1]:.3f}  ({time.time()-t0:.0f}s)")

eng.restore(best[1])
print(f"     using the checkpoint from step {best[2]} (best validation PR-AUC)")
print("3/6  scoring ALL validation transfers (to choose the operating threshold) ...")
pv = score(G.val_idx, 7); yv = G.y[G.val_idx]
cands = np.unique(np.round(pv, 3))
f1s = [metrics(pv, yv, c)["f1"] for c in cands]
thr = float(cands[int(np.argmax(f1s))])
print(f"     threshold that maximises F1 on validation: {thr:.3f}")

print("4/6  scoring the held-out TEST transfers (test cases never used for training) ...")
pt = score(G.test_idx, 999); yt = G.y[G.test_idx]
res = dict(engine=eng.name, steps=args.steps, best_step=int(best[2]), graph=dict(accounts=int(len(G.accounts)), transfers=int(len(G.src)), illicit=int(G.y.sum())),
           split=dict(train_illicit=int(len(G.train_ill)), train_ordinary=int(len(G.train_leg)), validation=int(len(G.val_idx)),
                      test=int(len(G.test_idx)), test_illicit=int(yt.sum())),
           test_at_0_5=metrics(pt, yt, 0.5), test_at_tuned_threshold=metrics(pt, yt, thr), tuned_threshold=thr,
           n_params=int(sum(v.size for v in eng.weights().values())))
print(json.dumps({k: res[k] for k in ["test_at_0_5", "test_at_tuned_threshold"]}, indent=2))

print("5/6  saving the TAGCN results ...")
np.savez(OUT / "tagcn_weights.npz", **eng.weights())
json.dump({"threshold": thr}, open(OUT / "tagcn_threshold.json", "w"))
json.dump(res, open(OUT / "tagcn_results.json", "w"), indent=2)
pd.DataFrame(dict(ref_no=G.ref_no[G.test_idx], src=G.accounts[G.src[G.test_idx]], dst=G.accounts[G.dst[G.test_idx]],
                  case_id=G.case[G.test_idx], y=yt, prob=pt)).to_csv(OUT / "tagcn_test_scores.csv", index=False)
pd.DataFrame(dict(ref_no=G.ref_no[G.val_idx], y=yv, prob=pv)).to_csv(OUT / "tagcn_val_scores.csv", index=False)


print("6/6  a fair comparison: LightGBM on the same transfers WITHOUT the graph neighbourhood (runs as a separate process) ...")
import subprocess, sys
from pathlib import Path
rc = subprocess.run([sys.executable, str(Path(__file__).with_name("stage2_baseline.py"))]).returncode
bt = np.full(len(yt), np.nan)
if rc == 0:
    res = json.load(open(OUT / "tagcn_results.json"))
    bt = pd.read_csv(OUT / "tagcn_test_scores.csv")["baseline_prob"].to_numpy()
    print("     no-graph LightGBM :", {k: round(v, 3) for k, v in res["baseline_edge_lightgbm_no_graph"]["tuned"].items() if k in ("precision", "recall", "f1", "roc_auc", "pr_auc")})
    print("     TAGCN (graph)     :", {k: round(v, 3) for k, v in res["test_at_tuned_threshold"].items() if k in ("precision", "recall", "f1", "roc_auc", "pr_auc")})
else:
    print("     (comparison skipped -- the TAGCN results above are already saved)")
    res["baseline_edge_lightgbm_no_graph"] = dict(tuned=dict(roc_auc=float("nan")))

fig, ax = plt.subplots(1, 4, figsize=(19, 4.2))
ax[0].plot(hist["step"], hist["loss"], color="#B23A48", label="training loss")
ax[0].set_xlabel("training step"); ax[0].set_ylabel("loss"); ax2 = ax[0].twinx()
ax2.plot(hist["step"], hist["val_auc"], color="#12203D", label="validation AUC"); ax2.set_ylabel("validation AUC")
ax[0].set_title("Training")
for p_, c_, l_ in [(pt, "#1F7A5C", f"TAGCN AUC={res['test_at_tuned_threshold']['roc_auc']:.3f}"),
                   (bt, "#9AA3B2", f"no-graph LightGBM AUC={res['baseline_edge_lightgbm_no_graph']['tuned']['roc_auc']:.3f}")]:
    if np.isnan(p_).any():
        continue
    f_, t_, _ = roc_curve(yt, p_); ax[1].plot(f_, t_, color=c_, lw=2.2, label=l_)
    pr_, rc_, _ = precision_recall_curve(yt, p_); ax[2].plot(rc_, pr_, color=c_, lw=2.2)
ax[1].plot([0, 1], [0, 1], "k--", alpha=.4); ax[1].set_xlabel("false positive rate"); ax[1].set_ylabel("true positive rate")
ax[1].set_title("ROC -- held-out test cases"); ax[1].legend(loc="lower right", fontsize=8)
ax[2].set_xlabel("recall"); ax[2].set_ylabel("precision"); ax[2].set_title(f"Precision-Recall (illicit = {100*yt.mean():.1f}% of test)")
m = res["test_at_tuned_threshold"]; cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
ax[3].imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax[3].text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
ax[3].set_xticks([0, 1]); ax[3].set_xticklabels(["ordinary", "illicit"]); ax[3].set_yticks([0, 1]); ax[3].set_yticklabels(["ordinary", "illicit"])
ax[3].set_xlabel("predicted"); ax[3].set_ylabel("actual"); ax[3].set_title(f"Test confusion (P={m['precision']:.2f}, R={m['recall']:.2f})")
fig.tight_layout(); fig.savefig(OUT / "tagcn_plots.png", dpi=150)
print(f"\nDONE in {time.time()-t0:.0f}s. Files are in review2_outputs/")
