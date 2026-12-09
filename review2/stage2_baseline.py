"""
Comparison model for Part 2 (runs in its own process so LightGBM and PyTorch never share a process on macOS).
LightGBM on the SAME transfers, using the same edge features and the two endpoint accounts' own statement features,
but with NO graph neighbourhood. If TAGCN is worth using, it should beat or at least match this.
"""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from common import OUT
from tagcn_data import build_graph

SEED = 0
G = build_graph(seed=SEED, verbose=False)
yv, yt = G.y[G.val_idx], G.y[G.test_idx]


def metrics(p, y, thr):
    pred = p >= thr
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(threshold=float(thr), precision=P, recall=R, f1=2 * P * R / max(P + R, 1e-12), tp=tp, fp=fp, fn=fn, tn=tn,
                roc_auc=float(roc_auc_score(y, p)), pr_auc=float(average_precision_score(y, p)))


def edge_X(rows):
    return np.hstack([G.edge_feats[rows], G.node_feats[G.src[rows]], G.node_feats[G.dst[rows]]])


rows = np.concatenate([G.train_ill, G.train_leg])
b = lgb.train(dict(objective="binary", learning_rate=0.05, num_leaves=31, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
                   scale_pos_weight=len(G.train_leg) / len(G.train_ill), verbose=-1, seed=SEED),
              lgb.Dataset(edge_X(rows), G.y[rows]), 600, valid_sets=[lgb.Dataset(edge_X(G.val_idx), yv)],
              callbacks=[lgb.early_stopping(40, verbose=False)])
bv, bt = b.predict(edge_X(G.val_idx), num_iteration=b.best_iteration), b.predict(edge_X(G.test_idx), num_iteration=b.best_iteration)
cands = np.unique(np.round(bv, 3))
thr = float(cands[int(np.argmax([metrics(bv, yv, c)["f1"] for c in cands]))])
res = json.load(open(OUT / "tagcn_results.json"))
res["baseline_edge_lightgbm_no_graph"] = dict(tuned=metrics(bt, yt, thr), tuned_threshold=thr)
json.dump(res, open(OUT / "tagcn_results.json", "w"), indent=2)
ts = pd.read_csv(OUT / "tagcn_test_scores.csv")
ts["baseline_prob"] = bt
ts.to_csv(OUT / "tagcn_test_scores.csv", index=False)
