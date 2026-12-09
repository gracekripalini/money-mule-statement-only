"""
tagcn_data.py -- builds the transaction graph for Part 2 from STATEMENTS only.

  nodes  = accounts; node features = the 86 statement features of Part 1 (each from that account's own statement)
  edges  = transfers, rebuilt by pairing the two sides of each transfer through the shared reference number
           (here: the debit line of the sender's statement, which names the counterparty account)
  labels = answer key (used ONLY to train and to grade)

Split (honest): the 600 laundering CASES are split 70/15/15 into train / validation / test cases.
Illicit transfers go with their case; ordinary transfers are split at random 70/15/15.
No test case is ever used as a training label.

Assumption stated for the review: the sampler looks up to 3 hops around a transfer, i.e. it assumes the
statements of accounts within 3 hops have been collected. Part 3 (Bidirectional BFS) is what will actually
request them one by one, with a request budget.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from common import KEY, OUT, load_archive
from sampler import GraphIndex

CHANNELS = ["UPI", "IMPS", "NEFT", "RTGS", "POS", "ECS"]
STRUCT_LIMIT = 50_000.0


@dataclass
class Graph:
    accounts: pd.Index
    node_feats: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    edge_feats: np.ndarray
    y: np.ndarray
    case: np.ndarray
    ref_no: np.ndarray
    day: np.ndarray
    amount: np.ndarray
    channel: np.ndarray
    train_ill: np.ndarray
    train_leg: np.ndarray
    train_leg_hard: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    gindex: GraphIndex
    edge_feat_names: list


def build_graph(seed=0, verbose=True):
    pkl = OUT / "stage1_features.pkl"
    if not pkl.exists():
        raise SystemExit("Run Part 1 first:  python review2/stage1_lightgbm.py   (it creates stage1_features.pkl)")
    F = pd.read_pickle(pkl)
    lines, acct, hdr = load_archive()
    idx = {a: i for i, a in enumerate(F.index)}

    d = lines[(lines["debit"] > 0) & (lines["counterparty_account_no"].fillna("") != "")]
    src = d["account_no"].map(idx).to_numpy()
    dst = d["counterparty_account_no"].map(idx).to_numpy()
    amount = d["debit"].to_numpy()
    day = (pd.to_datetime(d["txn_date"]) - pd.Timestamp("2025-01-01")).dt.days.to_numpy()
    chan = d["channel"].to_numpy()
    ref = d["ref_no"].to_numpy()
    order = np.argsort(day, kind="stable")                         # edges in time order
    src, dst, amount, day, chan, ref = src[order], dst[order], amount[order], day[order], chan[order], ref[order]

    tk = pd.read_csv(KEY / "transactions.csv").set_index("ref_no")
    y = tk["is_illicit"].reindex(ref).fillna(0).to_numpy().astype(int)
    case = tk["case_id"].reindex(ref).fillna(-1).to_numpy().astype(int)
    if verbose:
        print(f"     graph: {len(F):,} accounts, {len(src):,} transfers, {y.sum():,} illicit ({100*y.mean():.2f}%)")

    # ---- node features: signed log + standardise (no labels involved)
    X = F.to_numpy(float)
    X = np.sign(X) * np.log1p(np.abs(X))
    node_feats = ((X - X.mean(0)) / (X.std(0) + 1e-6)).astype(np.float32)

    # ---- edge features (all visible on the two statements)
    la = np.log1p(amount)
    mo, mi = F["mean_out"].to_numpy(), F["mean_in"].to_numpy()
    bank = np.array([a[:4] for a in F.index])
    ef = np.column_stack([
        (la - la.mean()) / (la.std() + 1e-6),                         # how big (log, standardised)
        (bank[src] != bank[dst]).astype(float),                       # cross-bank
        ((amount >= 0.9 * STRUCT_LIMIT) & (amount < STRUCT_LIMIT)).astype(float),   # just under the reporting limit
        la - np.log1p(mo[src]),                                       # size relative to the sender's usual outgoing
        la - np.log1p(mi[dst]),                                       # size relative to the receiver's usual incoming
        *[(chan == c).astype(float) for c in CHANNELS]]).astype(np.float32)
    names = ["log_amount_z", "cross_bank", "just_under_limit", "rel_to_sender_out", "rel_to_receiver_in"] + [f"ch_{c}" for c in CHANNELS]

    # ---- split by case
    rng = np.random.default_rng(seed)
    cases = rng.permutation(np.unique(case[case >= 0]))
    n = len(cases)
    c_tr, c_va, c_te = cases[: int(.7 * n)], cases[int(.7 * n): int(.85 * n)], cases[int(.85 * n):]
    part = np.full(len(y), -1)
    for p, cs in enumerate([c_tr, c_va, c_te]):
        part[np.isin(case, cs)] = p
    leg = np.where(case < 0)[0]
    part[leg] = rng.choice(3, size=len(leg), p=[.70, .15, .15])
    tr, va, te = (np.where(part == p)[0] for p in range(3))
    train_ill = tr[y[tr] == 1]; train_leg = tr[y[tr] == 0]
    # hard negatives: ordinary transfers that touch an account used in a TRAINING laundering chain (only training labels used)
    bad = np.zeros(len(F), bool); bad[src[train_ill]] = True; bad[dst[train_ill]] = True
    train_leg_hard = train_leg[bad[src[train_leg]] | bad[dst[train_leg]]]
    if verbose:
        print(f"     cases: {len(c_tr)} train / {len(c_va)} validation / {len(c_te)} test  |  "
              f"test transfers: {len(te):,} ({y[te].sum()} illicit, {100*y[te].mean():.2f}%)")
    return Graph(F.index, node_feats, src, dst, ef, y, case, ref, day, amount, chan,
                 train_ill, train_leg, train_leg_hard, va, te, GraphIndex(src, dst, len(F)), names)
