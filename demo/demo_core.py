"""
demo_core.py -- everything the demo does, with NO screen code, so it can be tested on its own.

Input  : bank statement files (CSV) -- one file per account, the way a netbanking/portal export looks.
Stage 1: each statement -> 86 behaviour features (statement_features.account_features, the SAME code used in training)
         -> LightGBM risk score -> flagged if score >= tau.  SHAP-style contributions explain the score.
Stage 2 (STAGED): only the statements of the accounts Stage 1 flagged are used.  Their transfers are stitched into a money-flow
         graph (matched through reference numbers); a counterparty that was not flagged has no statement here, so it counts as an
         'average account'.  TAGCN -- trained in exactly this restricted world -- scores each of those transfers.
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "review2"))
from statement_features import account_features, PERIOD_START          # noqa: E402  (the training code, reused as is)

MODELS = HERE / "models"
CHANNELS = ["UPI", "IMPS", "NEFT", "RTGS", "POS", "ECS"]
STRUCT_LIMIT = 50_000.0
LINE_COLS = ["txn_date", "narration", "ref_no", "debit", "credit", "balance", "counterparty_account_no", "channel"]
HEADER_KEYS = {"Account No.": "account_no", "Account Holder": "holder", "Bank": "bank", "Account Type": "account_type",
               "Account Opened": "opened_date", "Statement Period": "period", "Opening Balance": "opening_balance",
               "KYC Risk Rating": "kyc_risk_score"}


# ----------------------------------------------------------------------------------------------- statement files
def write_statement_file(df, meta, path):
    """Write one statement the way the portal hands it over (header block, blank line, table)."""
    with open(path, "w") as f:
        f.write(f"Account Holder: {meta['holder']}\nAccount No.: {meta['account_no']}\nBank: {meta['bank']}\n"
                f"Account Type: {str(meta['account_type']).title()}\nAccount Opened: {meta['opened_date']}\n"
                f"Statement Period: {meta['period']}\nOpening Balance: {meta['opening_balance']:.2f}\n"
                f"KYC Risk Rating: {meta['kyc_risk_score']:.4f}\n\n")
    df.to_csv(path, mode="a", index=False)


def read_statement_file(file):
    """file = path or an uploaded file object.  Returns (lines DataFrame, meta dict)."""
    if hasattr(file, "getvalue"):                      # an uploaded file from the screen
        text = file.getvalue().decode("utf-8", "replace")
    else:
        text = Path(file).read_text()
    rows = text.splitlines()
    meta, skip = {}, None
    for i, ln in enumerate(rows):
        if ln.strip() == "":
            skip = i + 1
            break
        k, _, v = ln.partition(":")
        if k.strip() in HEADER_KEYS:
            meta[HEADER_KEYS[k.strip()]] = v.strip()
    if skip is None or "account_no" not in meta:
        raise ValueError("This does not look like a statement file (no header block with 'Account No.').")
    from io import StringIO
    df = pd.read_csv(StringIO("\n".join(rows[skip:])), keep_default_na=False)
    df = df.rename(columns={"Txn Date": "txn_date", "Description": "narration", "Ref No.": "ref_no", "Debit": "debit",
                            "Credit": "credit", "Balance": "balance", "Counterparty A/c": "counterparty_account_no",
                            "Channel": "channel"})
    missing = [c for c in LINE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Statement table is missing columns: {missing}")
    df = df[LINE_COLS].copy()
    for c in ["debit", "credit", "balance"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    df["counterparty_account_no"] = df["counterparty_account_no"].astype(str).replace({"nan": ""})
    meta["opening_balance"] = float(meta.get("opening_balance", df["balance"].iloc[0]))
    meta["kyc_risk_score"] = float(meta["kyc_risk_score"]) if "kyc_risk_score" in meta else np.nan
    return df, meta


# --------------------------------------------------------------------------------------------------- the engine
class Demo:
    def __init__(self, models=MODELS):
        self.meta = json.load(open(Path(models) / "demo_meta.json"))
        self.model = lgb.Booster(model_file=str(Path(models) / "stage1_model.txt"))
        self.tau = self.meta["tau"]
        self.cols = self.meta["feature_names"]
        self.W = dict(np.load(Path(models) / "tagcn_weights.npz"))
        self.K = len([k for k in self.W if k.startswith("in") and k.endswith("_W")])
        self.nmu, self.nsd = np.array(self.meta["node_mu"]), np.array(self.meta["node_sd"])

    # ---------------------------------------------------------------- Stage 1
    def stage1(self, statements):
        """statements = list of (lines, meta).  Returns features, scores, flags, contributions (one row per account)."""
        L = []
        for df, m in statements:
            d = df.copy(); d.insert(0, "account_no", m["account_no"]); L.append(d)
        lines = pd.concat(L, ignore_index=True)
        acct = pd.DataFrame({m["account_no"]: dict(
            account_type=m["account_type"].lower(), opened_date=m["opened_date"],
            kyc_risk_score=(m["kyc_risk_score"] if not np.isnan(m["kyc_risk_score"]) else self.meta["kyc_median"]))
            for _, m in statements}).T
        hdr = pd.DataFrame({m["account_no"]: dict(opening_balance=m["opening_balance"]) for _, m in statements}).T
        acct["kyc_risk_score"] = acct["kyc_risk_score"].astype(float); hdr["opening_balance"] = hdr["opening_balance"].astype(float)
        F = account_features(lines, acct, hdr)[self.cols].astype(float)
        score = self.model.predict(F)
        contrib = self.model.predict(F, pred_contrib=True)
        self.F = F
        out = pd.DataFrame({"account_no": F.index, "score": score, "flagged": score >= self.tau}).set_index("account_no")
        out["holder"] = {m["account_no"]: m["holder"] for _, m in statements}
        out["bank"] = {m["account_no"]: m["bank"] for _, m in statements}
        out["n_lines"] = F["n_lines"].astype(int)
        self.contrib = pd.DataFrame(contrib[:, :-1], index=F.index, columns=self.cols)
        self.lines = lines
        self.acc = out
        return out

    def top_reasons(self, account_no, n=6):
        c = self.contrib.loc[account_no]
        top = c.reindex(c.abs().sort_values(ascending=False).index)[:n]
        return pd.DataFrame({"feature": top.index, "value": self.F.loc[account_no, top.index].to_numpy(),
                             "pushes": np.where(top.to_numpy() > 0, "towards mule", "towards normal"),
                             "strength": top.to_numpy()})

    # ---------------------------------------------------------------- the graph
    def build_graph(self, visible=None):
        """Transfers rebuilt from the statements: a debit line gives (me -> counterparty), a credit line gives
        (counterparty -> me).  Both sides of a transfer share the reference number, so each transfer appears once.
        visible = accounts whose statements Stage 2 may use (the ones Stage 1 flagged); None = all uploaded statements."""
        self.Fv = self.F if visible is None else self.F.loc[[a for a in self.F.index if a in visible]]
        Lh = self.lines if visible is None else self.lines[self.lines["account_no"].isin(set(self.Fv.index))]
        d = Lh[(Lh["debit"] > 0) & (Lh["counterparty_account_no"] != "")]
        c = Lh[(Lh["credit"] > 0) & (Lh["counterparty_account_no"] != "")]
        e = pd.concat([
            pd.DataFrame(dict(src=d["account_no"], dst=d["counterparty_account_no"], amount=d["debit"], date=d["txn_date"],
                              channel=d["channel"], ref_no=d["ref_no"], narration=d["narration"])),
            pd.DataFrame(dict(src=c["counterparty_account_no"], dst=c["account_no"], amount=c["credit"], date=c["txn_date"],
                              channel=c["channel"], ref_no=c["ref_no"], narration=c["narration"]))], ignore_index=True)
        e = e.drop_duplicates(["ref_no", "src", "dst"]).reset_index(drop=True)
        if len(e) == 0:
            self.edges, self.nodes, self.n_known = e.assign(day=[]), [], 0
            self.src = self.dst = np.zeros(0, int)
            return self.edges
        e["day"] = (pd.to_datetime(e["date"]) - PERIOD_START).dt.days
        e = e.sort_values(["day"], kind="stable").reset_index(drop=True)
        known = list(self.Fv.index)
        unknown = [a for a in sorted((set(e["src"]) | set(e["dst"])) - set(known))]
        nodes = known + unknown
        idx = {a: i for i, a in enumerate(nodes)}
        self.nodes, self.n_known = nodes, len(known)
        self.edges = e
        self.src = e["src"].map(idx).to_numpy(); self.dst = e["dst"].map(idx).to_numpy()
        return e

    def _node_feats(self):
        X = self.Fv.to_numpy(float)
        X = np.sign(X) * np.log1p(np.abs(X))
        Z = (X - self.nmu) / (self.nsd + 1e-6)
        out = np.zeros((len(self.nodes), Z.shape[1]), np.float32)
        out[: self.n_known] = Z                                   # accounts we have statements for
        return out                                                # the rest: 'average account' (all zeros) -- no statement yet

    def _edge_feats(self):
        e = self.edges
        la = np.log1p(e["amount"].to_numpy())
        mo = np.full(len(self.nodes), self.meta["mean_out_median"]); mi = np.full(len(self.nodes), self.meta["mean_in_median"])
        mo[: self.n_known] = self.Fv["mean_out"].to_numpy(); mi[: self.n_known] = self.Fv["mean_in"].to_numpy()
        bank = np.array([a[:4] for a in self.nodes])
        amt = e["amount"].to_numpy(); ch = e["channel"].to_numpy()
        return np.column_stack([
            (la - self.meta["la_mean"]) / (self.meta["la_std"] + 1e-6),
            (bank[self.src] != bank[self.dst]).astype(float),
            ((amt >= 0.9 * STRUCT_LIMIT) & (amt < STRUCT_LIMIT)).astype(float),
            la - np.log1p(mo[self.src]), la - np.log1p(mi[self.dst]),
            *[(ch == c).astype(float) for c in CHANNELS]]).astype(np.float32)

    # ---------------------------------------------------------------- Stage 2 (TAGCN forward, numpy)
    def stage2(self):
        if len(self.edges) == 0:
            self.edges = self.edges.assign(tagcn_prob=np.array([], float), touches_flagged=np.array([], bool), flagged=np.array([], bool))
            return self.edges
        W, K = self.W, self.K
        h = self._node_feats(); ef = self._edge_feats(); n = len(self.nodes)
        src, dst = self.src, self.dst
        lrelu = lambda x: np.where(x > 0, x, 0.2 * x)

        def mean_agg(z, s, t):
            m = np.zeros_like(z); np.add.at(m, t, z[s])
            deg = np.maximum(np.bincount(t, minlength=n).astype(float), 1.0)[:, None]
            return m / deg

        out = h @ W["self_W"] + W["self_b"]
        z = h
        for k in range(K):
            z = mean_agg(z, src, dst); out = out + z @ W[f"in{k}_W"]
        z = h
        for k in range(K):
            z = mean_agg(z, dst, src); out = out + z @ W[f"out{k}_W"]
        emb = lrelu(out)
        x = np.concatenate([emb[src], emb[dst], h[src], h[dst], ef], 1)
        logit = (lrelu(x @ W["clf1_W"] + W["clf1_b"]) @ W["clf2_W"] + W["clf2_b"]).ravel()
        p = 1 / (1 + np.exp(-logit))
        e = self.edges.copy()
        e["tagcn_prob"] = p
        fl = self.acc["flagged"].to_dict()
        e["touches_flagged"] = [fl.get(s, False) or fl.get(t, False) for s, t in zip(e["src"], e["dst"])]      # always True: only flagged accounts' statements are used
        e["flagged"] = e["tagcn_prob"] >= self.meta["tagcn_threshold"]
        self.edges = e
        return e

    def run(self, statements):
        a = self.stage1(statements)
        self.build_graph(visible=set(a.index[a["flagged"]])); e = self.stage2()
        return a, e
