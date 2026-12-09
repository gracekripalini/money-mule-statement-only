"""
statement_features.py -- turns STATEMENT LINES into account features.

Rule that keeps us honest: every feature of an account is computed ONLY from that account's own statement
(plus its KYC card). Nothing about other accounts' statements, labels or the rest of the network is used.
So the same function works on the 12,000-account archive (training) and on a single statement a user uploads.

Input  lines : DataFrame with columns account_no, txn_date, narration, debit, credit, balance,
               counterparty_account_no, channel          (one or many accounts)
       acct  : DataFrame indexed by account_no with account_type, opened_date, kyc_risk_score
       hdr   : DataFrame indexed by account_no with opening_balance
Output       : DataFrame, one row per account, ~80 numeric features
"""
import numpy as np
import pandas as pd

PERIOD_START = pd.Timestamp("2025-01-01")
DAYS = 365
STRUCT_LIMIT = 50_000.0
CHANNELS = ["UPI", "IMPS", "NEFT", "RTGS", "POS", "ECS", "ATM", "CASH"]


def _hhi(df, key, val):
    s = df.groupby(["account_no", key])[val].sum().rename("v").reset_index()
    s["share"] = s["v"] / s.groupby("account_no")["v"].transform("sum")
    top = s.groupby("account_no")["share"].max()
    return (s["share"] ** 2).groupby(s["account_no"]).sum(), top


def account_features(lines: pd.DataFrame, acct: pd.DataFrame, hdr: pd.DataFrame) -> pd.DataFrame:
    L = lines.copy()
    L["day"] = (pd.to_datetime(L["txn_date"]) - PERIOD_START).dt.days.astype(int)
    L["amt"] = L["debit"] + L["credit"]
    L["is_in"] = L["credit"] > 0
    L["bank"] = L["counterparty_account_no"].fillna("").str[:4]
    L["has_cp"] = L["counterparty_account_no"].fillna("") != ""
    own_bank = L["account_no"].str[:4]
    L["xbank"] = L["has_cp"] & (L["bank"] != own_bank)
    L["near_limit"] = (L["amt"] >= 0.90 * STRUCT_LIMIT) & (L["amt"] < STRUCT_LIMIT)
    L["round_amt"] = (L["amt"] % 1000 == 0)
    L["salary"] = L["narration"].str.contains("SALARY", na=False) & L["is_in"]
    ids = pd.Index(sorted(L["account_no"].unique()), name="account_no")
    F = pd.DataFrame(index=ids)

    gi, go = L[L.is_in].groupby("account_no"), L[~L.is_in].groupby("account_no")
    g = L.groupby("account_no")
    # ---- A. volume / amounts
    F["n_lines"] = g.size()
    F["n_in"], F["n_out"] = gi.size(), go.size()
    for nm, gg in [("in", gi), ("out", go)]:
        F[f"total_{nm}"] = gg["amt"].sum(); F[f"mean_{nm}"] = gg["amt"].mean(); F[f"median_{nm}"] = gg["amt"].median()
        F[f"max_{nm}"] = gg["amt"].max(); F[f"std_{nm}"] = gg["amt"].std()
    F = F.fillna(0)
    F["net_flow"] = F["total_in"] - F["total_out"]
    tot = (F["total_in"] + F["total_out"]).replace(0, np.nan)
    F["net_flow_ratio"] = (F["net_flow"] / tot).fillna(0)
    F["pass_through"] = (np.minimum(F["total_in"], F["total_out"]) / np.maximum(F["total_in"], F["total_out"]).replace(0, np.nan)).fillna(0)
    F["in_out_count_ratio"] = F["n_in"] / (F["n_out"] + 1)
    F["max_in_over_median_in"] = F["max_in"] / (F["median_in"] + 1)

    # ---- B. counterparties (only those printed on this statement)
    C = L[L.has_cp]
    ci, co = C[C.is_in].groupby("account_no"), C[~C.is_in].groupby("account_no")
    F["uniq_cp_in"], F["uniq_cp_out"] = ci["counterparty_account_no"].nunique(), co["counterparty_account_no"].nunique()
    F["uniq_cp"] = C.groupby("account_no")["counterparty_account_no"].nunique()
    F = F.fillna(0)
    F["repeat_cp_in"] = (1 - F["uniq_cp_in"] / F["n_in"].replace(0, np.nan)).fillna(0)
    F["repeat_cp_out"] = (1 - F["uniq_cp_out"] / F["n_out"].replace(0, np.nan)).fillna(0)
    h_in, t_in = _hhi(C[C.is_in], "counterparty_account_no", "amt"); h_out, t_out = _hhi(C[~C.is_in], "counterparty_account_no", "amt")
    F["cp_hhi_in"], F["cp_top_share_in"], F["cp_hhi_out"], F["cp_top_share_out"] = h_in, t_in, h_out, t_out
    F["n_cp_banks"] = C.groupby("account_no")["bank"].nunique()
    F["xbank_share"] = C.groupby("account_no")["xbank"].mean()
    F["xbank_share_in"] = C[C.is_in].groupby("account_no")["xbank"].mean(); F["xbank_share_out"] = C[~C.is_in].groupby("account_no")["xbank"].mean()
    F["xbank_amt_share"] = (C[C.xbank].groupby("account_no")["amt"].sum() / C.groupby("account_no")["amt"].sum())
    F = F.fillna(0)

    # ---- C. timing (dates only, like a real statement)
    F["active_days"] = g["day"].nunique()
    F["first_day"], F["last_day"] = g["day"].min(), g["day"].max()
    F["span_days"] = F["last_day"] - F["first_day"] + 1
    F["lines_per_active_day"] = F["n_lines"] / F["active_days"]
    perday = L.groupby(["account_no", "day"]).size()
    F["max_lines_one_day"] = perday.groupby("account_no").max()
    din = L[L.is_in].groupby(["account_no", "day"])["amt"].sum(); dout = L[~L.is_in].groupby(["account_no", "day"])["amt"].sum()
    F["max_in_one_day"], F["max_out_one_day"] = din.groupby("account_no").max(), dout.groupby("account_no").max()
    F["weekend_share"] = g["day"].apply(lambda d: ((d % 7) >= 5).mean())
    gaps = L.sort_values(["account_no", "day"]).groupby("account_no")["day"].diff()
    L2 = L.assign(gap=gaps.reindex(L.index))
    F["gap_mean"], F["gap_std"], F["gap_max"] = L2.groupby("account_no")["gap"].mean(), L2.groupby("account_no")["gap"].std(), L2.groupby("account_no")["gap"].max()
    F["burstiness"] = F["gap_std"] / (F["gap_mean"] + 1e-6)
    # busiest 7-day window share of all lines
    wk = L.assign(w=L["day"] // 7).groupby(["account_no", "w"]).size()
    F["busiest_week_share"] = wk.groupby("account_no").max() / F["n_lines"]
    F = F.fillna(0)
    # quick turnover: money arrives and leaves within 3 days (classic pass-through signal)
    d = pd.DataFrame({"i": din, "o": dout}).fillna(0).reset_index()
    a_idx = {a: k for k, a in enumerate(ids)}
    d["k"] = d["account_no"].map(a_idx)
    grid_i = np.zeros((len(ids), DAYS + 3)); grid_o = np.zeros((len(ids), DAYS + 3))
    grid_i[d["k"], d["day"].clip(0, DAYS - 1)] = d["i"]; grid_o[d["k"], d["day"].clip(0, DAYS - 1)] = d["o"]
    fwd = grid_o[:, :-3] + grid_o[:, 1:-2] + grid_o[:, 2:-1]
    inn = grid_i[:, :-3]
    F["quick_turnover"] = np.where(inn.sum(1) > 0, np.minimum(inn, fwd).sum(1) / np.maximum(inn.sum(1), 1), 0)
    F["quick_turnover_big"] = np.where((inn * (inn > 20000)).sum(1) > 0,
                                      (np.minimum(inn, fwd) * (inn > 20000)).sum(1) / np.maximum((inn * (inn > 20000)).sum(1), 1), 0)

    # ---- D. channels
    for ch in CHANNELS:
        m = L["channel"] == ch
        F[f"ch_{ch}_share"] = (m.groupby(L["account_no"]).mean())
        F[f"ch_{ch}_in_share"] = m.groupby(L["account_no"]).sum().reindex(ids).fillna(0) / F["n_lines"]
    F["cash_wdl_amt_share"] = L[L.channel.isin(["ATM"])].groupby("account_no")["amt"].sum() / (F["total_out"] + 1)
    F["cash_dep_amt_share"] = L[L.channel.isin(["CASH"])].groupby("account_no")["amt"].sum() / (F["total_in"] + 1)
    F = F.fillna(0)

    # ---- E. structuring / patterns in amounts and narrations
    F["near_limit_cnt"] = L.groupby("account_no")["near_limit"].sum()
    F["near_limit_share"] = L.groupby("account_no")["near_limit"].mean()
    F["round_amt_share"] = L.groupby("account_no")["round_amt"].mean()
    F["salary_months"] = L[L.salary].groupby("account_no")["day"].apply(lambda d: (d // 31).nunique())
    F["salary_share_in"] = L[L.salary].groupby("account_no")["amt"].sum() / (F["total_in"] + 1)
    rec = L[L.has_cp & ~L.is_in].groupby(["account_no", "counterparty_account_no", "amt"]).size()
    F["recurring_out_share"] = (rec[rec >= 3].groupby("account_no").sum() / F["n_out"].replace(0, np.nan))
    F = F.fillna(0)

    # ---- F. balance behaviour (opening balance is arbitrary, so use relative measures)
    bal = L.groupby("account_no")["balance"]
    op = hdr["opening_balance"].reindex(ids)
    F["opening_balance"] = op
    F["bal_min"], F["bal_mean"], F["bal_max"], F["bal_std"], F["bal_final"] = bal.min(), bal.mean(), bal.max(), bal.std(), bal.last()
    F["bal_min_over_mean"] = F["bal_min"] / (F["bal_mean"] + 1)
    F["bal_cv"] = F["bal_std"] / (F["bal_mean"] + 1)
    F["bal_final_over_open"] = F["bal_final"] / (op + 1)
    F["bal_drawdown_share"] = (F["bal_max"] - F["bal_min"]) / (F["bal_max"] + 1)
    F["bal_over_monthly_flow"] = F["bal_mean"] / (F["total_in"] / 12 + 1)

    # ---- G. KYC card
    a = acct.reindex(ids)
    F["kyc_risk"] = a["kyc_risk_score"]
    F["account_age_days"] = (PERIOD_START - pd.to_datetime(a["opened_date"])).dt.days
    F["is_business"] = (a["account_type"] == "business").astype(int)
    return F.fillna(0).replace([np.inf, -np.inf], 0)
