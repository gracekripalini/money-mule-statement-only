"""
generate_vault.py  --  builds the simulated BANK VAULT (run this once, in Colab or on your laptop)
==========================================================================================
Everything the investigators can ever see is a BANK STATEMENT. This script
    1. simulates a year of banking across 14 fictional banks (salaries, rent, shopping, UPI, supplier
       payments, cash deposits/withdrawals ...),
    2. injects money-laundering cases (victim -> mule hops -> cash-out hub),
    3. writes ONLY statement-style data into one database file  (bank_vault.db),
    4. writes the secret answer key into separate files (answer_key/) that the models may use
       for TRAINING and SCORING, but that the dashboard/portal never exposes.

    bank_vault.db           accounts (KYC) + statement_lines + statement_headers
    answer_key/accounts.csv      account_no, is_mule, mule_type
    answer_key/transactions.csv  ref_no, is_illicit, case_id, hop_index
    answer_key/cases.csv         case_id, victim_account_no, cashout_account_no, mule path, amounts

Usage:   python generate_vault.py            (about 1-2 minutes)
"""
import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ------------------------------------------------------------------ config --
SEED = 2025
OUT = Path("vault_out")
N_BANKS = 14
N_ACCOUNTS = 12000
BUSINESS_SHARE = 0.18
NEW_ACCOUNT_SHARE = 0.15            # freshly opened individual accounts (some are mules, many are innocent)
N_HUBS = 70                         # cash-out hub accounts (shared across cases)
N_CASES = 600                       # laundering cases injected
STRUCTURING_LIMIT = 50_000.0        # simulated reporting threshold
YEAR_START = pd.Timestamp("2025-01-01")
DAYS = 365

BANK_NAMES = ["Deccan Trust Bank", "Charminar Cooperative Bank", "Nizam Heritage Bank", "Golconda Commercial Bank",
              "Cyberabad Metro Bank", "Bhagyanagar Bank", "Musi Valley Bank", "Pearl City Bank",
              "Kakatiya Merchant Bank", "Hussain Sagar Bank", "Ramoji Trust Bank", "Warangal Cooperative Bank",
              "Adilabad Rural Bank", "Nalgonda Commercial Bank"]
BANK_CODES = ["DCTB", "CHCB", "NZHB", "GLCB", "CYMB", "BGNB", "MSVB", "PRCB", "KKMB", "HSGB", "RMTB", "WRCB", "ADRB", "NLCB"]
FIRST = ["Ravi", "Priya", "Suresh", "Lakshmi", "Venkatesh", "Anitha", "Kiran", "Divya", "Srinivas", "Padma", "Naveen",
         "Swathi", "Mahesh", "Sunitha", "Ramesh", "Kavya", "Anil", "Bhavani", "Rajesh", "Deepika", "Sandeep", "Manasa",
         "Vijay", "Harika", "Arjun", "Meena", "Karthik", "Pooja", "Mohan", "Sravani", "Ashok", "Nandini", "Prasad", "Jyothi"]
LAST = ["Reddy", "Rao", "Naidu", "Sharma", "Goud", "Yadav", "Chowdary", "Murthy", "Nair", "Iyer", "Patel", "Khan",
        "Verma", "Gupta", "Prasad", "Kumar", "Varma", "Raju", "Babu", "Shetty"]
B_PRE = ["Sri", "Sai", "Lakshmi", "Balaji", "Annapurna", "Charminar", "Deccan", "Godavari", "Krishna", "Venkateswara",
         "Hitech", "Metro", "Pearl", "Nizam", "Telugu"]
B_SUF = ["Traders", "Mart", "Textiles", "Pharma", "Enterprises", "Foods", "Electronics", "Constructions", "Logistics",
         "Agencies", "Hardware", "Fashions", "Supermarket", "Services"]
UPI_REMARKS = ["Payment", "Money", "Thanks", "Dinner", "Rent", "Groceries", "Bill", "Gift", "Fruits", "Recharge", "Trip"]
ATM_CITY = ["Hyderabad", "Secunderabad", "Warangal", "Karimnagar", "Nizamabad", "Khammam"]

rng = np.random.default_rng(SEED)
t0 = time.time()

# =================================================================== ACCOUNTS
N = N_ACCOUNTS
is_biz = rng.random(N) < BUSINESS_SHARE
bank = rng.integers(0, N_BANKS, N)
is_new = (~is_biz) & (rng.random(N) < NEW_ACCOUNT_SHARE)
age = np.where(is_biz, rng.integers(300, 6000, N), rng.integers(120, 9000, N))
age = np.where(is_new, rng.integers(5, 365, N), age)
profile = np.where(is_biz, "business", rng.choice(["salaried", "self_employed", "low_activity"], N, p=[.62, .23, .15]))
profile = np.where(is_new, rng.choice(["salaried", "low_activity"], N, p=[.30, .70]), profile)
activity = np.where(is_new, 0.35, np.where(profile == "low_activity", 0.5, 1.0))
income = np.clip(np.exp(rng.normal(np.log(42000), 0.5, N)), 12000, 400000)
kyc = np.clip(rng.normal(0.25, 0.15, N), 0, 1)

acct_no = np.array([f"{BANK_CODES[b]}{i:08d}" for i, b in enumerate(bank)])
fn, ln = rng.integers(0, len(FIRST), N), rng.integers(0, len(LAST), N)
bn_p, bn_s = rng.integers(0, len(B_PRE), N), rng.integers(0, len(B_SUF), N)
holder = np.where(is_biz, [f"{B_PRE[a]} {B_SUF[b]}" for a, b in zip(bn_p, bn_s)],
                  [f"{FIRST[a]} {LAST[b]}" for a, b in zip(fn, ln)])
ids = np.arange(N)
biz_ids = ids[is_biz]
ind_ids = ids[~is_biz]

# cash-out hubs: mostly businesses with normal activity; they get extra (illicit) flows later
hubs = np.concatenate([rng.choice(biz_ids, int(N_HUBS * 0.7), replace=False),
                       rng.choice(np.setdiff1d(ind_ids[~is_new[ind_ids]], []), N_HUBS - int(N_HUBS * 0.7), replace=False)])
mule_type = np.full(N, "none", dtype=object)
mule_type[hubs] = "cashout_hub"

# ============================================ LEGITIMATE ACTIVITY (the noise)
rows = []          # (from, to, t_days, amount, channel)   two-sided transfers
single = []        # (account, t_days, amount, 'ATM_WDL' | 'CASH_DEP')   one-sided lines
month_start = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30])


def add(f, t, tm, a, ch):
    rows.append(pd.DataFrame({"f": f, "t": t, "tm": tm, "a": np.round(a, 2), "ch": ch}))


def weighted_pick(n, pool, w, same_bank_of=None, p_same=0.45):
    """Pick counterparties from `pool` with popularity weights; optionally bias toward the payer's own bank."""
    pool = np.asarray(pool); w = np.asarray(w, float); w = w / w.sum()
    pick = rng.choice(pool, size=n, p=w)
    if same_bank_of is not None:
        want = rng.random(n) < p_same
        for b in range(N_BANKS):
            sel = want & (bank[same_bank_of] == b)
            pb = pool[bank[pool] == b]
            if sel.any() and len(pb):
                wb = w[np.isin(pool, pb)]
                pick[sel] = rng.choice(pb, size=int(sel.sum()), p=wb / wb.sum())
    return pick


merch_w = np.exp(rng.normal(0, 1.2, len(biz_ids)))
emp_w = np.exp(rng.normal(0, 1.3, len(biz_ids)))
emp_day = dict(zip(biz_ids, rng.integers(0, 5, len(biz_ids))))
landlords = rng.choice(ind_ids[~is_new[ind_ids]], int(0.08 * len(ind_ids)), replace=False)
land_w = np.exp(rng.normal(0, 1.0, len(landlords)))
spend_scale = np.sqrt(income / 42000)

# --- salary (monthly, same employer, same amount)
sal = ids[(profile == "salaried")]
emp_of = weighted_pick(len(sal), biz_ids, emp_w)
first_month = np.where(rng.random(len(sal)) < 0.12, rng.integers(1, 8, len(sal)), 0)
for m in range(12):
    ok = m >= first_month
    s, e = sal[ok], emp_of[ok]
    day = np.array([emp_day[x] for x in e]) + rng.integers(0, 2, len(s))
    chan = np.where(rng.random(len(s)) < 0.75, "NEFT", "IMPS")
    add(e, s, month_start[m] + day + rng.uniform(0.3, 0.45, len(s)), income[s], chan)

# --- rent (monthly to a landlord)
ten = rng.choice(ind_ids[(~is_new[ind_ids])], int(0.45 * len(ind_ids)), replace=False)
ll = rng.choice(landlords, len(ten), p=land_w / land_w.sum())
ll = np.where(ll == ten, landlords[0], ll)
rent = np.round(np.exp(rng.normal(np.log(11000), 0.45, len(ten))) / 500) * 500
rent_day = rng.integers(0, 10, len(ten))
rent_ch = rng.choice(["UPI", "NEFT", "IMPS"], len(ten), p=[.4, .4, .2])
for m in range(12):
    add(ten, ll, month_start[m] + rent_day + rng.uniform(0.4, 0.8, len(ten)), rent, rent_ch)

# --- shopping / bills at merchants (POS, UPI, ECS)
n_sp = rng.poisson(30 * activity[ind_ids] * spend_scale[ind_ids])
payer = np.repeat(ind_ids, n_sp)
mer = weighted_pick(len(payer), biz_ids, merch_w, same_bank_of=payer)
kind = rng.choice(["POS", "UPI", "ECS"], len(payer), p=[.45, .45, .10])
amt = np.exp(rng.normal(np.log(700), 1.0, len(payer))) * np.repeat(spend_scale[ind_ids], n_sp)
amt = np.where(kind == "ECS", np.exp(rng.normal(np.log(1500), 0.6, len(payer))), amt)
add(payer, mer, rng.uniform(0, DAYS, len(payer)), np.clip(amt, 20, 90000), kind)

# --- person-to-person UPI/IMPS
n_p = rng.poisson(6 * activity[ind_ids])
payer = np.repeat(ind_ids, n_p)
friend = weighted_pick(len(payer), ind_ids, np.ones(len(ind_ids)), same_bank_of=payer, p_same=0.5)
friend = np.where(friend == payer, ind_ids[(np.searchsorted(ind_ids, friend) + 1) % len(ind_ids)], friend)
add(payer, friend, rng.uniform(0, DAYS, len(payer)),
    np.clip(np.exp(rng.normal(np.log(900), 1.0, len(payer))) * np.repeat(spend_scale[ind_ids], n_p), 20, 60000),
    np.where(rng.random(len(payer)) < 0.75, "UPI", "IMPS"))

# --- self-employed: irregular receipts from many different people (a legitimate fan-in)
se = ids[profile == "self_employed"]
n_r = rng.poisson(35, len(se))
rec = np.repeat(se, n_r)
cust = rng.choice(ind_ids, len(rec))
cust = np.where(cust == rec, ind_ids[0], cust)
add(cust, rec, rng.uniform(0, DAYS, len(rec)), np.clip(np.exp(rng.normal(np.log(3000), 1.0, len(rec))), 100, 150000),
    np.where(rng.random(len(rec)) < 0.7, "UPI", "IMPS"))

# --- businesses pay suppliers (other businesses)
n_s = rng.poisson(24, len(biz_ids))
bp = np.repeat(biz_ids, n_s)
bs = weighted_pick(len(bp), biz_ids, merch_w)
bs = np.where(bs == bp, biz_ids[(np.searchsorted(biz_ids, bs) + 1) % len(biz_ids)], bs)
ba = np.clip(np.exp(rng.normal(np.log(45000), 1.0, len(bp))), 500, 2_500_000)
bch = np.where(ba >= 200000, np.where(rng.random(len(bp)) < .8, "RTGS", "NEFT"),
               np.where(rng.random(len(bp)) < .7, "NEFT", "IMPS"))
add(bp, bs, rng.uniform(0, DAYS, len(bp)), ba, bch)

# --- cash: ATM withdrawals (people), cash deposits + withdrawals (shops)
n_a = rng.poisson(10 * activity[ind_ids])
a_acc = np.repeat(ind_ids, n_a)
single.append(pd.DataFrame({"acc": a_acc, "tm": rng.uniform(0, DAYS, len(a_acc)),
                            "a": rng.choice([500, 1000, 2000, 3000, 5000, 10000], len(a_acc), p=[.1, .2, .25, .15, .2, .1]).astype(float),
                            "kind": "ATM_WDL"}))
n_c = rng.poisson(24, len(biz_ids))
c_acc = np.repeat(biz_ids, n_c)
single.append(pd.DataFrame({"acc": c_acc, "tm": rng.uniform(0, DAYS, len(c_acc)),
                            "a": np.round(np.clip(np.exp(rng.normal(np.log(25000), 0.9, len(c_acc))), 1000, 400000), 0),
                            "kind": "CASH_DEP"}))
n_w = rng.poisson(6, len(biz_ids))
w_acc = np.repeat(biz_ids, n_w)
single.append(pd.DataFrame({"acc": w_acc, "tm": rng.uniform(0, DAYS, len(w_acc)),
                            "a": np.round(np.clip(np.exp(rng.normal(np.log(30000), 0.8, len(w_acc))), 2000, 300000), 0),
                            "kind": "ATM_WDL"}))
print(f"legit activity simulated: {sum(len(r) for r in rows):,} transfers ({time.time()-t0:.0f}s)")

# =================================================== LAUNDERING CASES (secret)
legit = pd.concat(rows, ignore_index=True)
legit["illicit"] = 0; legit["case"] = -1; legit["hop"] = -1

complicit_pool = ids[is_new & (age <= 150)]
unwit_pool = ids[(~is_biz) & (~is_new) & (profile != "low_activity")]
victim_pool = np.setdiff1d(ind_ids, hubs)
illicit_rows, cases = [], []
case_id = 0
cashout_single = []
for _ in range(N_CASES):
    n_mules = int(rng.integers(1, 5))
    victim = int(rng.choice(victim_pool))
    cashout = int(rng.choice(hubs))
    kinds = rng.choice(["complicit", "unwitting"], size=n_mules, p=[.55, .45])
    mules = []
    for k in kinds:
        pool = complicit_pool if k == "complicit" else unwit_pool
        for _try in range(20):
            m = int(rng.choice(pool))
            if m not in mules and m != victim and m != cashout:
                break
        mules.append(m)
        if mule_type[m] == "none" or (mule_type[m] == "unwitting" and k == "complicit"):
            mule_type[m] = k
    path = [victim] + mules + [cashout]
    principal = float(np.clip(np.exp(rng.normal(np.log(60000), 0.9)), 8000, 950000))
    start = float(rng.uniform(0, DAYS - 12))
    branches = [(path, principal)]
    if rng.random() < 0.3:
        alt = int(rng.choice(hubs)); split = principal * rng.uniform(.3, .5)
        branches = [(path, principal - split), (path[:-1] + [alt], split)]
    for bpath, amt0 in branches:
        cur, t = amt0, start
        for h in range(len(bpath) - 1):
            n_sub = 1
            if cur >= STRUCTURING_LIMIT and rng.random() < .5:
                n_sub = int(rng.integers(2, 5))
            sub = cur / n_sub
            if n_sub > 1:
                sub = min(sub, STRUCTURING_LIMIT * rng.uniform(.90, .99))
            for _s in range(n_sub):
                t += rng.uniform(0.02, 1.5) if rng.random() < .7 else rng.uniform(1, 6)
                t = min(t, DAYS - 0.5)
                ch = ("RTGS" if rng.random() < .7 else "NEFT") if sub >= 200000 else \
                     str(rng.choice(["IMPS", "NEFT", "UPI"], p=[.4, .4, .2]))
                illicit_rows.append((bpath[h], bpath[h + 1], t, round(sub, 2), ch, 1, case_id, h))
            cur *= rng.uniform(.94, .99)
        # cash-out: the hub pulls most of what arrived out as cash over the next few days
        got = cur
        for _w in range(int(rng.integers(1, 4))):
            cashout_single.append((bpath[-1], min(t + rng.uniform(0, 3), DAYS - 0.1),
                                   round(min(got * rng.uniform(.25, .5), 200000), 0), "ATM_WDL", case_id))
    cases.append(dict(case_id=case_id, victim=victim, cashout=cashout, mules=mules, principal=round(principal, 2),
                      start_day=round(start, 2), n_hops=n_mules + 1, fan_out=len(branches) > 1,
                      alt_cashout=int(branches[1][0][-1]) if len(branches) > 1 else -1))
    case_id += 1
ill = pd.DataFrame(illicit_rows, columns=["f", "t", "tm", "a", "ch", "illicit", "case", "hop"])
txn = pd.concat([legit, ill], ignore_index=True).sort_values("tm", kind="mergesort").reset_index(drop=True)
txn["txn"] = np.arange(len(txn))
print(f"laundering injected: {len(cases)} cases, {len(ill):,} illicit transfers ({time.time()-t0:.0f}s)")

# =================================================================== BALANCES
sg = pd.concat(single, ignore_index=True)
sg_ill = pd.DataFrame(cashout_single, columns=["acc", "tm", "a", "kind", "case"])
sg["case"] = -1
sg = pd.concat([sg, sg_ill], ignore_index=True); sg["illicit_cash"] = (sg["case"] >= 0).astype(int)
sg["txn"] = len(txn) + np.arange(len(sg))

# ledger = every line from the point of view of ONE account (debit/credit)
d = pd.DataFrame({"acc": txn["f"], "tm": txn["tm"], "txn": txn["txn"], "debit": txn["a"], "credit": 0.0, "cp": txn["t"], "ch": txn["ch"]})
c = pd.DataFrame({"acc": txn["t"], "tm": txn["tm"], "txn": txn["txn"], "debit": 0.0, "credit": txn["a"], "cp": txn["f"], "ch": txn["ch"]})
s = pd.DataFrame({"acc": sg["acc"], "tm": sg["tm"], "txn": sg["txn"],
                  "debit": np.where(sg["kind"] == "ATM_WDL", sg["a"], 0.0), "credit": np.where(sg["kind"] == "CASH_DEP", sg["a"], 0.0),
                  "cp": -1, "ch": sg["kind"]})
L = pd.concat([d, c, s], ignore_index=True).sort_values(["acc", "tm", "txn"], kind="mergesort").reset_index(drop=True)
L["net"] = L["credit"] - L["debit"]
L["cum"] = L.groupby("acc")["net"].cumsum()
mn = L.groupby("acc")["cum"].min().reindex(ids).fillna(0).clip(upper=0).abs().to_numpy()
buf = np.exp(rng.normal(np.where(is_biz, np.log(120000), np.where(is_new, np.log(3000), np.log(15000))), 0.8))
opening = np.round(mn + buf, 2)
L["balance"] = np.round(L["cum"] + opening[L["acc"].to_numpy()], 2)

# ================================================================= NARRATIONS
_n_ref = len(txn) + len(sg)
ref_pool = rng.permutation(10**11 + np.cumsum(rng.integers(1, 90000, _n_ref)))   # unique 12-digit numbers
CODE = np.array(BANK_CODES)
ifsc = lambda a: f"{CODE[bank[a]]}0{(a % 400):06d}"
vpa = lambda a: (f"{holder[a].split()[0].lower()}{a % 97}@{CODE[bank[a]].lower()}")
rem = lambda n: rng.choice(UPI_REMARKS, n)


def narrate(df):
    n = len(df); out = np.empty(n, dtype=object)
    acc, cp, ch, tx_ = df["acc"].to_numpy(), df["cp"].to_numpy(), df["ch"].to_numpy(), df["txn"].to_numpy()
    deb = df["debit"].to_numpy() > 0
    rr = rem(n); cityi = rng.integers(0, len(ATM_CITY), n)
    for i in range(n):
        k, o, a, rn = ch[i], cp[i], acc[i], int(ref_pool[tx_[i]])
        if k == "UPI":
            out[i] = f"UPI/{rn}/{vpa(o)}/{rr[i]}"
        elif k == "IMPS":
            out[i] = f"IMPS/{rn}/{holder[o].upper()}/{rr[i]}"
        elif k == "NEFT":
            out[i] = f"NEFT-{ifsc(o)}-{holder[o].upper()}-{'SALARY' if (not deb[i]) and is_biz[o] and profile[a]=='salaried' else 'PARTICULARS'}"
        elif k == "RTGS":
            out[i] = f"RTGS-{ifsc(o)}-{holder[o].upper()}"
        elif k == "POS":
            out[i] = f"POS/{holder[o].upper()}/XX{a % 10000:04d}" if deb[i] else f"POS SETTLEMENT/{holder[o].upper()}/XX{o % 10000:04d}"
        elif k == "ECS":
            out[i] = f"ECS-{holder[o].upper()}-{rn}" if deb[i] else f"ECS RECEIPT-{holder[o].upper()}-{rn}"
        elif k == "ATM_WDL":
            out[i] = f"ATM CASH WDL/{rn % 99999:05d}/{ATM_CITY[cityi[i]].upper()}"
        else:
            out[i] = f"CASH DEPOSIT/BRANCH {a % 400:03d}"
    return out


L["narration"] = narrate(L)
L["ref_no"] = [f"{('U' if k=='UPI' else 'N' if k=='NEFT' else 'R' if k=='RTGS' else 'I' if k=='IMPS' else 'P' if k=='POS' else 'E' if k=='ECS' else 'C')}{int(ref_pool[t])}"
               for k, t in zip(L["ch"], L["txn"])]
L["date"] = (YEAR_START + pd.to_timedelta(np.floor(L["tm"]), unit="D")).dt.strftime("%Y-%m-%d")
L["acct_no"] = acct_no[L["acc"].to_numpy()]
L["cp_no"] = np.where(L["cp"] >= 0, acct_no[np.clip(L["cp"].to_numpy(), 0, None)], "")
CHAN_DISP = {"UPI": "UPI", "IMPS": "IMPS", "NEFT": "NEFT", "RTGS": "RTGS", "POS": "POS", "ECS": "ECS", "ATM_WDL": "ATM", "CASH_DEP": "CASH"}
L["channel"] = L["ch"].map(CHAN_DISP)
print(f"statements written in memory: {len(L):,} lines ({time.time()-t0:.0f}s)")

# ================================================================= WRITE VAULT
OUT.mkdir(exist_ok=True); (OUT / "answer_key").mkdir(exist_ok=True)
db = OUT / "bank_vault.db"
if db.exists():
    db.unlink()
con = sqlite3.connect(db)
con.executescript("""
CREATE TABLE accounts (account_no TEXT PRIMARY KEY, bank_code TEXT, bank_name TEXT, holder_name TEXT,
                       account_type TEXT, opened_date TEXT, kyc_risk_score REAL);
CREATE TABLE statement_headers (account_no TEXT PRIMARY KEY, period_start TEXT, period_end TEXT, opening_balance REAL);
CREATE TABLE statement_lines (line_id INTEGER PRIMARY KEY AUTOINCREMENT, account_no TEXT, txn_date TEXT, narration TEXT,
                              ref_no TEXT, debit REAL, credit REAL, balance REAL, counterparty_account_no TEXT, channel TEXT);
""")
opened = (YEAR_START - pd.to_timedelta(age, unit="D")).strftime("%Y-%m-%d")
con.executemany("INSERT INTO accounts VALUES (?,?,?,?,?,?,?)",
                [(acct_no[i], BANK_CODES[bank[i]], BANK_NAMES[bank[i]], holder[i], "business" if is_biz[i] else "individual",
                  opened[i], float(round(kyc[i], 4))) for i in ids])
con.executemany("INSERT INTO statement_headers VALUES (?,?,?,?)",
                [(acct_no[i], "2025-01-01", "2025-12-31", float(opening[i])) for i in ids])
Ls = L.sort_values(["acc", "tm", "txn"], kind="mergesort")
con.executemany("INSERT INTO statement_lines (account_no,txn_date,narration,ref_no,debit,credit,balance,counterparty_account_no,channel) VALUES (?,?,?,?,?,?,?,?,?)",
                zip(Ls["acct_no"], Ls["date"], Ls["narration"], Ls["ref_no"], Ls["debit"].round(2), Ls["credit"].round(2),
                    Ls["balance"], Ls["cp_no"], Ls["channel"]))
con.execute("CREATE INDEX ix_lines_acc ON statement_lines(account_no)")
con.execute("CREATE INDEX ix_lines_ref ON statement_lines(ref_no)")
con.commit(); con.close()

# ================================================================= ANSWER KEY
key = OUT / "answer_key"
rec_dst = set(ill["t"].to_numpy())
is_mule = np.zeros(N, bool)
is_mule[list(rec_dst)] = True                      # receiver of an illicit transfer = mule hop / cash-out
mule_type_fixed = np.where(is_mule & (mule_type == "none"), "unwitting", mule_type)
pd.DataFrame({"account_no": acct_no, "is_mule": is_mule.astype(int), "mule_type": np.where(is_mule, mule_type_fixed, "none")}
             ).to_csv(key / "accounts.csv", index=False)
tt = txn[["txn", "illicit", "case", "hop"]].copy()
tt["ref_no"] = [f"{('U' if k=='UPI' else 'N' if k=='NEFT' else 'R' if k=='RTGS' else 'I' if k=='IMPS' else 'P' if k=='POS' else 'E')}{int(ref_pool[t])}"
                for k, t in zip(txn["ch"], txn["txn"])]
tt.rename(columns={"illicit": "is_illicit", "case": "case_id", "hop": "hop_index"})[["ref_no", "is_illicit", "case_id", "hop_index"]] \
    .to_csv(key / "transactions.csv", index=False)
cs = pd.DataFrame(cases)
cs["victim_account_no"] = acct_no[cs["victim"]]; cs["cashout_account_no"] = acct_no[cs["cashout"]]
cs["mule_account_nos"] = [" ".join(acct_no[m]) for m in cs["mules"]]
cs["alt_cashout_account_no"] = [acct_no[a] if a >= 0 else "" for a in cs["alt_cashout"]]
cs[["case_id", "victim_account_no", "cashout_account_no", "alt_cashout_account_no", "mule_account_nos", "n_hops", "principal",
    "start_day", "fan_out"]].to_csv(key / "cases.csv", index=False)

summary = dict(n_accounts=N, n_banks=N_BANKS, n_businesses=int(is_biz.sum()), n_transfers=int(len(txn)),
               n_statement_lines=int(len(L)), n_illicit_transfers=int(len(ill)), n_cases=len(cases),
               n_mule_accounts=int(is_mule.sum()), mule_share_pct=round(100 * is_mule.mean(), 2),
               illicit_share_pct=round(100 * len(ill) / len(txn), 3), seed=SEED)
json.dump(summary, open(OUT / "summary.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
print(f"DONE in {time.time()-t0:.0f}s -> {db}  ({db.stat().st_size/1e6:.0f} MB)")
