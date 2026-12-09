"""
bank_portal.py -- the ONLY door to the bank vault.

Investigators (and our dashboard) never read the database directly. They ask the portal:

    portal = BankPortal("vault_out/bank_vault.db")
    portal.account_info("DCTB00001234")        -> KYC details of one account
    portal.request_statement("DCTB00001234")   -> that account's statement (a DataFrame), and the request is LOGGED
    portal.requests_made                       -> how many statements have been requested so far
    portal.request_log()                       -> who/what/when for every request

This mirrors reality: police can get the statement of the victim and of a suspect, one account at a time.
The answer key (who is really a mule) is NOT reachable from here.

`archive_statements()` is for MODEL TRAINING only: it stands for the historical, already-closed cases that
banks/police hold labelled data for. It is not logged and the dashboard never calls it.
"""
import sqlite3
import time
from pathlib import Path

import pandas as pd

STMT_COLS = ["Txn Date", "Description", "Ref No.", "Debit", "Credit", "Balance", "Counterparty A/c", "Channel"]


class BankPortal:
    def __init__(self, vault_path):
        self._path = str(vault_path)
        self._con = sqlite3.connect(f"file:{self._path}?mode=ro", uri=True)      # read-only
        self._log = []

    # ---------------------------------------------------------------- lookups
    def account_info(self, account_no):
        r = pd.read_sql("SELECT * FROM accounts WHERE account_no=?", self._con, params=(account_no,))
        if r.empty:
            raise KeyError(f"Unknown account {account_no}")
        return r.iloc[0].to_dict()

    def banks(self):
        return pd.read_sql("SELECT DISTINCT bank_code, bank_name FROM accounts ORDER BY bank_code", self._con)

    # ----------------------------------------------------------- the one door
    def request_statement(self, account_no, requested_by="investigator", reason=""):
        info = self.account_info(account_no)
        h = pd.read_sql("SELECT * FROM statement_headers WHERE account_no=?", self._con, params=(account_no,)).iloc[0]
        df = pd.read_sql("SELECT txn_date, narration, ref_no, debit, credit, balance, counterparty_account_no, channel "
                         "FROM statement_lines WHERE account_no=? ORDER BY line_id", self._con, params=(account_no,))
        df.columns = STMT_COLS
        df.attrs.update(account_no=account_no, holder_name=info["holder_name"], bank_name=info["bank_name"],
                        account_type=info["account_type"], opened_date=info["opened_date"],
                        kyc_risk_score=info["kyc_risk_score"], opening_balance=float(h["opening_balance"]),
                        period=f"{h['period_start']} to {h['period_end']}")
        self._log.append(dict(time=time.strftime("%H:%M:%S"), account_no=account_no, bank=info["bank_name"],
                              requested_by=requested_by, reason=reason, n_lines=len(df)))
        return df

    @property
    def requests_made(self):
        return len(self._log)

    def request_log(self):
        return pd.DataFrame(self._log)

    # ---------------------------------------------------- training-only access
    def archive_statements(self, account_nos=None):
        """Historical labelled archive (closed cases). Training use only; not logged."""
        q = ("SELECT account_no, txn_date, narration, ref_no, debit, credit, balance, "
             "counterparty_account_no, channel FROM statement_lines")
        df = pd.read_sql(q, self._con)
        if account_nos is not None:
            df = df[df["account_no"].isin(set(account_nos))]
        return df

    def archive_accounts(self):
        return pd.read_sql("SELECT * FROM accounts", self._con)

    def archive_headers(self):
        return pd.read_sql("SELECT * FROM statement_headers", self._con)


# ----------------------------------------------------------- statement files
def write_statement_csv(df, path):
    """Write a statement the way a netbanking export looks (header block + table)."""
    a = df.attrs
    with open(path, "w") as f:
        f.write(f"Account Holder: {a['holder_name']}\nAccount No.: {a['account_no']}\nBank: {a['bank_name']}\n"
                f"Account Type: {a['account_type'].title()}\nAccount Opened: {a['opened_date']}\n"
                f"Statement Period: {a['period']}\nOpening Balance: {a['opening_balance']:.2f}\n\n")
    df.to_csv(path, mode="a", index=False)


def read_statement_csv(path):
    """Read a statement file written above (or any file in the same layout) back into a DataFrame."""
    head = {}
    with open(path) as f:
        lines = f.readlines()
    skip = 0
    for i, ln in enumerate(lines):
        if ln.strip() == "":
            skip = i + 1
            break
        k, _, v = ln.partition(":")
        head[k.strip()] = v.strip()
    df = pd.read_csv(path, skiprows=skip)
    df.attrs.update(account_no=head.get("Account No."), holder_name=head.get("Account Holder"),
                    bank_name=head.get("Bank"), account_type=head.get("Account Type", "").lower(),
                    opened_date=head.get("Account Opened"), period=head.get("Statement Period"),
                    opening_balance=float(head.get("Opening Balance", "nan")))
    return df
