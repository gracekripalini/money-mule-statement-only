from pathlib import Path
import sqlite3
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent          # the folder that contains vault_out/
VAULT = ROOT / "vault_out" / "bank_vault.db"
KEY = ROOT / "vault_out" / "answer_key"
OUT = ROOT / "review2_outputs"
OUT.mkdir(exist_ok=True)


def load_archive():
    """Historical archive (training/evaluation only). Returns lines, accounts, headers."""
    con = sqlite3.connect(f"file:{VAULT}?mode=ro", uri=True)
    lines = pd.read_sql("SELECT account_no, txn_date, narration, ref_no, debit, credit, balance, "
                        "counterparty_account_no, channel FROM statement_lines", con)
    acct = pd.read_sql("SELECT * FROM accounts", con).set_index("account_no")
    hdr = pd.read_sql("SELECT * FROM statement_headers", con).set_index("account_no")
    return lines, acct, hdr
