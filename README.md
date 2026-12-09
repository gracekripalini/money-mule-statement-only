# Statement-Only Detection and Tracing of Money-Mule Chains

Code for a two-stage money-mule detector (LightGBM + TAGCN graph neural network) that works only from **bank statements**, the way an investigator actually receives data: one account's statement at a time.

> **All data in this project is simulated.** No real bank data, customer data or case data was used. All results come from this simulated data and a **single experiment** (one seed, one run), so they are preliminary.

## Idea in one paragraph

Investigators can request a bank statement for one account at a time, and every request costs effort and time. So we treat bank statements as the only input and count how many requests an investigation needs.

- **Stage 1 (LightGBM):** reads one account's own statement (86 features) and gives a mule-risk score.
- **Stage 2 (TAGCN):** looks at the money-flow neighbourhood around a transfer and scores whether the transfer is part of a laundering chain. A "staged" version only uses the statements of accounts that Stage 1 flagged.
- **Demo (Streamlit):** upload statement files, see Stage 1 and Stage 2 verdicts, and replay held-out test cases.

## Folder guide

| Path | What it is |
|---|---|
| `generate_vault.py` | Builds the simulated bank (12,000 accounts, 14 banks, 600 laundering cases, seed 2025) |
| `bank_portal.py` | The only "door" to the bank: read-only, logs every statement request |
| `review2/` | Stage 1, Stage 2, staged Stage 2 and combined-stage scripts, plus feature code |
| `demo/` | Streamlit app, demo bundle builder, replay tab, trained models and sample statements |
| `review2_outputs/` | Saved results (JSON, plots, score files) from one run |
| `vault_out/answer_key/` | Ground-truth labels, for training and scoring only (the portal never exposes them) |

## Setup

Python 3.10+ is recommended.

```bash
pip install numpy pandas scikit-learn lightgbm matplotlib streamlit
pip install torch        # optional: TAGCN falls back to a numpy engine if PyTorch is missing
```

## How to run

Run everything from the repository folder (the one that contains `review2/` and `demo/`).

```bash
# 1. Build the simulated bank (about 1-2 minutes) -> writes vault_out/
python generate_vault.py

# 2. Stage 1: LightGBM account screener
python review2/stage1_lightgbm.py

# 3. Stage 2: TAGCN transfer classifier with all statements available
python review2/stage2_tagcn.py
python review2/stage2_baseline.py        # graph-free LightGBM comparison

# 4. Stage 2, staged: only statements of accounts Stage 1 flagged
python review2/stage2_staged.py

# 5. Stage 1 + Stage 2 together on the held-out test cases
python review2/stage3_combined.py

# 6. Pack the trained models for the demo, then start it
python demo/build_demo_bundle.py
python -m streamlit run demo/app.py
```

The generated database `vault_out/bank_vault.db` is large (about 200 MB), so it is **not stored in this repository**. Step 1 recreates it. The data generator uses seed 2025, so the same simulated bank is rebuilt each time.

## Results reported in the paper (simulated data, single run)

| Setting | Result |
|---|---|
| Stage 1 on held-out accounts | ROC-AUC 0.990, PR-AUC 0.953 |
| Stage 2 (TAGCN), all statements available | F1 0.926 |
| Stage 2, staged (only Stage 1-flagged statements) | F1 0.844 |
| Graph-free LightGBM | about as good as TAGCN, so we do not credit the graph for the result |

Training is not bit-for-bit deterministic across machines, so your numbers may differ slightly from these.

## Limitations

- Simulated data only, one seed and one run. No confidence intervals.
- A graph-free model performs about as well as the graph network on this data.
- The tracing comparison script (score-guided vs. breadth-first) is not part of this repository yet.

## Authors

Grace Kripalini Gollaboina, Guguloth Srikanth, Ade Dikshith. Guide: P. Vimala Manohara Ruth. Chaitanya Bharathi Institute of Technology (CBIT), Hyderabad, India.
