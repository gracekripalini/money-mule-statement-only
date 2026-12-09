# Statement-Only Detection and Tracing of Money-Mule Chains

A study of how to find money-mule accounts, and follow the money through them, using **only bank statements**, which is how investigators actually receive data: one account's statement at a time.

> **All data in this project is simulated.** No real bank data, customer data or case data was used. Results come from simulated data and a single experiment, so they are preliminary.

## The problem

In an online-fraud case, the victim pays one account, the money moves through several intermediary accounts (money mules), and it is finally cashed out. Following that chain is slow work for investigators and banks.

Most research on automated anti-money-laundering assumes the analyst can see the whole network of transactions. In practice a bank statement can be requested for **one account at a time**, and every request costs effort and time. This project treats bank statements as the only input and counts how many statement requests an investigation needs.

## Approach

- **Simulated bank.** A fictional banking year (12,000 accounts across 14 banks, with injected laundering cases), accessed through a read-only portal that logs every statement request.
- **Stage 1: account screening.** A LightGBM model reads one account's own statement and gives a mule-risk score.
- **Stage 2: transfer scoring.** A topology-adaptive graph convolutional network (TAGCN) looks at the money-flow neighbourhood around a transfer and scores whether it belongs to a laundering chain. A staged variant only uses the statements of accounts that Stage 1 flagged.
- **Tracing.** A first prototype chooses which statement to request next, guided by the scores.
- **Demo.** A small Streamlit interface lets a user review statements and replay held-out test cases.

## Findings so far (simulated data, single run)

- Stage 1 separates mule accounts well on held-out accounts (ROC-AUC 0.990, PR-AUC 0.953).
- Stage 2 reaches F1 0.926 when every statement is available, and F1 0.844 when it may only use the statements of accounts Stage 1 flagged.
- A graph-free LightGBM does about as well as the graph network on this data, so we do not credit the graph for the result.

## Limitations

- Simulated data only, one seed and one run, no confidence intervals.
- Results on real bank data may be very different.

## Status

Work in progress. This repository holds the code for the experiments.

## Authors

Grace Kripalini Gollaboina, Guguloth Srikanth, Ade Dikshith. Guide: P. Vimala Manohara Ruth. Chaitanya Bharathi Institute of Technology (CBIT), Hyderabad, India.
