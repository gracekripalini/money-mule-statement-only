REVIEW 2 DEMO  (statements -> Stage 1 flags accounts -> Stage 2 (staged TAGCN) flags transfers)

Put the "demo" folder inside your vault folder (next to review2/ and vault_out/) and copy stage2_staged.py into review2/.

  cd ~/Downloads/vault
  source /Users/grace/Downloads/mule_gnn_pytorch/venv/bin/activate
  pip install streamlit lightgbm            # only the first time
  python review2/stage2_staged.py           # NEW: trains TAGCN using ONLY flagged accounts' statements (a few minutes)
  python demo/build_demo_bundle.py          # packs YOUR trained models + makes sample statement files, prints PASS
  python -m streamlit run demo/app.py       # opens the demo in your browser

demo/sample_statements/ holds the statement files (one CSV per account) you can upload.
