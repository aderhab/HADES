"""
HADES reproduction -- R-6 — LoRA rank sweep r∈{4,16,32}  *(R1.4, R2.1, R4.4)*  — **RETRAIN**
Auto-exported from notebooks/hades_reproduction.ipynb (cell 17).
Run in numeric order -- each depends on globals from prior cells,
mirroring the notebook own execution-order guards (e.g. CELL_N_DONE).
"""

RANKS = [4, 16, 32]
EPS_R = 0.1
_orig_rank = cfg.lora_rank
afns = _make_attack_fns(EPS_R)
rows = []
try:
    for r in RANKS:
        cfg.lora_rank = r
        for proto in PROTOCOLS:
            save_path = train_protocol(proto, force=True)   # returns checkpoint Path
            model     = _load_lora_checkpoint(save_path)     # rebuild+load at current rank
            X, y  = _load_test(proto, n=2000)
            Xt = torch.FloatTensor(X).to(DEVICE); yt = torch.LongTensor(y).to(DEVICE)
            phi = _eval_phi_at_eps(model, proto, Xt, yt, y, afns,
                                   STRATEGY_NAMES, EXP3_WEIGHTS, N_STRATEGIES)
            n_par = model.count_lora_params() if hasattr(model, "count_lora_params") else -1
            rows.append(dict(rank=r, protocol=proto, lora_params=n_par, phi=phi))
finally:
    cfg.lora_rank = _orig_rank
    print(f"restored cfg.lora_rank = {_orig_rank}  (re-run Cell 2 to restore r=8 checkpoints)")
    _restore_ckpts()
df_rank = pd.DataFrame(rows)
print(df_rank.pivot_table(index="rank", values=["lora_params", "phi"]).to_string())
df_rank.to_csv(RESULTS / "rev_rank_sweep.csv", index=False)
print("saved -> rev_rank_sweep.csv")