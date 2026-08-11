"""
HADES reproduction -- R2-1 — Multi-seed Exp3 (γ, c) grid: mean / std / collapse frequency  (Point 1)
Auto-exported from notebooks/hades_reproduction.ipynb (cell 21).
Run in numeric order -- each depends on globals from prior cells,
mirroring the notebook own execution-order guards (e.g. CELL_N_DONE).
"""

R2_1_SEEDS    = [0, 1, 2]
R2_1_GAMMAS   = [0.01, 0.03, 0.10]
R2_1_CS       = [1.0, 3.0, 5.0]           # c must stay in [0.5, 5.0] (RedAgent sanity check)
R2_1_PROTOS   = ["tcpother", "ssh"]        # heterogeneous + clean, matches R-9
R2_1_COLLAPSE = 0.10                       # phi below this = training collapse
_g0, _c0      = cfg.exp3_gamma, cfg.exp3_eta_amp
afns21        = _make_attack_fns(0.1)
_out21        = RESULTS2 / "rev2_exp3_grid_multiseed.csv"
grid21 = []

n_runs21 = len(R2_1_SEEDS) * len(R2_1_GAMMAS) * len(R2_1_CS) * len(R2_1_PROTOS)
print(f"R2-1: {len(R2_1_SEEDS)} seeds x {len(R2_1_GAMMAS)} gamma x {len(R2_1_CS)} c "
      f"x {len(R2_1_PROTOS)} protocols = {n_runs21} co-evolution runs.")

try:
    for seed in R2_1_SEEDS:
        for g, c in itertools.product(R2_1_GAMMAS, R2_1_CS):
            cfg.exp3_gamma, cfg.exp3_eta_amp = g, c
            for proto in R2_1_PROTOS:
                set_seed(seed)
                m, red = _coevo_run(proto)
                Xte, yte = _load_test(proto, n=2000, seed=seed)
                Xt = torch.FloatTensor(Xte).to(DEVICE); yt = torch.LongTensor(yte).to(DEVICE)
                phi = _eval_phi_at_eps(m, proto, Xt, yt, yte, afns21,
                                       STRATEGY_NAMES, EXP3_WEIGHTS, N_STRATEGIES)
                grid21.append(dict(seed=seed, gamma=g, c=c, protocol=proto,
                                   phi=phi, entropy_nats=red.entropy(),
                                   collapsed=int(phi < R2_1_COLLAPSE)))
                del m; gc.collect()
                if torch.cuda.is_available(): torch.cuda.empty_cache()
            print(f"  seed={seed} gamma={g:<5} c={c:<4} done")
        pd.DataFrame(grid21).to_csv(_out21, index=False)   # checkpoint after each seed
finally:
    cfg.exp3_gamma, cfg.exp3_eta_amp = _g0, _c0
    set_seed(cfg.seed)
    print(f"restored gamma={_g0}, c={_c0}, seed={cfg.seed}")

df_exp3_ms = pd.DataFrame(grid21)
summary21 = (df_exp3_ms.groupby(["gamma", "c"])
             .agg(phi_mean=("phi", "mean"), phi_std=("phi", "std"),
                  collapse_freq=("collapsed", "mean"), n=("phi", "size"))
             .reset_index())
print(summary21.to_string(index=False,
      formatters={"phi_mean": "{:.4f}".format, "phi_std": "{:.4f}".format,
                  "collapse_freq": "{:.2f}".format}))
df_exp3_ms.to_csv(_out21, index=False)
summary21.to_csv(RESULTS2 / "rev2_exp3_grid_summary.csv", index=False)
print("saved -> rev2_exp3_grid_multiseed.csv, rev2_exp3_grid_summary.csv")