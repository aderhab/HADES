"""
HADES reproduction -- R-8 — TRADES variants vs PGD-AT  *(R1.5)*  — **RETRAIN**
Auto-exported from notebooks/hades_reproduction.ipynb (cell 19).
Run in numeric order -- each depends on globals from prior cells,
mirroring the notebook own execution-order guards (e.g. CELL_N_DONE).
"""

T8_PROTOS    = ["http", "tcpother"]      # representative subset to bound cost
T8_EPS_EVAL  = 0.3
T8_FIXED_ASR = 0.5                       # fixed-β TRADES: β = β_max(1-.5)+β_min(.5)
T8_SUB       = 20000

def _subsample_train(proto, n=T8_SUB):
    X = np.load(cfg.data_path(proto, "X_train")).astype(np.float32)
    y = np.load(cfg.data_path(proto, "y_train")).astype(int)
    if n < len(X):
        idx = np.random.default_rng(cfg.seed).choice(len(X), n, replace=False)
        X, y = X[idx], y[idx]
    return X, y

def _coevo_run(proto, fixed_asr=None):
    """Replicates the Cell-5 loop; returns (model, red)."""
    X_tr, y_tr = _subsample_train(proto)
    base = TransformerDetector().to(DEVICE); m = TransformerWithLoRA(base).to(DEVICE)
    red  = RedAgent(m, proto); blue = BlueAgent(m, X_tr, y_tr)
    buf  = ExperienceBuffer(cfg.coevo_buf_size)
    for _ in range(cfg.coevo_generations):
        blue.red_eps = red.eps
        X_adv, y_adv, s_idx, asr, pi_sel = red.generate(X_tr, y_tr)
        blue.train_step(X_adv, y_adv, buf, fixed_asr if fixed_asr is not None else asr)
        red.update(s_idx, asr, pi_sel)
        if red.maybe_escalate(asr):
            blue.red_eps = red.eps
        buf.add(X_adv, y_adv)
    return m, red

def _pgd_at_run(proto):
    X_tr, y_tr = _subsample_train(proto)
    base = TransformerDetector().to(DEVICE); m = TransformerWithLoRA(base).to(DEVICE)
    opt  = torch.optim.Adam(m.lora_parameters(), lr=cfg.coevo_lr)
    eps  = cfg.eps_max
    for _ in range(cfg.coevo_generations):
        perm = np.random.permutation(len(X_tr))
        for i in range(0, len(X_tr), cfg.coevo_batch_size):
            j  = perm[i:i + cfg.coevo_batch_size]
            xb = torch.FloatTensor(X_tr[j]).to(DEVICE); yb = torch.LongTensor(y_tr[j]).to(DEVICE)
            x_adv = pgd(m, xb, yb, eps, steps=cfg.trades_inner_steps).detach()
            m.train(); opt.zero_grad()
            F.cross_entropy(m(x_adv), yb).backward()
            torch.nn.utils.clip_grad_norm_(m.lora_parameters(), cfg.trades_max_grad_norm)
            opt.step()
    return m

rows = []
afns8 = _make_attack_fns(T8_EPS_EVAL)
for proto in T8_PROTOS:
    runners = [("trades_adaptive", lambda p: _coevo_run(p)[0]),
               ("trades_fixed",    lambda p: _coevo_run(p, fixed_asr=T8_FIXED_ASR)[0]),
               ("pgd_at",          _pgd_at_run)]
    for mode, fn in runners:
        m = fn(proto)
        Xte, yte = _load_test(proto, n=2000)
        Xt = torch.FloatTensor(Xte).to(DEVICE); yt = torch.LongTensor(yte).to(DEVICE)
        phi = _eval_phi_at_eps(m, proto, Xt, yt, yte, afns8,
                               STRATEGY_NAMES, EXP3_WEIGHTS, N_STRATEGIES)
        rows.append(dict(protocol=proto, mode=mode, phi=phi))
        print(f"  {proto:10s} {mode:16s} Φ@{T8_EPS_EVAL}={phi:.4f}")
df_trades = pd.DataFrame(rows)
df_trades.to_csv(RESULTS / "rev_trades_variants.csv", index=False)
print("saved -> rev_trades_variants.csv")