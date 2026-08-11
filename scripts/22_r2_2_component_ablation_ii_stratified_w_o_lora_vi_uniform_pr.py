"""
HADES reproduction -- R2-2 — Component ablation (ii) stratified w/o LoRA, (vi) uniform-prior Exp3  (Point 2)
Auto-exported from notebooks/hades_reproduction.ipynb (cell 22).
Run in numeric order -- each depends on globals from prior cells,
mirroring the notebook own execution-order guards (e.g. CELL_N_DONE).
"""

R2_2_PROTOS = ["http", "tcpother"]
EPS_A2      = 0.1
afns22      = _make_attack_fns(EPS_A2)

class BlueAgentFullFT(BlueAgent):
    """BlueAgent variant that updates ALL parameters (full fine-tuning)
    instead of LoRA-only. Ablation (ii): stratified detector w/o LoRA."""
    def __init__(self, model, X_ref, y_ref, red_eps=None):
        self.red_eps = red_eps if red_eps is not None else cfg.eps_start
        self._X_ref, self._y_ref = X_ref, y_ref
        for p in model.parameters():
            p.requires_grad_(True)
        self.model   = model
        self.opt     = torch.optim.AdamW(model.parameters(), lr=cfg.coevo_lr,
                                         weight_decay=cfg.weight_decay)
        self.best_f1 = -1.0
        self.best_sd = self._lora_state()
        self._snapshots = []

    def _lora_state(self):
        # Overridden: snapshot ALL params (checkpoint()/TLA/restore_best
        # all key off this one method, so overriding it is sufficient).
        return {k: v.clone() for k, v in self.model.state_dict().items()}


class RedAgentUniformPrior(RedAgent):
    """RedAgent with a uniform Exp3 initial prior (no severity bias).
    Ablation (vi): uniform-prior Exp3."""
    @staticmethod
    def _sig_prior(proto):
        return np.ones(K)


def _coevo_run_full_ft(proto):
    """(ii) — identical harness to _coevo_run (R-8), full fine-tune, no LoRA."""
    X_tr, y_tr = _subsample_train(proto)
    m    = TransformerDetector().to(DEVICE)     # NOTE: no TransformerWithLoRA wrap
    red  = RedAgent(m, proto)
    blue = BlueAgentFullFT(m, X_tr, y_tr)
    buf  = ExperienceBuffer(cfg.coevo_buf_size)
    for _ in range(cfg.coevo_generations):
        blue.red_eps = red.eps
        X_adv, y_adv, s_idx, asr, pi_sel = red.generate(X_tr, y_tr)
        blue.train_step(X_adv, y_adv, buf, asr)
        red.update(s_idx, asr, pi_sel)
        if red.maybe_escalate(asr):
            blue.red_eps = red.eps
        buf.add(X_adv, y_adv)
    return m, red


def _coevo_run_uniform_prior(proto):
    """(vi) — identical harness to _coevo_run (R-8), uniform Exp3 prior."""
    X_tr, y_tr = _subsample_train(proto)
    base = TransformerDetector().to(DEVICE); m = TransformerWithLoRA(base).to(DEVICE)
    red  = RedAgentUniformPrior(m, proto)
    blue = BlueAgent(m, X_tr, y_tr)
    buf  = ExperienceBuffer(cfg.coevo_buf_size)
    for _ in range(cfg.coevo_generations):
        blue.red_eps = red.eps
        X_adv, y_adv, s_idx, asr, pi_sel = red.generate(X_tr, y_tr)
        blue.train_step(X_adv, y_adv, buf, asr)
        red.update(s_idx, asr, pi_sel)
        if red.maybe_escalate(asr):
            blue.red_eps = red.eps
        buf.add(X_adv, y_adv)
    return m, red


abl2 = []
for proto in R2_2_PROTOS:
    m, red = _coevo_run_full_ft(proto)
    Xte, yte = _load_test(proto, n=2000)
    Xt = torch.FloatTensor(Xte).to(DEVICE); yt = torch.LongTensor(yte).to(DEVICE)
    phi = _eval_phi_at_eps(m, proto, Xt, yt, yte, afns22,
                           STRATEGY_NAMES, EXP3_WEIGHTS, N_STRATEGIES)
    abl2.append(dict(config="ii_strat_no_lora", protocol=proto, phi=phi))
    print(f"  (ii) {proto:10s} Phi={phi:.4f}")
    del m; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

for proto in R2_2_PROTOS:
    m, red = _coevo_run_uniform_prior(proto)
    Xte, yte = _load_test(proto, n=2000)
    Xt = torch.FloatTensor(Xte).to(DEVICE); yt = torch.LongTensor(yte).to(DEVICE)
    phi = _eval_phi_at_eps(m, proto, Xt, yt, yte, afns22,
                           STRATEGY_NAMES, EXP3_WEIGHTS, N_STRATEGIES)
    abl2.append(dict(config="vi_uniform_prior_exp3", protocol=proto, phi=phi))
    print(f"  (vi) {proto:10s} Phi={phi:.4f}")
    del m; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

df_abl2 = pd.DataFrame(abl2)
print(df_abl2.to_string(index=False, formatters={"phi": "{:.4f}".format}))
df_abl2.to_csv(RESULTS2 / "rev2_component_ablation_ii_vi.csv", index=False)
print("saved -> rev2_component_ablation_ii_vi.csv "
      "(merge with rev_component_ablation.csv for the full i-vii table)")