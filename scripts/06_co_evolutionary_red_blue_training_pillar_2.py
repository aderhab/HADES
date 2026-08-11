"""
HADES reproduction -- Co-Evolutionary Red-Blue Training  (Pillar 2)
Auto-exported from notebooks/hades_reproduction.ipynb (cell 6).
Run in numeric order -- each depends on globals from prior cells,
mirroring the notebook own execution-order guards (e.g. CELL_N_DONE).
"""

# ═══════════════════════════════════════════════════════════════════════════
# HADES — Cell 6: Co-Evolutionary Red-Blue Training  (Pillar 2)
# Implements:
#   §3.2  RedAgent — Exp3 bandit strategy selection
#   §3.2  BlueAgent — LoRA-only ASR-Adaptive TRADES
#   §3.2  Co-evolution loop: T=50 gens, G=15 steps/gen
#   §3.2  Immune / plateau stopping criteria
#   §3.1  Temporal LoRA Averaging (TLA, window=5)
#   Def. defportfolio  Φ_portfolio = min_p R^F1_{a,ε}(f_p)
# ═══════════════════════════════════════════════════════════════════════════

if 'CELL_4_DONE' not in globals():
    raise RuntimeError("Run Cell 4 first (Protocol Router & Evaluation).")
if router is None:
    raise RuntimeError("router is None — re-run Cell 4.")

import copy, gc, json, time, shutil

if not hasattr(cfg, 'lambda_conf'):
    print("  ⚠️  cfg.lambda_conf not found — defaulting to 0.05")
    cfg.lambda_conf = 0.05

# ═══════════════════════════════════════════════════════════════════════════
# Strategy pool  A = {a_1, …, a_K},  K = 9
# ═══════════════════════════════════════════════════════════════════════════

STRATEGY_POOL = [
    ("FGSM-1.0",  "fgsm",  1.00),
    ("FGSM-2.0",  "fgsm",  2.00),
    ("PGD7-1.0",  "pgd",   1.00,  7),
    ("PGD7-2.0",  "pgd",   2.00,  7),
    ("PGD10-1.0", "pgd",   1.00, 10),
    ("PGD20-1.0", "pgd",   1.00, 20),
    ("PGD20-2.0", "pgd",   2.00, 20),
    ("PGD40-1.0", "pgd",   1.00, 40),
    ("PGD40-2.0", "pgd",   2.00, 40),
]

K = len(STRATEGY_POOL)

# Protocols evaluated with PGD (instead of FGSM) at reference ε (mirrors Cell 4)
_PGD_PROTOCOLS = {"ssh", "dns"}


# ═══════════════════════════════════════════════════════════════════════════
# RedAgent
# ═══════════════════════════════════════════════════════════════════════════

class RedAgent:
    """
    Adaptive adversary (§3.2): Exp3 bandit over K attack strategies.

    Exp3 learning rate (eq. exp3_eta):
        η = amp × √(ln K / KT)
    amp=3.0 is a finite-horizon practical rate (must be disclosed in §3.2).
    Uniform prior would give w = 1.0 for all K; biased prior from _sig_prior
    must also be disclosed.
    """

    def __init__(self, model: nn.Module, proto: str = ""):
        self.model  = model
        self._proto = proto
        self.w      = self._sig_prior(proto)
        if not (0.5 <= cfg.exp3_eta_amp <= 5.0):
            raise ValueError(
                f"exp3_eta_amp={cfg.exp3_eta_amp} outside sanity bounds [0.5, 5.0]. "
                "Paper documents 3.0 as the finite-horizon practical rate."
            )
        self.eta   = (cfg.exp3_eta_amp
                      * np.sqrt(np.log(K) / (K * cfg.coevo_generations)))
        self.eps   = cfg.eps_start
        self._weak = 0

    @staticmethod
    def _sig_prior(proto: str) -> np.ndarray:
        """
        Exp3 initial weights biased by attack severity from attack_signatures.json.
        STRATEGY_POOL indices:
          FGSM-1.0(0), FGSM-2.0(1), PGD7-1.0(2), PGD7-2.0(3),
          PGD10-1.0(4), PGD20-1.0(5), PGD20-2.0(6), PGD40-1.0(7), PGD40-2.0(8)
        NOTE: paper §3.2 implies uniform initialisation — biased prior must be disclosed.
        """
        w    = np.ones(K)
        sigs = _PROTO_SIGNATURES.get(proto, [])
        if not sigs:
            return w
        high_ratio = (sum(1 for s in sigs if s.get("severity", "").upper() == "HIGH")
                      / len(sigs))
        for i in [6, 7, 8]:   # PGD20-2.0, PGD40-1.0, PGD40-2.0
            w[i] += high_ratio * 2.0
        w[0] = max(0.3, w[0] - high_ratio)
        w[1] = max(0.3, w[1] - high_ratio)
        print(f"  sig_prior  {proto:10s}  high_ratio={high_ratio:.2f}  "
              f"top_strat={STRATEGY_POOL[int(w.argmax())][0]}")
        return w

    @property
    def pi(self) -> np.ndarray:
        p = self.w / self.w.sum()
        return (1 - cfg.exp3_gamma) * p + cfg.exp3_gamma / K

    def _generate_adv(self, X: np.ndarray, y: np.ndarray,
                      method: str, eps: float,
                      pgd_steps: int = 7, n_restarts: int = 3,
                      proto: str = "") -> np.ndarray:
        self.model.eval()
        X_t = torch.FloatTensor(X).to(DEVICE)
        y_t = torch.LongTensor(y).to(DEVICE)

        if method == "fgsm":
            return fgsm(self.model, X_t, y_t, eps, proto=proto).cpu().numpy()

        # Multi-restart PGD: keep worst-case (highest loss) per sample
        best_adv  = None
        best_loss = None
        alpha     = 2.5 * eps / pgd_steps

        for _ in range(n_restarts):
            x_adv = pgd(self.model, X_t, y_t, eps,
                        steps=pgd_steps, alpha=alpha, proto=proto)
            with torch.no_grad():
                per_loss = F.cross_entropy(self.model(x_adv), y_t,
                                           reduction='none')
            if best_adv is None:
                best_adv  = x_adv
                best_loss = per_loss
            else:
                mask     = per_loss > best_loss
                mask_2d  = mask.unsqueeze(1).expand_as(best_adv)
                best_adv  = torch.where(mask_2d, x_adv, best_adv)
                best_loss = torch.where(mask, per_loss, best_loss)

        return best_adv.cpu().numpy()

    def _asr(self, X_adv: np.ndarray, y: np.ndarray) -> float:
        atk = y == 1
        if atk.sum() < cfg.min_atk_for_asr:
            return float("nan")
        self.model.eval()
        with torch.no_grad():
            preds = torch.argmax(
                self.model(torch.FloatTensor(X_adv[atk]).to(DEVICE)), dim=1
            ).cpu().numpy()
        return float((preds != y[atk]).mean())

    def generate(self, X: np.ndarray, y: np.ndarray,
                 n: int = 1000) -> tuple:
        """Sample strategy a_t ~ π_t, generate adversarial batch, compute ASR."""
        pi_now      = self.pi
        idx         = np.random.choice(K, p=pi_now)
        pi_selected = float(pi_now[idx])
        strat       = STRATEGY_POOL[idx]
        eps         = self.eps * strat[2]
        steps       = strat[3] if len(strat) > 3 else 7
        sub         = np.random.choice(len(X), min(n, len(X)), replace=False)
        X_adv = self._generate_adv(X[sub], y[sub], strat[1], eps, steps,
                                   proto=self._proto)
        asr   = self._asr(X_adv, y[sub])
        return X_adv, y[sub], idx, asr, pi_selected

    def update(self, idx: int, asr: float, pi_selected: float):
        if np.isnan(asr):
            return
        r          = float(np.clip(asr, 0.0, 1.0))
        g_hat      = np.zeros(K)
        g_hat[idx] = r / max(pi_selected, 1e-8)
        self.w    *= np.exp(self.eta * g_hat)
        self.w     = np.clip(self.w, 1e-9, None)

    def maybe_escalate(self, asr: float) -> bool:
        if np.isnan(asr) or asr < cfg.asr_escalate_floor:
            self._weak += 1
        else:
            self._weak = 0
        if self._weak >= cfg.eps_escalate_patience and self.eps < cfg.eps_max:
            self.eps   = min(self.eps + cfg.eps_escalate_by, cfg.eps_max)
            self._weak = 0
            return True
        return False

    def entropy(self) -> float:
        """Shannon entropy in nats.  Max = ln(K) = ln(9) ≈ 2.197."""
        p = self.pi
        return float(-np.sum(p * np.log(np.maximum(p, 1e-9))))


# ═══════════════════════════════════════════════════════════════════════════
# Reservoir experience buffer
# ═══════════════════════════════════════════════════════════════════════════

class ExperienceBuffer:
    """Reservoir sampling over historical adversarial examples."""

    def __init__(self, maxsize: int = 5000):
        self.X       = None
        self.y       = None
        self.n_seen  = 0
        self.maxsize = maxsize

    def add(self, X: np.ndarray, y: np.ndarray):
        if self.X is None:
            take   = min(len(X), self.maxsize)
            self.X = X[:take].copy()
            self.y = y[:take].copy()
            self.n_seen = take
            for i in range(take, len(X)):
                self.n_seen += 1
                j = np.random.randint(0, self.n_seen)
                if j < self.maxsize:
                    self.X[j] = X[i]
                    self.y[j] = y[i]
        else:
            for i in range(len(X)):
                self.n_seen += 1
                j = np.random.randint(0, self.n_seen)
                if len(self.X) < self.maxsize:
                    self.X = np.vstack([self.X, X[i:i + 1]])
                    self.y = np.append(self.y, y[i])
                elif j < self.maxsize:
                    self.X[j] = X[i]
                    self.y[j] = y[i]

    def sample(self, n: int) -> tuple:
        if self.X is None or len(self.X) == 0:
            return None, None
        idx = np.random.choice(len(self.X), min(n, len(self.X)), replace=False)
        return self.X[idx], self.y[idx]

    def __len__(self):
        return len(self.X) if self.X is not None else 0


# ═══════════════════════════════════════════════════════════════════════════
# BlueAgent
# ═══════════════════════════════════════════════════════════════════════════

class BlueAgent:
    """Defender (§3.2): LoRA-only ASR-Adaptive TRADES gradient steps."""

    def __init__(self, model: nn.Module,
                 X_ref: np.ndarray, y_ref: np.ndarray,
                 red_eps: float = None):
        self.red_eps = red_eps if red_eps is not None else cfg.eps_start
        self._X_ref  = X_ref
        self._y_ref  = y_ref

        for name, p in model.named_parameters():
            p.requires_grad_("lora_" in name.lower())
        self.model   = model
        self.opt     = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=cfg.coevo_lr,
            weight_decay=cfg.weight_decay)
        self.best_f1 = -1.0
        self.best_sd = self._lora_state()
        self._snapshots: list = []

    def _lora_state(self) -> dict:
        return {k: v.clone() for k, v in self.model.state_dict().items()
                if "lora_" in k.lower()}

    def train_step(self, X_adv: np.ndarray, y_adv: np.ndarray,
                   buf: ExperienceBuffer, asr: float) -> float:
        """G gradient steps with ASR-Adaptive TRADES (eq. trades)."""
        asr_c = float(np.clip(asr if not np.isnan(asr) else 0.0, 0.0, 1.0))
        beta  = cfg.trades_beta_max * (1.0 - asr_c) + cfg.trades_beta_min * asr_c

        X_buf, y_buf = buf.sample(int(len(X_adv) * cfg.buf_mix))
        if X_buf is not None:
            X_tr = np.vstack([X_adv, X_buf])
            y_tr = np.concatenate([y_adv, y_buf])
        else:
            X_tr, y_tr = X_adv, y_adv

        X_t        = torch.FloatTensor(X_tr).to(DEVICE)
        y_t        = torch.LongTensor(y_tr).to(DEVICE)
        total_loss = 0.0
        eps_inner  = min(self.red_eps, cfg.eps_max)
        alpha_i    = 2.5 * eps_inner / cfg.trades_inner_steps

        for _ in range(cfg.coevo_steps_per_gen):
            perm    = torch.randperm(len(X_t))
            ep_loss = 0.0
            nb      = 0
            for i in range(0, len(X_t), cfg.coevo_batch_size):
                xb  = X_t[perm[i:i + cfg.coevo_batch_size]]
                yb  = y_t[perm[i:i + cfg.coevo_batch_size]]

                self.model.eval()
                with torch.no_grad():
                    p_clean = F.softmax(self.model(xb), dim=1).detach()

                delta = torch.empty_like(xb).uniform_(-eps_inner, eps_inner)
                for _ in range(cfg.trades_inner_steps):
                    delta = delta.detach().requires_grad_(True)
                    with torch.enable_grad():
                        kl = F.kl_div(
                            F.log_softmax(self.model(xb + delta), dim=1),
                            p_clean,
                            reduction="batchmean", log_target=False)
                        kl.backward()
                    with torch.no_grad():
                        delta = (delta + alpha_i * delta.grad.sign()
                                 ).clamp(-eps_inner, eps_inner)
                x_adv_i = (xb + delta.detach()).clamp(-5.0, 5.0)

                self.model.train()
                l_ce = F.cross_entropy(self.model(xb), yb)
                logits_adv = self.model(x_adv_i)
                l_kl = F.kl_div(
                    F.log_softmax(logits_adv, dim=1),
                    p_clean,
                    reduction="batchmean", log_target=False)

                p_adv    = torch.softmax(logits_adv, dim=1)[:, 1].clamp(1e-7, 1 - 1e-7)
                is_hard  = (p_adv > 0.30) & (p_adv < 0.70)
                if is_hard.sum() > 0:
                    H_hard = -(  p_adv[is_hard]       * p_adv[is_hard].log()
                               + (1 - p_adv[is_hard]) * (1 - p_adv[is_hard]).log())
                    l_conf = -H_hard.mean()
                    loss   = l_ce + (1.0 / beta) * l_kl + cfg.lambda_conf * l_conf
                else:
                    loss   = l_ce + (1.0 / beta) * l_kl

                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in self.model.parameters() if p.requires_grad], 1.0)
                self.opt.step()
                ep_loss += loss.item()
                nb      += 1
            total_loss += ep_loss / max(nb, 1)

        return total_loss / cfg.coevo_steps_per_gen

    def eval_f1(self, X: np.ndarray, y: np.ndarray) -> float:
        self.model.eval()
        X_t   = torch.FloatTensor(X).to(DEVICE)
        preds = []
        with torch.no_grad():
            for i in range(0, len(X_t), cfg.batch_size):
                probs = torch.softmax(
                    self.model(X_t[i:i + cfg.batch_size]), dim=1)[:, 1]
                preds.append((probs >= cfg.clf_threshold).long().cpu().numpy())
        return float(f1_score(y, np.concatenate(preds), zero_division=0))

    def checkpoint(self, f1_ref: float, gen: int) -> float:
        """Save LoRA snapshot, maintain TLA window, promote best."""
        snap = self._lora_state()
        self._snapshots.append(snap)
        if len(self._snapshots) > cfg.tla_window:
            self._snapshots.pop(0)

        if f1_ref > self.best_f1:
            self.best_f1 = f1_ref
            self.best_sd = snap

        f1_tla = 0.0
        if (gen >= cfg.tla_start_gen
                and len(self._snapshots) == cfg.tla_window):
            tla_sd = {k: torch.stack([s[k] for s in self._snapshots]).mean(0)
                      for k in self._snapshots[0]}
            saved  = self._lora_state()
            sd     = self.model.state_dict()
            sd.update(tla_sd)
            self.model.load_state_dict(sd)
            f1_tla = self.eval_f1(self._X_ref, self._y_ref)
            if f1_tla > self.best_f1:
                self.best_f1 = f1_tla
                self.best_sd = tla_sd
                print(f"    TLA promoted  F1={f1_tla:.4f}")
            sd.update(saved)
            self.model.load_state_dict(sd)
        return f1_tla

    def restore_best(self):
        if self.best_sd:
            sd = self.model.state_dict()
            sd.update(self.best_sd)
            self.model.load_state_dict(sd)


# ═══════════════════════════════════════════════════════════════════════════
# Stopping criteria
# ═══════════════════════════════════════════════════════════════════════════

def _is_immune(hist: list, min_gen: int, window: int, threshold: float) -> bool:
    if len(hist) < min_gen:
        return False
    return all(h["asr"] < threshold for h in hist[-window:])


def _is_plateau(hist: list, window: int, tol: float, min_gens) -> bool:
    if min_gens is None:
        return False
    if len(hist) < max(window + 1, min_gens):
        return False
    r_asr = [h["asr"]    for h in hist[-window:]]
    r_f1  = [h["f1_ref"] for h in hist[-window:]]
    return ((max(r_asr) - min(r_asr) < tol) and
            (max(r_f1)  - min(r_f1)  < tol))


def _load_static_model(proto: str) -> nn.Module:
    static_path = cfg.models_dir / "tier1" / f"{proto}_static_baseline.pt"
    if static_path.exists():
        return _load_lora_checkpoint(static_path)
    print(f"  ⚠️  {proto}: static_baseline.pt not found — "
          f"falling back to lora_adversarial (delta will be 0)")
    return _load_lora_checkpoint(cfg.model_path(proto, "lora_adversarial"))


def _eval_on_adv(model: nn.Module,
                 X_adv: np.ndarray, y: np.ndarray) -> float:
    preds = []
    for i in range(0, len(X_adv), cfg.batch_size):
        xb = torch.FloatTensor(X_adv[i:i + cfg.batch_size]).to(DEVICE)
        with torch.no_grad():
            probs = torch.softmax(model(xb), dim=1)[:, 1]
            preds.append((probs >= cfg.clf_threshold).long().cpu().numpy())
    return float(f1_score(y, np.concatenate(preds), zero_division=0))


# ═══════════════════════════════════════════════════════════════════════════
# Main co-evolution loop
# ═══════════════════════════════════════════════════════════════════════════

print("HADES Cell 6 — Co-Evolutionary Red-Blue Training (Pillar 2)")
eta_base = np.sqrt(np.log(K) / K / cfg.coevo_generations)
eta_used = cfg.exp3_eta_amp * eta_base
print(f"  K={K} strategies  T={cfg.coevo_generations} gens  "
      f"G={cfg.coevo_steps_per_gen} steps/gen")
print(f"  ── Exp3 rate ──────────────────────────────────────────────────────")
print(f"  η_theory = √(ln K / KT) = {eta_base:.4f}  (regret-optimal, amp=1.0)")
print(f"  η_used   = {cfg.exp3_eta_amp}×η_theory  = {eta_used:.4f}  "
      f"(finite-horizon amplification; disclose in paper §3.2)")
print(f"  ── Escalation-preservation loss ───────────────────────────────────")
print(f"  λ_conf = {cfg.lambda_conf}  "
      f"(entropy reg. on uncertain-zone flows; paper §3.2 must disclose this term)")
print(f"  ── TLA ────────────────────────────────────────────────────────────")
print(f"  tla_window={cfg.tla_window}  tla_start_gen={cfg.tla_start_gen}  "
      f"(disclose in paper §3.1/§3.2)")

t0 = time.time()

coevo_history: dict = {}
rows_compare:  list = []
exp3_pi:       dict = {}

for proto in router.active_protocols():
    print(f"\n{'═'*70}")
    print(f"  Protocol: {proto.upper()}")
    print(f"{'═'*70}")

    X_tr = np.load(cfg.data_path(proto, "X_train"))
    y_tr = np.load(cfg.data_path(proto, "y_train"))
    X_te = np.load(cfg.data_path(proto, "X_test"))
    y_te = np.load(cfg.data_path(proto, "y_test"))

    if y_tr.mean() < cfg.min_atk_ratio:
        print(f"  ⚠  attack ratio {y_tr.mean()*100:.2f}% < "
              f"{cfg.min_atk_ratio*100:.0f}% — saving static checkpoint")
        torch.save(router.models[proto].state_dict(),
                   cfg.model_path(proto, "lora_coevo"))
        coevo_history[proto] = []
        continue

    X_val_all = np.load(cfg.data_path(proto, "X_val"))
    y_val_all = np.load(cfg.data_path(proto, "y_val"))
    rng_ref   = np.random.default_rng(cfg.seed)
    idx_ref   = rng_ref.choice(len(X_val_all),
                                min(cfg.coevo_eval_n, len(X_val_all)),
                                replace=False)
    X_ref = X_val_all[idx_ref]
    y_ref = y_val_all[idx_ref]

    buf     = ExperienceBuffer(cfg.coevo_buf_size)
    buf_idx = np.random.choice(len(X_tr), min(500, len(X_tr)), replace=False)
    buf.add(X_tr[buf_idx], y_tr[buf_idx])

    blue_model = copy.deepcopy(router.models[proto])
    blue_model.remove_all_hooks()
    blue_model._register_attn_hooks()
    blue = BlueAgent(blue_model, X_ref=X_ref, y_ref=y_ref, red_eps=cfg.eps_start)
    red  = RedAgent(blue.model, proto=proto)

    # Static F1 for promotion comparison (proto="" disables sig_masks → fair eval)
    static_ref         = _load_static_model(proto)
    X_ref_adv_static   = pgd(
        static_ref,
        torch.FloatTensor(X_ref).to(DEVICE),
        torch.LongTensor(y_ref).to(DEVICE),
        cfg.eps_eval, steps=40, proto="").cpu().numpy()
    f1_static = _eval_on_adv(static_ref, X_ref_adv_static, y_ref)
    static_ref.remove_all_hooks()
    del static_ref
    print(f"  static F1 @ ε={cfg.eps_eval}: {f1_static:.4f}")

    torch.save(router.models[proto].state_dict(),
               cfg.model_path(proto, "lora_base"))

    hist: list = []

    for gen in range(1, cfg.coevo_generations + 1):
        blue.red_eps = red.eps

        X_adv, y_adv, s_idx, asr, pi_sel = red.generate(X_tr, y_tr)
        loss = blue.train_step(X_adv, y_adv, buf, asr)

        # Reference adversarial eval at fixed ε_ref; proto= disables sig_masks
        if proto in _PGD_PROTOCOLS:
            X_ref_adv = pgd(
                blue.model,
                torch.FloatTensor(X_ref).to(DEVICE),
                torch.LongTensor(y_ref).to(DEVICE),
                cfg.eps_eval, steps=7, proto=proto).cpu().numpy()
        else:
            X_ref_adv = fgsm(
                blue.model,
                torch.FloatTensor(X_ref).to(DEVICE),
                torch.LongTensor(y_ref).to(DEVICE),
                cfg.eps_eval, proto=proto).cpu().numpy()

        f1_ref   = blue.eval_f1(X_ref_adv, y_ref)
        f1_clean = blue.eval_f1(X_ref, y_ref)
        f1_tla   = blue.checkpoint(f1_ref, gen)

        red.update(s_idx, asr, pi_sel)
        escalated = red.maybe_escalate(asr)
        if escalated:
            blue.red_eps = red.eps

        buf.add(X_adv, y_adv)

        hist.append({
            "gen":         gen,
            "strategy":    STRATEGY_POOL[s_idx][0],
            "eps":         red.eps,
            "asr":         float(asr) if not np.isnan(asr) else 0.0,
            "f1_ref":      f1_ref,
            "f1_tla":      f1_tla,
            "f1_clean":    f1_clean,
            "loss":        loss,
            "H_pi":        red.entropy(),
            "best_f1":     blue.best_f1,
            "lambda_conf": cfg.lambda_conf,
        })

        asr_str = f"{asr:.4f}" if not np.isnan(asr) else "NaN"
        print(f"  gen={gen:3d}  {STRATEGY_POOL[s_idx][0]:10s}  "
              f"ASR={asr_str}  F1_ref={f1_ref:.4f}  "
              f"F1_clean={f1_clean:.4f}  "
              f"H(π)={red.entropy():.3f}  ε={red.eps:.3f}"
              + ("  ε↑" if escalated else ""))

        if (cfg.immune_min_gen is not None
                and _is_immune(hist, cfg.immune_min_gen,
                               cfg.immune_window, cfg.immune_threshold)):
            print(f"  🛡  Immune stop at gen={gen}  "
                  f"(ASR < {cfg.immune_threshold} for "
                  f"{cfg.immune_window} gens)")
            break

        if _is_plateau(hist, cfg.conv_window, cfg.conv_tol, cfg.conv_min_gens):
            print(f"  ✓  Plateau convergence at gen={gen}")
            break

    # ── Promotion decision ────────────────────────────────────────────────
    blue.restore_best()

    # proto="" → no sig_mask → fair white-box promotion eval
    X_ref_adv_coevo = pgd(
        blue.model,
        torch.FloatTensor(X_ref).to(DEVICE),
        torch.LongTensor(y_ref).to(DEVICE),
        cfg.eps_eval, steps=40, proto="").cpu().numpy()
    f1_coevo = blue.eval_f1(X_ref_adv_coevo, y_ref)

    ckpt = cfg.model_path(proto, "lora_coevo")
    if f1_coevo >= f1_static - cfg.promotion_delta and blue.best_f1 > 0.0:
        live_sd = router.models[proto].state_dict()
        best_sd = blue.model.state_dict()
        for k in live_sd:
            if "lora_" in k.lower():
                live_sd[k] = best_sd[k].to(DEVICE)
        router.models[proto].load_state_dict(live_sd)
        torch.save(live_sd, ckpt)
        shutil.copy(ckpt, cfg.model_path(proto, "lora_adversarial"))
        # Sentinel flag written after successful promotion so Cell 7 can detect partial runs
        (cfg.models_dir / "tier1" / f"{proto}_coevo_promoted.flag").touch()
        print(f"  ✅ CoEvo promoted  F1_coevo={f1_coevo:.4f} ≥ "
              f"F1_static={f1_static:.4f}")
    else:
        torch.save(router.models[proto].state_dict(), ckpt)
        print(f"  ⚠  Static kept  "
              f"F1_coevo={f1_coevo:.4f} < "
              f"F1_static={f1_static:.4f} − {cfg.promotion_delta}")

    coevo_history[proto] = hist
    exp3_pi[proto]       = red.pi.tolist()

    # ── ΔF1 comparison (Figure 6 / Table 2) ──────────────────────────────
    static_cmp = _load_static_model(proto)
    rng_cmp    = np.random.default_rng(cfg.seed)
    idx_cmp    = rng_cmp.choice(len(X_te), min(2000, len(X_te)), replace=False)
    y_cmp      = y_te[idx_cmp]
    X_cmp_t    = torch.FloatTensor(X_te[idx_cmp]).to(DEVICE)
    y_cmp_t    = torch.LongTensor(y_cmp).to(DEVICE)

    for eps_c in [0.10, 0.20, 0.30, 0.40, 0.50]:
        # proto="" disables sig_masks for fair comparison across both models
        X_adv_coevo  = pgd(router.models[proto], X_cmp_t, y_cmp_t,
                           eps_c, steps=40, proto="").cpu().numpy()
        X_adv_static = pgd(static_cmp,           X_cmp_t, y_cmp_t,
                           eps_c, steps=40, proto="").cpu().numpy()
        rows_compare.append({
            "protocol": proto,
            "eps":      eps_c,
            "f1_static": round(_eval_on_adv(static_cmp,             X_adv_static, y_cmp), 4),
            "f1_coevo":  round(_eval_on_adv(router.models[proto],   X_adv_coevo,  y_cmp), 4),
            "delta_f1":  round(_eval_on_adv(router.models[proto],   X_adv_coevo,  y_cmp)
                               - _eval_on_adv(static_cmp,           X_adv_static, y_cmp), 4),
        })

    static_cmp.remove_all_hooks()
    del static_cmp
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ═══════════════════════════════════════════════════════════════════════════
# Portfolio robustness  (Def. defportfolio)
# ═══════════════════════════════════════════════════════════════════════════

print("\n── Portfolio Robustness (Def. defportfolio) ──")
proto_robustness = {}
for proto, hist in coevo_history.items():
    if not hist:
        continue
    last = hist[-1]
    if last["f1_clean"] > 0.01:
        r_f1 = min(last["f1_ref"] / last["f1_clean"] * 100.0, 100.0)
    else:
        r_f1 = 0.0
    proto_robustness[proto] = r_f1
    print(f"  {proto.upper():12s}  best R^F1 @ ε_ref = {r_f1:.2f}%")

if proto_robustness:
    bottleneck = min(proto_robustness, key=proto_robustness.get)
    phi        = proto_robustness[bottleneck]
    print(f"\n  Φ_portfolio = {phi:.2f}%  "
          f"(bottleneck: {bottleneck.upper()})  (Def. defportfolio)")

# ── Save artifacts ────────────────────────────────────────────────────────
out_dir = cfg.results_dir
out_dir.mkdir(parents=True, exist_ok=True)

df_compare = pd.DataFrame(rows_compare)
df_compare.to_csv(out_dir / "coevo_vs_static.csv", index=False)
print(f"\n  coevo_vs_static.csv   → {out_dir / 'coevo_vs_static.csv'}")

with open(out_dir / "exp3_weights.json", "w") as f:
    json.dump(exp3_pi, f, indent=2)
print(f"  exp3_weights.json     → {out_dir / 'exp3_weights.json'}")

if not df_compare.empty:
    pivot = df_compare.pivot_table(
        index="protocol", columns="eps",
        values="delta_f1", aggfunc="mean")
    print("\n  ΔF1 (CoEvo − Static):")
    print(pivot.round(4).to_string())

all_rows = [{"protocol": p, **h}
            for p, hist in coevo_history.items() for h in hist]
pd.DataFrame(all_rows).to_csv(out_dir / "coevo_history_all.csv", index=False)
print(f"  coevo_history_all.csv → {out_dir / 'coevo_history_all.csv'}")

print(f"\nCell 6 complete in {(time.time() - t0) / 60:.1f} min")
CELL_6_DONE = True
print("CELL_6_DONE = True")