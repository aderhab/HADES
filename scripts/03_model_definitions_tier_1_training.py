"""
HADES reproduction -- Model Definitions + Tier-1 Training
Auto-exported from notebooks/hades_reproduction.ipynb (cell 3).
Run in numeric order -- each depends on globals from prior cells,
mirroring the notebook own execution-order guards (e.g. CELL_N_DONE).
"""

# ═══════════════════════════════════════════════════════════════════════════
# HADES — Cell 3: Model Definitions + Tier-1 Training
# Implements:
#   §3.1  TransformerDetector + LoRALayer + TransformerWithLoRA
#   Def 1.2  FGSM / PGD adversarial perturbation
#   §3.1  Two-phase training: warmup → LoRA adversarial
#   Rem 1.1  ProtocolAutoencoder for tcpother heterogeneous subspace
#   Cell 3b  Unified baseline (Pillar 1 / Table 1)
#   Cell 3c  EAT baseline (Pillar 2 / Table 2b)
# ═══════════════════════════════════════════════════════════════════════════

if 'CELL_2_DONE' not in globals():
    raise RuntimeError("Run Cell 2 first (Data Pipeline).")

import copy, gc, time, shutil

# ─────────────────────────────────────────────────────────────────────────
# Signature feature masks (attack_signatures.json)
# ─────────────────────────────────────────────────────────────────────────

def _build_sig_mask(proto: str, feat_names: list, top_k: int = 15) -> np.ndarray:
    """
    Build a per-feature gradient scaling mask from attack signature attributions.
    Active features   (top-k by cumulative attribution) → 1.0
    Inactive features → 0.0  (sign(0)=0, excluded from perturbation)
    If no signatures exist for proto, all features are active (mask = 1.0).
    """
    mask = np.full(len(feat_names), 0.0, dtype=np.float32)
    sigs = _PROTO_SIGNATURES.get(proto, [])
    if not sigs:
        mask[:] = 1.0
        return mask
    feat_scores: dict = {}
    for sig in sigs:
        for feat, score in sig.get("key_features_attribution", {}).items():
            feat_scores[feat] = feat_scores.get(feat, 0.0) + float(score)
    top_feats = sorted(feat_scores, key=feat_scores.get, reverse=True)[:top_k]
    fn_idx = {f: i for i, f in enumerate(feat_names)}
    for feat in top_feats:
        if feat in fn_idx:
            mask[fn_idx[feat]] = 1.0
    return mask


def _init_sig_masks(feat_names: list):
    """
    Build and cache signature masks for all protocols via _build_sig_mask.
    Filters out benign baseline signatures before computing attributions.
    """
    global _SIG_MASKS
    _SIG_MASKS = {}
    fn_idx = {f: i for i, f in enumerate(feat_names)}

    for proto in cfg.protocols:
        sigs = [s for s in _PROTO_SIGNATURES.get(proto, [])
                if not s.get('is_benign_baseline', False)]

        feat_scores = {}
        for sig in sigs:
            for feat, score in sig.get("key_features_attribution", {}).items():
                feat_scores[feat] = feat_scores.get(feat, 0.0) + float(score)

        top15  = sorted(feat_scores, key=feat_scores.get, reverse=True)[:15]
        hits   = [f for f in top15 if f in fn_idx]
        misses = [f for f in top15 if f not in fn_idx]
        print(f"  {proto:12s}  hits={len(hits)}  "
              f"misses={misses[:3] if misses else '[]'}")

        # Delegate to _build_sig_mask — single source of truth for mask logic
        _SIG_MASKS[proto] = _build_sig_mask(proto, feat_names)
        n_active = int((_SIG_MASKS[proto] == 1.0).sum())
        print(f"  sig_mask  {proto:10s}  active={n_active}/{len(feat_names)}")


_SIG_MASKS: dict = {}

# ═══════════════════════════════════════════════════════════════════════════
# §3.1 — Model architectures
# ═══════════════════════════════════════════════════════════════════════════

class TransformerDetector(nn.Module):
    """
    Single-protocol flow classifier (§3.1).
    Input:  x ∈ R^d  (d = cfg.input_dim, QuantileTransformer-normalised)
    Output: logits ∈ R^2

    Architecture:
      input_proj (d→e) → TransformerEncoder (L=4, h=4, ff=128) → classifier MLP
      classifier: LayerNorm(e) → Linear(e,f) → ReLU → Dropout → Linear(f,2)

    Param count (d=83, e=64, f=128, L=4):
      input_proj:      83*64  + 64    =  5,376
      pos_embedding:   1*1*64         =     64
      encoder (L=4):   ~141,312
      classifier MLP:  64*128 + 128*2 =  8,448
      Total base:    ~155,200
    """
    def __init__(self):
        super().__init__()
        d, e, h, l, f, p = (cfg.input_dim, cfg.embed_dim, cfg.num_heads,
                             cfg.num_layers, cfg.ff_dim, cfg.dropout)
        self.input_proj    = nn.Linear(d, e)
        self.pos_embedding = nn.Parameter(torch.randn(1, 1, e))
        enc = nn.TransformerEncoderLayer(
            d_model=e, nhead=h, dim_feedforward=f,
            dropout=p, activation='relu', batch_first=True)
        self.transformer = nn.TransformerEncoder(enc, num_layers=l)
        self.classifier  = nn.Sequential(
            nn.LayerNorm(e),   # [0]
            nn.Linear(e, f),   # [1]
            nn.ReLU(),         # [2]
            nn.Dropout(p),     # [3]
            nn.Linear(f, 2),   # [4]
        )

    def forward(self, x):
        x = self.input_proj(x).unsqueeze(1) + self.pos_embedding
        x = self.transformer(x).squeeze(1)
        return self.classifier(x)


class LoRALayer(nn.Module):
    """
    LoRA residual adapter (§3.1): Δh = (x @ A @ B) * (scaling/r)

    Trainable params: in_f×r  +  r×out_f
    Init: A ~ N(0, 0.01²),  B = 0  →  Δh = 0 at initialisation.
    Scaling: lora_scaling/lora_rank = 16/8 = 2.0
    """
    def __init__(self, in_f: int, out_f: int):
        super().__init__()
        r, s = cfg.lora_rank, cfg.lora_scaling
        self.A       = nn.Parameter(torch.randn(in_f, r) * 0.01)
        self.B       = nn.Parameter(torch.zeros(r, out_f))
        self.scaling = s / r   # = 2.0

    def forward(self, x):
        return (x @ self.A @ self.B) * self.scaling


class TransformerWithLoRA(nn.Module):
    """
    Frozen TransformerDetector base + LoRA adapters (§3.1).
    Only LoRA parameters are trained in Phase 2.

    Adapter injection map (d=83, e=64, f=128, r=8, L=4):
      lora_in          input_proj  d→e    r*(d+e)  = 8*(83+64) = 1,176
      lora_clf1        clf[1]      e→f    r*(e+f)  = 8*(64+128) = 1,536
      lora_clf2        clf[4]      f→2    r*(f+2)  = 8*(128+2)  = 1,040
      lora_attn_in[L]  attn in     e→3e   r*(e+3e)*L = 8*256*4 = 8,192
      lora_attn_out0   attn out0   e→e    r*(e+e)    = 8*128   = 1,024
                       (layer 0 ONLY — asymmetric; paper §3.1 should disclose)
      ─────────────────────────────────────────────────────────────────────
      Total: 1,176+1,536+1,040+8,192+1,024 = 12,968  ✓ (paper §3.1)
    """
    def __init__(self, base: TransformerDetector):
        super().__init__()
        if len(base.classifier) != 5:
            raise ValueError(
                f"TransformerDetector.classifier must have 5 layers, "
                f"got {len(base.classifier)}"
            )
        self.base = base
        d, e, f = cfg.input_dim, cfg.embed_dim, cfg.ff_dim
        L       = cfg.num_layers

        self.lora_in   = LoRALayer(d, e)
        self.lora_clf1 = LoRALayer(e, f)
        self.lora_clf2 = LoRALayer(f, 2)
        self.lora_attn_in = nn.ModuleList(
            [LoRALayer(e, 3 * e) for _ in range(L)])
        self.lora_attn_out0 = LoRALayer(e, e)   # layer-0 only; closes 12,872→12,968

        self._hooks = []
        self._register_attn_hooks()

    def _register_attn_hooks(self):
        """
        Attach forward hooks to each TransformerEncoderLayer.
        Hooks add LoRA residuals to the attention output at runtime.
        Must be called after every load_state_dict().
        """
        layers = list(self.base.transformer.layers)
        for i, layer in enumerate(layers):
            lora_in_i   = self.lora_attn_in[i]
            lora_out0_i = self.lora_attn_out0 if i == 0 else None

            def make_hook(lora_in, lora_out):
                def hook(module, inp, out):
                    attn_output, attn_weights = out
                    x_in      = inp[0]
                    delta_qkv = lora_in(x_in)
                    dq, dk, dv = delta_qkv.chunk(3, dim=-1)
                    result    = attn_output + (dq + dk + dv) / 3.0
                    if lora_out is not None:
                        result = result + lora_out(attn_output)
                    return (result, attn_weights)
                return hook

            h = layer.self_attn.register_forward_hook(
                make_hook(lora_in_i, lora_out0_i))
            self._hooks.append(h)

    def remove_all_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def forward(self, x):
        x = self.base.input_proj(x) + self.lora_in(x)
        x = x.unsqueeze(1) + self.base.pos_embedding
        x = self.base.transformer(x).squeeze(1)
        x = self.base.classifier[0](x)
        x = self.base.classifier[1](x) + self.lora_clf1(x)
        x = self.base.classifier[2](x)
        x = self.base.classifier[3](x)
        x = self.base.classifier[4](x) + self.lora_clf2(x)
        return x

    def lora_parameters(self):
        params = [
            self.lora_in.A,    self.lora_in.B,
            self.lora_clf1.A,  self.lora_clf1.B,
            self.lora_clf2.A,  self.lora_clf2.B,
        ]
        for layer in self.lora_attn_in:
            params += [layer.A, layer.B]
        params += [self.lora_attn_out0.A, self.lora_attn_out0.B]
        return params

    def count_lora_params(self) -> int:
        return sum(p.numel() for p in self.lora_parameters())


def _load_lora_checkpoint(path, device=DEVICE) -> TransformerWithLoRA:
    """
    Canonical loader for TransformerWithLoRA checkpoints.
    Guarantees exactly one set of attention hooks after load.

    Sequence:
      1. Fresh base  (no stale weights leak into LoRA residuals)
      2. Wrap → hooks registered once in __init__
      3. load_state_dict() updates param values; hooks survive
    """
    base  = TransformerDetector()
    model = TransformerWithLoRA(base)
    state = torch.load(path, map_location=device, weights_only=True)
    nn.Module.load_state_dict(model, state)
    return model.to(device).eval()


class ProtocolAutoencoder(nn.Module):
    """
    Benign-traffic reconstruction model for tcpother (Remark 1.1).
    Anomaly score = per-sample MSE: e(x) = ||x - x̂||² / d
    """
    def __init__(self, latent_dim: int = 32):
        super().__init__()
        d = cfg.input_dim
        self.encoder = nn.Sequential(
            nn.Linear(d, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.ReLU(),
            nn.Linear(64, 128), nn.ReLU(),
            nn.Linear(128, d),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return ((x - self(x)) ** 2).mean(dim=1)


# ═══════════════════════════════════════════════════════════════════════════
# Def 1.2 — Adversarial perturbations
# ═══════════════════════════════════════════════════════════════════════════

def fgsm(model: nn.Module, x: torch.Tensor,
         y: torch.Tensor, eps: float, proto: str = "") -> torch.Tensor:
    """FGSM: x_adv = clip(x + ε·sign(∇_x L), -5, 5)  (Def. 1.2)"""
    training = model.training
    model.eval()
    with torch.enable_grad():
        x_adv = x.clone().detach().requires_grad_(True)
        F.cross_entropy(model(x_adv), y).backward()
    model.train(training)
    grad = x_adv.grad
    if proto and proto in _SIG_MASKS:
        grad = grad * torch.from_numpy(_SIG_MASKS[proto]).to(grad.device)
    return torch.clamp(x_adv + eps * grad.sign(), -5.0, 5.0).detach()


def pgd(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
        eps: float, steps: int = 7, alpha: float = None,
        proto: str = "") -> torch.Tensor:
    """PGD: multi-step projected gradient descent  (Def. 1.2)"""
    if alpha is None:
        alpha = 2.5 * eps / steps
    training = model.training
    model.eval()
    x0   = x.clone().detach()
    x_adv = x0 + torch.empty_like(x0).uniform_(-eps, eps)
    x_adv = torch.clamp(x_adv, -5.0, 5.0)
    for _ in range(steps):
        x_adv = x_adv.detach().requires_grad_(True)
        with torch.enable_grad():
            F.cross_entropy(model(x_adv), y).backward()
        grad = x_adv.grad
        if proto and proto in _SIG_MASKS:
            grad = grad * torch.from_numpy(_SIG_MASKS[proto]).to(grad.device)
        delta = torch.clamp(x_adv + alpha * grad.sign() - x0, -eps, eps)
        x_adv = torch.clamp(x0 + delta, -5.0, 5.0)
    model.train(training)
    return x_adv.detach()


def fgsm_uncertainty(model: nn.Module, x: torch.Tensor,
                     y: torch.Tensor, eps: float,
                     proto: str = "") -> torch.Tensor:
    """
    Uncertainty-maximising FGSM (Table 4c).
    Maximises entropy → pushes p_attack toward 0.5, targeting
    the escalation zone (τ_esc, τ_cls) rather than flipping the label.
    Loss = negative entropy = p·log(p) + (1-p)·log(1-p)
    """
    training = model.training
    model.eval()
    with torch.enable_grad():
        x_adv = x.clone().detach().requires_grad_(True)
        p     = torch.softmax(model(x_adv), dim=1)[:, 1].clamp(1e-7, 1 - 1e-7)
        loss  = (p * p.log() + (1 - p) * (1 - p).log()).mean()
        loss.backward()
    model.train(training)
    grad = x_adv.grad
    if proto and proto in _SIG_MASKS:
        grad = grad * torch.from_numpy(_SIG_MASKS[proto]).to(grad.device)
    return torch.clamp(x_adv + eps * grad.sign(), -5.0, 5.0).detach()


def pgd_uncertainty(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
                    eps: float, steps: int = 10,
                    alpha: float = None,
                    proto: str = "") -> torch.Tensor:
    """
    PGD uncertainty-maximisation (Table 4c).
    Multi-step version of fgsm_uncertainty.
    """
    if alpha is None:
        alpha = eps / steps
    training = model.training
    model.eval()
    x0    = x.clone().detach()
    x_adv = x0 + torch.empty_like(x0).uniform_(-eps, eps)
    x_adv = torch.clamp(x_adv, -5.0, 5.0)
    for _ in range(steps):
        x_adv = x_adv.detach().requires_grad_(True)
        with torch.enable_grad():
            p    = torch.softmax(model(x_adv), dim=1)[:, 1].clamp(1e-7, 1 - 1e-7)
            loss = (p * p.log() + (1 - p) * (1 - p).log()).mean()
            loss.backward()
        grad = x_adv.grad
        if proto and proto in _SIG_MASKS:
            grad = grad * torch.from_numpy(_SIG_MASKS[proto]).to(grad.device)
        delta = torch.clamp(x_adv + alpha * grad.sign() - x0, -eps, eps)
        x_adv = torch.clamp(x0 + delta, -5.0, 5.0)
    model.train(training)
    return x_adv.detach()


# ═══════════════════════════════════════════════════════════════════════════
# §3.1 — Training helpers
# ═══════════════════════════════════════════════════════════════════════════

def _class_weights(y: np.ndarray) -> torch.Tensor:
    counts      = np.bincount(y, minlength=2)
    safe_counts = np.where(counts == 0, len(y), counts)
    w = len(y) / (2.0 * safe_counts)
    return torch.FloatTensor(w).to(DEVICE)


def _eval(model: nn.Module, X: np.ndarray, y: np.ndarray,
          eps: float = 0.0, use_pgd: bool = False, proto: str = "",
          threshold: float = 0.5) -> dict:
    """
    Evaluate model on X/y.
    threshold : decision boundary on P(attack|x).
                Use cfg.clf_threshold (0.8333) during training to match
                deploy behaviour. Default 0.5 kept for legacy callers.
    """
    model.eval()
    X_t = torch.FloatTensor(X)
    y_t = torch.LongTensor(y)
    preds = []
    for i in range(0, len(X_t), cfg.batch_size):
        xb = X_t[i:i + cfg.batch_size].to(DEVICE)
        yb = y_t[i:i + cfg.batch_size].to(DEVICE)
        if eps > 0:
            xb = (pgd(model, xb, yb, eps, proto=proto)
                  if use_pgd else fgsm(model, xb, yb, eps, proto=proto))
        with torch.inference_mode():
            probs = torch.softmax(model(xb), dim=1)[:, 1]
            preds.append((probs >= threshold).long().cpu())
    preds = torch.cat(preds).numpy()
    return {
        'f1':  float(f1_score(y, preds, zero_division=0)),
        'acc': float(accuracy_score(y, preds)),
    }


# ═══════════════════════════════════════════════════════════════════════════
# §3.1 — Autoencoder training  (tcpother only, Remark 1.1)
# ═══════════════════════════════════════════════════════════════════════════

def train_autoencoder(proto: str,
                      X_tr: np.ndarray, y_tr: np.ndarray,
                      X_v:  np.ndarray, y_v:  np.ndarray,
                      n_epochs: int = 30) -> tuple:
    """
    Train ProtocolAutoencoder on benign-only flows.
    Threshold = 99.9th percentile of benign-val reconstruction errors.
    """
    X_benign_tr = torch.FloatTensor(X_tr[y_tr == 0])
    X_benign_v  = torch.FloatTensor(X_v[y_v == 0]).to(DEVICE)

    if len(X_benign_tr) < 100 or len(X_benign_v) < 10:
        print(f"  {proto:12s}  AE skipped (too few benign: "
              f"train={len(X_benign_tr)}, val={len(X_benign_v)})")
        return None, None

    ae  = ProtocolAutoencoder().to(DEVICE)
    opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)

    loader    = DataLoader(TensorDataset(X_benign_tr), batch_size=256, shuffle=True)
    best_vloss = float('inf')
    save_path  = cfg.model_path(proto, "autoencoder")

    for ep in range(1, n_epochs + 1):
        ae.train()
        for (xb,) in loader:
            xb   = xb.to(DEVICE)
            loss = F.mse_loss(ae(xb), xb)
            opt.zero_grad(); loss.backward(); opt.step()
        ae.eval()
        with torch.no_grad():
            vloss = F.mse_loss(ae(X_benign_v), X_benign_v).item()
        if vloss < best_vloss:
            best_vloss = vloss
            torch.save(ae.state_dict(), save_path)
        sch.step()

    ae.load_state_dict(torch.load(save_path, weights_only=True))
    ae.eval()
    errors    = ae.reconstruction_error(X_benign_v).cpu().numpy()
    threshold = float(np.percentile(errors, 99.9))
    np.save(cfg.models_dir / "tier1" / f"{proto}_ae_threshold.npy",
            np.array([threshold], dtype=np.float32))
    print(f"  {proto:12s}  AE threshold (99.9th pctile): {threshold:.6f}  "
          f"(n_benign_val={len(X_benign_v)})")
    return ae, threshold


# ═══════════════════════════════════════════════════════════════════════════
# §3.1 — Per-protocol detector training
#
# Phase 1:  Full-model warmup — clean CrossEntropyLoss
# Phase 2:  Base frozen → LoRA adapters only — L = CE(clean) + CE(adv)
# ═══════════════════════════════════════════════════════════════════════════

_PGD_PROTOCOLS = {"ssh", "dns"}
_ES_PATIENCE = {
    "ssh": 6, "ftp": 5, "tcpother": 10,
    "dns": 8,
    "http": 3, "udpother": 3,
}


def train_protocol(proto: str, force: bool = False,
                   eps_override: float = None) -> Path:
    """
    Two-phase per-protocol training.
    eps_override: if set, uses this ε instead of cfg.eps_train for Phase 2.
    """
    save_path = cfg.model_path(proto, "lora_adversarial")
    if save_path.exists() and not force:
        print(f"  {proto:12s}  checkpoint exists — skipping "
              f"(pass force=True to retrain)")
        return save_path

    X_tr = np.load(cfg.data_path(proto, "X_train"))
    y_tr = np.load(cfg.data_path(proto, "y_train"))
    X_v  = np.load(cfg.data_path(proto, "X_val"))
    y_v  = np.load(cfg.data_path(proto, "y_val"))
    X_te = np.load(cfg.data_path(proto, "X_test"))
    y_te = np.load(cfg.data_path(proto, "y_test"))

    eps_train = eps_override if eps_override is not None else cfg.eps_train
    w         = _class_weights(y_tr)
    criterion = nn.CrossEntropyLoss(weight=w)
    n_epochs  = cfg.protocol_epochs[proto]
    warmup_ep = max(2, round(n_epochs * 0.30))
    lora_ep   = n_epochs - warmup_ep
    use_pgd   = proto in _PGD_PROTOCOLS

    loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_tr), torch.LongTensor(y_tr)),
        batch_size=cfg.batch_size, shuffle=True, drop_last=False)

    # ── Phase 1: warmup ──────────────────────────────────────────────────
    base = TransformerDetector().to(DEVICE)
    opt  = torch.optim.AdamW(base.parameters(),
                             lr=cfg.lr, weight_decay=cfg.weight_decay)

    print(f"\n  {proto:12s}  Phase 1 warmup ({warmup_ep} ep)  "
          f"| n_train={len(X_tr):,}  attack%={y_tr.mean()*100:.1f}")

    for ep in range(1, warmup_ep + 1):
        base.train()
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            loss   = criterion(base(xb), yb)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(base.parameters(), cfg.grad_clip)
            opt.step()
        if ep == warmup_ep or ep % 5 == 0:
            m = _eval(base, X_v, y_v, eps=0.0)
            print(f"  {proto:12s}  warmup ep {ep}  "
                  f"val_clean_f1={m['f1']:.4f}  val_acc={m['acc']:.4f}")

    for p in base.parameters():
        p.requires_grad_(False)

    # ── Phase 2: LoRA adversarial training ───────────────────────────────
    model  = TransformerWithLoRA(base).to(DEVICE)
    n_lora = model.count_lora_params()
    n_base = sum(p.numel() for p in base.parameters())

    print(f"  {proto:12s}  Phase 2 LoRA+Adv ({lora_ep} ep)  "
          f"| LoRA params={n_lora:,}/{n_base:,}  ε={eps_train}")

    opt_lora = torch.optim.AdamW(model.lora_parameters(),
                                 lr=cfg.lr, weight_decay=cfg.weight_decay)
    best_cfx = 0.0
    patience = 0
    es_limit = _ES_PATIENCE.get(proto, 3)

    torch.save(model.state_dict(), save_path)   # fallback if all epochs are worse

    for ep in range(1, lora_ep + 1):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            x_adv  = (pgd(model, xb, yb, eps_train, proto=proto)
                      if use_pgd else fgsm(model, xb, yb, eps_train, proto=proto))
            loss = criterion(model(xb), yb) + criterion(model(x_adv), yb)
            opt_lora.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.lora_parameters(), cfg.grad_clip)
            opt_lora.step()

        mc_clean = _eval(model, X_v, y_v, eps=0.0, proto=proto,
                         threshold=cfg.clf_threshold)
        m_adv    = _eval(model, X_v, y_v, eps=eps_train, use_pgd=use_pgd,
                         proto=proto, threshold=cfg.clf_threshold)
        cfx = mc_clean['f1'] + m_adv['f1']

        if cfx > best_cfx:
            best_cfx = cfx
            patience = 0
            torch.save(model.state_dict(), save_path)
        else:
            patience += 1

        if ep == 1 or ep % 5 == 0 or patience >= es_limit:
            print(f"  {proto:12s}  ep {ep:3d}/{lora_ep}  "
                  f"clean_f1={mc_clean['f1']:.4f}  adv_f1={m_adv['f1']:.4f}  "
                  f"combined={cfx:.4f}  es={patience}/{es_limit}")

        if patience >= es_limit:
            print(f"  {proto:12s}  early stop at ep {ep}")
            break

    # ── Final test metrics ────────────────────────────────────────────────
    model.remove_all_hooks()
    del model
    model = _load_lora_checkpoint(save_path)
    mc_te = _eval(model, X_te, y_te, eps=0.0)
    m_adv_te = _eval(model, X_te, y_te, eps=cfg.eps_eval,
                     use_pgd=False, proto=proto,
                     threshold=cfg.clf_threshold)
    print(f"  {proto:12s}  TEST  clean_f1={mc_te['f1']:.4f}  "
          f"adv_f1(ε={cfg.eps_eval})={m_adv_te['f1']:.4f}  "
          f"sdr_gap={mc_te['f1'] - m_adv_te['f1']:.4f}  ← Δ_a(f_p) Prop.1.4")
    model.remove_all_hooks()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return save_path


# ═══════════════════════════════════════════════════════════════════════════
# Main training loop
# ═══════════════════════════════════════════════════════════════════════════

t0 = time.time()

# ── LoRA param count sanity check ─────────────────────────────────────────
_n_lora_mlp  = (cfg.lora_rank * (cfg.input_dim + cfg.embed_dim) +
                cfg.lora_rank * (cfg.embed_dim  + cfg.ff_dim)   +
                cfg.lora_rank * (cfg.ff_dim     + 2))
_n_lora_attn = (cfg.lora_rank * (cfg.embed_dim + 3 * cfg.embed_dim) * cfg.num_layers +
                cfg.lora_rank * (cfg.embed_dim  + cfg.embed_dim))
_n_lora_total = _n_lora_mlp + _n_lora_attn

# ── Signature masks ───────────────────────────────────────────────────────
_fn_path = cfg.data_dir / cfg.protocols[0] / "feature_names.txt"
if _fn_path.exists():
    _fn = [l.strip() for l in _fn_path.read_text().splitlines() if l.strip()]
    if len(_fn) == cfg.input_dim:
        _init_sig_masks(_fn)
    else:
        print(f"  ⚠️  sig_masks skipped: feat_names len {len(_fn)} ≠ {cfg.input_dim}")
else:
    print("  ⚠️  sig_masks skipped: feature_names.txt not found")

print("HADES Cell 3 — Tier-1 Training")
print(f"  protocols      : {cfg.protocols}")
print(f"  PGD protos     : {_PGD_PROTOCOLS}")
print(f"  ε_train / eval : {cfg.eps_train} / {cfg.eps_eval}  (Def 1.2)")
print(f"  lora_rank r    : {cfg.lora_rank}")
print(f"    MLP adapters : {_n_lora_mlp:,}  (input_proj + clf[1] + clf[4])")
print(f"    Attn adapters: {_n_lora_attn:,}  (in_proj ×{cfg.num_layers} + out_proj ×1)")
print(f"    TOTAL LoRA   : {_n_lora_total:,}  "
      + (f"(matches paper 12,968 ✓)" if _n_lora_total == 12_968
         else f"(paper claims 12,968 — gap: {12_968 - _n_lora_total:+d})"))
print()

# ── Per-protocol training ─────────────────────────────────────────────────
checkpoints = {}
for proto in cfg.protocols:
    set_seed(cfg.seed)
    checkpoints[proto] = train_protocol(proto, force=False)

# ── Pre-co-evo test metrics (Fig 9 baseline) ──────────────────────────────
c3_rows = []
for proto in cfg.protocols:
    ckpt = cfg.model_path(proto, 'lora_adversarial')
    if not ckpt.exists():
        continue
    m    = _load_lora_checkpoint(ckpt)
    X_te = np.load(cfg.data_path(proto, 'X_test'))
    y_te = np.load(cfg.data_path(proto, 'y_test'))
    m_adv = _eval(m, X_te, y_te, eps=cfg.eps_eval, use_pgd=False, proto=proto)
    c3_rows.append({'protocol': proto,
                    'adv_f1_pre_coevo': round(m_adv['f1'], 4),
                    'eps': cfg.eps_eval})
    m.remove_all_hooks()
    del m

pd.DataFrame(c3_rows).to_csv(cfg.results_dir / 'cell3_test_adv_f1.csv', index=False)
print(f"   ✅ cell3_test_adv_f1.csv saved  (pre-coevo baseline for Fig 9)")

# ── Autoencoder for tcpother ──────────────────────────────────────────────
print(f"\n  Training ProtocolAutoencoder for {cfg.ae_protocol} (Remark 1.1)...")
_X_ae_tr = np.load(cfg.data_path(cfg.ae_protocol, "X_train"))
_y_ae_tr = np.load(cfg.data_path(cfg.ae_protocol, "y_train"))
_X_ae_v  = np.load(cfg.data_path(cfg.ae_protocol, "X_val"))
_y_ae_v  = np.load(cfg.data_path(cfg.ae_protocol, "y_val"))
ae_model, ae_threshold = train_autoencoder(
    cfg.ae_protocol, _X_ae_tr, _y_ae_tr, _X_ae_v, _y_ae_v, n_epochs=30)

print(f"\nPhase 1+2 training complete in {(time.time()-t0)/60:.1f} min")
print(f"  checkpoints : {[v.name for v in checkpoints.values()]}")
if ae_model is not None:
    print(f"  ae_threshold: {ae_threshold:.6f}  ({cfg.ae_protocol}_ae_threshold.npy)")

# ─────────────────────────────────────────────────────────────────────────
# Save static baseline checkpoints
# Must happen HERE — after Phase-2 training, BEFORE Cell 6 co-evolution.
# Cell 7 §7.6 loads these to measure the true Δ(co-evo − static).
# ─────────────────────────────────────────────────────────────────────────
print("\n📌 Saving static baseline checkpoints for Cell 7 §7.6...")
static_saved   = []
static_missing = []
for proto in cfg.protocols:
    src = cfg.model_path(proto, suffix='lora_adversarial')
    dst = cfg.models_dir / 'tier1' / f'{proto}_static_baseline.pt'
    if src.exists():
        shutil.copy(src, dst)
        static_saved.append(proto)
        print(f"   ✅ {proto}: saved → {dst.name}")
    else:
        static_missing.append(proto)
        print(f"   ⚠️  {proto}: lora_adversarial.pt not found — static baseline NOT saved")

if static_missing:
    print(f"\n   ⚠️  Missing static checkpoints: {static_missing}")
else:
    print(f"\n   ✅ All {len(static_saved)} static baselines saved")

# ─────────────────────────────────────────────────────────────────────────
# Strong static baseline — ε_train = 0.30
# Trains a second static baseline at the co-evolutionary training budget.
# Saved as <proto>_static_strong.pt for Cell 7 three-way comparison.
# Uses eps_override to avoid mutating cfg.
# ─────────────────────────────────────────────────────────────────────────
_STRONG_EPS          = 0.30
_STRONG_EPOCH_SCALE  = 2
_STRONG_ES_PATIENCE  = {k: v * _STRONG_EPOCH_SCALE for k, v in _ES_PATIENCE.items()}
_strong_protocol_epochs = {k: v * _STRONG_EPOCH_SCALE
                            for k, v in cfg.protocol_epochs.items()}

print(f"\n📌 Training strong static baselines (ε_train={_STRONG_EPS}) for Cell 7 §7.6...")
strong_saved  = []
strong_skip   = []

for proto in cfg.protocols:
    dst_strong = cfg.models_dir / 'tier1' / f'{proto}_static_strong.pt'
    if dst_strong.exists():
        print(f"   ℹ️  {proto}: strong baseline exists — skipped")
        strong_saved.append(proto)
        continue
    src = cfg.model_path(proto, 'lora_adversarial')
    if not src.exists():
        print(f"   ⚠️  {proto}: lora_adversarial.pt not found — skipping")
        strong_skip.append(proto)
        continue

    print(f"\n   Training strong static: {proto}  "
          f"(ε={_STRONG_EPS}, "
          f"E_p={_strong_protocol_epochs[proto]}, "
          f"patience={_STRONG_ES_PATIENCE.get(proto, 3)})")
    try:
        # Temporarily override only epochs and ES patience — no cfg mutation
        saved_epochs   = cfg.protocol_epochs[proto]
        saved_es       = _ES_PATIENCE.get(proto)
        cfg.protocol_epochs[proto]  = _strong_protocol_epochs[proto]
        _ES_PATIENCE[proto]         = _STRONG_ES_PATIENCE.get(proto, 6)

        train_protocol(proto, force=True, eps_override=_STRONG_EPS)

        cfg.protocol_epochs[proto] = saved_epochs
        if saved_es is not None:
            _ES_PATIENCE[proto] = saved_es

        trained_src = cfg.model_path(proto, 'lora_adversarial')
        if trained_src.exists():
            shutil.copy(trained_src, dst_strong)
            strong_saved.append(proto)
            print(f"   ✅ {proto}: strong baseline saved → {dst_strong.name}")
        else:
            strong_skip.append(proto)
            print(f"   ⚠️  {proto}: lora_adversarial.pt not found after training")
    except Exception as ex:
        cfg.protocol_epochs[proto] = saved_epochs
        if saved_es is not None:
            _ES_PATIENCE[proto] = saved_es
        strong_skip.append(proto)
        print(f"   ⚠️  {proto}: training failed ({ex})")

if strong_skip:
    print(f"\n   ⚠️  Strong baseline missing for: {strong_skip}")
else:
    print(f"\n   ✅ All {len(strong_saved)} strong baselines saved (ε={_STRONG_EPS})")

# ─────────────────────────────────────────────────────────────────────────
# Restore lora_adversarial.pt to the ε=0.05 model.
# train_protocol(force=True) above may have overwritten it.
# Cell 4 and Cell 6 must load the ε=0.05 model.
# ─────────────────────────────────────────────────────────────────────────
print("\n📌 Restoring lora_adversarial.pt from static_baseline.pt (ε=0.05)...")
for proto in cfg.protocols:
    src_restore = cfg.models_dir / 'tier1' / f'{proto}_static_baseline.pt'
    dst_restore = cfg.model_path(proto, 'lora_adversarial')
    if src_restore.exists():
        shutil.copy(src_restore, dst_restore)
        print(f"   ✅ {proto}: lora_adversarial.pt restored")
    else:
        print(f"   ⚠️  {proto}: static_baseline.pt not found — "
              f"lora_adversarial.pt may be the ε=0.30 strong model. "
              f"Delete and re-run Cell 3 from Phase 2.")

# ─────────────────────────────────────────────────────────────────────────
# CELL_3_DONE — set here so Cell 4 can run even if Cell 3b is skipped
# ─────────────────────────────────────────────────────────────────────────
CELL_3_DONE = True
print("\nCELL_3_DONE = True  ✅  (core training complete; Cell 3b below)")

# ═══════════════════════════════════════════════════════════════════════════
# Cell 3b: Unified Baseline (Pillar 1 / Table 1)
# Trains a single TransformerWithLoRA on the concatenated cross-protocol pool.
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("HADES Cell 3b — Unified Baseline (Pillar 1 / Table 1)")
print("=" * 70)

X_tr_parts, y_tr_parts, X_val_parts, y_val_parts = [], [], [], []
X_te_per, y_te_per = {}, {}
for p in cfg.protocols:
    X_tr_parts.append(np.load(cfg.data_path(p, "X_train")))
    y_tr_parts.append(np.load(cfg.data_path(p, "y_train")))
    X_val_parts.append(np.load(cfg.data_path(p, "X_val")))
    y_val_parts.append(np.load(cfg.data_path(p, "y_val")))
    X_te_per[p] = np.load(cfg.data_path(p, "X_test"))
    y_te_per[p] = np.load(cfg.data_path(p, "y_test"))

X_tr_unified  = np.concatenate(X_tr_parts);  y_tr_unified  = np.concatenate(y_tr_parts)
X_val_unified = np.concatenate(X_val_parts); y_val_unified = np.concatenate(y_val_parts)
del X_tr_parts, y_tr_parts, X_val_parts, y_val_parts
gc.collect()
print(f"Unified pool:  train={len(X_tr_unified):,}  val={len(X_val_unified):,}")

# ── Phase 1: Warmup base on clean cross-protocol data ────────────────────
print("\n  Phase 1 (unified): warming up base model (5 ep, clean CE)...")
base_unified = TransformerDetector().to(DEVICE)
opt_base_unified = torch.optim.AdamW(
    base_unified.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

ld_tr_unified = DataLoader(
    TensorDataset(torch.FloatTensor(X_tr_unified), torch.LongTensor(y_tr_unified)),
    batch_size=cfg.batch_size, shuffle=True, drop_last=True)

ld_val_unified = DataLoader(
    TensorDataset(torch.FloatTensor(X_val_unified), torch.LongTensor(y_val_unified)),
    batch_size=cfg.batch_size, shuffle=False)

_WARMUP_EPOCHS_UNIFIED = 5
for ep in range(1, _WARMUP_EPOCHS_UNIFIED + 1):
    base_unified.train()
    for xb, yb in ld_tr_unified:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        loss   = F.cross_entropy(base_unified(xb), yb)
        opt_base_unified.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(base_unified.parameters(), cfg.grad_clip)
        opt_base_unified.step()
    base_unified.eval()
    val_preds, val_labels = [], []
    with torch.no_grad():
        for xb, yb in ld_val_unified:
            val_preds.append(base_unified(xb.to(DEVICE)).argmax(1).cpu().numpy())
            val_labels.append(yb.numpy())
    val_f1 = f1_score(np.concatenate(val_labels), np.concatenate(val_preds),
                      zero_division=0)
    print(f"  unified warmup ep {ep}/{_WARMUP_EPOCHS_UNIFIED}  val_f1={val_f1:.4f}")

for p in base_unified.parameters():
    p.requires_grad_(False)

# ── Phase 2: LoRA adversarial fine-tune on cross-protocol pool ───────────
_UNIFIED_EPS_TAGS  = [("eps05", 0.05), ("eps30", 0.30)]
_LORA_EPOCHS_UNIFIED = 5
unified_results = {p: {} for p in cfg.protocols}

for eps_tag, eps_val in _UNIFIED_EPS_TAGS:
    print(f"\n  Phase 2 (unified-{eps_tag}): LoRA adv fine-tune "
          f"({_LORA_EPOCHS_UNIFIED} ep, FGSM ε={eps_val})...")
    model_unified = TransformerWithLoRA(copy.deepcopy(base_unified)).to(DEVICE)
    opt_unified   = torch.optim.AdamW(model_unified.lora_parameters(),
                                      lr=cfg.lr, weight_decay=cfg.weight_decay)
    best_val_unified = 0.0
    best_sd_unified  = {k: v.clone() for k, v in model_unified.state_dict().items()}

    for ep in range(1, _LORA_EPOCHS_UNIFIED + 1):
        model_unified.train()
        for xb, yb in ld_tr_unified:
            xb, yb  = xb.to(DEVICE), yb.to(DEVICE)
            x_adv   = fgsm(model_unified, xb, yb, eps_val)  # no proto mask for unified
            loss    = (F.cross_entropy(model_unified(xb), yb) +
                       F.cross_entropy(model_unified(x_adv), yb))
            opt_unified.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model_unified.lora_parameters(), cfg.grad_clip)
            opt_unified.step()

        model_unified.eval()
        val_preds, val_labels = [], []
        with torch.no_grad():
            for xb, yb in ld_val_unified:
                probs = torch.softmax(model_unified(xb.to(DEVICE)), dim=1)[:, 1]
                val_preds.append((probs >= cfg.clf_threshold).long().cpu().numpy())
                val_labels.append(yb.numpy())
        val_f1 = f1_score(np.concatenate(val_labels), np.concatenate(val_preds),
                          zero_division=0)
        print(f"  unified-{eps_tag} LoRA ep {ep}/{_LORA_EPOCHS_UNIFIED}  "
              f"val_f1={val_f1:.4f}")
        if val_f1 > best_val_unified:
            best_val_unified = val_f1
            best_sd_unified  = {k: v.clone()
                                 for k, v in model_unified.state_dict().items()}

    model_unified.load_state_dict(best_sd_unified)
    model_unified.eval()

    ckpt_unified = cfg.models_dir / "tier1" / f"unified_{eps_tag}.pt"
    ckpt_unified.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in model_unified.state_dict().items()},
               ckpt_unified)
    print(f"  ✅ unified-{eps_tag} saved → {ckpt_unified.name}")

    # Per-protocol eval on test sets
    print(f"\n  {'Protocol':12s}  {'clean_f1':>9s}  {'adv_f1':>9s}  "
          f"{'FPR (clean)':>12s}   [unified-{eps_tag}, adv ε={eps_val}]")
    print("  " + "─" * 64)
    for proto in cfg.protocols:
        X_te, y_te = X_te_per[proto], y_te_per[proto]
        X_te_t = torch.FloatTensor(X_te).to(DEVICE)
        y_te_t = torch.LongTensor(y_te).to(DEVICE)

        preds_clean = []
        with torch.no_grad():
            for i in range(0, len(X_te_t), cfg.batch_size):
                probs = torch.softmax(
                    model_unified(X_te_t[i:i + cfg.batch_size]), dim=1)[:, 1]
                preds_clean.append((probs >= cfg.clf_threshold).long().cpu().numpy())
        preds_clean = np.concatenate(preds_clean)
        clean_f1 = float(f1_score(y_te, preds_clean, zero_division=0))
        cm = confusion_matrix(y_te, preds_clean)
        tn, fp = int(cm[0, 0]), int(cm[0, 1])
        fpr_clean = fp / max(fp + tn, 1)

        preds_adv = []
        for i in range(0, len(X_te_t), cfg.batch_size):
            x_adv = fgsm(model_unified,
                         X_te_t[i:i + cfg.batch_size],
                         y_te_t[i:i + cfg.batch_size], eps_val)
            with torch.no_grad():
                probs = torch.softmax(model_unified(x_adv), dim=1)[:, 1]
                preds_adv.append((probs >= cfg.clf_threshold).long().cpu().numpy())
        adv_f1 = float(f1_score(y_te, np.concatenate(preds_adv), zero_division=0))

        unified_results[proto][f'unified_clean_f1_{eps_tag}'] = round(clean_f1,  4)
        unified_results[proto][f'unified_adv_f1_{eps_tag}']   = round(adv_f1,    4)
        unified_results[proto][f'unified_fpr_{eps_tag}']      = round(fpr_clean, 4)
        print(f"  {proto:12s}  {clean_f1:9.4f}  {adv_f1:9.4f}  {fpr_clean:12.4f}")

    model_unified.remove_all_hooks()
    del model_unified, opt_unified
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# Legacy keys — map to eps30 so downstream Table 1 (ε=0.30) is consistent.
# unified_phi_fp was a misnamed alias; unified_adv_f1 is the correct column.
for proto, d in unified_results.items():
    d['unified_clean_f1'] = d['unified_clean_f1_eps30']
    d['unified_adv_f1']   = d['unified_adv_f1_eps30']

del base_unified, ld_tr_unified, ld_val_unified
del X_tr_unified, y_tr_unified, X_val_unified, y_val_unified
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# ── Write multiprotocol_comparison.csv ────────────────────────────────────
mpc_path = cfg.results_dir / "multiprotocol_comparison.csv"
_new_cols = ['unified_clean_f1', 'unified_adv_f1',
             'unified_clean_f1_eps05', 'unified_adv_f1_eps05', 'unified_fpr_eps05',
             'unified_clean_f1_eps30', 'unified_adv_f1_eps30', 'unified_fpr_eps30']

if mpc_path.exists():
    mpc = pd.read_csv(mpc_path)
    key = mpc.columns[0]
    for col in _new_cols:
        mpc[col] = mpc[key].map({p: v[col] for p, v in unified_results.items()})
    mpc.to_csv(mpc_path, index=False)
    print(f"\n  ✅ unified columns merged into existing {mpc_path.name}")
else:
    pd.DataFrame(
        [{'protocol': p, **v} for p, v in unified_results.items()]
    ).to_csv(mpc_path, index=False)
    print(f"\n  ✅ {mpc_path.name} created (unified baseline only)")
    print(f"     Cell 4 will append stratified columns when it runs.")

print(f"\n  ✅ unified_clean_f1 + unified_adv_f1 → {mpc_path}")
print(f"  Cell 3 + 3b complete in {(time.time()-t0)/60:.1f} min")

# ═══════════════════════════════════════════════════════════════════════════
# Cell 3c: EAT Baseline Training  (Pillar 2 / Table 2b)
# Trains single-strategy FGSM adversarial training (EAT) per protocol.
# Saved as <proto>_eat_baseline.pt for Cell 7 §7.6 comparison.
# ═══════════════════════════════════════════════════════════════════════════

if 'CELL_3_DONE' not in globals():
    raise RuntimeError("Run Cell 3 first.")

print("=" * 70)
print("🥊 HADES Cell 3c — EAT Baseline Training")
print("=" * 70)
print("  EAT = single-strategy FGSM adversarial training (Madry curriculum)")
print()

# ── EAT hyperparameters ──────────────────────────────────────────────────
_EAT_EPOCHS = 18
_EAT_EPS    = 0.30

_EAT_CURRICULUM = [
    (7, 0.10), (20, 0.10), (40, 0.10),
    (7, 0.20), (20, 0.20), (40, 0.20),
    (7, 0.30), (20, 0.30), (40, 0.30),
]
_EAT_FGSM_CURRICULUM = [0.10, 0.15, 0.20, 0.25, 0.30,
                         0.10, 0.15, 0.20, 0.25, 0.30]
_EAT_PGD_PROTOCOLS   = {"ssh", "dns"}

t0_eat = time.time()

for proto in cfg.protocols:
    ckpt_src = cfg.model_path(proto, 'lora_adversarial')
    ckpt_dst = cfg.models_dir / 'tier1' / f'{proto}_eat_baseline.pt'

    if ckpt_dst.exists():
        print(f"  {proto:12s}  ✅ EAT checkpoint exists — skipping")
        continue
    if not ckpt_src.exists():
        print(f"  {proto:12s}  ⚠️  lora_adversarial.pt not found — skipping")
        continue

    X_tr = np.load(cfg.data_path(proto, "X_train"))
    y_tr = np.load(cfg.data_path(proto, "y_train"))
    X_v  = np.load(cfg.data_path(proto, "X_val"))
    y_v  = np.load(cfg.data_path(proto, "y_val"))
    X_te = np.load(cfg.data_path(proto, "X_test"))
    y_te = np.load(cfg.data_path(proto, "y_test"))

    model = _load_lora_checkpoint(ckpt_src).to(DEVICE)
    for p in model.base.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.lora_parameters(),
                             lr=cfg.lr, weight_decay=cfg.weight_decay)
    loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_tr), torch.LongTensor(y_tr)),
        batch_size=cfg.batch_size, shuffle=True, drop_last=False)

    use_pgd  = proto in _EAT_PGD_PROTOCOLS
    best_cfx = 0.0
    best_sd  = {k: v.clone() for k, v in model.state_dict().items()}

    print(f"  {proto:12s}  EAT fine-tune ({_EAT_EPOCHS} ep, "
          f"{'PGD-7' if use_pgd else 'FGSM'} ε={_EAT_EPS})")

    for ep in range(1, _EAT_EPOCHS + 1):
        if use_pgd:
            pgd_steps, eps_ep = _EAT_CURRICULUM[(ep - 1) % len(_EAT_CURRICULUM)]
        else:
            eps_ep    = _EAT_FGSM_CURRICULUM[(ep - 1) % len(_EAT_FGSM_CURRICULUM)]
            pgd_steps = None

        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            x_adv  = (pgd(model, xb, yb, eps_ep, steps=pgd_steps, proto=proto)
                      if use_pgd else fgsm(model, xb, yb, eps_ep, proto=proto))
            loss   = (F.cross_entropy(model(xb),    yb) +
                      F.cross_entropy(model(x_adv), yb))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.lora_parameters(), cfg.grad_clip)
            opt.step()

        mc = _eval(model, X_v, y_v, eps=0.0,       proto=proto)
        ma = _eval(model, X_v, y_v, eps=_EAT_EPS,
                   use_pgd=use_pgd, proto=proto)
        cfx = mc['f1'] + ma['f1']
        if cfx > best_cfx:
            best_cfx = cfx
            best_sd  = {k: v.clone() for k, v in model.state_dict().items()}

        if ep == 1 or ep % 3 == 0 or ep == _EAT_EPOCHS:
            curr_label = (f"PGD-{pgd_steps} ε={eps_ep:.2f}" if use_pgd
                          else f"FGSM ε={eps_ep:.2f}")
            print(f"  {proto:12s}  ep {ep:2d}/{_EAT_EPOCHS}  [{curr_label}]  "
                  f"clean_f1={mc['f1']:.4f}  adv_f1={ma['f1']:.4f}")

    model.load_state_dict(best_sd)
    mc_te = _eval(model, X_te, y_te, eps=0.0)
    ma_te = _eval(model, X_te, y_te, eps=_EAT_EPS, use_pgd=use_pgd, proto=proto)
    print(f"  {proto:12s}  TEST  clean_f1={mc_te['f1']:.4f}  "
          f"adv_f1(ε={_EAT_EPS})={ma_te['f1']:.4f}")

    model.remove_all_hooks()
    torch.save(model.state_dict(), ckpt_dst)
    print(f"  {proto:12s}  ✅ saved → {ckpt_dst.name}")
    del model, opt, loader, X_tr, y_tr, X_v, y_v, X_te, y_te
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

print(f"\n  EAT training complete in {(time.time()-t0_eat)/60:.1f} min")
print(f"  Checkpoints saved to: {cfg.models_dir / 'tier1'}")

CELL_3C_DONE = True
print("CELL_3C_DONE = True  ✅  proceed to Cell 4 → 5 → 6")