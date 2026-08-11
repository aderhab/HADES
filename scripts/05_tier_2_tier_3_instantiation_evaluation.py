"""
HADES reproduction -- Tier-2 & Tier-3 Instantiation + Evaluation
Auto-exported from notebooks/hades_reproduction.ipynb (cell 5).
Run in numeric order -- each depends on globals from prior cells,
mirroring the notebook own execution-order guards (e.g. CELL_N_DONE).
"""

# ═══════════════════════════════════════════════════════════════════════════
# HADES — Cell 5: Tier-2 & Tier-3 Instantiation + Evaluation
# Implements:
#   Tier-2  SecureBERTInvestigator (cisco-ai/SecureBERT2.0-base + LoRA)
#   Tier-3  MultiTierOrchestrator (Algorithm 3)
#   Table 4a  Clean multi-tier evaluation (adv in Cell 7)
# ═══════════════════════════════════════════════════════════════════════════

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

if 'CELL_4_DONE' not in globals():
    raise RuntimeError("Run Cell 4 first (Protocol Router & Evaluation).")
if router is None:
    raise RuntimeError("router is None — re-run Cell 4.")
if ensemble is None:
    raise RuntimeError("ensemble is None — re-run Cell 4.")

import json, time, gc, subprocess, sys

# ── Transformers version guard ────────────────────────────────────────────
def _ensure_transformers(min_version=(4, 48, 0)):
    try:
        import transformers as _tf
        current = tuple(int(x) for x in _tf.__version__.split(".")[:3])
        if current >= min_version:
            print(f"  transformers {_tf.__version__} ✅")
            return
    except ImportError:
        pass
    print("  Upgrading transformers to >=4.48.0 ...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                           "transformers>=4.48.0", "tokenizers>=0.21.0",
                           "--upgrade"])
    for k in [k for k in sys.modules
              if k.startswith(("transformers", "tokenizers", "peft"))]:
        sys.modules.pop(k, None)
    import transformers as _tf
    print(f"  transformers reloaded: {_tf.__version__} ✅")

_ensure_transformers()

for _pkg, _spec in [("accelerate", "accelerate>=0.26.0"),
                    ("peft",       "peft>=0.7.0")]:
    try:
        __import__(_pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", _spec])

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import get_peft_model, LoraConfig, TaskType, PeftModel

_hf_token = (os.environ.get('HF_TOKEN') or
             os.environ.get('HUGGING_FACE_HUB_TOKEN') or "")
if not _hf_token:
    raise RuntimeError(
        "HF_TOKEN not set — cannot download SecureBERT2.0-base.\n"
        "Set the environment variable before running Cell 5."
    )

TAU_ESC  = cfg.esc_t1
TAU_CLS  = cfg.clf_threshold
TAU_ESC2 = cfg.esc_t2
FP_COST  = cfg.lambda_cost

# FIX: _IS_CUDA guards all mixed-precision and GradScaler paths.
# Uses DEVICE (set in Cell 1 with the CUDA probe) rather than
# torch.cuda.is_available(), which can return True even when the
# driver/toolkit mismatch makes CUDA unusable (Error 804).
_IS_CUDA = (DEVICE.type == 'cuda')


def _uncertainty(p_atk: np.ndarray) -> np.ndarray:
    return 1.0 - 2.0 * np.abs(p_atk - 0.5)


# ═══════════════════════════════════════════════════════════════════════════
# MI feature selection
# ═══════════════════════════════════════════════════════════════════════════

from sklearn.feature_selection import mutual_info_classif

_MI_TOP_N   = 20
_MI_TOP20   = {}
_MI_IDX_MAP = {}


def _init_mi_features(proto, X_train, y_train, feat_names, *,
                      n_top=_MI_TOP_N, seed=cfg.seed):
    global _MI_IDX_MAP
    if not _MI_IDX_MAP:
        _MI_IDX_MAP = {f: i for i, f in enumerate(feat_names)}
    rng = np.random.default_rng(seed)
    if len(X_train) > 50_000:
        idx        = rng.choice(len(X_train), 50_000, replace=False)
        X_mi, y_mi = X_train[idx], y_train[idx]
    else:
        X_mi, y_mi = X_train, y_train
    mi_scores = mutual_info_classif(X_mi, y_mi, discrete_features=False,
                                    random_state=seed)
    top_names = [feat_names[i] for i in np.argsort(mi_scores)[::-1][:n_top]]
    _MI_TOP20[proto] = top_names
    out_path  = cfg.data_dir / proto / f"mi_top{n_top}.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(top_names))
    print(f"  {proto:12s}  MI top-{n_top} saved  (best: {top_names[0]})")


def _load_mi_features(proto, feat_names, n_top=_MI_TOP_N):
    path = cfg.data_dir / proto / f"mi_top{n_top}.txt"
    if not path.exists():
        return False
    names = [l.strip() for l in path.read_text().splitlines() if l.strip()]
    if len(names) != n_top or any(n not in feat_names for n in names):
        return False
    _MI_TOP20[proto] = names
    if not _MI_IDX_MAP:
        _MI_IDX_MAP.update({f: i for i, f in enumerate(feat_names)})
    print(f"  {proto:12s}  MI top-{n_top} loaded from disk ✓")
    return True


def _ensure_mi_features(proto, feat_names):
    if proto in _MI_TOP20:
        return
    if _load_mi_features(proto, feat_names):
        return
    X_path = cfg.data_path(proto, "X_train")
    y_path = cfg.data_path(proto, "y_train")
    if X_path.exists() and y_path.exists():
        _init_mi_features(proto, np.load(X_path), np.load(y_path), feat_names)
    else:
        _MI_TOP20[proto] = feat_names[:_MI_TOP_N]
        if not _MI_IDX_MAP:
            _MI_IDX_MAP.update({f: i for i, f in enumerate(feat_names)})


def _flow_to_text(x_row, feat_names, proto):
    _ensure_mi_features(proto, feat_names)
    feat_pairs = [(f, float(x_row[_MI_IDX_MAP[f]]))
                  for f in _MI_TOP20[proto] if f in _MI_IDX_MAP]
    feat_str   = ", ".join(f"{n}={v:.4f}" for n, v in feat_pairs)
    sig_context = ""
    if cfg.use_sig_context:
        top20_names = {n for n, _ in feat_pairs}
        sigs = _PROTO_SIGNATURES.get(proto, [])
        if sigs:
            best_sig = max(sigs, key=lambda s: sum(
                1 for kf in s.get("key_features_attribution", {})
                if kf in top20_names))
            overlap = sum(1 for kf in best_sig.get("key_features_attribution", {})
                          if kf in top20_names)
            if overlap > 0:
                sig_context = (
                    f" Possible attack: {best_sig.get('description', '')}."
                    f" Invariants: "
                    f"{'; '.join(best_sig.get('invariant_logic', [])[:2])}.")
    return (f"Network flow — protocol {proto.upper()}.{sig_context} "
            f"Key features: {feat_str}. "
            f"Classify as network attack or benign traffic.")


# ═══════════════════════════════════════════════════════════════════════════
# GPU helpers
# ═══════════════════════════════════════════════════════════════════════════

def _offload_tier1():
    if 'router' not in globals() or router is None:
        return
    for m in router.models.values():
        m.cpu()
    gc.collect()
    if _IS_CUDA:
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _restore_tier1():
    if 'router' not in globals() or router is None:
        return
    for m in router.models.values():
        m.to(DEVICE)
    gc.collect()
    if _IS_CUDA:
        torch.cuda.empty_cache()


def _gpu_free_gb() -> float:
    if not _IS_CUDA:
        return 0.0
    return torch.cuda.mem_get_info()[0] / 1024 ** 3


# ═══════════════════════════════════════════════════════════════════════════
# SecureBERTInvestigator  — cisco-ai/SecureBERT2.0-base + LoRA
# ═══════════════════════════════════════════════════════════════════════════

class SecureBERTInvestigator:
    """
    Tier-2 investigator built on cisco-ai/SecureBERT2.0-base (ModernBERT).
    Raises on load failure — no surrogate path.

    Tier-1 must be offloaded to CPU before calling this constructor
    so that VRAM is free for the fp16 base (440 MB) + LoRA adapters.
    On CPU-only runs (e.g. CUDA Error 804 driver mismatch), fp16 is
    replaced by fp32 automatically via the _DTYPE sentinel.
    """

    _MODEL_NAME = "cisco-ai/SecureBERT2.0-base"
    # fp16 on CUDA (440 MB); fp32 on CPU (no fp16 kernel support on most CPUs)
    _DTYPE      = torch.float16 if _IS_CUDA else torch.float32

    def __init__(self, feat_names: list):
        self.feat_names   = feat_names
        self.model        = None
        self.tokenizer    = None
        self._model_id    = self._MODEL_NAME   # FIX: was self.MODEL_NAME (AttributeError)
        self.is_surrogate = False
        gc.collect()
        if _IS_CUDA:
            torch.cuda.empty_cache()
        print(f"  SecureBERT  GPU free : {_gpu_free_gb():.2f} GB")
        print(f"  SecureBERT  loading  {self._MODEL_NAME} "
              f"[{self._DTYPE}] ...")

        tok = AutoTokenizer.from_pretrained(
            self._MODEL_NAME, token=_hf_token, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        self.tokenizer = tok

        ckpt_path = (cfg.models_dir / "tier2" /
                     "securebert_lora_SecureBERT2.0-base")

        if ckpt_path.exists():
            try:
                json.loads((ckpt_path / "adapter_config.json").read_text())
                print(f"  SecureBERT  checkpoint found → {ckpt_path.name}")
            except Exception:
                print(f"  SecureBERT  corrupt checkpoint — deleting and retraining")
                import shutil as _sh
                _sh.rmtree(ckpt_path)

        base = AutoModelForSequenceClassification.from_pretrained(
            self._MODEL_NAME,
            num_labels=2,
            token=_hf_token,
            trust_remote_code=True,
            ignore_mismatched_sizes=True,
            torch_dtype=self._DTYPE,
        )

        if ckpt_path.exists():
            self.model = PeftModel.from_pretrained(base, str(ckpt_path)).to(DEVICE)
            print(f"  SecureBERT  LoRA checkpoint loaded ✅")
        else:
            leaf_names = {n.split(".")[-1]
                          for n, m in base.named_modules()
                          if isinstance(m, nn.Linear)}
            print(f"  SecureBERT  linear leaf names: "
                  f"{sorted(leaf_names)[:15]} ...")

            lora_targets = next(
                (list(cand)
                 for cand in [("Wqkv",     "Wo"),
                               ("qkv_proj", "out_proj"),
                               ("in_proj",  "out_proj"),
                               ("query",    "value")]
                 if all(t in leaf_names for t in cand)),
                None)
            if lora_targets is None:
                raise RuntimeError(
                    f"LoRA targets not resolved for {self._MODEL_NAME}.\n"
                    f"Leaf linear names: {sorted(leaf_names)}"
                )
            print(f"  SecureBERT  LoRA targets → {lora_targets}")

            lora_cfg = LoraConfig(
                task_type=TaskType.SEQ_CLS,
                r=cfg.securebert_lora_rank,
                lora_alpha=cfg.securebert_lora_scaling,  # FIX: was securebert_lora_alpha
                target_modules=lora_targets,
                lora_dropout=0.1,
                bias="none",
            )
            self.model = get_peft_model(base, lora_cfg).to(DEVICE)
            self._finetune()
            ckpt_path.mkdir(parents=True, exist_ok=True)
            self.model.save_pretrained(str(ckpt_path))
            print(f"  SecureBERT  LoRA checkpoint saved → {ckpt_path.name}")

        self.model.eval()
        n_trainable = sum(p.numel() for p in self.model.parameters()
                          if p.requires_grad)
        n_total     = sum(p.numel() for p in self.model.parameters())
        print(f"  SecureBERT  ready  device={DEVICE}  "
              f"trainable={n_trainable:,}/{n_total:,}  "
              f"dtype={self._DTYPE} ✅")

    def _finetune(self, n_epochs: int = 10):
        """
        Fine-tune LoRA adapters on all protocols' training data.
        LoRA params upcast to fp32 before training; GradScaler + autocast
        handle the mixed-precision boundary on CUDA.
        On CPU, autocast uses bfloat16 and GradScaler is disabled.
        """
        X_parts, y_parts, proto_tags = [], [], []
        for p in cfg.protocols:
            X_p = np.load(cfg.data_path(p, "X_train"))[:5000]
            y_p = np.load(cfg.data_path(p, "y_train"))[:5000]
            X_parts.append(X_p)
            y_parts.append(y_p)
            proto_tags.extend([p] * len(X_p))
        X_all      = np.concatenate(X_parts)
        y_all      = np.concatenate(y_parts)
        proto_tags = np.array(proto_tags)

        # Upcast only trainable (LoRA) params to fp32; base stays at _DTYPE
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = param.data.float()

        from transformers import get_linear_schedule_with_warmup
        from torch.amp import GradScaler

        opt = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=2e-5, weight_decay=0.01)
        batch_size  = 32
        total_steps = (len(X_all) // batch_size) * n_epochs
        sched       = get_linear_schedule_with_warmup(
            opt, max(1, total_steps // 10), total_steps)

        # FIX: use DEVICE.type instead of torch.cuda.is_available() so that
        # a broken CUDA environment (Error 804) that still passes
        # is_available() does not crash GradScaler initialisation.
        scaler     = GradScaler(DEVICE.type, enabled=_IS_CUDA)
        cast_dtype = torch.float16 if _IS_CUDA else torch.bfloat16

        self.model.train()
        for ep in range(1, n_epochs + 1):
            perm      = torch.randperm(len(X_all))
            ep_loss   = 0.0
            n_batches = 0
            for i in range(0, len(X_all), batch_size):
                idx   = perm[i:i + batch_size]
                texts = [_flow_to_text(X_all[j], self.feat_names, proto_tags[j])
                         for j in idx.tolist()]
                max_len = min(cfg.securebert_max_len,
                              getattr(self.tokenizer, 'model_max_length',
                                      cfg.securebert_max_len))
                enc = self.tokenizer(texts, padding=True, truncation=True,
                                     max_length=max_len,
                                     return_tensors='pt').to(DEVICE)
                yb  = torch.LongTensor(y_all[idx.numpy()]).to(DEVICE)
                with torch.autocast(device_type=DEVICE.type, dtype=cast_dtype):
                    loss = F.cross_entropy(self.model(**enc).logits, yb)
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                ep_loss   += loss.item()
                n_batches += 1
                del enc, yb, loss
            print(f"  SecureBERT  finetune ep {ep}/{n_epochs}  "
                  f"loss={ep_loss / n_batches:.4f}")

        self.model.eval()
        # Restore trainable params back to _DTYPE for inference efficiency
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = param.data.to(self._DTYPE)

    def predict_proba(self, X: np.ndarray, proto: str) -> np.ndarray:
        if len(X) == 0:
            return np.array([], dtype=np.float32)
        if self.model is None:
            raise RuntimeError("SecureBERT not loaded — call constructor first.")
        self.model.eval()
        probs  = []
        ctx    = self._rag_context(proto)
        prefix = f"{ctx} [SEP] " if ctx else ""
        for i in range(0, len(X), cfg.t2_batch_size):
            texts = [f"{prefix}{_flow_to_text(x, self.feat_names, proto)}"
                     for x in X[i:i + cfg.t2_batch_size]]
            enc = self.tokenizer(texts, padding=True, truncation=True,
                                 max_length=cfg.securebert_max_len,
                                 return_tensors='pt').to(DEVICE)
            with torch.no_grad():
                probs.append(
                    F.softmax(self.model(**enc).logits, dim=1)[:, 1].cpu())
        return torch.cat(probs).numpy()

    def _rag_context(self, proto: str) -> str:
        if not globals().get('_KB_AVAILABLE') or globals().get('kb') is None:
            return ""
        try:
            res = kb.retrieve_filtered(
                f"{proto} attack indicators intrusion detection", top_k=2)
            return " ".join(r['document']['content'][:200] for r in res)
        except Exception:
            return ""


# ═══════════════════════════════════════════════════════════════════════════
# MultiTierOrchestrator
# ═══════════════════════════════════════════════════════════════════════════

class MultiTierOrchestrator:
    """Three-tier probability-gated cascade (paper Algorithm 3)."""

    def __init__(self, router, t2, thresholds,
                 tau_esc=None, tau_esc2=None, tau_cls=None,
                 w1=cfg.t3_w1, w2=cfg.t3_w2):
        self.router   = router
        self.t2       = t2
        self.thresh   = {p: v['threshold'] for p, v in thresholds.items()}
        self.tau_esc  = tau_esc  if tau_esc  is not None else cfg.esc_t1
        self.tau_esc2 = tau_esc2 if tau_esc2 is not None else cfg.esc_t2
        self.tau_cls  = tau_cls  if tau_cls  is not None else cfg.clf_threshold
        self.w1       = w1
        self.w2       = w2
        self._stats   = {'t1': 0, 't2': 0, 't3': 0}

        if not (self.tau_esc < self.tau_cls):
            raise ValueError(
                f"tau_esc ({self.tau_esc:.4f}) must be < tau_cls ({self.tau_cls:.4f})"
            )
        if not (self.tau_esc2 < self.tau_cls):
            raise ValueError(
                f"tau_esc2 ({self.tau_esc2:.4f}) must be < tau_cls ({self.tau_cls:.4f})"
            )
        if not (self.tau_esc2 > self.tau_esc):
            raise ValueError(
                f"tau_esc2 ({self.tau_esc2:.4f}) must be > tau_esc ({self.tau_esc:.4f})"
            )

        print(f"  MultiTierOrchestrator routing zones (Algorithm 3):")
        print(f"    T1 exit BENIGN : f_p(x) <  {self.tau_esc:.4f}")
        print(f"    T1→T2 escalate : f_p(x) ∈  [{self.tau_esc:.4f}, {self.tau_cls:.4f})")
        print(f"    T2 exit BENIGN : t2(x)  <  {self.tau_esc2:.4f}")
        print(f"    T2→T3 escalate : t2(x)  ∈  [{self.tau_esc2:.4f}, {self.tau_cls:.4f})")
        print(f"    T1/T2 exit ATK : score  ≥  {self.tau_cls:.4f}")

    def predict_batch(self, X, proto):
        N         = len(X)
        _, probs1 = self.router.predict(X, proto)
        p_t1      = probs1[:, 1]

        # Initialise: T1 hard decisions, all flows at Tier 1
        preds = (p_t1 >= self.tau_cls).astype(int)
        tiers = np.ones(N, dtype=int)
        p_t2  = np.full(N, np.nan)

        esc1_mask = (p_t1 > self.tau_esc) & (p_t1 < self.tau_cls)
        esc1_idx  = np.where(esc1_mask)[0]
        self._stats['t1'] += int((~esc1_mask).sum())

        if len(esc1_idx) == 0:
            return preds, tiers, p_t1, p_t2

        t2_probs       = self.t2.predict_proba(X[esc1_idx], proto)
        p_t2[esc1_idx] = t2_probs

        mask_confident = t2_probs >= self.tau_cls                          # T2 attack exit
        mask_uncertain = (t2_probs >= self.tau_esc2) & ~mask_confident    # T2→T3
        # FIX: T2 benign exits were not counted in _stats, causing
        # tier_pcts to sum to < 100% under adversarial inputs.
        mask_t2_benign = ~mask_confident & ~mask_uncertain                 # T2 benign exit

        idx_confident = esc1_idx[mask_confident]
        idx_uncertain = esc1_idx[mask_uncertain]
        idx_t2_benign = esc1_idx[mask_t2_benign]

        if len(idx_t2_benign) > 0:
            preds[idx_t2_benign] = 0    # T2 confident benign
            tiers[idx_t2_benign] = 2

        if len(idx_confident) > 0:
            preds[idx_confident] = (
                t2_probs[mask_confident] >= self.tau_cls).astype(int)
            tiers[idx_confident] = 2

        # All T2 exits counted together (benign + confident attack)
        self._stats['t2'] += len(idx_t2_benign) + len(idx_confident)

        if len(idx_uncertain) > 0:
            preds[idx_uncertain] = (
                self.w1 * p_t1[idx_uncertain]
                + self.w2 * t2_probs[mask_uncertain] >= 0.5
            ).astype(int)
            tiers[idx_uncertain] = 3
            self._stats['t3']   += len(idx_uncertain)

        return preds, tiers, p_t1, p_t2

    def reset_stats(self):
        self._stats = {'t1': 0, 't2': 0, 't3': 0}

    def tier_pcts(self, n: int) -> tuple:
        total  = sum(self._stats.values())
        safe_n = max(n, 1)
        if total != n:
            print(f"  ⚠️  tier_pcts: stats sum={total} ≠ n={n}")
        return (self._stats['t1'] / safe_n * 100,
                self._stats['t2'] / safe_n * 100,
                self._stats['t3'] / safe_n * 100)


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

print("HADES Cell 5 — Tier-2/3 Instantiation & Evaluation")
print(f"  τ_esc={TAU_ESC:.4f}  τ_cls={TAU_CLS:.4f}  τ_esc2={TAU_ESC2:.4f}")
print(f"  Escalation T1→T2: ({TAU_ESC:.4f}, {TAU_CLS:.4f})  "
      f"T2→T3: ({TAU_ESC2:.4f}, {TAU_CLS:.4f})")
print(f"  device={DEVICE}  _IS_CUDA={_IS_CUDA}")
print(f"  ⚠️  Table 4b + 4c run in Cell 7 (after co-evo Cell 6)")
t0 = time.time()

# ── Feature names ─────────────────────────────────────────────────────────
feat_names = []
for proto in cfg.protocols:
    fn_path = cfg.data_dir / proto / "feature_names.txt"
    if fn_path.exists():
        feat_names = [l.strip() for l in fn_path.read_text().splitlines()
                      if l.strip()]
        if len(feat_names) == cfg.input_dim:
            break
if len(feat_names) != cfg.input_dim:
    feat_names = [f"feat_{i}" for i in range(cfg.input_dim)]

print("Computing MI top-20 feature rankings...")
for proto in cfg.protocols:
    X_path = cfg.data_path(proto, "X_train")
    y_path = cfg.data_path(proto, "y_train")
    if not X_path.exists():
        print(f"  {proto:12s}  skipped")
        continue
    if not _load_mi_features(proto, feat_names):
        _init_mi_features(proto, np.load(X_path), np.load(y_path), feat_names)

# ── Tier-2 ────────────────────────────────────────────────────────────────
print(f"\n── Tier-2: SecureBERT Investigator ──")
print("  Offloading Tier-1 to CPU to free VRAM for SecureBERT...")
_offload_tier1()
if _IS_CUDA:
    print(f"  GPU free after T1 offload: {_gpu_free_gb():.2f} GB")
else:
    print("  CPU mode — no GPU free metric")

tier2 = SecureBERTInvestigator(feat_names)
print(f"  mode = SecureBERT ({tier2._model_id})")

_restore_tier1()
if _IS_CUDA:
    print(f"  GPU free after T1 restore: {_gpu_free_gb():.2f} GB")

# ── Tier-3 ────────────────────────────────────────────────────────────────
print(f"\n── Tier-3: MultiTierOrchestrator ──")
with open(cfg.results_dir / "calibrated_thresholds.json") as f:
    _t1_thresholds_raw = json.load(f)
_t1_thresholds = {k: v for k, v in _t1_thresholds_raw.items()
                  if not k.startswith("_")}
orchestrator = MultiTierOrchestrator(router, tier2, _t1_thresholds)
print(f"  T1 weight={cfg.t3_w1}  T2 weight={cfg.t3_w2}  "
      f"τ_esc={orchestrator.tau_esc:.4f}  τ_esc2={orchestrator.tau_esc2:.4f}")

# ── T2 threshold calibration (FP-cost-weighted) ───────────────────────────
def _fp_cost_score(y, preds, lam=FP_COST):
    if len(np.unique(y)) < 2:
        if y.sum() == 0:
            return float(1.0 / max(1.0 + lam * int((preds == 1).sum()), 1e-9))
        tp = int((preds == 1).sum())
        fn = int((preds == 0).sum())
        return float(tp / max(tp + fn, 1e-9))
    cm = confusion_matrix(y, preds)
    if cm.shape != (2, 2):
        return 0.0
    tn, fp, fn, tp = cm.ravel()
    return float(tp / max(tp + fn + lam * fp, 1e-9))


print("\n── T2 threshold calibration (FP-cost-weighted) ──")
t2_thresholds = {}
for proto in router.active_protocols():
    X_v = np.load(cfg.data_path(proto, "X_val"))
    y_v = np.load(cfg.data_path(proto, "y_val"))
    _, p1        = router.predict(X_v, proto)
    f1_score_vec = p1[:, 1]
    esc_mask     = ((f1_score_vec > cfg.esc_t1) &
                    (f1_score_vec < cfg.clf_threshold))
    n_esc        = int(esc_mask.sum())
    used_adv     = False

    if n_esc < 20:
        # Adversarial fallback: generate uncertain-zone flows via FGSM
        bert_on_gpu = (tier2.model is not None and
                       next(tier2.model.parameters()).is_cuda)
        if bert_on_gpu:
            tier2.model.to('cpu')
            gc.collect()
            if _IS_CUDA:
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        try:
            m_proto = router.models.get(proto)
            if m_proto is not None:
                m_proto.eval()
                adv_parts = []
                for i in range(0, len(X_v), 512):
                    xb = torch.FloatTensor(X_v[i:i + 512]).to(DEVICE)
                    yb = torch.LongTensor(y_v[i:i + 512]).to(DEVICE)
                    adv_parts.append(
                        fgsm(m_proto, xb, yb, 0.2, proto=proto)
                        .detach().cpu().numpy())
                    del xb, yb
                X_adv    = np.concatenate(adv_parts)
                _, p_adv = router.predict(X_adv, proto)
                esc_adv  = ((p_adv[:, 1] > cfg.esc_t1) &
                            (p_adv[:, 1] < cfg.clf_threshold))
                n_esc_adv = int(esc_adv.sum())
                if n_esc_adv >= 20:
                    esc_mask = esc_adv
                    X_v      = X_adv
                    n_esc    = n_esc_adv
                    used_adv = True
                    print(f"  {proto:12s}  adv fallback: n_esc={n_esc_adv}")
                else:
                    print(f"  {proto:12s}  adv fallback: "
                          f"only {n_esc_adv} escalated (<20)")
        except RuntimeError as ex:
            print(f"  {proto:12s}  ⚠️  adv fallback RuntimeError: {ex}")
            if _IS_CUDA:
                torch.cuda.empty_cache()
        finally:
            if bert_on_gpu:
                tier2.model.to(DEVICE)

    if n_esc < 10:
        t2_thresholds[proto] = cfg.clf_threshold
        print(f"  {proto:12s}  insufficient escalated flows ({n_esc}<10) "
              f"→ t2* = τ_cls = {cfg.clf_threshold:.4f} (Bayes-optimal, §3.3)")
        continue

    t2_probs = tier2.predict_proba(X_v[esc_mask], proto)
    y_esc    = y_v[esc_mask]
    best_t   = cfg.clf_threshold
    best_s   = 0.0
    for t in np.linspace(0.3, 0.9, 30):
        s = _fp_cost_score(y_esc, (t2_probs >= t).astype(int))
        if s > best_s:
            best_s, best_t = s, float(t)
    t2_thresholds[proto] = best_t
    print(f"  {proto:12s}  t2*={best_t:.3f}  score={best_s:.4f}  "
          f"n={n_esc}  [{'adv' if used_adv else 'clean'} val]")

orchestrator.t2_thresh = t2_thresholds
with open(cfg.results_dir / "tier2_calibrated_thresholds.json", "w") as f:
    json.dump(t2_thresholds, f, indent=2)
print(f"  tier2_calibrated_thresholds.json saved")

# ── α_T2 validation sweep (Tier-3 ensemble weight) ───────────────────────
print("\n── α_T2 validation sweep (Tier-3 ensemble weight) ──")
alpha_candidates = np.linspace(0.5, 0.9, 9)
alpha_results    = {}

bert_on_gpu_sweep = (tier2.model is not None and
                     next(tier2.model.parameters()).is_cuda)
if bert_on_gpu_sweep:
    tier2.model.to('cpu')
    gc.collect()
    if _IS_CUDA:
        torch.cuda.empty_cache()

for proto in router.active_protocols():
    X_v = np.load(cfg.data_path(proto, "X_val"))
    y_v = np.load(cfg.data_path(proto, "y_val"))
    m_p = router.models[proto]
    m_p.eval()
    adv_parts = []
    for i in range(0, len(X_v), 512):
        xb = torch.FloatTensor(X_v[i:i + 512]).to(DEVICE)
        yb = torch.LongTensor(y_v[i:i + 512]).to(DEVICE)
        adv_parts.append(
            fgsm(m_p, xb, yb, 0.2, proto=proto).detach().cpu().numpy())
        del xb, yb
    X_v_adv = np.concatenate(adv_parts)
    del adv_parts

    _, p1_adv = router.predict(X_v_adv, proto)
    s1        = p1_adv[:, 1]
    t3_mask   = (s1 > cfg.esc_t2) & (s1 < cfg.clf_threshold)
    n_t3      = int(t3_mask.sum())

    if n_t3 < 50:
        alpha_results[proto] = {
            'alpha_best': cfg.t3_w2,
            'n_val':      n_t3,
            'note':       'insufficient T3 samples — retain default 0.70',
        }
        print(f"  {proto:12s}  n_t3={n_t3} (<50)  "
              f"α_T2* = {cfg.t3_w2} (default)")
        continue

    if bert_on_gpu_sweep:
        tier2.model.to(DEVICE)
        if _IS_CUDA:
            torch.cuda.empty_cache()

    s2   = tier2.predict_proba(X_v_adv[t3_mask], proto)
    y_t3 = y_v[t3_mask]

    if bert_on_gpu_sweep:
        tier2.model.to('cpu')
        gc.collect()
        if _IS_CUDA:
            torch.cuda.empty_cache()

    best_alpha = cfg.t3_w2
    best_f1    = 0.0
    for alpha in alpha_candidates:
        preds_a = ((1 - alpha) * s1[t3_mask] + alpha * s2 >= 0.5).astype(int)
        f1_a    = float(f1_score(y_t3, preds_a, zero_division=0))
        if f1_a > best_f1:
            best_f1, best_alpha = f1_a, float(alpha)
    alpha_results[proto] = {
        'alpha_best': best_alpha,
        'n_val':      n_t3,
        'val_f1':     best_f1,
    }
    print(f"  {proto:12s}  α_T2*={best_alpha:.2f}  val_F1={best_f1:.4f}  "
          f"n={n_t3}  [adv val, FGSM ε=0.2]")

if bert_on_gpu_sweep:
    tier2.model.to(DEVICE)
    if _IS_CUDA:
        torch.cuda.empty_cache()

# Update orchestrator ensemble weights from http calibration (primary protocol)
http_alpha = alpha_results.get('http', {}).get('alpha_best', cfg.t3_w2)
if 'val_f1' not in alpha_results.get('http', {}):
    print(f"  ⚠️  http alpha not calibrated — "
          f"using default cfg.t3_w2={cfg.t3_w2:.2f}")
orchestrator.w2 = http_alpha
orchestrator.w1 = 1.0 - http_alpha
print(f"  Ensemble weights updated: "
      f"T1={orchestrator.w1:.2f}  T2={orchestrator.w2:.2f} ✅")

with open(cfg.results_dir / "alpha_t2_sweep.json", "w") as f:
    json.dump(alpha_results, f, indent=2)
print(f"  alpha_t2_sweep.json saved  (pre-co-evo baseline)")

# ── Table 4a: Clean evaluation ────────────────────────────────────────────
print("\n── Multi-tier evaluation — CLEAN (Table 4a) ──")
print(f"  {'Protocol':12s}  {'T1 F1':7s}  {'MT F1':7s}  {'ΔF1':7s}  "
      f"{'T1%':6s}  {'T2%':6s}  {'T3%':6s}  {'MT FPR':7s}")
print("  " + "─" * 72)
t4a_results = {}
rng_eval    = np.random.default_rng(cfg.seed)
for proto in router.active_protocols():
    X_all = np.load(cfg.data_path(proto, "X_test"))
    y_all = np.load(cfg.data_path(proto, "y_test"))
    idx   = rng_eval.choice(len(X_all), min(cfg.t2_eval_cap, len(X_all)),
                             replace=False)
    X_te, y_te = X_all[idx], y_all[idx]

    orchestrator.reset_stats()
    preds, tiers, p_t1, _ = orchestrator.predict_batch(X_te, proto)
    mt_f1  = float(f1_score(y_te, preds, zero_division=0))
    mt_fpr = float(((preds == 1) & (y_te == 0)).sum() /
                   max((y_te == 0).sum(), 1))
    # T1 F1 uses global cascade threshold, not the per-protocol calibrated τ
    t1_f1  = float(f1_score(y_te,
                             (p_t1 >= orchestrator.tau_cls).astype(int),
                             zero_division=0))
    t1_pct, t2_pct, t3_pct = orchestrator.tier_pcts(len(y_te))
    print(f"  {proto.upper():12s}  {t1_f1:.4f}   {mt_f1:.4f}   "
          f"{mt_f1 - t1_f1:+.4f}  {t1_pct:5.1f}%  {t2_pct:5.1f}%  "
          f"{t3_pct:5.1f}%  {mt_fpr:.4f}")
    t4a_results[proto] = {
        "t1_f1":    round(t1_f1,        4),
        "mt_f1":    round(mt_f1,        4),
        "delta_f1": round(mt_f1 - t1_f1, 4),
        "mt_fpr":   round(mt_fpr,       4),
        "t1_pct":   round(t1_pct,       2),
        "t2_pct":   round(t2_pct,       2),
        "t3_pct":   round(t3_pct,       2),
        "n_eval":   len(y_te),
        "t2_mode":  "SecureBERT",
    }

mean_t1 = float(np.mean([v["t1_f1"] for v in t4a_results.values()]))
mean_mt = float(np.mean([v["mt_f1"] for v in t4a_results.values()]))
print(f"\n  Mean T1-only F1    : {mean_t1:.4f}")
print(f"  Mean Multi-tier F1 : {mean_mt:.4f}  (Δ={mean_mt - mean_t1:+.4f})")
print(f"  Note: 0% escalation on clean data is expected — Tier-1 is bimodal")
print(f"        after co-evolutionary training. See Table 4b in Cell 7.")

# ── Save outputs ──────────────────────────────────────────────────────────
(pd.DataFrame(t4a_results).T
   .reset_index()
   .rename(columns={"index": "protocol"})
   .to_csv(cfg.results_dir / "tier23_evaluation.csv", index=False))
print(f"  tier23_evaluation.csv saved  (pre-co-evo clean baseline)")

with open(cfg.results_dir / "demo_results.json", "w") as f:
    json.dump({p: {
        "f1":          v["mt_f1"],
        "fpr":         v["mt_fpr"],
        "n_samples":   v["n_eval"],
        "n_escalated": int(v["n_eval"] * (1 - v["t1_pct"] / 100)),
        "tier_usage":  [v["t1_pct"], v["t2_pct"], v["t3_pct"]],
        "t2_mode":     v["t2_mode"],
    } for p, v in t4a_results.items()}, f, indent=2)
print(f"  demo_results.json saved  (adv columns added by Cell 7)")

print(f"\nCell 5 complete in {(time.time() - t0) / 60:.1f} min")
CELL_5_DONE = True
print("CELL_5_DONE = True  ✅  proceed to Cell 6")