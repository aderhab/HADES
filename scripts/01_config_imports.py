"""
HADES reproduction -- Config & Imports
Auto-exported from notebooks/hades_reproduction.ipynb (cell 1).
Run in numeric order -- each depends on globals from prior cells,
mirroring the notebook own execution-order guards (e.g. CELL_N_DONE).
"""

# ═══════════════════════════════════════════════════════════════════════════
# HADES — Cell 1: Config & Imports
# ═══════════════════════════════════════════════════════════════════════════

import os, random, warnings
from dataclasses import dataclass, field
from pathlib import Path

warnings.filterwarnings('ignore', category=UserWarning, module='transformers')
warnings.filterwarnings('ignore', category=FutureWarning, module='sklearn')
os.environ['TRANSFORMERS_VERBOSITY'] = 'error'

# ── Core imports ─────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import (f1_score, precision_score, recall_score,
                              confusion_matrix, roc_auc_score, accuracy_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer
from imblearn.over_sampling import SMOTE

import joblib
import json

# ── Device ───────────────────────────────────────────────────────────────────
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ── HuggingFace credentials ───────────────────────────────────────────────────
# HF_TOKEN must be provided via environment variable — never hardcode secrets.
# export HF_TOKEN=your_token_here  (needed to download ehsanaghaei/SecureBERT)
if not (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")):
    print("⚠️  HF_TOKEN not set — SecureBERT download will be skipped.")

# ═══════════════════════════════════════════════════════════════════════════
# Config — every field maps to a paper definition or equation
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class HADESConfig:
    # ── Paths ────────────────────────────────────────────────────────────
    base_path   : Path = Path("ASOC_Project")
    data_dir    : Path = field(default=None)
    models_dir  : Path = field(default=None)
    results_dir : Path = field(default=None)

    # ── Protocols (§1.1 partition {X_p}) ─────────────────────────────────
    protocols   : tuple = ("http", "dns", "ssh", "ftp", "tcpother", "udpother")

    ae_protocol          : str = "tcpother"
    csv_chunksize        : int = 200_000   # rows per chunk (~150 MB per chunk at 77 cols)
    max_benign_per_proto : int = 150_000   # cap benign rows per protocol to save RAM

    # ── Feature space (§1.1: X = R^d, d=83 after CIC-IDS-2018 preprocessing) ──
    input_dim : int   = 83
    seed      : int   = 42

    # ae_fusion_weight: AE/clf blend in hybrid_predict (Remark 1.1).
    # 1.0 = clf-only (best per tab:ae_ablation).
    ae_fusion_weight : float = 1.0

    t2_batch_size : int = 16

    # ── Tier-2 evaluation cap (Cell 5) ───────────────────────────────────
    # Max flows per protocol sampled for T2/T3 evaluation (paper N_eval = 2,000).
    t2_eval_cap : int = 2_000

    t3_w1 : float = 0.30   # Tier-1 weight in Tier-3 fusion
    t3_w2 : float = 0.70   # Tier-2 weight in Tier-3 fusion

    lambda_conf : float = 0.05  # entropy regularisation weight in BlueAgent TRADES loss
                                # (paper §3.2, escalation-pathway preservation term)
                                # 0.00 = pure TRADES, over-hardens Tier-1 (not used)
                                # 0.05 = production value used in all reported results
                                # 0.10 = stronger preservation, slight F1 trade-off

    # ── Temperature scaling (§3.3 / Cell 4 ProtocolRouter) ───────────────
    # Applied as logits / router_temperature before softmax.
    # Spreads the output distribution, widening the uncertain zone
    # [τ_esc, τ_cls) = [0.1667, 0.8333) and increasing Tier-2 escalation
    # rate on adversarial inputs. Value=1.0 means no scaling.
    # Production run: 3.0  (empirically tuned; disclosed in paper §3.3).
    router_temperature : float = 3.0

    # ── Tier-1 architecture (§3.1) ────────────────────────────────────────
    embed_dim  : int   = 64
    num_heads  : int   = 4
    num_layers : int   = 4
    ff_dim     : int   = 128
    dropout    : float = 0.1

    # ── LoRA (§3.1) ───────────────────────────────────────────────────────
    # r=8, scaling=16.  Adapters: input_proj (d→e), clf[1] (e→f), clf[4] (f→2),
    #   attn in_proj ×L (e→3e), attn out_proj layer-0 (e→e).
    # Trainable params: 1,176+1,536+1,040+8,192+1,024 = 12,968 (paper §3.1 ✓)
    lora_rank    : int = 8
    lora_scaling : int = 16   # LoRA α scaling factor

    # ── Training ──────────────────────────────────────────────────────────
    batch_size   : int   = 256
    lr           : float = 1e-4
    weight_decay : float = 0.01
    grad_clip    : float = 1.0

    protocol_epochs : dict = field(default_factory=lambda: {
        "http": 10, "dns": 20, "ssh": 40,
        "ftp": 15, "tcpother": 30, "udpother": 10,
    })

    # ── Adversarial budgets (Def. 1.2: B_eps(x)) ─────────────────────────
    eps_train : float = 0.05
    eps_eval  : float = 0.30

    # ── SMOTE ─────────────────────────────────────────────────────────────
    smote_max_ratio   : int  = 10
    smote_min_samples : int  = 100
    smote_overrides   : dict = field(default_factory=lambda: {
        "tcpother": 50,
        "http":     3,
    })

    # ── Tier-2 prompt engineering ─────────────────────────────────────────
    # If True, _flow_to_text appends MITRE ATT&CK attack-signature context
    # to the SecureBERT prompt (RAG-style enrichment).
    # Production run used True — disclosed in paper §3.3 supplementary.
    # Set False for a clean ablation that matches the paper's main text.
    use_sig_context : bool = True

    # ── Threshold calibration (§3.3) ─────────────────────────────────────
    calibration_protocols    : tuple = ("ssh", "tcpother", "http")
    calibration_recall_floor : float = 0.90

    # ── Bayesian classification threshold (eq:bayes_threshold) ───────────
    # τ*_cls = λ/(λ+1),  λ = c_FN/c_FP = 5
    lambda_cost   : float = 5.0
    clf_threshold : float = 5.0 / 6.0   # 0.8333

    # ── Escalation thresholds (eq:escalation_threshold) ──────────────────
    # τ_esc1 = 1/(1+λ) = 0.1667  ← Bayes-optimal T1→T2 lower bound (Elkan 2001)
    #                               Flows below τ_esc1 classified benign by T1.
    # τ_esc2 = 2/(1+λ) = 0.3333  ← DESIGN CHOICE (NOT Bayes-optimal).
    #                               Narrows T2→T3 uncertainty zone; justified by
    #                               T2 being a stronger investigator (§3.3, P7).
    # τ_cls  = λ/(1+λ) = 0.8333  ← Bayes-optimal attack decision boundary.
    esc_t1 : float = field(default=None)   # set in __post_init__
    esc_t2 : float = field(default=None)   # set in __post_init__

    # ── Co-evolution (§3.2 / §4.2) ───────────────────────────────────────
    coevo_generations   : int = 50
    coevo_steps_per_gen : int = 15

    exp3_gamma   : float = 0.03  # exploration floor (Bubeck & Cesa-Bianchi 2012)
    exp3_eta_amp : float = 3.0   # finite-horizon practical rate amplifier

    # ── Co-evolution ε schedule (RedAgent.maybe_escalate) ────────────────
    eps_start             : float = 0.20
    eps_max               : float = 0.50
    eps_escalate_by       : float = 0.10
    # Escalate after this many consecutive gens with ASR < asr_escalate_floor.
    # Independent of immune_min_gen (paper §3.2 Alg. 2, line 14 fix).
    eps_escalate_patience : int   = 1

    asr_escalate_floor : float = 0.05
    min_atk_ratio      : float = 0.02
    min_atk_for_asr    : int   = 20
    coevo_eval_n       : int   = 500
    coevo_buf_size     : int   = 50_000

    # ── Immune / convergence stopping criteria ────────────────────────────
    # None = disabled (paper reported run: both disabled via immune_min_gen=None)
    immune_min_gen   : int   = None
    immune_window    : int   = 5
    immune_threshold : float = 0.05
    conv_window      : int   = 10
    conv_tol         : float = 0.005
    conv_min_gens    : int   = None
    promotion_delta  : float = 0.02

    # ── TRADES 1/β schedule — loss = L_CE + (1/β_t)·KL  (eq:trades) ─────
    trades_beta_max : float = 6.0   # β at ASR=0  →  1/β=1/6 (light KL)
    trades_beta_min : float = 1.0   # β at ASR=1  →  1/β=1   (heavy KL)

    # ── BlueAgent optimiser ───────────────────────────────────────────────
    coevo_lr           : float = 1e-4
    coevo_batch_size   : int   = 128
    trades_inner_steps : int   = 10

    # ── BlueAgent TRADES stabilisation ───────────────────────────────────
    trades_grad_surgery  : bool  = True
    trades_max_grad_norm : float = 5.0
    trades_min_f1_clean  : float = 0.85

    # ── Per-protocol ε caps (sample-size-based) ───────────────────────────
    eps_protocol_caps : dict = field(default_factory=lambda: {
        "http":     0.50,
        "dns":      0.50,
        "ftp":      0.45,
        "udpother": 0.40,
        "tcpother": 0.30,
        "ssh":      0.35,
    })

    # ── Experience buffer ─────────────────────────────────────────────────
    buf_mix : float = 0.5

    # ── Temporal LoRA Averaging (TLA) ─────────────────────────────────────
    tla_window    : int = 5
    tla_start_gen : int = 10

    # ── Protocol surrogate weights (eq:surrogate) ─────────────────────────
    # DESIGN CHOICE: deviate from raw CIC-IDS-2018 attack-flow shares to
    # reflect operational severity and pre-hardening vulnerability (§3.4).
    #   http=0.48  dominant protocol, primary attack surface
    #   dns=0.20   up-weighted: largest pre-hardening SDR gap (Δ_FGSM=0.56)
    #   ftp=0.12   second-highest real-world FTP exposure
    #   ssh=0.10   up-weighted 4× for high operational severity (2.5% raw share)
    #   tcpother=0.06 / udpother=0.04  catch-alls
    # Raw dataset shares: http=50.3% dns=28.2% ftp=7.8% udp=7.6% tcp=3.7% ssh=2.5%
    protocol_weights : dict = field(default_factory=lambda: {
        "http":     0.48,
        "dns":      0.20,
        "ftp":      0.12,
        "ssh":      0.10,
        "tcpother": 0.06,
        "udpother": 0.04,
    })

    # ── Tier-2 SecureBERT LoRA (§3.3 / Cell 5) ───────────────────────────
    securebert_name         : str   = "cisco-ai/SecureBERT2.0-base"
    securebert_lora_targets : tuple = ("Wqkv", "Wo")
    securebert_lora_rank    : int   = 16
    securebert_lora_scaling : int   = 32   # LoRA α for SecureBERT adapters
    securebert_max_len      : int   = 512

    hf_token : str = field(
        default_factory=lambda: (
            os.environ.get("HF_TOKEN") or
            os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
        )
    )

    def __post_init__(self):
        if self.data_dir    is None: self.data_dir    = self.base_path / "datasets/CIC-IDS-2018"
        if self.models_dir  is None: self.models_dir  = self.base_path / "models"
        if self.results_dir is None: self.results_dir = self.base_path / "results"
        self.figures_dir = self.results_dir / "paperfigures"
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        (self.models_dir / "tier1").mkdir(exist_ok=True)
        (self.models_dir / "tier2").mkdir(exist_ok=True)
        (self.results_dir / "tables").mkdir(exist_ok=True)

        if abs(sum(self.protocol_weights.values()) - 1.0) >= 1e-6:
            raise ValueError(
                f"Protocol weights must sum to 1.0, "
                f"got {sum(self.protocol_weights.values()):.6f}"
            )
        if set(self.protocol_weights) != set(self.protocols):
            raise ValueError(
                f"Protocol weights keys {set(self.protocol_weights)} "
                f"must match protocols {set(self.protocols)}"
            )

        self.esc_t1 = 1.0 / (1.0 + self.lambda_cost)   # = 0.1667
        self.esc_t2 = 2.0 / (1.0 + self.lambda_cost)   # = 0.3333

        if not (self.esc_t1 < self.clf_threshold):
            raise ValueError(
                f"esc_t1 ({self.esc_t1:.4f}) must be < clf_threshold ({self.clf_threshold:.4f})"
            )
        if not (self.esc_t2 < self.clf_threshold):
            raise ValueError(
                f"esc_t2 ({self.esc_t2:.4f}) must be < clf_threshold ({self.clf_threshold:.4f})"
            )
        if not (self.esc_t2 > self.esc_t1):
            raise ValueError(
                f"esc_t2 ({self.esc_t2:.4f}) must be > esc_t1 ({self.esc_t1:.4f})"
            )
        if abs(self.t3_w1 + self.t3_w2 - 1.0) >= 1e-6:
            raise ValueError(
                f"Tier-3 weights must sum to 1.0, got {self.t3_w1 + self.t3_w2}"
            )

    # ── Convenience helpers ───────────────────────────────────────────────
    def model_path(self, protocol: str, suffix: str = "lora_adversarial") -> Path:
        return self.models_dir / "tier1" / f"{protocol}_{suffix}.pt"

    def data_path(self, protocol: str, split: str) -> Path:
        return self.data_dir / protocol / f"{split}.npy"

    def scaler_path(self, protocol: str) -> Path:
        return self.data_dir / protocol / "qt_scaler.pkl"


# ═══════════════════════════════════════════════════════════════════════════
# Seed
# ═══════════════════════════════════════════════════════════════════════════

cfg = HADESConfig()

def set_seed(s: int = cfg.seed):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False

set_seed()

# ═══════════════════════════════════════════════════════════════════════════
# Attack signatures
# ═══════════════════════════════════════════════════════════════════════════

_SIG_PATH = cfg.base_path / "threat_intel/attack_signatures.json"
_ATTACK_SIGNATURES: dict = {}

if _SIG_PATH.exists():
    with open(_SIG_PATH) as _f:
        _ATTACK_SIGNATURES = json.load(_f)
    print(f"  ✅ Loaded {len(_ATTACK_SIGNATURES)} attack signatures")
else:
    print("  ⚠️  attack_signatures.json not found — signature features disabled")

# Protocol → [signature dicts] lookup
_PROTO_SIGNATURES: dict = {}
for _sig_name, _sig in _ATTACK_SIGNATURES.items():
    _p = _sig.get("protocol", "").lower().replace("_", "")
    _p_key = {
        "http": "http", "https": "http", "dns": "dns",
        "ssh": "ssh", "ftp": "ftp",
        "tcp_other": "tcpother", "tcpother": "tcpother",
        "udp_other": "udpother", "udpother": "udpother",
    }.get(_p, _p)
    _PROTO_SIGNATURES.setdefault(_p_key, []).append(_sig)

print("  Protocol signature counts:",
      {k: len(v) for k, v in _PROTO_SIGNATURES.items()})

# ═══════════════════════════════════════════════════════════════════════════
# Sanity report
# ═══════════════════════════════════════════════════════════════════════════

# LoRA param count derived from config — no hardcoded paper constant.
n_lora_code = (
    cfg.lora_rank * (cfg.input_dim + cfg.embed_dim)           +  # input_proj
    cfg.lora_rank * (cfg.embed_dim + cfg.ff_dim)              +  # clf[1]
    cfg.lora_rank * (cfg.ff_dim    + 2)                       +  # clf[4]
    cfg.lora_rank * (cfg.embed_dim + 3 * cfg.embed_dim)
                  * cfg.num_layers                            +  # attn in_proj ×L
    cfg.lora_rank * (cfg.embed_dim + cfg.embed_dim)              # attn out_proj layer-0
)

print(f"HADES Cell 1 ready")
print(f"  device          : {DEVICE}"
      + (f"  ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
print(f"  protocols       : {cfg.protocols}")
print(f"  input_dim       : {cfg.input_dim}")
print(f"  clf_threshold   : {cfg.clf_threshold:.4f}  "
      f"[λ/(λ+1), λ={cfg.lambda_cost}]  (eq:bayes_threshold)")
print(f"  esc_t1 / esc_t2 : {cfg.esc_t1:.4f} / {cfg.esc_t2:.4f}  "
      f"(eq:escalation_threshold)")
print(f"  eps_train/eval  : {cfg.eps_train} / {cfg.eps_eval}  (Def 1.2)")
print(f"  lora_rank r     : {cfg.lora_rank}")
print(f"    → LoRA params : {n_lora_code:,}  "
      f"(input_proj, clf[1], clf[4], attn_in×{cfg.num_layers}, attn_out0)")
print(f"  hf_token        : {'SET ✅' if cfg.hf_token else 'NOT SET ⚠️  (surrogate fallback)'}")
print(f"  coevo γ (Exp3)  : {cfg.exp3_gamma}  (§3.2)")
print(f"  protocol weights: {cfg.protocol_weights}  (eq:surrogate)")
print(f"  use_sig_context : {cfg.use_sig_context}")
print(f"  t2_eval_cap     : {cfg.t2_eval_cap}")
print(f"  securebert_lora : rank={cfg.securebert_lora_rank}  scaling={cfg.securebert_lora_scaling}")
print(f"  models_dir      : {cfg.models_dir}")
print(f"  results_dir     : {cfg.results_dir}")
print(f"  Phase-2 attack  : PGD for ('ssh','dns'), FGSM for all others")
print(f"  protocol_epochs : {cfg.protocol_epochs}")

CELL_1_DONE = True