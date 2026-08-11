"""
HADES reproduction -- Protocol Router, Calibration & Evaluation
Auto-exported from notebooks/hades_reproduction.ipynb (cell 4).
Run in numeric order -- each depends on globals from prior cells,
mirroring the notebook own execution-order guards (e.g. CELL_N_DONE).
"""

# ═══════════════════════════════════════════════════════════════════════════
# HADES — Cell 4: Protocol Router, Calibration & Evaluation
# Implements:
#   §4.1  ProtocolRouter — unified dispatcher over trained detectors
#   §4.3  Threshold calibration — recall-floor-constrained F1 sweep (val)
#   Rem 1.1  AE hybrid fusion for tcpother
#   Def 1.3  R^F1_{a,ε}(f_p) — single-strategy adversarial F1 robustness
#   §4.6  EnsembleRouter — confidence-scored dispatch + uncertainty routing
# ═══════════════════════════════════════════════════════════════════════════

if 'CELL_3_DONE' not in globals():
    raise RuntimeError("Run Cell 3 first (Model Definitions + Tier-1 Training).")

from sklearn.metrics import (f1_score, accuracy_score, precision_score,
                              recall_score, roc_auc_score, confusion_matrix)

# ═══════════════════════════════════════════════════════════════════════════
# §4.1 — ProtocolRouter
# ═══════════════════════════════════════════════════════════════════════════

class ProtocolRouter:
    """
    Dispatcher: routes a feature matrix X to the correct per-protocol model.
    All models are frozen (requires_grad=False) at load time.
    Temperature scaling applied inline in predict() per §3.3.
    """
    def __init__(self):
        self.models = {}
        self.loaded = {}

        for proto in cfg.protocols:
            ckpt = cfg.model_path(proto, "lora_adversarial")
            if not ckpt.exists():
                print(f"  {proto:12s}  ❌ checkpoint not found: {ckpt.name}")
                self.loaded[proto] = False
                continue
            try:
                model = _load_lora_checkpoint(ckpt, device=DEVICE)
                model.eval()
                for p in model.parameters():
                    p.requires_grad_(False)
                self.models[proto] = model
                self.loaded[proto] = True
                print(f"  {proto:12s}  ✅ loaded  ({ckpt.name})  "
                      f"LoRA={model.count_lora_params():,} params")
            except Exception as e:
                print(f"  {proto:12s}  ❌ load failed: {e}")
                self.loaded[proto] = False

        n_loaded = sum(self.loaded.values())
        print(f"\n  {n_loaded}/{len(cfg.protocols)} models loaded")

    def predict(self, X: np.ndarray, proto: str) -> tuple:
        """
        Returns (preds ∈ {0,1}^n, probs ∈ [0,1]^{n×2}).
        Temperature scaling (cfg.router_temperature, §3.3):
          T>1 spreads the softmax distribution, widening the uncertain zone
          [τ_esc, τ_cls) = [0.1667, 0.8333) and increasing Tier-2 engagement.
          T=1.0 disables scaling.
        """
        if proto not in self.models:
            n = len(X)
            return (np.zeros(n, dtype=int),
                    np.column_stack([np.ones(n), np.zeros(n)]).astype(np.float32))

        model = self.models[proto]
        X_t   = torch.FloatTensor(
            np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0))
        preds_list, probs_list = [], []
        for i in range(0, len(X_t), cfg.batch_size):
            xb = X_t[i:i + cfg.batch_size].to(DEVICE)
            with torch.no_grad():
                out   = model(xb) / cfg.router_temperature
                probs = F.softmax(out, dim=1)
            preds_list.append((probs[:, 1] >= cfg.clf_threshold).long().cpu().numpy())
            probs_list.append(probs.cpu().numpy())
        return np.concatenate(preds_list), np.concatenate(probs_list)

    def active_protocols(self) -> list:
        return [p for p, ok in self.loaded.items() if ok]


# ═══════════════════════════════════════════════════════════════════════════
# Remark 1.1 — AE hybrid fusion helpers  (tcpother only)
# ═══════════════════════════════════════════════════════════════════════════

def _load_ae(proto: str) -> tuple:
    """Load ProtocolAutoencoder + recalibrate threshold on val benign flows."""
    ckpt   = cfg.model_path(proto, "autoencoder")
    t_path = cfg.models_dir / "tier1" / f"{proto}_ae_threshold.npy"
    if not ckpt.exists() or not t_path.exists():
        print(f"  AE files missing for {proto} — falls back to clf-only")
        return None, None

    ae = ProtocolAutoencoder().to(DEVICE).eval()
    ae.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
    for p in ae.parameters():
        p.requires_grad_(False)

    thresh_c3 = float(np.load(t_path)[0])
    X_v = np.load(cfg.data_path(proto, "X_val"))
    y_v = np.load(cfg.data_path(proto, "y_val"))
    X_benign_v = torch.FloatTensor(X_v[y_v == 0]).to(DEVICE)

    if len(X_benign_v) >= 10:
        errors    = ae.reconstruction_error(X_benign_v).cpu().numpy()
        threshold = float(np.percentile(errors, 99.9))
        est_fpr   = (errors >= threshold).mean() * 100
        print(f"  {proto:12s}  AE recalibrated: {threshold:.6f}  "
              f"(val benign FPR≈{est_fpr:.2f}%,  Cell-3 was {thresh_c3:.6f})")
    else:
        threshold = thresh_c3
        print(f"  {proto:12s}  AE: too few benign-val samples — "
              f"using Cell-3 threshold {thresh_c3:.6f}")
    return ae, threshold


def _ae_errors(ae: nn.Module, X: np.ndarray) -> np.ndarray:
    """Batch reconstruction errors e(x) = ||x - x̂||² / d  (Remark 1.1)."""
    X_t = torch.FloatTensor(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0))
    out = []
    for i in range(0, len(X_t), cfg.batch_size):
        out.append(
            ae.reconstruction_error(X_t[i:i + cfg.batch_size].to(DEVICE))
            .cpu().numpy())
    return np.concatenate(out)


def _hybrid_predict(clf_probs: np.ndarray, ae_errs: np.ndarray,
                    ae_thresh: float, clf_thresh: float,
                    alpha: float) -> tuple:
    """
    Weighted AE fusion (Remark 1.1):
        score(x) = α·p_clf(x) + (1−α)·clip(e_ae(x)/τ, 0, 1)
        pred(x)  = 1  iff  score(x) ≥ clf_thresh
    alpha=1.0 → clf-only (best per tab:ae_ablation)
    """
    ae_norm = np.clip(ae_errs / max(ae_thresh, 1e-9), 0.0, 1.0)
    scores  = alpha * clf_probs[:, 1] + (1.0 - alpha) * ae_norm
    return (scores >= clf_thresh).astype(int), scores


# ═══════════════════════════════════════════════════════════════════════════
# §4.3 — Threshold calibration
# ═══════════════════════════════════════════════════════════════════════════

def calibrate_thresholds(router: ProtocolRouter) -> dict:
    """
    Sweep t ∈ [0.05, 0.95] on val set; select t* = argmax F1(t)
    s.t. Recall(t) ≥ recall_floor.
    Default fallback is τ_cls (Bayes-optimal, §3.3), not 0.50.
    """
    thresholds = {}
    grid       = np.arange(0.05, 0.951, 0.005)

    for proto in cfg.protocols:
        y_val_path = cfg.data_path(proto, "y_val")
        y_v_check  = (np.load(y_val_path) if y_val_path.exists()
                      else np.array([]))

        if y_v_check.sum() == 0:
            thresholds[proto] = {
                "threshold":     cfg.clf_threshold,
                "val_f1":        0.0,
                "val_recall":    0.0,
                "val_precision": 0.0,
                "val_fpr":       0.0,
                "recall_floor":  cfg.calibration_recall_floor,
            }
            print(f"  {proto:12s}  ⚠️  0 attack samples — calibration skipped "
                  f"(t=τ_cls={cfg.clf_threshold:.4f})")
            continue

        if proto not in cfg.calibration_protocols or proto not in router.models:
            thresholds[proto] = {
                "threshold":     cfg.clf_threshold,
                "val_f1":        0.0,
                "val_recall":    0.0,
                "val_precision": 0.0,
                "val_fpr":       0.0,
                "recall_floor":  cfg.calibration_recall_floor,
                "note":          "not calibrated — using Bayes-optimal τ_cls",
            }
            continue

        X_v      = np.load(cfg.data_path(proto, "X_val"))
        y_v      = np.load(cfg.data_path(proto, "y_val"))
        _, probs = router.predict(X_v, proto)
        p_atk    = probs[:, 1]

        best_t    = cfg.clf_threshold   # Bayes-optimal fallback (§3.3)
        best_f1   = 0.0
        best_rec  = 0.0
        best_prec = 0.0
        best_fpr  = 0.0

        for t in grid:
            preds_t = (p_atk >= t).astype(int)
            rec_t   = recall_score(y_v, preds_t, zero_division=0)
            if rec_t < cfg.calibration_recall_floor:
                continue
            f1_t = f1_score(y_v, preds_t, zero_division=0)
            if f1_t > best_f1:
                cm     = confusion_matrix(y_v, preds_t)
                tn, fp = int(cm[0, 0]), int(cm[0, 1])
                best_t    = float(t)
                best_f1   = float(f1_t)
                best_rec  = float(rec_t)
                best_prec = float(precision_score(y_v, preds_t, zero_division=0))
                best_fpr  = float(fp / max(fp + tn, 1))

        if best_f1 == 0.0:
            print(f"  {proto:12s}  ⚠️  no threshold met recall_floor="
                  f"{cfg.calibration_recall_floor:.2f} — defaulting "
                  f"t=τ_cls={cfg.clf_threshold:.4f} (Bayes-optimal, §3.3)")

        thresholds[proto] = {
            "threshold":     round(best_t,    4),
            "val_f1":        round(best_f1,   4),
            "val_recall":    round(best_rec,  4),
            "val_precision": round(best_prec, 4),
            "val_fpr":       round(best_fpr,  4),
            "recall_floor":  cfg.calibration_recall_floor,
        }
        print(f"  {proto:12s}  t*={best_t:.4f}  val_F1={best_f1:.4f}  "
              f"val_Rec={best_rec:.4f}  val_FPR={best_fpr:.4f}")

    out_path = cfg.results_dir / "calibrated_thresholds.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(thresholds, f, indent=2)
    print(f"\n  calibrated_thresholds.json → {out_path}")
    return thresholds


# ═══════════════════════════════════════════════════════════════════════════
# Def 1.3 — Per-protocol evaluation
# ═══════════════════════════════════════════════════════════════════════════

_PGD_EVAL = {"ssh", "dns"}


def _safe_fpr(cm: np.ndarray) -> float:
    if cm.shape == (2, 2):
        tn, fp = int(cm[0, 0]), int(cm[0, 1])
        return fp / max(fp + tn, 1)
    return 0.0


def evaluate_protocol(router: ProtocolRouter, proto: str,
                      thresholds: dict,
                      ae: nn.Module = None,
                      ae_thresh: float = None) -> dict:
    """Evaluate one protocol on its test split."""
    if proto not in router.models:
        return None

    X_te    = np.load(cfg.data_path(proto, "X_test"))
    y_te    = np.load(cfg.data_path(proto, "y_test"))
    t       = thresholds.get(proto, {}).get("threshold", cfg.clf_threshold)
    model   = router.models[proto]
    use_pgd = proto in _PGD_EVAL
    use_ae  = (ae is not None and ae_thresh is not None
               and proto == cfg.ae_protocol)

    # ── Clean predictions ────────────────────────────────────────────────
    _, probs_clean = router.predict(X_te, proto)

    if use_ae:
        ae_errs_clean = _ae_errors(ae, X_te)
        preds_clean, scores_clean = _hybrid_predict(
            probs_clean, ae_errs_clean, ae_thresh,
            clf_thresh=t, alpha=cfg.ae_fusion_weight)
        auc_scores = scores_clean
    else:
        preds_clean = (probs_clean[:, 1] >= t).astype(int)
        auc_scores  = probs_clean[:, 1]

    auc = (float(roc_auc_score(y_te, auc_scores))
           if len(np.unique(y_te)) == 2 and y_te.sum() > 0
           else float('nan'))

    # ── Adversarial predictions ──────────────────────────────────────────
    X_t = torch.FloatTensor(np.nan_to_num(X_te, nan=0.0, posinf=0.0, neginf=0.0))
    y_t = torch.LongTensor(y_te)

    preds_adv_list = []
    for i in range(0, len(X_t), cfg.batch_size):
        xb   = X_t[i:i + cfg.batch_size].to(DEVICE)
        yb   = y_t[i:i + cfg.batch_size].to(DEVICE)
        x_adv = (pgd(model, xb, yb, cfg.eps_eval, proto=proto)
                 if use_pgd else fgsm(model, xb, yb, cfg.eps_eval, proto=proto))
        with torch.no_grad():
            probs_adv_batch = F.softmax(
                model(x_adv) / cfg.router_temperature, dim=1
            ).cpu().numpy()
        if use_ae:
            ae_errs_adv  = _ae_errors(ae, x_adv.detach().cpu().numpy())
            preds_batch, _ = _hybrid_predict(
                probs_adv_batch, ae_errs_adv, ae_thresh,
                clf_thresh=t, alpha=cfg.ae_fusion_weight)
        else:
            preds_batch = (probs_adv_batch[:, 1] >= t).astype(int)
        preds_adv_list.append(preds_batch)
    preds_adv = np.concatenate(preds_adv_list)

    # ── Metrics ──────────────────────────────────────────────────────────
    cm_clean  = confusion_matrix(y_te, preds_clean)
    cm_adv    = confusion_matrix(y_te, preds_adv)
    clean_f1  = float(f1_score(y_te, preds_clean, zero_division=0))
    adv_f1    = float(f1_score(y_te, preds_adv,   zero_division=0))
    clean_acc = float(accuracy_score(y_te, preds_clean))
    adv_acc   = float(accuracy_score(y_te, preds_adv))
    clean_fpr = _safe_fpr(cm_clean)
    adv_fpr   = _safe_fpr(cm_adv)

    # Def 1.3: R^F1_{a,ε}(f_p) = F1_adv / F1_clean × 100, capped at 100%
    r_f1_raw = (adv_f1 / clean_f1 * 100.0) if clean_f1 > 0.01 else 0.0
    r_f1     = min(r_f1_raw, 100.0)

    result = {
        "clean_f1":   clean_f1,  "adv_f1":   adv_f1,
        "clean_acc":  clean_acc, "adv_acc":  adv_acc,
        "clean_fpr":  clean_fpr, "adv_fpr":  adv_fpr,
        "clean_prec": float(precision_score(y_te, preds_clean, zero_division=0)),
        "clean_rec":  float(recall_score(y_te,    preds_clean, zero_division=0)),
        "auc":        auc,
        "r_f1":       round(r_f1,     2),
        "r_f1_raw":   round(r_f1_raw, 2),
        "threshold":  t,
        "adv_method": "PGD-7" if use_pgd else "FGSM",
        "ae_used":    use_ae,
        "n_test":     len(y_te),
        "attack_pct": float(y_te.mean() * 100),
        "cm_clean":   cm_clean,
    }

    tag = "AE-WEIGHTED" if use_ae else ""
    print(f"  {proto.upper():12s}  [{result['adv_method']}]  {tag}")
    print(f"    clean  F1={clean_f1:.4f}  Acc={clean_acc:.4f}  "
          f"FPR={clean_fpr:.4f}  AUC={auc:.4f}")
    print(f"    adv    F1={adv_f1:.4f}  Acc={adv_acc:.4f}  "
          f"FPR={adv_fpr:.4f}")
    print(f"    R^F1_{{a,ε}}(f_p) = {r_f1:.2f}%  "
          f"(Δ_a = {clean_f1 - adv_f1:.4f},  Prop. 1.4)")
    return result


# ═══════════════════════════════════════════════════════════════════════════
# §4.6 — EnsembleRouter
# ═══════════════════════════════════════════════════════════════════════════

class EnsembleRouter:
    """
    Tier-1 dispatcher with confidence-scored output (§4.6).
    Correctly identifies samples near the decision boundary as uncertain
    regardless of whether t* was calibrated to 0.50, 0.93, or any other value.
    """
    def __init__(self, router: ProtocolRouter, thresholds: dict,
                 ae: nn.Module = None, ae_thresh: float = None):
        self.router    = router
        self.thresh    = {p: v["threshold"] for p, v in thresholds.items()}
        self.ae        = ae
        self.ae_thresh = ae_thresh

    def predict_with_confidence(self, X: np.ndarray, proto: str) -> tuple:
        """
        Returns (preds, confidence) where confidence ∈ [0.5, 1.0].
        norm ensures |score - t| / norm ∈ [0, 1] for any t ∈ [0.05, 0.95].
        """
        _, probs = self.router.predict(X, proto)
        t        = self.thresh.get(proto, cfg.clf_threshold)
        norm     = max(t, 1.0 - t, 1e-6)

        use_ae = (proto == cfg.ae_protocol and self.ae is not None
                  and self.ae_thresh is not None)

        if use_ae:
            ae_errs     = _ae_errors(self.ae, X)
            preds, scores = _hybrid_predict(
                probs, ae_errs, self.ae_thresh,
                clf_thresh=t, alpha=cfg.ae_fusion_weight)
        else:
            scores = probs[:, 1]
            preds  = (scores >= t).astype(int)

        conf = np.clip(np.abs(scores - t) / norm + 0.5, 0.5, 1.0)
        return preds, conf

    def escalate(self, X: np.ndarray, proto: str,
                 tau_esc: float = None,
                 tau_cls: float = None) -> np.ndarray:
        """
        Returns indices of samples in the escalation zone (Algorithm 3).
        Escalate iff f_p(x) ∈ (τ_esc, τ_cls).
          τ_cls = λ/(λ+1) = 0.8333  (Bayes-optimal, eq:bayes_threshold)
          τ_esc = 1/(λ+1) = 0.1667  (Bayes-optimal lower bound, Elkan 2001)
        Flows ≤ τ_esc  → BENIGN at Tier-1 (no escalation)
        Flows ≥ τ_cls  → ATTACK at Tier-1 (no escalation)
        Flows ∈ (τ_esc, τ_cls) → cost-uncertain → escalate to Tier-2
        """
        tau_esc = tau_esc if tau_esc is not None else cfg.esc_t1
        tau_cls = tau_cls if tau_cls is not None else cfg.clf_threshold
        _, probs = self.router.predict(X, proto)
        f_p      = probs[:, 1]
        return np.where((f_p > tau_esc) & (f_p < tau_cls))[0]


# ═══════════════════════════════════════════════════════════════════════════
# Main: router → calibrate → AE → evaluate → AE sweep → ensemble
# ═══════════════════════════════════════════════════════════════════════════

print("HADES Cell 4 — Protocol Router & Evaluation")
print(f"  router_temperature : {cfg.router_temperature}  "
      f"(T=1.0 = no scaling; production uses {cfg.router_temperature}, paper §3.3)")

t0 = time.time()

print("\n── §4.1  Loading router ──")
router = ProtocolRouter()

print("\n── §4.3  Threshold calibration ──")
thresholds = calibrate_thresholds(router)

print(f"\n── Remark 1.1  AE for {cfg.ae_protocol} ──")
ae_model, ae_threshold = _load_ae(cfg.ae_protocol)

print("\n── Def 1.3  Per-protocol evaluation ──")
results = {}
for proto in router.active_protocols():
    ae_p  = ae_model     if proto == cfg.ae_protocol else None
    ae_t  = ae_threshold if proto == cfg.ae_protocol else None
    r     = evaluate_protocol(router, proto, thresholds, ae_p, ae_t)
    if r:
        results[proto] = r
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

# ── Remark 1.1  AE ablation sweep (tcpother) ─────────────────────────────
if ae_model is not None and "tcpother" in results:
    print("  ── Remark 1.1  AE ablation sweep ──")
    X_tc      = np.load(cfg.data_path("tcpother", "X_test"))
    y_tc      = np.load(cfg.data_path("tcpother", "y_test"))
    _, probs_clf = router.predict(X_tc, "tcpother")
    ae_errs_tc   = _ae_errors(ae_model, X_tc)
    clf_model_tc = router.models["tcpother"]
    tc_thresh    = thresholds["tcpother"]["threshold"]

    X_tc_t = torch.FloatTensor(np.nan_to_num(X_tc)).to(DEVICE)
    y_tc_t = torch.LongTensor(y_tc).to(DEVICE)

    x_adv_parts = []
    for i in range(0, len(X_tc_t), cfg.batch_size):
        x_adv_parts.append(
            fgsm(clf_model_tc,
                 X_tc_t[i:i + cfg.batch_size],
                 y_tc_t[i:i + cfg.batch_size],
                 cfg.eps_eval, proto="tcpother"))
    x_adv_tc = torch.cat(x_adv_parts, dim=0)
    del x_adv_parts

    with torch.no_grad():
        probs_adv_tc = torch.softmax(
            clf_model_tc(x_adv_tc) / cfg.router_temperature, dim=1
        ).cpu().numpy()
    ae_errs_adv_tc = _ae_errors(ae_model, x_adv_tc.cpu().numpy())

    sweep_rows = []
    for mode, alpha in [("clf_only",  1.0),
                        ("ae_only",   0.0),
                        ("gate",      None),
                        ("weighted",  cfg.ae_fusion_weight)]:
        if mode == "gate":
            preds_clean_sw = (ae_errs_tc > ae_threshold).astype(int)
            preds_adv_sw   = (ae_errs_adv_tc > ae_threshold).astype(int)
        else:
            preds_clean_sw, _ = _hybrid_predict(
                probs_clf, ae_errs_tc, ae_threshold,
                clf_thresh=tc_thresh, alpha=alpha)
            preds_adv_sw, _ = _hybrid_predict(
                probs_adv_tc, ae_errs_adv_tc, ae_threshold,
                clf_thresh=tc_thresh, alpha=alpha)

        cm_sw  = confusion_matrix(y_tc, preds_clean_sw)
        tn, fp = int(cm_sw[0, 0]), int(cm_sw[0, 1])
        sweep_rows.append({
            "ae_mode":   mode,
            "clean_f1":  round(float(f1_score(y_tc, preds_clean_sw, zero_division=0)), 4),
            "adv_f1":    round(float(f1_score(y_tc, preds_adv_sw,   zero_division=0)), 4),
            "clean_fpr": round(fp / max(fp + tn, 1), 4),
        })

    df_ae_sweep = pd.DataFrame(sweep_rows)
    ae_csv      = cfg.results_dir / "tcpother_ae_sweep.csv"
    df_ae_sweep.to_csv(ae_csv, index=False)
    print(f"  tcpother_ae_sweep.csv saved  ({len(df_ae_sweep)} rows)")
    del x_adv_tc
    gc.collect()

# ── Aggregate summary ─────────────────────────────────────────────────────
print("\n── Table 1 aggregate ──")
rows = []
for proto, r in results.items():
    rows.append({
        'protocol':   proto,
        'clean_f1':   r['clean_f1'],
        'adv_f1':     r['adv_f1'],
        'clean_fpr':  r['clean_fpr'],
        'adv_fpr':    r['adv_fpr'],
        'auc':        r['auc'],
        'r_f1_pct':   r['r_f1'],
        'adv_method': r['adv_method'],
        'ae_used':    r['ae_used'],
        'threshold':  r['threshold'],
    })
comparison_df = pd.DataFrame(rows)

out_csv = cfg.results_dir / 'multiprotocol_comparison.csv'
if out_csv.exists() and not comparison_df.empty:
    existing = pd.read_csv(out_csv)
    # Preserve only the correctly-named unified columns from Cell 3b
    unified_cols = [c for c in existing.columns
                    if c.startswith('unified_') and c != 'unified_phi_fp']
    if unified_cols:
        comparison_df = comparison_df.merge(
            existing[['protocol'] + unified_cols], on='protocol', how='left')
        print(f"  ✅ unified columns preserved from Cell 3b: {unified_cols}")
elif comparison_df.empty:
    print("  ⚠️  comparison_df is empty — skipping CSV merge")

if not comparison_df.empty:
    comparison_df.to_csv(out_csv, index=False)
    print(f"  multiprotocol_comparison.csv → {out_csv}")
    print(comparison_df[["protocol", "clean_f1", "adv_f1",
                          "clean_fpr", "r_f1_pct", "adv_method"]].to_string(index=False))
else:
    print("  ⚠️  No evaluation results to save — run Cell 3 training first")

# ── Weighted aggregate metrics ────────────────────────────────────────────
print("\n  Weighted aggregate metrics (w_p from eq:surrogate):")
total_w = 0.0
w_clean, w_adv, w_r = 0.0, 0.0, 0.0
for _, row in comparison_df.iterrows():
    w_p     = cfg.protocol_weights.get(row["protocol"], 0.0)
    w_clean += w_p * row["clean_f1"]
    w_adv   += w_p * row["adv_f1"]
    w_r     += w_p * row["r_f1_pct"]
    total_w += w_p

if total_w > 0:
    print(f"  Weighted mean clean F1 : {w_clean/total_w:.4f}")
    print(f"  Weighted mean adv   F1 : {w_adv/total_w:.4f}")
    print(f"  Weighted mean R^F1     : {w_r/total_w:.2f}%  (Def. 1.3)")
else:
    print("  ⚠️  total_w = 0 — check all models loaded correctly.")

if not comparison_df.empty and "clean_f1" in comparison_df.columns:
    clean_f1s = comparison_df["clean_f1"].values
    adv_f1s   = comparison_df["adv_f1"].values
    print(f"\n  Unweighted mean clean F1 : {clean_f1s.mean():.4f} "
          f"± {clean_f1s.std():.4f}")
    print(f"  Unweighted mean adv   F1 : {adv_f1s.mean():.4f} "
          f"± {adv_f1s.std():.4f}")

# ── §4.6  Build EnsembleRouter ────────────────────────────────────────────
print("\n── §4.6  EnsembleRouter ──")
ensemble = EnsembleRouter(router, thresholds, ae_model, ae_threshold)

active = router.active_protocols()
if active:
    demo_proto = active[0]
    X_demo     = np.load(cfg.data_path(demo_proto, "X_test"))
    esc_idx    = ensemble.escalate(X_demo, demo_proto)
    print(f"  {demo_proto.upper()}  escalated {len(esc_idx)}/{len(X_demo)} "
          f"({len(esc_idx)/len(X_demo)*100:.1f}%)  →  Tier-2  "
          f"(f_p ∈ ({cfg.esc_t1:.4f}, {cfg.clf_threshold:.4f}))")
else:
    print("  ⚠️  No active protocols — smoke-test skipped.")

print(f"\nCell 4 complete in {(time.time()-t0)/60:.1f} min")
CELL_4_DONE = True
print("CELL_4_DONE = True")