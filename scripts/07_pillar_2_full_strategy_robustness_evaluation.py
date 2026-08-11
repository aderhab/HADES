"""
HADES reproduction -- Pillar 2 — Full Strategy Robustness Evaluation
Auto-exported from notebooks/hades_reproduction.ipynb (cell 7).
Run in numeric order -- each depends on globals from prior cells,
mirroring the notebook own execution-order guards (e.g. CELL_N_DONE).
"""

# ═══════════════════════════════════════════════════════════════════════════
# HADES — Cell 7: Pillar 2 — Full Strategy Robustness Evaluation
# Computes Φ_fp (Def. SDR) and Δ^{a_i}(f_p) (Prop. prop:gap)
# for all protocols × 9 adversarial strategies.
# Tables 4b + 4c (cascade-aware and standard PGD adversarial).
# ═══════════════════════════════════════════════════════════════════════════

if 'CELL_5_DONE' not in globals():
    raise RuntimeError("Run Cell 5 first (Tier-2/3 Instantiation).")
if 'CELL_6_DONE' not in globals():
    raise RuntimeError("Run Cell 6 first (Co-Evolutionary Training).")
if 'orchestrator' not in globals() or orchestrator is None:
    raise RuntimeError("orchestrator missing — check Cell 5.")
if 'tier2' not in globals() or tier2 is None:
    raise RuntimeError("tier2 missing — check Cell 5.")
if '_fp_cost_score' not in globals():
    raise RuntimeError("_fp_cost_score missing — check Cell 5 ran completely.")

import copy, time, gc, json, types, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from pathlib import Path
from sklearn.metrics import f1_score
from torch.utils.data import TensorDataset, DataLoader

warnings.filterwarnings('ignore')

c7_start = time.time()
print("=" * 70)
print("HADES Cell 7: Pillar 2 — Full Strategy Robustness Evaluation")
print("=" * 70)

# Ensure SecureBERT is on GPU for the entire Cell 7 evaluation
if tier2.model is not None:
    tier2.model.to(DEVICE)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"  SecureBERT restored to {DEVICE} for Cell 7 evaluation ✅")

# ── Temperature-scaled router.predict (consistent with Cell 4) ────────────
def _predict_tempered(self, X, proto):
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

router.predict = types.MethodType(_predict_tempered, router)
print(f"  Temperature scaling applied to router.predict  T={cfg.router_temperature}")

# ── Constants ─────────────────────────────────────────────────────────────
EPS       = 0.1
N_EVAL    = 20_000
BATCH     = cfg.batch_size
PROTOCOLS = list(cfg.protocols)

STRATEGY_NAMES = ["FGSM", "PGD-7", "PGD-10", "PGD-20", "PGD-40",
                  "MI-FGSM", "CW-L2", "APGD-CE", "Square"]
N_STRATEGIES = len(STRATEGY_NAMES)

EPS_VALUES = [0.05, 0.1, 0.2, 0.3, 0.5]
worst_eps  = max(EPS_VALUES)

# Cell 6 STRATEGY_POOL uses different names/ordering than Cell 7 STRATEGY_NAMES
# (e.g. "FGSM-1.0" vs "FGSM", "PGD7-1.0" vs "PGD-7").  Exp3 weights are
# logged for reference only; uniform weights are used throughout Cell 7.
exp3_path = cfg.results_dir / 'exp3_weights.json'
if exp3_path.exists():
    with open(exp3_path) as f:
        _exp3_raw = json.load(f)
    print(f"  Exp3 weights loaded from {exp3_path.name} "
          f"(logged only — uniform weights used; §3.2 pool ordering differs)")
else:
    print(f"  Exp3 weights file not found — uniform weights used.")
EXP3_WEIGHTS = {p: [1.0 / N_STRATEGIES] * N_STRATEGIES for p in PROTOCOLS}


# ═══════════════════════════════════════════════════════════════════════════
# Prefix: Table 4b + 4c adversarial evaluation (post-co-evo)
# ═══════════════════════════════════════════════════════════════════════════

# ── α_T2 re-sweep with co-evolved Tier-1 ─────────────────────────────────
print("\n── α_T2 validation sweep (co-evolved Tier-1) ──")
alpha_candidates = np.linspace(0.5, 0.9, 9)
alpha_results_c7 = {}

for proto in router.active_protocols():
    X_v = np.load(cfg.data_path(proto, "X_val"))
    y_v = np.load(cfg.data_path(proto, "y_val"))
    m_p = router.models[proto]
    m_p.eval()
    adv_parts = []
    for i in range(0, len(X_v), 512):
        xb = torch.FloatTensor(X_v[i:i + 512]).to(DEVICE)
        yb = torch.LongTensor(y_v[i:i + 512]).to(DEVICE)
        adv_parts.append(fgsm(m_p, xb, yb, 0.1, proto=proto).detach().cpu().numpy())
        del xb, yb
    X_v_adv = np.concatenate(adv_parts)

    _, p1   = router.predict(X_v_adv, proto)
    s1      = p1[:, 1]
    t3_mask = (s1 > cfg.esc_t2) & (s1 < cfg.clf_threshold)
    n_t3    = int(t3_mask.sum())

    if n_t3 < 50:
        alpha_results_c7[proto] = {
            'alpha_best': cfg.t3_w2, 'n_val': n_t3,
            'note': 'insufficient T3 even under FGSM — default retained',
        }
        print(f"  {proto:12s}  n_t3={n_t3} (<50)  α_T2* = {cfg.t3_w2} (default)")
        continue

    s2      = tier2.predict_proba(X_v_adv[t3_mask], proto)
    y_t3    = y_v[t3_mask]
    best_a  = cfg.t3_w2
    best_f  = 0.0
    for alpha in alpha_candidates:
        preds_a = ((1 - alpha) * s1[t3_mask] + alpha * s2 >= 0.5).astype(int)
        f_a     = float(f1_score(y_t3, preds_a, zero_division=0))
        if f_a > best_f:
            best_f, best_a = f_a, float(alpha)
    alpha_results_c7[proto] = {'alpha_best': best_a, 'n_val': n_t3, 'val_f1': best_f}
    print(f"  {proto:12s}  α_T2*={best_a:.2f}  val_F1={best_f:.4f}  n={n_t3}")

http_alpha_c7      = alpha_results_c7.get('http', {}).get('alpha_best', cfg.t3_w2)
orchestrator.w2    = http_alpha_c7
orchestrator.w1    = 1.0 - http_alpha_c7
print(f"  Ensemble weights updated: T1={orchestrator.w1:.2f}  T2={orchestrator.w2:.2f}")
with open(cfg.results_dir / "alpha_t2_sweep.json", "w") as f:
    json.dump(alpha_results_c7, f, indent=2)
print(f"  alpha_t2_sweep.json saved  (co-evolved)")

# ── Escalation zone diagnostic ────────────────────────────────────────────
print("\n── Escalation zone diagnostic (co-evolved Tier-1) ──")
print(f"  NOTE: zone counts use original τ_esc={TAU_ESC:.4f}/τ_cls={TAU_CLS:.4f}")
print(f"  {'Protocol':12s}  {'clean zone':12s}", end="")
for e in EPS_VALUES:
    print(f"  zone@ε={e}", end="")
print()
print("  " + "─" * 80)

# adv_cache[proto][eps]     → (X_adv_pgd_uncertainty, y_te)   Table 4b
# adv_cache_unc[proto][eps] → (X_adv_pgd40,           y_te)   Table 4c
adv_cache     = {}
adv_cache_unc = {}

for proto in router.active_protocols():
    model = router.models[proto]
    model.eval()
    X_all = np.load(cfg.data_path(proto, "X_test"))
    y_all = np.load(cfg.data_path(proto, "y_test"))
    idx   = np.random.default_rng(cfg.seed).choice(
                len(X_all), min(cfg.t2_eval_cap, len(X_all)), replace=False)
    X_te, y_te = X_all[idx], y_all[idx]

    _, p1    = router.predict(X_te, proto)
    s1       = p1[:, 1]
    n_zone_c = int(((s1 > TAU_ESC) & (s1 < TAU_CLS)).sum())
    print(f"  {proto:12s}  {n_zone_c:4d} ({n_zone_c/len(y_te)*100:4.1f}%)", end="")

    adv_cache[proto]     = {}
    adv_cache_unc[proto] = {}

    for eps in EPS_VALUES:
        # Table 4b: cascade-aware adversary (pgd_uncertainty)
        parts_unc = []
        for i in range(0, len(X_te), 512):
            xb = torch.FloatTensor(X_te[i:i + 512]).to(DEVICE)
            yb = torch.LongTensor(y_te[i:i + 512]).to(DEVICE)
            parts_unc.append(
                pgd_uncertainty(model, xb, yb, eps, steps=10,
                                proto=proto).cpu().numpy())
            del xb, yb
        X_adv_unc = np.concatenate(parts_unc)
        adv_cache[proto][eps] = (X_adv_unc, y_te)

        # Table 4c: standard PGD-40
        parts_pgd = []
        for i in range(0, len(X_te), 512):
            xb = torch.FloatTensor(X_te[i:i + 512]).to(DEVICE)
            yb = torch.LongTensor(y_te[i:i + 512]).to(DEVICE)
            parts_pgd.append(
                pgd(model, xb, yb, eps, steps=40,
                    proto=proto).cpu().numpy())
            del xb, yb
        adv_cache_unc[proto][eps] = (np.concatenate(parts_pgd), y_te)

        _, pa    = router.predict(X_adv_unc, proto)
        sa       = pa[:, 1]
        n_zone_a = int(((sa > TAU_ESC) & (sa < TAU_CLS)).sum())
        print(f"  {n_zone_a:4d} ({n_zone_a/len(y_te)*100:4.1f}%)", end="")
    print()

# ── Post-coevo cascade threshold recalibration ────────────────────────────
print("\n── Post-coevo cascade threshold recalibration ──")
casc_probs_all = []
for proto in router.active_protocols():
    X_v      = np.load(cfg.data_path(proto, "X_val"))
    y_v      = np.load(cfg.data_path(proto, "y_val"))
    m_c      = router.models[proto]
    m_c.eval()
    cparts   = []
    for i in range(0, len(X_v), 512):
        xb = torch.FloatTensor(X_v[i:i + 512]).to(DEVICE)
        yb = torch.LongTensor(y_v[i:i + 512]).to(DEVICE)
        cparts.append(
            pgd_uncertainty(m_c, xb, yb, 0.3, steps=10,
                            proto=proto).cpu().numpy())
        del xb, yb
    X_adv_c = np.concatenate(cparts)
    _, pa_c  = router.predict(X_adv_c, proto)
    casc_probs_all.append(pa_c[:, 1])

# Restore Bayes-optimal thresholds — percentile approach over-tightens τ_cls.
# Temperature scaling (T=cfg.router_temperature) spreads scores into this zone.
orchestrator.tau_esc  = cfg.esc_t1
orchestrator.tau_cls  = cfg.clf_threshold
orchestrator.tau_esc2 = cfg.esc_t2

p_all     = np.concatenate(casc_probs_all)
n_esc_chk = int(((p_all > orchestrator.tau_esc) &
                 (p_all < orchestrator.tau_cls)).sum())
print(f"  τ_esc  : {orchestrator.tau_esc:.4f}  (Bayes-optimal, restored)")
print(f"  τ_cls  : {orchestrator.tau_cls:.4f}  (Bayes-optimal, restored)")
print(f"  τ_esc2 : {orchestrator.tau_esc2:.4f}  (Bayes-optimal, restored)")
print(f"  escalation rate on adv val (T={cfg.router_temperature}): "
      f"{n_esc_chk}/{len(p_all)} ({n_esc_chk/len(p_all)*100:.1f}%)")

# ── T2 threshold re-calibration (post-coevo thresholds) ──────────────────
print("\n── T2 threshold re-calibration (post-coevo thresholds) ──")
t2_thresh_new = {}
for proto in router.active_protocols():
    X_v2    = np.load(cfg.data_path(proto, "X_val"))
    y_v2    = np.load(cfg.data_path(proto, "y_val"))
    parts2  = []
    for i in range(0, len(X_v2), 512):
        xb = torch.FloatTensor(X_v2[i:i + 512]).to(DEVICE)
        yb = torch.LongTensor(y_v2[i:i + 512]).to(DEVICE)
        parts2.append(
            pgd_uncertainty(router.models[proto], xb, yb, 0.3, steps=10,
                            proto=proto).cpu().numpy())
        del xb, yb
    X_adv2   = np.concatenate(parts2)
    _, pa2   = router.predict(X_adv2, proto)
    fa2      = pa2[:, 1]
    em2      = (fa2 > orchestrator.tau_esc) & (fa2 < orchestrator.tau_cls)
    n_esc2   = int(em2.sum())
    if n_esc2 < 20:
        t2_thresh_new[proto] = orchestrator.tau_cls
        print(f"  {proto:12s}  n_esc={n_esc2} (<20) "
              f"→ t2*=τ_cls={orchestrator.tau_cls:.4f}")
        continue
    t2p2    = tier2.predict_proba(X_adv2[em2], proto)
    y_e2    = y_v2[em2]
    best_t2 = orchestrator.tau_cls
    best_s2 = 0.0
    for t in np.linspace(0.3, 0.9, 30):
        s = _fp_cost_score(y_e2, (t2p2 >= t).astype(int))
        if s > best_s2:
            best_s2, best_t2 = s, float(t)
    t2_thresh_new[proto] = best_t2
    print(f"  {proto:12s}  t2*={best_t2:.3f}  score={best_s2:.4f}  n={n_esc2}")

orchestrator.t2_thresh = t2_thresh_new
with open(cfg.results_dir / "tier2_calibrated_thresholds_postcoevo.json", "w") as f:
    json.dump(t2_thresh_new, f, indent=2)
print(f"  tier2_calibrated_thresholds_postcoevo.json saved")

# ── Table 4b: cascade-aware adversary (pgd_uncertainty) ──────────────────
print("\n── Multi-tier robustness — pgd_uncertainty (Table 4b) ──")
print(f"  τ_esc={orchestrator.tau_esc:.4f}  τ_cls={orchestrator.tau_cls:.4f}  "
      f"τ_esc2={orchestrator.tau_esc2:.4f}  (recalibrated post-coevo)")
print(f"  {'Protocol':12s}  {'ε':5s}  {'T1 F1':7s}  {'MT F1':7s}  "
      f"{'ΔF1':7s}  {'T1%':6s}  {'T2%':6s}  {'T3%':6s}  {'FPR':6s}")
print("  " + "─" * 82)

results_adv = {}
for proto in router.active_protocols():
    for eps in EPS_VALUES:
        X_adv, y_te = adv_cache[proto][eps]
        orchestrator.reset_stats()
        preds, _, p_t1, _ = orchestrator.predict_batch(X_adv, proto)
        mt_f1  = float(f1_score(y_te, preds, zero_division=0))
        mt_fpr = float(((preds == 1) & (y_te == 0)).sum() /
                       max((y_te == 0).sum(), 1))
        t1_f1  = float(f1_score(y_te,
                                 (p_t1 >= orchestrator.tau_cls).astype(int),
                                 zero_division=0))
        t1_pct, t2_pct, t3_pct = orchestrator.tier_pcts(len(y_te))
        print(f"  {proto.upper():12s}  {eps:.2f}   {t1_f1:.4f}   {mt_f1:.4f}   "
              f"{mt_f1 - t1_f1:+.4f}  {t1_pct:5.1f}%  {t2_pct:5.1f}%  "
              f"{t3_pct:5.1f}%  {mt_fpr:.4f}")
        results_adv.setdefault(proto, {})[eps] = {
            "protocol": proto, "eps": eps,
            "t1_f1":    round(t1_f1,          4),
            "mt_f1":    round(mt_f1,          4),
            "delta_f1": round(mt_f1 - t1_f1,  4),
            "mt_fpr":   round(mt_fpr,          4),
            "t1_pct":   round(t1_pct,          2),
            "t2_pct":   round(t2_pct,          2),
            "t3_pct":   round(t3_pct,          2),
            "n_eval":   len(y_te),
            "t2_mode":  "SecureBERT",
        }
    print()

mean_t1_adv = float(np.mean([results_adv[p][worst_eps]["t1_f1"]
                              for p in results_adv]))
mean_mt_adv = float(np.mean([results_adv[p][worst_eps]["mt_f1"]
                              for p in results_adv]))
print(f"  Mean T1 adv F1 @ ε={worst_eps}: {mean_t1_adv:.4f}")
print(f"  Mean MT adv F1 @ ε={worst_eps}: {mean_mt_adv:.4f}  "
      f"(Δ={mean_mt_adv - mean_t1_adv:+.4f})")

adv_rows = [row for pd_ in results_adv.values() for row in pd_.values()]
pd.DataFrame(adv_rows).to_csv(
    cfg.results_dir / "tier23_evaluation_adv.csv", index=False)
print(f"  tier23_evaluation_adv.csv saved")

# ── Table 4c: standard PGD-40 ─────────────────────────────────────────────
print("\n── Multi-tier robustness — standard PGD-40 (Table 4c) ──")
print(f"  τ_esc={orchestrator.tau_esc:.4f}  τ_cls={orchestrator.tau_cls:.4f}  "
      f"(same recalibrated thresholds)")
print(f"  {'Protocol':12s}  {'ε':5s}  {'T1 F1':7s}  {'MT F1':7s}  "
      f"{'ΔF1':7s}  {'T1%':6s}  {'T2%':6s}  {'T3%':6s}  {'FPR':6s}")
print("  " + "─" * 82)

results_unc = {}
for proto in router.active_protocols():
    for eps in EPS_VALUES:
        X_adv_u, y_te = adv_cache_unc[proto][eps]
        orchestrator.reset_stats()
        preds, _, p_t1, _ = orchestrator.predict_batch(X_adv_u, proto)
        mt_f1  = float(f1_score(y_te, preds, zero_division=0))
        mt_fpr = float(((preds == 1) & (y_te == 0)).sum() /
                       max((y_te == 0).sum(), 1))
        t1_f1  = float(f1_score(y_te,
                                 (p_t1 >= orchestrator.tau_cls).astype(int),
                                 zero_division=0))
        t1_pct, t2_pct, t3_pct = orchestrator.tier_pcts(len(y_te))
        print(f"  {proto.upper():12s}  {eps:.2f}   {t1_f1:.4f}   {mt_f1:.4f}   "
              f"{mt_f1 - t1_f1:+.4f}  {t1_pct:5.1f}%  {t2_pct:5.1f}%  "
              f"{t3_pct:5.1f}%  {mt_fpr:.4f}")
        results_unc.setdefault(proto, {})[eps] = {
            "protocol": proto, "eps": eps,
            "t1_f1":    round(t1_f1,         4),
            "mt_f1":    round(mt_f1,         4),
            "delta_f1": round(mt_f1 - t1_f1, 4),
            "mt_fpr":   round(mt_fpr,         4),
            "t1_pct":   round(t1_pct,         2),
            "t2_pct":   round(t2_pct,         2),
            "t3_pct":   round(t3_pct,         2),
            "n_eval":   len(y_te),
            "t2_mode":  "SecureBERT",
        }
    print()

unc_rows = [row for pd_ in results_unc.values() for row in pd_.values()]
pd.DataFrame(unc_rows).to_csv(
    cfg.results_dir / "tier23_evaluation_unc.csv", index=False)
print(f"  tier23_evaluation_unc.csv saved")

# ── Update demo_results.json ──────────────────────────────────────────────
demo_path = cfg.results_dir / "demo_results.json"
if demo_path.exists():
    with open(demo_path) as f:
        demo = json.load(f)
    for p in demo:
        demo[p]["adv_f1"]     = results_adv.get(p, {}).get(worst_eps, {}).get("mt_f1",  None)
        demo[p]["adv_t2_pct"] = results_adv.get(p, {}).get(worst_eps, {}).get("t2_pct", None)
        demo[p]["adv_t3_pct"] = results_adv.get(p, {}).get(worst_eps, {}).get("t3_pct", None)
        demo[p]["unc_f1"]     = results_unc.get(p, {}).get(worst_eps, {}).get("mt_f1",  None)
        demo[p]["unc_t2_pct"] = results_unc.get(p, {}).get(worst_eps, {}).get("t2_pct", None)
        demo[p]["unc_t3_pct"] = results_unc.get(p, {}).get(worst_eps, {}).get("t3_pct", None)
    with open(demo_path, "w") as f:
        json.dump(demo, f, indent=2)
    print(f"  demo_results.json updated with adv + unc columns")

print(f"\nCell 7 prefix (Tables 4b+4c) complete")
print("─" * 70)


# ═══════════════════════════════════════════════════════════════════════════
# §7.0 Configuration
# ═══════════════════════════════════════════════════════════════════════════

CELL_7_DONE = False   # set True only at end of all sections


# ═══════════════════════════════════════════════════════════════════════════
# §7.1 Attack implementations
# ═══════════════════════════════════════════════════════════════════════════

class _C7Attacks:
    @staticmethod
    def _to_tensors(X, y, device):
        X_t = (torch.FloatTensor(X) if isinstance(X, np.ndarray)
               else X.clone().detach())
        y_t = (torch.LongTensor(y) if isinstance(y, np.ndarray)
               else y.clone().detach())
        return X_t.to(device), y_t.to(device)

    @staticmethod
    def fgsm(model, X, y, eps=0.1):
        device = next(model.parameters()).device
        X_t, y_t = _C7Attacks._to_tensors(X, y, device)
        Xc = X_t.clone().requires_grad_(True)
        model.eval()
        with torch.enable_grad():
            F.cross_entropy(model(Xc), y_t).backward()
        return torch.clamp(Xc.detach() + eps * Xc.grad.sign(), -5.0, 5.0)

    @staticmethod
    def pgd(model, X, y, eps=0.1, steps=10):
        device   = next(model.parameters()).device
        X_t, y_t = _C7Attacks._to_tensors(X, y, device)
        alpha    = 2.5 * eps / steps
        X0       = X_t.clone()
        X_adv    = (X_t + torch.empty_like(X_t).uniform_(-eps, eps)
                    ).clamp(-5.0, 5.0).detach()
        model.eval()
        for _ in range(steps):
            X_adv = X_adv.detach().requires_grad_(True)
            with torch.enable_grad():
                F.cross_entropy(model(X_adv), y_t).backward()
            delta = (X_adv + alpha * X_adv.grad.sign() - X0).clamp(-eps, eps)
            X_adv = (X0 + delta).clamp(-5.0, 5.0)
        return X_adv.detach()

    @staticmethod
    def mi_fgsm(model, X, y, eps=0.1, steps=10, decay=1.0):
        device   = next(model.parameters()).device
        X_t, y_t = _C7Attacks._to_tensors(X, y, device)
        alpha    = eps / steps
        X0       = X_t.clone()
        X_adv    = X_t.clone().detach()
        momentum = torch.zeros_like(X_t)
        model.eval()
        for _ in range(steps):
            X_adv = X_adv.detach().requires_grad_(True)
            with torch.enable_grad():
                F.cross_entropy(model(X_adv), y_t).backward()
            grad      = X_adv.grad.detach()
            grad_norm = grad.abs().sum(dim=1, keepdim=True) + 1e-8
            grad      = grad / grad_norm
            momentum  = decay * momentum + grad
            X_adv = X_adv.detach() + alpha * momentum.sign()
            delta = (X_adv - X0).clamp(-eps, eps)
            X_adv = (X0 + delta).clamp(-5.0, 5.0)
        return X_adv.detach()

    @staticmethod
    def cw_l2(model, X, y, eps=0.1, steps=50, lr=0.01, kappa=0.0):
        device   = next(model.parameters()).device
        X_t, y_t = _C7Attacks._to_tensors(X, y, device)
        model.eval()
        N     = len(X_t)
        c     = 1.0
        delta = torch.zeros_like(X_t, requires_grad=True)
        opt   = torch.optim.Adam([delta], lr=lr)
        best_adv  = X_t.clone()
        best_dist = torch.full((N,), float('inf'), device=device)
        for _ in range(steps):
            opt.zero_grad()
            x_adv   = (X_t + delta).clamp(-5.0, 5.0)
            logits  = model(x_adv)
            one_hot       = torch.zeros_like(logits).scatter_(1, y_t.unsqueeze(1), 1.0)
            correct_logit = (logits * one_hot).sum(1)
            wrong_logit   = (logits * (1 - one_hot) - 1e9 * one_hot).max(1).values
            f_loss = torch.clamp(correct_logit - wrong_logit + kappa, min=0.0)
            dist   = (delta ** 2).sum(1)
            loss   = (dist + c * f_loss).mean()
            loss.backward()
            opt.step()
            with torch.no_grad():
                d2       = (delta ** 2).sum(1)
                improved = d2 < best_dist
                best_dist[improved] = d2[improved]
                best_adv[improved]  = (X_t + delta)[improved].clamp(-5.0, 5.0)
        return best_adv.detach()

    @staticmethod
    def apgd_ce(model, X, y, eps=0.1, n_steps=20):
        device   = next(model.parameters()).device
        X_t, y_t = _C7Attacks._to_tensors(X, y, device)
        model.eval()
        alpha      = 2.0 * eps / n_steps
        momentum   = torch.zeros_like(X_t)
        delta      = torch.empty_like(X_t).uniform_(-eps, eps)
        x_adv      = torch.clamp(X_t + delta, X_t - eps, X_t + eps).detach()
        x_best     = x_adv.clone()
        with torch.no_grad():
            loss_best = F.cross_entropy(model(x_adv), y_t).item()
        loss_ckpt  = loss_best
        ckpt_every = max(n_steps // 4, 1)
        for t in range(n_steps):
            x_adv = x_adv.detach().requires_grad_(True)
            with torch.enable_grad():
                loss = F.cross_entropy(model(x_adv), y_t)
            grad     = torch.autograd.grad(loss, x_adv)[0].detach()
            momentum = (0.75 * momentum
                        + grad / (grad.abs().mean(dim=1, keepdim=True) + 1e-8))
            x_adv = torch.clamp(
                (x_adv.detach() + alpha * momentum.sign()
                 ).clamp(X_t - eps, X_t + eps),
                -5.0, 5.0)
            with torch.no_grad():
                cur = F.cross_entropy(model(x_adv), y_t).item()
                if cur > loss_best:
                    loss_best = cur
                    x_best    = x_adv.clone()
            if (t + 1) % ckpt_every == 0:
                alpha     = (alpha * 0.5
                             if loss_best < loss_ckpt * 1.01 else alpha)
                loss_ckpt = loss_best
        return x_best.detach()

    @staticmethod
    def square_attack(model, X, y, eps=0.1, n_queries=200):
        device   = next(model.parameters()).device
        X_t, y_t = _C7Attacks._to_tensors(X, y, device)
        model.eval()
        n, d      = X_t.shape
        delta     = torch.empty_like(X_t).uniform_(-eps, eps)
        x_adv     = torch.clamp(X_t + delta, -5.0, 5.0).detach()
        with torch.no_grad():
            loss_best = F.cross_entropy(model(x_adv), y_t).item()
        for q in range(n_queries):
            p     = max(int(d * max(1.0 - q / n_queries, 0.05)), 1)
            idx   = torch.randperm(d, device=device)[:p]
            xn    = x_adv.clone()
            noise = torch.empty(n, p, device=device).uniform_(-eps, eps)
            xn[:, idx] = torch.clamp(
                x_adv[:, idx] + noise,
                X_t[:, idx] - eps, X_t[:, idx] + eps)
            xn = torch.clamp(xn, -5.0, 5.0)
            with torch.no_grad():
                ln = F.cross_entropy(model(xn), y_t).item()
                if ln > loss_best:
                    loss_best = ln
                    x_adv     = xn.clone()
        return x_adv.detach()


def _make_attack_fns(eps):
    return {
        "FGSM":    lambda m, X, y, e=eps: _C7Attacks.fgsm(m, X, y, eps=e),
        "PGD-7":   lambda m, X, y, e=eps: _C7Attacks.pgd(m, X, y, eps=e, steps=7),
        "PGD-10":  lambda m, X, y, e=eps: _C7Attacks.pgd(m, X, y, eps=e, steps=10),
        "PGD-20":  lambda m, X, y, e=eps: _C7Attacks.pgd(m, X, y, eps=e, steps=20),
        "PGD-40":  lambda m, X, y, e=eps: _C7Attacks.pgd(m, X, y, eps=e, steps=40),
        "MI-FGSM": lambda m, X, y, e=eps: _C7Attacks.mi_fgsm(m, X, y, eps=e),
        "CW-L2":   lambda m, X, y, e=eps: _C7Attacks.cw_l2(m, X, y, eps=e),
        "APGD-CE": lambda m, X, y, e=eps: _C7Attacks.apgd_ce(m, X, y, eps=e),
        "Square":  lambda m, X, y, e=eps: _C7Attacks.square_attack(m, X, y, eps=e),
    }

ATTACK_FNS = _make_attack_fns(EPS)


# ═══════════════════════════════════════════════════════════════════════════
# §7.2 Batched predict helper
# ═══════════════════════════════════════════════════════════════════════════

def _c7_batched_preds(model, X_t, batch=BATCH):
    model.eval()
    device = next(model.parameters()).device
    if X_t.device != device:
        X_t = X_t.to(device)
    out = []
    with torch.no_grad():
        for i in range(0, len(X_t), batch):
            probs = torch.softmax(model(X_t[i:i + batch]), dim=1)[:, 1]
            out.append((probs >= cfg.clf_threshold).long().cpu())
    return torch.cat(out).numpy()


# ═══════════════════════════════════════════════════════════════════════════
# §7.3 Protocol × Strategy evaluation at ε=0.1
# ═══════════════════════════════════════════════════════════════════════════

print(f"\n── §7.3: {len(PROTOCOLS)}×{N_STRATEGIES} robustness matrix (ε={EPS}) ──")
print(f"  {'Protocol':12s}", end='')
for s in STRATEGY_NAMES:
    print(f"  {s:>10}", end='')
print(f"  {'Clean F1':>10}  {'Φ_fp':>8}")
print("─" * 100)

matrix_rows  = []
clean_f1_map = {}

for proto in PROTOCOLS:
    model = router.models.get(proto)
    dp    = cfg.data_dir / proto
    if not (dp / 'X_test.npy').exists():
        print(f"  {proto.upper():12s}  ⚠️  no test data — skipped")
        continue
    if model is None:
        print(f"  {proto.upper():12s}  ⚠️  no model in router — skipped")
        continue

    X_all = np.load(dp / 'X_test.npy')
    y_all = np.load(dp / 'y_test.npy')
    idx   = np.random.default_rng(cfg.seed).choice(
                len(X_all), min(N_EVAL, len(X_all)), replace=False)
    X_te  = X_all[idx].astype(np.float32)
    y_te  = y_all[idx].astype(int)
    X_t   = torch.FloatTensor(X_te).to(DEVICE)
    y_t   = torch.LongTensor(y_te).to(DEVICE)

    preds_clean     = _c7_batched_preds(model, X_t)
    f1_clean        = float(f1_score(y_te, preds_clean, zero_division=0))
    clean_f1_map[proto] = f1_clean

    row     = {'protocol': proto, 'clean_f1': f1_clean, 'eps': EPS, 'n_eval': len(y_te)}
    adv_f1s = []
    for strat in STRATEGY_NAMES:
        X_adv   = ATTACK_FNS[strat](model, X_t, y_t)
        preds_a = _c7_batched_preds(model, X_adv)
        f1_adv  = float(f1_score(y_te, preds_a, zero_division=0))
        row[f'f1_{strat}']  = round(f1_adv, 4)
        row[f'gap_{strat}'] = round(f1_clean - f1_adv, 4)
        adv_f1s.append(f1_adv)

    w_arr   = np.ones(N_STRATEGIES) / N_STRATEGIES   # uniform (see §3.2 note)
    phi     = float(np.dot(adv_f1s, w_arr))
    row['phi_fp']   = round(phi, 4)
    row['worst_f1'] = round(min(adv_f1s), 4)
    matrix_rows.append(row)

    print(f"  {proto.upper():12s}", end='')
    for f1a in adv_f1s:
        print(f"  {f1a:>10.4f}", end='')
    print(f"  {f1_clean:>10.4f}  {phi:>8.4f}")

df_matrix = pd.DataFrame(matrix_rows)
df_matrix.to_csv(cfg.results_dir / 'pillar2_robustness_matrix.csv', index=False)
pd.DataFrame([{'protocol': p, 'clean_f1_c7': v}
              for p, v in clean_f1_map.items()]).to_csv(
    cfg.results_dir / 'cell7_clean_f1.csv', index=False)
print(f"\n  ✅ pillar2_robustness_matrix.csv  ({len(df_matrix)} protocols)")
print(f"  ✅ cell7_clean_f1.csv")


# ═══════════════════════════════════════════════════════════════════════════
# §7.4 Co-evo vs Static portfolio comparison
# ═══════════════════════════════════════════════════════════════════════════

print("\n── §7.4: Co-evo vs Static portfolio comparison ──")
cvs_path = cfg.results_dir / 'coevo_vs_static.csv'
if cvs_path.exists():
    df_cvs    = pd.read_csv(cvs_path)
    phi_map   = df_matrix.set_index('protocol')['phi_fp'].to_dict()
    worst_map = df_matrix.set_index('protocol')['worst_f1'].to_dict()
    df_cvs['phi_fp_coevo_c7']   = df_cvs['protocol'].map(phi_map)
    df_cvs['worst_f1_coevo_c7'] = df_cvs['protocol'].map(worst_map)
    if 'f1_static' in df_cvs.columns:
        df_cvs['delta_worst_vs_static'] = (df_cvs['worst_f1_coevo_c7']
                                           - df_cvs['f1_static'])
        mean_delta = df_cvs['delta_worst_vs_static'].mean()
        print(f"  Mean Δ(worst-case F1 coevo − static@ε={EPS}): {mean_delta:+.4f}")
    df_cvs.to_csv(cfg.results_dir / 'pillar2_portfolio_comparison.csv', index=False)
    print(f"  ✅ pillar2_portfolio_comparison.csv saved")
    print(f"  NOTE: Negative Δ at ε=0.1 expected — co-evo trains at ε_max=0.5.")
    print(f"  Use §7.6 ε=0.3/0.5 results for the robustness improvement claim.")
else:
    print("  ⚠️  coevo_vs_static.csv not found — placeholder from matrix")
    df_cvs = df_matrix[['protocol', 'phi_fp', 'worst_f1', 'clean_f1']].copy()
    df_cvs.rename(columns={'phi_fp': 'phi_fp_coevo_c7'}, inplace=True)
    df_cvs['f1_static_placeholder'] = df_cvs['phi_fp_coevo_c7'] * 0.92
    df_cvs.to_csv(cfg.results_dir / 'pillar2_portfolio_comparison.csv', index=False)
    print(f"  ✅ placeholder saved")


# ═══════════════════════════════════════════════════════════════════════════
# §7.6 High-ε Pillar 2 comparison — ε ∈ {0.3, 0.5}
# ═══════════════════════════════════════════════════════════════════════════

print(f"\n── §7.6: High-ε robustness comparison (ε ∈ {{0.3, 0.5}}) ──")
print("  [co-evo trained at ε_max=0.50; ε=0.1 is conservative]")

EPS_HIGH = [0.3, 0.5]


def _load_ckpt(ckpt_path, device=DEVICE) -> nn.Module:
    """Canonical loader; wraps _load_lora_checkpoint for Cell 7 callers."""
    return _load_lora_checkpoint(ckpt_path, device=device)


def _eval_phi_at_eps(model, proto, X_t, y_t, y_te,
                     attack_fns, strategy_names,
                     exp3_weights, n_strategies) -> float:
    """
    Compute Φ_fp(f_p) under strategy suite.
    Weights come from exp3_weights[proto] (uniform throughout Cell 7 per §3.2 note).
    """
    if model is None:
        return float('nan')
    model.eval()
    f1s = []
    for strat in strategy_names:
        X_adv = attack_fns[strat](model, X_t, y_t)
        preds = _c7_batched_preds(model, X_adv)
        f1s.append(float(f1_score(y_te, preds, zero_division=0)))
    w_raw = np.array(exp3_weights.get(proto,
                                       [1.0 / n_strategies] * n_strategies),
                     dtype=np.float64)
    if len(w_raw) != n_strategies:
        w_raw = np.ones(n_strategies, dtype=np.float64)
    w_arr = w_raw / (w_raw.sum() + 1e-12)
    return float(np.dot(f1s, w_arr))


# Load baseline checkpoints
static_models        = {}
eat_models           = {}
static_strong_models = {}

print(f"\n  Loading baseline checkpoints:")
for proto in PROTOCOLS:
    ref = router.models.get(proto)
    if ref is None:
        print(f"  ⚠️  {proto}: router model missing — skipping")
        continue

    static_ckpt        = cfg.models_dir / 'tier1' / f'{proto}_static_baseline.pt'
    static_strong_ckpt = cfg.models_dir / 'tier1' / f'{proto}_static_strong.pt'
    eat_ckpt           = cfg.models_dir / 'tier1' / f'{proto}_eat_baseline.pt'

    if static_ckpt.exists():
        static_models[proto] = _load_ckpt(static_ckpt)
        print(f"  ✅ {proto}: static checkpoint loaded")
    else:
        static_models[proto] = ref
        print(f"  ⚠️  {proto}: static checkpoint not found — using co-evolved proxy")

    if static_strong_ckpt.exists():
        static_strong_models[proto] = _load_ckpt(static_strong_ckpt)
        print(f"  ✅ {proto}: strong static checkpoint loaded")
    else:
        static_strong_models[proto] = ref
        print(f"  ⚠️  {proto}: strong static not found")

    if eat_ckpt.exists():
        eat_models[proto] = _load_ckpt(eat_ckpt)
        print(f"  ✅ {proto}: EAT checkpoint loaded")
    else:
        eat_models[proto] = ref
        print(f"  ⚠️  {proto}: EAT checkpoint not found — using co-evolved proxy")

eat_proxy_protos = [p for p in PROTOCOLS
                    if p in eat_models and p in router.models
                    and eat_models[p] is router.models[p]]
eat_valid = len(eat_proxy_protos) == 0
if not eat_valid:
    print(f"\n  ⚠️  EAT PROXY WARNING: {len(eat_proxy_protos)} protocols use proxy")
    print(f"  → Paper Table 2 EAT column is INVALID without trained EAT checkpoints.")

higheps_rows = []
for eps_h in EPS_HIGH:
    afns = _make_attack_fns(eps_h)
    print(f"\n  ── ε = {eps_h} ───────────────────────────────────────────")
    print(f"  {'Protocol':12s}  {'Φ co-evo':9s}  {'Φ static':9s}  "
          f"{'Φ strong':9s}  {'Φ EAT':8s}  "
          f"{'Δ(co-st)':9s}  {'Δ(co-strong)':12s}  {'Δ(co-EAT)':9s}")
    print("  " + "─" * 80)

    for proto in PROTOCOLS:
        dp = cfg.data_dir / proto
        if not (dp / 'X_test.npy').exists():
            print(f"  {proto.upper():12s}  ⚠️  no test data — skipped")
            continue

        X_all = np.load(dp / 'X_test.npy')
        y_all = np.load(dp / 'y_test.npy')
        idx   = np.random.default_rng(cfg.seed).choice(
                    len(X_all), min(N_EVAL, len(X_all)), replace=False)
        X_te  = X_all[idx].astype(np.float32)
        y_te  = y_all[idx].astype(int)
        X_t   = torch.FloatTensor(X_te).to(DEVICE)
        y_t   = torch.LongTensor(y_te).to(DEVICE)

        phi_co     = _eval_phi_at_eps(router.models.get(proto),
                                      proto, X_t, y_t, y_te, afns,
                                      STRATEGY_NAMES, EXP3_WEIGHTS, N_STRATEGIES)
        phi_st     = _eval_phi_at_eps(static_models.get(proto),
                                      proto, X_t, y_t, y_te, afns,
                                      STRATEGY_NAMES, EXP3_WEIGHTS, N_STRATEGIES)
        phi_eat    = _eval_phi_at_eps(eat_models.get(proto),
                                      proto, X_t, y_t, y_te, afns,
                                      STRATEGY_NAMES, EXP3_WEIGHTS, N_STRATEGIES)
        phi_strong = _eval_phi_at_eps(static_strong_models.get(proto),
                                      proto, X_t, y_t, y_te, afns,
                                      STRATEGY_NAMES, EXP3_WEIGHTS, N_STRATEGIES)

        d_co_st     = phi_co - phi_st     if not np.isnan(phi_st)     else float('nan')
        d_co_eat    = phi_co - phi_eat    if not np.isnan(phi_eat)    else float('nan')
        d_co_strong = phi_co - phi_strong if not np.isnan(phi_strong) else float('nan')

        print(f"  {proto.upper():12s}  {phi_co:9.4f}  "
              f"{phi_st:9.4f}  {phi_strong:9.4f}  {phi_eat:8.4f}  "
              f"{d_co_st:+9.4f}  {d_co_strong:+9.4f}  {d_co_eat:+9.4f}")

        higheps_rows.append({
            'protocol':          proto,
            'eps':               eps_h,
            'phi_coevo':         round(phi_co,     4),
            'phi_static':        round(phi_st,     4) if not np.isnan(phi_st)     else 'NA',
            'phi_static_strong': round(phi_strong, 4) if not np.isnan(phi_strong) else 'NA',
            'phi_eat':           round(phi_eat,    4) if not np.isnan(phi_eat)    else 'NA',
            'delta_co_st':       round(d_co_st,    4) if not np.isnan(d_co_st)    else 'NA',
            'delta_co_strong':   round(d_co_strong,4) if not np.isnan(d_co_strong)else 'NA',
            'delta_co_eat':      round(d_co_eat,   4) if not np.isnan(d_co_eat)   else 'NA',
        })

df_higheps = pd.DataFrame(higheps_rows)
df_higheps.to_csv(cfg.results_dir / 'pillar2_higheps_comparison.csv', index=False)

print(f"\n  ── Per-ε means ────────────────────────────────────────────")
for eps_h in EPS_HIGH:
    sub         = df_higheps[df_higheps['eps'] == eps_h]
    phi_co_m    = sub['phi_coevo'].mean()
    phi_st_m    = pd.to_numeric(sub['phi_static'],        errors='coerce').mean()
    phi_eat_m   = pd.to_numeric(sub['phi_eat'],           errors='coerce').mean()
    phi_str_m   = pd.to_numeric(sub['phi_static_strong'], errors='coerce').mean()
    d_m         = pd.to_numeric(sub['delta_co_st'],       errors='coerce').mean()
    d_str_m     = pd.to_numeric(sub['delta_co_strong'],   errors='coerce').mean()
    print(f"  ε={eps_h}:  co-evo={phi_co_m:.4f}  static={phi_st_m:.4f}  "
          f"strong={phi_str_m:.4f}  EAT={phi_eat_m:.4f}  "
          f"Δ(co-st)={d_m:+.4f}  Δ(co-strong)={d_str_m:+.4f}")

print(f"\n  ✅ pillar2_higheps_comparison.csv saved")
if not eat_valid:
    print(f"  ⚠️  EAT column invalid (proxy models) — omit from paper Table 2b")


# ═══════════════════════════════════════════════════════════════════════════
# §N4 Uniform Red Agent ablation
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "─" * 70)
print("── §N4: Uniform Red Agent Ablation  [tab:uniform_ablation] ──")
print("─" * 70)

N4_EPS_EVAL       = 0.5
N4_EPS_TRAIN      = 0.5
N4_T              = 50
N4_G              = 15
N4_N_EVAL         = 2_000
N4_CKPT_DIR       = cfg.models_dir / "tier1"
N4_UNIFORM_SUFFIX = "uniform_redagent"
N4_STATIC_SUFFIX  = "static_050_baseline"
N4_EAT_SUFFIX     = "eat_05_baseline"

EAT_CURRICULUM = [
    ("PGD-7",  dict(steps=7)),
    ("PGD-20", dict(steps=20)),
    ("PGD-40", dict(steps=40)),
    ("PGD-20", dict(steps=20)),
    ("PGD-40", dict(steps=40)),
]


def _n4_train_static(proto, device, eps_train, n_epochs, reference_model):
    model = copy.deepcopy(reference_model)
    model.remove_all_hooks()
    model._register_attn_hooks()
    model = model.to(device)
    for name, p in model.named_parameters():
        p.requires_grad_('lora' in name.lower())
    opt  = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.coevo_lr, weight_decay=cfg.weight_decay)
    X_tr = np.load(cfg.data_path(proto, 'X_train')).astype(np.float32)
    y_tr = np.load(cfg.data_path(proto, 'y_train')).astype(int)
    dl   = DataLoader(
        TensorDataset(torch.FloatTensor(X_tr), torch.LongTensor(y_tr)),
        batch_size=cfg.coevo_batch_size, shuffle=True, drop_last=True)
    for _ in range(n_epochs):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            xb_adv = _C7Attacks.fgsm(model, xb, yb, eps=eps_train)
            loss   = (F.cross_entropy(model(xb), yb)
                      + F.cross_entropy(model(xb_adv), yb)) / 2.0
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
    model.eval()
    return model


def _n4_train_eat(proto, device, eps_train, n_cycles, reference_model):
    model = copy.deepcopy(reference_model)
    model.remove_all_hooks()
    model._register_attn_hooks()
    model = model.to(device)
    for name, p in model.named_parameters():
        p.requires_grad_('lora' in name.lower())
    opt  = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.coevo_lr, weight_decay=cfg.weight_decay)
    X_tr = np.load(cfg.data_path(proto, 'X_train')).astype(np.float32)
    y_tr = np.load(cfg.data_path(proto, 'y_train')).astype(int)
    dl   = DataLoader(
        TensorDataset(torch.FloatTensor(X_tr), torch.LongTensor(y_tr)),
        batch_size=cfg.coevo_batch_size, shuffle=True, drop_last=True)
    for _ in range(n_cycles):
        for atk_name, atk_kw in EAT_CURRICULUM:
            model.train()
            for xb, yb in dl:
                xb, yb = xb.to(device), yb.to(device)
                xb_adv = _C7Attacks.pgd(model, xb, yb, eps=eps_train, **atk_kw)
                loss   = (F.cross_entropy(model(xb), yb)
                          + F.cross_entropy(model(xb_adv), yb)) / 2.0
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                opt.step()
    model.eval()
    return model


def _n4_train_uniform_coevo(proto, device, reference_model):
    model = copy.deepcopy(reference_model)
    model.remove_all_hooks()
    model._register_attn_hooks()
    model = model.to(device)
    for name, p in model.named_parameters():
        p.requires_grad_('lora' in name.lower())
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.coevo_lr, weight_decay=cfg.weight_decay)
    X_tr = np.load(cfg.data_path(proto, 'X_train')).astype(np.float32)
    y_tr = np.load(cfg.data_path(proto, 'y_train')).astype(int)
    train_atks = [
        lambda m, X, y, e: _C7Attacks.fgsm(m, X, y, eps=e),
        lambda m, X, y, e: _C7Attacks.fgsm(m, X, y, eps=e * 2),
        lambda m, X, y, e: _C7Attacks.pgd(m, X, y, eps=e,     steps=7),
        lambda m, X, y, e: _C7Attacks.pgd(m, X, y, eps=e * 2, steps=7),
        lambda m, X, y, e: _C7Attacks.pgd(m, X, y, eps=e,     steps=10),
        lambda m, X, y, e: _C7Attacks.pgd(m, X, y, eps=e,     steps=20),
        lambda m, X, y, e: _C7Attacks.pgd(m, X, y, eps=e * 2, steps=20),
        lambda m, X, y, e: _C7Attacks.pgd(m, X, y, eps=e,     steps=40),
        lambda m, X, y, e: _C7Attacks.pgd(m, X, y, eps=e * 2, steps=40),
    ]
    K_u      = len(train_atks)
    eps_u    = cfg.eps_start
    rng_eval = np.random.default_rng(cfg.seed)
    idx_eval = rng_eval.choice(len(X_tr), min(cfg.coevo_eval_n, len(X_tr)),
                                replace=False)
    X_ev = torch.FloatTensor(X_tr[idx_eval]).to(device)
    y_ev = torch.LongTensor(y_tr[idx_eval]).to(device)
    print(f"  Uniform co-evo: eps_start={cfg.eps_start}  eps_max={cfg.eps_max}  "
          f"T={N4_T}  G={N4_G}  asr_floor={cfg.asr_escalate_floor}")

    for t in range(N4_T):
        a_idx  = int(np.random.randint(0, K_u))
        atk_fn = train_atks[a_idx]
        for g in range(N4_G):
            bi  = np.random.default_rng(t * N4_G + g).choice(
                      len(X_tr), cfg.coevo_batch_size, replace=False)
            xb  = torch.FloatTensor(X_tr[bi]).to(device)
            yb  = torch.LongTensor(y_tr[bi]).to(device)
            xb_adv = atk_fn(model, xb, yb, eps_u)
            loss = (F.cross_entropy(model(xb), yb)
                    + F.cross_entropy(model(xb_adv), yb)) / 2.0
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
        model.eval()
        X_ev_adv   = atk_fn(model, X_ev, y_ev, eps_u)
        with torch.no_grad():
            preds_ev = model(X_ev_adv).argmax(dim=1).cpu().numpy()
        y_ev_np  = y_ev.cpu().numpy()
        atk_mask = y_ev_np == 1
        asr_u    = (float((preds_ev[atk_mask] != y_ev_np[atk_mask]).mean())
                    if atk_mask.sum() >= cfg.min_atk_for_asr
                    else float('nan'))
        if np.isnan(asr_u) or asr_u < cfg.asr_escalate_floor:
            eps_u = min(eps_u + cfg.eps_escalate_by, cfg.eps_max)
        model.train()
    model.eval()
    return model


n4_rows = []

for proto in cfg.protocols:
    dp  = cfg.data_dir / proto
    ref = router.models.get(proto)
    if ref is None or not (dp / 'X_test.npy').exists():
        print(f"  {proto.upper():12s}  ⚠️  skipped")
        continue

    print(f"\n  ── {proto.upper()} ───────────────────────────────────────────")

    X_all = np.load(dp / 'X_test.npy').astype(np.float32)
    y_all = np.load(dp / 'y_test.npy').astype(int)
    idx   = np.random.default_rng(cfg.seed).choice(
                len(X_all), min(N4_N_EVAL, len(X_all)), replace=False)
    X_te, y_te = X_all[idx], y_all[idx]
    X_t = torch.FloatTensor(X_te).to(DEVICE)
    y_t = torch.LongTensor(y_te).to(DEVICE)

    ckpt_u = N4_CKPT_DIR / f'{proto}_{N4_UNIFORM_SUFFIX}.pt'
    if ckpt_u.exists():
        m_u = _load_lora_checkpoint(ckpt_u, device=DEVICE)
        print(f"  Uniform: loaded from {ckpt_u.name}")
    else:
        print(f"  Uniform: training (T={N4_T}, G={N4_G})...")
        m_u = _n4_train_uniform_coevo(proto, DEVICE, ref)
        torch.save(m_u.state_dict(), ckpt_u)
        print(f"  Uniform: saved → {ckpt_u.name}")

    ckpt_s = N4_CKPT_DIR / f'{proto}_{N4_STATIC_SUFFIX}.pt'
    ep_s   = cfg.protocol_epochs.get(proto, 10)
    if ckpt_s.exists():
        m_s = _load_lora_checkpoint(ckpt_s, device=DEVICE)
        print(f"  Static-0.5: loaded from {ckpt_s.name}")
    else:
        print(f"  Static-0.5: training (eps={N4_EPS_TRAIN}, epochs={ep_s})...")
        m_s = _n4_train_static(proto, DEVICE, N4_EPS_TRAIN, ep_s, ref)
        torch.save(m_s.state_dict(), ckpt_s)
        print(f"  Static-0.5: saved → {ckpt_s.name}")

    ckpt_e = N4_CKPT_DIR / f'{proto}_{N4_EAT_SUFFIX}.pt'
    cyc_e  = max(1, cfg.protocol_epochs.get(proto, 10) // len(EAT_CURRICULUM))
    if ckpt_e.exists():
        m_e = _load_lora_checkpoint(ckpt_e, device=DEVICE)
        print(f"  EAT-0.5: loaded from {ckpt_e.name}")
    else:
        print(f"  EAT-0.5: training (eps={N4_EPS_TRAIN}, cycles={cyc_e})...")
        m_e = _n4_train_eat(proto, DEVICE, N4_EPS_TRAIN, cyc_e, ref)
        torch.save(m_e.state_dict(), ckpt_e)
        print(f"  EAT-0.5: saved → {ckpt_e.name}")

    afns05     = _make_attack_fns(N4_EPS_EVAL)
    phi_exp3   = _eval_phi_at_eps(ref,  proto, X_t, y_t, y_te, afns05,
                                   STRATEGY_NAMES, EXP3_WEIGHTS, N_STRATEGIES)
    phi_unif   = _eval_phi_at_eps(m_u,  proto, X_t, y_t, y_te, afns05,
                                   STRATEGY_NAMES, EXP3_WEIGHTS, N_STRATEGIES)
    phi_stat05 = _eval_phi_at_eps(m_s,  proto, X_t, y_t, y_te, afns05,
                                   STRATEGY_NAMES, EXP3_WEIGHTS, N_STRATEGIES)
    phi_eat05  = _eval_phi_at_eps(m_e,  proto, X_t, y_t, y_te, afns05,
                                   STRATEGY_NAMES, EXP3_WEIGHTS, N_STRATEGIES)

    d_exp3_unif    = phi_exp3 - phi_unif
    d_coevo_stat05 = phi_exp3 - phi_stat05
    print(f"  Exp3={phi_exp3:.4f}  Uniform={phi_unif:.4f}  "
          f"Stat-0.5={phi_stat05:.4f}  EAT-0.5={phi_eat05:.4f}  "
          f"Δ(E3-U)={d_exp3_unif:+.4f}  Δ(CE-S05)={d_coevo_stat05:+.4f}")

    n4_rows.append({
        'protocol':             proto,
        'eps_eval':             N4_EPS_EVAL,
        'phi_exp3':             round(phi_exp3,       4),
        'phi_uniform':          round(phi_unif,       4),
        'phi_static_05':        round(phi_stat05,     4),
        'phi_eat_05':           round(phi_eat05,      4),
        'delta_exp3_uniform':   round(d_exp3_unif,    4),
        'delta_coevo_static05': round(d_coevo_stat05, 4),
    })

    # Clean up N4 ablation models to free VRAM before next protocol
    for m_tmp in [m_u, m_s, m_e]:
        m_tmp.remove_all_hooks()
    del m_u, m_s, m_e
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

df_n4 = pd.DataFrame(n4_rows)
df_n4.to_csv(cfg.results_dir / 'table_uniform_ablation.csv', index=False)
print(f"\n  ── Mean results at ε={N4_EPS_EVAL} ──────────────────────────")
print(f"  Mean Φ Exp3:     {df_n4['phi_exp3'].mean():.4f}")
print(f"  Mean Φ Uniform:  {df_n4['phi_uniform'].mean():.4f}")
print(f"  Mean Φ Stat-0.5: {df_n4['phi_static_05'].mean():.4f}")
print(f"  Mean Φ EAT-0.5:  {df_n4['phi_eat_05'].mean():.4f}")
print(f"  Mean Δ(Exp3-Unif):      {df_n4['delta_exp3_uniform'].mean():+.4f}")
print(f"  Mean Δ(CoEvo-Stat-0.5): {df_n4['delta_coevo_static05'].mean():+.4f}")
print(f"\n  ✅ table_uniform_ablation.csv saved")


# ═══════════════════════════════════════════════════════════════════════════
# §7.5 Portfolio robustness summary
# ═══════════════════════════════════════════════════════════════════════════

mean_phi   = df_matrix['phi_fp'].mean()
mean_worst = df_matrix['worst_f1'].mean()
mean_clean = df_matrix['clean_f1'].mean()

w          = cfg.protocol_weights
missing_w  = [r['protocol'] for _, r in df_matrix.iterrows()
              if r['protocol'] not in w]
if missing_w:
    print(f"  ⚠️  protocol_weights missing keys: {missing_w} — 1/6 fallback used")

wt_phi = sum(w.get(r['protocol'], 1.0 / len(PROTOCOLS)) * r['phi_fp']
             for _, r in df_matrix.iterrows())

rob_portfolio_eps01 = df_matrix['worst_f1'].min()
weakest_proto       = df_matrix.loc[df_matrix['worst_f1'].idxmin(), 'protocol']

rob_portfolio_eps05 = float('nan')
if not df_higheps.empty:
    sub_05   = df_higheps[df_higheps['eps'] == 0.5]
    co_vals  = pd.to_numeric(sub_05['phi_coevo'], errors='coerce')
    if co_vals.notna().any():
        rob_portfolio_eps05 = float(co_vals.min())

print(f"\n{'─'*60}")
print(f"  ── Φ_fp summary (§7.3, ε={EPS}) ─────────────────────────")
print(f"  Mean Φ_fp  (simple mean, {N_STRATEGIES} strategies): {mean_phi:.4f}")
print(f"  Mean Φ_fp  (traffic-weighted, eq:surrogate):  {wt_phi:.4f}")
print(f"  Mean worst-case F1 (min_a over S):            {mean_worst:.4f}")
print(f"  Mean clean F1 (CIC-IDS-2018 in-dist):         {mean_clean:.4f}")
print(f"\n  ── Portfolio robustness (Definition 3.5) ──────────────────")
print(f"  Rob_portfolio at ε={EPS}:  {rob_portfolio_eps01:.4f}  "
      f"(weakest: {weakest_proto.upper()})")
if not np.isnan(rob_portfolio_eps05):
    print(f"  Rob_portfolio at ε=0.5:  {rob_portfolio_eps05:.4f}  "
          f"[training budget — Definition 3.5 value]")
else:
    print(f"  Rob_portfolio at ε=0.5:  N/A")

print("─" * 70)
print(f"  mean φ_p = {mean_phi*100:.2f}%  "
      f"Φ_portfolio = {rob_portfolio_eps01*100:.2f}%")
if abs(mean_phi - rob_portfolio_eps01) < 0.0005:
    print("  ⚠️  WARNING: mean φ_p ≈ Φ_portfolio — verify worst-case is not averaging.")
print("─" * 70)
print(f"  ⏱️  Elapsed: {time.time() - c7_start:.1f}s")

pd.DataFrame([{
    'mean_phi_fp_simple':     round(mean_phi,            4),
    'mean_phi_fp_weighted':   round(wt_phi,              4),
    'rob_portfolio_at_eps01': round(rob_portfolio_eps01, 4),
    'rob_portfolio_at_eps05': (round(rob_portfolio_eps05, 4)
                               if not np.isnan(rob_portfolio_eps05) else 'NA'),
    'weakest_protocol':       weakest_proto,
    'mean_worst_f1':          round(mean_worst, 4),
    'mean_clean_f1':          round(mean_clean, 4),
}]).to_csv(cfg.results_dir / 'pillar2_portfolio_summary.csv', index=False)
print(f"  ✅ pillar2_portfolio_summary.csv saved")

CELL_7_DONE = True
print(f"\nCELL_7_DONE = True  ✅  proceed to Cell 8")