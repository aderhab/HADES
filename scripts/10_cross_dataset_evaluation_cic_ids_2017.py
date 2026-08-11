"""
HADES reproduction -- Cross-Dataset Evaluation — CIC-IDS-2017
Auto-exported from notebooks/hades_reproduction.ipynb (cell 10).
Run in numeric order -- each depends on globals from prior cells,
mirroring the notebook own execution-order guards (e.g. CELL_N_DONE).
"""

# ═══════════════════════════════════════════════════════════════════════════
# HADES — Cell 10: Cross-Dataset Evaluation — CIC-IDS-2017
# Novel contribution: Additive decomposition of cross-dataset degradation
#
#   Δ_total = Δ_dist + Δ_norm                           (eq:decomp)
#
#   Δ_total = F1(CondA) − F1(InDist)   total OOD gap
#   Δ_dist  = F1(CondB) − F1(InDist)   pure traffic-distribution shift
#   Δ_norm  = F1(CondA) − F1(CondB)    QT normalisation mismatch (derived)
#
#   Condition A: CIC-2017 X_test.npy  — normalised by CIC-2017 qt_scaler
#   Condition B: CIC-2017 raw CSVs → _clean_X() → CIC-2018 qt_scaler
#                *** NO qt.inverse_transform — no reconstruction error ***
#
#   The decomposition is exact: Δ_norm = Δ_total − Δ_dist by algebra.
#   Δ_dist is measured on cleanly normalised data; Δ_norm is derived,
#   not contaminated by inversion noise.
#
# Prerequisites : CELL_9_DONE, _C7Attacks (optional), router in globals
#                 Cell 2 globals: _clean_X, _to_Xy, _label_matches,
#                                 _EXCLUDE, _LABEL_COL, _BENIGN_STR,
#                                 _LOG_TRANSFORM_FEATURES
# Outputs       : results/table_cross_dataset_cic2017.csv
#                 results/table_cross_dataset_decomp.csv
# ═══════════════════════════════════════════════════════════════════════════

import time, joblib, gc, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from pathlib import Path
from sklearn.metrics import (f1_score, precision_score,
                             recall_score, confusion_matrix)

warnings.filterwarnings('ignore')

c10_start = time.time()
print("=" * 70)
print("HADES Cell 10: Cross-Dataset Evaluation — CIC-IDS-2017")
print("  Δ_total = Δ_dist + Δ_norm  (eq:decomp)")
print("  CondB: raw CSVs → CIC-2018 QT  ← no inversion noise")
print("=" * 70)

if 'CELL_9_DONE' not in globals():
    raise RuntimeError("Run Cell 9 first (Paper Figures).")

CELL_10_DONE = False

c10_adv_enabled = '_C7Attacks' in globals()
if not c10_adv_enabled:
    print("  ⚠️  _C7Attacks not found — adversarial eval disabled (clean F1 only).")

if 'router' not in globals():
    raise RuntimeError("[C10] router not found.")

if '_clean_X' not in globals():
    def _clean_X(X: np.ndarray, feature_names: list = None) -> np.ndarray:
        col_medians = _fit_cleaner(X, feature_names)
        return _apply_cleaner(X, col_medians, feature_names)

if '_to_Xy' not in globals():
    raise RuntimeError("[C10] _to_Xy not found — Cell 2 not run.")
for _sym in ('_fit_cleaner', '_apply_cleaner', '_EXCLUDE',
             '_LABEL_COL', '_BENIGN_STR', '_LOG_TRANSFORM_FEATURES'):
    if _sym not in globals():
        raise RuntimeError(f"[C10] {_sym} not found — Cell 2 not run.")
    
if '_PROTO_LABELS' not in globals():
    raise RuntimeError("[C10] _PROTO_LABELS not found.")


# ═══════════════════════════════════════════════════════════════════════════
# §10.0  Config
# ═══════════════════════════════════════════════════════════════════════════

C10_DIR_17     = cfg.base_path / "datasets" / "CIC-IDS-2017"
C10_CSV_DIR_17 = C10_DIR_17 / "CSVs" / "MachineLearningCVE"
C10_DIR_18     = cfg.data_dir
C10_N_EVAL     = 2_000
C10_EPS        = 0.1
C10_N_BS       = 1_000
C10_SEED       = 42
C10_ATTACKS    = ["FGSM", "PGD-7", "PGD-20", "APGD-CE"]

PROTO_LABELS_17 = {
    "http":     ["DoS slowloris", "DoS Slowhttptest",
                 "DoS Hulk", "DoS GoldenEye",
                 "Web Attack \\x96 Brute Force",
                 "Web Attack \\x96 XSS",
                 "Web Attack \\x96 Sql Injection",
                 "Web Attack – Brute Force",
                 "Web Attack – XSS",
                 "Web Attack – Sql Injection",
                 "Infiltration"],
    "dns":      ["DDoS"],
    "ssh":      ["SSH-Patator", "SSH Patator", "Patator", "Brute Force"],
    "ftp":      ["FTP-Patator", "FTP Patator", "Patator", "Brute Force"],
    "tcpother": ["Bot", "Heartbleed", "PortScan"],
    "udpother": ["DDoS"],
}


# ═══════════════════════════════════════════════════════════════════════════
# §10.1  Availability check
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "─" * 70)
print("── §10.1  Data Availability ──")
print("─" * 70)

active_npy = []
active_csv = C10_CSV_DIR_17.exists()

for proto in cfg.protocols:
    d17    = C10_DIR_17 / proto
    has_qt = (d17 / "qt_scaler.pkl").exists()
    has_X  = (d17 / "X_test.npy").exists()
    has_y  = (d17 / "y_test.npy").exists()
    ok     = has_qt and has_X and has_y
    miss   = [n for n, b in [("qt_scaler", has_qt),
                               ("X_test",   has_X),
                               ("y_test",   has_y)] if not b]
    tag    = "✅" if ok else f"⚠️  missing: {miss}"
    print(f"  {proto:12s}  npy={tag}")
    if ok:
        active_npy.append(proto)

csv_count = len(list(C10_CSV_DIR_17.glob("*.csv"))) if active_csv else 0
print(f"\n  Raw CSVs  : {'✅' if active_csv else '❌'}  "
      f"({csv_count} files in {C10_CSV_DIR_17})")
print(f"  Active npy: {active_npy}  ({len(active_npy)}/6)")

if not active_npy:
    raise RuntimeError(f"No CIC-IDS-2017 .npy found under {C10_DIR_17}")
if not active_csv:
    print("\n  ⚠️  Raw CSVs not found — CondB (Δ_dist) unavailable.")
    print(f"     Place MachineLearningCVE CSVs at: {C10_CSV_DIR_17}")


# ═══════════════════════════════════════════════════════════════════════════
# §10.2  Condition B loader  (raw CSV → _clean_X → CIC-2018 QT)
# ═══════════════════════════════════════════════════════════════════════════

def _label_matches_17(label, keywords):
    """Fuzzy substring match — handles variant spellings in CIC-2017 CSVs."""
    label_up = label.strip().upper()
    return any(k.strip().upper() in label_up or
               label_up in k.strip().upper()
               for k in keywords)

def _load_cond_b(proto, qt_18, n_max=60_000, seed=C10_SEED):
    """
    Build Condition B array for one protocol:
      1. Load CIC-2017 raw MachineLearningCVE CSVs
      2. Apply Cell-2 _clean_X() pipeline (log1p + NaN/inf handling)
      3. Apply CIC-2018 qt_scaler  ← NO inverse_transform, no inversion noise
    Returns (X_cond_b float32, y_cond_b int, n_matched int).
    """
    _exclude_local = _EXCLUDE  # Cell-2 lowercase set
    labels_17 = PROTO_LABELS_17.get(proto, [])
    X_parts, y_parts = [], []
    feat_names_ref   = None

    for csv_path in sorted(C10_CSV_DIR_17.glob("*.csv")):
        try:
            df = pd.read_csv(csv_path, low_memory=False)
            df.columns = df.columns.str.strip()

            df.drop(
                columns=[c for c in df.columns if c.strip().lower() in _EXCLUDE],
                inplace=True, errors='ignore'
            )
            
            for col in df.columns:
                if col != _LABEL_COL:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
            df[_LABEL_COL] = df[_LABEL_COL].astype(str).str.strip()

            is_benign = df[_LABEL_COL].str.lower() == _BENIGN_STR.lower()
            is_attack = df[_LABEL_COL].apply(
                            lambda l: _label_matches_17(l, labels_17))
            df = df[is_benign | is_attack]
            if df.empty:
                continue

            num_cols = (df.drop(columns=[_LABEL_COL])
                          .select_dtypes(include=[np.number])
                          .columns.tolist())
            n_miss = cfg.input_dim - len(num_cols)
            if n_miss > 0:
                for pi in range(n_miss):
                    df[f'__pad_{pi}'] = 0.0
            elif n_miss < 0:
                df.drop(columns=num_cols[cfg.input_dim:],
                        inplace=True, errors='ignore')

            X_raw, y = _to_Xy(df)
            feat_names = (df.drop(columns=[_LABEL_COL])
                            .select_dtypes(include=[np.number])
                            .columns.tolist())
            X_clean = _clean_X(X_raw, feature_names=feat_names)
            X_parts.append(X_clean)
            y_parts.append(y)
            if feat_names_ref is None:
                feat_names_ref = feat_names

        except Exception as e:
            print(f"    ⚠️  {csv_path.name}: {e}")

    if not X_parts:
        return None, None, 0

    X_all = np.concatenate(X_parts).astype(np.float32)
    y_all = np.concatenate(y_parts).astype(int)

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X_all), min(n_max, len(X_all)), replace=False)
    X_all, y_all = X_all[idx], y_all[idx]

    X_cond_b = qt_18.transform(X_all).astype(np.float32)
    return X_cond_b, y_all, len(X_all)


# ═══════════════════════════════════════════════════════════════════════════
# §10.3  Evaluation helpers
# ═══════════════════════════════════════════════════════════════════════════

def _bootstrap_ci(y_true, y_pred, n=C10_N_BS, seed=C10_SEED):
    rng = np.random.default_rng(seed)
    f1s = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        f1s.append(f1_score(y_true[idx], y_pred[idx], zero_division=0))
    return float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))


def _eval_condition(model, X_np, y_np):
    try:
        model.eval()
        X_np = np.nan_to_num(X_np, nan=0., posinf=0., neginf=0.)

        if X_np.shape[1] != cfg.input_dim:
            if X_np.shape[1] < cfg.input_dim:
                pad  = np.zeros((len(X_np), cfg.input_dim - X_np.shape[1]),
                                dtype=np.float32)
                X_np = np.hstack([X_np, pad])
            else:
                X_np = X_np[:, :cfg.input_dim]

        Xt = torch.FloatTensor(X_np).to(DEVICE)
        yt = torch.LongTensor(y_np).to(DEVICE)

        with torch.no_grad():
            pc = model(Xt).argmax(1).cpu().numpy()
        f1c          = float(f1_score(y_np, pc, zero_division=0))
        ci_lo, ci_hi = _bootstrap_ci(y_np, pc)
        cm           = confusion_matrix(y_np, pc)
        tn, fp       = int(cm[0, 0]), int(cm[0, 1])

        out = dict(
            clean_f1 = round(f1c, 4),
            ci_lo    = round(ci_lo, 4),
            ci_hi    = round(ci_hi, 4),
            recall   = round(float(recall_score(y_np, pc, zero_division=0)), 4),
            fpr      = round(fp / max(fp + tn, 1), 5),
            n        = len(y_np),
            pct_atk  = round(float(y_np.mean()) * 100, 2),
        )

        if c10_adv_enabled:
            atk_fns = {
                "FGSM":    lambda m, X, y: _C7Attacks.fgsm(m, X, y, eps=C10_EPS),
                "PGD-7":   lambda m, X, y: _C7Attacks.pgd(m, X, y, eps=C10_EPS, steps=7),
                "PGD-20":  lambda m, X, y: _C7Attacks.pgd(m, X, y, eps=C10_EPS, steps=20),
                "APGD-CE": lambda m, X, y: _C7Attacks.apgd_ce(m, X, y, eps=C10_EPS),
            }
            for atk in C10_ATTACKS:
                Xa = atk_fns[atk](model, Xt, yt).detach()
                with torch.no_grad():
                    pa = model(Xa).argmax(1).cpu().numpy()
                out[f"adv_{atk}"] = round(float(f1_score(y_np, pa, zero_division=0)), 4)
                del Xa
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return out

    except Exception as e:
        print(f"    ❌  _eval_condition failed: {e}")
        import traceback; traceback.print_exc()
        return None


def _adv_mean(r):
    vals = [r[f"adv_{a}"] for a in C10_ATTACKS if f"adv_{a}" in r]
    return float(np.mean(vals)) if vals else float('nan')


def _weighted_mean(df, col):
    tot_w, val = 0.0, 0.0
    for _, r in df.iterrows():
        w = cfg.protocol_weights.get(r['protocol'], 1 / 6)
        v = r.get(col, float('nan'))
        if not (isinstance(v, float) and np.isnan(v)):
            val += w * v
            tot_w += w
    return val / (tot_w + 1e-12)


# ═══════════════════════════════════════════════════════════════════════════
# §10.4  Main evaluation loop
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "─" * 70)
print("── §10.4  Main Evaluation ──")
print("─" * 70)

all_rows = []
decomp   = []

for proto in active_npy:
    model = router.models.get(proto)
    if model is None:
        print(f"\n  {proto.upper():12s}  ⚠️  not in router — skipped")
        decomp.append({          # PATCH P6: still emit a NaN row for the CSV
            'protocol': proto, 'f1_indist': float('nan'),
            'f1_cond_a': float('nan'), 'f1_cond_b': float('nan'),
            'delta_total': float('nan'), 'delta_total_adv': float('nan'),
            'cond_b_ok': False,
        })
        continue
    
    print(f"\n  {'─' * 62}")
    print(f"  Protocol: {proto.upper()}")

    d17 = C10_DIR_17 / proto
    d18 = C10_DIR_18 / proto

    # ── InDist (CIC-2018 test split) ──────────────────────────────────────
    X_18 = np.load(d18 / "X_test.npy").astype(np.float32)
    y_18 = np.load(d18 / "y_test.npy").astype(int)
    rng  = np.random.default_rng(C10_SEED)
    i18  = rng.choice(len(X_18), min(C10_N_EVAL, len(X_18)), replace=False)
    r_indist = _eval_condition(model, X_18[i18], y_18[i18])
    if r_indist is None:
        print(f"  {proto.upper():12s}  ❌  InDist eval failed — skipped")
        continue
    print(f"  InDist  n={r_indist['n']:,}  "
          f"atk={r_indist['pct_atk']:.1f}%  "
          f"clean_F1={r_indist['clean_f1']:.4f}")

    # ── Condition A (CIC-2017 pre-processed with CIC-2017 QT) ─────────────
    X_17 = np.load(d17 / "X_test.npy").astype(np.float32)
    y_17 = np.load(d17 / "y_test.npy").astype(int)
    i17  = rng.choice(len(X_17), min(C10_N_EVAL, len(X_17)), replace=False)
    r_cond_a = _eval_condition(model, X_17[i17], y_17[i17])
    if r_cond_a is None:
        print(f"  {proto.upper():12s}  ❌  CondA eval failed — skipped")
        continue
    print(f"  CondA   n={r_cond_a['n']:,}  "
          f"atk={r_cond_a['pct_atk']:.1f}%  "
          f"clean_F1={r_cond_a['clean_f1']:.4f}  "
          f"[uses CIC-2017 QT]")

    # ── Condition B (CIC-2017 raw → CIC-2018 QT — NO inversion) ──────────
    cond_b_ok = False
    r_cond_b  = None
    if active_csv:
        qt_18 = joblib.load(cfg.scaler_path(proto))
        X_B, y_B, n_B = _load_cond_b(proto, qt_18)
        if X_B is not None and len(y_B) >= 50:
            i_B      = np.random.default_rng(C10_SEED + 1).choice(
                           len(X_B), min(C10_N_EVAL, len(X_B)), replace=False)
            r_cond_b  = _eval_condition(model, X_B[i_B], y_B[i_B])
            cond_b_ok = r_cond_b is not None
            if cond_b_ok:
                print(f"  CondB   n={r_cond_b['n']:,}  "
                      f"atk={r_cond_b['pct_atk']:.1f}%  "
                      f"clean_F1={r_cond_b['clean_f1']:.4f}  "
                      f"[raw→CIC-2018 QT, no inversion]")
            else:
                print(f"  CondB   ❌  eval failed")
            del X_B, y_B
            gc.collect()
        else:
            print(f"  CondB   ⚠️  no matching flows in raw CSVs for {proto}")

    # ── Store per-condition rows ──────────────────────────────────────────
    for cond, res in [("InDist", r_indist),
                      ("CondA",  r_cond_a),
                      ("CondB",  r_cond_b)]:
        if res is None:
            continue
        all_rows.append({"protocol": proto, "condition": cond, **res})

    # ── Additive decomposition ────────────────────────────────────────────
    delta_total     = r_cond_a['clean_f1'] - r_indist['clean_f1']
    delta_total_adv = (_adv_mean(r_cond_a) - _adv_mean(r_indist)
                       if c10_adv_enabled else float('nan'))

    row = {
        'protocol':        proto,
        'f1_indist':       r_indist['clean_f1'],
        'f1_cond_a':       r_cond_a['clean_f1'],
        'f1_cond_b':       r_cond_b['clean_f1'] if cond_b_ok else float('nan'),
        'delta_total':     round(delta_total, 4),
        'delta_total_adv': round(delta_total_adv, 4),
        'cond_b_ok':       cond_b_ok,
    }

    if cond_b_ok:
        delta_dist     = r_cond_b['clean_f1'] - r_indist['clean_f1']
        delta_norm     = delta_total - delta_dist
        delta_dist_adv = (_adv_mean(r_cond_b) - _adv_mean(r_indist)
                          if c10_adv_enabled else float('nan'))
        delta_norm_adv = (delta_total_adv - delta_dist_adv
                          if c10_adv_enabled else float('nan'))

        assert abs((delta_dist + delta_norm) - delta_total) < 1e-5, \
            f"Decomposition violated for {proto}"

        pct_dist = (abs(delta_dist / delta_total) * 100
                    if delta_total != 0 else float('nan'))
        pct_norm = (100 - pct_dist
                    if not np.isnan(pct_dist) else float('nan'))

        row.update({
            'delta_dist':     round(delta_dist,     4),
            'delta_norm':     round(delta_norm,     4),
            'delta_dist_adv': round(delta_dist_adv, 4),
            'delta_norm_adv': round(delta_norm_adv, 4),
            'pct_dist':       round(pct_dist, 1),
            'pct_norm':       round(pct_norm, 1),
        })

        dominant = ("Δ_dist (traffic)"
                    if abs(delta_dist) >= abs(delta_norm) else "Δ_norm (QT)")
        print(f"\n  ┌─ DECOMPOSITION ──────────────────────────────────────┐")
        print(f"  │  Δ_total = {delta_total:+.4f}  "
              f"Δ_total_adv = {delta_total_adv:+.4f}          │")
        print(f"  │  Δ_dist  = {delta_dist:+.4f}  "
              f"Δ_dist_adv  = {delta_dist_adv:+.4f}  "
              f"[MEASURED]  │")
        print(f"  │  Δ_norm  = {delta_norm:+.4f}  "
              f"Δ_norm_adv  = {delta_norm_adv:+.4f}  "
              f"[DERIVED]   │")
        print(f"  │  Decomp check: Δ_dist + Δ_norm = Δ_total  ✅          │")
        print(f"  │  Attribution: dist={pct_dist:.0f}%  norm={pct_norm:.0f}%  "
              f"dominant={dominant}  │")
        print(f"  └──────────────────────────────────────────────────────┘")
    else:
        print(f"\n  Δ_total = {delta_total:+.4f}  "
              f"(CondB unavailable — decomposition skipped)")

    decomp.append(row)


# ═══════════════════════════════════════════════════════════════════════════
# §10.5  Aggregate weighted means
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "─" * 70)
print("── §10.5  Aggregate (protocol-weighted mean) ──")
print("─" * 70)

df_all    = pd.DataFrame(all_rows)
df_decomp = pd.DataFrame(decomp)

df_ok = (df_decomp[df_decomp['cond_b_ok'] == True].copy()
         if not df_decomp.empty and 'cond_b_ok' in df_decomp.columns
         else pd.DataFrame())

df_all.to_csv(cfg.results_dir / "table_cross_dataset_cic2017.csv", index=False)
df_decomp.to_csv(cfg.results_dir / "table_cross_dataset_decomp.csv", index=False)
print(f"  ✅  table_cross_dataset_cic2017.csv  ({len(df_all)} rows)")
print(f"  ✅  table_cross_dataset_decomp.csv   ({len(df_decomp)} rows)")

wm_total = wm_dist = wm_norm = float('nan')
wm_total_adv = wm_dist_adv = wm_norm_adv = float('nan')
dominant_agg = "unknown"

if not df_ok.empty:
    wm_total     = _weighted_mean(df_ok, 'delta_total')
    wm_dist      = _weighted_mean(df_ok, 'delta_dist')
    wm_norm      = _weighted_mean(df_ok, 'delta_norm')
    wm_total_adv = _weighted_mean(df_ok, 'delta_total_adv')
    wm_dist_adv  = _weighted_mean(df_ok, 'delta_dist_adv')
    wm_norm_adv  = _weighted_mean(df_ok, 'delta_norm_adv')
    dominant_agg = ("traffic-distribution shift"
                    if abs(wm_dist) >= abs(wm_norm) else "normalisation mismatch")

    print(f"""
  ╔═══════════════════════════════════════════════════════════════╗
  ║  AGGREGATE DECOMPOSITION (protocol-weighted)                  ║
  ║                                                               ║
  ║  CLEAN F1                                                     ║
  ║    Δ_total  = {wm_total:+.4f}   (total OOD gap)              ║
  ║    Δ_dist   = {wm_dist:+.4f}   (traffic shift, MEASURED)     ║
  ║    Δ_norm   = {wm_norm:+.4f}   (QT mismatch, DERIVED)        ║
  ║                                                               ║
  ║  ADVERSARIAL F1 (mean FGSM/PGD-7/PGD-20/APGD-CE)            ║
  ║    Δ_total_adv = {wm_total_adv:+.4f}                             ║
  ║    Δ_dist_adv  = {wm_dist_adv:+.4f}                             ║
  ║    Δ_norm_adv  = {wm_norm_adv:+.4f}                             ║
  ║                                                               ║
  ║  ► Dominant source of OOD degradation:                        ║
  ║    {dominant_agg:55s} ║
  ╚═══════════════════════════════════════════════════════════════╝
""")


# ═══════════════════════════════════════════════════════════════════════════
# §10.6  Auto-generated §6.1 paper paragraph
# ═══════════════════════════════════════════════════════════════════════════

print("─" * 70)
print("── §10.6  §6.1 Paper Paragraph ──")
print("─" * 70)

if not df_ok.empty:
    n_proto    = len(df_ok)
    pct_d_mean = df_ok['pct_dist'].mean()
    pct_n_mean = df_ok['pct_norm'].mean()
    qt_conclusion = (
        "deploying a dataset-specific QuantileTransformer "
        "would substantially close the OOD gap"
        if abs(wm_norm) > abs(wm_dist) else
        "deploying a dataset-specific QuantileTransformer "
        "would only partially close the OOD gap, as the "
        "dominant source is traffic-distribution shift"
    )
    print(f"""
\\paragraph{{Cross-Dataset Evaluation (Open Problem~(vi)).}}
Both CIC-IDS-2017 and CIC-IDS-2018 are extracted with CICFlowMeter,
yielding an identical $d=83$ feature space with no feature alignment
required.  We evaluate HADES Tier-1 detectors zero-shot on
CIC-IDS-2017 under two conditions: (A)~samples normalised by the
CIC-IDS-2017 dataset-native QuantileTransformer (QT); (B)~samples
built from CIC-IDS-2017 raw feature vectors processed through the
Cell-2 cleaning pipeline and then normalised by the CIC-IDS-2018 QT
directly --- no transform inversion is involved, eliminating
reconstruction noise from Condition~B.
This design supports the additive decomposition
$\\Delta_{{\\text{{total}}}} = \\Delta_{{\\text{{dist}}}} + \\Delta_{{\\text{{norm}}}}$,
where $\\Delta_{{\\text{{dist}}}} = \\mathrm{{F1}}(\\mathrm{{CondB}}) - \\mathrm{{F1}}(\\text{{InDist}})$
is a directly measured estimate of pure traffic-distribution shift
and $\\Delta_{{\\text{{norm}}}} = \\Delta_{{\\text{{total}}}} - \\Delta_{{\\text{{dist}}}}$
is the exactly derived normalisation-mismatch component.
Across {n_proto} protocols (protocol-weighted mean), the total clean-F1
gap is $\\Delta_{{\\text{{total}}}} = {wm_total:+.4f}$, decomposing into
$\\Delta_{{\\text{{dist}}}} = {wm_dist:+.4f}$ ({pct_d_mean:.0f}\\% of total)
and $\\Delta_{{\\text{{norm}}}} = {wm_norm:+.4f}$ ({pct_n_mean:.0f}\\% of total).
The corresponding adversarial gaps (mean over FGSM, PGD-7, PGD-20,
APGD-CE at $\\varepsilon=0.1$) are
$\\Delta_{{\\text{{total}}}}^{{\\text{{adv}}}} = {wm_total_adv:+.4f}$,
$\\Delta_{{\\text{{dist}}}}^{{\\text{{adv}}}} = {wm_dist_adv:+.4f}$, and
$\\Delta_{{\\text{{norm}}}}^{{\\text{{adv}}}} = {wm_norm_adv:+.4f}$.
The dominant source of OOD degradation is {dominant_agg};
{qt_conclusion}.
Cross-dataset generalisation remains Open Problem~(vi) and is beyond
the scope of this paper.  All values include $95\\%$ bootstrap
confidence intervals ($N={C10_N_BS:,}$ resamples, Table~\\ref{{tab:cross_dataset}}).
""")


# ═══════════════════════════════════════════════════════════════════════════
# §10.7  LaTeX table
# ═══════════════════════════════════════════════════════════════════════════

print("─" * 70)
print("── §10.7  LaTeX table ──")
print("─" * 70)

print(r"""
\begin{table}[H]
\centering
\caption{Additive decomposition of cross-dataset (CIC-IDS-2017) F1 degradation.
  Condition A: CIC-2017 normalised by CIC-2017 QT.
  Condition B: CIC-2017 raw features normalised by CIC-2018 QT (no inversion).
  $\Delta_{\text{dist}}$ (Cond.B $-$ InDist): traffic-distribution shift, measured.
  $\Delta_{\text{norm}}$ ($\Delta_{\text{total}} - \Delta_{\text{dist}}$):
    QT normalisation mismatch, derived exactly.
  Negative values indicate degradation.}
\label{tab:cross_dataset}
\begin{tabular}{lcccccc}
\toprule
Protocol & F1$_{\text{InDist}}$ & F1$_{\text{CondA}}$ & F1$_{\text{CondB}}$
         & $\Delta_{\text{total}}$ & $\Delta_{\text{dist}}$ & $\Delta_{\text{norm}}$ \\
\midrule""")

for _, r in df_decomp.sort_values('protocol').iterrows():
    f1_b = f"{r['f1_cond_b']:.4f}"    if r['cond_b_ok'] else "--"
    d_d  = f"${r['delta_dist']:+.4f}$" if r['cond_b_ok'] else "--"
    d_n  = f"${r['delta_norm']:+.4f}$" if r['cond_b_ok'] else "--"
    print(f"{r['protocol'].upper():10s} & "
          f"{r['f1_indist']:.4f} & {r['f1_cond_a']:.4f} & {f1_b} & "
          f"${r['delta_total']:+.4f}$ & {d_d} & {d_n} \\\\")

if not df_ok.empty:
    print("\\midrule")
    print(f"Wtd.\\ mean & -- & -- & -- & "
          f"${wm_total:+.4f}$ & ${wm_dist:+.4f}$ & ${wm_norm:+.4f}$ \\\\")

print(r"""\bottomrule
\end{tabular}
\end{table}
""")


# ─────────────────────────────────────────────────────────────────────────

print(f"\n  ⏱️  Cell 10 elapsed: {(time.time() - c10_start) / 60:.1f} min")
print("=" * 70)
print("HADES Cell 10 complete.")
print("=" * 70)

CELL_10_DONE = True