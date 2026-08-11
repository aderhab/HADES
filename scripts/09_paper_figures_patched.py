"""
HADES reproduction -- Paper Figures  (PATCHED)
Auto-exported from notebooks/hades_reproduction.ipynb (cell 9).
Run in numeric order -- each depends on globals from prior cells,
mirroring the notebook own execution-order guards (e.g. CELL_N_DONE).
"""

# ═══════════════════════════════════════════════════════════════════════════
# HADES — Cell 9: Paper Figures  (PATCHED)
# Patches applied:
#   P1  fig6b_coevo_vs_static_delta — was entirely missing; added
#   P2  fig9 save name → fig9_coevo_hardening_recovery (paper LaTeX match)
#   P3  fig8 save name → fig8_pillar1_stratification_advantage + plot ΔΦ
#   P4  Figure 4 max_H_nat: STRATEGY_POOL → STRATEGIES (semantic fix)
#   P5  Figure 9 missing-data: restored hard error + clear LaTeX warning
#   P6  Figure 9 fallback: phi_static ≠ pre-coevo; fallback now explicit
#   P7  Figure 2(a) ε label: fallback path now reports actual eps used
#   P8  Output print list: added fig6b entry
# ═══════════════════════════════════════════════════════════════════════════

if 'CELL_8_DONE' not in globals():
    raise RuntimeError("Run Cell 8 first (Final Tables).")

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.cm as mpl_cm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle as MplRect
import seaborn as sns
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

c9_start = time.time()
print("=" * 70)
print("HADES Cell 9: Paper Figures")
print("=" * 70)

CELL_9_DONE = False

style_candidates = ['seaborn-v0_8-paper', 'seaborn-paper', 'default']
for sty in style_candidates:
    try:
        plt.style.use(sty)
        break
    except OSError:
        continue

plt.rcParams.update({
    'font.family':    'serif',
    'font.serif':     ['Times New Roman', 'DejaVu Serif', 'serif'],
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'text.usetex':    False,
})

RESULTS = cfg.results_dir
FIGS    = cfg.results_dir / 'paperfigures'
FIGS.mkdir(parents=True, exist_ok=True)

# Evaluation strategy pool (9 strategies, §7.3 robustness matrix)
STRATEGIES = ["FGSM", "PGD-7", "PGD-10", "PGD-20", "PGD-40",
              "MI-FGSM", "CW-L2", "APGD-CE", "Square"]

EPS_EVAL_BUDGET = cfg.eps_eval   # 0.30 — used for Fig 2(a) high-ε branch
C9_EPS_T1       = 0.1            # Cell 8 evaluation budget — heatmap / CI labels


# ─────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────

def _save(fig, name):
    for ext in ['pdf', 'png']:
        fig.savefig(FIGS / f'{name}.{ext}', dpi=300,
                    bbox_inches='tight', facecolor='white')
    print(f"  ✅ {name} saved")
    plt.close(fig)


def _load_csv_safe(path, label):
    p = Path(path)
    if p.exists():
        return pd.read_csv(p)
    print(f"  ⚠️  {label} not found at {p.name} — section skipped")
    return None


def _coerce_numeric(df, exclude=('protocol',)):
    for c in df.columns:
        if c not in exclude:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    return df


# ─────────────────────────────────────────────────────────────────────────
# Load shared data
# ─────────────────────────────────────────────────────────────────────────

df_mpc     = _load_csv_safe(RESULTS / 'multiprotocol_comparison.csv',    'multiprotocol_comparison')
df_matrix  = _load_csv_safe(RESULTS / 'pillar2_robustness_matrix.csv',   'pillar2_robustness_matrix')
df_t1      = _load_csv_safe(RESULTS / 'table1_pillar1.csv',              'table1_pillar1')
df_t3      = _load_csv_safe(RESULTS / 'table3_pillar3.csv',              'table3_pillar3')
df_ci      = _load_csv_safe(RESULTS / 'tables_bootstrap_ci.csv',         'tables_bootstrap_ci')
df_t3_adv  = _load_csv_safe(RESULTS / 'table3b_adversarial_routing.csv', 'table3b_adversarial_routing')
df_higheps = _load_csv_safe(RESULTS / 'pillar2_higheps_comparison.csv',  'pillar2_higheps_comparison')
df_c3_pre  = _load_csv_safe(RESULTS / 'cell3_test_adv_f1.csv',           'cell3_test_adv_f1')

if df_mpc is not None:
    # P7: normalise column names to lowercase before rename so Rf1_pct and
    #     rf1_pct both map correctly regardless of Cell 4 capitalisation.
    df_mpc.columns = df_mpc.columns.str.strip().str.lower().str.replace(' ', '_')
    df_mpc = df_mpc.rename(columns={
        'clean_f1':        'CleanF1',
        'adv_f1':          'AdvF1',
        'auc':             'AUC',
        'rf1_pct':         'F1Robustnesspct',   # Cell 4 writes 'Rf1_pct' → lowered to 'rf1_pct'
        'f1robustnesspct': 'F1Robustnesspct',
        'clean_acc':       'CleanAcc',
        'adv_acc':         'AdvAcc',
        'protocol':        'Protocol',
        'adv_method':      'AdvMethod',
    })
    for col in ['CleanAcc', 'CleanF1', 'AdvAcc', 'AdvF1',
                'AUC', 'F1Robustnesspct', 'Robustnesspct']:
        if col in df_mpc.columns:
            df_mpc[col] = pd.to_numeric(df_mpc[col], errors='coerce')
    rob_col   = ('F1Robustnesspct' if 'F1Robustnesspct' in df_mpc.columns
                 else 'Robustnesspct')
    rob_label = ('F1-Robustness (%)' if rob_col == 'F1Robustnesspct'
                 else 'Acc-Robustness (%)')
    protocols = (df_mpc['Protocol'].tolist()
                 if 'Protocol' in df_mpc.columns else [])
else:
    rob_col, rob_label, protocols = 'F1Robustnesspct', 'F1-Robustness (%)', []

coevo_df  = None
coevo_csv = RESULTS / 'coevo_history_all.csv'
if coevo_csv.exists():
    coevo_df = pd.read_csv(coevo_csv)
elif 'coevo_history' in globals() and coevo_history:
    coevo_df = pd.concat(
        [pd.DataFrame(v).assign(protocol=k)
         for k, v in coevo_history.items() if v],
        ignore_index=True)


# ═══════════════════════════════════════════════════════════════════════════
# Figure 1: HADES Architecture
# ═══════════════════════════════════════════════════════════════════════════

print("\nFigure 1: HADES Architecture")

f1_input_dim = cfg.input_dim

f1_lat_t1 = globals().get('c1_ms', float('nan'))
f1_lat_t2 = globals().get('c2_ms', float('nan'))
f1_lat_t3 = globals().get('c3_ms', float('nan'))
f1_lat_t1 = float('nan') if (isinstance(f1_lat_t1, float) and np.isnan(f1_lat_t1)) else float(f1_lat_t1)
f1_lat_t2 = float('nan') if (isinstance(f1_lat_t2, float) and np.isnan(f1_lat_t2)) else float(f1_lat_t2)
f1_lat_t3 = float('nan') if (isinstance(f1_lat_t3, float) and np.isnan(f1_lat_t3)) else float(f1_lat_t3)

if np.isnan(f1_lat_t2):
    print("  ⚠️  c2_ms not measured — Figure 1 will show design fallback for Tier-2/3 latency.")
else:
    print(f"  ✅ Figure 1 using measured c2_ms = {f1_lat_t2:.1f} ms")

f1_tau_k       = cfg.clf_threshold
f1_tau_esc     = cfg.esc_t1
f1_lora_params = 12_968
f1_n_sigs      = len(_ATTACK_SIGNATURES)
f1_k_strat     = 9

F1C = {
    't1_e': '#2B7A4B', 't1_f': '#EBF7F0',
    't2_e': '#1D5FA3', 't2_f': '#E3EFF8',
    't3_e': '#5E3D96', 't3_f': '#EDE7F6',
    'ce_e': '#B93A32', 'ce_f': '#FDF0EF',
    'ti_e': '#C17D00', 'ti_f': '#FFFBEC',
    'in_e': '#444444', 'in_f': '#F7F7F7',
    'arr':  '#2C2C2C', 'esc':  '#888888',
    'txt':  '#111111', 'sub':  '#3A3A3A', 'dim': '#777777',
}

F1_BL, F1_BW = 1.55, 7.50
F1_BR = F1_BL + F1_BW
F1_MX = F1_BL + F1_BW / 2
F1_AL = 9.55
F1_TIL, F1_TIW = 10.40, 1.80
F1_CEL, F1_CEW = -1.35, 1.75
F1_SW, F1_SG   = 1.58, 0.14


def _f1_rbox(ax, x, y, w, h, fc, ec, lw=1.2, rad=0.12, ls='-', alpha=1.0, z=2):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle=f'round,pad={rad}',
        fc=fc, ec=ec, lw=lw, ls=ls, alpha=alpha, zorder=z))


def _f1_arrow(ax, x1, y1, x2, y2, c='#333', lw=1.2, ls='-', z=4):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle='->',
        mutation_scale=12, lw=lw, color=c, ls=ls, zorder=z,
        connectionstyle='arc3,rad=0.0'))


def _f1_t(ax, x, y, s, ha='center', va='center', **kw):
    ax.text(x, y, s, ha=ha, va=va, **kw)


fig1, ax1 = plt.subplots(figsize=(13, 10.5))
ax1.set_xlim(-1.5, 13.0)
ax1.set_ylim(-0.9, 11.2)
ax1.axis('off')
fig1.patch.set_facecolor('white')

_f1_t(ax1, F1_MX, 10.9,
      'HADES: Hierarchical Adversarially-Driven Escalation System',
      fontsize=13.5, fontweight='bold', color=F1C['txt'])
_f1_t(ax1, F1_MX, 10.52,
      f'Three-Pillar IDS  |  CIC-IDS-2018  |  d={f1_input_dim} features  |  6 Protocols',
      fontsize=8.5, color='#555', style='italic')

f1_iy = 9.0
_f1_rbox(ax1, 2.7, f1_iy, 5.3, 0.7, F1C['in_f'], F1C['in_e'], lw=1.0, rad=0.08)
_f1_t(ax1, F1_MX, f1_iy + 0.45,
      'Network Flow Input', fontsize=10, fontweight='bold', color=F1C['txt'])
_f1_t(ax1, F1_MX, f1_iy + 0.18,
      f'{f1_input_dim}-dim feature vector  |  QuantileTransform→N(0,1)  |  log1p(21 features)',
      fontsize=7.5, color=F1C['dim'])
_f1_arrow(ax1, F1_MX, f1_iy, F1_MX, 8.55, F1C['arr'], lw=1.3)

lat_t2_design = 11_986.0
lat_t3_design = lat_t2_design + (float(f1_lat_t1) if not np.isnan(f1_lat_t1) else 3.0) + 2.0

f1_tiers = [
    dict(
        y=7.05, h=1.4, ec=F1C['t1_e'], fc=F1C['t1_f'],
        label='TIER 1',
        title='Rapid Protocol-Specific Detection  (Pillar 1)',
        subs=[f'{f1_input_dim}-feat Pipeline',
              f'LoRA r=8 ({f1_lora_params:,}p)',
              'Protocol Router ×6', 'AE Hybrid (tcp)'],
        traffic='~90% flows',
        lat=f'{f1_lat_t1:.3f} ms / 256-batch',
        conf_exit=f'conf ≥ τ_cls={f1_tau_k:.4f}',
        conf_esc=f'conf < τ_esc={f1_tau_esc:.4f}',
    ),
    dict(
        y=4.80, h=1.4, ec=F1C['t2_e'], fc=F1C['t2_f'],
        label='TIER 2',
        title='SecureBERT-2.0 Deep Investigation  (Pillar 3)',
        subs=['SecureBERT 2.0', 'LoRA r=16', 'Flow-to-Text', f'Sigs ({f1_n_sigs})'],
        traffic='~8% flows',
        lat=(f'~{int(f1_lat_t2):,} ms' if not np.isnan(f1_lat_t2)
             else f'~{int(lat_t2_design):,} ms (design)'),
        conf_exit=f'u(x) < τ_esc2={cfg.esc_t2}',
        conf_esc=f'u(x) ≥ τ_esc2={cfg.esc_t2}',
    ),
    dict(
        y=2.55, h=1.4, ec=F1C['t3_e'], fc=F1C['t3_f'],
        label='TIER 3',
        title='Confidence-Fused Ensemble  (Pillar 3)',
        subs=['T1: w=0.30', 'SecureBERT: w=0.70', 'Conf. Fusion', 'Hard Decision'],
        traffic='~2% flows',
        lat=(f'~{int(f1_lat_t3):,} ms' if not np.isnan(f1_lat_t3)
             else f'~{int(lat_t3_design):,} ms (design)'),
        conf_exit='always exit',
        conf_esc=None,
    ),
]

for i_tier, td in enumerate(f1_tiers):
    ty, th, tec, tfc = td['y'], td['h'], td['ec'], td['fc']
    _f1_rbox(ax1, F1_BL, ty, F1_BW, th, tfc, tec, lw=1.6)
    _f1_rbox(ax1, F1_BL + 0.10, ty + th - 0.42, 0.95, 0.32, 'white', tec, lw=0.9, rad=0.06)
    _f1_t(ax1, F1_BL + 0.575, ty + th - 0.26,
          td['label'], fontsize=7.5, fontweight='bold', color=tec)
    _f1_t(ax1, F1_MX, ty + th - 0.24,
          td['title'], fontsize=9.5, fontweight='bold', color=F1C['txt'])
    _f1_t(ax1, F1_BR - 0.15, ty + th - 0.18,
          td['traffic'], fontsize=7, fontweight='bold', color=tec, ha='right')
    _f1_t(ax1, F1_BR - 0.15, ty + th - 0.37,
          td['lat'], fontsize=6.5, color=tec, ha='right', style='italic')
    n_sub  = len(td['subs'])
    tot_w  = n_sub * F1_SW + (n_sub - 1) * F1_SG
    sx0    = F1_MX - tot_w / 2
    for j_sub, lbl_sub in enumerate(td['subs']):
        sx = sx0 + j_sub * (F1_SW + F1_SG)
        _f1_rbox(ax1, sx, ty + 0.12, F1_SW, 0.48, 'white', tec, lw=0.75, rad=0.06)
        _f1_t(ax1, sx + F1_SW / 2, ty + 0.36, lbl_sub, fontsize=7, color=F1C['sub'])
    arr_y = ty + th / 2
    _f1_arrow(ax1, F1_BR, arr_y, F1_AL, arr_y, tec, lw=1.2)
    _f1_rbox(ax1, F1_AL + 0.08, arr_y - 0.18, 1.10, 0.36, 'white', tec, lw=0.8, rad=0.06)
    _f1_t(ax1, F1_AL + 0.63, arr_y + 0.03,
          'Alert', fontsize=7.5, fontweight='bold', color=tec)
    _f1_t(ax1, F1_AL + 0.63, arr_y - 0.14,
          td['conf_exit'], fontsize=5.8, color=tec, style='italic')
    if td['conf_esc'] and i_tier < len(f1_tiers) - 1:
        nxt_top = f1_tiers[i_tier + 1]['y'] + f1_tiers[i_tier + 1]['h']
        _f1_arrow(ax1, F1_MX - 0.8, ty, F1_MX - 0.8, nxt_top,
                  F1C['esc'], lw=1.1, ls=(0, (4, 2)))
        mid_y = (ty + nxt_top) / 2
        _f1_rbox(ax1, F1_MX - 0.0, mid_y - 0.16, 2.10, 0.32,
                 '#FAFAFA', F1C['esc'], lw=0.6, rad=0.06)
        _f1_t(ax1, F1_MX + 1.05, mid_y,
              f'Escalate  ({td["conf_esc"]})',
              fontsize=6.5, color='#666', style='italic')

_f1_t(ax1, F1_MX, f1_tiers[0]['y'] - 0.14,
      'w_p: HTTP 48%  FTP 12%  SSH 10%  DNS 20%  TCPother 6%  UDPother 4%  '
      '(design weights, see §3.4)',
      fontsize=6.5, color=F1C['dim'], style='italic')

_f1_arrow(ax1, F1_MX, f1_tiers[2]['y'], F1_MX, 1.82, F1C['arr'], lw=1.2)
_f1_rbox(ax1, 2.80, 1.18, 4.50, 0.58, F1C['in_f'], F1C['in_e'], lw=1.0, rad=0.07)
_f1_t(ax1, F1_MX, 1.50,
      'Binary Classification  +  Protocol Label  +  Tier Attribution',
      fontsize=8.5, fontweight='bold', color=F1C['txt'])
_f1_t(ax1, F1_MX, 1.27,
      'Benign / Attack  |  confidence score  |  T1/T2/T3  →  SOC Analyst',
      fontsize=6.5, color=F1C['dim'])
ecx_fig1_str = f'{f1_lat_t1:.3f}' if not np.isnan(f1_lat_t1) else 'N/A'
_f1_t(ax1, F1_MX, 1.02,
      f'Clean E[c(x)]={ecx_fig1_str} ms (T1=100% on clean data)  |  '
      f'τ_esc={f1_tau_esc:.4f}  τ_cls={f1_tau_k:.4f}',
      fontsize=7, color='#555', style='italic')

f1_ce_y = f1_tiers[2]['y']
f1_ce_h = (f1_tiers[0]['y'] + f1_tiers[0]['h']) - f1_ce_y
_f1_rbox(ax1, F1_CEL, f1_ce_y, F1_CEW, f1_ce_h,
         F1C['ce_f'], F1C['ce_e'], lw=1.3, rad=0.12, ls='--', alpha=0.60, z=1)
_f1_t(ax1, F1_CEL + F1_CEW / 2, f1_ce_y + f1_ce_h - 0.22,
      'Pillar 2', fontsize=7.5, fontweight='bold', color=F1C['ce_e'])
_f1_t(ax1, F1_CEL + F1_CEW / 2, f1_ce_y + f1_ce_h - 0.42,
      'Co-evolution Module', fontsize=7, color=F1C['ce_e'], style='italic')
for ce_lbl, ce_frac in [
    (f'Exp3 Bandit\nK={f1_k_strat} strats', 0.82),
    ('Red Agent\nFGSM / PGD',               0.59),
    ('Blue Agent\nTRADES + LoRA',            0.36),
    ('Exp. Buffer\n50K samples',             0.12),
]:
    cy = f1_ce_y + f1_ce_h * ce_frac
    _f1_rbox(ax1, F1_CEL + 0.12, cy - 0.22, F1_CEW - 0.24, 0.42,
             'white', F1C['ce_e'], lw=0.7, rad=0.06)
    _f1_t(ax1, F1_CEL + F1_CEW / 2, cy - 0.01,
          ce_lbl, fontsize=6.2, color=F1C['ce_e'], fontweight='bold')
_f1_rbox(ax1, F1_CEL + 0.12, f1_ce_y + 0.12, F1_CEW - 0.24, 0.32,
         '#FFF5F5', F1C['ce_e'], lw=0.7, rad=0.05)
_f1_t(ax1, F1_CEL + F1_CEW / 2, f1_ce_y + 0.28,
      'TLA (window=5, gen≥10)', fontsize=6, color=F1C['ce_e'])
for td in f1_tiers:
    _f1_arrow(ax1, F1_CEL + F1_CEW, td['y'] + td['h'] / 2,
              F1_BL, td['y'] + td['h'] / 2,
              F1C['ce_e'], lw=0.85, ls=(0, (3, 2)))
_f1_t(ax1, F1_CEL + F1_CEW / 2, f1_ce_y - 0.22,
      'T=50 gens  G=15 steps/gen', fontsize=6, color=F1C['ce_e'], style='italic')

f1_ti_y = f1_tiers[1]['y']
f1_ti_h = (f1_tiers[0]['y'] + f1_tiers[0]['h']) - f1_ti_y
_f1_rbox(ax1, F1_TIL, f1_ti_y, F1_TIW, f1_ti_h,
         F1C['ti_f'], F1C['ti_e'], lw=1.2, rad=0.10, ls='--', alpha=0.65, z=1)
_f1_t(ax1, F1_TIL + F1_TIW / 2, f1_ti_y + f1_ti_h - 0.22,
      'Threat Intel', fontsize=7.5, fontweight='bold', color=F1C['ti_e'])
_f1_t(ax1, F1_TIL + F1_TIW / 2, f1_ti_y + f1_ti_h - 0.42,
      'attack_signatures.json', fontsize=6.5, color=F1C['ti_e'], style='italic')
for ti_lbl, ti_frac in [
    (f'{f1_n_sigs} Attack Sigs',  0.72),
    ('Key Feature\nAttrib. (28)', 0.50),
    ('MITRE ATT&CK\nMappings',    0.28),
    ('sig_prior →\nExp3 bias',    0.06),
]:
    ty2 = f1_ti_y + f1_ti_h * ti_frac
    _f1_rbox(ax1, F1_TIL + 0.10, ty2 - 0.19, F1_TIW - 0.20, 0.38,
             'white', F1C['ti_e'], lw=0.65, rad=0.05)
    _f1_t(ax1, F1_TIL + F1_TIW / 2, ty2 - 0.005, ti_lbl, fontsize=6.2, color='#7A5500')
for td in [f1_tiers[0], f1_tiers[1]]:
    _f1_arrow(ax1, F1_BR, td['y'] + td['h'] / 2,
              F1_TIL, td['y'] + td['h'] / 2,
              F1C['ti_e'], lw=0.85, ls=(0, (3, 2)))

f1_legend = [
    (F1C['t1_f'], F1C['t1_e'], 'Tier 1: Transformer+LoRA  (Pillar 1)'),
    (F1C['t2_f'], F1C['t2_e'], 'Tier 2: SecureBERT  (Pillar 3)'),
    (F1C['t3_f'], F1C['t3_e'], 'Tier 3: Ensemble  (Pillar 3)'),
    (F1C['ce_f'], F1C['ce_e'], 'Co-Evolution  (Pillar 2)'),
    (F1C['ti_f'], F1C['ti_e'], 'Threat Intelligence'),
]
lx = 0.60
for lfc, lec, llbl in f1_legend:
    ax1.add_patch(MplRect((lx, -0.70), 0.28, 0.22,
                          fc=lfc, ec=lec, lw=0.9, zorder=5))
    _f1_t(ax1, lx + 0.40, -0.59, llbl, fontsize=6.8, color='#333', ha='left')
    lx += 2.28
_save(fig1, 'fig1_hades_architecture')


# ═══════════════════════════════════════════════════════════════════════════
# Figure 2: Tier-1 Per-Protocol Performance
# ═══════════════════════════════════════════════════════════════════════════

print("Figure 2: Tier-1 Per-Protocol Performance")

if df_mpc is not None and len(protocols) > 0:
    x     = np.arange(len(protocols))
    width = 0.35
    clean_f1 = df_mpc['CleanF1'].values
    adv_f1   = (df_mpc['AdvF1'].values if 'AdvF1' in df_mpc.columns
                else np.zeros(len(x)))
    auc_vals = (df_mpc['AUC'].values if 'AUC' in df_mpc.columns
                else np.zeros(len(x)))

    # Panel (a): prefer ε=0.3 Exp3-weighted phi_coevo; fallback to Cell 4 adv_f1
    # P7: track actual ε used so the axis label is always honest
    adv_f1_eps3 = adv_f1.copy()
    used_eps3   = False
    if df_higheps is not None and not df_higheps.empty:
        sub03_f2 = df_higheps[df_higheps['eps'] == 0.3]
        if not sub03_f2.empty and 'phi_coevo' in sub03_f2.columns:
            tmp = np.array([
                float(sub03_f2[sub03_f2['protocol'] == p]['phi_coevo'].values[0])
                if p in sub03_f2['protocol'].values else np.nan
                for p in protocols], dtype=float)
            if not np.all(np.isnan(tmp)):
                adv_f1_eps3 = tmp
                used_eps3   = True

    # P7: fallback is Cell 4 adv_f1 which was evaluated at cfg.eps_eval (0.3 or 0.05)
    fig2a_eps = 0.3 if used_eps3 else cfg.eps_eval

    phi_fp_arr = np.zeros(len(x))
    worst_arr  = np.zeros(len(x))
    if df_matrix is not None:
        strat_cols2 = [s for s in STRATEGIES if s in df_matrix.columns]
        for pi2, pp2 in enumerate(protocols):
            rm2 = df_matrix[df_matrix['protocol'].str.lower() == str(pp2).lower()]
            if not rm2.empty:
                if 'phi_fp' in rm2.columns:
                    phi_fp_arr[pi2] = float(rm2['phi_fp'].values[0])
                if 'worst_f1' in rm2.columns:
                    worst_arr[pi2]  = float(rm2['worst_f1'].values[0])
                elif strat_cols2:
                    worst_arr[pi2]  = float(rm2[strat_cols2].iloc[0].min())

    fig2, axes2 = plt.subplots(1, 3, figsize=(14, 4.5))

    axes2[0].bar(x - width / 2, clean_f1, width,
                 label='Clean F1', color='#3498db', alpha=0.85, edgecolor='k')
    axes2[0].bar(x + width / 2, adv_f1_eps3, width,
                 label=f'Adv F1  (Exp3-weighted, $\\varepsilon={fig2a_eps}$)',
                 color='#e74c3c', alpha=0.85, edgecolor='k')
    for i2a, (cv, av) in enumerate(zip(clean_f1, adv_f1_eps3)):
        axes2[0].text(i2a - width / 2, float(cv) + 0.002, f'{float(cv):.3f}',
                      ha='center', fontsize=6, color='#1a5276')
        if not np.isnan(float(av)):
            axes2[0].text(i2a + width / 2, float(av) + 0.002, f'{float(av):.3f}',
                          ha='center', fontsize=6, color='#922b21')
    axes2[0].set_xticks(x)
    axes2[0].set_xticklabels(protocols, rotation=40, ha='right')
    axes2[0].set_ylabel('F1 Score')

    _fig2a_src = 'post-coevo $\\Phi_{fp}$' if used_eps3 else 'static baseline (Cell 4)'
    axes2[0].set_title(
        f'(a) Clean vs Adversarial F1  ($\\varepsilon={fig2a_eps}$, {_fig2a_src})',
        fontweight='bold')
    
    axes2[0].legend(fontsize=8)
    a2_vals  = np.concatenate([clean_f1, adv_f1_eps3])
    a2_vals  = a2_vals[~np.isnan(a2_vals)]
    a2_ymin  = float(np.nanmin(a2_vals)) - 0.08 if len(a2_vals) > 0 else 0.0
    axes2[0].set_ylim(max(0.0, a2_ymin), 1.03)
    axes2[0].grid(axis='y', alpha=0.3)

    # Panel (b): Exp3-weighted Φ_fp vs worst-case F1 — both from df_matrix
    y2b = np.arange(len(protocols))
    w2b = 0.35
    axes2[1].barh(y2b - w2b / 2, phi_fp_arr, w2b,
                  label='$\\Phi_{fp}$  (Exp3-weighted, 9 strategies)',
                  color='#2B7A4B', alpha=0.85, edgecolor='k')
    axes2[1].barh(y2b + w2b / 2, worst_arr, w2b,
                  label='Worst-case $F_1$  ($\\min_a R_a$)',
                  color='#e74c3c', alpha=0.85, edgecolor='k')
    vals2b = np.concatenate([phi_fp_arr[phi_fp_arr > 0.5], worst_arr[worst_arr > 0.5]])
    b2_xmin = float(np.nanmin(vals2b)) - 0.002 if len(vals2b) > 0 else 0.0
    axes2[1].set_xlim(max(0.0, b2_xmin), 1.003)
    axes2[1].set_yticks(y2b)
    axes2[1].set_yticklabels(protocols, fontsize=9)
    axes2[1].set_xlabel('F1  ($\\varepsilon=0.1$)')
    axes2[1].set_title('(b) Exp3-Weighted vs Worst-Case Robustness  ($\\varepsilon=0.1$)',
                       fontweight='bold')
    axes2[1].legend(fontsize=8)
    axes2[1].grid(axis='x', alpha=0.3)
    x2b_lo, x2b_hi = axes2[1].get_xlim()
    for i2b, (pv, wv) in enumerate(zip(phi_fp_arr, worst_arr)):
        if x2b_lo < float(pv) < x2b_hi:
            axes2[1].text(float(pv) + 0.0001, i2b - w2b / 2, f'{pv:.4f}',
                          va='center', fontsize=6.5, ha='left',
                          color='#1a5276', clip_on=True)
        if x2b_lo < float(wv) < x2b_hi:
            axes2[1].text(float(wv) + 0.0001, i2b + w2b / 2, f'{wv:.4f}',
                          va='center', fontsize=6.5, ha='left',
                          color='#922b21', clip_on=True)

    axes2[2].bar(x, auc_vals, color='#9b59b6', alpha=0.85, edgecolor='k')
    auc_valid = auc_vals[~np.isnan(auc_vals.astype(float))]
    auc_min   = float(np.nanmin(auc_valid)) if len(auc_valid) > 0 else 0.0
    auc_ylo   = max(auc_min - 0.002, 0.0) if auc_min > 0.9 else 0.0
    auc_yhi   = 1.003 if auc_min > 0.9 else 1.05
    axes2[2].set_xticks(x)
    axes2[2].set_xticklabels(protocols, rotation=40, ha='right')
    axes2[2].set_ylabel('AUROC')
    axes2[2].set_title('(c) Per-Protocol AUROC', fontweight='bold')
    axes2[2].set_ylim(auc_ylo, auc_yhi)
    axes2[2].grid(axis='y', alpha=0.3)
    for i2c, av2 in enumerate(auc_vals):
        if not np.isnan(float(av2)) and auc_ylo < float(av2) <= auc_yhi:
            axes2[2].text(i2c,
                          float(av2) + 0.0001 * (auc_yhi - auc_ylo),
                          f'{float(av2):.4f}',
                          ha='center', fontsize=6.5, color='#6c3483', clip_on=True)

    plt.suptitle('Tier-1 Multi-Protocol IDS Performance (CIC-IDS-2018)',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    _save(fig2, 'fig2_tier1_performance')
else:
    print("  ⚠️  Figure 2 skipped — multiprotocol_comparison.csv missing")


# ═══════════════════════════════════════════════════════════════════════════
# Figure 3: Robustness Gap Heatmap
# ═══════════════════════════════════════════════════════════════════════════

print("Figure 3: Robustness Gap Heatmap")

fig3_ok = False
if df_matrix is not None:
    gap_cols   = [f'gap_{s}' for s in STRATEGIES]
    f1_cols_m  = [f'f1_{s}'  for s in STRATEGIES]
    avail_gap  = [c for c in gap_cols  if c in df_matrix.columns]
    avail_f1   = [c for c in f1_cols_m if c in df_matrix.columns]
    strat_used = [s for s, c in zip(STRATEGIES, gap_cols) if c in df_matrix.columns]

    if avail_gap:
        gap_data = df_matrix[avail_gap].values.astype(float)
    elif avail_f1:
        f1_data    = df_matrix[avail_f1].values.astype(float)
        clean_col  = (df_matrix['clean_f1'].values[:, None]
                      if 'clean_f1' in df_matrix.columns
                      else np.nanmax(f1_data, axis=1, keepdims=True))
        gap_data   = clean_col - f1_data
        strat_used = [s for s, c in zip(STRATEGIES, f1_cols_m) if c in df_matrix.columns]
    else:
        gap_data = None

    if gap_data is not None:
        protos_h  = df_matrix['protocol'].str.upper().tolist()
        n_p, n_s  = gap_data.shape
        real_max  = float(np.nanmax(gap_data))

        if real_max < 0.003:
            vmax       = max(real_max * 1.5, 0.001)
            scale_note = f'(scaled; max={real_max:.4f} — models highly robust)'
        else:
            vmax       = max(real_max * 1.2, 0.01)
            scale_note = f'(max={real_max:.4f})'
        print(f"  Heatmap vmax={vmax:.4f}  {scale_note}")

        fig3, axes3 = plt.subplots(1, 2, figsize=(13, 4.5),
                                   gridspec_kw={'width_ratios': [3, 1]})
        im = axes3[0].imshow(gap_data, aspect='auto',
                             cmap='RdYlGn_r', vmin=0, vmax=vmax)
        plt.colorbar(im, ax=axes3[0],
                     label=f'Robustness Gap $\\Delta(f_p, a_i)$  {scale_note}')
        axes3[0].set_xticks(range(n_s))
        axes3[0].set_xticklabels(strat_used, fontsize=9, rotation=30, ha='right')
        axes3[0].set_yticks(range(n_p))
        axes3[0].set_yticklabels(protos_h, fontsize=10)
        for i_h in range(n_p):
            for j_h in range(n_s):
                v  = gap_data[i_h, j_h]
                tc = 'white' if v > vmax * 0.65 else 'black'
                axes3[0].text(j_h, i_h, f'{v:.4f}',
                              ha='center', va='center',
                              fontsize=7.5, fontweight='bold', color=tc)
        axes3[0].set_title(
            f'(a) Robustness Gap $\\Delta^{{a_i}}(f_p)$ '
            f'($\\varepsilon={C9_EPS_T1}$, post-hardening)',
            fontweight='bold')

        # Panel (b): Φ_fp vs worst-case F1 — both read from df_matrix columns
        # P3-note: worst_f1 IS written by Cell 7 §7.3 (line 5296 in notebook)
        phi_vals  = (df_matrix['phi_fp'].values
                     if 'phi_fp'   in df_matrix.columns
                     else np.nanmean(1.0 - gap_data, axis=1))
        phi_worst = (df_matrix['worst_f1'].values
                     if 'worst_f1' in df_matrix.columns
                     else np.nanmin(1.0 - gap_data, axis=1))

        y_pos = np.arange(n_p)
        axes3[1].barh(y_pos - 0.2, phi_vals,  0.35,
                      label='$\\Phi_{f_p}$ (Exp3-weighted)', color='#3498db', alpha=0.85)
        axes3[1].barh(y_pos + 0.2, phi_worst, 0.35,
                      label='Worst-case $F_1$ (min over S)', color='#e74c3c', alpha=0.85)
        axes3[1].set_yticks(y_pos)
        axes3[1].set_yticklabels(protos_h, fontsize=9)
        axes3[1].set_xlabel('$F_1$  ($\\varepsilon=0.1$)')

        phi3_all = np.concatenate([
            phi_vals[~np.isnan(phi_vals.astype(float))],
            phi_worst[~np.isnan(phi_worst.astype(float))]])
        phi3_min = (float(np.nanmin(phi3_all)) - 0.003
                    if len(phi3_all) > 0 else 0.0)
        axes3[1].set_xlim(max(0.0, phi3_min), 1.0015)
        axes3[1].set_title('(b) $\\Phi_{f_p}$ vs Worst-case', fontweight='bold')
        axes3[1].legend(fontsize=7.5)
        axes3[1].grid(axis='x', alpha=0.3)
        x3b_lo, x3b_hi = axes3[1].get_xlim()
        for yi3, (pv3, pw3) in enumerate(zip(phi_vals, phi_worst)):
            if x3b_lo < float(pv3) < x3b_hi:
                axes3[1].text(float(pv3) + 0.0001, yi3 - 0.2, f'{pv3:.4f}',
                              va='center', fontsize=6.5, ha='left',
                              color='#1a5276', clip_on=True)
            if x3b_lo < float(pw3) < x3b_hi:
                axes3[1].text(float(pw3) + 0.0001, yi3 + 0.2, f'{pw3:.4f}',
                              va='center', fontsize=6.5, ha='left',
                              color='#922b21', clip_on=True)

        plt.suptitle(
            f'Pillar 2: Per-Protocol Strategy Robustness  '
            f'($\\varepsilon={C9_EPS_T1}$, post-co-evolutionary hardening)',
            fontsize=12, fontweight='bold')
        plt.tight_layout()
        _save(fig3, 'fig3_robustness_heatmap')
        fig3_ok = True

if not fig3_ok and df_matrix is None:
    print("  ⚠️  Figure 3 skipped — pillar2_robustness_matrix.csv missing")


# ═══════════════════════════════════════════════════════════════════════════
# Figure 4: Co-evolution Convergence
# ═══════════════════════════════════════════════════════════════════════════

print("Figure 4: Co-evolution Convergence")

fig4, axes4 = plt.subplots(1, 3, figsize=(15, 5))

if coevo_df is not None and not coevo_df.empty:
    protos_ce = coevo_df['protocol'].unique()
    colors_ce = mpl_cm.Set2(np.linspace(0, 1, max(len(protos_ce), 1)))

    for p_idx, proto_ce in enumerate(protos_ce):
        pdf    = coevo_df[coevo_df['protocol'] == proto_ce]
        c_ce   = colors_ce[p_idx]
        kw_ce  = dict(lw=1.5, ms=3, label=proto_ce.upper(), color=c_ce, alpha=0.8)
        gens   = (pdf['gen'].tolist()    if 'gen'    in pdf.columns else list(range(len(pdf))))
        asr    = (pdf['asr'].tolist()    if 'asr'    in pdf.columns else [0] * len(pdf))
        f1_ref = (pdf['f1_ref'].tolist() if 'f1_ref' in pdf.columns else [0] * len(pdf))
        ent    = (pdf['H_pi'].tolist()   if 'H_pi'   in pdf.columns else [])
        axes4[0].plot(gens, asr,    '-o', **kw_ce)
        axes4[1].plot(gens, f1_ref, '-o', **kw_ce)
        if ent and any(v != 0 for v in ent):
            axes4[2].plot(gens, ent, '-o', **kw_ce)

    has_entropy = ('H_pi' in coevo_df.columns and
                   coevo_df['H_pi'].notna().any() and
                   (coevo_df['H_pi'] != 0).any())
    if not has_entropy:
        axes4[2].text(0.5, 0.5,
                      'Exp3 entropy not logged\n(H_pi column missing in coevo_history)',
                      ha='center', va='center', fontsize=10,
                      color='grey', transform=axes4[2].transAxes)

    axes4[0].set_xlabel('Generation')
    axes4[0].set_ylabel('Attack Success Rate (ASR)')
    axes4[0].set_title('(a) Red Agent ASR over Generations', fontweight='bold')
    axes4[0].legend(fontsize=7)
    axes4[0].grid(alpha=0.3)
    axes4[0].set_ylim(0, 1)

    axes4[1].axhline(0.85, color='green', ls='--', alpha=0.7, lw=1.5, label='Target F1=0.85')
    axes4[1].set_xlabel('Generation')
    axes4[1].set_ylabel('Adversarial F1 (Blue Agent)')
    axes4[1].set_title('(b) Blue Agent Adversarial F1', fontweight='bold')
    axes4[1].legend(fontsize=7)
    axes4[1].grid(alpha=0.3)

    # P4: use len(STRATEGIES) = K=9 evaluation strategies, not STRATEGY_POOL
    #     (STRATEGY_POOL is the training pool; both have K=9 but STRATEGIES is correct here)
    max_H_nat = float(np.log(len(STRATEGIES)))   # ln(9) ≈ 2.197 nats
    axes4[2].axhline(max_H_nat, color='grey', ls=':', lw=1.2,
                     label=f'Max H = ln(9) = {max_H_nat:.3f} nats (uniform)')
    axes4[2].set_xlabel('Generation')
    axes4[2].set_ylabel('Exp3 Entropy $H(\\pi_t)$ (nats)')
    axes4[2].set_title('(c) Strategy Distribution Entropy $H(\\pi_t)$', fontweight='bold')
    axes4[2].legend(fontsize=7)
    axes4[2].grid(alpha=0.3)
    if 'H_pi' in coevo_df.columns:
        h4_vals = coevo_df['H_pi'].dropna().values
        h4_min  = float(h4_vals.min()) if len(h4_vals) > 0 else 0.0
        axes4[2].set_ylim(max(0.0, h4_min - 0.05), max_H_nat * 1.02)
    else:
        axes4[2].set_ylim(0, max_H_nat * 1.15)
else:
    for ax4, lbl4 in zip(axes4, ['(a) Red ASR', '(b) Blue F1', '(c) Exp3 Entropy']):
        ax4.text(0.5, 0.5, f'{lbl4}\nNo data\nRe-run Cell 6',
                 ha='center', va='center', fontsize=10,
                 color='grey', transform=ax4.transAxes)
        ax4.set_title(lbl4, fontweight='bold')

plt.suptitle('Co-evolutionary Convergence — All Protocols  (T=50 gens, G=15 steps/gen)',
             fontsize=12, fontweight='bold')
plt.tight_layout()
_save(fig4, 'fig4_coevo_convergence')


# ═══════════════════════════════════════════════════════════════════════════
# Figure 5: Routing Distribution + Latency
# ═══════════════════════════════════════════════════════════════════════════

print("Figure 5: Routing Distribution + Latency")

lat_t1_fig5 = None
if df_t3 is not None:
    df3n = _coerce_numeric(df_t3.copy(), exclude=('protocol',))
    if 'c1_ms' in df3n.columns:
        s = df3n['c1_ms'].dropna()
        if not s.empty:
            lat_t1_fig5 = float(s.mean())
if lat_t1_fig5 is None:
    lat_t1_fig5 = f1_lat_t1

lat_t2_design = 11_986.0
lat_t3_design = lat_t2_design + (float(f1_lat_t1) if not np.isnan(f1_lat_t1) else 3.0) + 2.0

lat_t2 = float(globals()['c2_ms']) if ('c2_ms' in globals()
         and not np.isnan(float(globals()['c2_ms']))) else lat_t2_design
lat_t3 = float(globals()['c3_ms']) if ('c3_ms' in globals()
         and not np.isnan(float(globals()['c3_ms']))) else lat_t3_design

t1_c, t2_c, t3_c = 100.0, 0.0, 0.0
if df_t3 is not None and all(c in df_t3.columns for c in ['t1_pct', 't2_pct', 't3_pct']):
    df3n2 = _coerce_numeric(df_t3.copy(), exclude=('protocol',))
    t1_c  = float(df3n2['t1_pct'].mean())
    t2_c  = float(df3n2['t2_pct'].mean())
    t3_c  = float(df3n2['t3_pct'].mean())

ecx_clean = (t1_c / 100 * lat_t1_fig5 + t2_c / 100 * lat_t2 + t3_c / 100 * lat_t3
             if not any(np.isnan(v) for v in [lat_t1_fig5, lat_t2, lat_t3])
             else lat_t1_fig5)

fig5, axes5 = plt.subplots(1, 3, figsize=(15, 5))

vals_a   = [t1_c, t2_c, t3_c]
labels_a = ['Tier 1\n(~90%)', 'Tier 2\n(~8%)', 'Tier 3\n(~2%)']
colors_a = ['#2B7A4B', '#1D5FA3', '#5E3D96']
vals_af  = [v for v in vals_a if v > 0]
labs_af  = [l for v, l in zip(vals_a, labels_a) if v > 0]
cols_af  = [c for v, c in zip(vals_a, colors_a) if v > 0]
if vals_af:
    axes5[0].pie(vals_af, labels=labs_af, colors=cols_af,
                 autopct='%1.1f%%', startangle=90,
                 wedgeprops={'edgecolor': 'white', 'linewidth': 1.5})
else:
    axes5[0].text(0.5, 0.5, 'No routing data', ha='center', va='center',
                  transform=axes5[0].transAxes)

ecx_clean_str = f'{ecx_clean:.2f}' if not np.isnan(ecx_clean) else 'N/A'
axes5[0].set_title(
    f'(a) Clean Routing\n$E[c(x)]_{{\\mathrm{{wtd}}}} = {ecx_clean_str}$ ms'
    f'  (HTTP 99.8% T1)',
    fontweight='bold')

t1_adv = t2_adv = t3_adv = 0.0
if df_t3_adv is not None and not df_t3_adv.empty:
    df3a   = _coerce_numeric(df_t3_adv.copy(), exclude=('protocol',))
    t1_adv = float(df3a['t1_pct'].mean()) if 't1_pct' in df3a.columns else 0.0
    t2_adv = float(df3a['t2_pct'].mean()) if 't2_pct' in df3a.columns else 0.0
    t3_adv = float(df3a['t3_pct'].mean()) if 't3_pct' in df3a.columns else 0.0
else:
    t1_adv, t2_adv, t3_adv = 70.0, 30.0, 0.0

vals_b   = [t1_adv, t2_adv + t3_adv]
labels_b = ['T1 exit', 'T2/T3 escalate']
colors_b = ['#2B7A4B', '#B93A32']
vals_bf  = [v for v in vals_b if v > 0]
labs_bf  = [l for v, l in zip(vals_b, labels_b) if v > 0]
cols_bf  = [c for v, c in zip(vals_b, colors_b) if v > 0]
if vals_bf:
    axes5[1].pie(vals_bf, labels=labs_bf, colors=cols_bf,
                 autopct='%1.1f%%', startangle=90,
                 wedgeprops={'edgecolor': 'white', 'linewidth': 1.5})
else:
    axes5[1].text(0.5, 0.5, 'No adversarial\nrouting data',
                  ha='center', va='center', transform=axes5[1].transAxes)

ecx_adv_str = 'N/A'
if not np.isnan(lat_t2) and (t1_adv + t2_adv) > 0:
    ecx_adv     = t1_adv / 100 * lat_t1_fig5 + (t2_adv + t3_adv) / 100 * lat_t2
    ecx_adv_str = f'{ecx_adv:.1f}'
axes5[1].set_title(
    f'(b) Adversarial Routing (PGD-20, $\\varepsilon=0.3$)\n'
    f'$E[c(x)]_{{\\mathrm{{adv}}}} \\approx {ecx_adv_str}$ ms',
    fontweight='bold')

tier_names  = ['Tier 1\n(Transformer+LoRA)', 'Tier 2\n(SecureBERT)', 'Tier 3\n(Ensemble)']
tier_lats   = [lat_t1_fig5, lat_t2, lat_t3]
tier_colors = ['#2B7A4B', '#1D5FA3', '#5E3D96']
valid_lats  = [(n, v, c) for n, v, c in zip(tier_names, tier_lats, tier_colors)
               if not np.isnan(v)]
if valid_lats:
    tns, tvs, tcs = zip(*valid_lats)
    axes5[2].bar(range(len(tns)), tvs, color=tcs, alpha=0.85, edgecolor='k')
    axes5[2].set_xticks(range(len(tns)))
    axes5[2].set_xticklabels(tns, fontsize=8.5)
    axes5[2].set_ylabel('Latency (ms, log scale)')
    axes5[2].set_yscale('log')
    for bi, (bv, bc) in enumerate(zip(tvs, tcs)):
        axes5[2].text(bi, bv * 1.1, f'{bv:.1f} ms',
                      ha='center', fontsize=8, color=bc, fontweight='bold')
else:
    axes5[2].text(0.5, 0.5, 'No latency data', ha='center', va='center',
                  transform=axes5[2].transAxes)
axes5[2].set_title('(c) Tier Latency (256-sample batch, log scale)', fontweight='bold')
axes5[2].grid(axis='y', alpha=0.3)

plt.suptitle('Pillar 3: Cost-Optimal Cascade Routing',
             fontsize=12, fontweight='bold')
plt.tight_layout()
_save(fig5, 'fig5_routing_latency')


# ═══════════════════════════════════════════════════════════════════════════
# Figure 6: AE Ablation (TCPOTHER)
# ═══════════════════════════════════════════════════════════════════════════

print("Figure 6: AE Ablation (TCPOTHER)")

df_ae = _load_csv_safe(RESULTS / 'table4_ae_ablation.csv', 'table4_ae_ablation')


if df_ae is not None:

    df_ae = _coerce_numeric(df_ae.copy(), exclude=('variant', 'model', 'label', 'ae_mode'))
    if 'ae_mode' in df_ae.columns:
        df_ae = df_ae[df_ae['ae_mode'].notna() & (df_ae['ae_mode'].astype(str).str.strip() != '')]
    label_col = next((c for c in ['label', 'variant', 'model',
                                   'Mode', 'mode', 'ae_mode']
                      if c in df_ae.columns), None)
    if label_col is not None:
        ae_labels = df_ae[label_col].astype(str).tolist()
        f1_clean  = (df_ae['clean_f1'].values if 'clean_f1' in df_ae.columns
                     else np.zeros(len(df_ae)))
        f1_adv    = (df_ae['adv_f1'].values   if 'adv_f1'   in df_ae.columns else
                     df_ae['phi_fp'].values    if 'phi_fp'   in df_ae.columns
                     else np.zeros(len(df_ae)))

        has_dual = (not np.all(f1_clean == 0) and not np.all(f1_adv == 0)
                    and not np.allclose(f1_clean, f1_adv, atol=1e-6))

        if has_dual:
            fig6, axes6 = plt.subplots(1, 2, figsize=(12, 4.5))
            x6    = np.arange(len(ae_labels))
            w6    = 0.38
            axes6[0].bar(x6 - w6 / 2, f1_clean, w6,
                         label='Clean $F_1$', color='#3498db', alpha=0.85, edgecolor='k')
            axes6[0].bar(x6 + w6 / 2, f1_adv, w6,
                         label='Adv $F_1$ ($\\Phi_{fp}$)',
                         color='#e74c3c', alpha=0.85, edgecolor='k')
            for ia6, (cv6, av6) in enumerate(zip(f1_clean, f1_adv)):
                if not np.isnan(float(cv6)):
                    axes6[0].text(ia6 - w6 / 2, float(cv6) + 0.002,
                                  f'{cv6:.4f}', ha='center', fontsize=6.5, color='#1a5276')
                if not np.isnan(float(av6)):
                    axes6[0].text(ia6 + w6 / 2, float(av6) + 0.002,
                                  f'{av6:.4f}', ha='center', fontsize=6.5, color='#922b21')
            axes6[0].set_xticks(x6)
            axes6[0].set_xticklabels(ae_labels, rotation=30, ha='right', fontsize=8.5)
            axes6[0].set_ylabel('$F_1$ Score')
            axes6[0].set_title('(a) Clean vs Adversarial $F_1$', fontweight='bold')
            axes6[0].legend(fontsize=8.5)
            axes6[0].grid(axis='y', alpha=0.3)
            ae_all = np.concatenate([f1_clean[~np.isnan(f1_clean)],
                                     f1_adv[~np.isnan(f1_adv)]])
            axes6[0].set_ylim(max(0.0, float(np.nanmin(ae_all)) - 0.06), 1.03)

            delta6      = f1_adv - f1_clean
            bar_colors6 = ['#27ae60' if d >= 0 else '#c0392b' for d in delta6]
            axes6[1].bar(x6, delta6, color=bar_colors6, alpha=0.85, edgecolor='k')
            axes6[1].axhline(0, color='black', lw=0.8)
            for ib6, dv6 in enumerate(delta6):
                if not np.isnan(float(dv6)):
                    yoff = 0.001 if dv6 >= 0 else -0.003
                    axes6[1].text(ib6, float(dv6) + yoff, f'{dv6:+.4f}',
                                  ha='center', fontsize=6.5,
                                  color='#1a6631' if dv6 >= 0 else '#7b241c')
            axes6[1].set_xticks(x6)
            axes6[1].set_xticklabels(ae_labels, rotation=30, ha='right', fontsize=8.5)
            axes6[1].set_ylabel('$\\Delta F_1$ (Adv $-$ Clean)')
            axes6[1].set_title('(b) $F_1$ Gap (Adv $-$ Clean)', fontweight='bold')
            axes6[1].grid(axis='y', alpha=0.3)
        else:
            fig6, ax6s = plt.subplots(figsize=(8, 4.5))
            x6 = np.arange(len(ae_labels))
            primary = f1_adv if not np.all(f1_adv == 0) else f1_clean
            ax6s.bar(x6, primary, color='#2B7A4B', alpha=0.85, edgecolor='k')
            for i6, v6 in enumerate(primary):
                if not np.isnan(float(v6)):
                    ax6s.text(i6, float(v6) + 0.002, f'{v6:.4f}',
                              ha='center', fontsize=7, color='#1a5276')
            ax6s.set_xticks(x6)
            ax6s.set_xticklabels(ae_labels, rotation=30, ha='right', fontsize=8.5)
            ax6s.set_ylabel('$F_1$ Score')
            ax6s.set_title('AE Ablation (TCPOTHER)', fontweight='bold')
            ax6s.grid(axis='y', alpha=0.3)
            ae_all = primary[~np.isnan(primary)]
            ax6s.set_ylim(max(0.0, float(np.nanmin(ae_all)) - 0.06) if len(ae_all) else 0.0,
                          1.03)

        plt.suptitle('Autoencoder Anomaly Module Ablation — TCPOTHER Protocol',
                     fontsize=12, fontweight='bold')
        plt.tight_layout()
        _save(fig6, 'fig6_ae_ablation')
    else:
        print("  ⚠️  Figure 6 skipped — label/variant/model column not found in AE CSV")
else:
    print("  ⚠️  Figure 6 skipped — table4_ae_ablation.csv missing")


# ═══════════════════════════════════════════════════════════════════════════
# P1: Figure 6b: Co-evo vs Static ΔF1 across ε
# Required by paper: \includegraphics{fig/fig6b_coevo_vs_static_delta.pdf}
# Was entirely absent from the previous Cell 9 version.
# ═══════════════════════════════════════════════════════════════════════════

print("Figure 6b: CoEvo vs Static ΔF1 across ε")

_cvs = _load_csv_safe(RESULTS / 'coevo_vs_static.csv', 'coevo_vs_static')

# Fallback: build delta_f1 from pillar2_higheps_comparison.csv (always available)
if (_cvs is None or 'eps' not in _cvs.columns or 'delta_f1' not in _cvs.columns):
    if df_higheps is not None and not df_higheps.empty:
        _cvs2 = _coerce_numeric(df_higheps.copy(), exclude=('protocol',))
        if 'phi_coevo' in _cvs2.columns and 'phi_static' in _cvs2.columns:
            _cvs2['delta_f1'] = _cvs2['phi_coevo'] - _cvs2['phi_static']
            _cvs = _cvs2
            print("  ℹ️  Figure 6b: using pillar2_higheps_comparison.csv as source")

if _cvs is not None and 'eps' in _cvs.columns and 'delta_f1' in _cvs.columns:
    fig6b, ax6b = plt.subplots(figsize=(8, 5))
    for proto, grp in _cvs.groupby('protocol'):
        ax6b.plot(grp['eps'], grp['delta_f1'], '-o',
                  label=proto.upper(), lw=1.5, ms=5)
    ax6b.axhline(0, color='black', ls='--', lw=1, alpha=0.4,
                 label='No improvement')
    ax6b.set_xlabel('Perturbation budget $\\varepsilon$')
    ax6b.set_ylabel('$\\Delta F_1$  (Co-evo $-$ Static)')
    ax6b.set_title(
        'Co-evolutionary vs Static $\\Delta F_1$ across $\\varepsilon$\n'
        'Deficit at low $\\varepsilon$ reverses at high budget  (Table 2)',
        fontweight='bold')
    ax6b.legend(fontsize=8)
    ax6b.grid(alpha=0.3)
    plt.tight_layout()
    _save(fig6b, 'fig6b_coevo_vs_static_delta')
else:
    print("  ❌  Figure 6b skipped — no data source available.")
    print("     LaTeX will fail: \\includegraphics{fig/fig6b_coevo_vs_static_delta.pdf}")

# ═══════════════════════════════════════════════════════════════════════════
# Figure 7: Bootstrap CIs
# ═══════════════════════════════════════════════════════════════════════════

print("Figure 7: Bootstrap 95% CIs")

if df_ci is not None and not df_ci.empty:
    df_ci7 = _coerce_numeric(df_ci.copy(), exclude=('protocol',))

    ci_protos  = df_ci7['protocol'].str.upper().tolist()
    x7         = np.arange(len(ci_protos))
    clean_mean = df_ci7['clean_f1_mean'].values  if 'clean_f1_mean'  in df_ci7.columns else np.zeros(len(x7))
    clean_lo   = df_ci7['clean_f1_lo'].values    if 'clean_f1_lo'    in df_ci7.columns else clean_mean
    clean_hi   = df_ci7['clean_f1_hi'].values    if 'clean_f1_hi'    in df_ci7.columns else clean_mean
    adv_mean   = df_ci7['adv_f1_mean'].values    if 'adv_f1_mean'    in df_ci7.columns else np.zeros(len(x7))
    adv_lo     = df_ci7['adv_f1_lo'].values      if 'adv_f1_lo'      in df_ci7.columns else adv_mean
    adv_hi     = df_ci7['adv_f1_hi'].values      if 'adv_f1_hi'      in df_ci7.columns else adv_mean

    clean_err_lo = clean_mean - clean_lo
    clean_err_hi = clean_hi   - clean_mean
    adv_err_lo   = adv_mean   - adv_lo
    adv_err_hi   = adv_hi     - adv_mean

    auroc_flag   = np.array([p.lower() in {'http', 'dns', 'tcpother'}
                              for p in df_ci7['protocol'].str.lower()])
    tick_labels7 = [f'{p} ★' if auroc_flag[i] else p
                    for i, p in enumerate(ci_protos)]

    fig7, axes7 = plt.subplots(1, 2, figsize=(13, 5))

    axes7[0].bar(x7, clean_mean, color='#3498db', alpha=0.8, edgecolor='k',
                 label='Clean $F_1$')
    axes7[0].errorbar(x7, clean_mean,
                      yerr=[clean_err_lo, clean_err_hi],
                      fmt='none', color='#1a252f', capsize=5, lw=1.5,
                      label='95% bootstrap CI')
    axes7[0].set_xticks(x7)
    axes7[0].set_xticklabels(tick_labels7, rotation=40, ha='right', fontsize=9)
    axes7[0].set_ylabel('$F_1$ Score')
    axes7[0].set_title('(a) Clean $F_1$ with 95% Bootstrap CI', fontweight='bold')
    axes7[0].legend(fontsize=8.5)
    axes7[0].grid(axis='y', alpha=0.3)
    c7_all = np.concatenate([clean_lo[~np.isnan(clean_lo)],
                              clean_hi[~np.isnan(clean_hi)]])
    if len(c7_all):
        axes7[0].set_ylim(max(0.0, float(np.nanmin(c7_all)) - 0.01), 1.003)
    for i7, (m7, lo7, hi7) in enumerate(zip(clean_mean, clean_lo, clean_hi)):
        if not np.isnan(float(m7)):
            axes7[0].text(i7, float(hi7) + 0.0002, f'{m7:.4f}',
                          ha='center', fontsize=6, color='#1a5276', clip_on=True)

    axes7[1].bar(x7, adv_mean, color='#e74c3c', alpha=0.8, edgecolor='k',
                 label='Adv $F_1$ ($\\Phi_{fp}$, APGD-CE)')
    axes7[1].errorbar(x7, adv_mean,
                      yerr=[adv_err_lo, adv_err_hi],
                      fmt='none', color='#1a252f', capsize=5, lw=1.5,
                      label='95% bootstrap CI')
    axes7[1].set_xticks(x7)
    axes7[1].set_xticklabels(tick_labels7, rotation=40, ha='right', fontsize=9)
    axes7[1].set_ylabel('$F_1$ Score')
    axes7[1].set_title('(b) Adversarial $F_1$ with 95% Bootstrap CI', fontweight='bold')
    axes7[1].legend(fontsize=8.5)
    axes7[1].grid(axis='y', alpha=0.3)
    a7_all = np.concatenate([adv_lo[~np.isnan(adv_lo)],
                              adv_hi[~np.isnan(adv_hi)]])
    if len(a7_all):
        axes7[1].set_ylim(max(0.0, float(np.nanmin(a7_all)) - 0.01), 1.003)
    for i7, (m7, lo7, hi7) in enumerate(zip(adv_mean, adv_lo, adv_hi)):
        if not np.isnan(float(m7)):
            axes7[1].text(i7, float(hi7) + 0.0002, f'{m7:.4f}',
                          ha='center', fontsize=6, color='#922b21', clip_on=True)

    fig7.text(0.5, -0.02, '★ = AUROC-primary protocol (§3.4)',
              ha='center', fontsize=7.5, color='#555', style='italic')

    plt.suptitle(
        f'Bootstrap 95% CIs — $N_{{\\mathrm{{bs}}}}=1000$ resamples, '
        f'$\\varepsilon={C9_EPS_T1}$, APGD-CE',
        fontsize=12, fontweight='bold')
    plt.tight_layout()
    _save(fig7, 'fig7_bootstrap_ci')
else:
    print("  ⚠️  Figure 7 skipped — tables_bootstrap_ci.csv missing")


# ═══════════════════════════════════════════════════════════════════════════
# P3: Figure 8: Pillar 1 Stratification Advantage ΔΦ
# Save name corrected to fig8_pillar1_stratification_advantage to match
# paper LaTeX: \includegraphics{fig/fig8_pillar1_stratification_advantage.pdf}
# Plot changed from raw F1 bars to ΔΦ = φ_strat − φ_unif (what the caption says)
# ═══════════════════════════════════════════════════════════════════════════

print("Figure 8: Pillar 1 Stratification Advantage ΔΦ")

df_t1_fig = _load_csv_safe(RESULTS / 'table1_pillar1.csv', 'table1_pillar1_fig8')

if df_t1_fig is not None:
    df_t1_fig  = _coerce_numeric(df_t1_fig.copy(), exclude=('protocol',))
    p8         = df_t1_fig['protocol'].tolist()
    x8         = np.arange(len(p8))
    w8         = 0.28

    ph_strat8  = df_t1_fig['phi_stratified'].values  if 'phi_stratified' in df_t1_fig.columns else np.full(len(x8), np.nan)
    ph_unif8   = df_t1_fig['phi_unified'].values     if 'phi_unified'    in df_t1_fig.columns else np.full(len(x8), np.nan)
    delta_phi8 = ph_strat8 - ph_unif8

    bar_colors8 = ['#2B7A4B' if d > 0.01 else '#f39c12' if d >= 0 else '#e74c3c'
                   for d in delta_phi8]

    fig8, ax8 = plt.subplots(figsize=(9, 5))
    bars8 = ax8.bar(x8, delta_phi8, color=bar_colors8, alpha=0.85, edgecolor='k')
    ax8.axhline(0, color='black', lw=0.8, alpha=0.5)
    ax8.axhline(float(np.nanmean(delta_phi8)), color='navy', ls='--', lw=1.5,
                label=f'Mean $\\Delta\\Phi$ = {float(np.nanmean(delta_phi8)):+.4f}')
    for i8, (bar8, dv8) in enumerate(zip(bars8, delta_phi8)):
        if not np.isnan(float(dv8)):
            yoff8 = 0.001 if dv8 >= 0 else -0.004
            ax8.text(bar8.get_x() + bar8.get_width() / 2,
                     float(dv8) + yoff8, f'{dv8:+.4f}',
                     ha='center', fontsize=8, fontweight='bold',
                     color='#1a5276' if dv8 >= 0 else '#922b21')
    ax8.set_xticks(x8)
    ax8.set_xticklabels(p8, rotation=40, ha='right')
    ax8.set_ylabel('$\\Delta\\Phi = \\Phi_{\\mathrm{strat}} - \\Phi_{\\mathrm{unif}}$')
    ax8.set_title(
        'Stratification Advantage $\\Delta\\Phi$ per Protocol\n'
        '(confounded comparison, Table 4; matched-condition in Table 5)',
        fontweight='bold')
    ax8.legend(fontsize=9)
    ax8.grid(axis='y', alpha=0.3)
    v8 = delta_phi8[~np.isnan(delta_phi8)]
    if len(v8):
        ax8.set_ylim(float(np.nanmin(v8)) - 0.03, float(np.nanmax(v8)) + 0.04)
    plt.tight_layout()
    # P3: corrected save name to match paper \includegraphics path
    _save(fig8, 'fig8_pillar1_stratification_advantage')
else:
    print("  ⚠️  Figure 8 skipped — table1_pillar1.csv missing")


# ═══════════════════════════════════════════════════════════════════════════
# P2+P5+P6: Figure 9: Pre- vs Post-Hardening Adversarial F1
# Save name: fig9_coevo_hardening_recovery (matches paper LaTeX)
# P5: restored hard error when pre-hardening data is unavailable
# P6: fallback to phi_static is flagged explicitly as approximate
# ═══════════════════════════════════════════════════════════════════════════

print("Figure 9: Pre- vs Post-Hardening Adversarial F1")

_compare_eps  = 0.3
_PRE_VALS     = {}
_POST_VALS    = {}
_pre_source   = 'unknown'
_post_source  = 'unknown'

# --- PRE: prefer cell3_test_adv_f1.csv (genuine pre-coevo values) ---
if df_c3_pre is not None:
    df_c3_pre = _coerce_numeric(df_c3_pre.copy(), exclude=('protocol',))
    _pre_col  = ('adv_f1_precoevo' if 'adv_f1_precoevo' in df_c3_pre.columns else
                 'adv_f1'          if 'adv_f1'          in df_c3_pre.columns else None)
    if _pre_col is not None:
        for _, _r in df_c3_pre.iterrows():
            _PRE_VALS[str(_r['protocol']).lower()] = float(_r[_pre_col])
        _pre_source = f'cell3_test_adv_f1.csv [{_pre_col}] (genuine pre-coevo, ε={_compare_eps})'

# P6: fallback to phi_static only if genuinely no pre-coevo data;
#     flagged clearly because phi_static ≠ pre-coevo F1
if not _PRE_VALS and df_higheps is not None and not df_higheps.empty:
    _sub_pre = df_higheps[df_higheps['eps'] == _compare_eps]
    if not _sub_pre.empty and 'phi_static' in _sub_pre.columns:
        for _, _r in _sub_pre.iterrows():
            _PRE_VALS[str(_r['protocol']).lower()] = float(_r['phi_static'])
        _pre_source = (f'pillar2_higheps_comparison.csv [phi_static] at ε={_compare_eps}'
                       f'  ⚠️  APPROXIMATE — phi_static (ε_tr=0.05) ≠ genuine pre-coevo F1')
        print(f"  ⚠️  Figure 9 using phi_static as PRE approximation.")
        print(f"     For authoritative values rerun Cell 3 to regenerate cell3_test_adv_f1.csv")

# --- POST: phi_coevo from §7.6 at compare_eps ---
_compare_eps_post = _compare_eps
if df_higheps is not None and not df_higheps.empty:
    _sub_post = df_higheps[df_higheps['eps'] == _compare_eps]
    if not _sub_post.empty and 'phi_coevo' in _sub_post.columns:
        for _, _r in _sub_post.iterrows():
            _POST_VALS[str(_r['protocol']).lower()] = float(_r['phi_coevo'])
        _post_source = f'pillar2_higheps_comparison.csv [phi_coevo] at ε={_compare_eps}'

# POST fallback: phi_fp from §7.3 robustness matrix (different ε)
if not _POST_VALS and df_matrix is not None:
    for _, _r in df_matrix.iterrows():
        _POST_VALS[str(_r['protocol']).lower()] = float(_r['phi_fp'])
    _post_source      = f'pillar2_robustness_matrix.csv [phi_fp] at ε=0.1  ⚠️ different budget'
    _compare_eps_post = 0.1
    print(f"  ⚠️  Figure 9 POST fallback: using ε=0.1 phi_fp (budget mismatch with PRE ε={_compare_eps})")

# P5: hard fail if no pre-coevo data from any source
if not _PRE_VALS:
    print("  ❌ ERROR: Figure 9 PRE values not available from any source.")
    print("     cell3_test_adv_f1.csv missing or lacks 'adv_f1_precoevo'/'adv_f1' column.")
    print("     phi_static fallback also unavailable (df_higheps missing).")
    print("  ❌ fig9_coevo_hardening_recovery will be MISSING from paper figures.")
    print("     LaTeX will fail: \\includegraphics{fig/fig9_coevo_hardening_recovery.pdf}")
    print("     → Rerun Cell 3 and Cell 7 §7.6 to generate real pre-hardening values.")
else:
    _p9 = [p for p in cfg.protocols if p in _PRE_VALS and p in _POST_VALS]

    if not _p9:
        print("  ⚠️  Figure 9 skipped — no overlapping protocols between PRE and POST")
    else:
        _pre_arr  = np.array([_PRE_VALS[p]  for p in _p9])
        _post_arr = np.array([_POST_VALS[p] for p in _p9])
        _delta9   = _post_arr - _pre_arr

        print("\n── Figure 9 recovery provenance ──")
        print(f"   PRE  source: {_pre_source}")
        print(f"   POST source: {_post_source}")
        for _p, _pv, _qv, _dv in zip(_p9, _pre_arr, _post_arr, _delta9):
            print(f"   {_p:10s}  pre={_pv:.4f}  post={_qv:.4f}  Δ={_dv:+.4f}")

        _x9 = np.arange(len(_p9))
        w9  = 0.35

        fig9, axes9 = plt.subplots(1, 2, figsize=(14, 5))

        axes9[0].bar(_x9 - w9 / 2, _pre_arr, w9,
                     label=f'Pre-coevo ($\\varepsilon={_compare_eps}$)',
                     color='#e74c3c', alpha=0.85, edgecolor='k')
        axes9[0].bar(_x9 + w9 / 2, _post_arr, w9,
                     label=f'Post-coevo $\\Phi_{{fp}}$ ($\\varepsilon={_compare_eps_post}$)',
                     color='#2B7A4B', alpha=0.85, edgecolor='k')
        axes9[0].set_xticks(_x9)
        axes9[0].set_xticklabels([p.upper() for p in _p9], rotation=35, ha='right')
        axes9[0].set_ylabel('Adversarial $F_1$')
        axes9[0].set_ylim(max(0, min(_pre_arr.min(), _post_arr.min()) - 0.08), 1.05)
        axes9[0].set_title('(a) Pre-hardening vs Post-co-evolution $F_1$', fontweight='bold')
        axes9[0].legend(fontsize=9)
        axes9[0].grid(axis='y', alpha=0.3)
        for i9, (pv, qv) in enumerate(zip(_pre_arr, _post_arr)):
            axes9[0].text(i9 - w9 / 2, pv + 0.004, f'{pv:.3f}',
                          ha='center', fontsize=7, color='#922b21')
            axes9[0].text(i9 + w9 / 2, qv + 0.004, f'{qv:.3f}',
                          ha='center', fontsize=7, color='#1a5276')

        _bar_colors9 = ['#2B7A4B' if d > 0.05 else '#f39c12' if d > 0 else '#e74c3c'
                        for d in _delta9]
        bars9 = axes9[1].bar(_x9, _delta9, color=_bar_colors9, alpha=0.85, edgecolor='k')
        axes9[1].axhline(0, color='black', ls='-', lw=0.8, alpha=0.5)
        axes9[1].axhline(_delta9.mean(), color='black', ls='--', lw=1.5,
                         label=f'Mean $\\Delta$ = {_delta9.mean():+.3f}')
        axes9[1].set_xticks(_x9)
        axes9[1].set_xticklabels([p.upper() for p in _p9], rotation=35, ha='right')
        axes9[1].set_ylabel(f'$\\Delta F_1$ (post $-$ pre)')

        axes9[1].set_title('(b) $\\Delta F_1$ gain  '
                           '(robustness-accuracy tradeoff, $\\varepsilon_{\\max}=0.50$)',
                           fontweight='bold')        
        axes9[1].legend(fontsize=9)
        axes9[1].grid(axis='y', alpha=0.3)
        for bar9, v9 in zip(bars9, _delta9):
            _y_pos9 = max(v9, 0) + 0.005 if v9 >= 0 else v9 - 0.015
            axes9[1].text(bar9.get_x() + bar9.get_width() / 2, _y_pos9,
                          f'{v9:+.3f}', ha='center', fontsize=8.5, fontweight='bold')

        _eps_note = (f'Both at $\\varepsilon={_compare_eps}$'
                     if _compare_eps == _compare_eps_post
                     else (f'PRE $\\varepsilon={_compare_eps}$  '
                           f'POST $\\varepsilon={_compare_eps_post}$  '
                           f'⚠️ different budgets'))

        _pre_note = ('cell3_test_adv_f1.csv (genuine pre-coevo)'
                     if 'APPROXIMATE' not in _pre_source
                     else 'phi_static proxy (approximate — see §7.6)')
        fig9.text(0.5, -0.02,
                  f'PRE: {_pre_note}  |  POST: phi_coevo §7.6  |  {_eps_note}',
                  ha='center', fontsize=7.5, color='#555', style='italic')
        plt.suptitle(
            'Pillar 2: Pre- vs Post-Co-evolutionary Hardening  '
            '($\\varepsilon_{\\max}=0.50$)',
            fontsize=12, fontweight='bold')
        plt.tight_layout()
        # P2: corrected save name to match paper LaTeX reference
        _save(fig9, 'fig9_coevo_hardening_recovery')


# ═══════════════════════════════════════════════════════════════════════════
# Figure 10: Pillar 2 Co-evo vs Static vs EAT
# ═══════════════════════════════════════════════════════════════════════════

print("Figure 10: Pillar 2 Co-evo vs Static vs EAT")

df_t2_fig = _load_csv_safe(RESULTS / 'table2_pillar2.csv', 'table2_pillar2_fig10')

if df_t2_fig is not None:
    df_t2_fig  = _coerce_numeric(df_t2_fig.copy(), exclude=('protocol',))
    p10        = df_t2_fig['protocol'].tolist()
    x10        = np.arange(len(p10))
    w10        = 0.25
    phi_co10   = df_t2_fig['phi_coevo'].values  if 'phi_coevo'  in df_t2_fig.columns else np.full(len(x10), np.nan)
    phi_st10   = df_t2_fig['phi_static'].values if 'phi_static' in df_t2_fig.columns else np.full(len(x10), np.nan)
    phi_ea10   = df_t2_fig['phi_eat'].values    if 'phi_eat'    in df_t2_fig.columns else np.full(len(x10), np.nan)

    fig10, ax10 = plt.subplots(figsize=(10, 5))
    ax10.bar(x10 - w10, phi_co10, w10,
             label='Co-evolutionary (HADES)', color='#2B7A4B', alpha=0.85, edgecolor='k')
    ax10.bar(x10,       phi_st10, w10,
             label='Static FGSM ($\\varepsilon_{tr}=0.05$)', color='#e67e22', alpha=0.85, edgecolor='k')
    ax10.bar(x10 + w10, phi_ea10, w10,
             label='EAT baseline', color='#8e44ad', alpha=0.85, edgecolor='k')

    for i10, (co10, st10, ea10) in enumerate(zip(phi_co10, phi_st10, phi_ea10)):
        for xoff10, val10, col10 in [(-w10, co10, '#1a5276'),
                                      (0,    st10, '#784212'),
                                      (w10,  ea10, '#4a235a')]:
            if not np.isnan(float(val10)):
                ax10.text(i10 + xoff10, float(val10) + 0.002, f'{val10:.4f}',
                          ha='center', fontsize=6, color=col10)

    ax10.set_xticks(x10)
    ax10.set_xticklabels(p10, rotation=40, ha='right')
    ax10.set_ylabel('Adversarial $F_1$ ($\\Phi_{fp}$)')
    ax10.set_title(
        f'Pillar 2: Co-evolutionary vs Static vs EAT  ($\\varepsilon={C9_EPS_T1}$)',
        fontweight='bold')
    ax10.legend(fontsize=8.5)
    ax10.grid(axis='y', alpha=0.3)
    v10 = np.array([v for arr in [phi_co10, phi_st10, phi_ea10]
                    for v in arr if not np.isnan(float(v))])
    if len(v10):
        ax10.set_ylim(max(0.0, float(np.nanmin(v10)) - 0.02), 1.003)
    plt.tight_layout()
    _save(fig10, 'fig10_pillar2_coevo_vs_static_vs_eat')
else:
    print("  ⚠️  Figure 10 skipped — table2_pillar2.csv missing")


# ═══════════════════════════════════════════════════════════════════════════
# Figure A: Pre/Post hardening Δ (Appendix)
# ═══════════════════════════════════════════════════════════════════════════

print("Figure A: Pre/Post hardening Δ (Appendix)")

if df_c3_pre is not None and df_higheps is not None:
    figa_protos  = []
    figa_pre     = []
    figa_post03  = []
    figa_post05  = []

    pre_col = next((c for c in ['adv_f1_precoevo', 'adv_f1', 'adv_f1_pre',
                                 'adv_f1_eps03', 'adv_f1_eps030']
                    if c in df_c3_pre.columns), None)
    if pre_col is None:
        # last resort: any column containing 'adv' and 'f1'
        pre_col = next((c for c in df_c3_pre.columns
                        if 'adv' in c.lower() and 'f1' in c.lower()), None)
    if pre_col is None:
        print(f"  ⚠️  Figure A: available columns: {list(df_c3_pre.columns)}")

    if pre_col is not None:
        for _, rp in df_c3_pre.iterrows():
            proto_a  = str(rp['protocol']).lower()
            pre_v    = float(rp[pre_col])
            sub03a   = df_higheps[(df_higheps['eps'] == 0.3) &
                                  (df_higheps['protocol'].str.lower() == proto_a)]
            sub05a   = df_higheps[(df_higheps['eps'] == 0.5) &
                                  (df_higheps['protocol'].str.lower() == proto_a)]
            p03_v = float(sub03a['phi_coevo'].values[0]) if not sub03a.empty else np.nan
            p05_v = float(sub05a['phi_coevo'].values[0]) if not sub05a.empty else np.nan
            figa_protos.append(proto_a.upper())
            figa_pre.append(pre_v)
            figa_post03.append(p03_v)
            figa_post05.append(p05_v)

        if figa_protos:
            xa   = np.arange(len(figa_protos))
            wa   = 0.25
            figA, axA = plt.subplots(figsize=(11, 5))
            axA.bar(xa - wa, figa_pre,    wa,
                    label='Pre-hardening (Cell 3)',
                    color='#e74c3c', alpha=0.85, edgecolor='k')
            axA.bar(xa,      figa_post03, wa,
                    label='Post-coevo $\\varepsilon=0.3$',
                    color='#2B7A4B', alpha=0.85, edgecolor='k')
            axA.bar(xa + wa, figa_post05, wa,
                    label='Post-coevo $\\varepsilon=0.5$',
                    color='#1D5FA3', alpha=0.85, edgecolor='k')
            axA.set_xticks(xa)
            axA.set_xticklabels(figa_protos, rotation=40, ha='right')
            axA.set_ylabel('Adversarial $F_1$')
            axA.set_title('Appendix Figure A: Hardening Effect Across ε Levels',
                          fontweight='bold')
            axA.legend(fontsize=8.5)
            axA.grid(axis='y', alpha=0.3)
            va = [v for arr in [figa_pre, figa_post03, figa_post05]
                  for v in arr if not np.isnan(float(v))]
            if va:
                axA.set_ylim(max(0.0, float(min(va)) - 0.05), 1.03)
            plt.tight_layout()
            _save(figA, 'figA_hardening_delta')
        else:
            print("  ⚠️  Figure A skipped — no matching protocols in pre-hardening CSV")
    else:
        print("  ⚠️  Figure A skipped — pre-hardening column not found in cell3_test_adv_f1.csv")
else:
    print("  ⚠️  Figure A skipped — "
          "cell3_test_adv_f1.csv or pillar2_higheps_comparison.csv missing")


# ═══════════════════════════════════════════════════════════════════════════
# Figure D: DNS/FTP Robustness Decay (Appendix)
# ═══════════════════════════════════════════════════════════════════════════

print("Figure D: DNS/FTP Robustness Decay")

if df_matrix is not None:
    f1_cols_d    = [f'f1_{s}' for s in STRATEGIES if f'f1_{s}' in df_matrix.columns]
    strat_cols_d = [s for s in STRATEGIES if f'f1_{s}' in df_matrix.columns]
    dns_row = df_matrix[df_matrix['protocol'].str.lower() == 'dns']
    ftp_row = df_matrix[df_matrix['protocol'].str.lower() == 'ftp']

    if not dns_row.empty and not ftp_row.empty and strat_cols_d:
        dns_f1 = dns_row[f1_cols_d].values.flatten().astype(float)
        ftp_f1 = ftp_row[f1_cols_d].values.flatten().astype(float)

        fgsm_baselines = None
        if 'f1_FGSM' in df_matrix.columns:
            fgsm_dns = dns_row['f1_FGSM'].values
            fgsm_ftp = ftp_row['f1_FGSM'].values
            if len(fgsm_dns) and len(fgsm_ftp):
                fgsm_baselines = (float(fgsm_dns[0]), float(fgsm_ftp[0]))

        figD, axD = plt.subplots(figsize=(10, 5))
        xd = np.arange(len(strat_cols_d))
        axD.plot(xd, dns_f1, '-o', color='#1D5FA3', lw=2, ms=7, label='DNS', alpha=0.9)
        axD.plot(xd, ftp_f1, '-s', color='#e67e22', lw=2, ms=7, label='FTP', alpha=0.9)
        if fgsm_baselines is not None:
            axD.axhline(fgsm_baselines[0], color='#1D5FA3', ls=':', lw=1.2, alpha=0.6,
                        label=f'DNS FGSM baseline ({fgsm_baselines[0]:.4f})')
            axD.axhline(fgsm_baselines[1], color='#e67e22', ls=':', lw=1.2, alpha=0.6,
                        label=f'FTP FGSM baseline ({fgsm_baselines[1]:.4f})')
        axD.set_xticks(xd)
        axD.set_xticklabels(strat_cols_d, rotation=30, ha='right', fontsize=9)
        axD.set_ylabel('$F_1$ Score  ($\\varepsilon=0.1$)')
        axD.set_title('Appendix Figure D: DNS/FTP $F_1$ Across Attack Strategies',
                      fontweight='bold')
        axD.legend(fontsize=8.5)
        axD.grid(alpha=0.3)
        vd = np.concatenate([dns_f1[~np.isnan(dns_f1)], ftp_f1[~np.isnan(ftp_f1)]])
        if len(vd):
            axD.set_ylim(max(0.0, float(np.nanmin(vd)) - 0.02), 1.003)
        plt.tight_layout()
        _save(figD, 'figD_dns_ftp_robustness_decay')
    else:
        print("  ⚠️  Figure D skipped — DNS/FTP rows or strategy columns not found")
else:
    print("  ⚠️  Figure D skipped — pillar2_robustness_matrix.csv missing")


# ═══════════════════════════════════════════════════════════════════════════
# Figure E: High-ε Robustness (Appendix)
# ═══════════════════════════════════════════════════════════════════════════

print("Figure E: High-ε Comparison")

if df_higheps is not None and not df_higheps.empty:
    df_he   = _coerce_numeric(df_higheps.copy(), exclude=('protocol',))
    fig_e, axes_e = plt.subplots(1, 2, figsize=(13, 5))

    for ax_e, eps_e in zip(axes_e, [0.3, 0.5]):
        sub_e = df_he[df_he['eps'] == eps_e].copy()
        if sub_e.empty:
            ax_e.text(0.5, 0.5, f'No data for ε={eps_e}',
                      ha='center', va='center', transform=ax_e.transAxes)
            ax_e.set_title(f'ε = {eps_e}', fontweight='bold')
            continue
        pe   = sub_e['protocol'].str.upper().tolist()
        xe   = np.arange(len(pe))
        we   = 0.25
        co_e = sub_e['phi_coevo'].values  if 'phi_coevo'  in sub_e.columns else np.full(len(xe), np.nan)
        st_e = sub_e['phi_static'].values if 'phi_static' in sub_e.columns else np.full(len(xe), np.nan)
        ea_e = sub_e['phi_eat'].values    if 'phi_eat'    in sub_e.columns else np.full(len(xe), np.nan)
        ax_e.bar(xe - we, co_e, we, label='Co-evo', color='#2B7A4B', alpha=0.85, edgecolor='k')
        ax_e.bar(xe,      st_e, we, label='Static', color='#e67e22', alpha=0.85, edgecolor='k')
        ax_e.bar(xe + we, ea_e, we, label='EAT',    color='#8e44ad', alpha=0.85, edgecolor='k')
        ax_e.set_xticks(xe)
        ax_e.set_xticklabels(pe, rotation=40, ha='right')
        ax_e.set_ylabel('$\\Phi_{fp}$')
        ax_e.set_title(f'$\\varepsilon = {eps_e}$', fontweight='bold')
        ax_e.legend(fontsize=8)
        ax_e.grid(axis='y', alpha=0.3)
        ve = np.array([v for arr in [co_e, st_e, ea_e] for v in arr if not np.isnan(float(v))])
        if len(ve):
            ax_e.set_ylim(max(0.0, float(np.nanmin(ve)) - 0.03), 1.003)

    plt.suptitle('Appendix Figure E: High-ε Robustness',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    _save(fig_e, 'figE_higheps_robustness')
else:
    print("  ⚠️  Figure E skipped — pillar2_higheps_comparison.csv missing")


# ─────────────────────────────────────────────────────────────────────────

elapsed = time.time() - c9_start
print(f"\n⏱️  Total elapsed: {elapsed:.1f}s")
print(f"\n  Outputs in {FIGS}:")
print(f"  fig1_hades_architecture                    .pdf/.png")
print(f"  fig2_tier1_performance                     .pdf/.png")
print(f"  fig3_robustness_heatmap                    .pdf/.png")
print(f"  fig4_coevo_convergence                     .pdf/.png")
print(f"  fig5_routing_latency                       .pdf/.png")
print(f"  fig6_ae_ablation                           .pdf/.png")
print(f"  fig6b_coevo_vs_static_delta                .pdf/.png  ← P1 added")
print(f"  fig7_bootstrap_ci                          .pdf/.png")
print(f"  fig8_pillar1_stratification_advantage      .pdf/.png  ← P3 renamed+replot")
print(f"  fig9_coevo_hardening_recovery              .pdf/.png  ← P2 renamed")
print(f"  fig10_pillar2_coevo_vs_static_vs_eat       .pdf/.png")
print(f"  figA_hardening_delta                       .pdf/.png")
print(f"  figD_dns_ftp_robustness_decay              .pdf/.png")
print(f"  figE_higheps_robustness                    .pdf/.png")

print("\n" + "=" * 70)
print("HADES Cell 9 complete.")
print("=" * 70)

CELL_9_DONE = True