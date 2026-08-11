"""
HADES reproduction -- R-2 — Cost-ratio (λ) sensitivity sweep  *(R1.7, R2.6, R4.7)*
Auto-exported from notebooks/hades_reproduction.ipynb (cell 13).
Run in numeric order -- each depends on globals from prior cells,
mirroring the notebook own execution-order guards (e.g. CELL_N_DONE).
"""

LAMBDAS = [1, 3, 5, 10, 20]
score_cache = {}
for proto in PROTOCOLS:
    X, y = _load_test(proto)
    score_cache[proto] = (_probs(proto, X), y)

rows = []
for lam in LAMBDAS:
    t_cls, t_esc = lam / (lam + 1), 1.0 / (lam + 1)
    f1s, fprs, fnrs, escs, ecs = [], [], [], [], []
    for proto in PROTOCOLS:
        p, y = score_cache[proto]
        pred = (p >= t_cls).astype(int)
        esc  = float(((p >= t_esc) & (p < t_cls)).mean())
        tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
        f1s.append(f1_score(y, pred, zero_division=0))
        fprs.append(fp / max(tn + fp, 1)); fnrs.append(fn / max(tp + fn, 1))
        escs.append(esc); ecs.append((1 - esc) * C1_MS + esc * C2_MS)
    rows.append(dict(lam=lam, tau_esc=round(t_esc, 4), tau_cls=round(t_cls, 4),
                     F1=np.mean(f1s), FPR=np.mean(fprs), FNR=np.mean(fnrs),
                     esc_pct=100 * np.mean(escs), E_c_ms=np.mean(ecs)))
df_lam = pd.DataFrame(rows)
print(df_lam.to_string(index=False, formatters={
    c: "{:.4f}".format for c in ["F1", "FPR", "FNR", "E_c_ms", "esc_pct"]}))
df_lam.to_csv(RESULTS / "rev_lambda_sweep.csv", index=False)
print("saved -> rev_lambda_sweep.csv   (lets you delete the 'deferred' line in 4.3)")