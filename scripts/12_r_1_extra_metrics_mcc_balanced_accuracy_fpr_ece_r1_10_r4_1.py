"""
HADES reproduction -- R-1 — Extra metrics: MCC, balanced accuracy, FPR, ECE  *(R1.10, R4.1)*
Auto-exported from notebooks/hades_reproduction.ipynb (cell 12).
Run in numeric order -- each depends on globals from prior cells,
mirroring the notebook own execution-order guards (e.g. CELL_N_DONE).
"""

def _ece(p, y, n_bins=15):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    conf  = np.where(p >= 0.5, p, 1.0 - p)
    pred  = (p >= 0.5).astype(int)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p < hi) if i < n_bins - 1 else (p >= lo) & (p <= hi)
        if m.sum() == 0:
            continue
        acc = (pred[m] == y[m]).mean()
        ece += m.mean() * abs(acc - conf[m].mean())
    return float(ece)

rows = []
for proto in PROTOCOLS:
    X, y = _load_test(proto)
    p    = _probs(proto, X)
    thr  = _proto_threshold(proto)
    pred = (p >= thr).astype(int)
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    rows.append(dict(
        protocol=proto, tau=round(thr, 4),
        f1=f1_score(y, pred, zero_division=0),
        mcc=matthews_corrcoef(y, pred) if len(np.unique(pred)) > 1 else 0.0,
        bal_acc=balanced_accuracy_score(y, pred),
        fpr=fp / max(tn + fp, 1),
        ece=_ece(p, y)))
df_metrics = pd.DataFrame(rows)
print(df_metrics.to_string(index=False,
      formatters={c: "{:.4f}".format for c in ["f1", "mcc", "bal_acc", "fpr", "ece"]}))
df_metrics.to_csv(RESULTS / "rev_extra_metrics.csv", index=False)
print("saved -> rev_extra_metrics.csv")