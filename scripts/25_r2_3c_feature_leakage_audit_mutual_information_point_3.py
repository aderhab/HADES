"""
HADES reproduction -- R2-3c — Feature-leakage audit (mutual information)  (Point 3)
Auto-exported from notebooks/hades_reproduction.ipynb (cell 25).
Run in numeric order -- each depends on globals from prior cells,
mirroring the notebook own execution-order guards (e.g. CELL_N_DONE).
"""

from sklearn.feature_selection import mutual_info_classif
from scipy.stats import entropy as _shannon_entropy

R2_3C_TOPK = 10

mi_rows = []
for proto in PROTOCOLS:
    X = np.load(cfg.data_path(proto, "X_train")).astype(np.float32)
    y = np.load(cfg.data_path(proto, "y_train")).astype(int)
    fn_path = cfg.data_dir / proto / "feature_names.txt"
    feat_names = ([l.strip() for l in fn_path.read_text().splitlines() if l.strip()]
                  if fn_path.exists() else [f"feat_{i}" for i in range(X.shape[1])])

    mi = mutual_info_classif(X, y, discrete_features=False, random_state=cfg.seed)
    h_y = _shannon_entropy(np.bincount(y) / len(y), base=np.e)   # label entropy (nats), upper bound on MI

    order = np.argsort(mi)[::-1][:R2_3C_TOPK]
    for rank, idx in enumerate(order, 1):
        mi_rows.append(dict(protocol=proto, rank=rank, feature=feat_names[idx],
                            mi_nats=float(mi[idx]), mi_frac_of_Hy=float(mi[idx] / max(h_y, 1e-9))))
    print(f"  {proto:10s}  H(y)={h_y:.4f} nats  top feature: "
          f"{feat_names[order[0]]}  MI={mi[order[0]]:.4f}  "
          f"({100*mi[order[0]]/max(h_y,1e-9):.1f}% of H(y))")

df_mi = pd.DataFrame(mi_rows)
df_mi.to_csv(RESULTS2 / "rev2_feature_leakage_mi.csv", index=False)
print("saved -> rev2_feature_leakage_mi.csv")
print("Flag rows with mi_frac_of_Hy > ~0.9 for manual review "
      "(near-deterministic proxy for the label).")