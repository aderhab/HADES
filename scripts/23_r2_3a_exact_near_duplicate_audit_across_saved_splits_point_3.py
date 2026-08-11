"""
HADES reproduction -- R2-3a — Exact & near-duplicate audit across saved splits  (Point 3)
Auto-exported from notebooks/hades_reproduction.ipynb (cell 23).
Run in numeric order -- each depends on globals from prior cells,
mirroring the notebook own execution-order guards (e.g. CELL_N_DONE).
"""

R2_3A_NEAR_EPS = 1e-3   # L2 distance threshold for "near-duplicate"

def _exact_dup_count(A, B):
    setB = set(map(tuple, np.round(B, 6)))
    return sum(1 for row in map(tuple, np.round(A, 6)) if row in setB)

dup_rows = []
for proto in PROTOCOLS:
    Xtr = np.load(cfg.data_path(proto, "X_train")).astype(np.float32)
    Xv  = np.load(cfg.data_path(proto, "X_val")).astype(np.float32)
    Xte = np.load(cfg.data_path(proto, "X_test")).astype(np.float32)

    exact_te_tr = _exact_dup_count(Xte, Xtr)
    exact_v_tr  = _exact_dup_count(Xv,  Xtr)
    exact_te_v  = _exact_dup_count(Xte, Xv)

    tree = cKDTree(Xtr)
    dist, _ = tree.query(Xte, k=1, workers=-1)
    near_te = int((dist < R2_3A_NEAR_EPS).sum())

    dup_rows.append(dict(
        protocol=proto, n_train=len(Xtr), n_val=len(Xv), n_test=len(Xte),
        exact_dup_test_in_train=exact_te_tr,
        exact_dup_test_in_train_pct=100 * exact_te_tr / max(len(Xte), 1),
        exact_dup_val_in_train=exact_v_tr,
        exact_dup_test_in_val=exact_te_v,
        near_dup_eps=R2_3A_NEAR_EPS,
        near_dup_test_in_train=near_te,
        near_dup_test_in_train_pct=100 * near_te / max(len(Xte), 1),
    ))
    print(f"  {proto:10s}  exact test-in-train={exact_te_tr:5d} "
          f"({100*exact_te_tr/max(len(Xte),1):.2f}%)  "
          f"near test-in-train={near_te:5d} ({100*near_te/max(len(Xte),1):.2f}%)")

df_dup = pd.DataFrame(dup_rows)
df_dup.to_csv(RESULTS2 / "rev2_duplicate_audit.csv", index=False)
print("saved -> rev2_duplicate_audit.csv")