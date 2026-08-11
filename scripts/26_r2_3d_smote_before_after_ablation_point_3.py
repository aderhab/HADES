"""
HADES reproduction -- R2-3d — SMOTE before/after ablation  (Point 3)
Auto-exported from notebooks/hades_reproduction.ipynb (cell 26).
Run in numeric order -- each depends on globals from prior cells,
mirroring the notebook own execution-order guards (e.g. CELL_N_DONE).
"""

R2_3D_PROTOS = list(PROTOCOLS)   # narrow for a quick pass if needed

csv_dir_smote = cfg.data_dir / "raw"
smote_dfs = _load_and_partition_streaming(csv_dir_smote)   # Cell-2 function, reused as-is

rows_smote = []
for proto in R2_3D_PROTOS:
    df_p = smote_dfs[proto]
    X_raw, y = _to_Xy(df_p)
    feat_names = df_p.drop(columns=[_LABEL_COL]).select_dtypes(include=[np.number]).columns.tolist()

    X_tv, X_te_raw, y_tv, y_te = train_test_split(
        X_raw.astype(np.float64), y, test_size=0.15, random_state=cfg.seed, stratify=y)
    X_tr_raw, X_v_raw, y_tr, y_v = train_test_split(
        X_tv, y_tv, test_size=0.15/0.85, random_state=cfg.seed, stratify=y_tv)

    col_med  = _fit_cleaner(X_tr_raw, feat_names)
    X_tr_c   = _apply_cleaner(X_tr_raw, col_med, feat_names)
    X_v_c    = _apply_cleaner(X_v_raw,  col_med, feat_names)
    X_te_c   = _apply_cleaner(X_te_raw, col_med, feat_names)

    for tag, (X_fit, y_fit) in [("with_smote", _apply_smote(X_tr_c, y_tr, proto)),
                                 ("no_smote",   (X_tr_c, y_tr))]:
        qt_s   = QuantileTransformer(output_distribution='normal',
                                     n_quantiles=min(1000, len(X_fit)), random_state=cfg.seed)
        X_tr_q = qt_s.fit_transform(X_fit).astype(np.float32)
        X_v_q  = qt_s.transform(X_v_c).astype(np.float32)
        X_te_q = qt_s.transform(X_te_c).astype(np.float32)

        model_s = _train_arrays(proto, X_tr_q, y_fit, X_v_q, y_v, ckpt_suffix=f"smoteabl_{tag}")
        m = _eval(model_s, X_te_q, y_te, eps=0.0, proto=proto, threshold=cfg.clf_threshold)
        rows_smote.append(dict(protocol=proto, condition=tag,
                               n_train=len(X_tr_q), f1=m['f1'], acc=m['acc']))
        print(f"  {proto:10s}  {tag:12s}  n_train={len(X_tr_q):>7,}  F1={m['f1']:.4f}")
        del model_s; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

df_smote = pd.DataFrame(rows_smote)
piv = df_smote.pivot(index="protocol", columns="condition", values="f1")
piv["delta_smote"] = piv.get("with_smote") - piv.get("no_smote")
print(piv.to_string(formatters={c: "{:.4f}".format for c in piv.columns}))
df_smote.to_csv(RESULTS2 / "rev2_smote_ablation.csv", index=False)
print("saved -> rev2_smote_ablation.csv")