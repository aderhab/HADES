"""
HADES reproduction -- R2-3b — Temporal split rebuild + retrain + evaluate  (Point 3)
Auto-exported from notebooks/hades_reproduction.ipynb (cell 24).
Run in numeric order -- each depends on globals from prior cells,
mirroring the notebook own execution-order guards (e.g. CELL_N_DONE).
"""

import pandas as pd
from pathlib import Path

R2_3B_PROTOS = list(PROTOCOLS)     # narrow this for a quick first pass

# Known deployed clean-F1 reference (random split, Table `tab:bootstrap_ci` /
# hades.html Sec 8.5) — NOT recomputed here, just carried over for the
# side-by-side comparison column. Source: existing manuscript table.
_RANDOM_SPLIT_F1_REF = {
    "http": 0.9999, "dns": 1.0000, "ssh": 1.0000,
    "ftp": 1.0000, "tcpother": 1.0000, "udpother": 1.0000,
}

def _load_partition_temporal(csv_dir: Path) -> dict:
    """Temporal-preserving analogue of Cell 2's _load_and_partition_streaming.
    Returns {proto: DataFrame} with a parsed 'Timestamp' column retained
    alongside the same numeric features + Label used by the main pipeline.
    """
    files = sorted(csv_dir.glob('*TrafficForML_CICFlowMeter.csv'))
    if not files:
        files = sorted(csv_dir.glob('*.csv'))
    assert files, f"No CSV files found in {csv_dir}"

    _exclude_no_ts = _EXCLUDE - {"timestamp"}
    accum = {p: [] for p in cfg.protocols}
    accum['_benign'] = []
    cur_benign = 0

    print(f"  [R2-3b] streaming {len(files)} CSVs, preserving Timestamp...")
    for file_idx, file_path in enumerate(files):
        reader = pd.read_csv(file_path, chunksize=cfg.csv_chunksize, low_memory=False)
        for chunk in reader:
            chunk.columns = chunk.columns.str.strip()
            ts_col = next((c for c in chunk.columns if c.strip().lower() == "timestamp"), None)
            if ts_col is None:
                continue  # cannot temporally order this file — skip
            ts = pd.to_datetime(chunk[ts_col], errors='coerce', dayfirst=True)

            chunk.drop(
                columns=[c for c in chunk.columns if c.strip().lower() in _exclude_no_ts],
                inplace=True, errors='ignore')
            for col in chunk.columns:
                if col not in (_LABEL_COL, ts_col):
                    chunk[col] = pd.to_numeric(chunk[col], errors='coerce')
            chunk[_LABEL_COL] = chunk[_LABEL_COL].astype(str).str.strip()
            chunk["_ts"] = ts
            chunk.dropna(subset=[_LABEL_COL, "_ts"], inplace=True)
            if ts_col in chunk.columns and ts_col != "_ts":
                chunk.drop(columns=[ts_col], inplace=True, errors='ignore')

            benign_mask = chunk[_LABEL_COL].str.lower() == _BENIGN_STR.lower()
            benign_cap  = cfg.max_benign_per_proto * len(cfg.protocols)
            if cur_benign < benign_cap:
                benign_chunk = chunk[benign_mask]
                room = benign_cap - cur_benign
                if len(benign_chunk) > room:
                    benign_chunk = benign_chunk.sample(room, random_state=cfg.seed)
                if len(benign_chunk) > 0:
                    accum['_benign'].append(benign_chunk)
                    cur_benign += len(benign_chunk)

            atk_chunk = chunk[~benign_mask]
            if len(atk_chunk) > 0:
                for proto, keywords in _PROTO_LABELS.items():
                    proto_mask = atk_chunk[_LABEL_COL].apply(lambda l: _label_matches(l, keywords))
                    proto_rows = atk_chunk[proto_mask]
                    if len(proto_rows) > 0:
                        accum[proto].append(proto_rows)
            del chunk
        gc.collect()

    benign_all = (pd.concat(accum.pop('_benign'), ignore_index=True)
                  if accum['_benign'] else pd.DataFrame())
    assert not benign_all.empty, "No benign rows found (temporal loader)."

    n_each = len(benign_all) // len(cfg.protocols)
    rng    = np.random.default_rng(cfg.seed)
    b_idx  = rng.permutation(len(benign_all))

    result = {}
    for i, proto in enumerate(cfg.protocols):
        atk_df = (pd.concat(accum[proto], ignore_index=True) if accum[proto] else pd.DataFrame())
        ben    = benign_all.iloc[b_idx[i * n_each:(i + 1) * n_each]]
        merged = pd.concat([atk_df, ben], ignore_index=True).sort_values("_ts").reset_index(drop=True)
        result[proto] = merged
        print(f"  {proto:12s}  atk={int((merged[_LABEL_COL].str.lower()!=_BENIGN_STR.lower()).sum()):>7,}  "
              f"ben={int((merged[_LABEL_COL].str.lower()==_BENIGN_STR.lower()).sum()):>7,}  "
              f"span={merged['_ts'].min()} -> {merged['_ts'].max()}")
    return result


def _temporal_split(df, frac_tr=0.70, frac_v=0.15):
    """Chronological split — already sorted by _ts."""
    n = len(df)
    i1, i2 = int(n * frac_tr), int(n * (frac_tr + frac_v))
    return df.iloc[:i1], df.iloc[i1:i2], df.iloc[i2:]


def _train_arrays(proto, X_tr, y_tr, X_v, y_v, eps_train=None, ckpt_suffix="temporal"):
    """Generalization of train_protocol (Cell 3) to in-memory arrays.
    Mirrors the two-phase warmup -> LoRA-adversarial loop exactly."""
    save_path = cfg.model_path(proto, ckpt_suffix)
    eps_train = eps_train if eps_train is not None else cfg.eps_train
    w         = _class_weights(y_tr)
    criterion = nn.CrossEntropyLoss(weight=w)
    n_epochs  = cfg.protocol_epochs[proto]
    warmup_ep = max(2, round(n_epochs * 0.30))
    lora_ep   = n_epochs - warmup_ep
    use_pgd   = proto in _PGD_PROTOCOLS

    loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_tr), torch.LongTensor(y_tr)),
        batch_size=cfg.batch_size, shuffle=True, drop_last=False)

    base = TransformerDetector().to(DEVICE)
    opt  = torch.optim.AdamW(base.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    for ep in range(1, warmup_ep + 1):
        base.train()
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            loss = criterion(base(xb), yb)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(base.parameters(), cfg.grad_clip)
            opt.step()
    for p in base.parameters():
        p.requires_grad_(False)

    model    = TransformerWithLoRA(base).to(DEVICE)
    opt_lora = torch.optim.AdamW(model.lora_parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    best_cfx, patience = 0.0, 0
    es_limit = _ES_PATIENCE.get(proto, 3)
    torch.save(model.state_dict(), save_path)

    for ep in range(1, lora_ep + 1):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            x_adv = (pgd(model, xb, yb, eps_train, proto=proto) if use_pgd
                     else fgsm(model, xb, yb, eps_train, proto=proto))
            loss = criterion(model(xb), yb) + criterion(model(x_adv), yb)
            opt_lora.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.lora_parameters(), cfg.grad_clip)
            opt_lora.step()
        mc = _eval(model, X_v, y_v, eps=0.0, proto=proto, threshold=cfg.clf_threshold)
        ma = _eval(model, X_v, y_v, eps=eps_train, use_pgd=use_pgd, proto=proto, threshold=cfg.clf_threshold)
        cfx = mc['f1'] + ma['f1']
        if cfx > best_cfx:
            best_cfx, patience = cfx, 0
            torch.save(model.state_dict(), save_path)
        else:
            patience += 1
        if patience >= es_limit:
            break

    model.remove_all_hooks(); del model; gc.collect()
    return _load_lora_checkpoint(save_path)


csv_dir_temporal = cfg.data_dir / "raw"
temporal_dfs = _load_partition_temporal(csv_dir_temporal)

rows_temporal = []
for proto in R2_3B_PROTOS:
    df_p = temporal_dfs[proto]
    df_tr, df_v, df_te = _temporal_split(df_p)

    X_tr_raw, y_tr = _to_Xy(df_tr.drop(columns=["_ts"]))
    X_v_raw,  y_v  = _to_Xy(df_v.drop(columns=["_ts"]))
    X_te_raw, y_te = _to_Xy(df_te.drop(columns=["_ts"]))
    feat_names = df_tr.drop(columns=["_ts", _LABEL_COL]).select_dtypes(include=[np.number]).columns.tolist()

    col_med   = _fit_cleaner(X_tr_raw, feat_names)          # fit on temporal-train ONLY
    X_tr_c    = _apply_cleaner(X_tr_raw, col_med, feat_names)
    X_v_c     = _apply_cleaner(X_v_raw,  col_med, feat_names)
    X_te_c    = _apply_cleaner(X_te_raw, col_med, feat_names)
    X_tr_sm, y_tr_sm = _apply_smote(X_tr_c, y_tr, proto)

    qt_t   = QuantileTransformer(output_distribution='normal',
                                 n_quantiles=min(1000, len(X_tr_sm)), random_state=cfg.seed)
    X_tr_q = qt_t.fit_transform(X_tr_sm).astype(np.float32)
    X_v_q  = qt_t.transform(X_v_c).astype(np.float32)
    X_te_q = qt_t.transform(X_te_c).astype(np.float32)

    model_t = _train_arrays(proto, X_tr_q, y_tr_sm, X_v_q, y_v)
    m_clean = _eval(model_t, X_te_q, y_te, eps=0.0, proto=proto, threshold=cfg.clf_threshold)

    rows_temporal.append(dict(
        protocol=proto, n_train=len(X_tr_q), n_val=len(X_v_q), n_test=len(X_te_q),
        temporal_test_f1=m_clean['f1'],
        random_split_test_f1_ref=_RANDOM_SPLIT_F1_REF.get(proto, float('nan')),
        delta=m_clean['f1'] - _RANDOM_SPLIT_F1_REF.get(proto, float('nan')),
    ))
    print(f"  {proto:10s}  temporal test F1={m_clean['f1']:.4f}  "
          f"(random-split ref={_RANDOM_SPLIT_F1_REF.get(proto, float('nan')):.4f})")
    del model_t; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

df_temporal = pd.DataFrame(rows_temporal)
df_temporal.to_csv(RESULTS2 / "rev2_temporal_split_eval.csv", index=False)
print("saved -> rev2_temporal_split_eval.csv")