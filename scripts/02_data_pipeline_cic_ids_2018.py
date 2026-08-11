"""
HADES reproduction -- Data Pipeline (CIC-IDS-2018)
Auto-exported from notebooks/hades_reproduction.ipynb (cell 2).
Run in numeric order -- each depends on globals from prior cells,
mirroring the notebook own execution-order guards (e.g. CELL_N_DONE).
"""

# ═══════════════════════════════════════════════════════════════════════════
# HADES — Cell 2: Data Pipeline (CIC-IDS-2018)
# Implements: §1.1 (D_p over X_p × Y), §3.1 (QuantileTransformer + SMOTE)
# ═══════════════════════════════════════════════════════════════════════════

if 'CELL_1_DONE' not in globals():
    raise RuntimeError("Run Cell 1 first (Config & Imports).")

import gc

# ── CIC-IDS-2018 native column exclusions ────────────────────────────────
_EXCLUDE = {
    'flow id', 'src ip', 'dst ip', 'timestamp', 'protocol',
    'id', 'attempted category',
}

_LABEL_COL  = 'Label'
_BENIGN_STR = 'Benign'

_LOG_TRANSFORM_FEATURES = {
    'Flow Bytes/s', 'Flow Packets/s', 'Fwd Packets/s', 'Bwd Packets/s',
    'Flow IAT Mean', 'Flow IAT Std', 'Flow IAT Max', 'Flow IAT Min',
    'Fwd IAT Total', 'Fwd IAT Mean', 'Fwd IAT Std', 'Fwd IAT Max', 'Fwd IAT Min',
    'Bwd IAT Total', 'Bwd IAT Mean', 'Bwd IAT Std', 'Bwd IAT Max', 'Bwd IAT Min',
    'Flow Duration', 'Bwd Packet Length Mean', 'Bwd Packet Length Std',
}

_PROTO_LABELS = {
    "http": [
        "DoS Hulk", "DoS Hulk - Attempted",
        "DoS GoldenEye", "DoS GoldenEye - Attempted",
        "DoS Slowloris", "DoS Slowloris - Attempted",
        "Infiltration - NMAP Portscan",
        "Infiltration - Communication Victim Attacker",
        "Infiltration - Dropbox Download",
        "Infiltration - Dropbox Download - Attempted",
        "Web Attack - Brute Force", "Web Attack - Brute Force - Attempted",
        "Web Attack - XSS", "Web Attack - XSS - Attempted",
        "Web Attack - SQL", "Web Attack - SQL - Attempted",
    ],
    "dns":      ["DDoS-HOIC"],
    "ssh":      ["SSH-BruteForce"],
    "ftp":      ["FTP-BruteForce - Attempted"],
    "tcpother": ["Botnet Ares", "Botnet Ares - Attempted"],
    "udpother": ["DDoS-LOIC-HTTP", "DDoS-LOIC-UDP", "DDoS-LOIC-UDP - Attempted"],
}

# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════

def _label_matches(label: str, keywords: list) -> bool:
    """True iff any keyword is a substring of label (case-insensitive).
    One-directional: keyword ⊂ label, to avoid short labels matching
    longer keyword strings.
    """
    label_up = label.strip().upper()
    return any(k.strip().upper() in label_up for k in keywords)


def _fit_cleaner(X_tr: np.ndarray, feature_names: list = None) -> np.ndarray:
    """Compute per-column medians from training data only.
    Returns col_medians for use with _apply_cleaner on any split.
    """
    X = X_tr.astype(np.float64)
    X[np.isinf(X)] = np.nan
    col_medians = np.nanmedian(X, axis=0)
    return np.where(np.isnan(col_medians), 0.0, col_medians)


def _apply_cleaner(X: np.ndarray, col_medians: np.ndarray,
                   feature_names: list = None) -> np.ndarray:
    """Apply median imputation + log1p using pre-computed train medians."""
    X = X.astype(np.float64)
    X[np.isinf(X)] = np.nan
    nan_mask = np.isnan(X)
    X[nan_mask] = np.take(col_medians, np.where(nan_mask)[1])
    if feature_names is not None:
        for j, name in enumerate(feature_names):
            if name in _LOG_TRANSFORM_FEATURES:
                X[:, j] = np.log1p(np.clip(X[:, j], 0.0, None))
    return np.clip(X, -3.4e38, 3.4e38).astype(np.float32)


def _to_Xy(df: pd.DataFrame):
    if df.empty:
        return np.empty((0, cfg.input_dim), dtype=np.float32), np.empty(0, dtype=int)
    y = (df[_LABEL_COL].str.lower() != _BENIGN_STR.lower()).astype(int).values
    X = (df.drop(columns=[_LABEL_COL])
           .select_dtypes(include=[np.number])
           .values.astype(np.float64))
    if X.shape[1] != cfg.input_dim:
        extra = df.drop(columns=[_LABEL_COL]).select_dtypes(include=[np.number]).columns.tolist()
        raise ValueError(
            f"_to_Xy: expected {cfg.input_dim} features, got {X.shape[1]}.\n"
            f"  Columns present: {extra[:10]}{'...' if len(extra) > 10 else ''}"
        )
    return X, y


# ═══════════════════════════════════════════════════════════════════════════
# Step 1+2 — Load raw CSVs and partition per protocol
# ═══════════════════════════════════════════════════════════════════════════

def _load_and_partition_streaming(csv_dir: Path) -> dict:
    files = sorted(csv_dir.glob('*TrafficForML_CICFlowMeter.csv'))
    if not files:
        files = sorted(csv_dir.glob('*.csv'))
    if not files:
        raise FileNotFoundError(
            f"No CSV files found in {csv_dir}\n"
            f"Expected CIC-IDS-2018 *TrafficForML_CICFlowMeter.csv files."
        )

    print(f"  Found {len(files)} CSV files  "
          f"(streaming, chunksize={cfg.csv_chunksize:,})")

    accum = {p: [] for p in cfg.protocols}
    accum['_benign'] = []
    cur_benign   = 0
    label_counts = {}
    total_rows   = 0

    for file_idx, file_path in enumerate(files):
        print(f"    [{file_idx+1}/{len(files)}]  {file_path.name[:60]}", end="", flush=True)
        file_rows = 0
        reader = pd.read_csv(file_path, chunksize=cfg.csv_chunksize, low_memory=False)
        for chunk in reader:
            chunk.columns = chunk.columns.str.strip()
            chunk.drop(
                columns=[c for c in chunk.columns if c.strip().lower() in _EXCLUDE],
                inplace=True, errors='ignore'
            )
            for col in chunk.columns:
                if col != _LABEL_COL:
                    chunk[col] = pd.to_numeric(chunk[col], errors='coerce')
            chunk[_LABEL_COL] = chunk[_LABEL_COL].astype(str).str.strip()
            chunk.dropna(subset=[_LABEL_COL], inplace=True)
            num_cols = chunk.select_dtypes(include=[np.number]).columns
            chunk[num_cols] = chunk[num_cols].astype(np.float32)
            for lbl, cnt in chunk[_LABEL_COL].value_counts().items():
                label_counts[lbl] = label_counts.get(lbl, 0) + int(cnt)
            file_rows += len(chunk)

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
                    proto_mask = atk_chunk[_LABEL_COL].apply(
                        lambda l: _label_matches(l, keywords))
                    proto_rows = atk_chunk[proto_mask]
                    if len(proto_rows) > 0:
                        accum[proto].append(proto_rows)
            del chunk
        print(f"  {file_rows:>9,} rows", flush=True)
        total_rows += file_rows
        gc.collect()

    print(f"\n  Total streamed: {total_rows:,} rows")
    print(f"\n  Label distribution (top 8):")
    for lbl, cnt in sorted(label_counts.items(), key=lambda x: x[1], reverse=True)[:8]:
        print(f"    {str(lbl):40s}  {cnt:>9,}  ({cnt/total_rows*100:5.2f}%)")

    benign_all = (pd.concat(accum.pop('_benign'), ignore_index=True)
                  if accum['_benign'] else pd.DataFrame())

    if benign_all.empty:
        raise RuntimeError(
            "No benign rows found in any CSV file.\n"
            f"  Expected label: '{_BENIGN_STR}' in column '{_LABEL_COL}'.\n"
            "  Check CSV files and label spelling."
        )

    n_each      = len(benign_all) // len(cfg.protocols)
    n_discarded = len(benign_all) - n_each * len(cfg.protocols)
    print(f"  Benign allocation: {n_each:,} per protocol × {len(cfg.protocols)} "
          f"= {n_each * len(cfg.protocols):,}  (discarded={n_discarded} — negligible)")
    # Equal allocation is more important than using every row.
    # Maximum loss: a handful of rows out of 900,000+ benign flows.

    rng        = np.random.default_rng(cfg.seed)
    benign_idx = rng.permutation(len(benign_all))

    result = {}
    for i, proto in enumerate(cfg.protocols):
        atk_df       = (pd.concat(accum[proto], ignore_index=True)
                        if accum[proto] else pd.DataFrame())
        benign_slice = benign_all.iloc[benign_idx[i * n_each:(i + 1) * n_each]]
        merged       = pd.concat([atk_df, benign_slice], ignore_index=True)
        for col in merged.columns:
            if col != _LABEL_COL:
                merged[col] = pd.to_numeric(merged[col], errors='coerce')
        n_atk = int((merged[_LABEL_COL].str.lower() != _BENIGN_STR.lower()).sum())
        n_ben = len(merged) - n_atk
        print(f"  {proto:12s}  atk={n_atk:>7,}  ben={n_ben:>7,}  "
              f"total={len(merged):>8,}")
        result[proto] = merged
        accum[proto]  = []
        del atk_df, benign_slice
        gc.collect()

    del benign_all
    gc.collect()
    return result


# ═══════════════════════════════════════════════════════════════════════════
# Step 3 — SMOTE oversampling
# ═══════════════════════════════════════════════════════════════════════════

def _apply_smote(X: np.ndarray, y: np.ndarray, proto: str) -> tuple:
    n_atk = int(y.sum())
    n_ben = int(len(y) - n_atk)
    n_min = min(n_atk, n_ben)
    n_maj = max(n_atk, n_ben)
    minority_class = 1 if n_atk <= n_ben else 0

    if n_min < cfg.smote_min_samples:
        print(f"  {proto:12s}  SMOTE skipped  "
              f"(minority class {minority_class}: {n_min} < {cfg.smote_min_samples})")
        return X, y

    ratio           = cfg.smote_overrides.get(proto, cfg.smote_max_ratio)
    target          = max(min(int(n_min * ratio), n_maj), n_min)
    effective_ratio = round(target / max(n_min, 1), 1)

    sm = SMOTE(
        sampling_strategy={minority_class: target},
        k_neighbors=min(5, n_min - 1),
        random_state=cfg.seed,
    )
    try:
        X_res, y_res = sm.fit_resample(X, y)
        new_count = int((y_res == minority_class).sum())
        print(f"  {proto:12s}  SMOTE  class {minority_class}: "
              f"{n_min:>7d} → {new_count:>7d}  "
              f"(requested={ratio}×  effective={effective_ratio}×)")
        return X_res, y_res
    except Exception as e:
        print(f"  {proto:12s}  SMOTE failed ({e}) — using original")
        return X, y


# ═══════════════════════════════════════════════════════════════════════════
# Step 4 — Per-protocol pipeline: split → clean → SMOTE → normalise → save
# ═══════════════════════════════════════════════════════════════════════════

def process_protocol(proto: str, df: pd.DataFrame):
    out_dir = cfg.data_dir / proto
    out_dir.mkdir(parents=True, exist_ok=True)

    X_raw, y  = _to_Xy(df)
    X_df      = df.drop(columns=[_LABEL_COL]).select_dtypes(include=[np.number])
    feat_names = X_df.columns.tolist()

    if X_df.shape[1] == 0:
        raise ValueError(f"[{proto}] No numeric features found after column exclusion.")

    if X_df.shape[1] != cfg.input_dim:
        raise ValueError(
            f"[{proto}] Feature dim mismatch: "
            f"expected {cfg.input_dim}, got {X_df.shape[1]}. "
            f"Check _EXCLUDE list and CSV columns."
        )

    (out_dir / "feature_names.txt").write_text("\n".join(feat_names))

    X_raw_f64 = X_raw.astype(np.float64)
    n_atk_raw = int(y.sum())
    n_ben_raw = int(len(y) - n_atk_raw)
    print(f"  {proto:12s}  raw: total={len(y):>7d}  atk={n_atk_raw}  ben={n_ben_raw}")

    # Split BEFORE cleaning so medians are computed on train data only.
    try:
        X_tv, X_te_raw, y_tv, y_te = train_test_split(
            X_raw_f64, y, test_size=0.15, random_state=cfg.seed, stratify=y)
        X_tr_raw, X_v_raw, y_tr, y_v = train_test_split(
            X_tv, y_tv, test_size=0.15/0.85, random_state=cfg.seed, stratify=y_tv)
    except ValueError:
        print(f"  {proto:12s}  ⚠️  stratify disabled (n={len(y)}, atk={int(y.sum())})")
        X_tv, X_te_raw, y_tv, y_te = train_test_split(
            X_raw_f64, y, test_size=0.15, random_state=cfg.seed)
        X_tr_raw, X_v_raw, y_tr, y_v = train_test_split(
            X_tv, y_tv, test_size=0.15/0.85, random_state=cfg.seed)

    col_medians = _fit_cleaner(X_tr_raw, feat_names)
    X_tr_clean  = _apply_cleaner(X_tr_raw, col_medians, feat_names)
    X_v_clean   = _apply_cleaner(X_v_raw,  col_medians, feat_names)
    X_te_clean  = _apply_cleaner(X_te_raw, col_medians, feat_names)

    X_tr, y_tr = _apply_smote(X_tr_clean, y_tr, proto)

    qt   = QuantileTransformer(
        output_distribution='normal',
        n_quantiles=min(1000, len(X_tr)),
        random_state=cfg.seed,
    )
    X_tr = qt.fit_transform(X_tr).astype(np.float32)
    X_v  = qt.transform(X_v_clean).astype(np.float32)
    X_te = qt.transform(X_te_clean).astype(np.float32)

    for split_name, arr in [
        ("X_train", X_tr), ("X_val", X_v),  ("X_test", X_te),
        ("y_train", y_tr), ("y_val", y_v),   ("y_test", y_te),
    ]:
        np.save(out_dir / f"{split_name}.npy", arr)
    joblib.dump(qt, cfg.scaler_path(proto))
    print(f"  {proto:12s}  Final Train Dim: {X_tr.shape}")


# ═══════════════════════════════════════════════════════════════════════════
# Run
# ═══════════════════════════════════════════════════════════════════════════

csv_dir = cfg.data_dir / "raw"
if not csv_dir.exists():
    raise FileNotFoundError(
        f"CSV directory not found: {csv_dir}\n"
        f"Place CIC-IDS-2018 *TrafficForML_CICFlowMeter.csv files at: {csv_dir}"
    )

print("HADES Cell 2 — Data Pipeline (CIC-IDS-2018)")
print(f"  source  : {csv_dir}")
print(f"  output  : {cfg.data_dir}/<protocol>/")
print(f"  splits  : 70 / 15 / 15  (train / val / test)")
print(f"  norm    : log1p({len(_LOG_TRANSFORM_FEATURES)} features) "
      f"→ QuantileTransformer → N(0,1)  (§1.1)")
print(f"  smote   : max_ratio={cfg.smote_max_ratio}×, "
      f"min_samples={cfg.smote_min_samples}")
print()

print("Loading CSVs...")
proto_dfs = _load_and_partition_streaming(csv_dir)

sample_df = next((df for df in proto_dfs.values()
                  if df is not None and not df.empty and len(df) > 10), None)
if sample_df is None:
    raise RuntimeError("All protocol DataFrames are empty after streaming.")

sample_X, _ = _to_Xy(sample_df)
if sample_X.shape[1] != cfg.input_dim:
    raise ValueError(
        f"Feature dim mismatch after loading: "
        f"got {sample_X.shape[1]}, expected {cfg.input_dim}."
    )

total = sum(len(v) for v in proto_dfs.values())
print(f"Loaded {total:,} flows → {len(proto_dfs)} protocol strata")
print(f"Feature dim: {sample_X.shape[1]}  ✓  (d={cfg.input_dim}, §1.1)\n")
print(f"{'Protocol':12s}  {'raw total':>10s}  {'train shape':>14s}")
print("─" * 50)

set_seed()   # single seed before the protocol loop
for proto in cfg.protocols:
    df_p = proto_dfs.pop(proto, None)
    if df_p is None or df_p.empty or len(df_p) < 50:
        print(f"  {proto:12s}  ⚠️  too few samples — skipping")
        continue
    process_protocol(proto, df_p)
    del df_p
    gc.collect()
del proto_dfs

print()
print("✓ All protocols saved to disk.")
print(f"  Each protocol dir contains:")
print(f"    X_train.npy  X_val.npy  X_test.npy")
print(f"    y_train.npy  y_val.npy  y_test.npy")
print(f"    qt_scaler.pkl  feature_names.txt")

CELL_2_DONE = True
print("\nCELL_2_DONE = True")