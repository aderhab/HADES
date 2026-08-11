"""
HADES reproduction -- R2-6 — Cross-dataset adaptation: target-domain fine-tuning  (Point 7)
Auto-exported from notebooks/hades_reproduction.ipynb (cell 29).
Run in numeric order -- each depends on globals from prior cells,
mirroring the notebook own execution-order guards (e.g. CELL_N_DONE).
"""

R2_6_PROTOS  = list(PROTOCOLS)
R2_6_FRACS   = [0.01, 0.05, 0.10]
R2_6_EPOCHS  = 8
R2_6_SEED    = 42
R2_6_TESTFRAC = 0.50   # fixed held-out target-test share, shared across fracs

def _finetune_lora(model, X_tr, y_tr, n_epochs=R2_6_EPOCHS):
    for p in model.parameters():
        p.requires_grad_(False)
    for name, p in model.named_parameters():
        if "lora_" in name.lower():
            p.requires_grad_(True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=cfg.lr, weight_decay=cfg.weight_decay)
    w = _class_weights(y_tr)
    criterion = nn.CrossEntropyLoss(weight=w)
    loader = DataLoader(TensorDataset(torch.FloatTensor(X_tr), torch.LongTensor(y_tr)),
                        batch_size=min(cfg.batch_size, max(len(X_tr) // 2, 1)),
                        shuffle=True, drop_last=False)
    model.train()
    for ep in range(n_epochs):
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            loss = criterion(model(xb), yb)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], cfg.grad_clip)
            opt.step()
    return model

rows_adapt = []
for proto in R2_6_PROTOS:
    qt_18 = joblib.load(cfg.scaler_path(proto))
    X_B, y_B, n_B = _load_cond_b(proto, qt_18)
    if X_B is None or n_B < 200:
        print(f"  {proto:10s}  skipped — insufficient CIC-2017 Condition-B data (n={n_B})")
        continue

    rng = np.random.default_rng(R2_6_SEED)
    idx = rng.permutation(n_B)
    n_test = int(n_B * R2_6_TESTFRAC)
    test_idx, pool_idx = idx[:n_test], idx[n_test:]
    X_test, y_test = X_B[test_idx], y_B[test_idx]
    X_pool, y_pool = X_B[pool_idx], y_B[pool_idx]

    zero_shot_model = _load_lora_checkpoint(cfg.model_path(proto))
    m0 = _eval(zero_shot_model, X_test, y_test, eps=0.0, proto=proto, threshold=cfg.clf_threshold)
    rows_adapt.append(dict(protocol=proto, frac=0.0, n_adapt=0,
                           n_target_test=n_test, f1=m0['f1'], is_zero_shot=True))
    print(f"  {proto:10s}  zero-shot           F1={m0['f1']:.4f}  (n_test={n_test})")
    del zero_shot_model; gc.collect()

    for frac in R2_6_FRACS:
        n_adapt = max(int(len(X_pool) * frac), 10)
        n_adapt = min(n_adapt, len(X_pool))
        a_idx = rng.choice(len(X_pool), n_adapt, replace=False)
        X_a, y_a = X_pool[a_idx], y_pool[a_idx]
        if len(np.unique(y_a)) < 2:
            print(f"  {proto:10s}  frac={frac:<5}  skipped — single-class adaptation sample")
            continue

        model_ft = _load_lora_checkpoint(cfg.model_path(proto))
        model_ft = _finetune_lora(model_ft, X_a, y_a)
        m = _eval(model_ft, X_test, y_test, eps=0.0, proto=proto, threshold=cfg.clf_threshold)
        rows_adapt.append(dict(protocol=proto, frac=frac, n_adapt=n_adapt,
                               n_target_test=n_test, f1=m['f1'], is_zero_shot=False))
        print(f"  {proto:10s}  frac={frac:<5} n_adapt={n_adapt:<5}  F1={m['f1']:.4f}  "
              f"(delta vs zero-shot = {m['f1'] - m0['f1']:+.4f})")
        del model_ft; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

df_adapt = pd.DataFrame(rows_adapt)
df_adapt.to_csv(RESULTS2 / "rev2_cross_dataset_adaptation.csv", index=False)
print("saved -> rev2_cross_dataset_adaptation.csv")