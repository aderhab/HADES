"""
HADES reproduction -- R-7 — Component ablation, missing configs only  *(R2.2, R4.3, R4.6)*  — **RETRAIN**
Auto-exported from notebooks/hades_reproduction.ipynb (cell 18).
Run in numeric order -- each depends on globals from prior cells,
mirroring the notebook own execution-order guards (e.g. CELL_N_DONE).
"""

EPS_A = 0.1
afns = _make_attack_fns(EPS_A)
abl = []
_orig_rank = cfg.lora_rank

# (iii) LoRA clean-only  (eps_override=0.0 -> no adversarial term)
for proto in PROTOCOLS:
    save_path = train_protocol(proto, force=True, eps_override=0.0)  # returns Path
    model     = _load_lora_checkpoint(save_path)
    X, y  = _load_test(proto, n=2000)
    Xt = torch.FloatTensor(X).to(DEVICE); yt = torch.LongTensor(y).to(DEVICE)
    abl.append(dict(config="iii_lora_clean_only", protocol=proto,
                    phi=_eval_phi_at_eps(model, proto, Xt, yt, y, afns,
                                         STRATEGY_NAMES, EXP3_WEIGHTS, N_STRATEGIES)))
_restore_ckpts()

# (vii) Tier-1-only cascade (no SecureBERT, no ensemble)
for proto in PROTOCOLS:
    X, y = _load_test(proto)
    pred = (_probs(proto, X) >= cfg.clf_threshold).astype(int)
    abl.append(dict(config="vii_no_t2_t3", protocol=proto, phi=f1_score(y, pred, zero_division=0)))

# (ii) stratified, NO LoRA -- enable once you confirm the warmup/base checkpoint suffix:
# for proto in PROTOCOLS:
#     base = TransformerDetector().to(DEVICE)
#     base.load_state_dict(torch.load(cfg.model_path(proto, "warmup")))   # confirm suffix name
#     X, y = _load_test(proto, n=2000)
#     Xt = torch.FloatTensor(X).to(DEVICE); yt = torch.LongTensor(y).to(DEVICE)
#     per = []
#     for s in STRATEGY_NAMES:
#         Xadv = _to_np(afns[s](base, Xt, yt))
#         per.append(f1_score(y, np.asarray(_c7_batched_preds(base, torch.as_tensor(Xadv, dtype=torch.float32, device=DEVICE))), zero_division=0))
#     abl.append(dict(config="ii_strat_no_lora", protocol=proto, phi=float(np.mean(per))))

cfg.lora_rank = _orig_rank
df_abl = pd.DataFrame(abl)
print(df_abl.to_string(index=False, formatters={"phi": "{:.4f}".format}))
df_abl.to_csv(RESULTS / "rev_component_ablation.csv", index=False)
print("saved -> rev_component_ablation.csv   (merge with i/iv/v from Cells 6-7)")