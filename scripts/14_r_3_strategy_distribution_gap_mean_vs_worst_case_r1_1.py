"""
HADES reproduction -- R-3 — Strategy-distribution gap: Φ (mean) vs worst-case  *(R1.1)*
Auto-exported from notebooks/hades_reproduction.ipynb (cell 14).
Run in numeric order -- each depends on globals from prior cells,
mirroring the notebook own execution-order guards (e.g. CELL_N_DONE).
"""

EPS_GAP = 0.1
afns = _make_attack_fns(EPS_GAP)
rows = []
for proto in PROTOCOLS:
    X, y = _load_test(proto, n=2000)
    Xt = torch.FloatTensor(X).to(DEVICE); yt = torch.LongTensor(y).to(DEVICE)
    model = router.models.get(proto)
    per = {}
    for s in STRATEGY_NAMES:
        Xadv  = _to_np(afns[s](model, Xt, yt))
        preds = _c7_batched_preds(model, torch.as_tensor(Xadv, dtype=torch.float32, device=DEVICE))
        per[s] = f1_score(y, np.asarray(preds), zero_division=0)
    vals = np.array(list(per.values()))
    rows.append(dict(protocol=proto, phi_mean=vals.mean(), worst_case=vals.min(),
                     gap=vals.mean() - vals.min(),
                     worst_strategy=STRATEGY_NAMES[int(vals.argmin())]))
df_gap = pd.DataFrame(rows)
print(df_gap.to_string(index=False,
      formatters={c: "{:.4f}".format for c in ["phi_mean", "worst_case", "gap"]}))
print(f"\nMax phi-vs-worst gap: {df_gap['gap'].max():.4f}")
df_gap.to_csv(RESULTS / "rev_sdr_gap.csv", index=False)
print("saved -> rev_sdr_gap.csv")