"""
HADES reproduction -- R-4 — Feasibility-projected adversarial robustness  *(R2.4, R4.5)*
Auto-exported from notebooks/hades_reproduction.ipynb (cell 15).
Run in numeric order -- each depends on globals from prior cells,
mirroring the notebook own execution-order guards (e.g. CELL_N_DONE).
"""

FEAS_PROTOS = ["http", "tcpother"]
FEAS_EPS    = 0.1
afns = _make_attack_fns(FEAS_EPS)
rows = []
for proto in FEAS_PROTOS:
    X, y = _load_test(proto, n=2000)
    lo = X[y == 0].min(axis=0); hi = X[y == 0].max(axis=0)
    Xt = torch.FloatTensor(X).to(DEVICE); yt = torch.LongTensor(y).to(DEVICE)
    model = router.models.get(proto)
    for s in ["FGSM", "PGD-20", "APGD-CE"]:
        Xadv   = _to_np(afns[s](model, Xt, yt))
        p_unc  = _c7_batched_preds(model, torch.as_tensor(Xadv, dtype=torch.float32, device=DEVICE))
        f1_unc = f1_score(y, np.asarray(p_unc), zero_division=0)
        Xfeas  = np.clip(Xadv, lo, hi)
        p_fea  = _c7_batched_preds(model, torch.as_tensor(Xfeas, dtype=torch.float32, device=DEVICE))
        f1_fea = f1_score(y, np.asarray(p_fea), zero_division=0)
        rows.append(dict(protocol=proto, attack=s,
                         f1_unconstrained=f1_unc, f1_feasible=f1_fea, delta=f1_fea - f1_unc))
df_feas = pd.DataFrame(rows)
print(df_feas.to_string(index=False,
      formatters={c: "{:.4f}".format for c in ["f1_unconstrained", "f1_feasible", "delta"]}))
df_feas.to_csv(RESULTS / "rev_feasibility.csv", index=False)
print("saved -> rev_feasibility.csv")