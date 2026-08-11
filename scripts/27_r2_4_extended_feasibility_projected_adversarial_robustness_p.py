"""
HADES reproduction -- R2-4 — Extended feasibility-projected adversarial robustness  (Point 4)
Auto-exported from notebooks/hades_reproduction.ipynb (cell 27).
Run in numeric order -- each depends on globals from prior cells,
mirroring the notebook own execution-order guards (e.g. CELL_N_DONE).
"""

FEAS_PROTOS2 = list(PROTOCOLS)
FEAS_EPS2    = [0.05, 0.10, 0.30]
FEAS_ATTACKS = ["FGSM", "PGD-20", "APGD-CE"]

rows_feas2 = []
for eps in FEAS_EPS2:
    afns = _make_attack_fns(eps)
    for proto in FEAS_PROTOS2:
        X, y = _load_test(proto, n=2000)
        lo = X[y == 0].min(axis=0); hi = X[y == 0].max(axis=0)
        Xt = torch.FloatTensor(X).to(DEVICE); yt = torch.LongTensor(y).to(DEVICE)
        model = router.models.get(proto)
        for s in FEAS_ATTACKS:
            Xadv   = _to_np(afns[s](model, Xt, yt))
            p_unc  = _c7_batched_preds(model, torch.as_tensor(Xadv, dtype=torch.float32, device=DEVICE))
            f1_unc = f1_score(y, np.asarray(p_unc), zero_division=0)
            Xfeas  = np.clip(Xadv, lo, hi)
            p_fea  = _c7_batched_preds(model, torch.as_tensor(Xfeas, dtype=torch.float32, device=DEVICE))
            f1_fea = f1_score(y, np.asarray(p_fea), zero_division=0)
            rows_feas2.append(dict(eps=eps, protocol=proto, attack=s,
                                   f1_unconstrained=f1_unc, f1_feasible=f1_fea,
                                   delta=f1_fea - f1_unc))
        print(f"  eps={eps}  {proto:10s}  done")

df_feas2 = pd.DataFrame(rows_feas2)
print(df_feas2.pivot_table(index=["protocol","attack"], columns="eps", values="delta")
      .to_string(formatters=[lambda v: f"{v:.4f}"]*len(FEAS_EPS2)))
df_feas2.to_csv(RESULTS2 / "rev2_feasibility_extended.csv", index=False)
print("saved -> rev2_feasibility_extended.csv")