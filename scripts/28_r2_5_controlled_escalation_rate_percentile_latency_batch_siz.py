"""
HADES reproduction -- R2-5 — Controlled escalation-rate + percentile latency + batch-size + CPU stress test  (Point 5)
Auto-exported from notebooks/hades_reproduction.ipynb (cell 28).
Run in numeric order -- each depends on globals from prior cells,
mirroring the notebook own execution-order guards (e.g. CELL_N_DONE).
"""

import time as _time

R2_5_ESC_RATES = [0.01, 0.05, 0.10, 0.25, 0.50]
R2_5_BATCHES   = [64, 256, 1024]
R2_5_N_TRIALS  = 20
R2_5_PROTO     = "http"

def _build_batch_at_esc_rate(proto, esc_rate, batch_size, seed=0):
    X, y = _load_test(proto)
    p = _probs(proto, X)
    esc_mask   = (p >= cfg.esc_t1) & (p < cfg.clf_threshold)
    other_mask = ~esc_mask
    rng   = np.random.default_rng(seed)
    n_esc = int(round(esc_rate * batch_size))
    n_oth = batch_size - n_esc
    esc_pool, oth_pool = np.where(esc_mask)[0], np.where(other_mask)[0]
    esc_idx = rng.choice(esc_pool, size=n_esc, replace=(len(esc_pool) < n_esc)) if n_esc > 0 else np.array([], dtype=int)
    oth_idx = rng.choice(oth_pool, size=n_oth, replace=(len(oth_pool) < n_oth)) if n_oth > 0 else np.array([], dtype=int)
    idx = np.concatenate([esc_idx, oth_idx])
    rng.shuffle(idx)
    return X[idx]

# ── §1: controlled escalation rate x batch size, percentile E2E latency ──
rows_esc = []
for esc_rate in R2_5_ESC_RATES:
    for bs in R2_5_BATCHES:
        lat_ms, realized_esc = [], []
        for trial in range(R2_5_N_TRIALS):
            Xb = _build_batch_at_esc_rate(R2_5_PROTO, esc_rate, bs, seed=trial)
            orchestrator.reset_stats()
            if torch.cuda.is_available(): torch.cuda.synchronize()
            t0 = _time.perf_counter()
            orchestrator.predict_batch(Xb, R2_5_PROTO)
            if torch.cuda.is_available(): torch.cuda.synchronize()
            lat_ms.append((_time.perf_counter() - t0) * 1000)
            _, t2p, t3p = orchestrator.tier_pcts(bs)
            realized_esc.append((t2p + t3p) / 100.0)
        lat_ms = np.array(lat_ms)
        rows_esc.append(dict(
            esc_rate_target=esc_rate, batch_size=bs,
            esc_rate_realized=float(np.mean(realized_esc)),
            p50_ms=float(np.percentile(lat_ms, 50)),
            p95_ms=float(np.percentile(lat_ms, 95)),
            p99_ms=float(np.percentile(lat_ms, 99)),
            mean_ms=float(lat_ms.mean()), std_ms=float(lat_ms.std()),
            throughput_fps=float(bs / (lat_ms.mean() / 1000.0)),
        ))
        print(f"  esc={esc_rate:<5} bs={bs:<5} p50={rows_esc[-1]['p50_ms']:.1f}ms "
              f"p99={rows_esc[-1]['p99_ms']:.1f}ms  throughput={rows_esc[-1]['throughput_fps']:.0f} fps")

df_esc = pd.DataFrame(rows_esc)
df_esc.to_csv(RESULTS2 / "rev2_escalation_stress.csv", index=False)
print("saved -> rev2_escalation_stress.csv")

# ── §2: Tier-1 batch-size sensitivity (throughput scaling) ──────────────
BS_SWEEP = [1, 16, 64, 256, 1024, 4096]
Xb_ref, _ = _load_test(R2_5_PROTO, n=max(BS_SWEEP))
t1_model  = router.models.get(R2_5_PROTO)

rows_bs = []
for bs in BS_SWEEP:
    ms_per_batch, us_per_sample = _bench_latency(t1_model, Xb_ref, DEVICE, batch_size=bs)
    rows_bs.append(dict(batch_size=bs, ms_per_batch=ms_per_batch, us_per_sample=us_per_sample,
                        throughput_fps=1000.0 / ms_per_batch * bs))
    print(f"  T1 bs={bs:<5}  {ms_per_batch:8.3f} ms/batch  "
          f"{us_per_sample:8.2f} us/sample  {rows_bs[-1]['throughput_fps']:>10,.0f} fps")

df_bs = pd.DataFrame(rows_bs)
df_bs.to_csv(RESULTS2 / "rev2_batchsize_sensitivity.csv", index=False)
print("saved -> rev2_batchsize_sensitivity.csv")

# ── §3: CPU-only Tier-1 latency ──────────────────────────────────────────
cpu_dev   = torch.device("cpu")
t1_cpu    = copy.deepcopy(t1_model).to(cpu_dev)
Xb_cpu, _ = _load_test(R2_5_PROTO, n=256)
try:
    cpu_ms, cpu_us = _bench_latency(t1_cpu, Xb_cpu, cpu_dev, batch_size=256, n_runs=20)
    print(f"  T1 CPU-only  256-batch: {cpu_ms:.2f} ms  ({cpu_us:.1f} us/sample)  "
          f"vs GPU {C1_MS:.3f} ms  -> {cpu_ms / max(C1_MS, 1e-6):.1f}x slower")
    pd.DataFrame([dict(device="cpu", batch_size=256, ms_per_batch=cpu_ms, us_per_sample=cpu_us),
                  dict(device="gpu", batch_size=256, ms_per_batch=C1_MS, us_per_sample=C1_MS*1000/256)]
                ).to_csv(RESULTS2 / "rev2_cpu_vs_gpu_latency.csv", index=False)
    print("saved -> rev2_cpu_vs_gpu_latency.csv")
except Exception as e:
    print(f"  CPU benchmark failed: {e}")
del t1_cpu; gc.collect()