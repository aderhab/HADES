"""
HADES reproduction -- R-5 — End-to-end latency / throughput under traffic mixes  *(R2.5, R4.9)*
Auto-exported from notebooks/hades_reproduction.ipynb (cell 16).
Run in numeric order -- each depends on globals from prior cells,
mirroring the notebook own execution-order guards (e.g. CELL_N_DONE).
"""

MIXES = {"normal_heavy": 0.9, "attack_heavy": 0.5, "adv_heavy": 0.1}   # benign fraction
t_cls, t_esc = cfg.clf_threshold, 1.0 / (cfg.lambda_cost + 1)

proto0 = PROTOCOLS[0]
Xb, _ = _load_test(proto0, n=4096)
try:
    c1 = float(_bench_latency(router.models.get(proto0), Xb, DEVICE))
except Exception as e:
    c1 = C1_MS; print("  _bench_latency fallback:", e)
c2 = C2_MS

rows = []
for mix, benign_frac in MIXES.items():
    escs = []
    for proto in PROTOCOLS:
        X, y = _load_test(proto)
        p = _probs(proto, X)
        ben, atk = p[y == 0], p[y == 1]
        n = min(len(ben), len(atk)) or 1
        k_ben = int(benign_frac * 2 * n); k_atk = 2 * n - k_ben
        pp = np.concatenate([ben[:k_ben], atk[:k_atk]]) if len(ben) and len(atk) else p
        escs.append(float(((pp >= t_esc) & (pp < t_cls)).mean()))
    esc = float(np.mean(escs)); Ec = (1 - esc) * c1 + esc * c2
    rows.append(dict(mix=mix, benign_frac=benign_frac, esc_pct=100 * esc,
                     E_c_ms=Ec, throughput_fps=1000.0 / Ec * cfg.batch_size))
df_lat = pd.DataFrame(rows)
print(f"c1={c1:.3f} ms  c2={c2:.1f} ms  batch={cfg.batch_size}")
print(df_lat.to_string(index=False,
      formatters={c: "{:.2f}".format for c in ["esc_pct", "E_c_ms", "throughput_fps"]}))
if torch.cuda.is_available():
    print(f"peak GPU mem: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
df_lat.to_csv(RESULTS / "rev_latency_mixes.csv", index=False)
print("saved -> rev_latency_mixes.csv")