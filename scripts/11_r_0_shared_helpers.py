"""
HADES reproduction -- R-0 — shared helpers
Auto-exported from notebooks/hades_reproduction.ipynb (cell 11).
Run in numeric order -- each depends on globals from prior cells,
mirroring the notebook own execution-order guards (e.g. CELL_N_DONE).
"""

import numpy as np, pandas as pd
from sklearn.metrics import matthews_corrcoef, balanced_accuracy_score, f1_score
import shutil

RESULTS = cfg.results_dir
C1_MS, C2_MS = 1.415, 11986.4          # measured Tier-1 / Tier-2 latency (Cell 7)

def _to_np(t):
    """Attack fns / model outputs may be CUDA tensors -> always host float32 ndarray."""
    if isinstance(t, torch.Tensor):
        return t.detach().cpu().numpy().astype(np.float32)
    return np.asarray(t, dtype=np.float32)

def _load_test(proto, n=None, seed=cfg.seed):
    X = np.load(cfg.data_path(proto, "X_test")).astype(np.float32)
    y = np.load(cfg.data_path(proto, "y_test")).astype(int)
    if n and n < len(X):
        idx = np.random.default_rng(seed).choice(len(X), n, replace=False)
        X, y = X[idx], y[idx]
    return X, y

def _proto_threshold(proto):
    """Calibrated per-protocol threshold from the Cell-3 `thresholds` dict
    (values are dicts keyed by 'threshold'); Bayes-optimal cfg.clf_threshold fallback."""
    for name in ("thresholds", "THRESHOLDS", "calibrated_thresholds"):
        d = globals().get(name)
        if isinstance(d, dict) and proto in d:
            v = d[proto]
            if isinstance(v, dict):
                v = v.get("threshold", v.get("tau_cls", v.get("tau")))
            if isinstance(v, (int, float)):
                return float(v)
    return float(cfg.clf_threshold)

def _probs(proto, X):
    """p(y=1|x) from the deployed router.
    router.predict -> (preds in {0,1}^n, probs in [0,1]^{n x 2}); take column 1."""
    _, probs = router.predict(X, proto)
    p = np.asarray(probs, dtype=float)
    return (p[:, 1] if p.ndim == 2 else p).ravel()

print("R-0 helpers ready. PROTOCOLS =", list(PROTOCOLS))

CKPT_BAK = cfg.models_dir / "tier1_backup"
if not CKPT_BAK.exists():
    shutil.copytree(cfg.models_dir / "tier1", CKPT_BAK)
def _restore_ckpts():
    shutil.rmtree(cfg.models_dir / "tier1")
    shutil.copytree(CKPT_BAK, cfg.models_dir / "tier1")
    print("checkpoints restored from tier1_backup")