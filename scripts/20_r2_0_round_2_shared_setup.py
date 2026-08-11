"""
HADES reproduction -- R2-0 — Round-2 shared setup
Auto-exported from notebooks/hades_reproduction.ipynb (cell 20).
Run in numeric order -- each depends on globals from prior cells,
mirroring the notebook own execution-order guards (e.g. CELL_N_DONE).
"""

import itertools, gc, copy
from scipy.spatial import cKDTree

for _sym in ("CELL_1_DONE", "CELL_2_DONE"):
    assert _sym in globals(), f"Run original Cells 1-10 first ({_sym} missing)."

for _sym in ("router", "orchestrator", "tier2", "cfg", "DEVICE", "PROTOCOLS",
             "STRATEGY_POOL", "STRATEGY_NAMES", "N_STRATEGIES", "EXP3_WEIGHTS",
             "RedAgent", "BlueAgent", "ExperienceBuffer", "TransformerDetector",
             "TransformerWithLoRA", "train_protocol", "_load_lora_checkpoint",
             "_make_attack_fns", "_eval_phi_at_eps", "_bench_latency",
             "_load_test", "_probs", "_to_np", "RESULTS", "_coevo_run",
             "_subsample_train", "_load_cond_b", "_eval_condition", "_clean_X",
             "_to_Xy", "_EXCLUDE", "_LABEL_COL", "_BENIGN_STR", "_PROTO_LABELS",
             "_label_matches", "_LOG_TRANSFORM_FEATURES", "_fit_cleaner",
             "_apply_cleaner", "_apply_smote", "_ES_PATIENCE", "K",
             "_restore_ckpts", "set_seed", "fgsm", "pgd", "_class_weights", "_eval"):
    assert _sym in globals(), (
        f"Run R-0..R-9 (and Cells 1-10) in this kernel first — {_sym} missing.")

RESULTS2 = cfg.results_dir
print("R2-0 ready — round-2 (second review round) experiment cells can run.")