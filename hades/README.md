# `hades/` package scaffold

This mirrors the module boundaries used to describe HADES in the paper:

| Module | Paper section | Source cell(s) |
|---|---|---|
| `hades/data/` | §1.1 data pipeline, QuantileTransform, SMOTE | `scripts/02_data_pipeline_cic_ids_2018.py` |
| `hades/models/` | §3.1 TransformerDetector + LoRALayer, §3.3 SecureBERT wrapper | `scripts/03_model_definitions_tier_1_training.py`, `scripts/05_tier_2_tier_3_instantiation_evaluation.py` |
| `hades/training/` | Def 1.2 FGSM/PGD/APGD-CE, TRADES loss, two-phase training | `scripts/03_*.py`, `scripts/06_co_evolutionary_red_blue_training_pillar_2.py` |
| `hades/bandit/` | Exp3 (γ, c), strategy pool, entropy tracking | `scripts/06_*.py` |
| `hades/cascade/` | §3.3 tier routing, τ_esc1/τ_esc2/τ_cls, confidence fusion | `scripts/04_protocol_router_calibration_evaluation.py` |
| `hades/eval/` | `_eval()`, MCC/ECE/bootstrap CI, robustness matrix | `scripts/08_final_tables_pillars_1_2_3_ae_ablation.py`, `scripts/12_*_extra_metrics_*.py` |

**Status: scaffold only, no extracted logic yet.** Populating these with tested,
importable functions/classes (rather than notebook-global-dependent code) is future work —
do it incrementally, one module at a time, re-running the affected notebook cells against
the extracted module's output to confirm numerical parity before merging. Suggested order:
`data` → `models` → `cascade` → `bandit`/`training` → `eval`, since later modules depend on
the naming/shape conventions established by the earlier ones (see the code-API notes in
each script's docstring, e.g. `router.predict` returns `(preds, probs[:, 1])`,
`train_protocol` returns a checkpoint `Path` not a model object).
