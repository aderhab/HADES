# Checkpoints

LoRA adapter weights (Tier 1: ~12,968 trainable params/protocol; Tier 2 SecureBERT LoRA
r=16) are produced by `scripts/03_*.py` and `scripts/05_*.py` and saved under
`checkpoints/tier1/<protocol>/` and `checkpoints/tier2/`.

Not committed to this repo (large binaries). Recommended: attach as assets on a tagged
GitHub Release (e.g. `v1.0-cmes`), or archive alongside the code on Zenodo for a citable
DOI, and link both from the top-level README.

Reload with `_load_lora_checkpoint(save_path)` — note `train_protocol(...)` returns the
checkpoint `Path`, not a loaded model object; you must reload explicitly (see the code-API
notes in `scripts/03_model_definitions_tier_1_training.py`).
