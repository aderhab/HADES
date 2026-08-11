# Reproduction guide

Run `notebooks/hades_reproduction.ipynb` top to bottom (or the equivalent numbered files in
`scripts/`, in order). Each cell guards on a `CELL_N_DONE` flag from the previous one — do
not skip cells.

## Core pipeline (Cells 1–10)

| # | Cell | Produces |
|---|---|---|
| 1 | Config & Imports | `HADESConfig`, device setup |
| 2 | Data Pipeline (CIC-IDS-2018) | protocol-stratified train/val/test splits, QuantileTransform + SMOTE |
| 3 | Model Definitions + Tier-1 Training | `TransformerWithLoRA`, `ProtocolAutoencoder`, per-protocol Tier-1 checkpoints, unified/EAT baselines |
| 4 | Protocol Router, Calibration & Evaluation | Fig. 2, Fig. 8 (stratified vs. unified) |
| 5 | Tier-2 & Tier-3 Instantiation + Evaluation | SecureBERT Tier-2, ensemble Tier-3, Fig. 5 (latency) |
| 6 | Co-Evolutionary Red-Blue Training (Pillar 2) | Exp3 bandit, TRADES BlueAgent, TLA — Fig. 4, Fig. 9 |
| 7 | Pillar 2 — Full Strategy Robustness Evaluation | Fig. 3 (robustness heatmap) |
| 8 | Final Tables — Pillars 1/2/3 + AE Ablation | Table 1–4-equivalent CSVs, Fig. 6 |
| 9 | Paper Figures (patched) | every `fig*.png`/`.pdf` under `figures/paperfigures/` |
| 10 | Cross-Dataset Evaluation (CIC-IDS-2017) | Δ_total = Δ_dist + Δ_norm decomposition |

## Round-1 reviewer response cells (R-0 … R-9)

| Cell | Reviewer point | Notes |
|---|---|---|
| R-0 | shared helpers | run first |
| R-1 | R1.10, R4.1 | MCC, balanced accuracy, FPR, ECE |
| R-2 | R1.7, R2.6, R4.7 | cost-ratio (λ) sensitivity sweep |
| R-3 | R1.1 | Φ (mean) vs. worst-case strategy gap |
| R-4 | R2.4, R4.5 | feasibility-projected adversarial robustness |
| R-5 | R2.5, R4.9 | end-to-end latency/throughput under traffic mixes |
| R-6 | R1.4, R2.1, R4.4 | **RETRAIN** — LoRA rank sweep r∈{4,16,32} |
| R-7 | R2.2, R4.3, R4.6 | **RETRAIN** — component ablation, missing configs |
| R-8 | R1.5 | **RETRAIN** — TRADES variants vs. PGD-AT |
| R-9 | R1.6, R2.1 | Exp3 (γ, c) sensitivity — see R2-1 for the fuller multi-seed version |

Cells marked **RETRAIN** are GPU-heavy; budget accordingly (see runtime note below).

## Round-2 reviewer response cells (R2-0 … R2-6)

| Cell | Point | Notes |
|---|---|---|
| R2-0 | — | shared setup |
| R2-1 | Point 1 | multi-seed Exp3 (γ, c) grid — mean/std/collapse frequency |
| R2-2 | Point 2 | component ablation: (ii) stratified w/o LoRA, (vi) uniform-prior Exp3 |
| R2-3a | Point 3 | exact & near-duplicate audit across saved splits |
| R2-3b | Point 3 | temporal split rebuild + retrain + evaluate |
| R2-3c | Point 3 | feature-leakage audit (mutual information) |
| R2-3d | Point 3 | SMOTE before/after ablation |
| R2-4 | Point 4 | extended feasibility-projected adversarial robustness |
| R2-5 | Point 5 | controlled escalation-rate + percentile latency + batch-size + CPU stress test |
| R2-6 | Point 7 | cross-dataset adaptation: target-domain fine-tuning |

## Runtime (NVIDIA TITAN Xp, 12GB VRAM, 6 logical cores, 30GB RAM)

Tier-1 batch inference (256-sample batch): ~1.1 ms. Tier-2/Tier-3 (SecureBERT path):
~9.8 s per 256-sample batch (see `figures/fig5_routing_latency.png`). Full co-evolutionary
loop: 50 generations × 15 steps/gen per protocol. The `RETRAIN`-tagged cells and Cell 6 are
the dominant cost — expect a multi-hour run per protocol on comparable hardware; exact
wall-clock was not logged per-cell in the original run, so budget conservatively and check
GPU memory headroom before the `R-6`/`R-7`/`R-8` sweeps, which retrain several
configurations back-to-back.

## Verification items — resolved against the accepted manuscript (`paper/finalfinal.tex`)

All three items previously flagged as needing Adlen's confirmation are settled by the
Round-3 accepted text:

- **DNS/UDP_OTHER tier fractions**: `paper/finalfinal.tex` Table `tab:pillar3_adv` prints
  DNS = 98.45% / 1.55% and UDP_OTHER = 97.45% / 2.55% exactly, with an explicit caption note
  that one-decimal rounding (1.55%→1.6%) would *not* reproduce the reported E[c] — so the
  two-decimal precision is intentional, not a leftover sentinel. No code change needed.
- **Tier-1 F1 mean of 0.9438**: Table `tab:pillar3_tier_f1` footnote confirms this is
  deliberately computed over four protocols only (HTTP, DNS, TCP_OTHER, UDP_OTHER; SSH and
  FTP excluded for n<20 escalated samples), with the six-protocol mean (0.9613) also reported
  alongside for transparency. Intentional, documented in the manuscript itself.
- **τ\*_cls = λ/(λ+1) convention**: confirmed as a deliberate, consistently-used naming
  choice — the same form appears in Eq. `eq:bayes_threshold`, the escalation-threshold
  equation, the Algorithm~1 pseudocode, and the parameter table. It diverges from Elkan
  (2001)'s original label but is applied uniformly throughout the paper and the code
  (`HADESConfig.clf_threshold` = 5/6 matches exactly). No equation-level correction needed.

See `paper/README.md` for the full cross-check.
