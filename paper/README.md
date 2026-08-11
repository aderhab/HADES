# Paper source

`finalfinal.tex` — the accepted manuscript source (CMES Round-3), DOI
[10.32604/cmes.2026.086180](http://doi.org/10.32604/cmes.2026.086180).

## To compile

Two things are needed that are **not** included here:

1. **`Definitions/tsp` class + `Definitions/package` + `Definitions/unicode`** — Tech Science
   Press's proprietary CMES LaTeX template. Not redistributed (journal-owned); download the
   current CMES author template from the journal's submission portal and place its
   `Definitions/` folder next to `finalfinal.tex`.
2. **`fig/` directory** — the manuscript references figures in PDF form (plus two as PNG):

   | Referenced as | Source in this repo |
   |---|---|
   | `fig/fig1_hades_architecture.pdf` | `../figures/fig1_hades_architecture.png` |
   | `fig/fig2_tier1_performance.png` | `../figures/fig2_tier1_performance.png` (used directly) |
   | `fig/fig3_robustness_heatmap.pdf` | `../figures/fig3_robustness_heatmap.png` |
   | `fig/fig5_routing_latency.pdf` | `../figures/fig5_routing_latency.png` |
   | `fig/fig6_ae_ablation.PNG` | `../figures/fig6_ae_ablation.png` (used directly) |
   | `fig/fig6b_coevo_vs_static_delta.pdf` | `../figures/fig6b_coevo_vs_static_delta.png` |
   | `fig/fig7_bootstrap_ci.pdf` | `../figures/fig7_bootstrap_ci.png` |
   | `fig/fig8_pillar1_stratification_advantage.pdf` | `../figures/fig8_pillar1_stratification_advantage.png` |
   | `fig/fig9_coevo_hardening_recovery.pdf` | `../figures/fig9_coevo_hardening_recovery.png` |
   | `fig/fig10_pillar2_coevo_vs_static_vs_eat.pdf` | `../figures/fig10_pillar2_coevo_vs_static_vs_eat.png` |

   Only PNGs were provided to this tool, so the PDFs the manuscript actually
   `\includegraphics`-references are not yet in this repo. `scripts/09_paper_figures_patched.py`
   already saves both `.pdf` and `.png` per figure (see its `_save()` helper) — re-run that
   cell and copy the resulting PDFs from `results/paperfigures/` into `paper/fig/`, or export
   the PNGs to PDF, before compiling.

## Cross-checked against the code

Values in the manuscript that were used to build/verify this repo's `docs/REPRODUCE.md` and
`configs/hades_config.yaml`:

- $\tau^*_{\mathrm{cls}} = \lambda/(\lambda+1)$, $\tau_{\mathrm{esc}} = 1/(\lambda+1)$
  (Eq. `eq:bayes_threshold`, `eq:escalation_threshold`) — matches
  `HADESConfig.clf_threshold` / `esc_t1` exactly. This is a deliberate naming convention
  (defined explicitly in the paper and used consistently in the equation, Algorithm box, and
  Table~\ref{tab:...} parameter table) — **not** an error against Elkan (2001)'s original
  convention, just a different but internally consistent labeling.
- Table `tab:pillar3_adv`: DNS Tier-2 fraction = 1.55%, UDP\_OTHER = 2.55% — confirmed exact
  values as printed in the accepted manuscript (with an explicit note that one-decimal
  rounding, e.g. 1.55%→1.6%, does not reproduce the reported $\mathbb{E}[c]$).
- Table `tab:pillar3_tier_f1`: the Tier-1 F1 mean of 0.9438 is explicitly footnoted as
  computed over **four** protocols only (HTTP, DNS, TCP\_OTHER, UDP\_OTHER) — SSH and FTP
  excluded for $n{<}20$ escalated samples — with the six-protocol mean (0.9613) also reported
  alongside for transparency. This was intentional, not an oversight.
