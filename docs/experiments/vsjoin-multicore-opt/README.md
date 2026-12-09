# BriskFlow / VSJoin Multicore Optimization & 4-Family Experimental Archive

This directory archives the complete development progress, verified benchmark datasets (JSON), reproducible scripts, publication-ready figures (`fig1`–`fig12` PNG + vector PDF), LaTeX `booktabs` tables, and stage-by-stage technical reports for branch `feat/vsjoin-multicore-opt`.

## Directory Layout

- `reports/` — Stage-by-stage engineering & evaluation reports:
  - [`stage4_orthogonal_report.md`](reports/stage4_orthogonal_report.md): Orthogonal Local × Global × Layout index matrix & async compaction ablation
  - [`stage4_figures_gallery.md`](reports/stage4_figures_gallery.md): Figures `fig1`–`fig6` gallery
  - [`stage5_adaptive_and_app_eval.md`](reports/stage5_adaptive_and_app_eval.md): Cost-Based Adaptive L1/L2 selector + live `auto-research-report` 145-PR A/B evaluation
  - [`stage6_4family_complete_report.md`](reports/stage6_4family_complete_report.md): 4-family related-work taxonomy, faithful official `delftdata/s3j-adaptive-similarity-joins` 2-layer S3J + Lock-Free EBR ClusterJoin port, and 162-run unified benchmark
  - [`stage7_vldb_gap_closer_report.md`](reports/stage7_vldb_gap_closer_report.md): Dimension-aware ADAPTIVE selector (`d=128..1536`), 100K stream (50K–100K active windows), 768D/1536D LLM embeddings, kernel/microarchitectural ablation, and Intel Core i7-12700KF (`x86_64 AVX2/FMA`) cross-architecture verification
- `data/` — Oracle-verified raw benchmark JSONs (all 100% Precision, 0 Duplicates):
  - `stage6_4family_summary.json` (162 runs on Kunpeng-920 ARM64)
  - `stage7_vldb_summary.json` (52 runs on Kunpeng-920 ARM64: 384D adaptive check, 768D/1536D LLM, 100K stream / 50K–100K active windows, factor ablation)
  - `s7d_breakdown.json` (Phase breakdown counters for Stage 7D)
  - `x86_4family_summary.json` (36 runs on Intel Core i7-12700KF x86_64 AVX2/FMA)
- `figures/` — Publication-ready 300-DPI PNG + vector PDF figures (`fig1`–`fig12`) and LaTeX `booktabs` tables (`stage4_latex_tables.tex`, `stage6_4family_latex_tables.tex`, `stage7_vldb_latex_tables.tex`).
- `scripts/` — Benchmark drivers and plotting scripts (plus `stage6_complete_4family_bench.py` copied from the remote review folder).

## Headline Verification Summary

- **Correctness & Safety**: All contract tests (`shared_window_contracts`, `vsjoin_layered_contracts`, `partitioned_window_contracts`, 16-thread watermark stress) verified under Clang **ASan + UBSan + LSan** and **TSan** (0 errors, 0 leaks, 0 data races). All 250+ benchmark runs verified against exact Float64 Oracle (**Precision = 100.00%, Duplicates = 0**).
- **Large-Scale Active Window (`100K` stream, `100K` active, ARM64 `P=32`)**: `vs_bf_ivfq` **53.3K/s** (`33.2×` vs `shared_bf`, `16.9×` vs official 2-layer `s3j`, `16.2×` vs lock-free `cluster_exact`, `5.4×` vs `shared_ivf`, `1.65×` vs `shared_hnsw`, `R=99.99%`).
- **High-Dim LLM Embeddings (`768D` / `1536D`, ARM64 `P=32`)**: **94.6K/s** (`768D`, `7.0×` vs `s3j`, `R=100%`) and **57.8K/s** (`1536D`, `7.8×` vs `s3j`, `R=100%`).
- **Skew + Concept Drift (`P=16`)**: **137.9K/s** (`10.5×` vs `s3j`, `8.3×` vs lock-free `cluster_exact`, `5.2×` vs `cluster_k2`).
- **Cross-Architecture `x86_64 AVX2/FMA` (Intel Core i7-12700KF, `P=16`)**: `vs_adaptive` **220.2K/s** (`4.44×` vs `shared_bf`, `5.47×` vs `s3j`, `3.51×` vs lock-free `cluster_exact`, `1.98×` vs `shared_ivf`, `R=100%`).
