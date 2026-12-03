# Changelog

All notable changes to **FUSE** are documented in this file.

## [0.3.0] - 2026-12-03

### Highlights
- **10M-Scale Out-of-Core Streaming & Stability (Wave 1 & 2):**
  - Streamed normalization to Parquet (`ZSTD`, `ROW_GROUP_SIZE 122880`), `file_row_number` views, sampled >500k profile junk detection, governor thread caps, DuckDB temp spill wiring, child cursor cancellation, and 250k-row Arrow grid batches.
  - Batched `igraph` cluster metrics with clique skip/cap, Parquet cluster views (`clusters_v<N>`), cached `cluster_metrics`, and a reproducible `tools/bench_10m_scale.py` 10M-row scale benchmark harness.
  - Rust sidecar watchdog liveness grace for busy jobs and a `CloseRequested` active-job confirmation & cancel-drain guard.
- **UX Polish & Cluster Pagination (Wave 2):**
  - Added `offset` and `min_density` pagination on `GET /api/v1/outputs/clusters` and `>500` cluster pagination in `ClusterExplorer`.
  - Added RFC 9457 remediation toast splitting (`showToast.problem`), `PreIngestPreviewModal` confirmation flow, Focus Mode progress + `R` retrain hotkey, `"Re-cluster Only"` workflow, and active-job soft-lock banners.
- **Mathematical Correctness & Exact Clustering (Wave 3 & 4):**
  - **Holdout & Active-Learning Rigor:** Fixed 14 math/state bugs across active learning, Dirichlet shrinkage, holdout evaluation, and incremental reconciliation (`R1–R5`, `X1–X3`, `H1–H5`, `I1–I5`), enforced strict holdout quarantine and cross-endpoint band validation (`422 HOLDOUT_INVALID_BANDS`), and fixed DuckDB multi-arg hash skew via double-hash avalanche.
  - **Manski `Unsure` Bounds & Precision/Recall 95% CIs:** Added HT-weighted Manski partial-identification bounds `[f1_manski_lower, f1_manski_upper]` when `n_unsure > 0`, plus Woodruff and Recall-only Band-0 Clopper-Pearson 95% CIs (`precision_ci_95`, `recall_ci_95`) across backend, schemas, `AccuracyDashboard`, and `RoundSummaryCard`.
  - **Exact 2-Source 1:1 Bipartite Matching & Non-Holdout ML/CL Constraints:** Replaced greedy 1/2-approx SBL with exact `igraph` Maximum Weight Bipartite Matching for 2-source `link_only` batch clustering (keeping greedy SBL for 3+ sources) and enforced adjudicated non-holdout human Must-Link (`1.0`) and Cannot-Link (`0.0`) constraints during clustering.
  - **Bayesian Log-Odds Bridge-Cut (`correlation_clustering`):** Added optional `igraph` Leiden CPM signed-weight correlation clustering (`w_ij + 0.25`, `resolution = 0.25`) backed by 6-preset ablation (`+1.38` to `+13.59 pp` B³ F1 on `historical_50k`, `+1.93` to `+5.10 pp` on `fake_1000`, `0.00 pp` regression on `febrl3`/`febrl4`).
  - **Removed Dead Label-Driven `u`-Learning:** Deleted unused label-driven `u`-learning (`-713` net LOC) after 6-preset multi-seed ablation confirmed `0.0000` delta against Splink 5's unbiased 5M-pair random-sampling `u_0`; upgraded active-learning ablation to real per-round rescored `review_pool_v<N>.parquet`, multi-seed `mean ± SD`, and noisy-reviewer + `Unsure` stress checks.
  - **Boundary & Bridge-Collision Fixes:** Fixed `cp1252`/UTF-16 surrogate ingest handling, `Number.isFinite` label validation, SSE 256-entry deduplication/monotonic ID floor, and `cluster/runner.py` detached bridge-collision SQL.
- **Mutation Testing & Parallel CI Assurance:**
  - Verified `>= 90%` mutation kill rates across Python core/training/review/cluster/routers (`90.16%–100.00%`), UI Stryker (`90.04%`), and Rust `cargo-mutants` (`93.65%`).
  - Added `HYPOTHESIS_PROFILE=mutate` + MC deselection in `engine/tests/conftest.py`, deterministic `--shard K/N` in `tools/cr_filter_annotations.py`, expanded `Justfile` `$modMap` for all 49 engine modules/routers, and parallelized `.github/workflows/nightly-assurance.yml` across 58 Python runners, 7 UI Stryker runners, and 4 Rust shards with optional `workflow_dispatch.inputs.diff_ref`.

## [0.2.0] - 2026-12-02
- Hardened offline packaging, diagnostics bundle export, CycloneDX v1.6 SBOM + SPDX gate, SLSA provenance, Academic Research Portal (`site/`), and A+ test pyramid with mutation harnesses.

## [0.1.0] - 2026-11-30
- Initial offline Windows x64 entity-resolution workbench release on Tauri 2, React 18, FastAPI, Splink 5.0.0, and DuckDB 1.5.6.
