# Changelog

All notable changes to **FUSE** are documented in this file.

## [1.0.0] - 2026-12-15

### Highlights
- **Nightly Mutation Coverage (`dashboard-misc-routers`, `cluster-incr-subgraph`, `lib-column-utils`):**
  - Added targeted unit tests in `engine/tests/unit/test_survey_ci.py` covering zero-hit strata caps, `_incomplete_strata_df`, `_has_incomplete_count`, `_combine_kg_and_ws_bounds`, `_log1p_neg_plus_x`, `_hypergeom_log_p0`, and joint Wendell–Schmee bounds, cutting `dashboard_stats` survival to `6.52%` (shard `0/2`) and `7.06%` (shard `1/2`).
- **Release Packaging & Deferred Signing:**
  - Removed the fail-closed `v1.*` Authenticode signing guard in `.github/workflows/release.yml` while keeping automatic `-RequireSignature` and `-VerifyOnly` enforcement whenever signing credentials are configured; updated `docs/RELEASE_RUNBOOK.md`, `SECURITY.md`, and `engine/tests/unit/test_security_hardening_scripts.py`.
- **Windows OneDrive & Incremental CID Collision Fixes:**
  - Updated `crates/fuse-shell-core/src/diagnostics/zip.rs` to allow Windows cloud-synced folders (OneDrive Known Folder Move) while still blocking symlinks and NTFS junctions.
  - Batched `__s` suffix collision lookups in `engine/src/fused_engine/cluster/incremental_subgraph/cid_mapping.py` into a single lazy query instead of scanning `clusters` per retry.
- **Documentation Polish:**
  - Edited root docs, the 7-part user manual (`docs/manual/`), tutorials, `docs/troubleshooting.md`, and `docs/RELEASE_RUNBOOK.md` for direct technical prose without altering commands, citations, formulas, or links.

## [0.9.0] - 2026-12-15

### Highlights
- **Live Stack Wiring & Release Checks (`PR #48`):**
  - Wired Stacks B/C/D live across evaluation, active-learning review, and clustering, added subprocess `SIGKILL` chaos recovery and zero-egress smoke coverage (`tools/smoke_zero_egress.ps1`), and added `docs/RELEASE_RUNBOOK.md`.
- **Workspace Split, CI Sharding & Mutation Schemata (`PR #50`, `PR #52`):**
  - Split `crates/fuse-shell-core` out of the Tauri desktop crate and cut CI/mutation runtime with PR path filtering, `accuracy`/`lowmem` test splits, 2-shard worker E2E, Linux fork mutation pooling, and mutant schemata + kill history.
- **37-Finding Audit Fixes & Nightly Shard Split (`PR #55`, `37/37` findings closed `F-001`–`F-037`):**
  - Closed all 37 audit findings (`F-001`..`F-037`), aligned the 3-stack redaction contract, refreshed `docs/perf/math_formal_cert.json`, and split Nightly Assurance across `130` Python + `14` UI + `4` Rust shards.
- **Automated CI Firewall Audit & Supply-Chain Checks (Wave 1):**
  - Added the automated Windows Firewall (`mpssvc`) + WFP/ETW (`auditpol`) `NFR-S1` zero-egress audit gate (`tools/smoke_zero_egress.ps1 -StageDir dist\FUSE -RequireFirewallAudit`) to `.github/workflows/release.yml`.
  - Deferred third-party Windows Authenticode code signing (e.g., SignPath Foundation HSM) until FUSE builds an active community; releases remain verifiable via SHA-256 `CHECKSUMS.txt`, CycloneDX v1.6 SBOM, SLSA Build L2 provenance attestations, and PSF-signed embedded Python.
- **Dependency Rollups & Isolated Runtime Fixes (`PR #49`, `PR #69`):**
  - Rolled up Dependabot updates (`PR #49`, plus `PR #69` covering `#59`–`#63`, `#66`: `rand 0.10`, `setup-uv v10.4.2`, `cyclonedx-bom 9.0.2`, `react-error-boundary 6.1.7`, `@fontsource-variable/*`, and Python dev/test dependencies) alongside the `test_core_runtime.py` isolated logger fix.

## [0.8.0] - 2026-12-13

### Highlights
- **Math, Formal-Verification & Hypothesis Fixes (`PR #43`, `140/140` findings closed):**
  - Closed all 140 mathematical, statistical, graph-algorithm, and Hypothesis property-test findings across pre-Splink normalization/blocking/profiling, Splink 5 EM/retraining/scoring/TF caching, clustering/SBL/incremental/drift, evaluation/calibration/OASIS/survey CIs, and export/MI/FD survivorship.
  - Resolved T5 adversarial audit blockers: preserved disjoint carried + native EM samples across `fix_m`, bounded-simplex probability clamping, and multi-session EM median reconciliation; fixed Wendell–Schmee ceiling handling in zero-hit survey CIs; and fixed asymmetric Beta-calibration reliability bin accounting.
- **Refreshed Formal Proof & Monte Carlo Certificates:**
  - Re-verified `docs/perf/math_mc_10k.json` (`7/7` Monte Carlo suites passing at `R = 10,000`) and `docs/perf/math_formal_cert.json` (`21/21` checks passing across Z3 SMT, exact finite-universe enumeration/minimax FWER, SymPy algebraic/KKT proofs, and independent `mpmath`/`scipy`/`networkx` oracles).
- **Documentation, Site Parity & Salvaged Unit Test Coverage:**
  - Updated `docs/` (`ARCHITECTURE.md`, user manual, methodology docs) and `site/` to match the updated algorithms (posterior Gibbs multiple imputation, `fd_mpd` heuristic survivorship, OASIS sampling options, LTT/Wendell–Schmee/Satterthwaite intervals) and refreshed certificates.
  - Added targeted M2 (Splink/training/evaluation/TF) and M5 (export MI/FD survivorship) regression unit tests, raising Python branch coverage to `95.11%`.

## [0.7.0] - 2026-12-08

### Highlights
- **Release Pipeline & Authenticode Signing (`0.7-01`):**
  - Added single-command atomic version bumping (`tools/bump_version.py`), changelog extraction and SHA-256 checksum sidecar/summary generation (`tools/release_notes.py`), Authenticode signing helper (`tools/sign_artifacts.ps1`), and versioned release artifacts (`FUSE-<ver>-win-x64.zip`, `-setup.exe`, `-win-x64.msi`, `-sbom.cdx.json`) with SLSA build provenance and CycloneDX SBOM attestations in `.github/workflows/release.yml`.
- **Windows Installers, LTSC Guard & Read-Only NTFS Smoke (`0.7-02`):**
  - Added NSIS `.exe` and WiX `.msi` installer packaging (`tools/build_installers.ps1`), WinGet manifest generator (`packaging/winget/`), pre-launch missing-WebView2 native dialog for Windows 10 LTSC and air-gapped machines (`apps/desktop/src-tauri/src/webview2_check.rs`), and an automated read-only `icacls` NTFS smoke test (`tools/smoke_readonly_ntfs.ps1`).
- **Real-Tauri WebView2 E2E Suite (`0.7-03`):**
  - Added a compiled-binary `tauri-driver` + `msedgedriver` WebView2 E2E suite (`apps/desktop/e2e-tauri/` and `tools/run_e2e_tauri.ps1`) verifying real workspace persistence, native export confinement and formula sanitization, `slt.js` iframe `postMessage` + W3C CSP enforcement, `CloseRequested` cancel-and-drain, and single-instance focus handoff.
- **Math Extensions, Seed Reproducibility & Dual Verification (`R = 10,000` MC + 4-Pillar Formal Proof Suite):**
  - Added spillable `B1` rare-token IDF (`rare_token_idf`) and `S2_br` opt-in 128-bit org SimHash (`org_simhash_128`) + branch-number conflict gating, weighted Waudby-Smith & Ramdas (2024) LTT 3-zone certification, immutable baseline drift snapshots for Sequential E-C2ST, `PYTHONHASHSEED`-independent tie-breakers (`NFR-R3`, including `seed=0`), and fixed straddling-stratum zero-FN Wendell–Schmee guards in `dashboard_stats` Recall/F1 95% CIs.
  - Added `tools/verify_math_mc.py` (`docs/perf/math_mc_10k.json`, `7/7` suites passing at `R = 10,000`) and the 4-pillar formal verification suite `tools/verify_math_formal.py` / `just verify-formal` (`docs/perf/math_formal_cert.json`, `21/21` checks passing across non-vacuous Z3 SMT proofs, exact finite-universe enumeration & minimax FWER, SymPy algebraic/KKT certificates, and independent `mpmath`/`scipy`/`networkx` oracles).
- **Public Documentation & `site/` Parity (`0.7-04`):**
  - Published the stage-by-stage User Manual (`docs/manual/`), worked `fake_1000` and `febrl4` tutorials (`docs/tutorials/`), `docs/troubleshooting.md`, `ARCHITECTURE.md` (with `/api/v1` OpenAPI and `.fuse` `1.0.0` stability guarantees), community templates (`CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `.github/ISSUE_TEMPLATE/`, `.github/PULL_REQUEST_TEMPLATE.md`), and refreshed `site/` benchmarks and APA 7 citations.

## [0.6.0] - 2026-12-07

### Highlights
- **Frozen `.fuse` Storage Format `1.0.0` (`0.6-01`):**
  - Froze project `manifest.json` (`format_version: "1.0.0"`), typed `ProjectConfigV1` (`schema_version: "1.0.0"`), explicit `Meta`/`ModelVersion` JSON blob upcasters, portable relative POSIX artifact paths, and embedded Parquet `fuse_pool_meta` schema metadata (retiring legacy `.link_type` sidecars).
  - Enforced fail-closed future-version rejection (`409 PROJECT_FORMAT_NEWER_THAN_APP` / `PROJECT_SCHEMA_NEWER_THAN_APP`), raw snapshot + `project.sqlite.pre_migrate.bak` rollback on migration failure, and verified golden `v0.3`/`v0.4` upgrade fixtures in `test_storage_migrations_v1.py`.
- **10M-Scale Empirical Benchmark, Calibration & Footprint Gates (`0.6-02`, `F-077`, `F-079`, `F-080`):**
  - Added realistic Zipf/Soundex scaling, compound conjunctive ARCS RCNP meta-blocking keys (`split_metablocking_rule_keys`), and Parquet-spilled `SEMI JOIN` candidate pruning to `tools/bench_10m_scale.py` (cutting `1M` predict time `5.3x` and staying inside `2 GiB` RAM at `1M` full 9-stage and `4 GiB` RAM / `4.68 GiB` Peak RSS at `10M` core 6-stage).
  - Wired `MemoryGovernor.calibrate_hardware()` into `estimate_predict_resources()`, eliminated full-table TF scans via `O(1)` generation/metadata fingerprints in `splink_layer/tf.py`, avoided redundant `copy.deepcopy` via read-only frozen cache containers (`cache.py`), and added two-tier JS bundle (`<= 300 KB` entry / `<= 900 KB` eager) plus cold-start (`<= 1800 ms`) & `<= 200 MiB` runtime footprint gates in CI.
- **90% Cross-Stack Coverage & Mutation Parity (`0.6-03`):**
  - Raised Rust line-coverage floor to `--fail-under-lines 90` (`Justfile` / `ci.yml`) and TypeScript branch-coverage floor to `90%` (`vite.config.ts`) with `proptest`, `fast-check`, strict `knip` (`exports`/`types: "error"`), and updated Stryker sandbox globs (`96.05%` TS diff, `100%` Rust diff, `>= 90%` Python diff).
- **Portable Mode & Desktop UX Updates (`0.6-04`):**
  - Added `portable.flag` `<exe_dir>/data/` mode in the Rust shell (`paths.rs`, `lib.rs`, `supervisor.rs`, `-EnablePortableMode` in `tools/build_portable.ps1`) with zero external `%APPDATA%` writes.
  - Virtualized large dashboard/profile/output tables with `@tanstack/react-virtual`, replaced CSS `zoom` with root `font-size: 85%` scaling, added cross-tab bounded completion toasts (`useJobEventSync.ts`), `JobDrawer` Cancel All / Clear Failed controls, plain-English `IntroDialog` with 1-click `fake_1000` launch, GPLv3/SBOM/upgrade guidance in `AboutModal`, and zero-retry Playwright E2E regression tests (`20_v0_6_ux_and_recovery.spec.ts`).

## [0.5.0] - 2026-12-07

### Highlights
- **Track A Audit Fixes (`F-001`–`F-126` Track A Closure):**
  - Closed all mathematical, Splink 5 EM, holdout quarantine, meta-blocking, streaming export, incremental clustering, storage/concurrency, defensive security, React UI accessibility/Okabe-Ito/lifecycle, and Rust shell/packaging findings across Waves 1–4.
  - Resolved Hypothesis state-machine `inc_j_8` unbacked candidate-link detachment in `cluster/incremental_subgraph/edges.py`.
- **Module Splits & Lint Parity:**
  - Enforced 120-character formatting (`engine/pyproject.toml` Ruff `line-length = 120`, ESLint `max-len: 120`), removed Orval `as unknown as` casts (`F-032`), closed banned UI/dataset import gaps (`F-044`), and split Python, Rust, TypeScript, CSS, and test monoliths into `<= 500`-LOC domain modules with zero `# noqa: C901` suppressions.

## [0.4.0] - 2026-12-05

### Highlights
- **Statistical & Graph Pipeline Upgrades (PR #34, Stacks A–F):**
  - **Stack A (ARCS Meta-Blocking):** Added Aggregate Reciprocal Cardinality Scheme (`build_arcs_metablocking_sql`, `prune_candidate_pairs_metablocking`) in `blocking.py` with escaped identifier deduplication, `IS NOT NULL` UID filtering, and `dedupe_only` / `link_and_dedupe` / `link_only` cross-source pair support.
  - **Stack B (Active Inference & OASIS Sampling):** Added OASIS $\sqrt{p(1-p)}$ variance-optimal F1 propensities (`compute_oasis_f1_propensities`) and doubly-robust Active Inference population estimators (`estimate_active_inference_metrics`) with bounded memory and non-finite input guards.
  - **Stack C (Confident Learning, Beta Calibration & LTT 3-Zone Certification):** Added cleanlab-style Confident Learning label-noise detection (`detect_noisy_labels_confident_learning`), noise-aware 3-parameter Beta calibration (`fit_noise_aware_beta_calibration`, `apply_beta_calibration`), and Learn-Then-Test finite-sample Hoeffding-Bentkus 3-zone threshold certification (`certify_ltt_3zone_thresholds`).
  - **Stack D ($k$-Truss Hairball Peeling & MaxST Bottleneck Confidence):** Added edge trussness decomposition (`compute_edge_trussness`), bipartite-density-aware $k$-truss cascade hairball detection (`detect_hairball_ktruss_cascade`), and maximum spanning tree bottleneck pair confidence (`compute_maxst_bottleneck_confidence`) with simple undirected graph validation and 50k-vertex / 500k-edge safety caps.
  - **Stack E (Hungarian Cluster Lineage, Anytime-Valid E-C2ST Drift & Shock-Gated Online EM):** Added component-decomposed bipartite Hungarian cluster ID matching (`match_cluster_ids_hungarian`), log-wealth anytime-valid Ville supermartingale E-C2ST drift monitoring (`SequentialEC2STMonitor`), and shock-gated Cappé-Moulines online EM `m`-probability updates (`update_online_em_m_gated`).
  - **Stack F (FD-Consistent Golden Survivorship & Rubin's Rules Pooling):** Added functional-dependency-constrained minimum pairwise distance golden-record resolution (`resolve_golden_record_fd_mpd` supporting nested `LIST`/`STRUCT` values and permutation-invariant tie-breaking) and JSON-safe Barnard-Rubin multiple-imputation pooling (`pool_rubin_rules`).
  - **Survey CI & PR-AUC Fixes:** Uncapped finite-population correction (`FPC`) effective sample size in Korn-Graubard 95% CIs, added Wendell-Schmee zero-hit Precision lower bounds when `fp_hat == 0` on incomplete strata, guarded subnormal/non-finite inputs in incomplete-beta helpers, and guarded Davis-Goadrich `compute_pr_auc` against `NaN`/`Inf` clamp distortion.
- **Path Validation & Air-Gapped Isolation:**
  - Restricted release-build sidecar Python and resource resolution in `supervisor.rs` to staged `<exe_dir>/python/python.exe` and `<exe_dir>/resources`, and rejected relative or UNC network paths in `FUSE_WEBVIEW2_DIR` and diagnostics bundle `.zip` exports (`..` traversal and `\\server\share` SMB/NTLM leak prevention) with atomic `.tmp` rename writes.
  - Added checks across streaming exports, CSV/Parquet path validation, Windows reserved device-name / drive-root handling, query execution timeouts, and holdout label quarantine across multi-source projects.
- **Public Splink 5.0.0 API & Module Splits:**
  - Removed runtime monkey-patching (`prior_only_prediction_guard`) and in-place private `_settings_obj` mutations (`override_retain_columns`, `_apply_em_training_settings`), handling zero-comparison prior-only scoring in SQL/Python and passing column-retention flags via public `SettingsCreator` specs while keeping read-only `splink.internals` imports quarantined to `splink_layer/_compat.py`.
  - Split large backend modules (`training/*`, `splink_layer/{em,evaluation,charts,type_align}`, `cluster/incremental_*`, `api/routers/dashboard_*`, `api/routers/review_*`), `diagnostics/{mod,collect,redact,zip}.rs`, and `tools/run_mutation.ps1`.
- **Rust / Tauri 2 Desktop Reliability & Supply-Chain Packaging:**
  - Re-armed the sidecar `/health` watchdog after circuit-breaker recovery (`manual_restart_gen`), deduplicated `engine-restarted` recovery races in `EngineContext.tsx`, routed production and `MockRuntime` IPC dispatch through generic `specta_builder<R>()`, and fixed desktop state, accessibility, and lazy-chunk recovery findings across Waves 1–3.
  - Bundled `LICENSE` (`GPL-3.0-or-later`), `THIRD_PARTY_NOTICES.txt` (including the GPLv3 §6 Corresponding Source notice), and `docs/licenses.md` into portable Windows x64 archives, removed hardcoded version fallbacks in `generate_sbom.py`, `schemas`, `storage`, and desktop shell components, and added Cosmic Ray mutation sharding across all split modules in `nightly-assurance.yml`.

## [0.3.0] - 2026-12-03

### Highlights
- **10M-Scale Out-of-Core Streaming & Stability (Wave 1 & 2):**
  - Streamed normalization to Parquet (`ZSTD`, `ROW_GROUP_SIZE 122880`), `file_row_number` views, sampled >500k profile junk detection, governor thread caps, DuckDB temp spill wiring, child cursor cancellation, and 250k-row Arrow grid batches.
  - Batched `igraph` cluster metrics with clique skip/cap, Parquet cluster views (`clusters_v<N>`), cached `cluster_metrics`, and a reproducible `tools/bench_10m_scale.py` 10M-row scale benchmark harness.
  - Added Rust sidecar watchdog liveness grace for busy jobs and a `CloseRequested` active-job confirmation & cancel-drain guard.
- **UI Controls & Cluster Pagination (Wave 2):**
  - Added `offset` and `min_density` pagination on `GET /api/v1/outputs/clusters` and `>500` cluster pagination in `ClusterExplorer`.
  - Added RFC 9457 remediation toast splitting (`showToast.problem`), `PreIngestPreviewModal` confirmation flow, Focus Mode progress + `R` retrain hotkey, `"Re-cluster Only"` workflow, and active-job soft-lock banners.
- **Math Fixes & Exact Clustering (Wave 3 & 4):**
  - **Holdout & Active-Learning Fixes:** Fixed 14 math/state bugs across active learning, Dirichlet shrinkage, holdout evaluation, and incremental reconciliation (`R1–R5`, `X1–X3`, `H1–H5`, `I1–I5`), enforced strict holdout quarantine and cross-endpoint band validation (`422 HOLDOUT_INVALID_BANDS`), and fixed DuckDB multi-arg hash skew via double-hash avalanche.
  - **Manski `Unsure` Bounds & Precision/Recall 95% CIs:** Added HT-weighted Manski partial-identification bounds `[f1_manski_lower, f1_manski_upper]` when `n_unsure > 0`, plus Woodruff and Recall-only Band-0 Clopper-Pearson 95% CIs (`precision_ci_95`, `recall_ci_95`) across backend, schemas, `AccuracyDashboard`, and `RoundSummaryCard`.
  - **Exact 2-Source 1:1 Bipartite Matching & Non-Holdout ML/CL Constraints:** Replaced greedy 1/2-approx SBL with exact `igraph` Maximum Weight Bipartite Matching for 2-source `link_only` batch clustering (keeping greedy SBL for 3+ sources) and enforced adjudicated non-holdout human Must-Link (`1.0`) and Cannot-Link (`0.0`) constraints during clustering.
  - **Bayesian Log-Odds Bridge-Cut (`correlation_clustering`):** Added optional `igraph` Leiden CPM signed-weight correlation clustering (`w_ij + 0.25`, `resolution = 0.25`) backed by 6-preset ablation (`+1.38` to `+13.59 pp` B³ F1 on `historical_50k`, `+1.93` to `+5.10 pp` on `fake_1000`, `0.00 pp` regression on `febrl3`/`febrl4`).
  - **Removed Dead Label-Driven `u`-Learning:** Deleted unused label-driven `u`-learning (`-713` net LOC) after 6-preset multi-seed ablation confirmed `0.0000` delta against Splink 5's unbiased 5M-pair random-sampling `u_0`; switched active-learning ablation to real per-round rescored `review_pool_v<N>.parquet`, multi-seed `mean ± SD`, and noisy-reviewer + `Unsure` stress checks.
  - **Boundary & Bridge-Collision Fixes:** Fixed `cp1252`/UTF-16 surrogate ingest handling, `Number.isFinite` label validation, SSE 256-entry deduplication/monotonic ID floor, and `cluster/runner.py` detached bridge-collision SQL.
- **Mutation Testing & Parallel CI Assurance:**
  - Verified `>= 90%` mutation kill rates across Python core/training/review/cluster/routers (`90.16%–100.00%`), UI Stryker (`90.04%`), and Rust `cargo-mutants` (`93.65%`).
  - Added `HYPOTHESIS_PROFILE=mutate` + MC deselection in `engine/tests/conftest.py`, deterministic `--shard K/N` in `tools/cr_filter_annotations.py`, updated `Justfile` `$modMap` for all 49 engine modules/routers, and parallelized `.github/workflows/nightly-assurance.yml` across 58 Python runners, 7 UI Stryker runners, and 4 Rust shards with optional `workflow_dispatch.inputs.diff_ref`.

## [0.2.0] - 2026-12-02
- Added offline packaging checks, diagnostics bundle export, CycloneDX v1.6 SBOM + SPDX gate, SLSA provenance, Academic Research Portal (`site/`), and A+ test pyramid with mutation harnesses.

## [0.1.0] - 2026-11-30
- Initial offline Windows x64 entity-resolution workbench release on Tauri 2, React 18, FastAPI, Splink 5.0.0, and DuckDB 1.5.6.
