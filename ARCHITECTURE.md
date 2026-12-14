# FUSE Architecture & Stability Guarantees

**FUSE** is an offline Windows x64 desktop workbench for probabilistic entity resolution, out-of-core graph clustering, and human-in-the-loop active-learning clerical review.

---

## 1. System Topology

```text
+-----------------------------------------------------------------------------+
| Tauri 2 Rust Desktop Shell (#![forbid(unsafe_code)])                        |
| - Single-instance lock, WebView2 LTSC preflight (webview2_check.rs)         |
| - Portable mode (portable.flag -> <exe_dir>/data/) vs Program Files RO      |
| - Win32 Job Object (KILL_ON_JOB_CLOSE) supervising Python sidecar           |
| - Rust PII/Secret/Path-redacting diagnostics zip bundler (diagnostics/)     |
+----------------------------------+------------------------------------------+
                                   | IPC + 127.0.0.1:<ephemeral_port>
                                   | Bearer FUSED_TOKEN + 128-bit slt.js nonce
                                   v
+-----------------------------------------------------------------------------+
| React 18 / TypeScript / Mantine v7 Frontend (apps/desktop/)                 |
| - Vite split chunks (<= 300 KB entry / <= 900 KB eager JS)                  |
| - Orval-generated TanStack Query hooks + @microsoft/fetch-event-source SSE  |
| - Zustand 4 Hz job progress store + virtualized DataGrid + Vega-Lite charts |
| - Sandboxed 127.0.0.1 iframe for Splink Labelling Tool (slt.js)             |
+----------------------------------+------------------------------------------+
                                   | HTTP/JSON + SSE (RFC 9457 ProblemDetails)
                                   v
+-----------------------------------------------------------------------------+
| Python 3.12 FastAPI Sidecar (engine/src/fused_engine/)                      |
| - 14 routers (93 paths / 102 ops) in openapi.json                           |
| - Deferred heavy imports behind FUSED_READY warmup gate (<= 1.8 s boot)     |
| - Dual-DB Storage:                                                          |
|   * SQLite WAL (project.sqlite) -> config, jobs, models, labels, tombstones |
|   * :memory: DuckDB 1.5.6 -> spillable SQL, ZSTD Parquet views, Splink 5.0  |
|   * python-igraph -> Leiden CPM, k-Truss, Lanczos Fiedler, 1:1 Bipartite    |
+-----------------------------------------------------------------------------+
```

### Key Architectural Invariants

1. **Zero Runtime Network Calls:** WebView2 launches with `--disable-background-networking` and W3C CSP Level 3 (`frame-src http://127.0.0.1:*` only for the local `slt.js` viewer); DuckDB sets `autoinstall_known_extensions=false` and `autoload_known_extensions=false`; fonts (`@fontsource-variable/{inter,jetbrains-mono}`), `d3`, `stdlib.js`, datasets, and seed libraries are bundled offline.
2. **Process Supervision & Graceful Shutdown:** The Rust shell (`apps/desktop/src-tauri/src/` and `crates/fuse-shell-core/src/`) spawns `python.exe -m fused_engine` (`CREATE_NO_WINDOW`, `PYTHONUTF8=1`) inside a Win32 Job Object (`KILL_ON_JOB_CLOSE`), monitors `/health` via a circuit-breaker watchdog (`watchdog.rs`), and runs a `CloseRequested` cancel-and-drain guard (`close_guard.rs`) before teardown.
3. **Zero Pandas / NumPy & Out-of-Core Execution:** `fused_engine` uses DuckDB relations (`duckdb.DuckDBPyRelation`) and `pyarrow.Table` exclusively (enforced via `import-linter`). Large tables stream via `ZSTD` Parquet (`ROW_GROUP_SIZE 122880`), `MemoryGovernor` (`governor.py`) memory/thread caps, and 1D coarse blocking slices (`MAX_AUTO_BLOCK_SLICES = 256`) partitioned into 2M-pair chunks.

---

## 2. Current Package Layout (`engine/`, `apps/desktop/`)

### Python Engine (`engine/src/fused_engine/`)

Module boundaries are enforced by `import-linter` (`api -> jobs -> feature modules -> splink_layer / storage / governor / schemas`; `splink.internals` quarantined strictly to `splink_layer/_compat.py`):

| Package / Module | Responsibility |
| :--- | :--- |
| `app.py`, `api/` (`deps.py`, `responses.py`, `routers/*`) | FastAPI app factory, `lifespan` warmup gate, RFC 9457 error handlers, and 14 API routers (`projects`, `ingest`, `profile`, `normalize`, `libraries`, `blocking`, `comparisons`, `training`, `predict`, `review`, `dashboard`, `outputs`, `charts`, `system`) |
| `ingest/`, `profile/`, `libraries.py` | BOM/64 KB charset-sniffed CSV/XLSX/Parquet ingest, profiling/junk metrics, semantic type inference, and domain synonym libraries |
| `normalize/` (`compiler.py`, `rare_tokens.py`, `org_signature.py`, `dba.py`, `runner.py`) | Spillable SQL macro compiler, `@distinct_values` joins, `B1` `rare_token_idf`, `S2_br` `org_simhash_128` + branch conflict gate, `strip_dba_boilerplate` |
| `blocking/` (`rules.py`, `metablocking.py`, `counts.py`) | `sqlglot` AST equi-join validation, `OR` splitting, array explosion, ARCS RCNP / CBS CNP meta-blocking, cached rule counts |
| `comparisons.py`, `presets.py` | Sentinel-hoisted multi-threshold comparison builders, `org_simhash_branch_template`, and 6 offline Splink 5 benchmark presets (`fake_1000`, `febrl3`, `febrl3_link_and_dedupe`, `febrl4`, `historical_50k`, `transactions_origin_destination`) |
| `training/` (`training_runner.py`, `retrain_pool.py`, `holdout_benchmark.py`) | Prior $\lambda$, seeded random-sampling $u_0$, EM $m$-estimation, and Dirichlet-Multinomial `m`-shrinkage ($\alpha_0=20.0$, fixed $u_0$) |
| `predict/` (`preflight.py`, `runner.py`, `pool.py`, `metablock.py`) | Hardware-calibrated preflight, 1D slice checkpointing, 2M-pair skinny scoring, `RESERVOIR` review pool + `pair_id` flip detection |
| `review/` (`calibration.py`, `oasis.py`, `sampling.py`, `holdout.py`) | Cleanlab Confident Learning, noise-aware Beta calibration, weighted LTT 3-zone certification (Waudby-Smith & Ramdas, 2024), OASIS active inference, 70/20/10 sampler, holdout quarantine |
| `cluster/` (`correlation/`, `metrics/`, `incremental/`, `incremental_persist/`, `incremental_drift.py`, `runner/`) | Leiden CPM correlation clustering, ML/CL constraints, $k$-truss + 60-step Lanczos Fiedler, MaxST bottleneck, $O(N)$ Extended B-Cubed, Hungarian ID lineage, tombstones, immutable-snapshot Sequential E-C2ST drift |
| `export/` (`clusters.py`, `survivorship.py`, `survivorship_rules.py`, `imputation.py`) | Streaming CSV/XLSX/Parquet export, OWASP formula sanitization, FD-MPD survivorship, Barnard–Rubin MI pooling |
| `splink_layer/` (`_compat.py`, `em/`, `evaluation/`, `settings/`, `cluster/sbl.py`, `charts.py`, `predict.py`, `tf.py`, `type_align.py`) | Splink 5.0.0 adapter layer, exact 2-source bipartite matching, truth-space evaluation, Vega-Lite `.chart_dict` normalization |
| `storage/` (`database.py`, `models.py`, `manifest.py`, `store.py`, `staleness.py`) | SQLite WAL + 6-pragma suite, `.fuse.lock` (`LockFileEx`), `:memory:` DuckDB view hydration, `.fuse` `1.0.0` manifest & upcasters |
| `governor.py`, `jobs/`, `schemas/`, `sqlutil/`, `errors.py`, `cache.py`, `logging.py` | Hardware calibration, 4 Hz SSE job runner + 256-event replay, strict Pydantic v2 contracts, `sqlglot` quoting, seed determinism |

### Rust Shell (`apps/desktop/src-tauri/src/` & `crates/fuse-shell-core/src/`)

`apps/desktop/src-tauri/src/`: `lib.rs`, `main.rs`, `ipc.rs`, `supervisor.rs`, `watchdog.rs`, `close_guard.rs`, `state.rs`; `crates/fuse-shell-core/src/`: `lib.rs`, `paths.rs`, `webview2_check.rs`, `supervisor.rs`, `watchdog.rs`, `close_guard.rs`, `sidecar_http.rs`, `state.rs`, `boot_log.rs`, and `diagnostics/{mod,collect,redact,sql_redact,zip}.rs`.

---

## 3. `/api/v1` OpenAPI Stability Guarantees

The sidecar HTTP surface is defined canonically by [`openapi.json`](openapi.json) (`93` paths / `102` operations across `14` routers, verified against FastAPI and Orval-generated TypeScript clients on every commit by `tools/check_drift.py` and Schemathesis stateful contract tests).

1. **Versioned Prefix (`/api/v1`):** All workbench endpoints live under `/api/v1/*` (except the unauthenticated liveness probe `GET /health` and sandboxed `slt.js` ticket page routes).
2. **Additive Compatibility Within `v1`:** Within the `1.x` / `/api/v1` contract line, existing path signatures, required request fields, enum literals, and RFC 9457 `application/problem+json` error envelopes (`status`, `title`, `detail`, `code`, `remediation`) will not incur unannounced breaking removals or renames; new capabilities are introduced via additive optional fields with defaults or new endpoints.
3. **Contract & Drift Enforcement:** Any schema modification must regenerate `openapi.json` and `apps/desktop/src/api/generated/` atomically (`scripts/generate_client.ps1`), passing `tools/check_drift.py` and `engine/tests/contract/`.
4. **Loopback Authentication:** Every `/api/v1/*` request requires `Authorization: Bearer <FUSED_TOKEN>` (except the SSE stream query-token handshake where browser `EventSource` headers require explicit bearer/fetch handling) and binds strictly to `127.0.0.1`.

---

## 4. `.fuse` `1.0.0` Storage Format Stability & Rollback Guarantees

A FUSE workspace directory is governed by the **frozen `.fuse` `1.0.0` format** (`engine/src/fused_engine/storage/manifest.py`):

```text
<project>/
├── .fuse.lock                   # Exclusive Win32 LockFileEx handle while open
├── manifest.json                # {"format_version":"1.0.0","schema_version":...,"app_version":...}
├── project.sqlite               # SQLAlchemy 2.0 WAL store (6-pragma suite, uuid7 PKs)
├── project.sqlite.bak           # Automatic VACUUM INTO snapshot after review rounds
├── project.sqlite.pre_migrate.bak  # Raw SQLite pre-migration snapshot on schema upcast
├── sources/*.parquet            # ZSTD Parquet source tables (ROW_GROUP_SIZE 122880)
├── cache/*.parquet              # profile_*, norm_*, tf_*, clusters_v*, drift_ref_*
├── pairs/<hash16>/
│   ├── scored/v*/               # Skinny scored chunks + checkpoints
│   └── pool/review_pool_v<N>.parquet  # Includes embedded b"fuse_pool_meta" Arrow metadata
├── review/                      # round_<id>_candidates.parquet
└── temp/                        # DuckDB out-of-core spill directory
```

### Stability & Recovery Commitments

1. **Canonical Authority:** `project.sqlite` (`meta.draft_config_json` with `schema_version: "1.0.0"`) is the single source of truth for workspace configuration; legacy `project.yaml` files are read-only migration inputs only, and legacy `.link_type` sidecars are automatically migrated into embedded Parquet `fuse_pool_meta` schema metadata on open.
2. **Portable Relative POSIX Paths:** Source and artifact paths persisted inside `draft_config_json` are normalized to project-relative POSIX paths (`normalize_project_rel_posix`) so `.fuse` directories can be moved across drives or workstations cleanly.
3. **Forward-Safe Fail-Closed Rejection:** Opening a workspace whose `manifest.json` `format_version` (`> 1.0.0`) or JSON blob `schema_version` exceeds the running binary's supported version fails closed with HTTP `409` (`PROJECT_FORMAT_NEWER_THAN_APP` / `PROJECT_SCHEMA_NEWER_THAN_APP`), preventing silent data corruption by older FUSE binaries.
4. **Upcast & Rollback Guarantee:** Opening older golden `v0.3`/`v0.4`/`v0.5` workspaces creates a raw `project.sqlite.pre_migrate.bak` snapshot before running explicit `Meta` / `ModelVersion` JSON blob upcasters (`upcast_draft_config_dict`), rolling back cleanly on any migration failure. Post-round `VACUUM INTO 'project.sqlite.bak'` snapshots provide fast point-in-time recovery.

---

## 5. `R = 10,000` Monte Carlo & 4-Pillar Formal Mathematical Verification Summary

Every mathematical subsystem is verified across **`R = 10,000` independent Monte Carlo replications** by `tools/verify_math_mc.py`, with raw results committed in [`docs/perf/math_mc_10k.json`](docs/perf/math_mc_10k.json) (`schema_version = 1`, `seed_base = 20260700`, `workers = 12`, `elapsed_seconds = 318.622`, `all_passed = true`, `generated_at_utc = 2026-12-08T19:20:53.681018+00:00`):

| Suite | Scenario / Metric | Verified `R = 10,000` Result | Status |
| :--- | :--- | :--- | :---: |
| **1. Stratified HT + FPC + KG + WS** (`30.414 s`) | `dense_3band` 95% CI coverage & bias | F1 cov `0.9709` (bias `0.000406`, SE `0.000434`), P cov `0.9816` (bias `-0.000548`), R cov `0.9815` (bias `0.00441`) | PASS |
| | `rare_band0_zero_hit` (`zero_hit_band0_rate = 0.949`) | F1 cov `0.9979`, R cov `0.9972` | PASS |
| | `zero_fp_precision_boundary` (`zero_fp_rate = 0.0725`) | P cov `0.9886` (bias `0.00087`) | PASS |
| | `near_census_neff_1e11` | Cov `0.9487`, bias `-1.14e-08`, SE `1.58e-08` | PASS |
| **2. OASIS Active Inference** (`5.837 s`) | `1pct` (`true_tp = 8.0`, `true_fn = 2.0`) | TP bias `-0.01325` (SE `0.02154`), FN bias `-0.01977` (SE `0.03643`), `tp_ci95_cov = 0.9305`, VRR **`5.8051x`** | PASS |
| | `10pct` (`true_tp = 80.0`, `true_fn = 20.0`) | TP bias `0.04888` (SE `0.07025`), FN bias `0.07352` (SE `0.10605`), `tp_ci95_cov = 0.9345`, VRR **`2.7191x`** | PASS |
| | `50pct` (`true_tp = 420.0`, `true_fn = 80.0`) | TP bias `0.04223` (SE `0.16479`), FN bias `0.04246` (SE `0.17113`), `tp_ci95_cov = 0.9379`, VRR **`1.5145x`** | PASS |
| **3. LTT 3-Zone FWER** (`22.57 s`) | Nominal $\alpha = \delta = 0.05$ (`upper_bound = 0.05654`) | `rare_heavy_100` FWER `0.0`, `hetero_boundary_20` FWER `0.0`, `unweighted_boundary` FWER `0.0`, `clean_power = 1.0` | PASS |
| **4. Sequential E-C2ST Drift** (`212.698 s`) | $H_0$ false alarm ($\le 0.05654$) & $H_1$ power | `h0_finite_pool` FA `0.0003` (`E[W]=0.99926`), `h0_fresh_ref` FA `0.0009` (`E[W]=0.99114`), `h0_telemetry_multibatch` FA `0.0` (`E[W]=0.99361`), `h1_telemetry_shift_power = 1.0` | PASS |
| **5. Posterior MI & Barnard–Rubin** (`30.412 s`) | Small-sample 95% coverage (`BR-99` vs Normal `1.96`) | `n=15, M=3`: `0.9491` vs `0.8891`; `n=30, M=5`: `0.9555` vs `0.9245`; edge inclusion (`0.2 / 0.5 / 0.8`): `0.198 / 0.4954 / 0.7999` | PASS |
| **6. `S2_br` 128-Bit Org SimHash** (`3.878 s`) | Cosine recovery (`0.00` to `0.95`) & bit independence | Max `\|bias\| = 0.000458`, `var_ratio` in `[0.9842, 1.0125]`; `balance_chi2_df128 = 137.7724`, `max_bit_prob_dev = 0.0115`, `max_pairwise_abs_corr = 0.03874` | PASS |
| **7. Cleanlab & Dirichlet `m`-Shrinkage** (`12.319 s`) | 15% symmetric noise & MSE vs MLE ($\alpha_0 = 20.0$) | Cleanlab recall `0.94958` (SE `0.00072`), false-flag `0.00666` (SE `6e-05`); Dirichlet MSE reduction: `n=10` **`84.62%`**, `n=25` **`64.13%`**, `n=100` **`28.26%`** | PASS |

### 4-Pillar Formal Verification Certificate (`21/21` Checks)

In addition to Monte Carlo testing, `tools/verify_math_formal.py` (`just verify-formal`, zero runtime dependency bloat via ephemeral `uv --with`) verifies **`21/21` formal checks (`all_passed = true`, `24.809 s`)** committed in [`docs/perf/math_formal_cert.json`](docs/perf/math_formal_cert.json) (`z3 5.5.0`, `scipy 1.18.1`, `mpmath 1.3.0`, `sympy 1.14.0`, `networkx 3.7`):

| Pillar | Checks | Verified Formal Properties | Status |
| :--- | :---: | :--- | :---: |
| **1. SMT Bounded Model Checking (`z3`)** | `4/4` | Non-vacuous (`premises_sat = true`) `UNSAT` proofs for bounded-simplex water-filling KKT (`k = 2..4`, max sum err `0.0`), ML/CL transitive closure (`n = 4..6`), weighted LTT betting non-negativity/supermartingale, and 3-stratum Manski F1 bounds (`max_err = 5.55e-17`) | PASS |
| **2. Exact Enumeration & Minimax** | `5/5` | Exhaustive HT enumeration (`52,920`, `30,697,920`, and `11,760` mixed-stratum random-denominator draws; Woodruff precision var err `<= 1.88e-16`), OASIS `6^4 = 1,296` exact draws (`VRR = 1.4336x`), adversarial LTT minimax FWER (`0.02920 <= 0.05`; single-grid 3-zone `0.000722`, multi-threshold 3-zone `0.002598 <= 0.025`), E-C2ST `C(12,6) = 924` splits / `665,280` pairings (`E_H0 = 1.0 - 8.6e-13`), and 2-source SBL brute-force (`11` cases, `247` matchings across `lowest_id`/`highest_weight`/`drop`, err `0.0`) | PASS |
| **3. Algebraic & KKT (`sympy`)** | `5/5` | `50/50` bounded-simplex KKT (`||grad_L||_inf <= 2.22e-16`, comp slack `0.0`), Dirichlet MSE dominance (`err = 3.47e-18`), 6 Woodruff Jacobians (`3.47e-18`), Barnard–Rubin `df_br` exact substitution (`max_err = 2.66e-15`), and Davis–Goadrich PR-AUC integral vs `quad` (`5.55e-17`) | PASS |
| **4. Independent Reference Oracles** | `7/7` | `betainc` to `1e12` (`mpmath50 <= 1.23e-13`, `scipy <= 5.32e-12`), `beta_ppf` (`4.66e-15`), `student_t_975` (`<= 1.18e-10`), Wendell–Schmee (`6/6`), `binom_cdf` (`1.96e-13`), L2 logistic vs BFGS (`theta <= 1.06e-7`, `nll <= 1.71e-13`), 60-step Lanczos Fiedler (`n <= 120`, `barbell`/`cycle <= 3.13e-16`), k-truss & MaxST (`0.0`), Hungarian vs `linear_sum_assignment` (`0.0`), SBL vs `networkx` (`7.11e-15`), and DuckDB B-Cubed vs $O(N^2)$ (`4.63e-7 <= 5e-7`) | PASS |

---

## 6. References (APA 7th Edition)

Full APA 7th edition references for all statistical, graph, and database methods cited above are maintained in [`docs/manual/06-reproducibility-and-references.md`](docs/manual/06-reproducibility-and-references.md).
