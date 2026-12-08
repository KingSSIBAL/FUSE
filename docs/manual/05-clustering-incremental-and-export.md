# 05. Clustering, Topology, Incremental Linkage & Export

**Stage 4 (`Ctrl+4`)** turns pairwise scores into entity clusters, diagnoses structural hairballs, merges incremental batches, and exports auditable golden records.

## 1. Clustering Algorithms

Under **Stage 2 → Predict & Cluster** or **Stage 4 → Clusters**, choose how candidate edges form clusters at `threshold_match_weight` ($\tau$):

| Mode | Algorithm & When to Use |
| :--- | :--- |
| **Connected Components** *(default)* | Calls standalone `splink.clustering.cluster_pairwise_predictions_at_threshold` on degree $\ge 1$ active nodes (`match_weight >= -2.0`), then `UNION ALL`s degree-0 singletons in one pass. Fast transitive closure when false-positive bridges are rare. |
| **Signed Correlation Clustering (Leiden CPM)** | Runs `igraph` Leiden Constant Potts Model (Traag et al., 2011, 2019; Csárdi & Nepusz, 2006) on shifted log-odds weights $w_{ij} + 0.25$ (`resolution = 0.25`, `max_nodes = 50,000`, `max_edges = 500,000` per component) to sever weak false-positive bridges automatically. |
| **1:1 Bipartite SBL (`link_only`)** | For 2-source `link_only` projects, solves **exact** `igraph` Maximum Weight Bipartite Matching (`one_to_one_clustering`; Kuhn, 1955) so each left record links to at most one right record; falls back to greedy SBL with deterministic tie-breakers on 3+ sources. |

### Atomic Human ML / CL Constraints

Adjudicated **non-holdout** human labels (`1.0` Must-Link, `0.0` Cannot-Link) are enforced atomically during clustering (`cluster/correlation/constraints.py`): ML edges override threshold cuts and CL pairs are prohibited from co-clustering (when ML and CL conflict transitively, Cannot-Link takes strict priority while non-conflicting ML components remain preserved).

## 2. Topology Diagnostics: $k$-Truss, Fiedler Value & MaxST

Before running `compute_graph_metrics()`, FUSE filters clusters exceeding **`500` nodes or `5,000` edges** out of `igraph` and emits SQL-computed `is_oversized_hairball = True` summary rows so giant hairballs never exhaust RAM. For inspected clusters (within `MAX_KTRUSS_NODES = 2,000`, `MAX_KTRUSS_EDGES = 20,000`), FUSE computes:

- **Edge Trussness & $k$-Truss Cascade:** Exact Wang–Cheng (2012) $O(|E|^{1.5})$ triangle-support peeling (Cohen, 2008) with bipartite-density awareness (`0.75` threshold) to distinguish genuine dense cliques from sprawling transitive chains.
- **60-Step Lanczos Fiedler Value ($\lambda_2$):** Estimates algebraic connectivity via a 60-step Lanczos tridiagonalization + Sturm bisection (`_FIEDLER_HAIRBALL_THRESHOLD = 0.25`) to detect bottlenecked barbell clusters.
- **MaxST Bottleneck Confidence:** Computes the minimum edge weight along the unique path between each pair in the cluster's Maximum Spanning Tree (`compute_maxst_bottleneck_confidence`) to flag fragile transitive links and Tarjan bridge edges (Tarjan, 1974).
- **Accuracy Evaluation (`O(N)` Extended B-Cubed):** When a `truth_col` is present, FUSE computes Pairwise Precision/Recall/$F_1$/$F_{0.5}$/$F_2$/MCC/PR-AUC plus **Extended B-Cubed** Precision, Recall, and $F_1$ (Bagga & Baldwin, 1998; Amigó et al., 2009) in `O(N)` spillable DuckDB SQL, guarding `truth_col` against `sum(n_c * (n_c - 1) / 2) > 50M` placeholder explosions.

## 3. Incremental Matching, Hungarian Lineage, Tombstones & Drift

On **Stage 4 → Incremental**, ingest new delta records (`POST /api/v1/outputs/incremental`) or mark retracted records as **tombstones** (`GET /api/v1/outputs/tombstones`):

1. **Touched-Subgraph Re-Clustering:** FUSE scores new records against the active corpus and re-clusters only the induced subgraph of touched clusters—never re-clustering untouched clusters.
2. **Hungarian Cluster ID Stability:** Component-decomposed bipartite Hungarian matching (`match_cluster_ids_hungarian`; Kuhn, 1955; Csárdi & Nepusz, 2006) preserves historical `cluster_id` identifiers across incremental batches by maximizing member overlap.
3. **Tombstone Retraction:** Retracted `unique_id`s are excluded from future incremental candidates, active bridge resolution, and golden-record exports while preserving full lineage audit logs.
4. **Sequential E-C2ST Drift Monitor & Shock-Gated Online EM:** Step 0 snapshots an immutable baseline reference (`drift_ref_<mv>.parquet`, up to 4,000 rows in deterministic hash order) so later batches never contaminate the baseline. Each batch runs an anytime-valid Ville supermartingale Classifier Two-Sample Test (`SequentialEC2STMonitor`; Pandeva et al., 2024) at $\alpha = 0.05$ (`e_value = 1 / alpha = 20.0` rejection threshold) alongside optional shock-gated Cappé–Moulines (2009) online EM $m$-updates.

## 4. Golden-Record Survivorship (FD-MPD) & Posterior Multiple Imputation Export

On **Stage 4 → Export**:

- **Export Formats:** Stream `clusters`, `golden_records`, `pairwise_edges`, or `model_package` to **CSV**, **Parquet** (`ZSTD`), or **Excel (`.xlsx`)**. `.xlsx` export is automatically disabled in the UI when rows exceed **`1,048,575`** (Excel's row limit), and CSV/XLSX exports offer **OWASP formula sanitization** (prefixing leading `=`, `+`, `-`, `@`, `\t`, `\r` cells).
- **FD-MPD Golden-Record Survivorship (`GET/PUT /api/v1/outputs/survivorship`):** Resolves one canonical row per cluster using medoid selection (`resolve_golden_record_fd_mpd`) repaired against configured **Unary Functional Dependencies** (Bohannon et al., 2005) with nested `LIST`/`STRUCT` support and permutation-invariant tie-breaking.
- **Posterior Multiple Imputation (MI) Export:** Draws $M$ stochastic cluster realizations from link posterior probabilities, computes cluster-level estimates per realization, and pools means and 95% confidence intervals via **Barnard & Rubin (1999)** small-sample Student-$t$ degrees of freedom (Rubin, 1987).
