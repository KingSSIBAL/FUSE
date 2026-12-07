# 02. Blocking & Meta-Blocking

**Stage 2 → Blocking Rules** narrows $O(N^2)$ candidate comparisons into tractable subsets while preserving recall (Christen, 2012; Linacre et al., 2022).

## 1. Writing Blocking Rules

You can build blocking rules visually or via SQL:

- **Equi-Join Anchor Requirement:** FUSE parses every blocking rule with `sqlglot`. Each rule (or top-level `OR` branch) must contain at least one equality predicate linking left and right records (`l.<expr> = r.<expr>`).
- **Automatic `OR` Splitting:** Top-level `OR` clauses are automatically split into separate blocking branches so DuckDB executes hash joins instead of slow nested-loop scans.
- **Array Blocking (`arrays_to_explode`):** For array-valued columns—such as `B1` `rare_token_idf` outputs—specify `arrays_to_explode: ["<array_col>"]` so Splink explodes tokens into an equi-join key.
- **Per-Rule Blocking Counts:** Preview pair counts before scoring; counts are cached per blocking signature in `blocking_cache` using deterministic sampling where needed.

### `B1` + Plain Jaro–Winkler Warning

When a project pairs **`B1` (`rare_token_idf` / `_rare_tokens`) array blocking** with a **plain Jaro–Winkler comparator** on the same text column without a token-order-invariant comparator, FUSE displays an accessible alert in the Blocking Editor:

> *B1 rare-token IDF blocking recalls reordered multi-token names, but plain Jaro–Winkler alone cannot rank reordered tokens and degrades PR-AUC. Add a token-order-invariant comparator (e.g., `org_simhash_128` / `S2_br`, `token_sort`, `jaccard`, `array_intersect`, or `columns_reversed`) in Comparison Levels.*

Always pair `B1` blocking on reordered multi-word strings with a token-order-invariant comparison level so recalled candidates receive accurate partial-match weights.

## 2. ARCS RCNP & CBS CNP Meta-Blocking

When multiple overlapping blocking rules still produce bloated blocks or excessive candidate pairs, enable **Meta-Blocking** (Papadakis et al., 2014, 2016) under **Blocking Rules** (`GET/PUT /api/v1/blocking/metablocking`, `POST /api/v1/blocking/metablocking/preview`):

| Mode | Weighting Scheme | Pruning Strategy | Best For |
| :--- | :--- | :--- | :--- |
| **`arcs_rcnp`** *(recommended default)* | **ARCS** (Aggregate Reciprocal Cardinality Scheme): weights each candidate pair by $\sum_{b \in B_{u,v}} 1 / |b|$ so small, selective blocks carry more weight than huge noisy blocks | **RCNP** (Reciprocal Cardinality Node Pruning): retains an edge $(u, v)$ only when it ranks in the top-$k$ neighbors of **both** $u$ and $v$ | High-precision pruning on multi-rule demographic or 10M-scale workloads |
| **`cbs_cnp`** | **CBS** (Common Blocks Scheme): counts shared blocks $\|B_{u,v}\|$ | **CNP** (Cardinality Node Pruning): retains top-$k$ neighbors per node | Simple block-overlap pruning when block cardinalities are uniform |

Meta-blocking executes as spillable DuckDB SQL with configurable `k` (`>= 1`), `max_block_size` (`>= 2`, dropping oversized hub blocks before graph construction), and full support for `dedupe_only`, `link_and_dedupe`, and `link_only` cross-source pair ordering. During prediction (`predict/metablock.py`), pruned pairs are joined cleanly via Parquet-spilled `SEMI JOIN` before scoring.

## 3. 1D Blocking Slices & 2M-Pair Partitioning

At large scale, FUSE avoids single monolithic candidate materializations:

1. **Preflight Estimation:** `MemoryGovernor.calibrate_hardware()` estimates candidate pair count, projected disk footprint, and runtime against free disk space.
2. **Coarse 1D Slices:** FUSE divides left-table blocking into $B$ coarse 1D slices (`compute_blocked_pairs_for_predict_chunk`, auto-capped at **`MAX_AUTO_BLOCK_SLICES = 256`**), checkpointing each slice (`step='block_slice'`, `chunk_key='slice_{i}_of_{B}'`).
3. **Uniform 2M-Pair Chunks:** Blocked pairs are partitioned into uniform `blocked_slice_{i}_part_{k}.parquet` chunks (`BLOCKING_PARTITION_SIZE = 2,000,000` pairs) and scored skinny (`retain_matching_columns=False`, `retain_intermediate_calculation_columns=False`) with `ZSTD` compression (`ROW_GROUP_SIZE 122880`). Wide comparison columns are re-materialized on demand only for `score_pairs()` (`slt.js`, waterfall charts, cluster inspection, and pairwise exports) or `10,000`-row sampled `comparison_viewer_dashboard` charts.
