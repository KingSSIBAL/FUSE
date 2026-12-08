# 03. Comparisons, EM Training & Dirichlet `m`-Shrinkage

**Stage 2 → Comparison Levels & Training** configures Fellegi–Sunter log-odds comparison functions (Fellegi & Sunter, 1969; Good, 1950; Winkler, 1990) and fits model parameters $( \lambda, m, u )$.

## 1. Comparison Levels & Sentinel Hoisting

FUSE builds comparisons via Splink 5's `comparison_library` (Linacre et al., 2022) and custom level builders:

- **Sentinel-Hoisted Null Levels:** DuckDB's `splink_udfs` functions return `-100` on certain malformed/uncomparable inputs. On multi-threshold string distance comparisons (`jaro_winkler_similarity`, `jaro_similarity`, `damerau_levenshtein`, `levenshtein`), FUSE automatically hoists `<fn>("<col>_l", "<col>_r") = -100 OR "<col>_l" IS NULL OR "<col>_r" IS NULL` into the `is_null_level=True` level (always using `_l`/`_r` suffixes rather than `l.`/`r.` aliases inside `CustomLevel`).
- **Term Frequency (`tf`) Adjustments:** Enable TF adjustments on exact-match levels of skewed columns (e.g., `surname`, `city`) to down-weight common tokens (`Smith`) relative to rare ones. TF tables are cached in `<project>/cache/tf_<col>.parquet` using `O(1)` generation/metadata fingerprints.
- **Built-In `transactions` Multi-Tier JW Levels:** The `transactions_origin_destination` preset includes a multi-tier `memo` comparison combining payer regex extraction, 10-char prefix, **`0.92`**, **`0.85`**, 6-char prefix, and **`0.75`** Jaro–Winkler thresholds alongside date-offset (`1–2`, `3–5`, `6–14` days) and relative amount (`2%`, `5%`, `12%`) levels.
- **Opt-In `org_simhash_branch_template`:** When using an `org_simhash_128` (`S2_br`) macro column, you can add the **Organization SimHash + Branch Gate** comparison template (`comparisons.py` / `normalize/org_signature.py`). It emits 7 levels:
  1. `Null` (`<col>_s2br_l IS NULL OR <col>_s2br_r IS NULL`)
  2. **Branch number conflict** (when both records carry explicit numeric branch/store/unit IDs and those numbers differ — assigned a strong negative prior $m = 0.005, u = 0.05$)
  3. **Exact name match** (`"<col>_l" = "<col>_r"`, with term-frequency adjustment)
  4. **Hamming distance `<= 16`**
  5. **Hamming distance `<= 28`**
  6. **Hamming distance `<= 38`**
  7. `ELSE` (All other comparisons)

## 2. Unsupervised Parameter Estimation (`u`, `λ`, and `EM`)

On **Stage 2 → Training**, click **Start Training** to run the three unsupervised estimation steps:

1. **Prior $\lambda$ (`estimate_probability_two_random_records_match`):** Uses deterministic matching rules paired with an expected `deterministic_recall` (e.g., `0.70` on `fake_1000`, `0.85` on `febrl3`/`febrl4`, `0.50` on `historical_50k`, `0.25` on `transactions_origin_destination`).
2. **Non-Match Probabilities $u_0$ (`estimate_u_using_random_sampling`):** Draws random record pairs (default `max_pairs=5_000_000`, `num_chunks=10` when total rows `> 500,000`, seeded by the project seed) to estimate unbiased baseline $u_0$ probabilities.
3. **Match Probabilities $m$ via Expectation–Maximization (`estimate_parameters_using_expectation_maximisation`):**
   - Runs one EM session per configured blocking training rule with **`estimate_without_term_frequencies=True`** and **`fix_u_probabilities=True`**.
   - When total input rows `> 500,000`, FUSE defaults EM sessions to `record_sample_proportion = 500_000 / total_rows` and `max_pairs = 1_000_000` (probing per-rule pair counts cleanly).
   - Multi-session parameter estimates are reconciled by median across rules, projected onto the probability simplex (Csiszár, 1975), and clamped to `[1e-6, 1 - 1e-6]` (`[1e-9, 1 - 1e-9]` for $\lambda$).

## 3. Supervised Retraining: Dirichlet-Multinomial `m`-Shrinkage & Fixed `u_0`

After human or oracle clerical labeling in Stage 3, retraining updates **$m$ probabilities only** while keeping Splink 5's unbiased random-sampling **$u_0$ fixed (zero `u`-learning)**:

- **Why `u_0` Is Kept Fixed:** Multi-seed ablation across all 6 bundled presets confirmed that label-driven $u$-learning introduced `0.0000` accuracy gain while risking sample-bias distortion from uncertainty-sampled review queues (`v0.3.0` removed label-driven $u$-learning completely).
- **Positive-Only Label Filtering & Type Casting:** FUSE aliases `labels_current` to `unique_id_l`, `source_dataset_l`, `unique_id_r`, `source_dataset_r`, casts IDs to match the profiled `unique_id` column type (`BIGINT` or `VARCHAR`), and filters strictly `WHERE clerical_match_score = 1.0` before calling `estimate_m_from_pairwise_labels()`.
- **Dirichlet-Multinomial Shrinkage ($\alpha_0 = 20.0$):** Reading exact non-null level counts $(c_k, n_c)$ from Splink's `__splink__m_u_counts_*` table, each unfixed non-null level $k$ is shrunk toward the baseline EM prior $m_{0,k}$:
  $$m_k = \frac{c_k + \alpha_0 \cdot m_{0,k}}{n_c + \alpha_0}, \quad \alpha_0 = 20.0$$
  In `R = 10,000` Monte Carlo validation (`docs/perf/math_mc_10k.json`), this reduces parameter MSE relative to raw MLE by **84.62%** at $n_{\text{pos}}=10$, **64.13%** at $n_{\text{pos}}=25$, and **28.26%** at $n_{\text{pos}}=100$, preventing noisy weight spikes in early review rounds.
