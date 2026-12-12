# 04. Clerical Review, Calibration & Holdout Evaluation

**Stage 3 (`Ctrl+3`)** closes the active-learning loop: human reviewers (or ground-truth oracles) adjudicate informative pairs, inspect label noise and calibrated thresholds, and quantify true precision, recall, and $F_1$ via a strictly quarantined 4-band stratified holdout.

## 1. Stratified Review Pool & Active-Learning Batch Queue

When you run **Predict & Cluster** in Stage 2, FUSE constructs a bounded review pool `pairs/<hash16>/pool/review_pool_v<N>.parquet` via single-pass `USING SAMPLE 200000 ROWS (RESERVOIR, seed)` (Vitter, 1985) over the `±6` match-weight uncertainty band, sorted by `unique_id_l`, with a `UBIGINT pair_id` hash and embedded `fuse_pool_meta` Parquet metadata (no separate `.link_type` sidecar).

Each **Review Round** draws an `N = 10`-record batch via a single-pass CTE stratified across:

- **70%** high-uncertainty boundary records (prioritizing `suspicious_uids` and Tarjan `bridge_edges` stored in `ModelVersion.metrics_json`; Tarjan, 1974),
- **20%** mid-band diversity records, and
- **10%** high-confidence tail audit records.

Top-50 candidate pairs for each sampled record are materialized into `review/round_<id>_candidates.parquet` so pair navigation inside Focus Mode runs in `< 2 ms`.

## 2. Focus Mode & Keyboard Hotkeys

Click **Focus Mode** to hide shell chrome (`TopBar`, `StageSidebar`, `JobBar`) and enter a non-scrolling 70/30 split running Splink's `slt.js` viewer inside a sandboxed `127.0.0.1` iframe verified by `event.source`, a 128-bit session `nonce`, and `scores_visible`:

| Key | Action | Visual Badge |
| :--- | :--- | :--- |
| **`M` / `Y` / `1`** | Mark pair as **Match** (`1.0`) | Blue + `check` icon (Okabe–Ito colorblind-safe) |
| **`N` / `2`** | Mark pair as **Non-Match** (`0.0`) | Vermilion + `x` icon (never red) |
| **`U` / `3`** | Mark pair as **Unsure** (`NULL` score — excluded from binary $m$ updates, tracked in Manski bounds) | Grey + `help-circle` icon |
| **`B`** | Toggle **Blind Mode** (starts `true` so match weights/waterfalls stay hidden during review) | — |
| **`←` / `→` / `Backspace` / `Ctrl+Z`** | Navigate previous/next candidate or undo | — |
| **`R`** | Retrain model from completed review round | — |

### Round-End Convergence Cue (`pool_pair_flips`)

After retraining, `score_pool` rescores `review_pool_v<N>.parquet` (`threshold_match_weight=None`) and joins on `pair_id` in `< 10 ms` to compute dual-threshold `pool_pair_flips` (`(old >= tau_old) != (new >= tau_new)`). FUSE recommends stopping active learning once **`pool_pair_flips < 1%` for 2 consecutive rounds**.

## 3. Cleanlab, Noise-Aware Beta Calibration & Weighted LTT 3-Zone Certification

FUSE exposes three complementary statistical calibration diagnostics in Stage 3:

1. **Cleanlab Confident Learning (`GET /api/v1/review/label-noise`):** Runs 5-fold stratified L2-regularized out-of-fold logistic cross-validation (`detect_noisy_labels_confident_learning`) to flag potentially mislabeled Match/Non-Match pairs (Northcutt et al., 2021).
2. **Noise-Aware 3-Parameter Beta Calibration (`POST /api/v1/review/calibrate-beta`):** Fits monotonic Beta calibration parameters $(a, b, c)$ alongside class-conditional asymmetric label-noise rates $(\eta_{01}, \eta_{10}) \in [0, \text{max\_eta}]^2$ (reporting mean $\eta = (\eta_{01} + \eta_{10})/2$) via Nelder–Mead simplex optimization (`Lagarias et al., 1998; Kull et al., 2017`).
3. **Weighted LTT 3-Zone Threshold Certification (`POST /api/v1/review/ltt-thresholds`):** Certifies a lower auto-reject threshold $\tau_{\text{lo}}$ and upper auto-accept threshold $\tau_{\text{hi}}$ (`0 < tau_lo <= tau_hi < 1`, minimizing the gray-zone width $\tau_{\text{hi}} - \tau_{\text{lo}}$) controlling FDR $\le \alpha_{\text{FDR}}$ and FNR $\le \alpha_{\text{FNR}}$ at family-wise error probability $\delta$ (Angelopoulos et al., 2025). When importance/inverse-propensity weights are non-uniform, `max_weight` **must** be provided and FUSE evaluates Waudby-Smith & Ramdas (2024) fixed-prior betting-mixture $e$-values (`_weighted_betting_p_value`), returning `None` cleanly whenever sample size or evidence is insufficient to certify safely. Multi-threshold certification applies an exact finite-sample Holm–Bonferroni step-down over all $K$ grid hypotheses (no data-dependent skipping of thresholds); the formal certificate shows it is non-vacuous (`fwer_multi = 0.002598 > fwer_single = 0.000722`, both $\le \delta/2 = 0.025$, with $\tau = 0.95$ certifying across 21 cells).

## 4. OASIS Active Inference & 4-Band Stratified Holdout

- **Blind Holdout Quarantine:** Labels collected inside a **4-Band Stratified Holdout** round (`holdout`) are strictly quarantined (`422` if ever passed to training/retraining) and always reviewed blind (`scores_visible=False`).
- **Survey-Weighted Horvitz–Thompson + Woodruff + Korn–Graubard + Wendell–Schmee:**
  - Point estimates use Horvitz–Thompson inverse-propensity weighting $\hat{w}_h = N_h / n_h$ across strata (Horvitz & Thompson, 1952).
  - Variance and Kish effective sample size $n_{\text{eff}}$ apply finite-population correction (`Woodruff, 1971; Kish, 1965`).
  - Precision and Recall 95% confidence intervals use **Korn–Graubard (1998)** design-adjusted exact Beta intervals, **Wendell–Schmee (1996)** hypergeometric zero-hit bounds when $\hat{\text{FP}} = 0$ on incomplete strata, and **Clopper–Pearson (1934)** exact binomial fallback on zero-hit Band-0 counts. Interval degrees of freedom use Welch–Satterthwaite effective df, and Korn–Graubard scales by $t_{n-1,0.975} / t_{\text{df},0.975}$. When several strata have zero hits, the Wendell–Schmee bound is solved jointly across strata at a simultaneous two-sided 95% level ($\alpha_{\text{ws}} = 0.025$, split $0.0125 / 0.0125$ when both FP and FN zero-hit strata exist for $F_1$), and unseen false positives are capped at each stratum's predicted positives.
  - When reviewers mark pairs **Unsure**, FUSE computes **Manski (1990)** worst-case partial-identification bounds `[f1_manski_lower, f1_manski_upper]`.
- **OASIS Active Inference (`review/oasis.py`):** Computes variance-optimal F1 propensities proportional to $(1 - 0.5\,\text{F1}_0)\sqrt{p(1-p)}$ (above threshold) and $(0.5\,\text{F1}_0)\sqrt{p(1-p)}$ (below) with an exploration floor (`0.15`), streaming in DuckDB SQL (`compute_oasis_f1_propensities_duckdb`) and delivering doubly-robust `TP`, `FN`, and `F1` estimates (Marchant & Rubinstein, 2017). Two options are off by default: adaptive propensity updates from the running $\hat{F}_1$ (`update_oasis_f1_propensities`, `f1_estimate=`), and delta-method variance with 95% Wald CIs (`include_variance=True` on `estimate_active_inference_metrics*`).
- **4-Line Benchmark & PR-AUC:** Evaluates `truth_space_table_from_labels_with_predictions_sqls` at rounded `0.1` weight steps and computes tie-accurate Davis–Goadrich (2006) nonlinear-interpolated PR-AUC with finite/non-NaN guards (Davis & Goadrich, 2006; Boyd et al., 2013).
