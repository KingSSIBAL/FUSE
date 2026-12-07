# Tutorial 2: `febrl4` Two-Source Linkage, LTT 3-Zone Certification & Incremental Tombstones

This walkthrough demonstrates a multi-table **`link_only`** workflow using the bundled **`febrl4`** dataset (`febrl4a` `5,000` rows + `febrl4b` `5,000` rows, `5,000` 1:1 clusters; Christen, 2008a, 2008b, 2012), covering Learn-Then-Test (**LTT**) 3-zone threshold certification, exact 2-source 1:1 bipartite matching, incremental delta linkage, and tombstone retractions.

> **Estimated time:** ~5–8 minutes · **Prerequisites:** FUSE installed on Windows 10/11 x64 (`>= 8 GB` RAM recommended).

---

## Step 1 — Load `febrl4` Preset (`link_only`) (Stage 0)

1. Open **Stage 0: Projects (`Ctrl+0`)**, click **Presets**, and load **`febrl4`** (`febrl4a` + `febrl4b`).
2. Confirm in **Project Settings** that:
   - `link_mode` is set to **`link_only`** (links records across `febrl4a` and `febrl4b` without linking a source to itself).
   - Project `seed` is `42` (or set any non-negative integer, including `0`, per `NFR-R3`).

---

## Step 2 — Inspect Multi-Source Schema & Profile (Stage 1, `Ctrl+1`)

1. Open **Stage 1: Ingest (`Ctrl+1`) → Sources** and verify both `febrl4a` and `febrl4b` appear with `unique_id` and `truth_col = cluster`.
2. Open **Profile → Run Profile** to confirm shared column schemas (`given_name`, `surname`, `street_number`, `address_1`, `suburb`, `postcode`, `state`, `date_of_birth`, `soc_sec_id`).
3. Open **Macro Chain** to verify text cleaning macros (`trim`, `lowercase`, `null_if`) across both sources.

---

## Step 3 — Blocking, EM Training & Exact 1:1 Bipartite Prediction (Stage 2, `Ctrl+2`)

1. Open **Stage 2: Matching (`Ctrl+2`) → Blocking Rules**:
   - Inspect the 7 blocking rules (`br_soc_sec_id`, `br_given_surname`, `br_dob_postcode`, `br_surname_dob`, `br_given_dob`, `br_addr_suburb`, `br_postcode_street`).
   - Optionally enable **ARCS RCNP Meta-Blocking** (`k = 20`, `max_block_size = 500`) and click **Preview Meta-Blocking** to observe how reciprocal cardinality pruning trims low-utility pairs while preserving true matches.
2. Open **Training** and click **Start Training** (`deterministic_recall = 0.85`, `fix_u_probabilities = True`).
3. Open **Predict & Cluster**:
   - Enable **1:1 Matching (`one_to_one_clustering`)** for `link_only` mode: because `febrl4` has 2 sources, FUSE solves **exact** `igraph` Maximum Weight Bipartite Matching (`Kuhn, 1955`) rather than a greedy heuristic.
   - Click **Run Predict & Cluster**.

---

## Step 4 — Blind 4-Band Holdout, Cleanlab & LTT 3-Zone Certification (Stage 3, `Ctrl+3`)

1. Open **Stage 3: Review (`Ctrl+3`)**:
   - Click **Start Holdout Round** to draw a quarantined **4-Band Stratified Holdout** sample. Note that match weights and waterfall charts stay strictly locked inside Focus Mode (`scores_visible=False`) and holdout labels are blocked from retraining (`422` quarantine).
   - Adjudicate the holdout pairs using **`M`** / **`N`** / **`U`** hotkeys (or run an interactive active-learning review round separately and retrain with **`R`**).
2. Inspect **Accuracy Dashboard**:
   - Review Horvitz–Thompson precision, recall, and $F_1$ alongside **Woodruff FPC + Korn–Graubard (1998)** 95% CIs, **Wendell–Schmee (1996)** zero-hit precision lower bounds (when `fp_hat == 0`), **OASIS** active-inference variance reduction, and **Manski (1990)** bounds if any pairs were marked **Unsure**.
3. Open **Calibration & Label Noise**:
   - Run **Cleanlab Label-Noise Audit** (`GET /api/v1/review/label-noise`) to inspect any flagged outlier labels.
   - Fit **Noise-Aware Beta Calibration** (`POST /api/v1/review/calibrate-beta`) and run **LTT 3-Zone Certification** (`POST /api/v1/review/ltt-thresholds`) at $\alpha_{\text{FDR}} = 0.05, \alpha_{\text{FNR}} = 0.05, \delta = 0.05$ to obtain certified $(\tau_{\text{lo}}, \tau_{\text{hi}})$ auto-reject / human-gray-zone / auto-accept cutoffs (Angelopoulos et al., 2025; Waudby-Smith & Ramdas, 2024).

---

## Step 5 — Incremental Batch Linkage, Hungarian Lineage & Tombstones (Stage 4, `Ctrl+4`)

1. Switch to **Stage 4: Outputs (`Ctrl+4`) → Incremental**:
   - Prepare a small CSV delta file containing a few new/edited `febrl4b`-schema records (with fresh `unique_id` values) and upload it via **Ingest Incremental Batch** (`POST /api/v1/outputs/incremental`).
   - FUSE scores only the delta records against existing records, re-clusters only the **touched subgraph**, preserves historical `cluster_id`s via **Hungarian bipartite overlap matching**, and updates the **Sequential E-C2ST Drift Monitor** (`drift_telemetry`) against the immutable baseline reference snapshot (`Pandeva et al., 2024`).
   - If any touched cluster introduces an ambiguous bridge link, inspect and resolve it via **Bridge Queue → Inspect in Focus Mode**.
2. Test **Record Tombstones (`GET /api/v1/outputs/tombstones`)**:
   - Mark a retracted record ID as a **tombstone** in Stage 4.
   - Verify that the tombstoned record is excluded from subsequent incremental candidate generation and golden-record exports while its lineage history remains auditable in `project.sqlite`.
3. Export final clusters or **Barnard–Rubin (1999) Posterior Multiple Imputation** estimates from **Stage 4 → Export**.
