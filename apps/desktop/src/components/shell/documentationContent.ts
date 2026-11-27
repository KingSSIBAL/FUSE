import type { PipelineStage } from '@/state/useUIStore';

export interface QuickstartStep {
  step: number;
  title: string;
  stage: PipelineStage;
  shortcut: string;
  summary: string;
  highlights: readonly string[];
}

export interface StageGuideItem {
  stage: PipelineStage;
  title: string;
  shortcut: string;
  workflow: string;
  whatGoodLooksLike: string;
  commonPitfalls: string;
}

export interface SqlViewItem {
  id: string;
  pattern: string;
  storage: string;
  description: string;
  sampleSql: string;
}

export interface StalenessMatrixRow {
  change: string;
  markedStale: string;
  resolution: string;
}

export interface TroubleshootingTopic {
  id: string;
  title: string;
  summary: string;
  bullets: readonly string[];
}

export const QUICKSTART_STEPS: readonly QuickstartStep[] = [
  {
    step: 1,
    title: 'Create a workspace or load a Splink 5 preset',
    stage: 'projects',
    shortcut: 'Ctrl+0',
    summary:
      'Start a local workspace with an exclusive .fuse.lock handle and select dedupe_only, link_only, or link_and_dedupe, or load one of the 6 offline Splink 5 benchmark presets (fake_1000, febrl3, febrl3_link_and_dedupe, febrl4, historical_50k, transactions_origin_destination).',
    highlights: [
      '0.8 s synthetic 10,000-pair calibration estimates pairs/sec and disk budgets for your hardware.',
      'Presets pre-fill semantic types, cleaning macros, blocking rules, and comparisons for a <= 15 min walkthrough.',
    ],
  },
  {
    step: 2,
    title: 'Ingest sources, profile columns, and run @distinct_values macros',
    stage: 'ingest',
    shortcut: 'Ctrl+1',
    summary:
      'Import CSV (UTF-8 BOM strip + 64 KB charset sniff), .xlsx (bundled DuckDB excel extension), or Parquet tables, inspect null rates and UTS #39 mixed-script confusables, and execute normalization macros.',
    highlights: [
      '@distinct_values dictionary execution evaluates phonetics, NFKC, token sort, and synonym lookups on unique values whenever cardinality < 25%, then hash-joins back.',
      'Verify value shifts in Before/after check before advancing to model configuration.',
    ],
  },
  {
    step: 3,
    title: 'Configure equi-join blocking, sentinel-hoisted comparisons, and fast EM',
    stage: 'matching',
    shortcut: 'Ctrl+2',
    summary:
      'Define sqlglot-validated equality blocking anchors, build multi-threshold comparison levels with sentinel-hoisted null handling, and estimate Fellegi-Sunter m and u parameters.',
    highlights: [
      'Custom fuzzy levels hoist null checks onto <col>_l and <col>_r suffixes (= -100 OR IS NULL) without table aliases.',
      'Fast EM runs with estimate_without_term_frequencies=True, fix_u_probabilities=True, and 5,000,000-pair random u sampling.',
    ],
  },
  {
    step: 4,
    title: 'Adjudicate uncertain pairs in Focus Mode until pool_flip_rate < 1%',
    stage: 'review',
    shortcut: 'Ctrl+3',
    summary:
      'Label stratified 70% / 20% / 10% active-learning batches in blind Focus Mode (M match, N non-match, U unsure), retrain m weights with Dirichlet shrinkage (alpha_0 = 20.0), and apply the calibrated model.',
    highlights: [
      'Scores stay hidden by default during review to prevent anchoring human decisions to uncalibrated EM priors.',
      'Stop reviewing once 2 consecutive rounds reach pool_flip_rate < 1% (< 0.01) on the 200,000-pair RESERVOIR pool.',
    ],
  },
  {
    step: 5,
    title: 'Inspect active-node clusters and stream OWASP-sanitized exports',
    stage: 'outputs',
    shortcut: 'Ctrl+4',
    summary:
      'Partition connected components at your chosen match weight threshold, audit cluster density and oversized hairball flags, and stream final tables to CSV, .xlsx, or ZSTD Parquet with .lineage.json provenance.',
    highlights: [
      'Active-node clustering extracts degree >= 1 nodes and appends degree-0 singletons via UNION ALL without duplication.',
      'Enable OWASP formula sanitization when exporting CSV or .xlsx (capped at 1,048,575 rows) for spreadsheet consumers.',
    ],
  },
];

export const STAGE_GUIDE_ITEMS: readonly StageGuideItem[] = [
  {
    stage: 'projects',
    title: 'Stage 0: Projects & workspaces',
    shortcut: 'Ctrl+0',
    workflow:
      'Create a 3-step workspace (folder, link mode, default reviewer handle), reopen a recent workspace (.fuse.lock acquisition + automatic :memory: DuckDB Parquet view hydration), or launch a Splink 5 preset.',
    whatGoodLooksLike:
      'Cold-start ready in < 1.8 s, hardware calibration completed, deterministic random seed (default 42) set before sampling, and sufficient disk space in the workspace folder for ZSTD cache and temp spill files.',
    commonPitfalls:
      'Selecting dedupe_only when matching two clean reference tables that only need cross-table linkage (choose link_only), or attempting to open a directory held by another running FUSE window.',
  },
  {
    stage: 'ingest',
    title: 'Stage 1: Ingestion & profiling',
    shortcut: 'Ctrl+1',
    workflow:
      'Import CSV, .xlsx, or Parquet files under [a-z0-9_]+ source slugs, align cross-source schemas in link modes, inspect profile_<source> null and distinct ratios, configure cleaning macros + offline synonym libraries, and run Before/after check.',
    whatGoodLooksLike:
      '100% unique non-null unique_id keys, ground-truth columns (cluster, ground_truth) excluded from matching comparisons, < 5% unparseable ISO 8601 dates or E.164 phones after cleaning, and @distinct_values active on low-cardinality fields (< 25% distinct).',
    commonPitfalls:
      'Leaving an evaluation cluster column mapped as a matching feature (target leakage), importing legacy .xls workbooks without saving as .xlsx first, or skipping Before/after check when custom regex rules over-strip tokens.',
  },
  {
    stage: 'matching',
    title: 'Stage 2: Probabilistic matching',
    shortcut: 'Ctrl+2',
    workflow:
      'Build prediction blocking rules with live cached pair counts, order mutually exclusive comparison levels with TF adjustments, run u random sampling + fast EM training, inspect waterfall and unlinkables diagnostics, and run 1D sliced Predict & cluster.',
    whatGoodLooksLike:
      'Candidate pair volume comfortably within pre-flight estimates (< 20M pairs on 8 GB-16 GB devices), strictly descending partial weights from exact match down to else, probabilities clamped inside [1e-6, 1 - 1e-6], and orthogonal EM training blocks.',
    commonPitfalls:
      'Broad blocking rules without an equality anchor (l.<col> = r.<col>) causing Cartesian blowups, writing l. or r. table aliases inside custom comparison SQL instead of <col>_l / <col>_r suffixes, or leaving downstream predictions Stale after rule edits.',
  },
  {
    stage: 'review',
    title: 'Stage 3: Clerical review',
    shortcut: 'Ctrl+3',
    workflow:
      'Draw 10-record active-learning batches (70% boundary uncertainty, 20% mid-band diversity, 10% tail audit), adjudicate pairs in blind Focus Mode (< 2 ms candidate navigation), retrain m weights with Dirichlet shrinkage, apply the model, and check Dashboard KPIs.',
    whatGoodLooksLike:
      'Blind review kept on for unbiased clerical labels, decision threshold drift |delta threshold| <= 3.0 weight points per round, rising Pairwise F1 and Extended B-Cubed (B³) F1, and stopping once 2 consecutive rounds flip < 1% of reservoir pool pairs.',
    commonPitfalls:
      'Turning on Show scores during round 1 (anchors human judgment to uncalibrated priors), forgetting to click Apply & Cluster after retraining (leaves clusters on the older model version), or ignoring amber > 3.0-point threshold drift warnings.',
  },
  {
    stage: 'outputs',
    title: 'Stage 4: Outputs & clustering',
    shortcut: 'Ctrl+4',
    workflow:
      'Review cluster KPIs (total clusters, singleton ratio, mean edge density, and > 500-node / > 5,000-edge hairball count), inspect member records in the virtualized DataGrid, stream CSV / .xlsx / Parquet exports with .lineage.json, or run touched-subgraph incremental matching.',
    whatGoodLooksLike:
      'Zero unintended > 500-node or > 5,000-edge hairball components (is_oversized_hairball = False), high mean cluster density (>= 0.5), applied model version aligned with your latest review round, and OWASP formula sanitization enabled on spreadsheet exports.',
    commonPitfalls:
      'Exporting clusters while a newly retrained model is still Unapplied, selecting .xlsx when output rows exceed 1,048,575 (use Parquet or CSV instead), or setting an overly permissive threshold that chains distinct entities via single-linkage bridges.',
  },
];

export const SQL_VIEW_CATALOG: readonly SqlViewItem[] = [
  {
    id: 'profile',
    pattern: 'profile_<source>',
    storage: 'cache/profile_<source>.parquet',
    description:
      'Per-column DuckDB types (dtype), total/null/distinct counts, null_percentage, min/max bounds, placeholder_count, and Unicode UTS #39 mixed_script_count (mounted per source slug).',
    sampleSql:
      'SELECT column_name, dtype, null_percentage, ROUND(100.0 * distinct_count / NULLIF(total_count, 0), 2) AS distinct_pct, mixed_script_count FROM profile_default ORDER BY null_percentage DESC LIMIT 50;',
  },
  {
    id: 'norm',
    pattern: 'norm_<source>',
    storage: 'cache/norm_<source>.parquet',
    description:
      'Normalized source records materialized per source slug alongside raw src_<source> (@distinct_values dictionary execution, UAX #15 NFKC, E.164 phones, ISO 8601 dates).',
    sampleSql: 'SELECT unique_id, first_name, surname, dob FROM norm_default LIMIT 50;',
  },
  {
    id: 'tf',
    pattern: 'tf_<col>',
    storage: 'cache/tf_<col>.parquet',
    description:
      'Value relative-frequency lookup tables used by Splink 5 term-frequency adjustments to boost rare token agreements and dampen common values.',
    sampleSql: 'SELECT * FROM tf_surname ORDER BY 2 DESC LIMIT 25;',
  },
  {
    id: 'clusters',
    pattern: 'clusters / clusters_v<N>',
    storage: 'cache/clusters_v<N>.parquet',
    description:
      'Canonical cluster assignments for model version N (also aliased as unversioned clusters; multi-source modes prefix unique_id as <source>:<uid>).',
    sampleSql:
      'SELECT cluster_id, COUNT(*) AS member_count FROM clusters_v1 GROUP BY cluster_id ORDER BY member_count DESC LIMIT 25;',
  },
  {
    id: 'scored_pairs',
    pattern: 'scored_pairs / scored_v<N>',
    storage: 'pairs/<hash16>/scored/v<N>/*.parquet',
    description:
      'Pairwise Fellegi-Sunter match weights and posterior probabilities (including source_dataset_l/r) hydrated across 2M-pair Parquet chunks for model version N.',
    sampleSql:
      'SELECT source_dataset_l, unique_id_l, source_dataset_r, unique_id_r, match_weight, match_probability FROM scored_pairs ORDER BY match_weight DESC LIMIT 50;',
  },
];

export const STALENESS_MATRIX: readonly StalenessMatrixRow[] = [
  {
    change: 'Source added or removed',
    markedStale: 'Profile, Normalization, Matching, Review, Outputs',
    resolution: 'Re-run Profile and Normalization in 1 Ingest, then Train and Predict & cluster.',
  },
  {
    change: 'Column mapping or semantic type edited',
    markedStale: 'Profile and all downstream stages',
    resolution: 'Rebuild column profiles and re-verify cleaning macros in 1 Ingest.',
  },
  {
    change: 'Normalization macro or synonym library edited',
    markedStale: 'Before/after check, blocking pairs, TF tables, Training, Predict, clusters',
    resolution: 'Run Normalize in 1 Ingest, then retrain and re-score in 2 Matching.',
  },
  {
    change: 'Prediction blocking rule modified',
    markedStale: 'Predict & cluster (trained model weights stay valid)',
    resolution: 'Run Predict & cluster in 2 Matching without repeating EM training.',
  },
  {
    change: 'Comparison level, training rule, link mode, or seed changed',
    markedStale: 'Training, Predict & cluster, and downstream outputs',
    resolution: 'Re-run EM Training and Predict & cluster in 2 Matching.',
  },
  {
    change: 'Review round retrained (Model vN Unapplied)',
    markedStale: 'Full pairwise scores and entity clusters',
    resolution: 'Click Apply & Cluster in 3 Review -> Rounds to activate Model vN and rebuild predictions and clusters.',
  },
  {
    change: 'Decision threshold adjusted only',
    markedStale: 'Clusters only (pairwise scores remain valid)',
    resolution: 'Re-run fast active-node clustering at the updated cutoff weight.',
  },
  {
    change: 'Clerical labels added or imported (labels_current)',
    markedStale: 'Labels never expire; downstream Training, Dashboard, and Outputs marked stale',
    resolution: 'Labels persist by (source_dataset, unique_id) across upstream rebuilds; click Retrain Model to update weights.',
  },
];

export const TROUBLESHOOTING_TOPICS: readonly TroubleshootingTopic[] = [
  {
    id: 'low-memory-spill',
    title: 'Low-memory (4 GB–8 GB RAM) disk spill & governor throttling',
    summary:
      'FUSE opens DuckDB as zero-WAL :memory: governed by SET memory_limit and SET temp_directory = "<project>/temp" so out-of-core sorts, O(N) B³ joins, and 2M-pair skinny Parquet chunks spill cleanly to SSD.',
    bullets: [
      'On 4 GB–8 GB Windows machines, the host governor automatically clamps DuckDB memory and emits governor.low_memory when free RAM tightens, throttling concurrency and disabling UI animations.',
      'Prediction jobs checkpoint coarse 1D slices (step="block_slice") and 2M-pair chunks (step="score_chunk") with retain_matching_columns=False so interrupted runs resume from the last completed chunk.',
      'Keep at least 2x-3x your raw source Parquet size free on the workspace drive for temporary spill files during large blocking joins.',
    ],
  },
  {
    id: 'support-bundle',
    title: 'PII-redacted support bundle (.zip) diagnostics',
    summary:
      'When reporting an engine error or job failure, export a support bundle from the TopBar archive icon, Command Palette (Ctrl+K), or the button below.',
    bullets: [
      'Scrubs local Windows user paths (<REDACTED_USER>) and ephemeral 127.0.0.1 Bearer tokens ([REDACTED_TOKEN]) before packaging.',
      'Includes sanitized ring-buffer logs, RFC 9457 problem codes, hardware calibration metrics, and structural config metadata.',
      'Never exports raw CSV/Excel/Parquet records, clerical review notes, or entity attribute values from project.sqlite.',
    ],
  },
];
