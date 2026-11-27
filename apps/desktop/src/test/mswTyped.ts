import { faker } from '@faker-js/faker';
import { HttpResponse } from 'msw';
import type { ProblemDetails } from '@/api/client';
import type {
  BenchmarkDatasetInfo,
  BenchmarkErrorPair,
  BenchmarkErrorsResponse,
  BlockingAnalyseResponse,
  BlockingRule,
  BlockingSuggestion,
  BlockingValidateResponse,
  ChartResponse,
  ClusterDetailResponse,
  ClusterMetricsDetailResponse,
  ClusterSummaryItem,
  ComparisonConfig,
  ComparisonLevel,
  ComparisonPaletteResponse,
  ComparisonTemplate,
  DashboardCurvesResponse,
  DashboardKpisResponse,
  HealthResponse,
  HoldoutSampleDetailResponse,
  JobResponse,
  JobSubmitResponse,
  LabelImportResponse,
  MacroDefinition,
  MacroPreviewResponse,
  ModelComparisonResponse,
  ModelVersionSummary,
  PagedResponseJobResponse,
  PagedResponseModelVersionSummary,
  PairsPreviewResponse,
  ProfileResponse,
  ProjectConfigDetailResponse,
  ProjectDetailSummary,
  ProjectStatusDetailResponse,
  ReviewRoundDetailResponse,
  ScoredPairPreviewItem,
  SourcePreviewResponse,
  SynonymEntry,
  SynonymListResponse,
  SystemInfoResponse,
  TablePreviewResponse,
  TableSchemaResponse,
  TableSummary,
} from '@/api/generated/model';

export * from '@/api/generated/endpoints.msw';
export { faker };

export function seedTestFaker(seed = 42): void {
  faker.seed(seed);
}

export function typedProblemResponse(
  overrides: Partial<ProblemDetails> & { status: number; title?: string },
): HttpResponse<ProblemDetails> {
  const body: ProblemDetails = {
    type: 'about:blank',
    title: overrides.title ?? `HTTP Error ${overrides.status}`,
    status: overrides.status,
    detail: overrides.detail ?? null,
    remediation: overrides.remediation ?? 'Inspect request parameters and retry.',
    ...(overrides.code !== undefined ? { code: overrides.code } : {}),
    ...(overrides.request_id !== undefined ? { request_id: overrides.request_id } : {}),
    ...(overrides.job_id !== undefined ? { job_id: overrides.job_id } : {}),
    ...(overrides.instance !== undefined ? { instance: overrides.instance } : {}),
    ...(overrides.context !== undefined ? { context: overrides.context } : {}),
  };
  return HttpResponse.json(body, {
    status: overrides.status,
    headers: { 'Content-Type': 'application/problem+json' },
  });
}

export const buildHealthResponse = (overrides: Partial<HealthResponse> = {}): HealthResponse => ({
  status: 'ok',
  version: '0.1.0',
  ...overrides,
});

export const buildSystemInfoResponse = (overrides: Partial<SystemInfoResponse> = {}): SystemInfoResponse => ({
  version: '0.1.0',
  ram_total_bytes: 16 * 1024 ** 3,
  ram_available_bytes: 8 * 1024 ** 3,
  duckdb_memory_limit_bytes: 4 * 1024 ** 3,
  threads: 4,
  is_low_memory: false,
  cpu_percent: 12.5,
  ram_used_bytes: 8 * 1024 ** 3,
  duckdb_memory_usage_bytes: 64 * 1024 ** 2,
  disk_free_bytes: 100 * 1024 ** 3,
  pid: 4242,
  calibration: null,
  ...overrides,
});

export const buildProjectStatusResponse = (
  overrides: Partial<ProjectStatusDetailResponse> = {},
): ProjectStatusDetailResponse => ({
  is_open: false,
  project_name: null,
  project_dir: null,
  in_memory: true,
  sqlite_size_bytes: 0,
  duckdb_size_bytes: 0,
  sources_count: 0,
  sources_size_bytes: 0,
  active_jobs_count: 0,
  total_jobs_count: 0,
  disk_free_bytes: 100 * 1024 ** 3,
  disk_total_bytes: 500 * 1024 ** 3,
  ...overrides,
});

export const buildProjectSummary = (overrides: Partial<ProjectDetailSummary> = {}): ProjectDetailSummary => ({
  id: 'proj_1',
  name: 'Demo Project',
  path: 'C:/projects/demo',
  created_at: '2026-11-01T00:00:00Z',
  ...overrides,
});

export const buildProjectConfig = (
  overrides: Partial<ProjectConfigDetailResponse> = {},
): ProjectConfigDetailResponse => ({
  name: 'Demo Project',
  description: '',
  link_mode: 'dedupe_only',
  sources: [],
  macros: [],
  blocking: [],
  comparisons: [],
  deterministic_matching_rules: [],
  libraries: [],
  semantic_types: {},
  governor_memory_limit_mb: null,
  governor_threads: null,
  default_reviewer: 'reviewer',
  seed: 42,
  ...overrides,
});

export const buildJobResponse = (overrides: Partial<JobResponse> = {}): JobResponse => ({
  id: 'job_1',
  kind: 'predict',
  params: {},
  status: 'running',
  progress: 0.5,
  eta_s: null,
  error: null,
  created_at: '2026-11-01T00:00:00Z',
  started_at: '2026-11-01T00:00:01Z',
  finished_at: null,
  ...overrides,
});

export const buildPagedJobsResponse = (
  rows: JobResponse[] = [],
  overrides: Partial<PagedResponseJobResponse> = {},
): PagedResponseJobResponse => ({
  rows,
  total: rows.length,
  next_offset: null,
  ...overrides,
});

export const buildJobSubmitResponse = (overrides: Partial<JobSubmitResponse> = {}): JobSubmitResponse => ({
  job_id: 'job_1',
  message: 'Job submitted',
  ...overrides,
});

export const buildTableSummary = (overrides: Partial<TableSummary> = {}): TableSummary => ({
  name: 'src_default',
  type: 'VIEW',
  backend: 'duckdb',
  approx_row_count: 0,
  ...overrides,
});

export const buildTableSchemaResponse = (overrides: Partial<TableSchemaResponse> = {}): TableSchemaResponse => ({
  table_name: 'src_default',
  backend: 'duckdb',
  columns: [],
  ...overrides,
});

export const buildTablePreviewResponse = (overrides: Partial<TablePreviewResponse> = {}): TablePreviewResponse => ({
  table_name: 'src_default',
  columns: [],
  rows: [],
  total_rows: 0,
  offset: 0,
  limit: 50,
  ...overrides,
});

export const buildSourcePreviewResponse = (overrides: Partial<SourcePreviewResponse> = {}): SourcePreviewResponse => ({
  name: 'src_default',
  columns: [],
  rows: [],
  total_rows: 0,
  ...overrides,
});

export const buildProfileResponse = (overrides: Partial<ProfileResponse> = {}): ProfileResponse => ({
  source: 'src_default',
  columns: [],
  row_count: 0,
  profiled_at: '2026-11-01T00:00:00Z',
  ...overrides,
});

export const buildMacroDefinition = (overrides: Partial<MacroDefinition> = {}): MacroDefinition => ({
  id: 'macro_first_name',
  name: 'first_name',
  input_column: 'first_name',
  output_column: 'first_name',
  steps: [],
  ...overrides,
});

export const buildMacroPreviewResponse = (overrides: Partial<MacroPreviewResponse> = {}): MacroPreviewResponse => ({
  rows: [],
  ...overrides,
});

export const buildSynonymEntry = (overrides: Partial<SynonymEntry> = {}): SynonymEntry => ({
  id: 'syn_1',
  category: 'project_custom',
  term: 'corp',
  canonical: 'Corporation',
  scope: 'project',
  created_at: null,
  updated_at: null,
  ...overrides,
});

export const buildSynonymListResponse = (
  items: SynonymEntry[] = [],
  overrides: Partial<SynonymListResponse> = {},
): SynonymListResponse => ({
  items,
  total: items.length,
  offset: 0,
  limit: 100,
  ...overrides,
});

export const buildBlockingRule = (overrides: Partial<BlockingRule> = {}): BlockingRule => ({
  id: 'blk_1',
  rule_sql: 'l."email" = r."email"',
  description: 'Exact email',
  enabled: true,
  arrays_to_explode: null,
  ...overrides,
});

export const buildBlockingSuggestion = (overrides: Partial<BlockingSuggestion> = {}): BlockingSuggestion => ({
  rule_sql: 'l."dob" = r."dob"',
  description: 'Exact DOB',
  estimated_pairs: 100,
  ...overrides,
});

export const buildBlockingValidateResponse = (
  overrides: Partial<BlockingValidateResponse> = {},
): BlockingValidateResponse => ({
  valid: true,
  normalized_rules: [],
  error: null,
  code: null,
  ...overrides,
});

export const buildBlockingAnalysisResponse = (
  overrides: Partial<BlockingAnalyseResponse> = {},
): BlockingAnalyseResponse => ({
  results: [],
  cumulative_pair_count: 0,
  cached_pairs_count: 0,
  total_possible_pairs: 1000,
  total_cartesian_pairs: 1000,
  chart_spec: null,
  ...overrides,
});

export const buildComparisonLevel = (overrides: Partial<ComparisonLevel> = {}): ComparisonLevel => ({
  sql_condition: 'ELSE',
  label: 'Else',
  label_for_charts: 'Else',
  is_null_level: false,
  tf_adjustment: false,
  tf_adjustment_column: null,
  tf_adjustment_weight: null,
  tf_minimum_u_value: null,
  disable_tf_exact_match_detection: false,
  m_probability: null,
  u_probability: null,
  fix_m_probability: false,
  fix_u_probability: false,
  ...overrides,
});

export const buildComparisonConfig = (overrides: Partial<ComparisonConfig> = {}): ComparisonConfig => ({
  output_column_name: 'first_name',
  comparison_description: 'First name comparison',
  comparison_levels: [buildComparisonLevel()],
  ...overrides,
});

export const buildComparisonPaletteResponse = (
  overrides: Partial<ComparisonPaletteResponse> = {},
): ComparisonPaletteResponse => ({
  comparisons: [],
  levels: [],
  ...overrides,
});

export const buildComparisonTemplate = (overrides: Partial<ComparisonTemplate> = {}): ComparisonTemplate => ({
  id: 'person_template',
  name: 'Person Demographic Template',
  description: 'Standard person template',
  columns: ['first_name', 'surname', 'dob'],
  comparisons: [],
  ...overrides,
});

export const buildModelVersionSummary = (overrides: Partial<ModelVersionSummary> = {}): ModelVersionSummary => ({
  version: 'v1',
  kind: 'em',
  parent_version: null,
  label_count: 0,
  threshold_weight: 2.0,
  applied: true,
  created_at: '2026-11-01T00:00:00Z',
  ...overrides,
});

export const buildPagedModelsResponse = (
  rows: ModelVersionSummary[] = [],
  overrides: Partial<PagedResponseModelVersionSummary> = {},
): PagedResponseModelVersionSummary => ({
  rows,
  total: rows.length,
  next_offset: null,
  ...overrides,
});

export const buildScoredPairPreviewItem = (
  overrides: Partial<ScoredPairPreviewItem> = {},
): ScoredPairPreviewItem => ({
  join_key_l: '1',
  join_key_r: '2',
  match_weight: 4.0,
  match_probability: 0.94,
  source_dataset_l: 'default',
  source_dataset_r: 'default',
  ...overrides,
});

export const buildPairsPreviewResponse = (
  rows: ScoredPairPreviewItem[] = [],
  overrides: Partial<PairsPreviewResponse> = {},
): PairsPreviewResponse => ({
  model_version: 'v1',
  rows,
  total: rows.length,
  offset: 0,
  limit: 25,
  ...overrides,
});

export const buildChartResponse = (overrides: Partial<ChartResponse> = {}): ChartResponse => ({
  kind: 'match_weights_histogram',
  spec: {},
  ...overrides,
});

export const buildDashboardMetricsResponse = (
  overrides: Partial<DashboardKpisResponse> = {},
): DashboardKpisResponse => ({
  precision: 0.92,
  recall: 0.88,
  f1: 0.9,
  f1_ci95: null,
  f0_5: 0.912,
  f2: 0.888,
  mcc: 0.87,
  pr_auc: 0.95,
  b3_precision: 0.93,
  b3_recall: 0.89,
  b3_f1: 0.91,
  total_records: 1000,
  clusters_count: 100,
  estimated_duplicate_rate: 0.1,
  labels_count: 10,
  active_model_version: 'v1',
  truth_col: null,
  source_name: null,
  source_columns: [],
  clusters_distribution: {},
  ...overrides,
});

export const buildDashboardCurvesResponse = (
  overrides: Partial<DashboardCurvesResponse> = {},
): DashboardCurvesResponse => ({
  precision_recall: [],
  roc: [],
  threshold_selection: [],
  ...overrides,
});

export const buildModelComparisonResponse = (
  overrides: Partial<ModelComparisonResponse> = {},
): ModelComparisonResponse => ({
  left_version: 'v1',
  right_version: 'v2',
  parameter_diffs: {},
  metric_deltas: {},
  ...overrides,
});

export const buildBenchmarkErrorPair = (overrides: Partial<BenchmarkErrorPair> = {}): BenchmarkErrorPair => ({
  left_id: '10',
  right_id: '20',
  src_l: 'default',
  src_r: 'default',
  error_type: 'false_positive',
  match_weight: 3.1,
  ground_truth: false,
  ...overrides,
});

export const buildBenchmarkErrorsResponse = (
  errors: BenchmarkErrorPair[] = [],
  overrides: Partial<BenchmarkErrorsResponse> = {},
): BenchmarkErrorsResponse => ({
  run_id: 'v1',
  total_errors: errors.length,
  errors,
  ...overrides,
});

export const buildClusterItem = (
  overrides: Partial<ClusterSummaryItem> = {},
): ClusterSummaryItem => ({
  cluster_id: 'CL_1',
  size: 2,
  density: 0.9,
  is_oversized_hairball: false,
  ...overrides,
});

export const buildClusterDetailResponse = (
  overrides: Partial<ClusterDetailResponse> = {},
): ClusterDetailResponse => ({
  cluster_id: 'CL_1',
  records: [],
  edges: [],
  ...overrides,
});

export const buildClusterMetricsResponse = (
  overrides: Partial<ClusterMetricsDetailResponse> = {},
): ClusterMetricsDetailResponse => ({
  total_clusters: 0,
  singletons: 0,
  multi_record_clusters: 0,
  max_cluster_size: 1,
  size_histogram: {},
  suspicious_clusters: [],
  ...overrides,
});

export const buildHoldoutSampleResponse = (
  overrides: Partial<HoldoutSampleDetailResponse> = {},
): HoldoutSampleDetailResponse => ({
  status: 'ready',
  round_id: 'r_holdout_1',
  label_set_id: 'ls_holdout_1',
  total_sampled: 200,
  ...overrides,
});

export const buildReviewRoundResponse = (
  overrides: Partial<ReviewRoundDetailResponse> = {},
): ReviewRoundDetailResponse => ({
  id: 'round_1',
  label_set_id: 'ls_1',
  label_set_kind: 'human',
  model_in_version: 'v1',
  model_out_version: null,
  status: 'in_progress',
  current_index: 0,
  labeled_count: 0,
  record_ids: [],
  pool_pair_flips: null,
  pool_flip_rate: null,
  started_at: '2026-11-01T00:00:00Z',
  finished_at: null,
  ...overrides,
});

export const buildLabelImportResponse = (overrides: Partial<LabelImportResponse> = {}): LabelImportResponse => ({
  status: 'ok',
  label_set_id: 'ls_import_1',
  imported_count: 0,
  skipped_count: 0,
  positive_count: 0,
  negative_count: 0,
  ...overrides,
});

export const buildBenchmarkDatasetInfo = (overrides: Partial<BenchmarkDatasetInfo> = {}): BenchmarkDatasetInfo => ({
  name: 'fake_1000',
  description: 'Splink synthetic 1,000-row dataset',
  row_count: 1000,
  cluster_count: 250,
  mode: 'dedupe_only',
  has_ground_truth: true,
  ...overrides,
});
