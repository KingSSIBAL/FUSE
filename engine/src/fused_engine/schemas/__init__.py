"""Pydantic V2 DTO schemas for the FUSE API surface (C-03, S-10)."""

import contextlib
import math
from datetime import date, datetime, time
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any, Generic, Literal, TypeVar
from uuid import UUID

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, JsonValue, WithJsonSchema

from fused_engine import __version__

T = TypeVar("T")
JobContext = Any  # type: ignore[explicit-any]


def _unwrap_item(val: object) -> object:
    item_fn = getattr(val, "item", None)
    if not callable(item_fn):
        return val
    with contextlib.suppress(TypeError, ValueError):
        return item_fn()
    return val


def _coerce_float_or_decimal(val: float | Decimal) -> object:
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    return float(val) if val.is_finite() else None


def _coerce_container_or_item(val: object) -> object:
    if isinstance(val, dict):
        return {str(k): _coerce_scalar(v) for k, v in val.items()}
    if isinstance(val, (list, tuple, set, frozenset)):
        return [_coerce_scalar(item) for item in val]
    unwrapped = _unwrap_item(val)
    return _coerce_scalar(unwrapped) if unwrapped is not val else val


def _coerce_scalar(val: object) -> object:
    if val is None or isinstance(val, (str, int)):
        return val
    if isinstance(val, (float, Decimal)):
        return _coerce_float_or_decimal(val)
    if isinstance(val, (datetime, date, time)):
        return val.isoformat()
    if isinstance(val, (Path, UUID)):
        return str(val)
    if isinstance(val, (bytes, bytearray, memoryview)):
        return bytes(val).decode("utf-8", errors="replace")
    return _coerce_container_or_item(val)


CoercedJsonValue = Annotated[JsonValue, BeforeValidator(_coerce_scalar), WithJsonSchema({})]
StrictJsonValue = Annotated[JsonValue, WithJsonSchema({})]


class FuseBaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True, validate_assignment=True, allow_inf_nan=False)


class ProblemDetails(FuseBaseModel):
    type: str = "about:blank"
    title: str
    status: int
    detail: str | None = None
    instance: str | None = None
    remediation: str = "Check the request parameters and try again."
    code: str = "FUSE_ERROR"
    request_id: str | None = None
    job_id: str | None = None
    context: dict[str, CoercedJsonValue] = Field(default_factory=dict)


class DiagnosticsSnapshotResponse(FuseBaseModel):
    generated_at: str
    versions: dict[str, str]
    resources: dict[str, CoercedJsonValue]
    project: dict[str, CoercedJsonValue] | None = None
    recent_jobs: list[dict[str, CoercedJsonValue]] = Field(default_factory=list)
    recent_sql_traces: list[dict[str, CoercedJsonValue]] = Field(default_factory=list)
    recent_job_logs: dict[str, list[str]] = Field(default_factory=dict)


class PagedResponse(FuseBaseModel, Generic[T]):
    rows: list[T]
    total: int
    next_offset: int | None = None


class HealthResponse(FuseBaseModel):
    status: str = "ok"
    version: str = __version__


class SystemInfoResponse(FuseBaseModel):
    version: str
    ram_total_bytes: int
    ram_available_bytes: int
    duckdb_memory_limit_bytes: int
    threads: int
    is_low_memory: bool
    cpu_percent: float | None = None
    ram_used_bytes: int | None = None
    duckdb_memory_usage_bytes: int | None = None
    disk_free_bytes: int | None = None
    pid: int | None = None
    calibration: dict[str, CoercedJsonValue] | None = None


class JobResponse(FuseBaseModel):
    id: str
    kind: str
    params: dict[str, CoercedJsonValue]
    status: str
    progress: float
    eta_s: int | None = None
    error: str | None = None
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None


class JobSubmitResponse(FuseBaseModel):
    job_id: str
    message: str = "Job queued"


class JobCancelResponse(FuseBaseModel):
    job_id: str
    status: str
    message: str
    cancelled: bool


class JobResumeResponse(FuseBaseModel):
    job_id: str
    message: str = "Job resumed and queued"


class JobEventEnvelope(FuseBaseModel):
    event_type: str
    job_id: str | None = None
    kind: str | None = None
    progress: float | None = Field(default=None, ge=0.0, le=1.0)
    step: str | None = None
    message: str | None = None
    error: str | None = None
    timestamp: str
    units_done: int | None = None
    units_total: int | None = None
    eta_s: float | None = None
    rows_out: int | None = None
    chunk_key: str | None = None
    status: str | None = None
    row_count: int | None = None
    duration_ms: float | None = None
    params: dict[str, CoercedJsonValue] | None = None
    interrupted_jobs: list[str] | None = None
    available_bytes: int | None = None
    threshold_bytes: int | None = None
    data: dict[str, CoercedJsonValue] = Field(default_factory=dict)


class FrequencyItem(FuseBaseModel):
    value: str
    count: int = Field(..., ge=0)
    percentage: float = Field(..., ge=0.0, le=100.0)


class HistogramBucket(FuseBaseModel):
    bucket_index: int = Field(default=0, ge=0)
    bucket_min: float | str | None = None
    bucket_max: float | str | None = None
    count: int = Field(default=0, ge=0)
    percentage: float = Field(default=0.0, ge=0.0, le=100.0)


class JunkStats(FuseBaseModel):
    total_junk_count: int = Field(default=0, ge=0)
    junk_percentage: float = Field(default=0.0, ge=0.0, le=100.0)
    untrimmed_whitespace_count: int = Field(default=0, ge=0)
    leading_whitespace_count: int = Field(default=0, ge=0)
    trailing_whitespace_count: int = Field(default=0, ge=0)
    control_char_count: int = Field(default=0, ge=0)
    empty_string_count: int = Field(default=0, ge=0)
    placeholder_count: int = Field(default=0, ge=0)
    mixed_script_count: int = Field(default=0, ge=0)
    placeholder_breakdown: dict[str, int] = Field(default_factory=dict)
    detected_patterns: list[str] = Field(default_factory=list)


class ProfileColumnStats(FuseBaseModel):
    column: str = Field(..., min_length=1)
    dtype: str = Field(..., min_length=1)
    total_count: int = Field(default=0, ge=0)
    null_count: int = Field(default=0, ge=0)
    null_percentage: float = Field(default=0.0, ge=0.0, le=100.0)
    distinct_count: int = Field(default=0, ge=0)
    min_value: str | None = None
    max_value: str | None = None
    avg_string_length: float | None = Field(default=None, ge=0.0)
    top_frequencies: list[FrequencyItem] = Field(default_factory=list)
    histogram_buckets: list[HistogramBucket] = Field(default_factory=list)
    junk_stats: JunkStats | None = None
    suggested_semantic_type: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    profiled_at: datetime | str | None = Field(default=None, exclude=True)
    recommended_normalizations: list[str] = Field(default_factory=list)
    patterns: list[str] = Field(default_factory=list)


class ProfileResponse(FuseBaseModel):
    source: str = Field(..., min_length=1)
    columns: list[ProfileColumnStats]
    row_count: int = Field(..., ge=0)
    profiled_at: str | None = None


class ProfileTriggerRequest(FuseBaseModel):
    source_name: str | None = None
    columns: list[str] | None = None
    sample_size: int | None = Field(default=None, ge=1)


class SemanticTypesUpdateRequest(FuseBaseModel):
    source_name: str | None = None
    semantic_types: dict[str, str] = Field(default_factory=dict)


class SemanticTypesUpdateResponse(FuseBaseModel):
    status: str = "updated"
    semantic_types: dict[str, str] = Field(default_factory=dict)


class MacroStep(FuseBaseModel):
    type: str = Field(..., min_length=1)
    params: dict[str, StrictJsonValue] = Field(default_factory=dict)
    enabled: bool = True


class MacroDefinition(FuseBaseModel):
    id: str
    name: str
    input_column: str
    output_column: str
    steps: list[MacroStep] = Field(default_factory=list)


class MacroPreviewRequest(FuseBaseModel):
    macro: MacroDefinition
    sample_values: list[str | None] = Field(default_factory=list)


class DiffSegment(FuseBaseModel):
    operation: str
    text: str


class MacroPreviewRow(FuseBaseModel):
    input_value: str | None = None
    output_value: str | None = None
    diff_segments: list[DiffSegment] = Field(default_factory=list)


class MacroPreviewResponse(FuseBaseModel):
    input_values: list[str | None] = Field(default_factory=list)
    output_values: list[str | None] = Field(default_factory=list)
    rows: list[MacroPreviewRow] = Field(default_factory=list)


class NormalizeTriggerRequest(FuseBaseModel):
    source_name: str | None = None
    macros: list[MacroDefinition] | None = None


class SynonymEntry(FuseBaseModel):
    id: str
    category: str
    term: str
    canonical: str
    variants: list[str] = Field(default_factory=list)
    scope: Literal["project", "global"] = "project"
    created_at: str | None = None
    updated_at: str | None = None


class SynonymCreateRequest(FuseBaseModel):
    category: str = Field(..., min_length=1)
    term: str = Field(..., min_length=1)
    canonical: str = Field(..., min_length=1)
    variants: list[str] = Field(default_factory=list)
    scope: Literal["project", "global"] = "project"


class SynonymListResponse(FuseBaseModel):
    items: list[SynonymEntry]
    total: int = Field(..., ge=0)
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=50, ge=1, le=1000)


class BlockingRule(FuseBaseModel):
    id: str = Field(..., min_length=1)
    rule_sql: str = Field(..., min_length=1)
    description: str = ""
    enabled: bool = True
    arrays_to_explode: list[str] | None = None


class BlockingAnalysisRequest(FuseBaseModel):
    rules: list[BlockingRule]


class BlockingSuggestion(FuseBaseModel):
    rule_sql: str
    description: str
    estimated_pairs: int = Field(default=0, ge=0)


class BlockingValidateRequest(FuseBaseModel):
    rule_sql: str = ""


class BlockingValidateResponse(FuseBaseModel):
    valid: bool
    normalized_rules: list[str] = Field(default_factory=list)
    error: str | None = None
    code: str | None = None


class ComparisonLevel(FuseBaseModel):
    sql_condition: str
    label: str = ""
    label_for_charts: str = ""
    is_null_level: bool = False
    tf_adjustment: bool = False
    tf_adjustment_column: str | None = None
    tf_adjustment_weight: float | None = None
    tf_minimum_u_value: float | None = None
    disable_tf_exact_match_detection: bool = False
    m_probability: float | None = Field(default=None, gt=0.0, lt=1.0)
    u_probability: float | None = Field(default=None, gt=0.0, lt=1.0)
    fix_m_probability: bool = False
    fix_u_probability: bool = False


class ComparisonConfig(FuseBaseModel):
    output_column_name: str
    comparison_levels: list[ComparisonLevel] = Field(default_factory=list)
    comparison_description: str = ""


class ComparisonCompileRequest(FuseBaseModel):
    comparison_type: str = "CustomComparison"
    column: str | None = None
    partner_column: str | None = None
    params: dict[str, StrictJsonValue] = Field(default_factory=dict)
    comparison: ComparisonConfig | None = None
    engine_type: Literal["duckdb"] = "duckdb"


class ComparisonLevelMeta(FuseBaseModel):
    name: str
    category: str
    description: str
    example: str


class ComparisonMeta(ComparisonLevelMeta):
    default_params: dict[str, CoercedJsonValue] = Field(default_factory=dict)


class ComparisonPaletteResponse(FuseBaseModel):
    comparisons: list[ComparisonMeta]
    levels: list[ComparisonLevelMeta]


class ComparisonTemplate(FuseBaseModel):
    id: str
    name: str
    description: str
    columns: list[str]
    comparisons: list[ComparisonConfig]


class TrainModelRequest(FuseBaseModel):
    kind: Literal["em", "u", "prior", "labels", "retrain_round", "full", "initial"] = "em"
    label_set_id: str | None = None
    max_pairs: int | None = Field(default=None, gt=0)
    record_sample_proportion: float | None = Field(default=None, gt=0.0, le=1.0)
    training_rule: str | None = None
    seed: int | None = Field(default=None, ge=0, le=2_147_483_647)
    max_iterations: int | None = Field(default=None, ge=1, le=500)
    em_convergence: float | None = Field(default=None, gt=0.0, lt=1.0)
    fix_u_probabilities: bool | None = None
    estimate_without_term_frequencies: bool | None = None
    materialize_tf_tables: bool = True
    tf_adjustment_columns: list[str] | None = None
    deterministic_matching_rules: list[str] | None = None


class ModelVersionSummary(FuseBaseModel):
    version: str
    kind: str
    parent_version: str | None = None
    label_count: int = 0
    threshold_weight: float = 0.0
    metrics: dict[str, CoercedJsonValue] = Field(default_factory=dict)
    applied: bool = False
    created_at: str


class PreflightRequest(FuseBaseModel):
    model_version: str | None = None
    sample_fraction: float = Field(default=0.05, gt=0.0, le=1.0)
    threshold_match_weight: float | None = None


class PreflightResponse(FuseBaseModel):
    estimated_pairs: int = Field(..., ge=0)
    estimated_disk_bytes: int = Field(..., ge=0)
    estimated_duration_s: float = Field(..., ge=0.0)
    disk_available_bytes: int = Field(..., ge=0)
    is_feasible: bool
    warning: str | None = None
    estimated_clusters: int | None = Field(default=None, ge=0)
    estimated_singletons: int | None = Field(default=None, ge=0)
    pairs_above_threshold: int | None = Field(default=None, ge=0)


class PredictRequest(FuseBaseModel):
    model_version: str
    mode: Literal["pool", "full"] = "pool"
    threshold: float | None = None
    threshold_match_weight: float | None = None
    sample_fraction: float | None = Field(default=None, gt=0.0, le=1.0)
    pool_size: int | None = Field(default=None, ge=1)
    chunk_size: int | None = None
    num_chunks: int | None = None


class ClusterRequest(FuseBaseModel):
    model_version: str | None = None
    threshold: float | None = None
    threshold_match_weight: float | None = None
    auto_threshold: bool | None = None
    method: Literal["connected_components", "single_best_links", "correlation_clustering"] | None = None
    ties_method: Literal["lowest_id", "drop", "highest_weight", "random"] = "lowest_id"
    hairball_node_cutoff: int | None = Field(default=None, ge=1)


class PredictStatusResponse(FuseBaseModel):
    model_version: str | None = None
    clusters_model_version: str | None = None
    scored_pairs_count: int = Field(default=0, ge=0)
    clusters_count: int = Field(default=0, ge=0)
    pool_ready: bool = False
    full_ready: bool = False


class ScoredPairPreviewItem(FuseBaseModel):
    join_key_l: str | int
    join_key_r: str | int
    match_weight: float
    match_probability: float
    source_dataset_l: str | None = None
    source_dataset_r: str | None = None


class PairsPreviewResponse(FuseBaseModel):
    model_version: str | None = None
    rows: list[ScoredPairPreviewItem] = Field(default_factory=list)
    total: int = 0
    offset: int = 0
    limit: int = 50


class ProjectCreateRequest(FuseBaseModel):
    name: str
    path: str
    description: str = ""


class ProjectOpenRequest(FuseBaseModel):
    path: str


class ProjectSummary(FuseBaseModel):
    id: str
    name: str
    path: str
    created_at: str | None = None


class SourceConfigEntry(FuseBaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True, validate_assignment=True, allow_inf_nan=False)

    name: str = ""
    file_path: str | None = None
    unique_id_col: str | None = None
    truth_col: str | None = None
    row_count: int | None = None
    columns: list[str] | None = None
    mapping: dict[str, str] | None = None


class ProjectCloseResponse(FuseBaseModel):
    status: str = "closed"
    message: str = "Project closed successfully"


class ProjectStatusResponse(FuseBaseModel):
    is_open: bool
    project_name: str | None = None
    project_dir: str | None = None
    in_memory: bool = False
    sqlite_size_bytes: int = 0
    duckdb_size_bytes: int = 0
    sources_count: int = 0
    sources_size_bytes: int = 0
    active_jobs_count: int = 0
    total_jobs_count: int = 0
    disk_free_bytes: int = 0
    disk_total_bytes: int = 0


class ProjectSettings(FuseBaseModel):
    name: str = "Active Project"
    description: str = ""
    link_mode: str = "dedupe"
    governor_memory_limit_mb: int | None = None
    governor_threads: int | None = None
    default_reviewer: str = "reviewer"
    seed: int = Field(default=42, ge=0, le=2_147_483_647)


class StageStatusEntry(FuseBaseModel):
    stage: str
    stale: bool
    reason: str | None = None
    stale_since: str | None = None


class ProjectStagesResponse(FuseBaseModel):
    stages: dict[str, StageStatusEntry] = Field(default_factory=dict)


class TableSummary(FuseBaseModel):
    name: str
    type: str
    backend: str = "duckdb"
    approx_row_count: int | None = None


class ColumnSchema(FuseBaseModel):
    name: str
    type: str
    nullable: bool = True
    primary_key: bool = False


class TableSchemaResponse(FuseBaseModel):
    table_name: str
    backend: str
    columns: list[ColumnSchema]


class TablePreviewResponse(FuseBaseModel):
    table_name: str
    columns: list[str]
    rows: list[dict[str, CoercedJsonValue]]
    total_rows: int
    offset: int = 0
    limit: int = 50


class GridQueryRequest(FuseBaseModel):
    table_name: str
    limit: int = Field(default=50, ge=1, le=1000)
    offset: int = Field(default=0, ge=0, le=2_147_483_647)
    sort_col: str | None = None
    sort_dir: Literal["asc", "desc"] = "asc"
    filter_col: str | None = None
    filter_val: str | None = None


class QueryExecuteRequest(FuseBaseModel):
    sql: str = Field(..., min_length=1, max_length=100000)
    limit: int = Field(default=100, ge=1, le=1000)
    offset: int = Field(default=0, ge=0)
    timeout_s: float = Field(default=30.0, ge=1.0, le=120.0)


class QueryExecuteResponse(FuseBaseModel):
    columns: list[str]
    rows: list[dict[str, CoercedJsonValue]]
    row_count: int
    total_estimated: int | None = None
    duration_ms: float


class SourceIngestRequest(FuseBaseModel):
    name: str
    file_path: str
    unique_id_col: str = "id"
    truth_col: str | None = None


class SourcePreviewRequest(FuseBaseModel):
    source_name: str | None = None
    file_path: str | None = None
    limit: int = Field(default=50, ge=1, le=500)


class SourceMappingRequest(FuseBaseModel):
    source_name: str
    mapping: dict[str, str] = Field(default_factory=dict)


class SourceUniqueIdRequest(FuseBaseModel):
    source_name: str
    unique_id_col: str


class SourceTruthColumnRequest(FuseBaseModel):
    source_name: str
    truth_col: str | None = None


class SourcePreviewResponse(FuseBaseModel):
    name: str
    columns: list[str]
    types: dict[str, str] = Field(default_factory=dict)
    rows: list[dict[str, CoercedJsonValue]]
    total_rows: int


class BenchmarkDatasetInfo(FuseBaseModel):
    name: str
    description: str
    row_count: int
    cluster_count: int
    mode: str
    has_ground_truth: bool = True


class LoadDatasetRequest(FuseBaseModel):
    create_or_switch: bool = False
    path: str | None = None


class LoadDatasetResponse(FuseBaseModel):
    status: str = "loaded"
    dataset: str
    path: str
    sources: list[str]
    row_count: int
    preset_applied: bool = True
    profile_job_ids: list[str] = Field(default_factory=list)


class LabelSetCreateRequest(FuseBaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    kind: Literal["human", "simulation", "imported", "holdout"] = "human"


class LabelSetSummary(FuseBaseModel):
    id: str
    name: str
    kind: str
    created_at: str


class ReviewRoundCreateRequest(FuseBaseModel):
    label_set_id: str = Field(..., min_length=1)
    sample_size: int = Field(default=10, ge=1, le=1000)
    mix_uncertain: float = Field(default=0.7, ge=0.0, le=1.0)
    mix_random: float = Field(default=0.2, ge=0.0, le=1.0)
    mix_suspicious: float = Field(default=0.1, ge=0.0, le=1.0)


class ReviewRoundResponse(FuseBaseModel):
    id: str
    label_set_id: str
    label_set_kind: str | None = None
    model_in_version: str
    model_out_version: str | None = None
    status: str = "in_progress"
    current_index: int = Field(default=0, ge=0)
    labeled_count: int | None = Field(default=None, ge=0)
    record_ids: list[str | int]
    pool_pair_flips: int | None = Field(default=None, ge=0)
    pool_flip_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    started_at: str
    finished_at: str | None = None
    metrics_delta: dict[str, CoercedJsonValue] | None = None


class ReviewCursorUpdateRequest(FuseBaseModel):
    current_index: int = Field(..., ge=0)
    status: Literal["in_progress", "completed", "paused", "aborted"] | None = None


class LabelSubmitResponse(FuseBaseModel):
    status: str = "saved"
    label_id: str | int


class LabelImportRequest(FuseBaseModel):
    file_path: str = Field(..., min_length=1)
    uid_l_col: str = Field(default="unique_id_l", min_length=1)
    uid_r_col: str = Field(default="unique_id_r", min_length=1)
    score_col: str | None = "clerical_match_score"
    src_l_col: str | None = None
    src_r_col: str | None = None
    positive_only: bool = False
    label_set_name: str = Field(default="imported_labels", min_length=1, max_length=255)
    kind: Literal["imported", "holdout"] = "imported"
    round_id: str | None = None


class LabelImportResponse(FuseBaseModel):
    status: str = "imported"
    label_set_id: str
    imported_count: int = Field(..., ge=0)
    skipped_count: int = Field(default=0, ge=0)
    positive_count: int = Field(..., ge=0)
    negative_count: int = Field(..., ge=0)


class HoldoutSampleRequest(FuseBaseModel):
    n_per_band: int = Field(default=250, ge=1, le=2500)
    cutpoints: list[float] = Field(default_factory=lambda: [-4.0, 0.0, 4.0], min_length=3, max_length=3)
    seed: int | None = Field(default=None, ge=0, le=2_147_483_647)
    model_version: str | None = None
    label_set_name: str = Field(default="Measuring Dataset (Holdout)", min_length=1, max_length=255)
    force_resample: bool = False


class WorksheetExportRequest(FuseBaseModel):
    destination_path: str | None = None
    format: Literal["xlsx", "csv"] | None = None


class WorksheetExportResponse(FuseBaseModel):
    status: str = "exported"
    round_id: str
    path: str
    format: Literal["xlsx", "csv"]
    row_count: int = Field(..., ge=0)
    columns: list[str] = Field(default_factory=list)


class ReviewTicketResponse(FuseBaseModel):
    ticket_id: str
    nonce: str = ""
    url: str
    expires_in_s: int = Field(default=60, ge=1, le=86400)


class BenchmarkErrorPair(FuseBaseModel):
    left_id: str
    right_id: str
    src_l: str = "default"
    src_r: str = "default"
    error_type: str
    match_weight: float
    ground_truth: bool


class BenchmarkErrorsResponse(FuseBaseModel):
    run_id: str
    total_errors: int = Field(..., ge=0)
    errors: list[BenchmarkErrorPair]


class DashboardMetricsResponse(FuseBaseModel):
    precision: float = Field(default=0.0, ge=0.0, le=1.0)
    recall: float = Field(default=0.0, ge=0.0, le=1.0)
    f1: float = Field(default=0.0, ge=0.0, le=1.0)
    f1_ci95: float | None = Field(default=None, ge=0.0, le=1.0)
    f0_5: float = Field(default=0.0, ge=0.0, le=1.0)
    f2: float = Field(default=0.0, ge=0.0, le=1.0)
    mcc: float = Field(default=0.0, ge=-1.0, le=1.0)
    pr_auc: float = Field(default=0.0, ge=0.0, le=1.0)
    b3_precision: float = Field(default=0.0, ge=0.0, le=1.0)
    b3_recall: float = Field(default=0.0, ge=0.0, le=1.0)
    b3_f1: float = Field(default=0.0, ge=0.0, le=1.0)
    total_records: int = Field(default=0, ge=0)
    clusters_count: int = Field(default=0, ge=0)
    estimated_duplicate_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    labels_count: int = Field(default=0, ge=0)
    active_model_version: str | None = None
    truth_col: str | None = None
    source_name: str | None = None
    source_columns: list[str] = Field(default_factory=list)
    clusters_distribution: dict[str, int] = Field(default_factory=dict)


class CurvePoint(FuseBaseModel):
    x: float
    y: float
    threshold: float | None = None


class DashboardCurvesResponse(FuseBaseModel):
    precision_recall: list[CurvePoint] = Field(default_factory=list)
    roc: list[CurvePoint] = Field(default_factory=list)
    threshold_selection: list[CurvePoint] = Field(default_factory=list)


class ClusterMetricsResponse(FuseBaseModel):
    total_clusters: int = Field(default=0, ge=0)
    singletons: int = Field(default=0, ge=0)
    multi_record_clusters: int = Field(default=0, ge=0)
    max_cluster_size: int = Field(default=0, ge=0)
    size_histogram: dict[str, int] = Field(default_factory=dict)
    suspicious_clusters: list[dict[str, CoercedJsonValue]] = Field(default_factory=list)


class ModelComparisonResponse(FuseBaseModel):
    left_version: str
    right_version: str
    metric_deltas: dict[str, float] = Field(default_factory=dict)
    parameter_diffs: dict[str, CoercedJsonValue] = Field(default_factory=dict)


class ExportRequest(FuseBaseModel):
    destination_path: str = Field(..., min_length=1)
    table_name: str | None = None
    export_type: Literal["clusters", "pairs", "labels"] = "clusters"
    format: Literal["parquet", "csv", "xlsx"] = "parquet"
    model_version: str | None = None
    columns: list[str] | None = None
    where_clause: str | None = None
    sanitize_formulas: bool = True


class ModelPackageResponse(FuseBaseModel):
    model_version: str
    splink_settings: dict[str, CoercedJsonValue]
    macros_config: list[dict[str, CoercedJsonValue]]
    libraries_snapshot: list[dict[str, CoercedJsonValue]]
    exported_at: str
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    settings_hash16: str = ""
    splink_version: str = "5.0.0"
    duckdb_version: str = "1.5.6"


class IncrementalMatchRequest(FuseBaseModel):
    file_path: str = ""
    source_name: str = Field(..., min_length=1)
    model_version: str | None = None


class BridgeItemResponse(FuseBaseModel):
    id: str
    record_id: str
    source_dataset: str = ""
    candidate_cluster_ids: list[str]
    match_weights: dict[str, float]
    model_version: str | None = None
    created_at: str


class BridgeResolveRequest(FuseBaseModel):
    action: Literal["merge", "attach", "new_cluster"]
    target_cluster_id: str | None = None


class BridgeResolveResponse(FuseBaseModel):
    bridge_id: str
    status: str = "resolved"


class ChartCatalogItem(FuseBaseModel):
    kind: str
    description: str
    required_params: list[str] = Field(default_factory=list)


class ChartResponse(FuseBaseModel):
    kind: str
    spec: dict[str, CoercedJsonValue]


class ScorePairRequest(FuseBaseModel):
    uid_l: str = Field(..., min_length=1)
    src_l: str = Field(default="default", min_length=1)
    uid_r: str = Field(..., min_length=1)
    src_r: str = Field(default="default", min_length=1)
    model_version: str | None = None


from fused_engine.schemas.ingest_projects import (  # noqa: E402
    LibraryCsvImportResponse,
    ProjectConfigDetailResponse,
    ProjectDetailSummary,
    ProjectStatusDetailResponse,
    SourceCatalogEntry,
    SourceMappingUpdateResponse,
    SourceTruthColumnUpdateResponse,
    SourceUniqueIdUpdateResponse,
)
from fused_engine.schemas.matching_models import BlockingAnalyseResponse, BlockingRuleAnalysisResult, ComparisonCompileResponse, ModelDeleteResponse, SplinkBlockingRuleSpec, SplinkSettingsJsonResponse  # noqa: E402
from fused_engine.schemas.review_outputs import (  # noqa: E402
    ClusterDensitySummary,
    ClusterDetailResponse,
    ClusterMetricsDetailResponse,
    ClusterSummaryItem,
    ConfidenceInterval95,
    DashboardKpisResponse,
    EvaluationLineageSummary,
    EvaluationReportResponse,
    EvaluationSourceKind,
    HoldoutMetricsSummary,
    HoldoutSampleDetailResponse,
    QueueSourceKind,
    ReviewLabelSubmitRequest,
    ReviewRoundDetailResponse,
    ReviewRoundHistoryItem,
)

__all__ = [
    "BenchmarkDatasetInfo",
    "BenchmarkErrorPair",
    "BenchmarkErrorsResponse",
    "BlockingAnalyseResponse",
    "BlockingAnalysisRequest",
    "BlockingRule",
    "BlockingRuleAnalysisResult",
    "BlockingSuggestion",
    "BlockingValidateRequest",
    "BlockingValidateResponse",
    "BridgeItemResponse",
    "BridgeResolveRequest",
    "BridgeResolveResponse",
    "ChartCatalogItem",
    "ChartResponse",
    "ClusterDensitySummary",
    "ClusterDetailResponse",
    "ClusterMetricsDetailResponse",
    "ClusterMetricsResponse",
    "ClusterRequest",
    "ClusterSummaryItem",
    "CoercedJsonValue",
    "ColumnSchema",
    "ComparisonCompileRequest",
    "ComparisonCompileResponse",
    "ComparisonConfig",
    "ComparisonLevel",
    "ComparisonLevelMeta",
    "ComparisonMeta",
    "ComparisonPaletteResponse",
    "ComparisonTemplate",
    "ConfidenceInterval95",
    "CurvePoint",
    "DashboardCurvesResponse",
    "DashboardKpisResponse",
    "DashboardMetricsResponse",
    "DiagnosticsSnapshotResponse",
    "DiffSegment",
    "EvaluationLineageSummary",
    "EvaluationReportResponse",
    "EvaluationSourceKind",
    "ExportRequest",
    "FrequencyItem",
    "FuseBaseModel",
    "GridQueryRequest",
    "HealthResponse",
    "HistogramBucket",
    "HoldoutMetricsSummary",
    "HoldoutSampleDetailResponse",
    "HoldoutSampleRequest",
    "IncrementalMatchRequest",
    "JobCancelResponse",
    "JobContext",
    "JobEventEnvelope",
    "JobResponse",
    "JobResumeResponse",
    "JobSubmitResponse",
    "JunkStats",
    "LabelImportRequest",
    "LabelImportResponse",
    "LabelSetCreateRequest",
    "LabelSetSummary",
    "LabelSubmitResponse",
    "LibraryCsvImportResponse",
    "LoadDatasetRequest",
    "LoadDatasetResponse",
    "MacroDefinition",
    "MacroPreviewRequest",
    "MacroPreviewResponse",
    "MacroPreviewRow",
    "MacroStep",
    "ModelComparisonResponse",
    "ModelDeleteResponse",
    "ModelPackageResponse",
    "ModelVersionSummary",
    "NormalizeTriggerRequest",
    "PagedResponse",
    "PairsPreviewResponse",
    "PredictRequest",
    "PredictStatusResponse",
    "PreflightRequest",
    "PreflightResponse",
    "ProblemDetails",
    "ProfileColumnStats",
    "ProfileResponse",
    "ProfileTriggerRequest",
    "ProjectCloseResponse",
    "ProjectConfigDetailResponse",
    "ProjectCreateRequest",
    "ProjectDetailSummary",
    "ProjectOpenRequest",
    "ProjectSettings",
    "ProjectStagesResponse",
    "ProjectStatusDetailResponse",
    "ProjectStatusResponse",
    "ProjectSummary",
    "QueryExecuteRequest",
    "QueryExecuteResponse",
    "QueueSourceKind",
    "ReviewCursorUpdateRequest",
    "ReviewLabelSubmitRequest",
    "ReviewRoundCreateRequest",
    "ReviewRoundDetailResponse",
    "ReviewRoundHistoryItem",
    "ReviewRoundResponse",
    "ReviewTicketResponse",
    "ScorePairRequest",
    "ScoredPairPreviewItem",
    "SemanticTypesUpdateRequest",
    "SemanticTypesUpdateResponse",
    "SourceCatalogEntry",
    "SourceConfigEntry",
    "SourceIngestRequest",
    "SourceMappingRequest",
    "SourceMappingUpdateResponse",
    "SourcePreviewRequest",
    "SourcePreviewResponse",
    "SourceTruthColumnRequest",
    "SourceTruthColumnUpdateResponse",
    "SourceUniqueIdRequest",
    "SourceUniqueIdUpdateResponse",
    "SplinkBlockingRuleSpec",
    "SplinkSettingsJsonResponse",
    "StageStatusEntry",
    "StrictJsonValue",
    "SynonymCreateRequest",
    "SynonymEntry",
    "SynonymListResponse",
    "SystemInfoResponse",
    "TablePreviewResponse",
    "TableSchemaResponse",
    "TableSummary",
    "TrainModelRequest",
    "WorksheetExportRequest",
    "WorksheetExportResponse",
]
