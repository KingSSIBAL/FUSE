"""Strict FuseBaseModel DTOs for Stage 0 (Projects) and Stage 1 (Sources, Profile, Normalize, Libraries)."""

from datetime import datetime
from typing import Literal

from pydantic import AliasChoices, ConfigDict, Field

from .common import CoercedJsonValue, FuseBaseModel, StrictJsonValue
from .matching_models import BlockingRule, ComparisonConfig

_SAFE_IDENTIFIER_PATTERN = r"^[A-Za-z_][A-Za-z0-9_]{0,127}$"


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


class ProjectCreateRequest(FuseBaseModel):
    name: str
    path: str
    description: str = ""
    seed: int | None = Field(default=None, ge=0, le=2_147_483_647)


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
    unique_id_col: str | None = Field(default=None, min_length=1, max_length=128, pattern=_SAFE_IDENTIFIER_PATTERN)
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
    unique_id_col: str = Field(default="id", min_length=1, max_length=128, pattern=_SAFE_IDENTIFIER_PATTERN)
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
    unique_id_col: str = Field(..., min_length=1, max_length=128, pattern=_SAFE_IDENTIFIER_PATTERN)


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


class SourceMappingUpdateResponse(FuseBaseModel):
    status: Literal["updated"] = "updated"
    source_name: str
    mapping: dict[str, str] = Field(default_factory=dict)


class SourceUniqueIdUpdateResponse(FuseBaseModel):
    status: Literal["updated"] = "updated"
    source_name: str
    unique_id_col: str = Field(..., min_length=1, max_length=128, pattern=_SAFE_IDENTIFIER_PATTERN)


class SourceTruthColumnUpdateResponse(FuseBaseModel):
    status: Literal["updated"] = "updated"
    source_name: str
    truth_col: str | None = None


class LibraryCsvImportResponse(FuseBaseModel):
    status: Literal["imported"] = "imported"
    category: str
    count: int = Field(..., ge=0)


class SourceCatalogEntry(SourceConfigEntry):
    model_config = ConfigDict(extra="forbid", populate_by_name=True, validate_assignment=True, allow_inf_nan=False)

    path: str | None = None
    parquet_path: str | None = None
    format: str | None = None
    column_count: int | None = Field(default=None, ge=0)
    column_schema: dict[str, str] | None = Field(
        default=None, validation_alias=AliasChoices("column_schema", "schema"), serialization_alias="schema"
    )
    ground_truth_columns: list[str] | None = None
    file_size_bytes: int | None = Field(default=None, ge=0)
    ingested_at: str | None = None
    status: str | None = None
    table: str | None = None
    table_name: str | None = None
    alias: str | None = None
    incremental_delta: bool | None = None


class ProjectDetailSummary(ProjectSummary):
    updated_at: str | None = None
    link_mode: str = "dedupe_only"
    row_count: int = Field(default=0, ge=0)
    label_count: int = Field(default=0, ge=0)
    has_sources: bool = False
    is_profiled: bool = False
    is_normalized: bool = False
    has_model: bool = False
    active_model_version: str | None = None
    is_model_applied: bool = False
    has_predictions: bool = False
    has_clusters: bool = False


class ProjectStatusDetailResponse(ProjectStatusResponse):
    link_mode: str = "dedupe_only"
    total_rows: int = Field(default=0, ge=0)
    labels_count: int = Field(default=0, ge=0)
    label_count: int = Field(default=0, ge=0)
    has_sources: bool = False
    is_profiled: bool = False
    is_normalized: bool = False
    has_model: bool = False
    active_model_version: str | None = None
    is_model_applied: bool = False
    has_predictions: bool = False
    has_clusters: bool = False
    updated_at: str | None = None


class ProjectConfigDetailResponse(FuseBaseModel):
    name: str
    description: str = ""
    link_mode: str = "dedupe"
    unique_id_column_name: str | None = Field(
        default=None, min_length=1, max_length=128, pattern=_SAFE_IDENTIFIER_PATTERN
    )
    active_model_version: str | None = None
    sources: list[SourceCatalogEntry] = Field(default_factory=list)
    macros: list[MacroDefinition] = Field(default_factory=list)
    blocking: list[BlockingRule] = Field(default_factory=list)
    comparisons: list[ComparisonConfig] = Field(default_factory=list)
    deterministic_matching_rules: list[str] = Field(default_factory=list)
    libraries: list[SynonymEntry] = Field(default_factory=list)
    semantic_types: dict[str, str] = Field(default_factory=dict)
    governor_memory_limit_mb: int | None = None
    governor_threads: int | None = None
    default_reviewer: str = "reviewer"
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
