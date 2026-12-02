"""Strict Pydantic V2 schemas for Slice D: Review, Holdout, Dashboard, and Outputs (C-03, S-10)."""

from typing import Literal, overload

from pydantic import Field

from fused_engine.schemas import BenchmarkErrorPair, ClusterMetricsResponse, CoercedJsonValue, DashboardMetricsResponse, FuseBaseModel, ReviewRoundResponse

QueueSourceKind = Literal["manual", "uncertain", "random", "suspicious", "simulation", "imported", "holdout", "bridge"]
EvaluationSourceKind = Literal["ground_truth", "holdout", "clerical_labels", "model_metrics", "none"]


class ReviewLabelSubmitRequest(FuseBaseModel):
    label_set_id: str = Field(..., min_length=1)
    round_id: str | None = None
    uid_l: str = Field(..., min_length=1)
    src_l: str = Field(..., min_length=1)
    uid_r: str = Field(..., min_length=1)
    src_r: str = Field(..., min_length=1)
    clerical_match_score: float | None = Field(default=None, ge=0.0, le=1.0)
    reviewer: str = Field(default="reviewer", min_length=1, max_length=255)
    queue_source: QueueSourceKind = "manual"
    model_version: str | None = None
    scores_visible: bool = False
    note: str | None = Field(default=None, max_length=2000)


class ReviewRoundDetailResponse(ReviewRoundResponse):
    is_holdout: bool = False


class HoldoutSampleDetailResponse(FuseBaseModel):
    status: Literal["ready", "queued"]
    job_id: str | None = None
    round_id: str | None = None
    label_set_id: str | None = None
    round: ReviewRoundDetailResponse | None = None
    cutpoints: list[float] = Field(default_factory=lambda: [-4.0, 0.0, 4.0])
    N_h: list[int] = Field(default_factory=list)
    n_sampled: list[int] = Field(default_factory=list)
    total_sampled: int = Field(default=0, ge=0)
    message: str = ""


class ConfidenceInterval95(FuseBaseModel):
    lower: float = Field(..., ge=0.0, le=1.0)
    upper: float = Field(..., ge=0.0, le=1.0)
    half_width: float = Field(..., ge=0.0, le=1.0)


class ReviewRoundHistoryItem(FuseBaseModel):
    round_id: str
    round_number: int = Field(..., ge=1)
    label_set_id: str
    label_set_kind: str | None = None
    is_holdout: bool = False
    status: str
    model_in_version: str
    model_out_version: str | None = None
    labeled_count: int = Field(default=0, ge=0)
    pool_pair_flips: int | None = Field(default=None, ge=0)
    pool_flip_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    f1: float | None = Field(default=None, ge=0.0, le=1.0)
    delta_f1: float | None = Field(default=None, ge=-1.0, le=1.0)
    started_at: str
    finished_at: str | None = None


class DashboardKpisResponse(DashboardMetricsResponse):
    evaluation_source: EvaluationSourceKind = "none"
    label_set_kind: str | None = None
    effective_sample_size: float | None = Field(default=None, ge=0.0)
    ci_95: ConfidenceInterval95 | None = None
    optimal_threshold_weight: float | None = None
    optimal_threshold_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    round_history: list[ReviewRoundHistoryItem] = Field(default_factory=list)
    response_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    n_unsure: int = Field(default=0, ge=0)
    f1_manski_lower: float | None = Field(default=None, ge=0.0, le=1.0)
    f1_manski_upper: float | None = Field(default=None, ge=0.0, le=1.0)
    precision_ci_95: ConfidenceInterval95 | None = None
    recall_ci_95: ConfidenceInterval95 | None = None
    holdout_stale: bool = False
    holdout_stale_reason: str | None = None


class ClusterDensitySummary(FuseBaseModel):
    mean_density: float = Field(default=1.0, ge=0.0, le=1.0)
    min_density: float = Field(default=1.0, ge=0.0, le=1.0)
    max_density: float = Field(default=1.0, ge=0.0, le=1.0)


class ClusterMetricsDetailResponse(ClusterMetricsResponse):
    density_summary: ClusterDensitySummary = Field(default_factory=ClusterDensitySummary)


class ClusterSummaryItem(FuseBaseModel):
    cluster_id: str
    size: int = Field(..., ge=0)
    density: float = Field(..., ge=0.0, le=1.0)
    is_oversized_hairball: bool = False
    canonical_label: str | None = None
    min_weight: float | None = None
    max_weight: float | None = None
    mean_weight: float | None = None

    @overload
    def __getitem__(self, key: Literal["cluster_id"]) -> str: ...
    @overload
    def __getitem__(self, key: Literal["size"]) -> int: ...
    @overload
    def __getitem__(self, key: Literal["density"]) -> float: ...
    @overload
    def __getitem__(self, key: Literal["is_oversized_hairball"]) -> bool: ...
    @overload
    def __getitem__(self, key: Literal["canonical_label"]) -> str | None: ...
    @overload
    def __getitem__(self, key: Literal["min_weight", "max_weight", "mean_weight"]) -> float | None: ...
    @overload
    def __getitem__(self, key: str) -> object: ...

    def __getitem__(self, key: str) -> object:
        if key in type(self).model_fields:
            return getattr(self, key)
        raise KeyError(key)


class ClusterDetailResponse(FuseBaseModel):
    cluster_id: str
    records: list[dict[str, CoercedJsonValue]] = Field(default_factory=list)
    edges: list[dict[str, CoercedJsonValue]] = Field(default_factory=list)
    total_records: int = Field(default=0, ge=0)
    total_edges: int = Field(default=0, ge=0)
    records_truncated: bool = False
    edges_truncated: bool = False
    min_weight: float | None = None
    max_weight: float | None = None
    mean_weight: float | None = None

    @overload
    def __getitem__(self, key: Literal["cluster_id"]) -> str: ...
    @overload
    def __getitem__(self, key: Literal["records", "edges"]) -> list[dict[str, CoercedJsonValue]]: ...
    @overload
    def __getitem__(self, key: Literal["total_records", "total_edges"]) -> int: ...
    @overload
    def __getitem__(self, key: Literal["records_truncated", "edges_truncated"]) -> bool: ...
    @overload
    def __getitem__(self, key: Literal["min_weight", "max_weight", "mean_weight"]) -> float | None: ...
    @overload
    def __getitem__(self, key: str) -> object: ...

    def __getitem__(self, key: str) -> object:
        if key in type(self).model_fields:
            return getattr(self, key)
        raise KeyError(key)


class HoldoutMetricsSummary(FuseBaseModel):
    round_id: str | None = None
    label_set_id: str
    sample_size: int = Field(default=0, ge=0)
    effective_sample_size: float | None = Field(default=None, ge=0.0)
    precision: float = Field(default=0.0, ge=0.0, le=1.0)
    recall: float = Field(default=0.0, ge=0.0, le=1.0)
    f1: float = Field(default=0.0, ge=0.0, le=1.0)
    f1_ci95: float | None = Field(default=None, ge=0.0, le=1.0)
    ci_95: ConfidenceInterval95 | None = None
    cutpoints: list[float] = Field(default_factory=list)
    band_populations: list[int] = Field(default_factory=list)
    response_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    n_unsure: int = Field(default=0, ge=0)
    f1_manski_lower: float | None = Field(default=None, ge=0.0, le=1.0)
    f1_manski_upper: float | None = Field(default=None, ge=0.0, le=1.0)
    precision_ci_95: ConfidenceInterval95 | None = None
    recall_ci_95: ConfidenceInterval95 | None = None
    holdout_stale: bool = False
    holdout_stale_reason: str | None = None


class EvaluationLineageSummary(FuseBaseModel):
    standard: str = "GUILD"
    uk_rap_standard: str
    model_version: str | None = None
    model_kind: str | None = None
    is_applied: bool = False
    threshold_weight: float = 0.0
    threshold_probability: float = Field(default=0.5, ge=0.0, le=1.0)
    settings_hash16: str = ""
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    splink_version: str = "5.0.0"
    duckdb_version: str = "1.5.6"


class EvaluationReportResponse(FuseBaseModel):
    generated_at: str
    project_name: str
    link_mode: str
    active_model_version: str | None = None
    evaluation_source: EvaluationSourceKind = "none"
    blind_holdout_locked: bool = False
    kpis: DashboardKpisResponse
    cluster_metrics: ClusterMetricsDetailResponse
    holdout_metrics: HoldoutMetricsSummary | None = None
    lineage: EvaluationLineageSummary
    total_errors: int = Field(default=0, ge=0)
    error_pairs: list[BenchmarkErrorPair] = Field(default_factory=list)
    markdown_report: str
    html_report: str
