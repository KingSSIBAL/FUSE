"""Strict Pydantic V2 schemas for Slice D: Review, Holdout, Dashboard, Clusters, Charts, and Outputs (C-03, S-10)."""

from typing import Literal, overload

from pydantic import Field

from .common import CoercedJsonValue, FuseBaseModel
from .project_config import SurvivorshipConfig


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
    ktruss_hairball_count: int = Field(default=0, ge=0)
    min_maxst_confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class ModelComparisonResponse(FuseBaseModel):
    left_version: str
    right_version: str
    metric_deltas: dict[str, float] = Field(default_factory=dict)
    parameter_diffs: dict[str, CoercedJsonValue] = Field(default_factory=dict)


class ExportRequest(FuseBaseModel):
    destination_path: str = Field(..., min_length=1)
    table_name: str | None = None
    export_type: Literal["clusters", "pairs", "labels", "golden_records", "posterior_mi"] = "clusters"
    format: Literal["parquet", "csv", "xlsx"] = "parquet"
    model_version: str | None = None
    columns: list[str] | None = None
    where_clause: str | None = None
    sanitize_formulas: bool = True
    mi_imputations: int = Field(default=20, ge=2, le=100)
    include_conflict_audit: bool | None = None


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


class OasisActiveInferenceMetrics(FuseBaseModel):
    precision: float = Field(default=0.0, ge=0.0, le=1.0)
    recall: float = Field(default=0.0, ge=0.0, le=1.0)
    f1: float = Field(default=0.0, ge=0.0, le=1.0)
    tp: float = Field(default=0.0, ge=0.0)
    fp: float = Field(default=0.0, ge=0.0)
    fn: float = Field(default=0.0, ge=0.0)
    total_matches: float = Field(default=0.0, ge=0.0)
    sample_size: int = Field(default=0, ge=0)
    population_size: int = Field(default=0, ge=0)


class ReviewRoundDetailResponse(ReviewRoundResponse):
    is_holdout: bool = False
    oasis_metrics: OasisActiveInferenceMetrics | None = None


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
    oasis_metrics: OasisActiveInferenceMetrics | None = None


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
    is_ktruss_hairball: bool = False
    maxst_bottleneck_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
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
    def __getitem__(self, key: Literal["is_oversized_hairball", "is_ktruss_hairball"]) -> bool: ...
    @overload
    def __getitem__(self, key: Literal["canonical_label"]) -> str | None: ...
    @overload
    def __getitem__(
        self, key: Literal["min_weight", "max_weight", "mean_weight", "maxst_bottleneck_confidence"]
    ) -> float | None: ...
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
    is_ktruss_hairball: bool = False
    maxst_bottleneck_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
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
    def __getitem__(self, key: Literal["records_truncated", "edges_truncated", "is_ktruss_hairball"]) -> bool: ...
    @overload
    def __getitem__(
        self, key: Literal["min_weight", "max_weight", "mean_weight", "maxst_bottleneck_confidence"]
    ) -> float | None: ...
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


class LabelNoiseItem(FuseBaseModel):
    uid_l: str
    src_l: str = "default"
    uid_r: str
    src_r: str = "default"
    clerical_match_score: float = Field(..., ge=0.0, le=1.0)
    predicted_probability: float = Field(..., ge=0.0, le=1.0)
    self_confidence: float = Field(..., ge=0.0, le=1.0)
    suspected_mislabel: bool = False
    label_set_id: str | None = None
    round_id: str | None = None


class LabelNoiseResponse(FuseBaseModel):
    model_version: str | None = None
    total_labeled: int = Field(default=0, ge=0)
    suspected_count: int = Field(default=0, ge=0)
    items: list[LabelNoiseItem] = Field(default_factory=list)


class BetaCalibrationRequest(FuseBaseModel):
    label_set_id: str | None = None
    model_version: str | None = None
    max_eta: float = Field(default=0.30, ge=0.0, lt=0.5)
    exclude_suspected_mislabels: bool = False
    bins: int = Field(default=10, ge=2, le=50)


class CalibrationReliabilityBin(FuseBaseModel):
    bin_lower: float = Field(..., ge=0.0, le=1.0)
    bin_upper: float = Field(..., ge=0.0, le=1.0)
    count: int = Field(..., ge=0)
    mean_predicted: float = Field(..., ge=0.0, le=1.0)
    empirical_positive_rate: float = Field(..., ge=0.0, le=1.0)


class BetaCalibrationResponse(FuseBaseModel):
    model_version: str | None = None
    sample_count: int = Field(default=0, ge=0)
    a: float = Field(..., ge=0.0)
    b: float = Field(..., ge=0.0)
    c: float
    eta: float = Field(..., ge=0.0, lt=0.5)
    ece_before: float = Field(..., ge=0.0, le=1.0)
    ece_after: float = Field(..., ge=0.0, le=1.0)
    brier_before: float = Field(..., ge=0.0, le=1.0)
    brier_after: float = Field(..., ge=0.0, le=1.0)
    reliability_bins: list[CalibrationReliabilityBin] = Field(default_factory=list)
    persisted: bool = False


class LttThresholdsRequest(FuseBaseModel):
    label_set_id: str | None = None
    model_version: str | None = None
    alpha_fdr: float = Field(default=0.05, gt=0.0, lt=1.0)
    alpha_fnr: float = Field(default=0.05, gt=0.0, lt=1.0)
    delta: float = Field(default=0.05, gt=0.0, lt=1.0)
    grid_steps: int = Field(default=100, ge=2, le=1000)
    upper_grid: list[float] | None = None
    lower_grid: list[float] | None = None
    use_beta_calibration: bool = True
    weights: list[float] | None = None


class LttThresholdsResponse(FuseBaseModel):
    model_version: str | None = None
    certified: bool
    sample_count: int = Field(default=0, ge=0)
    tau_lo: float | None = Field(default=None, ge=0.0, le=1.0)
    tau_hi: float | None = Field(default=None, ge=0.0, le=1.0)
    alpha: float = Field(..., gt=0.0, lt=1.0)
    alpha_fdr: float = Field(..., gt=0.0, lt=1.0)
    alpha_fnr: float = Field(..., gt=0.0, lt=1.0)
    delta: float = Field(..., gt=0.0, lt=1.0)
    empirical_fdr: float | None = Field(default=None, ge=0.0, le=1.0)
    empirical_fnr: float | None = Field(default=None, ge=0.0, le=1.0)
    auto_reject_count: int = Field(default=0, ge=0)
    clerical_count: int = Field(default=0, ge=0)
    auto_accept_count: int = Field(default=0, ge=0)
    persisted: bool = False


class ClusterTombstoneItem(FuseBaseModel):
    id: int = Field(..., ge=1)
    old_cluster_id: str
    new_cluster_id: str | None = None
    event_type: Literal["merge", "split", "retire"]
    batch_id: str
    created_at: str


class DriftFeatureScore(FuseBaseModel):
    feature: str
    weight: float = Field(..., ge=0.0)


class DriftTelemetrySummary(FuseBaseModel):
    steps: int = Field(default=0, ge=0)
    e_value: float = Field(default=1.0, ge=0.0)
    wealth: float = Field(default=1.0, ge=0.0)
    log_wealth: float = 0.0
    alarm_threshold: float = Field(default=20.0, gt=0.0)
    accuracy: float = Field(default=0.5, ge=0.0, le=1.0)
    alarmed: bool = False
    online_em_m_hat: float | None = Field(default=None, ge=0.0, le=1.0)
    online_em_accepted: bool | None = None
    prior_shift_bits: float = 0.0
    top_drift_features: list[DriftFeatureScore] = Field(default_factory=list)
    updated_at: str | None = None


class TombstonesResponse(FuseBaseModel):
    items: list[ClusterTombstoneItem] = Field(default_factory=list)
    total: int = Field(default=0, ge=0)
    drift_telemetry: DriftTelemetrySummary | None = None


class SurvivorshipConflictEntry(FuseBaseModel):
    column: str
    strategy: str
    chosen: CoercedJsonValue = None
    candidates: list[CoercedJsonValue] = Field(default_factory=list)


class SurvivorshipPreviewItem(FuseBaseModel):
    cluster_id: str
    cluster_size: int = Field(..., ge=1)
    golden_record: dict[str, CoercedJsonValue] = Field(default_factory=dict)
    conflict_count: int = Field(default=0, ge=0)
    conflicts: list[SurvivorshipConflictEntry] = Field(default_factory=list)


class SurvivorshipConfigResponse(FuseBaseModel):
    config: SurvivorshipConfig
    available_columns: list[str] = Field(default_factory=list)
    available_sources: list[str] = Field(default_factory=list)
    preview: list[SurvivorshipPreviewItem] = Field(default_factory=list)
