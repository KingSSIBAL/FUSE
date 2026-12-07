"""Strict Pydantic V2 schemas for dashboard KPIs, evaluation reports, noise, calibration, and LTT."""

from typing import Literal

from pydantic import Field

from .clusters_outputs import ClusterMetricsDetailResponse
from .common import FuseBaseModel
from .review_workflow import OasisActiveInferenceMetrics, ReviewRoundHistoryItem

EvaluationSourceKind = Literal["ground_truth", "holdout", "clerical_labels", "model_metrics", "none"]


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


class ConfidenceInterval95(FuseBaseModel):
    lower: float = Field(..., ge=0.0, le=1.0)
    upper: float = Field(..., ge=0.0, le=1.0)
    half_width: float = Field(..., ge=0.0, le=1.0)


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
    max_weight: float | None = Field(default=None, gt=0.0)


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
