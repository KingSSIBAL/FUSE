"""Strict FuseBaseModel DTO schemas for Stage 2 Matching (blocking, comparisons, training, predict, cluster)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from .common import CoercedJsonValue, FuseBaseModel, StrictJsonValue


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
    exclude_suspected_mislabels: bool = False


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
    use_beta_calibration: bool = False


class ClusterRequest(FuseBaseModel):
    model_version: str | None = None
    threshold: float | None = None
    threshold_match_weight: float | None = None
    threshold_preset: Literal["default", "ltt_auto_accept", "ltt_auto_reject"] | None = None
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
    calibrated_probability: float | None = None


class PairsPreviewResponse(FuseBaseModel):
    model_version: str | None = None
    rows: list[ScoredPairPreviewItem] = Field(default_factory=list)
    total: int = 0
    offset: int = 0
    limit: int = 50


class ScorePairRequest(FuseBaseModel):
    uid_l: str = Field(..., min_length=1)
    src_l: str = Field(default="default", min_length=1)
    uid_r: str = Field(..., min_length=1)
    src_r: str = Field(default="default", min_length=1)
    model_version: str | None = None
    use_beta_calibration: bool = False


class BlockingRuleAnalysisResult(FuseBaseModel):
    rule_id: str = Field(..., min_length=1)
    pair_count: int = Field(..., ge=0)
    cached_pairs_count: int = Field(..., ge=0)
    skew_estimate: float = Field(..., ge=0.0)


class BlockingAnalyseResponse(FuseBaseModel):
    results: list[BlockingRuleAnalysisResult]
    cumulative_pair_count: int | None = None
    cached_pairs_count: int | None = None
    total_possible_pairs: int | None = None
    total_cartesian_pairs: int | None = None
    chart_spec: CoercedJsonValue = None


class ComparisonCompileResponse(ComparisonConfig):
    output_column_name: str
    comparison_description: str = ""
    comparison_levels: list[ComparisonLevel] = Field(default_factory=list)


class SplinkBlockingRuleSpec(FuseBaseModel):
    blocking_rule: str
    sql_dialect: str | None = None
    arrays_to_explode: list[str] | None = None
    salting_partitions: int | None = None


class SplinkSettingsJsonResponse(FuseBaseModel):
    link_type: Literal["dedupe_only", "link_only", "link_and_dedupe"]
    comparisons: list[ComparisonCompileResponse] = Field(default_factory=list)
    blocking_rules_to_generate_predictions: list[SplinkBlockingRuleSpec | str] = Field(default_factory=list)
    probability_two_random_records_match: float = Field(default=0.0001, gt=0.0, lt=1.0)
    em_convergence: float = Field(default=0.0001, gt=0.0)
    max_iterations: int = Field(default=25, ge=1)
    retain_matching_columns: bool = True
    retain_intermediate_calculation_columns: bool = False
    additional_columns_to_retain: list[str] = Field(default_factory=list)
    unique_id_column_name: str = "unique_id"
    source_dataset_column_name: str = "source_dataset"
    match_weight_column_prefix: str = "mw_"
    term_frequency_adjustment_column_prefix: str = "tf_"
    comparison_vector_value_column_prefix: str = "gamma_"
    linker_uid: str | None = None
    sql_dialect: str | None = None


class ModelDeleteResponse(FuseBaseModel):
    status: str = "deleted"
    version: str


class MetablockingPreviewRequest(FuseBaseModel):
    enabled: bool = True
    method: Literal["arcs_rcnp", "cbs_cnp"] = "arcs_rcnp"
    k: int = Field(default=15, ge=1, le=500)
    max_block_size: int = Field(default=400, ge=2, le=50_000)
    block_columns: list[str] | None = None
    rules: list[BlockingRule] | None = None


class MetablockingPreviewResponse(FuseBaseModel):
    edge_reduction_pct: float = Field(..., ge=0.0, le=100.0)
    raw_pairs: int = Field(..., ge=0)
    kept_pairs: int = Field(..., ge=0)
    method: Literal["arcs_rcnp", "cbs_cnp"]
    k: int = Field(..., ge=1)
    max_block_size: int = Field(..., ge=2)
