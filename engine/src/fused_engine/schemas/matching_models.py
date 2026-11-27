"""Strict FuseBaseModel DTO schemas for Stage 2 Matching (blocking, comparisons, training)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from fused_engine.schemas import CoercedJsonValue, ComparisonConfig, ComparisonLevel, FuseBaseModel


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
