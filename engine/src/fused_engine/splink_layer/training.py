"""Compatibility facade re-exporting `splink_layer.{em, evaluation, charts}`."""

from __future__ import annotations

from .charts import build_splink_accuracy_chart_from_records as build_splink_accuracy_chart_from_records
from .charts import chart_comparisons_from_records as chart_comparisons_from_records
from .charts import generate_charts_for_settings as generate_charts_for_settings
from .charts import generate_model_charts as generate_model_charts
from .charts import generate_splink_completeness_chart as generate_splink_completeness_chart
from .charts import generate_splink_match_weights_histogram as generate_splink_match_weights_histogram
from .charts import generate_splink_profile_column_chart as generate_splink_profile_column_chart
from .charts import generate_tf_adjustment_chart as generate_tf_adjustment_chart
from .charts import generate_unlinkables_chart as generate_unlinkables_chart
from .charts import normalize_splink_chart_spec as normalize_splink_chart_spec
from .em import PROB_EPSILON as PROB_EPSILON
from .em import SPLINK_BLOCKING_ANALYSIS_LOCK as SPLINK_BLOCKING_ANALYSIS_LOCK
from .em import _clamp_comparison_levels as _clamp_comparison_levels
from .em import _format_table_where as _format_table_where
from .em import _parse_fixed_values as _parse_fixed_values
from .em import _project_bounded_simplex as _project_bounded_simplex
from .em import _raw_level_m as _raw_level_m
from .em import _validate_fixed_levels as _validate_fixed_levels
from .em import clamp_linker_probabilities as clamp_linker_probabilities
from .em import compute_splink_n_largest_blocks as compute_splink_n_largest_blocks
from .em import count_splink_comparisons_from_blocking_rules as count_splink_comparisons_from_blocking_rules
from .em import estimate_m_from_pairwise_labels as estimate_m_from_pairwise_labels
from .em import estimate_parameters_using_expectation_maximisation as estimate_parameters_using_expectation_maximisation
from .em import estimate_probability_two_random_records_match as estimate_probability_two_random_records_match
from .em import estimate_u_using_random_sampling as estimate_u_using_random_sampling
from .em import probe_em_rule_pair_count as probe_em_rule_pair_count
from .em import reconcile_em_session_medians as reconcile_em_session_medians
from .em import stabilize_em_subfloor as stabilize_em_subfloor
from .evaluation import _build_holdout_band_join_sql as _build_holdout_band_join_sql
from .evaluation import _compute_pr_auc as _compute_pr_auc
from .evaluation import _holdout_band_select_expr as _holdout_band_select_expr
from .evaluation import (
    compute_horvitz_thompson_truth_space_from_scored as compute_horvitz_thompson_truth_space_from_scored,
)
from .evaluation import compute_pr_auc as compute_pr_auc
from .evaluation import compute_splink_pairwise_truth_space as compute_splink_pairwise_truth_space
from .evaluation import compute_splink_truth_space_from_scored as compute_splink_truth_space_from_scored
from .evaluation import cutpoint_band_case_sql as cutpoint_band_case_sql
from .evaluation import evaluate_holdout_with_linker as evaluate_holdout_with_linker
from .evaluation import evaluate_thresholds_from_labels as evaluate_thresholds_from_labels
from .evaluation import extract_truth_space_metrics_at_threshold as extract_truth_space_metrics_at_threshold
from .evaluation import resolve_int_uid_sql_type as resolve_int_uid_sql_type
from .evaluation import score_holdout_labels_with_linker as score_holdout_labels_with_linker

__all__ = [
    "PROB_EPSILON",
    "SPLINK_BLOCKING_ANALYSIS_LOCK",
    "_build_holdout_band_join_sql",
    "_clamp_comparison_levels",
    "_compute_pr_auc",
    "_format_table_where",
    "_holdout_band_select_expr",
    "_parse_fixed_values",
    "_project_bounded_simplex",
    "_raw_level_m",
    "_validate_fixed_levels",
    "build_splink_accuracy_chart_from_records",
    "chart_comparisons_from_records",
    "clamp_linker_probabilities",
    "compute_horvitz_thompson_truth_space_from_scored",
    "compute_pr_auc",
    "compute_splink_n_largest_blocks",
    "compute_splink_pairwise_truth_space",
    "compute_splink_truth_space_from_scored",
    "count_splink_comparisons_from_blocking_rules",
    "cutpoint_band_case_sql",
    "estimate_m_from_pairwise_labels",
    "estimate_parameters_using_expectation_maximisation",
    "estimate_probability_two_random_records_match",
    "estimate_u_using_random_sampling",
    "evaluate_holdout_with_linker",
    "evaluate_thresholds_from_labels",
    "extract_truth_space_metrics_at_threshold",
    "generate_charts_for_settings",
    "generate_model_charts",
    "generate_splink_completeness_chart",
    "generate_splink_match_weights_histogram",
    "generate_splink_profile_column_chart",
    "generate_tf_adjustment_chart",
    "generate_unlinkables_chart",
    "normalize_splink_chart_spec",
    "probe_em_rule_pair_count",
    "reconcile_em_session_medians",
    "resolve_int_uid_sql_type",
    "score_holdout_labels_with_linker",
    "stabilize_em_subfloor",
]
