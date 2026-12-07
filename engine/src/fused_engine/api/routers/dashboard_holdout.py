"""Thin re-export facade for Dashboard holdout context, evaluation, and error helpers."""

from __future__ import annotations

from fused_engine.api.routers.dashboard_holdout_context import EvalModeParam as EvalModeParam
from fused_engine.api.routers.dashboard_holdout_context import HoldoutEvalContext as HoldoutEvalContext
from fused_engine.api.routers.dashboard_holdout_context import compute_source_row_counts as compute_source_row_counts
from fused_engine.api.routers.dashboard_holdout_context import (
    count_non_holdout_labels_sql as count_non_holdout_labels_sql,
)
from fused_engine.api.routers.dashboard_holdout_context import (
    has_blind_locked_holdout_round as has_blind_locked_holdout_round,
)
from fused_engine.api.routers.dashboard_holdout_context import load_sqlite_label_rows as load_sqlite_label_rows
from fused_engine.api.routers.dashboard_holdout_context import normalize_eval_mode as normalize_eval_mode
from fused_engine.api.routers.dashboard_holdout_context import (
    resolve_holdout_evaluation_context as resolve_holdout_evaluation_context,
)
from fused_engine.api.routers.dashboard_holdout_context import resolve_single_holdout_src as resolve_single_holdout_src
from fused_engine.api.routers.dashboard_holdout_context import store_source_row_counts as store_source_row_counts
from fused_engine.api.routers.dashboard_holdout_errors import cfg_truth_link_type as cfg_truth_link_type
from fused_engine.api.routers.dashboard_holdout_errors import collect_dashboard_errors as collect_dashboard_errors
from fused_engine.api.routers.dashboard_holdout_errors import query_benchmark_errors as query_benchmark_errors
from fused_engine.api.routers.dashboard_holdout_eval import compute_holdout_evaluation as compute_holdout_evaluation
from fused_engine.api.routers.dashboard_holdout_eval import compute_kish_effective_n as compute_kish_effective_n
from fused_engine.api.routers.dashboard_holdout_eval import (
    compute_metrics_from_sqlite_labels as compute_metrics_from_sqlite_labels,
)
from fused_engine.api.routers.dashboard_holdout_eval import evaluate_clerical_kpis as evaluate_clerical_kpis
from fused_engine.api.routers.dashboard_holdout_eval import is_holdout_band_error as is_holdout_band_error
from fused_engine.api.routers.dashboard_holdout_eval import raise_known_truth_error as raise_known_truth_error
from fused_engine.api.routers.dashboard_holdout_eval import (
    score_clerical_labels_unfloored as score_clerical_labels_unfloored,
)
from fused_engine.api.routers.dashboard_holdout_eval import (
    sqlite_labels_predictions_sql as sqlite_labels_predictions_sql,
)
from fused_engine.api.routers.dashboard_holdout_eval import truth_space_from_scored_rows as truth_space_from_scored_rows

__all__ = [
    "EvalModeParam",
    "HoldoutEvalContext",
    "cfg_truth_link_type",
    "collect_dashboard_errors",
    "compute_holdout_evaluation",
    "compute_kish_effective_n",
    "compute_metrics_from_sqlite_labels",
    "compute_source_row_counts",
    "count_non_holdout_labels_sql",
    "evaluate_clerical_kpis",
    "has_blind_locked_holdout_round",
    "is_holdout_band_error",
    "load_sqlite_label_rows",
    "normalize_eval_mode",
    "query_benchmark_errors",
    "raise_known_truth_error",
    "resolve_holdout_evaluation_context",
    "resolve_single_holdout_src",
    "score_clerical_labels_unfloored",
    "sqlite_labels_predictions_sql",
    "store_source_row_counts",
    "truth_space_from_scored_rows",
]
