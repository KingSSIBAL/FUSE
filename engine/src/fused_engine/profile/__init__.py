"""DuckDB analytical profiling: cache, UTS #39 junk, histograms, semantic auto-suggester, runner."""

from __future__ import annotations

import time as time

from fused_engine.profile.cache import PROFILE_COLUMNS as PROFILE_COLUMNS
from fused_engine.profile.cache import PROFILE_COLUMNS_SQL as PROFILE_COLUMNS_SQL
from fused_engine.profile.cache import ColumnMetricsResult as ColumnMetricsResult
from fused_engine.profile.cache import ColumnProfile as ColumnProfile
from fused_engine.profile.cache import DatasetProfile as DatasetProfile
from fused_engine.profile.cache import _try_rows as _try_rows
from fused_engine.profile.cache import ensure_profile_table as ensure_profile_table
from fused_engine.profile.cache import get_column_profile_cache as get_column_profile_cache
from fused_engine.profile.cache import get_profile_cache as get_profile_cache
from fused_engine.profile.cache import invalidate_profile_cache as invalidate_profile_cache
from fused_engine.profile.cache import is_float_type as is_float_type
from fused_engine.profile.cache import is_numeric_type as is_numeric_type
from fused_engine.profile.cache import is_temporal_type as is_temporal_type
from fused_engine.profile.cache import save_column_profile as save_column_profile
from fused_engine.profile.metrics import DEFAULT_JUNK_PLACEHOLDERS as DEFAULT_JUNK_PLACEHOLDERS
from fused_engine.profile.metrics import _batch_profile_metrics_and_junk as _batch_profile_metrics_and_junk
from fused_engine.profile.metrics import _build_junk_stats as _build_junk_stats
from fused_engine.profile.metrics import _fetch_batched_profile_slices as _fetch_batched_profile_slices
from fused_engine.profile.metrics import _scale_junk_counts as _scale_junk_counts
from fused_engine.profile.metrics import _should_sample_junk as _should_sample_junk
from fused_engine.profile.metrics import compute_histogram_buckets as compute_histogram_buckets
from fused_engine.profile.metrics import compute_top_frequencies as compute_top_frequencies
from fused_engine.profile.metrics import profile_column_metrics_and_junk as profile_column_metrics_and_junk
from fused_engine.profile.runner import _profile_single_column as _profile_single_column
from fused_engine.profile.runner import _run_profile_columns_loop as _run_profile_columns_loop
from fused_engine.profile.runner import run_profile_job as run_profile_job
from fused_engine.profile.runner import submit_profile_job as submit_profile_job
from fused_engine.profile.semantic import COMPILED_PATTERNS as COMPILED_PATTERNS
from fused_engine.profile.semantic import NAME_HEURISTICS as NAME_HEURISTICS
from fused_engine.profile.semantic import SemanticSuggestion as SemanticSuggestion
from fused_engine.profile.semantic import evaluate_column_name_heuristics as evaluate_column_name_heuristics
from fused_engine.profile.semantic import get_recommended_normalizations as get_recommended_normalizations
from fused_engine.profile.semantic import suggest_semantic_type as suggest_semantic_type

__all__ = [
    "COMPILED_PATTERNS",
    "DEFAULT_JUNK_PLACEHOLDERS",
    "NAME_HEURISTICS",
    "PROFILE_COLUMNS",
    "PROFILE_COLUMNS_SQL",
    "ColumnMetricsResult",
    "ColumnProfile",
    "DatasetProfile",
    "SemanticSuggestion",
    "compute_histogram_buckets",
    "compute_top_frequencies",
    "ensure_profile_table",
    "evaluate_column_name_heuristics",
    "get_column_profile_cache",
    "get_profile_cache",
    "get_recommended_normalizations",
    "invalidate_profile_cache",
    "is_float_type",
    "is_numeric_type",
    "is_temporal_type",
    "profile_column_metrics_and_junk",
    "run_profile_job",
    "save_column_profile",
    "submit_profile_job",
    "suggest_semantic_type",
]
