"""Blocking rule AST validation (P-11), candidate pair counting, block skew, and meta-blocking."""

from __future__ import annotations

from fused_engine.blocking.cache import _persist_blocking_cache as _persist_blocking_cache
from fused_engine.blocking.cache import blocking_cache_prefix as blocking_cache_prefix
from fused_engine.blocking.cache import blocking_rule_cache_key as blocking_rule_cache_key
from fused_engine.blocking.cache import compute_total_possible_pairs as compute_total_possible_pairs
from fused_engine.blocking.cache import total_pairs_from_counts as total_pairs_from_counts
from fused_engine.blocking.cache import upsert_blocking_cache as upsert_blocking_cache
from fused_engine.blocking.counts import build_blocking_chart_spec_from_counts as build_blocking_chart_spec_from_counts
from fused_engine.blocking.counts import count_comparisons as count_comparisons
from fused_engine.blocking.counts import count_comparisons_with_records as count_comparisons_with_records
from fused_engine.blocking.counts import count_or_rule_union as count_or_rule_union
from fused_engine.blocking.counts import detect_block_skew as detect_block_skew
from fused_engine.blocking.metablocking import BlockKeySpec as BlockKeySpec
from fused_engine.blocking.metablocking import MetaBlockingLinkType as MetaBlockingLinkType
from fused_engine.blocking.metablocking import MetaBlockingMode as MetaBlockingMode
from fused_engine.blocking.metablocking import MetaBlockingResult as MetaBlockingResult
from fused_engine.blocking.metablocking import build_arcs_metablocking_sql as build_arcs_metablocking_sql
from fused_engine.blocking.metablocking import has_array_explode_rules as has_array_explode_rules
from fused_engine.blocking.metablocking import prune_candidate_pairs_metablocking as prune_candidate_pairs_metablocking
from fused_engine.blocking.metablocking import split_metablocking_rule_keys as split_metablocking_rule_keys
from fused_engine.blocking.metablocking import split_metablocking_rules as split_metablocking_rules
from fused_engine.blocking.rules import BlockSkewResult as BlockSkewResult
from fused_engine.blocking.rules import ComparisonCountResult as ComparisonCountResult
from fused_engine.blocking.rules import expand_blocking_rule as expand_blocking_rule
from fused_engine.blocking.rules import extract_rule_arrays as extract_rule_arrays
from fused_engine.blocking.rules import extract_rule_sql as extract_rule_sql
from fused_engine.blocking.rules import filter_branch_arrays as filter_branch_arrays
from fused_engine.blocking.rules import filter_rules_for_tables as filter_rules_for_tables
from fused_engine.blocking.rules import is_id_like_column as is_id_like_column
from fused_engine.blocking.rules import is_rule_enabled as is_rule_enabled
from fused_engine.blocking.rules import normalize_sql_ast as normalize_sql_ast
from fused_engine.blocking.rules import split_top_level_or_rules as split_top_level_or_rules
from fused_engine.blocking.rules import validate_arrays_to_explode as validate_arrays_to_explode
from fused_engine.blocking.rules import validate_blocking_sql as validate_blocking_sql
from fused_engine.splink_layer.training import (
    count_splink_comparisons_from_blocking_rules as count_splink_comparisons_from_blocking_rules,
)

__all__ = [
    "BlockKeySpec",
    "BlockSkewResult",
    "ComparisonCountResult",
    "MetaBlockingLinkType",
    "MetaBlockingMode",
    "MetaBlockingResult",
    "blocking_cache_prefix",
    "blocking_rule_cache_key",
    "build_arcs_metablocking_sql",
    "build_blocking_chart_spec_from_counts",
    "compute_total_possible_pairs",
    "count_comparisons",
    "count_comparisons_with_records",
    "count_or_rule_union",
    "detect_block_skew",
    "expand_blocking_rule",
    "extract_rule_arrays",
    "extract_rule_sql",
    "filter_branch_arrays",
    "filter_rules_for_tables",
    "has_array_explode_rules",
    "is_id_like_column",
    "is_rule_enabled",
    "normalize_sql_ast",
    "prune_candidate_pairs_metablocking",
    "split_metablocking_rule_keys",
    "split_metablocking_rules",
    "split_top_level_or_rules",
    "total_pairs_from_counts",
    "upsert_blocking_cache",
    "validate_arrays_to_explode",
    "validate_blocking_sql",
]
