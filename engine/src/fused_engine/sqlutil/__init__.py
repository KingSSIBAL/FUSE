"""Layer-6 SQL, DuckDB, path-safety, numeric coercion, and AST utility package."""

from fused_engine.sqlutil.coercion import apply_deterministic_seed as apply_deterministic_seed
from fused_engine.sqlutil.coercion import build_uk_rap_provenance as build_uk_rap_provenance
from fused_engine.sqlutil.coercion import clamp_prob as clamp_prob
from fused_engine.sqlutil.coercion import derive_table_sample_seed as derive_table_sample_seed
from fused_engine.sqlutil.coercion import fetch_arrow_page as fetch_arrow_page
from fused_engine.sqlutil.coercion import finite_float as finite_float
from fused_engine.sqlutil.coercion import iter_rows as iter_rows
from fused_engine.sqlutil.coercion import non_bool_int as non_bool_int
from fused_engine.sqlutil.coercion import resolve_project_seed as resolve_project_seed
from fused_engine.sqlutil.coercion import sigmoid as sigmoid
from fused_engine.sqlutil.duckdb_ops import count_table_rows as count_table_rows
from fused_engine.sqlutil.duckdb_ops import describe_cols as describe_cols
from fused_engine.sqlutil.duckdb_ops import drop_rel as drop_rel
from fused_engine.sqlutil.duckdb_ops import invalidate_tf_cache as invalidate_tf_cache
from fused_engine.sqlutil.duckdb_ops import open_ephemeral_duckdb as open_ephemeral_duckdb
from fused_engine.sqlutil.duckdb_ops import project_select_sql as project_select_sql
from fused_engine.sqlutil.duckdb_ops import resolve_active_clusters_table as resolve_active_clusters_table
from fused_engine.sqlutil.duckdb_ops import resolve_input_tables as resolve_input_tables
from fused_engine.sqlutil.duckdb_ops import table_exists as table_exists
from fused_engine.sqlutil.expressions import PROHIBITED_FILE_FUNC_PATTERN as PROHIBITED_FILE_FUNC_PATTERN
from fused_engine.sqlutil.expressions import ReadOnlySQLViolationError as ReadOnlySQLViolationError
from fused_engine.sqlutil.expressions import build_source_view_select_sql as build_source_view_select_sql
from fused_engine.sqlutil.expressions import explain_prefix as explain_prefix
from fused_engine.sqlutil.expressions import is_explain_analyze as is_explain_analyze
from fused_engine.sqlutil.expressions import match_probability_sql as match_probability_sql
from fused_engine.sqlutil.expressions import match_weight_to_probability as match_weight_to_probability
from fused_engine.sqlutil.expressions import normalize_lr_suffix_ast as normalize_lr_suffix_ast
from fused_engine.sqlutil.expressions import register_sql_macros as register_sql_macros
from fused_engine.sqlutil.expressions import split_top_level_or_rules as split_top_level_or_rules
from fused_engine.sqlutil.expressions import validate_arrays_to_explode as validate_arrays_to_explode
from fused_engine.sqlutil.expressions import validate_read_only_sql as validate_read_only_sql
from fused_engine.sqlutil.expressions import validate_where_clause as validate_where_clause
from fused_engine.sqlutil.identifiers import SAFE_IDENTIFIER_REGEX as SAFE_IDENTIFIER_REGEX
from fused_engine.sqlutil.identifiers import TRUTH_COL_CANDIDATES as TRUTH_COL_CANDIDATES
from fused_engine.sqlutil.identifiers import canon_src_sql as canon_src_sql
from fused_engine.sqlutil.identifiers import canonical_link_type as canonical_link_type
from fused_engine.sqlutil.identifiers import canonical_source_name as canonical_source_name
from fused_engine.sqlutil.identifiers import escape_identifier as escape_identifier
from fused_engine.sqlutil.identifiers import format_join_key_expr as format_join_key_expr
from fused_engine.sqlutil.identifiers import format_mapped_select_cols as format_mapped_select_cols
from fused_engine.sqlutil.identifiers import normalize_link_mode as normalize_link_mode
from fused_engine.sqlutil.identifiers import preferred_uid_from_cfg as preferred_uid_from_cfg
from fused_engine.sqlutil.identifiers import qualify_uid_sql as qualify_uid_sql
from fused_engine.sqlutil.identifiers import reconcile_link_type as reconcile_link_type
from fused_engine.sqlutil.identifiers import resolve_link_type as resolve_link_type
from fused_engine.sqlutil.identifiers import resolve_pair_id_col as resolve_pair_id_col
from fused_engine.sqlutil.identifiers import resolve_source_column_mapping as resolve_source_column_mapping
from fused_engine.sqlutil.identifiers import resolve_unique_id_col as resolve_unique_id_col
from fused_engine.sqlutil.identifiers import sql_str as sql_str
from fused_engine.sqlutil.identifiers import unquote_identifier as unquote_identifier
from fused_engine.sqlutil.paths import WIN_RESERVED_DEVICE_RE as WIN_RESERVED_DEVICE_RE
from fused_engine.sqlutil.paths import confine_path_to_root as confine_path_to_root
from fused_engine.sqlutil.paths import copy_parquet_atomic as copy_parquet_atomic
from fused_engine.sqlutil.paths import has_relative_drive as has_relative_drive
from fused_engine.sqlutil.paths import is_reserved_windows_device_name as is_reserved_windows_device_name
from fused_engine.sqlutil.paths import is_unc_or_device_path as is_unc_or_device_path
from fused_engine.sqlutil.paths import is_valid_parquet as is_valid_parquet
from fused_engine.sqlutil.paths import is_within_dir as is_within_dir
from fused_engine.sqlutil.paths import normalize_project_rel_posix as normalize_project_rel_posix
from fused_engine.sqlutil.paths import replace_atomic as replace_atomic
from fused_engine.sqlutil.paths import resolve_local_abs_path as resolve_local_abs_path
from fused_engine.sqlutil.paths import resolve_resources_dir as resolve_resources_dir

__all__ = [
    "PROHIBITED_FILE_FUNC_PATTERN",
    "SAFE_IDENTIFIER_REGEX",
    "TRUTH_COL_CANDIDATES",
    "WIN_RESERVED_DEVICE_RE",
    "ReadOnlySQLViolationError",
    "apply_deterministic_seed",
    "build_source_view_select_sql",
    "build_uk_rap_provenance",
    "canon_src_sql",
    "canonical_link_type",
    "canonical_source_name",
    "clamp_prob",
    "confine_path_to_root",
    "copy_parquet_atomic",
    "count_table_rows",
    "derive_table_sample_seed",
    "describe_cols",
    "drop_rel",
    "escape_identifier",
    "explain_prefix",
    "fetch_arrow_page",
    "finite_float",
    "format_join_key_expr",
    "format_mapped_select_cols",
    "has_relative_drive",
    "invalidate_tf_cache",
    "is_explain_analyze",
    "is_reserved_windows_device_name",
    "is_unc_or_device_path",
    "is_valid_parquet",
    "is_within_dir",
    "iter_rows",
    "match_probability_sql",
    "match_weight_to_probability",
    "non_bool_int",
    "normalize_link_mode",
    "normalize_lr_suffix_ast",
    "normalize_project_rel_posix",
    "open_ephemeral_duckdb",
    "preferred_uid_from_cfg",
    "project_select_sql",
    "qualify_uid_sql",
    "reconcile_link_type",
    "register_sql_macros",
    "replace_atomic",
    "resolve_active_clusters_table",
    "resolve_input_tables",
    "resolve_link_type",
    "resolve_local_abs_path",
    "resolve_pair_id_col",
    "resolve_project_seed",
    "resolve_resources_dir",
    "resolve_source_column_mapping",
    "resolve_unique_id_col",
    "sigmoid",
    "split_top_level_or_rules",
    "sql_str",
    "table_exists",
    "unquote_identifier",
    "validate_arrays_to_explode",
    "validate_read_only_sql",
    "validate_where_clause",
]
