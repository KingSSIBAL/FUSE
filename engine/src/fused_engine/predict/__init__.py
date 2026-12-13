"""Prediction resource preflight, 1D slice blocking (P-04), skinny scoring (P-03), and review pool (P-16)."""

from __future__ import annotations

from fused_engine.predict.calibration import (
    annotate_parquet_with_beta_calibration as annotate_parquet_with_beta_calibration,
)
from fused_engine.predict.calibration import extract_beta_calibration_params as extract_beta_calibration_params
from fused_engine.predict.chunked import _block_grid as _block_grid
from fused_engine.predict.chunked import _cached_block_files as _cached_block_files
from fused_engine.predict.chunked import _is_score_chunk_cached as _is_score_chunk_cached
from fused_engine.predict.chunked import _PartitionWriterState as _PartitionWriterState
from fused_engine.predict.chunked import _report_stage_progress as _report_stage_progress
from fused_engine.predict.chunked import _write_slice_partitions as _write_slice_partitions
from fused_engine.predict.chunked import block_pairs_chunked as block_pairs_chunked
from fused_engine.predict.chunked import score_pairs_chunked as score_pairs_chunked
from fused_engine.predict.metablock import apply_metablocking_to_blocked_files as apply_metablocking_to_blocked_files
from fused_engine.predict.metablock import build_metablocking_filter_sql as build_metablocking_filter_sql
from fused_engine.predict.pool import _finalize_review_pool as _finalize_review_pool
from fused_engine.predict.pool import _find_prior_pool as _find_prior_pool
from fused_engine.predict.pool import _infer_pool_multi_source as _infer_pool_multi_source
from fused_engine.predict.pool import _jk_expr as _jk_expr
from fused_engine.predict.pool import _pool_link_type_matches as _pool_link_type_matches
from fused_engine.predict.pool import _resolve_scored_paths as _resolve_scored_paths
from fused_engine.predict.pool import _write_pool_link_type as _write_pool_link_type
from fused_engine.predict.pool import generate_review_pool as generate_review_pool
from fused_engine.predict.pool import write_pool_link_type as write_pool_link_type
from fused_engine.predict.preflight import BLOCKING_PARTITION_SIZE as BLOCKING_PARTITION_SIZE
from fused_engine.predict.preflight import MAX_AUTO_BLOCK_SLICES as MAX_AUTO_BLOCK_SLICES
from fused_engine.predict.preflight import PARTITION_ARROW_BATCH_SIZE as PARTITION_ARROW_BATCH_SIZE
from fused_engine.predict.preflight import InsufficientDiskError as InsufficientDiskError
from fused_engine.predict.preflight import PredictResourceEstimate as PredictResourceEstimate
from fused_engine.predict.preflight import _fallback_est_pairs as _fallback_est_pairs
from fused_engine.predict.preflight import _normalize_input_tables as _normalize_input_tables
from fused_engine.predict.preflight import _normalize_rule as _normalize_rule
from fused_engine.predict.preflight import _part_sort_key as _part_sort_key
from fused_engine.predict.preflight import _resolve_avail_disk as _resolve_avail_disk
from fused_engine.predict.preflight import _rule_arrays as _rule_arrays
from fused_engine.predict.preflight import compute_blocking_hash as compute_blocking_hash
from fused_engine.predict.preflight import compute_table_fingerprint as compute_table_fingerprint
from fused_engine.predict.preflight import estimate_predict_resources as estimate_predict_resources
from fused_engine.predict.preflight import get_blocking_cache_dir as get_blocking_cache_dir
from fused_engine.predict.preflight import get_scored_cache_dir as get_scored_cache_dir
from fused_engine.predict.preflight import read_scored_floor as read_scored_floor
from fused_engine.predict.preflight import scored_files_cover_cutpoint as scored_files_cover_cutpoint
from fused_engine.predict.preflight import write_scored_floor as write_scored_floor
from fused_engine.predict.runner import _build_predict_settings as _build_predict_settings
from fused_engine.predict.runner import _cleanup_predict_cursor as _cleanup_predict_cursor
from fused_engine.predict.runner import _create_predict_linker as _create_predict_linker
from fused_engine.predict.runner import _prune_stale_pair_files as _prune_stale_pair_files
from fused_engine.predict.runner import _resolve_num_chunks as _resolve_num_chunks
from fused_engine.predict.runner import _resolve_predict_model as _resolve_predict_model
from fused_engine.predict.runner import _resolve_predict_rules as _resolve_predict_rules
from fused_engine.predict.runner import _restore_scored_pairs_count as _restore_scored_pairs_count
from fused_engine.predict.runner import _run_pool_rescore_fast_path as _run_pool_rescore_fast_path
from fused_engine.predict.runner import _sync_active_blocking_hash as _sync_active_blocking_hash
from fused_engine.predict.runner import _sync_model_blocking_hash as _sync_model_blocking_hash
from fused_engine.predict.runner import run_predict_job as run_predict_job
from fused_engine.splink_layer._compat import drop_sdfs as drop_sdfs
from fused_engine.splink_layer.predict import compute_pool_flip_rate as compute_pool_flip_rate
from fused_engine.splink_layer.predict import create_splink_linker as create_splink_linker

run_predict_job.__module__ = __name__

__all__ = [
    "BLOCKING_PARTITION_SIZE",
    "MAX_AUTO_BLOCK_SLICES",
    "PARTITION_ARROW_BATCH_SIZE",
    "InsufficientDiskError",
    "PredictResourceEstimate",
    "annotate_parquet_with_beta_calibration",
    "apply_metablocking_to_blocked_files",
    "block_pairs_chunked",
    "build_metablocking_filter_sql",
    "compute_blocking_hash",
    "compute_pool_flip_rate",
    "compute_table_fingerprint",
    "estimate_predict_resources",
    "extract_beta_calibration_params",
    "generate_review_pool",
    "get_blocking_cache_dir",
    "get_scored_cache_dir",
    "read_scored_floor",
    "run_predict_job",
    "score_pairs_chunked",
    "scored_files_cover_cutpoint",
    "write_pool_link_type",
    "write_scored_floor",
]
