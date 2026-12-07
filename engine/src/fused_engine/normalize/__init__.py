"""Normalization macro compiler, phonetic UDFs, `@distinct_values` pushdown, preview, and runner."""

from __future__ import annotations

from fused_engine.normalize.compiler import _PYARROW_BATCH_SIZE as _PYARROW_BATCH_SIZE
from fused_engine.normalize.compiler import DISTINCT_EVAL_OPS as DISTINCT_EVAL_OPS
from fused_engine.normalize.compiler import NON_SPILLABLE_FUNCS as NON_SPILLABLE_FUNCS
from fused_engine.normalize.compiler import STEP_ALIASES as STEP_ALIASES
from fused_engine.normalize.compiler import STEP_REGISTRY as STEP_REGISTRY
from fused_engine.normalize.compiler import MacroCompiler as MacroCompiler
from fused_engine.normalize.compiler import _has_non_spillable_or_heavy_op as _has_non_spillable_or_heavy_op
from fused_engine.normalize.compiler import escape_literal as escape_literal
from fused_engine.normalize.compiler import is_array_step as is_array_step
from fused_engine.normalize.compiler import normalize_step_type as normalize_step_type
from fused_engine.normalize.compiler import validate_step as validate_step
from fused_engine.normalize.runner import _exec_source_norm_sql as _exec_source_norm_sql
from fused_engine.normalize.runner import _norm_one as _norm_one
from fused_engine.normalize.runner import _resolve_norm_inputs as _resolve_norm_inputs
from fused_engine.normalize.runner import _write_norm_parquet as _write_norm_parquet
from fused_engine.normalize.runner import materialize_source_norm as materialize_source_norm
from fused_engine.normalize.runner import materialize_table_macros as materialize_table_macros
from fused_engine.normalize.runner import preview_macro_transformations as preview_macro_transformations
from fused_engine.normalize.runner import run_normalize_job as run_normalize_job
from fused_engine.normalize.runner import submit_normalize_job as submit_normalize_job
from fused_engine.sqlutil import open_ephemeral_duckdb as open_ephemeral_duckdb
from fused_engine.storage.store import double_metaphone as double_metaphone
from fused_engine.storage.store import register_phonetic_udfs as register_phonetic_udfs
from fused_engine.storage.store import soundex as soundex

__all__ = [
    "DISTINCT_EVAL_OPS",
    "NON_SPILLABLE_FUNCS",
    "STEP_ALIASES",
    "STEP_REGISTRY",
    "MacroCompiler",
    "double_metaphone",
    "escape_literal",
    "is_array_step",
    "materialize_source_norm",
    "materialize_table_macros",
    "normalize_step_type",
    "preview_macro_transformations",
    "register_phonetic_udfs",
    "run_normalize_job",
    "soundex",
    "submit_normalize_job",
    "validate_step",
]
