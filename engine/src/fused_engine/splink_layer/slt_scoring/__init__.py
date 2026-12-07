"""On-demand wide scoring, waterfall chart generation, and SLT clerical labelling tool rendering."""

from __future__ import annotations

from fused_engine.splink_layer.predict import create_splink_linker as create_splink_linker
from fused_engine.splink_layer.slt_scoring.html_render import _cached_slt_template_parts as _cached_slt_template_parts
from fused_engine.splink_layer.slt_scoring.html_render import _normalize_slt_inputs as _normalize_slt_inputs
from fused_engine.splink_layer.slt_scoring.html_render import _slt_row as _slt_row
from fused_engine.splink_layer.slt_scoring.html_render import render_labelling_tool_html as render_labelling_tool_html
from fused_engine.splink_layer.slt_scoring.typing_batch import _score_typed_batch as _score_typed_batch
from fused_engine.splink_layer.slt_scoring.typing_batch import _wide_linker as _wide_linker
from fused_engine.splink_layer.slt_scoring.wide import _resolve_wide_uid as _resolve_wide_uid
from fused_engine.splink_layer.slt_scoring.wide import _score_wide_microbatches as _score_wide_microbatches
from fused_engine.splink_layer.slt_scoring.wide import _wide_uid_hints as _wide_uid_hints
from fused_engine.splink_layer.slt_scoring.wide import score_pair_waterfall as score_pair_waterfall
from fused_engine.splink_layer.slt_scoring.wide import (
    score_pair_waterfall_from_settings as score_pair_waterfall_from_settings,
)
from fused_engine.splink_layer.slt_scoring.wide import score_pairs_wide as score_pairs_wide
from fused_engine.splink_layer.type_align import _resolve_tbl as _resolve_tbl
from fused_engine.splink_layer.type_align import _widen_type as _widen_type
from fused_engine.splink_layer.type_align import drop_temp_views as drop_temp_views
from fused_engine.splink_layer.type_align import prepare_widened_multisource_views as prepare_widened_multisource_views
from fused_engine.splink_layer.type_align import union_proj_exprs as union_proj_exprs
from fused_engine.splink_layer.type_align import widen_type as widen_type
from fused_engine.splink_layer.type_align import widened_union_cols as widened_union_cols
from fused_engine.sqlutil import resolve_resources_dir as resolve_resources_dir

__all__ = [
    "_resolve_tbl",
    "_widen_type",
    "drop_temp_views",
    "prepare_widened_multisource_views",
    "render_labelling_tool_html",
    "score_pair_waterfall",
    "score_pair_waterfall_from_settings",
    "score_pairs_wide",
    "union_proj_exprs",
    "widen_type",
    "widened_union_cols",
]
