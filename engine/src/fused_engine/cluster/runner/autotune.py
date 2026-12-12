"""Auto-threshold tuning for clustering via pairwise truth metrics and B-Cubed probing."""

from __future__ import annotations

import logging
import sys
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from fused_engine import sqlutil as su
from fused_engine.cluster.metrics import (
    compute_bcubed_metrics,
    compute_pairwise_truth_metrics,
    resolve_truth_table_and_col,
)

from .discovery import ClusterSummary, _materialize_cluster_output

if TYPE_CHECKING:
    from pathlib import Path

    import duckdb

    from fused_engine.schemas import JobContext

logger = logging.getLogger(__name__)


def _runner_cluster_fn() -> Any:
    pkg = sys.modules.get("fused_engine.cluster.runner")
    if pkg is not None and hasattr(pkg, "cluster_predictions"):
        return pkg.cluster_predictions
    from .execute import cluster_predictions

    return cluster_predictions


def _prepare_eval_scored_table(con: duckdb.DuckDBPyConnection, scored_input: list[Path] | None) -> str | None:
    if scored_input:
        pq_list = ", ".join(su.sql_str(p) for p in scored_input)
        sel_sql = su.project_select_sql(con, f"read_parquet([{pq_list}], union_by_name=true)", is_table=False)
        con.execute(f'CREATE OR REPLACE TEMP VIEW "_fused_scored_eval" AS {sel_sql}')
        return "_fused_scored_eval"
    return "scored_pairs" if su.table_exists(con, "scored_pairs") else None


def _resolve_auto_tune_link_type(
    con: duckdb.DuckDBPyConnection,
    cfg: Mapping[str, Any] | None,
    input_tables_list: list[str] | None,
    *,
    is_link_only: bool,
) -> str | None:
    if is_link_only:
        return "link_only"
    if not (isinstance(cfg, Mapping) and cfg.get("link_mode")):
        return None
    n_src = max(
        1, len(input_tables_list or ()) or len(su.resolve_input_tables(con, cfg)) or len(cfg.get("sources") or ()) or 2
    )
    return su.resolve_link_type(dict(cfg), n_src)


def _probe_bcubed_thresholds(
    con: duckdb.DuckDBPyConnection,
    ctx: JobContext,
    scored_input: list[Path] | None,
    opt_tw: float,
    method: str,
    ties_method: str,
    input_tables_list: list[str] | None,
    t_tbl: str,
    t_col: str,
    cfg: Mapping[str, Any] | None,
    output_table: str,
) -> tuple[float, ClusterSummary | None]:
    cluster_fn = _runner_cluster_fn()
    best_b3, best_cut = -1.0, opt_tw
    summary: ClusterSummary | None = None
    for c_tw in (opt_tw, opt_tw - 3.0, opt_tw - 2.0, opt_tw - 1.0, opt_tw + 1.0, opt_tw + 2.0, opt_tw + 3.0):
        pr: ClusterSummary = cluster_fn(
            con=con,
            scored_dir=scored_input,
            threshold_match_weight=c_tw,
            output_table="_fused_cluster_probe",
            method=method,
            ties_method=ties_method,
            input_tables=input_tables_list,
            ctx=ctx,
            cfg=cfg,
        )
        if (b3_f1 := compute_bcubed_metrics(con, "_fused_cluster_probe", t_tbl, t_col, cfg=cfg)["b3_f1"]) > best_b3:
            best_b3, best_cut, summary = b3_f1, c_tw, pr
            _materialize_cluster_output(
                con, output_table, 'SELECT cluster_id, unique_id FROM "_fused_cluster_probe"', ctx
            )
    return best_cut, summary


def _auto_tune_cluster_threshold(
    con: duckdb.DuckDBPyConnection,
    ctx: JobContext,
    scored_input: list[Path] | None,
    threshold: float,
    method: str,
    ties_method: str,
    input_tables_list: list[str] | None,
    is_link_only: bool,
    *,
    output_table: str = "clusters",
) -> tuple[float, ClusterSummary | None]:
    summary: ClusterSummary | None = None
    try:
        eval_tbl = _prepare_eval_scored_table(con, scored_input)
        cfg = ctx.store.read_config() if hasattr(ctx.store, "read_config") else None
        root_tc = (ctx.params or {}).get("truth_col") or (ctx.params or {}).get("truth_column")
        truth_info = resolve_truth_table_and_col(con, ctx.store, truth_col=root_tc, cfg=cfg) if eval_tbl else None
        if eval_tbl and truth_info is not None:
            t_tbl, _, t_col = truth_info
            eff_lt = _resolve_auto_tune_link_type(con, cfg, input_tables_list, is_link_only=is_link_only)
            opt_tw = float(
                compute_pairwise_truth_metrics(
                    con, eval_tbl, t_tbl, t_col, threshold_weight=threshold, link_type=eff_lt, cfg=cfg
                ).get("optimal_threshold_weight", threshold)
            )
            if su.count_table_rows(con, t_tbl, ctx.store) > 25_000:
                threshold = opt_tw
            else:
                threshold, summary = _probe_bcubed_thresholds(
                    con,
                    ctx,
                    scored_input,
                    opt_tw,
                    method,
                    ties_method,
                    input_tables_list,
                    t_tbl,
                    t_col,
                    cfg,
                    output_table,
                )
    except Exception as exc:
        if type(exc).__name__ in ("JobCancelledException", "InterruptException") or ctx.is_cancelled():
            raise
        summary = None
        logger.warning("Auto-threshold tuning failed, falling back to threshold=%s: %s", threshold, exc)
    finally:
        for t in ("_fused_cluster_probe", "_fused_scored_eval"):
            su.drop_rel(con, t)
    return threshold, summary
