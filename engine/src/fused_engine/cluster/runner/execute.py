"""Clustering execution modes, auto-threshold tuning, and top-level clustering job driver."""

from __future__ import annotations

import contextlib
import math
import sys
import time
import uuid
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from fused_engine import sqlutil as su
from fused_engine.cluster.correlation import cluster_correlation_leiden
from fused_engine.cluster.incremental import _qualify_uid_sql
from fused_engine.cluster.metrics import (
    HAIRBALL_NODE_LIMIT,
    _preferred_pair_uid,
    _resolve_edge_source,
    compute_cluster_graph_metrics,
    summarize_cluster_sizes,
)
from fused_engine.cluster.persist import persist_clusters
from fused_engine.errors import FuseProblemError
from fused_engine.splink_layer import cluster as sc
from fused_engine.storage.database import retriable_uow
from fused_engine.storage.models import resolve_model_version

from .autotune import _auto_tune_cluster_threshold
from .discovery import (
    ClusterSummary,
    _build_all_nodes_sql,
    _clustering_source_canon_map,
    _discover_entity_input_tables,
    _discover_job_scored_input,
    _is_stale_scored_pairs_view,
    _materialize_cluster_output,
    _maybe_cache_edges_above_min,
    _resolve_store_model_version,
)
from .mlcl import _apply_human_mlcl_constraints, _repair_cc_cannot_links, _resolve_human_mlcl_pairs

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import duckdb

    from fused_engine.schemas import JobContext


def _runner_attr(name: str, default: Any) -> Any:
    pkg = sys.modules.get("fused_engine.cluster.runner")
    return getattr(pkg, name, default) if pkg is not None else default


def _is_ltt_certified(ltt: Mapping[str, Any]) -> bool:
    if "certified" in ltt and "enabled" in ltt:
        return bool(ltt["certified"]) and bool(ltt["enabled"])
    if "certified" in ltt:
        return bool(ltt["certified"])
    return bool(ltt.get("enabled", False))


def _ltt_target_probability(ltt: Mapping[str, Any], preset: str) -> float | None:
    raw = (
        (ltt.get("tau_hi") if "tau_hi" in ltt else ltt.get("upper_threshold"))
        if preset == "ltt_auto_accept"
        else (ltt.get("tau_lo") if "tau_lo" in ltt else ltt.get("lower_threshold"))
    )
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    fval = float(raw)
    return fval if math.isfinite(fval) and 0.0 <= fval <= 1.0 else None


def resolve_ltt_threshold_preset(cfg: Mapping[str, Any] | None, preset: str | None) -> float | None:
    """Resolve an LTT clustering threshold preset into a match weight, or raise 409 LTT_NOT_CERTIFIED."""
    if preset is None or preset == "default":
        return None
    if preset not in ("ltt_auto_accept", "ltt_auto_reject"):
        raise FuseProblemError(
            400,
            f"Unsupported threshold_preset '{preset}'.",
            title="Invalid Threshold Preset",
            code="INVALID_THRESHOLD_PRESET",
            remediation="Use 'default', 'ltt_auto_accept', or 'ltt_auto_reject'.",
        )
    ltt = (cfg or {}).get("ltt")
    prob = _ltt_target_probability(ltt, preset) if isinstance(ltt, Mapping) and _is_ltt_certified(ltt) else None
    if prob is None:
        raise FuseProblemError(
            409,
            f"Cannot apply threshold_preset '{preset}': certified LTT thresholds are missing or invalid.",
            title="LTT Thresholds Not Certified",
            code="LTT_NOT_CERTIFIED",
            remediation="Certify LTT 3-zone thresholds via POST /api/v1/review/ltt-thresholds before clustering with an LTT preset.",
            context={"threshold_preset": preset},
        )
    p_clamped = min(1.0 - 1e-6, max(1e-6, prob))
    return math.log2(p_clamped / (1.0 - p_clamped))


def _record_cluster_threshold_preset(store: Any, model_version: str, preset: str) -> None:
    if not hasattr(store, "uow"):
        return

    @retriable_uow()
    def _save() -> None:
        with store.uow() as session:
            if (mv := resolve_model_version(session, model_version)) is None:
                return
            cur_metrics = dict(mv.metrics_json or {})
            cm = dict(cur_metrics.get("cluster_metrics") or {})
            cm["threshold_preset"] = preset
            cur_metrics["cluster_metrics"] = cm
            cur_metrics["threshold_preset"] = preset
            mv.metrics_json = cur_metrics
            session.add(mv)

    _save()


def _resolve_correlation_params(eff_cfg: Mapping[str, Any] | None, ctx: JobContext | None) -> dict[str, Any]:
    params = (ctx.params or {}) if ctx is not None else {}
    cfg = eff_cfg or {}
    raw_res = next(
        (
            v
            for v in (
                params.get("correlation_resolution"),
                params.get("resolution"),
                cfg.get("correlation_resolution"),
                cfg.get("resolution"),
            )
            if v is not None
        ),
        None,
    )
    raw_iters = next(
        (
            v
            for v in (
                params.get("correlation_n_iterations"),
                params.get("n_iterations"),
                cfg.get("correlation_n_iterations"),
                cfg.get("n_iterations"),
            )
            if v is not None
        ),
        None,
    )
    extra: dict[str, Any] = {}
    if raw_res is not None:
        extra["resolution"] = raw_res if isinstance(raw_res, bool) else float(raw_res)
    if raw_iters is not None:
        extra["n_iterations"] = raw_iters if isinstance(raw_iters, bool) else int(raw_iters)
    return extra


def _execute_correlation_clustering(
    con: duckdb.DuckDBPyConnection,
    output_table: str,
    all_nodes_sql: str | None,
    ctx: JobContext | None,
    *,
    threshold_match_weight: float,
    cl_pairs: Sequence[tuple[str, str]],
    ml_pairs: Sequence[tuple[str, str]],
    seed: int,
    eff_cfg: Mapping[str, Any] | None = None,
) -> None:
    stream_corr = (
        ctx is not None
        and not getattr(ctx.store, "in_memory", True)
        and (output_table.startswith("_fused_job_clusters_") or not output_table.startswith("_fused_"))
    )
    corr_target = "_fused_corr_out" if stream_corr else output_table
    su.drop_rel(con, corr_target)
    nodes_sql = (
        all_nodes_sql
        or "SELECT unique_id_l AS unique_id FROM _fused_clustering_edges UNION SELECT unique_id_r AS unique_id FROM _fused_clustering_edges"
    )
    con.execute(f"CREATE OR REPLACE TEMP TABLE _fused_corr_all_nodes AS {nodes_sql}")
    corr_extra = _resolve_correlation_params(eff_cfg, ctx)
    try:
        cluster_correlation_leiden(
            con=con,
            nodes_table="_fused_corr_all_nodes",
            edges_table="_fused_clustering_edges",
            output_table=corr_target,
            threshold_match_weight=threshold_match_weight,
            cannot_link_pairs=cl_pairs,
            must_link_pairs=ml_pairs,
            seed=seed,
            **corr_extra,
        )
        if stream_corr:
            _materialize_cluster_output(con, output_table, 'SELECT cluster_id, unique_id FROM "_fused_corr_out"', ctx)
    finally:
        su.drop_rel(con, "_fused_corr_all_nodes")
        if stream_corr:
            su.drop_rel(con, "_fused_corr_out")


def _execute_sbl_clustering(
    con: duckdb.DuckDBPyConnection,
    output_table: str,
    all_nodes_sql: str | None,
    ties_method: str,
    ctx: JobContext | None,
    *,
    seed: int,
    threshold_match_weight: float | None,
    has_ms: bool | None,
    cl_pairs: Sequence[tuple[str, str]],
    ml_pairs: Sequence[tuple[str, str]],
) -> None:
    stream_sbl = (
        ctx is not None
        and not getattr(ctx.store, "in_memory", True)
        and (output_table.startswith("_fused_job_clusters_") or not output_table.startswith("_fused_"))
    )
    sbl_target = "_fused_sbl_out" if stream_sbl else output_table
    su.drop_rel(con, sbl_target)
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE _fused_sbl_all_nodes AS {all_nodes_sql or 'SELECT unique_id_l AS unique_id FROM _fused_clustering_edges UNION SELECT unique_id_r AS unique_id FROM _fused_clustering_edges'}"  # noqa: S608
    )
    try:
        sc.cluster_single_best_links_standalone(
            con=con,
            nodes_table="_fused_sbl_all_nodes",
            edges_table="_fused_clustering_edges",
            output_table_name=sbl_target,
            ties_method=ties_method,
            seed=seed,
            threshold_match_weight=threshold_match_weight,
            is_multisource=has_ms,
        )
        if cl_pairs:
            q_sbl = su.escape_identifier(sbl_target)
            con.execute(
                f"CREATE OR REPLACE TEMP TABLE _fused_cc_nodes AS SELECT unique_id AS node_id, cluster_id FROM {q_sbl}"  # noqa: S608
            )
            _repair_cc_cannot_links(con, cl_pairs, ml_pairs, threshold_match_weight=threshold_match_weight)
            if ctx is not None:
                ctx.check_cancelled()
            con.execute(
                f"CREATE OR REPLACE TABLE {q_sbl} AS SELECT cluster_id, node_id AS unique_id FROM _fused_cc_nodes"  # noqa: S608
            )
        if stream_sbl:
            _materialize_cluster_output(con, output_table, 'SELECT cluster_id, unique_id FROM "_fused_sbl_out"', ctx)
    finally:
        su.drop_rel(con, "_fused_sbl_all_nodes")
        if stream_sbl:
            su.drop_rel(con, "_fused_sbl_out")


def _execute_clustering_mode(
    con: duckdb.DuckDBPyConnection,
    output_table: str,
    all_nodes_sql: str | None,
    use_single_best: bool,
    ties_method: str,
    ctx: JobContext | None,
    seed: int = 42,
    *,
    threshold_match_weight: float | None = None,
    has_ms: bool | None = None,
    cl_pairs: Sequence[tuple[str, str]] = (),
    ml_pairs: Sequence[tuple[str, str]] = (),
) -> None:
    if use_single_best:
        _execute_sbl_clustering(
            con,
            output_table,
            all_nodes_sql,
            ties_method,
            ctx,
            seed=seed,
            threshold_match_weight=threshold_match_weight,
            has_ms=has_ms,
            cl_pairs=cl_pairs,
            ml_pairs=ml_pairs,
        )
        return
    if all_nodes_sql:
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE _fused_active_edges_noself AS "  # noqa: S608
            f"WITH an AS ({all_nodes_sql}) "
            "SELECT e.unique_id_l, e.unique_id_r FROM _fused_clustering_edges e "
            "WHERE e.unique_id_l IS NOT NULL AND e.unique_id_r IS NOT NULL "
            "AND CAST(e.unique_id_l AS VARCHAR) != CAST(e.unique_id_r AS VARCHAR) "
            "AND EXISTS (SELECT 1 FROM an WHERE CAST(an.unique_id AS VARCHAR) = CAST(e.unique_id_l AS VARCHAR)) "
            "AND EXISTS (SELECT 1 FROM an WHERE CAST(an.unique_id AS VARCHAR) = CAST(e.unique_id_r AS VARCHAR)); "
            "CREATE OR REPLACE TEMP TABLE _fused_active_nodes AS SELECT DISTINCT unique_id FROM ("
            "SELECT unique_id_l AS unique_id FROM _fused_active_edges_noself UNION ALL SELECT unique_id_r AS unique_id FROM _fused_active_edges_noself);"
        )
    else:
        con.execute(
            "CREATE OR REPLACE TEMP TABLE _fused_active_edges_noself AS SELECT unique_id_l, unique_id_r FROM _fused_clustering_edges WHERE unique_id_l IS NOT NULL AND unique_id_r IS NOT NULL AND unique_id_l != unique_id_r; "
            "CREATE OR REPLACE TEMP TABLE _fused_active_nodes AS SELECT DISTINCT unique_id FROM (SELECT unique_id_l AS unique_id FROM _fused_active_edges_noself UNION ALL SELECT unique_id_r AS unique_id FROM _fused_active_edges_noself);"
        )
    if (act_row := con.execute("SELECT COUNT(*) FROM _fused_active_nodes").fetchone()) and int(act_row[0]) > 0:
        sc.cluster_active_nodes_standalone(
            con=con,
            active_nodes_table="_fused_active_nodes",
            active_edges_table="_fused_active_edges_noself",
            output_table_name="_fused_cc_nodes",
        )
        _repair_cc_cannot_links(con, cl_pairs, ml_pairs, threshold_match_weight=threshold_match_weight)
        if ctx is not None:
            ctx.check_cancelled()
    else:
        con.execute("CREATE OR REPLACE TEMP TABLE _fused_cc_nodes (node_id VARCHAR, cluster_id VARCHAR)")
    select_sql = (
        f"WITH all_nodes AS ({all_nodes_sql}) SELECT c.cluster_id, c.node_id AS unique_id FROM _fused_cc_nodes c UNION ALL SELECT a.unique_id AS cluster_id, a.unique_id FROM all_nodes a LEFT JOIN _fused_cc_nodes c ON CAST(a.unique_id AS VARCHAR) = CAST(c.node_id AS VARCHAR) WHERE c.node_id IS NULL"  # noqa: S608
        if all_nodes_sql
        else "WITH pn AS (SELECT unique_id_l AS unique_id FROM _fused_clustering_edges UNION SELECT unique_id_r AS unique_id FROM _fused_clustering_edges) SELECT COALESCE(c.cluster_id, p.unique_id) AS cluster_id, p.unique_id FROM pn p LEFT JOIN _fused_cc_nodes c ON CAST(p.unique_id AS VARCHAR) = CAST(c.node_id AS VARCHAR)"
    )
    _materialize_cluster_output(con, output_table, select_sql, ctx)


def _dispatch_clustering_method(
    con: duckdb.DuckDBPyConnection,
    output_table: str,
    all_nodes_sql: str | None,
    eff_canon: Mapping[str, str],
    eff_cfg: Mapping[str, Any] | None,
    ctx: JobContext | None,
    *,
    use_corr: bool,
    use_sbl: bool,
    ties_method: str,
    threshold_match_weight: float,
    has_ms: bool,
) -> None:
    seed = su.resolve_project_seed(eff_cfg, (ctx.params or {}).get("seed") if ctx is not None and ctx.params else None)
    if use_corr:
        cl_pairs, ml_pairs = _resolve_human_mlcl_pairs(ctx, eff_canon, has_ms=has_ms, use_sbl=False, eff_cfg=eff_cfg)
        if ctx is not None:
            ctx.check_cancelled()
        _execute_correlation_clustering(
            con,
            output_table,
            all_nodes_sql,
            ctx,
            threshold_match_weight=threshold_match_weight,
            cl_pairs=cl_pairs,
            ml_pairs=ml_pairs,
            seed=seed,
            eff_cfg=eff_cfg,
        )
        return
    cl_pairs, ml_pairs = _apply_human_mlcl_constraints(
        con, ctx, all_nodes_sql, eff_canon, threshold_match_weight, has_ms=has_ms, use_sbl=use_sbl, eff_cfg=eff_cfg
    )
    if ctx is not None:
        ctx.check_cancelled()
    _execute_clustering_mode(
        con,
        output_table,
        all_nodes_sql,
        use_sbl,
        ties_method,
        ctx,
        seed=seed,
        threshold_match_weight=threshold_match_weight,
        has_ms=has_ms,
        cl_pairs=cl_pairs,
        ml_pairs=ml_pairs,
    )


def _clustering_edge_select_clauses(
    edge_cols: Sequence[str], *, threshold_match_weight: float, use_corr: bool, sbl_cross: str
) -> tuple[str, str, str]:
    col_set = {c.lower() for c in edge_cols}
    has_mw, has_mp = "match_weight" in col_set, "match_probability" in col_set
    if has_mw:
        mw_val = "TRY_CAST(match_weight AS DOUBLE)"
        mw_finite = f"match_weight IS NOT NULL AND isfinite({mw_val})"
        sig_mw = f"1.0 / (1.0 + POW(2.0, -LEAST(1000.0, GREATEST(-1000.0, {mw_val}))))"
        mp_sel = (
            f"CASE WHEN match_probability IS NOT NULL AND isfinite(TRY_CAST(match_probability AS DOUBLE)) "
            f"THEN LEAST(1.0, GREATEST(0.0, TRY_CAST(match_probability AS DOUBLE))) ELSE {sig_mw} END"
            if has_mp
            else sig_mw
        )
        where_sql = (
            f" WHERE {mw_finite}"
            if use_corr
            else f" WHERE {mw_finite} AND {mw_val} >= {float(threshold_match_weight)}{sbl_cross}"
        )
        return mw_val, mp_sel, where_sql
    mp_sel = (
        "CASE WHEN match_probability IS NOT NULL AND isfinite(TRY_CAST(match_probability AS DOUBLE)) "
        "THEN LEAST(1.0, GREATEST(0.0, TRY_CAST(match_probability AS DOUBLE))) ELSE 0.5::DOUBLE END"
        if has_mp
        else "0.5::DOUBLE"
    )
    where_sql = "" if use_corr else f" WHERE 0.0 >= {float(threshold_match_weight)}{sbl_cross}"
    return "0.0::DOUBLE", mp_sel, where_sql


def cluster_predictions(
    con: duckdb.DuckDBPyConnection,
    scored_dir: Path | Sequence[Path | str] | str | None = None,
    threshold_match_weight: float = 0.0,
    output_table: str = "clusters",
    method: str = "connected_components",
    single_best_links: bool = False,
    input_tables: Sequence[str] | str | None = None,
    ctx: JobContext | None = None,
    scored_table: str | None = None,
    ties_method: str = "lowest_id",
    cfg: Mapping[str, Any] | None = None,
) -> ClusterSummary:
    if ctx is not None:
        ctx.check_cancelled()
    if isinstance(threshold_match_weight, bool) or not math.isfinite(float(threshold_match_weight)):
        raise ValueError(f"threshold_match_weight must be finite, got {threshold_match_weight!r}")
    eff_cfg = (
        cfg
        if cfg is not None
        else (ctx.store.read_config() if (ctx is not None and hasattr(ctx.store, "read_config")) else None)
    )
    use_sbl = single_best_links or method.lower() == "single_best_links"
    use_corr = not use_sbl and method.lower() == "correlation_clustering"
    method_label = (
        "single_best_links" if use_sbl else ("correlation_clustering" if use_corr else "connected_components")
    )
    act_h = str((eff_cfg or {}).get("active_blocking_hash") or "").strip()
    edge_sql: str | None
    p_paths: list[Path]
    if (
        scored_dir is None
        and scored_table is None
        and ctx is not None
        and not getattr(ctx.store, "in_memory", True)
        and _is_stale_scored_pairs_view(con, act_h)
    ):
        edge_sql, p_paths = None, []
    else:
        edge_sql, p_paths = _resolve_edge_source(con, scored_dir, scored_table)
    if edge_sql is not None and p_paths and not use_corr:
        edge_sql = _maybe_cache_edges_above_min(con, edge_sql, p_paths, threshold_match_weight, ctx)
    cand_tbls = _discover_entity_input_tables(con, input_tables, ctx, cfg=eff_cfg)
    all_nodes_sql, has_ms, edge_has_src = _build_all_nodes_sql(con, cand_tbls, edge_sql, cfg=eff_cfg)
    q_out = su.escape_identifier(output_table)
    if edge_sql is None:
        if all_nodes_sql:
            _materialize_cluster_output(
                con,
                output_table,
                f"WITH an AS ({all_nodes_sql}) SELECT unique_id AS cluster_id, unique_id FROM an",  # noqa: S608
                ctx,
            )
            rc = int((con.execute(f"SELECT COUNT(*) FROM {q_out}").fetchone() or (0,))[0])  # noqa: S608
            return ClusterSummary(output_table, rc, rc, 0, 1 if rc > 0 else 0, rc, method_label)
        su.drop_rel(con, output_table)
        con.execute(f"CREATE OR REPLACE TABLE {q_out} (cluster_id VARCHAR, unique_id BIGINT)")
        return ClusterSummary(output_table, 0, 0, 0, 0, 0, method_label)
    _, eff_canon = _clustering_source_canon_map(con, cand_tbls, eff_cfg)
    edge_cols = [str(c[0]) for c in con.execute(f"DESCRIBE ({edge_sql})").fetchall()]
    pref_uid = _preferred_pair_uid(eff_cfg)
    q_el = su.escape_identifier(
        su.resolve_pair_id_col(edge_cols, "l", preferred_uid=pref_uid, default="unique_id_l") or "unique_id_l"
    )
    q_er = su.escape_identifier(
        su.resolve_pair_id_col(edge_cols, "r", preferred_uid=pref_uid, default="unique_id_r") or "unique_id_r"
    )
    ul, ur = (
        (_qualify_uid_sql(q_el, "source_dataset_l", eff_canon), _qualify_uid_sql(q_er, "source_dataset_r", eff_canon))
        if (has_ms and edge_has_src)
        else (q_el, q_er)
    )
    sbl_cross = (
        f" AND {su.canon_src_sql('source_dataset_l', eff_canon)} != {su.canon_src_sql('source_dataset_r', eff_canon)}"
        if (use_sbl and has_ms and edge_has_src)
        else ""
    )
    mw_sel, mp_sel, where_sql = _clustering_edge_select_clauses(
        edge_cols, threshold_match_weight=threshold_match_weight, use_corr=use_corr, sbl_cross=sbl_cross
    )
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE _fused_clustering_edges AS WITH se AS ({edge_sql}) SELECT {ul} AS unique_id_l, {ur} AS unique_id_r, {mw_sel} AS match_weight, {mp_sel} AS match_probability FROM se{where_sql}"  # noqa: S608
    )
    try:
        _dispatch_clustering_method(
            con,
            output_table,
            all_nodes_sql,
            eff_canon,
            eff_cfg,
            ctx,
            use_corr=use_corr,
            use_sbl=use_sbl,
            ties_method=ties_method,
            threshold_match_weight=threshold_match_weight,
            has_ms=has_ms,
        )
    finally:
        for t in ("_fused_clustering_edges", "_fused_active_edges_noself", "_fused_active_nodes", "_fused_cc_nodes"):
            su.drop_rel(con, t)
    s = summarize_cluster_sizes(con, output_table)
    return ClusterSummary(
        output_table,
        s["total_clusters"],
        s["singletons"],
        s["multi_record_clusters"],
        s["max_cluster_size"],
        s["total_records"],
        method_label,
    )


def run_cluster_job(ctx: JobContext) -> None:
    ctx.check_cancelled()
    params = ctx.params or {}
    t_val = (
        params.get("threshold") if params.get("threshold") is not None else params.get("threshold_match_weight", 0.0)
    )
    threshold, ties_method = float(t_val if t_val is not None else 0.0), str(params.get("ties_method", "lowest_id"))
    ctx.report_progress(0, 100, eta_s=10)
    ctx.check_cancelled()
    con = ctx.get_duckdb_cursor()
    work_tbl = f"_fused_job_clusters_{uuid.uuid4().hex[:8]}"
    try:
        cfg = ctx.store.read_config() if hasattr(ctx.store, "read_config") else {}
        raw_preset = params.get("threshold_preset")
        threshold_preset = str(raw_preset) if raw_preset is not None else None
        preset_mw = resolve_ltt_threshold_preset(cfg, threshold_preset)
        if preset_mw is not None:
            threshold = preset_mw
        req_mv = params.get("model_version")
        model_version = str(req_mv) if req_mv else (_resolve_store_model_version(ctx.store, cfg) or "v0001")
        scored_input, model_version = _discover_job_scored_input(ctx, cfg, params, model_version)
        t0, in_list = (
            time.perf_counter(),
            (list(in_map.values()) if (in_map := su.resolve_input_tables(con, cfg)) else None),
        )
        is_link_only = su.resolve_link_type(cfg or {}, len(in_list or ())) == "link_only"
        method = (
            str(params["method"])
            if params.get("method")
            else ("single_best_links" if is_link_only else "connected_components")
        )
        should_auto = (
            False
            if preset_mw is not None
            else (
                bool(af)
                if (af := params.get("auto_threshold")) is not None
                else params.get("threshold") is None and params.get("threshold_match_weight") is None
            )
        )
        threshold, summary = (
            _auto_tune_cluster_threshold(
                con, ctx, scored_input, threshold, method, ties_method, in_list, is_link_only, output_table=work_tbl
            )
            if should_auto
            else (threshold, None)
        )
        if summary is None or not su.table_exists(con, work_tbl):
            cluster_fn = _runner_attr("cluster_predictions", cluster_predictions)
            summary = cluster_fn(
                con=con,
                scored_dir=scored_input,
                threshold_match_weight=threshold,
                output_table=work_tbl,
                method=method,
                ties_method=ties_method,
                input_tables=in_list,
                ctx=ctx,
                cfg=cfg,
            )
        summary.threshold_preset = threshold_preset
        ctx.record_checkpoint(
            "cluster", "0", "clusters", summary.total_clusters, int((time.perf_counter() - t0) * 1000)
        )
        ctx.report_progress(50, 100, eta_s=5)
        ctx.check_cancelled()
        t1 = time.perf_counter()
        root_tc = (
            params.get("truth_col") or params.get("truth_column") or cfg.get("truth_col") or cfg.get("truth_column")
        )
        hb_raw = params.get("hairball_node_cutoff")
        hb_cutoff = int(hb_raw) if hb_raw is not None else HAIRBALL_NODE_LIMIT
        gm_fn = _runner_attr("compute_cluster_graph_metrics", compute_cluster_graph_metrics)
        metrics = gm_fn(
            con=con,
            clusters_table=work_tbl,
            scored_dir=scored_input,
            threshold_match_weight=threshold,
            truth_col=root_tc,
            hairball_node_cutoff=hb_cutoff,
            cfg=cfg,
        )
        ctx.record_checkpoint(
            "graph_metrics", "0", "metrics", metrics.total_clusters, int((time.perf_counter() - t1) * 1000)
        )
        ctx.report_progress(80, 100, eta_s=2)
        ctx.check_cancelled()
        t2 = time.perf_counter()
        persist_clusters(
            store=ctx.store,
            model_version=model_version,
            clusters_table=work_tbl,
            metrics=metrics,
            con=con,
            threshold_weight=threshold,
            hairball_node_cutoff=hb_cutoff,
            method=summary.method,
        )
        if threshold_preset is not None:
            _record_cluster_threshold_preset(ctx.store, model_version, threshold_preset)
        ctx.record_checkpoint(
            "persist", "0", f"clusters_{model_version}", summary.total_clusters, int((time.perf_counter() - t2) * 1000)
        )
        ctx.report_progress(100, 100, eta_s=0)
    finally:
        with contextlib.suppress(Exception):
            su.drop_rel(con, work_tbl)
        con.close()
