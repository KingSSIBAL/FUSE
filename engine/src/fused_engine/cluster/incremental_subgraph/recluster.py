"""Induced subgraph reclustering dispatch across CC, SBL, and signed correlation clustering."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import pyarrow as pa

from fused_engine import sqlutil as su
from fused_engine.cluster.incremental_common import _is_cross_source_pair, _register_arrow_temp_table, _uid_cmp_key
from fused_engine.splink_layer.cluster import cluster_active_nodes_standalone, cluster_single_best_links_standalone

from .cid_mapping import _fetch_untouched_colliding_cids, _finalize_subgraph_assignments, _make_cid_exists_checker
from .edges import (
    _apply_mlcl_to_unweighted_edges,
    _apply_mlcl_to_weighted_edges,
    _build_incoming_subgraph_edges,
    _collect_subgraph_negative_edges,
    _collect_subgraph_pending,
    _fetch_touched_cluster_nodes_and_edges,
    _load_subgraph_mlcl_constraints,
    _lookup_intra_edge_weights,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from collections.abc import Set as AbstractSet

    import duckdb

    from fused_engine.storage.store import ProjectStore

_VALID_INC_METHODS = frozenset({"connected_components", "single_best_links", "correlation_clustering"})


def _assign_subgraph_components(
    con: duckdb.DuckDBPyConnection,
    all_nodes: list[str],
    all_edges: list[tuple[str, str]],
    subgraph_records: list[tuple[str, list[dict[str, Any]]]],
    node_to_orig_cid: dict[str, str],
    new_node_ids: set[str],
    *,
    reserved_cids: AbstractSet[str] = frozenset(),
    in_job_new_cids: AbstractSet[str] = frozenset(),
    check_exists: Callable[[str], bool] | None = None,
) -> list[dict[str, Any]]:
    _register_arrow_temp_table(
        con, "_fused_inc_sg_nodes", {"unique_id": [str(n) for n in all_nodes]}, pa.schema([("unique_id", pa.string())])
    )
    _register_arrow_temp_table(
        con,
        "_fused_inc_sg_edges",
        {"unique_id_l": [str(e[0]) for e in all_edges], "unique_id_r": [str(e[1]) for e in all_edges]},
        pa.schema([("unique_id_l", pa.string()), ("unique_id_r", pa.string())]),
    )
    try:
        cluster_active_nodes_standalone(
            con=con,
            active_nodes_table="_fused_inc_sg_nodes",
            active_edges_table="_fused_inc_sg_edges",
            output_table_name="_fused_inc_cc_out",
        )
        cc_rows = [
            (str(r0), str(r1))
            for r0, r1 in con.execute(
                "SELECT CAST(node_id AS VARCHAR), CAST(cluster_id AS VARCHAR) FROM _fused_inc_cc_out"
            ).fetchall()
        ]
    finally:
        for t in ("_fused_inc_sg_nodes", "_fused_inc_sg_edges", "_fused_inc_cc_out"):
            su.drop_rel(con, t)
    seen_nodes = {n for n, _ in cc_rows}
    cc_rows.extend((str(n), str(n)) for n in all_nodes if str(n) not in seen_nodes)
    return _finalize_subgraph_assignments(
        cc_rows,
        subgraph_records,
        node_to_orig_cid,
        new_node_ids,
        reserved_cids=reserved_cids,
        in_job_new_cids=in_job_new_cids,
        check_exists=check_exists,
    )


def _assign_subgraph_sbl(
    con: duckdb.DuckDBPyConnection,
    all_nodes: list[str],
    weighted_edges: list[tuple[str, str, float]],
    subgraph_records: list[tuple[str, list[dict[str, Any]]]],
    node_to_orig_cid: dict[str, str],
    new_node_ids: set[str],
    *,
    seed: int = 42,
    ties_method: str = "lowest_id",
    is_ms: bool = True,
    is_link_only: bool = True,
    threshold_weight: float | None = None,
    reserved_cids: AbstractSet[str] = frozenset(),
    in_job_new_cids: AbstractSet[str] = frozenset(),
    check_exists: Callable[[str], bool] | None = None,
) -> list[dict[str, Any]]:
    require_cross = is_ms and is_link_only
    eff_edges = (
        [(u, v, w) for u, v, w in weighted_edges if _is_cross_source_pair(u, v)]
        if require_cross
        else list(weighted_edges)
    )
    if not eff_edges:
        return _finalize_subgraph_assignments(
            [(str(n), str(n)) for n in all_nodes],
            subgraph_records,
            node_to_orig_cid,
            new_node_ids,
            reserved_cids=reserved_cids,
            in_job_new_cids=in_job_new_cids,
            check_exists=check_exists,
        )
    _register_arrow_temp_table(
        con, "_fused_inc_sg_nodes", {"unique_id": [str(n) for n in all_nodes]}, pa.schema([("unique_id", pa.string())])
    )
    _register_arrow_temp_table(
        con,
        "_fused_inc_sg_edges",
        {
            "unique_id_l": [str(e[0]) for e in eff_edges],
            "unique_id_r": [str(e[1]) for e in eff_edges],
            "match_weight": [float(e[2]) for e in eff_edges],
        },
        pa.schema([("unique_id_l", pa.string()), ("unique_id_r", pa.string()), ("match_weight", pa.float64())]),
    )
    try:
        cluster_single_best_links_standalone(
            con=con,
            nodes_table="_fused_inc_sg_nodes",
            edges_table="_fused_inc_sg_edges",
            output_table_name="_fused_inc_cc_out",
            seed=seed,
            ties_method=ties_method,
            is_multisource=require_cross,
            threshold_match_weight=threshold_weight,
        )
        cc_rows = [
            (str(r0), str(r1))
            for r0, r1 in con.execute(
                "SELECT CAST(unique_id AS VARCHAR), CAST(cluster_id AS VARCHAR) FROM _fused_inc_cc_out"
            ).fetchall()
        ]
    finally:
        for t in ("_fused_inc_sg_nodes", "_fused_inc_sg_edges", "_fused_inc_cc_out"):
            su.drop_rel(con, t)
    return _finalize_subgraph_assignments(
        cc_rows,
        subgraph_records,
        node_to_orig_cid,
        new_node_ids,
        reserved_cids=reserved_cids,
        in_job_new_cids=in_job_new_cids,
        check_exists=check_exists,
    )


def _resolve_model_cluster_method(store: ProjectStore | None, model_version: str | None) -> str | None:
    if store is None or not callable(gm := getattr(store, "get_active_or_latest_model", None)):
        return None
    mv = gm(model_version) if model_version else gm()
    cm = (
        (mv.metrics_json or {}).get("cluster_metrics")
        if mv is not None and isinstance(mv.metrics_json, Mapping)
        else None
    )
    if (
        isinstance(cm, Mapping)
        and isinstance(cm.get("method"), str)
        and (norm := str(cm["method"]).strip().lower()) in _VALID_INC_METHODS
    ):
        return norm
    return None


def _resolve_incremental_clustering_method(
    cfg: Mapping[str, Any] | None,
    store: ProjectStore | None,
    method: str | None,
    *,
    is_link_only: bool,
    model_version: str | None = None,
) -> str:
    if isinstance(method, str) and (norm_m := method.strip().lower()) in _VALID_INC_METHODS:
        return norm_m
    if isinstance(cfg, Mapping):
        raw_m = cfg.get("clustering_method") or cfg.get("cluster_method")
        if isinstance(raw_m, str) and (norm_c := raw_m.strip().lower()) in _VALID_INC_METHODS:
            return norm_c
    if (mv_method := _resolve_model_cluster_method(store, model_version)) is not None:
        return mv_method
    return "single_best_links" if is_link_only else "connected_components"


def _should_use_correlation_clustering(
    cfg: Mapping[str, Any] | None, store: ProjectStore | None, method: str | None, *, model_version: str | None = None
) -> bool:
    return (
        _resolve_incremental_clustering_method(cfg, store, method, is_link_only=False, model_version=model_version)
        == "correlation_clustering"
    )


def _assign_subgraph_correlation(
    con: duckdb.DuckDBPyConnection,
    all_nodes: list[str],
    weighted_edges: list[tuple[str, str, float]],
    subgraph_records: list[tuple[str, list[dict[str, Any]]]],
    node_to_orig_cid: dict[str, str],
    new_node_ids: set[str],
    *,
    cl_pairs: Sequence[tuple[str, str]],
    ml_pairs: Sequence[tuple[str, str]],
    threshold_weight: float = 0.0,
    seed: int = 42,
    resolution: float | None = None,
    n_iterations: int | None = None,
    reserved_cids: AbstractSet[str] = frozenset(),
    in_job_new_cids: AbstractSet[str] = frozenset(),
    check_exists: Callable[[str], bool] | None = None,
) -> list[dict[str, Any]]:
    from fused_engine.cluster.correlation import cluster_correlation_leiden

    _register_arrow_temp_table(
        con, "_fused_inc_sg_nodes", {"unique_id": [str(n) for n in all_nodes]}, pa.schema([("unique_id", pa.string())])
    )
    _register_arrow_temp_table(
        con,
        "_fused_inc_sg_edges",
        {
            "unique_id_l": [str(e[0]) for e in weighted_edges],
            "unique_id_r": [str(e[1]) for e in weighted_edges],
            "match_weight": [float(e[2]) for e in weighted_edges],
        },
        pa.schema([("unique_id_l", pa.string()), ("unique_id_r", pa.string()), ("match_weight", pa.float64())]),
    )
    corr_extra: dict[str, Any] = {}
    if resolution is not None:
        corr_extra["resolution"] = float(resolution)
    if n_iterations is not None:
        corr_extra["n_iterations"] = int(n_iterations)
    try:
        cluster_correlation_leiden(
            con=con,
            nodes_table="_fused_inc_sg_nodes",
            edges_table="_fused_inc_sg_edges",
            output_table="_fused_inc_cc_out",
            threshold_match_weight=float(threshold_weight),
            cannot_link_pairs=cl_pairs,
            must_link_pairs=ml_pairs,
            seed=seed,
            **corr_extra,
        )
        cc_rows = [
            (str(r0), str(r1))
            for r0, r1 in con.execute(
                "SELECT CAST(unique_id AS VARCHAR), CAST(cluster_id AS VARCHAR) FROM _fused_inc_cc_out"
            ).fetchall()
        ]
    finally:
        for t in ("_fused_inc_sg_nodes", "_fused_inc_sg_edges", "_fused_inc_cc_out"):
            su.drop_rel(con, t)
    return _finalize_subgraph_assignments(
        cc_rows,
        subgraph_records,
        node_to_orig_cid,
        new_node_ids,
        reserved_cids=reserved_cids,
        in_job_new_cids=in_job_new_cids,
        check_exists=check_exists,
    )


def _recluster_induced_subgraph(
    con: duckdb.DuckDBPyConnection,
    subgraph_records: list[tuple[str, list[dict[str, Any]]]],
    existing_clusters: dict[str, str],
    clusters_table: str,
    *,
    is_ms: bool = False,
    source_canon_map: Mapping[str, str] | None = None,
    is_link_only: bool = False,
    existing_edges_table: str = "scored_pairs",
    eff_uid_cols: Sequence[str] = (),
    threshold_weight: float = 0.0,
    cfg: Mapping[str, Any] | None = None,
    extra_touched_cids: AbstractSet[str] = frozenset(),
    rescored_prior_cids: AbstractSet[str] = frozenset(),
    rescored_cmp_uids: AbstractSet[str] = frozenset(),
    exclude_nodes: AbstractSet[str] = frozenset(),
    reserved_cids: AbstractSet[str] = frozenset(),
    in_job_new_cids: AbstractSet[str] = frozenset(),
    store: ProjectStore | None = None,
    method: str | None = None,
    model_version: str | None = None,
    neg_links_by_uid: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> tuple[list[dict[str, Any]], set[str]]:
    touched_cids, new_ids, pending = _collect_subgraph_pending(
        subgraph_records, existing_clusters, is_ms=is_ms, source_canon_map=source_canon_map
    )
    touched_cids |= set(extra_touched_cids)
    node_to_orig_cid, intra_edges = _fetch_touched_cluster_nodes_and_edges(
        con,
        clusters_table,
        touched_cids,
        is_ms=is_ms,
        source_canon_map=source_canon_map,
        rescored_prior_cids=rescored_prior_cids,
        rescored_cmp_uids=rescored_cmp_uids,
        existing_edges_table=existing_edges_table,
        eff_uid_cols=eff_uid_cols,
        threshold_weight=threshold_weight,
    )
    if exclude_nodes:
        node_to_orig_cid = {
            k: v
            for k, v in node_to_orig_cid.items()
            if _uid_cmp_key(k, is_ms=is_ms, src_canon_map=source_canon_map) not in exclude_nodes
            and k not in exclude_nodes
        }
        intra_edges = [(u, v) for u, v in intra_edges if u in node_to_orig_cid and v in node_to_orig_cid]
    extra_nodes, incoming_edges, incoming_weighted = _build_incoming_subgraph_edges(
        pending, node_to_orig_cid, is_ms=is_ms, source_canon_map=source_canon_map
    )
    all_nodes = list(new_ids | extra_nodes | set(node_to_orig_cid.keys()))
    cand_cids = set(all_nodes) | set(node_to_orig_cid.values())
    eff_reserved = set(reserved_cids) | _fetch_untouched_colliding_cids(con, clusters_table, cand_cids, touched_cids)
    check_exists = _make_cid_exists_checker(con, clusters_table)
    cl_keys, active_cl, active_ml = _load_subgraph_mlcl_constraints(
        store, all_nodes, is_ms=is_ms, source_canon_map=source_canon_map, is_link_only=is_link_only, cfg=cfg
    )
    eff_method = _resolve_incremental_clustering_method(
        cfg, store, method, is_link_only=is_link_only, model_version=model_version
    )
    if eff_method == "single_best_links":
        intra_w = _lookup_intra_edge_weights(
            con,
            existing_edges_table,
            intra_edges,
            node_to_orig_cid,
            eff_uid_cols,
            dict(source_canon_map or {}),
            is_ms=is_ms,
            threshold_weight=float(threshold_weight),
            rescored_cmp_uids=rescored_cmp_uids,
        )
        edges_w = _apply_mlcl_to_weighted_edges(
            incoming_weighted + intra_w,
            cl_keys,
            active_ml,
            is_ms=is_ms,
            source_canon_map=source_canon_map,
            threshold_weight=float(threshold_weight),
        )
        ties = str((cfg or {}).get("ties_method") or "lowest_id")
        return _assign_subgraph_sbl(
            con,
            all_nodes,
            edges_w,
            subgraph_records,
            node_to_orig_cid,
            new_ids,
            seed=su.resolve_project_seed(cfg),
            ties_method=ties,
            is_ms=is_ms,
            is_link_only=is_link_only,
            threshold_weight=float(threshold_weight),
            reserved_cids=eff_reserved,
            in_job_new_cids=in_job_new_cids,
            check_exists=check_exists,
        ), touched_cids
    if eff_method == "correlation_clustering":
        intra_w = _lookup_intra_edge_weights(
            con,
            existing_edges_table,
            intra_edges,
            node_to_orig_cid,
            eff_uid_cols,
            dict(source_canon_map or {}),
            is_ms=is_ms,
            threshold_weight=float(threshold_weight),
            rescored_cmp_uids=rescored_cmp_uids,
            min_weight=float("-inf"),
        )
        neg_w = _collect_subgraph_negative_edges(
            neg_links_by_uid, all_nodes, is_ms=is_ms, source_canon_map=source_canon_map
        )
        raw_res = (cfg or {}).get("correlation_resolution", (cfg or {}).get("resolution"))
        raw_iters = (cfg or {}).get("correlation_n_iterations", (cfg or {}).get("n_iterations"))
        return _assign_subgraph_correlation(
            con,
            all_nodes,
            incoming_weighted + neg_w + intra_w,
            subgraph_records,
            node_to_orig_cid,
            new_ids,
            cl_pairs=active_cl,
            ml_pairs=active_ml,
            threshold_weight=float(threshold_weight),
            seed=su.resolve_project_seed(cfg),
            resolution=None if raw_res is None else float(raw_res),
            n_iterations=None if raw_iters is None else int(raw_iters),
            reserved_cids=eff_reserved,
            in_job_new_cids=in_job_new_cids,
            check_exists=check_exists,
        ), touched_cids
    all_edges = _apply_mlcl_to_unweighted_edges(
        incoming_edges + intra_edges, cl_keys, active_ml, is_ms=is_ms, source_canon_map=source_canon_map
    )
    if not all_edges:
        return _finalize_subgraph_assignments(
            [(str(n), str(n)) for n in all_nodes],
            subgraph_records,
            node_to_orig_cid,
            new_ids,
            reserved_cids=eff_reserved,
            in_job_new_cids=in_job_new_cids,
            check_exists=check_exists,
        ), touched_cids
    return _assign_subgraph_components(
        con,
        all_nodes,
        all_edges,
        subgraph_records,
        node_to_orig_cid,
        new_ids,
        reserved_cids=eff_reserved,
        in_job_new_cids=in_job_new_cids,
        check_exists=check_exists,
    ), touched_cids
