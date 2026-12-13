"""Touched-subgraph incremental matching coordinator, bridge staging, and CID collision guards."""

from __future__ import annotations

import contextlib
import sys
from typing import TYPE_CHECKING, Any

from sqlalchemy import select

from fused_engine import sqlutil as su
from fused_engine.cluster.incremental_common import (
    _clusters_uid_sql,
    _configured_source_uid_map,
    _configured_uid_cols,
    _detect_multisource,
    _effective_source_canon_map,
    _extract_uid,
    _qualify_uid,
    _should_mount_active_clusters,
    _table_exists,
    _uid_cmp_key,
)
from fused_engine.cluster.incremental_persist import (
    _stage_incremental_edges_overlay,
    _stage_rescored_uids,
    persist_incremental_results,
)
from fused_engine.cluster.incremental_scoring import (
    _collect_explicit_rescored_links,
    _find_missing_link_edges,
    _load_incremental_model_settings,
)
from fused_engine.cluster.incremental_scoring.splink_score import _BATCH_SCORE_DEFAULT_TMW
from fused_engine.cluster.incremental_subgraph import (
    _make_cid_exists_checker,
    _next_available_cid,
    _recluster_induced_subgraph,
    _resolve_hairball_cutoff,
    _resolve_incremental_clustering_method,
    _summarize_topology_entries,
    compute_incremental_cluster_topology,
)
from fused_engine.storage.models import ModelVersion, canonical_model_version_id, resolve_model_version

from .partition import (
    _fetch_existing_clusters_for_targets,
    _find_batch_bridge_components,
    _partition_incremental_records,
    _prepare_records,
    _stage_partition_inputs,
    _subthreshold_record_links,
)
from .staging_state import _load_in_job_new_cids, _load_pending_bridge_uids, _stage_unpersisted_incremental

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from collections.abc import Set as AbstractSet

    import duckdb

    from fused_engine.storage.store import ProjectStore


def _inc_attr(name: str, default: Any) -> Any:
    pkg = sys.modules.get("fused_engine.cluster.incremental")
    return getattr(pkg, name, default) if pkg is not None else default


def _is_incremental_link_only(
    store: ProjectStore | None, cfg: Mapping[str, Any] | None, model_version: str, *, is_ms: bool
) -> bool:
    if not is_ms:
        return False
    loaded = _load_incremental_model_settings(store, cfg, model_version)
    raw_lt = (loaded or {}).get("link_type") or (cfg or {}).get("link_mode")
    return su.normalize_link_mode(raw_lt, default="link_and_dedupe") in ("link", "link_only")


def _fetch_prior_clusters_for_uids(
    con: duckdb.DuckDBPyConnection,
    clusters_table: str,
    rescored_pairs: Sequence[tuple[str, str]],
    *,
    is_ms: bool,
    source_canon_map: Mapping[str, str] | None,
) -> dict[str, str]:
    if not rescored_pairs or not _table_exists(con, clusters_table):
        return {}
    use_cmp = is_ms or bool(source_canon_map)
    query_cmp = list(
        dict.fromkeys(_uid_cmp_key(q_u, is_ms=is_ms, src_canon_map=source_canon_map) for q_u, _ in rescored_pairs)
    )
    cl_cols = {c.lower() for c in su.describe_cols(con, clusters_table)}
    uid_cmp_sql = _clusters_uid_sql(cl_cols, is_ms=is_ms, source_canon_map=source_canon_map, lower_pfx=use_cmp)
    q = f"SELECT {uid_cmp_sql}, CAST(cluster_id AS VARCHAR) FROM {su.escape_identifier(clusters_table)} WHERE {uid_cmp_sql} IN (SELECT UNNEST(?::VARCHAR[]))"  # noqa: S608
    return {str(r[0]): str(r[1]) for r in con.execute(q, [query_cmp]).fetchall()}


def _resolve_non_subgraph_cid_collisions(
    con: duckdb.DuckDBPyConnection,
    clusters_table: str,
    assigned: list[dict[str, Any]],
    touched_cids: AbstractSet[str],
    *,
    is_ms: bool,
    source_canon_map: Mapping[str, str] | None,
) -> set[str]:
    if not assigned:
        return set()
    use_cmp = is_ms or bool(source_canon_map)
    cand_cids = {str(a["cluster_id"]) for a in assigned}
    cid_owners: dict[str, set[str]] = {}
    if _table_exists(con, clusters_table):
        cl_cols = {c.lower() for c in su.describe_cols(con, clusters_table)}
        uid_cmp_sql = _clusters_uid_sql(cl_cols, is_ms=is_ms, source_canon_map=source_canon_map, lower_pfx=use_cmp)
        q = f"SELECT CAST(cluster_id AS VARCHAR), {uid_cmp_sql} FROM {su.escape_identifier(clusters_table)} WHERE CAST(cluster_id AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[]))"  # noqa: S608
        for cid_r, uid_r in con.execute(q, [list(cand_cids)]).fetchall():
            cid_owners.setdefault(str(cid_r), set()).add(str(uid_r))
    check_exists = _make_cid_exists_checker(con, clusters_table)
    used_cids: set[str] = set()
    for item in assigned:
        cid = str(item["cluster_id"])
        u_cmp = _uid_cmp_key(str(item["unique_id"]), is_ms=is_ms, src_canon_map=source_canon_map)
        other_owners = cid_owners.get(cid, set()) - {u_cmp}
        collides = (
            cid in used_cids or bool(other_owners) or (item.get("status") == "bridge_pending" and cid in touched_cids)
        )
        if collides:
            forbidden = used_cids | set(touched_cids) | set(cid_owners)
            cid = _next_available_cid([], cid, forbidden, check_exists=check_exists)
            item["cluster_id"] = cid
        used_cids.add(cid)
    return used_cids


def _load_early_mlcl_for_batch(
    store: ProjectStore | None,
    recs: Sequence[dict[str, Any]],
    uid_cols: Sequence[str],
    src_uid_map: Mapping[str, str],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    use_sbl: bool,
    threshold_weight: float,
    cfg: Mapping[str, Any] | None,
) -> tuple[
    tuple[list[tuple[str, str]], list[tuple[str, str]]], set[tuple[str, str]], dict[str, list[dict[str, Any]]], set[str]
]:
    if store is None:
        return ([], []), set(), {}, set()
    from fused_engine.cluster.runner import resolve_store_mlcl_pairs

    cl_pairs, ml_pairs = resolve_store_mlcl_pairs(
        store, dict(src_canon_map), has_ms=is_ms, use_sbl=use_sbl, eff_cfg=cfg
    )
    cl_keys: set[tuple[str, str]] = set()
    for u, v in cl_pairs:
        ku = _uid_cmp_key(u, is_ms=is_ms, src_canon_map=src_canon_map)
        kv = _uid_cmp_key(v, is_ms=is_ms, src_canon_map=src_canon_map)
        cl_keys.add((ku, kv) if ku <= kv else (kv, ku))
    if not ml_pairs:
        return (cl_pairs, ml_pairs), cl_keys, {}, set()
    batch_cmp = {
        _uid_cmp_key(str(ru), is_ms=is_ms, src_canon_map=src_canon_map)
        for rec in recs
        if (ru := _extract_uid(rec, uid_cols, source_uid_map=src_uid_map, source_canon_map=src_canon_map)) is not None
    }
    ml_w = max(float(threshold_weight), 0.0) + 1e5
    ml_links_by_uid: dict[str, list[dict[str, Any]]] = {}
    ml_targets: set[str] = set()
    for u, v in ml_pairs:
        ku = _uid_cmp_key(u, is_ms=is_ms, src_canon_map=src_canon_map)
        kv = _uid_cmp_key(v, is_ms=is_ms, src_canon_map=src_canon_map)
        if ku == kv or ((ku, kv) if ku <= kv else (kv, ku)) in cl_keys:
            continue
        if ku in batch_cmp:
            ml_links_by_uid.setdefault(ku, []).append({"target_uid": v, "match_weight": ml_w})
            ml_targets.add(v)
        if kv in batch_cmp:
            ml_links_by_uid.setdefault(kv, []).append({"target_uid": u, "match_weight": ml_w})
            ml_targets.add(u)
    return (cl_pairs, ml_pairs), cl_keys, ml_links_by_uid, ml_targets


def _refresh_bridges_after_rescore(
    bridges: list[dict[str, Any]],
    recs: Sequence[dict[str, Any]],
    edges_by_uid: Mapping[str, list[dict[str, Any]]],
    existing_cl: Mapping[str, str],
    sg_ass: Sequence[Mapping[str, Any]],
    uid_cols: Sequence[str],
    src_uid_map: Mapping[str, str],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    is_link_only: bool,
    threshold_weight: float,
    pending_bridge_uids: AbstractSet[str],
    in_job_new_cids: AbstractSet[str],
    cl_keys: AbstractSet[tuple[str, str]] = frozenset(),
    ml_links_by_uid: Mapping[str, Sequence[dict[str, Any]]] | None = None,
) -> None:
    if not bridges:
        return
    post_cl = {**existing_cl, **{str(a["unique_id"]): str(a["cluster_id"]) for a in sg_ass}}
    staged, new_cids_by_idx = _stage_partition_inputs(
        recs,
        edges_by_uid,
        post_cl,
        uid_cols,
        src_uid_map,
        src_canon_map,
        is_ms=is_ms,
        is_link_only=is_link_only,
        threshold_weight=threshold_weight,
        bridge_uids=pending_bridge_uids,
        in_job_new_cids=in_job_new_cids,
        cl_keys=cl_keys,
        ml_links_by_uid=ml_links_by_uid,
    )
    comp_by_idx = _find_batch_bridge_components(staged, src_canon_map, is_ms=is_ms, new_cids_by_idx=new_cids_by_idx)
    by_uid_mw = {
        _uid_cmp_key(staged[idx][1], is_ms=is_ms, src_canon_map=src_canon_map): mw for idx, mw in comp_by_idx.items()
    }
    for b in bridges:
        q_u = _qualify_uid(str(b["uid"]), b.get("src"), is_ms, src_canon_map)
        if (mw := by_uid_mw.get(_uid_cmp_key(q_u, is_ms=is_ms, src_canon_map=src_canon_map))) is not None and len(
            mw
        ) >= 2:
            matched = list(mw)
            b["candidate_cluster_ids"] = matched
            b["match_weights"] = {cid: round(float(mw[cid]), 4) for cid in matched}
            b["cluster_id_a"], b["cluster_id_b"] = matched[0], matched[1]


def _compute_unpersisted_topology_telemetry(
    con: duckdb.DuckDBPyConnection,
    clusters_table: str,
    assigned: Sequence[Mapping[str, Any]],
    sg_touched_cids: AbstractSet[str],
    *,
    existing_edges_table: str,
    is_ms: bool,
    src_canon_map: Mapping[str, str],
    threshold_weight: float,
    cfg: Mapping[str, Any] | None,
) -> dict[str, Any]:
    updated_cids = set(sg_touched_cids) | {str(a["cluster_id"]) for a in assigned if a.get("cluster_id") is not None}
    topo_by_cid = compute_incremental_cluster_topology(
        con,
        clusters_table,
        updated_cids,
        existing_edges_table=existing_edges_table,
        is_ms=is_ms,
        source_canon_map=src_canon_map,
        threshold_weight=float(threshold_weight),
        hairball_node_cutoff=_resolve_hairball_cutoff(cfg),
        seed=su.resolve_project_seed(cfg),
        cfg=cfg,
    )
    ktruss_cnt, min_conf = _summarize_topology_entries(topo_by_cid)
    return {"cluster_topology": topo_by_cid, "ktruss_hairball_count": ktruss_cnt, "min_maxst_confidence": min_conf}


def _validate_explicit_incremental_model_version(store: ProjectStore | None, model_version: str) -> None:
    req_mv = str(model_version or "").strip()
    if not req_mv or store is None or not hasattr(store, "get_sqlite_session"):
        return
    missing = False
    with contextlib.suppress(Exception), store.get_sqlite_session() as sess:
        if sess.scalar(select(ModelVersion.version).limit(1)) is not None:
            missing = resolve_model_version(sess, req_mv) is None
    if missing:
        raise ValueError(f"Model version '{req_mv}' not found.")


def match_incremental_subgraph(
    con: duckdb.DuckDBPyConnection,
    store: ProjectStore,
    new_records: Sequence[dict[str, Any]],
    *,
    clusters_table: str = "clusters",
    existing_edges_table: str = "scored_pairs",
    threshold_weight: float = 0.0,
    model_version: str = "v0001",
    persist: bool = True,
    job_id: str | None = None,
    force_rescore: bool = False,
    method: str | None = None,
) -> dict[str, Any]:
    model_version = canonical_model_version_id(model_version)
    _validate_explicit_incremental_model_version(store, model_version)
    cfg = store.read_config() if hasattr(store, "read_config") else None
    uid_cols, src_uid_map, src_canon_map = (
        _configured_uid_cols(cfg),
        _configured_source_uid_map(cfg),
        _effective_source_canon_map(con, store, cfg),
    )
    is_ms = _detect_multisource(con, store, clusters_table, existing_edges_table)
    is_link_only = _is_incremental_link_only(store, cfg, model_version, is_ms=is_ms)
    resolved_method = _resolve_incremental_clustering_method(
        cfg, store, method, is_link_only=is_link_only, model_version=model_version
    )
    use_sbl = resolved_method == "single_best_links"
    use_corr = resolved_method == "correlation_clustering"
    pending_bridge_uids = (
        set[str]()
        if use_sbl
        else _load_pending_bridge_uids(con, store, clusters_table, model_version, src_canon_map, is_ms=is_ms)
    )
    in_job_new_cids = set[str]() if use_sbl else _load_in_job_new_cids(con)
    recs = _prepare_records(
        new_records, is_ms, uid_cols=uid_cols, source_uid_map=src_uid_map, source_canon_map=src_canon_map
    )
    scored_rows: list[tuple[str, str, str, str, str, str, float, float]] = []
    rescored_uids: list[tuple[str, str]] = []
    edges_by_uid = _find_missing_link_edges(
        con,
        existing_edges_table,
        recs,
        store=store,
        clusters_table=clusters_table,
        threshold_weight=threshold_weight,
        model_version=model_version,
        is_ms=is_ms,
        cfg=cfg,
        uid_cols=uid_cols,
        force_rescore=force_rescore,
        scored_rows_out=scored_rows,
        rescored_uids_out=rescored_uids,
        keep_tf_tables=not persist,
        keep_subthreshold=use_corr,
    )
    has_splink_scored = bool(scored_rows)
    if not force_rescore:
        _collect_explicit_rescored_links(
            recs, uid_cols, src_uid_map, src_canon_map, is_ms=is_ms, scored_rows_out=scored_rows, rescored_uids_out=None
        )
    if rescored_uids:
        _stage_rescored_uids(con, rescored_uids, src_canon_map, is_ms=is_ms)
    if scored_rows:
        _stage_incremental_edges_overlay(con, scored_rows, src_canon_map, is_ms=is_ms)
    rescored_prior_cl = _fetch_prior_clusters_for_uids(
        con, clusters_table, rescored_uids, is_ms=is_ms, source_canon_map=src_canon_map
    )
    rescored_prior_cids = set(rescored_prior_cl.values())
    rescored_cmp_uids = {_uid_cmp_key(q_u, is_ms=is_ms, src_canon_map=src_canon_map) for q_u, _ in rescored_uids}
    preloaded_mlcl, cl_keys, ml_links_by_uid, ml_targets = _load_early_mlcl_for_batch(
        store,
        recs,
        uid_cols,
        src_uid_map,
        src_canon_map,
        is_ms=is_ms,
        use_sbl=use_sbl,
        threshold_weight=threshold_weight,
        cfg=cfg,
    )
    existing_cl = _fetch_existing_clusters_for_targets(
        con,
        clusters_table,
        recs,
        edges_by_uid,
        is_ms=is_ms,
        source_canon_map=src_canon_map,
        uid_cols=uid_cols,
        source_uid_map=src_uid_map,
        pending_bridge_uids=pending_bridge_uids,
        extra_targets=ml_targets,
    )
    if rescored_cmp_uids:
        existing_cl = {
            k: v
            for k, v in existing_cl.items()
            if _uid_cmp_key(k, is_ms=is_ms, src_canon_map=src_canon_map) not in rescored_cmp_uids
        }
    assigned, bridges, touched_cids, sg_records = _partition_incremental_records(
        recs,
        edges_by_uid,
        existing_cl,
        uid_cols,
        src_uid_map,
        src_canon_map,
        is_ms=is_ms,
        is_link_only=is_link_only,
        use_sbl=use_sbl,
        threshold_weight=threshold_weight,
        model_version=model_version,
        pending_bridge_uids=pending_bridge_uids,
        in_job_new_cids=in_job_new_cids,
        rescored_prior_uids=set(rescored_prior_cl),
        cl_keys=cl_keys,
        ml_links_by_uid=ml_links_by_uid,
    )
    reserved_non_sg = _resolve_non_subgraph_cid_collisions(
        con, clusters_table, assigned, touched_cids | rescored_prior_cids, is_ms=is_ms, source_canon_map=src_canon_map
    )
    sg_touched_cids: set[str] = set()
    if sg_records or rescored_prior_cids:
        br_exclude = {
            _uid_cmp_key(str(a["unique_id"]), is_ms=is_ms, src_canon_map=src_canon_map)
            for a in assigned
            if a.get("status") == "bridge_pending"
        } | {str(a["unique_id"]) for a in assigned if a.get("status") == "bridge_pending"}
        neg_links = (
            _subthreshold_record_links(
                recs,
                edges_by_uid,
                uid_cols,
                src_uid_map,
                src_canon_map,
                is_ms=is_ms,
                is_link_only=is_link_only,
                threshold_weight=threshold_weight,
                bridge_uids=pending_bridge_uids | br_exclude,
            )
            if use_corr
            else None
        )
        sg_ass, sg_t = _recluster_induced_subgraph(
            con,
            sg_records,
            existing_cl,
            clusters_table,
            is_ms=is_ms,
            source_canon_map=src_canon_map,
            is_link_only=is_link_only,
            existing_edges_table=existing_edges_table,
            eff_uid_cols=uid_cols,
            threshold_weight=threshold_weight,
            cfg=cfg,
            extra_touched_cids=rescored_prior_cids,
            rescored_prior_cids=rescored_prior_cids,
            rescored_cmp_uids=rescored_cmp_uids,
            exclude_nodes=br_exclude,
            reserved_cids=reserved_non_sg,
            in_job_new_cids=in_job_new_cids,
            store=store,
            method=resolved_method,
            model_version=model_version,
            neg_links_by_uid=neg_links,
            preloaded_mlcl=preloaded_mlcl,
        )
        assigned.extend(sg_ass)
        touched_cids.update(sg_t)
        sg_touched_cids.update(sg_t)
        _refresh_bridges_after_rescore(
            bridges,
            recs,
            edges_by_uid,
            existing_cl,
            sg_ass,
            uid_cols,
            src_uid_map,
            src_canon_map,
            is_ms=is_ms,
            is_link_only=is_link_only,
            threshold_weight=threshold_weight,
            pending_bridge_uids=pending_bridge_uids,
            in_job_new_cids=in_job_new_cids,
            cl_keys=cl_keys,
            ml_links_by_uid=ml_links_by_uid,
        )
    update_active = _should_mount_active_clusters(store, clusters_table, model_version)
    telemetry_out: dict[str, Any] = {}
    if persist:
        drift_min_w = _BATCH_SCORE_DEFAULT_TMW if has_splink_scored else None
        _inc_attr("persist_incremental_results", persist_incremental_results)(
            con,
            store,
            assigned,
            bridges,
            clusters_table=clusters_table,
            model_version=model_version,
            total_records=len(new_records),
            job_id=job_id,
            existing_edges_table=existing_edges_table,
            force_clusters_persist=True,
            telemetry_out=telemetry_out,
            seed=su.resolve_project_seed(cfg),
            min_match_weight=drift_min_w,
            threshold_weight=float(threshold_weight),
        )
    else:
        _stage_unpersisted_incremental(
            con, assigned, bridges, clusters_table, src_canon_map, is_ms=is_ms, update_active=update_active
        )
        telemetry_out.update(
            _compute_unpersisted_topology_telemetry(
                con,
                clusters_table,
                assigned,
                sg_touched_cids,
                existing_edges_table=existing_edges_table,
                is_ms=is_ms,
                src_canon_map=src_canon_map,
                threshold_weight=threshold_weight,
                cfg=cfg,
            )
        )
    return {
        "cluster_topology": {},
        "ktruss_hairball_count": 0,
        "min_maxst_confidence": None,
        **telemetry_out,
        "assigned": assigned,
        "touched_clusters": sorted(touched_cids),
        "bridges_queued": bridges,
    }
