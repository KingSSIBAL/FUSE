"""Touched-subgraph incremental record matching and bridge resolution coordinator (P-14)."""

from __future__ import annotations

import contextlib
import uuid
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from typing import TYPE_CHECKING, Any

import pyarrow as pa
from sqlalchemy import select

from fused_engine import sqlutil as su
from fused_engine.storage.models import (
    BridgeResolution,
    Job,
    ModelVersion,
    canonical_model_version_id,
    resolve_model_version,
)

from .incremental_common import _META_RECORD_COLS as _META_RECORD_COLS
from .incremental_common import _bare_from_qualified as _bare_from_qualified
from .incremental_common import _bridge_src_and_bare_uid as _bridge_src_and_bare_uid
from .incremental_common import _check_con_cancelled as _check_con_cancelled
from .incremental_common import _ci_get as _ci_get
from .incremental_common import _clusters_uid_sql as _clusters_uid_sql
from .incremental_common import _configured_source_canon_map as _configured_source_canon_map
from .incremental_common import _configured_source_uid_map as _configured_source_uid_map
from .incremental_common import _configured_uid_cols as _configured_uid_cols
from .incremental_common import _detect_multisource as _detect_multisource
from .incremental_common import _discover_existing_entity_tables as _discover_existing_entity_tables
from .incremental_common import _effective_source_canon_map as _effective_source_canon_map
from .incremental_common import _extract_uid as _extract_uid
from .incremental_common import _is_cross_source_pair as _is_cross_source_pair
from .incremental_common import _lower_pfx as _lower_pfx
from .incremental_common import _normalize_uid_col_sql as _normalize_uid_col_sql
from .incremental_common import _qualify_uid as _qualify_uid
from .incremental_common import _qualify_uid_sql as _qualify_uid_sql
from .incremental_common import _record_uid_order as _record_uid_order
from .incremental_common import _register_arrow_temp_table as _register_arrow_temp_table
from .incremental_common import _resolve_active_model_version as _resolve_active_model_version
from .incremental_common import _resolved_target_uid as _resolved_target_uid
from .incremental_common import _should_mount_active_clusters as _should_mount_active_clusters
from .incremental_common import _strip_src_pfx as _strip_src_pfx
from .incremental_common import _table_exists as _table_exists
from .incremental_common import _uid_cmp_key as _uid_cmp_key
from .incremental_drift import DriftMonitorStep as DriftMonitorStep
from .incremental_drift import SequentialEC2STMonitor as SequentialEC2STMonitor
from .incremental_drift import _binomial_e_value as _binomial_e_value
from .incremental_drift import _logistic_step as _logistic_step
from .incremental_drift import _ref_moments as _ref_moments
from .incremental_drift import _sigmoid as _sigmoid
from .incremental_drift import compute_prior_shift_bits as compute_prior_shift_bits
from .incremental_drift import match_cluster_ids_hungarian as match_cluster_ids_hungarian
from .incremental_drift import update_online_em_m_gated as update_online_em_m_gated
from .incremental_persist import _append_edges_to_physical_table as _append_edges_to_physical_table
from .incremental_persist import _edge_overlay_col_expr as _edge_overlay_col_expr
from .incremental_persist import _mount_version_scored_views as _mount_version_scored_views
from .incremental_persist import _parse_bridge_candidates as _parse_bridge_candidates
from .incremental_persist import _persist_bridge_resolutions as _persist_bridge_resolutions
from .incremental_persist import _persist_incremental_cluster_assignments as _persist_incremental_cluster_assignments
from .incremental_persist import _persist_incremental_scored_edges as _persist_incremental_scored_edges
from .incremental_persist import _PersistBackupState as _PersistBackupState
from .incremental_persist import _serialize_bridge_candidates as _serialize_bridge_candidates
from .incremental_persist import _stage_incremental_edges_overlay as _stage_incremental_edges_overlay
from .incremental_persist import _stage_incremental_overlay as _stage_incremental_overlay
from .incremental_persist import _stage_rescored_uids as _stage_rescored_uids
from .incremental_persist import _write_incremental_edges_parquet as _write_incremental_edges_parquet
from .incremental_persist import persist_incremental_results as persist_incremental_results
from .incremental_persist import rollback_incremental_staging as rollback_incremental_staging
from .incremental_scoring import _build_existing_splink_views as _build_existing_splink_views
from .incremental_scoring import _build_new_splink_view as _build_new_splink_view
from .incremental_scoring import _ci_record_val as _ci_record_val
from .incremental_scoring import _create_inc_tf_temp_table as _create_inc_tf_temp_table
from .incremental_scoring import _ensure_incremental_tf_lookups as _ensure_incremental_tf_lookups
from .incremental_scoring import _find_missing_link_edges as _find_missing_link_edges
from .incremental_scoring import _load_incremental_model_settings as _load_incremental_model_settings
from .incremental_scoring import _lookup_existing_scored_edges as _lookup_existing_scored_edges
from .incremental_scoring import _lookup_staged_overlay_edges as _lookup_staged_overlay_edges
from .incremental_scoring import _record_scored_sdf_edges as _record_scored_sdf_edges
from .incremental_scoring import _resolve_incremental_link_type as _resolve_incremental_link_type
from .incremental_scoring import _score_unscored_with_splink as _score_unscored_with_splink
from .incremental_scoring import _upsert_edge_link as _upsert_edge_link
from .incremental_subgraph import _assign_subgraph_components as _assign_subgraph_components
from .incremental_subgraph import _assign_subgraph_sbl as _assign_subgraph_sbl
from .incremental_subgraph import _fetch_touched_cluster_nodes_and_edges as _fetch_touched_cluster_nodes_and_edges
from .incremental_subgraph import _make_cid_exists_checker as _make_cid_exists_checker
from .incremental_subgraph import _map_components_to_cids as _map_components_to_cids
from .incremental_subgraph import _next_available_cid as _next_available_cid
from .incremental_subgraph import _recluster_induced_subgraph as _recluster_induced_subgraph
from .incremental_subgraph import _resolve_incremental_clustering_method as _resolve_incremental_clustering_method

if TYPE_CHECKING:
    import duckdb

    from fused_engine.storage.store import ProjectStore


def _fetch_existing_clusters_for_targets(
    con: duckdb.DuckDBPyConnection,
    clusters_table: str,
    new_records: Sequence[dict[str, Any]],
    edges_by_uid: dict[str, list[dict[str, Any]]],
    *,
    is_ms: bool = False,
    source_canon_map: Mapping[str, str] | None = None,
    uid_cols: Sequence[str] = (),
    source_uid_map: Mapping[str, str] | None = None,
    pending_bridge_uids: AbstractSet[str] = frozenset(),
) -> dict[str, str]:
    raw_targets = {
        str(lnk["target_uid"])
        for r in new_records
        for lnk in r.get("candidate_links", [])
        if lnk.get("target_uid") is not None
    } | {str(e["target_uid"]) for es in edges_by_uid.values() for e in es if e.get("target_uid") is not None}
    use_cmp = is_ms or bool(source_canon_map)
    batch_cmp = {
        (_lower_pfx(q_u, is_ms=is_ms, source_canon_map=source_canon_map) if use_cmp else q_u)
        for r in new_records
        if (u := _extract_uid(r, uid_cols, source_uid_map=source_uid_map, source_canon_map=source_canon_map))
        is not None
        for q_u in (_qualify_uid(str(u), _ci_get(r, "source_dataset"), is_ms, source_canon_map),)
    }
    if pending_bridge_uids:
        batch_cmp |= {
            (_lower_pfx(u, is_ms=is_ms, source_canon_map=source_canon_map) if use_cmp else u)
            for u in pending_bridge_uids
        }
    norm_targets = [_qualify_uid(t, None, True, source_canon_map) if use_cmp else t for t in raw_targets]
    cmp_to_norm = {
        k: nt
        for nt in norm_targets
        if (k := (_lower_pfx(nt, is_ms=is_ms, source_canon_map=source_canon_map) if use_cmp else nt)) not in batch_cmp
    }
    if cmp_to_norm and _table_exists(con, clusters_table):
        cl_cols = {c.lower() for c in su.describe_cols(con, clusters_table)}
        uid_cmp_sql = _clusters_uid_sql(cl_cols, is_ms=is_ms, source_canon_map=source_canon_map, lower_pfx=use_cmp)
        q = f"SELECT {uid_cmp_sql}, CAST(cluster_id AS VARCHAR) FROM {su.escape_identifier(clusters_table)} WHERE {uid_cmp_sql} IN (SELECT UNNEST(?::VARCHAR[]))"  # noqa: S608
        return {
            cmp_to_norm.get(str(r[0]), str(r[0])): str(r[1]) for r in con.execute(q, [list(cmp_to_norm)]).fetchall()
        }
    return {}


def _prepare_records(
    new_records: Sequence[dict[str, Any]],
    is_ms: bool,
    uid_cols: Sequence[str] = (),
    source_uid_map: Mapping[str, str] | None = None,
    source_canon_map: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    prepared: list[dict[str, Any]] = []
    all_src_pks = {v.lower() for v in source_uid_map.values()} if source_uid_map else set()
    default_uid_lowers = (
        ({u.lower() for u in uid_cols} - all_src_pks) | {"id"}
        if all_src_pks
        else ({u.lower() for u in uid_cols} | {"id"})
    )
    for rec in new_records:
        raw_u = _extract_uid(rec, uid_cols, source_uid_map=source_uid_map, source_canon_map=source_canon_map)
        base_u = raw_u if raw_u is not None else uuid.uuid4().hex[:8]
        rec_src = _ci_get(rec, "source_dataset")
        qual_u = _qualify_uid(base_u, rec_src, is_ms, source_canon_map)
        links = rec.get("candidate_links")
        _, src_uid = _record_uid_order(rec, uid_cols, source_uid_map, source_canon_map)
        if src_uid:
            own_pk_lowers = {src_uid.lower()}
        elif rec_src is not None and str(rec_src).strip() and all_src_pks:
            own_pk_lowers = default_uid_lowers
        else:
            own_pk_lowers = set() if all_src_pks else default_uid_lowers
        uid_updates = {k: qual_u for k in rec if k.lower() in own_pk_lowers} if raw_u is None or qual_u != raw_u else {}
        if is_ms and isinstance(links, list):
            q_links = [
                {
                    **lnk,
                    "target_uid": _qualify_uid(
                        str(lnk["target_uid"]),
                        _ci_get(lnk, "target_source_dataset", "source_dataset"),
                        True,
                        source_canon_map,
                    ),
                }
                if lnk.get("target_uid") is not None
                else lnk
                for lnk in links
            ]
            prepared.append({**rec, **uid_updates, "unique_id": qual_u, "candidate_links": q_links})
        elif raw_u is None or qual_u != raw_u:
            prepared.append({**rec, **uid_updates, "unique_id": qual_u})
        else:
            prepared.append(rec)
    return prepared


def _link_cluster_id(
    lnk: Mapping[str, Any],
    existing_cl: Mapping[str, str],
    ex_ci: Mapping[str, str],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
) -> str | None:
    if lnk.get("cluster_id") is not None:
        return str(lnk["cluster_id"])
    if (t_norm := _resolved_target_uid(lnk, is_ms, src_canon_map)) is None:
        return None
    raw_cid = existing_cl.get(t_norm) or (
        ex_ci.get(_lower_pfx(t_norm, is_ms=is_ms, source_canon_map=src_canon_map)) if (is_ms or src_canon_map) else None
    )
    return str(raw_cid) if raw_cid is not None else None


def _matched_cluster_weights_for_links(
    qual: Sequence[Mapping[str, Any]],
    existing_cl: Mapping[str, str],
    ex_ci: Mapping[str, str],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
) -> dict[str, float]:
    weights: dict[str, float] = {}
    for lnk in qual:
        if (cid := _link_cluster_id(lnk, existing_cl, ex_ci, src_canon_map, is_ms=is_ms)) is not None:
            w = round(float(lnk["match_weight"]) if lnk.get("match_weight") is not None else 0.0, 4)
            weights[cid] = max(weights[cid], w) if cid in weights else w
    return dict(sorted(weights.items()))


def _is_bridge_target_link(
    lnk: Mapping[str, Any], bridge_uids: AbstractSet[str], src_canon_map: Mapping[str, str], *, is_ms: bool
) -> bool:
    if (t_norm := _resolved_target_uid(lnk, is_ms, src_canon_map)) is None:
        return False
    if t_norm in bridge_uids:
        return True
    return (is_ms or bool(src_canon_map)) and _lower_pfx(
        t_norm, is_ms=is_ms, source_canon_map=src_canon_map
    ) in bridge_uids


def _build_bridge_item(
    uid: str,
    rec: Mapping[str, Any],
    qual: Sequence[Mapping[str, Any]],
    matched: list[str],
    src_canon_map: Mapping[str, str],
    model_version: str,
    *,
    match_weights: Mapping[str, float] | None = None,
    is_ms: bool = False,
) -> dict[str, Any]:
    canon_src, bare_uid = _bridge_src_and_bare_uid(uid, rec, src_canon_map, is_ms=is_ms)
    weights = {cid: round(float(match_weights[cid]), 4) for cid in matched if match_weights and cid in match_weights}
    return {
        "uid": bare_uid,
        "src": canon_src,
        "candidate_cluster_ids": list(matched),
        "match_weights": weights,
        "cluster_id_a": matched[0],
        "cluster_id_b": matched[1],
        "bridge_weight": max(
            (float(lnk.get("match_weight", 0.0)) for lnk in qual), default=max(weights.values(), default=0.0)
        ),
        "status": "pending",
        "model_version": model_version,
    }


def _qualifying_record_links(
    uid: str,
    cand_links: Sequence[dict[str, Any]],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    is_link_only: bool,
    threshold_weight: float,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for lnk in cand_links:
        if float(lnk.get("match_weight", -10.0)) < float(threshold_weight):
            continue
        if is_link_only and (
            (t_norm := _resolved_target_uid(lnk, is_ms, src_canon_map)) is None
            or not _is_cross_source_pair(uid, t_norm)
        ):
            continue
        out.append(lnk)
    return out


def _link_shared_new_cids(adj: list[set[int]], new_cids_by_idx: Sequence[AbstractSet[str]]) -> None:
    by_cid: dict[str, list[int]] = {}
    for idx, nc_set in enumerate(new_cids_by_idx):
        for nc in nc_set:
            by_cid.setdefault(nc, []).append(idx)
    for idxs in by_cid.values():
        for other in idxs[1:]:
            adj[idxs[0]].add(other)
            adj[other].add(idxs[0])


def _build_batch_adj(
    staged: Sequence[tuple[dict[str, Any], str, list[dict[str, Any]], dict[str, float]]],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    new_cids_by_idx: Sequence[AbstractSet[str]] = (),
) -> list[set[int]]:
    use_cmp = is_ms or bool(src_canon_map)
    uid_to_idxs: dict[str, list[int]] = {}
    for idx, (_, uid, _, _) in enumerate(staged):
        if uid:
            u_k = _lower_pfx(uid, is_ms=is_ms, source_canon_map=src_canon_map) if use_cmp else uid
            uid_to_idxs.setdefault(u_k, []).append(idx)
    adj: list[set[int]] = [set() for _ in staged]
    for idx, (_, _, qual, _) in enumerate(staged):
        for lnk in qual:
            if (t_norm := _resolved_target_uid(lnk, is_ms, src_canon_map)) is None:
                continue
            t_k = _lower_pfx(t_norm, is_ms=is_ms, source_canon_map=src_canon_map) if use_cmp else t_norm
            for nbr in uid_to_idxs.get(t_k, ()):
                if nbr != idx:
                    adj[idx].add(nbr)
                    adj[nbr].add(idx)
    _link_shared_new_cids(adj, new_cids_by_idx)
    return adj


def _collect_batch_component(
    start: int,
    adj: Sequence[set[int]],
    staged: Sequence[tuple[dict[str, Any], str, list[dict[str, Any]], dict[str, float]]],
    seen: set[int],
) -> tuple[list[int], dict[str, float]]:
    stack = [start]
    seen.add(start)
    comp: list[int] = []
    merged_w: dict[str, float] = {}
    while stack:
        cur = stack.pop()
        comp.append(cur)
        for cid, w in staged[cur][3].items():
            merged_w[cid] = max(merged_w[cid], w) if cid in merged_w else w
        for nbr in adj[cur]:
            if nbr not in seen:
                seen.add(nbr)
                stack.append(nbr)
    return comp, merged_w


def _find_batch_bridge_components(
    staged: Sequence[tuple[dict[str, Any], str, list[dict[str, Any]], dict[str, float]]],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    new_cids_by_idx: Sequence[AbstractSet[str]] = (),
) -> dict[int, dict[str, float]]:
    adj = _build_batch_adj(staged, src_canon_map, is_ms=is_ms, new_cids_by_idx=new_cids_by_idx)
    seen: set[int] = set()
    bridge_by_idx: dict[int, dict[str, float]] = {}
    for start in range(len(staged)):
        if start in seen:
            continue
        comp, merged_w = _collect_batch_component(start, adj, staged, seen)
        if len(merged_w) >= 2:
            ordered_w = dict(sorted(merged_w.items()))
            for k in comp:
                bridge_by_idx[k] = ordered_w
    return bridge_by_idx


def _stage_partition_inputs(
    recs: Sequence[dict[str, Any]],
    edges_by_uid: Mapping[str, list[dict[str, Any]]],
    existing_cl: Mapping[str, str],
    uid_cols: Sequence[str],
    src_uid_map: Mapping[str, str],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    is_link_only: bool,
    threshold_weight: float,
    bridge_uids: AbstractSet[str],
    in_job_new_cids: AbstractSet[str],
) -> tuple[list[tuple[dict[str, Any], str, list[dict[str, Any]], dict[str, float]]], list[set[str]]]:
    ex_ci = (
        {_lower_pfx(k, is_ms=is_ms, source_canon_map=src_canon_map): v for k, v in existing_cl.items()}
        if (is_ms or src_canon_map)
        else existing_cl
    )
    staged: list[tuple[dict[str, Any], str, list[dict[str, Any]], dict[str, float]]] = []
    new_cids_by_idx: list[set[str]] = []
    for rec in recs:
        uid = (
            str(u)
            if (u := _extract_uid(rec, uid_cols, source_uid_map=src_uid_map, source_canon_map=src_canon_map))
            is not None
            else ""
        )
        raw_qual = _qualifying_record_links(
            uid,
            rec.get("candidate_links") or edges_by_uid.get(uid, []),
            src_canon_map,
            is_ms=is_ms,
            is_link_only=is_link_only,
            threshold_weight=threshold_weight,
        )
        qual = (
            [lnk for lnk in raw_qual if not _is_bridge_target_link(lnk, bridge_uids, src_canon_map, is_ms=is_ms)]
            if bridge_uids
            else raw_qual
        )
        matched_weights = _matched_cluster_weights_for_links(qual, existing_cl, ex_ci, src_canon_map, is_ms=is_ms)
        pre_weights = (
            {cid: w for cid, w in matched_weights.items() if cid not in in_job_new_cids}
            if in_job_new_cids
            else matched_weights
        )
        new_cids_by_idx.append({cid for cid in matched_weights if cid in in_job_new_cids} if in_job_new_cids else set())
        staged.append((rec, uid, qual, pre_weights))
    return staged, new_cids_by_idx


def _collect_in_batch_targets(
    staged: Sequence[tuple[dict[str, Any], str, list[dict[str, Any]], dict[str, float]]],
    bridge_comp_w: Mapping[int, Any],
    bridge_uids: AbstractSet[str],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
) -> set[str]:
    targets: set[str] = set()
    for idx, (_, _, qual, _) in enumerate(staged):
        if idx in bridge_comp_w:
            continue
        for lnk in qual:
            if bridge_uids and _is_bridge_target_link(lnk, bridge_uids, src_canon_map, is_ms=is_ms):
                continue
            if (t_norm := _resolved_target_uid(lnk, is_ms, src_canon_map)) is not None:
                targets.add(_uid_cmp_key(t_norm, is_ms=is_ms, src_canon_map=src_canon_map))
    return targets


def _subthreshold_record_links(
    recs: Sequence[dict[str, Any]],
    edges_by_uid: Mapping[str, list[dict[str, Any]]],
    uid_cols: Sequence[str],
    src_uid_map: Mapping[str, str],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    is_link_only: bool,
    threshold_weight: float,
    bridge_uids: AbstractSet[str],
) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for rec in recs:
        uid = (
            str(u)
            if (u := _extract_uid(rec, uid_cols, source_uid_map=src_uid_map, source_canon_map=src_canon_map))
            is not None
            else ""
        )
        if not uid:
            continue
        raw_links = rec.get("candidate_links") or edges_by_uid.get(uid, [])
        neg = [
            lnk
            for lnk in raw_links
            if float(lnk.get("match_weight", -10.0)) < float(threshold_weight)
            and (
                not is_link_only
                or (
                    (t_norm := _resolved_target_uid(lnk, is_ms, src_canon_map)) is not None
                    and _is_cross_source_pair(uid, t_norm)
                )
            )
            and not (bridge_uids and _is_bridge_target_link(lnk, bridge_uids, src_canon_map, is_ms=is_ms))
        ]
        if neg:
            out[uid] = neg
    return out


def _partition_incremental_records(
    recs: Sequence[dict[str, Any]],
    edges_by_uid: Mapping[str, list[dict[str, Any]]],
    existing_cl: Mapping[str, str],
    uid_cols: Sequence[str],
    src_uid_map: Mapping[str, str],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    is_link_only: bool = False,
    use_sbl: bool | None = None,
    threshold_weight: float,
    model_version: str,
    pending_bridge_uids: AbstractSet[str] = frozenset(),
    in_job_new_cids: AbstractSet[str] = frozenset(),
    rescored_prior_uids: AbstractSet[str] = frozenset(),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[str], list[tuple[str, list[dict[str, Any]]]]]:
    assigned, bridges, touched_cids, sg_records = (
        list[dict[str, Any]](),
        list[dict[str, Any]](),
        set[str](),
        list[tuple[str, list[dict[str, Any]]]](),
    )
    bridge_uids: set[str] = set(pending_bridge_uids)
    staged, new_cids_by_idx = _stage_partition_inputs(
        recs,
        edges_by_uid,
        existing_cl,
        uid_cols,
        src_uid_map,
        src_canon_map,
        is_ms=is_ms,
        is_link_only=is_link_only,
        threshold_weight=threshold_weight,
        bridge_uids=bridge_uids,
        in_job_new_cids=in_job_new_cids,
    )
    eff_sbl = is_link_only if use_sbl is None else use_sbl
    bridge_comp_w = (
        {}
        if eff_sbl
        else _find_batch_bridge_components(staged, src_canon_map, is_ms=is_ms, new_cids_by_idx=new_cids_by_idx)
    )
    for idx in bridge_comp_w:
        uid = staged[idx][1]
        bridge_uids.add(uid)
        bridge_uids.add(_uid_cmp_key(uid, is_ms=is_ms, src_canon_map=src_canon_map))
    in_batch_targets = _collect_in_batch_targets(staged, bridge_comp_w, bridge_uids, src_canon_map, is_ms=is_ms)
    for idx, (rec, uid, qual, _) in enumerate(staged):
        if (comp_mw := bridge_comp_w.get(idx)) is not None:
            matched = list(comp_mw)
            touched_cids.update(matched)
            bridges.append(
                _build_bridge_item(
                    uid, rec, qual, matched, src_canon_map, model_version, match_weights=comp_mw, is_ms=is_ms
                )
            )
            assigned.append({"unique_id": uid, "cluster_id": uid, "status": "bridge_pending"})
            continue
        kept = (
            [lnk for lnk in qual if not _is_bridge_target_link(lnk, bridge_uids, src_canon_map, is_ms=is_ms)]
            if bridge_uids
            else qual
        )
        u_cmp = _uid_cmp_key(uid, is_ms=is_ms, src_canon_map=src_canon_map)
        if kept or u_cmp in rescored_prior_uids or u_cmp in in_batch_targets:
            sg_records.append((uid, kept))
        else:
            assigned.append({"unique_id": uid, "cluster_id": uid, "status": "singleton"})
    return assigned, bridges, touched_cids, sg_records


def _is_incremental_link_only(
    store: ProjectStore | None, cfg: Mapping[str, Any] | None, model_version: str, *, is_ms: bool
) -> bool:
    if not is_ms:
        return False
    loaded = _load_incremental_model_settings(store, cfg, model_version)
    raw_lt = (loaded or {}).get("link_type") or (cfg or {}).get("link_mode")
    return su.normalize_link_mode(raw_lt, default="link_and_dedupe") in ("link", "link_only")


def _sqlite_bridge_matches_version(jparams: Any, canon_mv: str, *, is_active: bool) -> bool:
    if isinstance(jparams, Mapping) and (raw_mv := str(jparams.get("model_version") or "").strip()):
        return canonical_model_version_id(raw_mv) == canon_mv
    return is_active


def _load_pending_bridge_uids(
    con: duckdb.DuckDBPyConnection,
    store: ProjectStore | None,
    clusters_table: str,
    model_version: str,
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
) -> set[str]:
    out: set[str] = set()
    use_cmp = is_ms or bool(src_canon_map)
    if _table_exists(con, "_fused_inc_bridge_uids"):
        for (u_val,) in con.execute("SELECT uid FROM _fused_inc_bridge_uids").fetchall():
            u_s = str(u_val)
            out.add(u_s)
            if use_cmp:
                out.add(_lower_pfx(u_s, is_ms=is_ms, source_canon_map=src_canon_map))
    if store is not None and hasattr(store, "get_sqlite_session"):
        canon_mv = canonical_model_version_id(model_version)
        is_active = _should_mount_active_clusters(store, clusters_table, model_version)
        with contextlib.suppress(Exception), store.get_sqlite_session() as sess:
            rows = sess.execute(
                select(BridgeResolution.uid, BridgeResolution.src, Job.params_json)
                .outerjoin(Job, BridgeResolution.incremental_job_id == Job.id)
                .where(BridgeResolution.status == "pending")
            ).all()
            for b_uid, b_src, jparams in rows:
                if _sqlite_bridge_matches_version(jparams, canon_mv, is_active=is_active):
                    q_u = _qualify_uid(str(b_uid), b_src, is_ms, src_canon_map)
                    out.add(q_u)
                    if use_cmp:
                        out.add(_lower_pfx(q_u, is_ms=is_ms, source_canon_map=src_canon_map))
    return out


def _stage_pending_bridge_uids(
    con: duckdb.DuckDBPyConnection,
    bridges: Sequence[Mapping[str, Any]],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
) -> None:
    if not bridges:
        return
    con.execute("CREATE TABLE IF NOT EXISTS _fused_inc_bridge_uids (uid VARCHAR)")
    uids = list(
        dict.fromkeys(
            _qualify_uid(str(b["uid"]), b.get("src"), is_ms, src_canon_map) for b in bridges if b.get("uid") is not None
        )
    )
    if not uids:
        return
    _register_arrow_temp_table(con, "_fused_inc_bridge_batch", {"uid": uids}, pa.schema([("uid", pa.string())]))
    try:
        con.execute(
            "INSERT INTO _fused_inc_bridge_uids SELECT b.uid FROM _fused_inc_bridge_batch b WHERE NOT EXISTS (SELECT 1 FROM _fused_inc_bridge_uids e WHERE e.uid = b.uid)"
        )
    finally:
        su.drop_rel(con, "_fused_inc_bridge_batch")


def _load_in_job_new_cids(con: duckdb.DuckDBPyConnection) -> set[str]:
    if not _table_exists(con, "_fused_inc_new_cids"):
        return set()
    return {str(r[0]) for r in con.execute("SELECT cluster_id FROM _fused_inc_new_cids").fetchall() if r[0] is not None}


def _stage_in_job_new_cids(con: duckdb.DuckDBPyConnection, assigned: Sequence[Mapping[str, Any]]) -> None:
    cids = list(
        dict.fromkeys(
            str(a["cluster_id"])
            for a in assigned
            if a.get("status") in ("singleton", "joined") and a.get("cluster_id") is not None
        )
    )
    if not cids:
        return
    con.execute("CREATE TABLE IF NOT EXISTS _fused_inc_new_cids (cluster_id VARCHAR)")
    _register_arrow_temp_table(
        con, "_fused_inc_new_cids_batch", {"cluster_id": cids}, pa.schema([("cluster_id", pa.string())])
    )
    try:
        anti_base = (
            " AND NOT EXISTS (SELECT 1 FROM _fused_inc_base b WHERE CAST(b.cluster_id AS VARCHAR) = nb.cluster_id)"
            if _table_exists(con, "_fused_inc_base")
            else ""
        )
        con.execute(
            f"INSERT INTO _fused_inc_new_cids SELECT nb.cluster_id FROM _fused_inc_new_cids_batch nb WHERE NOT EXISTS (SELECT 1 FROM _fused_inc_new_cids e WHERE e.cluster_id = nb.cluster_id){anti_base}"  # noqa: S608
        )
    finally:
        su.drop_rel(con, "_fused_inc_new_cids_batch")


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


def _refresh_bridges_after_rescore(
    bridges: list[dict[str, Any]],
    recs: Sequence[dict[str, Any]],
    edges_by_uid: Mapping[str, list[dict[str, Any]]],
    existing_cl: Mapping[str, str],
    sg_ass: Sequence[Mapping[str, Any]],
    rescored_prior_cids: AbstractSet[str],
    uid_cols: Sequence[str],
    src_uid_map: Mapping[str, str],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    threshold_weight: float,
    pending_bridge_uids: AbstractSet[str],
    in_job_new_cids: AbstractSet[str],
) -> None:
    if (
        not bridges
        or not sg_ass
        or not any(cid in rescored_prior_cids for b in bridges for cid in b.get("candidate_cluster_ids", ()))
    ):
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
        is_link_only=False,
        threshold_weight=threshold_weight,
        bridge_uids=pending_bridge_uids,
        in_job_new_cids=in_job_new_cids,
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


def _stage_unpersisted_incremental(
    con: duckdb.DuckDBPyConnection,
    assigned: list[dict[str, Any]],
    bridges: list[dict[str, Any]],
    clusters_table: str,
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    update_active: bool,
) -> None:
    if bridges:
        _stage_pending_bridge_uids(con, bridges, src_canon_map, is_ms=is_ms)
    if assigned:
        merge_sql = _stage_incremental_overlay(
            con, assigned, clusters_table, is_ms=is_ms, source_canon_map=src_canon_map, update_active=update_active
        )
        _stage_in_job_new_cids(con, assigned)
        targets = {clusters_table, "clusters"} if (clusters_table != "clusters" and update_active) else {clusters_table}
        for tbl in targets:
            clean_t = su.unquote_identifier(tbl)
            q_t = su.escape_identifier(clean_t)
            if (
                con.execute(
                    "SELECT 1 FROM duckdb_tables() WHERE schema_name = 'main' AND table_name = ? LIMIT 1", [clean_t]
                ).fetchone()
                is not None
            ):
                con.execute(f"DROP TABLE IF EXISTS {q_t}")
            con.execute(f"CREATE OR REPLACE VIEW {q_t} AS\n{merge_sql}")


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
    if rescored_uids:
        _stage_rescored_uids(con, rescored_uids, src_canon_map, is_ms=is_ms)
    if scored_rows:
        _stage_incremental_edges_overlay(con, scored_rows, src_canon_map, is_ms=is_ms)
    rescored_prior_cl = _fetch_prior_clusters_for_uids(
        con, clusters_table, rescored_uids, is_ms=is_ms, source_canon_map=src_canon_map
    )
    rescored_prior_cids = set(rescored_prior_cl.values())
    rescored_cmp_uids = {_uid_cmp_key(q_u, is_ms=is_ms, src_canon_map=src_canon_map) for q_u, _ in rescored_uids}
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
    )
    reserved_non_sg = _resolve_non_subgraph_cid_collisions(
        con, clusters_table, assigned, touched_cids | rescored_prior_cids, is_ms=is_ms, source_canon_map=src_canon_map
    )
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
        )
        assigned.extend(sg_ass)
        touched_cids.update(sg_t)
        _refresh_bridges_after_rescore(
            bridges,
            recs,
            edges_by_uid,
            existing_cl,
            sg_ass,
            rescored_prior_cids,
            uid_cols,
            src_uid_map,
            src_canon_map,
            is_ms=is_ms,
            threshold_weight=threshold_weight,
            pending_bridge_uids=pending_bridge_uids,
            in_job_new_cids=in_job_new_cids,
        )
    update_active = _should_mount_active_clusters(store, clusters_table, model_version)
    telemetry_out: dict[str, Any] = {}
    if persist:
        persist_incremental_results(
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
        )
    else:
        _stage_unpersisted_incremental(
            con, assigned, bridges, clusters_table, src_canon_map, is_ms=is_ms, update_active=update_active
        )
    result: dict[str, Any] = {"assigned": assigned, "touched_clusters": sorted(touched_cids), "bridges_queued": bridges}
    if telemetry_out:
        result.update(telemetry_out)
    return result
