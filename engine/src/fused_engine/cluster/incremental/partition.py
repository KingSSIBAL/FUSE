"""Batch record preparation, target cluster lookup, and bridge vs. subgraph partitioning."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from fused_engine import sqlutil as su
from fused_engine.cluster.incremental_common import (
    _bridge_src_and_bare_uid,
    _ci_get,
    _clusters_uid_sql,
    _extract_uid,
    _finite_match_weight,
    _is_cross_source_pair,
    _lower_pfx,
    _qualify_uid,
    _record_uid_order,
    _resolved_target_uid,
    _table_exists,
    _uid_cmp_key,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from collections.abc import Set as AbstractSet

    import duckdb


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
    extra_targets: AbstractSet[str] = frozenset(),
) -> dict[str, str]:
    raw_targets = (
        {
            str(lnk["target_uid"])
            for r in new_records
            for lnk in r.get("candidate_links", [])
            if lnk.get("target_uid") is not None
        }
        | {str(e["target_uid"]) for es in edges_by_uid.values() for e in es if e.get("target_uid") is not None}
        | {str(t) for t in extra_targets if t}
    )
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
            mw = _finite_match_weight(lnk.get("match_weight"))
            w = round(mw if mw is not None else 0.0, 4)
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
    qual_weights = [w for lnk in qual if (w := _finite_match_weight(lnk.get("match_weight"))) is not None]
    return {
        "uid": bare_uid,
        "src": canon_src,
        "candidate_cluster_ids": list(matched),
        "match_weights": weights,
        "cluster_id_a": matched[0],
        "cluster_id_b": matched[1],
        "bridge_weight": max(qual_weights, default=max(weights.values(), default=0.0)),
        "status": "pending",
        "model_version": model_version,
    }


def _pair_key_cmp(u: str, v: str, src_canon_map: Mapping[str, str], *, is_ms: bool) -> tuple[str, str]:
    ku = _uid_cmp_key(u, is_ms=is_ms, src_canon_map=src_canon_map)
    kv = _uid_cmp_key(v, is_ms=is_ms, src_canon_map=src_canon_map)
    return (ku, kv) if ku <= kv else (kv, ku)


def _is_cl_link(
    uid: str,
    lnk: Mapping[str, Any],
    cl_keys: AbstractSet[tuple[str, str]],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
) -> bool:
    if not cl_keys or (t_norm := _resolved_target_uid(lnk, is_ms, src_canon_map)) is None:
        return False
    return _pair_key_cmp(uid, t_norm, src_canon_map, is_ms=is_ms) in cl_keys


def _qualifying_record_links(
    uid: str,
    cand_links: Sequence[dict[str, Any]],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    is_link_only: bool,
    threshold_weight: float,
    cl_keys: AbstractSet[tuple[str, str]] = frozenset(),
) -> list[dict[str, Any]]:
    thr = _finite_match_weight(threshold_weight)
    if thr is None:
        return []
    out: list[dict[str, Any]] = []
    for lnk in cand_links:
        if (w := _finite_match_weight(lnk.get("match_weight"))) is None or w < thr:
            continue
        if is_link_only and (
            (t_norm := _resolved_target_uid(lnk, is_ms, src_canon_map)) is None
            or not _is_cross_source_pair(uid, t_norm)
        ):
            continue
        if cl_keys and _is_cl_link(uid, lnk, cl_keys, src_canon_map, is_ms=is_ms):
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


def _merge_ml_links_into_qual(
    uid: str,
    qual: list[dict[str, Any]],
    ml_links: Sequence[dict[str, Any]],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    bridge_uids: AbstractSet[str],
    cl_keys: AbstractSet[tuple[str, str]],
) -> list[dict[str, Any]]:
    if not ml_links:
        return qual
    seen = {
        _uid_cmp_key(t, is_ms=is_ms, src_canon_map=src_canon_map)
        for lnk in qual
        if (t := _resolved_target_uid(lnk, is_ms, src_canon_map)) is not None
    }
    merged = list(qual)
    for lnk in ml_links:
        if bridge_uids and _is_bridge_target_link(lnk, bridge_uids, src_canon_map, is_ms=is_ms):
            continue
        if cl_keys and _is_cl_link(uid, lnk, cl_keys, src_canon_map, is_ms=is_ms):
            continue
        if (t := _resolved_target_uid(lnk, is_ms, src_canon_map)) is None:
            continue
        tk = _uid_cmp_key(t, is_ms=is_ms, src_canon_map=src_canon_map)
        if tk not in seen:
            seen.add(tk)
            merged.append(lnk)
    return merged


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
    cl_keys: AbstractSet[tuple[str, str]] = frozenset(),
    ml_links_by_uid: Mapping[str, Sequence[dict[str, Any]]] | None = None,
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
            cl_keys=cl_keys,
        )
        qual = (
            [lnk for lnk in raw_qual if not _is_bridge_target_link(lnk, bridge_uids, src_canon_map, is_ms=is_ms)]
            if bridge_uids
            else raw_qual
        )
        if ml_links_by_uid and uid:
            u_cmp = _uid_cmp_key(uid, is_ms=is_ms, src_canon_map=src_canon_map)
            qual = _merge_ml_links_into_qual(
                uid,
                qual,
                ml_links_by_uid.get(u_cmp, ()),
                src_canon_map,
                is_ms=is_ms,
                bridge_uids=bridge_uids,
                cl_keys=cl_keys,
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
    thr = _finite_match_weight(threshold_weight)
    if thr is None:
        return {}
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
            if (w := _finite_match_weight(lnk.get("match_weight"))) is not None
            and w < thr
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
    cl_keys: AbstractSet[tuple[str, str]] = frozenset(),
    ml_links_by_uid: Mapping[str, Sequence[dict[str, Any]]] | None = None,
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
        cl_keys=cl_keys,
        ml_links_by_uid=ml_links_by_uid,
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
