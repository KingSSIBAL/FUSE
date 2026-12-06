"""Induced subgraph reclustering, CC/SBL assignment, ML/CL constraints, and CID collision avoidance."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import pyarrow as pa

from fused_engine import sqlutil as su
from fused_engine.splink_layer.cluster import cluster_active_nodes_standalone, cluster_single_best_links_standalone

from .incremental_common import (
    _clusters_uid_sql,
    _is_cross_source_pair,
    _lower_pfx,
    _register_arrow_temp_table,
    _resolved_target_uid,
    _table_exists,
    _uid_cmp_key,
)
from .incremental_drift import match_cluster_ids_hungarian
from .incremental_scoring import _lookup_existing_scored_edges

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from collections.abc import Set as AbstractSet

    import duckdb

    from fused_engine.storage.store import ProjectStore


def _collect_real_intra_cluster_edges(
    ex_by_uid: Mapping[str, list[dict[str, Any]]],
    cmp_to_node: Mapping[str, str],
    node_to_orig_cid: Mapping[str, str],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    threshold_weight: float,
    same_cluster_only: bool = False,
    min_weight: float | None = None,
) -> list[tuple[str, str, float]]:
    use_cmp = is_ms or bool(src_canon_map)
    best: dict[tuple[str, str], tuple[str, str, float]] = {}
    for u_raw, links in ex_by_uid.items():
        u_k = _lower_pfx(u_raw, is_ms=is_ms, source_canon_map=src_canon_map) if use_cmp else u_raw
        u_node = cmp_to_node.get(u_k)
        if u_node is None:
            continue
        for lnk in links:
            v_raw = str(lnk.get("target_uid") or "")
            v_k = _lower_pfx(v_raw, is_ms=is_ms, source_canon_map=src_canon_map) if use_cmp else v_raw
            v_node = cmp_to_node.get(v_k)
            mw = float(raw_w) if (raw_w := lnk.get("match_weight")) is not None else (float(threshold_weight) + 1e-6)
            eff_min = float(threshold_weight) if min_weight is None else float(min_weight)
            if (
                v_node is None
                or u_node == v_node
                or (same_cluster_only and node_to_orig_cid.get(u_node) != node_to_orig_cid.get(v_node))
                or mw < eff_min
            ):
                continue
            key = (u_k, v_k) if u_k <= v_k else (v_k, u_k)
            if key not in best or mw > best[key][2]:
                best[key] = (u_node, v_node, mw) if u_k <= v_k else (v_node, u_node, mw)
    return list(best.values())


def _rebuild_rescored_cluster_edges(
    con: duckdb.DuckDBPyConnection,
    rescored_by_cid: Mapping[str, list[str]],
    node_to_cid: Mapping[str, str],
    rescored_cmp_uids: AbstractSet[str],
    existing_edges_table: str,
    eff_uid_cols: Sequence[str],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    threshold_weight: float,
) -> list[tuple[str, str]]:
    kept_by_cid = {
        cid: [m for m in ms if _uid_cmp_key(m, is_ms=is_ms, src_canon_map=src_canon_map) not in rescored_cmp_uids]
        for cid, ms in rescored_by_cid.items()
    }
    if not (_table_exists(con, existing_edges_table) or _table_exists(con, "_fused_inc_edges_overlay")):
        return [(m, ms[0]) for ms in kept_by_cid.values() for m in ms[1:]]
    kept_nodes = [m for ms in kept_by_cid.values() for m in ms]
    if len(kept_nodes) < 2:
        return []
    cmp_to_node = {_uid_cmp_key(n, is_ms=is_ms, src_canon_map=src_canon_map): n for n in kept_nodes}
    ex_by_uid: dict[str, list[dict[str, Any]]] = {}
    _lookup_existing_scored_edges(
        con,
        existing_edges_table,
        list(cmp_to_node),
        cmp_to_node,
        eff_uid_cols,
        src_canon_map,
        is_ms=is_ms,
        edges_by_uid=ex_by_uid,
    )
    real_edges = _collect_real_intra_cluster_edges(
        ex_by_uid,
        cmp_to_node,
        node_to_cid,
        src_canon_map,
        is_ms=is_ms,
        threshold_weight=threshold_weight,
        same_cluster_only=True,
    )
    return [(u, v) for u, v, _ in real_edges]


def _load_non_rescored_cluster_edges(
    con: duckdb.DuckDBPyConnection,
    non_rescored_by_cid: Mapping[str, list[str]],
    node_to_cid: Mapping[str, str],
    existing_edges_table: str,
    eff_uid_cols: Sequence[str],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    threshold_weight: float,
) -> list[tuple[str, str]]:
    multi = {cid: ms for cid, ms in non_rescored_by_cid.items() if len(ms) >= 2}
    if not multi:
        return []
    if not (_table_exists(con, existing_edges_table) or _table_exists(con, "_fused_inc_edges_overlay")):
        return [(m, ms[0]) for ms in multi.values() for m in ms[1:]]
    all_nodes = [m for ms in multi.values() for m in ms]
    cmp_to_node = {_uid_cmp_key(n, is_ms=is_ms, src_canon_map=src_canon_map): n for n in all_nodes}
    ex_by_uid: dict[str, list[dict[str, Any]]] = {}
    _lookup_existing_scored_edges(
        con,
        existing_edges_table,
        list(cmp_to_node),
        cmp_to_node,
        eff_uid_cols,
        src_canon_map,
        is_ms=is_ms,
        edges_by_uid=ex_by_uid,
    )
    any_intra = _collect_real_intra_cluster_edges(
        ex_by_uid,
        cmp_to_node,
        node_to_cid,
        src_canon_map,
        is_ms=is_ms,
        threshold_weight=threshold_weight,
        same_cluster_only=True,
        min_weight=float("-inf"),
    )
    cids_with_edges = {node_to_cid[u] for u, _, _ in any_intra if u in node_to_cid}
    out = [(u, v) for u, v, w in any_intra if w >= float(threshold_weight)]
    for cid, ms in multi.items():
        if cid not in cids_with_edges:
            out.extend((m, ms[0]) for m in ms[1:])
    return out


def _fetch_touched_cluster_nodes_and_edges(
    con: duckdb.DuckDBPyConnection,
    clusters_table: str,
    touched_cids: set[str],
    *,
    is_ms: bool = False,
    source_canon_map: Mapping[str, str] | None = None,
    rescored_prior_cids: AbstractSet[str] = frozenset(),
    rescored_cmp_uids: AbstractSet[str] = frozenset(),
    existing_edges_table: str = "scored_pairs",
    eff_uid_cols: Sequence[str] = (),
    threshold_weight: float = 0.0,
) -> tuple[dict[str, str], list[tuple[str, str]]]:
    node_to_cid, intra_edges, by_cid = dict[str, str](), list[tuple[str, str]](), dict[str, list[str]]()
    if touched_cids and _table_exists(con, clusters_table):
        cl_cols = {c.lower() for c in su.describe_cols(con, clusters_table)}
        uid_sql = _clusters_uid_sql(cl_cols, is_ms=is_ms, source_canon_map=source_canon_map)
        q = f"SELECT {uid_sql}, CAST(cluster_id AS VARCHAR) FROM {su.escape_identifier(clusters_table)} WHERE CAST(cluster_id AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[])) ORDER BY 2, 1"  # noqa: S608
        for r0, r1 in con.execute(q, [list(touched_cids)]).fetchall():
            node_to_cid[u := str(r0)] = (c := str(r1))
            by_cid.setdefault(c, []).append(u)
        rescored_by_cid = {cid: ms for cid, ms in by_cid.items() if cid in rescored_prior_cids}
        non_rescored_by_cid = {cid: ms for cid, ms in by_cid.items() if cid not in rescored_prior_cids}
        eff_canon = dict(source_canon_map or {})
        if non_rescored_by_cid:
            intra_edges.extend(
                _load_non_rescored_cluster_edges(
                    con,
                    non_rescored_by_cid,
                    node_to_cid,
                    existing_edges_table,
                    eff_uid_cols,
                    eff_canon,
                    is_ms=is_ms,
                    threshold_weight=threshold_weight,
                )
            )
        if rescored_by_cid:
            intra_edges.extend(
                _rebuild_rescored_cluster_edges(
                    con,
                    rescored_by_cid,
                    node_to_cid,
                    rescored_cmp_uids,
                    existing_edges_table,
                    eff_uid_cols,
                    eff_canon,
                    is_ms=is_ms,
                    threshold_weight=threshold_weight,
                )
            )
    return node_to_cid, intra_edges


def _next_available_cid(
    preferred: Sequence[str], base: str, forbidden: set[str], *, check_exists: Callable[[str], bool] | None = None
) -> str:
    for cand in preferred:
        if cand not in forbidden:
            forbidden.add(cand)
            return cand
    idx = 1
    while True:
        cand = f"{base}__s{idx}"
        if cand not in forbidden and (check_exists is None or not check_exists(cand)):
            forbidden.add(cand)
            return cand
        idx += 1


def _claim_multi_cids(
    comp_to_nodes: Mapping[str, list[str]],
    node_to_orig_cid: Mapping[str, str],
    singleton_ids: AbstractSet[str],
    reserved_cids: AbstractSet[str] = frozenset(),
    *,
    new_node_ids: AbstractSet[str] = frozenset(),
    check_exists: Callable[[str], bool] | None = None,
) -> tuple[dict[str, str], set[str]]:
    comp_to_cid: dict[str, str] = {}
    claimed: set[str] = set(reserved_cids)
    multi_items = [(comp, members) for comp, members in comp_to_nodes.items() if len(members) > 1]
    ordered = sorted(
        multi_items, key=lambda kv: (not any(m == node_to_orig_cid.get(m) for m in kv[1]), min(kv[1]), kv[0])
    )
    for comp, members in ordered:
        keep_orig = sorted(
            {
                cid
                for m in members
                if m not in new_node_ids
                and (cid := node_to_orig_cid.get(m)) is not None
                and cid not in claimed
                and cid not in singleton_ids
            }
        )
        any_orig = sorted(
            {
                cid
                for m in members
                if (cid := node_to_orig_cid.get(m)) is not None and cid not in claimed and cid not in singleton_ids
            }
        )
        preferred = [*keep_orig, *(c for c in any_orig if c not in keep_orig), *sorted(members)]
        comp_to_cid[comp] = _next_available_cid(preferred, min(members), claimed, check_exists=check_exists)
    return comp_to_cid, claimed


def _claim_singleton_cid(
    comp: str,
    members: list[str],
    node_to_orig_cid: Mapping[str, str],
    claimed: set[str],
    singleton_ids: AbstractSet[str],
    *,
    check_exists: Callable[[str], bool] | None = None,
) -> str:
    if len(members) != 1:
        return comp
    m = members[0]
    orig = node_to_orig_cid.get(m)
    preferred: list[str] = []
    if orig is not None and orig not in claimed and (orig == m or orig not in singleton_ids):
        preferred.append(orig)
    preferred.append(m)
    return _next_available_cid(preferred, m, claimed, check_exists=check_exists)


def _build_old_cluster_sets(node_to_orig_cid: Mapping[str, str], new_node_ids: AbstractSet[str]) -> dict[str, set[str]]:
    old_clusters: dict[str, set[str]] = {}
    for node, orig_cid in sorted(node_to_orig_cid.items()):
        if node not in new_node_ids:
            old_clusters.setdefault(orig_cid, set()).add(node)
    for node, orig_cid in sorted(node_to_orig_cid.items()):
        if orig_cid not in old_clusters:
            old_clusters.setdefault(orig_cid, set()).add(node)
    return old_clusters


def _apply_hungarian_pass(
    comp_items: Sequence[tuple[str, list[str]]],
    old_clusters: Mapping[str, set[str]],
    singleton_ids: AbstractSet[str],
    comp_to_cid: dict[str, str],
    claimed: set[str],
) -> None:
    pending = [(comp, members) for comp, members in comp_items if comp not in comp_to_cid]
    if not old_clusters or not pending:
        return
    matched_ids = match_cluster_ids_hungarian(old_clusters, [set(members) for _, members in pending])
    for (comp, members), matched_cid in zip(pending, matched_ids, strict=True):
        if (
            matched_cid is not None
            and matched_cid not in claimed
            and (len(members) == 1 or matched_cid not in singleton_ids)
        ):
            comp_to_cid[comp] = matched_cid
            claimed.add(matched_cid)


def _map_components_to_cids(
    comp_to_nodes: Mapping[str, list[str]],
    node_to_orig_cid: Mapping[str, str],
    *,
    reserved_cids: AbstractSet[str] = frozenset(),
    new_node_ids: AbstractSet[str] = frozenset(),
    in_job_new_cids: AbstractSet[str] = frozenset(),
    check_exists: Callable[[str], bool] | None = None,
) -> dict[str, str]:
    old_clusters = _build_old_cluster_sets(node_to_orig_cid, new_node_ids)
    comp_items = sorted(comp_to_nodes.items(), key=lambda kv: (tuple(sorted(kv[1])), kv[0]))
    singleton_ids = {members[0] for _, members in comp_items if len(members) == 1}
    comp_to_cid: dict[str, str] = {}
    claimed: set[str] = set(reserved_cids)
    pre_old = {cid: ms for cid, ms in old_clusters.items() if cid not in in_job_new_cids}
    _apply_hungarian_pass(comp_items, pre_old, singleton_ids, comp_to_cid, claimed)
    if in_job_new_cids:
        in_job_old = {cid: ms for cid, ms in old_clusters.items() if cid in in_job_new_cids}
        _apply_hungarian_pass(comp_items, in_job_old, singleton_ids, comp_to_cid, claimed)
    rem = [(comp, members) for comp, members in comp_items if comp not in comp_to_cid]
    rem_multi, claimed = _claim_multi_cids(
        dict(rem), node_to_orig_cid, singleton_ids, claimed, new_node_ids=new_node_ids, check_exists=check_exists
    )
    comp_to_cid.update(rem_multi)
    for comp, members in sorted(
        ((c, m) for c, m in rem if c not in comp_to_cid),
        key=lambda kv: (kv[1][0] in new_node_ids, kv[1][0] != node_to_orig_cid.get(kv[1][0]), kv[1][0]),
    ):
        comp_to_cid[comp] = _claim_singleton_cid(
            comp, members, node_to_orig_cid, claimed, singleton_ids, check_exists=check_exists
        )
    return comp_to_cid


def _finalize_subgraph_assignments(
    cc_rows: list[tuple[str, str]],
    subgraph_records: list[tuple[str, list[dict[str, Any]]]],
    node_to_orig_cid: dict[str, str],
    new_node_ids: set[str],
    *,
    reserved_cids: AbstractSet[str] = frozenset(),
    in_job_new_cids: AbstractSet[str] = frozenset(),
    check_exists: Callable[[str], bool] | None = None,
) -> list[dict[str, Any]]:
    comp_to_nodes, node_to_comp = dict[str, list[str]](), dict[str, str]()
    for node, comp in cc_rows:
        comp_to_nodes.setdefault(comp, []).append(node)
        node_to_comp[node] = comp
    comp_to_cid = _map_components_to_cids(
        comp_to_nodes,
        node_to_orig_cid,
        reserved_cids=reserved_cids,
        new_node_ids=new_node_ids,
        in_job_new_cids=in_job_new_cids,
        check_exists=check_exists,
    )
    assigned = [
        {
            "unique_id": uid,
            "cluster_id": comp_to_cid.get(comp := node_to_comp.get(uid, uid), uid),
            "status": "singleton" if len(comp_to_nodes.get(comp, [uid])) <= 1 else "joined",
        }
        for uid, _ in subgraph_records
    ]
    for m, orig_cid in node_to_orig_cid.items():
        if (
            m not in new_node_ids
            and (comp_opt := node_to_comp.get(m)) is not None
            and (fc := comp_to_cid.get(comp_opt, orig_cid)) != orig_cid
        ):
            assigned.append({"unique_id": m, "cluster_id": fc, "status": "merged"})
    return assigned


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


def _collect_subgraph_pending(
    subgraph_records: list[tuple[str, list[dict[str, Any]]]],
    existing_clusters: dict[str, str],
    *,
    is_ms: bool,
    source_canon_map: Mapping[str, str] | None,
) -> tuple[set[str], set[str], list[tuple[str, str, Any, float]]]:
    touched_cids, new_ids = set[str](), set[str]()
    ex_ci = (
        {_lower_pfx(k, is_ms=is_ms, source_canon_map=source_canon_map): v for k, v in existing_clusters.items()}
        if (is_ms or source_canon_map)
        else existing_clusters
    )
    pending: list[tuple[str, str, Any, float]] = []
    for uid, links in subgraph_records:
        new_ids.add(uid)
        for lnk in links:
            if (t_norm := _resolved_target_uid(lnk, is_ms, source_canon_map)) is not None:
                cid = (
                    lnk.get("cluster_id")
                    or existing_clusters.get(t_norm)
                    or (
                        ex_ci.get(_lower_pfx(t_norm, is_ms=is_ms, source_canon_map=source_canon_map))
                        if (is_ms or source_canon_map)
                        else None
                    )
                )
                if cid is not None:
                    touched_cids.add(str(cid))
                pending.append((uid, t_norm, cid, float(lnk.get("match_weight") or 0.0)))
    return touched_cids, new_ids, pending


def _append_missing_fallback_edges(
    found: list[tuple[str, str, float]],
    intra_edges: Sequence[tuple[str, str]],
    eligible: AbstractSet[str],
    fallback_w: float,
) -> list[tuple[str, str, float]]:
    seen = {(u, v) if u <= v else (v, u) for u, v, _ in found}
    out = list(found)
    for u, v in intra_edges:
        key = (u, v) if u <= v else (v, u)
        if u in eligible and v in eligible and key not in seen:
            seen.add(key)
            out.append((u, v, fallback_w))
    return out


def _lookup_intra_edge_weights(
    con: duckdb.DuckDBPyConnection,
    existing_edges_table: str,
    intra_edges: list[tuple[str, str]],
    node_to_orig_cid: Mapping[str, str],
    eff_uid_cols: Sequence[str],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    threshold_weight: float,
    rescored_cmp_uids: AbstractSet[str] = frozenset(),
    min_weight: float | None = None,
) -> list[tuple[str, str, float]]:
    fallback_w = float(threshold_weight) + 1e-6
    if not node_to_orig_cid:
        return []
    has_existing = _table_exists(con, existing_edges_table)
    if not (has_existing or _table_exists(con, "_fused_inc_edges_overlay")):
        return [(u, v, fallback_w) for u, v in intra_edges]
    use_cmp = is_ms or bool(src_canon_map)
    cmp_to_node = {
        k: n
        for n in node_to_orig_cid
        if (k := (_lower_pfx(n, is_ms=is_ms, source_canon_map=src_canon_map) if use_cmp else n))
        not in rescored_cmp_uids
    }
    if len(cmp_to_node) < 2:
        return []
    ex_by_uid: dict[str, list[dict[str, Any]]] = {}
    _lookup_existing_scored_edges(
        con,
        existing_edges_table,
        list(cmp_to_node),
        cmp_to_node,
        eff_uid_cols,
        src_canon_map,
        is_ms=is_ms,
        edges_by_uid=ex_by_uid,
    )
    found = _collect_real_intra_cluster_edges(
        ex_by_uid,
        cmp_to_node,
        node_to_orig_cid,
        src_canon_map,
        is_ms=is_ms,
        threshold_weight=threshold_weight,
        same_cluster_only=False,
        min_weight=min_weight,
    )
    return (
        found
        if has_existing
        else _append_missing_fallback_edges(found, intra_edges, set(cmp_to_node.values()), fallback_w)
    )


def _norm_pair_key(u: str, v: str, *, is_ms: bool, src_canon_map: Mapping[str, str] | None) -> tuple[str, str]:
    use_cmp = is_ms or bool(src_canon_map)
    ku = _lower_pfx(u, is_ms=is_ms, source_canon_map=src_canon_map) if use_cmp else u
    kv = _lower_pfx(v, is_ms=is_ms, source_canon_map=src_canon_map) if use_cmp else v
    return (ku, kv) if ku <= kv else (kv, ku)


def _load_subgraph_mlcl_constraints(
    store: ProjectStore | None,
    all_nodes: Sequence[str],
    *,
    is_ms: bool,
    source_canon_map: Mapping[str, str] | None,
    is_link_only: bool,
    cfg: Mapping[str, Any] | None,
) -> tuple[set[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]]]:
    if store is None or not all_nodes:
        return set(), [], []
    from .runner import resolve_store_mlcl_pairs

    eff_canon = dict(source_canon_map or {})
    cl_pairs, ml_pairs = resolve_store_mlcl_pairs(store, eff_canon, has_ms=is_ms, use_sbl=is_link_only, eff_cfg=cfg)
    if not cl_pairs and not ml_pairs:
        return set(), [], []
    use_cmp = is_ms or bool(eff_canon)
    node_by_cmp = {(_lower_pfx(n, is_ms=is_ms, source_canon_map=eff_canon) if use_cmp else n): n for n in all_nodes}
    cl_keys: set[tuple[str, str]] = set()
    active_cl: list[tuple[str, str]] = []
    for u, v in cl_pairs:
        ku, kv = _norm_pair_key(u, v, is_ms=is_ms, src_canon_map=eff_canon)
        cl_keys.add((ku, kv))
        if (nu := node_by_cmp.get(ku)) is not None and (nv := node_by_cmp.get(kv)) is not None and nu != nv:
            active_cl.append((nu, nv))
    active_ml: list[tuple[str, str]] = []
    for u, v in ml_pairs:
        ku, kv = _norm_pair_key(u, v, is_ms=is_ms, src_canon_map=eff_canon)
        if (nu := node_by_cmp.get(ku)) is not None and (nv := node_by_cmp.get(kv)) is not None and nu != nv:
            active_ml.append((nu, nv))
    return cl_keys, active_cl, active_ml


def _apply_mlcl_to_weighted_edges(
    edges: Sequence[tuple[str, str, float]],
    cl_keys: AbstractSet[tuple[str, str]],
    active_ml: Sequence[tuple[str, str]],
    *,
    is_ms: bool,
    source_canon_map: Mapping[str, str] | None,
    threshold_weight: float,
) -> list[tuple[str, str, float]]:
    if not cl_keys and not active_ml:
        return list(edges)
    ml_keys = {_norm_pair_key(u, v, is_ms=is_ms, src_canon_map=source_canon_map) for u, v in active_ml}
    drop_keys = cl_keys | ml_keys
    kept = [
        (u, v, w)
        for u, v, w in edges
        if _norm_pair_key(u, v, is_ms=is_ms, src_canon_map=source_canon_map) not in drop_keys
    ]
    if not active_ml:
        return kept
    max_w = max((w for _, _, w in kept), default=0.0)
    tau = float(threshold_weight)
    ml_w = max(tau, 2.0 * max_w - tau, 0.0) + 1e5
    return [*kept, *((u, v, ml_w) for u, v in active_ml)]


def _apply_mlcl_to_unweighted_edges(
    edges: Sequence[tuple[str, str]],
    cl_keys: AbstractSet[tuple[str, str]],
    active_ml: Sequence[tuple[str, str]],
    *,
    is_ms: bool,
    source_canon_map: Mapping[str, str] | None,
) -> list[tuple[str, str]]:
    if not cl_keys and not active_ml:
        return list(edges)
    kept = [
        (u, v) for u, v in edges if _norm_pair_key(u, v, is_ms=is_ms, src_canon_map=source_canon_map) not in cl_keys
    ]
    return [*kept, *active_ml]


def _fetch_untouched_colliding_cids(
    con: duckdb.DuckDBPyConnection, clusters_table: str, candidates: AbstractSet[str], touched_cids: AbstractSet[str]
) -> set[str]:
    if not candidates or not _table_exists(con, clusters_table):
        return set()
    q_cl = su.escape_identifier(clusters_table)
    if touched_cids:
        q = f"SELECT DISTINCT CAST(cluster_id AS VARCHAR) FROM {q_cl} WHERE CAST(cluster_id AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[])) AND CAST(cluster_id AS VARCHAR) NOT IN (SELECT UNNEST(?::VARCHAR[]))"  # noqa: S608
        rows = con.execute(q, [list(candidates), list(touched_cids)]).fetchall()
    else:
        q = f"SELECT DISTINCT CAST(cluster_id AS VARCHAR) FROM {q_cl} WHERE CAST(cluster_id AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[]))"  # noqa: S608
        rows = con.execute(q, [list(candidates)]).fetchall()
    return {str(r[0]) for r in rows}


def _make_cid_exists_checker(con: duckdb.DuckDBPyConnection, clusters_table: str) -> Callable[[str], bool] | None:
    if not _table_exists(con, clusters_table):
        return None
    q_cl = su.escape_identifier(clusters_table)
    return lambda cand: (
        con.execute(f"SELECT 1 FROM {q_cl} WHERE CAST(cluster_id AS VARCHAR) = ? LIMIT 1", [cand]).fetchone()  # noqa: S608
        is not None
    )


def _build_incoming_subgraph_edges(
    pending: Sequence[tuple[str, str, Any, float]],
    node_to_orig_cid: dict[str, str],
    *,
    is_ms: bool,
    source_canon_map: Mapping[str, str] | None,
) -> tuple[set[str], list[tuple[str, str]], list[tuple[str, str, float]]]:
    orig_ci = (
        {_lower_pfx(k, is_ms=is_ms, source_canon_map=source_canon_map): k for k in node_to_orig_cid}
        if (is_ms or source_canon_map)
        else {}
    )
    extra_nodes, incoming_edges, incoming_weighted = set[str](), list[tuple[str, str]](), list[tuple[str, str, float]]()
    for uid, t_norm, cid, mw in pending:
        t_uid = (
            orig_ci.get(_lower_pfx(t_norm, is_ms=is_ms, source_canon_map=source_canon_map), t_norm)
            if orig_ci
            else t_norm
        )
        incoming_edges.append((uid, t_uid))
        incoming_weighted.append((uid, t_uid, mw))
        extra_nodes.add(t_uid)
        if cid is not None:
            node_to_orig_cid.setdefault(t_uid, str(cid))
    return extra_nodes, incoming_edges, incoming_weighted


_VALID_INC_METHODS = frozenset({"connected_components", "single_best_links", "correlation_clustering"})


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


def _collect_subgraph_negative_edges(
    neg_links_by_uid: Mapping[str, Sequence[Mapping[str, Any]]] | None,
    all_nodes: Sequence[str],
    *,
    is_ms: bool,
    source_canon_map: Mapping[str, str] | None,
) -> list[tuple[str, str, float]]:
    if not neg_links_by_uid or not all_nodes:
        return []
    node_by_cmp = {_uid_cmp_key(n, is_ms=is_ms, src_canon_map=source_canon_map): n for n in all_nodes}
    out: list[tuple[str, str, float]] = []
    for uid, links in neg_links_by_uid.items():
        u_node = node_by_cmp.get(_uid_cmp_key(uid, is_ms=is_ms, src_canon_map=source_canon_map))
        if u_node is None:
            continue
        for lnk in links:
            if (t_norm := _resolved_target_uid(lnk, is_ms, source_canon_map)) is None:
                continue
            v_node = node_by_cmp.get(_uid_cmp_key(t_norm, is_ms=is_ms, src_canon_map=source_canon_map))
            if v_node is not None and v_node != u_node:
                out.append((u_node, v_node, float(lnk.get("match_weight") or 0.0)))
    return out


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
    reserved_cids: AbstractSet[str] = frozenset(),
    in_job_new_cids: AbstractSet[str] = frozenset(),
    check_exists: Callable[[str], bool] | None = None,
) -> list[dict[str, Any]]:
    from .correlation import cluster_correlation_leiden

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
