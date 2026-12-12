"""Intra-cluster edge loading, incoming edge collection, and ML/CL constraint helpers for incremental subgraphs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fused_engine import sqlutil as su
from fused_engine.cluster.incremental_common import (
    _clusters_uid_sql,
    _finite_match_weight,
    _lower_pfx,
    _resolved_target_uid,
    _table_exists,
    _uid_cmp_key,
)
from fused_engine.cluster.incremental_scoring import _lookup_existing_scored_edges

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from collections.abc import Set as AbstractSet

    import duckdb

    from fused_engine.storage.store import ProjectStore


_MAX_UNBACKED_CLIQUE_SIZE = 32


def _unbacked_cluster_edges(
    members: Sequence[str], *, max_clique: int = _MAX_UNBACKED_CLIQUE_SIZE
) -> list[tuple[str, str]]:
    """Build hub-free symmetric edges (clique up to max_clique, else 2-connected ring) for unbacked clusters."""
    n = len(members)
    if n < 2:
        return []
    if n <= max_clique:
        return [(members[i], members[j]) for i in range(n) for j in range(i + 1, n)]
    return [(members[i], members[(i + 1) % n]) for i in range(n)]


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
    eff_min = float(threshold_weight) if min_weight is None else float(min_weight)
    for u_raw, links in ex_by_uid.items():
        u_k = _lower_pfx(u_raw, is_ms=is_ms, source_canon_map=src_canon_map) if use_cmp else u_raw
        u_node = cmp_to_node.get(u_k)
        if u_node is None:
            continue
        for lnk in links:
            v_raw = str(lnk.get("target_uid") or "")
            v_k = _lower_pfx(v_raw, is_ms=is_ms, source_canon_map=src_canon_map) if use_cmp else v_raw
            v_node = cmp_to_node.get(v_k)
            mw = (
                (float(threshold_weight) + 1e-6)
                if "match_weight" not in lnk
                else _finite_match_weight(lnk.get("match_weight"))
            )
            if (
                mw is None
                or v_node is None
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
        return [e for ms in kept_by_cid.values() for e in _unbacked_cluster_edges(ms)]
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
        return [e for ms in multi.values() for e in _unbacked_cluster_edges(ms)]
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
    # Preserve real scored intra-cluster edges for backed nodes (so CL splits work cleanly),
    # while connecting unbacked members symmetrically (no single-hub star fragility) so
    # subsequent touches never silently detach them or shatter them on a single CL cut.
    nodes_with_edges = {n for u, v, _ in any_intra for n in (u, v)}
    out = [(u, v) for u, v, w in any_intra if w >= float(threshold_weight)]
    active_nodes = {n for u, v in out for n in (u, v)}
    for ms in multi.values():
        unbacked = [m for m in ms if m not in nodes_with_edges]
        if not unbacked:
            continue
        backed = [m for m in ms if m in active_nodes] or [m for m in ms if m in nodes_with_edges]
        if not backed:
            out.extend(_unbacked_cluster_edges(unbacked))
            continue
        out.extend(_unbacked_cluster_edges(unbacked))
        anchors = backed[:8]
        for m in unbacked:
            out.extend((m, a) for a in anchors)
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
                if "match_weight" in lnk:
                    if (mw_v := _finite_match_weight(lnk.get("match_weight"))) is None:
                        continue
                else:
                    mw_v = 0.0
                if cid is not None:
                    touched_cids.add(str(cid))
                pending.append((uid, t_norm, cid, mw_v))
    return touched_cids, new_ids, pending


def _append_missing_fallback_edges(
    found: list[tuple[str, str, float]],
    intra_edges: Sequence[tuple[str, str]],
    eligible: AbstractSet[str],
    fallback_w: float,
    *,
    backed_nodes: AbstractSet[str] = frozenset(),
) -> list[tuple[str, str, float]]:
    seen = {(u, v) if u <= v else (v, u) for u, v, _ in found}
    out = list(found)
    for u, v in intra_edges:
        key = (u, v) if u <= v else (v, u)
        if u in eligible and v in eligible and key not in seen and (u not in backed_nodes or v not in backed_nodes):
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
    fallback_margin: float = 1e-6,
) -> list[tuple[str, str, float]]:
    fallback_w = float(threshold_weight) + float(fallback_margin)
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
    any_found = _collect_real_intra_cluster_edges(
        ex_by_uid,
        cmp_to_node,
        node_to_orig_cid,
        src_canon_map,
        is_ms=is_ms,
        threshold_weight=threshold_weight,
        same_cluster_only=False,
        min_weight=float("-inf"),
    )
    eff_min = float(threshold_weight) if min_weight is None else float(min_weight)
    found = [(u, v, w) for u, v, w in any_found if w >= eff_min]
    backed_nodes = {n for u, v, _ in any_found for n in (u, v)}
    return _append_missing_fallback_edges(
        found, intra_edges, set(cmp_to_node.values()), fallback_w, backed_nodes=backed_nodes
    )


def _norm_pair_key(u: str, v: str, *, is_ms: bool, src_canon_map: Mapping[str, str] | None) -> tuple[str, str]:
    use_cmp = is_ms or bool(src_canon_map)
    ku = _lower_pfx(u, is_ms=is_ms, source_canon_map=src_canon_map) if use_cmp else u
    kv = _lower_pfx(v, is_ms=is_ms, source_canon_map=src_canon_map) if use_cmp else v
    return (ku, kv) if ku <= kv else (kv, ku)


def _resolve_raw_mlcl_pairs(
    store: ProjectStore | None,
    eff_canon: Mapping[str, str],
    *,
    is_ms: bool,
    is_link_only: bool,
    cfg: Mapping[str, Any] | None,
    use_sbl: bool | None,
    preloaded_mlcl: tuple[Sequence[tuple[str, str]], Sequence[tuple[str, str]]] | None,
) -> tuple[Sequence[tuple[str, str]], Sequence[tuple[str, str]]]:
    if preloaded_mlcl is not None:
        return preloaded_mlcl
    if store is None:
        return (), ()
    from fused_engine.cluster.runner import resolve_store_mlcl_pairs

    return resolve_store_mlcl_pairs(
        store, eff_canon, has_ms=is_ms, use_sbl=(is_link_only if use_sbl is None else use_sbl), eff_cfg=cfg
    )


def _load_subgraph_mlcl_constraints(
    store: ProjectStore | None,
    all_nodes: Sequence[str],
    *,
    is_ms: bool,
    source_canon_map: Mapping[str, str] | None,
    is_link_only: bool,
    cfg: Mapping[str, Any] | None,
    use_sbl: bool | None = None,
    preloaded_mlcl: tuple[Sequence[tuple[str, str]], Sequence[tuple[str, str]]] | None = None,
) -> tuple[set[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]]]:
    if not all_nodes:
        return set(), [], []
    eff_canon = dict(source_canon_map or {})
    cl_pairs, ml_pairs = _resolve_raw_mlcl_pairs(
        store,
        eff_canon,
        is_ms=is_ms,
        is_link_only=is_link_only,
        cfg=cfg,
        use_sbl=use_sbl,
        preloaded_mlcl=preloaded_mlcl,
    )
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
            if (
                v_node is not None
                and v_node != u_node
                and (mw_v := _finite_match_weight(lnk.get("match_weight"))) is not None
            ):
                out.append((u_node, v_node, mw_v))
    return out
