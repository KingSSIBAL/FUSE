"""Cluster ID collision avoidance, Hungarian ID continuity, and final subgraph assignment."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fused_engine import sqlutil as su
from fused_engine.cluster.incremental_common import _table_exists
from fused_engine.cluster.incremental_drift import match_cluster_ids_hungarian

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from collections.abc import Set as AbstractSet

    import duckdb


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
    comp_to_cid: dict[str, str],
    claimed: set[str],
) -> None:
    pending = [(comp, members) for comp, members in comp_items if comp not in comp_to_cid]
    avail_old = {cid: members for cid, members in old_clusters.items() if cid not in claimed}
    if not avail_old or not pending:
        return
    matched_ids = match_cluster_ids_hungarian(avail_old, [set(members) for _, members in pending])
    for (comp, _members), matched_cid in zip(pending, matched_ids, strict=True):
        if matched_cid is not None and matched_cid not in claimed:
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
    _apply_hungarian_pass(comp_items, pre_old, comp_to_cid, claimed)
    if in_job_new_cids:
        in_job_old = {cid: ms for cid, ms in old_clusters.items() if cid in in_job_new_cids}
        _apply_hungarian_pass(comp_items, in_job_old, comp_to_cid, claimed)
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
    suffixed_cache: set[str] | None = None

    def _exists(cand: str) -> bool:
        nonlocal suffixed_cache
        if "__s" in cand:
            if suffixed_cache is None:
                rows = con.execute(
                    f"SELECT DISTINCT CAST(cluster_id AS VARCHAR) FROM {q_cl} "  # noqa: S608
                    "WHERE instr(CAST(cluster_id AS VARCHAR), '__s') > 0"
                ).fetchall()
                suffixed_cache = {str(r[0]) for r in rows}
            return cand in suffixed_cache
        return (
            con.execute(f"SELECT 1 FROM {q_cl} WHERE CAST(cluster_id AS VARCHAR) = ? LIMIT 1", [cand]).fetchone()  # noqa: S608
            is not None
        )

    return _exists
