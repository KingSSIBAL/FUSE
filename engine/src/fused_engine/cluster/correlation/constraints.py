"""Leiden CPM component partitioning and hard must-link / cannot-link constraint repair."""

from __future__ import annotations

import logging
import random
from collections import defaultdict, deque
from typing import TYPE_CHECKING

import igraph as ig  # type: ignore[import-untyped]

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

_MIN_CONSTRAINT_WEIGHT = 10_000.0


def _canon_pair(u: str, v: str) -> tuple[str, str]:
    return (u, v) if u <= v else (v, u)


def _normalize_constraints(pairs: Sequence[tuple[str, str]] | None, valid_nodes: set[str]) -> set[tuple[str, str]]:
    if not pairs or not valid_nodes:
        return set()
    out: set[tuple[str, str]] = set()
    for raw_u, raw_v in pairs:
        u, v = str(raw_u), str(raw_v)
        if u != v and u in valid_nodes and v in valid_nodes:
            out.add(_canon_pair(u, v))
    return out


def _leiden_partition(
    nodes: list[str],
    edges: list[tuple[str, str, float]],
    ml_in: set[tuple[str, str]],
    cl_in: set[tuple[str, str]],
    *,
    resolution: float,
    n_iterations: int,
    seed: int,
) -> list[list[str]]:
    idx = {u: i for i, u in enumerate(nodes)}
    edge_map = {(idx[u], idx[v]): w for u, v, w in edges}
    c_weight = _MIN_CONSTRAINT_WEIGHT + sum(abs(w) for _, _, w in edges)
    for u, v in ml_in:
        edge_map[(idx[u], idx[v])] = c_weight
    for u, v in cl_in:
        edge_map[(idx[u], idx[v])] = -c_weight

    if not edge_map:
        return [[u] for u in nodes]

    sorted_keys = sorted(edge_map)
    weights = [edge_map[k] + resolution for k in sorted_keys]
    ig.set_random_number_generator(random.Random(seed))
    g = ig.Graph(n=len(nodes), edges=sorted_keys, directed=False)
    cl = g.community_leiden(objective_function="CPM", weights=weights, resolution=resolution, n_iterations=n_iterations)
    return [sorted(nodes[i] for i in grp) for grp in cl]


def _clusters_conflict(a: set[str], b: set[str], cl_adj: dict[str, set[str]]) -> bool:
    return any(cl_adj.get(u, set()) & b for u in a)


def _enforce_must_links(
    clusters: list[list[str]], ml_in: set[tuple[str, str]], cl_adj: dict[str, set[str]]
) -> list[list[str]]:
    if not ml_in:
        return clusters
    groups = [set(c) for c in clusters]
    for u, v in sorted(ml_in):
        iu = next((i for i, g in enumerate(groups) if u in g), None)
        iv = next((i for i, g in enumerate(groups) if v in g), None)
        if iu is not None and iv is not None and iu != iv and not _clusters_conflict(groups[iu], groups[iv], cl_adj):
            groups[iu].update(groups.pop(iv))
    return [sorted(g) for g in groups]


def _ml_components(ml_in: set[tuple[str, str]]) -> dict[str, int]:
    if not ml_in:
        return {}
    nodes = sorted({x for e in ml_in for x in e})
    idx = {u: i for i, u in enumerate(nodes)}
    g = ig.Graph(n=len(nodes), edges=[(idx[u], idx[v]) for u, v in sorted(ml_in)], directed=False)
    return {nodes[i]: cid for cid, comp in enumerate(g.connected_components()) for i in comp}


def _prefer_side_u(node: str, u: str, v: str, w_adj: dict[str, dict[str, float]], ml_comp: dict[str, int]) -> bool:
    cu, cv, cn = ml_comp.get(u), ml_comp.get(v), ml_comp.get(node)
    if cn is not None and cu != cv:
        if cn == cu:
            return True
        if cn == cv:
            return False
    su_w, sv_w = w_adj.get(node, {}).get(u, 0.0), w_adj.get(node, {}).get(v, 0.0)
    return su_w > sv_w or (su_w == sv_w and node < v)


def _split_conflicting_cluster(
    members: list[str], u: str, v: str, w_adj: dict[str, dict[str, float]], ml_comp: dict[str, int]
) -> tuple[list[str], list[str]]:
    side_u = [u]
    side_v = [v]
    for node in members:
        if node in (u, v):
            continue
        if _prefer_side_u(node, u, v, w_adj, ml_comp):
            side_u.append(node)
        else:
            side_v.append(node)
    return sorted(side_u), sorted(side_v)


def _enforce_cannot_links(
    clusters: list[list[str]], cl_in: set[tuple[str, str]], edges: list[tuple[str, str, float]], ml_comp: dict[str, int]
) -> list[list[str]]:
    if not cl_in:
        return clusters
    w_adj: dict[str, dict[str, float]] = defaultdict(dict)
    for a, b, w in edges:
        w_adj[a][b] = w
        w_adj[b][a] = w

    sorted_cl = sorted(cl_in)
    queue = deque(clusters)
    result: list[list[str]] = []
    while queue:
        grp = queue.popleft()
        mset = set(grp)
        violation = next(((u, v) for u, v in sorted_cl if u in mset and v in mset), None)
        if violation is None:
            result.append(grp)
        else:
            part_a, part_b = _split_conflicting_cluster(grp, violation[0], violation[1], w_adj, ml_comp)
            queue.append(part_a)
            queue.append(part_b)
    return result


def _apply_constraints(
    clusters: list[list[str]],
    ml_in: set[tuple[str, str]],
    cl_in: set[tuple[str, str]],
    edges: list[tuple[str, str, float]],
) -> list[list[str]]:
    cl_adj: dict[str, set[str]] = defaultdict(set)
    for u, v in cl_in:
        cl_adj[u].add(v)
        cl_adj[v].add(u)
    ml_comp = _ml_components(ml_in)
    separated = _enforce_cannot_links(clusters, cl_in, edges, ml_comp)
    return _enforce_must_links(separated, ml_in, cl_adj)


def _partition_single_component(
    members: list[str],
    cc_edges: list[tuple[str, str, float]],
    ml_in: set[tuple[str, str]],
    cl_in: set[tuple[str, str]],
    *,
    resolution: float,
    n_iterations: int,
    max_component_nodes: int,
    max_component_edges: int,
    seed: int,
) -> tuple[list[list[str]], int]:
    if len(members) > max_component_nodes:
        logger.warning(
            "Correlation clustering component (%d nodes) exceeds max_component_nodes=%d; falling back to CC",
            len(members),
            max_component_nodes,
        )
        return _apply_constraints([members], ml_in, cl_in, []), 1
    if len(cc_edges) > max_component_edges:
        logger.warning(
            "Correlation clustering component (%d nodes, %d edges) exceeds max_component_edges=%d; falling back to CC",
            len(members),
            len(cc_edges),
            max_component_edges,
        )
        return _apply_constraints([members], ml_in, cl_in, cc_edges), 1
    sub_clusters = _leiden_partition(
        members, cc_edges, ml_in, cl_in, resolution=resolution, n_iterations=n_iterations, seed=seed
    )
    return _apply_constraints(sub_clusters, ml_in, cl_in, cc_edges), 0
