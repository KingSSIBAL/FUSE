"""Leiden CPM component partitioning and hard must-link / cannot-link constraint repair."""

from __future__ import annotations

import logging
import random
import threading
from collections import defaultdict, deque
from typing import TYPE_CHECKING

import igraph as ig  # type: ignore[import-untyped]

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

_MIN_CONSTRAINT_WEIGHT = 10_000.0
_IG_RNG_LOCK = threading.Lock()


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


def _signed_cpm_objective(membership: list[int], adj: list[list[tuple[int, float]]], resolution: float) -> float:
    sizes: dict[int, int] = defaultdict(int)
    for c in membership:
        sizes[c] += 1
    in_sum = 0.0
    for u, nbrs in enumerate(adj):
        cu = membership[u]
        for v, sw in nbrs:
            if u < v and membership[v] == cu:
                in_sum += sw
    pair_pen = sum(sz * (sz - 1) // 2 for sz in sizes.values())
    return in_sum - resolution * float(pair_pen)


def _best_node_move(
    u: int,
    membership: list[int],
    sizes: dict[int, int],
    adj: list[list[tuple[int, float]]],
    resolution: float,
    next_cid: int,
) -> tuple[int, int]:
    cu = membership[u]
    w_by_c: dict[int, float] = defaultdict(float)
    for v, sw in adj[u]:
        w_by_c[membership[v]] += sw
    cur_gain = w_by_c.get(cu, 0.0) - resolution * float(sizes[cu] - 1)
    best_c, best_delta = cu, 0.0
    for c, w_sum in w_by_c.items():
        if c != cu and (delta := (w_sum - resolution * float(sizes[c])) - cur_gain) > best_delta + 1e-12:
            best_c, best_delta = c, delta
    if -cur_gain > best_delta + 1e-12 and sizes[cu] > 1:
        return next_cid, next_cid + 1
    return best_c, next_cid


def _refine_signed_moves(
    membership: list[int], adj: list[list[tuple[int, float]]], resolution: float, max_passes: int
) -> list[int]:
    n = len(membership)
    sizes: dict[int, int] = defaultdict(int)
    for c in membership:
        sizes[c] += 1
    next_cid = max(membership, default=-1) + 1
    for _ in range(max_passes):
        moved = False
        for u in range(n):
            cu = membership[u]
            best_c, next_cid = _best_node_move(u, membership, sizes, adj, resolution, next_cid)
            if best_c != cu:
                sizes[cu] -= 1
                if sizes[cu] == 0:
                    del sizes[cu]
                sizes[best_c] += 1
                membership[u] = best_c
                moved = True
        if not moved:
            break
    return membership


def _best_cluster_merge(
    membership: list[int], groups: dict[int, list[int]], adj: list[list[tuple[int, float]]], resolution: float
) -> tuple[int, int] | None:
    cross: dict[tuple[int, int], float] = defaultdict(float)
    for u, nbrs in enumerate(adj):
        cu = membership[u]
        for v, sw in nbrs:
            cv = membership[v]
            if cu < cv:
                cross[(cu, cv)] += sw
    best_pair: tuple[int, int] | None = None
    best_delta = 1e-12
    for (c1, c2), w_sum in cross.items():
        delta = w_sum - resolution * float(len(groups[c1]) * len(groups[c2]))
        if delta > best_delta:
            best_delta, best_pair = delta, (c1, c2)
    return best_pair


def _refine_signed_merges(membership: list[int], adj: list[list[tuple[int, float]]], resolution: float) -> list[int]:
    groups: dict[int, list[int]] = defaultdict(list)
    for u, c in enumerate(membership):
        groups[c].append(u)
    while (best_pair := _best_cluster_merge(membership, groups, adj, resolution)) is not None:
        c1, c2 = best_pair
        for u in groups.pop(c2):
            membership[u] = c1
            groups[c1].append(u)
    return membership


def _split_positive_disconnected(membership: list[int], pos_adj: list[list[int]]) -> list[list[int]]:
    by_c: dict[int, list[int]] = defaultdict(list)
    for u, c in enumerate(membership):
        by_c[c].append(u)
    out: list[list[int]] = []
    for members in by_c.values():
        mset = set(members)
        visited: set[int] = set()
        for start in members:
            if start in visited:
                continue
            comp: list[int] = []
            q: deque[int] = deque([start])
            visited.add(start)
            while q:
                cur = q.popleft()
                comp.append(cur)
                for nb in pos_adj[cur]:
                    if nb in mset and nb not in visited:
                        visited.add(nb)
                        q.append(nb)
            out.append(comp)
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
    n = len(nodes)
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
    pos_keys = [k for k in sorted_keys if edge_map[k] + resolution > 0.0]
    if not pos_keys:
        return [[u] for u in nodes]

    pos_weights = [edge_map[k] + resolution for k in pos_keys]
    with _IG_RNG_LOCK:
        ig.set_random_number_generator(random.Random(seed))
        try:
            g = ig.Graph(n=n, edges=pos_keys, directed=False)
            cl = g.community_leiden(
                objective_function="CPM", weights=pos_weights, resolution=resolution, n_iterations=n_iterations
            )
        finally:
            ig.set_random_number_generator(random)
    if len(pos_keys) == len(sorted_keys):
        return [sorted(nodes[i] for i in grp) for grp in cl]

    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    pos_adj: list[list[int]] = [[] for _ in range(n)]
    for ui, vi in sorted_keys:
        sw = edge_map[(ui, vi)] + resolution
        adj[ui].append((vi, sw))
        adj[vi].append((ui, sw))
        if edge_map[(ui, vi)] > 0.0:
            pos_adj[ui].append(vi)
            pos_adj[vi].append(ui)
    passes = max(2, n_iterations)
    cand1 = _refine_signed_merges(_refine_signed_moves(list(cl.membership), adj, resolution, passes), adj, resolution)
    cand2 = _refine_signed_merges(_refine_signed_moves(list(range(n)), adj, resolution, passes), adj, resolution)
    best_mem = (
        cand1
        if _signed_cpm_objective(cand1, adj, resolution) >= _signed_cpm_objective(cand2, adj, resolution)
        else cand2
    )
    return [sorted(nodes[i] for i in grp) for grp in _split_positive_disconnected(best_mem, pos_adj)]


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


def _consistent_ml_components(
    ml_in: set[tuple[str, str]], cl_in: set[tuple[str, str]]
) -> tuple[dict[str, int], dict[int, set[str]]]:
    if not ml_in:
        return {}, {}
    nodes = sorted({x for e in ml_in for x in e})
    idx = {u: i for i, u in enumerate(nodes)}
    g = ig.Graph(n=len(nodes), edges=[(idx[u], idx[v]) for u, v in sorted(ml_in)], directed=False)
    ok_comp: dict[str, int] = {}
    ok_groups: dict[int, set[str]] = {}
    for cid, comp in enumerate(g.connected_components()):
        members = {nodes[i] for i in comp}
        if any(u in members and v in members for u, v in cl_in):
            continue
        ok_groups[cid] = members
        for m in members:
            ok_comp[m] = cid
    return ok_comp, ok_groups


def _gather_consistent_ml_components(clusters: list[list[str]], ok_groups: dict[int, set[str]]) -> list[list[str]]:
    if not ok_groups:
        return clusters
    groups = [set(c) for c in clusters]
    for cid in sorted(ok_groups):
        comp = ok_groups[cid]
        present = [i for i, g in enumerate(groups) if g & comp]
        if len(present) <= 1:
            continue
        target = min(present, key=lambda i: (-len(groups[i] & comp), min(groups[i])))
        for i in present:
            if i != target:
                groups[i] -= comp
        groups[target].update(comp)
    return [sorted(g) for g in groups if g]


def _block_side_weight(block: list[str], side: list[str], w_adj: dict[str, dict[str, float]]) -> float:
    return sum(w_adj.get(x, {}).get(y, 0.0) for x in block for y in side)


def _split_conflicting_cluster(
    members: list[str], u: str, v: str, w_adj: dict[str, dict[str, float]], ok_ml_comp: dict[str, int]
) -> tuple[list[str], list[str]]:
    cu, cv = ok_ml_comp.get(u), ok_ml_comp.get(v)
    side_u = [u]
    side_v = [v]
    blocks_by_cid: dict[int, list[str]] = {}
    free_blocks: list[list[str]] = []
    for node in members:
        if node in (u, v):
            continue
        cn = ok_ml_comp.get(node)
        if cn is not None and cu is not None and cn == cu:
            side_u.append(node)
        elif cn is not None and cv is not None and cn == cv:
            side_v.append(node)
        elif cn is not None:
            blocks_by_cid.setdefault(cn, []).append(node)
        else:
            free_blocks.append([node])
    seed_u = list(side_u)
    seed_v = list(side_v)
    atomic_blocks = [sorted(b) for _, b in sorted(blocks_by_cid.items())] + free_blocks
    for block in atomic_blocks:
        su_w = _block_side_weight(block, seed_u, w_adj)
        sv_w = _block_side_weight(block, seed_v, w_adj)
        if su_w > sv_w or (su_w == sv_w and block[0] < v):
            side_u.extend(block)
        else:
            side_v.extend(block)
    return sorted(side_u), sorted(side_v)


def _enforce_cannot_links(
    clusters: list[list[str]],
    cl_in: set[tuple[str, str]],
    edges: list[tuple[str, str, float]],
    ok_ml_comp: dict[str, int],
) -> list[list[str]]:
    sorted_cl = sorted((u, v) for u, v in cl_in if u != v)
    if not sorted_cl:
        return clusters
    w_adj: dict[str, dict[str, float]] = defaultdict(dict)
    for a, b, w in edges:
        w_adj[a][b] = w
        w_adj[b][a] = w

    queue = deque(clusters)
    result: list[list[str]] = []
    while queue:
        grp = queue.popleft()
        mset = set(grp)
        violation = next(((u, v) for u, v in sorted_cl if u in mset and v in mset), None)
        if violation is None:
            result.append(grp)
        else:
            part_a, part_b = _split_conflicting_cluster(grp, violation[0], violation[1], w_adj, ok_ml_comp)
            queue.append(part_a)
            queue.append(part_b)
    return result


def _apply_constraints(
    clusters: list[list[str]],
    ml_in: set[tuple[str, str]],
    cl_in: set[tuple[str, str]],
    edges: list[tuple[str, str, float]],
) -> list[list[str]]:
    cl_clean = {(u, v) for u, v in cl_in if u != v}
    ml_clean = {(u, v) for u, v in ml_in if u != v}
    cl_adj: dict[str, set[str]] = defaultdict(set)
    for u, v in cl_clean:
        cl_adj[u].add(v)
        cl_adj[v].add(u)
    ok_ml_comp, ok_ml_groups = _consistent_ml_components(ml_clean, cl_clean)
    gathered = _gather_consistent_ml_components(clusters, ok_ml_groups)
    separated = _enforce_cannot_links(gathered, cl_clean, edges, ok_ml_comp)
    return _enforce_must_links(separated, ml_clean, cl_adj)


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
        return _apply_constraints([members], ml_in, cl_in, cc_edges), 1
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
