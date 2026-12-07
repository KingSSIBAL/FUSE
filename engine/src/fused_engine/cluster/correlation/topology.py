"""Cluster topology diagnostics: k-truss hairball cascade, Fiedler value, and MaxST bottleneck confidence."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import TYPE_CHECKING

import igraph as ig  # type: ignore[import-untyped]

from .constraints import _canon_pair
from .leiden import _DEFAULT_MAX_EDGES, _DEFAULT_MAX_NODES

if TYPE_CHECKING:
    from collections.abc import Sequence

_MAX_KTRUSS_NODES = 2_000
_MAX_KTRUSS_EDGES = 20_000
MAX_KTRUSS_NODES = _MAX_KTRUSS_NODES
MAX_KTRUSS_EDGES = _MAX_KTRUSS_EDGES
_BIPARTITE_MIN_DENSITY = 0.75
_FIEDLER_HAIRBALL_THRESHOLD = 0.25
_FIEDLER_MAX_ITER = 120
_FIEDLER_TOL = 1e-6


def _validate_graph_caps(max_vertices: int, max_edges: int) -> None:
    if isinstance(max_vertices, bool) or isinstance(max_edges, bool) or max_vertices < 1 or max_edges < 1:
        raise ValueError("max_vertices and max_edges must be integers >= 1")


def _validate_simple_undirected_graph(g: ig.Graph) -> None:
    if bool(g.is_directed()):
        raise ValueError("Graph must be undirected")
    if any(g.is_loop()):
        raise ValueError("Graph must not contain self-loops")
    if bool(g.has_multiple()):
        raise ValueError("Graph must not contain multiple edges")


def _canon_int_edge(u: int, v: int) -> tuple[int, int]:
    return (u, v) if u < v else (v, u)


def _edge_triangle_support(adj: dict[int, set[int]], u: int, v: int) -> int:
    nu, nv = adj[u], adj[v]
    small, large = (nu, nv) if len(nu) <= len(nv) else (nv, nu)
    return sum(1 for w in small if w in large)


def _build_truss_state(
    edges: Sequence[tuple[int, int]], n_vertices: int
) -> tuple[dict[int, set[int]], dict[tuple[int, int], int]]:
    adj: dict[int, set[int]] = defaultdict(set)
    for u, v in edges:
        if isinstance(u, bool) or isinstance(v, bool):
            raise ValueError("Edge endpoints must be integers")
        if u != v and 0 <= u < n_vertices and 0 <= v < n_vertices:
            adj[u].add(v)
            adj[v].add(u)
    sup = {(u, v): _edge_triangle_support(adj, u, v) for u, nu in adj.items() for v in nu if u < v}
    return adj, sup


def _peel_edge_triangles(
    u: int,
    v: int,
    b: int,
    adj: dict[int, set[int]],
    sup: dict[tuple[int, int], int],
    buckets: list[set[tuple[int, int]]],
) -> None:
    adj[u].discard(v)
    adj[v].discard(u)
    small, large = (adj[u], adj[v]) if len(adj[u]) <= len(adj[v]) else (adj[v], adj[u])
    for w in small:
        if w not in large:
            continue
        for e_adj in (_canon_int_edge(u, w), _canon_int_edge(v, w)):
            cur = sup[e_adj]
            if cur > b:
                buckets[cur].discard(e_adj)
                sup[e_adj] = cur - 1
                buckets[cur - 1].add(e_adj)


def compute_edge_trussness(
    edges: Sequence[tuple[int, int]],
    n_vertices: int,
    *,
    max_vertices: int = _DEFAULT_MAX_NODES,
    max_edges: int = _DEFAULT_MAX_EDGES,
) -> dict[tuple[int, int], int]:
    """Compute exact edge trussness via Wang-Cheng O(|E|^1.5) triangle-support bucket peeling."""
    _validate_graph_caps(max_vertices, max_edges)
    if isinstance(n_vertices, bool):
        raise ValueError("n_vertices must be an integer")
    if n_vertices > max_vertices or len(edges) > max_edges:
        raise ValueError(
            f"Graph ({n_vertices} vertices, {len(edges)} edges) exceeds trussness cap ({max_vertices}, {max_edges})"
        )
    if n_vertices < 2 or not edges:
        return {}
    adj, sup = _build_truss_state(edges, n_vertices)
    if not sup:
        return {}
    buckets: list[set[tuple[int, int]]] = [set() for _ in range(max(sup.values()) + 1)]
    for e, s in sup.items():
        buckets[s].add(e)
    truss: dict[tuple[int, int], int] = {}
    for b, bucket in enumerate(buckets):
        k = b + 2
        while bucket:
            u, v = bucket.pop()
            truss[(u, v)] = k
            _peel_edge_triangles(u, v, b, adj, sup, buckets)
    return truss


def _normalized_laplacian_fiedler(g: ig.Graph) -> float:
    n = int(g.vcount())
    deg: list[int] = list(g.degree())
    if n < 2 or any(d == 0 for d in deg):
        return 0.0
    inv_sqrt_d = [1.0 / math.sqrt(d) for d in deg]
    v1_norm = math.sqrt(sum(deg))
    v1 = [math.sqrt(d) / v1_norm for d in deg]
    adj: list[list[int]] = g.get_adjlist()
    rng = random.Random(42)
    x = [rng.gauss(0.0, 1.0) for _ in range(n)]
    prev_mu = -1.0
    for _ in range(_FIEDLER_MAX_ITER):
        proj = sum(xi * vi for xi, vi in zip(x, v1, strict=True))
        x = [xi - proj * vi for xi, vi in zip(x, v1, strict=True)]
        norm = math.sqrt(sum(xi * xi for xi in x))
        if norm <= 1e-12:
            return 2.0
        x = [xi / norm for xi in x]
        scaled = [xi * s for xi, s in zip(x, inv_sqrt_d, strict=True)]
        y = [x[i] + inv_sqrt_d[i] * sum(scaled[j] for j in adj[i]) for i in range(n)]
        mu = sum(xi * yi for xi, yi in zip(x, y, strict=True))
        if abs(mu - prev_mu) < _FIEDLER_TOL:
            return max(0.0, 2.0 - mu)
        prev_mu = mu
        x = y
    return max(0.0, 2.0 - prev_mu)


def _bipartite_density(g: ig.Graph) -> float | None:
    is_bip, types = g.is_bipartite(return_types=True)
    if not is_bip or not types:
        return None
    n1 = sum(1 for t in types if t)
    n0 = len(types) - n1
    return (float(g.ecount()) / float(n0 * n1)) if (n0 > 0 and n1 > 0) else 0.0


def detect_hairball_ktruss_cascade(
    g: ig.Graph, *, max_vertices: int = _MAX_KTRUSS_NODES, max_edges: int = _MAX_KTRUSS_EDGES
) -> bool:
    """Detect hairball clusters via gated k-truss bridge peeling with Fiedler fallback."""
    _validate_graph_caps(max_vertices, max_edges)
    _validate_simple_undirected_graph(g)
    n, m = int(g.vcount()), int(g.ecount())
    if n > max_vertices or m > max_edges:
        return True
    if n < 4 or m == 0:
        return False
    bridges: list[int] = list(g.bridges())
    if bridges:
        return True
    if (
        bool(g.is_connected())
        and (bip_dens := _bipartite_density(g)) is not None
        and bip_dens >= _BIPARTITE_MIN_DENSITY
    ):
        return False
    truss = compute_edge_trussness(g.get_edgelist(), n, max_vertices=max_vertices, max_edges=max_edges)
    surviving = [e for e, k in truss.items() if k > 2]
    if len(surviving) < len(truss) and not bool(ig.Graph(n=n, edges=surviving, directed=False).is_connected()):
        return True
    return _normalized_laplacian_fiedler(g) < _FIEDLER_HAIRBALL_THRESHOLD


def _clean_edge_probs(edge_probs: Sequence[float], m: int) -> list[float]:
    if len(edge_probs) != m:
        raise ValueError(f"edge_probs length ({len(edge_probs)}) must match g.ecount() ({m})")
    probs: list[float] = []
    for raw_p in edge_probs:
        if isinstance(raw_p, bool) or not isinstance(raw_p, (int, float)):
            raise ValueError("edge_probs must contain finite probabilities in [0, 1]")
        p = float(raw_p)
        if not math.isfinite(p) or not (0.0 <= p <= 1.0):
            raise ValueError("edge_probs must contain finite probabilities in [0, 1]")
        probs.append(p)
    return probs


def compute_maxst_bottleneck_confidence(g: ig.Graph, edge_probs: Sequence[float]) -> float:
    """Compute minimum edge probability along the Maximum Spanning Tree."""
    _validate_simple_undirected_graph(g)
    n = int(g.vcount())
    m = int(g.ecount())
    probs = _clean_edge_probs(edge_probs, m)
    if n <= 1:
        return 1.0
    if m == 0 or not bool(g.is_connected()):
        return 0.0
    mst_edge_ids: list[int] = list(g.spanning_tree(weights=[-p for p in probs], return_tree=False))
    return min(probs[eid] for eid in mst_edge_ids)


def _dedup_prob_edges(weighted_edges: Sequence[tuple[str, str, float]]) -> dict[tuple[str, str], float]:
    best: dict[tuple[str, str], float] = {}
    for u, v, raw_p in weighted_edges:
        if u == v:
            continue
        key = _canon_pair(u, v)
        p = min(1.0, max(0.0, float(raw_p))) if math.isfinite(float(raw_p)) else 0.0
        if key not in best or p > best[key]:
            best[key] = p
    return best


def compute_cluster_topology_diagnostics(
    n_nodes: int,
    weighted_edges: Sequence[tuple[str, str, float]],
    *,
    max_vertices: int = _MAX_KTRUSS_NODES,
    max_edges: int = _MAX_KTRUSS_EDGES,
) -> tuple[bool, float]:
    """Compute (is_ktruss_hairball, maxst_bottleneck_confidence) for one cluster with safe vertex/edge caps."""
    _validate_graph_caps(max_vertices, max_edges)
    if n_nodes <= 1:
        return False, 1.0
    if n_nodes > max_vertices or len(weighted_edges) > max_edges:
        return True, 0.0
    best = _dedup_prob_edges(weighted_edges)
    if not best:
        return False, 0.0
    nodes = sorted({x for e in best for x in e})
    total_n = max(n_nodes, len(nodes))
    if total_n > max_vertices:
        return True, 0.0
    idx = {u: i for i, u in enumerate(nodes)}
    ordered = sorted(best.items())
    g = ig.Graph(n=total_n, edges=[(idx[u], idx[v]) for (u, v), _ in ordered], directed=False)
    is_hb = detect_hairball_ktruss_cascade(g, max_vertices=max_vertices, max_edges=max_edges)
    conf = compute_maxst_bottleneck_confidence(g, [p for _, p in ordered])
    return is_hb, round(conf, 4)
