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
_FIEDLER_LANCZOS_STEPS = 60
_FIEDLER_STURM_BISECT_ITERS = 60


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


def _sturm_count_gt(alphas: Sequence[float], betas: Sequence[float], shift: float) -> int:
    """Count eigenvalues of symmetric tridiagonal T(alphas, betas) strictly greater than shift."""
    count = 0
    d = alphas[0] - shift
    if d > 0.0:
        count += 1
    for i in range(1, len(alphas)):
        denom = d if d != 0.0 else -1e-300
        d = (alphas[i] - shift) - (betas[i - 1] * betas[i - 1]) / denom
        if d > 0.0:
            count += 1
    return count


def _tridiagonal_max_eig(alphas: Sequence[float], betas: Sequence[float]) -> float:
    lo, hi = -1e-9, 2.0 + 1e-9
    for _ in range(_FIEDLER_STURM_BISECT_ITERS):
        mid = 0.5 * (lo + hi)
        if _sturm_count_gt(alphas, betas, mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _orthogonalize_twice(w: list[float], v1: Sequence[float], q_basis: Sequence[Sequence[float]]) -> list[float]:
    for _ in range(2):
        p1 = sum(wi * vi for wi, vi in zip(w, v1, strict=True))
        w = [wi - p1 * vi for wi, vi in zip(w, v1, strict=True)]
        for qj in q_basis:
            pj = sum(wi * qji for wi, qji in zip(w, qj, strict=True))
            w = [wi - pj * qji for wi, qji in zip(w, qj, strict=True)]
    return w


def _initial_lanczos_vec(n: int, v1: Sequence[float], seed: int) -> list[float] | None:
    rng = random.Random(seed)
    x = _orthogonalize_twice([rng.gauss(0.0, 1.0) for _ in range(n)], v1, ())
    norm = math.sqrt(sum(xi * xi for xi in x))
    if norm <= 1e-12:
        basis = [1.0 if i == 0 else 0.0 for i in range(n)]
        x = _orthogonalize_twice(basis, v1, ())
        norm = math.sqrt(sum(xi * xi for xi in x))
        if norm <= 1e-12:
            return None
    return [xi / norm for xi in x]


def _project_out_basis(vec: list[float], v1: Sequence[float], q_basis: Sequence[Sequence[float]]) -> list[float]:
    w = list(vec)
    for _ in range(2):
        p1 = sum(wi * vi for wi, vi in zip(w, v1, strict=True))
        w = [wi - p1 * vi for wi, vi in zip(w, v1, strict=True)]
        for qj in q_basis:
            pj = sum(wi * qji for wi, qji in zip(w, qj, strict=True))
            w = [wi - pj * qji for wi, qji in zip(w, qj, strict=True)]
    return w


def _restart_lanczos_vec(
    n: int, v1: Sequence[float], q_basis: Sequence[Sequence[float]], rng: random.Random
) -> list[float] | None:
    if len(q_basis) >= n - 1:
        return None
    x = _project_out_basis([rng.gauss(0.0, 1.0) for _ in range(n)], v1, q_basis)
    norm = math.sqrt(sum(xi * xi for xi in x))
    if norm > 1e-12:
        return [xi / norm for xi in x]
    for idx in range(n):
        basis = [1.0 if i == idx else 0.0 for i in range(n)]
        x = _project_out_basis(basis, v1, q_basis)
        norm = math.sqrt(sum(xi * xi for xi in x))
        if norm > 1e-12:
            return [xi / norm for xi in x]
    return None


def _normalized_laplacian_fiedler(g: ig.Graph, *, seed: int = 42) -> float:
    n = int(g.vcount())
    deg: list[int] = list(g.degree())
    if n < 2 or any(d == 0 for d in deg) or not bool(g.is_connected()):
        return 0.0
    inv_sqrt_d = [1.0 / math.sqrt(d) for d in deg]
    v1_norm = math.sqrt(sum(deg))
    v1 = [math.sqrt(d) / v1_norm for d in deg]
    q0 = _initial_lanczos_vec(n, v1, seed)
    if q0 is None:
        return 2.0
    rng = random.Random(seed + 1)
    adj: list[list[int]] = g.get_adjlist()
    max_steps = min(_FIEDLER_LANCZOS_STEPS, n - 1)
    q_basis: list[list[float]] = [q0]
    alphas: list[float] = []
    betas: list[float] = []
    for step in range(max_steps):
        qk = q_basis[step]
        scaled = [qi * s for qi, s in zip(qk, inv_sqrt_d, strict=True)]
        w = [qk[i] + inv_sqrt_d[i] * sum(scaled[j] for j in adj[i]) for i in range(n)]
        if step > 0 and betas[-1] > 0.0:
            b_prev, q_prev = betas[-1], q_basis[step - 1]
            w = [wi - b_prev * qi for wi, qi in zip(w, q_prev, strict=True)]
        alpha_k = sum(qi * wi for qi, wi in zip(qk, w, strict=True))
        alphas.append(alpha_k)
        w = [wi - alpha_k * qi for wi, qi in zip(w, qk, strict=True)]
        w = _orthogonalize_twice(w, v1, q_basis)
        beta_k = math.sqrt(sum(wi * wi for wi in w))
        if step + 1 >= max_steps:
            break
        if beta_k <= 1e-12:
            q_next = _restart_lanczos_vec(n, v1, q_basis, rng)
            if q_next is None:
                break
            betas.append(0.0)
            q_basis.append(q_next)
            continue
        betas.append(beta_k)
        q_basis.append([wi / beta_k for wi in w])
    mu_max = _tridiagonal_max_eig(alphas, betas)
    return max(0.0, min(2.0, 2.0 - mu_max))


def _bipartite_density(g: ig.Graph) -> float | None:
    is_bip, types = g.is_bipartite(return_types=True)
    if not is_bip or not types:
        return None
    n1 = sum(1 for t in types if t)
    n0 = len(types) - n1
    return (float(g.ecount()) / float(n0 * n1)) if (n0 > 0 and n1 > 0) else 0.0


def _bipartite_c4_surviving_edges(g: ig.Graph) -> list[tuple[int, int]]:
    adj = [set(nbrs) for nbrs in g.get_adjlist()]
    surviving: list[tuple[int, int]] = []
    for u, v in g.get_edgelist():
        nu_other = adj[u] - {v}
        if any(adj[w] & nu_other for w in adj[v] if w != u):
            surviving.append((u, v))
    return surviving


def _check_bipartite_hairball(g: ig.Graph, bip_dens: float, n: int, m: int, seed: int) -> bool:
    if bip_dens >= _BIPARTITE_MIN_DENSITY:
        return False
    c4_edges = _bipartite_c4_surviving_edges(g)
    if len(c4_edges) < m and not bool(ig.Graph(n=n, edges=c4_edges, directed=False).is_connected()):
        return True
    return _normalized_laplacian_fiedler(g, seed=seed) < _FIEDLER_HAIRBALL_THRESHOLD


def detect_hairball_ktruss_cascade(
    g: ig.Graph, *, max_vertices: int = _MAX_KTRUSS_NODES, max_edges: int = _MAX_KTRUSS_EDGES, seed: int = 42
) -> bool:
    """Detect hairball clusters via gated k-truss bridge peeling with Fiedler fallback."""
    _validate_graph_caps(max_vertices, max_edges)
    _validate_simple_undirected_graph(g)
    n, m = int(g.vcount()), int(g.ecount())
    if n > max_vertices or m > max_edges:
        return True
    if n < 4:
        return False
    if m == 0 or not bool(g.is_connected()):
        return True
    if g.bridges():
        return True
    if (bip_dens := _bipartite_density(g)) is not None:
        return _check_bipartite_hairball(g, bip_dens, n, m, seed)
    truss = compute_edge_trussness(g.get_edgelist(), n, max_vertices=max_vertices, max_edges=max_edges)
    surviving = [e for e, k in truss.items() if k > 2]
    if len(surviving) < len(truss) and not bool(ig.Graph(n=n, edges=surviving, directed=False).is_connected()):
        return True
    return _normalized_laplacian_fiedler(g, seed=seed) < _FIEDLER_HAIRBALL_THRESHOLD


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
    seed: int = 42,
) -> tuple[bool, float]:
    """Compute (is_ktruss_hairball, maxst_bottleneck_confidence) for one cluster with safe vertex/edge caps."""
    _validate_graph_caps(max_vertices, max_edges)
    if n_nodes <= 1:
        return False, 1.0
    if n_nodes > max_vertices or len(weighted_edges) > max_edges:
        return True, 0.0
    best = _dedup_prob_edges(weighted_edges)
    if not best:
        return n_nodes >= 4, 0.0
    nodes = sorted({x for e in best for x in e})
    total_n = max(n_nodes, len(nodes))
    if total_n > max_vertices:
        return True, 0.0
    idx = {u: i for i, u in enumerate(nodes)}
    ordered = sorted(best.items())
    g = ig.Graph(n=total_n, edges=[(idx[u], idx[v]) for (u, v), _ in ordered], directed=False)
    is_hb = detect_hairball_ktruss_cascade(g, max_vertices=max_vertices, max_edges=max_edges, seed=seed)
    conf = compute_maxst_bottleneck_confidence(g, [p for _, p in ordered])
    return is_hb, round(conf, 4)
