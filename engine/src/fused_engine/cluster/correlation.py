"""Signed Bayesian log-odds correlation clustering via igraph Leiden CPM."""

from __future__ import annotations

import logging
import math
import random
from collections import defaultdict
from itertools import groupby
from typing import TYPE_CHECKING

import igraph as ig  # type: ignore[import-untyped]
import pyarrow as pa

from fused_engine import sqlutil as su

if TYPE_CHECKING:
    from collections.abc import Sequence

    import duckdb

logger = logging.getLogger(__name__)

__all__ = ["cluster_correlation_leiden", "compute_edge_trussness", "compute_maxst_bottleneck_confidence", "detect_hairball_ktruss_cascade"]

_DEFAULT_RESOLUTION = 0.25
_DEFAULT_ITERATIONS = 5
_DEFAULT_MAX_NODES = 50_000
_DEFAULT_MAX_EDGES = 500_000
_MIN_CONSTRAINT_WEIGHT = 10_000.0


def _canon_pair(u: str, v: str) -> tuple[str, str]:
    return (u, v) if u <= v else (v, u)


def _normalize_constraints(pairs: Sequence[tuple[str, str]] | None, valid_nodes: set[str]) -> set[tuple[str, str]]:
    if not pairs:
        return set()
    out: set[tuple[str, str]] = set()
    for raw_u, raw_v in pairs:
        u, v = str(raw_u), str(raw_v)
        if u != v and u in valid_nodes and v in valid_nodes:
            out.add(_canon_pair(u, v))
    return out


def _detect_multisource(con: duckdb.DuckDBPyConnection, nt_q: str, et_q: str) -> bool:
    n_cols = {str(r[0]).lower() for r in con.execute(f"DESCRIBE {nt_q}").fetchall()}
    e_cols = {str(r[0]).lower() for r in con.execute(f"DESCRIBE {et_q}").fetchall()}
    return "source_dataset" in n_cols and "source_dataset_l" in e_cols and "source_dataset_r" in e_cols


def _node_key_sql(uid_col: str, src_col: str | None) -> str:
    if src_col is None:
        return f"CAST({uid_col} AS VARCHAR)"
    return f"(LOWER(TRIM(CAST({src_col} AS VARCHAR))) || ':' || CAST({uid_col} AS VARCHAR))"


def _build_dedup_edges(con: duckdb.DuckDBPyConnection, et_q: str, *, has_src: bool) -> None:
    ul = _node_key_sql("unique_id_l", "source_dataset_l" if has_src else None)
    ur = _node_key_sql("unique_id_r", "source_dataset_r" if has_src else None)
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE _fused_corr_edges AS "
        f"SELECT LEAST({ul}, {ur}) AS u, GREATEST({ul}, {ur}) AS v, "
        f"MAX(CASE WHEN match_weight IS NOT NULL AND isfinite(match_weight) THEN match_weight ELSE 0.0 END)::DOUBLE AS w "
        f"FROM {et_q} WHERE {ul} IS NOT NULL AND {ur} IS NOT NULL AND {ul} != {ur} "
        f"GROUP BY 1, 2"
    )


def _positive_components(pos_edges: list[tuple[str, str]], ml_pairs: set[tuple[str, str]], cl_pairs: set[tuple[str, str]]) -> list[list[str]]:
    merged_edges: set[tuple[str, str]] = {_canon_pair(u, v) for u, v in pos_edges}
    merged_edges.update(ml_pairs)
    merged_edges.difference_update(cl_pairs)
    if not merged_edges:
        return []
    nodes = sorted({x for e in merged_edges for x in e})
    idx = {u: i for i, u in enumerate(nodes)}
    idx_edges = sorted((idx[u], idx[v]) for u, v in merged_edges)
    g = ig.Graph(n=len(nodes), edges=idx_edges, directed=False)
    comps = [sorted(nodes[i] for i in comp) for comp in g.connected_components()]
    comps.sort(key=lambda c: c[0])
    return comps


def _leiden_partition(nodes: list[str], edges: list[tuple[str, str, float]], ml_in: set[tuple[str, str]], cl_in: set[tuple[str, str]], *, resolution: float, n_iterations: int, seed: int) -> list[list[str]]:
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


def _enforce_must_links(clusters: list[list[str]], ml_in: set[tuple[str, str]], cl_adj: dict[str, set[str]]) -> list[list[str]]:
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


def _split_conflicting_cluster(members: list[str], u: str, v: str, w_adj: dict[str, dict[str, float]], ml_comp: dict[str, int]) -> tuple[list[str], list[str]]:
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


def _enforce_cannot_links(clusters: list[list[str]], cl_in: set[tuple[str, str]], edges: list[tuple[str, str, float]], ml_comp: dict[str, int]) -> list[list[str]]:
    if not cl_in:
        return clusters
    w_adj: dict[str, dict[str, float]] = defaultdict(dict)
    for a, b, w in edges:
        w_adj[a][b] = w
        w_adj[b][a] = w

    queue = list(clusters)
    result: list[list[str]] = []
    while queue:
        grp = queue.pop(0)
        mset = set(grp)
        violation = next(((u, v) for u, v in sorted(cl_in) if u in mset and v in mset), None)
        if violation is None:
            result.append(grp)
        else:
            part_a, part_b = _split_conflicting_cluster(grp, violation[0], violation[1], w_adj, ml_comp)
            queue.append(part_a)
            queue.append(part_b)
    return result


def _apply_constraints(clusters: list[list[str]], ml_in: set[tuple[str, str]], cl_in: set[tuple[str, str]], edges: list[tuple[str, str, float]]) -> list[list[str]]:
    cl_adj: dict[str, set[str]] = defaultdict(set)
    for u, v in cl_in:
        cl_adj[u].add(v)
        cl_adj[v].add(u)
    ml_comp = _ml_components(ml_in)
    separated = _enforce_cannot_links(clusters, cl_in, edges, ml_comp)
    return _enforce_must_links(separated, ml_in, cl_adj)


def _fetch_component_edges(con: duckdb.DuckDBPyConnection, eligible_comps: dict[int, list[str]]) -> dict[int, list[tuple[str, str, float]]]:
    if not eligible_comps:
        return {}
    uids: list[str] = []
    cids: list[int] = []
    for cid, members in eligible_comps.items():
        uids.extend(members)
        cids.extend([cid] * len(members))

    raw_con = getattr(con, "_raw", con)
    raw_con.register("_fused_corr_elig", pa.table({"uid": pa.array(uids, type=pa.string()), "cc_id": pa.array(cids, type=pa.int32())}))
    try:
        rows = con.execute("SELECT c1.cc_id, e.u, e.v, e.w FROM _fused_corr_edges e JOIN _fused_corr_elig c1 ON e.u = c1.uid JOIN _fused_corr_elig c2 ON e.v = c2.uid AND c1.cc_id = c2.cc_id ORDER BY c1.cc_id, e.u, e.v").fetchall()
    finally:
        raw_con.unregister("_fused_corr_elig")

    out: dict[int, list[tuple[str, str, float]]] = {}
    for cc_id, grp in groupby(rows, key=lambda r: int(r[0])):
        out[cc_id] = [(str(r[1]), str(r[2]), float(r[3])) for r in grp]
    return out


def _constraints_in_component(members: list[str], pairs: set[tuple[str, str]]) -> set[tuple[str, str]]:
    if not pairs:
        return set()
    mset = set(members)
    return {(u, v) for u, v in pairs if u in mset and v in mset}


def _partition_single_component(
    members: list[str], cc_edges: list[tuple[str, str, float]], ml_in: set[tuple[str, str]], cl_in: set[tuple[str, str]], *, resolution: float, n_iterations: int, max_component_edges: int, seed: int
) -> list[list[str]]:
    if len(cc_edges) > max_component_edges:
        logger.warning("Correlation clustering component (%d nodes, %d edges) exceeds max_component_edges=%d; falling back to CC", len(members), len(cc_edges), max_component_edges)
        sub_clusters = [members]
    else:
        sub_clusters = _leiden_partition(members, cc_edges, ml_in, cl_in, resolution=resolution, n_iterations=n_iterations, seed=seed)
    return _apply_constraints(sub_clusters, ml_in, cl_in, cc_edges)


def _materialize_output(con: duckdb.DuckDBPyConnection, *, nt_q: str, output_table: str, has_src: bool, active_uids: list[str], active_cids: list[str]) -> None:
    out_q = su.escape_identifier(output_table)
    node_key = _node_key_sql("n.unique_id", "n.source_dataset" if has_src else None)
    src_col = ", n.source_dataset" if has_src else ""
    su.drop_rel(con, output_table)
    if not active_uids:
        con.execute(f"CREATE OR REPLACE TABLE {out_q} AS SELECT CAST({node_key} AS VARCHAR) AS cluster_id, n.unique_id{src_col} FROM {nt_q} n")
        return

    raw_con = getattr(con, "_raw", con)
    raw_con.register("_fused_corr_active", pa.table({"node_key": pa.array(active_uids, type=pa.string()), "cluster_id": pa.array(active_cids, type=pa.string())}))
    try:
        con.execute(f"CREATE OR REPLACE TABLE {out_q} AS SELECT COALESCE(a.cluster_id, CAST({node_key} AS VARCHAR)) AS cluster_id, n.unique_id{src_col} FROM {nt_q} n LEFT JOIN _fused_corr_active a ON {node_key} = a.node_key")
    finally:
        raw_con.unregister("_fused_corr_active")


def _validate_params(threshold_match_weight: float, resolution: float, n_iterations: int, max_component_nodes: int, max_component_edges: int) -> None:
    if not math.isfinite(threshold_match_weight):
        raise ValueError(f"threshold_match_weight must be finite, got {threshold_match_weight!r}")
    if not math.isfinite(resolution) or resolution < 0.0:
        raise ValueError(f"resolution must be finite and >= 0.0, got {resolution!r}")
    if n_iterations < 1:
        raise ValueError(f"n_iterations must be >= 1, got {n_iterations!r}")
    if max_component_nodes < 1 or max_component_edges < 1:
        raise ValueError("max_component_nodes and max_component_edges must be >= 1")


def _partition_all_components(
    con: duckdb.DuckDBPyConnection,
    comps: list[list[str]],
    ml_pairs: set[tuple[str, str]],
    cl_pairs: set[tuple[str, str]],
    *,
    threshold_match_weight: float,
    resolution: float,
    n_iterations: int,
    max_component_nodes: int,
    max_component_edges: int,
    seed: int,
) -> tuple[list[str], list[str]]:
    out_uids: list[str] = []
    out_cids: list[str] = []
    eligible: dict[int, list[str]] = {}

    for cc_id, members in enumerate(comps):
        cl_in = _constraints_in_component(members, cl_pairs)
        if len(members) <= 2 and threshold_match_weight >= 0.0 and not cl_in:
            cid = members[0]
            out_uids.extend(members)
            out_cids.extend([cid] * len(members))
        elif len(members) > max_component_nodes:
            logger.warning("Correlation clustering component (%d nodes) exceeds max_component_nodes=%d; falling back to CC", len(members), max_component_nodes)
            ml_in = _constraints_in_component(members, ml_pairs)
            for grp in _apply_constraints([members], ml_in, cl_in, []):
                out_uids.extend(grp)
                out_cids.extend([grp[0]] * len(grp))
        else:
            eligible[cc_id] = members

    edges_by_cc = _fetch_component_edges(con, eligible)
    for cc_id, members in eligible.items():
        sub_clusters = _partition_single_component(
            members,
            edges_by_cc.get(cc_id, []),
            _constraints_in_component(members, ml_pairs),
            _constraints_in_component(members, cl_pairs),
            resolution=resolution,
            n_iterations=n_iterations,
            max_component_edges=max_component_edges,
            seed=seed,
        )
        for grp in sub_clusters:
            cid = grp[0]
            out_uids.extend(grp)
            out_cids.extend([cid] * len(grp))
    return out_uids, out_cids


def cluster_correlation_leiden(
    con: duckdb.DuckDBPyConnection,
    nodes_table: str,
    edges_table: str,
    *,
    output_table: str,
    threshold_match_weight: float = 0.0,
    resolution: float = _DEFAULT_RESOLUTION,
    n_iterations: int = _DEFAULT_ITERATIONS,
    cannot_link_pairs: Sequence[tuple[str, str]] | None = None,
    must_link_pairs: Sequence[tuple[str, str]] | None = None,
    max_component_nodes: int = _DEFAULT_MAX_NODES,
    max_component_edges: int = _DEFAULT_MAX_EDGES,
    seed: int = 42,
) -> None:
    """Partition candidate connected components via Bayesian log-odds igraph Leiden CPM."""
    _validate_params(threshold_match_weight, resolution, n_iterations, max_component_nodes, max_component_edges)
    nt_q, et_q = su.escape_identifier(nodes_table), su.escape_identifier(edges_table)
    has_src = _detect_multisource(con, nt_q, et_q)
    node_key = _node_key_sql("unique_id", "source_dataset" if has_src else None)
    valid_nodes = {str(r[0]) for r in con.execute(f"SELECT DISTINCT {node_key} FROM {nt_q} WHERE unique_id IS NOT NULL").fetchall()}
    cl_pairs = _normalize_constraints(cannot_link_pairs, valid_nodes)
    ml_pairs = _normalize_constraints(must_link_pairs, valid_nodes) - cl_pairs

    try:
        _build_dedup_edges(con, et_q, has_src=has_src)
        pos_rows = con.execute(f"SELECT u, v FROM _fused_corr_edges WHERE w >= {float(threshold_match_weight)}").fetchall()
        pos_edges = [(str(u), str(v)) for u, v in pos_rows if str(u) in valid_nodes and str(v) in valid_nodes]
        comps = _positive_components(pos_edges, ml_pairs, cl_pairs)
        out_uids, out_cids = _partition_all_components(
            con, comps, ml_pairs, cl_pairs, threshold_match_weight=threshold_match_weight, resolution=resolution, n_iterations=n_iterations, max_component_nodes=max_component_nodes, max_component_edges=max_component_edges, seed=seed
        )
        _materialize_output(con, nt_q=nt_q, output_table=output_table, has_src=has_src, active_uids=out_uids, active_cids=out_cids)
    finally:
        su.drop_rel(con, "_fused_corr_edges")


_BIPARTITE_MIN_DENSITY = 0.45
_FIEDLER_HAIRBALL_THRESHOLD = 0.25
_FIEDLER_MAX_ITER = 120
_FIEDLER_TOL = 1e-6


def _canon_int_edge(u: int, v: int) -> tuple[int, int]:
    return (u, v) if u < v else (v, u)


def _edge_triangle_support(adj: list[set[int]], u: int, v: int) -> int:
    nu, nv = adj[u], adj[v]
    small, large = (nu, nv) if len(nu) <= len(nv) else (nv, nu)
    return sum(1 for w in small if w in large)


def _build_truss_state(edges: Sequence[tuple[int, int]], n_vertices: int) -> tuple[list[set[int]], dict[tuple[int, int], int]]:
    adj: list[set[int]] = [set() for _ in range(n_vertices)]
    for u, v in edges:
        if u != v and 0 <= u < n_vertices and 0 <= v < n_vertices:
            adj[u].add(v)
            adj[v].add(u)
    sup = {(u, v): _edge_triangle_support(adj, u, v) for u, nu in enumerate(adj) for v in nu if u < v}
    return adj, sup


def _peel_edge_triangles(u: int, v: int, b: int, adj: list[set[int]], sup: dict[tuple[int, int], int], buckets: list[set[tuple[int, int]]]) -> None:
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


def compute_edge_trussness(edges: Sequence[tuple[int, int]], n_vertices: int) -> dict[tuple[int, int], int]:
    """Compute exact edge trussness via Wang-Cheng O(|E|^1.5) triangle-support bucket peeling."""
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
            return 0.0
        x = [xi / norm for xi in x]
        scaled = [xi * s for xi, s in zip(x, inv_sqrt_d, strict=True)]
        y = [x[i] + inv_sqrt_d[i] * sum(scaled[j] for j in adj[i]) for i in range(n)]
        mu = sum(xi * yi for xi, yi in zip(x, y, strict=True))
        if abs(mu - prev_mu) < _FIEDLER_TOL:
            return max(0.0, 2.0 - mu)
        prev_mu = mu
        x = y
    return max(0.0, 2.0 - prev_mu)


def detect_hairball_ktruss_cascade(g: ig.Graph) -> bool:
    """Detect hairball clusters via gated k-truss bridge peeling with Fiedler fallback."""
    n = int(g.vcount())
    if n < 4 or int(g.ecount()) == 0:
        return False
    bridges: list[int] = list(g.bridges())
    if bool(g.is_bipartite()) and not bridges and float(g.density()) >= _BIPARTITE_MIN_DENSITY:
        return False
    if bridges:
        return True
    truss = compute_edge_trussness(g.get_edgelist(), n)
    surviving = [e for e, k in truss.items() if k > 2]
    if len(surviving) < len(truss) and not bool(ig.Graph(n=n, edges=surviving, directed=False).is_connected()):
        return True
    return _normalized_laplacian_fiedler(g) < _FIEDLER_HAIRBALL_THRESHOLD


def compute_maxst_bottleneck_confidence(g: ig.Graph, edge_probs: Sequence[float]) -> float:
    """Compute minimum edge probability along the Maximum Spanning Tree."""
    n = int(g.vcount())
    m = int(g.ecount())
    if len(edge_probs) != m:
        raise ValueError(f"edge_probs length ({len(edge_probs)}) must match g.ecount() ({m})")
    if n <= 1:
        return 1.0
    if m == 0 or not bool(g.is_connected()):
        return 0.0
    probs = [float(p) for p in edge_probs]
    if not all(math.isfinite(p) for p in probs):
        raise ValueError("edge_probs must contain only finite floats")
    mst_edge_ids: list[int] = list(g.spanning_tree(weights=[-p for p in probs], return_tree=False))
    return min(probs[eid] for eid in mst_edge_ids)
