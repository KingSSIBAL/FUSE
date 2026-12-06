"""Signed Bayesian log-odds correlation clustering via igraph Leiden CPM."""

from __future__ import annotations

import contextlib
import logging
import math
import random
from collections import defaultdict, deque
from typing import TYPE_CHECKING, Any

import igraph as ig  # type: ignore[import-untyped]
import pyarrow as pa

from fused_engine import sqlutil as su

from .incremental import _check_con_cancelled

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    import duckdb

logger = logging.getLogger(__name__)

__all__ = [
    "MAX_KTRUSS_EDGES",
    "MAX_KTRUSS_NODES",
    "_MAX_KTRUSS_EDGES",
    "_MAX_KTRUSS_NODES",
    "cluster_correlation_leiden",
    "compute_cluster_topology_diagnostics",
    "compute_edge_trussness",
    "compute_maxst_bottleneck_confidence",
    "detect_hairball_ktruss_cascade",
]

_DEFAULT_RESOLUTION = 0.25
_DEFAULT_ITERATIONS = 5
_DEFAULT_MAX_NODES = 50_000
_DEFAULT_MAX_EDGES = 500_000
_MIN_CONSTRAINT_WEIGHT = 10_000.0
_CORR_FETCH_CHUNK = 10_000
_CORR_BATCH_BUDGET = 250_000
_CORR_FLUSH_SIZE = 50_000
_CORR_TMPS = (
    "_fused_corr_edges",
    "_fused_corr_pos_edges",
    "_fused_corr_cc",
    "_fused_corr_cc_nxt",
    "_fused_corr_cc_meta",
    "_fused_corr_elig_nodes",
    "_fused_corr_elig_edges",
    "_fused_corr_active",
    "_fused_corr_nodes",
)


def _iter_rows(con: duckdb.DuckDBPyConnection, sql: str) -> Iterator[tuple[Any, ...]]:
    cur = con.execute(sql)
    while batch := cur.fetchmany(_CORR_FETCH_CHUNK):
        yield from batch


def _canon_pair(u: str, v: str) -> tuple[str, str]:
    return (u, v) if u <= v else (v, u)


def _valid_constraint_nodes(con: duckdb.DuckDBPyConnection, *pair_lists: Sequence[tuple[str, str]] | None) -> set[str]:
    cands = list({str(x) for pairs in pair_lists if pairs for pair in pairs for x in pair})
    if not cands:
        return set()
    raw_con = getattr(con, "_raw", con)
    raw_con.register("_fused_corr_cands", pa.table({"node_key": pa.array(cands, type=pa.string())}))
    try:
        return {
            str(r[0])
            for r in _iter_rows(
                con,
                "SELECT c.node_key FROM _fused_corr_cands c SEMI JOIN _fused_corr_nodes n ON c.node_key = n.node_key",
            )
        }
    finally:
        with contextlib.suppress(Exception):
            raw_con.unregister("_fused_corr_cands")


def _normalize_constraints(pairs: Sequence[tuple[str, str]] | None, valid_nodes: set[str]) -> set[tuple[str, str]]:
    if not pairs or not valid_nodes:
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
    ul = _node_key_sql("e.unique_id_l", "e.source_dataset_l" if has_src else None)
    ur = _node_key_sql("e.unique_id_r", "e.source_dataset_r" if has_src else None)
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE _fused_corr_edges AS "  # noqa: S608
        f"SELECT LEAST({ul}, {ur}) AS u, GREATEST({ul}, {ur}) AS v, "
        f"MAX(CASE WHEN e.match_weight IS NOT NULL AND isfinite(e.match_weight) THEN e.match_weight ELSE 0.0 END)::DOUBLE AS w "
        f"FROM {et_q} e JOIN _fused_corr_nodes nl ON {ul} = nl.node_key JOIN _fused_corr_nodes nr ON {ur} = nr.node_key "
        f"WHERE {ul} IS NOT NULL AND {ur} IS NOT NULL AND {ul} != {ur} "
        f"GROUP BY 1, 2"
    )


def _pair_arrow_table(pairs: set[tuple[str, str]]) -> pa.Table:
    ordered = sorted(pairs)
    return pa.table(
        {
            "u": pa.array([p[0] for p in ordered], type=pa.string()),
            "v": pa.array([p[1] for p in ordered], type=pa.string()),
        }
    )


def _build_positive_edges_sql(
    con: duckdb.DuckDBPyConnection,
    threshold_match_weight: float,
    ml_pairs: set[tuple[str, str]],
    cl_pairs: set[tuple[str, str]],
) -> bool:
    raw_con = getattr(con, "_raw", con)
    sql = f"SELECT u, v FROM _fused_corr_edges WHERE w >= {float(threshold_match_weight)}"  # noqa: S608
    if ml_pairs:
        raw_con.register("_fused_corr_ml", _pair_arrow_table(ml_pairs))
        sql = f"({sql} UNION SELECT u, v FROM _fused_corr_ml)"  # noqa: S608
    if cl_pairs:
        raw_con.register("_fused_corr_cl", _pair_arrow_table(cl_pairs))
        sql = f"SELECT u, v FROM ({sql}) EXCEPT SELECT u, v FROM _fused_corr_cl"  # noqa: S608
    try:
        con.execute(f"CREATE OR REPLACE TEMP TABLE _fused_corr_pos_edges AS {sql}")
    finally:
        for reg_name in ("_fused_corr_ml", "_fused_corr_cl"):
            with contextlib.suppress(Exception):
                raw_con.unregister(reg_name)
    return con.execute("SELECT 1 FROM _fused_corr_pos_edges LIMIT 1").fetchone() is not None


def _propagate_positive_cc_sql(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        "CREATE OR REPLACE TEMP TABLE _fused_corr_cc AS "
        "SELECT node_key, MIN(nbr) AS cc_id FROM ("
        "SELECT u AS node_key, LEAST(u, v) AS nbr FROM _fused_corr_pos_edges "
        "UNION ALL "
        "SELECT v AS node_key, LEAST(u, v) AS nbr FROM _fused_corr_pos_edges"
        ") GROUP BY node_key"
    )
    while True:
        _check_con_cancelled(con)
        con.execute(
            "CREATE OR REPLACE TEMP TABLE _fused_corr_cc_nxt AS "
            "WITH nb AS ("
            "SELECT e.u AS node_key, c.cc_id FROM _fused_corr_pos_edges e JOIN _fused_corr_cc c ON e.v = c.node_key "
            "UNION ALL "
            "SELECT e.v AS node_key, c.cc_id FROM _fused_corr_pos_edges e JOIN _fused_corr_cc c ON e.u = c.node_key"
            "), mn AS ("
            "SELECT c.node_key, LEAST(c.cc_id, COALESCE(MIN(nb.cc_id), c.cc_id)) AS cid "
            "FROM _fused_corr_cc c LEFT JOIN nb ON c.node_key = nb.node_key GROUP BY c.node_key, c.cc_id"
            ") "
            "SELECT m1.node_key, COALESCE(LEAST(m1.cid, m2.cid), m1.cid) AS cc_id, "
            "(c0.cc_id != COALESCE(LEAST(m1.cid, m2.cid), m1.cid)) AS chg "
            "FROM mn m1 JOIN _fused_corr_cc c0 ON m1.node_key = c0.node_key LEFT JOIN mn m2 ON m1.cid = m2.node_key"
        )
        chg = con.execute("SELECT COUNT(*) FROM _fused_corr_cc_nxt WHERE chg").fetchone()
        con.execute("CREATE OR REPLACE TEMP TABLE _fused_corr_cc AS SELECT node_key, cc_id FROM _fused_corr_cc_nxt")
        if not chg or int(chg[0]) == 0:
            break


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


def _prepare_component_tables(
    con: duckdb.DuckDBPyConnection,
    cl_pairs: set[tuple[str, str]],
    *,
    threshold_match_weight: float,
    max_component_nodes: int,
) -> tuple[int, int]:
    raw_con = getattr(con, "_raw", con)
    cl_nodes = sorted({x for pair in cl_pairs for x in pair})
    if cl_nodes:
        raw_con.register("_fused_corr_cl_nodes", pa.table({"node_key": pa.array(cl_nodes, type=pa.string())}))
        has_cl_expr = "COUNT(cln.node_key) > 0"
        cl_join = "LEFT JOIN _fused_corr_cl_nodes cln ON c.node_key = cln.node_key"
    else:
        has_cl_expr = "FALSE"
        cl_join = ""
    try:
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE _fused_corr_cc_meta AS "  # noqa: S608
            f"SELECT c.cc_id, COUNT(*)::BIGINT AS n_nodes, ({has_cl_expr}) AS has_cl, "
            f"(COUNT(*) <= 2 AND NOT ({has_cl_expr})) AS fast_2node, "
            f"(COUNT(*) > {int(max_component_nodes)} AND COUNT(*) > 2 AND NOT ({has_cl_expr})) AS sql_over "
            f"FROM _fused_corr_cc c {cl_join} GROUP BY c.cc_id"
        )
    finally:
        if cl_nodes:
            with contextlib.suppress(Exception):
                raw_con.unregister("_fused_corr_cl_nodes")

    sql_fallbacks = 0
    for _, n_nodes in _iter_rows(con, "SELECT cc_id, n_nodes FROM _fused_corr_cc_meta WHERE sql_over ORDER BY cc_id"):
        sql_fallbacks += 1
        logger.warning(
            "Correlation clustering component (%d nodes) exceeds max_component_nodes=%d; falling back to CC",
            int(n_nodes),
            max_component_nodes,
        )

    con.execute(
        "CREATE OR REPLACE TEMP TABLE _fused_corr_active AS SELECT c.node_key, c.cc_id AS cluster_id FROM _fused_corr_cc c JOIN _fused_corr_cc_meta m ON c.cc_id = m.cc_id WHERE m.fast_2node OR m.sql_over"
    )
    con.execute(
        "CREATE OR REPLACE TEMP TABLE _fused_corr_elig_nodes AS "
        "SELECT DENSE_RANK() OVER (ORDER BY c.cc_id)::BIGINT AS cc_rn, c.cc_id, c.node_key, m.n_nodes "
        "FROM _fused_corr_cc c JOIN _fused_corr_cc_meta m ON c.cc_id = m.cc_id WHERE NOT m.fast_2node AND NOT m.sql_over"
    )
    max_row = con.execute("SELECT COALESCE(MAX(cc_rn), 0) FROM _fused_corr_elig_nodes").fetchone()
    max_rn = int(max_row[0]) if max_row else 0
    if max_rn > 0:
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE _fused_corr_elig_edges AS "  # noqa: S608
            f"SELECT n1.cc_rn, e.u, e.v, (e.w - {float(threshold_match_weight)}::DOUBLE)::DOUBLE AS w FROM _fused_corr_edges e "
            f"JOIN _fused_corr_elig_nodes n1 ON e.u = n1.node_key AND n1.n_nodes <= {int(max_component_nodes)} "
            f"JOIN _fused_corr_elig_nodes n2 ON e.v = n2.node_key AND n1.cc_rn = n2.cc_rn"
        )
    return max_rn, sql_fallbacks


def _elig_constraint_buckets(
    con: duckdb.DuckDBPyConnection, pairs: set[tuple[str, str]]
) -> dict[int, set[tuple[str, str]]]:
    if not pairs:
        return {}
    raw_con = getattr(con, "_raw", con)
    raw_con.register("_fused_corr_cpairs", _pair_arrow_table(pairs))
    buckets: dict[int, set[tuple[str, str]]] = defaultdict(set)
    try:
        q = "SELECT n1.cc_rn, p.u, p.v FROM _fused_corr_cpairs p JOIN _fused_corr_elig_nodes n1 ON p.u = n1.node_key JOIN _fused_corr_elig_nodes n2 ON p.v = n2.node_key AND n1.cc_rn = n2.cc_rn"
        for cc_rn, u, v in _iter_rows(con, q):
            buckets[int(cc_rn)].add((str(u), str(v)))
    finally:
        with contextlib.suppress(Exception):
            raw_con.unregister("_fused_corr_cpairs")
    return buckets


def _plan_component_windows(con: duckdb.DuckDBPyConnection) -> list[tuple[int, int]]:
    q = (
        "SELECT n.cc_rn, MAX(n.n_nodes)::BIGINT + COALESCE(ec.n_edges, 0)::BIGINT AS cost "
        "FROM _fused_corr_elig_nodes n LEFT JOIN (SELECT cc_rn, COUNT(*)::BIGINT AS n_edges FROM _fused_corr_elig_edges GROUP BY cc_rn) ec "
        "ON n.cc_rn = ec.cc_rn GROUP BY n.cc_rn, ec.n_edges ORDER BY n.cc_rn"
    )
    windows: list[tuple[int, int]] = []
    win_lo = win_hi = acc = 0
    for raw_rn, raw_cost in _iter_rows(con, q):
        rn, cost = int(raw_rn), int(raw_cost)
        if win_lo == 0:
            win_lo = win_hi = rn
            acc = cost
        elif acc + cost > _CORR_BATCH_BUDGET:
            windows.append((win_lo, win_hi))
            win_lo = win_hi = rn
            acc = cost
        else:
            win_hi = rn
            acc += cost
    if win_lo > 0:
        windows.append((win_lo, win_hi))
    return windows


def _flush_active_buffer(con: duckdb.DuckDBPyConnection, uids: list[str], cids: list[str]) -> None:
    if not uids:
        return
    raw_con = getattr(con, "_raw", con)
    raw_con.register(
        "_fused_corr_chunk",
        pa.table({"node_key": pa.array(uids, type=pa.string()), "cluster_id": pa.array(cids, type=pa.string())}),
    )
    try:
        con.execute("INSERT INTO _fused_corr_active SELECT node_key, cluster_id FROM _fused_corr_chunk")
    finally:
        with contextlib.suppress(Exception):
            raw_con.unregister("_fused_corr_chunk")
    uids.clear()
    cids.clear()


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


def _stream_eligible_components(
    con: duckdb.DuckDBPyConnection,
    ml_by_rn: dict[int, set[tuple[str, str]]],
    cl_by_rn: dict[int, set[tuple[str, str]]],
    *,
    resolution: float,
    n_iterations: int,
    max_component_nodes: int,
    max_component_edges: int,
    seed: int,
) -> int:
    fallbacks = 0
    buf_uids: list[str] = []
    buf_cids: list[str] = []
    for lo_rn, hi_rn in _plan_component_windows(con):
        nodes_by_rn: dict[int, list[str]] = defaultdict(list)
        for rn, nk in _iter_rows(
            con,
            f"SELECT cc_rn, node_key FROM _fused_corr_elig_nodes WHERE cc_rn BETWEEN {lo_rn} AND {hi_rn} ORDER BY cc_rn, node_key",  # noqa: S608
        ):
            nodes_by_rn[int(rn)].append(str(nk))
        edges_by_rn: dict[int, list[tuple[str, str, float]]] = defaultdict(list)
        for rn, u, v, w in _iter_rows(
            con,
            f"SELECT cc_rn, u, v, w FROM _fused_corr_elig_edges WHERE cc_rn BETWEEN {lo_rn} AND {hi_rn} ORDER BY cc_rn, u, v",  # noqa: S608
        ):
            edges_by_rn[int(rn)].append((str(u), str(v), float(w)))
        for rn, members in nodes_by_rn.items():
            _check_con_cancelled(con)
            sub_clusters, fb = _partition_single_component(
                members,
                edges_by_rn.get(rn, []),
                ml_by_rn.get(rn, set()),
                cl_by_rn.get(rn, set()),
                resolution=resolution,
                n_iterations=n_iterations,
                max_component_nodes=max_component_nodes,
                max_component_edges=max_component_edges,
                seed=seed,
            )
            fallbacks += fb
            for grp in sub_clusters:
                buf_uids.extend(grp)
                buf_cids.extend([grp[0]] * len(grp))
            if len(buf_uids) >= _CORR_FLUSH_SIZE:
                _flush_active_buffer(con, buf_uids, buf_cids)
    _flush_active_buffer(con, buf_uids, buf_cids)
    return fallbacks


def _materialize_output(
    con: duckdb.DuckDBPyConnection, *, nt_q: str, output_table: str, has_src: bool, has_active: bool
) -> None:
    out_q = su.escape_identifier(output_table)
    node_key = _node_key_sql("n.unique_id", "n.source_dataset" if has_src else None)
    src_col = ", n.source_dataset" if has_src else ""
    su.drop_rel(con, output_table)
    if not has_active:
        con.execute(
            f"CREATE OR REPLACE TABLE {out_q} AS SELECT CAST({node_key} AS VARCHAR) AS cluster_id, n.unique_id{src_col} FROM {nt_q} n"  # noqa: S608
        )
        return
    con.execute(
        f"CREATE OR REPLACE TABLE {out_q} AS SELECT COALESCE(a.cluster_id, CAST({node_key} AS VARCHAR)) AS cluster_id, n.unique_id{src_col} FROM {nt_q} n LEFT JOIN _fused_corr_active a ON {node_key} = a.node_key"  # noqa: S608
    )


def _validate_params(
    threshold_match_weight: float,
    resolution: float,
    n_iterations: int,
    max_component_nodes: int,
    max_component_edges: int,
) -> None:
    if isinstance(threshold_match_weight, bool) or not math.isfinite(threshold_match_weight):
        raise ValueError(f"threshold_match_weight must be finite, got {threshold_match_weight!r}")
    if isinstance(resolution, bool) or not math.isfinite(resolution) or resolution < 0.0:
        raise ValueError(f"resolution must be finite and >= 0.0, got {resolution!r}")
    if isinstance(n_iterations, bool) or n_iterations < 1:
        raise ValueError(f"n_iterations must be >= 1, got {n_iterations!r}")
    if (
        isinstance(max_component_nodes, bool)
        or isinstance(max_component_edges, bool)
        or max_component_nodes < 1
        or max_component_edges < 1
    ):
        raise ValueError("max_component_nodes and max_component_edges must be >= 1")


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
) -> int:
    """Partition candidate connected components via Bayesian log-odds igraph Leiden CPM; returns oversized CC fallback count."""
    _validate_params(threshold_match_weight, resolution, n_iterations, max_component_nodes, max_component_edges)
    nt_q, et_q = su.escape_identifier(nodes_table), su.escape_identifier(edges_table)
    has_src = _detect_multisource(con, nt_q, et_q)
    node_key = _node_key_sql("unique_id", "source_dataset" if has_src else None)

    try:
        con.execute(
            f"CREATE OR REPLACE TEMP VIEW _fused_corr_nodes AS SELECT DISTINCT {node_key} AS node_key FROM {nt_q} WHERE unique_id IS NOT NULL"  # noqa: S608
        )
        valid_c_nodes = _valid_constraint_nodes(con, cannot_link_pairs, must_link_pairs)
        cl_pairs = _normalize_constraints(cannot_link_pairs, valid_c_nodes)
        ml_pairs = _normalize_constraints(must_link_pairs, valid_c_nodes) - cl_pairs
        _build_dedup_edges(con, et_q, has_src=has_src)
        if not _build_positive_edges_sql(con, threshold_match_weight, ml_pairs, cl_pairs):
            _materialize_output(con, nt_q=nt_q, output_table=output_table, has_src=has_src, has_active=False)
            return 0
        _propagate_positive_cc_sql(con)
        max_rn, fallbacks = _prepare_component_tables(
            con, cl_pairs, threshold_match_weight=threshold_match_weight, max_component_nodes=max_component_nodes
        )
        if max_rn > 0:
            ml_by_rn = _elig_constraint_buckets(con, ml_pairs)
            cl_by_rn = _elig_constraint_buckets(con, cl_pairs)
            fallbacks += _stream_eligible_components(
                con,
                ml_by_rn,
                cl_by_rn,
                resolution=resolution,
                n_iterations=n_iterations,
                max_component_nodes=max_component_nodes,
                max_component_edges=max_component_edges,
                seed=seed,
            )
        _materialize_output(con, nt_q=nt_q, output_table=output_table, has_src=has_src, has_active=True)
        if fallbacks > 0:
            logger.warning("Correlation clustering completed with %d oversized CC fallback component(s)", fallbacks)
        return fallbacks
    finally:
        for tmp in _CORR_TMPS:
            su.drop_rel(con, tmp)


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
