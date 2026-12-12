"""Signed Bayesian log-odds correlation clustering driver via DuckDB CC staging and igraph Leiden CPM."""

from __future__ import annotations

import contextlib
import logging
import math
import sys
from collections import defaultdict
from typing import TYPE_CHECKING, Any

import pyarrow as pa

from fused_engine import sqlutil as su
from fused_engine.cluster.incremental import _check_con_cancelled

from .constraints import _normalize_constraints, _partition_single_component

if TYPE_CHECKING:
    from collections.abc import Sequence

    import duckdb

logger = logging.getLogger(__name__)

_DEFAULT_RESOLUTION = 0.25
_DEFAULT_ITERATIONS = 5
_DEFAULT_MAX_NODES = 50_000
_DEFAULT_MAX_EDGES = 500_000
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


def _corr_attr(name: str, default: Any) -> Any:
    pkg = sys.modules.get("fused_engine.cluster.correlation")
    return getattr(pkg, name, default) if pkg is not None else default


def _valid_constraint_nodes(con: duckdb.DuckDBPyConnection, *pair_lists: Sequence[tuple[str, str]] | None) -> set[str]:
    cands = list({str(x) for pairs in pair_lists if pairs for pair in pairs for x in pair})
    if not cands:
        return set()
    raw_con = getattr(con, "_raw", con)
    raw_con.register("_fused_corr_cands", pa.table({"node_key": pa.array(cands, type=pa.string())}))
    try:
        return {
            str(r[0])
            for r in su.iter_rows(
                con,
                "SELECT c.node_key FROM _fused_corr_cands c SEMI JOIN _fused_corr_nodes n ON c.node_key = n.node_key",
                chunk_size=_CORR_FETCH_CHUNK,
            )
        }
    finally:
        with contextlib.suppress(Exception):
            raw_con.unregister("_fused_corr_cands")


def _detect_multisource(con: duckdb.DuckDBPyConnection, nt_q: str, et_q: str) -> bool:
    n_cols = {str(r[0]).lower() for r in con.execute(f"DESCRIBE {nt_q}").fetchall()}
    e_cols = {str(r[0]).lower() for r in con.execute(f"DESCRIBE {et_q}").fetchall()}
    return "source_dataset" in n_cols and "source_dataset_l" in e_cols and "source_dataset_r" in e_cols


def _node_key_sql(uid_col: str, src_col: str | None) -> str:
    if src_col is None:
        return f"CAST({uid_col} AS VARCHAR)"
    return f"(LOWER(TRIM(CAST({src_col} AS VARCHAR))) || ':' || CAST({uid_col} AS VARCHAR))"


def _canon_constraint_key(key: str, *, has_src: bool) -> str:
    if has_src and ":" in key:
        pfx, rest = key.split(":", 1)
        return f"{pfx.strip().lower()}:{rest}"
    return key


def _canon_constraint_pairs(pairs: Sequence[tuple[str, str]] | None, *, has_src: bool) -> list[tuple[str, str]] | None:
    if pairs is None:
        return None
    if not has_src:
        return [(str(u), str(v)) for u, v in pairs]
    return [
        (_canon_constraint_key(str(u), has_src=True), _canon_constraint_key(str(v), has_src=True)) for u, v in pairs
    ]


def _build_dedup_edges(con: duckdb.DuckDBPyConnection, et_q: str, *, has_src: bool) -> None:
    ul = _node_key_sql("e.unique_id_l", "e.source_dataset_l" if has_src else None)
    ur = _node_key_sql("e.unique_id_r", "e.source_dataset_r" if has_src else None)
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE _fused_corr_edges AS "  # noqa: S608
        f"SELECT LEAST({ul}, {ur}) AS u, GREATEST({ul}, {ur}) AS v, "
        f"MAX(TRY_CAST(e.match_weight AS DOUBLE))::DOUBLE AS w "
        f"FROM {et_q} e JOIN _fused_corr_nodes nl ON {ul} = nl.node_key JOIN _fused_corr_nodes nr ON {ur} = nr.node_key "
        f"WHERE {ul} IS NOT NULL AND {ur} IS NOT NULL AND {ul} != {ur} "
        f"AND e.match_weight IS NOT NULL AND isfinite(TRY_CAST(e.match_weight AS DOUBLE)) "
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
        _corr_attr("_check_con_cancelled", _check_con_cancelled)(con)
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
    for _, n_nodes in su.iter_rows(
        con,
        "SELECT cc_id, n_nodes FROM _fused_corr_cc_meta WHERE sql_over ORDER BY cc_id",
        chunk_size=_CORR_FETCH_CHUNK,
    ):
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
            f"JOIN _fused_corr_elig_nodes n1 ON e.u = n1.node_key "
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
        for cc_rn, u, v in su.iter_rows(con, q, chunk_size=_CORR_FETCH_CHUNK):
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
    budget = int(_corr_attr("_CORR_BATCH_BUDGET", _CORR_BATCH_BUDGET))
    for raw_rn, raw_cost in su.iter_rows(con, q, chunk_size=_CORR_FETCH_CHUNK):
        rn, cost = int(raw_rn), int(raw_cost)
        if win_lo == 0:
            win_lo = win_hi = rn
            acc = cost
        elif acc + cost > budget:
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
        for rn, nk in su.iter_rows(
            con,
            f"SELECT cc_rn, node_key FROM _fused_corr_elig_nodes WHERE cc_rn BETWEEN {lo_rn} AND {hi_rn} ORDER BY cc_rn, node_key",  # noqa: S608
            chunk_size=_CORR_FETCH_CHUNK,
        ):
            nodes_by_rn[int(rn)].append(str(nk))
        edges_by_rn: dict[int, list[tuple[str, str, float]]] = defaultdict(list)
        for rn, u, v, w in su.iter_rows(
            con,
            f"SELECT cc_rn, u, v, w FROM _fused_corr_elig_edges WHERE cc_rn BETWEEN {lo_rn} AND {hi_rn} ORDER BY cc_rn, u, v",  # noqa: S608
            chunk_size=_CORR_FETCH_CHUNK,
        ):
            edges_by_rn[int(rn)].append((str(u), str(v), float(w)))
        for rn, members in nodes_by_rn.items():
            _corr_attr("_check_con_cancelled", _check_con_cancelled)(con)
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
            if len(buf_uids) >= int(_corr_attr("_CORR_FLUSH_SIZE", _CORR_FLUSH_SIZE)):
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
    if isinstance(resolution, bool) or not math.isfinite(resolution) or resolution <= 0.0:
        raise ValueError(f"resolution must be finite and > 0.0, got {resolution!r}")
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
        canon_cl = _canon_constraint_pairs(cannot_link_pairs, has_src=has_src)
        canon_ml = _canon_constraint_pairs(must_link_pairs, has_src=has_src)
        valid_c_nodes = _valid_constraint_nodes(con, canon_cl, canon_ml)
        cl_pairs = _normalize_constraints(canon_cl, valid_c_nodes)
        ml_pairs = _normalize_constraints(canon_ml, valid_c_nodes) - cl_pairs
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
