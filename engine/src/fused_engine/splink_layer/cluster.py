"""Splink Layer Clustering & Graph Metrics Adapters (P-06, P-12, A-05, A-06)."""

from __future__ import annotations

import logging
import re
import uuid
from typing import TYPE_CHECKING, Any, cast

from splink import DuckDBAPI
from splink.clustering import cluster_pairwise_predictions_at_threshold as _standalone_cluster

from fused_engine.sqlutil import drop_rel, escape_identifier, qualify_uid_sql, sql_str

from . import _compat as _c
from .predict import create_splink_linker

if TYPE_CHECKING:
    from collections.abc import Iterator

    import duckdb

logger = logging.getLogger(__name__)

type _Con = duckdb.DuckDBPyConnection

_GM_FETCH_CHUNK_SIZE: int = 10_000
GM_MAX_NON_CLIQUE_EDGES: int = 200_000
GM_TOP_CANDIDATE_CLUSTERS: int = 2_000
GM_BATCH_EDGE_LIMIT: int = 50_000
_SBL_BIPARTITE_MAX_COMP_EDGES: int = 50_000
_SBL_BMAP_FLUSH_SIZE: int = 25_000


def _iter_rows(con: _Con, sql: str) -> Iterator[tuple[Any, ...]]:
    cur = con.execute(sql)
    while batch := cur.fetchmany(_GM_FETCH_CHUNK_SIZE):
        yield from batch


def _cols_sql(con: _Con, tbl_expr: str, alias: str = "", exclude: set[str] | frozenset[str] = frozenset()) -> str:
    pfx, rows = (f"{alias}." if alias else ""), con.execute(f"DESCRIBE {tbl_expr}").fetchall()
    return ", ".join(f"{pfx}{escape_identifier(str(r[0]))}" for r in rows if str(r[0]).lower() not in exclude)


def _drop_tbls(con: _Con, *names: str) -> None:
    for n in names:
        drop_rel(con, n)


_SBL_TMPS = (
    "_fused_sbl_raw",
    "_fused_sbl_valid",
    "_fused_sbl_nodes",
    "_fused_sbl_edges",
    "_fused_sbl_xe",
    "_fused_sbl_iso",
    "_fused_sbl_bmap",
    "_fused_sbl_comp",
    "_fused_sbl_comp_nxt",
)
_VALID_TIES = frozenset({"drop", "lowest_id", "highest_weight", "random"})


def _sbl_score_exprs(ec: set[str]) -> tuple[str, str]:
    has_mw, has_mp = "match_weight" in ec, "match_probability" in ec
    w_expr = (
        "MAX(COALESCE(match_weight, 0.0))"
        if has_mw
        else ("MAX(COALESCE(match_probability, 0.5))" if has_mp else "0.0::DOUBLE")
    )
    if has_mp and has_mw:
        p_expr = "MAX(COALESCE(match_probability, 1.0 / (1.0 + POW(2.0, -COALESCE(match_weight, 0.0)))))"
    elif has_mw:
        p_expr = "1.0 / (1.0 + POW(2.0, -MAX(COALESCE(match_weight, 0.0))))"
    elif has_mp:
        p_expr = "MAX(COALESCE(match_probability, 0.5))"
    else:
        p_expr = "0.5::DOUBLE"
    return w_expr, p_expr


def _sbl_mode_clauses(ties: str, seed: int = 42) -> tuple[str, str, str]:
    if ties == "drop":
        valid_sql = (
            "CREATE OR REPLACE TEMP TABLE _fused_sbl_valid AS "
            "WITH dr AS (SELECT u AS a, v AS b, w, p FROM _fused_sbl_raw UNION ALL SELECT v AS a, u AS b, w, p FROM _fused_sbl_raw), "
            "bad AS (SELECT a, w FROM dr GROUP BY a, w HAVING COUNT(*) > 1) "
            "SELECT r.u, r.v, r.w, r.p, 0::UBIGINT AS tb FROM _fused_sbl_raw r "
            "WHERE NOT EXISTS (SELECT 1 FROM bad x WHERE (x.a = r.u OR x.a = r.v) AND x.w = r.w)"
        )
        mp_sql = "0.5 + 0.5 * (1.0 - DENSE_RANK() OVER (ORDER BY e.w DESC)::DOUBLE / (COUNT(*) OVER () + 2.0)::DOUBLE)"
        return valid_sql, "e.w DESC, e.u ASC, e.v ASC", mp_sql
    if ties == "random":
        valid_sql = f"CREATE OR REPLACE TEMP TABLE _fused_sbl_valid AS SELECT u, v, w, p, hash(u, v, {int(seed)}) AS tb FROM _fused_sbl_raw"  # noqa: S608
        mp_sql = "0.5 + 0.5 * (1.0 - ROW_NUMBER() OVER (ORDER BY e.w DESC, e.tb ASC, e.u ASC, e.v ASC)::DOUBLE / (COUNT(*) OVER () + 2.0)::DOUBLE)"
        return valid_sql, "e.w DESC, e.tb ASC, e.u ASC, e.v ASC", mp_sql
    if ties == "highest_weight":
        valid_sql = (
            "CREATE OR REPLACE TEMP TABLE _fused_sbl_valid AS SELECT u, v, w, p, 0::UBIGINT AS tb FROM _fused_sbl_raw"
        )
        mp_sql = "0.5 + 0.5 * (1.0 - ROW_NUMBER() OVER (ORDER BY e.w DESC, e.p DESC, e.v DESC, e.u DESC)::DOUBLE / (COUNT(*) OVER () + 2.0)::DOUBLE)"
        return valid_sql, "e.w DESC, e.p DESC, e.v DESC, e.u DESC", mp_sql
    valid_sql = (
        "CREATE OR REPLACE TEMP TABLE _fused_sbl_valid AS SELECT u, v, w, p, 0::UBIGINT AS tb FROM _fused_sbl_raw"
    )
    mp_sql = "0.5 + 0.5 * (1.0 - DENSE_RANK() OVER (ORDER BY e.w DESC)::DOUBLE / (COUNT(*) OVER () + 2.0)::DOUBLE)"
    return valid_sql, "e.w DESC, e.u ASC, e.v ASC", mp_sql


_SBL_SAFE_SRC_RE = re.compile(r"^[A-Za-z0-9_]+$")


def _resolve_sbl_colon_sources(
    con: _Con, nt_q: str, et_q: str, n_uid: str, e_ul: str, e_ur: str, *, node_has_src: bool
) -> tuple[list[str], str]:
    if node_has_src:
        n_src_row = con.execute(
            f"SELECT COUNT(DISTINCT LOWER(TRIM(CAST(source_dataset AS VARCHAR)))) FROM {nt_q} WHERE source_dataset IS NOT NULL AND TRIM(CAST(source_dataset AS VARCHAR)) != ''"  # noqa: S608
        ).fetchone()
        if n_src_row and int(n_src_row[0]) == 1:
            return [], ""
    bad_colon = con.execute(
        f"SELECT 1 FROM {nt_q} WHERE {n_uid} IS NOT NULL AND strpos(CAST({n_uid} AS VARCHAR), ':') <= 1 "  # noqa: S608
        f"UNION ALL SELECT 1 FROM {et_q} WHERE {e_ul} != {e_ur} AND ("
        f"strpos(CAST({e_ul} AS VARCHAR), ':') <= 1 OR strpos(CAST({e_ur} AS VARCHAR), ':') <= 1"
        f") LIMIT 1"
    ).fetchone()
    if bad_colon is not None:
        return [], ""
    pq = (
        f"SELECT DISTINCT p FROM ("  # noqa: S608
        f"SELECT LOWER(split_part(CAST({n_uid} AS VARCHAR), ':', 1)) AS p FROM {nt_q} WHERE {n_uid} IS NOT NULL "
        f"UNION SELECT LOWER(split_part(CAST({e_ul} AS VARCHAR), ':', 1)) AS p FROM {et_q} WHERE {e_ul} IS NOT NULL "
        f"UNION SELECT LOWER(split_part(CAST({e_ur} AS VARCHAR), ':', 1)) AS p FROM {et_q} WHERE {e_ur} IS NOT NULL"
        f") WHERE p IS NOT NULL AND p != ''"
    )
    psrcs = sorted(str(r[0]) for r in con.execute(pq).fetchall())
    if len(psrcs) >= 2:
        return psrcs, f"LOWER(split_part(CAST({n_uid} AS VARCHAR), ':', 1))"
    return [], ""


def _resolve_sbl_sources(
    con: _Con,
    nt_q: str,
    et_q: str,
    n_uid: str,
    e_ul: str,
    e_ur: str,
    *,
    hs: bool,
    is_single_dedupe: bool = False,
    node_has_src: bool = False,
) -> tuple[list[str], str]:
    if is_single_dedupe:
        return [], ""
    if hs:
        q = (
            f"SELECT DISTINCT s FROM ("  # noqa: S608
            f"SELECT LOWER(TRIM(CAST(source_dataset AS VARCHAR))) AS s FROM {nt_q} "
            f"UNION SELECT LOWER(TRIM(CAST(source_dataset_l AS VARCHAR))) AS s FROM {et_q} "
            f"UNION SELECT LOWER(TRIM(CAST(source_dataset_r AS VARCHAR))) AS s FROM {et_q}"
            f") WHERE s IS NOT NULL AND s != ''"
        )
        srcs = sorted(str(r[0]) for r in con.execute(q).fetchall())
        return (srcs, "LOWER(TRIM(CAST(source_dataset AS VARCHAR)))") if len(srcs) >= 2 else ([], "")
    return _resolve_sbl_colon_sources(con, nt_q, et_q, n_uid, e_ul, e_ur, node_has_src=node_has_src)


def _sanitize_sbl_sources(srcs: list[str], src_sql: str) -> tuple[list[str], str]:
    uniq = [s for s in dict.fromkeys(srcs) if s]
    if not uniq:
        return [], src_sql
    if all(_SBL_SAFE_SRC_RE.fullmatch(s) for s in uniq):
        return uniq, f"NULLIF({src_sql}, '')" if src_sql else src_sql
    safe = [f"s_{i}" for i in range(len(uniq))]
    branches = " ".join(
        f"WHEN {src_sql} = {sql_str(raw_s)} THEN '{alias}'" for raw_s, alias in zip(uniq, safe, strict=True)
    )
    return safe, f"CASE {branches} ELSE NULL END"


def _prepare_sbl_tables(
    con: _Con,
    nt_q: str,
    et_q: str,
    n_uid: str,
    e_ul: str,
    e_ur: str,
    ties: str,
    ec: set[str],
    seed: int = 42,
    *,
    src_sql: str = "",
    build_edges: bool = True,
) -> str:
    w_expr, p_expr = _sbl_score_exprs(ec)
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE _fused_sbl_raw AS SELECT LEAST({e_ul}, {e_ur}) AS u, GREATEST({e_ul}, {e_ur}) AS v, {w_expr} AS w, {p_expr} AS p FROM {et_q} WHERE {e_ul} != {e_ur} GROUP BY 1, 2"  # noqa: S608
    )
    valid_sql, edge_ord_sql, mp = _sbl_mode_clauses(ties, seed=seed)
    if src_sql:
        ms_valid = (
            "CREATE OR REPLACE TEMP TABLE _fused_sbl_valid AS SELECT u, v, w, p, 0::UBIGINT AS tb FROM _fused_sbl_raw"
            if ties == "drop"
            else valid_sql
        )
        con.execute(ms_valid)
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE _fused_sbl_nodes AS SELECT {n_uid} AS unique_id, MIN({src_sql}) AS source_dataset FROM {nt_q} GROUP BY 1"  # noqa: S608
        )
        if build_edges:
            con.execute(
                "CREATE OR REPLACE TEMP TABLE _fused_sbl_edges AS "  # noqa: S608
                "SELECT e.u AS unique_id_l, e.v AS unique_id_r, nl.source_dataset AS source_dataset_l, "
                f"nr.source_dataset AS source_dataset_r, {mp} AS match_probability "
                "FROM _fused_sbl_valid e JOIN _fused_sbl_nodes nl ON e.u = nl.unique_id JOIN _fused_sbl_nodes nr ON e.v = nr.unique_id "
                "WHERE nl.source_dataset != nr.source_dataset"
            )
        return edge_ord_sql
    con.execute(valid_sql)
    return edge_ord_sql


def _order_bipartite_side(nodes: set[str], min_tb: dict[str, int], ties: str) -> list[str]:
    if ties == "random":
        return sorted(nodes, key=lambda n: (min_tb[n], n))
    return sorted(nodes, reverse=(ties == "highest_weight"))


def _solve_bipartite_comp(
    cedges: list[tuple[int, int, float, int]], all_nodes: list[str], ig_mod: Any
) -> list[tuple[str, str]]:
    if len(cedges) == 1:
        u0, v0, _, _ = cedges[0]
        return [(all_nodes[u0], all_nodes[v0])]
    if len(cedges) > _SBL_BIPARTITE_MAX_COMP_EDGES:
        used: set[int] = set()
        picked: list[tuple[str, str]] = []
        for u, v, _, _ in sorted(cedges, key=lambda e: (-e[2], e[3], e[0], e[1])):
            if u not in used and v not in used:
                used.add(u)
                used.add(v)
                picked.append((all_nodes[u], all_nodes[v]))
        return picked
    u_nodes = sorted({u for u, _, _, _ in cedges})
    v_nodes = sorted({v for _, v, _, _ in cedges})
    nl = len(u_nodes)
    lm = {u: i for i, u in enumerate(u_nodes)}
    rm = {v: nl + i for i, v in enumerate(v_nodes)}
    local_nodes = u_nodes + v_nodes
    sub = ig_mod.Graph.Bipartite([0] * nl + [1] * len(v_nodes), [(lm[u], rm[v]) for u, v, _, _ in cedges])
    matching = sub.maximum_bipartite_matching(weights=[w for _, _, w, _ in cedges])
    return [(all_nodes[local_nodes[int(e.source)]], all_nodes[local_nodes[int(e.target)]]) for e in matching.edges()]


def _match_bipartite_component(
    rows: list[tuple[str, str, float, int]], ties: str, tau: float, ig_mod: Any
) -> list[tuple[str, str]]:
    l_set: set[str] = set()
    r_set: set[str] = set()
    min_tb: dict[str, int] = {}
    for u, v, _, tb in rows:
        l_set.add(u)
        r_set.add(v)
        min_tb[u] = min(min_tb[u], tb) if u in min_tb else tb
        min_tb[v] = min(min_tb[v], tb) if v in min_tb else tb
    l_nodes = _order_bipartite_side(l_set, min_tb, ties)
    r_nodes = _order_bipartite_side(r_set, min_tb, ties)
    all_nodes = l_nodes + r_nodes
    l_idx = {u: i for i, u in enumerate(l_nodes)}
    r_idx = {v: len(l_nodes) + i for i, v in enumerate(r_nodes)}
    # Shift by threshold so every above-threshold edge has strictly positive excess weight without distorting multi-edge vs single-edge trade-offs.
    raw_edges = ((l_idx[u], r_idx[v], max(w - tau, 0.0) + 1e-6, tb) for u, v, w, tb in rows)
    cedges = sorted(raw_edges, key=(lambda e: (e[3], e[0], e[1])) if ties == "random" else (lambda e: (e[0], e[1])))
    return _solve_bipartite_comp(cedges, all_nodes, ig_mod)


def _propagate_bipartite_components_sql(con: _Con) -> int:
    while True:
        con.execute(
            "CREATE OR REPLACE TEMP TABLE _fused_sbl_comp_nxt AS "
            "WITH rm AS (SELECT r_id, MIN(comp_id) AS r_cid FROM _fused_sbl_comp GROUP BY r_id), "
            "lm AS (SELECT e.l_id, MIN(rm.r_cid) AS l_cid FROM _fused_sbl_comp e JOIN rm ON e.r_id = rm.r_id GROUP BY e.l_id), "
            "pj AS (SELECT lm.l_id, COALESCE(LEAST(lm.l_cid, lm2.l_cid), lm.l_cid) AS cid FROM lm LEFT JOIN lm lm2 ON lm.l_cid = lm2.l_id) "
            "SELECT e.l_id, e.r_id, e.w, e.tb, pj.cid AS comp_id, (e.comp_id != pj.cid) AS chg "
            "FROM _fused_sbl_comp e JOIN pj ON e.l_id = pj.l_id"
        )
        chg = con.execute("SELECT COUNT(*) FROM _fused_sbl_comp_nxt WHERE chg").fetchone()
        con.execute(
            "CREATE OR REPLACE TEMP TABLE _fused_sbl_comp AS SELECT l_id, r_id, w, tb, comp_id FROM _fused_sbl_comp_nxt"
        )
        if not chg or int(chg[0]) == 0:
            break
    con.execute(
        "CREATE OR REPLACE TEMP TABLE _fused_sbl_comp_nxt AS SELECT DENSE_RANK() OVER (ORDER BY comp_id)::BIGINT AS comp_rn, l_id, r_id, w, tb FROM _fused_sbl_comp"
    )
    max_row = con.execute("SELECT COALESCE(MAX(comp_rn), 0) FROM _fused_sbl_comp_nxt").fetchone()
    return int(max_row[0]) if max_row else 0


def _flush_bipartite_pairs(con: _Con, raw: Any, buf: list[tuple[str, str]], *, first_is_cid: bool = False) -> None:
    if not buf:
        return
    import pyarrow as pa

    uids: list[str] = []
    cids: list[str] = []
    for u, v in buf:
        cid = u if (first_is_cid or u <= v) else v
        uids.extend((u, v))
        cids.extend((cid, cid))
    chunk_name = f"_fused_sbl_bchunk_{uuid.uuid4().hex[:8]}"
    raw.register(
        chunk_name,
        pa.table({"unique_id": pa.array(uids, type=pa.string()), "cluster_id": pa.array(cids, type=pa.string())}),
    )
    try:
        con.execute(f'INSERT INTO _fused_sbl_bmap SELECT unique_id, cluster_id FROM "{chunk_name}"')  # noqa: S608
    finally:
        raw.unregister(chunk_name)
    buf.clear()


def _cluster_sbl_single_source(
    con: _Con, raw: Any, out_q: str, nt_q: str, uj: str, cs_u: str, edge_ord_sql: str
) -> None:
    # Global edge order induces the exact per-vertex mutual-best order for all ties_methods, avoiding O(L) SQL peeling rounds on monotonic chains.
    con.execute(
        "CREATE OR REPLACE TEMP TABLE _fused_sbl_iso AS "
        "WITH deg AS ("
        "SELECT a, COUNT(*) AS d FROM (SELECT u AS a FROM _fused_sbl_valid UNION ALL SELECT v AS a FROM _fused_sbl_valid) GROUP BY a"
        ") SELECT e.u, e.v FROM _fused_sbl_valid e "
        "JOIN deg du ON e.u = du.a AND du.d = 1 "
        "JOIN deg dv ON e.v = dv.a AND dv.d = 1; "
        "CREATE OR REPLACE TEMP TABLE _fused_sbl_bmap AS "
        "SELECT CAST(u AS VARCHAR) AS unique_id, CAST(u AS VARCHAR) AS cluster_id FROM _fused_sbl_iso "
        "UNION ALL SELECT CAST(v AS VARCHAR) AS unique_id, CAST(u AS VARCHAR) AS cluster_id FROM _fused_sbl_iso"
    )
    rem_sql = (
        "SELECT CAST(e.u AS VARCHAR), CAST(e.v AS VARCHAR) FROM _fused_sbl_valid e "  # noqa: S608
        "WHERE NOT EXISTS (SELECT 1 FROM _fused_sbl_iso m WHERE m.u = e.u) "
        f"ORDER BY {edge_ord_sql}"
    )
    used: set[str] = set()
    matched: list[tuple[str, str]] = []
    for u_val, v_val in _iter_rows(con, rem_sql):
        u_s, v_s = str(u_val), str(v_val)
        if u_s not in used and v_s not in used:
            used.add(u_s)
            used.add(v_s)
            matched.append((u_s, v_s))
    step = max(1, int(_SBL_BMAP_FLUSH_SIZE))
    for i in range(0, len(matched), step):
        _flush_bipartite_pairs(con, raw, matched[i : i + step], first_is_cid=True)
    con.execute(
        f"CREATE OR REPLACE TABLE {out_q} AS SELECT COALESCE(c.cluster_id, CAST({uj} AS VARCHAR)) AS cluster_id, {cs_u} FROM {nt_q} u LEFT JOIN _fused_sbl_bmap c ON CAST({uj} AS VARCHAR) = c.unique_id"  # noqa: S608
    )


def _stream_nontrivial_bipartite_components(con: _Con, raw: Any, ties: str, tau: float) -> None:
    import igraph  # type: ignore[import-untyped]

    max_rn = _propagate_bipartite_components_sql(con)
    step = max(1, _GM_FETCH_CHUNK_SIZE // 4)
    out_buf: list[tuple[str, str]] = []
    for lo in range(1, max_rn + 1, step):
        hi = lo + step - 1
        by_rn: dict[int, list[tuple[str, str, float, int]]] = {}
        for comp_rn, l_id, r_id, w, tb in _iter_rows(
            con,
            f"SELECT comp_rn, l_id, r_id, w, tb FROM _fused_sbl_comp_nxt WHERE comp_rn BETWEEN {lo} AND {hi} ORDER BY comp_rn",  # noqa: S608
        ):
            by_rn.setdefault(int(comp_rn), []).append((str(l_id), str(r_id), float(w), int(tb)))
        for comp_rows in by_rn.values():
            out_buf.extend(_match_bipartite_component(comp_rows, ties, tau, igraph))
        if len(out_buf) >= _SBL_BMAP_FLUSH_SIZE:
            _flush_bipartite_pairs(con, raw, out_buf)
    _flush_bipartite_pairs(con, raw, out_buf)


def _cluster_sbl_bipartite_exact(
    con: _Con,
    raw: Any,
    out_q: str,
    nt_q: str,
    n_uid: str,
    uj: str,
    cs_u: str,
    s0: str,
    ties: str,
    threshold_match_weight: float | None,
) -> None:
    drop_qual = (
        " QUALIFY COUNT(*) OVER (PARTITION BY l_id, w) = 1 AND COUNT(*) OVER (PARTITION BY r_id, w) = 1"
        if ties == "drop"
        else ""
    )
    s0_lit = sql_str(s0)
    con.execute(
        "CREATE OR REPLACE TEMP TABLE _fused_sbl_xe AS "  # noqa: S608
        "WITH xe AS ("
        f"SELECT CASE WHEN nl.source_dataset = {s0_lit} THEN CAST(e.u AS VARCHAR) ELSE CAST(e.v AS VARCHAR) END AS l_id, "
        f"CASE WHEN nl.source_dataset = {s0_lit} THEN CAST(e.v AS VARCHAR) ELSE CAST(e.u AS VARCHAR) END AS r_id, "
        "CAST(e.w AS DOUBLE) AS w, CAST(e.tb AS UBIGINT) AS tb "
        "FROM _fused_sbl_valid e JOIN _fused_sbl_nodes nl ON e.u = nl.unique_id JOIN _fused_sbl_nodes nr ON e.v = nr.unique_id "
        "WHERE nl.source_dataset != nr.source_dataset"
        f") SELECT l_id, r_id, w, tb FROM xe{drop_qual}"
    )
    stats = con.execute("SELECT COUNT(*), MIN(w) FROM _fused_sbl_xe").fetchone()
    if not stats or int(stats[0]) == 0:
        con.execute(
            f"CREATE OR REPLACE TABLE {out_q} AS SELECT CAST({n_uid} AS VARCHAR) AS cluster_id, {_cols_sql(con, nt_q)} FROM {nt_q}"  # noqa: S608
        )
        return
    tau = float(threshold_match_weight) if threshold_match_weight is not None else min(0.0, float(stats[1]))
    con.execute(
        "CREATE OR REPLACE TEMP TABLE _fused_sbl_iso AS "
        "WITH l1 AS (SELECT l_id FROM _fused_sbl_xe GROUP BY l_id HAVING COUNT(*) = 1), "
        "r1 AS (SELECT r_id FROM _fused_sbl_xe GROUP BY r_id HAVING COUNT(*) = 1) "
        "SELECT e.l_id, e.r_id FROM _fused_sbl_xe e JOIN l1 ON e.l_id = l1.l_id JOIN r1 ON e.r_id = r1.r_id; "
        "CREATE OR REPLACE TEMP TABLE _fused_sbl_bmap AS "
        "SELECT l_id AS unique_id, LEAST(l_id, r_id) AS cluster_id FROM _fused_sbl_iso "
        "UNION ALL SELECT r_id AS unique_id, LEAST(l_id, r_id) AS cluster_id FROM _fused_sbl_iso; "
        "CREATE OR REPLACE TEMP TABLE _fused_sbl_comp AS "
        "SELECT e.l_id, e.r_id, e.w, e.tb, e.l_id AS comp_id FROM _fused_sbl_xe e "
        "WHERE NOT EXISTS (SELECT 1 FROM _fused_sbl_iso m WHERE m.l_id = e.l_id)"
    )
    nt_cnt = con.execute("SELECT COUNT(*) FROM _fused_sbl_comp").fetchone()
    if nt_cnt and int(nt_cnt[0]) > 0:
        _stream_nontrivial_bipartite_components(con, raw, ties, tau)
    con.execute(
        f"CREATE OR REPLACE TABLE {out_q} AS SELECT COALESCE(c.cluster_id, CAST({uj} AS VARCHAR)) AS cluster_id, {cs_u} FROM {nt_q} u LEFT JOIN _fused_sbl_bmap c ON CAST({uj} AS VARCHAR) = c.unique_id"  # noqa: S608
    )


def _is_single_source_dedupe(is_multisource: bool | None, link_type: Any) -> bool:
    if is_multisource is not None:
        return not is_multisource
    return str(link_type or "").strip().lower() in ("dedupe", "dedupe_only")


def _cluster_sbl_multisource_splink(
    con: _Con, raw: Any, out_q: str, nt_q: str, n_uid: str, uj: str, cs_u: str, sbl_srcs: list[str], ties: str
) -> None:
    ec_cnt = con.execute("SELECT COUNT(*) FROM _fused_sbl_edges").fetchone()
    if not ec_cnt or int(ec_cnt[0]) == 0:
        con.execute(
            f"CREATE OR REPLACE TABLE {out_q} AS SELECT CAST({n_uid} AS VARCHAR) AS cluster_id, {_cols_sql(con, nt_q)} FROM {nt_q}"  # noqa: S608
        )
        return
    tok = uuid.uuid4().hex[:8]
    api = DuckDBAPI(connection=raw)
    ns: Any = None
    es: Any = None
    rt = ""
    try:
        ns = api.register(raw.table("_fused_sbl_nodes"), table_name=f"__splink__input_table_0_{tok}")
        es = api.register(raw.table("_fused_sbl_edges"), table_name=f"__splink__input_table_1_{tok}")
        a = ("unique_id", "source_dataset", "unique_id_l", "unique_id_r", sbl_srcs, ties, api, None)
        rt = _c.one_to_one_clustering(ns, es, *a).physical_name
        rq = escape_identifier(rt)
        con.execute(
            f"CREATE OR REPLACE TABLE {out_q} AS SELECT COALESCE(CAST(c.cluster_id AS VARCHAR), CAST({uj} AS VARCHAR)) AS cluster_id, {cs_u} FROM {nt_q} u LEFT JOIN {rq} c ON CAST({uj} AS VARCHAR) = CAST(c.unique_id AS VARCHAR)"  # noqa: S608
        )
    finally:
        _c.drop_sdfs(ns, es, force=True)
        _drop_tbls(con, rt, getattr(ns, "physical_name", ""), getattr(es, "physical_name", ""))
        _c.drop_created_tables(con, api)


def cluster_single_best_links_standalone(
    con: _Con,
    nodes_table: str,
    edges_table: str,
    output_table_name: str,
    *,
    seed: int = 42,
    is_multisource: bool | None = None,
    **kw: Any,
) -> None:
    raw_ties = kw.get("ties_method")
    ties = "lowest_id" if raw_ties is None else str(raw_ties)
    if ties not in _VALID_TIES:
        raise ValueError(f"Unsupported ties_method {ties!r}; expected one of {sorted(_VALID_TIES)}")
    raw = getattr(con, "_raw", con)
    out_q, nt_q, et_q = (
        escape_identifier(output_table_name),
        escape_identifier(nodes_table),
        escape_identifier(edges_table),
    )
    nc = {str(r[0]).lower() for r in con.execute(f"DESCRIBE {nt_q}").fetchall()}
    ec = {str(r[0]).lower() for r in con.execute(f"DESCRIBE {et_q}").fetchall()}
    hs = "source_dataset" in nc and "source_dataset_l" in ec and "source_dataset_r" in ec
    n_uid = qualify_uid_sql("unique_id", "source_dataset") if hs else "unique_id"
    e_ul = qualify_uid_sql("unique_id_l", "source_dataset_l") if hs else "unique_id_l"
    e_ur = qualify_uid_sql("unique_id_r", "source_dataset_r") if hs else "unique_id_r"
    cnt = con.execute(f"SELECT COUNT(*) FROM {et_q} WHERE {e_ul} != {e_ur}").fetchone()  # noqa: S608
    if not cnt or int(cnt[0]) == 0:
        con.execute(
            f"CREATE OR REPLACE TABLE {out_q} AS SELECT CAST({n_uid} AS VARCHAR) AS cluster_id, {_cols_sql(con, nt_q)} FROM {nt_q}"  # noqa: S608
        )
        return
    is_single_dedupe = _is_single_source_dedupe(is_multisource, kw.get("link_type"))
    raw_srcs, raw_src_sql = _resolve_sbl_sources(
        con,
        nt_q,
        et_q,
        n_uid,
        e_ul,
        e_ur,
        hs=hs,
        is_single_dedupe=is_single_dedupe,
        node_has_src=("source_dataset" in nc),
    )
    sbl_srcs, src_sql = _sanitize_sbl_sources(raw_srcs, raw_src_sql) if raw_srcs else (["0", "1"], "")
    is_two_src = len(sbl_srcs) == 2 and bool(src_sql)
    try:
        edge_ord_sql = _prepare_sbl_tables(
            con,
            nt_q,
            et_q,
            n_uid,
            e_ul,
            e_ur,
            ties,
            ec,
            seed=int(seed),
            src_sql=src_sql,
            build_edges=bool(src_sql) and not is_two_src,
        )
        uj = qualify_uid_sql("u.unique_id", "u.source_dataset") if hs else "u.unique_id"
        cs_u = _cols_sql(con, nt_q, "u")
        if not src_sql:
            _cluster_sbl_single_source(con, raw, out_q, nt_q, uj, cs_u, edge_ord_sql)
            return
        if is_two_src:
            raw_thr = kw.get("threshold_match_weight")
            _cluster_sbl_bipartite_exact(
                con, raw, out_q, nt_q, n_uid, uj, cs_u, sbl_srcs[0], ties, None if raw_thr is None else float(raw_thr)
            )
            return
        _cluster_sbl_multisource_splink(con, raw, out_q, nt_q, n_uid, uj, cs_u, sbl_srcs, ties)
    finally:
        _c.drop_sdfs(force=True)
        _drop_tbls(con, *_SBL_TMPS)


def _singletons(con: _Con, out_q: str, nid_q: str, all_nodes: str | None) -> None:
    if all_nodes:
        aq = escape_identifier(all_nodes)
        q = f"CREATE OR REPLACE TEMP TABLE {out_q} AS SELECT {nid_q} AS node_id, {nid_q} AS cluster_id FROM (SELECT DISTINCT {nid_q} FROM {aq})"  # noqa: S608
    else:
        q = f"CREATE OR REPLACE TEMP TABLE {out_q} (node_id VARCHAR, cluster_id VARCHAR)"
    con.execute(q)


def cluster_active_nodes_standalone(
    con: _Con,
    active_nodes_table: str | None = None,
    active_edges_table: str = "",
    output_table_name: str = "clusters",
    **kw: Any,
) -> None:
    all_n, nid = kw.get("all_nodes_table"), str(kw.get("node_id_column_name", "unique_id"))
    el, er = (
        str(kw.get("edge_id_column_name_left", "unique_id_l")),
        str(kw.get("edge_id_column_name_right", "unique_id_r")),
    )
    raw, out_q, nid_q = getattr(con, "_raw", con), escape_identifier(output_table_name), escape_identifier(nid)
    if not active_edges_table:
        _singletons(con, out_q, nid_q, all_n)
        return
    tok = uuid.uuid4().hex[:8]
    e_ns, a_nd = f"_fused_active_edges_{tok}", f"_fused_active_nodes_{tok}"
    eq, aq = escape_identifier(e_ns), escape_identifier(a_nd)
    aet_q, el_q, er_q = map(escape_identifier, (active_edges_table, el, er))
    con.execute(f"CREATE OR REPLACE TEMP TABLE {eq} AS SELECT {el_q}, {er_q} FROM {aet_q} WHERE {el_q} != {er_q}")  # noqa: S608
    qn = (
        f"CREATE OR REPLACE TEMP TABLE {aq} AS SELECT DISTINCT {nid_q} FROM {escape_identifier(str(active_nodes_table))} WHERE CAST({nid_q} AS VARCHAR) IN (SELECT CAST({el_q} AS VARCHAR) FROM {eq} UNION SELECT CAST({er_q} AS VARCHAR) FROM {eq})"  # noqa: S608
        if active_nodes_table
        else f"CREATE OR REPLACE TEMP TABLE {aq} AS SELECT DISTINCT {nid_q} FROM (SELECT {el_q} AS {nid_q} FROM {eq} UNION ALL SELECT {er_q} AS {nid_q} FROM {eq})"  # noqa: S608
    )
    con.execute(qn)
    if not (cnt := con.execute(f"SELECT COUNT(*) FROM {aq}").fetchone()) or int(cnt[0]) == 0:  # noqa: S608
        _singletons(con, out_q, nid_q, all_n)
        _drop_tbls(con, a_nd, e_ns)
        return
    api = DuckDBAPI(connection=raw)
    ns = api.register(raw.table(a_nd), table_name=f"__splink__input_table_0_{tok}")
    es = api.register(raw.table(e_ns), table_name=f"__splink__input_table_1_{tok}")
    ckw: dict[str, Any] = {
        "db_api": api,
        "node_id_column_name": nid,
        "edge_id_column_name_left": el,
        "edge_id_column_name_right": er,
        "threshold_match_probability": None,
        "threshold_match_weight": None,
    }
    cl_df = None
    try:
        cl_df = _standalone_cluster(ns, es, **ckw)
        rq = escape_identifier(cl_df.physical_name)
        bsql = f"SELECT {nid_q} AS node_id, MIN({nid_q}) OVER (PARTITION BY cluster_id) AS cluster_id FROM {rq}"  # noqa: S608
        qf = (
            f"CREATE OR REPLACE TEMP TABLE {out_q} AS {bsql} UNION ALL SELECT s.{nid_q} AS node_id, s.{nid_q} AS cluster_id FROM (SELECT DISTINCT {nid_q} FROM {escape_identifier(all_n)}) s WHERE NOT EXISTS (SELECT 1 FROM {aq} a WHERE CAST(a.{nid_q} AS VARCHAR) = CAST(s.{nid_q} AS VARCHAR))"  # noqa: S608
            if all_n
            else f"CREATE OR REPLACE TEMP TABLE {out_q} AS {bsql}"
        )
        con.execute(qf)
    finally:
        _c.drop_sdfs(cl_df, ns, es, force=True)
        _drop_tbls(
            con,
            getattr(cl_df, "physical_name", ""),
            a_nd,
            e_ns,
            getattr(ns, "physical_name", ""),
            getattr(es, "physical_name", ""),
        )
        _c.drop_created_tables(con, api)


def _gm_join_exprs(con: _Con, ct_q: str, et_q: str) -> tuple[str, str, str, str, str]:
    c_cols = {str(r[0]).lower() for r in con.execute(f"DESCRIBE {ct_q}").fetchall()}
    node_col = "node_id" if "node_id" in c_cols else "unique_id"
    node_id_q = escape_identifier(node_col)
    e_cols = {str(r[0]).lower() for r in con.execute(f"DESCRIBE {et_q}").fetchall()}
    use_src = "source_dataset_l" in e_cols and "source_dataset_r" in e_cols and "source_dataset" in c_cols
    el_col, er_col = (
        ("node_id_l" if "node_id_l" in e_cols else "unique_id_l"),
        ("node_id_r" if "node_id_r" in e_cols else "unique_id_r"),
    )
    n_expr = qualify_uid_sql(node_id_q, "source_dataset") if use_src else node_id_q
    e_ul = qualify_uid_sql(f"e.{el_col}", "e.source_dataset_l") if use_src else f"CAST(e.{el_col} AS VARCHAR)"
    e_ur = qualify_uid_sql(f"e.{er_col}", "e.source_dataset_r") if use_src else f"CAST(e.{er_col} AS VARCHAR)"
    cl_u = qualify_uid_sql(f"cl.{node_col}", "cl.source_dataset") if use_src else f"CAST(cl.{node_col} AS VARCHAR)"
    cr_u = qualify_uid_sql(f"cr.{node_col}", "cr.source_dataset") if use_src else f"CAST(cr.{node_col} AS VARCHAR)"
    return n_expr, e_ul, e_ur, f"{cl_u} = {e_ul}", f"{cr_u} = {e_ur}"


def _empty_multi_gm_result(
    con: _Con, clusters_table: str, edges_table: str, ct_q: str, et_q: str, tok: str, drops: list[str], *, has_sng: bool
) -> tuple[str, str, str | None, dict[Any, float], list[str]]:
    _drop_tbls(con, *drops)
    if has_sng:
        cs_e0, es_e0 = f"_fused_gm_sub_clust_{tok}", f"_fused_gm_sub_edges_{tok}"
        con.execute(
            f'CREATE OR REPLACE TEMP TABLE "{cs_e0}" AS SELECT {_cols_sql(con, ct_q)} FROM {ct_q} WHERE 1=0; CREATE OR REPLACE TEMP TABLE "{es_e0}" AS SELECT {_cols_sql(con, et_q)} FROM {et_q} WHERE 1=0;'  # noqa: S608
        )
        return cs_e0, es_e0, None, {}, [cs_e0, es_e0]
    return clusters_table, edges_table, None, {}, []


def _build_gm_intra_tables(
    con: _Con,
    ct_q: str,
    et_q: str,
    hn_t: str,
    tok: str,
    drops: list[str],
    *,
    e_ul: str,
    e_ur: str,
    jl: str,
    jr: str,
    need_ec: bool,
) -> tuple[str, str, str]:
    mc_t, ie_t, hs_t = f"_fused_gm_mc_{tok}", f"_fused_gm_ie_{tok}", f"_fused_gm_hs_{tok}"
    cs_c, cs_e = _cols_sql(con, ct_q, "c"), _cols_sql(con, et_q, "e")
    con.execute(
        f'CREATE OR REPLACE TEMP TABLE "{mc_t}" AS SELECT {cs_c} FROM {ct_q} c JOIN "{hn_t}" n ON CAST(c.cluster_id AS VARCHAR) = n.cid WHERE n.n_nodes > 1'  # noqa: S608
    )
    drops.append(mc_t)
    pair_col = (
        f"CASE WHEN {e_ul} <= {e_ur} THEN {e_ul} || '|' || {e_ur} ELSE {e_ur} || '|' || {e_ul} END"
        if need_ec
        else "NULL::VARCHAR"
    )
    con.execute(
        f'CREATE OR REPLACE TEMP TABLE "{ie_t}" AS SELECT CAST(cl.cluster_id AS VARCHAR) AS __gm_cid, ({e_ul} != {e_ur}) AS __gm_ns, {pair_col} AS __gm_pair, {cs_e} '  # noqa: S608
        f'FROM {et_q} e JOIN "{mc_t}" cl ON {jl} JOIN "{mc_t}" cr ON {jr} WHERE cl.cluster_id = cr.cluster_id'
    )
    drops.append(ie_t)
    ec_agg = "COUNT(DISTINCT CASE WHEN __gm_ns THEN __gm_pair END)::BIGINT" if need_ec else "0::BIGINT"
    con.execute(
        f'CREATE OR REPLACE TEMP TABLE "{hs_t}" AS '  # noqa: S608
        f'WITH he AS (SELECT __gm_cid AS cid, COUNT(*) FILTER (WHERE __gm_ns)::BIGINT AS raw_ec, {ec_agg} AS n_edges FROM "{ie_t}" GROUP BY __gm_cid) '
        f'SELECT n.rc, n.cid, n.n_nodes, COALESCE(e.raw_ec, 0)::BIGINT AS raw_ec, COALESCE(e.n_edges, 0)::BIGINT AS n_edges FROM "{hn_t}" n LEFT JOIN he e ON n.cid = e.cid WHERE n.n_nodes > 1'
    )
    drops.append(hs_t)
    return mc_t, ie_t, hs_t


def _finalize_gm_subtables(
    con: _Con,
    clusters_table: str,
    edges_table: str,
    mc_t: str,
    ie_t: str,
    hs_t: str,
    tok: str,
    hb_cids: list[str],
    hb_dens: dict[Any, float],
    drops: list[str],
    *,
    hb_limit: int,
    hb_edge_limit: int,
    has_sng: bool,
    build_cstats: bool,
) -> tuple[str, str, str | None, dict[Any, float], list[str]]:
    cstats_t: str | None = None
    out_drops: list[str] = []
    if build_cstats:
        cstats_t = f"_fused_gm_cstats_{tok}"
        con.execute(
            f'CREATE OR REPLACE TEMP TABLE "{cstats_t}" AS '  # noqa: S608
            f"SELECT rc, cid, n_nodes, n_edges, "
            f"LEAST(1.0, GREATEST(0.0, 2.0 * n_edges::DOUBLE / (n_nodes::DOUBLE * (n_nodes::DOUBLE - 1.0)))) AS density, "
            f"(n_nodes >= 3 AND n_edges = (n_nodes * (n_nodes - 1)) // 2) AS is_clique "
            f'FROM "{hs_t}" WHERE n_nodes <= {hb_limit} AND raw_ec <= {hb_edge_limit}'
        )
        out_drops.append(cstats_t)
    if not hb_cids and not has_sng and not build_cstats:
        _drop_tbls(con, *drops)
        return clusters_table, edges_table, None, {}, []
    ie_cols = _cols_sql(
        con, f'"{ie_t}"', exclude={"__gm_ns", "__gm_pair"} if build_cstats else {"__gm_cid", "__gm_ns", "__gm_pair"}
    )
    if not hb_cids:
        cs_out = mc_t if has_sng else clusters_table
        es_out = f"_fused_gm_sub_edges_{tok}"
        con.execute(f'CREATE OR REPLACE TEMP TABLE "{es_out}" AS SELECT {ie_cols} FROM "{ie_t}"')  # noqa: S608
        _drop_tbls(con, *(t for t in drops if t != cs_out))
        out_drops.extend([*([mc_t] if has_sng else ()), es_out])
        return cs_out, es_out, cstats_t, hb_dens, out_drops
    hb_t, cs_out, es_out = f"_fused_gm_hb_{tok}", f"_fused_gm_sub_clust_{tok}", f"_fused_gm_sub_edges_{tok}"
    con.execute(f'CREATE OR REPLACE TEMP TABLE "{hb_t}" AS SELECT UNNEST(?::VARCHAR[]) AS cluster_id', [hb_cids])
    con.execute(
        f'CREATE OR REPLACE TEMP TABLE "{cs_out}" AS SELECT {_cols_sql(con, f"{escape_identifier(mc_t)}", "c")} FROM "{mc_t}" c WHERE CAST(c.cluster_id AS VARCHAR) NOT IN (SELECT cluster_id FROM "{hb_t}" WHERE cluster_id IS NOT NULL); '  # noqa: S608
        f'CREATE OR REPLACE TEMP TABLE "{es_out}" AS SELECT {ie_cols} FROM "{ie_t}" WHERE __gm_cid NOT IN (SELECT cluster_id FROM "{hb_t}" WHERE cluster_id IS NOT NULL);'
    )
    _drop_tbls(con, *drops)
    out_drops.extend([hb_t, cs_out, es_out])
    return cs_out, es_out, cstats_t, hb_dens, out_drops


def _prepare_gm_single_pass(
    con: _Con,
    clusters_table: str,
    edges_table: str,
    hairball_node_cutoff: int = 500,
    *,
    include_cluster_density: bool = True,
    build_cstats: bool = False,
) -> tuple[str, str, str | None, dict[Any, float], list[str]]:
    hb_limit = max(1, int(hairball_node_cutoff))
    hb_edge_limit = max(5000, hb_limit * 10)
    ct_q, et_q = escape_identifier(clusters_table), escape_identifier(edges_table)
    tok = uuid.uuid4().hex[:8]
    hn_t = f"_fused_gm_hn_{tok}"
    drops: list[str] = []
    hb_cids, hb_dens = list[str](), dict[Any, float]()
    try:
        n_expr, e_ul, e_ur, jl, jr = _gm_join_exprs(con, ct_q, et_q)
        con.execute(
            f'CREATE OR REPLACE TEMP TABLE "{hn_t}" AS SELECT cluster_id AS rc, CAST(cluster_id AS VARCHAR) AS cid, COUNT(DISTINCT {n_expr})::BIGINT AS n_nodes FROM {ct_q} GROUP BY cluster_id'  # noqa: S608
        )
        drops.append(hn_t)
        sng_row = con.execute(
            f'SELECT EXISTS(SELECT 1 FROM "{hn_t}" WHERE n_nodes <= 1), EXISTS(SELECT 1 FROM "{hn_t}" WHERE n_nodes > 1)'  # noqa: S608
        ).fetchone()
        has_sng = bool(sng_row and sng_row[0])
        if not (sng_row and sng_row[1]):
            return _empty_multi_gm_result(con, clusters_table, edges_table, ct_q, et_q, tok, drops, has_sng=has_sng)
        mc_t, ie_t, hs_t = _build_gm_intra_tables(
            con,
            ct_q,
            et_q,
            hn_t,
            tok,
            drops,
            e_ul=e_ul,
            e_ur=e_ur,
            jl=jl,
            jr=jr,
            need_ec=build_cstats or include_cluster_density,
        )
        for rc, cid, v, e in _iter_rows(
            con,
            f'SELECT rc, cid, n_nodes, n_edges FROM "{hs_t}" WHERE n_nodes > {hb_limit} OR raw_ec > {hb_edge_limit}',  # noqa: S608
        ):
            hb_cids.append(str(cid))
            if include_cluster_density:
                mx = float(v) * (float(v) - 1.0) / 2.0
                hb_dens[rc] = hb_dens[str(cid)] = round(min(1.0, max(0.0, float(e) / mx)) if mx > 0 else 1.0, 4)
    except Exception as exc:
        _drop_tbls(con, *drops)
        if build_cstats:
            raise
        logger.warning("Failed filtering hairball subtables: %s", exc)
        return clusters_table, edges_table, None, {}, []
    return _finalize_gm_subtables(
        con,
        clusters_table,
        edges_table,
        mc_t,
        ie_t,
        hs_t,
        tok,
        hb_cids,
        hb_dens,
        drops,
        hb_limit=hb_limit,
        hb_edge_limit=hb_edge_limit,
        has_sng=has_sng,
        build_cstats=build_cstats,
    )


def _filter_hairball_subtables(
    con: _Con,
    clusters_table: str,
    edges_table: str,
    hairball_node_cutoff: int = 500,
    *,
    include_cluster_density: bool = True,
) -> tuple[str, str, dict[Any, float], list[str]]:
    cs, es, _, hb_dens, drops = _prepare_gm_single_pass(
        con,
        clusters_table,
        edges_table,
        hairball_node_cutoff=hairball_node_cutoff,
        include_cluster_density=include_cluster_density,
        build_cstats=False,
    )
    return cs, es, hb_dens, drops


def _adapt_gm_subtables(con: _Con, cs: str, es: str, drop_tbls: list[str]) -> tuple[str, str]:
    cs_q, es_q = escape_identifier(cs), escape_identifier(es)
    cs_cols = {str(r[0]).lower() for r in con.execute(f"DESCRIBE {cs_q}").fetchall()}
    es_cols = {str(r[0]).lower() for r in con.execute(f"DESCRIBE {es_q}").fetchall()}
    use_src = "source_dataset" in cs_cols and "source_dataset_l" in es_cols and "source_dataset_r" in es_cols
    need_cs_uid = "unique_id" not in cs_cols and "node_id" in cs_cols
    if use_src or need_cs_uid:
        c_node = "node_id" if need_cs_uid else "unique_id"
        uid_e = qualify_uid_sql(c_node, "source_dataset") if use_src else escape_identifier(c_node)
        base_cs = _cols_sql(con, cs_q, exclude={"unique_id"})
        cs_sel = f"{base_cs}, {uid_e} AS unique_id" if base_cs else f"{uid_e} AS unique_id"
        cs_adapt = f"_fused_gm_cs_adapt_{uuid.uuid4().hex[:8]}"
        con.execute(f'CREATE OR REPLACE TEMP VIEW "{cs_adapt}" AS SELECT {cs_sel} FROM {cs_q}')  # noqa: S608
        cs = cs_adapt
        drop_tbls.append(cs_adapt)
    need_uid_l, need_uid_r, need_prob = (
        "unique_id_l" not in es_cols and "node_id_l" in es_cols,
        "unique_id_r" not in es_cols and "node_id_r" in es_cols,
        "match_probability" not in es_cols,
    )
    if use_src or need_uid_l or need_uid_r or need_prob:
        el_col, er_col = ("node_id_l" if need_uid_l else "unique_id_l"), ("node_id_r" if need_uid_r else "unique_id_r")
        excl_es: set[str] = set()
        es_extra: list[str] = []
        if use_src or need_uid_l:
            excl_es.add("unique_id_l")
            es_extra.append(
                f"{qualify_uid_sql(el_col, 'source_dataset_l') if use_src else escape_identifier(el_col)} AS unique_id_l"
            )
        if use_src or need_uid_r:
            excl_es.add("unique_id_r")
            es_extra.append(
                f"{qualify_uid_sql(er_col, 'source_dataset_r') if use_src else escape_identifier(er_col)} AS unique_id_r"
            )
        if need_prob:
            es_extra.append(
                "1.0 / (1.0 + POW(2.0, -COALESCE(match_weight, 0.0))) AS match_probability"
                if "match_weight" in es_cols
                else "1.0::DOUBLE AS match_probability"
            )
        base_es = _cols_sql(con, es_q, exclude=excl_es)
        es_sel = ", ".join([base_es, *es_extra]) if base_es else ", ".join(es_extra)
        es_adapt = f"_fused_gm_es_adapt_{uuid.uuid4().hex[:8]}"
        con.execute(f'CREATE OR REPLACE TEMP VIEW "{es_adapt}" AS SELECT {es_sel} FROM {es_q}')  # noqa: S608
        es = es_adapt
        drop_tbls.append(es_adapt)
    return cs, es


def _read_splink_gm_outputs(
    con: _Con,
    gm: Any,
    include_node_centrality: bool,
    cent: dict[Any, float],
    dens: dict[Any, float],
    bridges: list[tuple[Any, Any]],
    *,
    include_cluster_density: bool = True,
) -> None:
    if include_cluster_density:
        cl_q = escape_identifier(gm.clusters.physical_name)
        q_cl = f"SELECT cluster_id, CASE WHEN density IS NULL THEN 1.0 ELSE LEAST(1.0, GREATEST(0.0, CAST(density AS DOUBLE))) END FROM {cl_q} WHERE COALESCE(n_nodes, 0) > 1"  # noqa: S608
        for cid, rd in _iter_rows(con, q_cl):
            dens[cid] = float(rd)
    if include_node_centrality:
        nd_q = escape_identifier(gm.nodes.physical_name)
        for cuid, ncv in _iter_rows(con, f"SELECT composite_unique_id, node_centrality FROM {nd_q}"):  # noqa: S608
            cent[cuid] = round(float(ncv or 0.0), 4)
    ed_q = escape_identifier(gm.edges.physical_name)
    for u, v in _iter_rows(con, f"SELECT composite_unique_id_l, composite_unique_id_r FROM {ed_q} WHERE is_bridge"):  # noqa: S608
        bridges.append((u, v) if str(u) <= str(v) else (v, u))


def _has_rows(con: _Con, tbl: str) -> bool:
    return con.execute(f"SELECT 1 FROM {escape_identifier(tbl)} LIMIT 1").fetchone() is not None  # noqa: S608


def _run_splink_gm(
    con: _Con,
    cs: str,
    es: str,
    *,
    include_node_centrality: bool,
    include_cluster_density: bool,
    cent: dict[Any, float],
    dens: dict[Any, float],
    bridges: list[tuple[Any, Any]],
) -> None:
    lnk = create_splink_linker(con, cs, {"link_type": "dedupe_only", "comparisons": []}, validate_settings=False)
    dp: Any = None
    dc: Any = None
    gm: Any = None
    try:
        dp = cast("_c.SplinkDataFrame", cast("Any", lnk)._table_to_splink_dataframe(es, es))
        dc = cast("_c.SplinkDataFrame", cast("Any", lnk)._table_to_splink_dataframe(cs, cs))
        gm = lnk.clustering.compute_graph_metrics(dp, dc, threshold_match_probability=0.0)
        _read_splink_gm_outputs(
            con, gm, include_node_centrality, cent, dens, bridges, include_cluster_density=include_cluster_density
        )
    finally:
        if gm is not None:
            _c.drop_sdfs(getattr(gm, "nodes", None), getattr(gm, "edges", None), getattr(gm, "clusters", None))
        _c.drop_sdfs(dp, dc)
        _c.drop_created_tables(con, lnk)


def _fill_clique_metrics(
    con: _Con,
    cs: str,
    cstats: str,
    *,
    include_node_centrality: bool,
    include_cluster_density: bool,
    cent: dict[Any, float],
    dens: dict[Any, float],
) -> None:
    if include_cluster_density:
        for (rc,) in _iter_rows(con, f'SELECT rc FROM "{cstats}" WHERE is_clique'):  # noqa: S608
            dens[rc] = 1.0
    if include_node_centrality:
        q_nodes = f'SELECT DISTINCT c.unique_id FROM {escape_identifier(cs)} c JOIN "{cstats}" s ON CAST(c.cluster_id AS VARCHAR) = s.cid WHERE s.is_clique'  # noqa: S608
        for (uid,) in _iter_rows(con, q_nodes):
            cent[uid] = 1.0


def _fill_uncovered_density(con: _Con, cstats: str, sel_t: str | None, dens: dict[Any, float]) -> None:
    where = f'NOT is_clique AND cid NOT IN (SELECT cid FROM "{sel_t}")' if sel_t else "NOT is_clique"  # noqa: S608
    for rc, d_val in _iter_rows(con, f'SELECT rc, density FROM "{cstats}" WHERE {where}'):  # noqa: S608
        dens[rc] = float(d_val)


def _select_gm_candidate_clusters(con: _Con, cstats: str, cand_edges: int, drop_tbls: list[str]) -> str:
    sel_t = f"_fused_gm_sel_{uuid.uuid4().hex[:8]}"
    drop_tbls.append(sel_t)
    if cand_edges > int(GM_MAX_NON_CLIQUE_EDGES):
        top_k = max(1, int(GM_TOP_CANDIDATE_CLUSTERS))
        logger.info(
            "Capping igraph graph metrics to top %d non-clique clusters (%d edges > %d limit)",
            top_k,
            cand_edges,
            int(GM_MAX_NON_CLIQUE_EDGES),
        )
        con.execute(
            f'CREATE OR REPLACE TEMP TABLE "{sel_t}" AS SELECT cid, n_edges FROM "{cstats}" WHERE NOT is_clique AND n_edges > 0 '  # noqa: S608
            f"ORDER BY (n_nodes > 20 OR (density < 0.5 AND n_nodes >= 3)) DESC, n_nodes DESC, density ASC, cid ASC LIMIT {top_k}"
        )
    else:
        con.execute(
            f'CREATE OR REPLACE TEMP TABLE "{sel_t}" AS SELECT cid, n_edges FROM "{cstats}" WHERE NOT is_clique AND n_edges > 0'  # noqa: S608
        )
    return sel_t


def _run_splink_gm_batch(
    con: _Con,
    cs: str,
    es: str,
    batch_cids: list[str],
    *,
    include_node_centrality: bool,
    include_cluster_density: bool,
    cent: dict[Any, float],
    dens: dict[Any, float],
    bridges: list[tuple[Any, Any]],
) -> None:
    tok = uuid.uuid4().hex[:8]
    b_ids, b_cs, b_es = f"_fused_gm_bids_{tok}", f"_fused_gm_bcs_{tok}", f"_fused_gm_bes_{tok}"
    cs_q, es_q = escape_identifier(cs), escape_identifier(es)
    cs_cols = _cols_sql(con, cs_q)
    es_cols = _cols_sql(con, es_q, "e", exclude={"__gm_cid"})
    try:
        con.execute(f'CREATE OR REPLACE TEMP TABLE "{b_ids}" AS SELECT UNNEST(?::VARCHAR[]) AS cid', [batch_cids])
        con.execute(
            f'CREATE OR REPLACE TEMP TABLE "{b_cs}" AS SELECT {cs_cols} FROM {cs_q} WHERE CAST(cluster_id AS VARCHAR) IN (SELECT cid FROM "{b_ids}")'  # noqa: S608
        )
        con.execute(
            f'CREATE OR REPLACE TEMP TABLE "{b_es}" AS SELECT {es_cols} FROM {es_q} e WHERE e.__gm_cid IN (SELECT cid FROM "{b_ids}")'  # noqa: S608
        )
        _run_splink_gm(
            con,
            b_cs,
            b_es,
            include_node_centrality=include_node_centrality,
            include_cluster_density=include_cluster_density,
            cent=cent,
            dens=dens,
            bridges=bridges,
        )
    finally:
        _drop_tbls(con, b_ids, b_cs, b_es)


def _execute_gm_batches(
    con: _Con,
    cs: str,
    es: str,
    sel_t: str,
    batch_limit: int,
    *,
    all_covered: bool,
    include_node_centrality: bool,
    include_cluster_density: bool,
    cent: dict[Any, float],
    dens: dict[Any, float],
    bridges: list[tuple[Any, Any]],
) -> None:
    batches: list[list[str]] = []
    cur_cids: list[str] = []
    cur_edges = 0
    for cid, ec in _iter_rows(con, f'SELECT cid, n_edges FROM "{sel_t}" ORDER BY n_edges DESC, cid ASC'):  # noqa: S608
        ec_i = int(ec or 0)
        if cur_cids and cur_edges + ec_i > batch_limit:
            batches.append(cur_cids)
            cur_cids, cur_edges = [], 0
        cur_cids.append(str(cid))
        cur_edges += ec_i
    if cur_cids:
        batches.append(cur_cids)
    if len(batches) == 1 and all_covered:
        es_q = escape_identifier(es)
        es_clean = f"_fused_gm_es_clean_{uuid.uuid4().hex[:8]}"
        con.execute(
            f'CREATE OR REPLACE TEMP VIEW "{es_clean}" AS SELECT {_cols_sql(con, es_q, exclude={"__gm_cid"})} FROM {es_q}'  # noqa: S608
        )
        try:
            _run_splink_gm(
                con,
                cs,
                es_clean,
                include_node_centrality=include_node_centrality,
                include_cluster_density=include_cluster_density,
                cent=cent,
                dens=dens,
                bridges=bridges,
            )
        finally:
            _drop_tbls(con, es_clean)
        return
    for batch_cids in batches:
        _run_splink_gm_batch(
            con,
            cs,
            es,
            batch_cids,
            include_node_centrality=include_node_centrality,
            include_cluster_density=include_cluster_density,
            cent=cent,
            dens=dens,
            bridges=bridges,
        )


def _run_batched_splink_gm(
    con: _Con,
    cs: str,
    es: str,
    stats_tbl: str,
    drop_tbls: list[str],
    *,
    include_node_centrality: bool,
    include_cluster_density: bool,
    cent: dict[Any, float],
    dens: dict[Any, float],
    bridges: list[tuple[Any, Any]],
) -> None:
    row = con.execute(
        f'SELECT COALESCE(SUM(CASE WHEN NOT is_clique AND n_edges > 0 THEN n_edges ELSE 0 END), 0)::BIGINT, COUNT(*)::BIGINT, COUNT(*) FILTER (WHERE NOT is_clique AND n_edges > 0)::BIGINT FROM "{stats_tbl}"'  # noqa: S608
    ).fetchone()
    cand_edges = int(row[0]) if row is not None else 0
    total_clusters = int(row[1]) if row is not None else 0
    cand_clusters = int(row[2]) if row is not None else 0
    _fill_clique_metrics(
        con,
        cs,
        stats_tbl,
        include_node_centrality=include_node_centrality,
        include_cluster_density=include_cluster_density,
        cent=cent,
        dens=dens,
    )
    if cand_edges == 0:
        if include_cluster_density:
            _fill_uncovered_density(con, stats_tbl, None, dens)
        return
    sel_t = _select_gm_candidate_clusters(con, stats_tbl, cand_edges, drop_tbls)
    if include_cluster_density:
        _fill_uncovered_density(con, stats_tbl, sel_t, dens)
    all_covered = total_clusters == cand_clusters and cand_edges <= int(GM_MAX_NON_CLIQUE_EDGES)
    _execute_gm_batches(
        con,
        cs,
        es,
        sel_t,
        max(1, int(GM_BATCH_EDGE_LIMIT)),
        all_covered=all_covered,
        include_node_centrality=include_node_centrality,
        include_cluster_density=include_cluster_density,
        cent=cent,
        dens=dens,
        bridges=bridges,
    )


def compute_splink_graph_metrics(
    con: _Con,
    clusters_table: str,
    edges_table: str,
    *,
    include_node_centrality: bool = True,
    include_cluster_density: bool = True,
    hairball_node_cutoff: int = 500,
) -> tuple[dict[Any, float], list[tuple[Any, Any]], dict[Any, float]]:
    cs, es, cstats, hb_dens, drop_tbls = _prepare_gm_single_pass(
        con,
        clusters_table,
        edges_table,
        hairball_node_cutoff=hairball_node_cutoff,
        include_cluster_density=include_cluster_density,
        build_cstats=True,
    )
    cent, dens, bridges = dict[Any, float](), dict(hb_dens), list[tuple[Any, Any]]()
    try:
        if cstats is not None and _has_rows(con, cs) and _has_rows(con, edges_table):
            cs, es = _adapt_gm_subtables(con, cs, es, drop_tbls)
            _run_batched_splink_gm(
                con,
                cs,
                es,
                cstats,
                drop_tbls,
                include_node_centrality=include_node_centrality,
                include_cluster_density=include_cluster_density,
                cent=cent,
                dens=dens,
                bridges=bridges,
            )
    finally:
        _drop_tbls(con, *drop_tbls)
    return cent, sorted(bridges, key=lambda b: (str(b[0]), str(b[1]))), dens
