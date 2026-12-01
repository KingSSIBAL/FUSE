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


_SBL_TMPS = ("_fused_sbl_raw", "_fused_sbl_valid", "_fused_sbl_rem", "_fused_sbl_rnd", "_fused_sbl_low", "_fused_sbl_nodes", "_fused_sbl_edges")
_VALID_TIES = frozenset({"drop", "lowest_id", "highest_weight", "random"})


def _sbl_score_exprs(ec: set[str]) -> tuple[str, str]:
    has_mw, has_mp = "match_weight" in ec, "match_probability" in ec
    w_expr = "MAX(COALESCE(match_weight, 0.0))" if has_mw else ("MAX(COALESCE(match_probability, 0.5))" if has_mp else "0.0::DOUBLE")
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
        return valid_sql, "w DESC, b ASC", mp_sql
    if ties == "random":
        valid_sql = f"CREATE OR REPLACE TEMP TABLE _fused_sbl_valid AS SELECT u, v, w, p, hash(u, v, {int(seed)}) AS tb FROM _fused_sbl_raw"
        mp_sql = "0.5 + 0.5 * (1.0 - ROW_NUMBER() OVER (ORDER BY e.w DESC, e.tb ASC, e.u ASC, e.v ASC)::DOUBLE / (COUNT(*) OVER () + 2.0)::DOUBLE)"
        return valid_sql, "w DESC, tb ASC, b ASC", mp_sql
    if ties == "highest_weight":
        valid_sql = "CREATE OR REPLACE TEMP TABLE _fused_sbl_valid AS SELECT u, v, w, p, 0::UBIGINT AS tb FROM _fused_sbl_raw"
        mp_sql = "0.5 + 0.5 * (1.0 - ROW_NUMBER() OVER (ORDER BY e.w DESC, e.p DESC, e.v DESC, e.u DESC)::DOUBLE / (COUNT(*) OVER () + 2.0)::DOUBLE)"
        return valid_sql, "w DESC, p DESC, b DESC", mp_sql
    valid_sql = "CREATE OR REPLACE TEMP TABLE _fused_sbl_valid AS SELECT u, v, w, p, 0::UBIGINT AS tb FROM _fused_sbl_raw"
    mp_sql = "0.5 + 0.5 * (1.0 - DENSE_RANK() OVER (ORDER BY e.w DESC)::DOUBLE / (COUNT(*) OVER () + 2.0)::DOUBLE)"
    return valid_sql, "w DESC, b ASC", mp_sql


_SBL_SAFE_SRC_RE = re.compile(r"^[A-Za-z0-9_]+$")


def _resolve_sbl_sources(con: _Con, nt_q: str, et_q: str, n_uid: str, e_ul: str, e_ur: str, *, hs: bool) -> tuple[list[str], str]:
    if hs:
        q = (
            f"SELECT DISTINCT s FROM ("
            f"SELECT TRIM(CAST(source_dataset AS VARCHAR)) AS s FROM {nt_q} "
            f"UNION SELECT TRIM(CAST(source_dataset_l AS VARCHAR)) AS s FROM {et_q} "
            f"UNION SELECT TRIM(CAST(source_dataset_r AS VARCHAR)) AS s FROM {et_q}"
            f") WHERE s IS NOT NULL AND s != ''"
        )
        srcs = sorted(str(r[0]) for r in con.execute(q).fetchall())
        if len(srcs) >= 2:
            return srcs, "TRIM(CAST(source_dataset AS VARCHAR))"
        return [], ""
    bad_colon = con.execute(
        f"SELECT 1 FROM {nt_q} WHERE {n_uid} IS NOT NULL AND strpos(CAST({n_uid} AS VARCHAR), ':') <= 1 "
        f"UNION ALL SELECT 1 FROM {et_q} WHERE {e_ul} != {e_ur} AND ("
        f"strpos(CAST({e_ul} AS VARCHAR), ':') <= 1 OR strpos(CAST({e_ur} AS VARCHAR), ':') <= 1"
        f") LIMIT 1"
    ).fetchone()
    if bad_colon is not None:
        return [], ""
    pq = (
        f"SELECT DISTINCT p FROM ("
        f"SELECT split_part(CAST({n_uid} AS VARCHAR), ':', 1) AS p FROM {nt_q} WHERE {n_uid} IS NOT NULL "
        f"UNION SELECT split_part(CAST({e_ul} AS VARCHAR), ':', 1) AS p FROM {et_q} WHERE {e_ul} IS NOT NULL "
        f"UNION SELECT split_part(CAST({e_ur} AS VARCHAR), ':', 1) AS p FROM {et_q} WHERE {e_ur} IS NOT NULL"
        f") WHERE p IS NOT NULL AND p != ''"
    )
    psrcs = sorted(str(r[0]) for r in con.execute(pq).fetchall())
    if len(psrcs) >= 2:
        return psrcs, f"split_part(CAST({n_uid} AS VARCHAR), ':', 1)"
    return [], ""


def _sanitize_sbl_sources(srcs: list[str], src_sql: str) -> tuple[list[str], str]:
    if all(_SBL_SAFE_SRC_RE.fullmatch(s) for s in srcs):
        return srcs, src_sql
    safe = [f"s_{i}" for i in range(len(srcs))]
    branches = " ".join(f"WHEN {src_sql} = {sql_str(raw_s)} THEN '{alias}'" for raw_s, alias in zip(srcs, safe, strict=True))
    return safe, f"CASE {branches} ELSE 's_0' END"


def _prepare_sbl_tables(con: _Con, nt_q: str, et_q: str, n_uid: str, e_ul: str, e_ur: str, ties: str, ec: set[str], seed: int = 42, *, src_sql: str = "") -> None:
    w_expr, p_expr = _sbl_score_exprs(ec)
    con.execute(f"CREATE OR REPLACE TEMP TABLE _fused_sbl_raw AS SELECT LEAST({e_ul}, {e_ur}) AS u, GREATEST({e_ul}, {e_ur}) AS v, {w_expr} AS w, {p_expr} AS p FROM {et_q} WHERE {e_ul} != {e_ur} GROUP BY 1, 2")
    valid_sql, ord_sql, mp = _sbl_mode_clauses(ties, seed=seed)
    if src_sql:
        ms_valid = "CREATE OR REPLACE TEMP TABLE _fused_sbl_valid AS SELECT u, v, w, p, 0::UBIGINT AS tb FROM _fused_sbl_raw" if ties == "drop" else valid_sql
        con.execute(ms_valid)
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE _fused_sbl_nodes AS SELECT {n_uid} AS unique_id, MIN({src_sql}) AS source_dataset FROM {nt_q} GROUP BY 1; "
            "CREATE OR REPLACE TEMP TABLE _fused_sbl_edges AS "
            "SELECT e.u AS unique_id_l, e.v AS unique_id_r, nl.source_dataset AS source_dataset_l, "
            f"nr.source_dataset AS source_dataset_r, {mp} AS match_probability "
            "FROM _fused_sbl_valid e JOIN _fused_sbl_nodes nl ON e.u = nl.unique_id JOIN _fused_sbl_nodes nr ON e.v = nr.unique_id "
            "WHERE nl.source_dataset != nr.source_dataset;"
        )
        return
    con.execute(valid_sql)
    con.execute("CREATE OR REPLACE TEMP TABLE _fused_sbl_rem AS SELECT u, v, w, p, tb FROM _fused_sbl_valid")
    con.execute("CREATE OR REPLACE TEMP TABLE _fused_sbl_low AS SELECT u AS low_uid FROM _fused_sbl_rem WHERE 1=0")
    while True:
        con.execute(
            "CREATE OR REPLACE TEMP TABLE _fused_sbl_rnd AS "
            "WITH dr AS (SELECT u AS a, v AS b, w, p, tb FROM _fused_sbl_rem UNION ALL SELECT v AS a, u AS b, w, p, tb FROM _fused_sbl_rem), "
            f"rk AS (SELECT a, b, ROW_NUMBER() OVER (PARTITION BY a ORDER BY {ord_sql}) AS rn FROM dr) "
            "SELECT r1.a AS u, r1.b AS v FROM rk r1 JOIN rk r2 ON r1.a = r2.b AND r1.b = r2.a "
            "WHERE r1.rn = 1 AND r2.rn = 1 AND r1.a < r1.b"
        )
        if not (rc := con.execute("SELECT COUNT(*) FROM _fused_sbl_rnd").fetchone()) or int(rc[0]) == 0:
            break
        con.execute("INSERT INTO _fused_sbl_low SELECT u FROM _fused_sbl_rnd")
        con.execute("DELETE FROM _fused_sbl_rem WHERE u IN (SELECT u FROM _fused_sbl_rnd UNION ALL SELECT v FROM _fused_sbl_rnd) OR v IN (SELECT u FROM _fused_sbl_rnd UNION ALL SELECT v FROM _fused_sbl_rnd)")
    con.execute(
        "CREATE OR REPLACE TEMP TABLE _fused_sbl_nodes AS "
        "SELECT n.unique_id, CASE WHEN m.low_uid IS NOT NULL THEN '0' ELSE '1' END AS source_dataset "
        f"FROM (SELECT DISTINCT {n_uid} AS unique_id FROM {nt_q}) n LEFT JOIN _fused_sbl_low m ON n.unique_id = m.low_uid; "
        "CREATE OR REPLACE TEMP TABLE _fused_sbl_edges AS "
        "SELECT e.u AS unique_id_l, e.v AS unique_id_r, nl.source_dataset AS source_dataset_l, "
        f"nr.source_dataset AS source_dataset_r, {mp} AS match_probability "
        "FROM _fused_sbl_valid e JOIN _fused_sbl_nodes nl ON e.u = nl.unique_id JOIN _fused_sbl_nodes nr ON e.v = nr.unique_id;"
    )


def cluster_single_best_links_standalone(con: _Con, nodes_table: str, edges_table: str, output_table_name: str, *, seed: int = 42, **kw: Any) -> None:
    raw_ties = kw.get("ties_method")
    ties = "lowest_id" if raw_ties is None else str(raw_ties)
    if ties not in _VALID_TIES:
        raise ValueError(f"Unsupported ties_method {ties!r}; expected one of {sorted(_VALID_TIES)}")
    raw = getattr(con, "_raw", con)
    api = DuckDBAPI(connection=raw)
    out_q = escape_identifier(output_table_name)
    nt_q = escape_identifier(nodes_table)
    et_q = escape_identifier(edges_table)
    nc = {str(r[0]).lower() for r in con.execute(f"DESCRIBE {nt_q}").fetchall()}
    ec = {str(r[0]).lower() for r in con.execute(f"DESCRIBE {et_q}").fetchall()}
    hs = "source_dataset" in nc and "source_dataset_l" in ec and "source_dataset_r" in ec
    n_uid = qualify_uid_sql("unique_id", "source_dataset") if hs else "unique_id"
    e_ul = qualify_uid_sql("unique_id_l", "source_dataset_l") if hs else "unique_id_l"
    e_ur = qualify_uid_sql("unique_id_r", "source_dataset_r") if hs else "unique_id_r"
    cnt = con.execute(f"SELECT COUNT(*) FROM {et_q} WHERE {e_ul} != {e_ur}").fetchone()
    if not cnt or int(cnt[0]) == 0:
        con.execute(f"CREATE OR REPLACE TABLE {out_q} AS SELECT CAST({n_uid} AS VARCHAR) AS cluster_id, {_cols_sql(con, nt_q)} FROM {nt_q}")
        return
    raw_srcs, raw_src_sql = _resolve_sbl_sources(con, nt_q, et_q, n_uid, e_ul, e_ur, hs=hs)
    sbl_srcs, src_sql = _sanitize_sbl_sources(raw_srcs, raw_src_sql) if raw_srcs else (["0", "1"], "")
    tok = uuid.uuid4().hex[:8]
    ns: Any = None
    es: Any = None
    rt = ""
    try:
        _prepare_sbl_tables(con, nt_q, et_q, n_uid, e_ul, e_ur, ties, ec, seed=int(seed), src_sql=src_sql)
        ec_cnt = con.execute("SELECT COUNT(*) FROM _fused_sbl_edges").fetchone()
        if not ec_cnt or int(ec_cnt[0]) == 0:
            con.execute(f"CREATE OR REPLACE TABLE {out_q} AS SELECT CAST({n_uid} AS VARCHAR) AS cluster_id, {_cols_sql(con, nt_q)} FROM {nt_q}")
            return
        ns = api.register(raw.table("_fused_sbl_nodes"), table_name=f"__splink__input_table_0_{tok}")
        es = api.register(raw.table("_fused_sbl_edges"), table_name=f"__splink__input_table_1_{tok}")
        a = ("unique_id", "source_dataset", "unique_id_l", "unique_id_r", sbl_srcs, ties, api, None)
        rt = _c.one_to_one_clustering(ns, es, *a).physical_name
        uj = qualify_uid_sql("u.unique_id", "u.source_dataset") if hs else "u.unique_id"
        cs_u = _cols_sql(con, nt_q, "u")
        rq = escape_identifier(rt)
        con.execute(f"CREATE OR REPLACE TABLE {out_q} AS SELECT COALESCE(CAST(c.cluster_id AS VARCHAR), CAST({uj} AS VARCHAR)) AS cluster_id, {cs_u} FROM {nt_q} u LEFT JOIN {rq} c ON CAST({uj} AS VARCHAR) = CAST(c.unique_id AS VARCHAR)")
    finally:
        _c.drop_sdfs(ns, es)
        _c.drop_sdfs(ns, es, force=True)
        _drop_tbls(con, rt, *_SBL_TMPS, getattr(ns, "physical_name", ""), getattr(es, "physical_name", ""))
        _c.drop_created_tables(con, api)


def _singletons(con: _Con, out_q: str, nid_q: str, all_nodes: str | None) -> None:
    if all_nodes:
        aq = escape_identifier(all_nodes)
        q = f"CREATE OR REPLACE TEMP TABLE {out_q} AS SELECT {nid_q} AS node_id, {nid_q} AS cluster_id FROM (SELECT DISTINCT {nid_q} FROM {aq})"
    else:
        q = f"CREATE OR REPLACE TEMP TABLE {out_q} (node_id VARCHAR, cluster_id VARCHAR)"
    con.execute(q)


def cluster_active_nodes_standalone(con: _Con, active_nodes_table: str | None = None, active_edges_table: str = "", output_table_name: str = "clusters", **kw: Any) -> None:
    all_n, nid = kw.get("all_nodes_table"), str(kw.get("node_id_column_name", "unique_id"))
    el, er = str(kw.get("edge_id_column_name_left", "unique_id_l")), str(kw.get("edge_id_column_name_right", "unique_id_r"))
    raw, out_q, nid_q = getattr(con, "_raw", con), escape_identifier(output_table_name), escape_identifier(nid)
    if not active_edges_table:
        _singletons(con, out_q, nid_q, all_n)
        return
    tok = uuid.uuid4().hex[:8]
    e_ns, a_nd = f"_fused_active_edges_{tok}", f"_fused_active_nodes_{tok}"
    eq, aq = escape_identifier(e_ns), escape_identifier(a_nd)
    aet_q, el_q, er_q = map(escape_identifier, (active_edges_table, el, er))
    con.execute(f"CREATE OR REPLACE TEMP TABLE {eq} AS SELECT {el_q}, {er_q} FROM {aet_q} WHERE {el_q} != {er_q}")
    qn = (
        f"CREATE OR REPLACE TEMP TABLE {aq} AS SELECT DISTINCT {nid_q} FROM {escape_identifier(str(active_nodes_table))} WHERE CAST({nid_q} AS VARCHAR) IN (SELECT CAST({el_q} AS VARCHAR) FROM {eq} UNION SELECT CAST({er_q} AS VARCHAR) FROM {eq})"
        if active_nodes_table
        else f"CREATE OR REPLACE TEMP TABLE {aq} AS SELECT DISTINCT {nid_q} FROM (SELECT {el_q} AS {nid_q} FROM {eq} UNION ALL SELECT {er_q} AS {nid_q} FROM {eq})"
    )
    con.execute(qn)
    if not (cnt := con.execute(f"SELECT COUNT(*) FROM {aq}").fetchone()) or int(cnt[0]) == 0:
        _singletons(con, out_q, nid_q, all_n)
        _drop_tbls(con, a_nd, e_ns)
        return
    api = DuckDBAPI(connection=raw)
    ns = api.register(raw.table(a_nd), table_name=f"__splink__input_table_0_{tok}")
    es = api.register(raw.table(e_ns), table_name=f"__splink__input_table_1_{tok}")
    ckw: dict[str, Any] = {"db_api": api, "node_id_column_name": nid, "edge_id_column_name_left": el, "edge_id_column_name_right": er, "threshold_match_probability": None, "threshold_match_weight": None}
    cl_df = None
    try:
        cl_df = _standalone_cluster(ns, es, **ckw)
        rq = escape_identifier(cl_df.physical_name)
        bsql = f"SELECT {nid_q} AS node_id, MIN({nid_q}) OVER (PARTITION BY cluster_id) AS cluster_id FROM {rq}"
        qf = (
            f"CREATE OR REPLACE TEMP TABLE {out_q} AS {bsql} UNION ALL SELECT s.{nid_q} AS node_id, s.{nid_q} AS cluster_id FROM (SELECT DISTINCT {nid_q} FROM {escape_identifier(all_n)}) s WHERE NOT EXISTS (SELECT 1 FROM {aq} a WHERE CAST(a.{nid_q} AS VARCHAR) = CAST(s.{nid_q} AS VARCHAR))"
            if all_n
            else f"CREATE OR REPLACE TEMP TABLE {out_q} AS {bsql}"
        )
        con.execute(qf)
    finally:
        _c.drop_sdfs(cl_df, ns, es)
        _c.drop_sdfs(ns, es, force=True)
        _drop_tbls(con, getattr(cl_df, "physical_name", ""), a_nd, e_ns, getattr(ns, "physical_name", ""), getattr(es, "physical_name", ""))
        _c.drop_created_tables(con, api)


def _filter_hairball_subtables(con: _Con, clusters_table: str, edges_table: str, hairball_node_cutoff: int = 500) -> tuple[str, str, dict[Any, float], list[str]]:
    hb_limit = max(1, int(hairball_node_cutoff))
    hb_edge_limit = max(5000, hb_limit * 10)
    ct_q, et_q = escape_identifier(clusters_table), escape_identifier(edges_table)
    c_cols = {str(r[0]).lower() for r in con.execute(f"DESCRIBE {ct_q}").fetchall()}
    node_col = "node_id" if "node_id" in c_cols else "unique_id"
    node_id_q = escape_identifier(node_col)
    e_cols = {str(r[0]).lower() for r in con.execute(f"DESCRIBE {et_q}").fetchall()}
    hs = "source_dataset_l" in e_cols and "source_dataset_r" in e_cols
    el_col = "node_id_l" if "node_id_l" in e_cols else "unique_id_l"
    er_col = "node_id_r" if "node_id_r" in e_cols else "unique_id_r"
    use_src = hs and "source_dataset" in c_cols
    e_ul = qualify_uid_sql(f"e.{el_col}", "e.source_dataset_l") if use_src else f"CAST(e.{el_col} AS VARCHAR)"
    e_ur = qualify_uid_sql(f"e.{er_col}", "e.source_dataset_r") if use_src else f"CAST(e.{er_col} AS VARCHAR)"
    cl_u = qualify_uid_sql(f"cl.{node_col}", "cl.source_dataset") if use_src else f"CAST(cl.{node_col} AS VARCHAR)"
    cr_u = qualify_uid_sql(f"cr.{node_col}", "cr.source_dataset") if use_src else f"CAST(cr.{node_col} AS VARCHAR)"
    jl, jr = f"{cl_u} = {e_ul}", f"{cr_u} = {e_ur}"
    hb_cids: list[str] = []
    hb_dens: dict[Any, float] = {}
    try:
        q_hb = (
            f"WITH hn AS (SELECT cluster_id AS rc, CAST(cluster_id AS VARCHAR) AS cid, "
            f"COUNT(DISTINCT {qualify_uid_sql(node_id_q, 'source_dataset') if use_src else node_id_q})::DOUBLE AS vc FROM {ct_q} GROUP BY cluster_id), "
            f"he AS (SELECT CAST(cl.cluster_id AS VARCHAR) AS cid, COUNT(*)::BIGINT AS raw_ec, "
            f"COUNT(DISTINCT CASE WHEN {e_ul} <= {e_ur} THEN {e_ul} || '|' || {e_ur} "
            f"ELSE {e_ur} || '|' || {e_ul} END)::DOUBLE AS ec "
            f"FROM {et_q} e JOIN {ct_q} cl ON {jl} JOIN {ct_q} cr ON {jr} "
            f"WHERE cl.cluster_id = cr.cluster_id AND {e_ul} != {e_ur} GROUP BY cl.cluster_id) "
            "SELECT n.rc, n.cid, n.vc, COALESCE(e.ec, 0.0) FROM hn n LEFT JOIN he e ON n.cid = e.cid "
            f"WHERE n.vc > {hb_limit} OR COALESCE(e.raw_ec, 0) > {hb_edge_limit}"
        )
        for rc, cid, v, e in _iter_rows(con, q_hb):
            hb_cids.append(str(cid))
            mx = float(v) * (float(v) - 1.0) / 2.0
            hb_dens[rc] = hb_dens[str(cid)] = round(min(1.0, max(0.0, float(e) / mx)) if mx > 0 else 1.0, 4)
    except Exception as exc:
        logger.warning("Failed filtering hairball subtables: %s", exc)
    if not hb_cids:
        return clusters_table, edges_table, {}, []
    tok = uuid.uuid4().hex[:8]
    hb_t, cs, es = f"_fused_gm_hb_{tok}", f"_fused_gm_sub_clust_{tok}", f"_fused_gm_sub_edges_{tok}"
    con.execute(f'CREATE OR REPLACE TEMP TABLE "{hb_t}" AS SELECT UNNEST(?::VARCHAR[]) AS cluster_id', [hb_cids])
    cs_c, cs_e = _cols_sql(con, ct_q), _cols_sql(con, et_q, "e")
    con.execute(
        f'CREATE OR REPLACE TEMP TABLE "{cs}" AS SELECT {cs_c} FROM {ct_q} '
        f'WHERE CAST(cluster_id AS VARCHAR) NOT IN (SELECT cluster_id FROM "{hb_t}" WHERE cluster_id IS NOT NULL); '
        f'CREATE OR REPLACE TEMP TABLE "{es}" AS SELECT {cs_e} FROM {et_q} e '
        f'JOIN "{cs}" cl ON {jl} JOIN "{cs}" cr ON {jr} WHERE cl.cluster_id = cr.cluster_id;'
    )
    return cs, es, hb_dens, [hb_t, cs, es]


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
        con.execute(f'CREATE OR REPLACE TEMP VIEW "{cs_adapt}" AS SELECT {cs_sel} FROM {cs_q}')
        cs = cs_adapt
        drop_tbls.append(cs_adapt)
    need_uid_l, need_uid_r, need_prob = "unique_id_l" not in es_cols and "node_id_l" in es_cols, "unique_id_r" not in es_cols and "node_id_r" in es_cols, "match_probability" not in es_cols
    if use_src or need_uid_l or need_uid_r or need_prob:
        el_col, er_col = ("node_id_l" if need_uid_l else "unique_id_l"), ("node_id_r" if need_uid_r else "unique_id_r")
        excl_es: set[str] = set()
        es_extra: list[str] = []
        if use_src or need_uid_l:
            excl_es.add("unique_id_l")
            es_extra.append(f"{qualify_uid_sql(el_col, 'source_dataset_l') if use_src else escape_identifier(el_col)} AS unique_id_l")
        if use_src or need_uid_r:
            excl_es.add("unique_id_r")
            es_extra.append(f"{qualify_uid_sql(er_col, 'source_dataset_r') if use_src else escape_identifier(er_col)} AS unique_id_r")
        if need_prob:
            es_extra.append("1.0 / (1.0 + POW(2.0, -COALESCE(match_weight, 0.0))) AS match_probability" if "match_weight" in es_cols else "1.0::DOUBLE AS match_probability")
        base_es = _cols_sql(con, es_q, exclude=excl_es)
        es_sel = ", ".join([base_es, *es_extra]) if base_es else ", ".join(es_extra)
        es_adapt = f"_fused_gm_es_adapt_{uuid.uuid4().hex[:8]}"
        con.execute(f'CREATE OR REPLACE TEMP VIEW "{es_adapt}" AS SELECT {es_sel} FROM {es_q}')
        es = es_adapt
        drop_tbls.append(es_adapt)
    return cs, es


def _filter_singleton_clusters(con: _Con, cs: str, es: str, drop_tbls: list[str]) -> tuple[str, str]:
    cs_q = escape_identifier(cs)
    if con.execute(f"SELECT 1 FROM {cs_q} GROUP BY cluster_id HAVING COUNT(DISTINCT unique_id) <= 1 LIMIT 1").fetchone() is None:
        return cs, es
    tok = uuid.uuid4().hex[:8]
    cs_m, es_m = f"_fused_gm_multi_c_{tok}", f"_fused_gm_multi_e_{tok}"
    es_q = escape_identifier(es)
    c_cols, e_cols = _cols_sql(con, cs_q, "c"), _cols_sql(con, es_q, "e")
    con.execute(
        f'CREATE OR REPLACE TEMP VIEW "{cs_m}" AS '
        f"WITH mc AS (SELECT cluster_id FROM {cs_q} GROUP BY cluster_id HAVING COUNT(DISTINCT unique_id) > 1) "
        f"SELECT {c_cols} FROM {cs_q} c JOIN mc ON c.cluster_id = mc.cluster_id; "
        f'CREATE OR REPLACE TEMP VIEW "{es_m}" AS '
        f'WITH mu AS (SELECT DISTINCT CAST(unique_id AS VARCHAR) AS uid, cluster_id FROM "{cs_m}") '
        f"SELECT {e_cols} FROM {es_q} e "
        "JOIN mu cl ON CAST(e.unique_id_l AS VARCHAR) = cl.uid "
        "JOIN mu cr ON CAST(e.unique_id_r AS VARCHAR) = cr.uid "
        "WHERE cl.cluster_id = cr.cluster_id"
    )
    drop_tbls.extend([es_m, cs_m])
    return cs_m, es_m


def _read_splink_gm_outputs(con: _Con, gm: Any, include_node_centrality: bool, cent: dict[Any, float], dens: dict[Any, float], bridges: list[tuple[Any, Any]], *, include_cluster_density: bool = True) -> None:
    cl_q = escape_identifier(gm.clusters.physical_name)
    if include_cluster_density:
        q_cl = f"SELECT cluster_id, CASE WHEN density IS NULL THEN 1.0 ELSE LEAST(1.0, GREATEST(0.0, CAST(density AS DOUBLE))) END FROM {cl_q} WHERE COALESCE(n_nodes, 0) > 1"
        for cid, rd in _iter_rows(con, q_cl):
            dens[cid] = float(rd)
    if include_node_centrality:
        nd_q = escape_identifier(gm.nodes.physical_name)
        q_nd = f"SELECT n.composite_unique_id, n.node_centrality FROM {nd_q} n JOIN {cl_q} c ON n.cluster_id = c.cluster_id WHERE COALESCE(c.n_nodes, 0) > 1"
        for cuid, ncv in _iter_rows(con, q_nd):
            cent[cuid] = round(float(ncv or 0.0), 4)
    ed_q = escape_identifier(gm.edges.physical_name)
    q_ed = f"SELECT composite_unique_id_l, composite_unique_id_r FROM {ed_q} WHERE is_bridge"
    for u, v in _iter_rows(con, q_ed):
        bridges.append((u, v) if str(u) <= str(v) else (v, u))


def _has_rows(con: _Con, tbl: str) -> bool:
    return con.execute(f"SELECT 1 FROM {escape_identifier(tbl)} LIMIT 1").fetchone() is not None


def _run_splink_gm(con: _Con, cs: str, es: str, *, include_node_centrality: bool, include_cluster_density: bool, cent: dict[Any, float], dens: dict[Any, float], bridges: list[tuple[Any, Any]]) -> None:
    lnk = create_splink_linker(con, cs, {"link_type": "dedupe_only", "comparisons": []}, validate_settings=False)
    dp: Any = None
    dc: Any = None
    gm: Any = None
    try:
        dp = cast("_c.SplinkDataFrame", cast("Any", lnk)._table_to_splink_dataframe(es, es))
        dc = cast("_c.SplinkDataFrame", cast("Any", lnk)._table_to_splink_dataframe(cs, cs))
        gm = lnk.clustering.compute_graph_metrics(dp, dc, threshold_match_probability=0.0)
        _read_splink_gm_outputs(con, gm, include_node_centrality, cent, dens, bridges, include_cluster_density=include_cluster_density)
    finally:
        if gm is not None:
            _c.drop_sdfs(getattr(gm, "nodes", None), getattr(gm, "edges", None), getattr(gm, "clusters", None))
        _c.drop_sdfs(dp, dc)
        _c.drop_created_tables(con, lnk)


def compute_splink_graph_metrics(
    con: _Con, clusters_table: str, edges_table: str, *, include_node_centrality: bool = True, include_cluster_density: bool = True, hairball_node_cutoff: int = 500
) -> tuple[dict[Any, float], list[tuple[Any, Any]], dict[Any, float]]:
    cs, es, hb_dens, drop_tbls = _filter_hairball_subtables(con, clusters_table, edges_table, hairball_node_cutoff=hairball_node_cutoff)
    cent, dens, bridges = dict[Any, float](), (dict(hb_dens) if include_cluster_density else dict[Any, float]()), list[tuple[Any, Any]]()
    try:
        if _has_rows(con, cs) and _has_rows(con, es):
            cs, es = _adapt_gm_subtables(con, cs, es, drop_tbls)
            cs, es = _filter_singleton_clusters(con, cs, es, drop_tbls)
            if _has_rows(con, cs) and _has_rows(con, es):
                _run_splink_gm(con, cs, es, include_node_centrality=include_node_centrality, include_cluster_density=include_cluster_density, cent=cent, dens=dens, bridges=bridges)
    finally:
        _drop_tbls(con, *drop_tbls)
    return cent, sorted(bridges, key=lambda b: (str(b[0]), str(b[1]))), dens
