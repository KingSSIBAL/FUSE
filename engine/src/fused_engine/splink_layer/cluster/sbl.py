"""Single-best-link (1:1) bipartite matching and multi-source clustering execution."""

from __future__ import annotations

import math
import uuid
from typing import TYPE_CHECKING, Any

from splink import DuckDBAPI

from fused_engine.splink_layer import _compat as _c
from fused_engine.splink_layer.cluster.common import (
    _SBL_BIPARTITE_MAX_COMP_EDGES,
    _SBL_BMAP_FLUSH_SIZE,
    _cols_sql,
    _drop_tbls,
    _fetch_chunk_size,
    _pkg_attr,
)
from fused_engine.splink_layer.cluster.sbl_prep import (
    _SBL_TMPS,
    _VALID_TIES,
    _is_single_source_dedupe,
    _prepare_sbl_tables,
    _resolve_sbl_sources,
    _sanitize_sbl_sources,
)
from fused_engine.sqlutil import escape_identifier, iter_rows, sql_str
from fused_engine.sqlutil.identifiers import injective_uid_sql

if TYPE_CHECKING:
    from fused_engine.splink_layer.cluster.common import _Con


def _order_bipartite_side(nodes: set[str], min_tb: dict[str, int], ties: str) -> list[str]:
    if ties == "random":
        return sorted(nodes, key=lambda n: (min_tb[n], n))
    return sorted(nodes, reverse=(ties == "highest_weight"))


def _filter_global_tie_pairs(
    types: list[int],
    el_pairs: list[tuple[int, int]],
    weights: list[float],
    best_pairs: list[tuple[int, int]],
    ig_mod: Any,
) -> list[tuple[int, int]]:
    ew = dict(zip(el_pairs, weights, strict=True))
    opt_sum = sum(ew[p] for p in best_pairs)
    tol = 1e-9 * max(1.0, opt_sum)
    kept: list[tuple[int, int]] = []
    for pair in best_pairs:
        alt_edges = [p for p in el_pairs if p != pair]
        alt_w = [ew[p] for p in alt_edges]
        alt_g = ig_mod.Graph.Bipartite(types, alt_edges)
        alt_m = alt_g.maximum_bipartite_matching(weights=alt_w)
        alt_sum = sum(ew[(int(e.source), int(e.target))] for e in alt_m.edges())
        if alt_sum < opt_sum - tol:
            kept.append(pair)
    return kept


def _solve_bipartite_comp(
    cedges: list[tuple[int, int, float, int]], all_nodes: list[str], ig_mod: Any, *, drop_ties: bool = False
) -> list[tuple[str, str]]:
    if not cedges:
        return []
    if len(cedges) == 1:
        u0, v0, _, _ = cedges[0]
        return [(all_nodes[u0], all_nodes[v0])]
    max_comp_edges = int(_pkg_attr("_SBL_BIPARTITE_MAX_COMP_EDGES", _SBL_BIPARTITE_MAX_COMP_EDGES))
    if len(cedges) > max_comp_edges:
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
    types = [0] * nl + [1] * len(v_nodes)
    el_pairs = [(lm[u], rm[v]) for u, v, _, _ in cedges]
    weights = [w for _, _, w, _ in cedges]
    sub = ig_mod.Graph.Bipartite(types, el_pairs)
    matching = sub.maximum_bipartite_matching(weights=weights)
    best_pairs = [(int(e.source), int(e.target)) for e in matching.edges()]
    if drop_ties and len(cedges) > len(best_pairs):
        best_pairs = _filter_global_tie_pairs(types, el_pairs, weights, best_pairs, ig_mod)
    return [(all_nodes[local_nodes[s]], all_nodes[local_nodes[t]]) for s, t in best_pairs]


def _match_bipartite_component(
    rows: list[tuple[str, str, float, int]], ties: str, tau: float, ig_mod: Any
) -> list[tuple[str, str]]:
    l_set: set[str] = set()
    r_set: set[str] = set()
    min_tb: dict[str, int] = {}
    for u, v, w, tb in rows:
        if not math.isfinite(w):
            continue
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
    raw_edges = [
        (l_idx[u], r_idx[v], min(max(w - tau, 0.0) + 1e-6, 1e150), tb)
        for u, v, w, tb in rows
        if math.isfinite(w) and math.isfinite(w - tau)
    ]
    cedges = sorted(raw_edges, key=(lambda e: (e[3], e[0], e[1])) if ties == "random" else (lambda e: (e[0], e[1])))
    return _solve_bipartite_comp(cedges, all_nodes, ig_mod, drop_ties=(ties == "drop"))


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
    for u_val, v_val in iter_rows(con, rem_sql, chunk_size=_fetch_chunk_size()):
        u_s, v_s = str(u_val), str(v_val)
        if u_s not in used and v_s not in used:
            used.add(u_s)
            used.add(v_s)
            matched.append((u_s, v_s))
    step = max(1, int(_pkg_attr("_SBL_BMAP_FLUSH_SIZE", _SBL_BMAP_FLUSH_SIZE)))
    for i in range(0, len(matched), step):
        _flush_bipartite_pairs(con, raw, matched[i : i + step], first_is_cid=True)
    con.execute(
        f"CREATE OR REPLACE TABLE {out_q} AS SELECT COALESCE(c.cluster_id, CAST({uj} AS VARCHAR)) AS cluster_id, {cs_u} FROM {nt_q} u LEFT JOIN _fused_sbl_bmap c ON CAST({uj} AS VARCHAR) = c.unique_id"  # noqa: S608
    )


def _stream_nontrivial_bipartite_components(con: _Con, raw: Any, ties: str, tau: float) -> None:
    import igraph  # type: ignore[import-untyped]

    max_rn = _propagate_bipartite_components_sql(con)
    chunk_sz = _fetch_chunk_size()
    flush_sz = int(_pkg_attr("_SBL_BMAP_FLUSH_SIZE", _SBL_BMAP_FLUSH_SIZE))
    step = max(1, chunk_sz // 4)
    out_buf: list[tuple[str, str]] = []
    for lo in range(1, max_rn + 1, step):
        hi = lo + step - 1
        by_rn: dict[int, list[tuple[str, str, float, int]]] = {}
        for comp_rn, l_id, r_id, w, tb in iter_rows(
            con,
            f"SELECT comp_rn, l_id, r_id, w, tb FROM _fused_sbl_comp_nxt WHERE comp_rn BETWEEN {lo} AND {hi} ORDER BY comp_rn",  # noqa: S608
            chunk_size=chunk_sz,
        ):
            by_rn.setdefault(int(comp_rn), []).append((str(l_id), str(r_id), float(w), int(tb)))
        for comp_rows in by_rn.values():
            out_buf.extend(_match_bipartite_component(comp_rows, ties, tau, igraph))
        if len(out_buf) >= flush_sz:
            _flush_bipartite_pairs(con, raw, out_buf)
    _flush_bipartite_pairs(con, raw, out_buf)


def _bipartite_effective_threshold(ec: set[str], threshold_match_weight: float | None) -> float | None:
    if threshold_match_weight is None or "match_weight" in ec or "match_probability" not in ec:
        return threshold_match_weight
    tw = float(threshold_match_weight)
    return 0.0 if tw <= -1000.0 else (1.0 if tw >= 1000.0 else 1.0 / (1.0 + math.pow(2.0, -tw)))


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
    s0_lit = sql_str(s0)
    thr_sql = (
        f" AND isfinite(CAST(e.w AS DOUBLE)) AND CAST(e.w AS DOUBLE) >= {float(threshold_match_weight)}"
        if threshold_match_weight is not None
        else " AND isfinite(CAST(e.w AS DOUBLE))"
    )
    con.execute(
        "CREATE OR REPLACE TEMP TABLE _fused_sbl_xe AS "  # noqa: S608
        f"SELECT CASE WHEN nl.source_dataset = {s0_lit} THEN CAST(e.u AS VARCHAR) ELSE CAST(e.v AS VARCHAR) END AS l_id, "
        f"CASE WHEN nl.source_dataset = {s0_lit} THEN CAST(e.v AS VARCHAR) ELSE CAST(e.u AS VARCHAR) END AS r_id, "
        "CAST(e.w AS DOUBLE) AS w, CAST(e.tb AS UBIGINT) AS tb "
        "FROM _fused_sbl_valid e JOIN _fused_sbl_nodes nl ON e.u = nl.unique_id JOIN _fused_sbl_nodes nr ON e.v = nr.unique_id "
        f"WHERE nl.source_dataset != nr.source_dataset{thr_sql}"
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
    raw_thr = kw.get("threshold_match_weight")
    thr_val: float | None = None
    if raw_thr is not None:
        if isinstance(raw_thr, bool) or not math.isfinite(float(raw_thr)):
            raise ValueError(f"threshold_match_weight must be finite, got {raw_thr!r}")
        thr_val = float(raw_thr)
    raw = getattr(con, "_raw", con)
    out_q, nt_q, et_q = (
        escape_identifier(output_table_name),
        escape_identifier(nodes_table),
        escape_identifier(edges_table),
    )
    nc = {str(r[0]).lower() for r in con.execute(f"DESCRIBE {nt_q}").fetchall()}
    ec = {str(r[0]).lower() for r in con.execute(f"DESCRIBE {et_q}").fetchall()}
    hs = "source_dataset" in nc and "source_dataset_l" in ec and "source_dataset_r" in ec
    n_uid = injective_uid_sql("unique_id", "source_dataset") if hs else "unique_id"
    e_ul = injective_uid_sql("unique_id_l", "source_dataset_l") if hs else "unique_id_l"
    e_ur = injective_uid_sql("unique_id_r", "source_dataset_r") if hs else "unique_id_r"
    cnt = con.execute(
        f"SELECT COUNT(*) FROM {et_q} WHERE {e_ul} IS NOT NULL AND {e_ur} IS NOT NULL AND {e_ul} != {e_ur}"  # noqa: S608
    ).fetchone()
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
            threshold_match_weight=thr_val,
        )
        uj = injective_uid_sql("u.unique_id", "u.source_dataset") if hs else "u.unique_id"
        cs_u = _cols_sql(con, nt_q, "u")
        if not src_sql:
            _cluster_sbl_single_source(con, raw, out_q, nt_q, uj, cs_u, edge_ord_sql)
            return
        if is_two_src:
            bipartite_thr = _bipartite_effective_threshold(ec, thr_val)
            _cluster_sbl_bipartite_exact(con, raw, out_q, nt_q, n_uid, uj, cs_u, sbl_srcs[0], ties, bipartite_thr)
            return
        _cluster_sbl_multisource_splink(con, raw, out_q, nt_q, n_uid, uj, cs_u, sbl_srcs, ties)
    finally:
        _c.drop_sdfs(force=True)
        _drop_tbls(con, *_SBL_TMPS)
