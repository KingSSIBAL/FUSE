"""Single-best-link (1:1) SQL preparation, tie-breaking modes, and source resolution."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Any

from fused_engine.sqlutil import sql_str

if TYPE_CHECKING:
    from fused_engine.splink_layer.cluster.common import _Con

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
_SBL_SAFE_SRC_RE = re.compile(r"^[A-Za-z0-9_]+$")


def _sbl_score_exprs(ec: set[str], threshold_match_weight: float | None = None) -> tuple[str, str, str]:
    has_mw, has_mp = "match_weight" in ec, "match_probability" in ec
    if has_mw:
        mw_val = "TRY_CAST(match_weight AS DOUBLE)"
        mw_ok = f"match_weight IS NOT NULL AND isfinite({mw_val})"
        thr_sql = f" AND {mw_val} >= {float(threshold_match_weight)}" if threshold_match_weight is not None else ""
        sig_mw = f"1.0 / (1.0 + POW(2.0, -LEAST(1000.0, GREATEST(-1000.0, {mw_val}))))"
        w_expr = f"MAX({mw_val})"
        if has_mp:
            mp_val = "TRY_CAST(match_probability AS DOUBLE)"
            p_expr = (
                f"MAX(CASE WHEN match_probability IS NOT NULL AND isfinite({mp_val}) "
                f"THEN LEAST(1.0, GREATEST(0.0, {mp_val})) ELSE {sig_mw} END)"
            )
        else:
            p_expr = f"1.0 / (1.0 + POW(2.0, -LEAST(1000.0, GREATEST(-1000.0, MAX({mw_val})))))"
        return w_expr, p_expr, f" AND {mw_ok}{thr_sql}"
    if has_mp:
        mp_val = "TRY_CAST(match_probability AS DOUBLE)"
        mp_ok = f"match_probability IS NOT NULL AND isfinite({mp_val})"
        thr_sql = ""
        if threshold_match_weight is not None:
            tw = float(threshold_match_weight)
            p_thr = 0.0 if tw <= -1000.0 else (1.0 if tw >= 1000.0 else 1.0 / (1.0 + math.pow(2.0, -tw)))
            thr_sql = f" AND {mp_val} >= {p_thr}"
        return f"MAX({mp_val})", f"MAX(LEAST(1.0, GREATEST(0.0, {mp_val})))", f" AND {mp_ok}{thr_sql}"
    thr_sql = " AND 1=0" if (threshold_match_weight is not None and float(threshold_match_weight) > 0.0) else ""
    return "0.0::DOUBLE", "0.5::DOUBLE", thr_sql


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
    threshold_match_weight: float | None = None,
) -> str:
    w_expr, p_expr, score_where = _sbl_score_exprs(ec, threshold_match_weight)
    nodes_sql = (
        f"CREATE OR REPLACE TEMP TABLE _fused_sbl_nodes AS SELECT {n_uid} AS unique_id, MIN({src_sql}) AS source_dataset FROM {nt_q} WHERE {n_uid} IS NOT NULL GROUP BY 1"  # noqa: S608
        if src_sql
        else f"CREATE OR REPLACE TEMP TABLE _fused_sbl_nodes AS SELECT DISTINCT {n_uid} AS unique_id FROM {nt_q} WHERE {n_uid} IS NOT NULL"  # noqa: S608
    )
    con.execute(nodes_sql)
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE _fused_sbl_raw AS "  # noqa: S608
        f"SELECT LEAST({e_ul}, {e_ur}) AS u, GREATEST({e_ul}, {e_ur}) AS v, {w_expr} AS w, {p_expr} AS p "
        f"FROM {et_q} "
        f"WHERE {e_ul} IS NOT NULL AND {e_ur} IS NOT NULL AND {e_ul} != {e_ur}{score_where} "
        f"AND EXISTS (SELECT 1 FROM _fused_sbl_nodes n WHERE n.unique_id = {e_ul}) "
        f"AND EXISTS (SELECT 1 FROM _fused_sbl_nodes n WHERE n.unique_id = {e_ur}) "
        f"GROUP BY 1, 2"
    )
    valid_sql, edge_ord_sql, mp = _sbl_mode_clauses(ties, seed=seed)
    if src_sql:
        ms_valid = (
            "CREATE OR REPLACE TEMP TABLE _fused_sbl_valid AS SELECT u, v, w, p, 0::UBIGINT AS tb FROM _fused_sbl_raw"
            if ties == "drop"
            else valid_sql
        )
        con.execute(ms_valid)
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


def _is_single_source_dedupe(is_multisource: bool | None, link_type: Any) -> bool:
    if is_multisource is not None:
        return not is_multisource
    return str(link_type or "").strip().lower() in ("dedupe", "dedupe_only")
