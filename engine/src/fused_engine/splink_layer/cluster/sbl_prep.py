"""Single-best-link (1:1) SQL preparation, tie-breaking modes, and source resolution."""

from __future__ import annotations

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


def _is_single_source_dedupe(is_multisource: bool | None, link_type: Any) -> bool:
    if is_multisource is not None:
        return not is_multisource
    return str(link_type or "").strip().lower() in ("dedupe", "dedupe_only")
