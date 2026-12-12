"""Pairwise ground-truth CTE builders and truth-space evaluation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fused_engine.splink_layer.evaluation.truth_space import compute_splink_truth_space_from_scored
from fused_engine.sqlutil import escape_identifier, normalize_link_mode

if TYPE_CHECKING:
    import duckdb

type _Rec = dict[str, Any]
type _Con = duckdb.DuckDBPyConnection


def _ns_expr(col: str) -> str:
    return f"LOWER(regexp_replace(TRIM(CAST({col} AS VARCHAR)), '^(src_|norm_)', '', 'i'))"


def _clean_src_expr(col: str) -> str:
    return f"CASE WHEN {col} IS NULL OR TRIM(CAST({col} AS VARCHAR)) = '' THEN '' ELSE {_ns_expr(col)} END"


def _k0_from_base(u_col: str, s_col: str) -> str:
    return f"CASE WHEN {s_col} = '' THEN {u_col} ELSE ({s_col} || ':' || {u_col}) END"


def _k2_from_base(u_col: str, s_col: str) -> str:
    return (
        f"CASE WHEN {s_col} = '' THEN {u_col} "
        f"WHEN STARTS_WITH(LOWER({u_col}), {s_col} || ':') THEN ({s_col} || ':' || SUBSTR({u_col}, LENGTH({s_col}) + 2)) "
        f"WHEN STARTS_WITH(LOWER({u_col}), 'src_' || {s_col} || ':') THEN ({s_col} || ':' || SUBSTR({u_col}, LENGTH({s_col}) + 6)) "
        f"WHEN STARTS_WITH(LOWER({u_col}), 'norm_' || {s_col} || ':') THEN ({s_col} || ':' || SUBSTR({u_col}, LENGTH({s_col}) + 7)) "
        f"ELSE ({s_col} || ':' || {u_col}) END"
    )


def _multisource_pairwise_truth_ctes(
    con: _Con, se: str, te: str, ue: str, sul_e: str, sur_e: str, clean_truth_sql: str, link_type: str
) -> tuple[str, int]:
    ns = _clean_src_expr("source_dataset")
    nsl, nsr = _clean_src_expr("s.source_dataset_l"), _clean_src_expr("s.source_dataset_r")
    cnts = [int(r[0]) for r in con.execute(f"SELECT COUNT(*) FROM {te} GROUP BY {ns}").fetchall()]  # noqa: S608
    nt, multi = sum(cnts), len(cnts) > 1
    default_mode = (
        (
            "link_and_dedupe"
            if con.execute(f"SELECT 1 FROM {se} s WHERE {nsl} = {nsr} LIMIT 1").fetchone() is not None  # noqa: S608
            else "link_only"
        )
        if multi
        else "link_and_dedupe"
    )
    mode = link_type or default_mode
    if mode == "link_and_dedupe":
        tl, pc, sn_cond = (
            max(1, (nt * (nt - 1)) // 2),
            "l.truth_cid = r.truth_cid AND (l.src < r.src OR (l.src = r.src AND l.uid < r.uid))",
            "TRUE",
        )
    elif mode == "dedupe_only":
        tl, pc, sn_cond = (
            max(1, sum((c * (c - 1)) // 2 for c in cnts)),
            "l.truth_cid = r.truth_cid AND l.src = r.src AND l.uid < r.uid",
            "sl = sr",
        )
    else:
        tl, pc, sn_cond = (
            max(1, sum(cnts[i] * cnts[j] for i in range(len(cnts)) for j in range(i + 1, len(cnts)))),
            "l.truth_cid = r.truth_cid AND l.src < r.src",
            "sl != sr",
        )
    k0_l, k1_l, k2_l = _k0_from_base("ul", "sl"), _k0_from_base("ul_ss", "sl"), _k2_from_base("ul", "sl")
    k0_r, k1_r, k2_r = _k0_from_base("ur", "sr"), _k0_from_base("ur_ss", "sr"), _k2_from_base("ur", "sr")
    ul_res, ur_res = "COALESCE(tl0.uid, tl1.uid, tl2.uid)", "COALESCE(tr0.uid, tr1.uid, tr2.uid)"
    cid_l, cid_r = (
        "COALESCE(tl0.truth_cid, tl1.truth_cid, tl2.truth_cid)",
        "COALESCE(tr0.truth_cid, tr1.truth_cid, tr2.truth_cid)",
    )
    ctes = (
        f"WITH tn_raw AS (SELECT {_clean_src_expr('source_dataset')} AS src, CAST({ue} AS VARCHAR) AS u, {clean_truth_sql} AS truth_cid FROM {te}), "  # noqa: S608
        f"tn AS (SELECT src, {_k0_from_base('u', 'src')} AS uid, truth_cid FROM tn_raw), "
        f"pp AS (SELECT LEAST(l.uid, r.uid) AS uid_l, GREATEST(l.uid, r.uid) AS uid_r FROM tn l JOIN tn r ON {pc} WHERE l.truth_cid IS NOT NULL), "
        f"s_base AS ("
        f"SELECT CAST(s.match_weight AS DOUBLE) AS mw, {_clean_src_expr('s.source_dataset_l')} AS sl, {_clean_src_expr('s.source_dataset_r')} AS sr, "
        f"CAST({sul_e} AS VARCHAR) AS ul, regexp_replace(CAST({sul_e} AS VARCHAR), '^(src_|norm_)', '', 'i') AS ul_ss, "
        f"CAST({sur_e} AS VARCHAR) AS ur, regexp_replace(CAST({sur_e} AS VARCHAR), '^(src_|norm_)', '', 'i') AS ur_ss "
        f"FROM {se} s WHERE {sul_e} IS NOT NULL AND {sur_e} IS NOT NULL "
        f"AND s.match_weight IS NOT NULL AND isfinite(CAST(s.match_weight AS DOUBLE))"
        f"), "
        f"s_keys AS ("
        f"SELECT mw, {k0_l} AS kl0, NULLIF({k1_l}, {k0_l}) AS kl1, NULLIF(NULLIF({k2_l}, {k0_l}), {k1_l}) AS kl2, "
        f"{k0_r} AS kr0, NULLIF({k1_r}, {k0_r}) AS kr1, NULLIF(NULLIF({k2_r}, {k0_r}), {k1_r}) AS kr2 "
        f"FROM s_base WHERE {sn_cond}"
        f"), "
        f"sn AS ("
        f"SELECT LEAST({ul_res}, {ur_res}) AS uid_l, GREATEST({ul_res}, {ur_res}) AS uid_r, MAX(sk.mw) AS match_weight, "
        f"MAX(CASE WHEN {cid_l} IS NOT NULL AND {cid_l} = {cid_r} THEN 1.0::DOUBLE ELSE 0.0::DOUBLE END) AS clerical_match_score "
        f"FROM s_keys sk "
        f"LEFT JOIN tn tl0 ON sk.kl0 = tl0.uid LEFT JOIN tn tl1 ON sk.kl1 = tl1.uid LEFT JOIN tn tl2 ON sk.kl2 = tl2.uid "
        f"LEFT JOIN tn tr0 ON sk.kr0 = tr0.uid LEFT JOIN tn tr1 ON sk.kr1 = tr1.uid LEFT JOIN tn tr2 ON sk.kr2 = tr2.uid "
        f"WHERE {ul_res} IS NOT NULL AND {ur_res} IS NOT NULL AND {ul_res} != {ur_res} "
        f"GROUP BY LEAST({ul_res}, {ur_res}), GREATEST({ul_res}, {ur_res})"
        f")"
    )
    return ctes, tl


def _pairwise_truth_ctes_sql(
    con: _Con, scored_table: str, truth_table: str, uid_col: str, clean_truth_sql: str, **kw: Any
) -> tuple[str, int]:
    raw_lt = kw.get("link_type")
    link_type = normalize_link_mode(raw_lt, default="") if raw_lt is not None else ""
    if link_type == "link":
        link_type = "link_only"
    elif link_type == "dedupe":
        link_type = "dedupe_only"
    te, se, ue = map(escape_identifier, (truth_table, scored_table, uid_col))
    sc_map = {str(r[0]).lower(): str(r[0]) for r in con.execute(f"DESCRIBE {se}").fetchall()}
    tc, sc = {str(r[0]).lower() for r in con.execute(f"DESCRIBE {te}").fetchall()}, set(sc_map)
    su_l = next(
        (sc_map[k] for k in (f"{uid_col.lower()}_l", "unique_id_l", "join_key_l") if k in sc_map), f"{uid_col}_l"
    )
    su_r = next(
        (sc_map[k] for k in (f"{uid_col.lower()}_r", "unique_id_r", "join_key_r") if k in sc_map), f"{uid_col}_r"
    )
    sul_e, sur_e = f"s.{escape_identifier(su_l)}", f"s.{escape_identifier(su_r)}"
    if (
        not bool(kw.get("single_dedupe"))
        and "source_dataset" in tc
        and "source_dataset_l" in sc
        and "source_dataset_r" in sc
    ):
        return _multisource_pairwise_truth_ctes(con, se, te, ue, sul_e, sur_e, clean_truth_sql, link_type)
    nt = int((con.execute(f"SELECT COUNT(*) FROM {te}").fetchone() or (0,))[0])  # noqa: S608
    tl = max(1, (nt * (nt - 1)) // 2)
    tu, sul, sur = f"CAST({ue} AS VARCHAR)", f"CAST({sul_e} AS VARCHAR)", f"CAST({sur_e} AS VARCHAR)"
    sn_sql = (
        f"SELECT LEAST({sul}, {sur}) AS uid_l, GREATEST({sul}, {sur}) AS uid_r, "  # noqa: S608
        f"MAX(CAST(s.match_weight AS DOUBLE)) AS match_weight, "
        f"MAX(CASE WHEN tl.truth_cid IS NOT NULL AND tl.truth_cid = tr.truth_cid THEN 1.0::DOUBLE ELSE 0.0::DOUBLE END) AS clerical_match_score "
        f"FROM {se} s JOIN tn tl ON {sul} = tl.uid JOIN tn tr ON {sur} = tr.uid "
        f"WHERE {sul} != {sur} AND s.match_weight IS NOT NULL AND isfinite(CAST(s.match_weight AS DOUBLE)) "
        f"GROUP BY LEAST({sul}, {sur}), GREATEST({sul}, {sur})"
    )
    ctes = f"WITH tn AS (SELECT {tu} AS uid, {clean_truth_sql} AS truth_cid FROM {te}), pp AS (SELECT LEAST(l.uid, r.uid) AS uid_l, GREATEST(l.uid, r.uid) AS uid_r FROM tn l JOIN tn r ON l.truth_cid = r.truth_cid AND l.uid < r.uid WHERE l.truth_cid IS NOT NULL), sn AS ({sn_sql})"  # noqa: S608
    return ctes, tl


def compute_splink_pairwise_truth_space(
    con: _Con, scored_table: str, truth_table: str, uid_col: str, clean_truth_sql: str, **kw: Any
) -> list[_Rec]:
    ctes, tl = _pairwise_truth_ctes_sql(con, scored_table, truth_table, uid_col, clean_truth_sql, **kw)
    q = f"{ctes} SELECT clerical_match_score, TRUE AS found_by_blocking_rules, match_weight FROM sn UNION ALL SELECT 1.0::DOUBLE, FALSE, -999.0::DOUBLE FROM pp p WHERE NOT EXISTS (SELECT 1 FROM sn s WHERE s.uid_l = p.uid_l AND s.uid_r = p.uid_r)"  # noqa: S608
    return compute_splink_truth_space_from_scored(
        con, q, total_labels=tl, match_weight_round_to_nearest=kw.get("match_weight_round_to_nearest", 0.1)
    )
