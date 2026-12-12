"""Holdout & labeled threshold scoring pipelines using Splink 5 Linker."""

from __future__ import annotations

import contextlib
import uuid
from typing import TYPE_CHECKING, Any, cast

from fused_engine.splink_layer import _compat as _c
from fused_engine.splink_layer.em import CLERICAL_MATCH_THRESHOLD
from fused_engine.splink_layer.em.estimation import _chk_lbls
from fused_engine.splink_layer.evaluation.horvitz_thompson import (
    _normalize_band_populations,
    compute_horvitz_thompson_truth_space_from_scored,
)
from fused_engine.splink_layer.evaluation.truth_space import (
    _EVAL_M,
    SPLINK_BLOCKING_ANALYSIS_LOCK,
    _normalize_truth_space_records,
    compute_splink_truth_space_from_scored,
    extract_truth_space_metrics_at_threshold,
)
from fused_engine.sqlutil import drop_rel, escape_identifier, project_select_sql

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import duckdb
    from splink import Linker

type _Rec = dict[str, Any]
type _Con = duckdb.DuckDBPyConnection

_INT_SQL_TYPES = frozenset(
    {
        "TINYINT",
        "SMALLINT",
        "INTEGER",
        "INT",
        "INT1",
        "INT2",
        "INT4",
        "INT8",
        "BIGINT",
        "HUGEINT",
        "UTINYINT",
        "USMALLINT",
        "UINTEGER",
        "UBIGINT",
        "UHUGEINT",
        "INT128",
        "UINT128",
    }
)


_VALID_DECIDED_SCORE_SQL = (
    "TRY_CAST(clerical_match_score AS DOUBLE) IS NOT NULL "
    "AND isfinite(TRY_CAST(clerical_match_score AS DOUBLE)) "
    "AND TRY_CAST(clerical_match_score AS DOUBLE) >= 0.0 "
    "AND TRY_CAST(clerical_match_score AS DOUBLE) <= 1.0"
)
_VALID_OR_UNSURE_SCORE_SQL = (
    "TRY_CAST(clerical_match_score AS DOUBLE) IS NOT NULL "
    "AND isfinite(TRY_CAST(clerical_match_score AS DOUBLE)) "
    "AND ((TRY_CAST(clerical_match_score AS DOUBLE) >= 0.0 AND TRY_CAST(clerical_match_score AS DOUBLE) <= 1.0) "
    "OR TRY_CAST(clerical_match_score AS DOUBLE) = -1.0)"
)


def evaluate_thresholds_from_labels(linker: Linker, labels_table_name: str | None = None, **kw: Any) -> list[_Rec]:
    con, tbl, te, cnames, ecols, _, need_alias = _chk_lbls(linker, labels_table_name or kw.get("labels_table"))
    before, et, tmp, df = _c.splink_table_names(linker), tbl, None, None
    try:
        if "clerical_match_score" in cnames or need_alias:
            et = tmp = f"_fuse_eval_labels_{uuid.uuid4().hex[:8]}"
            where_sql = f" WHERE {_VALID_DECIDED_SCORE_SQL}" if "clerical_match_score" in cnames else ""
            con.execute(f"CREATE OR REPLACE TEMP TABLE {escape_identifier(tmp)} AS SELECT {ecols} FROM {te}{where_sql}")  # noqa: S608
            if int((con.execute(f"SELECT COUNT(*) FROM {escape_identifier(tmp)}").fetchone() or (0,))[0]) == 0:  # noqa: S608
                return []
        if not _c.linker_has_comparisons(linker):
            df = _run_unfloored_labels_pipeline(linker, et)
            return compute_splink_truth_space_from_scored(
                con,
                project_select_sql(con, df.physical_name),
                match_weight_round_to_nearest=kw.get("match_weight_round_to_nearest", 0.1),
            )
        ak: _Rec = {
            "threshold_match_probability": float(kw.get("threshold_match_probability", CLERICAL_MATCH_THRESHOLD)),
            "match_weight_round_to_nearest": kw.get("match_weight_round_to_nearest", 0.1),
            "output_type": "table",
            "add_metrics": kw.get("add_metrics") or _EVAL_M,
        }
        df = cast("Any", linker.evaluation.accuracy_analysis_from_labels_table)(et, **ak)
        return _normalize_truth_space_records(cast("list[_Rec]", df.as_record_list()))
    finally:
        _c.drop_sdfs(df)
        drop_rel(con, tmp)
        _c.drop_created_tables(con, linker, before)


def resolve_int_uid_sql_type(raw_types: Sequence[str]) -> str | None:
    if not raw_types:
        return None
    ups = [t.strip().upper() for t in raw_types]
    if any(u not in _INT_SQL_TYPES for u in ups):
        return None
    if any(u in ("UHUGEINT", "UINT128") for u in ups):
        return "UHUGEINT" if all(u.startswith("U") for u in ups) else "HUGEINT"
    if any(u in ("HUGEINT", "INT128") for u in ups):
        return "HUGEINT"
    has_ubig = any(u == "UBIGINT" for u in ups)
    has_signed = any(not u.startswith("U") for u in ups)
    if has_ubig and has_signed:
        return "HUGEINT"
    return "UBIGINT" if has_ubig else "BIGINT"


def _linker_uid_int_sql_type(con: _Con, linker: Linker, uid_col: str) -> str | None:
    uid_low = uid_col.lower()
    found: list[str] = []
    for sdf in (getattr(linker, "_input_tables_dict", None) or {}).values():
        pn = getattr(sdf, "physical_name", None)
        if not isinstance(pn, str) or not pn:
            continue
        with contextlib.suppress(Exception):
            for col_name, col_type, *_ in con.execute(f"DESCRIBE {escape_identifier(pn)}").fetchall():
                if str(col_name).lower() == uid_low:
                    found.append(str(col_type).strip().upper())
                    break
    return resolve_int_uid_sql_type(found)


def _eval_label_alias_map(cnames: set[str], uid_col: str, src_col: Any) -> dict[str, str]:
    alias_map: dict[str, str] = {}
    if uid_col.lower() != "unique_id" and f"{uid_col.lower()}_l" not in cnames and "unique_id_l" in cnames:
        alias_map["unique_id_l"] = f"{uid_col}_l"
        alias_map["unique_id_r"] = f"{uid_col}_r"
    if (
        isinstance(src_col, str)
        and src_col.lower() != "source_dataset"
        and f"{src_col.lower()}_l" not in cnames
        and "source_dataset_l" in cnames
    ):
        alias_map["source_dataset_l"] = f"{src_col}_l"
        alias_map["source_dataset_r"] = f"{src_col}_r"
    return alias_map


def _prepare_eval_labels_temp(
    linker: Linker, labels_table_name: str | None, *, include_unsure: bool = False
) -> tuple[_Con, str, str, str, int]:
    con, _tbl, te, cnames, _ecols, _cnt, _need_alias = _chk_lbls(linker, labels_table_name)
    uid_col, raw_src_col = _c.linker_uid_and_src_cols(linker, default_src=None)
    int_sql_type = _linker_uid_int_sql_type(con, linker, uid_col)
    alias_map = _eval_label_alias_map(cnames, uid_col, raw_src_col)
    uid_targets = {f"{uid_col.lower()}_l", f"{uid_col.lower()}_r"}
    proj_parts: list[str] = []
    for row in con.execute(f"DESCRIBE {te}").fetchall():
        cn = str(row[0])
        out_cn = alias_map.get(cn.lower(), cn)
        qc = escape_identifier(cn)
        qout = escape_identifier(out_cn)
        expr = (
            f"TRY_CAST({qc} AS {int_sql_type})" if (int_sql_type is not None and out_cn.lower() in uid_targets) else qc
        )
        proj_parts.append(f"{expr} AS {qout}" if expr != qout else qout)
    tmp_name = f"_fuse_eval_lbls_{uuid.uuid4().hex[:8]}"
    score_pred = _VALID_OR_UNSURE_SCORE_SQL if include_unsure else _VALID_DECIDED_SCORE_SQL
    where_sql = f" WHERE {score_pred}" if "clerical_match_score" in cnames else ""
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE {escape_identifier(tmp_name)} AS SELECT {', '.join(proj_parts)} FROM {te}{where_sql}"  # noqa: S608
    )
    decided = int((con.execute(f"SELECT COUNT(*) FROM {escape_identifier(tmp_name)}").fetchone() or (0,))[0])  # noqa: S608
    return con, tmp_name, uid_col, raw_src_col or "source_dataset", decided


def _run_unfloored_labels_pipeline(linker: Linker, eval_table: str) -> _c.SplinkDataFrame:
    eff_lnk = _c.clone_linker_with_settings(
        linker, retain_matching_columns=True, retain_intermediate_calculation_columns=False
    )
    with SPLINK_BLOCKING_ANALYSIS_LOCK:
        pipe = _c.CTEPipeline()
        _c.enqueue_df_concat_with_tf(eff_lnk, pipe)
        if _c.linker_has_comparisons(eff_lnk):
            pipe.enqueue_list_of_sqls(_c.predictions_from_sample_of_pairwise_labels_sql(eff_lnk, eval_table))
        else:
            mw, mp = _c.linker_prior_mw_mp(eff_lnk)
            pipe.enqueue_list_of_sqls(_c.block_from_labels(eff_lnk, eval_table, include_clerical_match_score=True))
            br_col = _c.select_found_by_blocking_rules(_c.get_settings_obj(eff_lnk))
            base_cols = ", ".join(escape_identifier(c) for c in _c.blocked_label_projection_cols(eff_lnk))
            pipe.enqueue_sql(
                f"SELECT CAST({mw} AS DOUBLE) AS match_weight, CAST({mp} AS DOUBLE) AS match_probability, {base_cols}, {br_col} FROM __splink__df_blocked",  # noqa: S608
                "__splink__labels_with_predictions",
            )
        return cast("_c.SplinkDataFrame", cast("Any", eff_lnk)._db_api.sql_pipeline_to_splink_dataframe(pipe))


def cutpoint_band_case_sql(weight_expr: str, cutpoints: Sequence[float]) -> str:
    cps = [float(c) for c in cutpoints]
    if not cps:
        return "0::INTEGER"
    branches = " ".join(f"WHEN {weight_expr} < {cp}::DOUBLE THEN {idx}::INTEGER" for idx, cp in enumerate(cps))
    return f"CASE {branches} ELSE {len(cps)}::INTEGER END"


def _holdout_band_select_expr(con: _Con, le: str, cp_case: str, *, require_bands: bool = False) -> tuple[str, bool]:
    has_valid_band = (
        con.execute(
            f"SELECT 1 FROM {le} WHERE band_id IS NOT NULL AND CAST(band_id AS INTEGER) >= 0 LIMIT 1"  # noqa: S608
        ).fetchone()
        is not None
    )
    strict_band = require_bands or has_valid_band
    if (
        strict_band
        and con.execute(f"SELECT 1 FROM {le} WHERE band_id IS NULL OR CAST(band_id AS INTEGER) < 0 LIMIT 1").fetchone()  # noqa: S608
        is not None
    ):
        raise ValueError(
            "Holdout labels contain missing or negative band_id while band metadata is present; refusing to re-bin by current match_weight."
        )
    if strict_band:
        return "MAX(bl.band_id)", True
    return cp_case, False


def _resolve_src_pair_cols(col_map: Mapping[str, str], src_col: str) -> tuple[str | None, str | None]:
    sl = col_map.get(f"{src_col.lower()}_l") or col_map.get("source_dataset_l")
    sr = col_map.get(f"{src_col.lower()}_r") or col_map.get("source_dataset_r")
    return (sl, sr) if sl and sr else (None, None)


def _build_holdout_band_join_sql(
    con: _Con,
    pred_tbl: str,
    lbl_tbl: str,
    uid_col: str,
    cutpoints: Sequence[float],
    *,
    require_bands: bool = False,
    src_col: str = "source_dataset",
) -> str:
    pe = escape_identifier(pred_tbl)
    le = escape_identifier(lbl_tbl)
    p_cols = {str(r[0]).lower(): str(r[0]) for r in con.execute(f"DESCRIBE {pe}").fetchall()}
    l_cols = {str(r[0]).lower(): str(r[0]) for r in con.execute(f"DESCRIBE {le}").fetchall()}
    pul = escape_identifier(p_cols.get(f"{uid_col.lower()}_l", "unique_id_l"))
    pur = escape_identifier(p_cols.get(f"{uid_col.lower()}_r", "unique_id_r"))
    psl_c, psr_c = _resolve_src_pair_cols(p_cols, src_col)
    psl = f"COALESCE(CAST(p.{escape_identifier(psl_c)} AS VARCHAR), '')" if psl_c else "''"
    psr = f"COALESCE(CAST(p.{psr_c and escape_identifier(psr_c)} AS VARCHAR), '')" if psr_c else "''"
    cp_case = cutpoint_band_case_sql("CAST(p.match_weight AS DOUBLE)", cutpoints)
    mw_finite_where = " WHERE p.match_weight IS NOT NULL AND isfinite(CAST(p.match_weight AS DOUBLE))"
    if "band_id" not in l_cols:
        return (
            f"SELECT CAST(p.{pul} AS VARCHAR) AS uid_l, CAST(p.{pur} AS VARCHAR) AS uid_r, {psl} AS src_l, {psr} AS src_r, "  # noqa: S608
            f"CAST(p.clerical_match_score AS DOUBLE) AS clerical_match_score, CAST(p.match_weight AS DOUBLE) AS match_weight, "
            f"CAST(p.found_by_blocking_rules AS BOOLEAN) AS found_by_blocking_rules, {cp_case} AS band_id FROM {pe} p{mw_finite_where}"
        )
    band_sel, _ = _holdout_band_select_expr(con, le, cp_case, require_bands=require_bands)
    lul = escape_identifier(l_cols.get(f"{uid_col.lower()}_l", "unique_id_l"))
    lur = escape_identifier(l_cols.get(f"{uid_col.lower()}_r", "unique_id_r"))
    lsl_c, lsr_c = _resolve_src_pair_cols(l_cols, src_col)
    has_src = bool(psl_c and psr_c and lsl_c and lsr_c)
    bsl = f"COALESCE(CAST(b.{escape_identifier(lsl_c)} AS VARCHAR), '')" if (has_src and lsl_c) else "''"
    bsr = f"COALESCE(CAST(b.{escape_identifier(lsr_c)} AS VARCHAR), '')" if (has_src and lsr_c) else "''"
    ps_cond = f" AND {psl} = bl.s_l AND {psr} = bl.s_r" if has_src else ""
    ps_grp = f", p.{escape_identifier(psl_c)}, p.{escape_identifier(psr_c)}" if (psl_c and psr_c) else ""
    return (
        f"WITH band_lookup AS ("  # noqa: S608
        f"SELECT CAST(b.{lul} AS VARCHAR) AS u_l, {bsl} AS s_l, CAST(b.{lur} AS VARCHAR) AS u_r, {bsr} AS s_r, CAST(b.band_id AS INTEGER) AS band_id FROM {le} b "
        f"UNION ALL "
        f"SELECT CAST(b.{lur} AS VARCHAR) AS u_l, {bsr} AS s_l, CAST(b.{lul} AS VARCHAR) AS u_r, {bsl} AS s_r, CAST(b.band_id AS INTEGER) AS band_id FROM {le} b"
        f") "
        f"SELECT CAST(p.{pul} AS VARCHAR) AS uid_l, CAST(p.{pur} AS VARCHAR) AS uid_r, {psl} AS src_l, {psr} AS src_r, "
        f"CAST(p.clerical_match_score AS DOUBLE) AS clerical_match_score, CAST(p.match_weight AS DOUBLE) AS match_weight, "
        f"CAST(p.found_by_blocking_rules AS BOOLEAN) AS found_by_blocking_rules, "
        f"{band_sel} AS band_id "
        f"FROM {pe} p LEFT JOIN band_lookup bl ON CAST(p.{pul} AS VARCHAR) = bl.u_l AND CAST(p.{pur} AS VARCHAR) = bl.u_r{ps_cond} "
        f"{mw_finite_where} "
        f"GROUP BY p.{pul}, p.{pur}{ps_grp}, p.clerical_match_score, p.match_weight, p.found_by_blocking_rules"
    )


def score_holdout_labels_with_linker(
    linker: Linker,
    labels_table_name: str,
    *,
    cutpoints: Sequence[float] = (-4.0, 0.0, 4.0),
    require_bands: bool = False,
    include_unsure: bool = False,
) -> list[_Rec]:
    before = _c.splink_table_names(linker)
    con, tmp_tbl, uid_col, src_col, decided = _prepare_eval_labels_temp(
        linker, labels_table_name, include_unsure=include_unsure
    )
    sdf: _c.SplinkDataFrame | None = None
    try:
        if decided == 0:
            return []
        sdf = _run_unfloored_labels_pipeline(linker, tmp_tbl)
        join_sql = _build_holdout_band_join_sql(
            con, sdf.physical_name, tmp_tbl, uid_col, cutpoints, require_bands=require_bands, src_col=src_col
        )
        rows = cast("list[_Rec]", con.sql(join_sql).to_arrow_table().to_pylist())
        if any(r.get("band_id") is None or int(r["band_id"]) < 0 for r in rows):
            raise ValueError("Scored holdout labels are missing valid non-negative band_id assignments.")
        return rows
    finally:
        _c.drop_sdfs(sdf)
        drop_rel(con, tmp_tbl)
        _c.drop_created_tables(con, linker, before)


def evaluate_holdout_with_linker(
    linker: Linker,
    labels_table_name: str,
    band_populations: Mapping[int, int | float] | Sequence[int | float],
    *,
    threshold_weight: float | None = 0.0,
    cutpoints: Sequence[float] = (-4.0, 0.0, 4.0),
    match_weight_round_to_nearest: float | None = None,
) -> tuple[list[_Rec], dict[str, float]]:
    import pyarrow as pa

    pops = _normalize_band_populations(band_populations)
    rows = score_holdout_labels_with_linker(linker, labels_table_name, cutpoints=cutpoints, require_bands=bool(pops))
    if not rows or (con := _c.get_linker_duckdb_con(linker)) is None:
        return [], extract_truth_space_metrics_at_threshold([], threshold_weight=threshold_weight)
    raw = getattr(con, "_raw", con)
    tmp_ho = f"_fuse_ho_scored_{uuid.uuid4().hex[:8]}"
    ho_tbl = pa.Table.from_pylist(rows)
    raw.register(tmp_ho, ho_tbl)
    try:
        ho_cols = ", ".join(escape_identifier(c) for c in ho_tbl.column_names)
        recs = compute_horvitz_thompson_truth_space_from_scored(
            con,
            f"SELECT {ho_cols} FROM {escape_identifier(tmp_ho)}",  # noqa: S608
            pops,
            match_weight_round_to_nearest=match_weight_round_to_nearest,
        )
        return recs, extract_truth_space_metrics_at_threshold(recs, threshold_weight=threshold_weight)
    finally:
        with contextlib.suppress(Exception):
            raw.unregister(tmp_ho)
