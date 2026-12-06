"""Splink Layer Truth-Space, Davis-Goadrich PR-AUC, Horvitz-Thompson Holdout & Pairwise Ground-Truth Evaluation."""

from __future__ import annotations

import contextlib
import math
import uuid
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

from splink import DuckDBAPI

from fused_engine.sqlutil import drop_rel, escape_identifier, normalize_link_mode, project_select_sql

from . import _compat as _c
from .em import _chk_lbls, _is_finite_num

if TYPE_CHECKING:
    from collections.abc import Sequence

    import duckdb
    from splink import Linker

type _Rec = dict[str, Any]
type _Con = duckdb.DuckDBPyConnection

SPLINK_BLOCKING_ANALYSIS_LOCK = _c.SPLINK_BLOCKING_ANALYSIS_LOCK
_EVAL_M = ["f1", "accuracy", "specificity", "npv"]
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


def _normalize_truth_space_records(rows: list[_Rec]) -> list[_Rec]:
    for r in rows:
        if _is_finite_num(tt := r.get("truth_threshold")):
            r["truth_threshold"] = round(float(tt), 6)
    return rows


def compute_splink_truth_space_from_scored(con: _Con, labels_with_predictions_sql: str, **kw: Any) -> list[_Rec]:
    api, sdf = DuckDBAPI(connection=getattr(con, "_raw", con)), None
    with SPLINK_BLOCKING_ANALYSIS_LOCK:
        con.execute(f"CREATE OR REPLACE TEMP TABLE __splink__labels_with_predictions AS {labels_with_predictions_sql}")
        try:
            if (
                not (cnt := con.execute("SELECT COUNT(*) FROM __splink__labels_with_predictions").fetchone())
                or int(cnt[0]) == 0
            ):
                return []
            desc = con.execute("DESCRIBE __splink__labels_with_predictions").fetchall()
            if "found_by_blocking_rules" not in {str(r[0]).lower() for r in desc}:
                con.execute(
                    f"CREATE OR REPLACE TEMP TABLE __splink__labels_with_predictions AS SELECT {', '.join(escape_identifier(str(r[0])) for r in desc)}, TRUE AS found_by_blocking_rules FROM __splink__labels_with_predictions"  # noqa: S608
                )
            pipe = _c.CTEPipeline()
            pipe.enqueue_list_of_sqls(
                _c.truth_space_sqls(0.5, kw.get("match_weight_round_to_nearest", 0.1), kw.get("total_labels"), True)
            )
            sdf = api.sql_pipeline_to_splink_dataframe(pipe)
            return _normalize_truth_space_records(sdf.as_record_list())
        finally:
            _c.drop_sdfs(sdf)
            drop_rel(con, "__splink__labels_with_predictions")


def _clean_metric_float(v: float) -> float:
    return round(0.0 if not math.isfinite(v) else v, 6)


def _opt_finite(r: Mapping[str, Any], key: str, default: float = 0.0) -> float | None:
    if (raw := r.get(key)) is None:
        return default
    if isinstance(raw, bool):
        return None
    with contextlib.suppress(TypeError, ValueError):
        f = float(raw)
        return f if math.isfinite(f) else None
    return None


def _dg_segment_area(tp_a: float, fp_a: float, tp_b: float, fp_b: float, p_tot: float) -> float:
    """Davis-Goadrich (2006) / Boyd et al. (2013) analytical nonlinear PR-AUC segment integral."""
    dtp = tp_b - tp_a
    if dtp <= 0.0 or p_tot <= 0.0:
        return 0.0
    dfp = max(0.0, fp_b - fp_a)
    c = tp_a + fp_a
    if c <= 0.0:
        denom_b = tp_b + fp_b
        return (dtp / p_tot) * (tp_b / denom_b) if denom_b > 0.0 else 0.0
    slope1 = 1.0 + (dfp / dtp)
    integral = (dtp / slope1) + ((tp_a * slope1 - c) / (slope1 * slope1)) * math.log1p((slope1 * dtp) / c)
    return integral / p_tot


def _parse_pr_row(r: Mapping[str, Any]) -> tuple[float, float, float, float, float, bool] | None:
    rv = _opt_finite(r, "recall")
    if rv is None:
        return None
    has_raw_counts = r.get("tp") is not None or r.get("fp") is not None
    tp_opt, fp_opt = _opt_finite(r, "tp"), _opt_finite(r, "fp")
    has_counts = has_raw_counts and tp_opt is not None and fp_opt is not None and tp_opt >= 0.0 and fp_opt >= 0.0
    tp_b = tp_opt if has_counts and tp_opt is not None else 0.0
    fp_b = fp_opt if has_counts and fp_opt is not None else 0.0
    pv = (1.0 if (tp_b + fp_b) <= 0.0 else _opt_finite(r, "precision")) if has_counts else _opt_finite(r, "precision")
    if pv is None:
        return None
    p_raw = _opt_finite(r, "p")
    p_tot = p_raw if (p_raw is not None and p_raw > 0.0) else (tp_b / rv if (has_counts and rv > 0.0) else 0.0)
    return rv, pv, tp_b, fp_b, p_tot, has_counts


def compute_pr_auc(val: Sequence[_Rec]) -> float:
    """Compute tie-accurate PR-AUC via Davis-Goadrich nonlinear interpolation (step fallback if counts absent)."""
    pr_prev, tp_prev, fp_prev, raw_auc = 0.0, 0.0, 0.0, 0.0
    keyed = [
        (tt, r)
        for r in val
        if r.get("truth_threshold") is not None and (tt := _opt_finite(r, "truth_threshold")) is not None
    ]
    ordered = [r for _, r in sorted(keyed, key=lambda x: (x[0], -(_opt_finite(x[1], "recall") or -1.0)), reverse=True)]
    for r in ordered:
        if (parsed := _parse_pr_row(r)) is None:
            continue
        rv, pv, tp_b, fp_b, p_tot, has_counts = parsed
        if rv <= pr_prev:
            if has_counts and rv == pr_prev and tp_b == tp_prev and fp_b > fp_prev:
                fp_prev = fp_b
            continue
        if has_counts and tp_b > tp_prev and fp_b >= fp_prev and p_tot > 0.0:
            raw_auc += _dg_segment_area(tp_prev, fp_prev, tp_b, fp_b, p_tot)
            tp_prev, fp_prev = tp_b, fp_b
        else:
            raw_auc += (rv - pr_prev) * pv
        pr_prev = rv
    if not math.isfinite(raw_auc):
        return 0.0
    return round(max(0.0, min(1.0, raw_auc)), 6)


_compute_pr_auc = compute_pr_auc


def extract_truth_space_metrics_at_threshold(
    recs: list[_Rec], threshold_weight: float | None = 0.0
) -> dict[str, float]:
    ftw = float(threshold_weight) if threshold_weight is not None else 0.0
    ks = ("precision", "recall", "f1", "f0_5", "f2", "mcc", "pr_auc", "max_f1", "optimal_threshold_weight")
    zero = dict(zip(ks, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ftw), strict=True))
    if not recs:
        return zero
    val = [r for r in recs if r.get("truth_threshold") is not None and _opt_finite(r, "truth_threshold") is not None]
    if not val:
        return zero
    auc = compute_pr_auc(val)
    bf1 = max(
        val,
        key=lambda r: (
            _clean_metric_float(float(r.get("f1") or 0.0)),
            _clean_metric_float(float(r.get("accuracy") or 0.0)),
            float(r["truth_threshold"]),
        ),
    )
    mf1 = _clean_metric_float(float(bf1.get("f1") or 0.0))
    otw = round(float(bf1["truth_threshold"]), 4)
    if threshold_weight is None:
        row = bf1
    else:
        qual = [r for r in val if float(r["truth_threshold"]) >= ftw - 1e-6]
        if not qual:
            return {**zero, "pr_auc": auc, "max_f1": mf1, "optimal_threshold_weight": otw}
        row = min(qual, key=lambda r: float(r["truth_threshold"]))
    if float(row.get("p") or 0.0) <= 0.0:
        return {**zero, "pr_auc": auc, "max_f1": mf1, "optimal_threshold_weight": otw}
    denom = float(row.get("tp") or 0.0) + float(row.get("fp") or 0.0)
    pr = float(row.get("precision") or 0.0) if denom > 0.0 else 0.0
    vals = (
        _clean_metric_float(pr),
        _clean_metric_float(float(row.get("recall") or 0.0)),
        _clean_metric_float(float(row.get("f1") or 0.0)),
        _clean_metric_float(float(row.get("f0_5") or 0.0)),
        _clean_metric_float(float(row.get("f2") or 0.0)),
        _clean_metric_float(float(row.get("phi") or 0.0)),
        auc,
        mf1,
        otw,
    )
    return dict(zip(ks, vals, strict=True))


def _normalize_band_populations(
    band_populations: Mapping[int, int | float] | Sequence[int | float],
) -> dict[int, float]:
    items = band_populations.items() if isinstance(band_populations, Mapping) else enumerate(band_populations)
    out: dict[int, float] = {}
    for k, v in items:
        if not _is_finite_num(v):
            raise ValueError(f"Band population for band {k} must be a finite number, got {v!r}")
        out[int(k)] = float(v)
    return out


def _ht_truth_space_query_sql(
    ht_tbl_q: str, pops_sql: str, fb_expr: str, band_expr: str, threshold_actual: float, tt_adj_expr: str
) -> str:
    return (
        f"WITH band_pops AS ({pops_sql}), "  # noqa: S608
        f"decided_obs AS ("
        f"SELECT {band_expr} AS band_id, CAST(clerical_match_score AS DOUBLE) AS clerical_match_score, "
        f"CAST(match_weight AS DOUBLE) AS match_weight, {fb_expr} AS found_by_blocking_rules "
        f"FROM {ht_tbl_q} WHERE clerical_match_score IS NOT NULL AND match_weight IS NOT NULL"
        f"), "
        f"band_counts AS (SELECT band_id, COUNT(*)::DOUBLE AS n_decided FROM decided_obs GROUP BY band_id), "
        f"band_weights AS ("
        f"SELECT bc.band_id, CASE WHEN bc.n_decided > 0.0 AND bp.n_pop > 0.0 THEN GREATEST(bp.n_pop, bc.n_decided) / bc.n_decided "
        f"WHEN bc.n_decided > 0.0 AND bp.n_pop IS NULL THEN 1.0::DOUBLE ELSE 0.0::DOUBLE END AS ht_weight "
        f"FROM band_counts bc LEFT JOIN band_pops bp ON bp.band_id = bc.band_id"
        f"), "
        f"weighted_obs AS ("
        f"SELECT {tt_adj_expr} AS truth_threshold_adj, bw.ht_weight AS ht_weight, "
        f"CASE WHEN d.clerical_match_score >= {threshold_actual} THEN bw.ht_weight ELSE 0.0::DOUBLE END AS w_pos, "
        f"CASE WHEN d.clerical_match_score >= {threshold_actual} THEN 0.0::DOUBLE ELSE bw.ht_weight END AS w_neg "
        f"FROM decided_obs d INNER JOIN band_weights bw ON bw.band_id = d.band_id"
        f"), "
        f"grouped AS ("
        f"SELECT truth_threshold_adj AS truth_threshold, SUM(ht_weight) AS w_total_row, SUM(w_pos) AS w_pos, SUM(w_neg) AS w_neg "
        f"FROM weighted_obs GROUP BY truth_threshold_adj"
        f"), "
        f"truth_stats AS ("
        f"SELECT truth_threshold, SUM(w_total_row) OVER () AS total_clerical_labels, SUM(w_pos) OVER () AS p, SUM(w_neg) OVER () AS n, "
        f"SUM(w_pos) OVER (ORDER BY truth_threshold DESC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS tp, "
        f"SUM(w_neg) OVER (ORDER BY truth_threshold DESC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS fp, "
        f"COALESCE(SUM(w_pos) OVER (ORDER BY truth_threshold ASC ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0.0::DOUBLE) AS fn, "
        f"COALESCE(SUM(w_neg) OVER (ORDER BY truth_threshold ASC ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0.0::DOUBLE) AS tn "
        f"FROM grouped"
        f") "
        f"SELECT truth_threshold, "
        f"CASE WHEN truth_threshold >= 0.0 THEN 1.0::DOUBLE / (1.0::DOUBLE + POWER(2.0::DOUBLE, -truth_threshold)) "
        f"ELSE POWER(2.0::DOUBLE, truth_threshold) / (1.0::DOUBLE + POWER(2.0::DOUBLE, truth_threshold)) END AS match_probability, "
        f"CAST(total_clerical_labels AS DOUBLE) AS total_clerical_labels, CAST(p AS DOUBLE) AS p, CAST(n AS DOUBLE) AS n, "
        f"CAST(tp AS DOUBLE) AS tp, CAST(tn AS DOUBLE) AS tn, CAST(fp AS DOUBLE) AS fp, CAST(fn AS DOUBLE) AS fn, "
        f'CASE WHEN total_clerical_labels <= 0.0 THEN 0.0::DOUBLE ELSE CAST(p / total_clerical_labels AS DOUBLE) END AS "P_rate", '
        f'CASE WHEN total_clerical_labels <= 0.0 THEN 0.0::DOUBLE ELSE CAST(n / total_clerical_labels AS DOUBLE) END AS "N_rate", '
        f"CASE WHEN p <= 0.0 THEN 0.0::DOUBLE ELSE CAST(tp / p AS DOUBLE) END AS tp_rate, "
        f"CASE WHEN n <= 0.0 THEN 0.0::DOUBLE ELSE CAST(tn / n AS DOUBLE) END AS tn_rate, "
        f"CASE WHEN n <= 0.0 THEN 0.0::DOUBLE ELSE CAST(fp / n AS DOUBLE) END AS fp_rate, "
        f"CASE WHEN p <= 0.0 THEN 0.0::DOUBLE ELSE CAST(fn / p AS DOUBLE) END AS fn_rate, "
        f"CASE WHEN (tp + fp) <= 0.0 THEN 1.0::DOUBLE ELSE CAST(tp / (tp + fp) AS DOUBLE) END AS precision, "
        f"CASE WHEN p <= 0.0 THEN 0.0::DOUBLE ELSE CAST(tp / p AS DOUBLE) END AS recall, "
        f"CASE WHEN n <= 0.0 THEN 0.0::DOUBLE ELSE CAST(tn / n AS DOUBLE) END AS specificity, "
        f"CASE WHEN (tn + fn) <= 0.0 THEN 1.0::DOUBLE ELSE CAST(tn / (tn + fn) AS DOUBLE) END AS npv, "
        f"CASE WHEN (p + n) <= 0.0 THEN 0.0::DOUBLE ELSE CAST((tp + tn) / (p + n) AS DOUBLE) END AS accuracy, "
        f"CASE WHEN (2.0 * tp + fn + fp) <= 0.0 THEN 0.0::DOUBLE ELSE CAST((2.0 * tp) / (2.0 * tp + fn + fp) AS DOUBLE) END AS f1, "
        f"CASE WHEN (5.0 * tp + 4.0 * fn + fp) <= 0.0 THEN 0.0::DOUBLE ELSE CAST((5.0 * tp) / (5.0 * tp + 4.0 * fn + fp) AS DOUBLE) END AS f2, "
        f"CASE WHEN (1.25 * tp + 0.25 * fn + fp) <= 0.0 THEN 0.0::DOUBLE ELSE CAST((1.25 * tp) / (1.25 * tp + 0.25 * fn + fp) AS DOUBLE) END AS f0_5, "
        f"CASE WHEN ((4.0 * tp * tn) + ((tp + tn) * (fp + fn))) <= 0.0 THEN 0.0::DOUBLE ELSE CAST((4.0 * tp * tn) / ((4.0 * tp * tn) + ((tp + tn) * (fp + fn))) AS DOUBLE) END AS p4, "
        f"CASE WHEN (tn + fn) <= 0.0 OR (tp + fp) <= 0.0 OR p <= 0.0 OR n <= 0.0 THEN 0.0::DOUBLE "
        f"ELSE CAST(((tp * tn) - (fp * fn)) / SQRT((tp + fp) * p * n * (tn + fn)) AS DOUBLE) END AS phi "
        f"FROM truth_stats WHERE truth_threshold >= -998.0::DOUBLE ORDER BY truth_threshold ASC"
    )


def _check_ht_band_coverage(con: _Con, ht_tbl_q: str, pops: Mapping[int, float], pops_sql: str, band_expr: str) -> bool:
    if pops:
        invalid_sql = (
            f"SELECT bc.band_id, bp.n_pop, bc.n_decided FROM ("  # noqa: S608
            f"SELECT {band_expr} AS band_id, COUNT(*) AS n_decided FROM {ht_tbl_q} "
            f"WHERE clerical_match_score IS NOT NULL AND match_weight IS NOT NULL GROUP BY 1"
            f") bc LEFT JOIN ({pops_sql}) bp ON bp.band_id = bc.band_id "
            f"WHERE bc.n_decided > 0 AND (bc.band_id IS NULL OR bc.band_id < 0 OR bp.n_pop IS NULL OR bp.n_pop <= 0.0) LIMIT 1"
        )
        if (bad := con.execute(invalid_sql).fetchone()) is not None:
            raise ValueError(
                f"Holdout band {bad[0]} has non-positive population N_h={bad[1]} for {int(bad[2])} decided label(s)."
            )
    if any(v > 0.0 for v in pops.values()):
        missing_sql = (
            f"SELECT 1 FROM ({pops_sql}) bp "  # noqa: S608
            f"LEFT JOIN (SELECT {band_expr} AS band_id, COUNT(*) AS n_decided FROM {ht_tbl_q} "
            f"WHERE clerical_match_score IS NOT NULL AND match_weight IS NOT NULL GROUP BY 1) bc "
            f"ON bc.band_id = bp.band_id WHERE bp.n_pop > 0.0 AND COALESCE(bc.n_decided, 0) = 0 LIMIT 1"
        )
        if con.execute(missing_sql).fetchone() is not None:
            return False
    return True


def _validate_ht_float_params(kw: Mapping[str, Any]) -> tuple[float, str]:
    raw_ta = kw.get("threshold_actual", 0.5)
    if not _is_finite_num(raw_ta):
        raise ValueError("threshold_actual must be a finite number")
    ta = float(raw_ta)
    r_near = kw.get("match_weight_round_to_nearest")
    if r_near is None:
        return ta, "d.match_weight"
    if not _is_finite_num(r_near) or (rn := float(r_near)) <= 0.0:
        raise ValueError("match_weight_round_to_nearest must be a finite positive number")
    return ta, f"(CAST({rn} AS DOUBLE) * ROUND(d.match_weight / CAST({rn} AS DOUBLE)))"


def compute_horvitz_thompson_truth_space_from_scored(
    con: _Con,
    scored_with_bands_sql: str,
    band_populations: Mapping[int, int | float] | Sequence[int | float],
    **kw: Any,
) -> list[_Rec]:
    pops = _normalize_band_populations(band_populations)
    if pops:
        vals_sql = ", ".join(f"({int(b)}::INTEGER, {float(n)}::DOUBLE)" for b, n in sorted(pops.items()))
        pops_sql = f"SELECT v.band_id, v.n_pop FROM (VALUES {vals_sql}) AS v(band_id, n_pop)"  # noqa: S608
    else:
        pops_sql = "SELECT NULL::INTEGER AS band_id, NULL::DOUBLE AS n_pop WHERE 1=0"
    threshold_actual, tt_expr = _validate_ht_float_params(kw)
    unblocked_zero = bool(kw.get("positives_not_captured_by_blocking_rules_scored_as_zero", True))
    tt_adj_expr = (
        f"CASE WHEN d.found_by_blocking_rules THEN {tt_expr} ELSE -999.0::DOUBLE END" if unblocked_zero else tt_expr
    )
    ht_tbl = f"_fuse_ht_lbls_{uuid.uuid4().hex[:8]}"
    ht_tbl_q = escape_identifier(ht_tbl)
    con.execute(f"CREATE OR REPLACE TEMP TABLE {ht_tbl_q} AS {scored_with_bands_sql}")
    try:
        cnt = con.execute(f"SELECT COUNT(*) FROM {ht_tbl_q}").fetchone()  # noqa: S608
        if not cnt or int(cnt[0]) == 0:
            return []
        cset = {str(r[0]).lower() for r in con.execute(f"DESCRIBE {ht_tbl_q}").fetchall()}
        fb_expr = "CAST(found_by_blocking_rules AS BOOLEAN)" if "found_by_blocking_rules" in cset else "TRUE"
        band_expr = "CAST(band_id AS INTEGER)" if "band_id" in cset else "0::INTEGER"
        if not _check_ht_band_coverage(con, ht_tbl_q, pops, pops_sql, band_expr):
            return []
        q_sql = _ht_truth_space_query_sql(ht_tbl_q, pops_sql, fb_expr, band_expr, threshold_actual, tt_adj_expr)
        return _normalize_truth_space_records(cast("list[_Rec]", con.sql(q_sql).to_arrow_table().to_pylist()))
    finally:
        drop_rel(con, ht_tbl)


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
    ns, nsl, nsr = _ns_expr("source_dataset"), _ns_expr("s.source_dataset_l"), _ns_expr("s.source_dataset_r")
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
        f"FROM {se} s WHERE {sul_e} IS NOT NULL AND {sur_e} IS NOT NULL"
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
        f"WHERE {sul} != {sur} GROUP BY LEAST({sul}, {sur}), GREATEST({sul}, {sur})"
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


def evaluate_thresholds_from_labels(linker: Linker, labels_table_name: str | None = None, **kw: Any) -> list[_Rec]:
    con, tbl, te, cnames, ecols, _, need_alias = _chk_lbls(linker, labels_table_name or kw.get("labels_table"))
    before, et, tmp, df = _c.splink_table_names(linker), tbl, None, None
    try:
        if "clerical_match_score" in cnames or need_alias:
            et = tmp = f"_fuse_eval_labels_{uuid.uuid4().hex[:8]}"
            where_sql = " WHERE clerical_match_score IS NOT NULL" if "clerical_match_score" in cnames else ""
            con.execute(f"CREATE OR REPLACE TEMP TABLE {escape_identifier(tmp)} AS SELECT {ecols} FROM {te}{where_sql}")  # noqa: S608
        if not _c.linker_has_comparisons(linker):
            df = _run_unfloored_labels_pipeline(linker, et)
            return compute_splink_truth_space_from_scored(
                con,
                project_select_sql(con, df.physical_name),
                match_weight_round_to_nearest=kw.get("match_weight_round_to_nearest", 0.1),
            )
        ak: _Rec = {
            "threshold_match_probability": float(kw.get("threshold_match_probability", 0.5)),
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


def _prepare_eval_labels_temp(linker: Linker, labels_table_name: str | None) -> tuple[_Con, str, str, str, int]:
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
    where_sql = " WHERE clerical_match_score IS NOT NULL" if "clerical_match_score" in cnames else ""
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
    if "band_id" not in l_cols:
        return (
            f"SELECT CAST(p.{pul} AS VARCHAR) AS uid_l, CAST(p.{pur} AS VARCHAR) AS uid_r, {psl} AS src_l, {psr} AS src_r, "  # noqa: S608
            f"CAST(p.clerical_match_score AS DOUBLE) AS clerical_match_score, CAST(p.match_weight AS DOUBLE) AS match_weight, "
            f"CAST(p.found_by_blocking_rules AS BOOLEAN) AS found_by_blocking_rules, {cp_case} AS band_id FROM {pe} p"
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
        f"GROUP BY p.{pul}, p.{pur}{ps_grp}, p.clerical_match_score, p.match_weight, p.found_by_blocking_rules"
    )


def score_holdout_labels_with_linker(
    linker: Linker,
    labels_table_name: str,
    *,
    cutpoints: Sequence[float] = (-4.0, 0.0, 4.0),
    require_bands: bool = False,
) -> list[_Rec]:
    before = _c.splink_table_names(linker)
    con, tmp_tbl, uid_col, src_col, decided = _prepare_eval_labels_temp(linker, labels_table_name)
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
