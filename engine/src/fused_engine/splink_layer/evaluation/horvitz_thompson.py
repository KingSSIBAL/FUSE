"""Horvitz-Thompson band-weighted truth-space estimation."""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

from fused_engine.splink_layer.em import CLERICAL_MATCH_THRESHOLD
from fused_engine.splink_layer.em.probabilities import _is_finite_num
from fused_engine.splink_layer.evaluation.truth_space import _normalize_truth_space_records
from fused_engine.sqlutil import drop_rel, escape_identifier

if TYPE_CHECKING:
    from collections.abc import Sequence

    import duckdb

type _Rec = dict[str, Any]
type _Con = duckdb.DuckDBPyConnection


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


_VALID_HT_ROW_SQL = (
    "TRY_CAST(clerical_match_score AS DOUBLE) IS NOT NULL "
    "AND isfinite(TRY_CAST(clerical_match_score AS DOUBLE)) "
    "AND TRY_CAST(clerical_match_score AS DOUBLE) >= 0.0 "
    "AND TRY_CAST(clerical_match_score AS DOUBLE) <= 1.0 "
    "AND TRY_CAST(match_weight AS DOUBLE) IS NOT NULL "
    "AND isfinite(TRY_CAST(match_weight AS DOUBLE))"
)


def _ht_truth_space_query_sql(
    ht_tbl_q: str, pops_sql: str, fb_expr: str, band_expr: str, threshold_actual: float, tt_adj_expr: str
) -> str:
    return (
        f"WITH band_pops AS ({pops_sql}), "  # noqa: S608
        f"decided_obs AS ("
        f"SELECT {band_expr} AS band_id, TRY_CAST(clerical_match_score AS DOUBLE) AS clerical_match_score, "
        f"TRY_CAST(match_weight AS DOUBLE) AS match_weight, {fb_expr} AS found_by_blocking_rules "
        f"FROM {ht_tbl_q} WHERE {_VALID_HT_ROW_SQL}"
        f"), "
        f"band_counts AS (SELECT band_id, COUNT(*)::DOUBLE AS n_decided FROM decided_obs GROUP BY band_id), "
        f"band_weights AS ("
        f"SELECT bc.band_id, CASE WHEN bc.n_decided > 0.0 AND bp.n_pop > 0.0 THEN bp.n_pop / bc.n_decided "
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
        f"FROM truth_stats WHERE isfinite(truth_threshold) AND truth_threshold >= -998.0::DOUBLE ORDER BY truth_threshold ASC"
    )


def _check_ht_band_coverage(con: _Con, ht_tbl_q: str, pops: Mapping[int, float], pops_sql: str, band_expr: str) -> bool:
    counts_sub = (
        f"SELECT {band_expr} AS band_id, COUNT(*) AS n_decided FROM {ht_tbl_q} WHERE {_VALID_HT_ROW_SQL} GROUP BY 1"  # noqa: S608
    )
    if pops:
        invalid_sql = (
            f"SELECT bc.band_id, bp.n_pop, bc.n_decided FROM ({counts_sub}) bc "  # noqa: S608
            f"LEFT JOIN ({pops_sql}) bp ON bp.band_id = bc.band_id "
            f"WHERE bc.n_decided > 0 AND (bc.band_id IS NULL OR bc.band_id < 0 OR bp.n_pop IS NULL OR bp.n_pop <= 0.0) LIMIT 1"
        )
        if (bad := con.execute(invalid_sql).fetchone()) is not None:
            raise ValueError(
                f"HOLDOUT_INVALID_BANDS: Holdout band {bad[0]} has non-positive population N_h={bad[1]} for {int(bad[2])} decided label(s)."
            )
    if any(v > 0.0 for v in pops.values()):
        missing_sql = (
            f"SELECT 1 FROM ({pops_sql}) bp LEFT JOIN ({counts_sub}) bc "  # noqa: S608
            f"ON bc.band_id = bp.band_id WHERE bp.n_pop > 0.0 AND COALESCE(bc.n_decided, 0) = 0 LIMIT 1"
        )
        if con.execute(missing_sql).fetchone() is not None:
            return False
    if pops:
        over_sql = (
            f"SELECT bc.band_id, bp.n_pop, bc.n_decided FROM ({counts_sub}) bc "  # noqa: S608
            f"INNER JOIN ({pops_sql}) bp ON bp.band_id = bc.band_id "
            f"WHERE bc.n_decided > bp.n_pop + 1e-9 LIMIT 1"
        )
        if (over := con.execute(over_sql).fetchone()) is not None:
            raise ValueError(
                f"HOLDOUT_INVALID_BANDS: Holdout band {over[0]} has decided count n_h={int(over[2])} exceeding population N_h={over[1]}."
            )
    return True


def _validate_ht_float_params(kw: Mapping[str, Any]) -> tuple[float, str]:
    raw_ta = kw.get("threshold_actual", CLERICAL_MATCH_THRESHOLD)
    if not _is_finite_num(raw_ta) or not (0.0 <= (ta := float(raw_ta)) <= 1.0):
        raise ValueError("threshold_actual must be a finite number in [0.0, 1.0]")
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
