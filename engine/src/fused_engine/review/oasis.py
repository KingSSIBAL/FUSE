"""OASIS F1 propensities and active-inference metric estimators (streaming & DuckDB-backed)."""

from __future__ import annotations

import array
import math
import uuid
from typing import TYPE_CHECKING, Any

import sqlglot
from sqlglot import errors as sg_errors

from fused_engine import sqlutil as su
from fused_engine.sqlutil import finite_float as _finite_float
from fused_engine.sqlutil import non_bool_int as _non_bool_int

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

_OASIS_CHUNK_SIZE: int = 65_536


def _oasis_f1_baseline(probs: Sequence[float], thr: float) -> float:
    e_tp = sum_yh = sum_p = 0.0
    for raw_p in probs:
        p = min(1.0, max(0.0, _finite_float(raw_p, "probs")))
        sum_p += p
        if p >= thr:
            e_tp += p
            sum_yh += 1.0
    f1_den = sum_yh + sum_p
    return (2.0 * e_tp / f1_den) if f1_den > 0.0 else 0.0


def compute_oasis_f1_propensities(
    probs: Sequence[float],
    threshold_p: float = 0.5,
    *,
    exploration_floor: float = 0.15,
    max_population: int = 1_000_000,
) -> list[float]:
    thr = _finite_float(threshold_p, "threshold_p")
    flr = _finite_float(exploration_floor, "exploration_floor")
    cap = _non_bool_int(max_population, "max_population")
    if not (0.0 <= thr <= 1.0) or not (0.0 <= flr <= 1.0) or cap < 1:
        raise ValueError("threshold_p and exploration_floor must lie in [0, 1] and max_population >= 1")
    n = len(probs)
    if n > cap:
        raise ValueError(f"probs length ({n}) exceeds max_population ({cap})")
    if n == 0:
        return []
    f1_0 = _oasis_f1_baseline(probs, thr)
    w_pos, w_neg = 1.0 - 0.5 * f1_0, 0.5 * f1_0
    u_buf = array.array("d")
    u_sum = 0.0
    for start in range(0, n, _OASIS_CHUNK_SIZE):
        for rp in probs[start : start + _OASIS_CHUNK_SIZE]:
            p = min(1.0, max(0.0, float(rp)))
            u = (w_pos if p >= thr else w_neg) * math.sqrt(max(1e-4, p * (1.0 - p)))
            u_buf.append(u)
            u_sum += u
    if u_sum <= 0.0:
        return [1.0 / n] * n
    unif = flr / n
    scale = (1.0 - flr) / u_sum
    for i in range(n):
        u_buf[i] = scale * u_buf[i] + unif
    return u_buf.tolist()


def _validate_oasis_order_by(order_by: str | None) -> str:
    if order_by is None:
        return ""
    cleaned = order_by.strip()
    if not cleaned or ";" in cleaned:
        raise ValueError("order_by must be a valid non-empty SQL ORDER BY expression")
    try:
        stmts = sqlglot.parse(f"SELECT 1 ORDER BY {cleaned}", read="duckdb")
    except sg_errors.ParseError as exc:
        raise ValueError(f"Invalid order_by expression: {exc}") from exc
    if len(stmts) != 1 or stmts[0] is None or stmts[0].args.get("order") is None:
        raise ValueError("order_by must be a valid SQL ORDER BY expression")
    return f"ORDER BY {cleaned}"


def compute_oasis_f1_propensities_duckdb(
    con: Any,
    source_sql: str,
    *,
    prob_col: str = "match_probability",
    threshold_p: float = 0.5,
    exploration_floor: float = 0.15,
    output_table: str | None = None,
    order_by: str | None = None,
) -> tuple[str, int]:
    """Compute OASIS F1 propensities inside DuckDB with O(1) Python memory."""
    thr = _finite_float(threshold_p, "threshold_p")
    flr = _finite_float(exploration_floor, "exploration_floor")
    if not (0.0 <= thr <= 1.0) or not (0.0 <= flr <= 1.0):
        raise ValueError("threshold_p and exploration_floor must lie in [0, 1]")
    over_clause = _validate_oasis_order_by(order_by)
    q_col = su.escape_identifier(prob_col)
    target = output_table or f"_fuse_oasis_prop_{uuid.uuid4().hex[:8]}"
    q_out = su.escape_identifier(target)
    stats_sql = (
        f"WITH _p AS (SELECT LEAST(1.0, GREATEST(0.0, CAST({q_col} AS DOUBLE))) AS p FROM ({source_sql}) AS _src WHERE {q_col} IS NOT NULL AND isfinite(CAST({q_col} AS DOUBLE))) "  # noqa: S608
        f"SELECT COUNT(*)::BIGINT, COALESCE(SUM(CASE WHEN p >= ? THEN p ELSE 0.0 END), 0.0), COALESCE(SUM(CASE WHEN p >= ? THEN 1.0 ELSE 0.0 END), 0.0), COALESCE(SUM(p), 0.0) FROM _p"
    )
    row = con.execute(stats_sql, [thr, thr]).fetchone()
    n = int(row[0]) if row and row[0] is not None else 0
    if n == 0:
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE {q_out} AS SELECT CAST(0 AS BIGINT) AS row_idx, CAST(0.0 AS DOUBLE) AS propensity WHERE 1=0"
        )
        return target, 0
    e_tp, sum_yh, sum_p = float(row[1]), float(row[2]), float(row[3])
    f1_den = sum_yh + sum_p
    f1_0 = (2.0 * e_tp / f1_den) if f1_den > 0.0 else 0.0
    w_pos, w_neg = 1.0 - 0.5 * f1_0, 0.5 * f1_0
    u_expr = "(CASE WHEN p >= ? THEN ? ELSE ? END) * SQRT(GREATEST(1e-4, p * (1.0 - p)))"
    mat_sql = (
        f"CREATE OR REPLACE TEMP TABLE {q_out} AS "  # noqa: S608
        f"WITH _p AS (SELECT ROW_NUMBER() OVER ({over_clause}) - 1 AS row_idx, LEAST(1.0, GREATEST(0.0, CAST({q_col} AS DOUBLE))) AS p FROM ({source_sql}) AS _src WHERE {q_col} IS NOT NULL AND isfinite(CAST({q_col} AS DOUBLE))), "
        f"_u AS (SELECT row_idx, {u_expr} AS u FROM _p), "
        f"_tot AS (SELECT SUM(u) AS u_sum, COUNT(*)::DOUBLE AS n_tot FROM _u) "
        f"SELECT _u.row_idx, CASE WHEN _tot.u_sum > 0.0 THEN ((1.0 - ?) / _tot.u_sum) * _u.u + (? / _tot.n_tot) ELSE 1.0 / _tot.n_tot END AS propensity "
        f"FROM _u CROSS JOIN _tot ORDER BY _u.row_idx"
    )
    con.execute(mat_sql, [thr, w_pos, w_neg, flr, flr])
    return target, n


def _accumulate_pop_plugin(pop_probs: Sequence[float], thr: float) -> tuple[float, float, float, float]:
    tp = fp = fn = total_matches = 0.0
    for raw_p in pop_probs:
        p = min(1.0, max(0.0, _finite_float(raw_p, "pop_probs")))
        total_matches += p
        if p >= thr:
            tp += p
            fp += 1.0 - p
        else:
            fn += p
    return tp, fp, fn, total_matches


def _sample_row_corrections(sample_rows: Sequence[tuple[float, float, float]], thr: float) -> tuple[float, float]:
    n_samp = len(sample_rows)
    corr_tp = corr_fn = 0.0
    for p_raw, y_raw, prob_raw in sample_rows:
        p_idx = min(1.0, max(0.0, _finite_float(p_raw, "sample_p")))
        y_f = _finite_float(y_raw, "sample_labels")
        prob_f = _finite_float(prob_raw, "sample_probs")
        if prob_f <= 0.0:
            raise ValueError("Invalid non-positive sampling probability")
        delta = (y_f - p_idx) / (n_samp * prob_f)
        if p_idx >= thr:
            corr_tp += delta
        else:
            corr_fn += delta
    return corr_tp, corr_fn


def _active_inference_corrections(
    pop_probs: Sequence[float],
    thr: float,
    sample_indices: Sequence[int],
    sample_labels: Sequence[int],
    sample_probs: Sequence[float],
) -> tuple[float, float]:
    n_pop = len(pop_probs)
    rows: list[tuple[float, float, float]] = []
    for idx_raw, y_raw, prob_raw in zip(sample_indices, sample_labels, sample_probs, strict=True):
        idx = _non_bool_int(idx_raw, "sample index")
        if not (0 <= idx < n_pop):
            raise ValueError("Invalid sample index or non-positive sampling probability")
        rows.append(
            (
                float(pop_probs[idx]),
                float(_finite_float(y_raw, "sample_labels")),
                float(_finite_float(prob_raw, "sample_probs")),
            )
        )
    return _sample_row_corrections(rows, thr)


def _classification_ratios(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
    tp_c, fp_c, fn_c = max(0.0, tp), max(0.0, fp), max(0.0, fn)
    precision = tp_c / (tp_c + fp_c) if (tp_c + fp_c) > 0.0 else 0.0
    recall = tp_c / (tp_c + fn_c) if (tp_c + fn_c) > 0.0 else 0.0
    f1_den = 2.0 * tp_c + fp_c + fn_c
    f1 = (2.0 * tp_c / f1_den) if f1_den > 0.0 else 0.0
    return precision, recall, f1


def _finalize_active_metrics(
    tp: float, fp: float, fn: float, total_matches: float, sample_rows: Sequence[tuple[float, float, float]], thr: float
) -> dict[str, float]:
    if sample_rows:
        corr_tp, corr_fn = _sample_row_corrections(sample_rows, thr)
        tp += corr_tp
        fp -= corr_tp
        fn += corr_fn
        total_matches += corr_tp + corr_fn
    precision, recall, f1 = _classification_ratios(tp, fp, fn)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "total_matches": total_matches,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def estimate_active_inference_metrics_chunked(
    pop_prob_chunks: Iterable[Sequence[float]],
    sample_rows: Sequence[tuple[float, float, float]],
    *,
    threshold_p: float = 0.5,
) -> dict[str, float]:
    """Stream population probability chunks in O(1) memory and apply active-inference sample corrections."""
    thr = _finite_float(threshold_p, "threshold_p")
    if not (0.0 <= thr <= 1.0):
        raise ValueError("threshold_p must lie in [0, 1]")
    tp = fp = fn = total_matches = 0.0
    n_pop = 0
    for chunk in pop_prob_chunks:
        n_pop += len(chunk)
        c_tp, c_fp, c_fn, c_tot = _accumulate_pop_plugin(chunk, thr)
        tp += c_tp
        fp += c_fp
        fn += c_fn
        total_matches += c_tot
    if n_pop == 0:
        if sample_rows:
            raise ValueError("Invalid sample index on empty population")
        return {"tp": 0.0, "fp": 0.0, "fn": 0.0, "total_matches": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    return _finalize_active_metrics(tp, fp, fn, total_matches, sample_rows, thr)


def estimate_active_inference_metrics_duckdb(
    con: Any,
    source_sql: str,
    sample_rows: Sequence[tuple[float, float, float]],
    *,
    prob_col: str = "match_probability",
    threshold_p: float = 0.5,
) -> dict[str, float]:
    """Compute OASIS active-inference metrics by streaming population plug-in totals inside DuckDB."""
    thr = _finite_float(threshold_p, "threshold_p")
    if not (0.0 <= thr <= 1.0):
        raise ValueError("threshold_p must lie in [0, 1]")
    q_col = su.escape_identifier(prob_col)
    q = (
        f"WITH _p AS (SELECT LEAST(1.0, GREATEST(0.0, CAST({q_col} AS DOUBLE))) AS p FROM ({source_sql}) AS _src WHERE {q_col} IS NOT NULL AND isfinite(CAST({q_col} AS DOUBLE))) "  # noqa: S608
        f"SELECT COUNT(*)::BIGINT, COALESCE(SUM(CASE WHEN p >= ? THEN p ELSE 0.0 END), 0.0), COALESCE(SUM(CASE WHEN p >= ? THEN 1.0 - p ELSE 0.0 END), 0.0), "
        f"COALESCE(SUM(CASE WHEN p < ? THEN p ELSE 0.0 END), 0.0), COALESCE(SUM(p), 0.0) FROM _p"
    )
    row = con.execute(q, [thr, thr, thr]).fetchone()
    n_pop = int(row[0]) if row and row[0] is not None else 0
    if n_pop == 0:
        if sample_rows:
            raise ValueError("Invalid sample index on empty population")
        return {
            "tp": 0.0,
            "fp": 0.0,
            "fn": 0.0,
            "total_matches": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "population_size": 0.0,
            "sample_size": 0.0,
        }
    res = _finalize_active_metrics(float(row[1]), float(row[2]), float(row[3]), float(row[4]), sample_rows, thr)
    res["population_size"] = float(n_pop)
    res["sample_size"] = float(len(sample_rows))
    return res


def estimate_active_inference_metrics(
    pop_probs: Sequence[float],
    sample_indices: Sequence[int],
    sample_labels: Sequence[int],
    sample_probs: Sequence[float],
    *,
    threshold_p: float = 0.5,
    max_population: int = 1_000_000,
) -> dict[str, float]:
    thr = _finite_float(threshold_p, "threshold_p")
    cap = _non_bool_int(max_population, "max_population")
    if not (0.0 <= thr <= 1.0) or cap < 1:
        raise ValueError("threshold_p must lie in [0, 1] and max_population >= 1")
    if not (len(sample_indices) == len(sample_labels) == len(sample_probs)):
        raise ValueError("sample_indices, sample_labels, and sample_probs must have equal length")
    if len(pop_probs) > cap:
        raise ValueError(f"pop_probs length ({len(pop_probs)}) exceeds max_population ({cap})")
    if not pop_probs:
        if sample_indices:
            raise ValueError("Invalid sample index on empty population")
        return {"tp": 0.0, "fp": 0.0, "fn": 0.0, "total_matches": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    tp, fp, fn, total_matches = _accumulate_pop_plugin(pop_probs, thr)
    if sample_indices:
        corr_tp, corr_fn = _active_inference_corrections(pop_probs, thr, sample_indices, sample_labels, sample_probs)
        tp += corr_tp
        fp -= corr_tp
        fn += corr_fn
        total_matches += corr_tp + corr_fn
    precision, recall, f1 = _classification_ratios(tp, fp, fn)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "total_matches": total_matches,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
