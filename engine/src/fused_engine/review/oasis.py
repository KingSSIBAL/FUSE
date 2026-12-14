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
_Z_975: float = 1.959963984540054


def _resolve_f1_override(f1_estimate: float | None) -> float | None:
    if f1_estimate is None:
        return None
    val = _finite_float(f1_estimate, "f1_estimate")
    if not (0.0 <= val <= 1.0):
        raise ValueError("f1_estimate must lie in [0, 1]")
    return val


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
    f1_estimate: float | None = None,
) -> list[float]:
    thr = _finite_float(threshold_p, "threshold_p")
    flr = _finite_float(exploration_floor, "exploration_floor")
    cap = _non_bool_int(max_population, "max_population")
    f1_ov = _resolve_f1_override(f1_estimate)
    if not (0.0 <= thr <= 1.0) or not (0.0 <= flr <= 1.0) or cap < 1:
        raise ValueError("threshold_p and exploration_floor must lie in [0, 1] and max_population >= 1")
    n = len(probs)
    if n > cap:
        raise ValueError(f"probs length ({n}) exceeds max_population ({cap})")
    if n == 0:
        return []
    f1_base = _oasis_f1_baseline(probs, thr)
    f1_0 = f1_base if f1_ov is None else f1_ov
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
    f1_estimate: float | None = None,
) -> tuple[str, int]:
    """Compute OASIS F1 propensities inside DuckDB with O(1) Python memory."""
    thr = _finite_float(threshold_p, "threshold_p")
    flr = _finite_float(exploration_floor, "exploration_floor")
    f1_ov = _resolve_f1_override(f1_estimate)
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
    f1_0 = ((2.0 * e_tp / f1_den) if f1_den > 0.0 else 0.0) if f1_ov is None else f1_ov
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


def _sample_influence_vectors(
    sample_rows: Sequence[tuple[float, float, float]], thr: float
) -> tuple[list[float], list[float]]:
    z_tp: list[float] = []
    z_fn: list[float] = []
    n_samp = len(sample_rows)
    for p_raw, y_raw, prob_raw in sample_rows:
        p_idx = min(1.0, max(0.0, _finite_float(p_raw, "sample_p")))
        y_f = _finite_float(y_raw, "sample_labels")
        prob_f = _finite_float(prob_raw, "sample_probs")
        if prob_f <= 0.0:
            raise ValueError("Invalid non-positive sampling probability")
        resid = y_f - p_idx
        u_val = resid / prob_f
        step_val = resid / (n_samp * prob_f)
        if not math.isfinite(u_val) or not math.isfinite(step_val):
            raise ValueError("Sampling probability too small; importance-weighted correction overflowed")
        if p_idx >= thr:
            z_tp.append(u_val)
            z_fn.append(0.0)
        else:
            z_tp.append(0.0)
            z_fn.append(u_val)
    return z_tp, z_fn


def _sample_row_corrections(sample_rows: Sequence[tuple[float, float, float]], thr: float) -> tuple[float, float]:
    n_samp = len(sample_rows)
    if n_samp == 0:
        return 0.0, 0.0
    z_tp, z_fn = _sample_influence_vectors(sample_rows, thr)
    corr_tp = math.fsum(z_tp) / n_samp
    corr_fn = math.fsum(z_fn) / n_samp
    if not math.isfinite(corr_tp) or not math.isfinite(corr_fn):
        raise ValueError("Sampling probability too small; importance-weighted correction overflowed")
    return corr_tp, corr_fn


def _extract_indexed_sample_rows(
    pop_probs: Sequence[float],
    sample_indices: Sequence[int],
    sample_labels: Sequence[int],
    sample_probs: Sequence[float],
) -> list[tuple[float, float, float]]:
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
    return rows


def _wald_ci95(est: float, var_val: float) -> tuple[float, float]:
    hw = _Z_975 * math.sqrt(max(0.0, var_val)) if math.isfinite(var_val) else 0.0
    return max(0.0, min(1.0, est - hw)), max(0.0, min(1.0, est + hw))


def _delta_var(ratio: float, a: float, b: float, vt_u: float, ctf_u: float, vf_u: float) -> float:
    quad = max(0.0, a * a * vt_u + 2.0 * a * b * ctf_u + b * b * vf_u)
    sd = ratio * math.sqrt(quad)
    return sd * sd


def _oasis_scaled_variances(
    tp_c: float, fp_c: float, fn_c: float, z_tp: Sequence[float], z_fn: Sequence[float]
) -> tuple[float, float, float]:
    n = len(z_tp)
    s_z = max(max((abs(x) for x in z_tp), default=0.0), max((abs(x) for x in z_fn), default=0.0))
    if n < 2 or s_z <= 0.0:
        return 0.0, 0.0, 0.0
    zt_s = [x / s_z for x in z_tp]
    zf_s = [x / s_z for x in z_fn]
    mt_s, mf_s = math.fsum(zt_s) / n, math.fsum(zf_s) / n
    denom_cov = float(n * (n - 1))
    vt_u = math.fsum((x - mt_s) * (x - mt_s) for x in zt_s) / denom_cov
    vf_u = math.fsum((x - mf_s) * (x - mf_s) for x in zf_s) / denom_cov
    ctf_u = math.fsum((a - mt_s) * (b - mf_s) for a, b in zip(zt_s, zf_s, strict=True)) / denom_cov
    v_p = v_r = v_f1 = 0.0
    if (m_p := max(tp_c, fp_c)) > 0.0:
        r_p = (s_z / m_p) / ((tp_c / m_p) + (fp_c / m_p))
        v_p = _delta_var(r_p, 1.0, 0.0, vt_u, ctf_u, vf_u)
    if (m_r := max(tp_c, fn_c)) > 0.0:
        den_r_u = (tp_c / m_r) + (fn_c / m_r)
        gp_u, gf_u = (fn_c / m_r) / den_r_u, -(tp_c / m_r) / den_r_u
        v_r = _delta_var((s_z / m_r) / den_r_u, gp_u, gf_u, vt_u, ctf_u, vf_u)
    if (m_f := max(tp_c, fp_c, fn_c)) > 0.0:
        tp_u, fp_u, fn_u = tp_c / m_f, fp_c / m_f, fn_c / m_f
        den_f_u = 2.0 * tp_u + fp_u + fn_u
        gt_u, gn_u = (2.0 * (tp_u + fp_u + fn_u)) / den_f_u, (-2.0 * tp_u) / den_f_u
        v_f1 = _delta_var((s_z / m_f) / den_f_u, gt_u, gn_u, vt_u, ctf_u, vf_u)
    if not all(map(math.isfinite, (v_p, v_r, v_f1))):
        raise ValueError("Sampling probability too small; importance-weighted variance overflowed")
    return v_p, v_r, v_f1


def _oasis_variance_and_cis(
    tp: float,
    fp: float,
    fn: float,
    precision: float,
    recall: float,
    f1: float,
    z_tp: Sequence[float],
    z_fn: Sequence[float],
) -> dict[str, float]:
    v_p, v_r, v_f1 = _oasis_scaled_variances(max(0.0, tp), max(0.0, fp), max(0.0, fn), z_tp, z_fn)
    p_lo, p_hi = _wald_ci95(precision, v_p)
    r_lo, r_hi = _wald_ci95(recall, v_r)
    f_lo, f_hi = _wald_ci95(f1, v_f1)
    return {
        "precision_var": v_p,
        "recall_var": v_r,
        "f1_var": v_f1,
        "precision_ci_95_lower": p_lo,
        "precision_ci_95_upper": p_hi,
        "recall_ci_95_lower": r_lo,
        "recall_ci_95_upper": r_hi,
        "f1_ci_95_lower": f_lo,
        "f1_ci_95_upper": f_hi,
    }


def _classification_ratios(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
    tp_c, fp_c, fn_c = max(0.0, tp), max(0.0, fp), max(0.0, fn)
    scale = max(tp_c, fp_c, fn_c)
    if not math.isfinite(scale) or scale <= 0.0:
        return 0.0, 0.0, 0.0
    if scale > 1e150:
        tp_c, fp_c, fn_c = tp_c / scale, fp_c / scale, fn_c / scale
    precision = tp_c / (tp_c + fp_c) if (tp_c + fp_c) > 0.0 else 0.0
    recall = tp_c / (tp_c + fn_c) if (tp_c + fn_c) > 0.0 else 0.0
    f1_den = 2.0 * tp_c + fp_c + fn_c
    f1 = (2.0 * tp_c / f1_den) if f1_den > 0.0 else 0.0
    return precision, recall, f1


def _finalize_active_metrics(
    tp: float,
    fp: float,
    fn: float,
    total_matches: float,
    sample_rows: Sequence[tuple[float, float, float]],
    thr: float,
    *,
    include_variance: bool = False,
) -> dict[str, float]:
    z_tp: list[float] = []
    z_fn: list[float] = []
    if sample_rows:
        z_tp, z_fn = _sample_influence_vectors(sample_rows, thr)
        n_samp = len(sample_rows)
        corr_tp = math.fsum(z_tp) / n_samp
        corr_fn = math.fsum(z_fn) / n_samp
        if not math.isfinite(corr_tp) or not math.isfinite(corr_fn):
            raise ValueError("Sampling probability too small; importance-weighted correction overflowed")
        tp += corr_tp
        fp -= corr_tp
        fn += corr_fn
        total_matches += corr_tp + corr_fn
    if not all(map(math.isfinite, (tp, fp, fn, total_matches))):
        raise ValueError("Sampling probability too small; importance-weighted correction overflowed")
    precision, recall, f1 = _classification_ratios(tp, fp, fn)
    out = {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "total_matches": total_matches,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
    if include_variance:
        out.update(_oasis_variance_and_cis(tp, fp, fn, precision, recall, f1, z_tp, z_fn))
    return out


def estimate_active_inference_metrics_chunked(
    pop_prob_chunks: Iterable[Sequence[float]],
    sample_rows: Sequence[tuple[float, float, float]],
    *,
    threshold_p: float = 0.5,
    include_variance: bool = False,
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
        return _finalize_active_metrics(0.0, 0.0, 0.0, 0.0, [], thr, include_variance=include_variance)
    return _finalize_active_metrics(tp, fp, fn, total_matches, sample_rows, thr, include_variance=include_variance)


def estimate_active_inference_metrics_duckdb(
    con: Any,
    source_sql: str,
    sample_rows: Sequence[tuple[float, float, float]],
    *,
    prob_col: str = "match_probability",
    threshold_p: float = 0.5,
    include_variance: bool = False,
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
        res = _finalize_active_metrics(0.0, 0.0, 0.0, 0.0, [], thr, include_variance=include_variance)
        res["population_size"] = 0.0
        res["sample_size"] = 0.0
        return res
    res = _finalize_active_metrics(
        float(row[1]), float(row[2]), float(row[3]), float(row[4]), sample_rows, thr, include_variance=include_variance
    )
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
    include_variance: bool = False,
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
        return _finalize_active_metrics(0.0, 0.0, 0.0, 0.0, [], thr, include_variance=include_variance)
    tp, fp, fn, total_matches = _accumulate_pop_plugin(pop_probs, thr)
    sample_rows = (
        _extract_indexed_sample_rows(pop_probs, sample_indices, sample_labels, sample_probs) if sample_indices else []
    )
    return _finalize_active_metrics(tp, fp, fn, total_matches, sample_rows, thr, include_variance=include_variance)


def update_oasis_f1_propensities(
    probs: Sequence[float],
    sample_indices: Sequence[int],
    sample_labels: Sequence[int],
    sample_probs: Sequence[float],
    *,
    threshold_p: float = 0.5,
    exploration_floor: float = 0.15,
    max_population: int = 1_000_000,
) -> tuple[list[float], float]:
    """Adaptively update OASIS instrumental propensities from running active-inference F1 estimate."""
    est = estimate_active_inference_metrics(
        probs, sample_indices, sample_labels, sample_probs, threshold_p=threshold_p, max_population=max_population
    )
    running_f1 = min(1.0, max(0.0, est["f1"]))
    updated_q = compute_oasis_f1_propensities(
        probs,
        threshold_p=threshold_p,
        exploration_floor=exploration_floor,
        max_population=max_population,
        f1_estimate=running_f1,
    )
    return updated_q, running_f1
