"""Statistical estimators, survey CIs, Manski bounds, and model delta helpers for Dashboard."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, TypeGuard

from fused_engine.schemas.review_outputs import ConfidenceInterval95
from fused_engine.storage.models import version_variants

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from fused_engine.storage.models import ModelVersion

_Z_975 = 1.959963984540054
_UNSUPERVISED_KINDS = frozenset({"em", "u", "prior"})
COMPARE_METRIC_KEYS: tuple[str, ...] = ("f1", "precision", "recall", "f0_5", "f2", "b3_f1", "pr_auc", "mcc")


def _is_finite_real(val: object) -> TypeGuard[int | float]:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def safe_float(val: Any, min_val: float = 0.0, max_val: float = 1.0, default: float = 0.0) -> float:
    try:
        if val is None:
            return default
        v = float(val)
        return default if (math.isnan(v) or math.isinf(v)) else max(min_val, min(max_val, v))
    except (ValueError, TypeError, ZeroDivisionError):
        return default


def finite_metric(raw: Any, *, min_val: float = 0.0, max_val: float = 1.0) -> float | None:
    if not _is_finite_real(raw):
        return None
    val = float(raw)
    return max(min_val, min(max_val, val))


def fbeta(p: float, r: float, beta: float) -> float:
    b2 = beta * beta
    denom = b2 * p + r
    return round((1.0 + b2) * p * r / denom, 6) if denom > 0.0 else 0.0


def _tally_ht_band_confusion(scored_rows: Sequence[Mapping[str, Any]], threshold_w: float) -> dict[int, list[int]]:
    counts: dict[int, list[int]] = {}
    for r in scored_rows:
        sc, mw = r.get("clerical_match_score"), r.get("match_weight")
        if sc is None or mw is None or float(sc) < 0.0:
            continue
        cell = counts.setdefault(int(r.get("band_id", 0)), [0, 0, 0, 0])
        cell[0] += 1
        y_pos = float(sc) >= 0.5
        p_pos = bool(r.get("found_by_blocking_rules", True)) and float(mw) >= threshold_w
        if y_pos and p_pos:
            cell[1] += 1
        elif p_pos:
            cell[2] += 1
        elif y_pos:
            cell[3] += 1
    return counts


def _tally_ht_band_outcomes(scored_rows: Sequence[Mapping[str, Any]], threshold_w: float) -> dict[int, list[int]]:
    return {b: [c[0], c[1], c[2] + c[3]] for b, c in _tally_ht_band_confusion(scored_rows, threshold_w).items()}


def _has_valid_ht_strata(pops: Mapping[int, float], counts: Mapping[int, list[int]]) -> bool:
    if (
        not pops
        or not counts
        or not any(v > 0.0 for v in pops.values())
        or any(pops.get(b, 0.0) <= 0.0 for b in counts)
    ):
        return False
    return not any(
        n_pop > 0.0 and (counts.get(b, [0])[0] == 0 or (n_pop > counts[b][0] and counts[b][0] < 2))
        for b, n_pop in pops.items()
    )


def _ht_weighted_totals(pops: Mapping[int, float], counts: Mapping[int, list[int]]) -> tuple[float, float, bool]:
    tp_hat = 0.0
    err_hat = 0.0
    incomplete = False
    for b, (n_h, a_h, m_h) in counts.items():
        n_pop = pops.get(b, 0.0)
        if n_pop > n_h:
            incomplete = True
        w = max(n_pop, float(n_h)) / n_h
        tp_hat += w * a_h
        err_hat += w * m_h
    return tp_hat, err_hat, incomplete


def _ht_confusion_totals(
    pops: Mapping[int, float], counts: Mapping[int, list[int]]
) -> tuple[float, float, float, bool]:
    tp_hat, fp_hat, fn_hat, incomplete = 0.0, 0.0, 0.0, False
    for b, (n_h, tp_h, fp_h, fn_h) in counts.items():
        n_pop = pops.get(b, 0.0)
        if n_pop > n_h:
            incomplete = True
        w = max(n_pop, float(n_h)) / n_h
        tp_hat += w * tp_h
        fp_hat += w * fp_h
        fn_hat += w * fn_h
    return tp_hat, fp_hat, fn_hat, incomplete


def _ht_two_group_variance(
    pops: Mapping[int, float], counts_2g: Mapping[int, tuple[int, int, int]], g1: float, g2: float
) -> float:
    var = 0.0
    for b, (n_h, c1, c2) in counts_2g.items():
        n_pop = max(pops[b], float(n_h))
        if n_pop > n_h:
            mean_z = (c1 * g1 + c2 * g2) / n_h
            c0 = n_h - c1 - c2
            s2_z = (c1 * (g1 - mean_z) ** 2 + c2 * (g2 - mean_z) ** 2 + c0 * (mean_z * mean_z)) / (n_h - 1)
            var += (n_pop * n_pop) * (1.0 - (n_h / n_pop)) * (s2_z / n_h)
    return var


def ht_linearized_f1_variance(
    pops: Mapping[int, float], counts: Mapping[int, Sequence[int]], tp_hat: float, err_hat: float, denom: float
) -> float:
    denom_sq = denom * denom
    return _ht_two_group_variance(
        pops, {b: (c[0], c[1], c[2]) for b, c in counts.items()}, (2.0 * err_hat) / denom_sq, (-2.0 * tp_hat) / denom_sq
    )


def ht_linearized_precision_variance(
    pops: Mapping[int, float], counts: Mapping[int, Sequence[int]], tp_hat: float, fp_hat: float
) -> float:
    """Woodruff linearized stratified SRS variance for Precision over (n_h, tp_h, fp_h[, fn_h]) stratum tallies."""
    denom = tp_hat + fp_hat
    if denom <= 0.0:
        return 0.0
    denom_sq = denom * denom
    return _ht_two_group_variance(
        pops, {b: (c[0], c[1], c[2]) for b, c in counts.items()}, fp_hat / denom_sq, -tp_hat / denom_sq
    )


def ht_linearized_recall_variance(
    pops: Mapping[int, float], counts: Mapping[int, Sequence[int]], tp_hat: float, fn_hat: float
) -> float:
    """Woodruff linearized stratified SRS variance for Recall over (n_h, tp_h, fp_h, fn_h) stratum tallies."""
    denom = tp_hat + fn_hat
    if denom <= 0.0:
        return 0.0
    denom_sq = denom * denom
    return _ht_two_group_variance(
        pops, {b: (c[0], c[1], c[3]) for b, c in counts.items()}, fn_hat / denom_sq, -tp_hat / denom_sq
    )


def _cf_clamp(val: float) -> float:
    return 1e-30 if abs(val) < 1e-30 else val


def _betacf(x: float, a: float, b: float) -> float:
    """Lentz continued fraction for regularized incomplete beta I_x(a, b)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 / _cf_clamp(1.0 - (qab * x / qap))
    h = d
    for m in range(1, 200):
        m2 = 2 * m
        aa = (m * (b - m) * x) / ((qam + m2) * (a + m2))
        d = 1.0 / _cf_clamp(1.0 + aa * d)
        c = _cf_clamp(1.0 + aa / c)
        h *= d * c
        aa = -((a + m) * (qab + m) * x) / ((a + m2) * (qap + m2))
        d = 1.0 / _cf_clamp(1.0 + aa * d)
        c = _cf_clamp(1.0 + aa / c)
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-12:
            break
    return h


def _beta_front_factor(x: float, a: float, b: float) -> float | None:
    try:
        log_bt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    except OverflowError:
        return None
    return math.exp(min(700.0, log_bt)) if log_bt > -745.0 else 0.0


def _beta_step(x: float, a: float, b: float) -> float:
    return 1.0 if x >= 1.0 / (1.0 + (b / a)) else 0.0


def _betainc_tail(x: float, a: float, b: float, bt: float) -> float:
    use_lower = x < 1.0 / (1.0 + (b + 1.0) / (a + 1.0))
    cf = _betacf(x, a, b) if use_lower else _betacf(1.0 - x, b, a)
    if not math.isfinite(cf):
        return _beta_step(x, a, b)
    val = (bt * cf / a) if use_lower else (1.0 - (bt * cf / b))
    if not math.isfinite(val):
        return _beta_step(x, a, b)
    return min(1.0, max(0.0, val))


def _betainc(x: float, a: float, b: float) -> float:
    if not all(map(_is_finite_real, (x, a, b))):
        return 0.0
    if x <= 0.0:
        return 0.0
    if x >= 1.0 or a <= 0.0:
        return 1.0
    if b <= 0.0:
        return 0.0
    bt = _beta_front_factor(x, a, b)
    if not bt:
        return _beta_step(x, a, b)
    return _betainc_tail(x, a, b, bt)


def _beta_ppf(q: float, a: float, b: float) -> float:
    if q <= 0.0:
        return 0.0
    if q >= 1.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(52):
        mid = 0.5 * (lo + hi)
        if _betainc(mid, a, b) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _student_t_975(df: int) -> float:
    if df <= 0:
        return _Z_975
    x = _beta_ppf(0.05, 0.5 * df, 0.5)
    return _Z_975 if x <= 0.0 else math.sqrt(df * ((1.0 / x) - 1.0))


def _korn_graubard_ci95(est: float, var_val: float, n_tot: int, n_strata: int) -> tuple[float, float] | None:
    """Kish-FPC Korn-Graubard (1998) exact Beta CI for stratified survey proportions/ratios."""
    if not all(map(_is_finite_real, (est, var_val))) or var_val <= 0.0 or n_tot <= 0:
        return None
    p = max(0.0, min(1.0, float(est)))
    if p <= 0.0 or p >= 1.0:
        return None
    n_eff = min(1e12, (p * (1.0 - p)) / float(var_val))
    t_crit = _student_t_975(max(1, n_tot - n_strata))
    n_adj = max(1.0, min(1e12, n_eff * ((_Z_975 / t_crit) ** 2)))
    x_eff = min(n_adj - 1e-12, max(1e-12, p * n_adj))
    lo = _beta_ppf(0.025, x_eff, n_adj - x_eff + 1.0)
    hi = _beta_ppf(0.975, x_eff + 1.0, n_adj - x_eff)
    return max(0.0, min(1.0, lo)), max(0.0, min(1.0, hi))


def _ws_hypergeom_upper_95(n_int: int, n_h: int) -> float:
    log_alpha = math.log(0.05)
    log_denom = math.lgamma(n_int + 1) - math.lgamma(n_int - n_h + 1)
    lo, hi = 0, n_int - n_h
    while lo < hi:
        mid = (lo + hi + 1) // 2
        log_p0 = (math.lgamma(n_int - mid + 1) - math.lgamma(n_int - mid - n_h + 1)) - log_denom
        if log_p0 >= log_alpha:
            lo = mid
        else:
            hi = mid - 1
    return float(lo)


def _wendell_schmee_zero_hit_upper_95(n_pop: float, n_h: int) -> float:
    """Exact Wendell-Schmee (1996) finite-population hypergeometric 95% upper bound on unseen errors."""
    if not all(map(_is_finite_real, (n_pop, n_h))) or n_h <= 0 or n_pop <= n_h:
        return 0.0
    n_int = round(n_pop)
    if abs(n_pop - n_int) > 1e-6 or n_int <= n_h or n_int > 10_000_000:
        return (n_pop - n_h) * (-math.expm1(math.log(0.05) / n_h))
    return _ws_hypergeom_upper_95(n_int, n_h)


def _ht_zero_hit_fn_upper_95(pops: Mapping[int, float], counts: Mapping[int, list[int]]) -> float:
    total = 0.0
    for b, (n_h, a_h, m_h) in counts.items():
        n_pop = pops.get(b, 0.0)
        if n_pop > n_h and a_h == 0 and m_h == 0 and n_h > 0:
            total += _wendell_schmee_zero_hit_upper_95(n_pop, n_h)
    return total


def _ht_zero_hit_fp_upper_95(pops: Mapping[int, float], counts: Mapping[int, list[int]]) -> float:
    total = 0.0
    for b, c in counts.items():
        if pops.get(b, 0.0) > c[0] and c[1] > 0 and c[2] == 0:
            total += _wendell_schmee_zero_hit_upper_95(pops[b], c[0])
    return total


def _has_incomplete_count(pops: Mapping[int, float], counts: Mapping[int, list[int]], col_idx: int) -> bool:
    return any(pops.get(b, 0.0) > c[0] and c[col_idx] > 0 for b, c in counts.items())


def _combine_kg_and_ws_bounds(
    est: float,
    tp_hat: float,
    denom: float,
    kg_bounds: tuple[float, float] | None,
    e_zero: float,
    has_inc_err: bool,
    *,
    is_f1: bool,
) -> tuple[float | None, tuple[float, float, float] | None]:
    if e_zero <= 0.0:
        if kg_bounds is None:
            return None, None
        lo, hi = round(kg_bounds[0], 4), round(kg_bounds[1], 4)
        hw = round(max(0.0, hi - lo) / 2.0, 4)
        return hw, (lo, hi, hw)
    if tp_hat <= 0.0:
        return None, None
    ws_lo = ((2.0 * tp_hat) / (denom + e_zero)) if is_f1 else (tp_hat / (denom + e_zero))
    if kg_bounds is not None and ws_lo >= kg_bounds[0]:
        lo, hi = round(kg_bounds[0], 4), round(kg_bounds[1], 4)
        hw = round(max(0.0, hi - lo) / 2.0, 4)
        return hw, (lo, hi, hw)
    lo = round(max(0.0, ws_lo), 4)
    hi = (
        round(min(1.0, kg_bounds[1]), 4) if kg_bounds is not None else (1.0 if has_inc_err else round(min(1.0, est), 4))
    )
    return None, (lo, hi, round(max(0.0, hi - lo) / 2.0, 4))


def compute_ht_f1_ci95_bounds(
    scored_rows: Sequence[Mapping[str, Any]], band_populations: Sequence[float], threshold_w: float
) -> tuple[float | None, tuple[float, float, float] | None]:
    pops = {i: float(v) for i, v in enumerate(band_populations)}
    counts = _tally_ht_band_outcomes(scored_rows, threshold_w)
    if not _has_valid_ht_strata(pops, counts):
        return None, None
    tp_hat, err_hat, incomplete = _ht_weighted_totals(pops, counts)
    denom = 2.0 * tp_hat + err_hat
    if denom <= 0.0:
        return (None, None) if incomplete else (0.0, (0.0, 0.0, 0.0))
    f1_hat = (2.0 * tp_hat) / denom
    if not incomplete:
        v = round(max(0.0, min(1.0, f1_hat)), 4)
        return 0.0, (v, v, 0.0)
    n_tot = sum(c[0] for c in counts.values())
    var_f1 = (
        ht_linearized_f1_variance(pops, counts, tp_hat, err_hat, denom) if (tp_hat > 0.0 and err_hat > 0.0) else 0.0
    )
    kg_bounds = _korn_graubard_ci95(f1_hat, var_f1, n_tot, len(counts))
    e_zero = _ht_zero_hit_fn_upper_95(pops, counts)
    has_inc_err = _has_incomplete_count(pops, counts, 2)
    return _combine_kg_and_ws_bounds(f1_hat, tp_hat, denom, kg_bounds, e_zero, has_inc_err, is_f1=True)


def _compute_precision_ci95(
    pops: Mapping[int, float], counts: Mapping[int, list[int]], tp_hat: float, fp_hat: float, incomplete: bool
) -> tuple[float, float, float] | None:
    denom_p = tp_hat + fp_hat
    if denom_p <= 0.0:
        return None if incomplete else (0.0, 0.0, 0.0)
    p_hat = tp_hat / denom_p
    if not incomplete:
        v = round(max(0.0, min(1.0, p_hat)), 4)
        return (v, v, 0.0)
    n_tot = sum(c[0] for c in counts.values())
    var_p = ht_linearized_precision_variance(pops, counts, tp_hat, fp_hat) if (tp_hat > 0.0 and fp_hat > 0.0) else 0.0
    kg_bounds = _korn_graubard_ci95(p_hat, var_p, n_tot, len(counts))
    e_zero_fp = _ht_zero_hit_fp_upper_95(pops, counts)
    has_inc_fp = _has_incomplete_count(pops, counts, 2)
    return _combine_kg_and_ws_bounds(p_hat, tp_hat, denom_p, kg_bounds, e_zero_fp, has_inc_fp, is_f1=False)[1]


def _compute_recall_ci95(
    pops: Mapping[int, float], counts: Mapping[int, list[int]], tp_hat: float, fn_hat: float, incomplete: bool
) -> tuple[float, float, float] | None:
    denom_r = tp_hat + fn_hat
    if denom_r <= 0.0:
        return None if incomplete else (0.0, 0.0, 0.0)
    r_hat = tp_hat / denom_r
    if not incomplete:
        v = round(max(0.0, min(1.0, r_hat)), 4)
        return (v, v, 0.0)
    n_tot = sum(c[0] for c in counts.values())
    var_r = ht_linearized_recall_variance(pops, counts, tp_hat, fn_hat) if (tp_hat > 0.0 and fn_hat > 0.0) else 0.0
    kg_bounds = _korn_graubard_ci95(r_hat, var_r, n_tot, len(counts))
    e_zero = _ht_zero_hit_fn_upper_95(
        pops, {b: [c[0], c[1], c[3]] for b, c in counts.items() if (c[0] - c[1] - c[2] - c[3]) > 0}
    )
    has_inc_fn = _has_incomplete_count(pops, counts, 3)
    return _combine_kg_and_ws_bounds(r_hat, tp_hat, denom_r, kg_bounds, e_zero, has_inc_fn, is_f1=False)[1]


def compute_ht_precision_recall_ci95(
    scored_rows: Sequence[Mapping[str, Any]], band_populations: Sequence[float], threshold_w: float
) -> tuple[tuple[float, float, float] | None, tuple[float, float, float] | None]:
    pops = {i: float(v) for i, v in enumerate(band_populations)}
    counts = _tally_ht_band_confusion(scored_rows, threshold_w)
    if not _has_valid_ht_strata(pops, counts):
        return None, None
    tp_hat, fp_hat, fn_hat, incomplete = _ht_confusion_totals(pops, counts)
    prec_ci = _compute_precision_ci95(pops, counts, tp_hat, fp_hat, incomplete)
    rec_ci = _compute_recall_ci95(pops, counts, tp_hat, fn_hat, incomplete)
    return prec_ci, rec_ci


def _tally_unsure_by_band(
    unsure_rows: Sequence[Mapping[str, Any]],
    threshold_w: float,
    missing_unsure_by_band: Mapping[int, int] | None = None,
) -> dict[int, list[int]]:
    uns: dict[int, list[int]] = {}
    for r in unsure_rows:
        cell = uns.setdefault(int(r.get("band_id", 0)), [0, 0])
        mw = r.get("match_weight")
        if mw is not None and bool(r.get("found_by_blocking_rules", True)) and float(mw) >= threshold_w:
            cell[0] += 1
        else:
            cell[1] += 1
    for b, cnt in (missing_unsure_by_band or {}).items():
        if cnt > 0:
            uns.setdefault(int(b), [0, 0])[1] += int(cnt)
    return uns


def _has_valid_manski_strata(
    pops: Mapping[int, float], dec_counts: Mapping[int, list[int]], uns_counts: Mapping[int, list[int]]
) -> bool:
    all_bands = set(dec_counts) | set(uns_counts)
    if any(pops.get(b, 0.0) <= 0.0 for b in all_bands):
        return False
    return not any(
        n_pop > 0.0 and (dec_counts.get(b, [0])[0] + sum(uns_counts.get(b, [0, 0]))) == 0 for b, n_pop in pops.items()
    )


def _manski_weighted_totals(
    pops: Mapping[int, float], is_strat: bool, dec_counts: Mapping[int, list[int]], uns_counts: Mapping[int, list[int]]
) -> tuple[float, float, float, float]:
    tp_d, err_d, w_u1, w_u0 = 0.0, 0.0, 0.0, 0.0
    for b in set(dec_counts) | set(uns_counts):
        n_dec, tp_h, fp_h, fn_h = dec_counts.get(b, [0, 0, 0, 0])
        u1_h, u0_h = uns_counts.get(b, [0, 0])
        n_tot = n_dec + u1_h + u0_h
        if n_tot <= 0:
            continue
        w = (max(pops[b], float(n_tot)) / float(n_tot)) if is_strat else 1.0
        tp_d += w * tp_h
        err_d += w * (fp_h + fn_h)
        w_u1 += w * u1_h
        w_u0 += w * u0_h
    return tp_d, err_d, w_u1, w_u0


def compute_ht_manski_f1_bounds(
    decided_rows: Sequence[Mapping[str, Any]],
    unsure_rows: Sequence[Mapping[str, Any]],
    band_populations: Sequence[float],
    threshold_w: float,
    *,
    missing_unsure_by_band: Mapping[int, int] | None = None,
) -> tuple[float | None, float | None]:
    uns_counts = _tally_unsure_by_band(unsure_rows, threshold_w, missing_unsure_by_band)
    if sum(u1 + u0 for u1, u0 in uns_counts.values()) <= 0:
        return None, None
    dec_counts = _tally_ht_band_confusion(decided_rows, threshold_w)
    pops = {i: float(v) for i, v in enumerate(band_populations)}
    is_strat = any(v > 0.0 for v in pops.values())
    if is_strat and not _has_valid_manski_strata(pops, dec_counts, uns_counts):
        return None, None
    tp_d, err_d, w_u1, w_u0 = _manski_weighted_totals(pops, is_strat, dec_counts, uns_counts)
    denom_lo = 2.0 * tp_d + err_d + w_u1 + w_u0
    f1_lo = max(0.0, min(1.0, (2.0 * tp_d) / denom_lo)) if denom_lo > 0.0 else 0.0
    tp_hi = tp_d + w_u1
    denom_hi = 2.0 * tp_hi + err_d
    f1_hi = max(0.0, min(1.0, (2.0 * tp_hi) / denom_hi)) if denom_hi > 0.0 else 0.0
    return f1_lo, f1_hi


def _missing_unsure_counts(
    expected: Mapping[int, int] | None, scored_unsure: Sequence[Mapping[str, Any]], *, stratified_bands: bool = True
) -> dict[int, int]:
    if not expected:
        return {}
    if not stratified_bands:
        rem = sum(expected.values()) - len(scored_unsure)
        return {0: rem} if rem > 0 else {}
    seen: dict[int, int] = {}
    for r in scored_unsure:
        bk = int(r.get("band_id", 0))
        seen[bk] = seen.get(bk, 0) + 1
    return {b: cnt - seen.get(b, 0) for b, cnt in expected.items() if cnt > seen.get(b, 0)}


def attach_holdout_intervals(
    metrics: dict[str, float],
    decided_rows: Sequence[Mapping[str, Any]],
    unsure_rows: Sequence[Mapping[str, Any]],
    band_populations: Sequence[float],
    threshold_w: float,
    *,
    has_recs: bool,
    n_unsure: int,
    expected_unsure_by_band: Mapping[int, int] | None,
    stratified_bands: bool = True,
) -> None:
    if has_recs:
        ci95, ci_bounds = compute_ht_f1_ci95_bounds(decided_rows, band_populations, threshold_w)
        if ci95 is not None:
            metrics["f1_ci95"] = ci95
        if ci_bounds is not None:
            metrics["ci_95_lower"], metrics["ci_95_upper"], metrics["ci_95_half_width"] = ci_bounds
        p_ci, r_ci = compute_ht_precision_recall_ci95(decided_rows, band_populations, threshold_w)
        if p_ci is not None:
            (
                metrics["precision_ci_95_lower"],
                metrics["precision_ci_95_upper"],
                metrics["precision_ci_95_half_width"],
            ) = p_ci
        if r_ci is not None:
            metrics["recall_ci_95_lower"], metrics["recall_ci_95_upper"], metrics["recall_ci_95_half_width"] = r_ci
    if n_unsure > 0:
        missing = _missing_unsure_counts(expected_unsure_by_band, unsure_rows, stratified_bands=stratified_bands)
        m_lo, m_hi = compute_ht_manski_f1_bounds(
            decided_rows, unsure_rows, band_populations, threshold_w, missing_unsure_by_band=missing
        )
        if m_lo is not None and m_hi is not None:
            metrics["f1_manski_lower"], metrics["f1_manski_upper"] = m_lo, m_hi


def build_ci95_from_prefix(metrics: Mapping[str, Any] | None, prefix: str) -> ConfidenceInterval95 | None:
    if metrics is None:
        return None
    lo_raw, hi_raw = metrics.get(f"{prefix}_lower"), metrics.get(f"{prefix}_upper")
    if _is_finite_real(lo_raw) and _is_finite_real(hi_raw):
        lo = round(safe_float(lo_raw), 4)
        hi = round(max(lo, safe_float(hi_raw)), 4)
        hw_raw = metrics.get(f"{prefix}_half_width")
        hw = round(safe_float(hw_raw), 4) if _is_finite_real(hw_raw) else round((hi - lo) / 2.0, 4)
        return ConfidenceInterval95(lower=lo, upper=hi, half_width=hw)
    return None


def build_ci95(
    f1_val: float, f1_ci: float | None, metrics: Mapping[str, Any] | None = None
) -> ConfidenceInterval95 | None:
    if (ci := build_ci95_from_prefix(metrics, "ci_95")) is not None:
        return ci
    if f1_ci is None:
        return None
    return ConfidenceInterval95(
        lower=round(max(0.0, f1_val - f1_ci), 4), upper=round(min(1.0, f1_val + f1_ci), 4), half_width=round(f1_ci, 4)
    )


def extract_holdout_bounds_and_cis(
    metrics: Mapping[str, Any], is_holdout: bool, n_unsure: int
) -> tuple[float | None, float | None, ConfidenceInterval95 | None, ConfidenceInterval95 | None]:
    if not is_holdout:
        return None, None, None, None
    m_lo = finite_metric(metrics.get("f1_manski_lower")) if n_unsure > 0 else None
    m_hi = finite_metric(metrics.get("f1_manski_upper")) if n_unsure > 0 else None
    if m_lo is None or m_hi is None:
        m_lo, m_hi = None, None
    return (
        m_lo,
        m_hi,
        build_ci95_from_prefix(metrics, "precision_ci_95"),
        build_ci95_from_prefix(metrics, "recall_ci_95"),
    )


def resolve_opt_threshold(
    metrics: Mapping[str, Any], threshold_w: float, has_saved_tw: bool
) -> tuple[float | None, float | None]:
    raw_opt = metrics.get("optimal_threshold_weight")
    opt_tw = float(raw_opt) if _is_finite_real(raw_opt) else (threshold_w if has_saved_tw else None)
    if opt_tw is None:
        return None, None
    prob_val = 1.0 / (1.0 + math.pow(2.0, -max(-60.0, min(60.0, opt_tw))))
    return round(opt_tw, 4), round(safe_float(prob_val), 6)


def _present_metric_values(m: Mapping[str, Any]) -> list[float]:
    out: list[float] = []
    for k in COMPARE_METRIC_KEYS:
        val = finite_metric(m.get(k), min_val=-1.0 if k == "mcc" else 0.0)
        if val is not None:
            out.append(val)
    return out


def _is_uncalibrated_unsupervised(mv: ModelVersion) -> bool:
    if str(mv.kind or "").strip().lower() not in _UNSUPERVISED_KINDS:
        return False
    if mv.label_set_id or int(mv.label_count or 0) > 0:
        return False
    m = mv.metrics_json or {}
    if "optimal_threshold_weight" in m or finite_metric(m.get("baseline_f1")) is not None:
        return False
    vals = _present_metric_values(m)
    return not vals or all(v == 0.0 for v in vals)


def evaluated_metric(mv: ModelVersion | None, key: str) -> float | None:
    if mv is None or _is_uncalibrated_unsupervised(mv):
        return None
    m = mv.metrics_json or {}
    return finite_metric(m.get(key), min_val=-1.0 if key == "mcc" else 0.0)


def round_f1_and_delta(
    in_mv: ModelVersion | None, out_mv: ModelVersion | None, has_out_ver: bool
) -> tuple[float | None, float | None]:
    in_f1 = evaluated_metric(in_mv, "f1")
    if not has_out_ver:
        return in_f1, None
    out_f1 = evaluated_metric(out_mv, "f1")
    if out_f1 is None:
        return None, None
    base_f1 = finite_metric((out_mv.metrics_json or {}).get("baseline_f1")) if out_mv is not None else None
    ref_f1 = base_f1 if base_f1 is not None else in_f1
    return out_f1, (round(out_f1 - ref_f1, 4) if ref_f1 is not None else None)


def _paired_f1_override(left: ModelVersion, right: ModelVersion) -> tuple[float | None, float | None]:
    if right.parent_version and str(right.parent_version) in set(version_variants(str(left.version))):
        base_r = finite_metric((right.metrics_json or {}).get("baseline_f1"))
        if base_r is not None:
            return base_r, evaluated_metric(right, "f1")
    if left.parent_version and str(left.parent_version) in set(version_variants(str(right.version))):
        base_l = finite_metric((left.metrics_json or {}).get("baseline_f1"))
        if base_l is not None:
            return evaluated_metric(left, "f1"), base_l
    return evaluated_metric(left, "f1"), evaluated_metric(right, "f1")


def compute_model_metric_deltas(left: ModelVersion, right: ModelVersion) -> dict[str, float]:
    deltas: dict[str, float] = {}
    for k in COMPARE_METRIC_KEYS:
        l_val, r_val = (
            _paired_f1_override(left, right) if k == "f1" else (evaluated_metric(left, k), evaluated_metric(right, k))
        )
        if l_val is not None and r_val is not None:
            deltas[k] = round(r_val - l_val, 4)
    return deltas
