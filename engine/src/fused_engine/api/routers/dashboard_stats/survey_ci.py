"""Survey variance, Korn-Graubard Beta CI, and Wendell-Schmee zero-hit bound math."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, TypeGuard

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_Z_975 = 1.959963984540054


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


def _parse_ht_row(r: Mapping[str, Any]) -> tuple[int, float, float] | None:
    sc, mw = r.get("clerical_match_score"), r.get("match_weight")
    if not _is_finite_real(sc) or not _is_finite_real(mw):
        return None
    sc_f = float(sc)
    raw_b = r.get("band_id", 0)
    if sc_f < 0.0 or sc_f > 1.0 or isinstance(raw_b, bool):
        return None
    return int(raw_b), sc_f, float(mw)


def _tally_ht_band_confusion(scored_rows: Sequence[Mapping[str, Any]], threshold_w: float) -> dict[int, list[int]]:
    if not _is_finite_real(threshold_w):
        return {}
    tw = float(threshold_w)
    counts: dict[int, list[int]] = {}
    for r in scored_rows:
        if (parsed := _parse_ht_row(r)) is None:
            continue
        band_id, sc_f, mw_f = parsed
        cell = counts.setdefault(band_id, [0, 0, 0, 0])
        cell[0] += 1
        y_pos = sc_f >= 0.5
        p_pos = bool(r.get("found_by_blocking_rules", True)) and mw_f >= tw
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


def _ht_two_group_var_and_df(
    pops: Mapping[int, float], counts_2g: Mapping[int, tuple[int, int, int]], g1: float, g2: float
) -> tuple[float, float]:
    var = 0.0
    sum_v2_df = 0.0
    fallback_df = 0
    for b, (n_h, c1, c2) in counts_2g.items():
        n_pop = max(pops[b], float(n_h))
        if n_pop > n_h and n_h > 1:
            fallback_df += n_h - 1
            mean_z = (c1 * g1 + c2 * g2) / n_h
            c0 = n_h - c1 - c2
            s2_z = (c1 * (g1 - mean_z) ** 2 + c2 * (g2 - mean_z) ** 2 + c0 * (mean_z * mean_z)) / (n_h - 1)
            v_h = (n_pop * n_pop) * (1.0 - (n_h / n_pop)) * (s2_z / n_h)
            if v_h > 0.0:
                var += v_h
                sum_v2_df += (v_h * v_h) / (n_h - 1)
    satt_df = (var * var) / sum_v2_df if sum_v2_df > 0.0 else float(max(1, fallback_df))
    return var, max(1.0, satt_df)


def _ht_two_group_variance(
    pops: Mapping[int, float], counts_2g: Mapping[int, tuple[int, int, int]], g1: float, g2: float
) -> float:
    return _ht_two_group_var_and_df(pops, counts_2g, g1, g2)[0]


def ht_linearized_f1_var_and_df(
    pops: Mapping[int, float], counts: Mapping[int, Sequence[int]], tp_hat: float, err_hat: float, denom: float
) -> tuple[float, float]:
    if not all(map(_is_finite_real, (tp_hat, err_hat, denom))) or denom <= 0.0:
        return 0.0, 1.0
    denom_sq = denom * denom
    return _ht_two_group_var_and_df(
        pops, {b: (c[0], c[1], c[2]) for b, c in counts.items()}, (2.0 * err_hat) / denom_sq, (-2.0 * tp_hat) / denom_sq
    )


def ht_linearized_f1_variance(
    pops: Mapping[int, float], counts: Mapping[int, Sequence[int]], tp_hat: float, err_hat: float, denom: float
) -> float:
    return ht_linearized_f1_var_and_df(pops, counts, tp_hat, err_hat, denom)[0]


def ht_linearized_precision_var_and_df(
    pops: Mapping[int, float], counts: Mapping[int, Sequence[int]], tp_hat: float, fp_hat: float
) -> tuple[float, float]:
    if not all(map(_is_finite_real, (tp_hat, fp_hat))) or (denom := tp_hat + fp_hat) <= 0.0:
        return 0.0, 1.0
    denom_sq = denom * denom
    return _ht_two_group_var_and_df(
        pops, {b: (c[0], c[1], c[2]) for b, c in counts.items()}, fp_hat / denom_sq, -tp_hat / denom_sq
    )


def ht_linearized_precision_variance(
    pops: Mapping[int, float], counts: Mapping[int, Sequence[int]], tp_hat: float, fp_hat: float
) -> float:
    """Woodruff linearized stratified SRS variance for Precision over (n_h, tp_h, fp_h[, fn_h]) stratum tallies."""
    return ht_linearized_precision_var_and_df(pops, counts, tp_hat, fp_hat)[0]


def ht_linearized_recall_var_and_df(
    pops: Mapping[int, float], counts: Mapping[int, Sequence[int]], tp_hat: float, fn_hat: float
) -> tuple[float, float]:
    if not all(map(_is_finite_real, (tp_hat, fn_hat))) or (denom := tp_hat + fn_hat) <= 0.0:
        return 0.0, 1.0
    denom_sq = denom * denom
    return _ht_two_group_var_and_df(
        pops, {b: (c[0], c[1], c[3]) for b, c in counts.items()}, fn_hat / denom_sq, -tp_hat / denom_sq
    )


def ht_linearized_recall_variance(
    pops: Mapping[int, float], counts: Mapping[int, Sequence[int]], tp_hat: float, fn_hat: float
) -> float:
    """Woodruff linearized stratified SRS variance for Recall over (n_h, tp_h, fp_h, fn_h) stratum tallies."""
    return ht_linearized_recall_var_and_df(pops, counts, tp_hat, fn_hat)[0]


def _cf_clamp(val: float) -> float:
    return 1e-30 if abs(val) < 1e-30 else val


def _betacf(x: float, a: float, b: float, one_minus_x: float, lam: float) -> tuple[float, bool]:
    """Cancellation-free even-contracted Lentz CF returning cf / (a + 1) so intermediates stay O(1)."""
    ap0 = a + 1.0
    f = _cf_clamp(1.0 + lam)
    c, d, ab = f, 0.0, a + b
    for k in range(1, 200):
        k2 = 2 * k
        ap1 = a + (k2 - 1)
        d_odd = -((a + (k - 1)) / (a + (k2 - 2))) * (((ab + (k - 1)) / ap1) * x)
        d_even = k * (ap0 / ap1) * (ap0 / (a + k2)) * ((b - k) * x)
        ak = -d_odd * d_even
        ap3 = a + (k2 + 1)
        bk = ((a - 1.0) / ap1) * ((ap0 / ap3) * (1.0 + lam)) + k2 * (ap0 / ap1) * (
            ((a + k) / ap3) * (1.0 + one_minus_x)
        )
        d = 1.0 / _cf_clamp(bk + ak * d)
        c = _cf_clamp(bk + ak / c)
        delta = c * d
        f *= delta
        if abs(delta - 1.0) < 3e-13:
            return 1.0 / f, True
    return 1.0 / f, False


def _pp_g(y: float) -> float:
    if y <= 0.0:
        return 1.0
    if abs(y - 1.0) < 1e-3:
        d = y - 1.0
        return -(d / 3.0) + (d * d) / 6.0 - (d**3) / 10.0 + (d**4) / 15.0
    if y > 1e6:
        inv = 1.0 / y
        return (-1.0 + 2.0 * inv * math.log(y) + inv * inv) / ((1.0 - inv) ** 2)
    return (1.0 - y * y + 2.0 * y * math.log(y)) / ((1.0 - y) ** 2)


def _beta_peizer_pratt(x: float, a: float, b: float) -> float:
    """Strictly monotone Peizer-Pratt (1968) normal approximation for I_x(a, b) at large a + b."""
    ab = a + b
    if not math.isfinite(ab):
        return _beta_step(x, a, b)
    q = 1.0 - x
    d1 = (b - 1.0 / 3.0) * x - (a - 1.0 / 3.0) * q
    d2 = d1 + 0.02 * (x / b - q / a + (x - 0.5) / ab)
    n = ab - 1.0
    nx, nq = n * x, n * q
    if nx <= 0.0:
        return 0.0
    if nq <= 0.0:
        return 1.0
    rad = (1.0 + q * _pp_g((a - 0.5) / nx) + x * _pp_g((b - 0.5) / nq)) / ((n + 1.0 / 6.0) * x * q)
    if rad <= 0.0 or not math.isfinite(rad) or not math.isfinite(d2):
        return 1.0 if d2 >= 0.0 else 0.0
    z = d2 * math.sqrt(rad)
    return min(1.0, max(0.0, 0.5 * math.erfc(-z / math.sqrt(2.0))))


def _log_gamma_ratio(lo: float, hi: float) -> float:
    """Compute log(Gamma(lo + hi) / Gamma(hi)) without lgamma subtraction cancellation for hi >= 1e4."""
    u = lo / hi
    return (
        hi * _log1p_neg_plus_x(-u)
        + (lo - 0.5) * math.log1p(u)
        + lo * math.log(hi)
        + _stirling_rem(lo + hi)
        - _stirling_rem(hi)
    )


def _beta_front_factor(x: float, a: float, b: float) -> float | None:
    try:
        hi, lo = (b, a) if b >= a else (a, b)
        log_beta_inv = (
            (_log_gamma_ratio(lo, hi) - math.lgamma(lo))
            if hi >= 1e4
            else (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b))
        )
        log_bt = log_beta_inv + a * math.log(x) + b * math.log1p(-x)
    except OverflowError:
        return None
    return math.exp(min(700.0, log_bt)) if log_bt > -745.0 else 0.0


def _beta_step(x: float, a: float, b: float) -> float:
    return 1.0 if x >= 1.0 / (1.0 + (b / a)) else 0.0


def _betainc_tail(x: float, a: float, b: float, bt: float) -> float:
    use_lower = x < 1.0 / (1.0 + (b + 1.0) / (a + 1.0))
    omx = 1.0 - x
    cf, converged = _betacf(x, a, b, omx, a * omx - b * x) if use_lower else _betacf(omx, b, a, x, b * x - a * omx)
    if not converged or not math.isfinite(cf):
        return _beta_peizer_pratt(x, a, b) if min(a, b) > 1.0 else _beta_step(x, a, b)
    p = a if use_lower else b
    term = bt * (1.0 + 1.0 / p) * cf if p >= 1.0 else (bt / p) * ((p + 1.0) * cf)
    val = term if use_lower else (1.0 - term)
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
    ab = a + b
    if not math.isfinite(ab):
        return _beta_step(x, a, b)
    if ab >= 1e5 and min(a, b) > 50.0:
        return _beta_peizer_pratt(x, a, b)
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
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if mid in (lo, hi):
            break
        if _betainc(mid, a, b) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _student_t_975(df: float) -> float:
    if df <= 0.0:
        return _Z_975
    x = _beta_ppf(0.05, 0.5 * df, 0.5)
    return _Z_975 if x <= 0.0 else math.sqrt(df * ((1.0 / x) - 1.0))


def _korn_graubard_ci95(
    est: float, var_val: float, n_tot: int, n_strata: int, *, df: float | None = None
) -> tuple[float, float] | None:
    """Kish-FPC Korn-Graubard (1998) exact Beta CI for stratified survey proportions/ratios."""
    if not all(map(_is_finite_real, (est, var_val))) or var_val <= 0.0 or n_tot <= 0:
        return None
    p = max(0.0, min(1.0, float(est)))
    if p <= 0.0 or p >= 1.0:
        return None
    n_eff = min(1e12, (p * (1.0 - p)) / float(var_val))
    eff_df = max(1.0, float(df) if df is not None else float(n_tot - n_strata))
    t_crit = _student_t_975(eff_df)
    t_num = _student_t_975(float(n_tot - 1)) if n_tot > 1 else _Z_975
    n_adj = max(1e-6, min(1e12, n_eff * min(1.0, (t_num / t_crit) ** 2)))
    x_eff = min(n_adj - 1e-12, max(1e-12, p * n_adj))
    lo = _beta_ppf(0.025, x_eff, n_adj - x_eff + 1.0)
    hi = _beta_ppf(0.975, x_eff + 1.0, n_adj - x_eff)
    return max(0.0, min(1.0, lo)), max(0.0, min(1.0, hi))


def _log1p_neg_plus_x(x: float) -> float:
    if abs(x) < 1e-4:
        return -(x * x) * (0.5 + x * (1.0 / 3.0 + x * (0.25 + x * (0.2 + x / 6.0))))
    return math.log1p(-x) + x


def _stirling_rem(m: float) -> float:
    inv = 1.0 / m
    return inv * (1.0 / 12.0 - (inv * inv) / 360.0)


def _hypergeom_log_p0(n_int: int, d_int: int, n_h: int) -> float:
    if d_int <= 0 or n_h <= 0:
        return 0.0
    if d_int + n_h > n_int:
        return -math.inf
    if min(d_int, n_h) <= 2000:
        if d_int <= n_h:
            return math.fsum(math.log1p(-n_h / (n_int - j)) for j in range(d_int))
        return math.fsum(math.log1p(-d_int / (n_int - j)) for j in range(n_h))
    c = n_int - d_int - n_h
    if c < 20:
        return -1000.0
    return (
        -2.0 * d_int * n_h / n_int
        + (n_int - d_int + 0.5) * _log1p_neg_plus_x(d_int / n_int)
        + (n_int - n_h + 0.5) * _log1p_neg_plus_x(n_h / n_int)
        - (c + 0.5) * _log1p_neg_plus_x((d_int + n_h) / n_int)
        + _stirling_rem(n_int - d_int)
        + _stirling_rem(n_int - n_h)
        - _stirling_rem(n_int)
        - _stirling_rem(c)
    )


def _ws_hypergeom_upper_95(n_int: int, n_h: int, *, alpha: float = 0.05, cap: int | None = None) -> float:
    log_alpha = math.log(alpha)
    hi = n_int - n_h if cap is None else min(n_int - n_h, max(0, cap))
    lo = 0
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _hypergeom_log_p0(n_int, mid, n_h) >= log_alpha:
            lo = mid
        else:
            hi = mid - 1
    return float(lo)


def _wendell_schmee_zero_hit_upper_95(n_pop: float, n_h: int, *, alpha: float = 0.05) -> float:
    """Exact Wendell-Schmee (1996) finite-population hypergeometric upper bound on unseen errors."""
    if not all(map(_is_finite_real, (n_pop, n_h, alpha))) or n_h <= 0 or n_pop <= n_h or not (0.0 < alpha < 1.0):
        return 0.0
    n_int = round(n_pop)
    if abs(n_pop - n_int) > 1e-6 or n_int <= n_h:
        return min(n_pop - n_h, math.log(alpha) / math.log1p(-n_h / n_pop))
    return _ws_hypergeom_upper_95(n_int, n_h, alpha=alpha)


def _ws_joint_continuous(items: Sequence[tuple[float, int, float]], budget: float) -> float:
    ranked = sorted(items, key=lambda it: -math.log1p(-it[1] / it[0]))
    rem = budget
    total = 0.0
    for n_pop, n_h, cap in ranked:
        if rem <= 0.0:
            break
        rate = -math.log1p(-n_h / n_pop)
        take = min(cap, rem / rate) if rate > 0.0 else 0.0
        total += take
        rem -= take * rate
    return total


def _ds_at_ratio(items: Sequence[tuple[int, int, int]], p: int, q: int) -> list[int]:
    if p <= 0:
        return [0] * len(items)
    out: list[int] = []
    for n_i, nh_i, cap_i in items:
        m = p * n_i - q * nh_i
        out.append(0 if m <= 0 else min(cap_i, (m - 1) // p + 1))
    return out


def _ws_joint_cost(items: Sequence[tuple[int, int, int]], ds: Sequence[int]) -> float:
    return sum(-_hypergeom_log_p0(n_i, d_i, nh_i) for (n_i, nh_i, _), d_i in zip(items, ds, strict=True))


def _ws_joint_integer_greedy(
    items: Sequence[tuple[int, int, int]], ds: list[int], budget: float, *, max_steps: int | None = None
) -> float:
    used = _ws_joint_cost(items, ds)
    steps = 0
    while max_steps is None or steps < max_steps:
        best_idx, best_cost = -1, math.inf
        for idx, ((n_i, nh_i, cap_i), d_i) in enumerate(zip(items, ds, strict=True)):
            if d_i >= cap_i or d_i + nh_i >= n_i:
                continue
            cost = -math.log1p(-nh_i / (n_i - d_i))
            if cost < best_cost:
                best_cost, best_idx = cost, idx
        if best_idx < 0 or used + best_cost > budget + 1e-12:
            break
        ds[best_idx] += 1
        used += best_cost
        steps += 1
    return float(sum(ds))


def _ws_joint_integer(items: Sequence[tuple[int, int, int]], alpha: float) -> float:
    if len(items) == 1:
        n_i, nh_i, cap_i = items[0]
        return _ws_hypergeom_upper_95(n_i, nh_i, alpha=alpha, cap=cap_i)
    budget = -math.log(alpha)
    budget_tol = budget + 1e-12
    ds_hi = [cap_i for _, _, cap_i in items]
    if _ws_joint_cost(items, ds_hi) <= budget_tol:
        return float(sum(ds_hi))
    lo_p, hi_p, q = 0, 1, 1
    ds_lo = [0] * len(items)
    max_iters = max(64, 2 * max(n_i.bit_length() for n_i, _, _ in items) + 8)
    for _ in range(max_iters):
        if sum(ds_hi) - sum(ds_lo) <= len(items):
            break
        lo_p *= 2
        hi_p *= 2
        q *= 2
        mid_p = lo_p + 1
        ds_mid = _ds_at_ratio(items, mid_p, q)
        if _ws_joint_cost(items, ds_mid) <= budget_tol:
            lo_p, ds_lo = mid_p, ds_mid
        else:
            hi_p, ds_hi = mid_p, ds_mid
    gap = max(0, sum(ds_hi) - sum(ds_lo))
    return _ws_joint_integer_greedy(items, ds_lo, budget, max_steps=gap)


def wendell_schmee_joint_upper(
    strata: Sequence[tuple[float, int]], *, alpha: float = 0.025, caps: Sequence[float] | None = None
) -> float:
    """Exact joint multi-stratum Wendell-Schmee hypergeometric upper bound on total unseen errors."""
    if not _is_finite_real(alpha) or not (0.0 < alpha < 1.0):
        return 0.0
    valid: list[tuple[float, int, float]] = []
    for idx, (n_pop, n_h) in enumerate(strata):
        if not all(map(_is_finite_real, (n_pop, n_h))) or n_h <= 0 or n_pop <= n_h:
            continue
        raw_cap = n_pop - n_h if caps is None else float(caps[idx])
        cap = min(n_pop - n_h, raw_cap) if _is_finite_real(raw_cap) else 0.0
        if cap > 0.0:
            valid.append((float(n_pop), int(n_h), cap))
    if not valid:
        return 0.0
    if any(abs(n_p - round(n_p)) > 1e-6 or round(n_p) <= n_h for n_p, n_h, _ in valid):
        return _ws_joint_continuous(valid, -math.log(alpha))
    int_items = [(round(n_p), n_h, min(round(n_p) - n_h, math.floor(cap + 1e-9))) for n_p, n_h, cap in valid]
    int_items = [(n_i, n_h, c_i) for n_i, n_h, c_i in int_items if c_i > 0]
    return _ws_joint_integer(int_items, float(alpha)) if int_items else 0.0
