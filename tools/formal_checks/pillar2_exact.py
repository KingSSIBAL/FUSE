"""Pillar 2: Exact finite-universe enumeration and adversarial minimax search."""

from __future__ import annotations

import itertools
import math
import random
from typing import TYPE_CHECKING, Any

from formal_checks import load_oracle

if TYPE_CHECKING:
    from collections.abc import Sequence


def _make_band_rows(band_id: int, n_pos: int, n_neg: int, weight: float) -> list[dict[str, Any]]:
    pos = {"band_id": band_id, "clerical_match_score": 1.0, "match_weight": weight, "found_by_blocking_rules": True}
    neg = {"band_id": band_id, "clerical_match_score": 0.0, "match_weight": weight, "found_by_blocking_rules": True}
    return [pos] * n_pos + [neg] * n_neg


def _eval_ht_rows(
    rows: Sequence[dict[str, Any]], pops: Sequence[float]
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], tuple[Any, Any, Any]]:
    from fused_engine.api.routers.dashboard_stats import compute_ht_f1_ci95_bounds, compute_ht_precision_recall_ci95
    from fused_engine.api.routers.dashboard_stats.survey_ci import (
        _ht_confusion_totals,
        _tally_ht_band_confusion,
        ht_linearized_f1_variance,
        ht_linearized_precision_variance,
        ht_linearized_recall_variance,
    )

    pop_map = {i: float(v) for i, v in enumerate(pops)}
    counts = _tally_ht_band_confusion(rows, 0.0)
    tp_h, fp_h, fn_h, _ = _ht_confusion_totals(pop_map, counts)
    p_h = tp_h / (tp_h + fp_h) if (tp_h + fp_h) > 0.0 else 0.0
    r_h = tp_h / (tp_h + fn_h) if (tp_h + fn_h) > 0.0 else 0.0
    d_f1 = 2.0 * tp_h + fp_h + fn_h
    f1_h = (2.0 * tp_h) / d_f1 if d_f1 > 0.0 else 0.0
    vp = ht_linearized_precision_variance(pop_map, counts, tp_h, fp_h)
    vr = ht_linearized_recall_variance(pop_map, counts, tp_h, fn_h)
    f1_counts = {k: [v[0], v[1], v[2] + v[3]] for k, v in counts.items()}
    vf1 = ht_linearized_f1_variance(pop_map, f1_counts, tp_h, fp_h + fn_h, d_f1) if d_f1 > 0.0 else 0.0
    _, b_f1 = compute_ht_f1_ci95_bounds(rows, pops, 0.0)
    b_p, b_r = compute_ht_precision_recall_ci95(rows, pops, 0.0)
    return (tp_h, fp_h, fn_h), (p_h, r_h, f1_h), (vp, vr, vf1), (b_f1, b_p, b_r)


def _independent_woodruff_var_and_df(
    rows: Sequence[dict[str, Any]], pops: Sequence[float], threshold_w: float = 0.0
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Independent textbook row-level Woodruff linearized variance and Satterthwaite df for (prec, rec, f1)."""
    by_b: dict[int, list[tuple[int, int, int]]] = {}
    for r in rows:
        b = int(r["band_id"])
        y = 1 if float(r["clerical_match_score"]) >= 0.5 else 0
        p = 1 if bool(r.get("found_by_blocking_rules", True)) and float(r["match_weight"]) >= threshold_w else 0
        by_b.setdefault(b, []).append((y & p, (1 - y) & p, y & (1 - p)))
    tp_h = fp_h = fn_h = 0.0
    for b, items in by_b.items():
        w = max(float(pops[b]), float(len(items))) / len(items)
        tp_h += w * sum(x[0] for x in items)
        fp_h += w * sum(x[1] for x in items)
        fn_h += w * sum(x[2] for x in items)

    def _var_df(g_tp: float, g_err: float, use_fp: bool, use_fn: bool) -> tuple[float, float]:
        tot_v = sum_v2 = 0.0
        fb_df = 0
        for b, items in by_b.items():
            n_h = len(items)
            n_p = max(float(pops[b]), float(n_h))
            if n_p <= n_h or n_h <= 1:
                continue
            fb_df += n_h - 1
            zs = [g_tp * t + g_err * ((fp if use_fp else 0) + (fn if use_fn else 0)) for t, fp, fn in items]
            mz = sum(zs) / n_h
            s2 = sum((z - mz) ** 2 for z in zs) / (n_h - 1)
            vh = (n_p * n_p) * (1.0 - n_h / n_p) * (s2 / n_h)
            if vh > 0.0:
                tot_v += vh
                sum_v2 += (vh * vh) / (n_h - 1)
        df = (tot_v * tot_v) / sum_v2 if sum_v2 > 0.0 else float(max(1, fb_df))
        return tot_v, max(1.0, df)

    dp, dr, df1 = tp_h + fp_h, tp_h + fn_h, 2.0 * tp_h + fp_h + fn_h
    vp = _var_df(fp_h / (dp * dp), -tp_h / (dp * dp), True, False) if dp > 0.0 else (0.0, 1.0)
    vr = _var_df(fn_h / (dr * dr), -tp_h / (dr * dr), False, True) if dr > 0.0 else (0.0, 1.0)
    vf = (
        _var_df((2.0 * (fp_h + fn_h)) / (df1 * df1), (-2.0 * tp_h) / (df1 * df1), True, True)
        if df1 > 0.0
        else (0.0, 1.0)
    )
    return vp, vr, vf


def _independent_kg_ci95(
    sp_stats: Any, est: float, var_val: float, n_tot: int, satt_df: float
) -> tuple[float, float] | None:
    if var_val <= 0.0 or n_tot <= 0 or est <= 0.0 or est >= 1.0:
        return None
    n_eff = min(1e12, (est * (1.0 - est)) / var_val)
    t_crit = float(sp_stats.t.ppf(0.975, max(1.0, satt_df)))
    t_num = float(sp_stats.t.ppf(0.975, float(n_tot - 1))) if n_tot > 1 else 1.959963984540054
    n_adj = max(1e-6, min(1e12, n_eff * min(1.0, (t_num / t_crit) ** 2)))
    x_eff = min(n_adj - 1e-12, max(1e-12, est * n_adj))
    lo = max(0.0, min(1.0, float(sp_stats.beta.ppf(0.025, x_eff, n_adj - x_eff + 1.0))))
    hi = max(0.0, min(1.0, float(sp_stats.beta.ppf(0.975, x_eff + 1.0, n_adj - x_eff))))
    return round(lo, 4), round(hi, 4)


def _kg_endpoint_err(ci_ship: tuple[float, float, float] | None, ci_ref: tuple[float, float] | None) -> float:
    if ci_ship is None or ci_ref is None:
        return 0.0 if (ci_ship is None and ci_ref is None) else 1.0
    return max(abs(ci_ship[0] - ci_ref[0]), abs(ci_ship[1] - ci_ref[1]))


def _eval_ht_universe(sp_stats: Any, n0: int, fn0: int, s0: int, n1: int, tp1: int, s1: int) -> dict[str, Any]:
    total_draws = math.comb(n0, s0) * math.comb(n1, s1)
    true_tp, true_fp, true_fn = float(tp1), float(n1 - tp1), float(fn0)
    true_p = true_tp / (true_tp + true_fp)
    true_r = true_tp / (true_tp + true_fn)
    true_f1 = (2.0 * true_tp) / (2.0 * true_tp + true_fp + true_fn)
    pops = [float(n0), float(n1)]

    e_tot, e_m1, e_m2, e_var = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    cov = [0, 0, 0]
    draws_seen = 0
    max_w_err = max_kg_err = 0.0
    for a in range(max(0, s0 - (n0 - fn0)), min(fn0, s0) + 1):
        m0 = math.comb(fn0, a) * math.comb(n0 - fn0, s0 - a)
        for b in range(max(0, s1 - (n1 - tp1)), min(tp1, s1) + 1):
            mult = m0 * math.comb(tp1, b) * math.comb(n1 - tp1, s1 - b)
            draws_seen += mult
            prob = mult / total_draws
            rows = _make_band_rows(0, a, s0 - a, -3.0) + _make_band_rows(1, b, s1 - b, 4.0)
            tots, mets, v_est, cis = _eval_ht_rows(rows, pops)
            ref_vdf = _independent_woodruff_var_and_df(rows, pops, 0.0)
            max_w_err = max(max_w_err, *(abs(v_est[i] - ref_vdf[i][0]) for i in range(3)))
            if a > 0 and b < s1 and b > 0:
                ref_cis = (
                    _independent_kg_ci95(sp_stats, mets[2], ref_vdf[2][0], s0 + s1, ref_vdf[2][1]),
                    _independent_kg_ci95(sp_stats, mets[0], ref_vdf[0][0], s0 + s1, ref_vdf[0][1]),
                    _independent_kg_ci95(sp_stats, mets[1], ref_vdf[1][0], s0 + s1, ref_vdf[1][1]),
                )
                max_kg_err = max(
                    max_kg_err, *(_kg_endpoint_err(c_s, c_r) for c_s, c_r in zip(cis, ref_cis, strict=True))
                )
            for idx in range(3):
                e_tot[idx] += prob * tots[idx]
                e_m1[idx] += prob * mets[idx]
                e_m2[idx] += prob * mets[idx] * mets[idx]
                e_var[idx] += prob * v_est[idx]
            for idx, (ci_b, truth) in enumerate(zip(cis, (true_f1, true_p, true_r), strict=True)):
                if ci_b is not None and ci_b[0] <= truth <= ci_b[1]:
                    cov[idx] += mult

    max_bias = max(abs(e_tot[0] - true_tp), abs(e_tot[1] - true_fp), abs(e_tot[2] - true_fn))
    exact_vars = [max(0.0, e_m2[i] - e_m1[i] * e_m1[i]) for i in range(3)]
    prec_var_err = abs(e_var[0] - exact_vars[0])
    cov_rates = [c / total_draws for c in cov]
    passed = (
        draws_seen == total_draws
        and max_bias < 1e-12
        and prec_var_err < 1e-12
        and max_w_err < 1e-12
        and max_kg_err <= 1e-4 + 1e-12
        and all(c >= 0.95 for c in cov_rates)
    )
    return {
        "passed": passed,
        "total_draws": total_draws,
        "max_ht_total_bias": max_bias,
        "exact_var_precision": exact_vars[0],
        "expected_woodruff_var_precision": e_var[0],
        "precision_woodruff_var_error": prec_var_err,
        "exact_var_recall": exact_vars[1],
        "expected_woodruff_var_recall": e_var[1],
        "exact_var_f1": exact_vars[2],
        "expected_woodruff_var_f1": e_var[2],
        "max_woodruff_all3_var_error": max_w_err,
        "max_interior_kg_ci_endpoint_error": max_kg_err,
        "exact_cov95_f1": cov_rates[0],
        "exact_cov95_precision": cov_rates[1],
        "exact_cov95_recall": cov_rates[2],
    }


def _iter_mixed_stratum_cells(
    tp0: int, fp0: int, fn0: int, tn0: int, s0: int, tp1: int, fp1: int, s1: int
) -> list[tuple[int, bool, bool, list[dict[str, Any]]]]:
    cells: list[tuple[int, bool, bool, list[dict[str, Any]]]] = []
    for a in range(min(tp0, s0) + 1):
        for b in range(min(fp0, s0 - a) + 1):
            for c in range(min(fn0, s0 - a - b) + 1):
                d = s0 - a - b - c
                if d < 0 or d > tn0:
                    continue
                m0 = math.comb(tp0, a) * math.comb(fp0, b) * math.comb(fn0, c) * math.comb(tn0, d)
                r0 = _make_band_rows(0, a, b, 2.0) + _make_band_rows(0, c, d, -2.0)
                for e in range(max(0, s1 - fp1), min(tp1, s1) + 1):
                    m1 = math.comb(tp1, e) * math.comb(fp1, s1 - e)
                    interior = (c > 0) and (b > 0) and (s1 - e > 0) and (a + e > 0)
                    cells.append((m0 * m1, interior, a + e > 0, r0 + _make_band_rows(1, e, s1 - e, 4.0)))
    return cells


def _eval_ht_mixed_stratum(sp_stats: Any) -> dict[str, Any]:
    # Stratum 0 straddles threshold_w=0.0 (3 TP, 2 FP, 2 FN, 3 TN; s0=6) so TP_hat + FP_hat is genuinely random
    tp0, fp0, fn0, tn0, s0 = 3, 2, 2, 3, 6
    tp1, fp1, s1 = 6, 2, 5
    pops = [10.0, 8.0]
    true_tp, true_fp, true_fn = float(tp0 + tp1), float(fp0 + fp1), float(fn0)
    truths = (
        (2.0 * true_tp) / (2.0 * true_tp + true_fp + true_fn),
        true_tp / (true_tp + true_fp),
        true_tp / (true_tp + true_fn),
    )
    e_tot, e_var = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    cov = [0, 0, 0]
    denoms_seen: set[float] = set()
    total = 0
    max_w_err = max_kg_err = 0.0
    for mult, interior, _, rows in _iter_mixed_stratum_cells(tp0, fp0, fn0, tn0, s0, tp1, fp1, s1):
        total += mult
        tots, mets, v_est, cis = _eval_ht_rows(rows, pops)
        ref_vdf = _independent_woodruff_var_and_df(rows, pops, 0.0)
        max_w_err = max(max_w_err, *(abs(v_est[i] - ref_vdf[i][0]) for i in range(3)))
        if interior:
            ref_cis = (
                _independent_kg_ci95(sp_stats, mets[2], ref_vdf[2][0], s0 + s1, ref_vdf[2][1]),
                _independent_kg_ci95(sp_stats, mets[0], ref_vdf[0][0], s0 + s1, ref_vdf[0][1]),
                _independent_kg_ci95(sp_stats, mets[1], ref_vdf[1][0], s0 + s1, ref_vdf[1][1]),
            )
            max_kg_err = max(max_kg_err, *(_kg_endpoint_err(c_s, c_r) for c_s, c_r in zip(cis, ref_cis, strict=True)))
        denoms_seen.add(round(tots[0] + tots[1], 6))
        for idx in range(3):
            e_tot[idx] += mult * tots[idx]
            e_var[idx] += mult * v_est[idx]
        for idx, (ci_b, truth) in enumerate(zip(cis, truths, strict=True)):
            if ci_b is not None and ci_b[0] <= truth <= ci_b[1]:
                cov[idx] += mult
    max_bias = max(abs(e_tot[0] / total - true_tp), abs(e_tot[1] / total - true_fp), abs(e_tot[2] / total - true_fn))
    cov_rates = [c / total for c in cov]
    passed = (
        total == 11_760
        and len(denoms_seen) > 1
        and max_bias < 1e-12
        and max_w_err < 1e-12
        and max_kg_err <= 1e-4 + 1e-12
        and all(v > 0.0 for v in e_var)
        and all(c >= 0.95 for c in cov_rates)
    )
    return {
        "passed": passed,
        "total_draws": total,
        "distinct_random_pred_pos_totals": len(denoms_seen),
        "max_ht_total_bias": max_bias,
        "max_woodruff_all3_var_error": max_w_err,
        "max_interior_kg_ci_endpoint_error": max_kg_err,
        "exact_cov95_f1": cov_rates[0],
        "exact_cov95_precision": cov_rates[1],
        "exact_cov95_recall": cov_rates[2],
    }


def _verify_raw_combination_equivalence(sp_stats: Any) -> tuple[bool, int]:
    from fused_engine.api.routers.dashboard_stats import compute_ht_f1_ci95_bounds

    pop0 = _make_band_rows(0, 1, 5, -3.0)
    pop1 = _make_band_rows(1, 5, 1, 4.0)
    true_f1 = 10.0 / 12.0
    hits = total = 0
    for s0 in itertools.combinations(pop0, 3):
        for s1 in itertools.combinations(pop1, 3):
            total += 1
            _, b = compute_ht_f1_ci95_bounds([*s0, *s1], [6.0, 6.0], 0.0)
            if b is not None and b[0] <= true_f1 <= b[1]:
                hits += 1
    grouped = _eval_ht_universe(sp_stats, 6, 1, 3, 6, 5, 3)
    return abs((hits / total) - float(grouped["exact_cov95_f1"])) < 1e-15 and total == 400, total


def _check_stratified_ht_exact(sp_stats: Any) -> dict[str, Any]:
    u_general = _eval_ht_universe(sp_stats, 10, 2, 4, 10, 7, 5)
    u_rare_zero_fp = _eval_ht_universe(sp_stats, 20, 1, 6, 12, 11, 5)
    u_mixed = _eval_ht_mixed_stratum(sp_stats)
    raw_equiv, raw_draws = _verify_raw_combination_equivalence(sp_stats)
    passed = bool(u_general["passed"]) and bool(u_rare_zero_fp["passed"]) and bool(u_mixed["passed"]) and raw_equiv
    return {
        "passed": passed,
        "general_2stratum": u_general,
        "rare_hit_and_zero_fp_2stratum": u_rare_zero_fp,
        "mixed_stratum_random_denom": u_mixed,
        "raw_itertools_combinations_equiv": raw_equiv,
        "raw_itertools_combinations_draws": raw_draws,
    }


def _check_oasis_exact() -> dict[str, Any]:
    from fused_engine.review.oasis import compute_oasis_f1_propensities, estimate_active_inference_metrics

    probs = [0.85, 0.78, 0.58, 0.42, 0.08, 0.04]
    ys = [1, 1, 0, 1, 0, 0]
    n_pop, m_samp = len(probs), 4
    true_tp = float(sum(1 for p, y in zip(probs, ys, strict=True) if p >= 0.5 and y == 1))
    true_fp = float(sum(1 for p, y in zip(probs, ys, strict=True) if p >= 0.5 and y == 0))
    true_fn = float(sum(1 for p, y in zip(probs, ys, strict=True) if p < 0.5 and y == 1))
    true_tot = float(sum(ys))

    q_oasis = compute_oasis_f1_propensities(probs, threshold_p=0.5, exploration_floor=0.15)
    q_srs = [1.0 / n_pop] * n_pop

    def _enumerate(qs: Sequence[float]) -> tuple[dict[str, float], float, float]:
        e_tp = e_fp = e_fn = e_tot = e_tp2 = e_f1 = e_f12 = 0.0
        for idxs in itertools.product(range(n_pop), repeat=m_samp):
            pr = math.prod(qs[i] for i in idxs)
            res = estimate_active_inference_metrics(
                probs, idxs, [ys[i] for i in idxs], [qs[i] for i in idxs], threshold_p=0.5
            )
            e_tp += pr * res["tp"]
            e_fp += pr * res["fp"]
            e_fn += pr * res["fn"]
            e_tot += pr * res["total_matches"]
            e_tp2 += pr * res["tp"] * res["tp"]
            e_f1 += pr * res["f1"]
            e_f12 += pr * res["f1"] * res["f1"]
        bias = max(abs(e_tp - true_tp), abs(e_fp - true_fp), abs(e_fn - true_fn), abs(e_tot - true_tot))
        return {"max_bias": bias}, max(0.0, e_tp2 - e_tp * e_tp), max(0.0, e_f12 - e_f1 * e_f1)

    o_stats, var_tp_o, var_f1_o = _enumerate(q_oasis)
    s_stats, var_tp_s, var_f1_s = _enumerate(q_srs)
    base_tp = sum(p for p in probs if p >= 0.5)
    terms = [base_tp + ((y - p) / q if p >= 0.5 else 0.0) for p, y, q in zip(probs, ys, q_oasis, strict=True)]
    hh_var_tp = sum(q * (t - true_tp) ** 2 for q, t in zip(q_oasis, terms, strict=True)) / m_samp
    hh_err = abs(var_tp_o - hh_var_tp)
    passed = (
        o_stats["max_bias"] < 1e-12
        and s_stats["max_bias"] < 1e-12
        and hh_err < 1e-12
        and var_f1_o < var_f1_s
        and var_tp_o < var_tp_s
    )
    return {
        "passed": passed,
        "exact_draws": n_pop**m_samp,
        "oasis_max_total_bias": o_stats["max_bias"],
        "srs_max_total_bias": s_stats["max_bias"],
        "var_f1_oasis": var_f1_o,
        "var_f1_srs": var_f1_s,
        "f1_variance_reduction_ratio": var_f1_s / max(var_f1_o, 1e-18),
        "var_tp_oasis": var_tp_o,
        "var_tp_srs": var_tp_s,
        "hh_analytical_tp_var_error": hh_err,
    }


def _multinomial_log_prob(lf_n: float, counts: tuple[int, int, int], probs: tuple[float, float, float]) -> float | None:
    lp = lf_n
    for c_val, p_val in zip(counts, probs, strict=True):
        if c_val > 0 and p_val <= 0.0:
            return None
        lp -= math.lgamma(c_val + 1)
        if c_val > 0:
            lp += c_val * math.log(p_val)
    return lp


def _exact_3atom_ltt_fwer(
    n: int,
    ws3: tuple[float, float, float],
    errs3: tuple[int, int, int],
    probs3: tuple[float, float, float],
    alpha: float,
    delta: float,
) -> float:
    from fused_engine.review.calibration import _weighted_betting_p_value

    lf_n = math.lgamma(n + 1)
    fwer = 0.0
    for c0 in range(n + 1):
        for c1 in range(n - c0 + 1):
            c2 = n - c0 - c1
            lp = _multinomial_log_prob(lf_n, (c0, c1, c2), probs3)
            if lp is None:
                continue
            ws = [ws3[0]] * c0 + [ws3[1]] * c1 + [ws3[2]] * c2
            errs = [errs3[0]] * c0 + [errs3[1]] * c1 + [errs3[2]] * c2
            if _weighted_betting_p_value(ws, errs, 1.0, alpha) <= delta:
                fwer += math.exp(lp)
    return fwer


def _fwer_1err_2ok(n: int, log_w: Sequence[float], theta: float, alpha: float, delta: float) -> float:
    w0, w1, w2 = 10.0 ** float(log_w[0]), 10.0 ** float(log_w[1]), 10.0 ** float(log_w[2])
    w_ok = theta * w1 + (1.0 - theta) * w2
    p0 = (alpha * w_ok) / ((1.0 - alpha) * w0 + alpha * w_ok)
    return _exact_3atom_ltt_fwer(
        n, (w0, w1, w2), (1, 0, 0), (p0, theta * (1.0 - p0), (1.0 - theta) * (1.0 - p0)), alpha, delta
    )


def _fwer_2err_1ok(n: int, log_w: Sequence[float], theta: float, alpha: float, delta: float) -> float:
    w0, w1, w2 = 10.0 ** float(log_w[0]), 10.0 ** float(log_w[1]), 10.0 ** float(log_w[2])
    w_err = theta * w0 + (1.0 - theta) * w1
    p_err = (alpha * w2) / ((1.0 - alpha) * w_err + alpha * w2)
    return _exact_3atom_ltt_fwer(
        n, (w0, w1, w2), (1, 1, 0), (theta * p_err, (1.0 - theta) * p_err, 1.0 - p_err), alpha, delta
    )


def _exact_two_atom_ltt_fwer(n: int, w0: float, w1: float, alpha: float, delta: float) -> float:
    from fused_engine.review.calibration import _weighted_betting_p_value

    p0 = (alpha * w1) / ((1.0 - alpha) * w0 + alpha * w1)
    lf_n = math.lgamma(n + 1)
    fwer = 0.0
    for c0 in range(n + 1):
        ws = [w0] * c0 + [w1] * (n - c0)
        errs = [1] * c0 + [0] * (n - c0)
        if _weighted_betting_p_value(ws, errs, 1.0, alpha) <= delta:
            lp = lf_n - math.lgamma(c0 + 1) - math.lgamma(n - c0 + 1)
            lp += (c0 * math.log(p0) if c0 > 0 else 0.0) + ((n - c0) * math.log(1.0 - p0) if c0 < n else 0.0)
            fwer += math.exp(lp)
    return fwer


def _binom_log_pmf(lf_n: float, k: int, n: int, p0: float) -> float:
    lp = lf_n - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    if k > 0:
        lp += k * math.log(p0)
    if k < n:
        lp += (n - k) * math.log(1.0 - p0)
    return lp


def _exact_certify_3zone_powered(w0: float, w1: float, alpha: float, delta: float) -> dict[str, Any]:
    from fused_engine.review.calibration import certify_ltt_3zone_thresholds

    p0 = (alpha * w1) / ((1.0 - alpha) * w0 + alpha * w1)
    base_lo_p, base_lo_y, base_lo_w = [0.05] * 40, [0] * 40, [1.0] * 40
    # 1. Powered single-threshold upper_grid=(0.9,) with matched total n_single=60
    n1, n2 = 38, 22
    n_single = n1 + n2
    lf_s = math.lgamma(n_single + 1)
    fwer_single = 0.0
    for c0 in range(n_single + 1):
        ps = base_lo_p + [0.95] * n_single
        ys = base_lo_y + [0] * c0 + [1] * (n_single - c0)
        ws = base_lo_w + [w0] * c0 + [w1] * (n_single - c0)
        if (
            certify_ltt_3zone_thresholds(
                ps,
                ys,
                alpha_fdr=alpha,
                alpha_fnr=alpha,
                delta=delta,
                upper_grid=(0.9,),
                lower_grid=(0.1,),
                weights=ws,
                max_weight=1.0,
            )
            is not None
        ):
            fwer_single += math.exp(_binom_log_pmf(lf_s, c0, n_single, p0))

    # 2. Non-vacuous multi-threshold upper_grid=(0.95, 0.90) with n1=38 (p=0.96) + n2=22 (p=0.92)
    lf1, lf2 = math.lgamma(n1 + 1), math.lgamma(n2 + 1)
    fwer_multi = mass_95 = mass_90 = 0.0
    cells_95 = cells_90 = 0
    for c1 in range(n1 + 1):
        lp1 = _binom_log_pmf(lf1, c1, n1, p0)
        for c2 in range(n2 + 1):
            ps = base_lo_p + [0.96] * n1 + [0.92] * n2
            ys = base_lo_y + [0] * c1 + [1] * (n1 - c1) + [0] * c2 + [1] * (n2 - c2)
            ws = base_lo_w + [w0] * c1 + [w1] * (n1 - c1) + [w0] * c2 + [w1] * (n2 - c2)
            res = certify_ltt_3zone_thresholds(
                ps,
                ys,
                alpha_fdr=alpha,
                alpha_fnr=alpha,
                delta=delta,
                upper_grid=(0.95, 0.90),
                lower_grid=(0.1,),
                weights=ws,
                max_weight=1.0,
            )
            if res is None:
                continue
            pr = math.exp(lp1 + _binom_log_pmf(lf2, c2, n2, p0))
            fwer_multi += pr
            if abs(res[1] - 0.95) < 1e-12:
                mass_95 += pr
                cells_95 += 1
            elif abs(res[1] - 0.90) < 1e-12:
                mass_90 += pr
                cells_90 += 1
    return {
        "fwer_single": fwer_single,
        "fwer_multi": fwer_multi,
        "tau95_mass": mass_95,
        "tau95_cells": cells_95,
        "tau90_mass": mass_90,
        "tau90_cells": cells_90,
    }


def _check_ltt_minimax(scipy_opt: Any) -> dict[str, Any]:
    delta = 0.05
    alpha_3a, n_3a = 0.20, 30
    log_bounds = [(-4.0, 0.0), (-4.0, 0.0), (-4.0, 0.0), (0.0, 1.0)]

    # Family A: 1 error atom + 2 ok atoms over log-scale weights [1e-4, 1.0]
    res_a = scipy_opt.differential_evolution(
        lambda v: -_fwer_1err_2ok(n_3a, v[:3], float(v[3]), alpha_3a, delta),
        bounds=log_bounds,
        seed=42,
        maxiter=12,
        popsize=5,
        tol=1e-4,
        polish=False,
    )
    # Include known tight corner (w0=1.0, w_ok=0.5) & rare heavy corner (w0=1.0, w_ok=1e-4)
    corner_tight = _exact_two_atom_ltt_fwer(n_3a, 1.0, 0.5, alpha_3a, delta)
    corner_rare = _exact_two_atom_ltt_fwer(n_3a, 1.0, 1e-4, alpha_3a, delta)
    max_fwer_a = max(-float(res_a.fun), corner_tight, corner_rare)

    # Family B: 2 error atoms + 1 ok atom over log-scale weights [1e-4, 1.0]
    res_b = scipy_opt.differential_evolution(
        lambda v: -_fwer_2err_1ok(n_3a, v[:3], float(v[3]), alpha_3a, delta),
        bounds=log_bounds,
        seed=43,
        maxiter=12,
        popsize=5,
        tol=1e-4,
        polish=False,
    )
    max_fwer_b = -float(res_b.fun)

    # 2-atom heterogeneous minimax at alpha=0.05, n=120 over log-scale weights [1e-4, 1.0]
    res_2a = scipy_opt.differential_evolution(
        lambda v: -_exact_two_atom_ltt_fwer(120, 10.0 ** float(v[0]), 10.0 ** float(v[1]), 0.05, delta),
        bounds=[(-4.0, 0.0), (-4.0, 0.0)],
        seed=42,
        maxiter=15,
        popsize=6,
        tol=1e-4,
        polish=False,
    )
    max_fwer_2a = -float(res_2a.fun)

    # Powered non-vacuous certify_ltt_3zone_thresholds exact FWER (single- & multi-threshold upper_grid)
    c3 = _exact_certify_3zone_powered(1.0, 0.70, alpha_3a, delta)
    cert_single = float(c3["fwer_single"])
    cert_multi = float(c3["fwer_multi"])
    passed = (
        0.0292 <= max_fwer_a <= delta + 1e-12
        and 0.0 < max_fwer_b <= delta + 1e-12
        and 0.0 < max_fwer_2a <= delta + 1e-12
        and 0.0 < cert_single <= (delta / 2.0) + 1e-12
        and 0.0 < cert_multi <= (delta / 2.0) + 1e-12
        and cert_multi > cert_single + 1e-9
        and float(c3["tau95_mass"]) > 0.0
        and int(c3["tau95_cells"]) > 0
        and float(c3["tau90_mass"]) > 0.0
        and int(c3["tau90_cells"]) > 0
    )
    return {
        "passed": passed,
        "nominal_delta": delta,
        "minimax_3atom_1err2ok_alpha020_n30_fwer": max_fwer_a,
        "minimax_3atom_2err1ok_alpha020_n30_fwer": max_fwer_b,
        "minimax_2atom_alpha005_n120_fwer": max_fwer_2a,
        "certify_3zone_single_grid_exact_fwer": cert_single,
        "certify_3zone_multi_grid_exact_fwer": cert_multi,
        "certify_3zone_multi_tau95_mass": float(c3["tau95_mass"]),
        "certify_3zone_multi_tau95_cells": int(c3["tau95_cells"]),
        "certify_3zone_multi_tau90_mass": float(c3["tau90_mass"]),
        "certify_3zone_multi_tau90_cells": int(c3["tau90_cells"]),
    }


def _check_ec2st_public_monitor_and_ties(alts: tuple[float, ...]) -> tuple[bool, float, bool]:
    from fused_engine.cluster.incremental_drift import SequentialEC2STMonitor

    rng = random.Random(20260410)
    ref_vecs = [[rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)] for _ in range(40)]
    step1_batch = [[rng.gauss(0.6, 1.0), rng.gauss(-0.4, 1.0)] for _ in range(12)]
    mon = SequentialEC2STMonitor(ref_vecs, alpha=0.15, alternatives=alts, seed=42, split_reference=True)
    s1 = mon.update(step1_batch)
    refit_ok = s1.e_value == 1.0 and s1.wealth == 1.0 and any(abs(w) > 1e-6 for w in mon.theta)
    saved_state = mon.export_state()

    # 6 disjoint pairs of real 2D vectors: enumerate all 2^6=64 within-pair swaps through public step_disjoint()
    pairs_2d = [([0.1 * i, -0.2 * i], [0.1 * i + 0.5, 0.3 * i - 0.1]) for i in range(6)]
    e_vals: list[float] = []
    for bits in itertools.product((0, 1), repeat=6):
        mon.restore_state(saved_state)
        b_vecs = [pairs_2d[i][0] if bit == 0 else pairs_2d[i][1] for i, bit in enumerate(bits)]
        r_vecs = [pairs_2d[i][1] if bit == 0 else pairs_2d[i][0] for i, bit in enumerate(bits)]
        e_vals.append(mon.step_disjoint(b_vecs, r_vecs).e_value)
    mean_public_e = sum(e_vals) / len(e_vals)

    # Tied-score (diff == 0.0) check through public step_disjoint() across 200 seeds
    tied = [[0.25, -0.25]] * 6
    tie_accs: list[float] = []
    tie_es: list[float] = []
    for sd in range(200):
        t_mon = SequentialEC2STMonitor(ref_vecs, alpha=0.15, alternatives=alts, seed=sd, split_reference=True)
        t_mon.restore_state(saved_state)
        step_tie = t_mon.step_disjoint(tied, tied)
        tie_accs.append(step_tie.accuracy)
        tie_es.append(step_tie.e_value)
    tie_mean_e = sum(tie_es) / len(tie_es)
    tie_se = math.sqrt(sum((e - tie_mean_e) ** 2 for e in tie_es) / (len(tie_es) * (len(tie_es) - 1)))
    tie_ok = min(tie_accs) < 0.5 < max(tie_accs) and abs(tie_mean_e - 1.0) <= 3.0 * tie_se
    return refit_ok and abs(mean_public_e - 1.0) < 1e-12, mean_public_e, tie_ok


def _check_ec2st_exact_martingale() -> dict[str, Any]:
    from fused_engine.cluster.incremental_drift import _binomial_e_value

    k = 6
    alts = (0.55, 0.60, 0.65)
    e_by_wins = [_binomial_e_value(w, k, alts) for w in range(k + 1)]
    # 1. Exact C(12,6)=924 rank splits x 6!=720 pairings (665,280 ordered splits)
    all_ranks = list(range(2 * k))
    split_count = total_ordered = 0
    sum_e = 0.0
    for b_tup in itertools.combinations(all_ranks, k):
        split_count += 1
        b_set = set(b_tup)
        r_list = [x for x in all_ranks if x not in b_set]
        for r_perm in itertools.permutations(r_list):
            wins = sum(1 for bx, rx in zip(b_tup, r_perm, strict=True) if bx > rx)
            sum_e += e_by_wins[wins]
            total_ordered += 1
    mean_e_all_splits = sum_e / total_ordered

    # 2. Exact non-vacuous Ville alarm rates: 2-step at alpha=0.15 (max W_2=10.21 > 6.67) and 3-step at alpha=0.05 (max W_3=32.61 > 20)
    probs_k = [math.comb(k, w) / (2**k) for w in range(k + 1)]
    ville_2step_a015 = sum(
        probs_k[w1] * probs_k[w2]
        for w1 in range(k + 1)
        for w2 in range(k + 1)
        if max(e_by_wins[w1], e_by_wins[w1] * e_by_wins[w2]) >= (1.0 / 0.15) - 1e-12
    )
    mean_w3 = 0.0
    ville_3step_a005 = 0.0
    for w1, w2, w3 in itertools.product(range(k + 1), repeat=3):
        pr = probs_k[w1] * probs_k[w2] * probs_k[w3]
        e1, e2, e3 = e_by_wins[w1], e_by_wins[w2], e_by_wins[w3]
        mean_w3 += pr * (e1 * e2 * e3)
        if max(e1, e1 * e2, e1 * e2 * e3) >= 20.0 - 1e-12:
            ville_3step_a005 += pr

    # 3. Public SequentialEC2STMonitor(split_reference=True) end-to-end refit, exact step_disjoint martingale, & diff==0 tie-breaking
    public_ok, mean_public_e, tie_ok = _check_ec2st_public_monitor_and_ties(alts)

    passed = (
        split_count == 924
        and abs(mean_e_all_splits - 1.0) < 1e-11
        and abs(mean_w3 - 1.0) < 1e-12
        and 0.0 < ville_2step_a015 <= 0.15 + 1e-12
        and 0.0 < ville_3step_a005 <= 0.05 + 1e-12
        and public_ok
        and tie_ok
    )
    return {
        "passed": passed,
        "rank_splits_enumerated": split_count,
        "ordered_pairings_enumerated": total_ordered,
        "exact_e_h0_all_splits": mean_e_all_splits,
        "exact_public_monitor_step2_e": mean_public_e,
        "exact_public_monitor_tie_break_ok": tie_ok,
        "exact_wealth_3step": mean_w3,
        "exact_ville_alarm_2step_alpha015": ville_2step_a015,
        "exact_ville_alarm_3step_alpha005": ville_3step_a005,
    }


def _bruteforce_bipartite_optimal(
    edges: Sequence[tuple[str, str, float]], tau: float
) -> tuple[float, set[frozenset[tuple[str, str]]], frozenset[tuple[str, str]], float, int]:
    """Enumerate all valid matchings to obtain exact global optimal weight, optimal matchings, and global tie-drop."""
    valid = [(u, v, max(w - tau, 0.0) + 1e-6) for u, v, w in edges if w >= tau]
    sw_map = {(u, v): sw for u, v, sw in valid}
    by_l: dict[str, list[tuple[str, float]]] = {}
    for u, v, sw in valid:
        by_l.setdefault(u, []).append((v, sw))
    l_nodes = sorted(by_l)
    best_w = 0.0
    all_ms: list[tuple[float, frozenset[tuple[str, str]]]] = []

    def _dfs(idx: int, used_r: set[str], chosen: list[tuple[str, str]], acc: float) -> None:
        nonlocal best_w
        if idx == len(l_nodes):
            all_ms.append((acc, frozenset(chosen)))
            if acc > best_w:
                best_w = acc
            return
        _dfs(idx + 1, used_r, chosen, acc)
        u = l_nodes[idx]
        for v, sw in by_l[u]:
            if v not in used_r:
                used_r.add(v)
                chosen.append((u, v))
                _dfs(idx + 1, used_r, chosen, acc + sw)
                chosen.pop()
                used_r.remove(v)

    _dfs(0, set(), [], 0.0)
    tol = 1e-9 * max(1.0, best_w)
    opt_matchings = {m for acc, m in all_ms if acc >= best_w - tol}
    drop_pairs = frozenset.intersection(*opt_matchings) if opt_matchings else frozenset()
    drop_w = sum(sw_map[p] for p in drop_pairs)
    return best_w, opt_matchings, drop_pairs, drop_w, len(all_ms)


def _run_sbl_case(
    con: Any, tau: float, edges: Sequence[tuple[str, str, float]], ties_method: str
) -> tuple[bool, float, int, frozenset[tuple[str, str]]]:
    from fused_engine.splink_layer.cluster.sbl import cluster_single_best_links_standalone

    l_nodes = sorted({u for u, _, _ in edges} | {"l_iso"})
    r_nodes = sorted({v for _, v, _ in edges} | {"r_iso"})
    expected_nodes = {(u, "src_a") for u in l_nodes} | {(v, "src_b") for v in r_nodes}
    con.execute("CREATE OR REPLACE TABLE sbl_nodes (unique_id VARCHAR, source_dataset VARCHAR)")
    con.executemany("INSERT INTO sbl_nodes VALUES (?, ?)", sorted(expected_nodes))
    con.execute(
        "CREATE OR REPLACE TABLE sbl_edges (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE)"
    )
    con.executemany("INSERT INTO sbl_edges VALUES (?, 'src_a', ?, 'src_b', ?)", edges)
    cluster_single_best_links_standalone(
        con, "sbl_nodes", "sbl_edges", "sbl_out", ties_method=ties_method, threshold_match_weight=tau
    )
    rows = con.execute("SELECT cluster_id, unique_id, source_dataset FROM sbl_out").fetchall()
    seen_nodes = [(str(uid), str(src)) for _, uid, src in rows]
    valid = len(seen_nodes) == len(expected_nodes) and set(seen_nodes) == expected_nodes
    by_cid: dict[str, list[tuple[str, str]]] = {}
    for cid, uid, src in rows:
        by_cid.setdefault(str(cid), []).append((str(uid), str(src)))
    emap = {(u, v): w for u, v, w in edges}
    ship_w = 0.0
    ship_pairs: set[tuple[str, str]] = set()
    for grp in by_cid.values():
        if len(grp) == 1:
            continue
        if len(grp) != 2 or grp[0][1] == grp[1][1]:
            valid = False
            continue
        lu = grp[0][0] if grp[0][1] == "src_a" else grp[1][0]
        ru = grp[1][0] if grp[0][1] == "src_a" else grp[0][0]
        w_val = emap.get((lu, ru), -math.inf)
        valid = valid and (w_val >= tau)
        ship_pairs.add((lu, ru))
        ship_w += max(w_val - tau, 0.0) + 1e-6
    ship_frozen = frozenset(ship_pairs)
    best_w, opt_matchings, drop_pairs, drop_w, n_m = _bruteforce_bipartite_optimal(edges, tau)
    if ties_method == "drop":
        valid = valid and (ship_frozen == drop_pairs)
        err = abs(ship_w - drop_w)
    else:
        valid = valid and (ship_frozen in opt_matchings)
        err = abs(ship_w - best_w)
    return valid, err, n_m, ship_frozen


def _check_sbl_bruteforce() -> dict[str, Any]:
    import duckdb

    tied_unique_opt = [
        ("l0", "r0", 4.0),
        ("l0", "r1", 4.0),
        ("l1", "r1", 4.0),
        ("l1", "r2", 3.5),
        ("l2", "r2", 5.0),
        ("l2", "r0", 0.5),
    ]
    # Global equal-sum 4-cycle tie (4+6 == 7+3) plus uniquely optimal edge (l2, r2)
    global_tie_4cycle = [("l0", "r0", 4.0), ("l1", "r1", 6.0), ("l0", "r1", 7.0), ("l1", "r0", 3.0), ("l2", "r2", 5.0)]
    # Equal-weight vertex tie plus uniquely optimal edge (l2, r2)
    equal_star_tie = [("l0", "r0", 4.0), ("l0", "r1", 4.0), ("l2", "r2", 5.0)]
    cases: list[tuple[str, float, list[tuple[str, str, float]], str]] = [
        (
            "general_1",
            2.0,
            [
                ("l0", "r0", 5.0),
                ("l0", "r1", 4.5),
                ("l1", "r0", 4.6),
                ("l1", "r1", 1.5),
                ("l2", "r2", 2.0),
                ("l2", "r0", 1.9),
            ],
            "lowest_id",
        ),
        (
            "neg_tau",
            -1.0,
            [
                ("l0", "r0", -2.5),
                ("l0", "r1", -0.5),
                ("l1", "r1", 3.0),
                ("l1", "r2", 2.8),
                ("l2", "r2", 2.9),
                ("l2", "r0", -1.0),
            ],
            "lowest_id",
        ),
        ("high_tau", 5.0, [("l0", "r0", 6.0), ("l1", "r0", 9.0), ("l1", "r1", 6.0), ("l2", "r2", 4.9)], "lowest_id"),
        (
            "dense_5x5",
            0.0,
            [
                ("l0", "r0", 3.2),
                ("l0", "r1", 4.1),
                ("l0", "r2", -0.4),
                ("l1", "r1", 5.0),
                ("l1", "r2", 2.7),
                ("l2", "r0", 1.8),
                ("l2", "r2", 3.5),
                ("l2", "r3", 4.0),
                ("l3", "r3", 2.2),
                ("l3", "r4", 3.1),
                ("l4", "r4", 2.9),
                ("l4", "r1", 0.0),
                ("l3", "r0", -1.2),
            ],
            "lowest_id",
        ),
        ("unique_opt_drop", 1.0, tied_unique_opt, "drop"),
        ("4cycle_lowest", 1.0, global_tie_4cycle, "lowest_id"),
        ("4cycle_highest", 1.0, global_tie_4cycle, "highest_weight"),
        ("4cycle_drop", 1.0, global_tie_4cycle, "drop"),
        ("star_lowest", 1.0, equal_star_tie, "lowest_id"),
        ("star_highest", 1.0, equal_star_tie, "highest_weight"),
        ("star_drop", 1.0, equal_star_tie, "drop"),
    ]
    con = duckdb.connect(":memory:")
    max_err = 0.0
    total_matchings = 0
    all_ok = True
    selected: dict[str, frozenset[tuple[str, str]]] = {}
    try:
        for label, tau, edges, ties in cases:
            ok, err, n_m, pairs = _run_sbl_case(con, tau, edges, ties)
            all_ok = all_ok and ok
            max_err = max(max_err, err)
            total_matchings += n_m
            selected[label] = pairs
    finally:
        con.close()
    distinct_4cycle = len({selected["4cycle_lowest"], selected["4cycle_highest"], selected["4cycle_drop"]}) == 3
    distinct_star = len({selected["star_lowest"], selected["star_highest"], selected["star_drop"]}) == 3
    distinct_ok = distinct_4cycle and distinct_star and selected["4cycle_drop"] == frozenset({("l2", "r2")})
    return {
        "passed": all_ok and distinct_ok and max_err < 1e-12,
        "cases_checked": len(cases),
        "ties_methods_verified": ["lowest_id", "highest_weight", "drop"],
        "complete_node_partition_verified": all_ok,
        "distinct_tie_selection_verified": distinct_ok,
        "total_matchings_enumerated": total_matchings,
        "max_weight_optimality_error": max_err,
    }


def run_pillar2() -> dict[str, Any]:
    """Execute all Pillar 2 exact enumeration and adversarial minimax checks."""
    scipy_opt = load_oracle("scipy.optimize")
    sp_stats = load_oracle("scipy.stats")
    checks = {
        "2_1_stratified_ht_exact": _check_stratified_ht_exact(sp_stats),
        "2_2_oasis_exact_enumeration": _check_oasis_exact(),
        "2_3a_ltt_fwer_minimax_adversary": _check_ltt_minimax(scipy_opt),
        "2_3b_ec2st_exact_null_martingale": _check_ec2st_exact_martingale(),
        "2_3c_bipartite_sbl_bruteforce": _check_sbl_bruteforce(),
    }
    return {"passed": all(bool(c["passed"]) for c in checks.values()), "checks": checks}
