"""Pillar 2: Exact finite-universe enumeration and adversarial minimax search."""

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING, Any

from formal_checks import load_oracle

if TYPE_CHECKING:
    from collections.abc import Sequence


def _make_band_rows(band_id: int, n_pos: int, n_neg: int, weight: float) -> list[dict[str, Any]]:
    pos = {"band_id": band_id, "clerical_match_score": 1.0, "match_weight": weight, "found_by_blocking_rules": True}
    neg = {"band_id": band_id, "clerical_match_score": 0.0, "match_weight": weight, "found_by_blocking_rules": True}
    return [pos] * n_pos + [neg] * n_neg


def _eval_ht_state(
    n0: int, s0: int, a: int, n1: int, s1: int, b: int
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], tuple[Any, Any, Any]]:
    from fused_engine.api.routers.dashboard_stats import compute_ht_f1_ci95_bounds, compute_ht_precision_recall_ci95
    from fused_engine.api.routers.dashboard_stats.survey_ci import (
        _ht_confusion_totals,
        _tally_ht_band_confusion,
        ht_linearized_f1_variance,
        ht_linearized_precision_variance,
        ht_linearized_recall_variance,
    )

    pops = [float(n0), float(n1)]
    pop_map = {0: float(n0), 1: float(n1)}
    rows = _make_band_rows(0, a, s0 - a, -3.0) + _make_band_rows(1, b, s1 - b, 4.0)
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


def _eval_ht_universe(n0: int, fn0: int, s0: int, n1: int, tp1: int, s1: int) -> dict[str, Any]:
    total_draws = math.comb(n0, s0) * math.comb(n1, s1)
    true_tp, true_fp, true_fn = float(tp1), float(n1 - tp1), float(fn0)
    true_p = true_tp / (true_tp + true_fp)
    true_r = true_tp / (true_tp + true_fn)
    true_f1 = (2.0 * true_tp) / (2.0 * true_tp + true_fp + true_fn)

    e_tot = [0.0, 0.0, 0.0]
    e_m1 = [0.0, 0.0, 0.0]
    e_m2 = [0.0, 0.0, 0.0]
    e_var = [0.0, 0.0, 0.0]
    cov = [0, 0, 0]
    draws_seen = 0
    for a in range(max(0, s0 - (n0 - fn0)), min(fn0, s0) + 1):
        m0 = math.comb(fn0, a) * math.comb(n0 - fn0, s0 - a)
        for b in range(max(0, s1 - (n1 - tp1)), min(tp1, s1) + 1):
            mult = m0 * math.comb(tp1, b) * math.comb(n1 - tp1, s1 - b)
            draws_seen += mult
            prob = mult / total_draws
            tots, mets, v_est, cis = _eval_ht_state(n0, s0, a, n1, s1, b)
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
        draws_seen == total_draws and max_bias < 1e-12 and prec_var_err < 1e-12 and all(c >= 0.95 for c in cov_rates)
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
        "exact_cov95_f1": cov_rates[0],
        "exact_cov95_precision": cov_rates[1],
        "exact_cov95_recall": cov_rates[2],
    }


def _verify_raw_combination_equivalence() -> tuple[bool, int]:
    from fused_engine.api.routers.dashboard_stats import compute_ht_f1_ci95_bounds

    pop0 = _make_band_rows(0, 1, 5, -3.0)
    pop1 = _make_band_rows(1, 5, 1, 4.0)
    true_f1 = 10.0 / 12.0
    hits = 0
    total = 0
    for s0 in itertools.combinations(pop0, 3):
        for s1 in itertools.combinations(pop1, 3):
            total += 1
            _, b = compute_ht_f1_ci95_bounds([*s0, *s1], [6.0, 6.0], 0.0)
            if b is not None and b[0] <= true_f1 <= b[1]:
                hits += 1
    grouped = _eval_ht_universe(6, 1, 3, 6, 5, 3)
    return abs((hits / total) - float(grouped["exact_cov95_f1"])) < 1e-15 and total == 400, total


def _check_stratified_ht_exact() -> dict[str, Any]:
    u_general = _eval_ht_universe(10, 2, 4, 10, 7, 5)
    u_rare_zero_fp = _eval_ht_universe(20, 1, 6, 12, 11, 5)
    raw_equiv, raw_draws = _verify_raw_combination_equivalence()
    passed = bool(u_general["passed"]) and bool(u_rare_zero_fp["passed"]) and raw_equiv
    return {
        "passed": passed,
        "general_2stratum": u_general,
        "rare_hit_and_zero_fp_2stratum": u_rare_zero_fp,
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
        e_tp = e_fp = e_fn = e_tot = 0.0
        e_tp2 = e_f1 = e_f12 = 0.0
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
    # Analytical Hansen-Hurwitz variance for TP under OASIS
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


def _exact_multinomial_ltt_fwer(
    n: int, w0: float, w1: float, w2: float, theta: float, alpha: float, delta: float
) -> float:
    from fused_engine.review.calibration import _weighted_betting_p_value

    w_ok = theta * w1 + (1.0 - theta) * w2
    p0 = (alpha * w_ok) / ((1.0 - alpha) * w0 + alpha * w_ok)
    p1 = theta * (1.0 - p0)
    p2 = (1.0 - theta) * (1.0 - p0)
    lf_n = math.lgamma(n + 1)
    fwer = 0.0
    for c0 in range(n + 1):
        for c1 in range(n - c0 + 1):
            c2 = n - c0 - c1
            ws = [w0] * c0 + [w1] * c1 + [w2] * c2
            errs = [1] * c0 + [0] * (c1 + c2)
            if _weighted_betting_p_value(ws, errs, 1.0, alpha) <= delta:
                lp = lf_n - math.lgamma(c0 + 1) - math.lgamma(c1 + 1) - math.lgamma(c2 + 1)
                if c0 > 0:
                    lp += c0 * math.log(p0)
                if c1 > 0:
                    lp += c1 * math.log(max(p1, 1e-300))
                if c2 > 0:
                    lp += c2 * math.log(max(p2, 1e-300))
                if (c1 == 0 or p1 > 0.0) and (c2 == 0 or p2 > 0.0):
                    fwer += math.exp(lp)
    return fwer


def _multinomial_log_prob(lf_n: float, counts: tuple[int, int, int], probs: tuple[float, float, float]) -> float | None:
    lp = lf_n
    for c_val, p_val in zip(counts, probs, strict=True):
        if c_val > 0 and p_val <= 0.0:
            return None
        lp -= math.lgamma(c_val + 1)
        if c_val > 0:
            lp += c_val * math.log(p_val)
    return lp


def _exact_certify_3zone_fwer(n_opt: int, opt_w: Sequence[float], alpha: float, delta: float) -> float:
    from fused_engine.review.calibration import certify_ltt_3zone_thresholds

    w0, w1, w2, th = opt_w[0], opt_w[1], opt_w[2], opt_w[3]
    w_ok = th * w1 + (1.0 - th) * w2
    p0 = (alpha * w_ok) / ((1.0 - alpha) * w0 + alpha * w_ok)
    probs = (p0, th * (1.0 - p0), (1.0 - th) * (1.0 - p0))
    lf_n = math.lgamma(n_opt + 1)
    base_lo_p, base_lo_y, base_lo_w = [0.05] * 80, [0] * 80, [1.0] * 80
    cert_fwer = 0.0
    for c0 in range(n_opt + 1):
        for c1 in range(n_opt - c0 + 1):
            c2 = n_opt - c0 - c1
            lp = _multinomial_log_prob(lf_n, (c0, c1, c2), probs)
            if lp is None:
                continue
            ps = base_lo_p + [0.95] * n_opt
            ys = base_lo_y + [0] * c0 + [1] * (c1 + c2)
            ws = base_lo_w + [w0] * c0 + [w1] * c1 + [w2] * c2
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
                cert_fwer += math.exp(lp)
    return cert_fwer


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


def _check_ltt_minimax(scipy_opt: Any) -> dict[str, Any]:
    delta = 0.05
    # 1. Active 3-atom multinomial minimax adversary at alpha=0.20, n=30 (non-trivial positive rejection region)
    alpha_3a, n_3a = 0.20, 30

    def _neg_fwer_3a(vec: Sequence[float]) -> float:
        return -_exact_multinomial_ltt_fwer(
            n_3a, float(vec[0]), float(vec[1]), float(vec[2]), float(vec[3]), alpha_3a, delta
        )

    res_3a = scipy_opt.differential_evolution(
        _neg_fwer_3a,
        bounds=[(0.05, 1.0), (0.05, 1.0), (0.05, 1.0), (0.0, 1.0)],
        seed=42,
        maxiter=20,
        popsize=6,
        tol=1e-4,
        polish=False,
    )
    opt_w = [float(x) for x in res_3a.x]
    max_fwer_3a = -float(res_3a.fun)

    # 2. Active 2-atom heterogeneous minimax adversary at alpha=0.05, n=120 (exact Binomial over rare-heavy weights)
    alpha_2a, n_2a = 0.05, 120

    def _neg_fwer_2a(vec: Sequence[float]) -> float:
        return -_exact_two_atom_ltt_fwer(n_2a, float(vec[0]), float(vec[1]), alpha_2a, delta)

    res_2a = scipy_opt.differential_evolution(
        _neg_fwer_2a, bounds=[(0.01, 1.0), (0.01, 1.0)], seed=42, maxiter=25, popsize=8, tol=1e-4, polish=False
    )
    max_fwer_2a = -float(res_2a.fun)

    # 3. Direct exact FWER of shipping certify_ltt_3zone_thresholds at adversarial 3-atom boundary null (delta/2 per tail)
    cert_fwer = _exact_certify_3zone_fwer(n_3a, opt_w, alpha_3a, delta)
    passed = (
        0.0 < max_fwer_3a <= delta + 1e-12 and 0.0 < max_fwer_2a <= delta + 1e-12 and cert_fwer <= (delta / 2.0) + 1e-12
    )
    return {
        "passed": passed,
        "nominal_delta": delta,
        "minimax_3atom_alpha020_n30_fwer": max_fwer_3a,
        "minimax_3atom_params": opt_w,
        "minimax_2atom_alpha005_n120_fwer": max_fwer_2a,
        "minimax_2atom_params": [float(x) for x in res_2a.x],
        "certify_3zone_adversarial_exact_fwer": cert_fwer,
    }


def _check_ec2st_exact_martingale() -> dict[str, Any]:
    from fused_engine.cluster.incremental_drift import SequentialEC2STMonitor, _binomial_e_value

    k = 6
    alts = (0.55, 0.60, 0.65)
    # 1. All C(12, 6) = 924 rank splits x all 6! = 720 pairings (exact exchangeable H0 law)
    all_ranks = list(range(2 * k))
    e_by_wins = [_binomial_e_value(w, k, alts) for w in range(k + 1)]
    split_count = 0
    total_ordered = 0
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

    # 2. Direct 2-step sequential product through shipping SequentialEC2STMonitor._evaluate_and_update_wealth
    ref = [[float(i)] for i in range(4)]
    mon = SequentialEC2STMonitor(ref, alpha=0.05, alternatives=alts, seed=42, split_reference=False)
    mon.theta = [1.0]
    mon.bias = 0.0
    mon._fitted = True
    step_e: list[float] = []
    for bits in itertools.product((0, 1), repeat=k):
        mon.log_wealth, mon.wealth, mon.alarmed = 0.0, 1.0, False
        batch_std = [[1.0 if bit else -1.0] for bit in bits]
        ref_std = [[0.0] for _ in range(k)]
        ev, _ = mon._evaluate_and_update_wealth(batch_std, ref_std)
        step_e.append(ev)
    mean_step_e = sum(step_e) / len(step_e)
    w2_vals = [e1 * e2 for e1 in step_e for e2 in step_e]
    mean_w2 = sum(w2_vals) / len(w2_vals)
    ville_alarm_rate = sum(1 for e1 in step_e for e2 in step_e if max(e1, e1 * e2) >= 20.0 - 1e-12) / len(w2_vals)

    passed = (
        split_count == 924
        and mean_e_all_splits <= 1.0 + 1e-12
        and abs(mean_e_all_splits - 1.0) < 1e-11
        and abs(mean_step_e - 1.0) < 1e-12
        and abs(mean_w2 - 1.0) < 1e-12
        and ville_alarm_rate <= 0.05 + 1e-12
    )
    return {
        "passed": passed,
        "rank_splits_enumerated": split_count,
        "ordered_pairings_enumerated": total_ordered,
        "exact_e_h0_all_splits": mean_e_all_splits,
        "exact_e_shipping_step1": mean_step_e,
        "exact_wealth_shipping_2step": mean_w2,
        "exact_ville_alarm_rate_2step": ville_alarm_rate,
    }


def _bruteforce_best_bipartite_weight(edges: Sequence[tuple[str, str, float]], tau: float) -> tuple[float, int]:
    valid = [(u, v, max(w - tau, 0.0) + 1e-6) for u, v, w in edges if w >= tau]
    by_l: dict[str, list[tuple[str, float]]] = {}
    for u, v, sw in valid:
        by_l.setdefault(u, []).append((v, sw))
    l_nodes = sorted(by_l)
    best_w = 0.0
    n_matchings = 0

    def _dfs(idx: int, used_r: set[str], acc: float) -> None:
        nonlocal best_w, n_matchings
        if idx == len(l_nodes):
            n_matchings += 1
            if acc > best_w:
                best_w = acc
            return
        _dfs(idx + 1, used_r, acc)
        for v, sw in by_l[l_nodes[idx]]:
            if v not in used_r:
                used_r.add(v)
                _dfs(idx + 1, used_r, acc + sw)
                used_r.remove(v)

    _dfs(0, set(), 0.0)
    return best_w, n_matchings


def _check_sbl_bruteforce() -> dict[str, Any]:
    import duckdb

    from fused_engine.splink_layer.cluster.sbl import cluster_single_best_links_standalone

    cases: list[tuple[str, float, list[tuple[str, str, float]]]] = [
        # Augmenting-path trap + below-threshold edges (positive tau)
        (
            "augment_pos_tau",
            2.0,
            [
                ("l0", "r0", 5.0),
                ("l0", "r1", 4.5),
                ("l1", "r0", 4.6),
                ("l1", "r1", 1.5),
                ("l2", "r2", 2.0),
                ("l2", "r0", 1.9),
            ],
        ),
        # Negative tau with mixed w < tau and w >= tau
        (
            "mixed_neg_tau",
            -1.0,
            [
                ("l0", "r0", -2.5),
                ("l0", "r1", -0.5),
                ("l1", "r1", 3.0),
                ("l1", "r2", 2.8),
                ("l2", "r2", 2.9),
                ("l2", "r0", -1.0),
            ],
        ),
        # Single strong vs two weak excess-weight trade-off
        ("excess_tradeoff", 5.0, [("l0", "r0", 6.0), ("l1", "r0", 9.0), ("l1", "r1", 6.0), ("l2", "r2", 4.9)]),
        # 5x5 dense mixed graph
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
        ),
    ]
    con = duckdb.connect(":memory:")
    max_err = 0.0
    total_matchings = 0
    all_ok = True
    try:
        for name, tau, edges in cases:
            l_nodes = sorted({u for u, _, _ in edges})
            r_nodes = sorted({v for _, v, _ in edges})
            con.execute("CREATE OR REPLACE TABLE sbl_nodes (unique_id VARCHAR, source_dataset VARCHAR)")
            con.executemany(
                "INSERT INTO sbl_nodes VALUES (?, ?)", [(u, "src_a") for u in l_nodes] + [(v, "src_b") for v in r_nodes]
            )
            con.execute(
                "CREATE OR REPLACE TABLE sbl_edges (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE)"
            )
            con.executemany("INSERT INTO sbl_edges VALUES (?, 'src_a', ?, 'src_b', ?)", edges)
            cluster_single_best_links_standalone(
                con, "sbl_nodes", "sbl_edges", "sbl_out", ties_method="lowest_id", threshold_match_weight=tau
            )
            rows = con.execute("SELECT cluster_id, unique_id, source_dataset FROM sbl_out").fetchall()
            by_cid: dict[str, list[tuple[str, str]]] = {}
            for cid, uid, src in rows:
                by_cid.setdefault(str(cid), []).append((str(uid), str(src)))
            emap = {(u, v): w for u, v, w in edges}
            ship_weight = 0.0
            for grp in by_cid.values():
                if len(grp) == 1:
                    continue
                if len(grp) != 2 or grp[0][1] == grp[1][1]:
                    all_ok = False
                    continue
                lu = grp[0][0] if grp[0][1] == "src_a" else grp[1][0]
                ru = grp[1][0] if grp[0][1] == "src_a" else grp[0][0]
                w_val = emap.get((lu, ru), -math.inf)
                if w_val < tau:
                    all_ok = False
                ship_weight += max(w_val - tau, 0.0) + 1e-6
            bf_weight, n_m = _bruteforce_best_bipartite_weight(edges, tau)
            total_matchings += n_m
            err = abs(ship_weight - bf_weight)
            max_err = max(max_err, err)
            if err >= 1e-12:
                all_ok = False
            _ = name
    finally:
        con.close()
    return {
        "passed": all_ok and max_err < 1e-12,
        "cases_checked": len(cases),
        "total_matchings_enumerated": total_matchings,
        "max_weight_optimality_error": max_err,
    }


def run_pillar2() -> dict[str, Any]:
    """Execute all Pillar 2 exact enumeration and adversarial minimax checks."""
    scipy_opt = load_oracle("scipy.optimize")
    checks = {
        "2_1_stratified_ht_exact": _check_stratified_ht_exact(),
        "2_2_oasis_exact_enumeration": _check_oasis_exact(),
        "2_3a_ltt_fwer_minimax_adversary": _check_ltt_minimax(scipy_opt),
        "2_3b_ec2st_exact_null_martingale": _check_ec2st_exact_martingale(),
        "2_3c_bipartite_sbl_bruteforce": _check_sbl_bruteforce(),
    }
    return {"passed": all(bool(c["passed"]) for c in checks.values()), "checks": checks}
