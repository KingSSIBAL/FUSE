"""Pillar 3: Exact algebraic and KKT certificates via SymPy against shipping FUSE math."""

from __future__ import annotations

import math
import random
from typing import Any

from formal_checks import load_oracle


def _eval_simplex_kkt_case(
    weights: list[float], mass: float, floor: float
) -> tuple[bool, float, float, float, bool, bool, bool]:
    from fused_engine.splink_layer.em.probabilities import _project_bounded_simplex

    p = _project_bounded_simplex(weights, mass, floor)
    primal_err = abs(sum(p) - mass)
    min_slack = min(pi - floor for pi in p)
    max_upper_viol = max(pi - (1.0 - floor) for pi in p)
    w_pos = [max(0.0, float(x)) for x in weights]
    w_max = max(w_pos) if w_pos else 0.0
    w_norm = [x / w_max for x in w_pos] if w_max > 0.0 else [1.0 / len(p)] * len(p)

    inactive = [i for i, pi in enumerate(p) if pi > floor + 1e-14 and w_norm[i] > 0.0]
    if inactive:
        nu = math.log(p[inactive[0]] / w_norm[inactive[0]])
    else:
        pos_idx = [i for i, wi in enumerate(w_norm) if wi > 0.0]
        nu = min(math.log(floor / w_norm[i]) for i in pos_idx)

    max_stat = max_comp = 0.0
    min_mu = math.inf
    has_lower_active = False
    zero_ok = True
    for i, (pi, wi) in enumerate(zip(p, w_norm, strict=True)):
        if wi <= 0.0:
            zero_ok = zero_ok and (abs(pi - floor) <= 1e-14)
            continue
        mu_i = 0.0 if i in inactive else (math.log(floor / wi) - nu)
        has_lower_active = has_lower_active or (mu_i > 1e-9 and abs(pi - floor) <= 1e-14)
        min_mu = min(min_mu, mu_i)
        max_comp = max(max_comp, abs(mu_i * (pi - floor)))
        max_stat = max(max_stat, abs(math.log(pi / wi) - nu - mu_i))
    min_mu = 0.0 if min_mu == math.inf else min_mu
    has_upper_active = any(pi >= 1.0 - floor - 1e-12 for pi in p)
    is_all_active = abs(mass - len(weights) * floor) < 1e-15
    ok = (
        zero_ok
        and primal_err < 1e-12
        and min_slack >= -1e-15
        and max_upper_viol <= 1e-15
        and min_mu >= -1e-12
        and max_comp < 1e-12
        and max_stat < 1e-12
    )
    return ok, primal_err, max_comp, max_stat, has_lower_active, has_upper_active, is_all_active


def _build_50_simplex_cases() -> list[tuple[list[float], float, float]]:
    rng = random.Random(20260403)
    cases: list[tuple[list[float], float, float]] = [
        ([0.0, 1.0], 1.0, 1e-6),
        ([1e-6, 1.0], 1.0, 0.05),  # both lower-active (mu_0 > 0) and upper-bound-active (p_1 = 1 - flr)
        ([0.2, 0.8, 1.5], 0.3, 0.1),  # all-active boundary: mass == k * flr
        ([1e-12, 1.0, 1e-9], 1.0, 1e-6),
        ([0.0, 0.0, 0.0, 0.0], 0.8, 1e-4),
        ([1e-5, 1e-5, 1.0, 2.0], 0.5, 0.05),
        ([0.3, 0.3, 0.3], 0.9, 0.1),
        ([1e-8, 0.0, 1e6, 5.0, 0.0], 0.95, 1e-4),
    ]
    while len(cases) < 50:
        k = rng.choice([2, 3, 4, 6, 10])
        flr = rng.choice([1e-6, 1e-4, 0.01, 0.05])
        lo_m = k * flr + 0.02
        mass = rng.uniform(lo_m, min(1.0, max(lo_m + 0.05, 1.0 - 0.5 * flr)))
        ws = [0.0 if rng.random() < 0.18 else 10.0 ** rng.uniform(-9.0, 3.0) for _ in range(k)]
        cases.append((ws, mass, flr))
    return cases


def _check_fixed_level_clamp_simplex() -> bool:
    from fused_engine.splink_layer.em.probabilities import PROB_EPSILON, _clamp_comparison_levels

    comp = {
        "output_column_name": "name",
        "comparison_levels": [
            {"is_null_level": True},
            {"m_probability": 0.30, "u_probability": 0.10, "fix_m_probability": True, "fix_u_probability": True},
            {"m_probability": 1e-9, "u_probability": 0.20, "fix_m_probability": False, "fix_u_probability": False},
            {"m_probability": 0.70, "u_probability": 0.70, "fix_m_probability": False, "fix_u_probability": False},
        ],
    }
    patched = _clamp_comparison_levels(comp)
    nn = [lv for lv in patched["comparison_levels"] if not lv.get("is_null_level")]
    ms = [float(lv["m_probability"]) for lv in nn]
    us = [float(lv["u_probability"]) for lv in nn]
    return (
        abs(ms[0] - 0.30) < 1e-15
        and abs(us[0] - 0.10) < 1e-15
        and abs(sum(ms) - 1.0) < 1e-12
        and abs(sum(us) - 1.0) < 1e-12
        and all(PROB_EPSILON <= p <= 1.0 - PROB_EPSILON for p in (*ms, *us))
    )


def _check_simplex_kkt_sympy(sp: Any) -> dict[str, Any]:
    p1, p2, p3 = sp.symbols("p1 p2 p3", positive=True)
    w1, w2, w3 = sp.symbols("w1 w2 w3", positive=True)
    nu, flr, mass = sp.symbols("nu flr mass", real=True)
    mu1, mu2, mu3 = sp.symbols("mu1 mu2 mu3", nonnegative=True)
    ps, ws, mus = (p1, p2, p3), (w1, w2, w3), (mu1, mu2, mu3)
    lagr = (
        sum(pi * (sp.log(pi / wi) - 1) for pi, wi in zip(ps, ws, strict=True))
        - nu * (sum(ps) - mass)
        - sum(mi * (pi - flr) for mi, pi in zip(mus, ps, strict=True))
    )
    sym_grad_ok = all(
        sp.simplify(sp.diff(lagr, pi) - (sp.log(pi / wi) - nu - mi)) == 0
        for pi, wi, mi in zip(ps, ws, mus, strict=True)
    )
    sym_solve_ok = all(
        sp.simplify(sp.solve(sp.diff(lagr, pi), pi)[0] - wi * sp.exp(nu + mi)) == 0
        for pi, wi, mi in zip(ps, ws, mus, strict=True)
    )
    sym_hess_ok = all(sp.simplify(sp.diff(lagr, pi, 2) - 1 / pi) == 0 for pi in ps)

    cases = _build_50_simplex_cases()
    max_primal = max_comp = max_stat = 0.0
    n_ok = n_low_act = n_hi_act = n_all_act = 0
    for weights, m_val, f_val in cases:
        ok, pe, ce, se, lo_a, hi_a, all_a = _eval_simplex_kkt_case(weights, m_val, f_val)
        n_ok += int(ok)
        n_low_act += int(lo_a)
        n_hi_act += int(hi_a)
        n_all_act += int(all_a)
        max_primal = max(max_primal, pe)
        max_comp = max(max_comp, ce)
        max_stat = max(max_stat, se)

    fixed_ok = _check_fixed_level_clamp_simplex()
    passed = (
        sym_grad_ok
        and sym_solve_ok
        and sym_hess_ok
        and n_ok == len(cases)
        and n_low_act > 0
        and n_hi_act > 0
        and n_all_act > 0
        and fixed_ok
    )
    return {
        "passed": passed,
        "symbolic_lagrangian_grad_zero": sym_grad_ok,
        "symbolic_kkt_closed_form_verified": sym_solve_ok,
        "symbolic_strict_convexity_hessian": sym_hess_ok,
        "kkt_cases_passed": n_ok,
        "kkt_cases_total": len(cases),
        "lower_active_cases": n_low_act,
        "upper_bound_active_cases": n_hi_act,
        "all_active_cases": n_all_act,
        "fixed_level_residual_simplex_ok": fixed_ok,
        "max_primal_error": max_primal,
        "max_complementary_slackness": max_comp,
        "max_stationarity_inf_norm": max_stat,
    }


def _check_dirichlet_shrinkage_sympy(sp: Any) -> dict[str, Any]:
    from fused_engine.splink_layer.em.estimation import _shrink_comparison_m_dict, _shrink_level_m
    from fused_engine.splink_layer.em.probabilities import PROB_EPSILON

    c1, c2, n, a0 = sp.symbols("c1 c2 n a0", positive=True)
    r1, r2, m, r = sp.symbols("r1 r2 m r", real=True)
    c3 = n - c1 - c2
    r3 = 1 - r1 - r2
    simplex_sum = (c1 + a0 * r1) / (n + a0) + (c2 + a0 * r2) / (n + a0) + (c3 + a0 * r3) / (n + a0)
    simplex_ok = bool(sp.simplify(simplex_sum - 1) == 0)

    mse_mle = m * (1 - m) / n
    mse_shrunk = n * m * (1 - m) / (n + a0) ** 2 + (a0 * (r - m) / (n + a0)) ** 2
    closed_diff = a0 * (m * (1 - m) * (2 * n + a0) - n * a0 * (r - m) ** 2) / (n * (n + a0) ** 2)
    mse_id_ok = bool(sp.simplify((mse_mle - mse_shrunk) - closed_diff) == 0)

    n_i, a0_f, m_f = 25, 20.0, 0.70
    boundary_delta = math.sqrt(m_f * (1.0 - m_f) * (2.0 * n_i + a0_f) / (n_i * a0_f))
    max_mse_err = 0.0
    regime_ok = True
    for mult, expected_sign in ((0.5, 1), (1.0, 0), (1.5, -1)):
        r_f = m_f + mult * boundary_delta
        exact_shrunk = sum(
            math.comb(n_i, k)
            * (m_f**k)
            * ((1.0 - m_f) ** (n_i - k))
            * (_shrink_level_m(float(k), float(n_i), r_f, a0_f) - m_f) ** 2
            for k in range(n_i + 1)
        )
        exact_mle = m_f * (1.0 - m_f) / n_i
        theo_diff = float(closed_diff.subs({m: m_f, n: n_i, a0: a0_f, r: r_f}))
        emp_diff = exact_mle - exact_shrunk
        max_mse_err = max(max_mse_err, abs(emp_diff - theo_diff))
        if (
            (expected_sign > 0 and emp_diff <= 0.0)
            or (expected_sign == 0 and abs(emp_diff) >= 1e-12)
            or (expected_sign < 0 and emp_diff >= 0.0)
        ):
            regime_ok = False

    # Shipping _shrink_comparison_m_dict with fixed m level preserves residual simplex mass
    comp_d = {
        "output_column_name": "city",
        "comparison_levels": [
            {"is_null_level": True},
            {"m_probability": 0.25, "fix_m_probability": True},
            {"m_probability": 0.50, "fix_m_probability": False},
            {"m_probability": 0.20, "fix_m_probability": False},
            {"m_probability": 0.05, "fix_m_probability": False},
        ],
    }
    shrunk_d = _shrink_comparison_m_dict(
        comp_d,
        [3, 2, 1, 0],
        [0.25, 0.50, 0.20, 0.05],
        has_mu=True,
        level_counts={("city", 2): 12.0, ("city", 1): 8.0, ("city", 0): 0.0},
        comp_counts={"city": 20.0},
        pos_cnt=20,
        alpha_0=20.0,
    )
    nn_m = [float(lv["m_probability"]) for lv in shrunk_d["comparison_levels"] if not lv.get("is_null_level")]
    fixed_shrink_ok = (
        abs(nn_m[0] - 0.25) < 1e-15
        and abs(sum(nn_m[1:]) - 0.75) < 1e-12
        and abs(sum(nn_m) - 1.0) < 1e-12
        and all(PROB_EPSILON <= v <= 1.0 - PROB_EPSILON for v in nn_m)
    )

    passed = simplex_ok and mse_id_ok and regime_ok and fixed_shrink_ok and max_mse_err < 1e-12
    return {
        "passed": passed,
        "symbolic_simplex_conservation_zero": simplex_ok,
        "symbolic_mse_dominance_identity_zero": mse_id_ok,
        "shipping_dominance_regimes_verified": regime_ok,
        "shipping_fixed_level_shrink_simplex_ok": fixed_shrink_ok,
        "max_exact_binomial_mse_error": max_mse_err,
    }


def _check_woodruff_jacobian_sympy(sp: Any) -> dict[str, Any]:
    from fused_engine.api.routers.dashboard_stats.survey_ci import (
        ht_linearized_f1_variance,
        ht_linearized_precision_variance,
        ht_linearized_recall_variance,
    )

    tp, err, fp, fn = sp.symbols("tp err fp fn", positive=True)
    f1_expr = (2 * tp) / (2 * tp + err)
    prec_expr = tp / (tp + fp)
    rec_expr = tp / (tp + fn)
    df1_dtp, df1_derr = sp.diff(f1_expr, tp), sp.diff(f1_expr, err)
    dp_dtp, dp_dfp = sp.diff(prec_expr, tp), sp.diff(prec_expr, fp)
    dr_dtp, dr_dfn = sp.diff(rec_expr, tp), sp.diff(rec_expr, fn)
    d_f1, d_p, d_r = (2 * tp + err) ** 2, (tp + fp) ** 2, (tp + fn) ** 2
    sym_checks = {
        "dF1_dTP": bool(sp.simplify(df1_dtp - (2 * err) / d_f1) == 0),
        "dF1_dErr": bool(sp.simplify(df1_derr - (-2 * tp) / d_f1) == 0),
        "dPrec_dTP": bool(sp.simplify(dp_dtp - fp / d_p) == 0),
        "dPrec_dFP": bool(sp.simplify(dp_dfp - (-tp) / d_p) == 0),
        "dRec_dTP": bool(sp.simplify(dr_dtp - fn / d_r) == 0),
        "dRec_dFN": bool(sp.simplify(dr_dfn - (-tp) / d_r) == 0),
    }

    n_h, c1, c2 = sp.symbols("n_h c1 c2", positive=True)
    g1, g2 = sp.symbols("g1 g2", real=True)
    mean_z = (c1 * g1 + c2 * g2) / n_h
    c0 = n_h - c1 - c2
    s2_code = (c1 * (g1 - mean_z) ** 2 + c2 * (g2 - mean_z) ** 2 + c0 * mean_z**2) / (n_h - 1)
    s2_direct = (c1 * g1**2 + c2 * g2**2 - n_h * mean_z**2) / (n_h - 1)
    s2_ok = bool(sp.simplify(s2_code - s2_direct) == 0)

    pops = {0: 100.0, 1: 80.0}
    counts = {0: [10, 1, 2, 3], 1: [8, 5, 1, 1]}
    tp_h, fp_h, fn_h = 60.0, 30.0, 40.0
    err_h = fp_h + fn_h
    subs = {tp: tp_h, fp: fp_h, fn: fn_h, err: err_h}

    def _direct_var(g_a: float, g_b: float, idx_b: int) -> float:
        tot = 0.0
        for b, c in counts.items():
            n_s, n_p = c[0], pops[b]
            cb = (c[2] + c[3]) if idx_b == -1 else c[idx_b]
            zs = [g_a] * c[1] + [g_b] * cb + [0.0] * (n_s - c[1] - cb)
            mz = sum(zs) / n_s
            s2 = sum((z - mz) ** 2 for z in zs) / (n_s - 1)
            tot += (n_p * n_p) * (1.0 - n_s / n_p) * (s2 / n_s)
        return tot

    e_f1 = abs(
        ht_linearized_f1_variance(
            pops, {b: [c[0], c[1], c[2] + c[3]] for b, c in counts.items()}, tp_h, err_h, 2.0 * tp_h + err_h
        )
        - _direct_var(float(df1_dtp.subs(subs)), float(df1_derr.subs(subs)), -1)
    )
    e_p = abs(
        ht_linearized_precision_variance(pops, counts, tp_h, fp_h)
        - _direct_var(float(dp_dtp.subs(subs)), float(dp_dfp.subs(subs)), 2)
    )
    e_r = abs(
        ht_linearized_recall_variance(pops, counts, tp_h, fn_h)
        - _direct_var(float(dr_dtp.subs(subs)), float(dr_dfn.subs(subs)), 3)
    )
    max_var_err = max(e_f1, e_p, e_r)
    passed = all(sym_checks.values()) and s2_ok and max_var_err < 1e-14
    return {
        "passed": passed,
        "symbolic_jacobian_identities": sym_checks,
        "symbolic_two_group_s2_identity": s2_ok,
        "max_shipping_variance_error": max_var_err,
    }


def _check_barnard_rubin_sympy(sp: Any) -> dict[str, Any]:
    from fused_engine.export.imputation import pool_rubin_rules

    df_old, df_com, q = sp.symbols("df_old df_com q", positive=True)
    nu_obs = ((df_com + 1) / (df_com + 3)) * df_com * q
    df_br = 1 / (1 / df_old + 1 / nu_obs)

    diff_old_ok = bool(sp.simplify(sp.factor(df_old - df_br) - (df_old**2) / (df_old + nu_obs)) == 0)
    diff_obs_ok = bool(sp.simplify(sp.factor(nu_obs - df_br) - (nu_obs**2) / (df_old + nu_obs)) == 0)
    gamma = sp.symbols("gamma", nonnegative=True)
    nu_obs_g = ((df_com + 1) / (df_com + 3)) * df_com * (1 - gamma)
    diff_com_ok = bool(sp.simplify((df_com - nu_obs_g) - df_com * (2 + gamma * (df_com + 1)) / (df_com + 3)) == 0)
    lim_ok = bool(sp.simplify(sp.limit(df_br, df_com, sp.oo) - df_old) == 0)

    # Exact SymPy substitution check against shipping pool_rubin_rules
    est, u_vars = [0.42, 0.51, 0.48, 0.55], [0.02, 0.025, 0.018, 0.022]
    base_res = pool_rubin_rules(est, u_vars, df_com=None)
    df_old_ship = float(base_res["df"] or 0.0)
    b_comp = (1.0 + 1.0 / len(est)) * float(base_res["b_var"] or 0.0)
    gamma_m = b_comp / float(base_res["t_var"] or 1.0)
    max_df_err = 0.0
    bound_ok = True
    for dc in (2.0, 10.0, 100.0, 1e6):
        df_v = float(pool_rubin_rules(est, u_vars, df_com=dc)["df"] or 0.0)
        sym_df = float(df_br.subs({df_old: df_old_ship, df_com: dc, q: 1.0 - gamma_m}))
        max_df_err = max(max_df_err, abs(df_v - sym_df))
        bound_ok = bound_ok and (0.0 < df_v <= min(df_old_ship, dc) + 1e-12)

    # Boundary branches: u_bar == 0 (nu_obs == 0 -> min(df_old, df_com)) and b_var == 0 (df_old is None -> nu_obs)
    u0_df = float(pool_rubin_rules(est, [0.0] * 4, df_com=10.0)["df"] or 0.0)
    u0_old = float(pool_rubin_rules(est, [0.0] * 4, df_com=None)["df"] or 0.0)
    u0_ok = abs(u0_df - min(u0_old, 10.0)) < 1e-12
    b0_df = float(pool_rubin_rules([0.5] * 4, [0.02] * 4, df_com=10.0)["df"] or 0.0)
    b0_sym = float(nu_obs.subs({df_com: 10.0, q: 1.0}))
    b0_ok = abs(b0_df - b0_sym) < 1e-12

    df_inf = float(pool_rubin_rules(est, u_vars, df_com=1e12)["df"] or 0.0)
    lim_err = abs(df_inf - df_old_ship) / max(df_old_ship, 1e-12)
    passed = (
        diff_old_ok
        and diff_obs_ok
        and diff_com_ok
        and lim_ok
        and bound_ok
        and max_df_err < 1e-12
        and u0_ok
        and b0_ok
        and lim_err < 1e-8
    )
    return {
        "passed": passed,
        "symbolic_df_br_lt_df_old": diff_old_ok,
        "symbolic_df_br_lt_nu_obs": diff_obs_ok,
        "symbolic_nu_obs_lt_df_com": diff_com_ok,
        "symbolic_limit_df_com_inf_eq_df_old": lim_ok,
        "shipping_exact_df_br_max_error": max_df_err,
        "shipping_u_bar_zero_branch_ok": u0_ok,
        "shipping_b_var_zero_branch_ok": b0_ok,
        "shipping_limit_rel_error_1e12": lim_err,
    }


def _check_davis_goadrich_sympy(sp: Any) -> dict[str, Any]:
    from fused_engine.splink_layer.evaluation.truth_space import _dg_segment_area

    x = sp.Symbol("x", nonnegative=True)
    tp_a, c, dtp, s, p_tot = sp.symbols("tp_a c dtp s p_tot", positive=True)
    exact_int = sp.integrate((tp_a + x) / (c + s * x), (x, 0, dtp)) / p_tot
    dg_formula = (dtp / s + ((tp_a * s - c) / (s**2)) * sp.log(1 + (s * dtp) / c)) / p_tot
    sym_zero = bool(sp.simplify(sp.expand_log(exact_int - dg_formula, force=True)) == 0)

    scipy_int = load_oracle("scipy.integrate")
    segments = [
        (0.0, 0.0, 10.0, 2.0, 50.0),
        (10.0, 2.0, 25.0, 2.0, 50.0),
        (10.0, 2.0, 25.0, 17.0, 50.0),
        (1.0, 50.0, 100.0, 5000.0, 200.0),
        (5.0, 0.0, 6.0, 100.0, 10.0),
        (50.0, 10.0, 50.001, 10.005, 100.0),
    ]
    max_err = 0.0
    for tp_a_v, fp_a_v, tp_b_v, fp_b_v, p_v in segments:
        ship = _dg_segment_area(tp_a_v, fp_a_v, tp_b_v, fp_b_v, p_v)
        dtp_v = tp_b_v - tp_a_v
        slope = (fp_b_v - fp_a_v) / dtp_v

        def _integrand(t: float, _tpa: float = tp_a_v, _fpa: float = fp_a_v, _sl: float = slope) -> float:
            tp_t = _tpa + t
            fp_t = _fpa + _sl * t
            return tp_t / (tp_t + fp_t) if (tp_t + fp_t) > 0.0 else 0.0

        quad_val, _ = scipy_int.quad(_integrand, 0.0, dtp_v, epsabs=1e-14, epsrel=1e-13)
        max_err = max(max_err, abs(ship - float(quad_val) / p_v))

    passed = sym_zero and max_err < 1e-12
    return {
        "passed": passed,
        "symbolic_integral_diff_zero": sym_zero,
        "segments_verified_vs_quad": len(segments),
        "max_quad_error": max_err,
    }


def run_pillar3() -> dict[str, Any]:
    """Execute all Pillar 3 SymPy algebraic and KKT certificates."""
    sp = load_oracle("sympy")
    checks = {
        "3_1_bounded_simplex_kkt": _check_simplex_kkt_sympy(sp),
        "3_2_dirichlet_shrinkage_mse": _check_dirichlet_shrinkage_sympy(sp),
        "3_3_woodruff_jacobian_identity": _check_woodruff_jacobian_sympy(sp),
        "3_4_barnard_rubin_df_bounds": _check_barnard_rubin_sympy(sp),
        "3_5_davis_goadrich_integral": _check_davis_goadrich_sympy(sp),
    }
    return {"passed": all(bool(c["passed"]) for c in checks.values()), "checks": checks}
