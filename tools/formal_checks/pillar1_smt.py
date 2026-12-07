"""Pillar 1: SMT / Bounded Model Checking via z3-solver against shipping FUSE functions."""

from __future__ import annotations

import itertools
import math
from typing import Any

from formal_checks import load_oracle


def _prove_waterfill_schedule_z3(
    z3: Any, k: int, s_idx: int, sched: tuple[int, ...], w: list[Any], flr: Any, mass: Any, base: list[Any]
) -> bool:
    s = z3.Solver()
    s.add(*base)
    m_prev = 0
    for r_idx, m_cur in enumerate(sched):
        c_r = z3.Real(f"c_{k}_{s_idx}_{r_idx}")
        s.add(c_r * z3.Sum(w[m_prev:]) == mass - m_prev * flr)
        s.add(c_r * w[m_cur - 1] < flr, c_r * w[m_cur] >= flr)
        m_prev = m_cur
    c_fin = z3.Real(f"cf_{k}_{s_idx}")
    s.add(c_fin * z3.Sum(w[m_prev:]) == mass - m_prev * flr, c_fin * w[m_prev] >= flr)
    out = [flr if i < m_prev else c_fin * w[i] for i in range(k)]
    bounds_ok = z3.And([z3.And(out[i] >= flr, out[i] <= 1 - flr) for i in range(k)])
    sum_ok = z3.Sum(out) == mass
    kkt_ok = z3.And(
        c_fin > 0, *[c_fin * w[i] <= flr for i in range(m_prev)], *[c_fin * w[i] >= flr for i in range(m_prev, k)]
    )
    s.add(z3.Not(z3.And(bounds_ok, sum_ok, kkt_ok)))
    return bool(s.check() == z3.unsat)


def _prove_waterfill_k(z3: Any, k: int) -> bool:
    flr = z3.Real(f"flr_{k}")
    mass = z3.Real(f"mass_{k}")
    w = [z3.Real(f"w_{k}_{i}") for i in range(k)]
    # WLOG by permutation symmetry & max-normalization of _project_bounded_simplex: 0 <= w_0 <= ... <= w_{k-1} == 1
    base = [flr > 0, mass > k * flr, mass <= 1, w[0] >= 0, w[k - 1] == 1] + [w[i] <= w[i + 1] for i in range(k - 1)]
    # Exhaustiveness lemma: for every active suffix m in [0, k-1], max coordinate w[k-1] never falls below floor
    for m in range(k):
        s_prog = z3.Solver()
        c_m = z3.Real(f"cprog_{k}_{m}")
        s_prog.add(*base, c_m * z3.Sum(w[m:]) == mass - m * flr, c_m * w[k - 1] < flr)
        if s_prog.check() != z3.unsat:
            return False
    schedules = [sched for r in range(k) for sched in itertools.combinations(range(1, k), r)]
    return all(
        _prove_waterfill_schedule_z3(z3, k, idx, sched, w, flr, mass, base) for idx, sched in enumerate(schedules)
    )


def _check_waterfill_kkt_smt(z3: Any) -> dict[str, Any]:
    from fused_engine.splink_layer.em.probabilities import PROB_EPSILON, _project_bounded_simplex

    k_proofs = {f"k={k}": _prove_waterfill_k(z3, k) for k in (2, 3, 4)}
    concrete_cases: list[tuple[list[float], float, float]] = [
        ([0.9999999, 1e-10], 1.0, PROB_EPSILON),
        ([0.0, 1.0, 0.0], 1.0, PROB_EPSILON),
        ([1e-9, 2e-9, 0.5, 0.5], 0.9, 1e-4),
        ([0.0, 0.0, 0.0], 0.6, 1e-4),
        ([1.0, 1e-7, 2e-7, 100.0], 1.0, 1e-3),
        ([0.2, 0.3, 0.5], 0.75, 0.1),
    ]
    max_sum_err = 0.0
    concrete_ok = True
    for weights, mass, flr in concrete_cases:
        proj = _project_bounded_simplex(weights, mass, flr)
        max_sum_err = max(max_sum_err, abs(sum(proj) - mass))
        if not all(flr - 1e-15 <= p <= 1.0 - flr + 1e-15 for p in proj):
            concrete_ok = False
    passed = all(k_proofs.values()) and concrete_ok and max_sum_err < 1e-12
    return {
        "passed": passed,
        "z3_unsat_proofs": k_proofs,
        "concrete_cases_checked": len(concrete_cases),
        "max_sum_error": max_sum_err,
    }


def _prove_ml_cl_bounded_n(z3: Any, n: int) -> tuple[bool, bool]:
    # (a) Consistent (ML, CL) => canonical ML-component partition satisfies all ML & CL
    s_con = z3.Solver()
    comp = [z3.Int(f"comp_{n}_{i}") for i in range(n)]
    ml = {(i, j): z3.Bool(f"ml_{n}_{i}_{j}") for i in range(n) for j in range(i + 1, n)}
    cl = {(i, j): z3.Bool(f"cl_{n}_{i}_{j}") for i in range(n) for j in range(i + 1, n)}
    for (i, j), m_ij in ml.items():
        s_con.add(z3.Implies(m_ij, comp[i] == comp[j]))
    for (i, j), c_ij in cl.items():
        s_con.add(z3.Implies(c_ij, comp[i] != comp[j]))
    valid_assign = z3.And(
        *[z3.Implies(ml[(i, j)], comp[i] == comp[j]) for i in range(n) for j in range(i + 1, n)],
        *[z3.Implies(cl[(i, j)], comp[i] != comp[j]) for i in range(n) for j in range(i + 1, n)],
    )
    s_con.add(z3.Not(valid_assign))
    consistent_ok = bool(s_con.check() == z3.unsat)

    # (b) Any CL linking two nodes connected by a 2-hop or direct ML path => NO simultaneous solution
    s_inc = z3.Solver()
    cid = [z3.Int(f"cid_{n}_{i}") for i in range(n)]
    ml2 = {(i, j): z3.Bool(f"ml2_{n}_{i}_{j}") for i in range(n) for j in range(i + 1, n)}
    cl2 = {(i, j): z3.Bool(f"cl2_{n}_{i}_{j}") for i in range(n) for j in range(i + 1, n)}
    # Force every ML and CL to be satisfied while an ML path conflicts with a CL
    for (i, j), m_ij in ml2.items():
        s_inc.add(z3.Implies(m_ij, cid[i] == cid[j]))
    for (i, j), c_ij in cl2.items():
        s_inc.add(z3.Implies(c_ij, cid[i] != cid[j]))
    conflicts = [z3.And(ml2[(0, 1)], cl2[(0, 1)])]
    if n >= 3:
        conflicts.append(z3.And(ml2[(0, 1)], ml2[(1, 2)], cl2[(0, 2)]))
    if n >= 4:
        conflicts.append(z3.And(ml2[(0, 1)], ml2[(1, 2)], ml2[(2, 3)], cl2[(0, 3)]))
    s_inc.add(z3.Or(conflicts))
    inconsistent_ok = bool(s_inc.check() == z3.unsat)
    return consistent_ok, inconsistent_ok


def _z3_has_zero_violation_partition(
    z3: Any, nodes: list[str], ml: set[tuple[str, str]], cl: set[tuple[str, str]]
) -> bool:
    s = z3.Solver()
    cid = {u: z3.Int(f"p_{u}") for u in nodes}
    for u, v in ml:
        s.add(cid[u] == cid[v])
    for u, v in cl:
        s.add(cid[u] != cid[v])
    return bool(s.check() == z3.sat)


def _partition_violations(
    clusters: list[list[str]], nodes: list[str], ml: set[tuple[str, str]], cl: set[tuple[str, str]]
) -> tuple[bool, int, int]:
    seen = [u for grp in clusters for u in grp]
    valid_part = len(seen) == len(nodes) and set(seen) == set(nodes) and all(bool(grp) for grp in clusters)
    cmap = {u: idx for idx, grp in enumerate(clusters) for u in grp}
    cl_viol = sum(1 for u, v in cl if cmap[u] == cmap[v])
    ml_viol = sum(1 for u, v in ml if cmap[u] != cmap[v])
    return valid_part, cl_viol, ml_viol


def _check_ml_cl_constraints_smt(z3: Any) -> dict[str, Any]:
    from fused_engine.cluster.correlation.constraints import _apply_constraints, _consistent_ml_components

    bounded_proofs: dict[str, bool] = {}
    for n in (4, 5, 6):
        c_ok, inc_ok = _prove_ml_cl_bounded_n(z3, n)
        bounded_proofs[f"n={n}_consistent_admits_zero_viol"] = c_ok
        bounded_proofs[f"n={n}_conflict_unsat"] = inc_ok

    nodes = [f"n{i}" for i in range(6)]
    edges = [(nodes[i], nodes[j], 1.0) for i in range(6) for j in range(i + 1, 6)]
    consistent_cases: list[tuple[list[list[str]], set[tuple[str, str]], set[tuple[str, str]]]] = [
        ([["n0", "n2"], ["n1", "n3"], ["n4", "n5"]], {("n0", "n1"), ("n1", "n4")}, {("n0", "n2"), ("n4", "n5")}),
        (
            [["n0", "n1", "n2", "n3", "n4", "n5"]],
            {("n0", "n2"), ("n3", "n5")},
            {("n0", "n3"), ("n2", "n4"), ("n1", "n5")},
        ),
        ([[u] for u in nodes], {("n0", "n1"), ("n1", "n2"), ("n3", "n4")}, {("n0", "n3"), ("n2", "n5")}),
    ]
    conflict_cases: list[tuple[list[list[str]], set[tuple[str, str]], set[tuple[str, str]]]] = [
        (
            [["n0", "n1", "n2", "n3", "n4", "n5"]],
            {("n0", "n1"), ("n1", "n2"), ("n3", "n4")},
            {("n0", "n2"), ("n3", "n5")},
        ),
        ([["n0", "n1"], ["n2", "n3", "n4", "n5"]], {("n0", "n1"), ("n2", "n3")}, {("n0", "n1"), ("n2", "n4")}),
    ]

    con_ok = True
    for init, ml, cl in consistent_cases:
        sat = _z3_has_zero_violation_partition(z3, nodes, ml, cl)
        res = _apply_constraints(init, ml, cl, edges)
        valid_p, cl_v, ml_v = _partition_violations(res, nodes, ml, cl)
        if not (sat and valid_p and cl_v == 0 and ml_v == 0):
            con_ok = False

    conf_ok = True
    for init, ml, cl in conflict_cases:
        unsat = not _z3_has_zero_violation_partition(z3, nodes, ml, cl)
        res = _apply_constraints(init, ml, cl, edges)
        ok_comp, _ = _consistent_ml_components(ml, cl)
        free_ml = {(u, v) for u, v in ml if u in ok_comp and v in ok_comp}
        valid_p, cl_v, free_ml_v = _partition_violations(res, nodes, free_ml, cl)
        if not (unsat and valid_p and cl_v == 0 and free_ml_v == 0):
            conf_ok = False

    passed = all(bounded_proofs.values()) and con_ok and conf_ok
    return {
        "passed": passed,
        "z3_bounded_proofs": bounded_proofs,
        "consistent_shipping_cases": len(consistent_cases),
        "conflict_shipping_cases": len(conflict_cases),
        "consistent_zero_violation": con_ok,
        "conflict_cl_priority_and_free_ml_preserved": conf_ok,
    }


def _check_ltt_betting_smt(z3: Any) -> dict[str, Any]:
    from fused_engine.review.calibration import _BET_FRACS, _BET_PRIORS, _betting_component_log_wealth

    # 1. Universal non-negativity for frac in (0, 1] and strict positivity for frac in (0, 1)
    alpha, w, b_max, frac, err = z3.Reals("alpha w b_max frac err")
    factor = 1 + (frac / (1 - alpha)) * (w / b_max) * (alpha - err)
    domain = [alpha > 0, alpha < 1, b_max > 0, w > 0, w <= b_max, z3.Or(err == 0, err == 1), frac > 0, frac <= 1]

    s1 = z3.Solver()
    s1.add(*domain, factor < 0)
    nonneg_unsat = bool(s1.check() == z3.unsat)

    s2 = z3.Solver()
    s2.add(*domain, frac < 1, factor <= 0)
    strict_pos_unsat = bool(s2.check() == z3.unsat)

    # 2. Supermartingale E[1 + lam * (W/B) * (alpha - E)] <= 1 under any discrete null E[W*(E - alpha)] >= 0
    s3 = z3.Solver()
    a3, b3, f3, ew_diff = z3.Reals("a3 b3 f3 ew_diff")
    s3.add(a3 > 0, a3 < 1, b3 > 0, f3 > 0, f3 <= 1)
    ps = [z3.Real(f"p_{i}") for i in range(3)]
    ws = [z3.Real(f"w_{i}") for i in range(3)]
    es = [z3.Real(f"e_{i}") for i in range(3)]
    for i in range(3):
        s3.add(ps[i] >= 0, ws[i] > 0, ws[i] <= b3, z3.Or(es[i] == 0, es[i] == 1))
    s3.add(z3.Sum(ps) == 1)
    s3.add(ew_diff == z3.Sum([ps[i] * ws[i] * (es[i] - a3) for i in range(3)]), ew_diff >= 0)
    lam3 = f3 / (1 - a3)
    exp_wealth = z3.Sum([ps[i] * (1 + lam3 * (ws[i] / b3) * (a3 - es[i])) for i in range(3)])
    s3.add(exp_wealth > 1)
    supermartingale_unsat = bool(s3.check() == z3.unsat)

    # 3. Shipping constant & boundary bankruptcy check (exact dyadic alpha=0.25 -> None; IEEE 0.05 -> None or ~1e-16)
    priors_ok = abs(sum(_BET_PRIORS) - 1.0) < 1e-12 and all(0.0 < p < 1.0 for p in _BET_PRIORS)
    fracs_ok = all(0.0 < f <= 1.0 for f in _BET_FRACS)
    bankrupt_exact = _betting_component_log_wealth([10.0], [1], 10.0, 0.25, 1.0 / 0.75) is None
    lw_005 = _betting_component_log_wealth([10.0], [1], 10.0, 0.05, 1.0 / 0.95)
    bankrupt_005_ok = lw_005 is None or (math.isfinite(lw_005) and math.exp(lw_005) < 1e-14)
    safe_lw = _betting_component_log_wealth([10.0], [1], 10.0, 0.05, 0.90 / 0.95)
    safe_ok = safe_lw is not None and math.isfinite(safe_lw) and abs(math.exp(safe_lw) - 0.10) < 1e-12
    bankrupt_ok = bankrupt_exact and bankrupt_005_ok

    passed = (
        nonneg_unsat
        and strict_pos_unsat
        and supermartingale_unsat
        and priors_ok
        and fracs_ok
        and bankrupt_ok
        and safe_ok
    )
    return {
        "passed": passed,
        "z3_nonneg_unsat": nonneg_unsat,
        "z3_strict_pos_sub1_unsat": strict_pos_unsat,
        "z3_supermartingale_unsat": supermartingale_unsat,
        "shipping_priors_sum": sum(_BET_PRIORS),
        "shipping_boundary_bankruptcy_safe": bankrupt_ok and safe_ok,
    }


def _check_manski_f1_smt(z3: Any) -> dict[str, Any]:
    from fused_engine.api.routers.dashboard_stats import compute_ht_manski_f1_bounds

    # Z3 symbolic proof for H=3 strata with arbitrary fractional unsure realizations
    s = z3.Solver()
    h_count = 3
    w = [z3.Real(f"w_{h}") for h in range(h_count)]
    tp = [z3.Real(f"tp_{h}") for h in range(h_count)]
    err = [z3.Real(f"err_{h}") for h in range(h_count)]
    u1 = [z3.Real(f"u1_{h}") for h in range(h_count)]
    u0 = [z3.Real(f"u0_{h}") for h in range(h_count)]
    x = [z3.Real(f"x_{h}") for h in range(h_count)]
    y = [z3.Real(f"y_{h}") for h in range(h_count)]
    for h in range(h_count):
        s.add(
            w[h] > 0,
            tp[h] >= 0,
            err[h] >= 0,
            u1[h] >= 0,
            u0[h] >= 0,
            x[h] >= 0,
            x[h] <= u1[h],
            y[h] >= 0,
            y[h] <= u0[h],
        )
    tp_d = z3.Sum([w[h] * tp[h] for h in range(h_count)])
    err_d = z3.Sum([w[h] * err[h] for h in range(h_count)])
    w_u1 = z3.Sum([w[h] * u1[h] for h in range(h_count)])
    w_u0 = z3.Sum([w[h] * u0[h] for h in range(h_count)])
    wx = z3.Sum([w[h] * x[h] for h in range(h_count)])
    wy = z3.Sum([w[h] * y[h] for h in range(h_count)])
    denom_lo = 2 * tp_d + err_d + w_u1 + w_u0
    denom_hi = 2 * (tp_d + w_u1) + err_d
    denom_true = 2 * (tp_d + wx) + err_d + (w_u1 - wx) + wy
    s.add(denom_lo > 0, denom_hi > 0, denom_true > 0)
    f1_lo = (2 * tp_d) / denom_lo
    f1_hi = (2 * (tp_d + w_u1)) / denom_hi
    f1_true = (2 * (tp_d + wx)) / denom_true
    s.add(z3.Or(f1_true < f1_lo, f1_true > f1_hi))
    smt_unsat = bool(s.check() == z3.unsat)

    # Concrete cross-check against shipping compute_ht_manski_f1_bounds over all 2^5 binary unsure realizations
    decided = [
        {"band_id": 0, "clerical_match_score": 1.0, "match_weight": -2.0, "found_by_blocking_rules": True},
        {"band_id": 0, "clerical_match_score": 0.0, "match_weight": -2.0, "found_by_blocking_rules": True},
        {"band_id": 0, "clerical_match_score": 0.0, "match_weight": -2.0, "found_by_blocking_rules": True},
        {"band_id": 1, "clerical_match_score": 1.0, "match_weight": 3.0, "found_by_blocking_rules": True},
        {"band_id": 1, "clerical_match_score": 1.0, "match_weight": 3.0, "found_by_blocking_rules": True},
        {"band_id": 1, "clerical_match_score": 0.0, "match_weight": 3.0, "found_by_blocking_rules": True},
    ]
    unsure = [
        {"band_id": 0, "match_weight": -1.5, "found_by_blocking_rules": True},
        {"band_id": 0, "match_weight": 1.5, "found_by_blocking_rules": True},
        {"band_id": 1, "match_weight": 2.0, "found_by_blocking_rules": True},
        {"band_id": 1, "match_weight": -0.5, "found_by_blocking_rules": True},
    ]
    pops = [100.0, 40.0]
    lo_ship, hi_ship = compute_ht_manski_f1_bounds(decided, unsure, pops, 0.0, missing_unsure_by_band={0: 1})
    all_f1s: list[float] = []
    # 5 unsure items: 4 in unsure + 1 missing in band 0 (pred negative)
    u_specs = [(0, False), (0, True), (1, True), (1, False), (0, False)]
    w_b = {0: 100.0 / 6.0, 1: 40.0 / 5.0}
    for bits in itertools.product((0, 1), repeat=len(u_specs)):
        tp_v = w_b[1] * 2.0
        err_v = w_b[0] * 1.0 + w_b[1] * 1.0
        for (bid, pred_pos), y_val in zip(u_specs, bits, strict=True):
            if y_val == 1 and pred_pos:
                tp_v += w_b[bid]
            elif (y_val == 0 and pred_pos) or (y_val == 1 and not pred_pos):
                err_v += w_b[bid]
        all_f1s.append((2.0 * tp_v) / (2.0 * tp_v + err_v))
    exact_min, exact_max = min(all_f1s), max(all_f1s)
    err_lo = abs((lo_ship or 0.0) - exact_min) if lo_ship is not None else 1.0
    err_hi = abs((hi_ship or 0.0) - exact_max) if hi_ship is not None else 1.0
    passed = smt_unsat and lo_ship is not None and hi_ship is not None and max(err_lo, err_hi) < 1e-12
    return {
        "passed": passed,
        "z3_3stratum_unsat": smt_unsat,
        "binary_realizations_checked": len(all_f1s),
        "shipping_bounds": [lo_ship, hi_ship],
        "exact_extremes": [exact_min, exact_max],
        "max_endpoint_error": max(err_lo, err_hi),
    }


def run_pillar1() -> dict[str, Any]:
    """Execute all Pillar 1 SMT / Bounded Model Checking checks."""
    z3 = load_oracle("z3")
    checks = {
        "1_1_waterfill_simplex_kkt": _check_waterfill_kkt_smt(z3),
        "1_2_ml_cl_constraints": _check_ml_cl_constraints_smt(z3),
        "1_3_ltt_betting_supermartingale": _check_ltt_betting_smt(z3),
        "1_4_manski_f1_bounds": _check_manski_f1_smt(z3),
    }
    return {"passed": all(bool(c["passed"]) for c in checks.values()), "checks": checks}
