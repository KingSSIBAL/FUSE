"""Pillar 1: SMT / Bounded Model Checking via z3-solver against shipping FUSE functions."""

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING, Any

from formal_checks import load_oracle

if TYPE_CHECKING:
    from collections.abc import Sequence


def _prove_unsat_nonvacuous(z3: Any, premises: Sequence[Any], negated_goal: Any) -> tuple[bool, bool]:
    """Verify premises are satisfiable (anti-vacuity) before proving premises & negated_goal is UNSAT."""
    # Use two fresh non-incremental solvers so Z3 keeps its fast one-shot qfnra-nlsat tactic enabled.
    s_sat = z3.Solver()
    s_sat.add(*premises)
    if s_sat.check() != z3.sat:
        return False, False
    s_unsat = z3.Solver()
    s_unsat.add(*premises, negated_goal)
    return True, bool(s_unsat.check() == z3.unsat)


def _prove_waterfill_schedule_z3(
    z3: Any, k: int, s_idx: int, sched: tuple[int, ...], w: list[Any], flr: Any, mass: Any, base: list[Any]
) -> tuple[bool, bool]:
    premises = list(base)
    m_prev = 0
    for r_idx, m_cur in enumerate(sched):
        c_r = z3.Real(f"c_{k}_{s_idx}_{r_idx}")
        premises.extend(
            [c_r * z3.Sum(w[m_prev:]) == mass - m_prev * flr, c_r * w[m_cur - 1] < flr, c_r * w[m_cur] >= flr]
        )
        m_prev = m_cur
    c_fin = z3.Real(f"cf_{k}_{s_idx}")
    premises.extend([c_fin * z3.Sum(w[m_prev:]) == mass - m_prev * flr, c_fin * w[m_prev] >= flr])
    out = [flr if i < m_prev else c_fin * w[i] for i in range(k)]
    bounds_ok = z3.And([z3.And(out[i] >= flr, out[i] <= 1 - flr) for i in range(k)])
    sum_ok = z3.Sum(out) == mass
    kkt_ok = z3.And(
        c_fin > 0, *[c_fin * w[i] <= flr for i in range(m_prev)], *[c_fin * w[i] >= flr for i in range(m_prev, k)]
    )
    return _prove_unsat_nonvacuous(z3, premises, z3.Not(z3.And(bounds_ok, sum_ok, kkt_ok)))


def _prove_waterfill_k(z3: Any, k: int) -> tuple[bool, bool]:
    flr = z3.Real(f"flr_{k}")
    mass = z3.Real(f"mass_{k}")
    w = [z3.Real(f"w_{k}_{i}") for i in range(k)]
    # WLOG by permutation symmetry & max-normalization of _project_bounded_simplex: 0 <= w_0 <= ... <= w_{k-1} == 1
    base = [flr > 0, mass > k * flr, mass <= 1, w[0] >= 0, w[k - 1] == 1] + [w[i] <= w[i + 1] for i in range(k - 1)]
    all_sat = True
    # Exhaustiveness lemma: for every active suffix m in [0, k-1], max coordinate w[k-1] never falls below floor
    for m in range(k):
        c_m = z3.Real(f"cprog_{k}_{m}")
        sat_ok, unsat_ok = _prove_unsat_nonvacuous(
            z3, [*base, c_m * z3.Sum(w[m:]) == mass - m * flr], c_m * w[k - 1] < flr
        )
        all_sat = all_sat and sat_ok
        if not (sat_ok and unsat_ok):
            return all_sat, False
    schedules = [sched for r in range(k) for sched in itertools.combinations(range(1, k), r)]
    for idx, sched in enumerate(schedules):
        sat_ok, unsat_ok = _prove_waterfill_schedule_z3(z3, k, idx, sched, w, flr, mass, base)
        all_sat = all_sat and sat_ok
        if not (sat_ok and unsat_ok):
            return all_sat, False
    return all_sat, True


def _check_waterfill_kkt_smt(z3: Any) -> dict[str, Any]:
    from fused_engine.splink_layer.em.probabilities import PROB_EPSILON, _project_bounded_simplex

    k_proofs: dict[str, bool] = {}
    k_sat: dict[str, bool] = {}
    for k in (2, 3, 4):
        sat_ok, unsat_ok = _prove_waterfill_k(z3, k)
        k_sat[f"k={k}"] = sat_ok
        k_proofs[f"k={k}"] = sat_ok and unsat_ok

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
    premises_sat = all(k_sat.values())
    passed = premises_sat and all(k_proofs.values()) and concrete_ok and max_sum_err < 1e-12
    return {
        "passed": passed,
        "premises_sat": premises_sat,
        "z3_unsat_proofs": k_proofs,
        "concrete_cases_checked": len(concrete_cases),
        "max_sum_error": max_sum_err,
    }


def _ml_reachability_matrix(z3: Any, n: int, ml: dict[tuple[int, int], Any]) -> tuple[list[list[Any]], list[Any]]:
    defs: list[Any] = []
    cur: list[list[Any]] = [
        [z3.BoolVal(True) if i == j else ml[(min(i, j), max(i, j))] for j in range(n)] for i in range(n)
    ]
    # 3 iterated squarings with auxiliary Bool vars compute exact transitive closure for n <= 8 without AST blowup
    for step in range(3):
        nxt = [[z3.Bool(f"r_{n}_{step}_{i}_{j}") for j in range(n)] for i in range(n)]
        for i in range(n):
            for j in range(n):
                defs.append(nxt[i][j] == z3.Or(cur[i][j], *[z3.And(cur[i][m], cur[m][j]) for m in range(n)]))
        cur = nxt
    return cur, defs


def _prove_ml_cl_bounded_n(z3: Any, n: int) -> tuple[bool, bool, bool, bool]:
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    ml = {p: z3.Bool(f"ml_{n}_{p[0]}_{p[1]}") for p in pairs}
    cl = {p: z3.Bool(f"cl_{n}_{p[0]}_{p[1]}") for p in pairs}
    reach, reach_defs = _ml_reachability_matrix(z3, n, ml)
    ml_cl_consistent = z3.And(*[z3.Not(z3.And(reach[i][j], cl[(i, j)])) for i, j in pairs])

    # (a) Canonical ML-component ID canon[i] = min{k : reach[i][k]} satisfies all ML & CL when consistent
    canon: list[Any] = []
    for i in range(n):
        expr: Any = z3.IntVal(i)
        for k in range(n - 1, -1, -1):
            expr = z3.If(reach[i][k], z3.IntVal(k), expr)
        canon.append(expr)
    prem_con = [*reach_defs, ml_cl_consistent, z3.Or(*ml.values()), z3.Or(*cl.values())]
    valid_canon = z3.And(
        *[z3.Implies(ml[(i, j)], canon[i] == canon[j]) for i, j in pairs],
        *[z3.Implies(cl[(i, j)], canon[i] != canon[j]) for i, j in pairs],
    )
    con_sat, con_unsat = _prove_unsat_nonvacuous(z3, prem_con, z3.Not(valid_canon))

    # (b) Whenever Not(ml_cl_consistent) holds anywhere on the n-vertex graph, NO partition cid satisfies all ML & CL
    cid = [z3.Int(f"cid_{n}_{i}") for i in range(n)]
    valid_cid = z3.And(
        *[z3.Implies(ml[(i, j)], cid[i] == cid[j]) for i, j in pairs],
        *[z3.Implies(cl[(i, j)], cid[i] != cid[j]) for i, j in pairs],
    )
    inc_sat, inc_unsat = _prove_unsat_nonvacuous(z3, [*reach_defs, z3.Not(ml_cl_consistent)], valid_cid)
    return con_sat, con_unsat, inc_sat, inc_unsat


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
    premises_sat = True
    for n in (4, 5, 6):
        c_sat, c_unsat, i_sat, i_unsat = _prove_ml_cl_bounded_n(z3, n)
        premises_sat = premises_sat and c_sat and i_sat
        bounded_proofs[f"n={n}_consistent_admits_zero_viol"] = c_sat and c_unsat
        bounded_proofs[f"n={n}_conflict_unsat"] = i_sat and i_unsat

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
        # Atomic consistent ML {n2, n3} shares initial mega-cluster with CL-violating pair (n0, n1) & conflict (n0,n4,n5)
        (
            [["n0", "n1", "n2", "n3", "n4", "n5"]],
            {("n2", "n3"), ("n0", "n4"), ("n4", "n5")},
            {("n0", "n1"), ("n0", "n5")},
        ),
    ]

    con_ok = all(
        _z3_has_zero_violation_partition(z3, nodes, ml, cl)
        and _partition_violations(_apply_constraints(init, ml, cl, edges), nodes, ml, cl) == (True, 0, 0)
        for init, ml, cl in consistent_cases
    )
    conf_ok = True
    for init, ml, cl in conflict_cases:
        unsat = not _z3_has_zero_violation_partition(z3, nodes, ml, cl)
        res = _apply_constraints(init, ml, cl, edges)
        ok_comp, _ = _consistent_ml_components(ml, cl)
        free_ml = {(u, v) for u, v in ml if u in ok_comp and v in ok_comp}
        if not (unsat and _partition_violations(res, nodes, free_ml, cl) == (True, 0, 0)):
            conf_ok = False

    passed = premises_sat and all(bounded_proofs.values()) and con_ok and conf_ok
    return {
        "passed": passed,
        "premises_sat": premises_sat,
        "z3_bounded_proofs": bounded_proofs,
        "consistent_shipping_cases": len(consistent_cases),
        "conflict_shipping_cases": len(conflict_cases),
        "consistent_zero_violation": con_ok,
        "conflict_cl_priority_and_free_ml_preserved": conf_ok,
    }


def _check_ltt_betting_smt(z3: Any) -> dict[str, Any]:
    from fused_engine.review.calibration import _BET_FRACS, _BET_PRIORS, _betting_component_log_wealth

    alpha, w, b_max, frac, err = z3.Reals("alpha w b_max frac err")
    factor = 1 + (frac / (1 - alpha)) * (w / b_max) * (alpha - err)
    domain = [alpha > 0, alpha < 1, b_max > 0, w > 0, w <= b_max, z3.Or(err == 0, err == 1), frac > 0, frac <= 1]

    s1_sat, nonneg_unsat = _prove_unsat_nonvacuous(z3, domain, factor < 0)
    s2_sat, strict_pos_unsat = _prove_unsat_nonvacuous(z3, [*domain, frac < 1], factor <= 0)

    a3, b3, f3, ew_diff = z3.Reals("a3 b3 f3 ew_diff")
    ps = [z3.Real(f"p_{i}") for i in range(3)]
    ws = [z3.Real(f"w_{i}") for i in range(3)]
    es = [z3.Real(f"e_{i}") for i in range(3)]
    prem_s3: list[Any] = [a3 > 0, a3 < 1, b3 > 0, f3 > 0, f3 <= 1, z3.Sum(ps) == 1]
    for i in range(3):
        prem_s3.extend([ps[i] >= 0, ws[i] > 0, ws[i] <= b3, z3.Or(es[i] == 0, es[i] == 1)])
    prem_s3.extend([ew_diff == z3.Sum([ps[i] * ws[i] * (es[i] - a3) for i in range(3)]), ew_diff >= 0])
    lam3 = f3 / (1 - a3)
    exp_wealth = z3.Sum([ps[i] * (1 + lam3 * (ws[i] / b3) * (a3 - es[i])) for i in range(3)])
    s3_sat, supermartingale_unsat = _prove_unsat_nonvacuous(z3, prem_s3, exp_wealth > 1)

    priors_ok = abs(sum(_BET_PRIORS) - 1.0) < 1e-12 and all(0.0 < p < 1.0 for p in _BET_PRIORS)
    fracs_ok = all(0.0 < f <= 1.0 for f in _BET_FRACS)
    bankrupt_exact = _betting_component_log_wealth([10.0], [1], 10.0, 0.25, 1.0 / 0.75) is None
    lw_005 = _betting_component_log_wealth([10.0], [1], 10.0, 0.05, 1.0 / 0.95)
    bankrupt_005_ok = lw_005 is None or (math.isfinite(lw_005) and math.exp(lw_005) < 1e-14)
    safe_lw = _betting_component_log_wealth([10.0], [1], 10.0, 0.05, 0.90 / 0.95)
    safe_ok = safe_lw is not None and math.isfinite(safe_lw) and abs(math.exp(safe_lw) - 0.10) < 1e-12
    premises_sat = s1_sat and s2_sat and s3_sat
    passed = (
        premises_sat
        and nonneg_unsat
        and strict_pos_unsat
        and supermartingale_unsat
        and priors_ok
        and fracs_ok
        and bankrupt_exact
        and bankrupt_005_ok
        and safe_ok
    )
    return {
        "passed": passed,
        "premises_sat": premises_sat,
        "z3_nonneg_unsat": nonneg_unsat,
        "z3_strict_pos_sub1_unsat": strict_pos_unsat,
        "z3_supermartingale_unsat": supermartingale_unsat,
        "shipping_priors_sum": sum(_BET_PRIORS),
        "shipping_boundary_bankruptcy_safe": bankrupt_exact and bankrupt_005_ok and safe_ok,
    }


def _check_manski_f1_smt(z3: Any) -> dict[str, Any]:
    from fused_engine.api.routers.dashboard_stats import compute_ht_manski_f1_bounds

    h_count = 3
    w = [z3.Real(f"w_{h}") for h in range(h_count)]
    tp = [z3.Real(f"tp_{h}") for h in range(h_count)]
    err = [z3.Real(f"err_{h}") for h in range(h_count)]
    u1 = [z3.Real(f"u1_{h}") for h in range(h_count)]
    u0 = [z3.Real(f"u0_{h}") for h in range(h_count)]
    x = [z3.Real(f"x_{h}") for h in range(h_count)]
    y = [z3.Real(f"y_{h}") for h in range(h_count)]
    premises: list[Any] = []
    for h in range(h_count):
        premises.extend(
            [
                w[h] > 0,
                tp[h] >= 0,
                err[h] >= 0,
                u1[h] >= 0,
                u0[h] >= 0,
                x[h] >= 0,
                x[h] <= u1[h],
                y[h] >= 0,
                y[h] <= u0[h],
            ]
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
    premises.extend([denom_lo > 0, denom_hi > 0, denom_true > 0])
    f1_lo = (2 * tp_d) / denom_lo
    f1_hi = (2 * (tp_d + w_u1)) / denom_hi
    f1_true = (2 * (tp_d + wx)) / denom_true
    premises_sat, smt_unsat = _prove_unsat_nonvacuous(z3, premises, z3.Or(f1_true < f1_lo, f1_true > f1_hi))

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
    lo_ship, hi_ship = compute_ht_manski_f1_bounds(decided, unsure, [100.0, 40.0], 0.0, missing_unsure_by_band={0: 1})
    all_f1s: list[float] = []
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
    passed = premises_sat and smt_unsat and lo_ship is not None and hi_ship is not None and max(err_lo, err_hi) < 1e-12
    return {
        "passed": passed,
        "premises_sat": premises_sat,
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
