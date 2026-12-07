"""Pillar 4: Independent reference-library oracles (scipy, mpmath 50-digit, networkx)."""

from __future__ import annotations

import random
from typing import TYPE_CHECKING, Any

from formal_checks import load_oracle

if TYPE_CHECKING:
    from collections.abc import Sequence


def _check_betainc_and_ppf(mp: Any, sp_special: Any, sp_stats: Any) -> dict[str, Any]:
    from fused_engine.api.routers.dashboard_stats.survey_ci import _beta_ppf, _betainc

    cases = [
        (1e-3, 1e-3, 0.5),
        (1e-3, 10.0, 0.01),
        (0.5, 0.5, 0.3),
        (2.5, 7.5, 0.4),
        (10.0, 20.0, 0.4),
        (500.0, 700.0, 0.42),
        (1e4, 1e4, 0.501),
        (1e6, 1e6, 0.5005),
        (1e9, 1e9, 0.5 + 1e-5),
        (1e12, 1e12, 0.5 + 1e-6),
    ]
    max_err_mp = 0.0
    max_err_sp = 0.0
    for a, b, x in cases:
        got = _betainc(x, a, b)
        sp_ref = float(sp_special.betainc(a, b, x))
        max_err_sp = max(max_err_sp, abs(got - sp_ref))
        if max(a, b) <= 1000.0:
            mp_ref = float(mp.betainc(mp.mpf(a), mp.mpf(b), 0, mp.mpf(x), regularized=True))
            max_err_mp = max(max_err_mp, abs(got - mp_ref))

    ppf_cases = [(0.025, 0.5, 5.0), (0.975, 5.0, 0.5), (0.025, 12.0, 48.0), (0.975, 500.0, 500.0), (0.5, 1e5, 1e5)]
    max_ppf_err = 0.0
    for q, a, b in ppf_cases:
        got_x = _beta_ppf(q, a, b)
        ref_x = float(sp_stats.beta.ppf(q, a, b))
        max_ppf_err = max(max_ppf_err, abs(got_x - ref_x))

    passed = max_err_mp < 1e-11 and max_err_sp < 1e-9 and max_ppf_err < 1e-9
    return {
        "passed": passed,
        "betainc_cases": len(cases),
        "betainc_max_err_mpmath50": max_err_mp,
        "betainc_max_err_scipy": max_err_sp,
        "beta_ppf_max_err_scipy": max_ppf_err,
    }


def _mp_hypergeom_p0(mp: Any, n_pop: int, d_cnt: int, n_samp: int) -> Any:
    if d_cnt + n_samp > n_pop:
        return mp.mpf(0)
    log_p = (
        mp.loggamma(n_pop - d_cnt + 1)
        + mp.loggamma(n_pop - n_samp + 1)
        - mp.loggamma(n_pop + 1)
        - mp.loggamma(n_pop - d_cnt - n_samp + 1)
    )
    return mp.exp(log_p)


def _check_student_t_and_ws(mp: Any, sp_stats: Any) -> dict[str, Any]:
    from fused_engine.api.routers.dashboard_stats.survey_ci import _student_t_975 as survey_t975
    from fused_engine.api.routers.dashboard_stats.survey_ci import _wendell_schmee_zero_hit_upper_95
    from fused_engine.export.imputation import _T_CRIT_MAX
    from fused_engine.export.imputation import _student_t_975 as imp_t975

    max_survey_t_rel = 0.0
    for df_i in (1, 2, 5, 20, 100, 10_000, 1_000_000):
        got = survey_t975(df_i)
        ref = float(sp_stats.t.ppf(0.975, df_i))
        max_survey_t_rel = max(max_survey_t_rel, abs(got - ref) / ref)

    max_imp_t_rel = 0.0
    max_imp_tail_err = 0.0
    for df_f in (1e-2, 0.02, 0.05, 0.1, 0.5, 1.0, 2.5, 10.0, 100.0, 1e5):
        got = imp_t975(df_f)
        ref = float(sp_stats.t.ppf(0.975, df_f))
        max_imp_t_rel = max(max_imp_t_rel, abs(got - ref) / ref)
        if df_f <= 100.0:
            x_mp = mp.mpf(df_f) / (mp.mpf(df_f) + mp.mpf(got) ** 2)
            tail = float(mp.betainc(mp.mpf(df_f) / 2, mp.mpf("0.5"), 0, x_mp, regularized=True))
            max_imp_tail_err = max(max_imp_tail_err, abs(tail - 0.05))

    # df = 1e-3: true critical value ~ 10^1299 >> float64 max; verify mpmath confirms > _T_CRIT_MAX and shipping caps cleanly
    df_tiny = mp.mpf("1e-3")
    x_cap = df_tiny / (df_tiny + mp.mpf(_T_CRIT_MAX) ** 2)
    tail_at_cap = float(mp.betainc(df_tiny / 2, mp.mpf("0.5"), 0, x_cap, regularized=True))
    tiny_df_ok = imp_t975(1e-3) == _T_CRIT_MAX and tail_at_cap > 0.05

    ws_ok = True
    ws_cases = [(10, 3), (50, 10), (400, 10), (10_000, 50), (1_000_000, 3000), (10_000_000, 5000)]
    for n_pop, n_h in ws_cases:
        d_ws = round(_wendell_schmee_zero_hit_upper_95(float(n_pop), n_h))
        p_at = _mp_hypergeom_p0(mp, n_pop, d_ws, n_h)
        p_next = _mp_hypergeom_p0(mp, n_pop, d_ws + 1, n_h)
        if not (p_at >= mp.mpf("0.05") - mp.mpf("1e-12") and p_next < mp.mpf("0.05")):
            ws_ok = False
        if n_pop <= 10_000:
            sp_at = float(sp_stats.hypergeom.pmf(0, n_pop, d_ws, n_h))
            sp_next = float(sp_stats.hypergeom.pmf(0, n_pop, d_ws + 1, n_h))
            if not (sp_at >= 0.05 - 1e-12 and sp_next < 0.05):
                ws_ok = False

    passed = max_survey_t_rel < 1e-9 and max_imp_t_rel < 1e-10 and max_imp_tail_err < 1e-10 and tiny_df_ok and ws_ok
    return {
        "passed": passed,
        "survey_t975_max_rel_err": max_survey_t_rel,
        "imputation_t975_max_rel_err": max_imp_t_rel,
        "imputation_t975_mpmath_tail_err": max_imp_tail_err,
        "imputation_df_1e3_safe_cap_verified": tiny_df_ok,
        "wendell_schmee_exact_hypergeom_all_ok": ws_ok,
        "wendell_schmee_cases": len(ws_cases),
    }


def _check_calibration_oracles(mp: Any, sp_stats: Any, sp_opt: Any) -> dict[str, Any]:
    from fused_engine.review.calibration import _binom_cdf_le, _fit_l2_logistic, _logistic_nll

    binom_cases = [(0, 10, 0.05), (3, 50, 0.05), (15, 200, 0.1), (45, 1000, 0.05), (250, 1000, 0.25)]
    max_binom_sp = 0.0
    max_binom_mp = 0.0
    for k, n, a in binom_cases:
        got = _binom_cdf_le(k, n, a)
        max_binom_sp = max(max_binom_sp, abs(got - float(sp_stats.binom.cdf(k, n, a))))
        a_mp = mp.mpf(str(a))
        mp_sum = mp.fsum(mp.binomial(n, j) * (a_mp**j) * ((1 - a_mp) ** (n - j)) for j in range(k + 1))
        max_binom_mp = max(max_binom_mp, abs(got - float(mp_sum)))

    rng = random.Random(20260404)
    max_theta_err = 0.0
    max_nll_err = 0.0
    for d, l2 in ((2, 0.5), (3, 2.0), (4, 10.0)):
        xs = [[rng.gauss(0.0, 1.0) for _ in range(d)] for _ in range(60)]
        ys = [1 if (0.8 * row[0] - 0.5 * row[1] + rng.gauss(0.0, 0.7)) > 0.0 else 0 for row in xs]
        theta_ship = _fit_l2_logistic(xs, ys, l2)
        reg = [1e-6, *([l2] * d)]

        def _obj(
            th: Sequence[float], _xs: list[list[float]] = xs, _ys: list[int] = ys, _reg: list[float] = reg
        ) -> float:
            return _logistic_nll(_xs, _ys, [float(v) for v in th], _reg)

        res = sp_opt.minimize(_obj, [0.0] * (d + 1), method="BFGS", options={"gtol": 1e-10})
        theta_bfgs = [float(v) for v in res.x]
        max_theta_err = max(max_theta_err, max(abs(a - b) for a, b in zip(theta_ship, theta_bfgs, strict=True)))
        max_nll_err = max(max_nll_err, abs(_logistic_nll(xs, ys, theta_ship, reg) - float(res.fun)))

    passed = max_binom_sp < 1e-12 and max_binom_mp < 1e-12 and max_theta_err < 1e-5 and max_nll_err < 1e-9
    return {
        "passed": passed,
        "binom_cdf_max_err_scipy": max_binom_sp,
        "binom_cdf_max_err_mpmath50": max_binom_mp,
        "logistic_l2_max_theta_err_vs_bfgs": max_theta_err,
        "logistic_l2_max_nll_err_vs_bfgs": max_nll_err,
    }


def _nx_normalized_laplacian_fiedler(nx: Any, sp_linalg: Any, g_nx: Any) -> float:
    if g_nx.number_of_nodes() < 2 or not nx.is_connected(g_nx):
        return 0.0
    lap = nx.normalized_laplacian_matrix(g_nx, nodelist=sorted(g_nx.nodes())).toarray()
    eigs = sp_linalg.eigh(lap, eigvals_only=True)
    return float(eigs[1])


def _check_topology_oracles(nx: Any, sp_linalg: Any) -> dict[str, Any]:
    import igraph as ig  # type: ignore[import-untyped]

    from fused_engine.cluster.correlation.topology import (
        _normalized_laplacian_fiedler,
        compute_edge_trussness,
        compute_maxst_bottleneck_confidence,
    )

    graphs = [
        nx.barbell_graph(5, 2),
        nx.cycle_graph(12),
        nx.petersen_graph(),
        nx.ladder_graph(6),
        nx.complete_graph(8),
        nx.erdos_renyi_graph(25, 0.3, seed=42),
    ]
    rng = random.Random(20260405)
    max_fiedler_err = 0.0
    max_mst_err = 0.0
    truss_all_exact = True

    for raw_g in graphs:
        g_nx = nx.convert_node_labels_to_integers(raw_g, ordering="sorted")
        n = int(g_nx.number_of_nodes())
        edges = sorted((min(u, v), max(u, v)) for u, v in g_nx.edges())
        g_ig = ig.Graph(n=n, edges=edges, directed=False)

        f_ship = _normalized_laplacian_fiedler(g_ig, seed=42)
        f_ref = _nx_normalized_laplacian_fiedler(nx, sp_linalg, g_nx)
        max_fiedler_err = max(max_fiedler_err, abs(f_ship - f_ref))

        tr_ship = compute_edge_trussness(edges, n)
        max_k = max(tr_ship.values(), default=2)
        for k_val in range(2, max_k + 2):
            ship_set = {e for e, tv in tr_ship.items() if tv >= k_val}
            nx_set = {(min(u, v), max(u, v)) for u, v in nx.k_truss(g_nx, k_val).edges()}
            if ship_set != nx_set:
                truss_all_exact = False

        probs = [round(rng.uniform(0.1, 0.99), 6) for _ in edges]
        for (u, v), pr in zip(edges, probs, strict=True):
            g_nx[u][v]["prob"] = pr
        mst_ship = compute_maxst_bottleneck_confidence(g_ig, probs)
        if n <= 1:
            mst_ref = 1.0
        elif not edges or not nx.is_connected(g_nx):
            mst_ref = 0.0
        else:
            t_max = nx.maximum_spanning_tree(g_nx, weight="prob")
            mst_ref = min(float(d["prob"]) for _, _, d in t_max.edges(data=True))
        max_mst_err = max(max_mst_err, abs(mst_ship - mst_ref))

    passed = max_fiedler_err < 1e-8 and truss_all_exact and max_mst_err < 1e-12
    return {
        "passed": passed,
        "graphs_checked": len(graphs),
        "lanczos_fiedler_max_err_vs_eigh": max_fiedler_err,
        "ktruss_exact_match_all_k": truss_all_exact,
        "maxst_bottleneck_max_err_vs_nx": max_mst_err,
    }


def _check_hungarian_oracle(sp_opt: Any) -> dict[str, Any]:
    from fused_engine.cluster.incremental_drift import match_cluster_ids_hungarian

    rng = random.Random(20260406)
    max_ov_diff = 0.0
    valid_all = True
    n_cases = 8
    for case_i in range(n_cases):
        n_items = 25 + 5 * case_i
        old_clusters: dict[str, set[str]] = {}
        new_clusters: list[set[str]] = [set() for _ in range(7 + (case_i % 4))]
        for item in range(n_items):
            old_k = f"old_{rng.randrange(6 + (case_i % 3))}"
            old_clusters.setdefault(old_k, set()).add(f"r{item}")
            new_clusters[rng.randrange(len(new_clusters))].add(f"r{item}")
        new_clusters = [c for c in new_clusters if c]
        matched = match_cluster_ids_hungarian(old_clusters, new_clusters)
        used = [m for m in matched if m is not None]
        if len(used) != len(set(used)):
            valid_all = False
        ship_ov = 0
        for new_c, oid in zip(new_clusters, matched, strict=True):
            if oid is not None:
                ov = len(old_clusters[oid] & new_c)
                if ov <= 0:
                    valid_all = False
                ship_ov += ov
        old_ids = sorted(old_clusters)
        cost = [[-float(len(old_clusters[oid] & nc)) for nc in new_clusters] for oid in old_ids]
        r_ind, c_ind = sp_opt.linear_sum_assignment(cost)
        ref_ov = sum(int(-cost[r][c]) for r, c in zip(r_ind, c_ind, strict=True) if -cost[r][c] > 0)
        max_ov_diff = max(max_ov_diff, abs(ship_ov - ref_ov))

    return {
        "passed": valid_all and max_ov_diff == 0.0,
        "cases_checked": n_cases,
        "max_overlap_diff_vs_scipy_lsa": max_ov_diff,
    }


def _eval_sbl_nx_case(con: Any, nx: Any, rng: random.Random, n_l: int, n_r: int, tau: float) -> tuple[bool, float]:
    from fused_engine.splink_layer.cluster.sbl import cluster_single_best_links_standalone

    edges = [
        (f"l{i}", f"r{j}", round(rng.uniform(-3.0, 8.0), 4))
        for i in range(n_l)
        for j in range(n_r)
        if rng.random() < 0.25
    ]
    con.execute("CREATE OR REPLACE TABLE sbl_n (unique_id VARCHAR, source_dataset VARCHAR)")
    con.executemany(
        "INSERT INTO sbl_n VALUES (?, ?)",
        [(f"l{i}", "src_a") for i in range(n_l)] + [(f"r{j}", "src_b") for j in range(n_r)],
    )
    con.execute(
        "CREATE OR REPLACE TABLE sbl_e (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE)"
    )
    con.executemany("INSERT INTO sbl_e VALUES (?, 'src_a', ?, 'src_b', ?)", edges)
    cluster_single_best_links_standalone(
        con, "sbl_n", "sbl_e", "sbl_o", ties_method="lowest_id", threshold_match_weight=tau
    )
    by_c: dict[str, list[tuple[str, str]]] = {}
    for cid, uid, src in con.execute("SELECT cluster_id, unique_id, source_dataset FROM sbl_o").fetchall():
        by_c.setdefault(str(cid), []).append((str(uid), str(src)))
    emap = {(u, v): w for u, v, w in edges}
    ship_w = 0.0
    valid = True
    for grp in by_c.values():
        if len(grp) == 2 and grp[0][1] != grp[1][1]:
            lu = grp[0][0] if grp[0][1] == "src_a" else grp[1][0]
            ru = grp[1][0] if grp[0][1] == "src_a" else grp[0][0]
            wv = emap[(lu, ru)]
            valid = valid and (wv >= tau)
            ship_w += max(wv - tau, 0.0) + 1e-6
        elif len(grp) > 2:
            valid = False
    g_nx = nx.Graph()
    for u, v, w in edges:
        if w >= tau:
            g_nx.add_edge(f"a:{u}", f"b:{v}", weight=max(w - tau, 0.0) + 1e-6)
    m_nx = nx.max_weight_matching(g_nx, maxcardinality=False)
    ref_w = sum(float(g_nx[u][v]["weight"]) for u, v in m_nx)
    return valid, abs(ship_w - ref_w)


def _check_sbl_nx_oracle(nx: Any) -> dict[str, Any]:
    import duckdb

    rng = random.Random(20260407)
    con = duckdb.connect(":memory:")
    max_err = 0.0
    all_ok = True
    taus = (-1.5, 0.0, 2.0, 4.0, 1.0)
    try:
        for case_i, tau in enumerate(taus):
            ok, err = _eval_sbl_nx_case(con, nx, rng, 12 + case_i, 12 + case_i, tau)
            all_ok = all_ok and ok
            max_err = max(max_err, err)
    finally:
        con.close()

    return {"passed": all_ok and max_err < 1e-9, "cases_checked": len(taus), "max_weight_diff_vs_nx": max_err}


def _reference_bcubed_on2(pred_map: dict[str, str], truth_map: dict[str, str]) -> tuple[float, float, float]:
    items = sorted(truth_map)
    n = len(items)
    if n == 0:
        return 0.0, 0.0, 0.0
    p_sum = r_sum = 0.0
    for i in items:
        same_p = [j for j in items if pred_map[j] == pred_map[i]]
        same_t = [j for j in items if truth_map[j] == truth_map[i]]
        correct_p = sum(1 for j in same_p if truth_map[j] == truth_map[i])
        correct_t = sum(1 for j in same_t if pred_map[j] == pred_map[i])
        p_sum += correct_p / len(same_p)
        r_sum += correct_t / len(same_t)
    b3_p, b3_r = p_sum / n, r_sum / n
    b3_f1 = (2.0 * b3_p * b3_r / (b3_p + b3_r)) if (b3_p + b3_r) > 0.0 else 0.0
    return b3_p, b3_r, b3_f1


def _check_bcubed_oracle() -> dict[str, Any]:
    import duckdb

    from fused_engine.cluster.metrics.accuracy import compute_bcubed_metrics

    con = duckdb.connect(":memory:")
    max_err = 0.0
    cases_checked = 0
    try:
        # Case 1: single-source with NULL truth singletons and missing pred singletons
        truth_rows = [
            ("u0", "t0"),
            ("u1", "t0"),
            ("u2", "t0"),
            ("u3", "t1"),
            ("u4", "t1"),
            ("u5", None),
            ("u6", None),
            ("u7", "t2"),
        ]
        pred_rows = [("u0", "p0"), ("u1", "p0"), ("u3", "p0"), ("u2", "p1"), ("u4", "p1"), ("u5", "p2"), ("u6", "p2")]
        con.execute("CREATE OR REPLACE TABLE t_b3 (unique_id VARCHAR, cluster VARCHAR)")
        con.executemany("INSERT INTO t_b3 VALUES (?, ?)", truth_rows)
        con.execute("CREATE OR REPLACE TABLE c_b3 (unique_id VARCHAR, cluster_id VARCHAR)")
        con.executemany("INSERT INTO c_b3 VALUES (?, ?)", pred_rows)
        got = compute_bcubed_metrics(con, "c_b3", "t_b3")
        t_map = {u: (f"T:{c}" if c is not None else f"TSING:{u}") for u, c in truth_rows}
        p_raw = dict(pred_rows)
        p_map = {u: (f"P:{p_raw[u]}" if u in p_raw else f"PSING:{u}") for u, _ in truth_rows}
        rp, rr, rf = _reference_bcubed_on2(p_map, t_map)
        max_err = max(max_err, abs(got["b3_precision"] - rp), abs(got["b3_recall"] - rr), abs(got["b3_f1"] - rf))
        cases_checked += 1

        # Case 2: multi-source 30-record random clustering
        rng = random.Random(20260408)
        ms_t = [
            (f"id{i}", "s1" if i < 15 else "s2", f"ent_{rng.randrange(8)}" if rng.random() > 0.15 else None)
            for i in range(30)
        ]
        ms_c = [(f"id{i}", "s1" if i < 15 else "s2", f"cl_{rng.randrange(9)}") for i in range(28)]
        con.execute("CREATE OR REPLACE TABLE t_ms (unique_id VARCHAR, source_dataset VARCHAR, cluster VARCHAR)")
        con.executemany("INSERT INTO t_ms VALUES (?, ?, ?)", ms_t)
        con.execute("CREATE OR REPLACE TABLE c_ms (unique_id VARCHAR, source_dataset VARCHAR, cluster_id VARCHAR)")
        con.executemany("INSERT INTO c_ms VALUES (?, ?, ?)", ms_c)
        got2 = compute_bcubed_metrics(con, "c_ms", "t_ms")
        t_map2 = {f"{s}:{u}": (f"T:{c}" if c is not None else f"TSING:{s}:{u}") for u, s, c in ms_t}
        p_raw2 = {f"{s}:{u}": c for u, s, c in ms_c}
        p_map2 = {k: (f"P:{p_raw2[k]}" if k in p_raw2 else f"PSING:{k}") for k in t_map2}
        rp2, rr2, rf2 = _reference_bcubed_on2(p_map2, t_map2)
        max_err = max(max_err, abs(got2["b3_precision"] - rp2), abs(got2["b3_recall"] - rr2), abs(got2["b3_f1"] - rf2))
        cases_checked += 1
    finally:
        con.close()

    return {"passed": max_err < 1e-5, "cases_checked": cases_checked, "max_bcubed_err_vs_on2_reference": max_err}


def run_pillar4() -> dict[str, Any]:
    """Execute all Pillar 4 independent reference-library oracle checks."""
    mp = load_oracle("mpmath")
    mp.mp.dps = 50
    sp_special = load_oracle("scipy.special")
    sp_stats = load_oracle("scipy.stats")
    sp_opt = load_oracle("scipy.optimize")
    sp_linalg = load_oracle("scipy.linalg")
    nx = load_oracle("networkx")

    checks = {
        "4_1a_betainc_and_ppf_mpmath50_scipy": _check_betainc_and_ppf(mp, sp_special, sp_stats),
        "4_1b_student_t_and_wendell_schmee": _check_student_t_and_ws(mp, sp_stats),
        "4_1c_calibration_binom_and_logistic": _check_calibration_oracles(mp, sp_stats, sp_opt),
        "4_2a_topology_fiedler_ktruss_maxst": _check_topology_oracles(nx, sp_linalg),
        "4_2b_hungarian_vs_linear_sum_assignment": _check_hungarian_oracle(sp_opt),
        "4_2c_sbl_vs_nx_max_weight_matching": _check_sbl_nx_oracle(nx),
        "4_2d_duckdb_bcubed_vs_on2_reference": _check_bcubed_oracle(),
    }
    return {"passed": all(bool(c["passed"]) for c in checks.values()), "checks": checks}
