"""Unit and Hypothesis property tests for survey CI math (PR43-02, PR43-15, PR43-53, PR43-130)."""

from __future__ import annotations

import math
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fused_engine.api.routers import dashboard_stats as ds
from fused_engine.api.routers.dashboard_stats import (
    compute_ht_f1_ci95_bounds,
    compute_ht_manski_f1_bounds,
    compute_ht_precision_recall_ci95,
    ht_linearized_f1_variance,
)
from fused_engine.api.routers.dashboard_stats import survey_ci as sci
from fused_engine.api.routers.dashboard_stats.survey_ci import wendell_schmee_joint_upper
from tests.conftest import capped_examples


def _rows(band: int, tp: int, fp: int, fn: int, tn: int) -> list[dict[str, Any]]:
    return (
        [{"band_id": band, "clerical_match_score": 1.0, "match_weight": 2.0, "found_by_blocking_rules": True}] * tp
        + [{"band_id": band, "clerical_match_score": 0.0, "match_weight": 2.0, "found_by_blocking_rules": True}] * fp
        + [{"band_id": band, "clerical_match_score": 1.0, "match_weight": -2.0, "found_by_blocking_rules": True}] * fn
        + [{"band_id": band, "clerical_match_score": 0.0, "match_weight": -2.0, "found_by_blocking_rules": True}] * tn
    )


def test_pr43_02_nan_scores_not_misclassified_as_negative_in_ht_and_manski() -> None:
    """PR43-02: NaN clerical_match_score or match_weight must never be silently counted as negative."""
    clean = _rows(0, 4, 0, 0, 0)
    with_nan_sc = [
        *clean,
        {"band_id": 0, "clerical_match_score": float("nan"), "match_weight": 2.0, "found_by_blocking_rules": True},
    ]
    with_nan_mw = [
        *clean,
        {"band_id": 0, "clerical_match_score": 1.0, "match_weight": float("nan"), "found_by_blocking_rules": True},
    ]

    assert compute_ht_f1_ci95_bounds(with_nan_sc, [4.0], 0.0) == compute_ht_f1_ci95_bounds(clean, [4.0], 0.0)
    assert compute_ht_f1_ci95_bounds(with_nan_mw, [4.0], 0.0) == compute_ht_f1_ci95_bounds(clean, [4.0], 0.0)
    assert compute_ht_precision_recall_ci95(with_nan_sc, [4.0], 0.0) == compute_ht_precision_recall_ci95(
        clean, [4.0], 0.0
    )
    assert compute_ht_precision_recall_ci95(with_nan_mw, [4.0], 0.0) == compute_ht_precision_recall_ci95(
        clean, [4.0], 0.0
    )

    # Manski bounds must not misclassify NaN match_weight unsure rows as predicted-negative
    unsure_clean = [{"band_id": 0, "match_weight": 2.0, "found_by_blocking_rules": True}]
    unsure_with_nan = [*unsure_clean, {"band_id": 0, "match_weight": float("nan"), "found_by_blocking_rules": True}]
    m_clean = compute_ht_manski_f1_bounds(clean, unsure_clean, [10.0], 0.0)
    m_nan = compute_ht_manski_f1_bounds(clean, unsure_with_nan, [10.0], 0.0)
    assert m_nan == m_clean


def test_pr43_15_joint_wendell_schmee_alpha_and_no_tn_to_fp_spill() -> None:
    """PR43-15: Joint multi-stratum WS bound (57 vs 168), consistent alpha/2=0.025, and zero TN->FP spill."""
    # (a) L=3 identical strata (N=1000, n=50): joint WS at alpha=0.05 is 57 (not 3*56=168)
    joint_3 = wendell_schmee_joint_upper([(1000.0, 50), (1000.0, 50), (1000.0, 50)], alpha=0.05)
    assert joint_3 == pytest.approx(57.0, abs=1e-9)

    # (b) Simultaneous two-sided alpha=0.05 uses alpha_ws=0.025 in lower tail
    straddling = _rows(0, 4, 1, 0, 5)
    _, r_ci = compute_ht_precision_recall_ci95(straddling, [20.0], 0.0)
    assert r_ci is not None
    ws_025 = wendell_schmee_joint_upper([(20.0, 10)], alpha=0.025, caps=[10.0])
    assert r_ci[0] == pytest.approx(round(8.0 / (8.0 + ws_025), 4), abs=1e-4)

    # (c) Impossible TN -> FP spill eliminated: Stratum 1 has 200 complete TP; Stratum 0 has N=600, n=6, tp=1, tn=5 (tp_hat=100)
    # Even if 100% of Stratum 0 predicted positives (100) are FP, worst-case Precision is 200 / (200 + 100) = 0.6667 (not 0.4057)
    spill_rows = _rows(0, 1, 0, 0, 5) + _rows(1, 200, 0, 0, 0)
    p_ci, _ = compute_ht_precision_recall_ci95(spill_rows, [600.0, 200.0], 0.0)
    assert p_ci is not None
    assert p_ci[0] >= 0.6667 - 1e-4


def test_pr43_53_satterthwaite_df_and_korn_graubard_t_n_minus_1() -> None:
    """PR43-53: Dominant low-n stratum collapses df via Welch-Satterthwaite and KG uses t_{n-1}."""
    # Band 0: N=10000, n=4 (df=3) dominates variance; Bands 1..3: N=50, n=34 (df=33 each)
    # Summed df = 102 vs Satterthwaite df ~ 3.0 -> Satterthwaite produces strictly wider CI
    dom_rows = _rows(0, 2, 2, 0, 0) + _rows(1, 17, 17, 0, 0) + _rows(2, 17, 17, 0, 0) + _rows(3, 17, 17, 0, 0)
    p_dom, _ = compute_ht_precision_recall_ci95(dom_rows, [10000.0, 50.0, 50.0, 50.0], 0.0)
    assert p_dom is not None
    # With df=102, half-width is much narrower (~0.49 at var=0.0625); with Satterthwaite df~3, t_3=3.182 widens CI substantially
    assert p_dom[0] < 0.05
    assert p_dom[1] > 0.95

    # Small single-stratum n=10 (df=9): Korn-Graubard t_{n-1}/t_{df} = 1.0 (not Z/t_9 < 1), so n_adj == n_eff (~9.09 -> lo ~0.3299 vs ~0.273 with buggy Z)
    small_rows = _rows(0, 7, 3, 0, 0)
    p_small, _ = compute_ht_precision_recall_ci95(small_rows, [1000.0], 0.0)
    assert p_small is not None
    assert 0.31 < p_small[0] < 0.35
    assert 0.90 < p_small[1] < 0.96


def test_pr43_130_ht_linearized_f1_variance_zero_denom_returns_zero() -> None:
    """PR43-130: Direct call to ht_linearized_f1_variance with tp=fp=fn=0 (denom=0) must return 0.0, not ZeroDivisionError."""
    assert ht_linearized_f1_variance({0: 100.0}, {0: [10, 0, 0]}, 0.0, 0.0, 0.0) == 0.0
    assert ht_linearized_f1_variance({0: 100.0}, {0: [10, 0, 0]}, float("nan"), 0.0, 1.0) == 0.0


@given(
    n_pop=st.integers(min_value=20, max_value=500),
    n_h=st.integers(min_value=5, max_value=19),
    l_strata=st.integers(min_value=1, max_value=4),
)
@settings(max_examples=capped_examples(30), deadline=None)
def test_property_joint_ws_subadditive_and_finite(n_pop: int, n_h: int, l_strata: int) -> None:
    """Property: Joint WS bound across L identical strata is strictly <= L * single-stratum bound and >= single bound."""
    single = wendell_schmee_joint_upper([(float(n_pop), n_h)], alpha=0.025)
    joint = wendell_schmee_joint_upper([(float(n_pop), n_h)] * l_strata, alpha=0.025)
    assert math.isfinite(joint)
    assert single <= joint <= l_strata * single + 1e-9


def _exact_greedy_ws(strata: list[tuple[int, int]], caps: list[int], alpha: float) -> float:
    budget = -math.log(alpha)
    ds = [0] * len(strata)
    used = 0.0
    while True:
        best_idx, best_cost = -1, math.inf
        for idx, ((n_i, nh_i), cap_i) in enumerate(zip(strata, caps, strict=True)):
            if ds[idx] >= cap_i or ds[idx] + nh_i >= n_i:
                continue
            cost = -math.log1p(-nh_i / (n_i - ds[idx]))
            if cost < best_cost:
                best_cost, best_idx = cost, idx
        if best_idx < 0 or used + best_cost > budget + 1e-12:
            break
        ds[best_idx] += 1
        used += best_cost
    return float(sum(ds))


def test_joint_ws_exact_ceil_counterexample_matches_greedy() -> None:
    """Audit blocker #2 (PR43-15): math.ceil in _ws_joint_integer must match exact greedy water-filling."""
    strata = [(4, 3), (3, 2), (27, 25)]
    caps = [1, 1, 2]
    got = wendell_schmee_joint_upper([(float(n), nh) for n, nh in strata], alpha=0.025, caps=[float(c) for c in caps])
    assert got == pytest.approx(2.0)
    assert got == pytest.approx(_exact_greedy_ws(strata, caps, alpha=0.025))


@given(
    strata=st.lists(
        st.integers(min_value=2, max_value=30).flatmap(
            lambda nh: st.tuples(st.integers(min_value=nh + 1, max_value=nh + 15), st.just(nh))
        ),
        min_size=2,
        max_size=4,
    )
)
@settings(max_examples=capped_examples(50), deadline=None)
def test_property_joint_ws_matches_exact_greedy_waterfill(strata: list[tuple[int, int]]) -> None:
    """Property: Binary-search + greedy integer WS solver must equal exact greedy water-filling on small strata."""
    caps = [min(n - nh, 4) for n, nh in strata]
    got = wendell_schmee_joint_upper([(float(n), nh) for n, nh in strata], alpha=0.025, caps=[float(c) for c in caps])
    assert got == pytest.approx(_exact_greedy_ws(strata, caps, alpha=0.025))


def test_f012_joint_ws_large_multistratum_pair_spaces_finish_fast_and_accurately() -> None:
    """Verify F-012: wendell_schmee_joint_upper finishes in bounded O(K log N) time on huge multi-stratum pair spaces."""
    import time

    t0 = time.perf_counter()
    for strata in ([(1e12, 10), (1e12, 10)], [(1e15, 5), (1e15, 10)], [(1e15, 1), (2e15, 2), (5e15, 5)]):
        upper = wendell_schmee_joint_upper(strata, alpha=0.025)
        single_max = max(wendell_schmee_joint_upper([s], alpha=0.025) for s in strata)
        assert math.isfinite(upper)
        assert upper >= single_max - 1.0
        assert upper <= sum(n - nh for n, nh in strata)
    assert time.perf_counter() - t0 < 2.0


def test_zero_hit_fn_and_fp_strata_boundaries_and_caps() -> None:
    """Verify _zero_hit_fn_strata, _zero_hit_fp_strata, and their WS upper wrappers."""
    pops = {0: 100.0, 1: 10.0, 2: 50.0, 3: 50.0, 4: 50.0, 5: 50.0}
    counts = {
        0: [10, 3, 2, 0],  # valid FN (tn=5, cap=50.0); excluded FP (fp=2)
        1: [10, 4, 0, 0],  # complete (n_pop == n_h): excluded from both
        2: [10, 6, 4, 0],  # tn=0: excluded FN; fp=4: excluded FP
        3: [10, 2, 0, 1],  # fn=1: excluded FN; valid FP (tp=2, cap=10.0)
        4: [0, 0, 0, 0],  # n_h=0: excluded from both
        5: [10, 0, 0, 0],  # valid FN (tn=10, cap=50.0); excluded FP (tp=0)
        99: [5, 2, 0, 0],  # missing from pops: excluded from both
    }
    fn_strata, fn_caps = ds._zero_hit_fn_strata(pops, counts)
    assert fn_strata == [(100.0, 10), (50.0, 10)]
    assert fn_caps == [pytest.approx(50.0), pytest.approx(50.0)]

    fp_strata, fp_caps = ds._zero_hit_fp_strata(pops, counts)
    assert fp_strata == [(50.0, 10)]
    assert fp_caps == [pytest.approx(10.0)]

    fn_default = ds._ht_zero_hit_fn_upper(pops, counts)
    assert fn_default == pytest.approx(wendell_schmee_joint_upper(fn_strata, alpha=0.025, caps=fn_caps))
    fn_05 = ds._ht_zero_hit_fn_upper(pops, counts, alpha=0.05)
    assert fn_05 == pytest.approx(wendell_schmee_joint_upper(fn_strata, alpha=0.05, caps=fn_caps))
    assert fn_05 < fn_default

    fp_default = ds._ht_zero_hit_fp_upper(pops, counts)
    assert fp_default == pytest.approx(wendell_schmee_joint_upper(fp_strata, alpha=0.025, caps=fp_caps))
    fp_05 = ds._ht_zero_hit_fp_upper(pops, counts, alpha=0.05)
    assert fp_05 == pytest.approx(wendell_schmee_joint_upper(fp_strata, alpha=0.05, caps=fp_caps))
    assert fp_05 <= fp_default


def test_incomplete_strata_df_and_has_incomplete_count_boundaries() -> None:
    """Verify _incomplete_strata_df and _has_incomplete_count across complete, single-sample, zero, and missing bands."""
    assert ds._incomplete_strata_df({}, {}) == 1
    assert ds._incomplete_strata_df({0: 5.0}, {0: [5, 2, 1, 0]}) == 1
    assert ds._incomplete_strata_df({0: 10.0}, {0: [1, 1, 0, 0]}) == 1

    pops = {0: 100.0, 1: 50.0, 2: 5.0, 3: 20.0, 4: 20.0, 5: 3.0}
    counts = {
        0: [5, 2, 0, 0],  # +4 df
        1: [4, 1, 0, 0],  # +3 df
        2: [5, 2, 0, 0],  # complete: +0
        3: [1, 1, 0, 0],  # n_h==1: +0
        4: [0, 0, 0, 0],  # n_h==0: +0 (must not subtract 1)
        5: [5, 1, 0, 0],  # n_pop < n_h: +0
        99: [10, 1, 0, 0],  # missing pop: +0
    }
    assert ds._incomplete_strata_df(pops, counts) == 7

    inc_counts = {
        0: [5, 2, 3, 0],  # complete (pop==5)
        1: [4, 1, 0, 2],  # incomplete (pop==50), col 2 == 0, col 3 == 2
        99: [4, 1, 5, 5],  # missing pop
    }
    assert ds._has_incomplete_count({0: 5.0, 1: 50.0}, inc_counts, 2) is False
    assert ds._has_incomplete_count({0: 5.0, 1: 50.0}, inc_counts, 3) is True
    assert ds._has_incomplete_count({0: 5.0, 1: 4.0}, inc_counts, 3) is False


def test_combine_kg_and_ws_bounds_all_branches() -> None:
    """Verify _combine_kg_and_ws_bounds across KG-only, WS-tight, WS-dominant, clamping, and error branches."""
    assert ds._combine_kg_and_ws_bounds(0.8, 10.0, None, None, False) == (None, None)
    assert ds._combine_kg_and_ws_bounds(0.5, 10.0, (0.12346, 0.87654), None, False) == (
        0.3765,
        (0.1235, 0.8765, 0.3765),
    )
    assert ds._combine_kg_and_ws_bounds(0.5, 10.0, (0.6, 0.4), None, False) == (0.0, (0.6, 0.4, 0.0))

    assert ds._combine_kg_and_ws_bounds(0.5, 0.0, (0.2, 0.8), 0.1, False) == (None, None)
    assert ds._combine_kg_and_ws_bounds(0.5, -1.0, (0.2, 0.8), 0.1, False) == (None, None)

    assert ds._combine_kg_and_ws_bounds(0.6, 10.0, (0.4, 0.8), 0.4, False) == (0.2, (0.4, 0.8, 0.2))
    assert ds._combine_kg_and_ws_bounds(0.6, 10.0, (0.4, 0.8), 0.5, False) == (0.2, (0.4, 0.8, 0.2))

    assert ds._combine_kg_and_ws_bounds(0.6, 10.0, (0.4, 1.25), 0.25678, False) == (None, (0.2568, 1.0, 0.3716))
    assert ds._combine_kg_and_ws_bounds(0.6, 10.0, (0.4, 0.8), -0.15, False) == (None, (0.0, 0.8, 0.4))
    assert ds._combine_kg_and_ws_bounds(0.75, 10.0, None, 0.2, True) == (None, (0.2, 1.0, 0.4))
    assert ds._combine_kg_and_ws_bounds(0.75432, 10.0, None, 0.2, False) == (None, (0.2, 0.7543, 0.2772))
    assert ds._combine_kg_and_ws_bounds(1.2, 10.0, None, 0.2, False) == (None, (0.2, 1.0, 0.4))
    assert ds._combine_kg_and_ws_bounds(0.5, 10.0, None, 0.9, False) == (None, (0.9, 0.5, 0.0))


def test_compute_ht_f1_ci95_bonferroni_ws_and_edge_cases() -> None:
    """Verify compute_ht_f1_ci95_bounds Bonferroni alpha_ws=0.0125 split and invalid/zero-denom edges."""
    assert compute_ht_f1_ci95_bounds(_rows(0, 4, 0, 0, 0), [10.0], float("nan")) == (None, None)
    assert compute_ht_f1_ci95_bounds(_rows(0, 4, 0, 0, 0), [float("inf")], 0.0) == (None, None)
    assert compute_ht_f1_ci95_bounds(_rows(0, 0, 0, 0, 4), [10.0], 0.0) == (None, None)
    assert compute_ht_f1_ci95_bounds(_rows(0, 0, 0, 0, 4), [4.0], 0.0) == (0.0, (0.0, 0.0, 0.0))

    # Incomplete stratum with tp=4, fp=0, fn=0, tn=6 -> BOTH fn_strata and fp_strata non-empty -> alpha_ws=0.0125
    rows = _rows(0, 4, 0, 0, 6)
    hw, bounds = compute_ht_f1_ci95_bounds(rows, [50.0], 0.0)
    assert hw is None
    assert bounds is not None
    e_fn = wendell_schmee_joint_upper([(50.0, 10)], alpha=0.0125, caps=[30.0])
    d_fp = wendell_schmee_joint_upper([(50.0, 10)], alpha=0.0125, caps=[20.0])
    tp_hat = 20.0
    expected_lo = round(max(0.0, 2.0 * (tp_hat - d_fp)) / (2.0 * tp_hat - d_fp + e_fn), 4)
    assert bounds == (expected_lo, 1.0, round((1.0 - expected_lo) / 2.0, 4))


def test_log1p_neg_plus_x_stirling_and_hypergeom_log_p0() -> None:
    """Verify _log1p_neg_plus_x, _stirling_rem, and all branches of _hypergeom_log_p0."""
    assert sci._log1p_neg_plus_x(0.0) == 0.0
    for x in (5e-5, -5e-5, 9.5e-5):
        ref = -(x**2) / 2.0 - (x**3) / 3.0 - (x**4) / 4.0 - (x**5) / 5.0 - (x**6) / 6.0
        assert sci._log1p_neg_plus_x(x) == pytest.approx(ref, rel=1e-13, abs=1e-22)
    for x in (1e-4, 0.25, -0.25):
        assert sci._log1p_neg_plus_x(x) == pytest.approx(math.log1p(-x) + x, rel=1e-14)

    assert sci._stirling_rem(1.0) == pytest.approx(1.0 / 12.0 - 1.0 / 360.0, abs=1e-15)
    assert sci._stirling_rem(2.0) == pytest.approx(1.0 / 24.0 - 1.0 / 2880.0, abs=1e-15)

    assert sci._hypergeom_log_p0(20, 0, 5) == 0.0
    assert sci._hypergeom_log_p0(20, -1, 5) == 0.0
    assert sci._hypergeom_log_p0(20, 5, 0) == 0.0
    assert sci._hypergeom_log_p0(20, 5, -2) == 0.0
    assert sci._hypergeom_log_p0(10, 6, 5) == -math.inf

    for n_int, d_int, n_h in ((20, 3, 7), (20, 5, 5), (20, 7, 3), (10, 6, 4)):
        exact = math.log(math.comb(n_int - d_int, n_h) / math.comb(n_int, n_h))
        assert sci._hypergeom_log_p0(n_int, d_int, n_h) == pytest.approx(exact, rel=1e-13)

    # Large asymptotic branch: min(d_int, n_h) > 2000
    assert sci._hypergeom_log_p0(4021, 2001, 2001) == -1000.0
    for n_int, d_int, n_h in ((4022, 2001, 2001), (10000, 2500, 3000)):
        c = n_int - d_int - n_h
        ref_lg = (
            math.lgamma(n_int - d_int + 1) + math.lgamma(n_int - n_h + 1) - math.lgamma(n_int + 1) - math.lgamma(c + 1)
        )
        assert sci._hypergeom_log_p0(n_int, d_int, n_h) == pytest.approx(ref_lg, abs=1e-9)


def test_ws_hypergeom_upper_95_and_single_stratum_ws_seams() -> None:
    """Verify _ws_hypergeom_upper_95 and _wendell_schmee_zero_hit_upper_95 boundaries and kw-only args."""
    exact_alpha = math.exp(sci._hypergeom_log_p0(20, 4, 5))
    assert sci._ws_hypergeom_upper_95(20, 5, alpha=exact_alpha) == 4.0
    assert sci._ws_hypergeom_upper_95(100, 10) == 24.0
    assert sci._ws_hypergeom_upper_95(100, 10, alpha=0.025) == 29.0
    assert sci._ws_hypergeom_upper_95(100, 10, alpha=0.05, cap=12) == 12.0
    assert sci._ws_hypergeom_upper_95(100, 10, alpha=0.05, cap=0) == 0.0
    assert sci._ws_hypergeom_upper_95(100, 10, alpha=0.05, cap=-5) == 0.0

    for bad in (
        (float("nan"), 10, 0.05),
        (100.0, 0, 0.05),
        (100.0, -1, 0.05),
        (10.0, 10, 0.05),
        (9.0, 10, 0.05),
        (100.0, 10, 0.0),
        (100.0, 10, 1.0),
        (100.0, 10, float("nan")),
    ):
        assert sci._wendell_schmee_zero_hit_upper_95(bad[0], bad[1], alpha=bad[2]) == 0.0

    assert sci._wendell_schmee_zero_hit_upper_95(100.0, 10) == 24.0
    assert sci._wendell_schmee_zero_hit_upper_95(100.0 + 5e-7, 10, alpha=0.05) == 24.0
    cont_val = sci._wendell_schmee_zero_hit_upper_95(100.5, 10, alpha=0.05)
    assert cont_val == pytest.approx(math.log(0.05) / math.log1p(-10 / 100.5), rel=1e-12)
    assert sci._wendell_schmee_zero_hit_upper_95(10.2, 10, alpha=0.05) == pytest.approx(0.2, abs=1e-12)


def test_ws_joint_continuous_ds_at_ratio_greedy_and_joint_upper_edges() -> None:
    """Verify _ws_joint_continuous, _ds_at_ratio, _ws_joint_cost, _ws_joint_integer_greedy, and joint edges."""
    # Unsorted rates: (100, 5) has cheaper rate than (100, 20), so (100, 5) fills cap=10 first
    r_cheap = -math.log1p(-5.0 / 100.0)
    r_mid = -math.log1p(-20.0 / 100.0)
    budget = 10.0 * r_cheap + 2.0 * r_mid
    items_c = [(100.0, 20, 5.0), (100.0, 5, 10.0), (100.0, 50, 5.0)]
    assert sci._ws_joint_continuous(items_c, budget) == pytest.approx(12.0, rel=1e-12)
    assert sci._ws_joint_continuous(items_c, 0.0) == 0.0
    assert sci._ws_joint_continuous(items_c, 1e6) == pytest.approx(20.0, rel=1e-12)

    items_i = [(20, 5, 10), (10, 4, 2), (10, 6, 3)]
    assert sci._ds_at_ratio(items_i, 0, 1) == [0, 0, 0]
    assert sci._ds_at_ratio(items_i, -1, 1) == [0, 0, 0]
    # p=2, q=3: m = [40-15=25 -> ceil(25/2)=13 -> cap 10, 20-12=8 -> ceil(8/2)=4 -> cap 2, 20-18=2 -> ceil(2/2)=1]
    assert sci._ds_at_ratio(items_i, 2, 3) == [10, 2, 1]
    # p=1, q=2: m = [20-10=10 -> 10, 10-8=2 -> 2, 10-12=-2 -> 0]
    assert sci._ds_at_ratio(items_i, 1, 2) == [10, 2, 0]

    expected_cost = -sci._hypergeom_log_p0(20, 2, 5) - sci._hypergeom_log_p0(10, 1, 4) - sci._hypergeom_log_p0(10, 0, 6)
    assert sci._ws_joint_cost(items_i, [2, 1, 0]) == pytest.approx(expected_cost, rel=1e-13)

    # Greedy respects max_steps and skips capped/saturated strata
    ds_init = [0, 2, 0]
    assert sci._ws_joint_integer_greedy(items_i, ds_init, 10.0, max_steps=1) == 3.0
    assert ds_init == [1, 2, 0]

    # All caps fit within budget -> fast-path sum(ds_hi)
    assert sci._ws_joint_integer([(100, 5, 2), (100, 5, 3)], 0.05) == 5.0

    # wendell_schmee_joint_upper validation, fractional caps, and continuous dispatch
    assert wendell_schmee_joint_upper([(100.0, 10)], alpha=0.0) == 0.0
    assert wendell_schmee_joint_upper([(100.0, 10)], alpha=1.0) == 0.0
    assert wendell_schmee_joint_upper([(100.0, 10)], alpha=float("nan")) == 0.0
    assert wendell_schmee_joint_upper([(10.0, 10), (100.0, 0), (float("nan"), 5)], alpha=0.025) == 0.0
    assert wendell_schmee_joint_upper([(100.0, 10)], alpha=0.025, caps=[0.5]) == 0.0
    assert wendell_schmee_joint_upper([(100.0, 10)], alpha=0.025, caps=[float("nan")]) == 0.0
    assert wendell_schmee_joint_upper([(100.0, 10), (100.0, 10)], alpha=0.025, caps=[2.9, 1.9]) == 3.0
    cont_joint = wendell_schmee_joint_upper([(100.5, 10), (50.0, 5)], alpha=0.05, caps=[20.0, 20.0])
    assert cont_joint == pytest.approx(
        sci._ws_joint_continuous([(100.5, 10, 20.0), (50.0, 5, 20.0)], -math.log(0.05)), rel=1e-12
    )


def test_ws_greedy_cap_vs_saturation_and_hypergeom_boundary_kills() -> None:
    """Kill boundary survivors in greedy saturation/cap checks, hypergeom clamps, and alpha/n_pop guards."""
    # d_i + nh_i >= n_i triggers before d_i >= cap_i when cap_i > n_i - nh_i
    ds_sat = [0]
    assert sci._ws_joint_integer_greedy([(10, 8, 5)], ds_sat, 100.0) == 2.0
    assert ds_sat == [2]
    # d_i >= cap_i triggers before saturation; already-capped ds breaks with best_idx == -1
    ds_cap = [0]
    assert sci._ws_joint_integer_greedy([(10, 4, 2)], ds_cap, 100.0) == 2.0
    assert sci._ws_joint_integer_greedy([(10, 4, 2)], [2], 100.0) == 2.0

    # cap > n_int - n_h clamps to n_int - n_h (both cap=None and large cap)
    assert sci._ws_hypergeom_upper_95(10, 5, alpha=1e-9, cap=100) == 5.0
    assert sci._ws_hypergeom_upper_95(10, 5, alpha=1e-9, cap=None) == 5.0

    # Negative d_int or n_h with d_int + n_h > n_int must return 0.0, not -inf
    assert sci._hypergeom_log_p0(5, -1, 10) == 0.0
    assert sci._hypergeom_log_p0(5, 10, -1) == 0.0

    # Out-of-range alpha (-0.5, 1.5) and n_pop < n_h
    assert sci._wendell_schmee_zero_hit_upper_95(100.0, 10, alpha=-0.5) == 0.0
    assert sci._wendell_schmee_zero_hit_upper_95(100.0, 10, alpha=1.5) == 0.0
    assert wendell_schmee_joint_upper([(5.0, 10)], alpha=0.025) == 0.0
    assert wendell_schmee_joint_upper([(100.0, 10)], alpha=-0.5) == 0.0
    assert wendell_schmee_joint_upper([(100.0, 10)], alpha=1.5) == 0.0
    assert sci._ws_joint_continuous([(100.0, 0, 5.0)], 1.0) == 0.0


def test_ht_outcomes_fallback_df_and_beta_edge_helpers() -> None:
    """Kill survivors in _tally_ht_band_outcomes, fallback_df, _cf_clamp, _beta_front_factor, and _betainc."""
    assert sci._tally_ht_band_outcomes(_rows(0, 3, 2, 4, 1), 0.0) == {0: [10, 3, 6]}

    # Zero-variance incomplete strata exercise fallback_df += n_h - 1
    var_z, df_z = sci._ht_two_group_var_and_df({0: 100.0, 1: 50.0}, {0: (5, 5, 0), 1: (4, 4, 0)}, 0.5, -0.5)
    assert var_z == 0.0
    assert df_z == 7.0

    assert sci._cf_clamp(0.0) == 1e-30
    assert sci._cf_clamp(5e-31) == 1e-30
    assert sci._cf_clamp(-5e-31) == 1e-30
    assert sci._cf_clamp(1e-30) == 1e-30
    assert sci._cf_clamp(2e-30) == 2e-30
    assert sci._cf_clamp(-2e-30) == -2e-30

    assert sci._beta_front_factor(1e-200, 5.0, 2.0) == 0.0
    assert sci._beta_front_factor(0.5, 2.0, 2.0) == pytest.approx(0.375, rel=1e-12)
    assert sci._beta_peizer_pratt(0.5, 1e308, 1e308) == 1.0
    assert sci._beta_peizer_pratt(0.0, 100.0, 100.0) == 0.0
    assert sci._beta_peizer_pratt(1.0, 100.0, 100.0) == 1.0
    assert sci._betainc(0.2, 0.5, 2.0) == pytest.approx(math.sqrt(0.2) * (1.5 - 0.5 * 0.2), rel=1e-12)
    assert sci._betainc(0.2, 1.0, 2.0) == pytest.approx(1.0 - 0.8**2, rel=1e-12)
    assert sci._betainc(0.2, 1e-310, 2.0) == 1.0


def test_dashboard_stats_metric_clamping_ci95_and_missing_unsure() -> None:
    """Kill survivors in _present_metric_values, build_ci95, _missing_unsure_counts, and zero-hit negative guards."""
    assert ds._present_metric_values({"mcc": -0.5, "f1": -0.5, "precision": 0.4}) == [0.0, 0.4, -0.5]
    assert ds._present_metric_values({"mcc": -2.0}) == [-1.0]

    ci = ds.build_ci95(0.33333, 0.12345)
    assert ci is not None
    assert (ci.lower, ci.upper, ci.half_width) == (0.2099, 0.4568, 0.1235)
    assert ds.build_ci95(0.5, None) is None

    # Complete-stratum 4-decimal rounding for F1 (2/3 -> 0.6667) and Recall (1/3 -> 0.3333)
    assert compute_ht_f1_ci95_bounds(_rows(0, 1, 1, 0, 0), [2.0], 0.0) == (0.0, (0.6667, 0.6667, 0.0))
    _, rec_complete = compute_ht_precision_recall_ci95(_rows(0, 1, 0, 2, 0), [3.0], 0.0)
    assert rec_complete == (0.3333, 0.3333, 0.0)

    # _missing_unsure_counts stratified and unstratified
    scored_u = [{"band_id": 0}, {"band_id": 0}, {"band_id": 1}, {"band_id": 1}, {"band_id": 1}, {"band_id": 2}]
    assert ds._missing_unsure_counts({0: 5, 1: 3, 2: 0}, scored_u, stratified_bands=True) == {0: 3}
    assert ds._missing_unsure_counts({0: 2, 1: 3}, [{"band_id": 0}] * 3, stratified_bands=False) == {0: 2}
    assert ds._missing_unsure_counts({0: 2, 1: 3}, [{"band_id": 0}] * 5, stratified_bands=False) == {}

    # Negative tn_h, negative n_h, negative fp_h guards in _zero_hit_*_strata
    assert ds._zero_hit_fn_strata({0: 10.0, 1: 10.0}, {0: [5, 4, 3, 0], 1: [-2, 0, 0, 0]}) == ([], [])
    assert ds._zero_hit_fp_strata({0: 10.0, 1: 10.0}, {0: [5, 2, -1, 0], 1: [0, 1, 0, 0]}) == ([], [])


def test_manski_strata_validation_and_f1_ws_clamping_edges() -> None:
    """Kill survivors in Manski strata validation, unstratified zero-denom bounds, and F1 WS clamping."""
    unsure_neg = [{"band_id": 0, "match_weight": -2.0, "found_by_blocking_rules": True}]
    # Unstratified (band_populations=[0.0]) with only unsure-negative -> denom_hi == 0 -> (0.0, 0.0)
    assert compute_ht_manski_f1_bounds([], unsure_neg, [0.0], 0.0) == (0.0, 0.0)
    # Invalid stratified Manski: missing band 1 observations, or negative population
    assert compute_ht_manski_f1_bounds(_rows(0, 2, 0, 0, 0), unsure_neg, [10.0, 10.0], 0.0) == (None, None)
    assert compute_ht_manski_f1_bounds(_rows(0, 2, 0, 0, 0), unsure_neg, [-1.0, 10.0], 0.0) == (None, None)

    # F1 WS clamping when d_fp == tp_hat (tp=1, tn=9, pop=1000 -> tp_hat=100, d_fp=100 -> ws_lo=0.0)
    hw, bounds = compute_ht_f1_ci95_bounds(_rows(0, 1, 0, 0, 9), [1000.0], 0.0)
    assert hw is None
    assert bounds is not None
    assert bounds[0] == 0.0
    assert bounds[1] == 1.0


def test_shard1_ws_greedy_zero_guard_and_continuous_seams() -> None:
    """Kill shard 1/2 survivors in _hypergeom_log_p0, _wendell_schmee_zero_hit_upper_95, greedy, and joint caps."""
    # d_int==0 or n_h==0 with d_int + n_h > n_int must return 0.0 (kills <= -> <)
    assert sci._hypergeom_log_p0(5, 0, 10) == 0.0
    assert sci._hypergeom_log_p0(5, 10, 0) == 0.0

    # n_int == n_h with abs(n_pop - n_int) <= 1e-6 must take continuous branch, not integer (returns 5e-7, not 0.0)
    assert sci._wendell_schmee_zero_hit_upper_95(10.0 + 5e-7, 10, alpha=0.05) == pytest.approx(5e-7, rel=1e-6)
    assert sci._wendell_schmee_zero_hit_upper_95(10.0 + 1e-6, 5, alpha=0.05) == 3.0

    # Greedy: d_i > cap_i, d_i + nh_i >= n_i (bit-xor safe), budget=inf best_idx < 0, and exact tight budget
    assert sci._ws_joint_integer_greedy([(10, 4, 2)], [3], 100.0) == 3.0
    assert sci._ws_joint_integer_greedy([(10, 3, 20)], [7], 100.0) == 7.0
    assert sci._ws_joint_integer_greedy([(10, 4, 2)], [2], math.inf) == 2.0
    tight_budget = -math.log1p(-5.0 / 20.0)
    assert sci._ws_joint_integer_greedy([(20, 5, 5)], [0], tight_budget) == 1.0

    # caps=None with tiny alpha binds raw_cap = n_pop - n_h in continuous mode
    assert wendell_schmee_joint_upper([(10.5, 5)], alpha=1e-12) == pytest.approx(5.5, abs=1e-9)


def test_shard1_ci95_prefix_evaluated_metric_and_zero_hit_neg_guards() -> None:
    """Kill shard 1/2 survivors in build_ci95_from_prefix, evaluated_metric, and _zero_hit_fn_strata."""
    from fused_engine.storage.models import ModelVersion

    ci_hw = ds.build_ci95_from_prefix({"ci_lower": 0.2, "ci_upper": 0.7, "ci_half_width": 0.24689}, "ci")
    assert ci_hw is not None
    assert ci_hw.half_width == 0.2469
    ci_calc = ds.build_ci95_from_prefix({"ci_lower": 0.1111, "ci_upper": 0.7778}, "ci")
    assert ci_calc is not None
    assert ci_calc.half_width == 0.3334

    mv = ModelVersion(
        version="v1",
        kind="supervised",
        label_set_id="ls1",
        label_count=10,
        metrics_json={"mcc": -0.5, "f1": -0.5, "recall": -0.5},
    )
    assert ds.evaluated_metric(mv, "mcc") == -0.5
    assert ds.evaluated_metric(mv, "f1") == 0.0
    assert ds.evaluated_metric(mv, "recall") == 0.0

    # fn_h == -1 (kills fn_h == 0 -> fn_h <= 0) and n_h == 0 with tn_h > 0 (kills n_h > 0 -> n_h >= 0)
    assert ds._zero_hit_fn_strata({0: 10.0, 1: 10.0}, {0: [10, 2, 0, -1], 1: [0, -1, 0, 0]}) == ([], [])
