"""Unit and Hypothesis property tests for survey CI math (PR43-02, PR43-15, PR43-53, PR43-130)."""

from __future__ import annotations

import math
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fused_engine.api.routers.dashboard_stats import (
    compute_ht_f1_ci95_bounds,
    compute_ht_manski_f1_bounds,
    compute_ht_precision_recall_ci95,
    ht_linearized_f1_variance,
)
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
