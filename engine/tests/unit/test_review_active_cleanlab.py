"""Unit and Hypothesis property tests for Stack B & C active inference, confident learning, beta calibration, and LTT."""

from __future__ import annotations

import math
import random
from typing import TYPE_CHECKING

import pytest

from tests.conftest import capped_examples

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
from hypothesis import given, settings
from hypothesis import strategies as st

import fused_engine.review as review_mod
from fused_engine.review import (
    apply_beta_calibration,
    certify_ltt_3zone_thresholds,
    compute_oasis_f1_propensities,
    detect_noisy_labels_confident_learning,
    estimate_active_inference_metrics,
    fit_noise_aware_beta_calibration,
)
from fused_engine.review.calibration import compute_calibrated_confident_joint


def test_calibration_standardize_and_logistic_backtrack_branches() -> None:
    """Verify _standardize_fold, _apply_standardize_row, _logistic_nll, and _logistic_backtrack."""
    import fused_engine.review.calibration as cal_mod

    assert cal_mod._standardize_fold([]) == ([], [])
    std_x, stats = cal_mod._standardize_fold([[0.0, 5.0, 1.0], [0.0, 5.0, 3.0]])
    assert stats[0] == (0.0, 0.0, 0.0)
    assert stats[2] == pytest.approx((3.0, 2.0 / 3.0, 1.0 / 3.0), rel=1e-12)
    assert std_x[0] == pytest.approx([0.0, 0.0, -1.0], abs=1e-12)
    assert std_x[1] == pytest.approx([0.0, 0.0, 1.0], abs=1e-12)
    assert cal_mod._apply_standardize_row([1.0], [(1.0, 0.5, 1e-12)]) == [0.0]
    assert cal_mod._apply_standardize_row([1e300], [(1e-308, 0.5, 0.5)]) == [1e6]
    assert cal_mod._apply_standardize_row([-1e300], [(1e-308, 0.5, 0.5)]) == [-1e6]
    assert cal_mod._apply_standardize_row([2e6], [(1.0, 0.0, 1.0)]) == [1e6]
    assert cal_mod._apply_standardize_row([-2e6], [(1.0, 0.0, 1.0)]) == [-1e6]
    assert cal_mod._apply_standardize_row([1e305], [(1.0, 0.0, 1e-10)]) == [1e6]
    assert cal_mod._apply_standardize_row([-1e305], [(1.0, 0.0, 1e-10)]) == [-1e6]

    xs = [[1.0], [-1.0]]
    ys = [1, 0]
    theta = [0.5, -1.0]
    reg = [1e-6, 2.0]
    exp_nll = (
        0.5 * (1e-6 * 0.25 + 2.0 * 1.0)
        + (math.log1p(math.exp(-0.5)) - 1.0 * (-0.5))
        + (1.5 + math.log1p(math.exp(-1.5)))
    )
    assert cal_mod._logistic_nll(xs, ys, theta, reg) == pytest.approx(exp_nll, rel=1e-12)
    assert cal_mod._logistic_nll([[1e10]], [1], [0.0, 1e300], reg) == math.inf
    assert math.isfinite(cal_mod._logistic_nll([[1.0]], [1], [1000.0, 0.0], reg))
    assert math.isfinite(cal_mod._logistic_nll([[1.0]], [0], [-1000.0, 0.0], reg))

    grad, hess = cal_mod._logistic_grad_hess([[0.0], [0.0]], [0, 1], [0.0, 0.0], [1e-6, 0.0])
    assert hess[1][1] == pytest.approx(1e-8, rel=1e-12)
    assert grad == pytest.approx([0.0, 0.0], abs=1e-12)

    cur_nll = cal_mod._logistic_nll(xs, ys, [0.0, 0.0], reg)
    cand, cand_nll, acc, step_sz = cal_mod._logistic_backtrack(
        xs, ys, [0.0, 0.0], [0.0, -10.0], reg, cur_nll, dir_deriv=0.1
    )
    assert acc is True
    assert [cand[1], step_sz] == pytest.approx([0.625, 0.625], abs=1e-12)
    assert cand_nll < cur_nll

    tiny_reg = [1e-6, 1e-6]
    tiny_nll = cal_mod._logistic_nll(xs, ys, [0.0, 0.0], tiny_reg)
    c6, _, a6, s6 = cal_mod._logistic_backtrack(xs, ys, [0.0, 0.0], [0.0, -6.0], tiny_reg, tiny_nll, dir_deriv=0.1)
    assert a6 is True
    assert [c6[1], s6] == pytest.approx([5.0, 5.0], abs=1e-12)
    c4, _, a4, s4 = cal_mod._logistic_backtrack(xs, ys, [0.0, 0.0], [0.0, -4.0], tiny_reg, tiny_nll, dir_deriv=0.1)
    assert a4 is True
    assert [c4[1], s4] == pytest.approx([4.0, 4.0], abs=1e-12)

    rej_theta, rej_nll, rej_acc, rej_sz = cal_mod._logistic_backtrack(
        xs, ys, [0.0, 0.0], [0.0, 1.0], reg, cur_nll, dir_deriv=10.0
    )
    assert (rej_theta, rej_nll, rej_acc, rej_sz) == ([0.0, 0.0], cur_nll, False, 0.0)
    assert cal_mod._fit_l2_logistic([], [], 1.0) == [0.0]


def test_calibration_beta_nll_and_nelder_mead_all_branches() -> None:
    """Verify exact _beta_nll arithmetic, clamping, and all Nelder-Mead simplex step/contraction/shrink branches."""
    import fused_engine.review.calibration as cal_mod

    lp = [math.log(0.2), math.log(0.7), math.log(0.9)]
    l1p = [math.log(0.8), math.log(0.3), math.log(0.1)]
    ys = [0.0, 1.0, 1.0]
    params = (2.0, 0.5, 0.3, 0.1)
    nll_val = cal_mod._beta_nll(params, lp, l1p, ys, 0.25)
    exp_terms = 0.0
    for lpi, l1pi, y in zip(lp, l1p, ys, strict=True):
        q = 1.0 / (1.0 + math.exp(-(2.0 * lpi - 0.5 * l1pi + 0.3)))
        qo = 0.1 + 0.8 * q
        exp_terms -= y * math.log(qo) + (1.0 - y) * math.log(1.0 - qo)
    exp_reg = (0.05 / 3.0) * (1.0**2 + 0.5**2 + 0.3**2 + 0.1**2)
    assert nll_val == pytest.approx(exp_terms / 3.0 + exp_reg, rel=1e-12)

    # Overflow/underflow clamping in _beta_nll at z = +/-1000
    nll_hi = cal_mod._beta_nll((1.0, 1.0, 1000.0, 0.0), [0.0], [0.0], [0.0], 0.3)
    nll_lo = cal_mod._beta_nll((1.0, 1.0, -1000.0, 0.0), [0.0], [0.0], [1.0], 0.3)
    assert nll_hi == pytest.approx(-math.log(1.0 - (1.0 - 1e-12)) + 0.05 * (1000.0**2), rel=1e-12)
    assert nll_lo == pytest.approx(-math.log(1e-12) + 0.05 * (1000.0**2), rel=1e-12)

    # Direct Nelder-Mead branches on 2D-like 4-param simplexes
    s_lp, s_l1p, s_ys = [math.log(0.3), math.log(0.8)], [math.log(0.7), math.log(0.2)], [0.0, 1.0]
    base = [1.0, 1.0, 0.0, 0.0]
    f0 = cal_mod._beta_nll(base, s_lp, s_l1p, s_ys, 0.25)
    pts_out = [base, [1.2, 1.0, 0.0, 0.05], [1.0, 1.2, 0.0, 0.05], [1.0, 1.0, 0.2, 0.05], [1.0, 1.0, 0.4, 0.05]]
    simp_base = [(cal_mod._beta_nll(p, s_lp, s_l1p, s_ys, 0.25), p) for p in pts_out]
    cent_out = [sum(simp_base[i][1][j] for i in range(4)) / 4.0 for j in range(4)]
    refl_out = [cent_out[j] + (cent_out[j] - simp_base[-1][1][j]) for j in range(4)]
    exp_out_c = [cent_out[j] + 0.5 * (refl_out[j] - cent_out[j]) for j in range(4)]
    exp_in_c = [cent_out[j] + 0.5 * (simp_base[-1][1][j] - cent_out[j]) for j in range(4)]
    f_out_c = cal_mod._beta_nll(exp_out_c, s_lp, s_l1p, s_ys, 0.25)
    f_in_c = cal_mod._beta_nll(exp_in_c, s_lp, s_l1p, s_ys, 0.25)
    worst_hi = max(f_out_c, f_in_c) + 1.0
    simp_base[-1] = (worst_hi, simp_base[-1][1])
    # 1. Outside contraction (f_out <= f_refl < worst, including exact equality)
    res_out = cal_mod._nm_contract_or_shrink(
        list(simp_base), cent_out, refl_out, f_out_c + 0.5, s_lp, s_l1p, s_ys, 0.25
    )
    assert res_out[-1][1] == pytest.approx(exp_out_c, abs=1e-12)
    assert res_out[-1][0] == pytest.approx(f_out_c, rel=1e-12)
    res_eq = cal_mod._nm_contract_or_shrink(list(simp_base), cent_out, refl_out, f_out_c, s_lp, s_l1p, s_ys, 0.25)
    assert res_eq[-1][1] == pytest.approx(exp_out_c, abs=1e-12)
    # 2. Inside contraction (f_refl >= worst, f_in < worst)
    res_in = cal_mod._nm_contract_or_shrink(
        list(simp_base), cent_out, refl_out, worst_hi + 0.5, s_lp, s_l1p, s_ys, 0.25
    )
    assert res_in[-1][1] == pytest.approx(exp_in_c, abs=1e-12)
    assert res_in[-1][0] == pytest.approx(f_in_c, rel=1e-12)
    # 3. Shrink branch when worst is better than both inside contraction and centroid
    bad_pts = [base, [1.0, 1.0, 0.0, 0.05], [1.0, 1.0, 0.0, 0.06], [1.0, 1.0, 0.0, 0.07], [1.0, 1.0, 0.0, 0.01]]
    simp_sh = [(cal_mod._beta_nll(p, s_lp, s_l1p, s_ys, 0.25), p) for p in bad_pts]
    simp_sh[-1] = (f0 - 10.0, bad_pts[-1])
    cent_sh = [sum(simp_sh[i][1][j] for i in range(4)) / 4.0 for j in range(4)]
    res_sh = cal_mod._nm_contract_or_shrink(list(simp_sh), cent_sh, [5.0, 5.0, 5.0, 0.2], 1e6, s_lp, s_l1p, s_ys, 0.25)
    for idx in range(1, 5):
        assert res_sh[idx][1] == pytest.approx([0.5 * (base[j] + bad_pts[idx][j]) for j in range(4)], abs=1e-12)
    # 4. _nm_simplex_step reflection/expansion
    step_res = cal_mod._nm_simplex_step(sorted(simp_base, key=lambda x: x[0]), s_lp, s_l1p, s_ys, 0.25)
    assert len(step_res) == 5


def test_calibration_ltt_betting_and_grid_helpers_exact() -> None:
    """Verify exact betting log-wealth, betting p-value, lower-grid resolution, and weight boundaries."""
    import fused_engine.review.calibration as cal_mod

    lw_none = cal_mod._betting_component_log_wealth([1.0, 2.0], None, 2.0, 0.05, 0.5)
    assert lw_none == pytest.approx(math.log1p(0.5 * 0.5 * 0.05) + math.log1p(0.5 * 1.0 * 0.05), rel=1e-12)
    lw_errs = cal_mod._betting_component_log_wealth([1.0, 2.0], [0, 1], 2.0, 0.05, 0.5)
    assert lw_errs == pytest.approx(
        math.log(1.0 + 0.5 * 0.5 * 0.05) + math.log(1.0 + 0.5 * 1.0 * (0.05 - 1.0)), rel=1e-12
    )
    assert cal_mod._betting_component_log_wealth([1.0], [1], 1.0, 0.5, 2.0) is None
    assert cal_mod._betting_component_log_wealth([2.0], [1], 1.0, 0.05, 1.0 / 0.95) is None

    assert cal_mod._weighted_betting_p_value([], None, 1.0, 0.05) == 1.0
    assert cal_mod._weighted_betting_p_value([1.0], None, 0.0, 0.05) == 1.0
    assert cal_mod._weighted_betting_p_value([100.0], [1], 1.0, 0.05) == 1.0
    assert cal_mod._weighted_betting_p_value([1.0], [1], 1.0, 0.05) == 1.0

    ws_clean = [1.0, 2.0] * 40
    p_bet = cal_mod._weighted_betting_p_value(ws_clean, [0] * 80, 2.0, 0.05)
    bet_fracs = (1.0, 0.90, 0.75, 0.55, 0.35, 0.20, 0.10, 0.04)
    bet_priors = (0.40, 0.15, 0.12, 0.10, 0.08, 0.06, 0.05, 0.04)
    terms = [
        math.log(pr) + (cal_mod._betting_component_log_wealth(ws_clean, [0] * 80, 2.0, 0.05, fr / 0.95) or 0.0)
        for fr, pr in zip(bet_fracs, bet_priors, strict=True)
    ]
    ml = max(terms)
    assert p_bet == pytest.approx(math.exp(-(ml + math.log(sum(math.exp(t - ml) for t in terms)))), rel=1e-12)

    assert cal_mod._resolve_ltt_lower_grid(None, (0.3, 0.1, 0.2), (0.9,), 10) == (0.1, 0.2, 0.3)
    assert cal_mod._resolve_ltt_lower_grid((0.93, 0.8), None, (0.93, 0.8), 10) == (0.07, 0.2)
    assert cal_mod._resolve_ltt_lower_grid(None, None, (0.5,), 4) == pytest.approx((0.25, 0.5, 0.75))

    assert cal_mod._validate_ltt_max_weight(None, None, is_uniform=True) == 1.0
    assert cal_mod._validate_ltt_max_weight(2.5, None, is_uniform=True) == 2.5
    assert cal_mod._resolve_ltt_weights(None, None, 0) == (None, True, 1.0)
    assert cal_mod._resolve_ltt_weights([], None, 0) == ([], True, 1.0)
    with pytest.raises(ValueError, match="max_weight"):
        certify_ltt_3zone_thresholds([0.1, 0.9], [0, 1], max_weight=0.0)
    _, is_u_eq, mw_eq = cal_mod._resolve_ltt_weights([0.5, 0.5 + 4e-10], None, 2, max_weight=3.0)
    assert is_u_eq is False  # PR43-80: max_weight >> max(ws) must remain non-uniform
    assert mw_eq == 3.0
    _, is_u_true, mw_true = cal_mod._resolve_ltt_weights([0.5, 0.5 + 4e-10], None, 2)
    assert is_u_true is True
    assert mw_true == pytest.approx(0.5 + 4e-10)
    _, is_u_diff, mw_diff = cal_mod._resolve_ltt_weights([0.5, 0.5 + 8e-10], None, 2, max_weight=1.0)
    assert is_u_diff is False
    assert mw_diff == 1.0

    # _fst_certify_tail applies Holm-Bonferroni over all grid points without empty-gap drift
    tail_pairs = [(0.95, 1, 1.0)] * 100 + [(0.90, 1, 1.0)] * 100
    assert cal_mod._fst_certify_tail(
        tail_pairs, (0.99, 0.95, 0.92, 0.90), alpha=0.05, delta_half=0.025, uniform=True, max_weight=1.0, is_upper=True
    ) == [0.95, 0.90]

    cl_x = [[float(i)] for i in range(-10, 10)]
    cl_y = [0] * 10 + [1] * 10
    assert detect_noisy_labels_confident_learning(cl_x, cl_y) == detect_noisy_labels_confident_learning(
        cl_x, cl_y, folds=5, l2=2.0, seed=42
    )

    f1 = cal_mod._stratified_fold_ids([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], 3, seed=1)
    f2 = cal_mod._stratified_fold_ids([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], 3, seed=99)
    assert f1 != f2
    k_zero, c_zero = detect_noisy_labels_confident_learning([[0.0, 5.0]] * 6, [0, 0, 0, 1, 1, 1], folds=3, seed=7)
    assert len(k_zero) == 6
    assert all(0.0 <= c <= 1.0 for c in c_zero)


def test_oasis_f1_propensities_exact_formula_and_floor() -> None:
    probs = [0.01, 0.45, 0.55, 0.99]
    floor = 0.15

    props = compute_oasis_f1_propensities(probs, threshold_p=0.5, exploration_floor=floor)

    assert len(props) == 4
    assert sum(props) == pytest.approx(1.0)
    assert all(p >= floor / len(probs) for p in props)
    assert props[1] > props[0]
    assert props[2] > props[3]

    e_tp = 0.55 + 0.99
    f1_0 = (2.0 * e_tp) / (2.0 + sum(probs))
    w_pos, w_neg = 1.0 - 0.5 * f1_0, 0.5 * f1_0
    u_exp = [
        w_neg * math.sqrt(max(1e-4, 0.01 * 0.99)),
        w_neg * math.sqrt(max(1e-4, 0.45 * 0.55)),
        w_pos * math.sqrt(max(1e-4, 0.55 * 0.45)),
        w_pos * math.sqrt(max(1e-4, 0.99 * 0.01)),
    ]
    u_sum = sum(u_exp)
    expected = [(1.0 - floor) * u / u_sum + floor / 4.0 for u in u_exp]
    assert props == pytest.approx(expected)


def test_oasis_f1_propensities_edge_cases_and_validation() -> None:
    assert compute_oasis_f1_propensities([]) == []
    assert compute_oasis_f1_propensities([0.0, 0.0, 0.0], threshold_p=0.5) == pytest.approx([1.0 / 3.0] * 3)
    boundary = compute_oasis_f1_propensities([-0.2, 0.5, 1.3], threshold_p=0.5, exploration_floor=0.0)
    assert sum(boundary) == pytest.approx(1.0)
    assert boundary[1] > boundary[0]
    assert boundary[1] > boundary[2]

    with pytest.raises(ValueError, match="threshold_p"):
        compute_oasis_f1_propensities([0.5], threshold_p=1.2)
    with pytest.raises(ValueError, match="threshold_p"):
        compute_oasis_f1_propensities([0.5], threshold_p=-0.01)
    with pytest.raises(ValueError, match="exploration_floor"):
        compute_oasis_f1_propensities([0.5], exploration_floor=-0.1)
    with pytest.raises(ValueError, match="exploration_floor"):
        compute_oasis_f1_propensities([0.5], exploration_floor=1.1)


def test_active_inference_metrics_unbiased_under_oasis_sampling() -> None:
    rng = random.Random(123)
    n_pop = 200
    true_probs = [0.05 + 0.90 * (i / (n_pop - 1)) for i in range(n_pop)]
    true_y = [1 if rng.random() < p else 0 for p in true_probs]
    pop_probs = [max(0.01, p - 0.12) for p in true_probs]
    propensities = compute_oasis_f1_propensities(pop_probs, threshold_p=0.5, exploration_floor=0.15)
    true_tp = sum(1 for p, y in zip(pop_probs, true_y, strict=True) if p >= 0.5 and y == 1)
    true_fp = sum(1 for p, y in zip(pop_probs, true_y, strict=True) if p >= 0.5 and y == 0)
    true_fn = sum(1 for p, y in zip(pop_probs, true_y, strict=True) if p < 0.5 and y == 1)
    true_tot = sum(true_y)

    trials = 400
    n_draw = 40
    indices_pop = list(range(n_pop))
    sums = {"tp": 0.0, "fp": 0.0, "fn": 0.0, "total_matches": 0.0}
    for _ in range(trials):
        sampled = rng.choices(indices_pop, weights=propensities, k=n_draw)
        est = estimate_active_inference_metrics(
            pop_probs, sampled, [true_y[i] for i in sampled], [propensities[i] for i in sampled], threshold_p=0.5
        )
        for key in sums:
            sums[key] += est[key]

    assert sums["tp"] / trials == pytest.approx(true_tp, abs=1.5)
    assert sums["fp"] / trials == pytest.approx(true_fp, abs=1.5)
    assert sums["fn"] / trials == pytest.approx(true_fn, abs=1.5)
    assert sums["total_matches"] / trials == pytest.approx(true_tot, abs=1.5)


def test_active_inference_metrics_exact_arithmetic_clamping_and_edges() -> None:
    pop_probs = [0.2, 0.8, 0.6]

    est = estimate_active_inference_metrics(pop_probs, [0, 1], [1, 0], [0.5, 0.5], threshold_p=0.5)
    plug_in = estimate_active_inference_metrics(pop_probs, [], [], [], threshold_p=0.5)
    empty = estimate_active_inference_metrics([], [], [], [])
    zero_den = estimate_active_inference_metrics([0.0, 0.0], [], [], [], threshold_p=0.5)

    assert est["tp"] == pytest.approx(0.6)
    assert est["fp"] == pytest.approx(1.4)
    assert est["fn"] == pytest.approx(1.0)
    assert est["total_matches"] == pytest.approx(1.6)
    assert est["precision"] == pytest.approx(0.6 / 2.0)
    assert est["recall"] == pytest.approx(0.6 / 1.6)
    assert est["f1"] == pytest.approx(1.2 / 3.6)
    assert plug_in["tp"] == pytest.approx(1.4)
    assert empty == {"tp": 0.0, "fp": 0.0, "fn": 0.0, "total_matches": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    assert zero_den == {
        "tp": 0.0,
        "fp": 0.0,
        "fn": 0.0,
        "total_matches": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
    }

    neg_tp = estimate_active_inference_metrics([0.6, 0.6], [0], [0], [0.2], threshold_p=0.5)
    assert neg_tp["tp"] < 0.0
    assert neg_tp["precision"] == 0.0
    assert neg_tp["recall"] == 0.0
    assert neg_tp["f1"] == 0.0

    neg_fp = estimate_active_inference_metrics([0.6, 0.6], [0], [1], [0.2], threshold_p=0.5)
    assert neg_fp["fp"] < 0.0
    assert neg_fp["precision"] == pytest.approx(1.0)
    assert neg_fp["recall"] == pytest.approx(1.0)
    assert neg_fp["f1"] == pytest.approx(1.0)

    neg_fn = estimate_active_inference_metrics([0.4, 0.9], [0], [0], [0.2], threshold_p=0.5)
    assert neg_fn["fn"] < 0.0
    assert neg_fn["recall"] == pytest.approx(1.0)

    with pytest.raises(ValueError, match="equal length"):
        estimate_active_inference_metrics(pop_probs, [0], [1, 0], [0.5])
    with pytest.raises(ValueError, match="Invalid sample index"):
        estimate_active_inference_metrics(pop_probs, [-1], [1], [0.5])
    with pytest.raises(ValueError, match="Invalid sample index"):
        estimate_active_inference_metrics(pop_probs, [3], [1], [0.5])
    with pytest.raises(ValueError, match="non-positive"):
        estimate_active_inference_metrics(pop_probs, [0], [1], [0.0])


def test_confident_learning_detects_flipped_labels() -> None:
    rng = random.Random(7)
    features: list[list[float]] = []
    true_labels: list[int] = []
    for i in range(120):
        y = 1 if i < 60 else 0
        mu = 2.5 if y == 1 else -2.5
        features.append([mu + rng.gauss(0.0, 0.6), mu * 0.8 + rng.gauss(0.0, 0.6)])
        true_labels.append(y)
    flipped_idx = {0, 1, 2, 3, 4, 5, 60, 61, 62, 63, 64, 65}
    noisy_labels = [1 - y if i in flipped_idx else y for i, y in enumerate(true_labels)]

    keep_mask, self_conf = detect_noisy_labels_confident_learning(features, noisy_labels, folds=5, l2=2.0)

    assert len(keep_mask) == 120
    assert len(self_conf) == 120
    flagged = {i for i, keep in enumerate(keep_mask) if not keep}
    recall_flipped = len(flagged & flipped_idx) / len(flipped_idx)
    false_flags = len(flagged - flipped_idx)
    assert recall_flipped >= 0.80
    assert false_flags <= 4
    avg_conf_flipped = sum(self_conf[i] for i in flipped_idx) / len(flipped_idx)
    avg_conf_clean = sum(self_conf[i] for i in range(120) if i not in flipped_idx) / (120 - len(flipped_idx))
    assert avg_conf_flipped < 0.25
    assert avg_conf_clean > 0.80


def test_confident_learning_minority_threshold_below_half_flags_non_match() -> None:
    rng = random.Random(17)
    features: list[list[float]] = []
    labels: list[int] = []
    for _ in range(12):
        features.append([1.5 + rng.gauss(0.0, 0.25), 1.5 + rng.gauss(0.0, 0.25)])
        labels.append(1)
    features.append([1.5, 1.5])
    labels.append(0)
    for _ in range(120):
        features.append([-1.5 + rng.gauss(0.0, 0.25), -1.5 + rng.gauss(0.0, 0.25)])
        labels.append(0)

    keep_mask, self_conf = detect_noisy_labels_confident_learning(features, labels, folds=4, l2=40.0)

    oof_p_flipped = 1.0 - self_conf[12]
    t_1 = sum(self_conf[:12]) / 12.0
    assert t_1 < 0.5
    assert t_1 <= oof_p_flipped < 0.5
    assert keep_mask[12] is False


def test_confident_learning_edge_cases_and_validation() -> None:
    assert detect_noisy_labels_confident_learning([], []) == ([], [])
    keep, conf = detect_noisy_labels_confident_learning([[1.0], [2.0], [3.0]], [1, 1, 1])
    assert keep == [True, True, True]
    assert conf == [1.0, 1.0, 1.0]
    assert detect_noisy_labels_confident_learning([[1.0, 2.0], [3.0, 4.0]], [1, 0]) == ([True, True], [1.0, 1.0])
    assert detect_noisy_labels_confident_learning([[1.0], [2.0], [3.0]], [1, 0, 0]) == (
        [True, True, True],
        [1.0, 1.0, 1.0],
    )
    assert detect_noisy_labels_confident_learning([[1.0], [2.0], [3.0]], [1, 1, 0]) == (
        [True, True, True],
        [1.0, 1.0, 1.0],
    )
    keep4, conf4 = detect_noisy_labels_confident_learning([[-3.0], [-2.5], [2.5], [3.0]], [0, 0, 1, 1], folds=2)
    assert len(keep4) == 4
    assert all(0.0 < c < 1.0 for c in conf4)

    with pytest.raises(ValueError, match="Invalid"):
        detect_noisy_labels_confident_learning([[1.0]], [1, 0])
    with pytest.raises(ValueError, match="Invalid"):
        detect_noisy_labels_confident_learning([[1.0], [2.0]], [1, 0], folds=1)
    with pytest.raises(ValueError, match="Invalid"):
        detect_noisy_labels_confident_learning([[1.0], [2.0]], [1, 0], l2=-1.0)


def test_noise_aware_beta_calibration_recovers_curve_under_label_noise() -> None:
    rng = random.Random(99)
    n = 600
    raw_probs = [0.02 + 0.96 * (i / (n - 1)) for i in range(n)]
    true_a, true_b, true_c, true_eta = 1.6, 0.9, -0.4, 0.15
    true_q = apply_beta_calibration(raw_probs, true_a, true_b, true_c)
    noisy_y = [1 if rng.random() < ((1.0 - true_eta) * q + true_eta * (1.0 - q)) else 0 for q in true_q]

    a_hat, b_hat, c_hat, eta_hat = fit_noise_aware_beta_calibration(raw_probs, noisy_y, max_eta=0.30)
    cal_q = apply_beta_calibration(raw_probs, a_hat, b_hat, c_hat)

    assert a_hat >= 0.0
    assert b_hat >= 0.0
    assert 0.05 <= eta_hat <= 0.25
    mae_cal = sum(abs(c - t) for c, t in zip(cal_q, true_q, strict=True)) / n
    mae_raw = sum(abs(r - t) for r, t in zip(raw_probs, true_q, strict=True)) / n
    assert mae_cal < mae_raw
    assert mae_cal < 0.06
    assert all(cal_q[i] <= cal_q[i + 1] + 1e-12 for i in range(n - 1))


def test_noise_aware_beta_calibration_edges_and_validation() -> None:
    assert fit_noise_aware_beta_calibration([], []) == (1.0, 1.0, 0.0, 0.0)
    assert apply_beta_calibration([], 1.0, 1.0, 0.0) == []
    _, _, _, eta_zero = fit_noise_aware_beta_calibration([0.1, 0.2, 0.8, 0.9] * 10, [0, 0, 1, 1] * 10, max_eta=0.0)
    assert eta_zero == 0.0

    with pytest.raises(ValueError, match="max_eta"):
        fit_noise_aware_beta_calibration([0.5], [1], max_eta=0.5)
    with pytest.raises(ValueError, match="max_eta"):
        fit_noise_aware_beta_calibration([0.5], [1], max_eta=-0.01)
    with pytest.raises(ValueError, match="length"):
        fit_noise_aware_beta_calibration([0.5, 0.6], [1])


def test_certify_ltt_3zone_thresholds_certifies_clean_zones() -> None:
    cal_probs = (
        [0.02 + 0.16 * (i / 199) for i in range(200)]
        + [0.40 + 0.20 * (i / 39) for i in range(40)]
        + [0.82 + 0.16 * (i / 199) for i in range(200)]
    )
    labels = [0] * 200 + [i % 2 for i in range(40)] + [1] * 200

    res = certify_ltt_3zone_thresholds(cal_probs, labels, alpha_fdr=0.05, alpha_fnr=0.05, delta=0.05)

    assert res is not None
    tau_lo, tau_hi = res
    assert 0.0 < tau_lo < tau_hi < 1.0
    auto_pos = [y for p, y in zip(cal_probs, labels, strict=True) if p >= tau_hi]
    auto_neg = [y for p, y in zip(cal_probs, labels, strict=True) if p <= tau_lo]
    assert len(auto_pos) >= 162
    assert len(auto_neg) >= 162
    assert sum(1 - y for y in auto_pos) / len(auto_pos) <= 0.05
    assert sum(y for y in auto_neg) / len(auto_neg) <= 0.05


def test_certify_ltt_strict_separation_bonferroni_and_boundary() -> None:
    sep_probs = [0.49] * 200 + [0.51] * 200
    sep_labels = [0] * 200 + [1] * 200
    sep_res = certify_ltt_3zone_thresholds(sep_probs, sep_labels, alpha_fdr=0.05, alpha_fnr=0.05, delta=0.05)
    assert sep_res == (0.49, 0.51)

    bnd_probs = [0.20] * 200 + [0.79] * 40 + [0.80] * 200
    bnd_labels = [0] * 200 + [0] * 40 + [1] * 200
    bnd_res = certify_ltt_3zone_thresholds(bnd_probs, bnd_labels, alpha_fdr=0.05, alpha_fnr=0.05, delta=0.05)
    assert bnd_res is not None
    assert bnd_res[1] == 0.80
    assert bnd_res[0] >= 0.20

    reject_probs = [0.05] * 200 + [0.95] * 100
    reject_labels = [0] * 200 + [0] + [1] * 99
    assert certify_ltt_3zone_thresholds(reject_probs, reject_labels, alpha_fdr=0.05, alpha_fnr=0.05, delta=0.05) is None

    reject_lo_probs = [0.05] * 100 + [0.95] * 200
    reject_lo_labels = [1] + [0] * 99 + [1] * 200
    assert (
        certify_ltt_3zone_thresholds(reject_lo_probs, reject_lo_labels, alpha_fdr=0.05, alpha_fnr=0.05, delta=0.05)
        is None
    )

    accept_probs = [0.05] * 220 + [0.95] * 220
    accept_labels = [0] * 220 + [0] + [1] * 219
    accept_res = certify_ltt_3zone_thresholds(accept_probs, accept_labels, alpha_fdr=0.05, alpha_fnr=0.05, delta=0.05)
    assert accept_res is not None
    assert accept_res[0] <= 0.49 < 0.51 <= accept_res[1]


def test_certify_ltt_3zone_thresholds_power_guardrail_and_edges() -> None:
    small_probs = [0.05] * 250 + [0.95] * 250
    small_labels = [0] * 250 + [1] * 250
    large_probs = [0.05] * 500 + [0.95] * 500
    large_labels = [0] * 500 + [1] * 500
    noisy_probs = [0.1, 0.9] * 100
    noisy_labels = [1, 0] * 100

    assert certify_ltt_3zone_thresholds(small_probs, small_labels, alpha_fdr=0.02, alpha_fnr=0.05) is None
    assert certify_ltt_3zone_thresholds(small_probs, small_labels, alpha_fdr=0.05, alpha_fnr=0.02) is None
    assert certify_ltt_3zone_thresholds(large_probs, large_labels, alpha_fdr=0.02, alpha_fnr=0.02) is not None
    assert certify_ltt_3zone_thresholds(noisy_probs, noisy_labels, alpha_fdr=0.05, alpha_fnr=0.05) is None
    assert certify_ltt_3zone_thresholds([], []) is None
    upper_only_probs = [0.05] * 100 + [0.95] * 100
    upper_only_labels = [1] * 100 + [1] * 100
    assert certify_ltt_3zone_thresholds(upper_only_probs, upper_only_labels) is None

    with pytest.raises(ValueError, match="equal length"):
        certify_ltt_3zone_thresholds([0.5], [1, 0])
    with pytest.raises(ValueError, match="alpha_fdr"):
        certify_ltt_3zone_thresholds([0.5], [1], alpha_fdr=0.0)
    with pytest.raises(ValueError, match="alpha_fdr"):
        certify_ltt_3zone_thresholds([0.5], [1], alpha_fdr=1.0)
    with pytest.raises(ValueError, match="alpha_fnr"):
        certify_ltt_3zone_thresholds([0.5], [1], alpha_fnr=0.0)
    with pytest.raises(ValueError, match="alpha_fnr"):
        certify_ltt_3zone_thresholds([0.5], [1], alpha_fnr=1.0)
    with pytest.raises(ValueError, match="delta"):
        certify_ltt_3zone_thresholds([0.5], [1], delta=0.0)
    with pytest.raises(ValueError, match="delta"):
        certify_ltt_3zone_thresholds([0.5], [1], delta=1.0)


def test_math_and_calibration_helpers_exact_behavior() -> None:
    assert review_mod._clip_prob(-0.5) == pytest.approx(1e-6)
    assert review_mod._clip_prob(1.5) == pytest.approx(1.0 - 1e-6)
    assert review_mod._clip_prob(0.37) == pytest.approx(0.37)
    assert review_mod._clip_prob(0.0, 1e-3) == pytest.approx(1e-3)

    assert review_mod._sigmoid(0.0) == pytest.approx(0.5)
    assert review_mod._sigmoid(2.0) == pytest.approx(1.0 / (1.0 + math.exp(-2.0)))
    assert review_mod._sigmoid(-2.0) == pytest.approx(math.exp(-2.0) / (1.0 + math.exp(-2.0)))
    assert review_mod._sigmoid(1000.0) == pytest.approx(1.0)
    assert review_mod._sigmoid(-1000.0) == pytest.approx(0.0)

    sol2 = review_mod._solve_linear_system([[0.0, 2.0], [3.0, 1.0]], [4.0, 5.0])
    assert sol2 == pytest.approx([1.0, 2.0])
    sol3 = review_mod._solve_linear_system([[2.0, 1.0, -1.0], [-3.0, -1.0, 2.0], [-2.0, 1.0, 2.0]], [8.0, -11.0, -3.0])
    assert sol3 == pytest.approx([2.0, 3.0, -1.0])
    sol_sing = review_mod._solve_linear_system([[0.0, 0.0], [0.0, 2.0]], [1.0, 4.0])
    assert sol_sing == pytest.approx([0.0, 2.0])

    xs = [[-2.0, 0.5], [-1.0, -0.5], [1.0, 0.5], [2.0, -0.5], [3.0, 1.0], [-3.0, -1.0]]
    ys = [0, 0, 1, 1, 1, 0]
    theta = review_mod._fit_l2_logistic(xs, ys, l2=1.5)
    grad, hess = review_mod._logistic_grad_hess(xs, ys, theta, [1e-6, 1.5, 1.5])
    assert all(abs(g) < 1e-5 for g in grad)
    assert hess[0][1] == pytest.approx(hess[1][0])
    assert hess[1][2] == pytest.approx(hess[2][1])

    assert review_mod._binom_cdf_le(0, 0, 0.05) == 1.0
    assert review_mod._binom_cdf_le(-1, 0, 0.05) == 1.0
    assert review_mod._binom_cdf_le(5, 5, 0.05) == 1.0
    assert review_mod._binom_cdf_le(6, 5, 0.05) == 1.0
    assert review_mod._binom_cdf_le(-1, 5, 0.05) == 0.0
    assert review_mod._binom_cdf_le(0, 5, 0.3) == pytest.approx(0.7**5)
    expected_cdf = sum(math.comb(5, j) * (0.3**j) * (0.7 ** (5 - j)) for j in range(3))
    assert review_mod._binom_cdf_le(2, 5, 0.3) == pytest.approx(expected_cdf)

    lp = [math.log(0.2), math.log(0.8)]
    l1p = [math.log(0.8), math.log(0.2)]
    ys_f = [0.0, 1.0]
    base_nll = review_mod._beta_nll((1.0, 1.0, 0.0, 0.0), lp, l1p, ys_f, 0.3)
    assert base_nll == pytest.approx(-math.log(0.8))
    assert review_mod._beta_nll((-0.5, 1.0, 0.0, 0.0), lp, l1p, ys_f, 0.3) > base_nll + 2000.0
    assert review_mod._beta_nll((1.0, -0.5, 0.0, 0.0), lp, l1p, ys_f, 0.3) > base_nll + 2000.0
    assert review_mod._beta_nll((1.0, 1.0, 0.0, -0.2), lp, l1p, ys_f, 0.3) > base_nll + 300.0
    assert review_mod._beta_nll((1.0, 1.0, 0.0, 0.5), lp, l1p, ys_f, 0.3) > base_nll + 300.0
    assert review_mod._beta_nll((1.0, 1.0, 0.0, 0.0), lp, l1p, [1.0, 0.0], 0.3) > base_nll


def test_w3_isfinite_bool_guards_and_max_population_caps() -> None:
    """Verify W3-S2-08 non-finite/bool guards and W3-S3-01 max_population caps across Stack B & C."""
    for bad in (float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError, match="must be"):
            compute_oasis_f1_propensities([bad, 0.5])
        with pytest.raises(ValueError, match="must be"):
            estimate_active_inference_metrics([bad, 0.5], [], [], [])
        with pytest.raises(ValueError, match="must be"):
            estimate_active_inference_metrics([0.5, 0.6], [0], [1], [bad])
        with pytest.raises(ValueError, match="must be"):
            detect_noisy_labels_confident_learning([[bad], [1.0]], [0, 1])
        with pytest.raises(ValueError, match="must be"):
            apply_beta_calibration([bad], 1.0, 1.0, 0.0)
        with pytest.raises(ValueError, match="must be"):
            apply_beta_calibration([0.5], bad, 1.0, 0.0)
        with pytest.raises(ValueError, match="must be"):
            fit_noise_aware_beta_calibration([bad], [1])
        with pytest.raises(ValueError, match="must be"):
            certify_ltt_3zone_thresholds([bad] * 100 + [0.95] * 100, [0] * 100 + [1] * 100)

    with pytest.raises(ValueError, match="max_population"):
        compute_oasis_f1_propensities([], max_population=0)
    with pytest.raises(ValueError, match="max_population"):
        estimate_active_inference_metrics([], [], [], [], max_population=0)
    with pytest.raises(ValueError, match="max_population"):
        compute_oasis_f1_propensities([0.2, 0.8, 0.5], max_population=2)
    with pytest.raises(ValueError, match="max_population"):
        estimate_active_inference_metrics([0.2, 0.8, 0.5], [], [], [], max_population=2)
    with pytest.raises(ValueError, match="Invalid sample index"):
        estimate_active_inference_metrics([], [0], [1], [0.5])
    with pytest.raises(ValueError, match="must be"):
        estimate_active_inference_metrics([0.5], [True], [1], [0.5])
    with pytest.raises(ValueError, match="Invalid"):
        detect_noisy_labels_confident_learning([[1.0], [1.0, 2.0]], [0, 1])
    with pytest.raises(ValueError, match="eps"):
        review_mod._clip_prob(0.5, 0.0)
    with pytest.raises(ValueError, match="max_population"):
        compute_oasis_f1_propensities([0.5], max_population="1")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="folds"):
        detect_noisy_labels_confident_learning([[1.0], [2.0]], [0, 1], folds="2")  # type: ignore[arg-type]


def test_w3_stack_bc_inclusive_endpoints_and_boundary_thresholds() -> None:
    """Verify inclusive endpoint validation and exact boundary thresholds across Stack B & C."""
    assert compute_oasis_f1_propensities([0.5], threshold_p=0.0, max_population=1) == pytest.approx([1.0])
    assert compute_oasis_f1_propensities([0.5], threshold_p=1.0, max_population=1) == pytest.approx([1.0])
    assert compute_oasis_f1_propensities([0.2, 0.8], exploration_floor=1.0, max_population=2) == pytest.approx(
        [0.5, 0.5]
    )
    assert estimate_active_inference_metrics([0.5], [], [], [], threshold_p=0.0, max_population=1)[
        "tp"
    ] == pytest.approx(0.5)
    assert estimate_active_inference_metrics([0.5], [], [], [], threshold_p=1.0, max_population=1)[
        "fn"
    ] == pytest.approx(0.5)
    assert estimate_active_inference_metrics([0.2, 0.8], [], [], [], max_population=2)["tp"] == pytest.approx(0.8)
    assert apply_beta_calibration([0.5], 1.0, 1.0, 0.8) == pytest.approx([review_mod._sigmoid(0.8)])
    with pytest.raises(ValueError, match="eps"):
        review_mod._clip_prob(0.5, 0.5)
    p_eq_thr = compute_oasis_f1_propensities([0.5, 0.2], threshold_p=0.5, exploration_floor=0.0)
    assert p_eq_thr[0] > p_eq_thr[1]
    eq_est = estimate_active_inference_metrics([0.5, 0.2], [0], [1], [1.0], threshold_p=0.5)
    assert eq_est["tp"] == pytest.approx(1.0)
    assert eq_est["fn"] == pytest.approx(0.2)
    assert detect_noisy_labels_confident_learning([[1.0], [2.0]], [0, 1], l2=0.0) == ([True, True], [1.0, 1.0])


def test_certify_ltt_custom_upper_grid_and_uniform_sample_weights() -> None:
    """Verify W3-S3-04: custom fine-tail upper_grid (>0.99) and sample_weights uniform i.i.d. validation."""
    fine_probs = [0.001] * 100 + [0.008] * 30 + [0.992] * 30 + [0.997] * 100
    fine_labels = [0] * 100 + [1] * 30 + [0] * 30 + [1] * 100
    res_fine = certify_ltt_3zone_thresholds(
        fine_probs, fine_labels, upper_grid=(0.999, 0.995, 0.99), sample_weights=[2.5] * len(fine_probs)
    )
    assert res_fine == (0.001, 0.995)
    assert certify_ltt_3zone_thresholds([], [], sample_weights=[]) is None

    with pytest.raises(ValueError, match="upper_grid"):
        certify_ltt_3zone_thresholds([0.1, 0.9], [0, 1], upper_grid=[])
    with pytest.raises(ValueError, match="upper_grid"):
        certify_ltt_3zone_thresholds([0.1, 0.9], [0, 1], upper_grid=[0.0, 0.95])
    with pytest.raises(ValueError, match="upper_grid"):
        certify_ltt_3zone_thresholds([0.1, 0.9], [0, 1], upper_grid=[1.0])
    with pytest.raises(ValueError, match="grid_steps"):
        certify_ltt_3zone_thresholds([0.1, 0.9], [0, 1], grid_steps=1)
    with pytest.raises(ValueError, match="equal length"):
        certify_ltt_3zone_thresholds([0.1, 0.9], [0, 1], sample_weights=[1.0])
    with pytest.raises(ValueError, match="strictly positive"):
        certify_ltt_3zone_thresholds([0.1, 0.9], [0, 1], sample_weights=[0.0, 0.0])
    with pytest.raises(ValueError, match="only one"):
        certify_ltt_3zone_thresholds([0.1, 0.9], [0, 1], weights=[1.0, 1.0], sample_weights=[1.0, 1.0])


def test_certify_ltt_configurable_grid_skewed_thresholds_and_importance_weights() -> None:
    """Verify PR 0.5-05: full (0, 1) grid allowing tau_hi <= 0.50 / tau_lo >= 0.50, grid_steps, and importance-weighted holdouts."""
    low_probs = [0.05] * 160 + [0.35] * 160
    low_labels = [0] * 160 + [1] * 160
    res_low = certify_ltt_3zone_thresholds(low_probs, low_labels, grid_steps=20)
    assert res_low is not None
    assert res_low[0] <= res_low[1] <= 0.50
    assert 0.05 <= res_low[0] <= res_low[1] == pytest.approx(0.35)

    high_probs = [0.60] * 160 + [0.95] * 160
    high_labels = [0] * 160 + [1] * 160
    res_high = certify_ltt_3zone_thresholds(high_probs, high_labels, grid_steps=20)
    assert res_high is not None
    assert 0.50 <= res_high[0] <= res_high[1]
    assert res_high[0] >= 0.60
    assert res_high[0] <= res_high[1] <= 0.95

    res_custom = certify_ltt_3zone_thresholds(
        low_probs, low_labels, upper_grid=(0.45, 0.35, 0.25), lower_grid=(0.05, 0.15, 0.25)
    )
    assert res_custom is not None
    assert 0.05 <= res_custom[0] <= res_custom[1] == pytest.approx(0.35)

    # Importance-weighted stratified holdout (non-uniform Horvitz-Thompson weights require deterministic max_weight >= max(weights))
    wt_probs = [0.05] * 260 + [0.50] * 20 + [0.95] * 260
    wt_labels = [0] * 260 + [i % 2 for i in range(20)] + [1] * 260
    wt_vals = [1.0] * 130 + [2.0] * 130 + [1.5] * 20 + [1.0] * 130 + [2.0] * 130
    res_wt = certify_ltt_3zone_thresholds(wt_probs, wt_labels, weights=wt_vals, max_weight=2.0)
    assert res_wt is not None
    assert 0.0 < res_wt[0] <= res_wt[1] < 1.0

    # Single massive-weight outlier collapses effective sample size -> refuses to certify
    dom_weights = [1000.0] + [1.0] * 259 + [1.0] * 20 + [1000.0] + [1.0] * 259
    assert certify_ltt_3zone_thresholds(wt_probs, wt_labels, weights=dom_weights, max_weight=1000.0) is None

    # IEEE 754 complement boundary: 1.0 - 0.07 == 0.9299999999999999 < 0.93 must NOT drop p = 0.07
    p07_probs = [0.07] * 200 + [0.08] * 40 + [0.92] * 40 + [0.93] * 200
    p07_labels = [0] * 200 + [1] * 40 + [0] * 40 + [1] * 200
    res_p07 = certify_ltt_3zone_thresholds(p07_probs, p07_labels, grid_steps=100)
    assert res_p07 is not None
    assert res_p07[0] == pytest.approx(0.07)
    assert res_p07[1] == pytest.approx(0.93)

    # Auditor-W2 regression: no empty-gap drift across (0.10, 0.90) with a single 0.20 non-match outlier
    gap_probs = [0.90] * 200 + [0.10] * 200 + [0.20]
    gap_labels = [1] * 200 + [0] * 200 + [0]
    res_gap = certify_ltt_3zone_thresholds(gap_probs, gap_labels, alpha_fdr=0.05, alpha_fnr=0.05, delta=0.05)
    assert res_gap is not None
    assert res_gap[0] <= res_gap[1]

    # Auditor-W2 symmetric outlier regression: prefix selection avoids crossing tau_lo > tau_hi
    sym_probs = [0.90] * 200 + [0.80] + [0.20] + [0.10] * 200
    sym_labels = [1] * 200 + [1] + [0] + [0] * 200
    res_sym = certify_ltt_3zone_thresholds(sym_probs, sym_labels, alpha_fdr=0.05, alpha_fnr=0.05, delta=0.05)
    assert res_sym is not None
    assert res_sym[0] <= res_sym[1]

    # High-weight error in auto-accept zone exceeds weighted alpha_fdr -> refuses to certify
    err_labels = [0] * 260 + [i % 2 for i in range(20)] + [0] + [1] * 259
    err_weights = [1.0] * 260 + [1.0] * 20 + [50.0] + [1.0] * 259
    assert certify_ltt_3zone_thresholds(wt_probs, err_labels, weights=err_weights, max_weight=50.0) is None


def test_certify_ltt_max_weight_validation_and_direct_lower_tail() -> None:
    """Verify #35 #1/#12: non-uniform weights require max_weight >= max(weights) and upper_grid=(0.93,) keeps p=0.07."""
    wt_probs = [0.05] * 120 + [0.95] * 120
    wt_labels = [0] * 120 + [1] * 120
    wt_vals = [1.0] * 120 + [2.0] * 120
    with pytest.raises(ValueError, match="max_weight is required"):
        certify_ltt_3zone_thresholds(wt_probs, wt_labels, weights=wt_vals)
    with pytest.raises(ValueError, match="max_weight must be >= max"):
        certify_ltt_3zone_thresholds(wt_probs, wt_labels, weights=wt_vals, max_weight=1.5)
    with pytest.raises(ValueError, match="strictly positive"):
        certify_ltt_3zone_thresholds(wt_probs, wt_labels, weights=wt_vals, max_weight=0.0)

    p07_probs = [0.07] * 100 + [0.08] * 30 + [0.92] * 30 + [0.93] * 100
    p07_labels = [0] * 100 + [1] * 30 + [0] * 30 + [1] * 100
    res_p07_upper_only = certify_ltt_3zone_thresholds(p07_probs, p07_labels, upper_grid=(0.93,))
    assert res_p07_upper_only is not None
    assert res_p07_upper_only[0] == pytest.approx(0.07)
    assert res_p07_upper_only[1] == pytest.approx(0.93)


@given(
    probs=st.lists(st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False), min_size=1, max_size=25),
    floor=st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False),
    a=st.floats(0.0, 4.0, allow_nan=False, allow_infinity=False),
    b=st.floats(0.0, 4.0, allow_nan=False, allow_infinity=False),
    c=st.floats(-3.0, 3.0, allow_nan=False, allow_infinity=False),
    n_clean=st.integers(min_value=60, max_value=110),
)
@settings(max_examples=capped_examples(40), deadline=None)
def test_property_oasis_beta_calibration_and_ltt_invariants(
    probs: list[float], floor: float, a: float, b: float, c: float, n_clean: int
) -> None:
    """Property (W3-S3-06): OASIS propensities sum to 1 & >= floor/n, beta calibration is monotone, and LTT certifies tau_lo < tau_hi."""
    props = compute_oasis_f1_propensities(probs, threshold_p=0.5, exploration_floor=floor)
    assert len(props) == len(probs)
    assert sum(props) == pytest.approx(1.0, abs=1e-9)
    assert all(p >= (floor / len(probs)) - 1e-12 for p in props)

    sorted_raw = sorted(probs)
    cal = apply_beta_calibration(sorted_raw, a, b, c)
    assert all(0.0 <= q <= 1.0 for q in cal)
    assert all(cal[i] <= cal[i + 1] + 1e-12 for i in range(len(cal) - 1))

    ltt_res = certify_ltt_3zone_thresholds([0.02] * n_clean + [0.98] * n_clean, [0] * n_clean + [1] * n_clean)
    if ltt_res is not None:
        tau_lo, tau_hi = ltt_res
        assert 0.0 <= tau_lo < tau_hi <= 1.0


@given(
    scale_exp=st.floats(min_value=-100.0, max_value=160.0, allow_nan=False, allow_infinity=False),
    l2=st.sampled_from([0.0, 0.5, 2.0]),
    seed=st.integers(min_value=0, max_value=5000),
    collinear=st.booleans(),
)
@settings(max_examples=capped_examples(40), deadline=None)
def test_cleanlab_scale_collinear_and_seed_hypothesis(scale_exp: float, l2: float, seed: int, collinear: bool) -> None:
    """Wave 2 Hypothesis: Cleanlab produces finite self_conf in [0, 1] across 1e-100..1e160, collinear columns, l2=0, and seeds."""
    scale = 10.0**scale_exp
    base = [-2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0]
    feats = [[b * scale, (2.0 * b * scale) if collinear else (b * b)] for b in base]
    labels = [0, 0, 0, 0, 1, 1, 1, 1]
    mask1, conf1 = detect_noisy_labels_confident_learning(feats, labels, folds=3, l2=l2, seed=seed)
    mask2, conf2 = detect_noisy_labels_confident_learning(feats, labels, folds=3, l2=l2, seed=seed)
    assert mask1 == mask2
    assert conf1 == conf2
    assert len(conf1) == len(labels)
    assert all(math.isfinite(c) and 0.0 <= c <= 1.0 for c in conf1)


@given(
    raw_probs=st.lists(
        st.floats(min_value=0.01, max_value=0.99, allow_nan=False, allow_infinity=False), min_size=12, max_size=30
    ),
    max_eta=st.floats(min_value=0.0, max_value=0.4, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=5000),
)
@settings(max_examples=capped_examples(30), deadline=None)
def test_beta_calibration_and_ltt_permutation_hypothesis(raw_probs: list[float], max_eta: float, seed: int) -> None:
    """Wave 2 Hypothesis: Beta calibration beats identity NLL and stays monotone; LTT is permutation-invariant and refuses dominated max_weight."""
    import fused_engine.review.calibration as cal_mod

    rng = random.Random(seed)
    ys = [1 if p >= 0.5 else 0 for p in raw_probs]
    a, b, c, e01, e10 = cal_mod.fit_asymmetric_beta_calibration(raw_probs, ys, max_eta=max_eta)
    a_sym, b_sym, c_sym, eta = fit_noise_aware_beta_calibration(raw_probs, ys, max_eta=max_eta)
    assert (a_sym, b_sym, c_sym) == (a, b, c)
    assert eta == pytest.approx(0.5 * (e01 + e10), abs=1e-12)
    assert a >= 0.0
    assert b >= 0.0
    assert 0.0 <= e01 <= max_eta + 1e-12
    assert 0.0 <= e10 <= max_eta + 1e-12
    assert 0.0 <= eta <= max_eta + 1e-12
    clipped = [review_mod._clip_prob(p) for p in raw_probs]
    lp = [math.log(p) for p in clipped]
    l1p = [math.log(1.0 - p) for p in clipped]
    yf = [float(y) for y in ys]
    assert (
        cal_mod._beta_nll((a, b, c, e01, e10), lp, l1p, yf, max_eta)
        <= cal_mod._beta_nll((1.0, 1.0, 0.0, 0.0, 0.0), lp, l1p, yf, max_eta) + 1e-7
    )
    sorted_p = sorted(raw_probs)
    cal_sorted = apply_beta_calibration(sorted_p, a, b, c)
    assert all(cal_sorted[i] <= cal_sorted[i + 1] + 1e-12 for i in range(len(cal_sorted) - 1))

    # LTT permutation invariance on weighted data & refusal under massive max_weight
    probs_w = [0.05] * 260 + [0.95] * 260
    labels_w = [0] * 260 + [1] * 260
    weights_w = [1.0] * 130 + [2.0] * 130 + [1.0] * 130 + [2.0] * 130
    order = list(range(len(probs_w)))
    rng.shuffle(order)
    res_orig = certify_ltt_3zone_thresholds(probs_w, labels_w, weights=weights_w, max_weight=2.0)
    res_perm = certify_ltt_3zone_thresholds(
        [probs_w[i] for i in order], [labels_w[i] for i in order], weights=[weights_w[i] for i in order], max_weight=2.0
    )
    assert res_orig == res_perm
    assert res_orig is not None
    assert 0.0 < res_orig[0] <= res_orig[1] < 1.0
    assert certify_ltt_3zone_thresholds(probs_w, labels_w, weights=weights_w, max_weight=10_000.0) is None


def _draw_ltt_rare_heavy_null(rng: random.Random) -> tuple[list[float], list[int], list[float]]:
    ps, ys, ws = [0.05] * 100, [0] * 100, [100.0] * 100
    for _ in range(100):
        ps.append(0.95)
        if rng.random() < 0.005:
            ws.append(100.0)
            ys.append(0)
        else:
            ws.append(1.0 if rng.random() < 0.5 else 1.01)
            ys.append(1)
    return ps, ys, ws


def _draw_ltt_boundary_weighted_null(rng: random.Random) -> tuple[list[float], list[int], list[float]]:
    ps, ys, ws = [0.05] * 120, [0] * 120, [20.0] * 120
    # W in {1, 20} (p=0.5 each => E[W]=10.5), P(E=1|W=20)=0.0525 => true FDR = 0.05
    for _ in range(200):
        ps.append(0.95)
        w = 20.0 if rng.random() < 0.5 else 1.0
        err = 1 if (w == 20.0 and rng.random() < 0.0525) else 0
        ws.append(w)
        ys.append(1 - err)
    return ps, ys, ws


def _mc_ltt_rate(
    r_reps: int, draw_fn: Callable[[], tuple[list[float], list[int], list[float] | None, float | None]], delta: float
) -> float:
    hits = 0
    for _ in range(r_reps):
        ps, ys, ws, mw = draw_fn()
        if (
            certify_ltt_3zone_thresholds(ps, ys, alpha_fdr=0.05, alpha_fnr=0.05, delta=delta, weights=ws, max_weight=mw)
            is not None
        ):
            hits += 1
    return hits / r_reps


def test_ltt_weighted_monte_carlo_fwer_heterogeneous_nulls() -> None:
    """Commit-gate MC (R=300): weighted LTT satisfies FWER<=delta+3*SE on heterogeneous/boundary nulls and >=0.90 power on clean data."""
    rng = random.Random(202607)
    r_reps = 300
    delta = 0.05
    se = math.sqrt(delta * (1.0 - delta) / r_reps)

    fa_rare = _mc_ltt_rate(r_reps, lambda: (*_draw_ltt_rare_heavy_null(rng), 100.0), delta)
    assert fa_rare <= delta + 3.0 * se

    fa_bnd = _mc_ltt_rate(r_reps, lambda: (*_draw_ltt_boundary_weighted_null(rng), 20.0), delta)
    assert fa_bnd <= delta + 3.0 * se

    fa_unw = _mc_ltt_rate(
        r_reps,
        lambda: (
            [0.05] * 150 + [0.95] * 150,
            [1 if rng.random() < 0.05 else 0 for _ in range(150)]
            + [0 if rng.random() < 0.05 else 1 for _ in range(150)],
            None,
            None,
        ),
        delta,
    )
    assert fa_unw <= delta + 3.0 * se

    power = _mc_ltt_rate(
        r_reps,
        lambda: (
            [0.05] * 260 + [0.95] * 260,
            [0] * 260 + [1] * 260,
            [1.0 if rng.random() < 0.5 else 2.0 for _ in range(520)],
            2.0,
        ),
        delta,
    )
    assert power >= 0.90


def _brier_and_ece(probs: list[float], ys: list[int], bins: int = 10) -> tuple[float, float]:
    n = len(probs)
    brier = sum((p - y) ** 2 for p, y in zip(probs, ys, strict=True)) / n
    bkts: list[list[tuple[float, int]]] = [[] for _ in range(bins)]
    for p, y in zip(probs, ys, strict=True):
        bkts[min(bins - 1, max(0, int(p * bins)))].append((p, y))
    ece = sum((len(b) / n) * abs(sum(p for p, _ in b) / len(b) - sum(y for _, y in b) / len(b)) for b in bkts if b)
    return brier, ece


def test_cleanlab_and_beta_calibration_monte_carlo_recovery() -> None:
    """Commit-gate MC (R=200): Cleanlab recalls >=75% of 15% flipped labels and noise-aware Beta calibration lowers OOS ECE/Brier."""
    rng = random.Random(202608)
    r_reps = 200
    recalls: list[float] = []
    fprs: list[float] = []
    brier_raw_sum = brier_cal_sum = ece_raw_sum = ece_cal_sum = 0.0

    for _ in range(r_reps):
        n_half = 80
        feats = [[rng.gauss(-3.0, 0.7)] for _ in range(n_half)] + [[rng.gauss(3.0, 0.7)] for _ in range(n_half)]
        y_true = [0] * n_half + [1] * n_half
        flipped = [rng.random() < 0.15 for _ in range(2 * n_half)]
        y_obs = [1 - y if fl else y for y, fl in zip(y_true, flipped, strict=True)]
        keep_mask, _ = detect_noisy_labels_confident_learning(feats, y_obs, folds=5, l2=1.0, seed=rng.randrange(10_000))
        n_flip = sum(flipped)
        n_clean = len(flipped) - n_flip
        if n_flip > 0:
            recalls.append(sum(1 for k, fl in zip(keep_mask, flipped, strict=True) if (not k) and fl) / n_flip)
        if n_clean > 0:
            fprs.append(sum(1 for k, fl in zip(keep_mask, flipped, strict=True) if (not k) and (not fl)) / n_clean)

        # Noise-aware Beta calibration on miscalibrated probabilities (true a=2.5, b=1.5, c=-1.2, eta=0.10)
        raw_tr = [rng.uniform(0.05, 0.95) for _ in range(70)]
        q_tr = apply_beta_calibration(raw_tr, 2.5, 1.5, -1.2)
        y_tr = [1 if rng.random() < (0.90 * q + 0.10 * (1.0 - q)) else 0 for q in q_tr]
        a_hat, b_hat, c_hat, _ = fit_noise_aware_beta_calibration(raw_tr, y_tr, max_eta=0.25)

        raw_te = [rng.uniform(0.05, 0.95) for _ in range(80)]
        q_te = apply_beta_calibration(raw_te, 2.5, 1.5, -1.2)
        y_te = [1 if rng.random() < q else 0 for q in q_te]
        cal_te = apply_beta_calibration(raw_te, a_hat, b_hat, c_hat)
        br_r, ec_r = _brier_and_ece(raw_te, y_te)
        br_c, ec_c = _brier_and_ece(cal_te, y_te)
        brier_raw_sum += br_r
        brier_cal_sum += br_c
        ece_raw_sum += ec_r
        ece_cal_sum += ec_c

    assert (sum(recalls) / len(recalls)) >= 0.75
    assert (sum(fprs) / len(fprs)) <= 0.12
    assert (brier_cal_sum / r_reps) < (brier_raw_sum / r_reps)
    assert (ece_cal_sum / r_reps) < (ece_raw_sum / r_reps)


def test_oasis_duckdb_order_by_validation_and_determinism(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify compute_oasis_f1_propensities_duckdb order_by validation, row_idx ordering, and parity."""
    import duckdb
    import sqlglot

    from fused_engine.review import compute_oasis_f1_propensities_duckdb

    probs = [0.1, 0.45, 0.85]
    expected_asc = compute_oasis_f1_propensities(probs, threshold_p=0.5, exploration_floor=0.15)
    expected_desc = compute_oasis_f1_propensities(list(reversed(probs)), threshold_p=0.5, exploration_floor=0.15)

    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE pop_fwd (id INT, match_probability DOUBLE)")
        con.executemany("INSERT INTO pop_fwd VALUES (?, ?)", list(enumerate(probs)))
        con.execute("CREATE TABLE pop_rev (id INT, match_probability DOUBLE)")
        con.executemany("INSERT INTO pop_rev VALUES (?, ?)", list(reversed(list(enumerate(probs)))))

        t_none, n_none = compute_oasis_f1_propensities_duckdb(
            con, "SELECT id, match_probability FROM pop_fwd", threshold_p=0.5, exploration_floor=0.15, order_by=None
        )
        t_asc, n_asc = compute_oasis_f1_propensities_duckdb(
            con, "SELECT id, match_probability FROM pop_rev", threshold_p=0.5, exploration_floor=0.15, order_by="id ASC"
        )
        t_desc, n_desc = compute_oasis_f1_propensities_duckdb(
            con,
            "SELECT id, match_probability FROM pop_fwd",
            threshold_p=0.5,
            exploration_floor=0.15,
            order_by="id DESC",
        )

        assert n_none == n_asc == n_desc == 3
        r_none = con.execute(f"SELECT row_idx, propensity FROM {t_none}").fetchall()
        r_asc = con.execute(f"SELECT row_idx, propensity FROM {t_asc}").fetchall()
        r_desc = con.execute(f"SELECT row_idx, propensity FROM {t_desc}").fetchall()
        assert [r[0] for r in r_none] == [0, 1, 2]
        assert [r[0] for r in r_asc] == [0, 1, 2]
        assert [r[0] for r in r_desc] == [0, 1, 2]
        assert [r[1] for r in r_none] == pytest.approx(expected_asc, rel=1e-9, abs=1e-9)
        assert [r[1] for r in r_asc] == pytest.approx(expected_asc, rel=1e-9, abs=1e-9)
        assert [r[1] for r in r_desc] == pytest.approx(expected_desc, rel=1e-9, abs=1e-9)

        for bad_order in ("", "   ", "id;", "id; DROP TABLE pop_fwd", "id FROM", "1 UNION ALL SELECT 2"):
            with pytest.raises(ValueError, match="order_by"):
                compute_oasis_f1_propensities_duckdb(
                    con, "SELECT id, match_probability FROM pop_fwd", order_by=bad_order
                )

        # Defensive statement-count guards on sqlglot.parse output (0 or 2 statements)
        orig_parse = sqlglot.parse
        for fake_len in (0, 2):
            monkeypatch.setattr(sqlglot, "parse", lambda sql, read="duckdb", n=fake_len: orig_parse(sql, read=read) * n)
            with pytest.raises(ValueError, match="order_by"):
                compute_oasis_f1_propensities_duckdb(con, "SELECT id, match_probability FROM pop_fwd", order_by="id")
    finally:
        con.close()


def test_cleanlab_deterministic_solver_validation_and_pbnr_asymmetric() -> None:
    """Verify exact deterministic Cleanlab self_conf, input validation, soft 0.5 label, and k_01/k_10 PBNR counts."""
    feats = [
        [0.0, 5.0, -2.0, -3.0e-5],
        [0.0, 5.0, -1.5, -2.0e-5],
        [0.0, 5.0, -1.0, -1.0e-5],
        [0.0, 5.0, -0.5, 0.5e-5],
        [0.0, 5.0, 0.5, -0.5e-5],
        [0.0, 5.0, 1.0, 1.0e-5],
        [0.0, 5.0, 1.5, 2.0e-5],
        [0.0, 5.0, 2.0, 3.0e-5],
    ]
    ys = [0, 0, 0, 0, 0.5, 1, 1, 1]
    m0, c0 = detect_noisy_labels_confident_learning(feats, ys, folds=3, l2=0.0, seed=7)
    m2, c2 = detect_noisy_labels_confident_learning(feats, ys, folds=3, l2=2.0, seed=7)
    assert m0 == [True] * 8
    assert m2 == [True] * 8
    assert c0 == pytest.approx(
        [1.0, 0.999999999999, 0.999999979517, 0.999999999978, 0.999999999978, 0.999999979517, 0.999999999999, 1.0],
        abs=1e-11,
    )
    assert c2 == pytest.approx(
        [
            0.875865887533,
            0.807595936511,
            0.656049154517,
            0.517666243796,
            0.517666243796,
            0.656049154517,
            0.807595936511,
            0.875865887533,
        ],
        abs=1e-11,
    )

    f_a = [[-3.0], [-2.5], [-2.0], [-1.5], [2.5], [1.5], [2.0], [2.5], [3.0], [3.5]]
    k_a, sc_a = detect_noisy_labels_confident_learning(f_a, [0, 0, 0, 0, 0, 1, 1, 1, 1, 1], folds=2, l2=1.0, seed=1)
    assert k_a == [True, True, True, True, False, True, True, True, True, True]
    assert sc_a[4] == pytest.approx(0.24107979737118157, abs=1e-11)

    f_b = [[-3.5], [-3.0], [-2.5], [-2.0], [-1.5], [-2.5], [1.5], [2.0], [2.5], [3.0]]
    k_b, sc_b = detect_noisy_labels_confident_learning(f_b, [0, 0, 0, 0, 0, 1, 1, 1, 1, 1], folds=2, l2=1.0, seed=1)
    assert k_b == [True, True, True, True, True, False, True, True, True, True]
    assert sc_b[5] == pytest.approx(0.2564212834937829, abs=1e-11)

    assert detect_noisy_labels_confident_learning([[-2.0], [1.0], [2.0], [3.0]], [0, 1, 1, 1]) == (
        [True, True, True, True],
        [1.0, 1.0, 1.0, 1.0],
    )
    bad_calls: tuple[tuple[Callable[[], object], str], ...] = (
        (lambda: detect_noisy_labels_confident_learning([[1.0, 2.0], [1.0]], [0, 1]), "Invalid"),
        (lambda: detect_noisy_labels_confident_learning([[1.0], [2.0]], [0]), "Invalid"),
        (lambda: detect_noisy_labels_confident_learning([[1.0], [2.0]], [0, 1.5]), "labels"),
    )
    for bad_call, pat in bad_calls:
        with pytest.raises(ValueError, match=pat):
            bad_call()


def test_calibrated_confident_joint_edges_scaling_and_ties() -> None:
    """Verify compute_calibrated_confident_joint empty, mismatched, single-class, unconfident scaling, and p1==p0 ties."""
    assert compute_calibrated_confident_joint([], []) == ((0.0, 0.0), (0.0, 0.0))
    assert compute_calibrated_confident_joint([0.1, 0.9], [0]) == ((0.0, 0.0), (0.0, 0.0))
    assert compute_calibrated_confident_joint([0.1], [0, 1]) == ((0.0, 0.0), (0.0, 0.0))
    assert compute_calibrated_confident_joint([0.1, 0.2], [0, 0]) == ((0.0, 0.0), (0.0, 0.0))
    assert compute_calibrated_confident_joint([0.8, 0.9], [1, 1]) == ((0.0, 0.0), (0.0, 0.0))

    q_unconf = compute_calibrated_confident_joint([0.1, 0.5, 0.8, 0.9, 0.9, 0.4], [0, 0, 0, 1, 1, 1])
    assert q_unconf[0] == pytest.approx((0.25, 0.25), abs=1e-12)
    assert q_unconf[1] == pytest.approx((1.0 / 6.0, 1.0 / 3.0), abs=1e-12)

    q_tie = compute_calibrated_confident_joint([0.9, 0.5, 0.1, 0.1, 0.5], [0, 0, 1, 1, 1])
    assert q_tie[0] == pytest.approx((0.0, 0.4), abs=1e-12)
    assert q_tie[1] == pytest.approx((0.4, 0.2), abs=1e-12)


def test_calibration_logistic_and_confident_joint_boundary_kills(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill boundary mutants in _standardize_fold, _logistic_*, _stratified_fold_ids, and PBNR."""
    import fused_engine.review.calibration as cal_mod

    std1, st1 = cal_mod._standardize_fold([[2.0, 4.0]])
    assert std1 == [[0.0, 0.0]]
    assert st1 == [(2.0, 1.0, 0.0), (4.0, 1.0, 0.0)]
    with pytest.raises(ValueError, match="zip"):
        cal_mod._logistic_nll([[1.0]], [1], [0.0, 0.0], [1.0])

    cur0 = math.log(2.0)
    _, _, acc_pow, _ = cal_mod._logistic_backtrack(
        [[1.0]], [1], [0.0, 0.0], [0.0, -10.0], [0.0, 0.0], cur0, dir_deriv=100.0
    )
    assert acc_pow is True
    _, _, acc_add, _ = cal_mod._logistic_backtrack(
        [[1.0]], [1], [0.0, 0.0], [0.0, 0.0001], [0.0, 0.0], cur0, dir_deriv=1.0
    )
    assert acc_add is False

    bt_calls = 0

    def _spy_bt(*_a: object) -> tuple[list[float], float, bool, float]:
        nonlocal bt_calls
        bt_calls += 1
        return [0.0, 0.0], 0.5, False, 0.0

    monkeypatch.setattr(cal_mod, "_logistic_grad_hess", lambda *_a: ([1.0, 0.0], [[1e12, 0.0], [0.0, 1.0]]))
    monkeypatch.setattr(cal_mod, "_logistic_backtrack", _spy_bt)
    assert cal_mod._fit_l2_logistic([[1.0]], [1], 1.0) == [0.0, 0.0]
    assert bt_calls == 0

    monkeypatch.setattr(cal_mod, "_logistic_grad_hess", lambda *_a: ([1.0, 0.0], [[1.0, 0.0], [0.0, 1.0]]))
    cal_mod._fit_l2_logistic([[1.0]], [1], 1.0)
    assert bt_calls == 1

    assert cal_mod._stratified_fold_ids([0, 0, 0, 0, 1, 1, 1, 1], 2) == cal_mod._stratified_fold_ids(
        [0, 0, 0, 0, 1, 1, 1, 1], 2, seed=42
    )
    assert cal_mod._stratified_fold_ids([-1, -1, -1, 0, 1, 1], 3, seed=7)[:3] == [0, 0, 0]

    with pytest.raises(ValueError, match="zip"):
        cal_mod._confident_joint_counts([0.5, 0.5], [0], 0.5, 0.5)
    assert cal_mod._confident_joint_counts([0.5], [0], 0.5 + 1e-12, 0.9) == [[1, 0], [0, 0]]
    assert cal_mod._confident_joint_counts([0.7 - 0.5e-12], [1], 0.9, 0.7) == [[0, 0], [0, 1]]
    assert cal_mod._confident_joint_counts([0.6, 0.4], [1, 0], 0.2, 0.2) == [[1, 0], [0, 1]]

    keep_imb = cal_mod._pbnr_keep_mask([0.98] * 10 + [0.02] * 10 + [0.95, 0.95], [0] * 20 + [1, 1])
    assert sum(1 for k in keep_imb[:20] if not k) == 10


def test_calibration_beta_nll_nelder_mead_and_ltt_kills(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill exact arithmetic, 5D shrink, Nelder-Mead ties, betting, and LTT grid/weight mutants."""
    import fused_engine.review.calibration as cal_mod

    lp = [math.log(0.2), math.log(0.8)]
    l1p = [math.log(0.8), math.log(0.2)]
    exp_ab = (-math.log(4.0 / 9.0) - math.log(5.0 / 6.0)) / 2.0 + 0.025 + 2500.0
    assert cal_mod._beta_nll((-0.5, 1.0, 0.0, 0.0), lp, l1p, [0.0, 1.0], 0.3) == pytest.approx(exp_ab, rel=1e-12)
    assert cal_mod._beta_nll((1.0, -0.5, 0.0, 0.0), lp, l1p, [0.0, 1.0], 0.3) == pytest.approx(exp_ab, rel=1e-12)
    assert cal_mod._beta_nll((1.0, 1.0, 0.0, -0.2), lp, l1p, [0.0, 1.0], 0.3) == pytest.approx(
        -math.log(0.8) + 400.0, rel=1e-12
    )
    assert math.isfinite(cal_mod._beta_nll((1.0, 1.0, 0.0, 0.0), [0.0], [0.0], [0.0], 0.3, weights=[0.0]))

    base5 = [1.0, 1.0, 0.0, 0.0, 0.0]
    pts5 = [base5, *([1.0, 1.0, 0.0, 0.05, 0.01 * i] for i in range(1, 6))]
    simp5 = [(cal_mod._beta_nll(p, lp, l1p, [0.0, 1.0], 0.25), p) for p in pts5]
    simp5[-1] = (-100.0, pts5[-1])
    cent5 = [sum(simp5[i][1][j] for i in range(5)) / 5.0 for j in range(5)]
    sh5 = cal_mod._nm_contract_or_shrink(list(simp5), cent5, [5.0] * 5, 1e6, lp, l1p, [0.0, 1.0], 0.25)
    assert len(sh5) == 6
    assert sh5[5][1] == pytest.approx([0.5 * (base5[j] + pts5[5][j]) for j in range(5)], abs=1e-12)

    simp_nm = [(1.0, [0.0, 0.0]), (2.0, [1.0, 0.0]), (4.0, [3.0, 0.0])]
    monkeypatch.setattr(cal_mod, "_beta_nll", lambda pt, *_a: 2.0 if pt[0] < 0.0 else 10.0)
    res_eq = cal_mod._nm_simplex_step(list(simp_nm), [0.0], [0.0], [0.0], 0.3)
    assert res_eq[-1][1][0] == pytest.approx(-0.75)
    monkeypatch.setattr(cal_mod, "_beta_nll", lambda *_a: 0.5)
    res_exp = cal_mod._nm_simplex_step(list(simp_nm), [0.0], [0.0], [0.0], 0.3)
    assert res_exp[-1][1][0] == pytest.approx(-2.0)

    assert cal_mod._binom_cdf_le(1, 5, -0.5) == 1.0
    assert cal_mod._binom_cdf_le(1, 5, 1.5) == 1.0
    assert cal_mod._weighted_betting_p_value([1.0], [0], 1.0, 1.5) == 1.0
    assert cal_mod._weighted_betting_p_value([1.0], [0], 1.0, -0.5) == 1.0
    assert cal_mod._weighted_betting_p_value([1.0], [0], 1.0, 1.0) == 1.0
    assert 0.3 < cal_mod._weighted_betting_p_value([1.0] * 5, [0] * 5, 1.0, 0.1) < 0.9

    assert cal_mod._resolve_ltt_grid(custom_grid=None, grid_steps=4) == (0.75, 0.5, 0.25)
    with pytest.raises(ValueError, match="max_weight must be >="):
        cal_mod._resolve_ltt_weights(None, None, 5, max_weight=0.5)
    assert cal_mod._resolve_ltt_weights(None, None, 0, max_weight=2.0) == (None, True, 2.0)
    assert cal_mod._region_items([(0.9, 1, 1.0)], tau=0.5, is_upper=True) == ([1.0], [0])
    assert (
        cal_mod._fst_certify_tail(
            [(0.95, 1, 1.0)], (), alpha=0.05, delta_half=0.025, uniform=True, max_weight=1.0, is_upper=True
        )
        == []
    )
    assert (
        cal_mod._fst_certify_tail(
            [(0.95, 1, 1.0)], (0.9,), alpha=0.05, delta_half=0.0, uniform=True, max_weight=1.0, is_upper=True
        )
        == []
    )
    assert cal_mod._fst_certify_tail(
        [(0.95, 1, 1.0)] * 2, (0.9,), alpha=0.5, delta_half=0.25, uniform=True, max_weight=1.0, is_upper=True
    ) == [0.9]


def test_oasis_sampling_and_holdout_mutant_kills(tmp_path: Path) -> None:
    """Kill surviving mutants in oasis.py, sampling.py, and holdout.py."""
    import duckdb

    import fused_engine.review.holdout as holdout_mod
    import fused_engine.review.oasis as oasis_mod
    import fused_engine.review.sampling as sampling_mod

    assert oasis_mod._oasis_f1_baseline([0.0, 0.0], 0.5) == 0.0
    assert estimate_active_inference_metrics([-0.5], [], [], [], threshold_p=0.5)["fn"] == 0.0
    assert math.isfinite(estimate_active_inference_metrics([0.2], [0], [1], [1e308])["fn"])
    assert oasis_mod._sample_row_corrections([], 0.5) == (0.0, 0.0)
    assert oasis_mod._sample_row_corrections([(0.2, 1.0, 0.5), (0.8, 0.0, 0.5)], 0.5) == pytest.approx((-0.8, 0.8))
    assert oasis_mod._wald_ci95(0.5, float("nan")) == (0.5, 0.5)
    assert oasis_mod._wald_ci95(1.5, 0.0) == (1.0, 1.0)
    assert "f1_var" not in oasis_mod._finalize_active_metrics(1.0, 0.0, 0.0, 1.0, [], 0.5)
    assert len(estimate_active_inference_metrics([0.5] * 300, list(range(300)), [1] * 300, [1.0] * 300)) == 7

    est_v = estimate_active_inference_metrics(
        [0.2, 0.4, 0.6, 0.8], [0, 1, 2, 3], [1, 1, 0, 1], [0.5, 0.5, 0.5, 0.5], threshold_p=0.5, include_variance=True
    )
    assert est_v["f1_var"] == pytest.approx(0.011529949702789208, rel=1e-9)
    assert est_v["recall_var"] == pytest.approx(0.0077312, rel=1e-9)

    q_big, ws_big = sampling_mod.apportion_batch_quotas(10, 1e151, 2e151, 1e151)
    assert q_big == (3, 5, 2)
    assert ws_big == pytest.approx((0.25, 0.5, 0.25))
    assert "'default' || ':'" in sampling_mod._uid_cond(("t", False, True), "uid", " 'default' ")[0]
    assert "regexp_replace" in sampling_mod._uid_cond(("t", False, True), "uid", "'a'")[0]
    pair_sql = sampling_mod._pair_excl_sql("p", "ul", "'a'", "ur", "'z'")
    assert "regexp_replace(LOWER('a')" in pair_sql
    assert "regexp_replace(LOWER('z')" in pair_sql

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE sp_tbl (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
            "INSERT INTO sp_tbl VALUES ('u1', 'people', 'u2', 'people', -3.5, 0.08), ('u1', 'people', 'u3', 'people', -4.5, 0.04), ('u4', 'people', 'u5', 'people', 0.5, 0.6)"
        )
        assert sampling_mod._source_meta(con, src="sp_tbl")[6] == "match_weight"
        with sampling_mod._register_pair_table(con, [("a", "1", "b", "2"), ("b", "2", "a", "1")]) as ptbl:
            assert con.execute(f'SELECT COUNT(*) FROM "{ptbl}"').fetchone() == (1,)
        batch = sampling_mod.sample_review_batch_cte(con, "sp_tbl", seen_uids=[("default", "u1")], batch_size=5)
        assert all(r["unique_id"] != "u1" for r in batch)
        batch_sql = sampling_mod._build_review_batch_sql(
            "sp_tbl",
            '"unique_id_l"',
            '"unique_id_r"',
            "'default'",
            "'default'",
            '"match_weight"',
            '"match_probability"',
            "",
            "FALSE",
            "",
            (2, 1, 1),
            (0.5, 0.25, 0.25),
            batch_size=4,
            th=0.0,
            sd=42,
            dedup_pairs=True,
        )
        assert "stratum = 'uncertain'" in batch_sql

        c_out = sampling_mod.materialize_round_candidates(con, "sp_tbl", ["u1"], output_path=tmp_path / "cands.parquet")
        c_rows = con.execute(f"SELECT anchor_uid, match_weight FROM read_parquet('{c_out.as_posix()}')").fetchall()
        assert c_rows == [("u1", -3.5)]

        assert holdout_mod._holdout_endpoint_exprs(
            {"unique_id_l": "unique_id_l"}, "l", None, def_src_sql="'default'"
        ) == ("'default'", 'CAST("unique_id_l" AS VARCHAR)')
        assert (
            "canon_src_l"
            in holdout_mod._holdout_norm_rel_sql(
                con, src="sp_tbl", preferred_uid=None, default_source="default", pair_tbl=None, with_scores=False
            )[0]
        )
        ho_res = holdout_mod.sample_holdout_bands(con, None, scored_src="sp_tbl", n_per_band=5)
        assert ho_res["kind"] == "holdout_4band"
        ho_out = holdout_mod.materialize_holdout_candidates(
            con,
            [
                {
                    "canon_src_l": "zeta",
                    "uid_l": "1",
                    "canon_src_r": "zeta",
                    "uid_r": "2",
                    "match_weight": 1.0,
                    "match_probability": 0.7,
                }
            ],
            tmp_path / "ho_zeta.parquet",
        )
        assert con.execute(f"SELECT anchor_uid FROM read_parquet('{ho_out.as_posix()}')").fetchall() == [("zeta:1",)]
    finally:
        con.close()
