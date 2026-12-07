"""Unit and Hypothesis property tests for Stack B & C active inference, confident learning, beta calibration, and LTT."""

from __future__ import annotations

import math
import random

import pytest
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
        [0.02 + 0.16 * (i / 149) for i in range(150)]
        + [0.40 + 0.20 * (i / 39) for i in range(40)]
        + [0.82 + 0.16 * (i / 149) for i in range(150)]
    )
    labels = [0] * 150 + [i % 2 for i in range(40)] + [1] * 150

    res = certify_ltt_3zone_thresholds(cal_probs, labels, alpha_fdr=0.05, alpha_fnr=0.05, delta=0.05)

    assert res is not None
    tau_lo, tau_hi = res
    assert 0.0 < tau_lo < tau_hi < 1.0
    auto_pos = [y for p, y in zip(cal_probs, labels, strict=True) if p >= tau_hi]
    auto_neg = [y for p, y in zip(cal_probs, labels, strict=True) if p <= tau_lo]
    assert len(auto_pos) >= 72
    assert len(auto_neg) >= 72
    assert sum(1 - y for y in auto_pos) / len(auto_pos) <= 0.05
    assert sum(y for y in auto_neg) / len(auto_neg) <= 0.05


def test_certify_ltt_strict_separation_bonferroni_and_boundary() -> None:
    sep_probs = [0.49] * 100 + [0.51] * 100
    sep_labels = [0] * 100 + [1] * 100
    sep_res = certify_ltt_3zone_thresholds(sep_probs, sep_labels, alpha_fdr=0.05, alpha_fnr=0.05, delta=0.05)
    assert sep_res == (0.49, 0.51)

    bnd_probs = [0.20] * 100 + [0.79] * 30 + [0.80] * 100
    bnd_labels = [0] * 100 + [0] * 30 + [1] * 100
    bnd_res = certify_ltt_3zone_thresholds(bnd_probs, bnd_labels, alpha_fdr=0.05, alpha_fnr=0.05, delta=0.05)
    assert bnd_res is not None
    assert bnd_res[1] == 0.80
    assert bnd_res[0] >= 0.20

    reject_probs = [0.05] * 110 + [0.95] * 100
    reject_labels = [0] * 110 + [0] + [1] * 99
    assert certify_ltt_3zone_thresholds(reject_probs, reject_labels, alpha_fdr=0.05, alpha_fnr=0.05, delta=0.05) is None

    reject_lo_probs = [0.05] * 100 + [0.95] * 110
    reject_lo_labels = [1] + [0] * 99 + [1] * 110
    assert (
        certify_ltt_3zone_thresholds(reject_lo_probs, reject_lo_labels, alpha_fdr=0.05, alpha_fnr=0.05, delta=0.05)
        is None
    )

    accept_probs = [0.05] * 110 + [0.95] * 110
    accept_labels = [0] * 110 + [0] + [1] * 109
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
    low_probs = [0.05] * 100 + [0.35] * 100
    low_labels = [0] * 100 + [1] * 100
    res_low = certify_ltt_3zone_thresholds(low_probs, low_labels, grid_steps=20)
    assert res_low is not None
    assert res_low[0] <= res_low[1] <= 0.50
    assert 0.05 <= res_low[0] <= res_low[1] == pytest.approx(0.35)

    high_probs = [0.60] * 100 + [0.95] * 100
    high_labels = [0] * 100 + [1] * 100
    res_high = certify_ltt_3zone_thresholds(high_probs, high_labels, grid_steps=20)
    assert res_high is not None
    assert 0.50 <= res_high[0] <= res_high[1]
    assert res_high[0] == pytest.approx(0.60)
    assert res_high[0] <= res_high[1] <= 0.95

    res_custom = certify_ltt_3zone_thresholds(
        low_probs, low_labels, upper_grid=(0.45, 0.35, 0.25), lower_grid=(0.05, 0.15, 0.25)
    )
    assert res_custom is not None
    assert 0.05 <= res_custom[0] <= res_custom[1] == pytest.approx(0.35)

    # Importance-weighted stratified holdout (non-uniform Horvitz-Thompson weights)
    wt_probs = [0.05] * 120 + [0.50] * 20 + [0.95] * 120
    wt_labels = [0] * 120 + [i % 2 for i in range(20)] + [1] * 120
    wt_vals = [1.0] * 60 + [2.0] * 60 + [1.5] * 20 + [1.0] * 60 + [2.0] * 60
    res_wt = certify_ltt_3zone_thresholds(wt_probs, wt_labels, weights=wt_vals)
    assert res_wt is not None
    assert 0.0 < res_wt[0] <= res_wt[1] < 1.0

    # Single massive-weight outlier collapses effective sample size -> refuses to certify
    dom_weights = [1000.0] + [1.0] * 119 + [1.0] * 20 + [1000.0] + [1.0] * 119
    assert certify_ltt_3zone_thresholds(wt_probs, wt_labels, weights=dom_weights) is None

    # IEEE 754 complement boundary: 1.0 - 0.07 == 0.9299999999999999 < 0.93 must NOT drop p = 0.07
    p07_probs = [0.07] * 100 + [0.08] * 30 + [0.92] * 30 + [0.93] * 100
    p07_labels = [0] * 100 + [1] * 30 + [0] * 30 + [1] * 100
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
    err_labels = [0] * 120 + [i % 2 for i in range(20)] + [0] + [1] * 119
    err_weights = [1.0] * 120 + [1.0] * 20 + [50.0] + [1.0] * 119
    assert certify_ltt_3zone_thresholds(wt_probs, err_labels, weights=err_weights) is None


@given(
    probs=st.lists(st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False), min_size=1, max_size=25),
    floor=st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False),
    a=st.floats(0.0, 4.0, allow_nan=False, allow_infinity=False),
    b=st.floats(0.0, 4.0, allow_nan=False, allow_infinity=False),
    c=st.floats(-3.0, 3.0, allow_nan=False, allow_infinity=False),
    n_clean=st.integers(min_value=60, max_value=110),
)
@settings(max_examples=40, deadline=None)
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
