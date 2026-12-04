"""Unit tests for Stack B & C active inference, confident learning, beta calibration, and LTT."""

from __future__ import annotations

import math
import random

import pytest

import fused_engine.review as review_mod
from fused_engine.review import apply_beta_calibration, certify_ltt_3zone_thresholds, compute_oasis_f1_propensities, detect_noisy_labels_confident_learning, estimate_active_inference_metrics, fit_noise_aware_beta_calibration


def test_oasis_f1_propensities_exact_formula_and_floor() -> None:
    # Arrange
    probs = [0.01, 0.45, 0.55, 0.99]
    floor = 0.15

    # Act
    props = compute_oasis_f1_propensities(probs, threshold_p=0.5, exploration_floor=floor)

    # Assert
    assert len(props) == 4
    assert sum(props) == pytest.approx(1.0)
    assert all(p >= floor / len(probs) for p in props)
    # Boundary pairs (0.45, 0.55) get strictly higher propensity than extreme pairs (0.01, 0.99)
    assert props[1] > props[0]
    assert props[2] > props[3]

    # Exact manual check
    e_tp = 0.55 + 0.99
    f1_0 = (2.0 * e_tp) / (2.0 + sum(probs))
    w_pos, w_neg = 1.0 - 0.5 * f1_0, 0.5 * f1_0
    u_exp = [w_neg * math.sqrt(max(1e-4, 0.01 * 0.99)), w_neg * math.sqrt(max(1e-4, 0.45 * 0.55)), w_pos * math.sqrt(max(1e-4, 0.55 * 0.45)), w_pos * math.sqrt(max(1e-4, 0.99 * 0.01))]
    u_sum = sum(u_exp)
    expected = [(1.0 - floor) * u / u_sum + floor / 4.0 for u in u_exp]
    assert props == pytest.approx(expected)


def test_oasis_f1_propensities_edge_cases_and_validation() -> None:
    # Arrange / Act / Assert
    assert compute_oasis_f1_propensities([]) == []
    assert compute_oasis_f1_propensities([0.0, 0.0, 0.0], threshold_p=0.5) == pytest.approx([1.0 / 3.0] * 3)
    # Exact boundary p == threshold_p is treated as predicted positive; probs are clamped to [0, 1]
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
    # Arrange: deliberately miscalibrated pop_probs vs true labels
    rng = random.Random(123)
    n_pop = 200
    true_probs = [0.05 + 0.90 * (i / (n_pop - 1)) for i in range(n_pop)]
    true_y = [1 if rng.random() < p else 0 for p in true_probs]
    # Shift pop_probs downward so plug-in alone is biased
    pop_probs = [max(0.01, p - 0.12) for p in true_probs]
    propensities = compute_oasis_f1_propensities(pop_probs, threshold_p=0.5, exploration_floor=0.15)
    true_tp = sum(1 for p, y in zip(pop_probs, true_y, strict=True) if p >= 0.5 and y == 1)
    true_fp = sum(1 for p, y in zip(pop_probs, true_y, strict=True) if p >= 0.5 and y == 0)
    true_fn = sum(1 for p, y in zip(pop_probs, true_y, strict=True) if p < 0.5 and y == 1)
    true_tot = sum(true_y)

    # Act: average over 400 independent OASIS draws of size 40
    trials = 400
    n_draw = 40
    indices_pop = list(range(n_pop))
    sums = {"tp": 0.0, "fp": 0.0, "fn": 0.0, "total_matches": 0.0}
    for _ in range(trials):
        sampled = rng.choices(indices_pop, weights=propensities, k=n_draw)
        est = estimate_active_inference_metrics(pop_probs, sampled, [true_y[i] for i in sampled], [propensities[i] for i in sampled], threshold_p=0.5)
        for key in sums:
            sums[key] += est[key]

    # Assert: Monte Carlo mean matches exact ground truth within 1.5 pairs
    assert sums["tp"] / trials == pytest.approx(true_tp, abs=1.5)
    assert sums["fp"] / trials == pytest.approx(true_fp, abs=1.5)
    assert sums["fn"] / trials == pytest.approx(true_fn, abs=1.5)
    assert sums["total_matches"] / trials == pytest.approx(true_tot, abs=1.5)


def test_active_inference_metrics_exact_arithmetic_clamping_and_edges() -> None:
    # Arrange
    pop_probs = [0.2, 0.8, 0.6]
    # Plug-in at 0.5: yhats=[0,1,1] -> tp=1.4, fp=0.6, fn=0.2, total=1.6
    # Sample idx=0 (y=1, prob=0.5) and idx=1 (y=0, prob=0.5), n=2
    # delta_0 = (1 - 0.2)/(2*0.5) = +0.8 (fn), delta_1 = (0 - 0.8)/(2*0.5) = -0.8 (tp)

    # Act
    est = estimate_active_inference_metrics(pop_probs, [0, 1], [1, 0], [0.5, 0.5], threshold_p=0.5)
    plug_in = estimate_active_inference_metrics(pop_probs, [], [], [], threshold_p=0.5)
    empty = estimate_active_inference_metrics([], [], [], [])
    zero_den = estimate_active_inference_metrics([0.0, 0.0], [], [], [], threshold_p=0.5)

    # Assert
    assert est["tp"] == pytest.approx(0.6)
    assert est["fp"] == pytest.approx(1.4)
    assert est["fn"] == pytest.approx(1.0)
    assert est["total_matches"] == pytest.approx(1.6)
    assert est["precision"] == pytest.approx(0.6 / 2.0)
    assert est["recall"] == pytest.approx(0.6 / 1.6)
    assert est["f1"] == pytest.approx(1.2 / 3.6)
    assert plug_in["tp"] == pytest.approx(1.4)
    assert empty == {"tp": 0.0, "fp": 0.0, "fn": 0.0, "total_matches": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    assert zero_den == {"tp": 0.0, "fp": 0.0, "fn": 0.0, "total_matches": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    # Negative-count clamping to 0.0 for tp, fp, and fn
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
    # Arrange: 120 well-separated points with 12 deliberate label flips (10%)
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

    # Act
    keep_mask, self_conf = detect_noisy_labels_confident_learning(features, noisy_labels, folds=5, l2=2.0)

    # Assert: flipped labels are flagged (keep=False) with low self-confidence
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
    # Arrange: heavily imbalanced dataset (12 positives, 120 negatives) so t_1 < 0.5.
    # Flipping a positive-like point to y=0 yields oof_p in [t_1, 0.5) and (1 - oof_p) < t_0.
    rng = random.Random(17)
    features: list[list[float]] = []
    labels: list[int] = []
    for _ in range(12):
        features.append([1.5 + rng.gauss(0.0, 0.25), 1.5 + rng.gauss(0.0, 0.25)])
        labels.append(1)
    # Index 12: mislabeled non-match sitting in the positive cluster
    features.append([1.5, 1.5])
    labels.append(0)
    for _ in range(120):
        features.append([-1.5 + rng.gauss(0.0, 0.25), -1.5 + rng.gauss(0.0, 0.25)])
        labels.append(0)

    # Act
    keep_mask, self_conf = detect_noisy_labels_confident_learning(features, labels, folds=4, l2=40.0)

    # Assert: mislabeled non-match has oof_p in [t_1, 0.5) and is still flagged
    oof_p_flipped = 1.0 - self_conf[12]
    t_1 = sum(self_conf[:12]) / 12.0
    assert t_1 < 0.5
    assert t_1 <= oof_p_flipped < 0.5
    assert keep_mask[12] is False


def test_confident_learning_edge_cases_and_validation() -> None:
    # Arrange / Act / Assert
    assert detect_noisy_labels_confident_learning([], []) == ([], [])
    keep, conf = detect_noisy_labels_confident_learning([[1.0], [2.0], [3.0]], [1, 1, 1])
    assert keep == [True, True, True]
    assert conf == [1.0, 1.0, 1.0]
    # Single-instance class never creates an empty fold
    assert detect_noisy_labels_confident_learning([[1.0, 2.0], [3.0, 4.0]], [1, 0]) == ([True, True], [1.0, 1.0])
    assert detect_noisy_labels_confident_learning([[1.0], [2.0], [3.0]], [1, 0, 0]) == ([True, True, True], [1.0, 1.0, 1.0])
    assert detect_noisy_labels_confident_learning([[1.0], [2.0], [3.0]], [1, 1, 0]) == ([True, True, True], [1.0, 1.0, 1.0])
    # Exactly 2 per class runs OOF logistic regression (not the no-op early return)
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
    # Arrange: raw probs systematically overconfident; true labels flipped with eta=0.15
    rng = random.Random(99)
    n = 600
    raw_probs = [0.02 + 0.96 * (i / (n - 1)) for i in range(n)]
    true_a, true_b, true_c, true_eta = 1.6, 0.9, -0.4, 0.15
    true_q = apply_beta_calibration(raw_probs, true_a, true_b, true_c)
    noisy_y = [1 if rng.random() < ((1.0 - true_eta) * q + true_eta * (1.0 - q)) else 0 for q in true_q]

    # Act
    a_hat, b_hat, c_hat, eta_hat = fit_noise_aware_beta_calibration(raw_probs, noisy_y, max_eta=0.30)
    cal_q = apply_beta_calibration(raw_probs, a_hat, b_hat, c_hat)

    # Assert: eta recovered near 0.15, calibration error beats raw probs, and curve is monotone
    assert a_hat >= 0.0
    assert b_hat >= 0.0
    assert 0.05 <= eta_hat <= 0.25
    mae_cal = sum(abs(c - t) for c, t in zip(cal_q, true_q, strict=True)) / n
    mae_raw = sum(abs(r - t) for r, t in zip(raw_probs, true_q, strict=True)) / n
    assert mae_cal < mae_raw
    assert mae_cal < 0.06
    assert all(cal_q[i] <= cal_q[i + 1] + 1e-12 for i in range(n - 1))


def test_noise_aware_beta_calibration_edges_and_validation() -> None:
    # Arrange / Act / Assert
    assert fit_noise_aware_beta_calibration([], []) == (1.0, 1.0, 0.0, 0.0)
    assert apply_beta_calibration([], 1.0, 1.0, 0.0) == []
    # max_eta=0.0 clamps eta_hat to 0.0
    _, _, _, eta_zero = fit_noise_aware_beta_calibration([0.1, 0.2, 0.8, 0.9] * 10, [0, 0, 1, 1] * 10, max_eta=0.0)
    assert eta_zero == 0.0

    with pytest.raises(ValueError, match="max_eta"):
        fit_noise_aware_beta_calibration([0.5], [1], max_eta=0.5)
    with pytest.raises(ValueError, match="max_eta"):
        fit_noise_aware_beta_calibration([0.5], [1], max_eta=-0.01)
    with pytest.raises(ValueError, match="length"):
        fit_noise_aware_beta_calibration([0.5, 0.6], [1])


def test_certify_ltt_3zone_thresholds_certifies_clean_zones() -> None:
    # Arrange: 150 clean negatives (<0.2), 40 uncertain (0.4..0.6), 150 clean positives (>0.8)
    cal_probs = [0.02 + 0.16 * (i / 149) for i in range(150)] + [0.40 + 0.20 * (i / 39) for i in range(40)] + [0.82 + 0.16 * (i / 149) for i in range(150)]
    labels = [0] * 150 + [i % 2 for i in range(40)] + [1] * 150

    # Act
    res = certify_ltt_3zone_thresholds(cal_probs, labels, alpha_fdr=0.05, alpha_fnr=0.05, delta=0.05)

    # Assert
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
    # Arrange: clean data right at 0.49 and 0.51 must still certify strictly tau_lo <= 0.49 < 0.51 <= tau_hi
    sep_probs = [0.49] * 100 + [0.51] * 100
    sep_labels = [0] * 100 + [1] * 100
    sep_res = certify_ltt_3zone_thresholds(sep_probs, sep_labels, alpha_fdr=0.05, alpha_fnr=0.05, delta=0.05)
    assert sep_res == (0.49, 0.51)

    # Boundary p == tau: exact mass at 0.80 (clean) and 0.79 (all wrong) must stop at tau_hi == 0.80
    bnd_probs = [0.20] * 100 + [0.79] * 30 + [0.80] * 100
    bnd_labels = [0] * 100 + [0] * 30 + [1] * 100
    bnd_res = certify_ltt_3zone_thresholds(bnd_probs, bnd_labels, alpha_fdr=0.05, alpha_fnr=0.05, delta=0.05)
    assert bnd_res is not None
    assert bnd_res[1] == 0.80
    assert bnd_res[0] >= 0.20

    # Nonzero k_err=1 near exact Bonferroni boundary delta/2 = 0.025 (alpha=0.05):
    # P(Bin(100, 0.05) <= 1) ~= 0.0371 > 0.025 (reject), while P(Bin(110, 0.05) <= 1) ~= 0.0240 <= 0.025 (certify).
    reject_probs = [0.05] * 110 + [0.95] * 100
    reject_labels = [0] * 110 + [0] + [1] * 99
    assert certify_ltt_3zone_thresholds(reject_probs, reject_labels, alpha_fdr=0.05, alpha_fnr=0.05, delta=0.05) is None

    accept_probs = [0.05] * 110 + [0.95] * 110
    accept_labels = [0] * 110 + [0] + [1] * 109
    accept_res = certify_ltt_3zone_thresholds(accept_probs, accept_labels, alpha_fdr=0.05, alpha_fnr=0.05, delta=0.05)
    assert accept_res is not None
    assert accept_res[0] <= 0.49 < 0.51 <= accept_res[1]


def test_certify_ltt_3zone_thresholds_power_guardrail_and_edges() -> None:
    # Arrange: n=500 with alpha < 0.05 must return None; n=1000 with alpha=0.02 can certify
    small_probs = [0.05] * 250 + [0.95] * 250
    small_labels = [0] * 250 + [1] * 250
    large_probs = [0.05] * 500 + [0.95] * 500
    large_labels = [0] * 500 + [1] * 500
    noisy_probs = [0.1, 0.9] * 100
    noisy_labels = [1, 0] * 100

    # Act / Assert
    assert certify_ltt_3zone_thresholds(small_probs, small_labels, alpha_fdr=0.02, alpha_fnr=0.05) is None
    assert certify_ltt_3zone_thresholds(small_probs, small_labels, alpha_fdr=0.05, alpha_fnr=0.02) is None
    assert certify_ltt_3zone_thresholds(large_probs, large_labels, alpha_fdr=0.02, alpha_fnr=0.02) is not None
    assert certify_ltt_3zone_thresholds(noisy_probs, noisy_labels, alpha_fdr=0.05, alpha_fnr=0.05) is None
    assert certify_ltt_3zone_thresholds([], []) is None
    # Upper certifies but lower fails -> returns None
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
    # _clip_prob
    assert review_mod._clip_prob(-0.5) == pytest.approx(1e-6)
    assert review_mod._clip_prob(1.5) == pytest.approx(1.0 - 1e-6)
    assert review_mod._clip_prob(0.37) == pytest.approx(0.37)
    assert review_mod._clip_prob(0.0, 1e-3) == pytest.approx(1e-3)

    # _sigmoid: positive, negative, zero, saturated |z| > 500
    assert review_mod._sigmoid(0.0) == pytest.approx(0.5)
    assert review_mod._sigmoid(2.0) == pytest.approx(1.0 / (1.0 + math.exp(-2.0)))
    assert review_mod._sigmoid(-2.0) == pytest.approx(math.exp(-2.0) / (1.0 + math.exp(-2.0)))
    assert review_mod._sigmoid(1000.0) == pytest.approx(1.0)
    assert review_mod._sigmoid(-1000.0) == pytest.approx(0.0)

    # _solve_linear_system: exact 2x2 (with pivot swap), 3x3, and singular fallback
    sol2 = review_mod._solve_linear_system([[0.0, 2.0], [3.0, 1.0]], [4.0, 5.0])
    assert sol2 == pytest.approx([1.0, 2.0])
    sol3 = review_mod._solve_linear_system([[2.0, 1.0, -1.0], [-3.0, -1.0, 2.0], [-2.0, 1.0, 2.0]], [8.0, -11.0, -3.0])
    assert sol3 == pytest.approx([2.0, 3.0, -1.0])
    sol_sing = review_mod._solve_linear_system([[0.0, 0.0], [0.0, 2.0]], [1.0, 4.0])
    assert sol_sing == pytest.approx([0.0, 2.0])

    # _fit_l2_logistic: stationary point satisfies grad ~= 0
    xs = [[-2.0, 0.5], [-1.0, -0.5], [1.0, 0.5], [2.0, -0.5], [3.0, 1.0], [-3.0, -1.0]]
    ys = [0, 0, 1, 1, 1, 0]
    theta = review_mod._fit_l2_logistic(xs, ys, l2=1.5)
    grad, hess = review_mod._logistic_grad_hess(xs, ys, theta, [1e-6, 1.5, 1.5])
    assert all(abs(g) < 1e-5 for g in grad)
    assert hess[0][1] == pytest.approx(hess[1][0])
    assert hess[1][2] == pytest.approx(hess[2][1])

    # _binom_cdf_le: edge cases and exact k > 0 sum
    assert review_mod._binom_cdf_le(0, 0, 0.05) == 1.0
    assert review_mod._binom_cdf_le(-1, 0, 0.05) == 1.0
    assert review_mod._binom_cdf_le(5, 5, 0.05) == 1.0
    assert review_mod._binom_cdf_le(6, 5, 0.05) == 1.0
    assert review_mod._binom_cdf_le(-1, 5, 0.05) == 0.0
    assert review_mod._binom_cdf_le(0, 5, 0.3) == pytest.approx(0.7**5)
    expected_cdf = sum(math.comb(5, j) * (0.3**j) * (0.7 ** (5 - j)) for j in range(3))
    assert review_mod._binom_cdf_le(2, 5, 0.3) == pytest.approx(expected_cdf)

    # _beta_nll: sign, penalties (a < 0, b < 0, eta < 0, eta > max_eta), and restart selection
    lp = [math.log(0.2), math.log(0.8)]
    l1p = [math.log(0.8), math.log(0.2)]
    ys_f = [0.0, 1.0]
    base_nll = review_mod._beta_nll((1.0, 1.0, 0.0, 0.0), lp, l1p, ys_f, 0.3)
    assert base_nll == pytest.approx(-math.log(0.8))
    assert review_mod._beta_nll((-0.5, 1.0, 0.0, 0.0), lp, l1p, ys_f, 0.3) > base_nll + 2000.0
    assert review_mod._beta_nll((1.0, -0.5, 0.0, 0.0), lp, l1p, ys_f, 0.3) > base_nll + 2000.0
    assert review_mod._beta_nll((1.0, 1.0, 0.0, -0.2), lp, l1p, ys_f, 0.3) > base_nll + 300.0
    assert review_mod._beta_nll((1.0, 1.0, 0.0, 0.5), lp, l1p, ys_f, 0.3) > base_nll + 300.0
    # Worse sign on c increases NLL
    assert review_mod._beta_nll((1.0, 1.0, 0.0, 0.0), lp, l1p, [1.0, 0.0], 0.3) > base_nll
