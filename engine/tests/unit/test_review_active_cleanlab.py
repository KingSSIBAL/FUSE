"""Unit tests for Stack B & C active inference, confident learning, beta calibration, and LTT."""

from __future__ import annotations

import math
import random

import pytest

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

    with pytest.raises(ValueError, match="threshold_p"):
        compute_oasis_f1_propensities([0.5], threshold_p=1.2)
    with pytest.raises(ValueError, match="exploration_floor"):
        compute_oasis_f1_propensities([0.5], exploration_floor=-0.1)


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


def test_active_inference_metrics_exact_arithmetic_and_edges() -> None:
    # Arrange
    pop_probs = [0.2, 0.8, 0.6]
    # Plug-in at 0.5: yhats=[0,1,1] -> tp=1.4, fp=0.6, fn=0.2, total=1.6
    # Sample idx=0 (y=1, prob=0.5) and idx=1 (y=0, prob=0.5), n=2
    # delta_0 = (1 - 0.2)/(2*0.5) = +0.8 (fn), delta_1 = (0 - 0.8)/(2*0.5) = -0.8 (tp)

    # Act
    est = estimate_active_inference_metrics(pop_probs, [0, 1], [1, 0], [0.5, 0.5], threshold_p=0.5)
    plug_in = estimate_active_inference_metrics(pop_probs, [], [], [], threshold_p=0.5)
    empty = estimate_active_inference_metrics([], [], [], [])

    # Assert
    assert est["tp"] == pytest.approx(0.6)
    assert est["fp"] == pytest.approx(1.4)
    assert est["fn"] == pytest.approx(1.0)
    assert est["total_matches"] == pytest.approx(1.6)
    assert est["precision"] == pytest.approx(0.6 / 2.0)
    assert est["recall"] == pytest.approx(0.6 / 1.6)
    assert est["f1"] == pytest.approx(1.2 / 3.6)
    assert plug_in["tp"] == pytest.approx(1.4)
    assert empty["f1"] == 0.0

    with pytest.raises(ValueError, match="equal length"):
        estimate_active_inference_metrics(pop_probs, [0], [1, 0], [0.5])
    with pytest.raises(ValueError, match="Invalid sample index"):
        estimate_active_inference_metrics(pop_probs, [5], [1], [0.5])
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


def test_confident_learning_edge_cases_and_validation() -> None:
    # Arrange / Act / Assert
    assert detect_noisy_labels_confident_learning([], []) == ([], [])
    keep, conf = detect_noisy_labels_confident_learning([[1.0], [2.0], [3.0]], [1, 1, 1])
    assert keep == [True, True, True]
    assert conf == [1.0, 1.0, 1.0]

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

    with pytest.raises(ValueError, match="max_eta"):
        fit_noise_aware_beta_calibration([0.5], [1], max_eta=0.5)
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

    with pytest.raises(ValueError, match="equal length"):
        certify_ltt_3zone_thresholds([0.5], [1, 0])
    with pytest.raises(ValueError, match="alpha_fdr"):
        certify_ltt_3zone_thresholds([0.5], [1], alpha_fdr=0.0)
