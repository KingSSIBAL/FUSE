"""Unit tests for Stack E: Hungarian cluster-ID stability, Sequential E-C2ST drift, and Gated Online EM."""

from __future__ import annotations

import itertools
import math
import random

import pytest

from fused_engine.cluster import incremental as inc_mod
from fused_engine.cluster.incremental import SequentialEC2STMonitor, compute_prior_shift_bits, match_cluster_ids_hungarian, update_online_em_m_gated


def _sample_gamma_batch(rng: random.Random, n: int, *, drift: bool = False) -> list[list[float]]:
    rows: list[list[float]] = []
    for _ in range(n):
        g0 = 2.0 if (drift and rng.random() < 0.85) else float(rng.choice((0, 1, 2)))
        g1 = float(rng.choice((0, 1, 2)))
        g2 = float(rng.choice((0, 1, 2)))
        g3 = 0.0 if (drift and rng.random() < 0.85) else float(rng.choice((0, 1, 2)))
        g4 = float(rng.choice((0, 1, 2)))
        rows.append([g0, g1, g2, g3, g4])
    return rows


def test_hungarian_99_plus_1_split_has_zero_id_churn_for_untouched_members() -> None:
    # Arrange
    members_99 = {f"r{i}" for i in range(99)}
    split_member = {"r99"}
    old_clusters = {"c_orig": members_99 | split_member}
    new_clusters_split_first = [split_member, members_99]
    new_clusters_kept_first = [members_99, split_member]

    # Act
    matched_split_first = match_cluster_ids_hungarian(old_clusters, new_clusters_split_first)
    matched_kept_first = match_cluster_ids_hungarian(old_clusters, new_clusters_kept_first)

    # Assert
    assert matched_split_first == [None, "c_orig"]
    assert matched_kept_first == ["c_orig", None]


def test_hungarian_beats_greedy_on_global_maximum_overlap() -> None:
    # Arrange: greedy picks new_0 -> c1 (overlap 6) leaving new_1 unmatched (total 6);
    # Hungarian picks new_0 -> c2 (overlap 4) + new_1 -> c1 (overlap 4) for total overlap 8.
    old_clusters = {"c1": {f"a{i}" for i in range(10)}, "c2": {f"b{i}" for i in range(4)}}
    new_clusters = [{f"a{i}" for i in range(6)} | {f"b{i}" for i in range(4)}, {f"a{i}" for i in range(6, 10)}]

    # Act
    matched = match_cluster_ids_hungarian(old_clusters, new_clusters)

    # Assert
    assert matched == ["c2", "c1"]


def test_hungarian_handles_empty_disjoint_and_merge_cases() -> None:
    # Arrange
    old_merge = {"c_small": {"a", "b"}, "c_large": {"c", "d", "e"}}
    new_merged = [{"a", "b", "c", "d", "e"}]

    # Act & Assert
    assert match_cluster_ids_hungarian({}, [{"a"}]) == [None]
    assert match_cluster_ids_hungarian({"c1": {"a"}}, []) == []
    assert match_cluster_ids_hungarian({"c1": {"a"}}, [{"z"}]) == [None]
    assert match_cluster_ids_hungarian(old_merge, new_merged) == ["c_large"]


def test_sequential_ec2st_null_safety_under_stationary_stream() -> None:
    # Arrange
    rng = random.Random(101)
    ref = _sample_gamma_batch(rng, 400, drift=False)
    monitor = SequentialEC2STMonitor(ref, feature_names=("gamma_first_name", "gamma_surname", "gamma_dob", "gamma_postcode", "gamma_email"), alpha=0.05, seed=7)

    # Act
    steps = [monitor.update(_sample_gamma_batch(rng, 80, drift=False)) for _ in range(25)]

    # Assert
    assert monitor.alarmed is False
    assert all(not s.alarmed for s in steps)
    assert all(s.wealth > 0.0 for s in steps)
    assert max(s.wealth for s in steps) < monitor.alarm_threshold


def test_sequential_ec2st_detects_cancelled_sum_correlated_drift_and_root_cause() -> None:
    # Arrange: gamma_first_name shifts up while gamma_postcode shifts down by the same magnitude
    # so the 1D sum of gammas keeps the same mean (~5.0), defeating 1D score-sum monitors.
    rng = random.Random(202)
    feature_names = ("gamma_first_name", "gamma_surname", "gamma_dob", "gamma_postcode", "gamma_email")
    ref = _sample_gamma_batch(rng, 500, drift=False)
    drifted_batches = [_sample_gamma_batch(rng, 80, drift=True) for _ in range(6)]
    ref_mean_sum = sum(sum(row) for row in ref) / len(ref)
    drift_flat = [row for batch in drifted_batches for row in batch]
    drift_mean_sum = sum(sum(row) for row in drift_flat) / len(drift_flat)
    monitor = SequentialEC2STMonitor(ref, feature_names=feature_names, alpha=0.05, seed=13)

    # Act
    steps = [monitor.update(batch) for batch in drifted_batches]
    top_features = monitor.top_drift_features(k=2)

    # Assert
    assert abs(drift_mean_sum - ref_mean_sum) < 0.20
    assert monitor.alarmed is True
    assert steps[-1].wealth >= 20.0
    assert {name for name, _ in top_features} == {"gamma_first_name", "gamma_postcode"}


def test_sequential_ec2st_edge_cases_and_validation() -> None:
    # Arrange: constant reference feature (std == 0) + empty batch no-op
    ref_const = [[1.0, 0.0], [1.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    monitor = SequentialEC2STMonitor(ref_const, seed=5)

    # Act
    noop = monitor.update([])
    first = monitor.update([[0.0, 1.0], [0.0, 0.0]])
    second = monitor.update([[0.0, 1.0], [0.0, 0.0]])

    # Assert
    assert noop.step == 0
    assert noop.wealth == 1.0
    assert first.step == 1
    assert second.step == 2
    assert math.isfinite(second.wealth)
    assert monitor.top_drift_features(k=0) == []

    with pytest.raises(ValueError, match="reference_vectors"):
        SequentialEC2STMonitor([])
    with pytest.raises(ValueError, match="alpha"):
        SequentialEC2STMonitor(ref_const, alpha=1.0)
    with pytest.raises(ValueError, match="alternatives"):
        SequentialEC2STMonitor(ref_const, alternatives=(0.4,))
    with pytest.raises(ValueError, match="feature_names"):
        SequentialEC2STMonitor(ref_const, feature_names=("only_one",))
    with pytest.raises(ValueError, match="dimension"):
        monitor.update([[1.0, 2.0, 3.0]])


def test_online_em_m_gated_tracks_gradual_drift_and_respects_eta_floor() -> None:
    # Arrange
    m_hat = 0.90
    gradual_targets = [0.85, 0.80, 0.75, 0.70, 0.65]

    # Act
    history: list[float] = [m_hat]
    updated_flags: list[bool] = []
    for step, obs in enumerate(gradual_targets):
        m_hat, updated = update_online_em_m_gated(m_hat, obs, step)
        history.append(m_hat)
        updated_flags.append(updated)
    m_floor, floor_updated = update_online_em_m_gated(0.80, 0.90, step=1000, eta_floor=0.10, alpha_decay=0.6)

    # Assert
    assert all(updated_flags)
    assert all(b < a for a, b in itertools.pairwise(history))
    assert 0.65 < m_hat < 0.73
    assert floor_updated is True
    assert m_floor == pytest.approx(0.81, abs=1e-9)


def test_online_em_m_gated_halts_on_sudden_schema_corruption_and_clamps_bounds() -> None:
    # Arrange & Act
    halted_m, halted_updated = update_online_em_m_gated(0.90, 0.10, step=0, shock_threshold=0.25)
    boundary_m, boundary_updated = update_online_em_m_gated(0.80, 0.55, step=0, shock_threshold=0.25)
    clamped_low, low_updated = update_online_em_m_gated(0.0, 0.0, step=0)
    clamped_high, high_updated = update_online_em_m_gated(1.0, 1.0, step=0)

    # Assert
    assert halted_updated is False
    assert halted_m == pytest.approx(0.90)
    assert boundary_updated is False
    assert boundary_m == pytest.approx(0.80)
    assert low_updated is True
    assert clamped_low == pytest.approx(1e-6)
    assert high_updated is True
    assert clamped_high == pytest.approx(1.0 - 1e-6)


def test_compute_prior_shift_bits() -> None:
    # Arrange & Act & Assert
    assert compute_prior_shift_bits(1000, 2000) == pytest.approx(-1.0)
    assert compute_prior_shift_bits(2000, 1000) == pytest.approx(1.0)
    assert compute_prior_shift_bits(500, 500) == pytest.approx(0.0)
    assert compute_prior_shift_bits(0, 1000) == 0.0
    assert compute_prior_shift_bits(1000, 0) == 0.0
    assert compute_prior_shift_bits(-5, 10) == 0.0


def test_sequential_ec2st_ville_null_calibration_and_boundary_guards() -> None:
    """Verify Ville's inequality holds across 60 stationary null streams (FA <= 10%), plus EM & prior-shift boundaries."""
    import random as _rnd

    false_alarms = 0
    for trial in range(60):
        rng = _rnd.Random(1000 + trial)
        ref = [[rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)] for _ in range(120)]
        mon = SequentialEC2STMonitor(ref, alpha=0.05, seed=2000 + trial)
        for _ in range(20):
            batch = [[rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)] for _ in range(40)]
            st = mon.update(batch)
            assert 0.0 <= st.accuracy <= 1.0
            assert st.e_value > 0.0
            if st.alarmed:
                false_alarms += 1
                break
    assert false_alarms / 60.0 <= 0.10

    # Prior shift boundary: n_base == 1 and n_curr == 1 must compute exact log2 (not 0 fallback!)
    assert compute_prior_shift_bits(1, 4) == pytest.approx(-2.0)
    assert compute_prior_shift_bits(4, 1) == pytest.approx(2.0)
    assert compute_prior_shift_bits(0, 4) == 0.0
    assert compute_prior_shift_bits(4, 0) == 0.0

    # Online EM negative step clamps to step=0 (eta = 2**-0.6 = 0.65975) and default shock=0.25 halts at diff=0.25
    m_neg, upd_neg = update_online_em_m_gated(0.8, 0.7, step=-5)
    assert upd_neg is True
    assert m_neg == pytest.approx(0.8 - (2.0**-0.6) * 0.1, abs=1e-5)
    m_halt, upd_halt = update_online_em_m_gated(0.8, 0.55, step=0)
    assert upd_halt is False
    assert m_halt == pytest.approx(0.8)


def test_ec2st_math_primitives_sigmoid_moments_logistic_and_evalue() -> None:
    """Verify exact outputs for _sigmoid, _ref_moments, _logistic_step, and _binomial_e_value."""
    assert inc_mod._sigmoid(0.0) == pytest.approx(0.5)
    assert inc_mod._sigmoid(2.0) == pytest.approx(1.0 / (1.0 + math.exp(-2.0)))
    assert inc_mod._sigmoid(-2.0) == pytest.approx(math.exp(-2.0) / (1.0 + math.exp(-2.0)))
    assert inc_mod._sigmoid(1000.0) == pytest.approx(1.0)
    assert inc_mod._sigmoid(-1000.0) == pytest.approx(0.0, abs=1e-12)

    means, scales = inc_mod._ref_moments([[0.0, 5.0], [4.0, 5.0]])
    assert means == pytest.approx([2.0, 5.0])
    assert scales == pytest.approx([2.0, 1.0])
    _, eps_scales = inc_mod._ref_moments([[0.0], [2e-6]])
    assert eps_scales == pytest.approx([1.0])

    samples = [([1.0, 0.0], 1.0), ([-1.0, 2.0], 0.0)]
    theta, bias, l2_reg, lr = [1.0, -0.5], 0.8, 0.2, 0.1
    p0 = inc_mod._sigmoid(0.8 + 1.0 * 1.0)
    p1 = inc_mod._sigmoid(0.8 + 1.0 * (-1.0) + (-0.5) * 2.0)
    err0, err1 = p0 - 1.0, p1 - 0.0
    exp_t0 = theta[0] - lr * ((err0 * 1.0 + err1 * (-1.0)) / 2.0 + l2_reg * theta[0])
    exp_t1 = theta[1] - lr * ((err0 * 0.0 + err1 * 2.0) / 2.0 + l2_reg * theta[1])
    exp_b = bias - lr * ((err0 + err1) / 2.0)
    got_t, got_b = inc_mod._logistic_step(samples, theta, bias, l2_reg, lr)
    assert got_t == pytest.approx([exp_t0, exp_t1])
    assert got_b == pytest.approx(exp_b)

    assert inc_mod._binomial_e_value(0, 0, (0.6,)) == pytest.approx(1.0)
    assert inc_mod._binomial_e_value(1, 1, (0.6,)) == pytest.approx(1.2)
    assert inc_mod._binomial_e_value(0, 1, (0.6,)) == pytest.approx(0.8)


def test_ec2st_split_disjointness_and_step1_defaults() -> None:
    """Verify zero-leakage train/eval split, standardization, and step-1 defaults."""
    # len(ref) == 1 and len(ref) == 2 (moments fit on train half only -> train standardizes to 0, eval does not)
    mon1 = SequentialEC2STMonitor([[3.0, 4.0]], seed=1)
    assert len(mon1._ref_eval) == 1
    assert len(mon1._ref_train) == 1
    assert mon1._means == pytest.approx([3.0, 4.0])
    assert mon1._scales == pytest.approx([1.0, 1.0])

    mon2 = SequentialEC2STMonitor([[0.0, 10.0], [100.0, 200.0]], seed=1)
    assert len(mon2._ref_eval) == 1
    assert len(mon2._ref_train) == 1
    assert mon2._ref_eval != mon2._ref_train
    assert mon2._ref_train == [[0.0, 0.0]]

    # Disjointness on larger reference set
    ref10 = [[float(i), float(i * 2)] for i in range(10)]
    mon10 = SequentialEC2STMonitor(ref10, seed=7)
    assert len(mon10._ref_eval) == 5
    assert len(mon10._ref_train) == 5
    assert {tuple(r) for r in mon10._ref_eval}.isdisjoint({tuple(r) for r in mon10._ref_train})
    assert mon10._scales[0] > 1.0
    assert mon10._standardize([10.0, 20.0]) == pytest.approx([(10.0 - mon10._means[0]) / mon10._scales[0], (20.0 - mon10._means[1]) / mon10._scales[1]])

    # Step-1 must return e_value == 1.0 and accuracy == 0.5
    s1 = mon10.update([[50.0, 100.0], [60.0, 120.0]])
    assert s1.step == 1
    assert s1.e_value == pytest.approx(1.0)
    assert s1.accuracy == pytest.approx(0.5)
    assert s1.wealth == pytest.approx(1.0)
    assert s1.alarmed is False


def test_ec2st_ties_resampling_boundaries_and_feature_ties() -> None:
    """Verify tie symmetry, resampling with replacement, boundary rejections, and alphabetical ties."""
    ref10 = [[float(i), float(i * 2)] for i in range(10)]
    # Constant batches: diff == 0.0 tie-breaking must be randomized (~0.5, strictly between 0 and 1)
    mon_const = SequentialEC2STMonitor([[1.0, 1.0]] * 40, seed=11)
    mon_const.update([[1.0, 1.0]] * 20)
    s2_const = mon_const.update([[1.0, 1.0]] * 40)
    assert 0.2 < s2_const.accuracy < 0.8
    assert s2_const.accuracy == pytest.approx(22 / 40)

    # batch_size == len(_ref_eval) and batch_size > len(_ref_eval) (with-replacement fallback)
    mon_small = SequentialEC2STMonitor([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]], seed=3)
    assert len(mon_small._ref_eval) == 2
    for _ in range(8):
        sl = mon_small._sample_ref_slice([[0.0, 0.0], [1.0, 1.0]], 2)
        assert len({tuple(r) for r in sl}) == 2
    mon_small.update([[0.5, 0.5], [1.5, 1.5]])
    s_big = mon_small.update([[5.0, 5.0]] * 6)
    assert s_big.step == 2
    assert 0.0 <= s_big.accuracy <= 1.0
    assert s_big.e_value > 0.0

    # Exact alarm threshold boundary (wealth == alarm_threshold triggers alarm)
    mon_thr = SequentialEC2STMonitor([[0.0, 0.0]] * 10, alpha=2.0 / 3.0, alternatives=(0.75,), seed=1)
    mon_thr.update([[10.0, 10.0]] * 4)
    s_thr = mon_thr.update([[10.0, 10.0]])
    assert s_thr.wealth == pytest.approx(mon_thr.alarm_threshold)
    assert s_thr.alarmed is True

    # Exact boundary rejections for alpha == 0.0, q == 0.5, q == 1.0
    with pytest.raises(ValueError, match="alpha"):
        SequentialEC2STMonitor(ref10, alpha=0.0)
    with pytest.raises(ValueError, match="alternatives"):
        SequentialEC2STMonitor(ref10, alternatives=(0.5,))
    with pytest.raises(ValueError, match="alternatives"):
        SequentialEC2STMonitor(ref10, alternatives=(1.0,))

    # Alphabetical tie-breaking in top_drift_features()
    mon_tie = SequentialEC2STMonitor([[0.0, 1.0, 2.0], [1.0, 2.0, 3.0]], feature_names=("z_feat", "a_feat", "m_feat"), seed=1)
    assert mon_tie.top_drift_features(k=2) == [("a_feat", 0.0), ("m_feat", 0.0)]
