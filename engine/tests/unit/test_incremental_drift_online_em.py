"""Unit tests for Stack E: Hungarian cluster-ID stability, Sequential E-C2ST drift, and Gated Online EM."""

from __future__ import annotations

import itertools
import math
import random

import pytest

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
