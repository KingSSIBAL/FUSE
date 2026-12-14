"""Unit and Hypothesis tests for calibration, Cleanlab, LTT, and review_labels (PR43-13,52,55,56,80,119,120,128)."""

from __future__ import annotations

import math
import random
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import pytest
from httpx import ASGITransport, AsyncClient
from hypothesis import given, settings
from hypothesis import strategies as st

from fused_engine.api.deps import set_active_store
from fused_engine.app import create_app
from fused_engine.review.calibration import (
    apply_beta_calibration,
    certify_ltt_3zone_thresholds,
    compute_calibrated_confident_joint,
    detect_noisy_labels_confident_learning,
    fit_asymmetric_beta_calibration,
    fit_noise_aware_beta_calibration,
)
from fused_engine.storage.models import Label, LabelSet, ModelVersion
from fused_engine.storage.store import ProjectStore
from tests.conftest import capped_examples

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

_TOKEN = "pytest-cal-ltt-token"
_HEADERS = {"Authorization": f"Bearer {_TOKEN}"}


def test_pr43_80_uniform_realized_weights_with_large_max_weight_respects_fwer() -> None:
    """PR43-80: Realized uniform weights [1.0]*n with max_weight=50.0 must use betting martingale, not Binomial."""
    # All sampled items happen to have w=1.0, but max_weight=50.0 -> effective sample size is tiny (~2), must NOT certify
    ps = [0.05] * 120 + [0.95] * 120
    ys = [0] * 120 + [1] * 120
    ws = [1.0] * 240
    res = certify_ltt_3zone_thresholds(
        ps,
        ys,
        alpha_fdr=0.05,
        alpha_fnr=0.05,
        delta=0.05,
        upper_grid=(0.90,),
        lower_grid=(0.10,),
        weights=ws,
        max_weight=50.0,
    )
    assert res is None


def test_pr43_52_ltt_multi_threshold_null_controls_fwer_without_data_dependent_skipping() -> None:
    """PR43-52: Two-threshold null with P(p=0.95)=0.5 (e1=0.401), P(p=0.90)=0.5 (e2=0) controls FWER <= delta/2."""
    rng = random.Random(202609)
    alpha, delta = 0.20, 0.05
    n_upper = 50
    base_lo_p, base_lo_y = [0.05] * 60, [0] * 60
    hits = 0
    trials = 400
    for _ in range(trials):
        up_p: list[float] = []
        up_y: list[int] = []
        for _ in range(n_upper):
            if rng.random() < 0.5:
                up_p.append(0.95)
                up_y.append(0 if rng.random() < 0.401 else 1)
            else:
                up_p.append(0.90)
                up_y.append(1)
        res = certify_ltt_3zone_thresholds(
            base_lo_p + up_p,
            base_lo_y + up_y,
            alpha_fdr=alpha,
            alpha_fnr=alpha,
            delta=delta,
            upper_grid=(0.95, 0.90),
            lower_grid=(0.10,),
        )
        if res is not None:
            hits += 1
    assert hits / trials <= (delta / 2.0) + 3.0 * math.sqrt((delta / 2.0) * (1.0 - delta / 2.0) / trials)


def test_pr43_128_ltt_extreme_tiny_alpha_and_subnormal_delta_do_not_crash() -> None:
    """PR43-128: alpha_fdr=1e-17 and delta=5e-324 must return None cleanly without ZeroDivisionError/ValueError."""
    ps = [0.05] * 20 + [0.95] * 20
    ys = [0] * 20 + [1] * 20
    assert (
        certify_ltt_3zone_thresholds(
            ps, ys, alpha_fdr=1e-17, alpha_fnr=0.05, delta=0.05, upper_grid=(0.9,), lower_grid=(0.1,)
        )
        is None
    )
    assert (
        certify_ltt_3zone_thresholds(
            ps, ys, alpha_fdr=0.05, alpha_fnr=0.05, delta=5e-324, upper_grid=(0.9,), lower_grid=(0.1,)
        )
        is None
    )


def test_pr43_119_soft_labels_and_negative_sentinels_handled_canonically() -> None:
    """PR43-119: Soft positive labels [0.5, 1.0) map to 1 (not truncated to 0) and -1.0 sentinels raise ValueError."""
    # Soft labels 0.8 must be treated identically to 1.0 (not 0 via int(0.8))
    ps = [0.05] * 100 + [0.95] * 100
    soft_ys = [0.2] * 100 + [0.8] * 100
    hard_ys = [0] * 100 + [1] * 100
    assert certify_ltt_3zone_thresholds(
        ps, soft_ys, upper_grid=(0.9,), lower_grid=(0.1,)
    ) == certify_ltt_3zone_thresholds(ps, hard_ys, upper_grid=(0.9,), lower_grid=(0.1,))
    a_s, b_s, c_s, e_s = fit_noise_aware_beta_calibration(ps, soft_ys)
    a_h, b_h, c_h, e_h = fit_noise_aware_beta_calibration(ps, hard_ys)
    assert (a_s, b_s, c_s, e_s) == pytest.approx((a_h, b_h, c_h, e_h), abs=1e-9)

    feats = [[-2.0] for _ in range(10)] + [[2.0] for _ in range(10)]
    assert detect_noisy_labels_confident_learning(
        feats, [0.2] * 10 + [0.8] * 10
    ) == detect_noisy_labels_confident_learning(feats, [0] * 10 + [1] * 10)

    for fn_call in (
        lambda: fit_noise_aware_beta_calibration([0.5], [-1.0]),
        lambda: certify_ltt_3zone_thresholds([0.5], [-1.0], upper_grid=(0.9,), lower_grid=(0.1,)),
        lambda: detect_noisy_labels_confident_learning([[1.0]], [-1.0]),
    ):
        with pytest.raises(ValueError, match="labels"):
            fn_call()


def test_f016_ltt_scale_invariant_uniformity_for_small_importance_weights() -> None:
    """F-016: Small non-uniform importance weights (<1e-9) must not be misclassified as uniform."""
    # Small non-uniform weights without max_weight must fail closed rather than falling back to uniform binomial
    with pytest.raises(ValueError, match="max_weight is required"):
        certify_ltt_3zone_thresholds([0.05, 0.95], [0, 1], weights=[1e-12, 1e-10])

    # 198 low-weight clean matches + 2 high-weight (100x) errors -> true weighted FDR > 50%; must NOT certify
    probs = [0.05] * 200 + [0.95] * 200
    labels = [0] * 200 + [1] * 198 + [0] * 2
    small_nonuniform = [1e-12] * 200 + [1e-12] * 198 + [1e-10] * 2
    assert (
        certify_ltt_3zone_thresholds(
            probs,
            labels,
            alpha_fdr=0.05,
            alpha_fnr=0.05,
            delta=0.05,
            upper_grid=(0.9,),
            lower_grid=(0.1,),
            weights=small_nonuniform,
            max_weight=1e-10,
        )
        is None
    )

    # Small uniform weights with max_weight >> w0 must also remain non-uniform (w / M = 0.01 cannot certify at n=200)
    clean_probs = [0.05] * 200 + [0.95] * 200
    clean_labels = [0] * 200 + [1] * 200
    assert (
        certify_ltt_3zone_thresholds(
            clean_probs,
            clean_labels,
            alpha_fdr=0.05,
            alpha_fnr=0.05,
            delta=0.05,
            upper_grid=(0.9,),
            lower_grid=(0.1,),
            weights=[1e-12] * 400,
            max_weight=1e-10,
        )
        is None
    )

    # Truly uniform small weights without max_weight certify identically to unit weights (scale invariance)
    res_unit = certify_ltt_3zone_thresholds(
        clean_probs, clean_labels, upper_grid=(0.9,), lower_grid=(0.1,), weights=[1.0] * 400
    )
    res_small = certify_ltt_3zone_thresholds(
        clean_probs, clean_labels, upper_grid=(0.9,), lower_grid=(0.1,), weights=[1e-12] * 400
    )
    assert res_small is not None
    assert res_small == res_unit


def test_pr43_56_asymmetric_noise_beta_calibration_removes_prevalence_bias() -> None:
    """PR43-56: Asymmetric clerical noise (eta_10=0.25, eta_01=0.01) must not bias calibrated prevalence downward."""
    rng = random.Random(202610)
    n = 1500
    # True prevalence ~ 0.10, well-separated raw scores
    raw_probs = [0.02 if i < 1350 else 0.85 for i in range(n)]
    true_y = [0 if i < 1350 else 1 for i in range(n)]
    eta_01, eta_10 = 0.01, 0.25
    noisy_y = [(0 if rng.random() < eta_10 else 1) if y == 1 else (1 if rng.random() < eta_01 else 0) for y in true_y]
    a, b, c, _ = fit_noise_aware_beta_calibration(raw_probs, noisy_y, max_eta=0.35)
    cal = apply_beta_calibration(raw_probs, a, b, c)
    cal_prev = sum(cal) / n
    true_prev = sum(true_y) / n
    assert abs(cal_prev - true_prev) < 0.015


def test_pr43_55_calibrated_confident_joint_and_no_weight_leakage() -> None:
    """PR43-55: Calibrated joint Q sums to 1.0 and matches Northcutt et al. Eqs. 2-3."""
    oof_p = [0.05] * 45 + [0.92] * 5 + [0.95] * 45 + [0.08] * 5
    bin_y = [0] * 50 + [1] * 50
    q_joint = compute_calibrated_confident_joint(oof_p, bin_y)
    total = q_joint[0][0] + q_joint[0][1] + q_joint[1][0] + q_joint[1][1]
    assert total == pytest.approx(1.0, abs=1e-12)
    assert q_joint[0][1] == pytest.approx(0.05, abs=1e-9)
    assert q_joint[1][0] == pytest.approx(0.05, abs=1e-9)


@pytest.mark.asyncio
async def test_pr43_13_and_120_and_55_review_labels_api_guards_and_splits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR43-13/55/120: review_labels excludes -1/NaN scores, avoids weight leakage, weights active labels, and splits Beta/LTT."""
    monkeypatch.setenv("FUSED_TOKEN", _TOKEN)
    app = create_app()
    with ProjectStore.open_project(tmp_path / "pr43_13_proj") as store:
        con = store.get_duckdb_connection()
        rows: list[tuple[int, int, str, str, float, float, int, int]] = []
        # 200 clear non-matches, 200 clear matches, plus 5 planted mislabels whose match_weight was contaminated
        for i in range(200):
            mw = 6.0 if i < 5 else -5.5  # contaminated match_weight on planted mislabels
            mp = 0.96 if i < 5 else 0.04
            g_dob = 0 if i < 160 else 1
            rows.append((1000 + i, 2000 + i, "people", "people", mw, mp, 0, g_dob))
        for i in range(200):
            g_dob = 2 if i < 160 else 1
            rows.append((3000 + i, 4000 + i, "people", "people", 6.0, 0.96, 2, g_dob))
        con.execute(
            "CREATE TABLE scored_pairs (unique_id_l BIGINT, unique_id_r BIGINT, source_dataset_l VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE, gamma_name INT, gamma_dob INT)"
        )
        con.executemany("INSERT INTO scored_pairs VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
        store.write_config({**store.read_config(), "sources": [{"name": "people"}], "link_mode": "dedupe_only"})
        ls_id = "ls-pr43-13-0001"
        now = datetime.now(UTC)
        with store.get_sqlite_session() as sess:
            sess.add(
                ModelVersion(
                    version="v1",
                    kind="em",
                    applied=True,
                    threshold_weight=0.0,
                    settings_json={},
                    metrics_json={},
                    created_at=now,
                )
            )
            sess.add(LabelSet(id=ls_id, name="al_labels", kind="human", created_at=now))
            sess.flush()
            for i in range(200):
                # First 5 are planted mislabels (y=1 on gamma=(0,0)), plus add one -1.0 unsure sentinel
                score = 1.0 if i < 5 else 0.0
                sess.add(
                    Label(
                        id=f"lbl-neg-{i:04d}",
                        label_set_id=ls_id,
                        uid_l=str(1000 + i),
                        src_l="people",
                        uid_r=str(2000 + i),
                        src_r="people",
                        clerical_match_score=score,
                        reviewer="qa",
                        queue_source="uncertain",
                        model_version="v1",
                        scores_visible=False,
                        created_at=now,
                    )
                )
            for i in range(200):
                sess.add(
                    Label(
                        id=f"lbl-pos-{i:04d}",
                        label_set_id=ls_id,
                        uid_l=str(3000 + i),
                        src_l="people",
                        uid_r=str(4000 + i),
                        src_r="people",
                        clerical_match_score=1.0,
                        reviewer="qa",
                        queue_source="uncertain",
                        model_version="v1",
                        scores_visible=False,
                        created_at=now,
                    )
                )
            # PR43-120: inject an unsure (-1.0) row directly into SQLite; must be ignored (not counted as negative!)
            sess.add(
                Label(
                    id="lbl-unsure-9999",
                    label_set_id=ls_id,
                    uid_l="9999",
                    src_l="people",
                    uid_r="9998",
                    src_r="people",
                    clerical_match_score=-1.0,
                    reviewer="qa",
                    queue_source="manual",
                    model_version="v1",
                    scores_visible=False,
                    created_at=now,
                )
            )
            sess.commit()

        set_active_store(store)
        try:
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client:
                # PR43-55: Because gamma_* exist, Cleanlab must NOT leak contaminated match_weight -> catches planted mislabels!
                r_noise = await client.get(
                    "/api/v1/review/label-noise", params={"label_set_id": ls_id}, headers=_HEADERS
                )
                assert r_noise.status_code == 200
                body = r_noise.json()
                assert body["total_labeled"] == 400  # -1.0 row excluded
                flagged = {(it["uid_l"], it["uid_r"]) for it in body["items"] if it["suspected_mislabel"]}
                assert len({(str(1000 + i), str(2000 + i)) for i in range(5)} & flagged) >= 3

                # PR43-13: Beta calibration + LTT on same label set must split cleanly (sample_count in LTT < total 400)
                r_beta = await client.post(
                    "/api/v1/review/calibrate-beta",
                    json={"label_set_id": ls_id, "exclude_suspected_mislabels": True},
                    headers=_HEADERS,
                )
                assert r_beta.status_code == 200
                r_ltt = await client.post(
                    "/api/v1/review/ltt-thresholds",
                    json={
                        "label_set_id": ls_id,
                        "use_beta_calibration": True,
                        "upper_grid": [0.9],
                        "lower_grid": [0.1],
                    },
                    headers=_HEADERS,
                )
                assert r_ltt.status_code == 200
                ltt_body = r_ltt.json()
                assert ltt_body["sample_count"] < 400
        finally:
            set_active_store(None)


@given(n_pos=st.integers(min_value=5, max_value=30), n_neg=st.integers(min_value=5, max_value=30))
@settings(max_examples=capped_examples(20), deadline=None)
def test_property_calibrated_confident_joint_sums_to_one(n_pos: int, n_neg: int) -> None:
    """Property: Calibrated confident joint matrix entries are non-negative and sum to 1.0."""
    oof_p = [0.1] * n_neg + [0.9] * n_pos
    bin_y = [0] * n_neg + [1] * n_pos
    q = compute_calibrated_confident_joint(oof_p, bin_y)
    vals = [q[0][0], q[0][1], q[1][0], q[1][1]]
    assert all(0.0 <= v <= 1.0 for v in vals)
    assert sum(vals) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.asyncio
async def test_calibrate_beta_passes_asymmetric_noise_to_reliability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Audit finding #3: calibrate_beta forwards fitted (eta_01, eta_10) instead of symmetric mean eta."""
    monkeypatch.setenv("FUSED_TOKEN", _TOKEN)
    seen_etas: list[tuple[float, float]] = []

    def _fake_asym(
        _probs: object, _ys: object, *, max_eta: float = 0.30, weights: object = None
    ) -> tuple[float, float, float, float, float]:
        _ = (max_eta, weights)
        return (1.2, 0.9, -0.1, 0.01, 0.25)

    from fused_engine.api.routers import review_labels as rl_mod

    orig_rel: Any = rl_mod.__dict__["_calibration_reliability"]

    def _spy_rel(
        probs: list[float],
        ys: list[int],
        bins: int,
        *,
        weights: list[float] | None = None,
        eta_01: float = 0.0,
        eta_10: float = 0.0,
    ) -> Any:
        seen_etas.append((eta_01, eta_10))
        return orig_rel(probs, ys, bins, weights=weights, eta_01=eta_01, eta_10=eta_10)

    monkeypatch.setattr(rl_mod, "fit_asymmetric_beta_calibration", _fake_asym)
    monkeypatch.setattr(rl_mod, "_calibration_reliability", _spy_rel)

    app = create_app()
    with ProjectStore.open_project(tmp_path / "asym_rel_proj") as store:
        con = store.get_duckdb_connection()
        con.execute(
            "CREATE TABLE scored_pairs (unique_id_l BIGINT, unique_id_r BIGINT, source_dataset_l VARCHAR, "
            "source_dataset_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE)"
        )
        rows = [(i, 100 + i, "people", "people", -2.2 if i < 10 else 2.2, 0.1 if i < 10 else 0.9) for i in range(20)]
        con.executemany("INSERT INTO scored_pairs VALUES (?, ?, ?, ?, ?, ?)", rows)
        store.write_config({**store.read_config(), "sources": [{"name": "people"}], "link_mode": "dedupe_only"})
        ls_id, now = "ls_asym", datetime.now(UTC)
        with store.get_sqlite_session() as sess:
            sess.add(
                ModelVersion(
                    version="v1",
                    kind="em",
                    applied=True,
                    threshold_weight=0.0,
                    settings_json={},
                    metrics_json={},
                    created_at=now,
                )
            )
            sess.add(LabelSet(id=ls_id, name="asym", kind="human", created_at=now))
            sess.flush()
            for idx in range(20):
                sess.add(
                    Label(
                        id=f"lbl_{idx}",
                        label_set_id=ls_id,
                        uid_l=str(idx),
                        src_l="people",
                        uid_r=str(100 + idx),
                        src_r="people",
                        clerical_match_score=0.0 if idx < 10 else 1.0,
                        reviewer="qa",
                        queue_source="manual",
                        model_version="v1",
                        scores_visible=False,
                        created_at=now,
                    )
                )
            sess.commit()
        set_active_store(store)
        try:
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client:
                resp = await client.post(
                    "/api/v1/review/calibrate-beta", json={"label_set_id": ls_id}, headers=_HEADERS
                )
                assert resp.status_code == 200
                assert resp.json()["eta"] == pytest.approx(0.13)
                assert seen_etas == [(0.01, 0.25), (0.01, 0.25)]
        finally:
            set_active_store(None)


def test_beta_calibration_weighted_exact_and_validation() -> None:
    """Verify weighted asymmetric/symmetric Beta calibration exact outputs, extreme probs, and weight validation."""
    assert fit_asymmetric_beta_calibration([], []) == (1.0, 1.0, 0.0, 0.0, 0.0)
    rp_w = [0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95]
    y_w = [0, 0, 1, 0, 0, 1, 1, 0, 1, 1]
    ws_w = [1.0, 10.0, 2.0, 5.0, 1.0, 10.0, 2.0, 5.0, 3.0, 4.0]
    asym = fit_asymmetric_beta_calibration(rp_w, y_w, max_eta=0.25, weights=ws_w)
    assert asym == pytest.approx((1.403090716, 1.572235858, 0.667751043, 0.0, 0.181791285), abs=1e-6)
    sym = fit_noise_aware_beta_calibration(rp_w, y_w, max_eta=0.25, weights=ws_w)
    assert sym == pytest.approx((asym[0], asym[1], asym[2], 0.5 * (asym[3] + asym[4])), abs=1e-9)

    zero_eta = fit_asymmetric_beta_calibration(rp_w, y_w, max_eta=0.0, weights=ws_w)
    assert zero_eta == pytest.approx((1.284701238, 0.62691913, 0.497974425, 0.0, 0.0), abs=1e-6)

    ext = fit_noise_aware_beta_calibration([0.0, 1e-12, 0.2, 0.8, 1.0 - 1e-12, 1.0], [0, 0, 0, 1, 1, 1], max_eta=0.2)
    assert ext == pytest.approx((1.913463588, 1.913052122, 0.000403783, 0.0), abs=1e-6)
    def_eta = fit_asymmetric_beta_calibration(rp_w, [1, 1, 1, 0, 0, 1, 1, 0, 0, 0])
    assert 0.0 <= def_eta[3] <= 0.30
    assert 0.0 <= def_eta[4] <= 0.30

    bad_calls: tuple[tuple[Callable[[], object], str], ...] = (
        (lambda: fit_asymmetric_beta_calibration([0.5, 0.6], [1]), "length"),
        (lambda: fit_asymmetric_beta_calibration([0.5], [1, 0]), "length"),
        (lambda: fit_asymmetric_beta_calibration([0.5], [1], max_eta=-0.01), "max_eta"),
        (lambda: fit_asymmetric_beta_calibration([0.5], [1], max_eta=0.5), "max_eta"),
        (lambda: fit_asymmetric_beta_calibration([0.5, 0.6], [0, 1], weights=[1.0]), "equal length"),
        (lambda: fit_asymmetric_beta_calibration([0.5, 0.6], [0, 1], weights=[1.0, 1.0, 1.0]), "equal length"),
        (lambda: fit_asymmetric_beta_calibration([0.5, 0.6], [0, 1], weights=[1.0, 0.0]), "strictly positive"),
        (lambda: fit_asymmetric_beta_calibration([0.5, 0.6], [0, 1], weights=[1.0, -1.0]), "strictly positive"),
    )
    for bad_call, pat in bad_calls:
        with pytest.raises(ValueError, match=pat):
            bad_call()


def test_ltt_exact_binomial_boundaries_grid_steps_and_gap_selection() -> None:
    """Verify exact delta/2 binomial cutoffs, grid_steps=2/3, 12-digit complement rounding, and gap minimization."""
    # Binomial exact boundaries for alpha=0.05, delta=0.05 (delta_half=0.025): k=0 needs n>=72, k=1 needs n>=110
    assert (
        certify_ltt_3zone_thresholds(
            [0.05] * 71 + [0.95] * 71, [0] * 71 + [1] * 71, upper_grid=(0.9,), lower_grid=(0.1,)
        )
        is None
    )
    assert certify_ltt_3zone_thresholds(
        [0.05] * 72 + [0.95] * 72, [0] * 72 + [1] * 72, upper_grid=(0.9,), lower_grid=(0.1,)
    ) == (0.1, 0.9)
    assert (
        certify_ltt_3zone_thresholds(
            [0.05] * 109 + [0.95] * 109, [0] * 108 + [1] + [1] * 108 + [0], upper_grid=(0.9,), lower_grid=(0.1,)
        )
        is None
    )
    assert certify_ltt_3zone_thresholds(
        [0.05] * 110 + [0.95] * 110, [0] * 109 + [1] + [1] * 109 + [0], upper_grid=(0.9,), lower_grid=(0.1,)
    ) == (0.1, 0.9)

    assert certify_ltt_3zone_thresholds([0.1] * 100 + [0.9] * 100, [0] * 100 + [1] * 100, grid_steps=2) == (0.5, 0.5)
    assert certify_ltt_3zone_thresholds(
        [0.2] * 100 + [0.8] * 100, [0] * 100 + [1] * 100, grid_steps=3
    ) == pytest.approx((1.0 / 3.0, 2.0 / 3.0), abs=1e-12)

    # 12-digit rounding on 1.0 - 0.6666666666664 == 0.3333333333336 -> 0.333333333334 (differs at 11 and 13)
    res_r12 = certify_ltt_3zone_thresholds(
        [0.3333333333338] * 100 + [0.9] * 100, [0] * 100 + [1] * 100, upper_grid=(0.6666666666664,)
    )
    assert res_r12 == pytest.approx((0.333333333334, 0.6666666666664), abs=1e-15)

    # Gap minimization & lo == hi boundary
    assert certify_ltt_3zone_thresholds(
        [0.5] * 200, [0] * 100 + [1] * 100, alpha_fdr=0.65, alpha_fnr=0.65, upper_grid=(0.5,), lower_grid=(0.5,)
    ) == (0.5, 0.5)
    assert certify_ltt_3zone_thresholds(
        [0.25] * 100 + [0.35] * 100 + [0.45] * 100 + [0.9] * 100,
        [0] * 200 + [1] * 200,
        upper_grid=(0.9, 0.45),
        lower_grid=(0.25, 0.35),
    ) == (0.35, 0.45)
    assert certify_ltt_3zone_thresholds(
        [0.1] * 100 + [0.3] * 100 + [0.8] * 100 + [0.9] * 100,
        [0] * 100 + [1] * 100 + [0] * 100 + [1] * 100,
        alpha_fdr=0.55,
        alpha_fnr=0.55,
        upper_grid=(0.9, 0.3),
        lower_grid=(0.1, 0.8),
    ) == (0.8, 0.9)
    assert certify_ltt_3zone_thresholds(
        [0.1] * 100 + [0.25] * 100 + [0.7] * 100 + [0.9] * 100,
        [0] * 100 + [1] * 100 + [0] * 100 + [1] * 100,
        alpha_fdr=0.55,
        alpha_fnr=0.55,
        upper_grid=(0.9, 0.25),
        lower_grid=(0.1, 0.7),
    ) == (0.1, 0.25)


def test_ltt_weight_and_parameter_validation_and_betting_skip() -> None:
    """Verify LTT validation errors, betting factor<=0 skip, and weights=None with max_weight=1 vs 2."""
    # Betting mixture skips frac=1.0 when w==max_weight & err==1 (1 - 1/1 = 0 <= 0) while remaining fracs certify
    assert certify_ltt_3zone_thresholds(
        [0.05] * 200 + [0.95] * 200,
        [0] * 200 + [0] + [1] * 199,
        upper_grid=(0.9,),
        lower_grid=(0.1,),
        weights=[1.0] * 399 + [2.0],
        max_weight=2.0,
    ) == (0.1, 0.9)
    # weights=None with max_weight=1.0 stays uniform (certifies at n=100), while max_weight=2.0 is non-uniform (None)
    assert certify_ltt_3zone_thresholds(
        [0.05] * 100 + [0.95] * 100, [0] * 100 + [1] * 100, upper_grid=(0.9,), lower_grid=(0.1,), max_weight=1.0
    ) == (0.1, 0.9)
    assert (
        certify_ltt_3zone_thresholds(
            [0.05] * 100 + [0.95] * 100, [0] * 100 + [1] * 100, upper_grid=(0.9,), lower_grid=(0.1,), max_weight=2.0
        )
        is None
    )

    bad_calls: tuple[tuple[Callable[[], object], str], ...] = (
        (lambda: certify_ltt_3zone_thresholds([0.1, 0.9], [0]), "equal length"),
        (lambda: certify_ltt_3zone_thresholds([0.1], [0, 1]), "equal length"),
        (lambda: certify_ltt_3zone_thresholds([0.5], [1], alpha_fdr=-0.1), "alpha_fdr"),
        (lambda: certify_ltt_3zone_thresholds([0.5], [1], alpha_fdr=1.1), "alpha_fdr"),
        (lambda: certify_ltt_3zone_thresholds([0.5], [1], alpha_fnr=-0.1), "alpha_fnr"),
        (lambda: certify_ltt_3zone_thresholds([0.5], [1], alpha_fnr=1.1), "alpha_fnr"),
        (lambda: certify_ltt_3zone_thresholds([0.5], [1], delta=-0.1), "delta"),
        (lambda: certify_ltt_3zone_thresholds([0.5], [1], delta=1.1), "delta"),
        (lambda: certify_ltt_3zone_thresholds([0.1, 0.9], [0, 1], lower_grid=[]), "lower_grid"),
        (lambda: certify_ltt_3zone_thresholds([0.1, 0.9], [0, 1], lower_grid=[0.0, 0.1]), "lower_grid"),
        (lambda: certify_ltt_3zone_thresholds([0.1, 0.9], [0, 1], lower_grid=[0.1, 1.0]), "lower_grid"),
        (lambda: certify_ltt_3zone_thresholds([0.1, 0.9], [0, 1], grid_steps=0), "grid_steps"),
        (lambda: certify_ltt_3zone_thresholds([0.1, 0.9], [0, 1], max_weight=-1.0), "max_weight"),
        (lambda: certify_ltt_3zone_thresholds([], [], weights=[], max_weight=-1.0), "max_weight"),
        (lambda: certify_ltt_3zone_thresholds([0.1, 0.9], [0, 1], weights=[1.0, 1.0, 1.0]), "equal length"),
        (lambda: certify_ltt_3zone_thresholds([0.1, 0.9], [0, 1], weights=[1.0, -0.5]), "strictly positive"),
    )
    for bad_call, pat in bad_calls:
        with pytest.raises(ValueError, match=pat):
            bad_call()
