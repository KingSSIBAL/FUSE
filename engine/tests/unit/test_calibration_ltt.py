"""Unit and Hypothesis tests for calibration, Cleanlab, LTT, and review_labels (PR43-13,52,55,56,80,119,120,128)."""

from __future__ import annotations

import math
import random
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from httpx import ASGITransport, AsyncClient
from hypothesis import given, settings
from hypothesis import strategies as st

from fused_engine.api.deps import set_active_store
from fused_engine.api.routers import review_labels as rl_mod
from fused_engine.api.routers.review_labels import calibration as cal_mod
from fused_engine.app import create_app
from fused_engine.review.calibration import (
    apply_beta_calibration,
    certify_ltt_3zone_thresholds,
    compute_calibrated_confident_joint,
    detect_noisy_labels_confident_learning,
    fit_asymmetric_beta_calibration,
    fit_noise_aware_beta_calibration,
)
from fused_engine.storage.models import Label, LabelSet, ModelVersion, ReviewRound
from fused_engine.storage.store import ProjectStore
from tests.conftest import capped_examples

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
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


def _seed_cal_project(
    store: ProjectStore,
    *,
    sources: Sequence[dict[str, Any]] | None = None,
    link_mode: str = "dedupe_only",
    mv_version: str | None = "v1",
    metrics_json: dict[str, Any] | None = None,
    label_sets: Sequence[tuple[str, str, str]] = (("ls1", "main", "human"),),
    round_ids: Sequence[tuple[str, str]] = (),
    extra_cfg: dict[str, Any] | None = None,
) -> None:
    cfg: dict[str, Any] = {
        **store.read_config(),
        "sources": list(sources) if sources is not None else [{"name": "people"}],
        "link_mode": link_mode,
        **(extra_cfg or {}),
    }
    store.write_config(cfg)
    now = datetime.now(UTC)
    with store.get_sqlite_session() as sess:
        if mv_version is not None:
            sess.add(
                ModelVersion(
                    version=mv_version,
                    kind="em",
                    applied=True,
                    threshold_weight=0.0,
                    settings_json={},
                    metrics_json=metrics_json or {},
                    created_at=now,
                )
            )
        for ls_id, ls_name, ls_kind in label_sets:
            sess.add(LabelSet(id=ls_id, name=ls_name, kind=ls_kind, created_at=now))
        sess.flush()
        for rr_id, ls_id in round_ids:
            sess.add(ReviewRound(id=rr_id, label_set_id=ls_id, model_in_version=mv_version, status="in_progress"))
        sess.commit()


def _add_label_rows(
    store: ProjectStore,
    specs: Sequence[tuple[str, str, str, str, str, str, float | None, str, str | None, datetime]],
    *,
    model_version: str | None = "v1",
) -> None:
    with store.get_sqlite_session() as sess:
        for lid, ls_id, ul, sl, ur, sr, sc, q_src, rr_id, ts in specs:
            sess.add(
                Label(
                    id=lid,
                    label_set_id=ls_id,
                    uid_l=ul,
                    src_l=sl,
                    uid_r=ur,
                    src_r=sr,
                    clerical_match_score=sc,
                    reviewer="qa",
                    queue_source=q_src,
                    round_id=rr_id,
                    model_version=model_version,
                    scores_visible=False,
                    created_at=ts,
                )
            )
        sess.commit()


def _write_parquet_rel(path: Path, columns: dict[str, Sequence[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns), path)


@pytest.mark.asyncio
async def test_calibration_holdout_quarantine_and_source_dedup(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify holdout 409 guard vs non-holdout kinds, score validation, multi-source dedup, and deterministic sort."""
    base_ts = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    _seed_cal_project(
        temp_project_store,
        sources=[],
        link_mode="link_only",
        label_sets=(("ls_ho", "ho", "holdout"), ("ls_bench", "bm", "benchmark"), ("ls_imp", "im", "imported")),
        round_ids=(("rnd_a", "ls_bench"),),
    )
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, "
        "source_dataset_l VARCHAR, source_dataset_r VARCHAR, match_probability DOUBLE, gamma_a INT)"
    )
    pair_rows = [
        ("1", "2", "alpha", "zeta", 0.05, 0),
        ("3", "4", "alpha", "zeta", 0.05, 0),
        ("5", "6", "default", "zeta", 0.10, 0),
        ("7", "8", "alpha", "zeta", 0.95, 2),
        ("9", "10", "alpha", "zeta", 0.95, 2),
        ("11", "12", "alpha", "zeta", 0.05, 0),
        ("13", "14", "alpha", "zeta", 0.95, 2),
        ("99", "100", "alpha", "zeta", 0.05, 0),
        ("101", "102", "alpha", "zeta", 0.95, 2),
        ("103", "104", "alpha", "zeta", 0.50, 1),
    ]
    con.executemany("INSERT INTO scored_pairs VALUES (?, ?, ?, ?, ?, ?)", pair_rows)
    _add_label_rows(
        temp_project_store,
        [
            ("lbl_z", "ls_bench", "1", "alpha", "2", "zeta", 0.0, "manual", "rnd_a", base_ts + timedelta(seconds=1)),
            ("lbl_dup_old", "ls_bench", "1", "alpha", "2", "zeta", 1.0, "manual", None, base_ts),
            ("lbl_dup_new", "ls_bench", "4", "zeta", "3", "alpha", 0.0, "manual", None, base_ts + timedelta(seconds=5)),
            (
                "lbl_dup_swap",
                "ls_bench",
                "3",
                "alpha",
                "4",
                "zeta",
                1.0,
                "manual",
                None,
                base_ts + timedelta(seconds=2),
            ),
            ("lbl_empty_src", "ls_bench", "5", "", "6", "zeta", 0.0, "manual", None, base_ts + timedelta(seconds=2)),
            (
                "lbl_tie_b",
                "ls_bench",
                "7",
                "alpha",
                "8",
                "zeta",
                1.0,
                "manual",
                "rnd_a",
                base_ts + timedelta(seconds=3),
            ),
            ("lbl_tie_a", "ls_bench", "9", "alpha", "10", "zeta", 1.0, "manual", None, base_ts + timedelta(seconds=3)),
            ("lbl_half", "ls_bench", "11", "alpha", "12", "zeta", 0.5, "manual", None, base_ts + timedelta(seconds=4)),
            ("lbl_neg", "ls_bench", "99", "alpha", "100", "zeta", -0.5, "manual", None, base_ts),
            ("lbl_hi", "ls_bench", "101", "alpha", "102", "zeta", 1.5, "manual", None, base_ts),
            ("lbl_nan", "ls_bench", "103", "alpha", "104", "zeta", float("nan"), "manual", None, base_ts),
            ("lbl_imp", "ls_imp", "1", "alpha", "2", "zeta", 1.0, "manual", None, base_ts + timedelta(seconds=99)),
            ("lbl_imp_extra", "ls_imp", "13", "alpha", "14", "zeta", 1.0, "manual", None, base_ts),
        ],
    )
    r_ho = await client.get("/api/v1/review/label-noise", params={"label_set_id": "ls_ho"})
    assert r_ho.status_code == 409
    assert r_ho.json()["code"] == "HOLDOUT_QUARANTINE_FORBIDDEN"

    r_noise = await client.get("/api/v1/review/label-noise", params={"label_set_id": "ls_bench"})
    assert r_noise.status_code == 200
    assert r_noise.json()["total_labeled"] == 6
    by_pair = {(it["uid_l"], it["uid_r"]): it for it in r_noise.json()["items"]}
    assert (by_pair[("1", "2")]["round_id"], by_pair[("1", "2")]["label_set_id"]) == ("rnd_a", "ls_bench")
    assert (by_pair[("3", "4")]["clerical_match_score"], by_pair[("5", "6")]["src_l"]) == (0.0, "default")
    assert (by_pair[("5", "6")]["round_id"], by_pair[("5", "6")]["label_set_id"]) == (None, "ls_bench")
    assert by_pair[("11", "12")]["self_confidence"] < 0.5

    r_all = await client.get("/api/v1/review/label-noise")
    assert r_all.status_code == 200
    assert r_all.json()["total_labeled"] == 7
    assert {(it["uid_l"], it["uid_r"]): it for it in r_all.json()["items"]}[("1", "2")]["clerical_match_score"] == 0.0

    assert (await client.post("/api/v1/review/calibrate-beta", json={"label_set_id": "ls_bench"})).status_code == 200
    with temp_project_store.get_sqlite_session() as sess:
        mv = sess.get(ModelVersion, "v1")
        assert mv is not None
        assert mv.metrics_json["beta_calibration"]["fitted_pair_keys"] == [
            "alpha:1:zeta:2",
            "default:5:zeta:6",
            "alpha:9:zeta:10",
            "alpha:7:zeta:8",
            "alpha:11:zeta:12",
            "alpha:3:zeta:4",
        ]


@pytest.mark.asyncio
async def test_calibration_single_source_canon_swap_dedup(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify _canon_label_dedup_key swaps (z1, default, a1, people) to deduplicate against imported (a1, z1)."""
    base_ts = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    _seed_cal_project(
        temp_project_store,
        sources=[{"name": "people"}],
        link_mode="dedupe_only",
        label_sets=(("ls_h", "hum", "human"), ("ls_i", "imp", "imported")),
    )
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, "
        "source_dataset_l VARCHAR, source_dataset_r VARCHAR, match_probability DOUBLE)"
    )
    con.executemany(
        "INSERT INTO scored_pairs VALUES (?, ?, ?, ?, ?)",
        [("a1", "z1", "people", "people", 0.90), ("b1", "b2", "people", "people", 0.10)],
    )
    _add_label_rows(
        temp_project_store,
        [
            ("lh_1", "ls_h", "z1", "default", "a1", "people", 1.0, "manual", None, base_ts + timedelta(seconds=10)),
            ("li_1", "ls_i", "a1", "people", "z1", "people", 0.0, "manual", None, base_ts + timedelta(seconds=9)),
            ("lh_2", "ls_h", "b1", "people", "b2", "people", 0.0, "manual", None, base_ts),
        ],
    )
    res = await client.get("/api/v1/review/label-noise")
    assert res.status_code == 200
    assert res.json()["total_labeled"] == 2
    by_u = {(it["uid_l"], it["uid_r"]): it for it in res.json()["items"]}
    assert by_u[("z1", "a1")]["clerical_match_score"] == 1.0
    assert by_u[("b1", "b2")]["clerical_match_score"] == 0.0


@pytest.mark.asyncio
async def test_calibration_parquet_uid_casting_uppercase_cols_and_fallbacks(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify Parquet read_parquet path, BIGINT TRY_CAST, uppercase prob/mw, custom UID col, and mv fallback."""
    base_ts = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    _seed_cal_project(
        temp_project_store,
        mv_version="v1",
        extra_cfg={"active_blocking_hash": "h16_test_parquet", "unique_id_column_name": "rec_id"},
    )
    pq_path = temp_project_store.pairs_dir / "h16_test_parquet" / "scored" / "v1" / "part_0.parquet"
    _write_parquet_rel(
        pq_path,
        {
            "rec_id_l": [1, 2, 3, 4, 5, 6],
            "rec_id_r": [101, 102, 103, 104, 105, 106],
            "source_dataset_l": ["people"] * 6,
            "source_dataset_r": ["people"] * 6,
            "MATCH_PROBABILITY": [0.05, 0.06, 0.08, 0.92, 0.94, 0.95],
            "MATCH_WEIGHT": [-4.0, -3.5, -3.0, 3.0, 3.5, 4.0],
            "gamma_a": [0, 0, 0, 2, 2, 2],
            "gamma_b": [1.0, None, float("nan"), 1.0, None, 0.0],
        },
    )
    _add_label_rows(
        temp_project_store,
        [
            (f"l{i}", "ls1", str(i), "people", str(100 + i), "people", 0.0 if i <= 3 else 1.0, "manual", None, base_ts)
            for i in range(1, 7)
        ]
        + [("l_bad", "ls1", "non_int", "people", "107", "people", 1.0, "manual", None, base_ts)],
    )
    res = await client.get("/api/v1/review/label-noise", params={"label_set_id": "ls1"})
    assert res.status_code == 200
    assert res.json()["total_labeled"] == 6
    assert all(not it["suspected_mislabel"] for it in res.json()["items"])

    with temp_project_store.get_sqlite_session() as sess:
        sess.add(ModelVersion(version="v2", kind="em", applied=False, settings_json={}, metrics_json={}))
        sess.commit()
    res_missing = await client.post(
        "/api/v1/review/calibrate-beta", json={"label_set_id": "ls1", "model_version": "v2"}
    )
    assert res_missing.status_code == 422
    assert res_missing.json()["code"] == "INSUFFICIENT_LABELS"


@pytest.mark.asyncio
async def test_calibration_pool_only_and_no_model_version_fallback(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify include_pool=True and mv_ver=None fallback_any=True with single-side source_dataset guard."""
    base_ts = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    _seed_cal_project(temp_project_store, mv_version=None, extra_cfg={"active_blocking_hash": "h16_pool_only"})
    pool_pq = temp_project_store.pairs_dir / "h16_pool_only" / "pool" / "review_pool_v1.parquet"
    _write_parquet_rel(
        pool_pq,
        {
            "unique_id_l": ["1", "2", "3", "4"],
            "unique_id_r": ["11", "12", "13", "14"],
            "source_dataset_l": ["people"] * 4,
            "match_probability": [0.1, 0.2, 0.8, 0.9],
        },
    )
    _add_label_rows(
        temp_project_store,
        [
            (f"p{i}", "ls1", str(i), "people", str(10 + i), "people", 0.0 if i <= 2 else 1.0, "manual", None, base_ts)
            for i in range(1, 5)
        ],
        model_version=None,
    )
    r_noise = await client.get("/api/v1/review/label-noise", params={"label_set_id": "ls1"})
    assert r_noise.status_code == 200
    assert r_noise.json()["total_labeled"] == 4
    r_beta = await client.post("/api/v1/review/calibrate-beta", json={"label_set_id": "ls1"})
    assert r_beta.status_code == 200
    assert r_beta.json()["persisted"] is False


@pytest.mark.asyncio
async def test_prob_and_weight_conversions_clamping_and_missing_cols(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify _to_prob_and_weight clamping [1e-6, 1-1e-6], 0.5 fallback, log2(p/(1-p)) features, and mw->prob."""
    base_ts = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    _seed_cal_project(temp_project_store, label_sets=(("ls_p", "prob_only", "human"), ("ls_mw", "mw_only", "human")))
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, "
        "source_dataset_l VARCHAR, source_dataset_r VARCHAR, match_probability DOUBLE)"
    )
    prob_vals: list[float | None] = [0.0, 0.05, 0.15, 0.35, None, 0.65, 0.85, 0.95, 1.0]
    con.executemany(
        "INSERT INTO scored_pairs VALUES (?, ?, ?, ?, ?)",
        [(f"{i:02d}", f"{10 + i:02d}", "people", "people", p) for i, p in enumerate(prob_vals, start=1)],
    )
    _add_label_rows(
        temp_project_store,
        [
            (
                f"lp_{i}",
                "ls_p",
                f"{i:02d}",
                "people",
                f"{10 + i:02d}",
                "people",
                0.0 if i <= 5 else 1.0,
                "manual",
                None,
                base_ts,
            )
            for i in range(1, 10)
        ],
    )
    r_p = await client.get("/api/v1/review/label-noise", params={"label_set_id": "ls_p"})
    assert r_p.status_code == 200
    by_u = {it["uid_l"]: it for it in r_p.json()["items"]}
    assert by_u["01"]["predicted_probability"] == pytest.approx(1e-6, abs=1e-9)
    assert by_u["05"]["predicted_probability"] == pytest.approx(0.5, abs=1e-9)
    assert by_u["09"]["predicted_probability"] == pytest.approx(0.999999, abs=1e-9)
    assert by_u["02"]["self_confidence"] == pytest.approx(0.578493, abs=1e-5)
    assert by_u["03"]["self_confidence"] == pytest.approx(0.613745, abs=1e-5)
    assert by_u["04"]["self_confidence"] == pytest.approx(0.583233, abs=1e-5)
    assert by_u["05"]["self_confidence"] == pytest.approx(0.576747, abs=1e-5)
    assert by_u["07"]["self_confidence"] == pytest.approx(0.458653, abs=1e-5)

    con.execute("DROP TABLE scored_pairs")
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, "
        "source_dataset_l VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE)"
    )
    con.executemany(
        "INSERT INTO scored_pairs VALUES (?, ?, ?, ?, ?)",
        [
            ("21", "31", "people", "people", -4.0),
            ("22", "32", "people", "people", -2.0),
            ("23", "33", "people", "people", None),
            ("24", "34", "people", "people", 4.0),
        ],
    )
    _add_label_rows(
        temp_project_store,
        [
            ("lm1", "ls_mw", "21", "people", "31", "people", 0.0, "manual", None, base_ts),
            ("lm2", "ls_mw", "22", "people", "32", "people", 0.0, "manual", None, base_ts),
            ("lm3", "ls_mw", "23", "people", "33", "people", 1.0, "manual", None, base_ts),
            ("lm4", "ls_mw", "24", "people", "34", "people", 1.0, "manual", None, base_ts),
        ],
    )
    r_mw = await client.get("/api/v1/review/label-noise", params={"label_set_id": "ls_mw"})
    assert r_mw.status_code == 200
    mw_u = {it["uid_l"]: it for it in r_mw.json()["items"]}
    assert mw_u["21"]["predicted_probability"] == pytest.approx(1.0 / 17.0, abs=1e-6)
    assert mw_u["23"]["predicted_probability"] == pytest.approx(0.5, abs=1e-6)
    assert mw_u["24"]["predicted_probability"] == pytest.approx(16.0 / 17.0, abs=1e-6)

    con.execute("DROP TABLE scored_pairs")
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, "
        "source_dataset_l VARCHAR, source_dataset_r VARCHAR, match_probability DOUBLE, match_weight DOUBLE)"
    )
    con.executemany(
        "INSERT INTO scored_pairs VALUES (?, ?, ?, ?, ?, ?)",
        [
            ("21", "31", "people", "people", 0.1, 3.0),
            ("22", "32", "people", "people", 0.1, 1.0),
            ("23", "33", "people", "people", 0.9, -1.0),
            ("24", "34", "people", "people", 0.9, -3.0),
        ],
    )
    r_both = await client.get("/api/v1/review/label-noise", params={"label_set_id": "ls_mw"})
    assert r_both.status_code == 200
    both_u = {it["uid_l"]: it for it in r_both.json()["items"]}
    assert both_u["21"]["predicted_probability"] == pytest.approx(0.1, abs=1e-6)
    assert both_u["24"]["predicted_probability"] == pytest.approx(0.9, abs=1e-6)
    assert both_u["21"]["self_confidence"] != pytest.approx(both_u["22"]["self_confidence"], abs=1e-4)


@pytest.mark.asyncio
async def test_active_importance_weights_clipping_empty_bins_and_queue_sources(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify active queue importance weights, 0.1/10.0 clips, empty-bin fallback, uniform bypass, and queue_source."""
    base_ts = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    _seed_cal_project(
        temp_project_store,
        label_sets=(
            ("ls_skew", "skew", "human"),
            ("ls_man", "man", "human"),
            ("ls_unif", "unif", "human"),
            ("ls_susp", "susp", "human"),
            ("ls_bridge", "br", "human"),
        ),
    )
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, "
        "source_dataset_l VARCHAR, source_dataset_r VARCHAR, match_probability DOUBLE, match_weight DOUBLE)"
    )
    pop: Sequence[tuple[str, str, str, str, float | None, float | None]] = (
        [(f"b0_{i}", f"r0_{i}", "people", "people", 0.05, -3.0) for i in range(200)]
        + [(f"b2_{i}", f"r2_{i}", "people", "people", 0.25, -1.1) for i in range(30)]
        + [("b5_0", "r5_0", "people", "people", None, 0.0)]
        + [(f"b8_{i}", f"r8_{i}", "people", "people", 0.85, 1.7) for i in range(20)]
        + [(f"b9_{i}", f"r9_{i}", "people", "people", 1.0 if i == 0 else 0.95, 3.0) for i in range(10)]
        + [(f"b9x_{i}", f"r9x_{i}", "people", "people", 0.95, 3.0) for i in range(5)]
        + [("nan_0", "rnan_0", "people", "people", float("nan"), 0.0)]
    )
    con.executemany("INSERT INTO scored_pairs VALUES (?, ?, ?, ?, ?, ?)", pop)
    skew_labels: Sequence[tuple[str, str, str, str, str, str, float | None, str, str | None, datetime]] = (
        [("s_0", "ls_skew", "b0_0", "people", "r0_0", "people", 0.0, "uncertain", None, base_ts)]
        + [
            (f"s_2_{i}", "ls_skew", f"b2_{i}", "people", f"r2_{i}", "people", 0.0, "manual", None, base_ts)
            for i in range(2)
        ]
        + [("s_5", "ls_skew", "b5_0", "people", "r5_0", "people", 0.0, "manual", None, base_ts)]
        + [
            (f"s_8_{i}", "ls_skew", f"b8_{i}", "people", f"r8_{i}", "people", 1.0, "manual", None, base_ts)
            for i in range(2)
        ]
        + [
            (f"s_9_{i}", "ls_skew", f"b9_{i}", "people", f"r9_{i}", "people", 1.0, "manual", None, base_ts)
            for i in range(10)
        ]
        + [
            (f"s_9e_{i}", "ls_skew", f"b9x_{i}", "people", f"r9x_{i}", "people", 1.0, "manual", None, base_ts)
            for i in range(5)
        ]
    )
    _add_label_rows(
        temp_project_store,
        [
            *skew_labels,
            ("m_0", "ls_man", "b0_0", "people", "r0_0", "people", 0.0, "", None, base_ts),
            ("m_1", "ls_man", "b9_0", "people", "r9_0", "people", 1.0, "manual", None, base_ts),
            ("su_0", "ls_susp", "b0_0", "people", "r0_0", "people", 0.0, "suspicious", None, base_ts),
            ("su_1", "ls_susp", "b9_0", "people", "r9_0", "people", 1.0, "manual", None, base_ts),
            ("br_0", "ls_bridge", "b0_0", "people", "r0_0", "people", 0.0, "bridge", None, base_ts),
            ("br_1", "ls_bridge", "b9_0", "people", "r9_0", "people", 1.0, "manual", None, base_ts),
            ("u_0", "ls_unif", "b0_0", "people", "r0_0", "people", 0.0, "uncertain", None, base_ts),
            ("u_1", "ls_unif", "b2_0", "people", "r2_0", "people", 0.0, "uncertain", None, base_ts),
            ("u_2", "ls_unif", "b8_0", "people", "r8_0", "people", 1.0, "uncertain", None, base_ts),
            ("u_3", "ls_unif", "b9_0", "people", "r9_0", "people", 1.0, "uncertain", None, base_ts),
        ],
    )

    r_skew = await client.post("/api/v1/review/calibrate-beta", json={"label_set_id": "ls_skew", "bins": 7})
    assert r_skew.status_code == 200
    b_skew = r_skew.json()
    assert b_skew["ece_before"] == pytest.approx(0.093307, abs=1e-5)
    assert b_skew["brier_before"] == pytest.approx(0.015277, abs=1e-5)
    assert b_skew["ece_after"] == pytest.approx(0.032636, abs=1e-5)
    assert b_skew["brier_after"] == pytest.approx(0.004327, abs=1e-5)
    with temp_project_store.get_sqlite_session() as sess:
        mv = sess.get(ModelVersion, "v1")
        assert mv is not None
        assert mv.metrics_json["beta_calibration"]["importance_weighted"] is True

    for ls_id, expected_iw in (("ls_man", False), ("ls_susp", True), ("ls_bridge", True)):
        assert (await client.post("/api/v1/review/calibrate-beta", json={"label_set_id": ls_id})).status_code == 200
        with temp_project_store.get_sqlite_session() as sess:
            mv = sess.get(ModelVersion, "v1")
            assert mv is not None
            assert mv.metrics_json["beta_calibration"]["importance_weighted"] is expected_iw

    con.execute("DELETE FROM scored_pairs")
    con.executemany(
        "INSERT INTO scored_pairs VALUES (?, ?, ?, ?, ?, ?)",
        [
            ("b0_0", "r0_0", "people", "people", 0.05, -3.0),
            ("b2_0", "r2_0", "people", "people", 0.25, -1.1),
            ("b8_0", "r8_0", "people", "people", 0.85, 1.7),
            ("b9_0", "r9_0", "people", "people", 0.95, 3.0),
        ],
    )
    assert (await client.post("/api/v1/review/calibrate-beta", json={"label_set_id": "ls_unif"})).status_code == 200
    with temp_project_store.get_sqlite_session() as sess:
        mv = sess.get(ModelVersion, "v1")
        assert mv is not None
        assert mv.metrics_json["beta_calibration"]["importance_weighted"] is False


@pytest.mark.asyncio
async def test_active_importance_weights_pop_tot_one_and_ltt_max_weight_boundary(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify pop_tot==1.0 non-skip and LTT max_weight=10.0/mean_w exact boundary (delta 0.055 vs 0.07)."""
    base_ts = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    _seed_cal_project(temp_project_store, label_sets=(("ls_one", "one", "human"), ("ls_mw_b", "mwb", "human")))
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, "
        "source_dataset_l VARCHAR, source_dataset_r VARCHAR, match_probability DOUBLE, match_weight DOUBLE)"
    )
    con.executemany(
        "INSERT INTO scored_pairs VALUES (?, ?, ?, ?, ?, ?)",
        [("1", "11", "people", "people", 0.1, -2.0), ("2", "12", "people", "people", None, 2.0)],
    )
    _add_label_rows(
        temp_project_store,
        [
            ("o1", "ls_one", "1", "people", "11", "people", 0.0, "uncertain", None, base_ts),
            ("o2", "ls_one", "2", "people", "12", "people", 1.0, "manual", None, base_ts),
        ],
    )
    assert (await client.post("/api/v1/review/calibrate-beta", json={"label_set_id": "ls_one"})).status_code == 200
    with temp_project_store.get_sqlite_session() as sess:
        mv = sess.get(ModelVersion, "v1")
        assert mv is not None
        assert mv.metrics_json["beta_calibration"]["importance_weighted"] is True

    con.execute("DELETE FROM scored_pairs")
    pop_4500 = (
        [(f"z_{i}", f"rz_{i}", "people", "people", 0.05, -3.0) for i in range(2250)]
        + [(f"m_{i}", f"rm_{i}", "people", "people", 0.55, 0.2) for i in range(1800)]
        + [(f"p_{i}", f"rp_{i}", "people", "people", 0.95, 3.0) for i in range(450)]
    )
    con.executemany("INSERT INTO scored_pairs VALUES (?, ?, ?, ?, ?, ?)", pop_4500)
    lbls_mw = [
        (f"lz_{i}", "ls_mw_b", f"z_{i}", "people", f"rz_{i}", "people", 0.0, "uncertain", None, base_ts)
        for i in range(50)
    ] + [
        (f"lp_{i}", "ls_mw_b", f"p_{i}", "people", f"rp_{i}", "people", 1.0, "manual", None, base_ts)
        for i in range(450)
    ]
    _add_label_rows(temp_project_store, lbls_mw)

    base_req = {
        "label_set_id": "ls_mw_b",
        "use_beta_calibration": False,
        "alpha_fdr": 0.45,
        "alpha_fnr": 0.45,
        "upper_grid": [0.9],
        "lower_grid": [0.1],
    }
    r_fail = await client.post("/api/v1/review/ltt-thresholds", json={**base_req, "delta": 0.055})
    assert r_fail.status_code == 200
    assert r_fail.json()["certified"] is False
    r_pass = await client.post("/api/v1/review/ltt-thresholds", json={**base_req, "delta": 0.07})
    assert r_pass.status_code == 200
    assert r_pass.json()["certified"] is True


@pytest.mark.asyncio
async def test_oof_folds_and_reliability_bins_exact_rounding(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify OOF k=1/k=2/k=5 branches, bins=3/7 exact rounding, and empty-bin continue."""
    base_ts = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    _seed_cal_project(
        temp_project_store, label_sets=(("ls_k1", "k1", "human"), ("ls_k2", "k2", "human"), ("ls_k5", "k5", "human"))
    )
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, "
        "source_dataset_l VARCHAR, source_dataset_r VARCHAR, match_probability DOUBLE)"
    )
    ps = [0.05, 0.08, 0.35, 0.38, 0.62, 0.68, 0.91, 0.95, 0.06, 0.33, 0.65, 0.94]
    ys = [0, 0, 0, 1, 0, 1, 1, 1, 0, 0, 1, 1]
    con.executemany(
        "INSERT INTO scored_pairs VALUES (?, ?, ?, ?, ?)",
        [(str(i), str(100 + i), "people", "people", p) for i, p in enumerate(ps)],
    )
    k1_rows = [
        (f"k1_{i}", "ls_k1", str(i), "people", str(100 + i), "people", float(y), "manual", None, base_ts)
        for i, y in ((0, 0), (1, 0), (2, 0), (8, 0), (9, 0), (7, 1))
    ]
    k2_rows = [
        (f"k2_{i}", "ls_k2", str(i), "people", str(100 + i), "people", float(y), "manual", None, base_ts)
        for i, y in ((0, 0), (1, 0), (6, 1), (7, 1))
    ]
    k5_rows = [
        (f"k5_{i:02d}", "ls_k5", str(i), "people", str(100 + i), "people", float(y), "manual", None, base_ts)
        for i, y in enumerate(ys)
    ]
    _add_label_rows(temp_project_store, k1_rows + k2_rows + k5_rows)

    r_k1 = await client.post("/api/v1/review/calibrate-beta", json={"label_set_id": "ls_k1", "bins": 3})
    assert r_k1.status_code == 200
    b1 = r_k1.json()
    assert b1["reliability_bins"][0]["bin_upper"] == pytest.approx(0.333333, abs=1e-9)
    assert b1["reliability_bins"][-1]["bin_lower"] == pytest.approx(0.666667, abs=1e-9)
    assert b1["brier_after"] != b1["brier_before"]

    r_k2 = await client.post("/api/v1/review/calibrate-beta", json={"label_set_id": "ls_k2", "bins": 7})
    assert r_k2.status_code == 200
    b2 = r_k2.json()
    assert b2["ece_before"] == 0.0675
    assert b2["brier_before"] == 0.004875
    assert round(b2["ece_after"], 6) != round(b2["ece_before"], 6)
    assert round(b2["brier_after"], 6) != round(b2["brier_before"], 6)
    assert (b2["ece_after"], b2["brier_after"]) == (0.021917, 0.000637)

    r_k5 = await client.post("/api/v1/review/calibrate-beta", json={"label_set_id": "ls_k5", "bins": 7})
    assert r_k5.status_code == 200
    b5 = r_k5.json()
    assert (b5["ece_before"], b5["brier_before"], b5["ece_after"], b5["brier_after"]) == (
        0.041667,
        0.104317,
        0.212202,
        0.153136,
    )
    assert [
        (x["bin_lower"], x["bin_upper"], x["count"], x["mean_predicted"], x["empirical_positive_rate"])
        for x in b5["reliability_bins"]
    ] == [
        (0.0, 0.142857, 5, 0.050114, 0.2),
        (0.285714, 0.428571, 1, 0.327768, 0.0),
        (0.571429, 0.714286, 1, 0.670276, 1.0),
        (0.714286, 0.857143, 1, 0.719939, 1.0),
        (0.857143, 1.0, 4, 0.96486, 0.75),
    ]


@pytest.mark.asyncio
async def test_reliability_asymmetric_noise_and_brier_clamping(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify asymmetric (eta_01, eta_10) denom_noise floor and [0.0, 1.0] clamping of empirical rate and Brier."""
    base_ts = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    _seed_cal_project(temp_project_store, label_sets=(("ls_k5", "k5", "human"), ("ls_bhi", "bhi", "human")))
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, "
        "source_dataset_l VARCHAR, source_dataset_r VARCHAR, match_probability DOUBLE)"
    )
    ps = [0.05, 0.08, 0.35, 0.38, 0.62, 0.68, 0.91, 0.95, 0.06, 0.33, 0.65, 0.94]
    ys = [0, 0, 0, 1, 0, 1, 1, 1, 0, 0, 1, 1]
    con.executemany(
        "INSERT INTO scored_pairs VALUES (?, ?, ?, ?, ?)",
        [(str(i), str(100 + i), "people", "people", p) for i, p in enumerate(ps)],
    )
    _add_label_rows(
        temp_project_store,
        [
            (f"k5_{i:02d}", "ls_k5", str(i), "people", str(100 + i), "people", float(y), "manual", None, base_ts)
            for i, y in enumerate(ys)
        ]
        + [
            ("bh0", "ls_bhi", "0", "people", "100", "people", 1.0, "manual", None, base_ts),
            ("bh1", "ls_bhi", "7", "people", "107", "people", 0.0, "manual", None, base_ts),
        ],
    )

    monkeypatch.setattr(rl_mod, "fit_asymmetric_beta_calibration", lambda *_a, **_kw: (1.0, 1.0, 0.0, 0.10, 0.35))
    r_ext = await client.post("/api/v1/review/calibrate-beta", json={"label_set_id": "ls_k5", "bins": 7})
    assert r_ext.status_code == 200
    b_ext = r_ext.json()
    assert b_ext["eta"] == 0.225
    assert b_ext["ece_before"] == 0.137727
    assert b_ext["brier_before"] == 0.0
    assert b_ext["reliability_bins"][0]["empirical_positive_rate"] == 0.181818
    assert b_ext["reliability_bins"][1]["empirical_positive_rate"] == 0.0
    assert b_ext["reliability_bins"][-1]["empirical_positive_rate"] == 1.0

    monkeypatch.setattr(rl_mod, "fit_asymmetric_beta_calibration", lambda *_a, **_kw: (1.0, 1.0, 0.0, 0.55, 0.60))
    r_cap = await client.post("/api/v1/review/calibrate-beta", json={"label_set_id": "ls_k5", "bins": 7})
    assert r_cap.status_code == 200
    assert r_cap.json()["eta"] == 0.499999
    assert r_cap.json()["ece_before"] == 0.208333
    assert r_cap.json()["brier_before"] == 0.0

    monkeypatch.setattr(rl_mod, "fit_asymmetric_beta_calibration", lambda *_a, **_kw: (1.0, 1.0, 0.0, 0.20, 0.30))
    r_bhi = await client.post("/api/v1/review/calibrate-beta", json={"label_set_id": "ls_bhi", "bins": 2})
    assert r_bhi.status_code == 200
    assert r_bhi.json()["brier_before"] == pytest.approx(1.0, abs=1e-6)

    monkeypatch.setattr(rl_mod, "fit_asymmetric_beta_calibration", lambda *_a, **_kw: (50.0, 50.0, 0.0, 0.0, 0.0))
    monkeypatch.setattr(cal_mod, "fit_asymmetric_beta_calibration", lambda *_a, **_kw: (50.0, 50.0, 0.0, 0.0, 0.0))
    r_sat = await client.post("/api/v1/review/calibrate-beta", json={"label_set_id": "ls_k5", "bins": 10})
    assert r_sat.status_code == 200
    assert r_sat.json()["reliability_bins"][-1]["bin_lower"] == 0.9


@pytest.mark.asyncio
async def test_ltt_saved_beta_stratified_split_and_zone_empirical_stats(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify _apply_saved_beta, _stratified_beta_ltt_split sizes, and _zone_empirical_stats boundaries/weights."""
    base_ts = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    _seed_cal_project(
        temp_project_store,
        metrics_json={"beta_calibration": {"a": 2.5, "b": 2.5, "c": 0.0, "fitted_pair_keys": []}},
        label_sets=(
            ("ls_saved", "saved", "human"),
            ("ls_s20", "s20", "human"),
            ("ls_s12", "s12", "human"),
            ("ls_s11", "s11", "human"),
            ("ls_zone", "zone", "human"),
        ),
    )
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, "
        "source_dataset_l VARCHAR, source_dataset_r VARCHAR, match_probability DOUBLE)"
    )
    saved_pairs = [(f"sv_{i}", f"rsv_{i}", "people", "people", 0.25 if i < 100 else 0.75) for i in range(200)]
    split_pairs = [(f"a_{i:02d}", f"b_{i:02d}", "people", "people", 0.05 if i < 10 else 0.95) for i in range(20)]
    zone_ps = [0.05] * 141 + [0.10] * 8 + [0.50] * 4 + [0.90] * 8 + [0.95] * 143
    zone_ys = [0] * 148 + [1] + [0, 1, 0, 1] + [0] + [1] * 150
    zone_ws = [0.001] * 148 + [0.003] + [0.001] * 4 + [0.002] + [0.001] * 150
    zone_pairs = [(f"zn_{i:03d}", f"rzn_{i:03d}", "people", "people", p) for i, p in enumerate(zone_ps)]
    con.executemany("INSERT INTO scored_pairs VALUES (?, ?, ?, ?, ?)", saved_pairs + split_pairs + zone_pairs)

    lbl_rows: list[tuple[str, str, str, str, str, str, float | None, str, str | None, datetime]] = [
        (
            f"sv_{i}",
            "ls_saved",
            f"sv_{i}",
            "people",
            f"rsv_{i}",
            "people",
            0.0 if i < 100 else 1.0,
            "manual",
            None,
            base_ts,
        )
        for i in range(200)
    ]
    lbl_rows += [
        (
            f"s20_{i}",
            "ls_s20",
            f"a_{i:02d}",
            "people",
            f"b_{i:02d}",
            "people",
            0.0 if i < 10 else 1.0,
            "manual",
            None,
            base_ts,
        )
        for i in range(20)
    ]
    lbl_rows += [
        (
            f"s12_{i}",
            "ls_s12",
            f"a_{i:02d}",
            "people",
            f"b_{i:02d}",
            "people",
            0.0 if i < 10 else 1.0,
            "manual",
            None,
            base_ts,
        )
        for i in range(12)
    ]
    lbl_rows += [
        (
            f"s11_{i}",
            "ls_s11",
            f"a_{i:02d}",
            "people",
            f"b_{i:02d}",
            "people",
            0.0 if i < 10 else 1.0,
            "manual",
            None,
            base_ts,
        )
        for i in range(11)
    ]
    lbl_rows += [
        (f"zn_{i:03d}", "ls_zone", f"zn_{i:03d}", "people", f"rzn_{i:03d}", "people", float(y), "manual", None, base_ts)
        for i, y in enumerate(zone_ys)
    ]
    _add_label_rows(temp_project_store, lbl_rows)

    r_sv = await client.post(
        "/api/v1/review/ltt-thresholds",
        json={"label_set_id": "ls_saved", "use_beta_calibration": True, "upper_grid": [0.9], "lower_grid": [0.1]},
    )
    assert r_sv.status_code == 200
    assert r_sv.json()["certified"] is True

    all_keys = [f"people:a_{i:02d}:people:b_{i:02d}" for i in range(20)]
    with temp_project_store.get_sqlite_session() as sess:
        mv = sess.get(ModelVersion, "v1")
        assert mv is not None
        mv.metrics_json = {"beta_calibration": {"a": 1.0, "b": 1.0, "c": 0.0, "fitted_pair_keys": all_keys}}
        sess.add(mv)
        sess.commit()

    for ls_id, expected_n in (("ls_s20", 14), ("ls_s12", 8), ("ls_s11", 8)):
        r_sp = await client.post(
            "/api/v1/review/ltt-thresholds",
            json={"label_set_id": ls_id, "use_beta_calibration": True, "upper_grid": [0.9], "lower_grid": [0.1]},
        )
        assert r_sp.status_code == 200
        assert r_sp.json()["sample_count"] == expected_n

    r_zn = await client.post(
        "/api/v1/review/ltt-thresholds",
        json={
            "label_set_id": "ls_zone",
            "use_beta_calibration": False,
            "alpha_fdr": 0.20,
            "alpha_fnr": 0.20,
            "delta": 0.05,
            "upper_grid": [0.90],
            "lower_grid": [0.10],
            "weights": zone_ws,
            "max_weight": 0.003,
        },
    )
    assert r_zn.status_code == 200
    zb = r_zn.json()
    assert zb["certified"] is True
    assert (zb["auto_reject_count"], zb["clerical_count"], zb["auto_accept_count"]) == (149, 4, 151)
    assert zb["empirical_fnr"] == 0.019868
    assert zb["empirical_fdr"] == 0.013158


@pytest.mark.asyncio
async def test_calibration_empty_missing_prob_and_malformed_saved_beta(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify empty label sets, missing prob_sql / pop_tot==0 importance fallback, and malformed saved beta fallback."""
    base_ts = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    _seed_cal_project(
        temp_project_store, metrics_json={}, label_sets=(("ls_empty", "empty", "human"), ("ls_g", "gamma", "human"))
    )
    r_empty = await client.get("/api/v1/review/label-noise", params={"label_set_id": "ls_empty"})
    assert r_empty.status_code == 200
    assert r_empty.json()["total_labeled"] == 0

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, "
        "source_dataset_l VARCHAR, source_dataset_r VARCHAR, gamma_a INT)"
    )
    con.executemany(
        "INSERT INTO scored_pairs VALUES (?, ?, ?, ?, ?)",
        [("1", "11", "people", "people", 0), ("2", "12", "people", "people", 2)],
    )
    _add_label_rows(
        temp_project_store,
        [
            ("g1", "ls_g", "1", "people", "11", "people", 0.0, "uncertain", None, base_ts),
            ("g2", "ls_g", "2", "people", "12", "people", 1.0, "manual", None, base_ts),
        ],
    )
    assert (await client.post("/api/v1/review/calibrate-beta", json={"label_set_id": "ls_g"})).status_code == 200
    with temp_project_store.get_sqlite_session() as sess:
        mv = sess.get(ModelVersion, "v1")
        assert mv is not None
        assert mv.metrics_json["beta_calibration"]["importance_weighted"] is False
        mv.metrics_json = {}
        sess.add(mv)
        sess.commit()

    r_ltt_empty_m = await client.post(
        "/api/v1/review/ltt-thresholds",
        json={"label_set_id": "ls_g", "use_beta_calibration": True, "upper_grid": [0.9], "lower_grid": [0.1]},
    )
    assert r_ltt_empty_m.status_code == 200
    assert r_ltt_empty_m.json()["certified"] is False

    con.execute("DROP TABLE scored_pairs")
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, "
        "source_dataset_l VARCHAR, source_dataset_r VARCHAR, match_probability DOUBLE)"
    )
    con.executemany(
        "INSERT INTO scored_pairs VALUES (?, ?, ?, ?, ?)",
        [("1", "11", "people", "people", None), ("2", "12", "people", "people", float("nan"))],
    )
    with temp_project_store.get_sqlite_session() as sess:
        mv = sess.get(ModelVersion, "v1")
        assert mv is not None
        mv.metrics_json = {"beta_calibration": {"a": "bad", "b": 1.0, "c": 0.0}}
        sess.add(mv)
        sess.commit()
    r_ltt_bad_bc = await client.post(
        "/api/v1/review/ltt-thresholds",
        json={"label_set_id": "ls_g", "use_beta_calibration": True, "upper_grid": [0.9], "lower_grid": [0.1]},
    )
    assert r_ltt_bad_bc.status_code == 200
    assert r_ltt_bad_bc.json()["certified"] is False
    assert (await client.post("/api/v1/review/calibrate-beta", json={"label_set_id": "ls_g"})).status_code == 200
    with temp_project_store.get_sqlite_session() as sess:
        mv = sess.get(ModelVersion, "v1")
        assert mv is not None
        assert mv.metrics_json["beta_calibration"]["importance_weighted"] is False


@pytest.mark.asyncio
async def test_calibration_parquet_bin_clamp_dedup_break_and_alpha_col(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify Parquet pop_hist LEAST(bins-1) on p=1.0, match_probability col priority, multi-source dedup, and continue."""
    base_ts = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    _seed_cal_project(
        temp_project_store,
        sources=[{"name": "crm"}, {"name": "erp"}],
        link_mode="link_only",
        extra_cfg={"active_blocking_hash": "h16_cal_pq"},
        label_sets=(("ls_pq_bin", "pqbin", "human"),),
    )
    pq_path = temp_project_store.pairs_dir / "h16_cal_pq" / "scored" / "v1" / "part_0.parquet"
    _write_parquet_rel(
        pq_path,
        {
            "alpha_col": [0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01],
            "unique_id_l": ["1", "3", "5", "7", "8", "9", "10"],
            "source_dataset_l": ["crm", "crm", "crm", "crm", "crm", "crm", "crm"],
            "unique_id_r": ["2", "4", "6", "17", "18", "19", "20"],
            "source_dataset_r": ["erp", "crm", "erp", "erp", "erp", "erp", "erp"],
            "match_probability": [0.05, 0.55, 0.95, 1.0, 1.0, 1.0, 0.55],
        },
    )
    with temp_project_store.get_sqlite_session() as sess:
        for rid in ("r1", "r2", "r3", "r4"):
            sess.add(ReviewRound(id=rid, label_set_id="ls_pq_bin", model_in_version="v1", status="completed"))
        sess.commit()
    _add_label_rows(
        temp_project_store,
        [
            ("p_dup_new", "ls_pq_bin", "3", "crm", "4", "crm", 0.0, "manual", "r1", base_ts + timedelta(seconds=10)),
            ("p_dup_old", "ls_pq_bin", "4", "src_crm", "3", "crm", 1.0, "manual", "r1", base_ts + timedelta(seconds=5)),
            ("p_low", "ls_pq_bin", "1", "crm", "2", "erp", 0.0, "uncertain", "r2", base_ts + timedelta(seconds=2)),
            ("p_hi", "ls_pq_bin", "5", "crm", "6", "erp", 1.0, "manual", "r3", base_ts + timedelta(seconds=1)),
            ("p_other_s", "ls_pq_bin", "1", "crm", "2", "default", 0.0, "manual", "r4", base_ts),
        ],
    )
    r_noise = await client.get("/api/v1/review/label-noise", params={"label_set_id": "ls_pq_bin", "folds": 2})
    assert r_noise.status_code == 200
    assert r_noise.json()["total_labeled"] == 4
    by_pair = {(it["uid_l"], it["src_r"], it["round_id"]): it for it in r_noise.json()["items"]}
    assert by_pair[("5", "erp", "r3")]["predicted_probability"] == 0.95
    assert ("1", "default", "r4") in by_pair

    r_cal = await client.post("/api/v1/review/calibrate-beta", json={"label_set_id": "ls_pq_bin", "bins": 10})
    assert r_cal.status_code == 200
    assert r_cal.json()["sample_count"] == 4
    with temp_project_store.get_sqlite_session() as sess:
        mv = sess.get(ModelVersion, "v1")
        assert mv is not None
        assert mv.metrics_json["beta_calibration"]["importance_weighted"] is True
    assert r_cal.json()["ece_before"] == pytest.approx(0.192857, abs=1e-6)
    assert r_cal.json()["brier_before"] == pytest.approx(0.088214, abs=1e-6)


@pytest.mark.asyncio
async def test_ltt_stratified_split_tiny_boundaries_and_max_eta_default(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _stratified_beta_ltt_split tiny pos/neg edge boundaries (1/4, 4/1, 2/2, 4/2) and default max_eta=0.30."""
    base_ts = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    _seed_cal_project(
        temp_project_store,
        label_sets=(
            ("ls_1p1n", "p1n1", "human"),
            ("ls_1p4n", "p1n4", "human"),
            ("ls_4p1n", "p4n1", "human"),
            ("ls_2p2n", "p2n2", "human"),
            ("ls_4p2n", "p4n2", "human"),
        ),
    )
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, "
        "source_dataset_l VARCHAR, source_dataset_r VARCHAR, match_probability DOUBLE)"
    )
    con.executemany(
        "INSERT INTO scored_pairs VALUES (?, ?, ?, ?, ?)",
        [(f"u{i}", f"v{i}", "people", "people", 0.05 if i < 5 else 0.95) for i in range(10)],
    )
    rows: list[tuple[str, str, str, str, str, str, float | None, str, str | None, datetime]] = []
    specs: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...] = (
        ("ls_1p1n", (5,), (0,)),
        ("ls_1p4n", (5,), (0, 1, 2, 3)),
        ("ls_4p1n", (5, 6, 7, 8), (0,)),
        ("ls_2p2n", (5, 6), (0, 1)),
        ("ls_4p2n", (5, 6, 7, 8), (0, 1)),
    )
    for ls_id, pos_ids, neg_ids in specs:
        for i in (*pos_ids, *neg_ids):
            rows.append(
                (
                    f"{ls_id}_{i}",
                    ls_id,
                    f"u{i}",
                    "people",
                    f"v{i}",
                    "people",
                    1.0 if i >= 5 else 0.0,
                    "manual",
                    None,
                    base_ts,
                )
            )
    _add_label_rows(temp_project_store, rows)

    overlap_8 = [f"people:u{i}:people:v{i}" for i in range(8)]
    with temp_project_store.get_sqlite_session() as sess:
        mv = sess.get(ModelVersion, "v1")
        assert mv is not None
        mv.metrics_json = {"beta_calibration": {"a": 1.0, "b": 1.0, "c": 0.0, "fitted_pair_keys": overlap_8}}
        sess.add(mv)
        sess.commit()

    seen_max_etas: list[float] = []

    def _spy_fit(probs: Any, ys: Any, *, max_eta: float = 0.30) -> tuple[float, float, float, float]:
        seen_max_etas.append(max_eta)
        return fit_noise_aware_beta_calibration(probs, ys, max_eta=max_eta)

    monkeypatch.setattr(rl_mod, "fit_noise_aware_beta_calibration", _spy_fit)
    for ls_id, exp_n in (("ls_1p1n", 2), ("ls_1p4n", 4), ("ls_4p1n", 4), ("ls_2p2n", 2), ("ls_4p2n", 4)):
        r_sp = await client.post(
            "/api/v1/review/ltt-thresholds",
            json={"label_set_id": ls_id, "use_beta_calibration": True, "upper_grid": [0.9], "lower_grid": [0.1]},
        )
        assert r_sp.status_code == 200
        assert r_sp.json()["sample_count"] == exp_n
    assert seen_max_etas == [0.30, 0.30, 0.30, 0.30]


@pytest.mark.asyncio
async def test_ltt_disjoint_weights_validation_and_metrics_json_merge(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify exact 2-disjoint split, extra-length/non-uniform weights 422, and mv.metrics_json preservation."""
    base_ts = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    _seed_cal_project(
        temp_project_store,
        metrics_json={"existing_key": "keep"},
        label_sets=(("ls_disj2", "disj2", "human"), ("ls_cert30", "cert30", "human")),
    )
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, "
        "source_dataset_l VARCHAR, source_dataset_r VARCHAR, match_probability DOUBLE)"
    )
    con.executemany(
        "INSERT INTO scored_pairs VALUES (?, ?, ?, ?, ?)",
        [(f"u{i}", f"v{i}", "people", "people", 0.05 if i < 5 else 0.95) for i in range(10)]
        + [(f"c{i}", f"d{i}", "people", "people", 0.05 if i < 15 else 0.95) for i in range(30)],
    )
    rows = [
        (f"d_{i}", "ls_disj2", f"u{i}", "people", f"v{i}", "people", 0.0 if i < 5 else 1.0, "manual", None, base_ts)
        for i in range(10)
    ] + [
        (f"c_{i}", "ls_cert30", f"c{i}", "people", f"d{i}", "people", 0.0 if i < 15 else 1.0, "manual", None, base_ts)
        for i in range(30)
    ]
    _add_label_rows(temp_project_store, rows)

    overlap_8 = [f"people:u{i}:people:v{i}" for i in range(8)]
    with temp_project_store.get_sqlite_session() as sess:
        mv = sess.get(ModelVersion, "v1")
        assert mv is not None
        mv.metrics_json = {
            "existing_key": "keep",
            "beta_calibration": {"a": 1.0, "b": 1.0, "c": 0.0, "fitted_pair_keys": overlap_8},
        }
        sess.add(mv)
        sess.commit()

    r_bad_w = await client.post(
        "/api/v1/review/ltt-thresholds",
        json={"label_set_id": "ls_disj2", "use_beta_calibration": True, "weights": [1.0] * 11, "max_weight": 1.0},
    )
    assert (r_bad_w.status_code, r_bad_w.json()["code"]) == (422, "INVALID_LTT_PARAMS")

    r_need_mw = await client.post(
        "/api/v1/review/ltt-thresholds",
        json={"label_set_id": "ls_disj2", "use_beta_calibration": True, "weights": [1.0] * 9 + [2.0]},
    )
    assert (r_need_mw.status_code, r_need_mw.json()["code"]) == (422, "INVALID_LTT_PARAMS")

    r_ok2 = await client.post(
        "/api/v1/review/ltt-thresholds",
        json={"label_set_id": "ls_disj2", "use_beta_calibration": True, "upper_grid": [0.9], "lower_grid": [0.1]},
    )
    assert r_ok2.status_code == 200
    assert r_ok2.json()["sample_count"] == 2

    r_cert = await client.post(
        "/api/v1/review/ltt-thresholds",
        json={
            "label_set_id": "ls_cert30",
            "use_beta_calibration": True,
            "alpha_fdr": 0.25,
            "alpha_fnr": 0.25,
            "delta": 0.25,
            "upper_grid": [0.9],
            "lower_grid": [0.1],
        },
    )
    assert r_cert.status_code == 200
    assert r_cert.json()["certified"] is True
    with temp_project_store.get_sqlite_session() as sess:
        mv = sess.get(ModelVersion, "v1")
        assert mv is not None
        assert mv.metrics_json["existing_key"] == "keep"
        assert "ltt_thresholds" in mv.metrics_json


@pytest.mark.asyncio
async def test_calibration_importance_weights_parquet_fallback_and_pool_only_ece(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify mv_ver=None scored parquet, pool parquet, DuckDB review_pool table, and exact bins=10 IW boundary."""
    base_ts = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    _seed_cal_project(
        temp_project_store,
        mv_version=None,
        sources=[{"name": "crm"}],
        link_mode="dedupe_only",
        extra_cfg={"active_blocking_hash": "h16_iw_fb"},
        label_sets=(("ls_fb", "fb", "human"),),
    )
    pq_fb = temp_project_store.pairs_dir / "h16_iw_fb" / "scored" / "v_other" / "part_0.parquet"
    probs = [0.05] * 80 + [0.095] * 10 + [0.105] * 10 + [0.95] * 10
    n_tot = len(probs)
    _write_parquet_rel(
        pq_fb,
        {
            "unique_id_l": [str(i) for i in range(n_tot)],
            "source_dataset_l": ["crm"] * n_tot,
            "unique_id_r": [str(1000 + i) for i in range(n_tot)],
            "source_dataset_r": ["crm"] * n_tot,
            "match_probability": probs,
        },
    )
    _add_label_rows(
        temp_project_store,
        [
            ("fb_0", "ls_fb", "80", "crm", "1080", "crm", 0.0, "uncertain", None, base_ts),
            ("fb_1", "ls_fb", "90", "crm", "1090", "crm", 0.0, "manual", None, base_ts),
            ("fb_2", "ls_fb", "100", "crm", "1100", "crm", 1.0, "manual", None, base_ts),
            ("fb_3", "ls_fb", "101", "crm", "1101", "crm", 1.0, "manual", None, base_ts),
            ("fb_4", "ls_fb", "102", "crm", "1102", "crm", 1.0, "manual", None, base_ts),
            ("fb_5", "ls_fb", "103", "crm", "1103", "crm", 0.0, "manual", None, base_ts),
        ],
        model_version=None,
    )
    r_fb = await client.post("/api/v1/review/calibrate-beta", json={"label_set_id": "ls_fb", "bins": 10})
    assert r_fb.status_code == 200
    assert r_fb.json()["persisted"] is False
    assert r_fb.json()["ece_before"] == pytest.approx(0.087538, abs=1e-6)
    fb_brier = r_fb.json()["brier_before"]

    # Pool-only (no scored/ directory) also applies importance weights via include_pool=True
    for fp in pq_fb.parent.glob("*.parquet"):
        fp.unlink()
    pq_pool = temp_project_store.pairs_dir / "h16_iw_fb" / "pool" / "review_pool_v1.parquet"
    _write_parquet_rel(
        pq_pool,
        {
            "unique_id_l": [str(i) for i in range(n_tot)],
            "source_dataset_l": ["crm"] * n_tot,
            "unique_id_r": [str(1000 + i) for i in range(n_tot)],
            "source_dataset_r": ["crm"] * n_tot,
            "match_probability": probs,
        },
    )
    r_pl = await client.post("/api/v1/review/calibrate-beta", json={"label_set_id": "ls_fb", "bins": 10})
    assert r_pl.status_code == 200
    assert r_pl.json()["ece_before"] == pytest.approx(0.087538, abs=1e-6)
    assert r_pl.json()["brier_before"] == pytest.approx(fb_brier, abs=1e-6)

    # DuckDB review_pool table with mv_ver=None exercises fallback_any=(mv_ver is None) in _compute_active_importance_weights
    pq_pool.unlink()
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE review_pool (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_probability DOUBLE)"
    )
    con.executemany(
        "INSERT INTO review_pool VALUES (?, 'crm', ?, 'crm', ?)",
        [(str(i), str(1000 + i), p) for i, p in enumerate(probs)],
    )
    r_tbl = await client.post("/api/v1/review/calibrate-beta", json={"label_set_id": "ls_fb", "bins": 10})
    assert r_tbl.status_code == 200
    assert r_tbl.json()["ece_before"] == pytest.approx(0.087538, abs=1e-6)
    assert r_tbl.json()["brier_before"] == pytest.approx(fb_brier, abs=1e-6)


@pytest.mark.asyncio
async def test_calibration_default_only_multi_src_dedup_and_iw_scale_single_row(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify non_def len 0 & >=2 dedup guards, single-row active IW index 0, and mean_w division scaling."""
    base_ts = datetime(2026, 6, 15, 12, 0, tzinfo=UTC)
    _seed_cal_project(
        temp_project_store,
        sources=[],
        link_mode="link_only",
        label_sets=(
            ("ls_def0", "def0", "human"),
            ("ls_multi2", "multi2", "human"),
            ("ls_one", "one", "human"),
            ("ls_slight", "slight", "human"),
        ),
    )
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, "
        "source_dataset_l VARCHAR, source_dataset_r VARCHAR, match_probability DOUBLE)"
    )
    pop_rows = [
        ("5", "6", "default", "zeta", 0.10),
        ("5", "6", "alpha", "zeta", 0.10),
        ("5", "6", "zeta", "zeta", 0.10),
        ("1", "2", "default", "default", 0.90),
    ]
    pop_rows += [(f"p0_{i}", f"q0_{i}", "s", "s", 0.05) for i in range(500)]
    pop_rows += [(f"p9_{i}", f"q9_{i}", "s", "s", 0.95) for i in range(501)]
    con.executemany("INSERT INTO scored_pairs VALUES (?, ?, ?, ?, ?)", pop_rows)
    slight_lbls = [
        (f"sl0_{i}", "ls_slight", f"p0_{i}", "s", f"q0_{i}", "s", 0.0, "uncertain", None, base_ts) for i in range(25)
    ] + [(f"sl9_{i}", "ls_slight", f"p9_{i}", "s", f"q9_{i}", "s", 1.0, "manual", None, base_ts) for i in range(25)]
    _add_label_rows(
        temp_project_store,
        [
            ("d0", "ls_def0", "1", "default", "2", "default", 1.0, "manual", None, base_ts),
            ("m0", "ls_multi2", "5", "default", "6", "zeta", 0.0, "manual", None, base_ts),
            ("m1", "ls_multi2", "5", "alpha", "6", "zeta", 0.0, "manual", None, base_ts),
            ("m2", "ls_multi2", "5", "zeta", "6", "zeta", 0.0, "manual", None, base_ts),
            ("o0", "ls_one", "p0_0", "s", "q0_0", "s", 0.0, "uncertain", None, base_ts),
            *slight_lbls,
        ],
    )
    r_d0 = await client.get("/api/v1/review/label-noise", params={"label_set_id": "ls_def0"})
    assert (r_d0.status_code, r_d0.json()["total_labeled"]) == (200, 1)
    r_m2 = await client.get("/api/v1/review/label-noise", params={"label_set_id": "ls_multi2"})
    assert (r_m2.status_code, r_m2.json()["total_labeled"]) == (200, 3)

    r_one = await client.post("/api/v1/review/calibrate-beta", json={"label_set_id": "ls_one"})
    assert (r_one.status_code, r_one.json()["sample_count"]) == (200, 1)

    r_sl = await client.post("/api/v1/review/calibrate-beta", json={"label_set_id": "ls_slight", "bins": 10})
    assert r_sl.status_code == 200
    with temp_project_store.get_sqlite_session() as sess:
        mv = sess.get(ModelVersion, "v1")
        assert mv is not None
        assert mv.metrics_json["beta_calibration"]["importance_weighted"] is True
