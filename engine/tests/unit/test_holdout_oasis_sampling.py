"""Unit and Hypothesis tests for holdout, OASIS, and review sampling (PR43-14,54,78,94,95,121,129,131)."""

from __future__ import annotations

import contextlib
import math
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi import HTTPException
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from sqlalchemy import text

from fused_engine.api.routers.dashboard_holdout_context import HoldoutEvalContext
from fused_engine.api.routers.dashboard_holdout_eval import compute_kish_effective_n, compute_oasis_holdout_metrics
from fused_engine.api.routers.review_rounds import create_review_round, list_review_rounds, retrain_round
from fused_engine.errors import FuseProblemError
from fused_engine.review.holdout import sample_holdout_bands
from fused_engine.review.oasis import (
    compute_oasis_f1_propensities,
    compute_oasis_f1_propensities_duckdb,
    estimate_active_inference_metrics,
    estimate_active_inference_metrics_chunked,
    estimate_active_inference_metrics_duckdb,
    update_oasis_f1_propensities,
)
from fused_engine.review.sampling import apportion_batch_quotas, materialize_round_candidates, sample_review_batch_cte
from fused_engine.schemas import ReviewRoundCreateRequest
from fused_engine.storage.models import Label, LabelSet, ModelVersion, ReviewRound
from fused_engine.storage.store import ProjectStore
from tests.conftest import capped_examples

if TYPE_CHECKING:
    from pathlib import Path


def test_pr43_14_oasis_holdout_probability_mismatch_and_zero_label_covered_band() -> None:
    """PR43-14: Mismatched scored_src vs linker probabilities and 0-label covered bands must not inject TP bias."""
    con = duckdb.connect(":memory:")
    try:
        # Bug 1: scored_src has p=0.80 (2000 rows), linker decided_rows have p=0.70 and ALL y=0
        con.execute("CREATE TABLE sc_mis (match_probability DOUBLE); INSERT INTO sc_mis SELECT 0.8 FROM range(2000)")
        dec_all_neg = [
            {
                "band_id": 0,
                "clerical_match_score": 0.0,
                "match_weight": math.log2(0.7 / 0.3),
                "found_by_blocking_rules": True,
            }
            for _ in range(20)
        ]
        res_mis = compute_oasis_holdout_metrics(con, dec_all_neg, [2000.0], 0.0, scored_src='"sc_mis"')
        assert res_mis["oasis_tp"] == pytest.approx(0.0, abs=1e-9)
        assert res_mis["oasis_precision"] == pytest.approx(0.0, abs=1e-9)

        # Bug 2: Band 1 (N=1000) has labels, Band 2 (N=1000) has 0 decided labels; sc_two covers both with p=0.8
        con.execute("CREATE TABLE sc_two (match_probability DOUBLE); INSERT INTO sc_two SELECT 0.8 FROM range(2000)")
        dec_only_b1 = [
            {
                "band_id": 1,
                "clerical_match_score": 0.0,
                "match_weight": math.log2(0.8 / 0.2),
                "found_by_blocking_rules": True,
            }
            for _ in range(10)
        ]
        res_uncov = compute_oasis_holdout_metrics(con, dec_only_b1, [0.0, 1000.0, 1000.0], 0.0, scored_src='"sc_two"')
        # Must NOT silently retain +800 TP plug-in from Band 2 which has 0 decided labels!
        assert res_uncov["oasis_tp"] == pytest.approx(0.0, abs=1e-9)
    finally:
        con.close()


def test_pr43_54_kish_rejects_unmapped_band_and_holdout_flags_band0_truncation() -> None:
    """PR43-54: Kish n_eff must not fold b==-1 into Band 0, and sample_holdout_bands flags Band-0 truncation."""
    ctx = HoldoutEvalContext(
        label_set_id="ls1",
        round_id="r1",
        rows=[
            ("1", "2", 1.0, "a", "a"),
            ("3", "4", 0.0, "a", "a"),
            ("99", "100", 1.0, "a", "a"),  # unmapped -> b == -1
        ],
        unsure_rows=[],
        n_unsure=0,
        response_rate=1.0,
        cutpoints=[-4.0, 0.0, 4.0],
        band_populations=[100.0, 50.0, 50.0, 50.0],
        pair_band_ci={"a:::1:::a:::2": 0, "a:::3:::a:::4": 1},
    )
    assert compute_kish_effective_n(ctx) is None

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE s_floored (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE)"
        )
        con.execute("INSERT INTO s_floored VALUES ('1', '2', -3.0, 0.11), ('3', '4', 5.0, 0.97)")
        res = sample_holdout_bands(con, None, "s_floored", cutpoints=(-4.0, 0.0, 4.0), n_per_band=10)
        assert res["N_h"][0] == 0
        assert res["band0_truncated"] is True
    finally:
        con.close()


def test_pr43_94_holdout_anti_join_without_blocked_and_null_nan_guards() -> None:
    """PR43-94: Straddling duplicate pair_id is not double-counted when blocked_src=None, and NULL/NaN weights are excluded."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE s_dirty (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE)"
        )
        con.execute(
            "INSERT INTO s_dirty VALUES ('1', '2', -6.0, 0.01), ('1', '2', 6.0, 0.98), ('3', '4', NULL, NULL), ('5', '6', CAST('nan' AS DOUBLE), NULL)"
        )
        res = sample_holdout_bands(con, None, "s_dirty", cutpoints=(-4.0, 0.0, 4.0), n_per_band=10)
        assert res["N_h"] == [0, 0, 0, 1]
    finally:
        con.close()


def test_pr43_121_holdout_deep_negative_cutpoints_do_not_overflow() -> None:
    """PR43-121: Cutpoints (-1022.0, 0.0, 4.0) with Band 0 default_mw=-1024.0 must not raise OverflowError."""
    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE b_deep (unique_id_l VARCHAR, unique_id_r VARCHAR)")
        con.execute("INSERT INTO b_deep VALUES ('1', '2'), ('3', '4')")
        con.execute(
            "CREATE TABLE s_deep (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE)"
        )
        con.execute("INSERT INTO s_deep VALUES ('3', '4', 5.0, 0.97)")
        res = sample_holdout_bands(con, "b_deep", "s_deep", cutpoints=(-1022.0, 0.0, 4.0), n_per_band=10)
        assert res["N_h"][0] == 1
        assert all(math.isfinite(p["match_probability"]) and 0.0 <= p["match_probability"] <= 1.0 for p in res["pairs"])
    finally:
        con.close()


def test_pr43_78_and_129_oasis_adaptive_propensities_variance_ci_and_subnormal_guard() -> None:
    """PR43-78 & PR43-129: OASIS supports adaptive updates + asymptotic variance/CI and rejects subnormal overflow."""
    probs = [0.05] * 40 + [0.55] * 40 + [0.95] * 40
    static_q = compute_oasis_f1_propensities(probs, threshold_p=0.5)
    # Observe labels that contradict baseline F1 -> adaptive propensities must shift from static_q
    idxs = list(range(40, 60))
    lbls = [0] * 20
    s_probs = [static_q[i] for i in idxs]
    adapt_q, running_f1 = update_oasis_f1_propensities(probs, idxs, lbls, s_probs, threshold_p=0.5)
    assert len(adapt_q) == len(probs)
    assert sum(adapt_q) == pytest.approx(1.0, abs=1e-9)
    assert 0.0 <= running_f1 <= 1.0
    assert adapt_q != static_q

    est = estimate_active_inference_metrics(probs, idxs, lbls, s_probs, threshold_p=0.5, include_variance=True)
    for k in ("precision_var", "recall_var", "f1_var", "f1_ci_95_lower", "f1_ci_95_upper"):
        assert k in est
        assert math.isfinite(est[k])
    assert 0.0 <= est["f1_ci_95_lower"] <= est["f1_ci_95_upper"] <= 1.0

    # PR43-129: subnormal sampling probability 1e-320 must raise ValueError instead of producing inf/nan
    with pytest.raises(ValueError, match=r"overflow|too small"):
        estimate_active_inference_metrics([0.8, 0.2], [0], [1], [1e-320], threshold_p=0.5)


def test_f018_oasis_variance_tiny_sample_probs_no_overflow() -> None:
    """F-018: Tiny sample_probs with include_variance=True must compute finite scaled variance without OverflowError."""
    pop_probs = [0.2, 0.3, 0.7, 0.8]
    idxs = [0, 1, 2, 3]
    lbls = [1, 0, 1, 0]
    tiny_probs = [1e-200, 1e-200, 1e-200, 1e-200]
    est = estimate_active_inference_metrics(pop_probs, idxs, lbls, tiny_probs, threshold_p=0.5, include_variance=True)
    for key in (
        "precision_var",
        "recall_var",
        "f1_var",
        "precision_ci_95_lower",
        "precision_ci_95_upper",
        "recall_ci_95_lower",
        "recall_ci_95_upper",
        "f1_ci_95_lower",
        "f1_ci_95_upper",
    ):
        assert math.isfinite(est[key]), f"{key} must be finite, got {est[key]}"
    assert 0.0 <= est["precision_ci_95_lower"] <= est["precision_ci_95_upper"] <= 1.0
    assert 0.0 <= est["recall_ci_95_lower"] <= est["recall_ci_95_upper"] <= 1.0
    assert 0.0 <= est["f1_ci_95_lower"] <= est["f1_ci_95_upper"] <= 1.0

    # Exact cancellation with tiny sample_probs whose true variance overflows float64 raises ValueError (not OverflowError)
    with pytest.raises(ValueError, match=r"overflow|too small"):
        estimate_active_inference_metrics(
            [0.5, 0.5], [0, 1], [1, 0], [1e-200, 1e-200], threshold_p=0.5, include_variance=True
        )


def test_pr43_95_and_131_sampling_non_finite_guards() -> None:
    """PR43-95 & PR43-131: apportion_batch_quotas, NaN pool match_weight, and non-finite threshold_weight are guarded."""
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite"):
            apportion_batch_quotas(10, bad, 0.2, 0.1)

    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE pool_nan (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE)")
        con.execute(
            "INSERT INTO pool_nan VALUES ('1', '2', 1.5), ('3', '4', CAST('nan' AS DOUBLE)), ('5', '6', CAST('inf' AS DOUBLE))"
        )
        out = sample_review_batch_cte(
            con, "pool_nan", batch_size=5, threshold_weight=0.0, mix_uncertain=0.0, mix_random=1.0, mix_suspicious=0.0
        )
        assert len(out) == 2  # only ('1','2') and mirror ('2','1') survive; no ConversionException!
        assert all(math.isfinite(float(r["match_weight"])) for r in out)

        for bad_th in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError, match="threshold_weight"):
                sample_review_batch_cte(con, "pool_nan", batch_size=5, threshold_weight=bad_th)
    finally:
        con.close()


@given(
    w0=st.floats(min_value=0.0, max_value=1e200, allow_nan=False, allow_infinity=False),
    w1=st.floats(min_value=0.0, max_value=1e200, allow_nan=False, allow_infinity=False),
    w2=st.floats(min_value=0.0, max_value=1e200, allow_nan=False, allow_infinity=False),
    bs=st.integers(min_value=1, max_value=100),
)
@settings(max_examples=capped_examples(30), deadline=None)
def test_property_apportion_batch_quotas_sums_to_batch_size(w0: float, w1: float, w2: float, bs: int) -> None:
    """Property: apportion_batch_quotas sums exactly to batch_size even for huge finite weights."""
    quotas, ws = apportion_batch_quotas(bs, w0, w1, w2)
    assert sum(quotas) == bs
    assert all(q >= 0 for q in quotas)
    assert math.isfinite(sum(ws))
    assert sum(ws) == pytest.approx(1.0, abs=1e-9)


def test_review_round_create_request_wave3_fields() -> None:
    """Verify ReviewRoundCreateRequest adds backward-compatible sampling_strategy and ltt_clerical_only."""
    default_req = ReviewRoundCreateRequest(label_set_id="ls_1")
    assert default_req.sampling_strategy == "cte"
    assert default_req.ltt_clerical_only is False

    oasis_req = ReviewRoundCreateRequest(
        label_set_id="ls_1", sample_size=5, sampling_strategy="oasis", ltt_clerical_only=True
    )
    assert oasis_req.sampling_strategy == "oasis"
    assert oasis_req.ltt_clerical_only is True

    with pytest.raises(ValidationError):
        ReviewRoundCreateRequest.model_validate({"label_set_id": "ls_1", "sampling_strategy": "random_invalid"})
    with pytest.raises(ValidationError):
        ReviewRoundCreateRequest.model_validate({"label_set_id": "ls_1", "unexpected_field": True})


def _seed_oasis_unit_store(tmp_path: Path, name: str, pool_rows: list[tuple[str, str, float, float]]) -> ProjectStore:
    store = ProjectStore.open_project(tmp_path / name, project_name=name)
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        con.execute("CREATE TABLE norm_people (unique_id VARCHAR, full_name VARCHAR)")
        uids = sorted({u for r in pool_rows for u in (r[0], r[1])})
        con.executemany("INSERT INTO norm_people VALUES (?, ?)", [(u, f"Person {u}") for u in uids])
        con.execute(
            "CREATE TABLE review_pool (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE)"
        )
        con.executemany("INSERT INTO review_pool VALUES (?, ?, ?, ?)", pool_rows)
    store.write_config(
        {
            "link_mode": "dedupe",
            "seed": 42,
            "sources": [
                {
                    "name": "people",
                    "raw_table": "norm_people",
                    "norm_table": "norm_people",
                    "unique_id_col": "unique_id",
                }
            ],
        }
    )
    now = datetime.now(UTC)
    with store.get_sqlite_session() as session:
        session.add(
            ModelVersion(version="v1", kind="em", settings_json={}, threshold_weight=0.0, applied=True, created_at=now)
        )
        session.add(LabelSet(id="ls_human", name="Active", kind="human", created_at=now))
        session.add(LabelSet(id="ls_holdout", name="Holdout", kind="holdout", created_at=now))
        session.commit()
    return store


def test_oasis_sampling_ltt_clerical_filter_and_empty_422(tmp_path: Path) -> None:
    """Verify OASIS sampling, LTT clerical zone filtering, and 422 LTT_CLERICAL_ZONE_EMPTY when band is empty."""
    pool_rows = [("1", "2", -4.0, 0.06), ("3", "4", -0.5, 0.41), ("5", "6", 0.3, 0.55), ("7", "8", 5.0, 0.97)]
    store = _seed_oasis_unit_store(tmp_path, "oasis_ltt_u", pool_rows)
    cfg = store.read_config()
    cfg["ltt"] = {"enabled": True, "lower_threshold": 0.20, "upper_threshold": 0.80, "alpha": 0.05}
    store.write_config(cfg)

    rr = create_review_round(
        ReviewRoundCreateRequest(
            label_set_id="ls_human", sample_size=4, sampling_strategy="oasis", ltt_clerical_only=True
        ),
        store=store,
    )
    assert set(rr.record_ids) == {"3:4", "5:6"}
    assert rr.oasis_metrics is not None
    assert rr.oasis_metrics.sample_size == 0
    assert rr.oasis_metrics.population_size == 4

    # Empty clerical zone must fail with 422 LTT_CLERICAL_ZONE_EMPTY (never leak auto-accept/reject pairs)
    cfg["ltt"] = {"enabled": True, "lower_threshold": 0.60, "upper_threshold": 0.90, "alpha": 0.05}
    store.write_config(cfg)
    with pytest.raises(FuseProblemError) as exc_info:
        create_review_round(
            ReviewRoundCreateRequest(
                label_set_id="ls_human", sample_size=2, sampling_strategy="oasis", ltt_clerical_only=True
            ),
            store=store,
        )
    assert exc_info.value.status_code == 422
    assert exc_info.value.code == "LTT_CLERICAL_ZONE_EMPTY"

    # Disabled, uncertified, or malformed LTT configs are ignored gracefully even when ltt_clerical_only=True
    for idx, ignored_ltt in enumerate(
        (
            {"enabled": False, "lower_threshold": 0.60, "upper_threshold": 0.90, "alpha": 0.05},
            {"enabled": True, "certified": False, "lower_threshold": 0.60, "upper_threshold": 0.90},
            {"certified": False, "lower_threshold": 0.60, "upper_threshold": 0.90},
            {"lower_threshold": 0.60, "upper_threshold": 0.90},
            {"enabled": True, "lower_threshold": True, "upper_threshold": 0.90},
            {"enabled": True, "lower_threshold": "bad", "upper_threshold": 0.90},
            {"enabled": True, "lower_threshold": 0.80, "upper_threshold": 0.20},
        )
    ):
        ls_id = f"ls_ign_{idx}"
        with store.get_sqlite_session() as session:
            session.add(LabelSet(id=ls_id, name=f"Ign {idx}", kind="human", created_at=datetime.now(UTC)))
            session.commit()
        cfg["ltt"] = ignored_ltt
        store.write_config(cfg)
        rr_unfiltered = create_review_round(
            ReviewRoundCreateRequest(
                label_set_id=ls_id, sample_size=2, sampling_strategy="oasis", ltt_clerical_only=True
            ),
            store=store,
        )
        assert len(rr_unfiltered.record_ids) == 2


def test_oasis_sampling_fallback_on_unscored_pool(tmp_path: Path) -> None:
    """Verify sampling_strategy='oasis' falls back cleanly on weight-only and NULL-score pools, and LTT raises 422 on unscored pools."""
    store = _seed_oasis_unit_store(tmp_path, "oasis_fb_u", [("1", "2", 0.5, 0.6)])
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        con.execute("DROP TABLE review_pool")
        con.execute("CREATE TABLE review_pool (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE)")
        con.execute("INSERT INTO review_pool VALUES ('1', '2', 1.2), ('3', '4', -0.4)")
    rr = create_review_round(
        ReviewRoundCreateRequest(label_set_id="ls_human", sample_size=2, sampling_strategy="oasis"), store=store
    )
    assert len(rr.record_ids) == 2
    assert rr.oasis_metrics is not None
    assert rr.oasis_metrics.population_size == 2

    # Unscored pool (no match_weight or match_probability) with ltt_clerical_only=True raises 422
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        con.execute("DROP TABLE review_pool")
        con.execute("CREATE TABLE review_pool (unique_id_l VARCHAR, unique_id_r VARCHAR)")
        con.execute("INSERT INTO review_pool VALUES ('1', '2')")
    cfg = store.read_config()
    cfg["ltt"] = {"enabled": True, "lower_threshold": 0.2, "upper_threshold": 0.8}
    store.write_config(cfg)
    with pytest.raises(FuseProblemError) as ei:
        create_review_round(
            ReviewRoundCreateRequest(
                label_set_id="ls_human", sample_size=1, sampling_strategy="oasis", ltt_clerical_only=True
            ),
            store=store,
        )
    assert ei.value.status_code == 422
    assert ei.value.code == "LTT_CLERICAL_ZONE_EMPTY"


def test_list_review_rounds_oasis_nonzero_sample_size_and_retrain_flag(tmp_path: Path) -> None:
    """Verify real labels produce sample_size > 0 on list/create rounds, holdout labels stay excluded, and retrain forwards flag."""
    pool_rows = [
        ("1", "2", -3.0, 0.11),
        ("3", "4", 0.2, 0.53),
        ("5", "6", 2.5, 0.85),
        ("7", "8", 4.0, 0.94),
        ("9", "10", 0.5, 0.62),
        ("11", "12", 0.7, 0.66),
        ("13", "14", -0.2, 0.46),
    ]
    store = _seed_oasis_unit_store(tmp_path, "oasis_live_u", pool_rows)
    rr1 = create_review_round(
        ReviewRoundCreateRequest(label_set_id="ls_human", sample_size=2, sampling_strategy="oasis"), store=store
    )
    assert rr1.oasis_metrics is not None
    assert rr1.oasis_metrics.sample_size == 0

    now = datetime.now(UTC)
    with store.get_sqlite_session() as session:
        # Two decided active labels + one unsure active label + one holdout label
        session.add_all(
            [
                Label(
                    label_set_id="ls_human",
                    round_id=rr1.id,
                    uid_l="1",
                    src_l="people",
                    uid_r="2",
                    src_r="people",
                    clerical_match_score=0.0,
                    reviewer="rev",
                    queue_source="uncertain",
                    created_at=now,
                ),
                Label(
                    label_set_id="ls_human",
                    round_id=rr1.id,
                    uid_l="6",
                    src_l="people",
                    uid_r="5",
                    src_r="people",
                    clerical_match_score=1.0,
                    reviewer="rev",
                    queue_source="uncertain",
                    created_at=now,
                ),
                Label(
                    label_set_id="ls_human",
                    round_id=rr1.id,
                    uid_l="3",
                    src_l="people",
                    uid_r="4",
                    src_r="people",
                    clerical_match_score=None,
                    reviewer="rev",
                    queue_source="uncertain",
                    created_at=now,
                ),
                Label(
                    label_set_id="ls_holdout",
                    uid_l="7",
                    src_l="people",
                    uid_r="8",
                    src_r="people",
                    clerical_match_score=1.0,
                    reviewer="rev",
                    queue_source="holdout",
                    created_at=now,
                ),
                ReviewRound(
                    id="rr_ho_1",
                    label_set_id="ls_holdout",
                    model_in_version="v1",
                    record_ids_json=["7:8"],
                    metrics_delta_json={"kind": "holdout_4band"},
                    started_at=now,
                ),
            ]
        )
        session.commit()

    rounds = list_review_rounds(store=store)
    by_id = {r.id: r for r in rounds}
    rr1_oasis = by_id[rr1.id].oasis_metrics
    assert rr1_oasis is not None
    assert rr1_oasis.sample_size == 2
    assert rr1_oasis.population_size == 7
    assert by_id["rr_ho_1"].oasis_metrics is None

    rr2 = create_review_round(
        ReviewRoundCreateRequest(label_set_id="ls_human", sample_size=2, sampling_strategy="oasis"), store=store
    )
    assert rr2.oasis_metrics is not None
    assert rr2.oasis_metrics.sample_size == 2
    assert rr2.record_ids
    assert set(rr2.record_ids).isdisjoint({"1:2", "3:4", "5:6", "7:8", *map(str, rr1.record_ids)})

    submitted_params: list[dict[str, Any]] = []

    def _capture_submit(**kwargs: Any) -> str:
        submitted_params.append(dict(kwargs["params"]))
        return "job_cap"

    with patch("fused_engine.api.routers.review.job_manager.submit_job", side_effect=_capture_submit):
        retrain_round(rr1.id, store=store)
        retrain_round(rr1.id, exclude_suspected_mislabels=True, store=store)
    assert submitted_params[0]["exclude_suspected_mislabels"] is False
    assert submitted_params[1]["exclude_suspected_mislabels"] is True


def test_oasis_prob_only_pool_seen_uid_relaxation_and_list_caching(tmp_path: Path) -> None:
    """Verify prob-only OASIS pool, seen_uids second-pass relaxation, and bounded OASIS computation in list_review_rounds."""
    store = _seed_oasis_unit_store(tmp_path, "oasis_edge_u", [("1", "2", 0.5, 0.6)])
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        con.execute("DROP TABLE review_pool")
        con.execute(
            "CREATE TABLE review_pool (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_probability DOUBLE)"
        )
        con.executemany(
            "INSERT INTO review_pool VALUES (?, ?, ?, ?, ?)",
            [
                ("people", "1", "people", "2", 0.45),
                ("people", "1", "people", "3", 0.55),
                ("people", "2", "people", "3", 0.65),
            ],
        )
    rr1 = create_review_round(
        ReviewRoundCreateRequest(label_set_id="ls_human", sample_size=1, sampling_strategy="oasis"), store=store
    )
    assert len(rr1.record_ids) == 1
    # Create a second round where remaining pairs share endpoints with rr1 (exercising pass-2 seen_uids relaxation)
    rr2 = create_review_round(
        ReviewRoundCreateRequest(label_set_id="ls_human", sample_size=2, sampling_strategy="oasis"), store=store
    )
    assert len(rr2.record_ids) == 2
    assert set(rr2.record_ids).isdisjoint(set(rr1.record_ids))

    # list_review_rounds computes OASIS at most once per distinct (model_in_version, label_set_id)
    with patch(
        "fused_engine.api.routers.review_rounds.holdout.estimate_active_inference_metrics_duckdb",
        wraps=estimate_active_inference_metrics_duckdb,
    ) as spy_oasis:
        listed = list_review_rounds(label_set_id="ls_human", store=store)
    assert len(listed) == 2
    assert spy_oasis.call_count == 1
    assert sum(1 for r in listed if r.oasis_metrics is not None) == 1


def _assert_no_oasis_temp_leaks(store: ProjectStore) -> None:
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        leaked = con.execute(
            "SELECT table_name FROM duckdb_tables() WHERE temporary AND table_name LIKE '_fuse_oasis_%'"
        ).fetchall()
        leaked_views = con.execute(
            "SELECT view_name FROM duckdb_views() WHERE temporary AND view_name LIKE '_fuse_ltt_clr_%'"
        ).fetchall()
    assert leaked == []
    assert leaked_views == []


def test_list_review_rounds_oasis_selection_priority_and_thresholds(tmp_path: Path) -> None:
    """Verify active OASIS round selection priority (in_progress > non-aborted > newest aborted) and threshold lookup/fallback."""
    pool_rows = [("1", "2", -0.58, 0.40), ("3", "4", 0.58, 0.60), ("5", "6", 3.0, 0.89)]
    store = _seed_oasis_unit_store(tmp_path, "oasis_sel_prio", pool_rows)
    assert list_review_rounds(store=store) == []

    t0 = datetime.now(UTC) - timedelta(minutes=10)
    with store.get_sqlite_session() as session:
        session.add_all(
            [
                ModelVersion(
                    version="v_hi", kind="em", settings_json={}, threshold_weight=2.0, applied=False, created_at=t0
                ),
                LabelSet(id="ls_prio_a", name="A", kind="human", created_at=t0),
                LabelSet(id="ls_prio_b", name="B", kind="human", created_at=t0),
                LabelSet(id="ls_prio_c", name="C", kind="human", created_at=t0),
                LabelSet(id="ls_missing_mv", name="M", kind="human", created_at=t0),
                # ls_prio_a: newest aborted, ready_to_retrain (> "in_progress"), completed, oldest in_progress -> oldest wins
                ReviewRound(
                    id="ra_ip",
                    label_set_id="ls_prio_a",
                    model_in_version="v_hi",
                    status="in_progress",
                    record_ids_json=["1:2"],
                    started_at=t0,
                ),
                ReviewRound(
                    id="ra_done",
                    label_set_id="ls_prio_a",
                    model_in_version="v_hi",
                    status="completed",
                    record_ids_json=["3:4"],
                    started_at=t0 + timedelta(minutes=1),
                ),
                ReviewRound(
                    id="ra_ready",
                    label_set_id="ls_prio_a",
                    model_in_version="v_hi",
                    status="ready_to_retrain",
                    record_ids_json=["5:6"],
                    started_at=t0 + timedelta(minutes=2),
                ),
                ReviewRound(
                    id="ra_abort",
                    label_set_id="ls_prio_a",
                    model_in_version="v_hi",
                    status="aborted",
                    record_ids_json=["5:6"],
                    started_at=t0 + timedelta(minutes=3),
                ),
                # ls_prio_b: newest aborted, middle completed, oldest completed -> middle completed wins
                ReviewRound(
                    id="rb_old",
                    label_set_id="ls_prio_b",
                    model_in_version="v1",
                    status="completed",
                    record_ids_json=["1:2"],
                    started_at=t0,
                ),
                ReviewRound(
                    id="rb_mid",
                    label_set_id="ls_prio_b",
                    model_in_version="v1",
                    status="completed",
                    record_ids_json=["3:4"],
                    started_at=t0 + timedelta(minutes=1),
                ),
                ReviewRound(
                    id="rb_abort",
                    label_set_id="ls_prio_b",
                    model_in_version="v1",
                    status="aborted",
                    record_ids_json=["5:6"],
                    started_at=t0 + timedelta(minutes=2),
                ),
                # ls_prio_c: all aborted -> newest aborted wins
                ReviewRound(
                    id="rc_old",
                    label_set_id="ls_prio_c",
                    model_in_version="v1",
                    status="aborted",
                    record_ids_json=["1:2"],
                    started_at=t0,
                ),
                ReviewRound(
                    id="rc_new",
                    label_set_id="ls_prio_c",
                    model_in_version="v1",
                    status="aborted",
                    record_ids_json=["3:4"],
                    started_at=t0 + timedelta(minutes=1),
                ),
            ]
        )
        session.commit()
    # Insert round referencing a missing ModelVersion (FK bypassed) to verify fallback threshold_weight=0.0
    with store.get_sqlite_engine().begin() as raw_conn:
        raw_conn.execute(text("PRAGMA foreign_keys = OFF"))
        raw_conn.execute(
            text(
                "INSERT INTO review_rounds (id, label_set_id, status, current_index, model_in_version, record_ids_json, started_at) "
                "VALUES ('rm_fallback', 'ls_missing_mv', 'in_progress', 0, 'v_unknown', '[\"1:2\"]', :ts)"
            ),
            {"ts": t0.isoformat()},
        )
        raw_conn.execute(text("PRAGMA foreign_keys = ON"))

    by_id = {r.id: r for r in list_review_rounds(store=store)}
    assert by_id["ra_ip"].oasis_metrics is not None
    assert by_id["ra_done"].oasis_metrics is None
    assert by_id["ra_ready"].oasis_metrics is None
    assert by_id["ra_abort"].oasis_metrics is None
    assert by_id["rb_mid"].oasis_metrics is not None
    assert by_id["rb_old"].oasis_metrics is None
    assert by_id["rb_abort"].oasis_metrics is None
    assert by_id["rc_new"].oasis_metrics is not None
    assert by_id["rc_old"].oasis_metrics is None
    assert by_id["rm_fallback"].oasis_metrics is not None

    # v_hi has threshold_weight=2.0 (thr_p=0.8): only p=0.89 is predicted positive (tp=0.89, fn=0.40+0.60=1.0)
    assert by_id["ra_ip"].oasis_metrics.tp == pytest.approx(0.89, abs=1e-6)
    assert by_id["ra_ip"].oasis_metrics.fn == pytest.approx(1.0, abs=1e-6)
    # v_unknown falls back to 0.0 (thr_p=0.5): p=0.60 and p=0.89 predicted positive (tp=1.49, fn=0.40)
    # Strictly distinguishes 0.0 from -1.0 (thr_p=0.333 -> tp=1.89) and +1.0 (thr_p=0.667 -> tp=0.89)
    assert by_id["rm_fallback"].oasis_metrics.tp == pytest.approx(1.49, abs=1e-6)
    assert by_id["rm_fallback"].oasis_metrics.fn == pytest.approx(0.40, abs=1e-6)


def test_oasis_labeled_metrics_boundaries_dedup_multisource_and_cleanup(tmp_path: Path) -> None:
    """Verify decided-label filtering, 0.5 boundary, canonical dedup, multi-source isolation, and temp table cleanup."""
    store = _seed_oasis_unit_store(tmp_path, "oasis_lbl_edge", [("1", "2", 0.5, 0.6)])
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        con.execute("DROP TABLE review_pool")
        con.execute(
            "CREATE TABLE review_pool (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE)"
        )
        con.executemany(
            "INSERT INTO review_pool VALUES (?, ?, ?, ?, ?, ?)",
            [
                ("src_a", "1", "src_a", "2", 1.0, 0.65),
                ("src_b", "1", "src_b", "2", 2.5, 0.90),
                ("src_a", "3", "src_a", "4", 2.5, 0.90),
            ],
        )
    t0 = datetime.now(UTC) - timedelta(minutes=5)
    with store.get_sqlite_session() as session:
        session.add(LabelSet(id="ls_other", name="Other", kind="human", created_at=t0))
        session.add(
            ReviewRound(
                id="r_ms",
                label_set_id="ls_human",
                model_in_version="v1",
                status="in_progress",
                record_ids_json=["src_a:1:src_a:2"],
                started_at=t0,
            )
        )
        session.add(
            ReviewRound(
                id="r_other",
                label_set_id="ls_other",
                model_in_version="v1",
                status="in_progress",
                record_ids_json=["src_a:3:src_a:4"],
                started_at=t0,
            )
        )
        session.flush()
        session.add_all(
            [
                # Earlier label in reversed orientation with src_ prefix -> must be superseded by later canonical label
                Label(
                    label_set_id="ls_human",
                    round_id="r_ms",
                    uid_l="2",
                    src_l="src_a",
                    uid_r="1",
                    src_r="norm_src_a",
                    clerical_match_score=0.0,
                    reviewer="r",
                    queue_source="uncertain",
                    created_at=t0,
                ),
                Label(
                    label_set_id="ls_human",
                    round_id="r_ms",
                    uid_l="1",
                    src_l="a",
                    uid_r="2",
                    src_r="a",
                    clerical_match_score=0.5,
                    reviewer="r",
                    queue_source="uncertain",
                    created_at=t0 + timedelta(seconds=10),
                ),
                # Label in another human label set must NOT leak into ls_human
                Label(
                    label_set_id="ls_other",
                    uid_l="3",
                    src_l="a",
                    uid_r="4",
                    src_r="a",
                    clerical_match_score=0.0,
                    reviewer="r",
                    queue_source="uncertain",
                    created_at=t0,
                ),
            ]
        )
        session.flush()
        # Out-of-range scores (-0.1, 1.1) must be excluded by SQL filter
        session.execute(
            text(
                "INSERT INTO labels (id, label_set_id, round_id, src_l, uid_l, src_r, uid_r, clerical_match_score, reviewer, queue_source, scores_visible, created_at) "
                "VALUES ('bad_lo', 'ls_human', 'r_ms', 'a', '3', 'a', '4', -0.1, 'r', 'uncertain', 0, :ts), "
                "('bad_hi', 'ls_human', 'r_ms', 'b', '1', 'b', '2', 1.1, 'r', 'uncertain', 0, :ts)"
            ),
            {"ts": t0.isoformat()},
        )
        session.commit()

    listed = list_review_rounds(label_set_id="ls_human", store=store)
    assert [r.id for r in listed] == ["r_ms"]
    metrics = listed[0].oasis_metrics
    assert metrics is not None
    # Exactly 1 valid decided label (src_a:1-2 with score=0.5 -> y=1.0), not src_b:1-2, not ls_other, not out-of-range
    assert metrics.sample_size == 1
    assert metrics.population_size == 3
    q_ref = compute_oasis_f1_propensities([0.65, 0.90, 0.90], threshold_p=0.5)[0]
    exp_tp_pos = 2.45 + (1.0 - 0.65) / q_ref
    exp_tp_neg = 2.45 + (0.0 - 0.65) / q_ref
    assert metrics.tp == pytest.approx(exp_tp_pos, abs=1e-6)
    _assert_no_oasis_temp_leaks(store)

    # Flip label to 0.0 -> TP matches exact y=0.0 IPW correction (strictly > 0, killing 0.0 -> -1.0)
    with store.get_sqlite_session() as session:
        session.add(
            Label(
                label_set_id="ls_human",
                round_id="r_ms",
                uid_l="1",
                src_l="a",
                uid_r="2",
                src_r="a",
                clerical_match_score=0.0,
                reviewer="r",
                queue_source="uncertain",
                created_at=t0 + timedelta(seconds=20),
            )
        )
        session.commit()
    metrics_neg = list_review_rounds(label_set_id="ls_human", store=store)[0].oasis_metrics
    assert metrics_neg is not None
    assert metrics_neg.sample_size == 1
    assert metrics_neg.tp == pytest.approx(exp_tp_neg, abs=1e-6)
    assert metrics_neg.tp > 0.5
    _assert_no_oasis_temp_leaks(store)


def test_oasis_metrics_null_pool_nonfinite_threshold_and_prob_only_fallback(tmp_path: Path) -> None:
    """Verify OASIS handles n_pop=0, single-row pool, non-finite threshold, and missing-ID pool fallback."""
    store = _seed_oasis_unit_store(tmp_path, "oasis_null_pop", [("1", "2", 0.5, 0.7)])
    t0 = datetime.now(UTC)
    with store.get_sqlite_session() as session:
        session.add(
            ReviewRound(
                id="r1",
                label_set_id="ls_human",
                model_in_version="v1",
                status="in_progress",
                record_ids_json=["1:2"],
                started_at=t0,
            )
        )
        session.flush()
        session.add(
            Label(
                label_set_id="ls_human",
                round_id="r1",
                uid_l="1",
                src_l="people",
                uid_r="2",
                src_r="people",
                clerical_match_score=1.0,
                reviewer="r",
                queue_source="uncertain",
                created_at=t0,
            )
        )
        session.commit()

    # Single-row pool with 1 decided label -> n_pop == 1 must return sample_size == 1 (not None)
    m_one = list_review_rounds(label_set_id="ls_human", store=store)[0].oasis_metrics
    assert m_one is not None
    assert m_one.population_size == 1
    assert m_one.sample_size == 1

    # Pool with only NULL/NaN probabilities -> n_pop == 0 -> oasis_metrics is None
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        con.execute("DELETE FROM review_pool")
        con.execute("INSERT INTO review_pool VALUES ('1', '2', NULL, CAST('nan' AS DOUBLE))")
    assert list_review_rounds(label_set_id="ls_human", store=store)[0].oasis_metrics is None

    # Pool with ONLY match_probability (no unique_id_l/r -> _describe_pool_source is None) falls back to unlabeled OASIS
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        con.execute("DROP TABLE review_pool")
        con.execute("CREATE TABLE review_pool (match_probability DOUBLE)")
        con.execute("INSERT INTO review_pool VALUES (0.7), (0.3)")
    m_fb = list_review_rounds(label_set_id="ls_human", store=store)[0].oasis_metrics
    assert m_fb is not None
    assert m_fb.sample_size == 0
    assert m_fb.population_size == 2

    # Non-finite threshold_weight on ModelVersion -> oasis_metrics is None and OASIS sampling falls back to CTE
    with store.get_sqlite_session() as session:
        mv = session.get(ModelVersion, "v1")
        assert mv is not None
        mv.threshold_weight = float("inf")
        session.commit()
    assert list_review_rounds(label_set_id="ls_human", store=store)[0].oasis_metrics is None


def test_ltt_band_variants_boundaries_and_exhausted_zone(tmp_path: Path) -> None:
    """Verify LTT certified/tau_lo/tau_hi aliases, [0,1] boundaries, invalid upper bounds, and post-exhaustion 422."""
    pool_rows = [("1", "2", -4.0, 0.05), ("3", "4", 0.0, 0.50), ("5", "6", 4.0, 0.95)]
    store = _seed_oasis_unit_store(tmp_path, "oasis_ltt_var", pool_rows)
    cfg = store.read_config()

    # certified=True + tau_lo/tau_hi aliases filters strictly to ('3','4')
    cfg["ltt"] = {"certified": True, "tau_lo": 0.20, "tau_hi": 0.80}
    store.write_config(cfg)
    rr1 = create_review_round(
        ReviewRoundCreateRequest(
            label_set_id="ls_human", sample_size=3, sampling_strategy="oasis", ltt_clerical_only=True
        ),
        store=store,
    )
    assert rr1.record_ids == ["3:4"]
    _assert_no_oasis_temp_leaks(store)

    # Second round when all clerical-zone pairs are already seen raises 422 LTT_CLERICAL_ZONE_EMPTY with formatted bounds
    with pytest.raises(FuseProblemError) as exc_exh:
        create_review_round(
            ReviewRoundCreateRequest(
                label_set_id="ls_human", sample_size=2, sampling_strategy="oasis", ltt_clerical_only=True
            ),
            store=store,
        )
    assert exc_exh.value.status_code == 422
    assert exc_exh.value.code == "LTT_CLERICAL_ZONE_EMPTY"
    assert "0.2000" in exc_exh.value.detail
    assert "0.8000" in exc_exh.value.detail

    # Exact [0.0, 1.0] boundary is accepted and excludes p=0.0/p=1.0
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        con.execute("INSERT INTO review_pool VALUES ('7', '8', -50.0, 0.0), ('9', '10', 50.0, 1.0)")
    with store.get_sqlite_session() as session:
        session.add(LabelSet(id="ls_bnd", name="Bnd", kind="human", created_at=datetime.now(UTC)))
        session.commit()
    cfg["ltt"] = {"enabled": True, "lower_threshold": 0.0, "upper_threshold": 1.0}
    store.write_config(cfg)
    rr_bnd = create_review_round(
        ReviewRoundCreateRequest(
            label_set_id="ls_bnd", sample_size=5, sampling_strategy="oasis", ltt_clerical_only=True
        ),
        store=store,
    )
    assert set(rr_bnd.record_ids) == {"1:2", "3:4", "5:6"}

    # Verify enabled=0 (int, not False) with certified=True is ACCEPTED (kills `is False` -> `== False`)
    with store.get_sqlite_session() as session:
        session.add(LabelSet(id="ls_int0", name="Int0", kind="human", created_at=datetime.now(UTC)))
        session.commit()
    cfg["ltt"] = {"enabled": 0, "certified": True, "lower_threshold": 0.20, "upper_threshold": 0.80}
    store.write_config(cfg)
    rr_int0 = create_review_round(
        ReviewRoundCreateRequest(
            label_set_id="ls_int0", sample_size=5, sampling_strategy="oasis", ltt_clerical_only=True
        ),
        store=store,
    )
    assert rr_int0.record_ids == ["3:4"]

    # Invalid upper bounds / out-of-range / equal bounds / non-bool 1/0 / enabled=False with certified=True are ignored
    invalid_ltts: list[Any] = [
        "not_a_mapping",
        {"enabled": 1, "lower_threshold": 0.2, "upper_threshold": 0.8},
        {"certified": 1, "lower_threshold": 0.2, "upper_threshold": 0.8},
        {"enabled": False, "certified": True, "tau_lo": 0.2, "tau_hi": 0.8},
        {"enabled": True, "lower_threshold": 0.2, "upper_threshold": True},
        {"enabled": True, "lower_threshold": 0.2, "upper_threshold": "bad"},
        {"enabled": True, "lower_threshold": 0.5, "upper_threshold": 0.5},
        {"enabled": True, "lower_threshold": -0.01, "upper_threshold": 0.8},
        {"enabled": True, "lower_threshold": 0.2, "upper_threshold": 1.01},
        {"enabled": True, "lower_threshold": float("nan"), "upper_threshold": 0.8},
    ]
    for idx, bad_ltt in enumerate(invalid_ltts):
        ls_id = f"ls_bad_{idx}"
        with store.get_sqlite_session() as session:
            session.add(LabelSet(id=ls_id, name=ls_id, kind="human", created_at=datetime.now(UTC)))
            session.commit()
        cfg["ltt"] = bad_ltt
        store.write_config(cfg)
        rr_ok = create_review_round(
            ReviewRoundCreateRequest(
                label_set_id=ls_id, sample_size=5, sampling_strategy="oasis", ltt_clerical_only=True
            ),
            store=store,
        )
        assert len(rr_ok.record_ids) == 5


def test_oasis_pass2_relaxation_colon_uids_strategy_dispatch_and_materialization(tmp_path: Path) -> None:
    """Verify OASIS pass-2 seen_uids relaxation, colon UIDs, CTE vs OASIS dispatch, and candidate materialization."""
    store = _seed_oasis_unit_store(tmp_path, "oasis_pass2", [("1", "2", 0.5, 0.6)])
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        con.execute("CREATE TABLE norm_src_a (unique_id VARCHAR, full_name VARCHAR)")
        con.executemany("INSERT INTO norm_src_a VALUES (?, ?)", [(f"id:{i}", f"P{i}") for i in range(1, 7)])
        con.execute("DROP TABLE review_pool")
        con.execute(
            "CREATE TABLE review_pool (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE)"
        )
        con.executemany(
            "INSERT INTO review_pool VALUES (?, ?, ?, ?, ?, ?)",
            [
                ("src_a", "id:1", "src_a", "id:2", 0.2, 0.55),
                ("src_a", "id:3", "src_a", "id:4", 0.3, 0.57),
                ("src_a", "id:1", "src_a", "id:3", 0.4, 0.60),
                ("src_a", "id:2", "src_a", "id:4", 0.5, 0.62),
                ("src_a", "id:5", "src_a", "id:6", 0.6, 0.65),
            ],
        )
    store.write_config(
        {
            "link_mode": "dedupe",
            "seed": 42,
            "sources": [
                {"name": "src_a", "raw_table": "norm_src_a", "norm_table": "norm_src_a", "unique_id_col": "unique_id"}
            ],
        }
    )
    # Seed prior round containing (id:1, id:2) and (id:3, id:4) so seen_uids covers {id:1..id:4}
    with store.get_sqlite_session() as session:
        session.add(
            ReviewRound(
                id="r_prev",
                label_set_id="ls_human",
                model_in_version="v1",
                status="completed",
                record_ids_json=["src_a:id:1:src_a:id:2", "src_a:id:3:src_a:id:4"],
                started_at=datetime.now(UTC) - timedelta(minutes=2),
            )
        )
        session.commit()

    # Pass 1 gets ONLY (id:5, id:6) (1 < sample_size=2); pass 2 relaxes seen_uids to pick 1 of (id:1,id:3)/(id:2,id:4)
    with (
        patch(
            "fused_engine.api.routers.review_rounds.sampling.compute_oasis_f1_propensities_duckdb",
            wraps=compute_oasis_f1_propensities_duckdb,
        ) as spy_prop,
        patch("fused_engine.api.routers.review.sample_review_batch_cte", wraps=sample_review_batch_cte) as spy_cte,
    ):
        rr2 = create_review_round(
            ReviewRoundCreateRequest(label_set_id="ls_human", sample_size=2, sampling_strategy="oasis"), store=store
        )
    assert spy_prop.call_count == 2
    assert spy_cte.call_count == 0
    assert len(rr2.record_ids) == 2
    assert "src_a:id:5:src_a:id:6" in rr2.record_ids
    assert set(rr2.record_ids).isdisjoint({"src_a:id:1:src_a:id:2", "src_a:id:3:src_a:id:4"})
    cand_path = store.project_dir / "review" / f"round_{rr2.id}_candidates.parquet"
    assert cand_path.is_file()
    assert pq.read_table(cand_path).num_rows > 0
    _assert_no_oasis_temp_leaks(store)

    # Round 3 requests 2 when only 1 pair remains -> pass 1 empty, pass 2 returns final remaining pair
    rr3 = create_review_round(
        ReviewRoundCreateRequest(label_set_id="ls_human", sample_size=2, sampling_strategy="oasis"), store=store
    )
    assert len(rr3.record_ids) == 1
    assert set(rr3.record_ids).isdisjoint(set(rr2.record_ids))

    # Round 4 when ALL pairs seen -> returns empty -> 422 (must NOT fall back to CTE)
    with (
        patch("fused_engine.api.routers.review.sample_review_batch_cte", wraps=sample_review_batch_cte) as spy_cte_exh,
        pytest.raises(HTTPException) as exc_422,
    ):
        create_review_round(
            ReviewRoundCreateRequest(label_set_id="ls_human", sample_size=2, sampling_strategy="oasis"), store=store
        )
    assert exc_422.value.status_code == 422
    assert spy_cte_exh.call_count == 0

    # sampling_strategy='cte' dispatches to CTE sampler (not OASIS propensity sampler)
    with store.get_sqlite_session() as session:
        session.add(LabelSet(id="ls_cte", name="CTE", kind="human", created_at=datetime.now(UTC)))
        session.commit()
    with (
        patch(
            "fused_engine.api.routers.review_rounds.sampling.compute_oasis_f1_propensities_duckdb",
            wraps=compute_oasis_f1_propensities_duckdb,
        ) as spy_prop_cte,
        patch("fused_engine.api.routers.review.sample_review_batch_cte", wraps=sample_review_batch_cte) as spy_cte_only,
    ):
        rr_cte = create_review_round(
            ReviewRoundCreateRequest(label_set_id="ls_cte", sample_size=2, sampling_strategy="cte"), store=store
        )
    assert len(rr_cte.record_ids) == 2
    assert spy_cte_only.call_count == 1
    assert spy_prop_cte.call_count == 0


def test_oasis_parquet_union_by_name_and_coalesce(tmp_path: Path) -> None:
    """Verify multi-parquet union_by_name pool and COALESCE(match_probability, sigmoid(match_weight))."""
    store = _seed_oasis_unit_store(tmp_path, "oasis_pq_union", [("1", "2", 0.5, 0.6)])
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        con.execute("DROP TABLE review_pool")
    scored_dir = store.pairs_dir / "h0000000000000001" / "scored" / "v1"
    scored_dir.mkdir(parents=True, exist_ok=True)
    # Two parquet shards with distinct extra columns + NULL match_probability in shard 1 (tests union_by_name + COALESCE)
    pq.write_table(
        pa.table(
            {
                "unique_id_l": ["1"],
                "unique_id_r": ["2"],
                "match_weight": [1.5],
                "match_probability": pa.array([None], type=pa.float64()),
                "extra_a": [1],
            }
        ),
        scored_dir / "scored_chunk_0.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "unique_id_l": ["3"],
                "unique_id_r": ["4"],
                "match_weight": [-1.5],
                "match_probability": [0.25],
                "extra_b": [2],
                "extra_c": ["diff_width"],
            }
        ),
        scored_dir / "scored_chunk_1.parquet",
    )
    non_interned_oasis = "oa" + "".join(["s", "i", "s"])
    with patch(
        "fused_engine.api.routers.review_rounds.sampling.compute_oasis_f1_propensities_duckdb",
        wraps=compute_oasis_f1_propensities_duckdb,
    ) as spy_prop:
        rr = create_review_round(
            ReviewRoundCreateRequest(label_set_id="ls_human", sample_size=5, sampling_strategy=non_interned_oasis),  # type: ignore[arg-type]
            store=store,
        )
    assert spy_prop.call_count == 1
    assert set(rr.record_ids) == {"1:2", "3:4"}
    assert rr.oasis_metrics is not None
    # Seed a decided label on ('1','2') so labeled OASIS uses _describe_pool_source COALESCE(mp, sigmoid(mw))
    with store.get_sqlite_session() as session:
        session.add(
            Label(
                label_set_id="ls_human",
                round_id=rr.id,
                uid_l="1",
                src_l="people",
                uid_r="2",
                src_r="people",
                clerical_match_score=1.0,
                reviewer="r",
                queue_source="uncertain",
                created_at=datetime.now(UTC),
            )
        )
        session.commit()
    m_coal = list_review_rounds(label_set_id="ls_human", store=store)[0].oasis_metrics
    assert m_coal is not None
    assert m_coal.population_size == 2
    assert m_coal.sample_size == 1


def test_oasis_in_memory_missing_id_prob_only_nomat_and_nan_fallback(tmp_path: Path) -> None:
    """Verify in-memory store, missing pair ID col under LTT, prob-only no-mat, and NaN threshold CTE fallback."""
    mem_store = ProjectStore.open_project(":memory:", project_name="mem_oasis")
    with contextlib.closing(mem_store.get_duckdb_cursor()) as con:
        con.execute("CREATE TABLE norm_people (unique_id VARCHAR)")
        con.execute("INSERT INTO norm_people VALUES ('1'), ('2')")
        con.execute("CREATE TABLE review_pool (unique_id_l VARCHAR, unique_id_r VARCHAR, match_probability DOUBLE)")
        con.execute("INSERT INTO review_pool VALUES ('1', '2', 0.5)")
    mem_store.write_config(
        {
            "link_mode": "dedupe",
            "seed": 42,
            "sources": [
                {
                    "name": "people",
                    "raw_table": "norm_people",
                    "norm_table": "norm_people",
                    "unique_id_col": "unique_id",
                }
            ],
        }
    )
    now = datetime.now(UTC)
    with mem_store.get_sqlite_session() as session:
        session.add(
            ModelVersion(version="v1", kind="em", settings_json={}, threshold_weight=0.0, applied=True, created_at=now)
        )
        session.add(LabelSet(id="ls_mem", name="Mem", kind="human", created_at=now))
        session.commit()
    rr_mem = create_review_round(
        ReviewRoundCreateRequest(label_set_id="ls_mem", sample_size=1, sampling_strategy="oasis"), store=mem_store
    )
    assert rr_mem.record_ids == ["1:2"]

    # Pool missing unique_id_r with ltt_clerical_only=True raises 422 LTT_CLERICAL_ZONE_EMPTY
    with contextlib.closing(mem_store.get_duckdb_cursor()) as con:
        con.execute("DROP TABLE review_pool")
        con.execute("CREATE TABLE review_pool (unique_id_l VARCHAR, match_probability DOUBLE)")
        con.execute("INSERT INTO review_pool VALUES ('1', 0.5)")
    mem_cfg = mem_store.read_config()
    mem_cfg["ltt"] = {"enabled": True, "lower_threshold": 0.2, "upper_threshold": 0.8}
    mem_store.write_config(mem_cfg)
    with pytest.raises(FuseProblemError) as ei_noid:
        create_review_round(
            ReviewRoundCreateRequest(
                label_set_id="ls_mem", sample_size=1, sampling_strategy="oasis", ltt_clerical_only=True
            ),
            store=mem_store,
        )
    assert ei_noid.value.status_code == 422
    assert ei_noid.value.code == "LTT_CLERICAL_ZONE_EMPTY"

    # Prob-only disk store must NOT materialize candidates parquet (lacks match_weight column)
    prob_store = _seed_oasis_unit_store(tmp_path, "oasis_prob_nomat", [("1", "2", 0.5, 0.6)])
    with contextlib.closing(prob_store.get_duckdb_cursor()) as con:
        con.execute("DROP TABLE review_pool")
        con.execute("CREATE TABLE review_pool (unique_id_l VARCHAR, unique_id_r VARCHAR, match_probability DOUBLE)")
        con.execute("INSERT INTO review_pool VALUES ('1', '2', 0.0), ('3', '4', 0.5), ('5', '6', 1.0)")
    rr_prob = create_review_round(
        ReviewRoundCreateRequest(label_set_id="ls_human", sample_size=3, sampling_strategy="oasis"), store=prob_store
    )
    assert set(rr_prob.record_ids) == {"1:2", "3:4", "5:6"}
    assert not (prob_store.project_dir / "review" / f"round_{rr_prob.id}_candidates.parquet").exists()

    # Non-finite threshold_weight with sampling_strategy='oasis' falls back cleanly to CTE
    with prob_store.get_sqlite_session() as session:
        mv = session.get(ModelVersion, "v1")
        assert mv is not None
        mv.threshold_weight = float("inf")
        session.add(LabelSet(id="ls_inf", name="Inf", kind="human", created_at=datetime.now(UTC)))
        session.commit()
    with (
        patch("fused_engine.api.routers.review.sample_review_batch_cte", wraps=sample_review_batch_cte) as spy_cte_inf,
        pytest.raises(ValueError, match="threshold_weight"),
    ):
        create_review_round(
            ReviewRoundCreateRequest(label_set_id="ls_inf", sample_size=1, sampling_strategy="oasis"), store=prob_store
        )
    assert spy_cte_inf.call_count == 1


def test_create_review_round_model_chain_order_key_ties(tmp_path: Path) -> None:
    """Verify _model_order_key breaks equal-timestamp ties: numeric > non-numeric, int(v10) > int(v2), lexicographic fallback."""
    store = _seed_oasis_unit_store(tmp_path, "oasis_mv_ties", [("1", "2", 0.5, 0.6), ("3", "4", 0.4, 0.58)])
    t_same = datetime.now(UTC)
    with store.get_sqlite_session() as session:
        mv1 = session.get(ModelVersion, "v1")
        assert mv1 is not None
        mv1.applied = False
        session.add_all(
            [
                ModelVersion(
                    version="custom_a",
                    kind="em",
                    settings_json={},
                    threshold_weight=0.0,
                    applied=True,
                    created_at=t_same,
                ),
                ModelVersion(
                    version="v2", kind="em", settings_json={}, threshold_weight=0.0, applied=False, created_at=t_same
                ),
                ModelVersion(
                    version="v10", kind="em", settings_json={}, threshold_weight=0.0, applied=False, created_at=t_same
                ),
                ModelVersion(
                    version="zeta", kind="em", settings_json={}, threshold_weight=0.0, applied=False, created_at=t_same
                ),
                LabelSet(id="ls_t1", name="T1", kind="human", created_at=t_same),
                LabelSet(id="ls_t2", name="T2", kind="human", created_at=t_same),
                LabelSet(id="ls_t3", name="T3", kind="human", created_at=t_same),
            ]
        )
        session.flush()
        session.add(
            ReviewRound(
                id="rt1",
                label_set_id="ls_t1",
                model_in_version="custom_a",
                model_out_version="v2",
                status="completed",
                record_ids_json=[],
                started_at=t_same,
                finished_at=t_same,
            )
        )
        session.add(
            ReviewRound(
                id="rt2",
                label_set_id="ls_t2",
                model_in_version="custom_a",
                model_out_version="zeta",
                status="completed",
                record_ids_json=[],
                started_at=t_same,
                finished_at=t_same,
            )
        )
        session.commit()

    rr1 = create_review_round(ReviewRoundCreateRequest(label_set_id="ls_t1", sample_size=1), store=store)
    assert rr1.model_in_version == "v2"
    rr2 = create_review_round(ReviewRoundCreateRequest(label_set_id="ls_t2", sample_size=1), store=store)
    assert rr2.model_in_version == "zeta"

    with store.get_sqlite_session() as session:
        mc = session.get(ModelVersion, "custom_a")
        mv2 = session.get(ModelVersion, "v2")
        assert mc is not None
        assert mv2 is not None
        mc.applied = False
        mv2.applied = True
        session.add(
            ReviewRound(
                id="rt3",
                label_set_id="ls_t3",
                model_in_version="v2",
                model_out_version="v10",
                status="completed",
                record_ids_json=[],
                started_at=t_same,
                finished_at=t_same,
            )
        )
        session.commit()
    rr3 = create_review_round(ReviewRoundCreateRequest(label_set_id="ls_t3", sample_size=1), store=store)
    assert rr3.model_in_version == "v10"


def test_oasis_metrics_negative_ipw_clamp_and_holdout_only_seen_pairs(tmp_path: Path) -> None:
    """Verify max(0.0, tp/fp/fn/total_matches) clamps negative IPW estimates and holdout-only seen_pairs skips CTE fallback."""
    store = _seed_oasis_unit_store(
        tmp_path,
        "oasis_clamp",
        [("1", "2", 3.0, 0.90), ("3", "4", 0.2, 0.55), ("5", "6", -0.2, 0.45), ("7", "8", -3.0, 0.10)],
    )
    t0 = datetime.now(UTC)
    with store.get_sqlite_session() as session:
        session.add(
            ReviewRound(
                id="r_cl",
                label_set_id="ls_human",
                model_in_version="v1",
                status="in_progress",
                record_ids_json=["1:2"],
                started_at=t0,
            )
        )
        session.flush()
        session.add(
            Label(
                label_set_id="ls_human",
                round_id="r_cl",
                uid_l="1",
                src_l="people",
                uid_r="2",
                src_r="people",
                clerical_match_score=0.0,
                reviewer="r",
                queue_source="uncertain",
                created_at=t0,
            )
        )
        session.commit()
    m_neg_tp = list_review_rounds(label_set_id="ls_human", store=store)[0].oasis_metrics
    assert m_neg_tp is not None
    assert m_neg_tp.tp == 0.0
    assert m_neg_tp.total_matches == 0.0

    # Single label on p=0.55 with y=1.0 drives fp negative; separate label set on p=0.45 with y=0.0 drives fn negative
    with store.get_sqlite_session() as session:
        session.add_all(
            [
                LabelSet(id="ls_fp", name="FP", kind="human", created_at=t0),
                LabelSet(id="ls_fn", name="FN", kind="human", created_at=t0),
            ]
        )
        session.flush()
        session.add_all(
            [
                ReviewRound(
                    id="r_fp",
                    label_set_id="ls_fp",
                    model_in_version="v1",
                    status="in_progress",
                    record_ids_json=["3:4"],
                    started_at=t0,
                ),
                ReviewRound(
                    id="r_fn",
                    label_set_id="ls_fn",
                    model_in_version="v1",
                    status="in_progress",
                    record_ids_json=["5:6"],
                    started_at=t0,
                ),
            ]
        )
        session.flush()
        session.add_all(
            [
                Label(
                    label_set_id="ls_fp",
                    round_id="r_fp",
                    uid_l="3",
                    src_l="people",
                    uid_r="4",
                    src_r="people",
                    clerical_match_score=1.0,
                    reviewer="r",
                    queue_source="uncertain",
                    created_at=t0,
                ),
                Label(
                    label_set_id="ls_fn",
                    round_id="r_fn",
                    uid_l="5",
                    src_l="people",
                    uid_r="6",
                    src_r="people",
                    clerical_match_score=0.0,
                    reviewer="r",
                    queue_source="uncertain",
                    created_at=t0,
                ),
            ]
        )
        session.commit()
    m_fp = list_review_rounds(label_set_id="ls_fp", store=store)[0].oasis_metrics
    m_fn = list_review_rounds(label_set_id="ls_fn", store=store)[0].oasis_metrics
    assert m_fp is not None
    assert m_fn is not None
    assert m_fp.fp == 0.0
    assert m_fn.fn == 0.0

    ho_store = _seed_oasis_unit_store(tmp_path, "oasis_ho_seen", [("1", "2", 0.5, 0.6)])
    with ho_store.get_sqlite_session() as session:
        session.add(
            Label(
                label_set_id="ls_holdout",
                uid_l="1",
                src_l="people",
                uid_r="2",
                src_r="people",
                clerical_match_score=1.0,
                reviewer="r",
                queue_source="holdout",
                created_at=t0,
            )
        )
        session.commit()
    with (
        patch("fused_engine.api.routers.review.sample_review_batch_cte", wraps=sample_review_batch_cte) as spy_cte_ho,
        pytest.raises(HTTPException) as ei_ho,
    ):
        create_review_round(
            ReviewRoundCreateRequest(label_set_id="ls_human", sample_size=1, sampling_strategy="oasis"), store=ho_store
        )
    assert ei_ho.value.status_code == 422
    assert spy_cte_ho.call_count == 0


def test_round_candidates_min_weight_anchors_and_round_seed(tmp_path: Path) -> None:
    """Verify _round_candidates_min_weight thresholds, anchor formatting, seen_uids full-batch skip, and round_seed arithmetic."""
    store = _seed_oasis_unit_store(tmp_path, "oasis_mat_seed", [("1", "2", 2.0, 0.8), ("3", "4", 0.5, 0.6)])
    cfg = store.read_config()
    cfg["seed"] = 43
    store.write_config(cfg)

    with store.get_sqlite_session() as session:
        mv = session.get(ModelVersion, "v1")
        assert mv is not None
        mv.threshold_weight = 5.0
        session.commit()
    with patch(
        "fused_engine.api.routers.review_rounds.sampling.materialize_round_candidates",
        wraps=materialize_round_candidates,
    ) as spy_mat:
        create_review_round(
            ReviewRoundCreateRequest(label_set_id="ls_human", sample_size=1, sampling_strategy="oasis"), store=store
        )
    assert spy_mat.call_count == 1
    assert spy_mat.call_args.kwargs["min_weight"] == pytest.approx(-4.0, abs=1e-9)
    assert all(":" not in a for a in spy_mat.call_args.args[2])

    with store.get_sqlite_session() as session:
        mv = session.get(ModelVersion, "v1")
        assert mv is not None
        mv.threshold_weight = 1.0
        session.commit()
    with (
        patch(
            "fused_engine.api.routers.review_rounds.sampling.materialize_round_candidates",
            wraps=materialize_round_candidates,
        ) as spy_mat2,
        patch("fused_engine.api.routers.review.sample_review_batch_cte", wraps=sample_review_batch_cte) as spy_cte_seed,
    ):
        create_review_round(
            ReviewRoundCreateRequest(label_set_id="ls_human", sample_size=1, sampling_strategy="cte"), store=store
        )
    assert spy_cte_seed.call_args.kwargs["seed"] == 44
    assert spy_mat2.call_args.kwargs["min_weight"] == pytest.approx(-5.0, abs=1e-9)

    with contextlib.closing(store.get_duckdb_cursor()) as con:
        con.execute("DROP TABLE review_pool")
        con.execute(
            "CREATE TABLE review_pool (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE)"
        )
        con.execute("INSERT INTO review_pool VALUES ('src_a', '7', 'src_a', '8', -8.0, 0.01)")
    with (
        patch(
            "fused_engine.api.routers.review_rounds.sampling.materialize_round_candidates",
            wraps=materialize_round_candidates,
        ) as spy_mat3,
        patch(
            "fused_engine.api.routers.review_rounds.sampling.compute_oasis_f1_propensities_duckdb",
            wraps=compute_oasis_f1_propensities_duckdb,
        ) as spy_prop3,
    ):
        create_review_round(
            ReviewRoundCreateRequest(label_set_id="ls_human", sample_size=1, sampling_strategy="oasis"), store=store
        )
    assert spy_prop3.call_count == 1
    assert spy_mat3.call_args.kwargs["min_weight"] == pytest.approx(-8.0 - 1e-6, abs=1e-12)
    assert spy_mat3.call_args.args[2] == ["src_a:7"]


def test_oasis_propensities_exact_clamping_f1_override_and_chunk_boundary() -> None:
    """Verify exact propensity clamping, f1_estimate override validation, and >65536 chunk slicing."""
    probs = [-0.2, 0.5, 1.3]
    got = compute_oasis_f1_propensities(probs, threshold_p=0.5, exploration_floor=0.0)
    f1_0 = (2.0 * 1.5) / (2.0 + 1.5)
    wp, wn = 1.0 - 0.5 * f1_0, 0.5 * f1_0
    us = [wn * 0.01, wp * 0.5, wp * 0.01]
    assert got == pytest.approx([u / sum(us) for u in us], rel=1e-12)

    assert compute_oasis_f1_propensities([0.0, 0.0], f1_estimate=0.0) == pytest.approx([0.5, 0.5], rel=1e-12)
    assert compute_oasis_f1_propensities([0.0, 0.0], f1_estimate=1.0) == pytest.approx([0.5, 0.5], rel=1e-12)
    assert compute_oasis_f1_propensities([0.2, 0.8], f1_estimate=0.0, exploration_floor=0.0) == pytest.approx(
        [0.0, 1.0], rel=1e-12
    )
    for bad_f1 in (-0.01, 1.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="f1_estimate"):
            compute_oasis_f1_propensities([0.5], f1_estimate=bad_f1)

    large = [0.4] * 65_536 + [0.6]
    q_large = compute_oasis_f1_propensities(large, threshold_p=0.5, exploration_floor=0.1)
    assert len(q_large) == 65_537
    assert sum(q_large) == pytest.approx(1.0, rel=1e-9)
    assert q_large[-1] > q_large[0]


def test_oasis_duckdb_empty_validation_and_variance_parity() -> None:
    """Verify DuckDB OASIS empty tables, bounds validation, f1_estimate override, and variance parity."""
    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE pop_empty (id INT, match_probability DOUBLE)")
        t_emp, n_emp = compute_oasis_f1_propensities_duckdb(con, "SELECT * FROM pop_empty")
        assert n_emp == 0
        assert con.execute(f"SELECT COUNT(*) FROM {t_emp}").fetchone() == (0,)

        emp_m = estimate_active_inference_metrics_duckdb(con, "SELECT * FROM pop_empty", [], include_variance=True)
        assert emp_m == {
            "tp": 0.0,
            "fp": 0.0,
            "fn": 0.0,
            "total_matches": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "precision_var": 0.0,
            "recall_var": 0.0,
            "f1_var": 0.0,
            "precision_ci_95_lower": 0.0,
            "precision_ci_95_upper": 0.0,
            "recall_ci_95_lower": 0.0,
            "recall_ci_95_upper": 0.0,
            "f1_ci_95_lower": 0.0,
            "f1_ci_95_upper": 0.0,
            "population_size": 0.0,
            "sample_size": 0.0,
        }
        with pytest.raises(ValueError, match="empty population"):
            estimate_active_inference_metrics_duckdb(con, "SELECT * FROM pop_empty", [(0.5, 1.0, 0.5)])

        con.execute(
            "CREATE TABLE pop_d (id INT, match_probability DOUBLE); "
            "INSERT INTO pop_d VALUES (1, -0.3), (2, 0.5), (3, 1.2), (4, NULL), (5, CAST('nan' AS DOUBLE));"
        )
        for bad in (-0.01, 1.01, float("nan")):
            with pytest.raises(ValueError, match="threshold_p"):
                compute_oasis_f1_propensities_duckdb(con, "SELECT * FROM pop_d", threshold_p=bad)
            with pytest.raises(ValueError, match="threshold_p"):
                estimate_active_inference_metrics_duckdb(con, "SELECT * FROM pop_d", [], threshold_p=bad)
            with pytest.raises(ValueError, match="exploration_floor"):
                compute_oasis_f1_propensities_duckdb(con, "SELECT * FROM pop_d", exploration_floor=bad)
            with pytest.raises(ValueError, match="f1_estimate"):
                compute_oasis_f1_propensities_duckdb(con, "SELECT * FROM pop_d", f1_estimate=bad)

        t_ov, n_ov = compute_oasis_f1_propensities_duckdb(
            con, "SELECT * FROM pop_d", threshold_p=0.5, exploration_floor=0.0, order_by="id ASC", f1_estimate=0.4
        )
        assert n_ov == 3
        got_ov = [r[0] for r in con.execute(f"SELECT propensity FROM {t_ov} ORDER BY row_idx").fetchall()]
        assert got_ov == pytest.approx(
            compute_oasis_f1_propensities([0.0, 0.5, 1.0], threshold_p=0.5, exploration_floor=0.0, f1_estimate=0.4),
            rel=1e-12,
        )

        s_rows = [(0.0, 1.0, 0.5), (0.5, 0.0, 0.5), (1.0, 1.0, 0.5)]
        d_res = estimate_active_inference_metrics_duckdb(
            con, "SELECT * FROM pop_d", s_rows, threshold_p=0.5, include_variance=True
        )
        p_res = estimate_active_inference_metrics(
            [0.0, 0.5, 1.0], [0, 1, 2], [1, 0, 1], [0.5, 0.5, 0.5], threshold_p=0.5, include_variance=True
        )
        assert d_res["population_size"] == 3.0
        assert d_res["sample_size"] == 3.0
        for k, v in p_res.items():
            assert d_res[k] == pytest.approx(v, rel=1e-12, abs=1e-12)
        assert "precision_var" not in estimate_active_inference_metrics_duckdb(con, "SELECT * FROM pop_d", s_rows)
        assert estimate_active_inference_metrics_duckdb(con, "SELECT * FROM pop_d", [], threshold_p=0.0)[
            "tp"
        ] == pytest.approx(1.5)
        assert estimate_active_inference_metrics_duckdb(con, "SELECT * FROM pop_d", [], threshold_p=1.0)[
            "tp"
        ] == pytest.approx(1.0)
        t_zero, _ = compute_oasis_f1_propensities_duckdb(
            con, "SELECT * FROM (VALUES (0.0), (0.0)) t(match_probability)", threshold_p=0.0, exploration_floor=1.0
        )
        assert [r[0] for r in con.execute(f"SELECT propensity FROM {t_zero}").fetchall()] == pytest.approx([0.5, 0.5])
        t_one, _ = compute_oasis_f1_propensities_duckdb(
            con, "SELECT * FROM (VALUES (0.0), (0.0)) t(match_probability)", threshold_p=1.0, exploration_floor=0.0
        )
        assert [r[0] for r in con.execute(f"SELECT propensity FROM {t_one}").fetchall()] == pytest.approx([0.5, 0.5])
    finally:
        con.close()


def test_oasis_chunked_streaming_and_exact_analytical_variance_ci95() -> None:
    """Verify chunked streaming, exact analytical variance/Wald CI95, degenerate zero-var cases, and extreme scale."""
    assert estimate_active_inference_metrics_chunked([], [], include_variance=True) == {
        "tp": 0.0,
        "fp": 0.0,
        "fn": 0.0,
        "total_matches": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "precision_var": 0.0,
        "recall_var": 0.0,
        "f1_var": 0.0,
        "precision_ci_95_lower": 0.0,
        "precision_ci_95_upper": 0.0,
        "recall_ci_95_lower": 0.0,
        "recall_ci_95_upper": 0.0,
        "f1_ci_95_lower": 0.0,
        "f1_ci_95_upper": 0.0,
    }
    with pytest.raises(ValueError, match="empty population"):
        estimate_active_inference_metrics_chunked([[]], [(0.5, 1.0, 0.5)])
    with pytest.raises(ValueError, match="threshold_p"):
        estimate_active_inference_metrics_chunked([[0.5]], [], threshold_p=1.1)

    pop = [0.2, 0.3, 0.6, 0.8]
    idxs = [0, 1, 2, 3]
    lbls = [1, 0, 0, 1]
    s_probs = [0.25, 0.5, 0.4, 0.8]
    est_c = estimate_active_inference_metrics_chunked(
        [pop[:2], pop[2:]],
        [(pop[i], float(lbls[i]), s_probs[i]) for i in range(4)],
        threshold_p=0.5,
        include_variance=True,
    )
    est_m = estimate_active_inference_metrics(pop, idxs, lbls, s_probs, threshold_p=0.5, include_variance=True)
    assert est_c == pytest.approx(est_m, rel=1e-12, abs=1e-12)

    # Exact closed-form Delta-method variances & Wald 95% CI (z = 1.959963984540054)
    z_tp = [0.0, 0.0, (0.0 - 0.6) / 0.4, (1.0 - 0.8) / 0.8]
    z_fn = [(1.0 - 0.2) / 0.25, (0.0 - 0.3) / 0.5, 0.0, 0.0]
    mt, mf = sum(z_tp) / 4.0, sum(z_fn) / 4.0
    vt = sum((x - mt) ** 2 for x in z_tp) / 12.0
    vf = sum((x - mf) ** 2 for x in z_fn) / 12.0
    ctf = sum((a - mt) * (b - mf) for a, b in zip(z_tp, z_fn, strict=True)) / 12.0
    tp, fp, fn = 1.4 + mt, 0.6 - mt, 0.5 + mf
    den_p, den_r, den_f = tp + fp, tp + fn, 2.0 * tp + fp + fn
    exp_vp = vt / (den_p * den_p)
    gp, gf = fn / den_r, -tp / den_r
    exp_vr = (gp * gp * vt + 2.0 * gp * gf * ctf + gf * gf * vf) / (den_r * den_r)
    gt, gn = 2.0 * (tp + fp + fn) / den_f, (-2.0 * tp) / den_f
    exp_vf1 = (gt * gt * vt + 2.0 * gt * gn * ctf + gn * gn * vf) / (den_f * den_f)
    z975 = 1.959963984540054
    assert est_m["precision_var"] == pytest.approx(exp_vp, rel=1e-12)
    assert est_m["recall_var"] == pytest.approx(exp_vr, rel=1e-12)
    assert est_m["f1_var"] == pytest.approx(exp_vf1, rel=1e-12)
    assert est_m["precision_ci_95_lower"] == pytest.approx(max(0.0, est_m["precision"] - z975 * math.sqrt(exp_vp)))
    assert est_m["precision_ci_95_upper"] == pytest.approx(min(1.0, est_m["precision"] + z975 * math.sqrt(exp_vp)))
    assert est_m["recall_ci_95_lower"] == pytest.approx(max(0.0, est_m["recall"] - z975 * math.sqrt(exp_vr)))
    assert est_m["recall_ci_95_upper"] == pytest.approx(min(1.0, est_m["recall"] + z975 * math.sqrt(exp_vr)))
    assert est_m["f1_ci_95_lower"] == pytest.approx(max(0.0, est_m["f1"] - z975 * math.sqrt(exp_vf1)))
    assert est_m["f1_ci_95_upper"] == pytest.approx(min(1.0, est_m["f1"] + z975 * math.sqrt(exp_vf1)))


def test_oasis_degenerate_variances_extreme_scale_and_adaptive_update_exact() -> None:
    """Verify n<2/s_z==0/zero-denom variances, CI [0,1] clamping, 1e308 scaling, and exact update_oasis_f1_propensities."""
    # n=1 and s_z=0 return zero variance
    one_row = estimate_active_inference_metrics([0.6, 0.4], [0], [1], [0.5], include_variance=True)
    assert (one_row["precision_var"], one_row["recall_var"], one_row["f1_var"]) == (0.0, 0.0, 0.0)
    zero_res = estimate_active_inference_metrics([0.0, 1.0], [0, 1], [0, 1], [0.5, 0.5], include_variance=True)
    assert (zero_res["precision_var"], zero_res["recall_var"], zero_res["f1_var"]) == (0.0, 0.0, 0.0)
    # m_p=0 (tp=0, fp=0, fn>0), m_r=0 (tp=0, fn=0, fp>0), m_f=0 (tp=0, fp=0, fn<=0), and 0 < m_r < 1
    no_pos = estimate_active_inference_metrics([0.1, 0.2], [0, 1], [1, 0], [0.5, 0.5], include_variance=True)
    assert no_pos["precision_var"] == 0.0
    assert no_pos["recall_var"] == 0.0
    assert no_pos["f1_var"] == 0.0
    no_any = estimate_active_inference_metrics([0.1, 0.2], [0, 1], [0, 0], [0.5, 0.5], include_variance=True)
    assert (no_any["precision_var"], no_any["recall_var"], no_any["f1_var"]) == (0.0, 0.0, 0.0)
    no_fn = estimate_active_inference_metrics([0.8, 0.9], [0, 1], [0, 1], [0.5, 0.5], include_variance=True)
    assert no_fn["recall_var"] == 0.0
    assert no_fn["precision_var"] > 0.0
    sub_one = estimate_active_inference_metrics([0.2, 0.6], [0, 1], [1, 0], [0.5, 0.5], include_variance=True)
    assert sub_one["recall_var"] > 0.0
    assert "precision_var" not in estimate_active_inference_metrics_chunked([[0.2, 0.8]], [(0.2, 1.0, 0.5)])
    assert estimate_active_inference_metrics_chunked([[0.5]], [], threshold_p=0.0)["tp"] == pytest.approx(0.5)
    assert estimate_active_inference_metrics_chunked([[0.5]], [], threshold_p=1.0)["fn"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="threshold_p"):
        estimate_active_inference_metrics_chunked([[0.5]], [], threshold_p=-0.01)
    # Wide CI hits both 0.0 floor and 1.0 ceiling
    wide = estimate_active_inference_metrics([0.5, 0.5], [0, 1], [1, 0], [0.05, 0.05], include_variance=True)
    assert wide["precision_ci_95_lower"] == 0.0
    assert wide["precision_ci_95_upper"] == 1.0
    assert wide["f1_ci_95_lower"] == 0.0
    assert wide["f1_ci_95_upper"] == 1.0

    # step_val Mul_FloorDiv guard (n_samp=1, prob_f=2.0) and _classification_ratios scale > 1e150
    step_ok = estimate_active_inference_metrics_chunked([[0.5]], [(0.5, 1.0, 2.0)])
    assert step_ok["tp"] == pytest.approx(0.75)
    huge_tp = estimate_active_inference_metrics([0.6, 0.4], [0], [1], [3.0e-309], threshold_p=0.5)
    assert huge_tp["precision"] == pytest.approx(1.0)
    assert huge_tp["recall"] == pytest.approx(1.0)
    assert huge_tp["f1"] == pytest.approx(1.0)
    huge_fp = estimate_active_inference_metrics([0.6, 0.4], [0], [0], [5.0e-309], threshold_p=0.5)
    assert huge_fp["precision"] == pytest.approx(0.0)
    assert huge_fp["f1"] == pytest.approx(0.0)
    huge_fn = estimate_active_inference_metrics([0.4, 0.6], [0], [1], [5.0e-309], threshold_p=0.5)
    assert huge_fn["recall"] == pytest.approx(0.0)
    assert huge_fn["f1"] == pytest.approx(0.0)

    # Exact update_oasis_f1_propensities return values & defaults when 0 < running_f1 < 1
    probs_u = [0.2, 0.8, 0.6]
    upd_q, run_f1 = update_oasis_f1_propensities(probs_u, [0, 1], [1, 0], [0.5, 0.5])
    assert run_f1 == pytest.approx(1.2 / 3.6, rel=1e-12)
    assert upd_q == pytest.approx(
        compute_oasis_f1_propensities(probs_u, threshold_p=0.5, f1_estimate=run_f1), rel=1e-12
    )
    assert len(update_oasis_f1_propensities([0.2, 0.8], [0], [1], [0.5], max_population=2)[0]) == 2
    with pytest.raises(ValueError, match="max_population"):
        update_oasis_f1_propensities([0.2, 0.8, 0.6], [0], [1], [0.5], max_population=2)


def test_kish_effective_n_edge_guards_and_exact_weighting() -> None:
    """Kill mutants in compute_kish_effective_n (None/empty, band bounds, N_h<=0/n_h>N_h, exact Kish rounding)."""
    assert compute_kish_effective_n(None) is None

    def _ctx(rows: list[tuple[str, str, float, str, str]], pops: list[float], pb: dict[str, int]) -> HoldoutEvalContext:
        return HoldoutEvalContext(
            label_set_id="ls",
            round_id="rr",
            cutpoints=[-4.0, 0.0, 4.0],
            band_populations=pops,
            pair_band_ci=pb,
            rows=rows,
        )

    assert compute_kish_effective_n(_ctx([], [10.0], {"a:::1:::a:::2": 0})) is None
    r1 = [("1", "2", 1.0, "a", "a")]
    assert compute_kish_effective_n(_ctx(r1, [], {})) == 1.0
    assert compute_kish_effective_n(_ctx(r1, [10.0], {})) is None
    assert compute_kish_effective_n(_ctx(r1, [10.0, 10.0], {"a:::1:::a:::2": 2})) is None
    assert compute_kish_effective_n(_ctx(r1, [10.0, 10.0], {"a:::1:::a:::2": 5})) is None
    assert compute_kish_effective_n(_ctx(r1, [0.0], {"a:::1:::a:::2": 0})) is None
    assert compute_kish_effective_n(_ctx(r1, [-1.0], {"a:::1:::a:::2": 0})) is None
    assert compute_kish_effective_n(_ctx(r1, [1.0], {"a:::1:::a:::2": 0})) == 1.0

    r2 = [("1", "2", 1.0, "a", "a"), ("3", "4", 0.0, "a", "a")]
    pb2 = {"a:::1:::a:::2": 0, "a:::3:::a:::4": 0}
    assert compute_kish_effective_n(_ctx(r2, [2.0], pb2)) == 2.0
    assert compute_kish_effective_n(_ctx(r2, [1.5], pb2)) is None
    assert compute_kish_effective_n(_ctx(r1, [0.5], {"a:::1:::a:::2": 0})) is None

    rows_w = [(str(i), str(i + 10), 1.0, "a", "a") for i in range(5)]
    pb_w = {"a:::0:::a:::10": 0, "a:::1:::a:::11": 0, "a:::2:::a:::12": 1, "a:::3:::a:::13": 1, "a:::4:::a:::14": 1}
    assert compute_kish_effective_n(_ctx(rows_w, [100.0, 20.0], pb_w)) == 2.81


def test_oasis_holdout_finite_real_parse_filters_and_zero_fallback() -> None:
    """Kill mutants in _is_finite_real, _parse_oasis_decided_rows, and empty-parsed OASIS return dict."""
    con = duckdb.connect(":memory:")
    try:
        valid_row = {"band_id": 0, "clerical_match_score": 1.0, "match_weight": 2.0, "found_by_blocking_rules": True}
        assert compute_oasis_holdout_metrics(con, [valid_row], [1.0], threshold_w=True) == {}

        bad_rows: list[dict[str, Any]] = [
            {"clerical_match_score": True, "match_weight": 1.0},
            {"clerical_match_score": "bad", "match_weight": 1.0},
            {"clerical_match_score": float("nan"), "match_weight": 1.0},
            {"clerical_match_score": 1.0, "match_weight": float("inf")},
            {"clerical_match_score": -0.1, "match_weight": 1.0},
            {"clerical_match_score": 1.1, "match_weight": 1.0},
        ]
        empty_res = compute_oasis_holdout_metrics(con, bad_rows, [-0.5, 1.0, 4.0], 0.0)
        assert empty_res == {
            "oasis_precision": 0.0,
            "oasis_recall": 0.0,
            "oasis_f1": 0.0,
            "oasis_tp": 0.0,
            "oasis_fp": 0.0,
            "oasis_fn": 0.0,
            "oasis_total_matches": 0.0,
            "oasis_sample_size": 0.0,
            "oasis_population_size": 5.0,
        }

        mixed_rows: list[dict[str, Any]] = [
            *bad_rows,
            {"clerical_match_score": 1.0, "match_weight": 2.0},
            {"band_id": -1, "clerical_match_score": 1.0, "match_weight": 2.0, "found_by_blocking_rules": False},
            {"band_id": 0, "clerical_match_score": 1.0, "match_weight": 0.0, "found_by_blocking_rules": True},
        ]
        res_mix = compute_oasis_holdout_metrics(con, mixed_rows, [10.0, 20.0], 0.0)
        assert res_mix["oasis_sample_size"] == 3.0
        assert res_mix["oasis_tp"] == pytest.approx(10.0)
        assert res_mix["oasis_fn"] == pytest.approx(1.0)
        assert res_mix["oasis_fp"] == pytest.approx(0.0)
    finally:
        con.close()


def test_oasis_cov_probs_consistent_ht_mean_and_se_boundaries() -> None:
    """Kill all arithmetic/comparison/tolerance mutants in _oasis_cov_probs_consistent and _resolve_oasis_covered_bands."""
    import fused_engine.api.routers.dashboard_holdout_eval as eval_mod

    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE sc_emp (match_probability DOUBLE)")
        assert eval_mod._oasis_prob_stats(con, 'SELECT match_probability FROM "sc_emp"') is None
        con.execute("CREATE TABLE sc_one_row (match_probability DOUBLE); INSERT INTO sc_one_row VALUES (0.75)")
        assert eval_mod._oasis_prob_stats(con, 'SELECT match_probability FROM "sc_one_row"') == (1, 0.75, 0.75, 0.75)
        con.execute("CREATE TABLE sc_asym (match_probability DOUBLE); INSERT INTO sc_asym VALUES (0.1), (0.9), (0.9)")
        stats_asym = eval_mod._oasis_prob_stats(con, 'SELECT match_probability FROM "sc_asym"')
        assert stats_asym is not None
        assert stats_asym[1:] == pytest.approx((0.1, 0.9, 1.9 / 3.0))

        assert eval_mod._resolve_oasis_covered_bands(con, None, [10.0], True) == (None, set(), None)
        assert eval_mod._resolve_oasis_covered_bands(con, '"sc_one_row"', [10.0], False) == (None, set(), None)
        con.execute("CREATE TABLE sc_300 (match_probability DOUBLE); INSERT INTO sc_300 SELECT 0.5 FROM range(300)")
        _, cov_300, _ = eval_mod._resolve_oasis_covered_bands(con, '"sc_300"', [-0.5, 1.0, 299.0], True)
        assert cov_300 == {1, 2}
        assert eval_mod._resolve_oasis_covered_bands(con, '"sc_one_row"', [20.0, 40.0], True) == (None, set(), None)

        # _oasis_cov_probs_consistent boundaries: missing covered band, n_h==N_h vs n_h>N_h, min_p/max_p, var_sum/tol
        cov_rows = [(0, 0.2, 0.0), (0, 0.5, 1.0), (0, 0.8, 1.0)]
        stats_100 = (100, 0.2, 0.8, 0.5)
        assert eval_mod._oasis_cov_probs_consistent(cov_rows, {0, 1}, {0: 3}, {0: 100.0, 1: 10.0}, stats_100) is False
        assert eval_mod._oasis_cov_probs_consistent([(0, 0.5, 1.0)], {0}, {0: 1}, {0: 1.0}, (1, 0.5, 0.5, 0.5)) is True
        assert (
            eval_mod._oasis_cov_probs_consistent(
                [(0, 0.5, 1.0), (0, 0.5, 0.0)], {0}, {0: 2}, {0: 2.0}, (2, 0.5, 0.5, 0.5)
            )
            is True
        )
        assert (
            eval_mod._oasis_cov_probs_consistent(
                [(0, 0.5, 1.0), (0, 0.5, 0.0)], {0}, {0: 2}, {0: 1.5}, (2, 0.5, 0.5, 0.5)
            )
            is False
        )
        assert eval_mod._oasis_cov_probs_consistent([(0, 0.4, 0.0)], {0}, {0: 1}, {0: 1.0}, (1, 0.5, 0.8, 0.4)) is False
        assert eval_mod._oasis_cov_probs_consistent([(0, 0.9, 1.0)], {0}, {0: 1}, {0: 1.0}, (1, 0.5, 0.8, 0.9)) is False
        assert (
            eval_mod._oasis_cov_probs_consistent([(0, 0.49995, 1.0)], {0}, {0: 1}, {0: 1.0}, (1, 0.5, 0.8, 0.5)) is True
        )

        se = math.sqrt(291.0) / 100.0
        assert (
            eval_mod._oasis_cov_probs_consistent(cov_rows, {0}, {0: 3}, {0: 100.0}, (100, 0.2, 0.8, 0.5 + 3.5 * se))
            is True
        )
        assert (
            eval_mod._oasis_cov_probs_consistent(cov_rows, {0}, {0: 3}, {0: 100.0}, (100, 0.2, 0.8, 0.5 + 4.5 * se))
            is False
        )
        # Exact tol equality (<= tol vs < tol) and var_sum < 1.0 (> 0.0 vs > 1.0)
        assert (
            eval_mod._oasis_cov_probs_consistent(
                [(0, 0.5, 0.0), (0, 0.5, 1.0)], {0}, {0: 2}, {0: 2.0}, (2, 0.5, 0.5, 0.5 + 1e-4)
            )
            is True
        )
        assert (
            eval_mod._oasis_cov_probs_consistent(
                [(0, 0.5, 0.0), (0, 0.5, 1.0)], {0}, {0: 2}, {0: 2.0}, (2, 0.5, 0.5, 0.5 + 2e-4)
            )
            is False
        )
        assert (
            eval_mod._oasis_cov_probs_consistent(
                [(0, 0.5, 0.0), (0, 0.55, 1.0)], {0}, {0: 2}, {0: 4.0}, (4, 0.5, 0.55, 0.525 + 0.05)
            )
            is True
        )
    finally:
        con.close()


def test_oasis_read_parquet_scored_src_and_sub_unit_denoms(tmp_path: Path) -> None:
    """Kill _scored_prob_query read_parquet/quotes mutants and compute_oasis_holdout_metrics sub-unit denominator mutants."""
    import fused_engine.api.routers.dashboard_holdout_eval as eval_mod

    pq_path = tmp_path / "sc_div.parquet"
    pq.write_table(pa.table({"match_probability": [0.95] * 9 + [0.55]}), pq_path)
    con = duckdb.connect(":memory:")
    try:
        pq_sql = eval_mod._scored_prob_query(con, f"read_parquet('{pq_path.as_posix()}')")
        assert pq_sql is not None
        dec_div = [
            {
                "band_id": 0,
                "clerical_match_score": 0.0,
                "match_weight": math.log2(0.55 / 0.45),
                "found_by_blocking_rules": True,
            },
            {
                "band_id": 0,
                "clerical_match_score": 1.0,
                "match_weight": math.log2(0.95 / 0.05),
                "found_by_blocking_rules": True,
            },
        ]
        m_pq = compute_oasis_holdout_metrics(
            con, dec_div, [10.0], 0.0, scored_src=f"read_parquet('{pq_path.as_posix()}')"
        )
        assert m_pq["oasis_tp"] == pytest.approx(6.6)
        assert m_pq["oasis_precision"] == pytest.approx(0.66)

        # Sub-unit denominators (0 < tp+fp < 1, 0 < tp+fn < 1, 0 < 2tp+fp+fn < 1) kill > 1.0 and * > 0.0 mutants
        sub_tp = [{"band_id": 0, "clerical_match_score": 1.0, "match_weight": 1.0, "found_by_blocking_rules": True}]
        m_sub = compute_oasis_holdout_metrics(con, sub_tp, [0.5], 0.0)
        assert m_sub["oasis_precision"] == pytest.approx(1.0)
        assert m_sub["oasis_recall"] == pytest.approx(1.0)
        assert m_sub["oasis_f1"] == pytest.approx(1.0)

        # Sub-unit with tp > 0 and fp > 0 + fn > 0 (total < 1.0)
        sub_mix = [
            {"band_id": 0, "clerical_match_score": 1.0, "match_weight": 1.0, "found_by_blocking_rules": True},
            {"band_id": 0, "clerical_match_score": 0.0, "match_weight": 1.0, "found_by_blocking_rules": True},
            {"band_id": 0, "clerical_match_score": 1.0, "match_weight": -1.0, "found_by_blocking_rules": True},
        ]
        m_sub_mix = compute_oasis_holdout_metrics(con, sub_mix, [0.9], 0.0)
        assert m_sub_mix["oasis_precision"] == pytest.approx(0.5)
        assert m_sub_mix["oasis_recall"] == pytest.approx(0.5)
        assert m_sub_mix["oasis_f1"] == pytest.approx(0.5)
    finally:
        con.close()
