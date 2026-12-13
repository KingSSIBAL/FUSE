"""Unit and Hypothesis tests for holdout, OASIS, and review sampling (PR43-14,54,78,94,95,121,129,131)."""

from __future__ import annotations

import contextlib
import math
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import duckdb
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from fused_engine.api.routers.dashboard_holdout_context import HoldoutEvalContext
from fused_engine.api.routers.dashboard_holdout_eval import compute_kish_effective_n, compute_oasis_holdout_metrics
from fused_engine.api.routers.review_rounds import create_review_round, list_review_rounds, retrain_round
from fused_engine.errors import FuseProblemError
from fused_engine.review.holdout import sample_holdout_bands
from fused_engine.review.oasis import (
    compute_oasis_f1_propensities,
    estimate_active_inference_metrics,
    estimate_active_inference_metrics_duckdb,
    update_oasis_f1_propensities,
)
from fused_engine.review.sampling import apportion_batch_quotas, sample_review_batch_cte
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
