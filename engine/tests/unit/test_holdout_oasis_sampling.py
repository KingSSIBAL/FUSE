"""Unit and Hypothesis tests for holdout, OASIS, and review sampling (PR43-14,54,78,94,95,121,129,131)."""

from __future__ import annotations

import math

import duckdb
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fused_engine.api.routers.dashboard_holdout_context import HoldoutEvalContext
from fused_engine.api.routers.dashboard_holdout_eval import compute_kish_effective_n, compute_oasis_holdout_metrics
from fused_engine.review.holdout import sample_holdout_bands
from fused_engine.review.oasis import (
    compute_oasis_f1_propensities,
    estimate_active_inference_metrics,
    update_oasis_f1_propensities,
)
from fused_engine.review.sampling import apportion_batch_quotas, sample_review_batch_cte
from tests.conftest import capped_examples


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
