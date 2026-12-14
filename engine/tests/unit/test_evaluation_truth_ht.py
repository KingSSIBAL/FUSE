"""Unit tests for evaluation truth_space, horvitz_thompson, pairwise_truth, and holdout (PR43-41,54,93,103,120)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, cast

import duckdb
import pytest

from fused_engine.splink_layer.em import CLERICAL_MATCH_THRESHOLD
from fused_engine.splink_layer.evaluation.horvitz_thompson import compute_horvitz_thompson_truth_space_from_scored
from fused_engine.splink_layer.evaluation.pairwise_truth import compute_splink_pairwise_truth_space
from fused_engine.splink_layer.evaluation.truth_space import compute_splink_truth_space_from_scored

if TYPE_CHECKING:
    from pathlib import Path


def test_pr43_41_and_120_truth_space_canonical_score_and_finite_guards() -> None:
    """PR43-41 & PR43-120: truth_space uses CLERICAL_MATCH_THRESHOLD=0.5 and filters -1.0 unsure, >1.0, and NaN rows."""
    assert CLERICAL_MATCH_THRESHOLD == 0.5
    con = duckdb.connect(":memory:")
    try:
        sql = """
            SELECT 0.8::DOUBLE AS clerical_match_score, 3.0::DOUBLE AS match_weight, TRUE AS found_by_blocking_rules
            UNION ALL SELECT 0.2::DOUBLE, -3.0::DOUBLE, TRUE
            UNION ALL SELECT -1.0::DOUBLE, 2.0::DOUBLE, TRUE
            UNION ALL SELECT CAST('nan' AS DOUBLE), 1.0::DOUBLE, TRUE
            UNION ALL SELECT 1.0::DOUBLE, CAST('nan' AS DOUBLE), TRUE
            UNION ALL SELECT 1.5::DOUBLE, 4.0::DOUBLE, TRUE
        """
        recs = compute_splink_truth_space_from_scored(con, sql)
        assert recs
        assert all(math.isfinite(float(r["truth_threshold"])) for r in recs)
        # Only 2 valid decided rows: 0.8 (pos) and 0.2 (neg)
        assert recs[0]["p"] == pytest.approx(1.0)
        assert recs[0]["n"] == pytest.approx(1.0)
    finally:
        con.close()


def test_pr43_93_and_54_horvitz_thompson_finite_score_guards_and_nh_gt_N_error() -> None:
    """PR43-93 & PR43-54: HT SQL filters -1.0 unsure / NaN rows and refuses n_h > N_h silent clamping."""
    con = duckdb.connect(":memory:")
    try:
        dirty_sql = """
            SELECT 0 AS band_id, 1.0::DOUBLE AS clerical_match_score, 4.0::DOUBLE AS match_weight, TRUE AS found_by_blocking_rules
            UNION ALL SELECT 0, 0.0::DOUBLE, -2.0::DOUBLE, TRUE
            UNION ALL SELECT 0, -1.0::DOUBLE, 3.0::DOUBLE, TRUE
            UNION ALL SELECT 0, CAST('nan' AS DOUBLE), 2.0::DOUBLE, TRUE
            UNION ALL SELECT 0, 1.0::DOUBLE, CAST('nan' AS DOUBLE), TRUE
        """
        recs = compute_horvitz_thompson_truth_space_from_scored(con, dirty_sql, {0: 10.0})
        assert recs
        assert all(math.isfinite(float(r["truth_threshold"])) for r in recs)
        # 2 valid rows (1 pos, 1 neg) scaled to N_0=10 -> p=5.0, n=5.0
        assert recs[0]["p"] == pytest.approx(5.0)
        assert recs[0]["n"] == pytest.approx(5.0)

        # PR43-54: n_0=10 > N_0=5 must raise ValueError instead of silently clamping GREATEST(5, 10)/10 = 1.0
        over_sql = "SELECT 0 AS band_id, 1.0::DOUBLE AS clerical_match_score, 2.0::DOUBLE AS match_weight, TRUE AS found_by_blocking_rules FROM range(10)"
        with pytest.raises(
            ValueError,
            match=r"HOLDOUT_INVALID_BANDS: Holdout band 0 has decided count n_h=10 exceeding population N_h=5",
        ):
            compute_horvitz_thompson_truth_space_from_scored(con, over_sql, {0: 5.0})

        bad_pop_sql = "SELECT 0 AS band_id, 1.0::DOUBLE AS clerical_match_score, 2.0::DOUBLE AS match_weight, TRUE AS found_by_blocking_rules"
        with pytest.raises(
            ValueError,
            match=r"HOLDOUT_INVALID_BANDS: Holdout band 0 has non-positive population N_h=0\.0 for 1 decided",
        ):
            compute_horvitz_thompson_truth_space_from_scored(con, bad_pop_sql, {0: 0.0})
    finally:
        con.close()


def test_evaluation_threshold_bounds_unsure_filtering_and_missing_blocking_col(tmp_path: Path) -> None:
    """Verify threshold_actual bounds, truth_space empty/missing-blocking-col paths, and holdout include_unsure filtering."""
    import splink.comparison_library as cl

    from fused_engine.splink_layer.evaluation.holdout import (
        evaluate_thresholds_from_labels,
        score_holdout_labels_with_linker,
    )
    from fused_engine.splink_layer.predict import create_splink_linker

    con = duckdb.connect(":memory:")
    try:
        # HT threshold_actual boundaries: 0.0 (inclusive) and 1.0 (inclusive), reject <0 or >1
        ht_sql = (
            "SELECT 0 AS band_id, 0.0::DOUBLE AS clerical_match_score, 2.0::DOUBLE AS match_weight, TRUE AS found_by_blocking_rules "
            "UNION ALL SELECT 0, 1.0::DOUBLE, 2.0::DOUBLE, TRUE"
        )
        r_zero = compute_horvitz_thompson_truth_space_from_scored(con, ht_sql, {0: 4.0}, threshold_actual=0.0)
        r_one = compute_horvitz_thompson_truth_space_from_scored(con, ht_sql, {0: 4.0}, threshold_actual=1.0)
        assert r_zero[0]["p"] == pytest.approx(4.0)
        assert r_one[0]["p"] == pytest.approx(2.0)
        assert r_one[0]["n"] == pytest.approx(2.0)
        for bad_ta in (-0.1, 1.1):
            with pytest.raises(ValueError, match="threshold_actual"):
                compute_horvitz_thompson_truth_space_from_scored(con, ht_sql, {0: 4.0}, threshold_actual=bad_ta)

        # truth_space without found_by_blocking_rules column and all-invalid empty input
        no_fb_sql = "SELECT 1.0::DOUBLE AS clerical_match_score, 2.0::DOUBLE AS match_weight"
        no_fb_recs = compute_splink_truth_space_from_scored(con, no_fb_sql)
        assert no_fb_recs
        assert no_fb_recs[0]["p"] == pytest.approx(1.0)
        empty_ts = compute_splink_truth_space_from_scored(
            con, "SELECT -1.0::DOUBLE AS clerical_match_score, 2.0::DOUBLE AS match_weight"
        )
        assert empty_ts == []

        # evaluate_thresholds_from_labels & score_holdout_labels_with_linker unsure/empty behavior
        con.execute(
            "CREATE TABLE ev_rec (unique_id INT, fn VARCHAR); INSERT INTO ev_rec VALUES (1, 'Ada'), (2, 'Ada');"
        )
        con.execute(
            "CREATE TABLE ev_lbl_unsure (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); "
            "INSERT INTO ev_lbl_unsure VALUES (1, 2, -1.0);"
        )
        con.execute(
            "CREATE TABLE ev_lbl_mix (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); "
            "INSERT INTO ev_lbl_mix VALUES (1, 2, 1.0), (1, 2, -1.0);"
        )
        con.execute(
            "CREATE TABLE ev_lbl_one (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); "
            "INSERT INTO ev_lbl_one VALUES (1, 2, 1.0);"
        )
        lnk = create_splink_linker(
            con,
            "ev_rec",
            {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]},
            tmp_path / "ev_lnk",
            validate_settings=False,
        )
        assert evaluate_thresholds_from_labels(lnk, "ev_lbl_unsure") == []
        one_eval = evaluate_thresholds_from_labels(lnk, "ev_lbl_one")
        assert len(one_eval) > 0
        mix_eval = evaluate_thresholds_from_labels(lnk, "ev_lbl_mix")
        assert mix_eval[0]["p"] == pytest.approx(1.0)
        assert mix_eval[0]["n"] == pytest.approx(0.0)

        scored_excl = score_holdout_labels_with_linker(lnk, "ev_lbl_mix")
        scored_incl = score_holdout_labels_with_linker(lnk, "ev_lbl_mix", include_unsure=True)
        assert len(scored_excl) == 1
        assert len(scored_incl) == 2
    finally:
        con.close()


def test_pr43_93_and_103_pairwise_truth_nan_guard_and_null_empty_source_symmetry() -> None:
    """PR43-93 & PR43-103: pairwise_truth filters NaN match_weight and treats NULL and '' source_dataset symmetrically."""
    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE truth_t (unique_id VARCHAR, source_dataset VARCHAR, truth_cid VARCHAR)")
        con.execute("INSERT INTO truth_t VALUES ('1', NULL, 'c1'), ('2', '', 'c2'), ('3', 'b', 'c1'), ('4', 'b', 'c2')")
        con.execute(
            "CREATE TABLE scored_t (unique_id_l VARCHAR, unique_id_r VARCHAR, source_dataset_l VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE)"
        )
        con.execute(
            "INSERT INTO scored_t VALUES ('1', '3', NULL, 'b', 4.0), ('1', '3', NULL, 'b', CAST('nan' AS DOUBLE)), ('2', '4', '', 'b', 3.0)"
        )
        recs = compute_splink_pairwise_truth_space(
            con, "scored_t", "truth_t", "unique_id", "truth_cid", link_type="link_only"
        )
        assert recs
        assert all(math.isfinite(float(r["truth_threshold"])) for r in recs)
        # NULL and '' unify into one source of size 2, 'b' has size 2 -> link_only total_labels = 2 * 2 = 4.0 (not 5.0)
        assert recs[0]["total_clerical_labels"] == pytest.approx(4.0)
    finally:
        con.close()


def test_truth_space_precision_unblocked_and_early_return(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 6-digit threshold rounding, unblocked positive scoring=True, and early return on empty table."""
    con = duckdb.connect(":memory:")
    try:
        sql = """
            SELECT 1.0::DOUBLE AS clerical_match_score, 1.123456::DOUBLE AS match_weight, TRUE AS found_by_blocking_rules
            UNION ALL SELECT 1.0::DOUBLE, 5.0::DOUBLE, FALSE
            UNION ALL SELECT 0.0::DOUBLE, -1.0::DOUBLE, TRUE
        """
        recs = compute_splink_truth_space_from_scored(con, sql, match_weight_round_to_nearest=1e-6)
        at_one = [r for r in recs if math.isclose(float(r["truth_threshold"]), 1.123456, abs_tol=1e-9)]
        assert len(at_one) == 1
        assert at_one[0]["truth_threshold"] == pytest.approx(1.123456, abs=1e-9)
        assert at_one[0]["tp"] == pytest.approx(1.0)
        assert not any(float(r["truth_threshold"]) > 2.0 for r in recs)

        def _fail_if_called(*_a: object, **_kw: object) -> list[str]:
            raise AssertionError("truth_space_sqls must not be called for empty table")

        monkeypatch.setattr("fused_engine.splink_layer._compat.truth_space_sqls", _fail_if_called)
        assert (
            compute_splink_truth_space_from_scored(
                con, "SELECT -1.0::DOUBLE AS clerical_match_score, 2.0::DOUBLE AS match_weight"
            )
            == []
        )
    finally:
        con.close()


def test_pr_auc_edge_cases_and_dg_segment_boundaries() -> None:
    """Verify compute_pr_auc, _parse_pr_row, and _dg_segment_area handle all tie, fallback, and boundary cases."""
    from fused_engine.splink_layer.evaluation import truth_space as ts_mod

    assert ts_mod._dg_segment_area(2.0, 1.0, 2.0, 2.0, 5.0) == 0.0
    assert ts_mod._dg_segment_area(2.0, 1.0, 1.5, 2.0, 5.0) == 0.0
    assert ts_mod._dg_segment_area(1.0, 1.0, 2.0, 2.0, 0.0) == 0.0
    assert ts_mod._dg_segment_area(1.0, 1.0, 2.0, 2.0, -1.0) == 0.0
    assert ts_mod._dg_segment_area(-1.0, 0.0, 0.0, 0.0, 2.0) == 0.0
    assert ts_mod._dg_segment_area(1.0, 2.0, 2.0, 1.5, 5.0) > 0.0

    # Non-integer dfp / dtp exercises true division vs floor division on slope1
    frac_slope = [
        {"truth_threshold": 2.0, "tp": 1.0, "fp": 1.0, "recall": 0.2, "precision": 0.5, "p": 5.0},
        {"truth_threshold": 1.0, "tp": 3.0, "fp": 2.0, "recall": 0.6, "precision": 0.6, "p": 5.0},
    ]
    assert ts_mod.compute_pr_auc(frac_slope) == pytest.approx(
        0.2 * 0.5 + ts_mod._dg_segment_area(1.0, 1.0, 3.0, 2.0, 5.0), abs=1e-6
    )

    # _opt_finite default=0.0 when precision is None, and tp-only row triggers has_counts=True
    none_prec: list[dict[str, Any]] = [
        {"truth_threshold": 2.0, "recall": 0.2, "precision": 1.0, "p": 10.0},
        {"truth_threshold": 1.0, "recall": 0.5, "precision": None, "p": 10.0},
    ]
    assert ts_mod.compute_pr_auc(none_prec) == pytest.approx(0.2, abs=1e-6)
    tp_only = [
        {"truth_threshold": 2.0, "recall": 0.5, "precision": 1.0, "tp": 1.0, "p": 2.0},
        {"truth_threshold": 1.0, "recall": 1.0, "precision": 0.5, "tp": 2.0, "p": 2.0},
    ]
    assert ts_mod.compute_pr_auc(tp_only) == pytest.approx(1.0, abs=1e-6)

    # Start at tp=0, fp=1 (same recall=0.0 updates fp_prev), then tp=0.5 (fractional <1) and tie/decreasing recall
    zero_tp = [
        {"truth_threshold": 5.0, "tp": 0.0, "fp": 1.0, "recall": 0.0, "precision": 0.0, "p": 2.0},
        {"truth_threshold": 5.0, "tp": 0.0, "fp": 0.5, "recall": 0.0, "precision": 0.0, "p": 2.0},
        {"truth_threshold": 4.0, "tp": 0.5, "fp": 1.0, "recall": 0.25, "precision": 1.0 / 3.0, "p": 2.0},
        {"truth_threshold": 3.0, "tp": 0.5, "fp": 2.0, "recall": 0.5, "precision": 0.2, "p": 2.0},
        {"truth_threshold": 2.0, "tp": 0.5, "fp": 3.0, "recall": 0.25, "precision": 0.14, "p": 2.0},
        {"truth_threshold": 1.0, "tp": 1.0, "fp": 3.0, "recall": 0.75, "precision": 0.25, "p": 2.0},
    ]
    expected_zt = (
        ts_mod._dg_segment_area(0.0, 1.0, 0.5, 1.0, 2.0)
        + (0.5 - 0.25) * 0.2
        + ts_mod._dg_segment_area(0.5, 1.0, 1.0, 3.0, 2.0)
    )
    assert ts_mod.compute_pr_auc(zero_tp) == pytest.approx(round(expected_zt, 6), abs=1e-6)

    # Tie at same truth_threshold with recall=0.0 vs recall=0.5, p_tot=1.0, negative tp fallback, clamping & 6-dec rounding
    tie_zero = [
        {"truth_threshold": 1.0, "tp": 0.0, "fp": 4.0, "recall": 0.0, "precision": 0.0, "p": 2.0},
        {"truth_threshold": 1.0, "tp": 1.0, "fp": 4.0, "recall": 0.5, "precision": 0.2, "p": 2.0},
    ]
    assert ts_mod.compute_pr_auc(tie_zero) == pytest.approx(
        round(ts_mod._dg_segment_area(0.0, 4.0, 1.0, 4.0, 2.0), 6), abs=1e-6
    )
    assert ts_mod.compute_pr_auc(
        [{"truth_threshold": 1.0, "tp": 1.0, "fp": 0.0, "recall": 1.0, "precision": 1.0, "p": 1.0}]
    ) == pytest.approx(1.0)
    assert ts_mod.compute_pr_auc(
        [{"truth_threshold": 1.0, "tp": -0.5, "fp": 0.0, "recall": 0.5, "precision": 0.5, "p": 1.0}]
    ) == pytest.approx(0.25)
    assert ts_mod.compute_pr_auc(
        [{"truth_threshold": 1.0, "tp": 0.0, "fp": 0.0, "recall": 0.5, "precision": 0.0, "p": 0.0}]
    ) == pytest.approx(0.5)
    assert ts_mod.compute_pr_auc([{"truth_threshold": 1.0, "recall": 0.5, "precision": -0.5}]) == pytest.approx(0.0)
    assert ts_mod.compute_pr_auc([{"truth_threshold": 1.0, "recall": 1e308, "precision": 1e308}]) == pytest.approx(0.0)
    assert ts_mod.compute_pr_auc([{"truth_threshold": 1.0, "recall": 0.3333333, "precision": 1.0}]) == 0.333333
    assert ts_mod._parse_pr_row({"tp": -0.5, "fp": 0.0, "recall": 0.5, "precision": 0.5}) == (
        0.5,
        0.5,
        0.0,
        0.0,
        0.0,
        False,
    )
    assert ts_mod._parse_pr_row({"tp": 1.0, "fp": 1.0, "recall": 0.3, "precision": 0.5, "p": -1.0}) == (
        0.3,
        0.5,
        1.0,
        1.0,
        1.0 / 0.3,
        True,
    )
    assert ts_mod._opt_finite({"a": True, "b": "bad"}, "a") is None
    assert ts_mod._opt_finite({"a": True, "b": "bad"}, "b") is None
    assert ts_mod.compute_pr_auc([{"truth_threshold": 1.0, "recall": 0.5, "precision": "bad"}]) == 0.0


def test_extract_truth_space_metrics_all_keys_tiebreaks_and_nan_guards() -> None:
    """Verify extract_truth_space_metrics_at_threshold full zero dict, tie-breaking, tolerance, and NaN/None guards."""
    from fused_engine.splink_layer.evaluation.truth_space import extract_truth_space_metrics_at_threshold

    zero_default = extract_truth_space_metrics_at_threshold([])
    assert zero_default == {
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "f0_5": 0.0,
        "f2": 0.0,
        "mcc": 0.0,
        "pr_auc": 0.0,
        "max_f1": 0.0,
        "optimal_threshold_weight": 0.0,
    }
    assert (
        extract_truth_space_metrics_at_threshold([{"truth_threshold": float("nan"), "f1": 0.9, "p": 1.0}])
        == zero_default
    )

    # Default threshold_weight=0.0 picks 0.5 over -0.5, and tie-breaks f1=0.5 by accuracy
    rows = [
        {
            "truth_threshold": -0.5,
            "p": 1.0,
            "tp": 1.0,
            "fp": 1.0,
            "precision": 0.5,
            "recall": 1.0,
            "f1": 0.5,
            "accuracy": 0.4,
        },
        {
            "truth_threshold": 0.5,
            "p": 1.0,
            "tp": 0.5,
            "fp": 0.5,
            "precision": 0.5,
            "recall": 0.5,
            "f1": 0.5,
            "accuracy": 0.8,
        },
        {
            "truth_threshold": 1.23456,
            "p": 1.0,
            "tp": 1.0,
            "fp": 0.0,
            "precision": 1.0,
            "recall": 0.5,
            "f1": 0.5,
            "accuracy": 0.9,
        },
    ]
    m_def = extract_truth_space_metrics_at_threshold(rows)
    assert m_def["optimal_threshold_weight"] == 1.2346
    assert m_def["max_f1"] == 0.5
    assert m_def["precision"] == 0.5
    assert extract_truth_space_metrics_at_threshold(rows, threshold_weight=None)["precision"] == 1.0

    # Tolerance >= ftw - 1e-6 and > -1.000001 check, plus p<=0 and denom=0 guards
    m_tol = extract_truth_space_metrics_at_threshold(
        [{"truth_threshold": 0.0, "p": 1.0, "tp": 0.0, "fp": 0.0, "precision": 1.0}], threshold_weight=1e-6
    )
    assert m_tol["precision"] == 0.0
    m_miss = extract_truth_space_metrics_at_threshold(
        [{"truth_threshold": 0.5, "p": 1.0, "tp": 1.0, "fp": 0.0, "f1": 0.8}], threshold_weight=1.5
    )
    assert m_miss["f1"] == 0.0
    assert m_miss["max_f1"] == 0.8
    assert (
        extract_truth_space_metrics_at_threshold(
            [{"truth_threshold": 1.0, "p": 0.0, "tp": 1.0, "fp": 0.0, "precision": 1.0}], threshold_weight=0.0
        )["precision"]
        == 0.0
    )
    assert (
        extract_truth_space_metrics_at_threshold(
            [{"truth_threshold": 1.0, "p": None, "tp": 1.0, "fp": 0.0, "precision": 1.0}], threshold_weight=0.0
        )["precision"]
        == 0.0
    )

    # NaN/Inf/None and 7-decimal rounding + denom = tp + fp checks
    m_nan = extract_truth_space_metrics_at_threshold(
        [
            {
                "truth_threshold": 1.0,
                "p": 1.0,
                "tp": None,
                "fp": None,
                "precision": 1.0,
                "recall": float("nan"),
                "f1": float("inf"),
                "f0_5": 0.1234567,
                "f2": None,
                "phi": None,
            }
        ]
    )
    assert m_nan["precision"] == 0.0
    assert m_nan["recall"] == 0.0
    assert m_nan["f1"] == 0.0
    assert m_nan["f0_5"] == 0.123457
    assert m_nan["f2"] == 0.0
    assert m_nan["mcc"] == 0.0

    m_vals = extract_truth_space_metrics_at_threshold(
        [
            {
                "truth_threshold": 1.0,
                "p": 2.0,
                "tp": 0.5,
                "fp": 0.0,
                "precision": 1.0,
                "recall": 0.25,
                "f1": 0.4,
                "f0_5": 0.8,
                "f2": 0.7,
                "phi": 0.6,
            }
        ]
    )
    assert (m_vals["precision"], m_vals["f0_5"], m_vals["f2"], m_vals["mcc"]) == (1.0, 0.8, 0.7, 0.6)


def test_pairwise_truth_all_link_modes_single_table_and_fallbacks() -> None:
    """Verify pairwise_truth total_labels math across single-table, multi-source modes, link_type aliases, and missing src cols."""
    from fused_engine.splink_layer.evaluation import pairwise_truth as pt_mod

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE pt_truth (unique_id VARCHAR, source_dataset VARCHAR, truth_cid VARCHAR);"
            "INSERT INTO pt_truth VALUES "
            "('1', 'a', 'c1'), ('2', 'a', 'c1'), ('3', 'a', 'c2'), "
            "('4', 'b', 'c1'), ('5', 'b', 'c2'), ('6', 'b', 'c3'), ('7', 'b', 'c4');"
        )
        con.execute(
            "CREATE TABLE pt_scored (unique_id_l VARCHAR, unique_id_r VARCHAR, source_dataset_l VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE);"
            "INSERT INTO pt_scored VALUES ('1', '4', 'a', 'b', 0.3), ('3', '5', 'a', 'b', 0.5);"
        )
        con.execute("CREATE TABLE pt_scored_dd AS SELECT * FROM pt_scored UNION ALL SELECT '1', '2', 'a', 'a', 0.4;")
        # 2 sources of sizes 3 and 4 (nt=7): link_and_dedupe tl=21, dedupe_only tl=3+6=9, link_only tl=12, auto default=link_only
        r_ld = compute_splink_pairwise_truth_space(
            con, "pt_scored", "pt_truth", "unique_id", "truth_cid", link_type="link_and_dedupe"
        )
        r_do = compute_splink_pairwise_truth_space(
            con, "pt_scored_dd", "pt_truth", "unique_id", "truth_cid", link_type="".join(["dedupe", "_only"])
        )
        r_da = compute_splink_pairwise_truth_space(
            con, "pt_scored_dd", "pt_truth", "unique_id", "truth_cid", link_type="".join(["dedupe"])
        )
        r_la = compute_splink_pairwise_truth_space(
            con, "pt_scored", "pt_truth", "unique_id", "truth_cid", link_type="".join(["link"])
        )
        r_auto = compute_splink_pairwise_truth_space(
            con, "pt_scored", "pt_truth", "unique_id", "truth_cid", link_type=""
        )
        assert r_ld[0]["total_clerical_labels"] == pytest.approx(21.0)
        assert r_do[0]["total_clerical_labels"] == pytest.approx(9.0)
        assert r_da[0]["total_clerical_labels"] == pytest.approx(9.0)
        assert r_la[0]["total_clerical_labels"] == pytest.approx(12.0)
        assert r_auto[0]["total_clerical_labels"] == pytest.approx(12.0)
        # Default match_weight_round_to_nearest=0.1 keeps 0.3 and 0.5 distinct
        assert {round(float(r["truth_threshold"]), 1) for r in r_la} >= {0.3, 0.5}

        # Single source in pt_truth -> multi=False -> auto mode uses link_and_dedupe (nt=3 -> tl=3)
        con.execute("CREATE TABLE pt_truth_one AS SELECT * FROM pt_truth WHERE source_dataset = 'a'")
        assert compute_splink_pairwise_truth_space(con, "pt_scored_dd", "pt_truth_one", "unique_id", "truth_cid")[0][
            "total_clerical_labels"
        ] == pytest.approx(3.0)

        # Missing source_dataset_l or source_dataset_r falls back to single-table path (nt=5 -> tl=10)
        con.execute("CREATE TABLE pt_truth_5 AS SELECT unique_id, source_dataset, truth_cid FROM pt_truth LIMIT 5")
        con.execute(
            "CREATE TABLE pt_scored_nol AS SELECT unique_id_l, unique_id_r, source_dataset_r, match_weight FROM pt_scored"
        )
        con.execute(
            "CREATE TABLE pt_scored_nor AS SELECT unique_id_l, unique_id_r, source_dataset_l, match_weight FROM pt_scored"
        )
        assert compute_splink_pairwise_truth_space(con, "pt_scored_nol", "pt_truth_5", "unique_id", "truth_cid")[0][
            "total_clerical_labels"
        ] == pytest.approx(10.0)
        assert compute_splink_pairwise_truth_space(con, "pt_scored_nor", "pt_truth_5", "unique_id", "truth_cid")[0][
            "total_clerical_labels"
        ] == pytest.approx(10.0)

        # nt=1 edge case -> max(1, 0) == 1 across all 4 tl formulas
        con.execute("CREATE TABLE pt_truth_single AS SELECT * FROM pt_truth LIMIT 1")
        for lt in ("link_and_dedupe", "dedupe_only", "link_only"):
            _, tl_ms = pt_mod._pairwise_truth_ctes_sql(
                con, "pt_scored", "pt_truth_single", "unique_id", "truth_cid", link_type=lt
            )
            assert tl_ms == 1
        _, tl_st = pt_mod._pairwise_truth_ctes_sql(con, "pt_scored_nol", "pt_truth_single", "unique_id", "truth_cid")
        assert tl_st == 1
    finally:
        con.close()


def test_holdout_uid_types_and_ht_flags(tmp_path: Path) -> None:
    """Verify resolve_int_uid_sql_type and Horvitz-Thompson round/blocking-rule flags."""
    from fused_engine.splink_layer.evaluation.holdout import resolve_int_uid_sql_type

    assert resolve_int_uid_sql_type([]) is None
    assert resolve_int_uid_sql_type(["UINTEGER"]) == "BIGINT"
    assert resolve_int_uid_sql_type(["UBIGINT"]) == "UBIGINT"
    assert resolve_int_uid_sql_type(["UBIGINT", "INT"]) == "HUGEINT"
    assert resolve_int_uid_sql_type(["UHUGEINT"]) == "UHUGEINT"
    assert resolve_int_uid_sql_type(["HUGEINT"]) == "HUGEINT"
    assert resolve_int_uid_sql_type(["VARCHAR", "INT"]) is None

    con = duckdb.connect(":memory:")
    try:
        ht_no_fb = "SELECT 0 AS band_id, 1.0::DOUBLE AS clerical_match_score, 2.0::DOUBLE AS match_weight"
        r_nofb = compute_horvitz_thompson_truth_space_from_scored(
            con, ht_no_fb, {0: 2.0, 1: 0.0}, match_weight_round_to_nearest=0.5
        )
        assert r_nofb[0]["p"] == pytest.approx(2.0)

        ht_unblk = "SELECT 0 AS band_id, 1.0::DOUBLE AS clerical_match_score, 5.0::DOUBLE AS match_weight, FALSE AS found_by_blocking_rules"
        assert compute_horvitz_thompson_truth_space_from_scored(con, ht_unblk, {0: 2.0}) == []
        r_keep = compute_horvitz_thompson_truth_space_from_scored(
            con, ht_unblk, {0: 2.0}, positives_not_captured_by_blocking_rules_scored_as_zero=False
        )
        assert len(r_keep) == 1
        assert r_keep[0]["truth_threshold"] == pytest.approx(5.0)
        assert tmp_path.exists()
    finally:
        con.close()


def test_holdout_aliasing_cutpoints_and_eval_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify holdout label aliasing, UBIGINT casting, band join without src cols, and default cutpoints/threshold_weight."""
    from fused_engine.splink_layer.evaluation import holdout as ho_mod
    from fused_engine.splink_layer.evaluation.holdout import (
        evaluate_holdout_with_linker,
        evaluate_thresholds_from_labels,
        score_holdout_labels_with_linker,
    )
    from fused_engine.splink_layer.predict import create_splink_linker

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE ho_a (fn VARCHAR, score_band DOUBLE, person_id UBIGINT); "
            "INSERT INTO ho_a VALUES ('A', 0.0, 1), ('A', 0.0, 2), ('B', 0.0, 3), ('C', 0.0, 4); "
            "CREATE TABLE ho_b (fn VARCHAR, score_band DOUBLE, person_id UBIGINT); "
            "INSERT INTO ho_b VALUES ('A', 0.0, 101), ('A', 0.0, 102), ('B', 0.0, 103), ('C', 0.0, 104);"
        )
        fn_cmp = {
            "output_column_name": "fn",
            "comparison_levels": [
                {"sql_condition": '"fn_l" IS NULL OR "fn_r" IS NULL', "is_null_level": True},
                {"sql_condition": '"fn_l" = "fn_r"', "m_probability": 0.9, "u_probability": 0.1},
                {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
            ],
        }
        lnk = create_splink_linker(
            con,
            {"a": "ho_a", "b": "ho_b"},
            {
                "link_type": "link_only",
                "probability_two_random_records_match": 0.5,
                "unique_id_column_name": "person_id",
                "source_dataset_column_name": "source_dataset",
                "comparisons": [fn_cmp],
            },
            tmp_path / "ho_lnk",
            validate_settings=False,
        )
        con.execute(
            "CREATE TABLE ho_lbls (unique_id_l VARCHAR, unique_id_r VARCHAR, source_dataset_l VARCHAR, source_dataset_r VARCHAR, clerical_match_score DOUBLE); "
            "INSERT INTO ho_lbls VALUES ('001', '101', 'a', 'b', 1.0), ('002', '103', 'a', 'b', 0.0);"
        )
        scored_ho = score_holdout_labels_with_linker(lnk, "ho_lbls")
        assert len(scored_ho) == 2
        assert {r["band_id"] for r in scored_ho} == {1, 2}

        recs_ho, metrics_ho = evaluate_holdout_with_linker(lnk, "ho_lbls", {1: 4.0, 2: 4.0})
        assert len(recs_ho) == 2
        assert metrics_ho["precision"] == pytest.approx(1.0)

        from fused_engine.sqlutil import drop_rel

        con.execute("INSERT INTO ho_lbls VALUES ('003', '104', 'a', 'b', -1.0)")
        _, tmp_def, _, _, dec_def = ho_mod._prepare_eval_labels_temp(lnk, "ho_lbls")
        drop_rel(con, tmp_def)
        assert dec_def == 2
        assert ho_mod._eval_label_alias_map({"unique_id_l", "source_dataset_l"}, "a_id", "a_src") == {
            "unique_id_l": "a_id_l",
            "unique_id_r": "a_id_r",
            "source_dataset_l": "a_src_l",
            "source_dataset_r": "a_src_r",
        }
        assert (
            ho_mod._eval_label_alias_map({"unique_id_l", "z_id_l", "source_dataset_l", "z_src_l"}, "z_id", "z_src")
            == {}
        )
        assert ho_mod._resolve_src_pair_cols({"source_dataset_l": "source_dataset_l"}, "source_dataset") == (None, None)

        con.execute(
            "CREATE TABLE ho_unsure (unique_id_l INT, unique_id_r INT, source_dataset_l VARCHAR, source_dataset_r VARCHAR, clerical_match_score DOUBLE); "
            "INSERT INTO ho_unsure VALUES (1, 101, 'a', 'b', -1.0);"
        )
        monkeypatch.setattr(
            lnk.evaluation,
            "accuracy_analysis_from_labels_table",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not call")),
        )
        assert evaluate_thresholds_from_labels(lnk, "ho_unsure") == []
        assert score_holdout_labels_with_linker(lnk, "ho_unsure") == []
        assert evaluate_holdout_with_linker(lnk, "ho_unsure", {1: 4.0})[0] == []
        con.execute(
            "CREATE TABLE ho_nc_tbl (unique_id INT, fn VARCHAR); INSERT INTO ho_nc_tbl VALUES (1, 'A'), (2, 'A');"
        )
        lnk_nc = create_splink_linker(
            con,
            "ho_nc_tbl",
            {"link_type": "dedupe_only", "probability_two_random_records_match": 0.5, "comparisons": []},
            tmp_path / "ho_nc",
            validate_settings=False,
        )
        con.execute(
            "CREATE TABLE ho_nc_lbl (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE); INSERT INTO ho_nc_lbl VALUES (1, 2, 1.0);"
        )
        assert evaluate_thresholds_from_labels(lnk_nc, "ho_nc_lbl")[0]["p"] == pytest.approx(1.0)
    finally:
        con.close()


def test_holdout_default_cutpoints_all_four_bands_and_band_join_sql(tmp_path: Path) -> None:
    """Verify evaluate_holdout_with_linker default cutpoints=(-4,0,4), threshold_weight=0.0, and band join SQL branches."""
    from fused_engine.splink_layer.evaluation import holdout as ho_mod
    from fused_engine.splink_layer.evaluation.holdout import (
        evaluate_holdout_with_linker,
        evaluate_thresholds_from_labels,
    )
    from fused_engine.splink_layer.predict import create_splink_linker

    con = duckdb.connect(":memory:")
    try:
        # 4 comparisons with exact weights -4.5, -3.5, -0.5, 0.5, 3.5, 4.5 around (-4.0, 0.0, 4.0)
        con.execute(
            "CREATE TABLE hc_tbl (unique_id INT, c1 VARCHAR, c2 VARCHAR, c3 VARCHAR, c4 VARCHAR);"
            "INSERT INTO hc_tbl VALUES "
            "(1, 'a', 'b', 'c', 'd'), (2, 'x', 'y', 'z', 'w'), "  # 0 match -> low
            "(3, 'a', 'b', 'c', 'd'), (4, 'a', 'y', 'z', 'w'), "  # 1 match
            "(5, 'a', 'b', 'c', 'd'), (6, 'a', 'b', 'z', 'w'), "  # 2 match
            "(7, 'a', 'b', 'c', 'd'), (8, 'a', 'b', 'c', 'w'), "  # 3 match
            "(9, 'a', 'b', 'c', 'd'), (10, 'a', 'b', 'c', 'd');"  # 4 match
        )

        # Weights (-4.5, -3.5, -0.5, +0.5, +3.5, +4.5) straddle every default cutpoint (-4.0, 0.0, 4.0)
        def _cmp_mw(col: str, w_match: float, w_miss: float) -> dict[str, object]:
            r_pos, r_neg = 2.0**w_match, 2.0**w_miss
            u_m = (1.0 - r_neg) / (r_pos - r_neg)
            m_m = r_pos * u_m
            return {
                "output_column_name": col,
                "comparison_levels": [
                    {"sql_condition": f'"{col}_l" IS NULL OR "{col}_r" IS NULL', "is_null_level": True},
                    {"sql_condition": f'"{col}_l" = "{col}_r"', "m_probability": m_m, "u_probability": u_m},
                    {"sql_condition": "ELSE", "m_probability": 1.0 - m_m, "u_probability": 1.0 - u_m},
                ],
            }

        con.execute(
            "DELETE FROM hc_tbl;"
            "INSERT INTO hc_tbl VALUES "
            "(1,'a','a','a','x'),(2,'b','b','b','x'),"  # (-,-,-) = -4.5
            "(3,'a','a','a','x'),(4,'a','b','b','x'),"  # (+,-,-) = -3.5
            "(5,'a','a','a','x'),(6,'a','a','b','x'),"  # (+,+,-) = -0.5
            "(7,'a','a','a','x'),(8,'b','b','a','x'),"  # (-,-,+) = +0.5
            "(9,'a','a','a','x'),(10,'b','a','a','x'),"  # (-,+,+) = +3.5
            "(11,'a','a','a','x'),(12,'a','a','a','x');"  # (+,+,+) = +4.5
        )
        lnk = create_splink_linker(
            con,
            "hc_tbl",
            {
                "link_type": "dedupe_only",
                "probability_two_random_records_match": 0.5,
                "comparisons": [_cmp_mw("c1", 0.5, -0.5), _cmp_mw("c2", 1.5, -1.5), _cmp_mw("c3", 2.5, -2.5)],
            },
            tmp_path / "hc_lnk",
            validate_settings=False,
        )
        con.execute(
            "CREATE TABLE hc_lbl (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE);"
            "INSERT INTO hc_lbl VALUES (1,2,0.0), (3,4,0.0), (5,6,0.0), (7,8,1.0), (9,10,1.0), (11,12,1.0);"
        )
        recs, m = evaluate_holdout_with_linker(lnk, "hc_lbl", {0: 2.0, 1: 4.0, 2: 4.0, 3: 2.0})
        assert len(recs) >= 4
        assert m["precision"] == pytest.approx(1.0)
        assert m["recall"] == pytest.approx(1.0)

        ev_def = evaluate_thresholds_from_labels(lnk, "hc_lbl")
        assert len({round(float(r["truth_threshold"]), 1) for r in ev_def}) == 6

        # _build_holdout_band_join_sql with band_id and missing source_dataset on labels, plus negative band error
        con.execute(
            "CREATE TABLE hp_pred (unique_id_l INT, unique_id_r INT, source_dataset_l VARCHAR, source_dataset_r VARCHAR, clerical_match_score DOUBLE, match_weight DOUBLE, found_by_blocking_rules BOOLEAN);"
            "INSERT INTO hp_pred VALUES (1, 2, 'a', 'b', 1.0, 2.0, TRUE);"
            "CREATE TABLE hl_band (unique_id_l INT, unique_id_r INT, band_id INT);"
            "INSERT INTO hl_band VALUES (1, 2, 1);"
        )
        sql_j = ho_mod._build_holdout_band_join_sql(
            con, "hp_pred", "hl_band", "unique_id", (-4.0, 0.0, 4.0), require_bands=True
        )
        assert con.sql(sql_j).fetchall()[0][-1] == 1
        con.execute(
            'CREATE TABLE hp_ord (unique_id_l INT, unique_id_r INT, "src col_l" VARCHAR, "src col_r" VARCHAR, clerical_match_score DOUBLE, match_weight DOUBLE, found_by_blocking_rules BOOLEAN);'
            "INSERT INTO hp_ord VALUES (1, 2, 'a', 'b', 1.0, 2.0, TRUE);"
        )
        sql_ord = ho_mod._build_holdout_band_join_sql(
            con, "hp_ord", "hl_band", "unique_id", (-4.0, 0.0, 4.0), src_col="src col"
        )
        assert con.sql(sql_ord).fetchall()[0][3] == "b"
        con.execute("INSERT INTO hl_band VALUES (3, 4, -1)")
        with pytest.raises(ValueError, match="missing or negative band_id"):
            ho_mod._holdout_band_select_expr(con, "hl_band", "0", require_bands=True)
        con.execute("CREATE TABLE hl_null_band (band_id INT); INSERT INTO hl_null_band VALUES (NULL);")
        assert ho_mod._holdout_band_select_expr(con, "hl_null_band", "cp_case", require_bands=False) == (
            "cp_case",
            False,
        )
        assert ho_mod.cutpoint_band_case_sql("w", []) == "0::INTEGER"
        assert "WHEN w < -4.0::DOUBLE THEN 0::INTEGER" in ho_mod.cutpoint_band_case_sql("w", (-4.0, 0.0, 4.0))
    finally:
        con.close()


def test_holdout_uid_type_inspection_alias_map_and_nocomp_rounding(tmp_path: Path) -> None:
    """Kill surviving holdout.py mutants in _linker_uid_int_sql_type, _eval_label_alias_map, and nocomp rounding."""
    from types import SimpleNamespace

    from fused_engine.splink_layer.evaluation import holdout as ho_mod
    from fused_engine.splink_layer.evaluation.holdout import evaluate_thresholds_from_labels
    from fused_engine.splink_layer.predict import create_splink_linker
    from fused_engine.sqlutil import drop_rel

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE ho_uid_mid (a_col VARCHAR, q_col VARCHAR, person_id BIGINT, z_col VARCHAR);"
            "CREATE TABLE ho_no_uid (other_col VARCHAR);"
        )
        fake_lnk = SimpleNamespace(
            _input_tables_dict={
                "skip_none": SimpleNamespace(physical_name=None),
                "skip_int": SimpleNamespace(physical_name=123),
                "skip_empty": SimpleNamespace(physical_name=""),
                "no_uid": SimpleNamespace(physical_name="ho_no_uid"),
                "ok": SimpleNamespace(physical_name="ho_uid_mid"),
            }
        )
        assert ho_mod._linker_uid_int_sql_type(con, cast("Any", fake_lnk), "PERSON_ID") == "BIGINT"

        assert ho_mod._eval_label_alias_map({"unique_id_l", "source_dataset_l"}, "z_id", "z_src") == {
            "unique_id_l": "z_id_l",
            "unique_id_r": "z_id_r",
            "source_dataset_l": "z_src_l",
            "source_dataset_r": "z_src_r",
        }
        assert ho_mod._eval_label_alias_map(
            {"unique_id_l", "source_dataset_l"}, "".join(["unique", "_id"]), "z_src"
        ) == {"source_dataset_l": "z_src_l", "source_dataset_r": "z_src_r"}

        con.execute("CREATE TABLE ho_zid_t (z_id INT, fn VARCHAR); INSERT INTO ho_zid_t VALUES (1, 'Ada'), (2, 'Ada');")
        con.execute(
            "CREATE TABLE ho_zid_lbl (unique_id_l VARCHAR, unique_id_r VARCHAR, clerical_match_score DOUBLE);"
            "INSERT INTO ho_zid_lbl VALUES ('1', '2', 1.0), ('1', '2', -1.0);"
        )
        lnk_zid = create_splink_linker(
            con,
            "ho_zid_t",
            {"link_type": "dedupe_only", "unique_id_column_name": "z_id", "comparisons": []},
            tmp_path / "ho_zid",
            validate_settings=False,
        )
        _, tmp_incl, uid_c, _, dec_incl = ho_mod._prepare_eval_labels_temp(lnk_zid, "ho_zid_lbl", include_unsure=True)
        try:
            assert uid_c == "z_id"
            assert dec_incl == 2
            cols_incl = {str(r[0]) for r in con.execute(f"DESCRIBE {tmp_incl}").fetchall()}
            assert {"z_id_l", "z_id_r"} <= cols_incl
        finally:
            drop_rel(con, tmp_incl)

        con.execute("CREATE TABLE ho_nc6 (unique_id INT, fn VARCHAR); INSERT INTO ho_nc6 VALUES (1, 'A'), (2, 'A');")
        con.execute(
            "CREATE TABLE ho_nc6_lbl (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE);"
            "INSERT INTO ho_nc6_lbl VALUES (1, 2, 1.0);"
        )
        lnk_nc6 = create_splink_linker(
            con,
            "ho_nc6",
            {"link_type": "dedupe_only", "probability_two_random_records_match": 0.6, "comparisons": []},
            tmp_path / "ho_nc6",
            validate_settings=False,
        )
        ev_nc6 = evaluate_thresholds_from_labels(lnk_nc6, "ho_nc6_lbl")
        assert ev_nc6[0]["truth_threshold"] == pytest.approx(0.6, abs=1e-4)
    finally:
        con.close()


def test_holdout_default_cutpoints_exact_weights_and_missing_band_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill surviving holdout.py line 322/307 mutants on exact band counts and missing joined band_id."""
    from fused_engine.splink_layer.evaluation import holdout as ho_mod
    from fused_engine.splink_layer.evaluation.holdout import (
        evaluate_holdout_with_linker,
        score_holdout_labels_with_linker,
    )
    from fused_engine.splink_layer.predict import create_splink_linker

    def _cmp_mw(col: str, w_match: float, w_miss: float) -> dict[str, object]:
        r_pos, r_neg = 2.0**w_match, 2.0**w_miss
        u_m = (1.0 - r_neg) / (r_pos - r_neg)
        m_m = r_pos * u_m
        return {
            "output_column_name": col,
            "comparison_levels": [
                {"sql_condition": f'"{col}_l" IS NULL OR "{col}_r" IS NULL', "is_null_level": True},
                {"sql_condition": f'"{col}_l" = "{col}_r"', "m_probability": m_m, "u_probability": u_m},
                {"sql_condition": "ELSE", "m_probability": 1.0 - m_m, "u_probability": 1.0 - u_m},
            ],
        }

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE hc2_tbl (unique_id INT, c1 VARCHAR, c2 VARCHAR, c3 VARCHAR);"
            "INSERT INTO hc2_tbl VALUES "
            "(1,'a','a','a'),(2,'b','b','b'),"
            "(3,'a','a','a'),(4,'a','b','b'),"
            "(5,'a','a','a'),(6,'a','a','b'),"
            "(7,'a','a','a'),(8,'b','b','a'),"
            "(9,'a','a','a'),(10,'b','a','a'),"
            "(11,'a','a','a'),(12,'a','a','a');"
        )
        lnk = create_splink_linker(
            con,
            "hc2_tbl",
            {
                "link_type": "dedupe_only",
                "probability_two_random_records_match": 0.5,
                "comparisons": [_cmp_mw("c1", 0.5, -0.5), _cmp_mw("c2", 1.5, -1.5), _cmp_mw("c3", 2.5, -2.5)],
            },
            tmp_path / "hc2_lnk",
            validate_settings=False,
        )
        con.execute(
            "CREATE TABLE hc2_lbl (unique_id_l INT, unique_id_r INT, clerical_match_score DOUBLE);"
            "INSERT INTO hc2_lbl VALUES (1,2,0.0), (3,4,0.0), (5,6,0.0), (7,8,1.0), (9,10,1.0), (11,12,1.0);"
        )
        recs, _ = evaluate_holdout_with_linker(lnk, "hc2_lbl", {0: 2.0, 1: 4.0, 2: 4.0, 3: 2.0})
        assert recs[0]["p"] == pytest.approx(6.0)
        assert recs[0]["n"] == pytest.approx(6.0)

        monkeypatch.setattr(
            ho_mod, "_build_holdout_band_join_sql", lambda *_a, **_kw: "SELECT NULL::INTEGER AS band_id"
        )
        with pytest.raises(ValueError, match="missing valid non-negative band_id"):
            score_holdout_labels_with_linker(lnk, "hc2_lbl")
    finally:
        con.close()


def test_truth_space_horvitz_thompson_and_pairwise_remaining_mutants() -> None:
    """Kill surviving truth_space, horvitz_thompson, and pairwise_truth mutants and cover remaining branches."""
    from fused_engine.splink_layer.evaluation import horvitz_thompson as ht_mod
    from fused_engine.splink_layer.evaluation import pairwise_truth as pt_mod
    from fused_engine.splink_layer.evaluation import truth_space as ts_mod
    from fused_engine.splink_layer.evaluation.truth_space import extract_truth_space_metrics_at_threshold

    assert ts_mod._parse_pr_row({"tp": 0.5, "fp": -0.5, "recall": 0.5, "precision": 0.5}) == (
        0.5,
        0.5,
        0.0,
        0.0,
        0.0,
        False,
    )
    assert ts_mod._parse_pr_row({"tp": 1.0, "fp": 1.0, "recall": -0.5, "precision": 0.5}) == (
        -0.5,
        0.5,
        1.0,
        1.0,
        0.0,
        True,
    )
    assert ts_mod.compute_pr_auc(
        [
            {"truth_threshold": 2.0, "tp": 2.0, "fp": 0.0, "recall": 0.4, "precision": 1.0, "p": 5.0},
            {"truth_threshold": 1.0, "tp": 1.0, "fp": 0.0, "recall": 0.5, "precision": 0.5, "p": 5.0},
        ]
    ) == pytest.approx(0.45, abs=1e-6)
    assert ts_mod._normalize_truth_space_records(
        [{"x": 1}, {"truth_threshold": None}, {"truth_threshold": float("nan")}, {"truth_threshold": 1.1234567}]
    ) == [{"x": 1}, {"truth_threshold": None}, {"truth_threshold": 1.123457}]

    assert extract_truth_space_metrics_at_threshold([], threshold_weight=None)["optimal_threshold_weight"] == 0.0
    m_zero_f1 = extract_truth_space_metrics_at_threshold(
        [{"truth_threshold": 2.0, "f1": 0.0, "p": 1.0}, {"truth_threshold": 1.0, "f1": 0.5, "p": 1.0}]
    )
    assert m_zero_f1["optimal_threshold_weight"] == 1.0
    assert extract_truth_space_metrics_at_threshold([{"truth_threshold": 1.0, "f1": 0.0, "p": 1.0}])["max_f1"] == 0.0
    m_acc_tie = extract_truth_space_metrics_at_threshold(
        [
            {"truth_threshold": 1.0, "f1": 0.5, "accuracy": -0.5, "p": 1.0},
            {"truth_threshold": 2.0, "f1": 0.5, "accuracy": 0.0, "p": 1.0},
        ]
    )
    assert m_acc_tie["optimal_threshold_weight"] == 2.0
    assert (
        extract_truth_space_metrics_at_threshold(
            [{"truth_threshold": 1.0, "p": 1.0, "tp": 0.0, "fp": -1.0, "precision": 1.0}]
        )["precision"]
        == 0.0
    )
    m_zeros = extract_truth_space_metrics_at_threshold(
        [
            {
                "truth_threshold": 1.0,
                "p": 1.0,
                "tp": 1.0,
                "fp": 0.0,
                "precision": 1.0,
                "recall": 0.0,
                "f1": 0.0,
                "f0_5": 0.0,
            }
        ]
    )
    assert (m_zeros["recall"], m_zeros["f1"], m_zeros["f0_5"]) == (0.0, 0.0, 0.0)

    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TEMP TABLE __splink__labels_with_predictions AS SELECT 1 AS id")
        assert ts_mod._sanitize_truth_space_table(con) == 1

        with pytest.raises(ValueError, match="finite number"):
            ht_mod._normalize_band_populations({0: float("nan")})
        with pytest.raises(ValueError, match="match_weight_round_to_nearest"):
            compute_horvitz_thompson_truth_space_from_scored(
                con,
                "SELECT 0 AS band_id, 1.0::DOUBLE AS clerical_match_score, 1.0::DOUBLE AS match_weight",
                {0: 1.0},
                match_weight_round_to_nearest=0.0,
            )
        assert (
            compute_horvitz_thompson_truth_space_from_scored(
                con,
                "SELECT 0 AS band_id, 1.0::DOUBLE AS clerical_match_score, 1.0::DOUBLE AS match_weight WHERE 1=0",
                {},
            )
            == []
        )
        assert compute_horvitz_thompson_truth_space_from_scored(
            con, "SELECT 0 AS band_id, 1.0::DOUBLE AS clerical_match_score, 1.0::DOUBLE AS match_weight", {}
        )[0]["p"] == pytest.approx(1.0)
        assert (
            compute_horvitz_thompson_truth_space_from_scored(
                con,
                "SELECT 0 AS band_id, 1.0::DOUBLE AS clerical_match_score, 1.0::DOUBLE AS match_weight",
                {0: 2.0, 1: 2.0},
            )
            == []
        )

        con.execute(
            "CREATE TABLE pt_one_src (unique_id VARCHAR, source_dataset VARCHAR, truth_cid VARCHAR);"
            "INSERT INTO pt_one_src VALUES ('1', 'a', 'c1'), ('2', 'a', 'c1'), ('3', 'a', 'c2');"
            "CREATE TABLE pt_cross_sc (unique_id_l VARCHAR, unique_id_r VARCHAR, source_dataset_l VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE);"
            "INSERT INTO pt_cross_sc VALUES ('1', '4', 'a', 'b', 1.0);"
            "CREATE TABLE pt_empty_tr (unique_id VARCHAR, source_dataset VARCHAR, truth_cid VARCHAR);"
        )
        _, tl_one = pt_mod._pairwise_truth_ctes_sql(con, "pt_cross_sc", "pt_one_src", "unique_id", "truth_cid")
        assert tl_one == 3
        ctes_empty, tl_empty = pt_mod._pairwise_truth_ctes_sql(
            con, "pt_cross_sc", "pt_empty_tr", "unique_id", "truth_cid"
        )
        assert tl_empty == 1
        assert "sl != sr" not in ctes_empty
    finally:
        con.close()
