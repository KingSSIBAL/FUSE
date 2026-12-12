"""Unit tests for evaluation truth_space, horvitz_thompson, pairwise_truth, and holdout (PR43-41,54,93,103,120)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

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
