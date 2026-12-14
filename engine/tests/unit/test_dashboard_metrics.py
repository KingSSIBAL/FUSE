"""Unit and property tests for Dashboard router accuracy metrics, HT holdout bounds, paired deltas, and benchmark errors."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, cast

import duckdb
import pytest
from fastapi import HTTPException
from hypothesis import given, settings
from hypothesis import strategies as st

import fused_engine.api.routers.dashboard_stats as ds_mod
from fused_engine.api.routers.dashboard import (
    compare_models,
    compute_ht_f1_ci95_bounds,
    compute_ht_precision_recall_ci95,
    get_dashboard_curves,
    get_dashboard_errors,
    get_dashboard_kpis,
    get_evaluation_report,
    ht_linearized_recall_variance,
    query_benchmark_errors,
)
from fused_engine.api.routers.dashboard_holdout import HoldoutEvalContext
from fused_engine.api.routers.dashboard_report import (
    build_holdout_summary,
    build_report_lineage,
    build_round_history,
    maybe_write_report_dest,
    render_markdown_report,
    render_offline_html_report,
    resolve_report_holdout_contexts,
)
from fused_engine.api.routers.dashboard_stats import (
    attach_holdout_intervals,
    build_ci95,
    build_ci95_from_prefix,
    extract_holdout_bounds_and_cis,
    fbeta,
    finite_metric,
    ht_linearized_f1_variance,
    ht_linearized_precision_variance,
    resolve_opt_threshold,
    safe_float,
)
from fused_engine.cluster.runner import compute_pairwise_truth_metrics
from fused_engine.errors import FuseProblemError
from fused_engine.schemas.review_outputs import (
    BenchmarkErrorPair,
    ClusterDensitySummary,
    ClusterMetricsDetailResponse,
    DashboardKpisResponse,
)
from fused_engine.storage.models import Label, LabelSet, ModelVersion, ReviewRound
from tests.conftest import capped_examples

if TYPE_CHECKING:
    from fused_engine.storage.store import ProjectStore


def test_survey_ci_peizer_pratt_hypergeom_and_bounds_exhaustive(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _pp_g, _beta_peizer_pratt, _log1p_neg_plus_x, _stirling_rem, _hypergeom_log_p0, _betainc, and _korn_graubard_ci95 branches."""
    import fused_engine.api.routers.dashboard_stats.survey_ci as sci

    pp_g_cases = [
        (-0.5, 1.0),
        (0.0, 1.0),
        (0.25, 0.43440501233787504),
        (0.9991, 0.000300135072943744),
        (1.0, 0.0),
        (1.0009, -0.000299865072856227),
        (1.001, -0.0003331667665999633),
        (2.0, -0.22741127776021886),
        (1e6, -0.9999743689256219),
        (1e7, -0.999996976380245),
    ]
    for y, exp in pp_g_cases:
        assert sci._pp_g(y) == pytest.approx(exp, rel=1e-13, abs=1e-15)

    for x, exp in [
        (-5e-5, -1.249958334895771e-09),
        (5e-5, -1.2500416682292292e-09),
        (9.9e-5, -4.900823457016803e-09),
        (1e-4, -5.0003333583383425e-09),
        (0.25, -0.0376820724517809),
    ]:
        assert sci._log1p_neg_plus_x(x) == pytest.approx(exp, rel=1e-13, abs=1e-15)

    assert sci._stirling_rem(20) == pytest.approx(0.004166319444444444, rel=1e-14)
    assert sci._stirling_rem(1000) == pytest.approx(8.333333055555555e-05, rel=1e-14)

    for (x, a, b), exp in [
        ((0.3, 4.0, 8.0), 0.43047186765753775),
        ((0.8, 3.0, 12.0), 0.9999997513101955),
        ((0.501, 60_000.0, 60_000.0), 0.7557886061525589),
        ((0.0005, 51.0, 99_949.0), 0.46245499942720614),
        ((0.99999999985, 5e11, 51.0), 0.00140264287313741),
        ((1.5e-10, 51.0, 5e11), 0.9985973540318178),
        ((0.0, 4.0, 8.0), 0.0),
        ((1.0, 4.0, 8.0), 1.0),
        ((-0.1, 4.0, 8.0), 0.0),
        ((1.1, 4.0, 8.0), 1.0),
        ((0.4, 1e308, 1e308), 0.0),
        ((0.6, 1e308, 1e308), 1.0),
        ((0.4, 0.1, 0.1), 0.0),
    ]:
        assert sci._beta_peizer_pratt(x, a, b) == pytest.approx(exp, rel=1e-12, abs=1e-15)

    # Boundary ab == 1e5 and min(a, b) > 50 vs <= 50 in _betainc (50-digit mpmath references for CF branches)
    assert sci._betainc(0.0005, 50.0, 99_950.0) == pytest.approx(0.5187942312623661, rel=1e-12)
    assert sci._betainc(0.0005, 51.0, 99_949.0) == pytest.approx(0.46245499942720614, rel=1e-12)
    assert sci._betainc(0.0005, 50.0, 99_949.0) == pytest.approx(0.5187660614342499, rel=1e-12)
    assert sci._betainc(0.0005, 51.0, 99_948.0) == pytest.approx(0.46242696888013285, rel=1e-12)

    # _hypergeom_log_p0 exact (d<=n_h, d>n_h, boundary 2000), c < 20 sentinel, and Stirling regime
    assert sci._hypergeom_log_p0(100, 0, 10) == 0.0
    assert sci._hypergeom_log_p0(100, 10, 0) == 0.0
    assert sci._hypergeom_log_p0(100, 60, 41) == -math.inf
    assert math.isfinite(sci._hypergeom_log_p0(100, 60, 40))
    assert sci._hypergeom_log_p0(10_000, 500, 1000) == pytest.approx(-54.11710441741963, rel=1e-12)
    assert sci._hypergeom_log_p0(10_000, 1000, 500) == pytest.approx(-54.11710441741963, rel=1e-12)
    assert sci._hypergeom_log_p0(10_000, 2000, 2500) == pytest.approx(-654.6169460146984, rel=1e-12)
    assert sci._hypergeom_log_p0(5000, 2001, 2980) == -1000.0
    assert sci._hypergeom_log_p0(5000, 2001, 2979) == pytest.approx(-3251.2022493610384, rel=1e-12)
    assert sci._hypergeom_log_p0(10_000, 2001, 2001) == pytest.approx(-505.8863413851934, rel=1e-12)
    assert sci._hypergeom_log_p0(100_000_000, 2001, 2001) == pytest.approx(-0.04004081101909657, rel=1e-12)
    assert sci._ws_hypergeom_upper_95(50_000, 2500) == 58.0

    # _wendell_schmee_zero_hit_upper_95 exact vs continuous threshold at 1e-6 and bool guard
    assert sci._wendell_schmee_zero_hit_upper_95(True, 5) == 0.0
    assert sci._wendell_schmee_zero_hit_upper_95(100.0 + 5e-7, 10) == sci._ws_hypergeom_upper_95(100, 10)
    assert sci._wendell_schmee_zero_hit_upper_95(100.0 + 2e-6, 10) == pytest.approx(
        math.log(0.05) / math.log1p(-10 / (100.0 + 2e-6))
    )

    # _korn_graubard_ci95 explicit df and n_eff/x_eff clamps (PR43-53 exact t_{n-1}/t_df)
    assert sci._korn_graubard_ci95(0.5, 1e-13, 100, 2, df=3) == pytest.approx(
        (0.4999984282249882, 0.5000015717750119), rel=1e-12
    )
    assert sci._korn_graubard_ci95(1e-13, 1e-15, 100, 2) == pytest.approx(
        (4.1359030627651384e-25, 0.036225670093229745), rel=1e-9
    )

    # _beta_ppf boundary q <= 0 / q >= 1, _ht_two_group_variance exact math, and _betainc_tail non-convergence fallback
    assert sci._beta_ppf(0.0, 2.0, 3.0) == 0.0
    assert sci._beta_ppf(-0.1, 2.0, 3.0) == 0.0
    assert sci._beta_ppf(1.0, 2.0, 3.0) == 1.0
    assert sci._beta_ppf(1.1, 2.0, 3.0) == 1.0
    assert ht_linearized_precision_variance({0: 30.0}, {0: [3, 1, 1, 1]}, 10.0, 10.0) == pytest.approx(
        0.16875, rel=1e-12
    )
    assert ht_linearized_recall_variance({0: 30.0}, {0: [3, 1, 1, 1]}, 10.0, 10.0) == pytest.approx(0.16875, rel=1e-12)
    assert ht_linearized_f1_variance({0: 30.0}, {0: [3, 1, 2]}, 10.0, 20.0, 40.0) == pytest.approx(0.1265625, rel=1e-12)
    assert ht_linearized_precision_variance({0: 30.0}, {0: [3, 1, 1, 1]}, 0.0, 0.0) == 0.0
    assert ht_linearized_recall_variance({0: 30.0}, {0: [3, 1, 1, 1]}, 0.0, 0.0) == 0.0

    monkeypatch.setattr(sci, "_betacf", lambda *_a: (1.0, False))
    assert sci._betainc(0.4, 2.0, 3.0) == pytest.approx(sci._beta_peizer_pratt(0.4, 2.0, 3.0), rel=1e-12)
    assert sci._betainc(0.4, 1.0, 2.0) == 1.0
    assert sci._betainc(0.2, 1.0, 2.0) == 0.0


def test_round_history_and_compare_models_paired_baseline_f1_and_uncalibrated_em(
    temp_project_store: ProjectStore,
) -> None:
    """Verify #4-partB: paired baseline_f1 delta_f1 and None/omitted deltas against uncalibrated unsupervised models."""
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(LabelSet(id="ls_al", name="ActiveLearning", kind="human"))
        sess.flush()
        sess.add_all(
            [
                ModelVersion(
                    version="v1",
                    kind="em",
                    blocking_hash="0" * 16,
                    settings_json={},
                    metrics_json={"f1": 0.0, "precision": 0.0, "recall": 0.0},
                    applied=False,
                ),
                ModelVersion(
                    version="v1_empty",
                    kind="em",
                    blocking_hash="0" * 16,
                    settings_json={},
                    metrics_json={},
                    applied=False,
                ),
                ModelVersion(
                    version="v2",
                    kind="retrain_round",
                    parent_version="v1",
                    label_set_id="ls_al",
                    label_count=10,
                    blocking_hash="0" * 16,
                    settings_json={},
                    metrics_json={"f1": 0.88, "precision": 0.90, "recall": 0.86, "baseline_f1": 0.92},
                    applied=False,
                ),
                ModelVersion(
                    version="v3",
                    kind="retrain_round",
                    parent_version="v2",
                    label_set_id="ls_al",
                    label_count=20,
                    blocking_hash="0" * 16,
                    settings_json={},
                    metrics_json={"f1": 0.85, "precision": 0.85, "recall": 0.85, "baseline_f1": 0.80},
                    applied=True,
                ),
                ModelVersion(
                    version="v4_nobase",
                    kind="labels",
                    parent_version="v1_empty",
                    label_set_id="ls_al",
                    label_count=10,
                    blocking_hash="0" * 16,
                    settings_json={},
                    metrics_json={"f1": 0.75, "precision": 0.80, "recall": 0.71},
                    applied=False,
                ),
                ModelVersion(
                    version="v5_nobase_em0",
                    kind="labels",
                    parent_version="v1",
                    label_set_id="ls_al",
                    label_count=10,
                    blocking_hash="0" * 16,
                    settings_json={},
                    metrics_json={"f1": 0.75, "precision": 0.80, "recall": 0.71},
                    applied=False,
                ),
            ]
        )
        sess.flush()
        sess.add_all(
            [
                ReviewRound(
                    id="rr_1", label_set_id="ls_al", model_in_version="v1", model_out_version="v2", status="completed"
                ),
                ReviewRound(
                    id="rr_2", label_set_id="ls_al", model_in_version="v2", model_out_version="v3", status="completed"
                ),
                ReviewRound(
                    id="rr_3",
                    label_set_id="ls_al",
                    model_in_version="v1_empty",
                    model_out_version="v4_nobase",
                    status="completed",
                ),
                ReviewRound(
                    id="rr_4",
                    label_set_id="ls_al",
                    model_in_version="v1",
                    model_out_version="v5_nobase_em0",
                    status="completed",
                ),
            ]
        )
        sess.commit()

    kpis = get_dashboard_kpis(model_version="v3", store=temp_project_store)
    by_rid = {item.round_id: item for item in kpis.round_history}
    assert by_rid["rr_1"].delta_f1 == pytest.approx(-0.04)
    assert by_rid["rr_2"].delta_f1 == pytest.approx(0.05)
    assert by_rid["rr_3"].delta_f1 is None
    assert by_rid["rr_4"].delta_f1 is None

    cmp_12 = compare_models(left_version="v1", right_version="v2", store=temp_project_store)
    assert cmp_12.metric_deltas == {"f1": pytest.approx(-0.04)}

    cmp_23 = compare_models(left_version="v2", right_version="v3", store=temp_project_store)
    assert cmp_23.metric_deltas["f1"] == pytest.approx(0.05)

    cmp_empty = compare_models(left_version="v1_empty", right_version="v4_nobase", store=temp_project_store)
    assert cmp_empty.metric_deltas == {}

    cmp_em0 = compare_models(left_version="v1", right_version="v5_nobase_em0", store=temp_project_store)
    assert cmp_em0.metric_deltas == {}


def test_holdout_uppercase_uids_preserve_sampling_band_and_single_src_kish_n(temp_project_store: ProjectStore) -> None:
    """Verify #8: uppercase holdout UIDs resolve their sampling stratum 0..3 and single_src is passed to Kish n_eff."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_ho (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_ho VALUES ('CUST_001', 'Ada'), ('CUST_002', 'Ada'), ('CUST_003', 'Bob'), ('CUST_004', 'Cara'), ('CUST_005', 'Dan'), ('CUST_006', 'Dan'), ('CUST_007', 'Dan');"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "name": "Uppercase Holdout",
            "link_mode": "dedupe_only",
            "sources": [{"name": "ho", "unique_id_col": "unique_id"}],
        }
    )
    comp = {
        "output_column_name": "fn",
        "comparison_levels": [
            {"sql_condition": '"fn_l" IS NULL OR "fn_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"fn_l" = "fn_r"', "m_probability": 0.99, "u_probability": 0.01},
            {"sql_condition": "ELSE", "m_probability": 0.01, "u_probability": 0.99},
        ],
    }
    mv_settings = {
        "link_type": "dedupe_only",
        "unique_id_column_name": "unique_id",
        "probability_two_random_records_match": 0.5,
        "blocking_rules_to_generate_predictions": ['l."fn" = r."fn"'],
        "comparisons": [comp],
    }
    pb = {
        "ho:::cust_001:::ho:::cust_002": 0,
        "ho:::cust_003:::ho:::cust_004": 0,
        "ho:::cust_005:::ho:::cust_006": 3,
        "ho:::cust_005:::ho:::cust_007": 3,
    }
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version="v2",
                kind="retrain_round",
                blocking_hash="0" * 16,
                threshold_weight=0.0,
                applied=True,
                settings_json=mv_settings,
            )
        )
        sess.add(LabelSet(id="ls_ho_up", name="HoldoutUpper", kind="holdout"))
        sess.flush()
        sess.add(
            ReviewRound(
                id="rr_ho_up",
                label_set_id="ls_ho_up",
                model_in_version="v2",
                status="completed",
                record_ids_json=list(pb.keys()),
                metrics_delta_json={
                    "kind": "holdout_4band",
                    "cutpoints": [-4.0, 0.0, 4.0],
                    "N_h": [1000, 0, 0, 10],
                    "pair_band": pb,
                },
            )
        )
        sess.flush()
        sess.add_all(
            [
                Label(
                    label_set_id="ls_ho_up",
                    round_id="rr_ho_up",
                    uid_l="CUST_001",
                    src_l="default",
                    uid_r="CUST_002",
                    src_r="default",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_ho_up",
                    round_id="rr_ho_up",
                    uid_l="CUST_003",
                    src_l="default",
                    uid_r="CUST_004",
                    src_r="default",
                    clerical_match_score=0.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_ho_up",
                    round_id="rr_ho_up",
                    uid_l="ho:CUST_005",
                    src_l="default",
                    uid_r="ho:CUST_006",
                    src_r="default",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_ho_up",
                    round_id="rr_ho_up",
                    uid_l="CUST_005",
                    src_l="default",
                    uid_r="CUST_007",
                    src_r="default",
                    clerical_match_score=0.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
            ]
        )
        sess.commit()

    expected_f1 = 1010.0 / 1015.0
    kpis = get_dashboard_kpis(store=temp_project_store, evaluation_mode="holdout")
    assert kpis.evaluation_source == "holdout"
    assert kpis.f1 == pytest.approx(expected_f1, abs=1e-4)
    assert kpis.effective_sample_size == pytest.approx(2.04)

    rep = get_evaluation_report(store=temp_project_store, evaluation_mode="holdout")
    assert rep.holdout_metrics is not None
    assert rep.holdout_metrics.f1 == pytest.approx(expected_f1, abs=1e-4)
    assert rep.holdout_metrics.effective_sample_size == pytest.approx(2.04)


def test_clerical_kpis_curves_and_errors_prefer_unfloored_linker_over_floored_scored_pairs(
    temp_project_store: ProjectStore,
) -> None:
    """Verify #24: blocked clerical labels with match_weight < -4.0 use unfloored Linker instead of -999.0 floored scored_pairs."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_cler (unique_id VARCHAR, dept VARCHAR, fn VARCHAR, city VARCHAR); "
        "INSERT INTO src_cler VALUES "
        "('1', 'eng', 'Ada', 'London'), "
        "('2', 'eng', 'Alicia', 'London'), "
        "('3', 'eng', 'Bob', 'Paris'), "
        "('4', 'eng', 'Cara', 'Rome'), "
        "('5', 'eng', 'Dan', 'Berlin'), "
        "('6', 'eng', 'Dan', 'Berlin'); "
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('5', '6', 6.0);"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "cler", "unique_id_col": "unique_id"}],
        }
    )
    fn_comp = {
        "output_column_name": "fn",
        "comparison_levels": [
            {"sql_condition": '"fn_l" IS NULL OR "fn_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"fn_l" = "fn_r"', "m_probability": 0.9, "u_probability": 0.05},
            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.95},
        ],
    }
    city_comp = {
        "output_column_name": "city",
        "comparison_levels": [
            {"sql_condition": '"city_l" IS NULL OR "city_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"city_l" = "city_r"', "m_probability": 0.8, "u_probability": 0.2},
            {"sql_condition": "ELSE", "m_probability": 0.2, "u_probability": 0.8},
        ],
    }
    mv_settings = {
        "link_type": "dedupe_only",
        "unique_id_column_name": "unique_id",
        "probability_two_random_records_match": 0.05,
        "blocking_rules_to_generate_predictions": ['l."dept" = r."dept"'],
        "comparisons": [fn_comp, city_comp],
    }
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(LabelSet(id="ls_flr", name="ClericalFloor", kind="human"))
        sess.flush()
        sess.add(
            ModelVersion(
                version="v1",
                kind="labels",
                blocking_hash="0" * 16,
                threshold_weight=-6.0,
                label_set_id="ls_flr",
                applied=True,
                settings_json=mv_settings,
            )
        )
        sess.add_all(
            [
                Label(
                    id="lf_1",
                    label_set_id="ls_flr",
                    uid_l="1",
                    src_l="cler",
                    uid_r="2",
                    src_r="cler",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="manual",
                ),
                Label(
                    id="lf_2",
                    label_set_id="ls_flr",
                    uid_l="3",
                    src_l="cler",
                    uid_r="4",
                    src_r="cler",
                    clerical_match_score=0.0,
                    reviewer="u",
                    queue_source="manual",
                ),
                Label(
                    id="lf_3",
                    label_set_id="ls_flr",
                    uid_l="5",
                    src_l="cler",
                    uid_r="6",
                    src_r="cler",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="manual",
                ),
            ]
        )
        sess.commit()

    kpis = get_dashboard_kpis(store=temp_project_store, evaluation_mode="training")
    assert kpis.evaluation_source == "clerical_labels"
    assert kpis.recall == pytest.approx(1.0)
    assert kpis.precision == pytest.approx(1.0)
    assert kpis.f1 == pytest.approx(1.0)

    curves = get_dashboard_curves(store=temp_project_store, evaluation_mode="training")
    assert any(pt.x == pytest.approx(1.0) and pt.y == pytest.approx(1.0) for pt in curves.precision_recall)

    errs_at_neg6 = get_dashboard_errors(store=temp_project_store, evaluation_mode="training")
    assert errs_at_neg6.total_errors == 0

    with temp_project_store.get_sqlite_session() as sess:
        mv = sess.get(ModelVersion, "v1")
        assert mv is not None
        mv.threshold_weight = 0.0
        sess.commit()

    errs_at_zero = get_dashboard_errors(store=temp_project_store, evaluation_mode="training")
    assert errs_at_zero.total_errors == 1
    assert errs_at_zero.errors[0].error_type == "false_negative"
    assert -20.0 < errs_at_zero.errors[0].match_weight < -4.0


def test_query_benchmark_errors_null_placeholder_singletons_and_dedupe_only_scoping() -> None:
    """Verify #25-partB: NULL/placeholder truth rows act as singletons (retaining FPs) and dedupe_only scopes truth_cid per source."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE src_rec (unique_id VARCHAR, cluster VARCHAR); "
            "INSERT INTO src_rec VALUES ('1', 'c1'), ('2', 'c1'), ('3', NULL), ('4', 'unknown'), ('5', NULL); "
            "CREATE TABLE scored_single (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO scored_single VALUES ('1', '3', 5.0), ('3', '4', 4.5), ('3', '5', -2.0), ('1', '2', -2.0), ('3', '3', 9.0);"
        )
        errs_s, total_s = query_benchmark_errors(
            con, [("src_rec", "unique_id", "cluster")], threshold_w=0.0, scored_table="scored_single"
        )
        pw_m = compute_pairwise_truth_metrics(
            con, scored_table="scored_single", truth_table="src_rec", truth_col="cluster", threshold_weight=0.0
        )
        assert total_s == 3
        assert {(e.left_id, e.right_id, e.error_type) for e in errs_s} == {
            ("1", "3", "false_positive"),
            ("3", "4", "false_positive"),
            ("1", "2", "false_negative"),
        }
        assert pw_m["precision"] == pytest.approx(0.0)

        con.execute(
            "CREATE TABLE src_a (unique_id VARCHAR, cluster VARCHAR); "
            "INSERT INTO src_a VALUES ('1', 'c1'), ('2', 'c1'); "
            "CREATE TABLE src_b (unique_id VARCHAR, cluster VARCHAR); "
            "INSERT INTO src_b VALUES ('1', 'c1'), ('2', 'c2'); "
            "CREATE TABLE combined_gt (source_dataset VARCHAR, unique_id VARCHAR, cluster VARCHAR); "
            "INSERT INTO combined_gt VALUES ('src_a', '1', 'c1'), ('src_a', '2', 'c1'), ('src_b', '1', 'c1'), ('src_b', '2', 'c2'); "
            "CREATE TABLE scored_ms (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO scored_ms VALUES ('src_a', '1', 'src_a', '2', -2.0), ('src_a', '1', 'src_b', '1', -2.0), ('src_a', '2', 'src_b', '1', 5.0);"
        )
        dedupe_cfg: dict[str, Any] = {"link_mode": "dedupe_only", "sources": [{"name": "a"}, {"name": "b"}]}
        errs_ms, total_ms = query_benchmark_errors(
            con,
            [("src_a", "unique_id", "cluster"), ("src_b", "unique_id", "cluster")],
            threshold_w=0.0,
            scored_table="scored_ms",
            cfg=dedupe_cfg,
        )
        assert total_ms == 2
        assert {(e.src_l, e.left_id, e.src_r, e.right_id, e.error_type) for e in errs_ms} == {
            ("src_a", "1", "src_a", "2", "false_negative"),
            ("src_a", "2", "src_b", "1", "false_positive"),
        }

        errs_comb, total_comb = query_benchmark_errors(
            con, [("combined_gt", "unique_id", "cluster")], threshold_w=0.0, scored_table="scored_ms", cfg=dedupe_cfg
        )
        assert total_comb == 2
        assert {(e.src_l, e.left_id, e.src_r, e.right_id, e.error_type) for e in errs_comb} == {
            ("src_a", "1", "src_a", "2", "false_negative"),
            ("src_a", "2", "src_b", "1", "false_positive"),
        }
    finally:
        con.close()


def test_compute_ht_f1_ci95_degenerate_boundary_returns_none_when_incomplete_population() -> None:
    """Verify #27-partB: compute_ht_f1_ci95 returns None (not 0.0) when tp_hat==0 or err_hat==0 on incomplete strata."""
    perfect_sample = [
        {"band_id": 0, "clerical_match_score": 0.0, "match_weight": -5.0, "found_by_blocking_rules": True},
        {"band_id": 0, "clerical_match_score": 0.0, "match_weight": -6.0, "found_by_blocking_rules": True},
        {"band_id": 3, "clerical_match_score": 1.0, "match_weight": 5.0, "found_by_blocking_rules": True},
        {"band_id": 3, "clerical_match_score": 1.0, "match_weight": 6.0, "found_by_blocking_rules": True},
    ]
    assert compute_ht_f1_ci95_bounds(perfect_sample, [50000.0, 0.0, 0.0, 500.0], 0.0)[0] is None
    assert compute_ht_f1_ci95_bounds(perfect_sample, [2.0, 0.0, 0.0, 2.0], 0.0)[0] == 0.0

    zero_tp_sample = [
        {"band_id": 0, "clerical_match_score": 1.0, "match_weight": -5.0, "found_by_blocking_rules": True},
        {"band_id": 0, "clerical_match_score": 1.0, "match_weight": -6.0, "found_by_blocking_rules": True},
        {"band_id": 3, "clerical_match_score": 0.0, "match_weight": 5.0, "found_by_blocking_rules": True},
        {"band_id": 3, "clerical_match_score": 0.0, "match_weight": 6.0, "found_by_blocking_rules": True},
    ]
    assert compute_ht_f1_ci95_bounds(zero_tp_sample, [50000.0, 0.0, 0.0, 500.0], 0.0)[0] is None
    assert compute_ht_f1_ci95_bounds(zero_tp_sample, [2.0, 0.0, 0.0, 2.0], 0.0)[0] == 0.0


@st.composite
def _ht_sample_strategy(draw: st.DrawFn) -> tuple[list[dict[str, Any]], list[float]]:
    pops: list[float] = []
    rows: list[dict[str, Any]] = []
    for b in range(4):
        active = draw(st.booleans())
        if not active:
            pops.append(0.0)
            continue
        n_h = draw(st.integers(min_value=2, max_value=6))
        extra = draw(st.integers(min_value=0, max_value=500))
        pops.append(float(n_h + extra))
        for _ in range(n_h):
            rows.append(
                {
                    "band_id": b,
                    "clerical_match_score": draw(st.sampled_from([0.0, 1.0])),
                    "match_weight": draw(st.sampled_from([-5.0, 5.0])),
                    "found_by_blocking_rules": draw(st.booleans()),
                }
            )
    return rows, pops


@given(data=_ht_sample_strategy())
@settings(max_examples=capped_examples(80), deadline=None)
def test_property_compute_ht_f1_ci95_bounds_and_boundary_invariants(
    data: tuple[list[dict[str, Any]], list[float]],
) -> None:
    """Property (PR43-113): compute_ht_f1_ci95_bounds validates both hw ([0]) and WS/KG bounds ([1]) on every draw."""
    rows, pops = data
    hw, bounds = compute_ht_f1_ci95_bounds(rows, pops, 0.0)
    if hw is not None:
        assert math.isfinite(hw)
        assert 0.0 <= hw <= 1.0
        assert bounds is not None
        assert bounds[2] == pytest.approx(hw, abs=1e-4)
    if bounds is None:
        assert hw is None
        return
    lo, hi, bhw = bounds
    assert all(math.isfinite(v) for v in (lo, hi, bhw))
    assert 0.0 <= lo <= hi <= 1.0
    assert 0.0 <= bhw <= 1.0
    incomplete = any(pops[b] > sum(1 for r in rows if r["band_id"] == b) for b in range(len(pops)) if pops[b] > 0.0)
    has_tp = any(
        r["clerical_match_score"] >= 0.5 and r["found_by_blocking_rules"] and r["match_weight"] >= 0.0 for r in rows
    )
    has_err = any(
        (r["clerical_match_score"] >= 0.5) != (r["found_by_blocking_rules"] and r["match_weight"] >= 0.0) for r in rows
    )
    if incomplete and (not has_tp or not has_err):
        assert bhw > 0.0
        assert hi > lo


def test_dashboard_kpis_surfaces_bcubed_invalid_uids_as_422(temp_project_store: ProjectStore) -> None:
    """Verify dashboard KPIs surface BCUBED_INVALID_UIDS as an explicit RFC 9457 422 problem rather than swallowing it."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_baduid (unique_id VARCHAR, cluster VARCHAR); "
        "INSERT INTO src_baduid VALUES ('1', 'e1'), ('2', 'e1'); "
        "CREATE TABLE clusters_v1 (unique_id VARCHAR, cluster_id VARCHAR); "
        "INSERT INTO clusters_v1 VALUES ('1', 'c1'), ('1', 'c2'); "
        "CREATE VIEW clusters AS SELECT * FROM clusters_v1;"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "baduid", "truth_col": "cluster"}],
            "link_mode": "dedupe_only",
        }
    )
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version="v1",
                kind="em",
                blocking_hash="0" * 16,
                settings_json={"link_type": "dedupe_only"},
                applied=True,
                threshold_weight=0.0,
            )
        )
        sess.commit()

    with pytest.raises(FuseProblemError) as exc_info:
        get_dashboard_kpis(store=temp_project_store)

    assert exc_info.value.status_code == 422
    assert exc_info.value.code == "BCUBED_INVALID_UIDS"


def test_kg_fpc_shrinkage_near_census_and_ws_zero_fp_precision_ci() -> None:
    """Verify W3-S2-03 uncapped FPC near census, W3-S2-04 zero-FP Precision CI, and W3-S2-05 non-finite/huge-pop guards."""
    # W3-S2-03: n_0=999 out of N_0=1000 (500 TP, 499 FP) shrinks via FPC to width < 0.004 (uncapped by float(n_tot))
    near_census = [{"band_id": 0, "clerical_match_score": 1.0, "match_weight": 3.0}] * 500 + [
        {"band_id": 0, "clerical_match_score": 0.0, "match_weight": 3.0}
    ] * 499
    p_near, _ = compute_ht_precision_recall_ci95(near_census, [1000.0], 0.0)
    p_far, _ = compute_ht_precision_recall_ci95(near_census, [100_000.0], 0.0)
    assert p_near is not None
    assert p_far is not None
    assert (p_near[1] - p_near[0]) < 0.004
    assert (p_far[1] - p_far[0]) > 0.05

    # W3-S2-04: 20/20 TPs sampled from N_0=100 produces valid Wendell-Schmee 95% lower bound instead of None
    zero_fp_20 = [{"band_id": 0, "clerical_match_score": 1.0, "match_weight": 4.0}] * 20
    p_zfp, _ = compute_ht_precision_recall_ci95(zero_fp_20, [100.0], 0.0)
    assert p_zfp is not None
    assert 0.80 < p_zfp[0] < 0.90
    assert p_zfp[1] == 1.0
    assert p_zfp[2] == pytest.approx((1.0 - p_zfp[0]) / 2.0, abs=1e-4)

    # Complete error band + incomplete zero-FP TP band -> has_inc_fp=False -> hi == round(p_hat, 4) < 1.0
    comp_fp_inc_tp = [
        {"band_id": 0, "clerical_match_score": 1.0, "match_weight": 2.0},
        {"band_id": 0, "clerical_match_score": 0.0, "match_weight": 2.0},
    ] + [{"band_id": 1, "clerical_match_score": 1.0, "match_weight": 5.0}] * 20
    p_comp_err, _ = compute_ht_precision_recall_ci95(comp_fp_inc_tp, [2.0, 200.0], 0.0)
    assert p_comp_err is not None
    assert 0.80 < p_comp_err[0] < p_comp_err[1] < 1.0
    assert p_comp_err[1] == pytest.approx(201.0 / 202.0, abs=1e-4)

    # W3-S2-05: exact hypergeometric > 10M population, exact (TP - D)/TP lower bound (PR43-15 alpha=0.025), and non-finite guards
    p_huge, _ = compute_ht_precision_recall_ci95(zero_fp_20, [20_000_000.0], 0.0)
    assert p_huge is not None
    exp_ws_huge_025 = ds_mod._wendell_schmee_zero_hit_upper_95(20_000_000.0, 20, alpha=0.025)
    exp_ws_huge = ds_mod._ws_hypergeom_upper_95(20_000_000, 20)
    assert p_huge[0] == pytest.approx(round((20_000_000.0 - exp_ws_huge_025) / 20_000_000.0, 4))
    assert ds_mod._wendell_schmee_zero_hit_upper_95(20_000_000.0, 20) == pytest.approx(exp_ws_huge)
    assert ds_mod._wendell_schmee_zero_hit_upper_95(100.0, 0) == 0.0
    assert ds_mod._wendell_schmee_zero_hit_upper_95(20.0, 20) == 0.0
    assert ds_mod._wendell_schmee_zero_hit_upper_95(10_000_000.0, 20) == ds_mod._ws_hypergeom_upper_95(10_000_000, 20)
    assert compute_ht_precision_recall_ci95(zero_fp_20, [float("nan")], 0.0) == (None, None)
    assert compute_ht_precision_recall_ci95(zero_fp_20, [float("inf")], 0.0) == (None, None)


def test_dashboard_stats_betainc_ws_and_kg_domain_boundaries() -> None:
    """Verify domain guards and exact boundary behavior for _betainc, Wendell-Schmee, and Korn-Graubard helpers."""
    assert ds_mod._betainc(float("nan"), 1.0, 1.0) == 0.0
    assert ds_mod._betainc(True, 1.0, 1.0) == 0.0
    assert ds_mod._betainc(0.0, 1.0, 1.0) == 0.0
    assert ds_mod._betainc(1.0, 1.0, 1.0) == 1.0
    assert ds_mod._betainc(0.5, 0.0, 1.0) == 1.0
    assert ds_mod._betainc(0.5, 1.0, 0.0) == 0.0
    assert ds_mod._betainc(5e-324, 1e160, 1e160) == 0.0
    assert ds_mod._betainc(0.75, 1e160, 1e160) == 1.0
    assert ds_mod._beta_ppf(0.025, 1e160, 1e160) == pytest.approx(0.5)
    assert ds_mod._betainc(5e-324, 5e-324, 1e305) == 1.0
    assert ds_mod._betainc(0.4, 1e308, 1e308) == 0.0
    assert ds_mod._betainc(0.6, 1e308, 1e308) == 1.0
    kg_df1 = ds_mod._korn_graubard_ci95(0.5, 0.05, 2, 1)
    assert kg_df1 is not None
    assert 0.0 <= kg_df1[0] < 0.5 < kg_df1[1] <= 1.0
    assert ds_mod._korn_graubard_ci95(0.5, 0.0, 2, 1) is None
    assert ds_mod._korn_graubard_ci95(0.5, 0.05, 0, 1) is None
    assert ds_mod._korn_graubard_ci95(0.0, 0.05, 2, 1) is None
    assert ds_mod._korn_graubard_ci95(1.0, 0.05, 2, 1) is None
    assert ds_mod._beta_step(0.5, 1.0, 1.0) == 1.0
    assert ds_mod._wendell_schmee_zero_hit_upper_95(100.5, 10) == pytest.approx(
        min(100.5 - 10, math.log(0.05) / math.log1p(-10 / 100.5))
    )
    assert ds_mod._ht_zero_hit_fp_upper({0: 10.0}, {0: [10, 5, 0, 0]}) == 0.0
    assert ds_mod._ht_zero_hit_fp_upper({0: 20.0}, {0: [10, 0, 0, 10]}) == 0.0
    assert ds_mod._ht_zero_hit_fp_upper({0: 20.0}, {0: [10, 5, 1, 0]}) == 0.0
    assert ds_mod._ht_zero_hit_fp_upper({0: 20.0}, {0: [10, 5, 0, 0]}) > 0.0
    assert ds_mod._has_incomplete_count({0: 10.0}, {0: [10, 5, 5, 0]}, 2) is False
    assert ds_mod._has_incomplete_count({0: 20.0}, {0: [10, 5, 0, 0]}, 2) is False
    assert ds_mod._has_incomplete_count({0: 20.0}, {0: [10, 5, 1, 0]}, 2) is True
    assert (
        compute_ht_precision_recall_ci95(
            [{"band_id": 0, "clerical_match_score": 1.0, "match_weight": -3.0}], [10.0], 0.0
        )[0]
        is None
    )
    assert compute_ht_precision_recall_ci95(
        [{"band_id": 0, "clerical_match_score": 1.0, "match_weight": -3.0}], [1.0], 0.0
    )[0] == (0.0, 0.0, 0.0)
    ci_hw = build_ci95_from_prefix({"ci_95_lower": 0.6, "ci_95_upper": 0.8}, "ci_95")
    assert ci_hw is not None
    assert ci_hw.half_width == pytest.approx(0.1)


def test_dashboard_stats_public_helpers_bool_and_nonfinite_guards() -> None:
    """Verify public dashboard_stats helpers reject bool/NaN/Inf cleanly and attach holdout CIs."""
    assert finite_metric(True) is None
    assert finite_metric(float("nan")) is None
    assert finite_metric(float("inf")) is None
    assert finite_metric(1.5) == 1.0
    assert safe_float(None, default=0.25) == 0.25
    assert safe_float("bad", default=0.25) == 0.25
    assert fbeta(0.0, 0.0, 1.0) == 0.0
    assert build_ci95_from_prefix(None, "ci_95") is None
    assert build_ci95_from_prefix({"ci_95_lower": True, "ci_95_upper": 0.9}, "ci_95") is None
    assert build_ci95(0.8, None, None) is None
    ci_fb = build_ci95(0.8, 0.1, None)
    assert ci_fb is not None
    assert (ci_fb.lower, ci_fb.upper) == (0.7, 0.9)
    assert extract_holdout_bounds_and_cis({"f1_manski_lower": 0.5}, False, 2) == (None, None, None, None)
    assert extract_holdout_bounds_and_cis({"f1_manski_lower": 0.5, "f1_manski_upper": float("nan")}, True, 2)[:2] == (
        None,
        None,
    )
    assert resolve_opt_threshold({"optimal_threshold_weight": True}, 1.5, False) == (None, None)
    assert resolve_opt_threshold({"optimal_threshold_weight": 0.0}, 1.5, True) == (0.0, 0.5)

    metrics: dict[str, float] = {}
    rows = [{"band_id": 0, "clerical_match_score": 1.0, "match_weight": 4.0}] * 10
    uns = [{"band_id": 0, "match_weight": 4.0}]
    attach_holdout_intervals(
        metrics,
        rows,
        uns,
        [50.0],
        0.0,
        has_recs=True,
        n_unsure=2,
        expected_unsure_by_band={0: 2},
        stratified_bands=False,
    )
    assert 0.0 < metrics["precision_ci_95_lower"] < 1.0
    assert metrics["precision_ci_95_upper"] == 1.0
    assert 0.0 <= metrics["f1_manski_lower"] <= metrics["f1_manski_upper"] <= 1.0


@given(
    tp_cnt=st.integers(min_value=2, max_value=15),
    fp_cnt=st.integers(min_value=0, max_value=15),
    fn_cnt=st.integers(min_value=0, max_value=10),
    extra_near=st.integers(min_value=1, max_value=5),
    extra_far=st.integers(min_value=50, max_value=500),
)
@settings(max_examples=capped_examples(40), deadline=None)
def test_property_ht_precision_recall_ci95_bounds_fpc_and_zero_fp(
    tp_cnt: int, fp_cnt: int, fn_cnt: int, extra_near: int, extra_far: int
) -> None:
    """Property (W3-S3-06): Precision/Recall CIs bracket est in [0, 1], shrink under FPC as n_h -> N_h, and stay non-None when fp_hat == 0."""
    rows = (
        [{"band_id": 0, "clerical_match_score": 1.0, "match_weight": 3.0, "found_by_blocking_rules": True}] * tp_cnt
        + [{"band_id": 0, "clerical_match_score": 0.0, "match_weight": 3.0, "found_by_blocking_rules": True}] * fp_cnt
        + [{"band_id": 0, "clerical_match_score": 1.0, "match_weight": -3.0, "found_by_blocking_rules": True}] * fn_cnt
    )
    n_h = len(rows)
    p_est = round(tp_cnt / (tp_cnt + fp_cnt), 4)
    r_est = round(tp_cnt / (tp_cnt + fn_cnt), 4)
    p_near, r_near = compute_ht_precision_recall_ci95(rows, [float(n_h + extra_near)], 0.0)
    p_far, _ = compute_ht_precision_recall_ci95(rows, [float(n_h + extra_far)], 0.0)

    if fp_cnt == 0:
        assert p_far is not None
        assert 0.0 <= p_far[0] < 1.0
        assert p_far[1] == 1.0
    if p_near is not None:
        assert 0.0 <= p_near[0] <= p_est + 1e-4
        assert p_est - 1e-4 <= p_near[1] <= 1.0
    if r_near is not None:
        assert 0.0 <= r_near[0] <= r_est + 1e-4
        assert r_est - 1e-4 <= r_near[1] <= 1.0
    if fp_cnt > 0 and p_near is not None and p_far is not None:
        assert (p_near[1] - p_near[0]) <= (p_far[1] - p_far[0]) + 1e-4


@given(
    log_a=st.floats(min_value=-3.0, max_value=12.0, allow_nan=False, allow_infinity=False),
    log_b=st.floats(min_value=-3.0, max_value=12.0, allow_nan=False, allow_infinity=False),
    x1=st.floats(min_value=1e-6, max_value=0.999998, allow_nan=False, allow_infinity=False),
    dx=st.floats(min_value=1e-7, max_value=0.5, allow_nan=False, allow_infinity=False),
    q=st.floats(min_value=0.01, max_value=0.99, allow_nan=False, allow_infinity=False),
    p=st.floats(min_value=0.02, max_value=0.98, allow_nan=False, allow_infinity=False),
    log_neff=st.floats(min_value=-1.0, max_value=12.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=capped_examples(50), deadline=None)
def test_betainc_ppf_and_korn_graubard_hypothesis_invariants(
    log_a: float, log_b: float, x1: float, dx: float, q: float, p: float, log_neff: float
) -> None:
    """Wave 2 Hypothesis: _betainc is monotone up to 1e12, _beta_ppf round-trips cleanly, and _korn_graubard_ci95 brackets p."""
    a, b = 10.0**log_a, 10.0**log_b
    x2 = min(1.0 - 1e-9, x1 + dx)
    if x1 < x2:
        assert ds_mod._betainc(x1, a, b) <= ds_mod._betainc(x2, a, b) + 1e-12
    xq = ds_mod._beta_ppf(q, a, b)
    assert 0.0 <= xq <= 1.0
    if 1e-12 < xq < 1.0 - 1e-12:
        ulp_span = abs(ds_mod._betainc(math.nextafter(xq, 1.0), a, b) - ds_mod._betainc(math.nextafter(xq, 0.0), a, b))
        assert abs(ds_mod._betainc(xq, a, b) - q) <= max(1e-6, 2.0 * ulp_span)

    n_eff = 10.0**log_neff
    var_val = (p * (1.0 - p)) / n_eff
    bounds = ds_mod._korn_graubard_ci95(p, var_val, 100, 2)
    assert bounds is not None
    assert 0.0 <= bounds[0] <= p + 1e-12
    assert p - 1e-12 <= bounds[1] <= 1.0


def test_betainc_large_neff_census_df_and_nh1_guards() -> None:
    """Verify #35 #5 and #11: a=b=5e11 monotonicity, census stratum excluded from KG df, and n_h==1 variance guard."""
    import fused_engine.api.routers.dashboard_stats.survey_ci as sci

    vals = [ds_mod._betainc(x, 5e11, 5e11) for x in (0.5 - 1e-6, 0.5, 0.5 + 1e-6)]
    assert vals[0] < vals[1] < vals[2]
    assert vals[1] == pytest.approx(0.5, abs=1e-9)
    assert ds_mod._beta_ppf(0.975, 5e11, 5e11) > 0.5

    # Asymmetric extreme b=1e12 / a=1e12 / b>=1e31: O(1)-scaled even-contracted CF + log_gamma_ratio
    assert ds_mod._betainc(9.123202193706406e-12, 7.498942093324558, 1e12) == pytest.approx(
        0.750187908839039, abs=1e-12
    )
    xq_asym = ds_mod._beta_ppf(0.75, 7.498942093324558, 1e12)
    assert abs(ds_mod._betainc(xq_asym, 7.498942093324558, 1e12) - 0.75) < 1e-11
    assert ds_mod._betainc(1.0 - 9.1232e-12, 1e12, 7.5) == pytest.approx(0.249938671185728, abs=1e-12)
    assert ds_mod._betainc(1.2e-30, 10.0, 1e31) == pytest.approx(0.757607838329488, abs=1e-12)
    assert ds_mod._betainc(5.1e-34, 50.0, 1e35) == pytest.approx(0.574394859516860, abs=1e-12)
    assert ds_mod._betainc(1.2e-304, 10.0, 1e305) == pytest.approx(0.757607838329488, abs=1e-12)

    p_est = 0.5 - 0.5e-11
    var_val = (p_est * (1.0 - p_est)) / 1e11
    kg = ds_mod._korn_graubard_ci95(p_est, var_val, 10**8, 4)
    assert kg is not None
    assert kg[0] < p_est < kg[1]
    assert (kg[1] - p_est) == pytest.approx(p_est - kg[0], rel=1e-4)

    # Census stratum (N=1000, n=1000) must not inflate df for a tiny n=2 incomplete stratum
    assert sci.ht_linearized_precision_variance({0: 10.0}, {0: [1, 1, 0, 0]}, 10.0, 0.0) == 0.0
    assert sci.ht_linearized_recall_variance({0: 10.0}, {0: [1, 1, 0, 0]}, 10.0, 0.0) == 0.0
    assert sci.ht_linearized_f1_variance({0: 10.0}, {0: [1, 1, 0]}, 10.0, 0.0, 20.0) == 0.0

    # Zero-FP all-TP incomplete single stratum returns valid F1 CI lower bound (not None)
    tp_only = [{"band_id": 0, "clerical_match_score": 1.0, "match_weight": 3.0}] * 10
    hw_f1, b_f1 = compute_ht_f1_ci95_bounds(tp_only, [400.0], 0.0)
    assert hw_f1 is None
    assert b_f1 is not None
    assert 0.5 < b_f1[0] < 0.9
    assert b_f1[1] == 1.0


@given(
    log_n=st.floats(min_value=0.35, max_value=12.0, allow_nan=False, allow_infinity=False),
    frac=st.floats(min_value=0.001, max_value=0.999, allow_nan=False, allow_infinity=False),
    frac_extra=st.floats(min_value=0.01, max_value=0.99, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=capped_examples(50), deadline=None)
def test_wendell_schmee_zero_hit_hypothesis_invariants(log_n: float, frac: float, frac_extra: float) -> None:
    """Wave 2 Hypothesis: Wendell-Schmee hypergeometric & continuous bounds are never anti-conservative and strictly monotone."""
    import fused_engine.api.routers.dashboard_stats.survey_ci as sci

    n_pop = max(2, round(10.0**log_n))
    n_h = max(1, min(n_pop - 1, round(n_pop * frac)))
    u = ds_mod._wendell_schmee_zero_hit_upper_95(float(n_pop), n_h)
    assert 0.0 <= u <= float(n_pop - n_h)
    u_next = math.ceil(u) + 1
    if u_next <= n_pop - n_h:
        assert sci._hypergeom_log_p0(n_pop, u_next, n_h) < math.log(0.05) + 1e-11
    assert ds_mod._wendell_schmee_zero_hit_upper_95(float(n_pop + max(1, n_pop // 10)), n_h) >= u - 1e-12
    if n_h + 1 < n_pop:
        assert ds_mod._wendell_schmee_zero_hit_upper_95(float(n_pop), n_h + 1) <= u + 1e-12
    assert ds_mod._wendell_schmee_zero_hit_upper_95(float(n_pop), n_pop) == 0.0

    # Non-integer population continuous bound never underestimates exact integer bound at floor(n_pop)
    n_non_int = float(n_pop) + frac_extra
    u_ni = ds_mod._wendell_schmee_zero_hit_upper_95(n_non_int, n_h)
    assert u_ni >= u - 1e-9
    assert u_ni <= n_non_int - n_h + 1e-9


def _weighted_manski_f1(
    dec_rows: list[dict[str, Any]], uns_rows: list[dict[str, Any]], assign: tuple[float, ...], weights: dict[int, float]
) -> float:
    tp = err = 0.0
    for r in dec_rows:
        w = weights[int(r["band_id"])]
        y_pos = float(r["clerical_match_score"]) >= 0.5
        p_pos = float(r["match_weight"]) >= 0.0
        tp += w if (y_pos and p_pos) else 0.0
        err += w if (y_pos != p_pos) else 0.0
    for r, y_u in zip(uns_rows, assign, strict=True):
        w = weights[int(r["band_id"])]
        y_pos = y_u >= 0.5
        p_pos = float(r["match_weight"]) >= 0.0
        tp += w if (y_pos and p_pos) else 0.0
        err += w if (y_pos != p_pos) else 0.0
    den = 2.0 * tp + err
    return (2.0 * tp / den) if den > 0.0 else 0.0


@given(
    n_bands=st.integers(min_value=2, max_value=4),
    band_pops=st.lists(st.integers(min_value=10, max_value=500), min_size=4, max_size=4),
    dec_specs=st.lists(st.tuples(st.integers(0, 3), st.booleans(), st.booleans()), min_size=4, max_size=12),
    uns_specs=st.lists(st.tuples(st.integers(0, 3), st.booleans()), min_size=1, max_size=6),
)
@settings(max_examples=capped_examples(40), deadline=None)
def test_manski_multi_stratum_exact_extremes_hypothesis(
    n_bands: int, band_pops: list[int], dec_specs: list[tuple[int, bool, bool]], uns_specs: list[tuple[int, bool]]
) -> None:
    """Wave 2 Hypothesis: multi-stratum Manski bounds exactly match min/max F1 across all 2^|unsure| binary realizations."""
    import itertools

    pops = [float(band_pops[b]) for b in range(n_bands)]
    dec_rows = [
        {"band_id": b % n_bands, "clerical_match_score": 1.0 if y else 0.0, "match_weight": 2.0 if p else -2.0}
        for b, y, p in dec_specs
    ] + [{"band_id": b, "clerical_match_score": 0.0, "match_weight": -2.0} for b in range(n_bands)]
    uns_rows = [{"band_id": b % n_bands, "match_weight": 2.0 if p else -2.0} for b, p in uns_specs]

    f1_lo, f1_hi = ds_mod.compute_ht_manski_f1_bounds(dec_rows, uns_rows, pops, 0.0)
    assert f1_lo is not None
    assert f1_hi is not None

    band_tot: dict[int, int] = {}
    for r in (*dec_rows, *uns_rows):
        bk = int(r["band_id"])
        band_tot[bk] = band_tot.get(bk, 0) + 1
    weights = {b: max(pops[b], float(n_t)) / float(n_t) for b, n_t in band_tot.items()}

    f1_vals = [
        _weighted_manski_f1(dec_rows, uns_rows, assign, weights)
        for assign in itertools.product((0.0, 1.0), repeat=len(uns_rows))
    ]
    assert f1_lo == pytest.approx(min(f1_vals), abs=1e-12)
    assert f1_hi == pytest.approx(max(f1_vals), abs=1e-12)


def test_precision_zero_fp_mc_coverage_boundary() -> None:
    """Commit-gate MC (R=300): fixed zero-FP Precision Wendell-Schmee CI achieves >=0.92 coverage at N=400, n=10, D=90."""
    import random

    pop = [{"band_id": 0, "clerical_match_score": 1.0 if i < 310 else 0.0, "match_weight": 4.0} for i in range(400)]
    true_prec = 310.0 / 400.0
    rng = random.Random(202605)
    covered = 0
    zero_fp_seen = 0
    for _ in range(300):
        samp = rng.sample(pop, 10)
        p_ci, _ = compute_ht_precision_recall_ci95(samp, [400.0], 0.0)
        assert p_ci is not None
        if all(r["clerical_match_score"] == 1.0 for r in samp):
            zero_fp_seen += 1
            assert p_ci[0] == pytest.approx(0.695, abs=1e-4)
        if p_ci[0] <= true_prec <= p_ci[1]:
            covered += 1
    assert zero_fp_seen >= 5
    assert (covered / 300.0) >= 0.92


def test_straddling_stratum_zero_fn_guards_recall_and_f1_ci95() -> None:
    """Verify incomplete strata straddling threshold_w (tp > 0, tn > 0, fn == 0) apply Wendell-Schmee to Recall & F1 CIs."""
    # Incomplete straddling band (N=20, n=10): 4 TP, 1 FP, 0 FN, 5 TN -> unseen FNs can hide among TNs
    straddling = (
        [{"band_id": 0, "clerical_match_score": 1.0, "match_weight": 1.5, "found_by_blocking_rules": True}] * 4
        + [{"band_id": 0, "clerical_match_score": 0.0, "match_weight": 1.5, "found_by_blocking_rules": True}] * 1
        + [{"band_id": 0, "clerical_match_score": 0.0, "match_weight": -1.5, "found_by_blocking_rules": True}] * 5
    )
    _, r_ci = compute_ht_precision_recall_ci95(straddling, [20.0], 0.0)
    assert r_ci is not None
    ws_fn = ds_mod._wendell_schmee_zero_hit_upper_95(20.0, 10, alpha=0.025)
    assert r_ci[0] == pytest.approx(round(8.0 / (8.0 + ws_fn), 4), abs=1e-4)
    assert r_ci[1] == 1.0

    # F1 CI must also incorporate ws_fn so its lower bound is strictly tighter/more conservative than ignoring unseen FNs
    _, f1_ci = compute_ht_f1_ci95_bounds(straddling, [20.0], 0.0)
    assert f1_ci is not None
    ws_f1_lo = round(16.0 / (16.0 + 2.0 + ws_fn), 4)
    assert f1_ci[0] <= ws_f1_lo + 1e-4
    assert 0.0 < f1_ci[0] < f1_ci[1] <= 1.0


def _ht_band_rows(band: int, tp: int, fp: int, fn: int, tn: int) -> list[dict[str, Any]]:
    return (
        [{"band_id": band, "clerical_match_score": 1.0, "match_weight": 2.0, "found_by_blocking_rules": True}] * tp
        + [{"band_id": band, "clerical_match_score": 0.0, "match_weight": 2.0, "found_by_blocking_rules": True}] * fp
        + [{"band_id": band, "clerical_match_score": 1.0, "match_weight": -2.0, "found_by_blocking_rules": True}] * fn
        + [{"band_id": band, "clerical_match_score": 0.0, "match_weight": -2.0, "found_by_blocking_rules": True}] * tn
    )


def test_ht_ci95_fp_split_and_census_df() -> None:
    """Verify FP split (tp_hat < d_h), fractional N_pop WS thresholds, and census-excluded df."""
    # 1. Zero-TN incomplete stratum (tp=10, fp=2, fn=0, tn=0): tn_h == 0 so Recall CI stays None
    no_tn = _ht_band_rows(0, 10, 2, 0, 0)
    p_ntn, r_ntn = compute_ht_precision_recall_ci95(no_tn, [50.0], 0.0)
    assert p_ntn is not None
    assert p_ntn[1] < 1.0
    assert r_ntn is None

    # 2. Zero-FP with tp_hat_h < d_h (N=200, n=10, tp=2, tn=8 -> tp_hat=40 < d_h~52 -> d_tp=40, d_tn=d_h-40 > 0)
    small_tp = _ht_band_rows(0, 2, 0, 0, 8)
    p_st, r_st = compute_ht_precision_recall_ci95(small_tp, [200.0], 0.0)
    hw_st, f1_st = compute_ht_f1_ci95_bounds(small_tp, [200.0], 0.0)
    assert p_st == (0.0, 1.0, 0.5)
    assert r_st is not None
    assert 0.3 < r_st[0] < 0.7
    assert r_st[1] == 1.0
    assert hw_st is None
    assert f1_st == (0.0, 1.0, 0.5)

    # 3. Fractional N_pop giving 0 < tp_hat - d_tp < 1 and 0 < e_zero < 1 (N=20.5, n=20, tp=1, tn=19)
    frac_rows = _ht_band_rows(0, 1, 0, 0, 19)
    p_fr, r_fr = compute_ht_precision_recall_ci95(frac_rows, [20.5], 0.0)
    hw_fr, f1_fr = compute_ht_f1_ci95_bounds(frac_rows, [20.5], 0.0)
    assert p_fr is not None
    assert p_fr[0] == pytest.approx(0.5122, abs=1e-4)
    assert p_fr[1] == 1.0
    assert r_fr is not None
    assert r_fr[0] == pytest.approx(0.6721, abs=1e-4)
    assert r_fr[1] == 1.0
    assert hw_fr is None
    assert f1_fr == (0.5122, 1.0, 0.2439)

    # 4. Census stratum (N=500, n=500) + tiny incomplete stratum (N=20, n=2): df must equal 1 (wide CI, not N=500)
    census_plus_tiny = _ht_band_rows(0, 250, 250, 0, 0) + _ht_band_rows(1, 1, 1, 0, 0)
    p_df1, _ = compute_ht_precision_recall_ci95(census_plus_tiny, [500.0, 20.0], 0.0)
    assert p_df1 == (0.2599, 0.7401, 0.2401)


def test_ht_ci95_mixed_errors_and_all_tn_strata() -> None:
    """Verify mixed FP+FN strata, complete vs all-TN strata, and ws_lo >= kg_lo boundary."""
    # 5. Two incomplete strata with both FP > 0 and FN > 0 in same stratum (Satterthwaite df + Korn-Graubard t_{n-1})
    mixed = _ht_band_rows(0, 2, 1, 1, 0) + _ht_band_rows(1, 1, 1, 1, 0)
    p_mix, r_mix = compute_ht_precision_recall_ci95(mixed, [20.0, 20.0], 0.0)
    hw_mix, f1_mix = compute_ht_f1_ci95_bounds(mixed, [20.0, 20.0], 0.0)
    assert p_mix == (0.0799, 0.9738, 0.447)
    assert r_mix == (0.0799, 0.9738, 0.447)
    assert hw_mix == 0.4009
    assert f1_mix == (0.1407, 0.9425, 0.4009)

    # 6. Complete multi-stratum (N_h == n_h) vs all-TN denom == 0
    all_tn = _ht_band_rows(0, 0, 0, 0, 4)
    assert compute_ht_precision_recall_ci95(all_tn, [20.0], 0.0) == (None, None)
    assert compute_ht_precision_recall_ci95(all_tn, [4.0], 0.0) == ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    assert compute_ht_f1_ci95_bounds(all_tn, [20.0], 0.0) == (None, None)
    assert compute_ht_f1_ci95_bounds(all_tn, [4.0], 0.0) == (0.0, (0.0, 0.0, 0.0))

    # 7. Straddling band (small e_zero) + high-variance FN band (ws_lo >= kg_lo -> returns kg_bounds with non-None hw)
    ws_ge_kg = _ht_band_rows(0, 5, 0, 0, 15) + _ht_band_rows(1, 2, 0, 2, 0)
    _, r_wge = compute_ht_precision_recall_ci95(ws_ge_kg, [20.5, 400.0], 0.0)
    assert r_wge == (0.0022, 0.9981, 0.498)

    # 8. All-TN incomplete stratum + complete TP/FN stratum: zero-FP skipped, zero-FN applies
    tn_plus_comp = _ht_band_rows(0, 0, 0, 0, 5) + _ht_band_rows(1, 2, 1, 1, 1)
    p_tc, r_tc = compute_ht_precision_recall_ci95(tn_plus_comp, [50.0, 5.0], 0.0)
    hw_tc, f1_tc = compute_ht_f1_ci95_bounds(tn_plus_comp, [50.0, 5.0], 0.0)
    assert p_tc is None
    assert r_tc == (0.0714, 0.6667, 0.2976)
    assert hw_tc is None
    assert f1_tc == (0.129, 0.6667, 0.2688)


def test_ht_ci95_non_divisible_and_incomplete_df_boundaries() -> None:
    """Verify non-divisible N=43, fractional has_ws, c[2]+c[3], and tn_h==1/0 boundaries."""
    a43 = _ht_band_rows(0, 1, 0, 1, 8) + _ht_band_rows(1, 5, 0, 0, 0)
    assert compute_ht_precision_recall_ci95(a43, [43.0, 5.0], 0.0) == ((0.5699, 1.0, 0.2151), (0.1598, 0.9829, 0.4115))
    assert compute_ht_f1_ci95_bounds(a43, [43.0, 5.0], 0.0) == (0.3306, (0.3325, 0.9937, 0.3306))

    a200 = _ht_band_rows(0, 2, 0, 0, 8) + _ht_band_rows(1, 5, 0, 0, 0)
    assert compute_ht_precision_recall_ci95(a200, [200.0, 5.0], 0.0)[0] == (0.1111, 1.0, 0.4445)
    assert compute_ht_f1_ci95_bounds(a200, [200.0, 5.0], 0.0) == (None, (0.084, 1.0, 0.458))

    b_rows = _ht_band_rows(0, 1, 0, 0, 19)
    assert compute_ht_precision_recall_ci95(b_rows, [20.2], 0.0) == ((0.802, 1.0, 0.099), (0.8347, 1.0, 0.0827))
    assert compute_ht_f1_ci95_bounds(b_rows, [20.2], 0.0) == (None, (0.802, 1.0, 0.099))

    cdf = _ht_band_rows(0, 2, 2, 1, 0) + _ht_band_rows(1, 1, 1, 0, 0)
    assert compute_ht_precision_recall_ci95(cdf, [20.0, 20.0], 0.0) == ((0.0, 1.0, 0.5), (0.2913, 0.997, 0.3528))
    assert compute_ht_f1_ci95_bounds(cdf, [20.0, 20.0], 0.0) == (0.5, (0.0, 1.0, 0.5))

    assert compute_ht_precision_recall_ci95(_ht_band_rows(0, 4, 0, 0, 1), [20.0], 0.0) == (
        (0.4375, 1.0, 0.2812),
        (0.8, 1.0, 0.1),
    )
    assert compute_ht_precision_recall_ci95(_ht_band_rows(0, 3, 1, 0, 0), [20.0], 0.0) == (
        (0.1797, 0.9949, 0.4076),
        None,
    )
    assert compute_ht_precision_recall_ci95(
        _ht_band_rows(0, 5, 5, 0, 0) + _ht_band_rows(1, 3, 2, 0, 0), [5.0, 200.0], 0.0
    )[0] == (0.055, 0.9863, 0.4656)


def test_dashboard_curves_cluster_cache_and_suspicious(temp_project_store: ProjectStore) -> None:
    """Verify ClusterModelSnapshot frozen/slots, cache key invalidation, and suspicious cluster sync."""
    from dataclasses import FrozenInstanceError
    from unittest.mock import patch

    import fused_engine.api.routers.dashboard_curves as dc_mod

    snap = dc_mod.ClusterModelSnapshot(version="v1", threshold_weight=0.0, metrics_json={})
    assert not hasattr(snap, "__dict__")
    with pytest.raises(FrozenInstanceError):
        snap.version = "v2"  # type: ignore[misc]

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE clusters_base (cluster_id VARCHAR, unique_id VARCHAR); "
        "INSERT INTO clusters_base VALUES ('c1', '1'), ('c1', '2'), ('c2', '3')"
    )
    con.execute("CREATE VIEW clusters_v1 AS SELECT * FROM clusters_base")

    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version="v1",
                kind="em",
                blocking_hash="0" * 16,
                threshold_weight=0.0,
                settings_json={},
                metrics_json={
                    "f1": 0.85,
                    "cluster_metrics": {
                        "suspicious_clusters": [
                            {"cluster_id": "c1", "size": 99},
                            {"cluster_id": "c2", "size": 5},
                            {"cluster_id": None},
                            "bad_entry",
                        ]
                    },
                },
                applied=True,
            )
        )
        sess.commit()

    with temp_project_store.get_sqlite_session() as sess:
        mv = sess.get(ModelVersion, "v1")
        assert mv is not None
        mv_snap = dc_mod.snapshot_model_for_cluster_cache(mv)

    res2 = dc_mod.resolve_cached_cluster_metrics(temp_project_store, con, "clusters_v1", mv_snap)
    assert res2["_cache"]["artifact"]["kind"] == "table"
    assert res2["_cache"]["artifact"]["rows"] == 3
    assert res2["suspicious_clusters"] == [{"cluster_id": "c1", "size": 2}]
    with temp_project_store.get_sqlite_session() as sess:
        mv_ref = sess.get(ModelVersion, "v1")
        assert mv_ref is not None
        assert mv_ref.metrics_json["f1"] == 0.85
        mv_snap_cached = dc_mod.snapshot_model_for_cluster_cache(mv_ref)

    with patch.object(
        dc_mod, "summarize_cluster_sizes", side_effect=AssertionError("should use cached cluster_metrics")
    ):
        cached_hit = dc_mod.resolve_cached_cluster_metrics(temp_project_store, con, "clusters_v1", mv_snap_cached)
        assert cached_hit["total_clusters"] == 2
        assert dc_mod.collect_cluster_kpis(con, {}, "v1", mv_snap_cached)[1] == 2


def test_dashboard_curves_view_chain_and_parquet_sigs(temp_project_store: ProjectStore, tmp_path: Any) -> None:
    """Verify _cluster_artifact_signature depth-3/4 view chains, read_parquet views, and empty table sig."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    import fused_engine.api.routers.dashboard_curves as dc_mod

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE clusters_base (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters_base VALUES ('c1', '1')"
    )
    con.execute("CREATE VIEW v_mid1 AS SELECT * FROM clusters_base")
    con.execute("CREATE VIEW v_mid2 AS SELECT * FROM v_mid1")
    con.execute("CREATE VIEW clusters_v1 AS SELECT * FROM v_mid2")
    sig_3 = dc_mod._cluster_artifact_signature(con, "clusters_v1")
    assert sig_3 is not None
    assert sig_3["kind"] == "table"
    assert sig_3["rows"] == 1

    con.execute(
        "CREATE VIEW v_mid3 AS SELECT * FROM v_mid2; CREATE OR REPLACE VIEW clusters_v1 AS SELECT * FROM v_mid3"
    )
    assert dc_mod._cluster_artifact_signature(con, "clusters_v1") is None

    pq_file = tmp_path / "clust.parquet"
    pq.write_table(pa.table({"cluster_id": ["c1"], "unique_id": ["1"]}), pq_file)
    con.execute(f"CREATE OR REPLACE VIEW clusters_v1 AS SELECT * FROM read_parquet('{pq_file.as_posix()}')")
    pq_sig = dc_mod._cluster_artifact_signature(con, "clusters_v1")
    assert pq_sig is not None
    assert pq_sig["kind"] == "parquet"
    assert pq_sig["rows"] == 1

    con.execute("CREATE OR REPLACE VIEW clusters_v1 AS SELECT 'c1' AS cluster_id, '1' AS unique_id")
    assert dc_mod._cluster_artifact_signature(con, "clusters_v1") is None
    con.execute("CREATE TABLE empty_tbl (cluster_id VARCHAR, unique_id VARCHAR)")
    empty_sig = dc_mod._table_artifact_sig(con, "empty_tbl")
    assert empty_sig is not None
    assert empty_sig["rows"] == 0


def test_dashboard_curves_kpis_histogram_dup_rate_and_fallbacks(temp_project_store: ProjectStore) -> None:
    """Verify cluster KPI defaults, histogram cap at 10, dup_rate XOR vs subtraction, and input row count fallbacks."""
    import fused_engine.api.routers.dashboard_curves as dc_mod

    empty_resp = dc_mod.build_cluster_metrics_response({})
    assert (
        empty_resp.total_clusters,
        empty_resp.singletons,
        empty_resp.multi_record_clusters,
        empty_resp.max_cluster_size,
    ) == (0, 0, 0, 0)
    assert empty_resp.min_maxst_confidence is None
    assert (
        empty_resp.density_summary.mean_density,
        empty_resp.density_summary.min_density,
        empty_resp.density_summary.max_density,
    ) == (1.0, 1.0, 1.0)

    bad_conf = dc_mod.build_cluster_metrics_response(
        {
            "min_maxst_confidence": "not-a-float",
            "density_summary": {"mean_density": "bad", "min_density": "bad", "max_density": "bad"},
        }
    )
    assert bad_conf.min_maxst_confidence == 0.0
    assert (
        bad_conf.density_summary.mean_density,
        bad_conf.density_summary.min_density,
        bad_conf.density_summary.max_density,
    ) == (1.0, 1.0, 1.0)

    con = temp_project_store.get_duckdb_connection()
    assert dc_mod.collect_cluster_kpis(con, {}) == (0, 0, 0.0, {})

    big_hist = {str(i): 1 for i in range(1, 13)}
    tot_r, cl_c, dup_r, dist = dc_mod.collect_cluster_kpis(
        con, {}, precomputed_cm={"total_clusters": 0, "size_histogram": big_hist}
    )
    assert (tot_r, cl_c, len(dist), dup_r) == (78, 0, 10, 1.0)

    con.execute(
        "CREATE TABLE clusters_v1 (cluster_id VARCHAR, unique_id VARCHAR); "
        "INSERT INTO clusters_v1 VALUES ('a', '1'), ('a', '2'), ('b', '3'), ('b', '4'); "
        "CREATE TABLE src_one (unique_id VARCHAR); INSERT INTO src_one VALUES ('1'), ('2'), ('3'); "
        "CREATE TABLE src_two (unique_id VARCHAR); INSERT INTO src_two VALUES ('4'), ('5')"
    )
    assert dc_mod.collect_cluster_kpis(con, {"one": "src_one"}, "v1")[2] == pytest.approx(0.5)

    values_12 = ", ".join(f"('c{sz}', '{sz}_{k}')" for sz in range(1, 13) for k in range(sz))
    con.execute(
        f"DROP TABLE clusters_v1; CREATE TABLE clusters_v1 (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters_v1 VALUES {values_12}"
    )
    assert len(dc_mod.collect_cluster_kpis(con, {}, "v1")[3]) == 10

    con.execute(
        "DROP TABLE clusters_v1; CREATE TABLE clusters_v1 (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters_v1 VALUES ('s1', '1')"
    )
    assert dc_mod.collect_cluster_kpis(con, {"one": "src_one"}, "v1")[:3] == (1, 1, 0.0)

    con.execute("DROP TABLE clusters_v1")
    assert dc_mod.collect_cluster_kpis(con, {"missing": "no_tbl", "one": "src_one", "two": "src_two"}) == (
        5,
        0,
        0.0,
        {},
    )

    con.execute("CREATE TABLE src_empty (unique_id VARCHAR)")
    assert dc_mod.collect_cluster_kpis(con, {"empty": "src_empty"}) == (0, 0, 0.0, {})


def test_dashboard_curves_nan_skip_holdout_vs_truth_and_pool_fallback(temp_project_store: ProjectStore) -> None:
    """Verify curves_from_truth_space_records NaN skip, holdout_curves vs truth deferral, explosion 422, and pool fallback."""
    from unittest.mock import patch

    import pyarrow as pa
    import pyarrow.parquet as pq

    import fused_engine.api.routers.dashboard_curves as dc_mod
    from fused_engine.api.routers.dashboard_holdout_context import HoldoutEvalContext

    nan_curves = dc_mod.curves_from_truth_space_records(
        [
            {
                "truth_threshold": float("nan"),
                "recall": 0.1,
                "precision": 0.1,
                "fp_rate": 0.1,
                "tp_rate": 0.1,
                "f1": 0.1,
            },
            {"truth_threshold": None, "recall": 0.2, "precision": 0.2, "fp_rate": 0.2, "tp_rate": 0.2, "f1": 0.2},
            {"truth_threshold": 1.5, "recall": 0.8, "precision": 0.9, "fp_rate": 0.05, "tp_rate": 0.8, "f1": 0.85},
        ]
    )
    assert len(nan_curves.precision_recall) == 1
    assert nan_curves.precision_recall[0].threshold == pytest.approx(1.5)

    assert dc_mod.holdout_curves(temp_project_store, None, None, "auto") is None
    empty_ho = dc_mod.holdout_curves(temp_project_store, None, None, "holdout")
    assert empty_ho is not None
    assert empty_ho.precision_recall == []

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_p (unique_id VARCHAR, cluster VARCHAR); INSERT INTO src_p VALUES ('1', 'c1'), ('2', 'c1')"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "p", "unique_id_col": "unique_id", "truth_col": "cluster"}],
        }
    )
    pool_dir = temp_project_store.pairs_dir / "h_pool" / "pool"
    pool_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "unique_id_l": ["1"],
                "unique_id_r": ["2"],
                "source_dataset_l": ["src_p"],
                "source_dataset_r": ["src_p"],
                "match_weight": [3.0],
            }
        ),
        pool_dir / "review_pool_v1.parquet",
    )

    ho_ctx = HoldoutEvalContext(
        round_id="rr_1",
        label_set_id="ls_1",
        rows=[("1", "2", 1.0, "p", "p")],
        unsure_rows=[],
        cutpoints=[-4.0, 0.0, 4.0],
        band_populations=[10, 0, 0, 0],
        pair_band_ci={"p:::1:::p:::2": 0},
        response_rate=1.0,
        n_unsure=0,
        stale=False,
        stale_reason=None,
    )
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(LabelSet(id="ls_pool", name="Pool", kind="human"))
        sess.flush()
        sess.add(
            Label(
                label_set_id="ls_pool",
                uid_l="1",
                src_l="src_p",
                uid_r="2",
                src_r="src_p",
                clerical_match_score=1.0,
                reviewer="u",
                queue_source="random",
            )
        )
        sess.commit()

        with patch("fused_engine.api.routers.dashboard_curves.score_clerical_labels_unfloored", return_value=None):
            pool_curves = dc_mod.training_label_curves(temp_project_store, sess, None, None, "ls_pool")
        assert pool_curves is not None
        assert len(pool_curves.precision_recall) >= 1

    scored_dir = temp_project_store.pairs_dir / "h_pool" / "scored" / "v1"
    scored_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [3.0]}), scored_dir / "s.parquet"
    )
    assert dc_mod.holdout_curves(temp_project_store, None, ho_ctx, "auto") is None

    with patch(
        "fused_engine.api.routers.dashboard_curves.compute_pairwise_truth_space",
        side_effect=ValueError("TRUTH_CLUSTER_EXPLOSION too big"),
    ):
        with pytest.raises(FuseProblemError) as exc_exp:
            dc_mod.truth_curves_fallback(temp_project_store, None)
        assert exc_exp.value.code == "TRUTH_CLUSTER_EXPLOSION"

    with patch(
        "fused_engine.api.routers.dashboard_curves.compute_pairwise_truth_space", side_effect=RuntimeError("unexpected")
    ):
        assert dc_mod.truth_curves_fallback(temp_project_store, None) is None


def test_dashboard_curves_artifact_sigs_and_view_fallbacks(temp_project_store: ProjectStore, tmp_path: Any) -> None:
    """Kill surviving mutants in parquet/table/view artifact signature inspection."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    import fused_engine.api.routers.dashboard_curves as dc_mod

    assert dc_mod._parquet_artifact_sig(tmp_path / "missing.parquet") is None
    bad_pq = tmp_path / "bad.parquet"
    bad_pq.write_bytes(b"not-parquet")
    assert dc_mod._parquet_artifact_sig(bad_pq) is None

    con = temp_project_store.get_duckdb_connection()
    assert dc_mod._table_artifact_sig(con, "missing_tbl") is None

    class _FakeCursor:
        def __init__(self, *, count_row: tuple[int | None] | None, view_sql: str | None = None) -> None:
            self._count_row = count_row
            self._view_sql = view_sql

        def execute(self, sql: str, _params: Any = None) -> _FakeCursor:
            self._last = sql
            return self

        def fetchone(self) -> tuple[Any, ...] | None:
            if "duckdb_views()" in self._last:
                return (self._view_sql,) if self._view_sql else None
            if "duckdb_tables()" in self._last:
                return (7,)
            return self._count_row

    class _ErrCursor:
        def execute(self, _sql: str, _params: Any = None) -> Any:
            raise RuntimeError("db error")

    assert dc_mod._table_artifact_sig(_ErrCursor(), "t") is None
    fake_none_cnt = dc_mod._table_artifact_sig(_FakeCursor(count_row=None), "t")
    assert fake_none_cnt is not None
    assert fake_none_cnt["rows"] == 0
    assert (
        dc_mod._cluster_artifact_signature(_FakeCursor(count_row=(0,), view_sql="SELECT * FROM v_self"), "v_self")
        is None
    )

    pq_file = tmp_path / "rp_list.parquet"
    pq.write_table(pa.table({"cluster_id": ["c1"], "unique_id": ["1"]}), pq_file)
    con.execute(
        "CREATE TABLE read_parquet (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO read_parquet VALUES ('c1', '1')"
    )
    con.execute(f"CREATE VIEW clusters_v1 AS SELECT * FROM read_parquet(['{pq_file.as_posix()}'])")
    assert dc_mod._cluster_artifact_signature(con, "clusters_v1") is None


def test_dashboard_curves_cache_validation_and_retry(temp_project_store: ProjectStore) -> None:
    """Kill surviving mutants in cluster cache validation and @retriable_uow persistence."""
    import sqlite3
    from unittest.mock import patch

    from sqlalchemy.exc import OperationalError

    import fused_engine.api.routers.dashboard_curves as dc_mod

    con = temp_project_store.get_duckdb_connection()
    ck = {"version": "v1"}
    base_cm: dict[str, Any] = {
        "_cache": ck,
        "total_clusters": 1,
        "singletons": 1,
        "multi_record_clusters": 0,
        "max_cluster_size": 1,
        "size_histogram": {"1": 1},
    }
    assert not dc_mod._is_valid_cached_cluster_metrics({**base_cm, "size_histogram": []}, ck)
    missing_req = dict(base_cm)
    missing_req.pop("total_clusters")
    assert not dc_mod._is_valid_cached_cluster_metrics(missing_req, ck)

    con.execute("CREATE VIEW inline_v AS SELECT 'c1' AS cluster_id, '1' AS unique_id")
    snap = dc_mod.ClusterModelSnapshot(version="v1", threshold_weight=0.0, metrics_json={})
    res_nocache = dc_mod.resolve_cached_cluster_metrics(temp_project_store, con, "inline_v", snap)
    assert "_cache" not in res_nocache

    with temp_project_store.get_sqlite_session() as sess:
        sess.add(ModelVersion(version="v1", kind="em", blocking_hash="0" * 16, settings_json={}, applied=True))
        sess.commit()
    dc_mod._persist_cluster_metrics_cache(temp_project_store, "missing_mv", {"total_clusters": 1})

    orig_uow = temp_project_store.uow
    calls = 0

    def _flaky_uow() -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OperationalError("stmt", {}, sqlite3.OperationalError("database is locked"))
        return orig_uow()

    with patch.object(temp_project_store, "uow", side_effect=_flaky_uow):
        dc_mod._persist_cluster_metrics_cache(temp_project_store, "v1", {"total_clusters": 2})
    assert calls == 2


def test_dashboard_curves_density_defaults_kpis_and_dup_rate_boundaries(temp_project_store: ProjectStore) -> None:
    """Kill defaults, summary fallback, and boundary mutants in build_cluster_metrics_response and collect_cluster_kpis."""
    import fused_engine.api.routers.dashboard_curves as dc_mod

    d_resp = dc_mod.build_cluster_metrics_response({"density_summary": {}})
    assert (
        d_resp.density_summary.mean_density,
        d_resp.density_summary.min_density,
        d_resp.density_summary.max_density,
    ) == (1.0, 1.0, 1.0)
    assert dc_mod._kpis_from_cluster_summary({"size_histogram": {"2": 1}}) == (2, 0, {"2": 1})

    con = temp_project_store.get_duckdb_connection()
    assert dc_mod.collect_cluster_kpis(con, {}, precomputed_cm={"total_clusters": 0, "size_histogram": {"1": 1}}) == (
        1,
        0,
        1.0,
        {"1": 1},
    )
    assert dc_mod.collect_cluster_kpis(con, {}, precomputed_cm={"total_clusters": 3, "size_histogram": {"1": 2}}) == (
        2,
        3,
        0.0,
        {"1": 2},
    )

    class _NullCntCon:
        def execute(self, _sql: str) -> _NullCntCon:
            return self

        def fetchone(self) -> tuple[None]:
            return (None,)

    assert dc_mod.collect_cluster_kpis(_NullCntCon(), {"a": "tbl_a"}) == (0, 0, 0.0, {})


def test_dashboard_curves_holdout_truth_and_threshold_mutants(temp_project_store: ProjectStore) -> None:
    """Kill comparison, boolean, threshold fallback, and error-propagation mutants in holdout_curves and truth_curves_fallback."""
    from unittest.mock import patch

    import pyarrow as pa
    import pyarrow.parquet as pq
    from fastapi import HTTPException

    import fused_engine.api.routers.dashboard_curves as dc_mod
    from fused_engine.api.routers.dashboard_holdout_context import HoldoutEvalContext

    assert dc_mod.holdout_curves(temp_project_store, None, None, "training") is None
    ho_mode = "".join(["hold", "out"])
    empty_ho = dc_mod.holdout_curves(temp_project_store, None, None, ho_mode)
    assert empty_ho is not None
    assert empty_ho.precision_recall == []

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_p (unique_id VARCHAR, first_name VARCHAR, cluster VARCHAR); INSERT INTO src_p VALUES ('1', 'Ada', 'c1'), ('2', 'Ada', 'c1')"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "p", "unique_id_col": "unique_id", "truth_col": "cluster"}],
        }
    )
    assert dc_mod.truth_curves_fallback(temp_project_store, None) is None

    with (
        patch(
            "fused_engine.api.routers.dashboard_curves.mount_scored_table",
            side_effect=HTTPException(status_code=400, detail="bad"),
        ),
        pytest.raises(HTTPException),
    ):
        dc_mod.truth_curves_fallback(temp_project_store, None)

    scored_dir = temp_project_store.pairs_dir / "h_ho" / "scored" / "v1"
    scored_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [3.0]}), scored_dir / "s.parquet"
    )

    ho_ctx = HoldoutEvalContext(
        round_id="rr_1",
        label_set_id="ls_1",
        rows=[("1", "2", 1.0, "p", "p")],
        unsure_rows=[],
        cutpoints=[-4.0, 0.0, 4.0],
        band_populations=[10, 0, 0, 0],
        pair_band_ci={"p:::1:::p:::2": 0},
        response_rate=1.0,
        n_unsure=0,
        stale=False,
        stale_reason=None,
    )
    mv_v1 = ModelVersion(version="v1", kind="em", blocking_hash="0" * 16, threshold_weight=2.5, settings_json={})
    mv_v2 = ModelVersion(version="v2", kind="em", blocking_hash="0" * 16, threshold_weight=1.0, settings_json={})

    assert dc_mod.holdout_curves(temp_project_store, mv_v1, ho_ctx, "training") is None
    assert dc_mod.holdout_curves(temp_project_store, mv_v2, ho_ctx, "auto") is not None

    from fused_engine.api.routers.dashboard_holdout import compute_holdout_evaluation

    with patch(
        "fused_engine.api.routers.dashboard_curves.compute_holdout_evaluation", wraps=compute_holdout_evaluation
    ) as spy_ho:
        assert dc_mod.holdout_curves(temp_project_store, None, ho_ctx, ho_mode) is not None
        assert spy_ho.call_args.kwargs["threshold_w"] == 0.0
        assert dc_mod.holdout_curves(temp_project_store, mv_v1, ho_ctx, ho_mode) is not None
        assert spy_ho.call_args.kwargs["threshold_w"] == 2.5

    with (
        patch(
            "fused_engine.api.routers.dashboard_curves.compute_holdout_evaluation", side_effect=ValueError("unhandled")
        ),
        pytest.raises(ValueError, match="unhandled"),
    ):
        dc_mod._run_holdout_eval_or_422(con, temp_project_store, mv_v1, temp_project_store.read_config(), ho_ctx, 0.0)


def test_dashboard_curves_nonempty_clerical_sql_and_pool_precedence(temp_project_store: ProjectStore) -> None:
    """Kill mutants in _nonempty_curves, _curves_from_clerical_sql, and training_label_curves fallback/error paths."""
    from unittest.mock import patch

    import pyarrow as pa
    import pyarrow.parquet as pq

    import fused_engine.api.routers.dashboard_curves as dc_mod
    from fused_engine.schemas import CurvePoint, DashboardCurvesResponse

    pt = CurvePoint(x=0.5, y=0.5, threshold=0.0)
    for resp in (DashboardCurvesResponse(precision_recall=[pt]), DashboardCurvesResponse(roc=[pt])):
        with patch("fused_engine.api.routers.dashboard_curves.curves_from_truth_space_records", return_value=resp):
            assert dc_mod._nonempty_curves([{"truth_threshold": 0.0}]) is resp

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, source_dataset_l VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE)"
    )
    con.execute("INSERT INTO scored_pairs VALUES ('1', '2', 'src_p', 'src_p', 4.0)")

    with temp_project_store.get_sqlite_session() as sess:
        sess.add(LabelSet(id="ls_empty", name="Empty", kind="human"))
        sess.add(LabelSet(id="ls_lbl", name="Lbl", kind="human"))
        sess.add(LabelSet(id="ls_unblk", name="Unblk", kind="human"))
        sess.flush()
        sess.add(
            Label(
                label_set_id="ls_lbl",
                uid_l="1",
                src_l="p",
                uid_r="2",
                src_r="p",
                clerical_match_score=1.0,
                reviewer="u",
                queue_source="random",
            )
        )
        sess.add(
            Label(
                label_set_id="ls_unblk",
                uid_l="9",
                src_l="p",
                uid_r="10",
                src_r="p",
                clerical_match_score=1.0,
                reviewer="u",
                queue_source="random",
            )
        )
        sess.commit()

        assert dc_mod._curves_from_clerical_sql(con, sess, '"scored_pairs"', "ls_empty", {}) is None
        assert dc_mod._curves_from_clerical_sql(con, sess, '"scored_pairs"', "ls_unblk", {}) is None

        pool_dir = temp_project_store.pairs_dir / "h_c" / "pool"
        pool_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table(
                {
                    "unique_id_l": ["99"],
                    "unique_id_r": ["100"],
                    "source_dataset_l": ["src_p"],
                    "source_dataset_r": ["src_p"],
                    "match_weight": [-999.0],
                }
            ),
            pool_dir / "review_pool_v2.parquet",
        )
        with patch("fused_engine.api.routers.dashboard_curves.score_clerical_labels_unfloored", return_value=None):
            assert dc_mod.training_label_curves(temp_project_store, sess, None, "v2", "ls_lbl") is not None

        con.execute("DROP TABLE scored_pairs")
        (pool_dir / "review_pool_v2.parquet").unlink()
        pq.write_table(
            pa.table(
                {
                    "unique_id_l": ["1"],
                    "unique_id_r": ["2"],
                    "source_dataset_l": ["src_p"],
                    "source_dataset_r": ["src_p"],
                    "match_weight": [3.0],
                }
            ),
            pool_dir / "review_pool_v1.parquet",
        )
        with patch("fused_engine.api.routers.dashboard_curves.score_clerical_labels_unfloored", return_value=None):
            assert dc_mod.training_label_curves(temp_project_store, sess, None, "v2", "ls_lbl") is None
            assert dc_mod.training_label_curves(temp_project_store, sess, None, None, "ls_lbl") is not None

        scored_dir = temp_project_store.pairs_dir / "h_c" / "scored" / "v1"
        scored_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table(
                {
                    "unique_id_l": ["1"],
                    "unique_id_r": ["2"],
                    "source_dataset_l": ["src_p"],
                    "source_dataset_r": ["src_p"],
                    "match_weight": [3.0],
                }
            ),
            scored_dir / "s.parquet",
        )
        with patch("fused_engine.api.routers.dashboard_curves.score_clerical_labels_unfloored", return_value=None):
            assert dc_mod.training_label_curves(temp_project_store, sess, None, "v2", "ls_lbl") is None
            assert dc_mod.training_label_curves(temp_project_store, sess, None, None, "ls_lbl") is not None

        with patch(
            "fused_engine.api.routers.dashboard_curves.score_clerical_labels_unfloored",
            side_effect=RuntimeError("boom"),
        ):
            assert dc_mod.training_label_curves(temp_project_store, sess, None, None, "ls_lbl") is None


def test_dashboard_stats_and_survey_ci_remaining_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover remaining edge branches in dashboard_stats/__init__.py and survey_ci.py."""
    import fused_engine.api.routers.dashboard_stats.survey_ci as sci

    assert compute_ht_f1_ci95_bounds([], [float("nan")], 0.0) == (None, None)
    assert compute_ht_precision_recall_ci95([], [float("nan")], 0.0) == (None, None)
    assert ds_mod._tally_unsure_by_band([], float("nan")) == {}
    assert ds_mod._tally_unsure_by_band([{"match_weight": 1.0, "band_id": True}], 0.0, {0: 0}) == {}
    assert ds_mod._manski_weighted_totals({0: 10.0}, True, {0: [0, 0, 0, 0]}, {0: [0, 0]}) == (0.0, 0.0, 0.0, 0.0)
    assert ds_mod.compute_ht_manski_f1_bounds([], [], [float("nan")], 0.0) == (None, None)
    assert ds_mod._missing_unsure_counts({}, []) == {}

    m_out: dict[str, float] = {}
    attach_holdout_intervals(
        m_out,
        [],
        [{"match_weight": 0.5, "band_id": 0}],
        [0.0],
        float("nan"),
        has_recs=False,
        n_unsure=1,
        expected_unsure_by_band=None,
    )
    assert m_out == {}

    mv_lbl = ModelVersion(
        version="v1", kind="em", blocking_hash="0" * 16, label_set_id="ls1", settings_json={}, metrics_json={"f1": 0.0}
    )
    mv_opt = ModelVersion(
        version="v2",
        kind="em",
        blocking_hash="0" * 16,
        settings_json={},
        metrics_json={"optimal_threshold_weight": 0.0},
    )
    mv_none = ModelVersion(
        version="v3", kind="labels", blocking_hash="0" * 16, parent_version="v1", settings_json={}, metrics_json={}
    )
    mv_left = ModelVersion(
        version="v4",
        kind="labels",
        blocking_hash="0" * 16,
        parent_version="v1",
        settings_json={},
        metrics_json={"f1": 0.9, "baseline_f1": 0.8},
    )
    assert not ds_mod._is_uncalibrated_unsupervised(mv_lbl)
    assert not ds_mod._is_uncalibrated_unsupervised(mv_opt)
    assert ds_mod.round_f1_and_delta(mv_lbl, mv_none, True) == (None, None)
    assert ds_mod.compute_model_metric_deltas(mv_left, mv_lbl)["f1"] == pytest.approx(-0.1)

    assert sci._parse_ht_row({"clerical_match_score": -0.1, "match_weight": 0.0}) is None
    assert sci._tally_ht_band_confusion([], float("nan")) == {}
    assert sci._tally_ht_band_outcomes([{"clerical_match_score": 1.0, "match_weight": 1.0}], 0.0) == {0: [1, 1, 0]}
    assert sci._ht_two_group_variance({0: 10.0}, {0: (2, 1, 0)}, 0.5, -0.5) >= 0.0
    assert sci._student_t_975(0.0) == sci._Z_975
    assert sci._ws_joint_continuous([(100.5, 10, 50.0), (100.5, 10, 50.0)], 0.01) > 0.0
    assert sci._ds_at_ratio([(10, 2, 5)], 0, 1) == [0]
    assert sci.wendell_schmee_joint_upper([(10.0, 2)], alpha=0.0) == 0.0
    assert sci.wendell_schmee_joint_upper([(5.0, 10)], alpha=0.025) == 0.0
    assert sci._betacf(0.99, 1e-6, 1e8, 0.01, 0.0)[1] is False
    monkeypatch.setattr(math, "lgamma", lambda _v: (_ for _ in ()).throw(OverflowError("ovf")))
    assert sci._beta_front_factor(0.5, 2.0, 3.0) is None
    monkeypatch.setattr(sci, "_betacf", lambda *_a: (1e308, True))
    assert sci._betainc_tail(0.2, 2.0, 3.0, 1e308) == 0.0

    # Uncovered branches: parent_version without baseline_f1, non-positive WS cap, max_steps loop exit
    mv_left_nobase = ModelVersion(
        version="v5_nobase",
        kind="labels",
        blocking_hash="0" * 16,
        parent_version="v1",
        settings_json={},
        metrics_json={"f1": 0.9},
    )
    assert ds_mod.compute_model_metric_deltas(mv_left_nobase, mv_lbl)["f1"] == pytest.approx(-0.9)
    assert sci.wendell_schmee_joint_upper([(100.0, 10)], caps=[0.0]) == 0.0
    assert sci._ws_joint_integer_greedy([(100, 10, 50)], [0], 10.0, max_steps=1) == 1.0


def test_dashboard_report_round_history_and_labels_fallback(temp_project_store: ProjectStore) -> None:
    """Verify build_round_history holdout detection, kind fallbacks, round numbering, and SQL fallback."""
    from sqlalchemy import text

    t0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    with temp_project_store.get_sqlite_session() as sess:
        assert build_round_history(sess) == []
        sess.add(ModelVersion(version="v1", kind="em", blocking_hash="0" * 16, settings_json={}))
        sess.add_all(
            [
                LabelSet(id="ls_human", name="Human", kind="human"),
                LabelSet(id="ls_alpha", name="Alpha", kind="alpha"),
                LabelSet(id="ls_ho", name="Holdout", kind="".join(["hold", "out"])),
                LabelSet(id="ls_empty", name="Empty", kind=""),
            ]
        )
        sess.flush()
        sess.add_all(
            [
                ReviewRound(
                    id="rr_1",
                    label_set_id="ls_human",
                    model_in_version="v1",
                    status="completed",
                    started_at=t0,
                    metrics_delta_json={"kind": "other"},
                ),
                ReviewRound(
                    id="rr_2",
                    label_set_id="ls_alpha",
                    model_in_version="v1",
                    status="completed",
                    started_at=t0 + timedelta(seconds=1),
                    metrics_delta_json={"kind": "alpha"},
                ),
                ReviewRound(
                    id="rr_3",
                    label_set_id="ls_ho",
                    model_in_version="v1",
                    status="in_progress",
                    started_at=t0 + timedelta(seconds=2),
                    metrics_delta_json=None,
                ),
                ReviewRound(
                    id="rr_4",
                    label_set_id="ls_empty",
                    model_in_version="v1",
                    status="completed",
                    started_at=t0 + timedelta(seconds=3),
                    metrics_delta_json=None,
                ),
                ReviewRound(
                    id="rr_5",
                    label_set_id="ls_empty",
                    model_in_version="v1",
                    status="completed",
                    started_at=t0 + timedelta(seconds=4),
                    metrics_delta_json={"kind": "".join(["holdout_", "4band"])},
                ),
                ReviewRound(
                    id="rr_6",
                    label_set_id="ls_human",
                    model_in_version="v1",
                    status="completed",
                    started_at=t0 + timedelta(seconds=5),
                    metrics_delta_json={"kind": "".join(["holdout_", "4band"])},
                ),
            ]
        )
        sess.flush()
        sess.add(
            Label(
                label_set_id="ls_human",
                round_id="rr_1",
                uid_l="1",
                src_l="a",
                uid_r="2",
                src_r="a",
                clerical_match_score=1.0,
                reviewer="u",
                queue_source="random",
            )
        )
        sess.execute(text("DROP VIEW IF EXISTS labels_current"))
        sess.commit()
        items = build_round_history(sess)

    assert [it.round_number for it in items] == [1, 2, 3, 4, 5, 6]
    assert (items[0].is_holdout, items[0].label_set_kind, items[0].status, items[0].labeled_count) == (
        False,
        "human",
        "completed",
        1,
    )
    assert (items[1].is_holdout, items[1].label_set_kind, items[1].labeled_count) == (False, "alpha", 0)
    assert (items[2].is_holdout, items[2].label_set_kind, items[2].status) == (True, "holdout", "in_progress")
    assert (items[3].is_holdout, items[3].label_set_kind) == (False, None)
    assert (items[4].is_holdout, items[4].label_set_kind) == (True, "holdout")
    assert (items[5].is_holdout, items[5].label_set_kind) == (True, "human")


def test_dashboard_report_resolve_holdout_contexts_and_precomputed_summary(temp_project_store: ProjectStore) -> None:
    """Verify resolve_report_holdout_contexts mode/staleness selection and build_holdout_summary precomputed paths."""
    t0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    with temp_project_store.get_sqlite_session() as sess:
        assert resolve_report_holdout_contexts(sess, "training", None, None, None) == (None, None)
        sess.add(ModelVersion(version="v1", kind="em", blocking_hash="0" * 16, settings_json={}))
        sess.add(LabelSet(id="ls_ho", name="Holdout", kind="holdout"))
        sess.flush()
        sess.add_all(
            [
                ReviewRound(
                    id="rr_fresh",
                    label_set_id="ls_ho",
                    model_in_version="v1",
                    status="completed",
                    started_at=t0,
                    record_ids_json=["ho:::1:::ho:::2"],
                    metrics_delta_json={
                        "kind": "holdout_4band",
                        "cutpoints": [-4.0, 0.0, 4.0],
                        "N_h": [100, 0, 0, 10],
                        "source_row_counts": {"ho": 2},
                        "pair_band": {"ho:::1:::ho:::2": 0},
                    },
                ),
                ReviewRound(
                    id="rr_stale",
                    label_set_id="ls_ho",
                    model_in_version="v1",
                    status="completed",
                    started_at=t0 + timedelta(seconds=10),
                    record_ids_json=["ho:::1:::ho:::2"],
                    metrics_delta_json={
                        "kind": "holdout_4band",
                        "cutpoints": [-4.0, 0.0, 4.0],
                        "N_h": [100, 0, 0, 10],
                        "source_row_counts": {"ho": 99},
                        "pair_band": {"ho:::1:::ho:::2": 0},
                    },
                ),
            ]
        )
        sess.flush()
        sess.add_all(
            [
                Label(
                    label_set_id="ls_ho",
                    round_id="rr_fresh",
                    uid_l="1",
                    src_l="default",
                    uid_r="2",
                    src_r="default",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_ho",
                    round_id="rr_stale",
                    uid_l="3",
                    src_l="default",
                    uid_r="4",
                    src_r="default",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
            ]
        )
        sess.commit()

        ho_auto, err_auto = resolve_report_holdout_contexts(sess, "".join(["au", "to"]), None, None, {"ho": 2})
        assert ho_auto is not None
        assert err_auto is not None
        assert ho_auto.round_id == "rr_fresh"
        assert not ho_auto.stale
        assert err_auto.round_id == "rr_fresh"

        ho_amode, err_amode = resolve_report_holdout_contexts(sess, "a_mode", None, None, {"ho": 2})
        assert ho_amode is not None
        assert ho_amode.round_id == "rr_stale"
        assert ho_amode.stale
        assert err_amode is None

        ho_train, err_train = resolve_report_holdout_contexts(sess, "training", None, None, {"ho": 2})
        assert ho_train is not None
        assert ho_train.round_id == "rr_stale"
        assert err_train is None

        ho_train_fresh, err_train_fresh = resolve_report_holdout_contexts(sess, "training", "rr_fresh", None, {"ho": 2})
        assert ho_train_fresh is not None
        assert err_train_fresh is not None
        assert not err_train_fresh.stale

        ho_hold, err_hold = resolve_report_holdout_contexts(sess, "".join(["hold", "out"]), "rr_stale", None, {"ho": 2})
        assert ho_hold is not None
        assert err_hold is not None
        assert err_hold.stale

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_ho (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_ho VALUES ('1', 'Ada'), ('2', 'Ada')"
    )
    cfg = {**temp_project_store.read_config(), "sources": [{"name": "ho", "unique_id_col": "unique_id"}]}
    ho_ctx = HoldoutEvalContext(
        round_id="rr_1",
        label_set_id="ls_ho",
        cutpoints=[-4.0, 0.0, 4.0],
        band_populations=[100.0, 0.0, 0.0, 10.0],
        pair_band_ci={"ho:::1:::ho:::2": 0, "ho:::3:::ho:::4": 3},
        rows=[("1", "2", 1.0, "default", "default"), ("3", "4", 0.0, "default", "default")],
    )
    assert build_holdout_summary(temp_project_store, None, cfg, None, threshold_w=0.0) is None
    assert (
        build_holdout_summary(
            temp_project_store,
            None,
            cfg,
            HoldoutEvalContext(
                round_id="rr_e", label_set_id="ls", cutpoints=[], band_populations=[], pair_band_ci={}, rows=[]
            ),
            threshold_w=0.0,
        )
        is None
    )

    s_zero = build_holdout_summary(
        temp_project_store, None, cfg, ho_ctx, threshold_w=0.0, precomputed_metrics={}, single_src="ho"
    )
    assert s_zero is not None
    assert (s_zero.precision, s_zero.recall, s_zero.f1) == (0.0, 0.0, 0.0)
    assert s_zero.effective_sample_size == pytest.approx(1.2)

    s_con = build_holdout_summary(
        temp_project_store, None, cfg, ho_ctx, threshold_w=0.0, con=con, precomputed_metrics={"f1": 0.5}
    )
    assert s_con is not None
    assert s_con.effective_sample_size == pytest.approx(1.2)

    s_none = build_holdout_summary(
        temp_project_store, None, cfg, ho_ctx, threshold_w=0.0, con=None, precomputed_metrics={"f1": 0.5}
    )
    assert s_none is not None
    assert s_none.effective_sample_size is None


def test_dashboard_report_build_holdout_summary_cursor_paths(temp_project_store: ProjectStore) -> None:
    """Verify build_holdout_summary live evaluation branches with explicit cursor, fallback cursor, and error handling."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_ho (unique_id VARCHAR, fn VARCHAR); "
        "INSERT INTO src_ho VALUES ('1', 'Ada'), ('2', 'Ada'), ('3', 'Bob'), ('4', 'Cara'); "
        "CREATE TABLE src_other (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_other VALUES ('9', 'Zed')"
    )
    comp = {
        "output_column_name": "fn",
        "comparison_levels": [
            {"sql_condition": '"fn_l" IS NULL OR "fn_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"fn_l" = "fn_r"', "m_probability": 0.99, "u_probability": 0.01},
            {"sql_condition": "ELSE", "m_probability": 0.01, "u_probability": 0.99},
        ],
    }
    mv = ModelVersion(
        version="v1",
        kind="em",
        blocking_hash="0" * 16,
        threshold_weight=0.0,
        applied=True,
        settings_json={
            "link_type": "dedupe_only",
            "unique_id_column_name": "unique_id",
            "probability_two_random_records_match": 0.5,
            "blocking_rules_to_generate_predictions": ['l."fn" = r."fn"'],
            "comparisons": [comp],
        },
    )
    ho_ctx = HoldoutEvalContext(
        round_id="rr_1",
        label_set_id="ls_ho",
        cutpoints=[-4.0, 0.0, 4.0],
        band_populations=[100.0, 0.0, 0.0, 10.0],
        pair_band_ci={"ho:::1:::ho:::2": 0, "ho:::3:::ho:::4": 3},
        rows=[("1", "2", 1.0, "default", "default"), ("3", "4", 0.0, "default", "default")],
    )
    cfg_two = {
        **temp_project_store.read_config(),
        "link_mode": "dedupe_only",
        "sources": [{"name": "ho", "unique_id_col": "unique_id"}, {"name": "other", "unique_id_col": "unique_id"}],
    }
    s_override = build_holdout_summary(
        temp_project_store, mv, cfg_two, ho_ctx, threshold_w=0.0, con=con, single_src="ho"
    )
    assert s_override is not None
    assert s_override.effective_sample_size == pytest.approx(1.2)

    broken_con = duckdb.connect(":memory:")
    assert build_holdout_summary(temp_project_store, mv, cfg_two, ho_ctx, threshold_w=0.0, con=broken_con) is None
    broken_con.close()

    cfg_one = {
        **temp_project_store.read_config(),
        "link_mode": "dedupe_only",
        "sources": [{"name": "ho", "unique_id_col": "unique_id"}],
    }
    s_inferred = build_holdout_summary(
        temp_project_store, mv, cfg_one, ho_ctx, threshold_w=0.0, con=con, single_src=None
    )
    assert s_inferred is not None
    assert s_inferred.effective_sample_size == pytest.approx(1.2)

    s_local = build_holdout_summary(temp_project_store, mv, cfg_one, ho_ctx, threshold_w=0.0, con=None)
    assert s_local is not None
    assert s_local.effective_sample_size == pytest.approx(1.2)


def test_dashboard_report_lineage_rendering_and_destination_writes(temp_project_store: ProjectStore) -> None:
    """Verify lineage rounding, markdown/HTML blind lock and 25-row error caps, and export destination dispatch."""
    cfg = temp_project_store.read_config()
    lin_none = build_report_lineage(cfg, None, 1.23456)
    assert lin_none.is_applied is False
    assert lin_none.threshold_weight == 1.2346

    lin_prob = build_report_lineage(cfg, None, 1.0)
    assert lin_prob.threshold_probability == 0.666667

    lin_v1 = lin_none.model_copy(update={"model_version": "v1"})
    kpis = DashboardKpisResponse(precision=0.9, recall=0.8, f1=0.85, total_records=10)
    cm = ClusterMetricsDetailResponse(
        total_clusters=2, singletons=1, max_cluster_size=9, density_summary=ClusterDensitySummary()
    )

    md_locked = render_markdown_report("2026-01-01T00:00:00Z", "Proj", "dedupe_only", kpis, cm, None, lin_v1, 5, True)
    assert "`v1`" in md_locked
    assert "Blind Holdout Lock Active" in md_locked
    assert "Total Benchmark Discrepancy Pairs" not in md_locked

    md_open = render_markdown_report("2026-01-01T00:00:00Z", "Proj", "dedupe_only", kpis, cm, None, lin_v1, 5, False)
    assert "Total Benchmark Discrepancy Pairs:** 5" in md_open
    assert "Blind Holdout Lock Active" not in md_open

    errs_26 = [
        BenchmarkErrorPair(
            left_id=f"err_{i:02d}",
            right_id=f"r_{i:02d}",
            error_type="false_positive",
            match_weight=1.5,
            ground_truth=False,
        )
        for i in range(26)
    ]
    html_locked = render_offline_html_report(
        "2026-01-01T00:00:00Z", "Proj", "dedupe_only", kpis, cm, None, lin_v1, errs_26, True
    )
    assert "Blind holdout lock active" in html_locked
    assert "Top Discrepancy Pairs" not in html_locked

    html_open = render_offline_html_report(
        "2026-01-01T00:00:00Z", "Proj", "dedupe_only", kpis, cm, None, lin_v1, errs_26, False
    )
    assert "Top Discrepancy Pairs" in html_open
    assert html_open.count("false_positive") == 25
    assert "err_24" in html_open
    assert "err_25" not in html_open

    html_empty = render_offline_html_report(
        "2026-01-01T00:00:00Z", "Proj", "dedupe_only", kpis, cm, None, lin_v1, [], False
    )
    assert "Top Discrepancy Pairs" not in html_empty

    exp = temp_project_store.exports_dir
    maybe_write_report_dest(None, None, html_open, md_open, temp_project_store)

    p_md = exp / "rep_auto.md"
    maybe_write_report_dest(str(p_md), None, html_open, md_open, temp_project_store)
    assert p_md.read_text(encoding="utf-8") == md_open

    p_html = exp / "rep_auto.html"
    maybe_write_report_dest(str(p_html), None, html_open, md_open, temp_project_store)
    assert p_html.read_text(encoding="utf-8") == html_open

    with pytest.raises(HTTPException) as exc_dest:
        maybe_write_report_dest(str(exp / "mismatch.md"), "html", html_open, md_open, temp_project_store)
    assert exc_dest.value.status_code == 422

    p_nonint = exp / "rep_nonint.md"
    maybe_write_report_dest(str(p_nonint), cast("Any", "".join(["m", "d"])), html_open, md_open, temp_project_store)
    assert p_nonint.read_text(encoding="utf-8") == md_open

    p_z = exp / "rep_z.html"
    maybe_write_report_dest(str(p_z), cast("Any", "z"), html_open, md_open, temp_project_store)
    assert p_z.read_text(encoding="utf-8") == html_open
