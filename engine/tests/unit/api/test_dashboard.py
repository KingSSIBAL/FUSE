"""Unit tests for Dashboard router endpoints and guards (/api/v1/dashboard/*, curves, KPIs, metrics)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, cast

import pytest
from fastapi import HTTPException
from sqlalchemy import TextClause, text

from fused_engine.api.routers.dashboard import (
    compare_models,
    compute_ht_f1_ci95_bounds,
    compute_ht_manski_f1_bounds,
    compute_ht_precision_recall_ci95,
    compute_metrics_from_sqlite_labels,
    compute_source_row_counts,
    get_dashboard_curves,
    get_dashboard_errors,
    get_dashboard_kpis,
    ht_linearized_recall_variance,
    load_sqlite_label_rows,
    query_benchmark_errors,
    resolve_holdout_evaluation_context,
    sqlite_labels_predictions_sql,
)
from fused_engine.api.routers.dashboard_holdout_context import (
    HoldoutEvalContext,
    count_non_holdout_labels_sql,
    has_blind_locked_holdout_round,
    resolve_single_holdout_src,
    store_source_row_counts,
)
from fused_engine.storage.models import Label, LabelSet, Meta, ModelVersion, ReviewRound
from fused_engine.storage.store import ProjectStore

if TYPE_CHECKING:
    from pathlib import Path

    from httpx import AsyncClient


def test_dashboard_custom_uid_labels_and_errors_sql(temp_project_store: ProjectStore) -> None:
    """Verify sqlite_labels_predictions_sql and query_benchmark_errors resolve custom _l/_r UID columns."""

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE scored_pairs (person_id_l VARCHAR, person_id_r VARCHAR, match_weight DOUBLE)")
    con.execute("INSERT INTO scored_pairs VALUES ('p1', 'p2', 3.5), ('p1', 'p3', -2.0)")
    con.execute(
        "CREATE TABLE src_people (person_id VARCHAR, cluster VARCHAR); INSERT INTO src_people VALUES ('p1', 'c1'), ('p2', 'c2'), ('p3', 'c1')"
    )
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(LabelSet(id="ls_cust", name="Custom", kind="human"))
        sess.flush()
        sess.add(
            Label(
                id="lbl_cust_1",
                label_set_id="ls_cust",
                uid_l="p1",
                src_l="people",
                uid_r="p2",
                src_r="people",
                clerical_match_score=1.0,
                reviewer="human",
                queue_source="random",
            )
        )
        sess.commit()
        with sqlite_labels_predictions_sql(con, sess, label_set_id="ls_cust") as sql:
            assert sql is not None
            row = con.execute(sql).fetchone()
            assert row is not None
            assert row[1] is True
            assert float(row[2]) == pytest.approx(3.5)

    errs, total = query_benchmark_errors(con, [("src_people", "person_id", "cluster")], threshold_w=0.0)
    assert total == 2
    assert {e.error_type for e in errs} == {"false_positive", "false_negative"}


def test_dashboard_non_first_custom_uid_kpis(temp_project_store: ProjectStore) -> None:
    """Verify get_dashboard_kpis passes cfg=cfg so non-first custom UIDs yield accurate B-Cubed and pairwise KPIs."""

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_people (first_name VARCHAR, cust_code VARCHAR, cluster VARCHAR)")
    con.execute("INSERT INTO src_people VALUES ('Ada', 'c1', 'cl_a'), ('Ada', 'c2', 'cl_a'), ('Bob', 'c3', 'cl_b')")
    con.execute(
        "CREATE TABLE clusters_v0001 (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters_v0001 VALUES ('g1', 'c1'), ('g1', 'c2'), ('g2', 'c3')"
    )
    con.execute(
        "CREATE TABLE scored_pairs (cust_code_l VARCHAR, cust_code_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('c1', 'c2', 4.0)"
    )
    cfg = temp_project_store.read_config()
    cfg["sources"] = [
        {"name": "people", "unique_id_col": "cust_code", "columns": ["first_name", "cust_code", "cluster"]}
    ]
    temp_project_store.write_config(cfg)
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version="v0001", kind="em", blocking_hash="0" * 16, settings_json={}, threshold_weight=0.0, applied=True
            )
        )
        sess.commit()

    kpis = get_dashboard_kpis(model_version="v0001", store=temp_project_store)
    assert kpis.b3_f1 == pytest.approx(1.0)
    assert kpis.f1 == pytest.approx(1.0)
    assert kpis.truth_col == "cluster"


def test_dashboard_kpis_v1_vs_v0001_clusters_table(temp_project_store: ProjectStore) -> None:
    """Verify get_dashboard_kpis resolves padded clusters_v0001 from v1 and unpadded clusters_v1 from v0001."""

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_people (unique_id VARCHAR, cluster VARCHAR); INSERT INTO src_people VALUES ('1', 'c1'), ('2', 'c1'), ('3', 'c2')"
    )
    con.execute(
        "CREATE TABLE clusters_v0001 (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters_v0001 VALUES ('g1', '1'), ('g1', '2'), ('g2', '3')"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "people", "unique_id_col": "unique_id", "truth_col": "cluster"}],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v1", kind="em", blocking_hash="0" * 16, settings_json={}, threshold_weight=0.0, applied=True
            )
        )
        s.commit()

    kpis_v1 = get_dashboard_kpis(model_version="v1", store=temp_project_store)
    assert kpis_v1.clusters_count == 2
    assert kpis_v1.estimated_duplicate_rate > 0.0
    assert kpis_v1.b3_f1 == pytest.approx(1.0)

    con.execute(
        "DROP TABLE clusters_v0001; CREATE TABLE clusters_v1 (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters_v1 VALUES ('g1', '1'), ('g1', '2'), ('g2', '3')"
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash="0" * 16,
                settings_json={},
                threshold_weight=0.0,
                applied=False,
            )
        )
        s.commit()

    kpis_v0001 = get_dashboard_kpis(model_version="v0001", store=temp_project_store)
    assert kpis_v0001.clusters_count == 2
    assert kpis_v0001.b3_f1 == pytest.approx(1.0)


def test_dashboard_kpis_and_compare_models_padding_variants(temp_project_store: ProjectStore) -> None:
    """Verify get_dashboard_kpis and compare_models resolve padded query versions against unpadded SQLite ModelVersion rows."""

    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v1",
                kind="em",
                blocking_hash="0" * 16,
                settings_json={},
                threshold_weight=0.0,
                metrics_json={"f1": 0.8, "precision": 0.85, "recall": 0.75},
                applied=True,
            )
        )
        s.add(
            ModelVersion(
                version="v2",
                kind="em",
                blocking_hash="0" * 16,
                settings_json={},
                threshold_weight=0.0,
                metrics_json={"f1": 0.9, "precision": 0.9, "recall": 0.9},
                applied=False,
            )
        )
        s.commit()

    kpis = get_dashboard_kpis(model_version="v0001", store=temp_project_store)
    assert kpis.active_model_version == "v1"
    assert kpis.f1 == pytest.approx(0.8)

    cmp_res = compare_models(left_version="v0001", right_version="v0002", store=temp_project_store)
    assert cmp_res.left_version == "v1"
    assert cmp_res.right_version == "v2"
    assert cmp_res.metric_deltas["f1"] == pytest.approx(0.1)


def test_query_benchmark_errors_single_truth_source_with_multisource_scored_pairs(
    temp_project_store: ProjectStore,
) -> None:
    """Verify query_benchmark_errors qualifies source joins when len(tbl_list)==1 but scored_pairs or cfg is multi-source."""

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_a (unique_id VARCHAR, cluster VARCHAR); INSERT INTO src_a VALUES ('1', 'c1'), ('2', 'c2')"
    )
    con.execute("CREATE TABLE src_b (unique_id VARCHAR); INSERT INTO src_b VALUES ('1'), ('2')")
    con.execute(
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('src_a', '1', 'src_b', '2', 5.0), ('src_a', '1', 'src_a', '2', 4.0)"
    )

    errs, total = query_benchmark_errors(con, [("src_a", "unique_id", "cluster")], threshold_w=0.0)
    assert total == 1
    assert len(errs) == 1
    assert errs[0].error_type == "false_positive"

    con.execute("DELETE FROM scored_pairs; INSERT INTO scored_pairs VALUES ('src_b', '1', 'src_b', '2', 5.0)")
    assert query_benchmark_errors(con, [("src_a", "unique_id", "cluster")], threshold_w=0.0) == ([], 0)
    ms_cfg: dict[str, Any] = {
        "link_mode": "link_only",
        "sources": [{"name": "a", "truth_col": "cluster"}, {"name": "b"}],
    }
    errs_cfg, total_cfg = query_benchmark_errors(con, [("src_a", "unique_id", "cluster")], threshold_w=0.0, cfg=ms_cfg)
    assert total_cfg == 0
    assert errs_cfg == []


@pytest.mark.asyncio
async def test_case_insensitive_src_across_dashboard_review_outputs_and_charts(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify mixed-case source names/prefixes work in dashboard metrics/accuracy, _add_seen_uid, outputs cluster enrichment, and charts _find_record."""

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_A (unique_id VARCHAR, name VARCHAR); INSERT INTO src_A VALUES ('1', 'AdaA'), ('10', 'AliceA')"
    )
    con.execute(
        "CREATE TABLE src_B (unique_id VARCHAR, name VARCHAR); INSERT INTO src_B VALUES ('2', 'AdaB'), ('10', 'WrongB')"
    )
    con.execute(
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('src_a', '1', 'src_b', '2', 4.0, 0.94), ('src_a', '10', 'src_b', '10', -3.0, 0.1)"
    )
    con.execute(
        "CREATE TABLE clusters_v0001 (cluster_id VARCHAR, unique_id VARCHAR, source_dataset VARCHAR); INSERT INTO clusters_v0001 VALUES ('c1', 'SRC_A:1', 'SRC_A'), ('c1', '2', 'NORM_B'), ('c2', '10', 'SRC_A')"
    )
    cfg: dict[str, Any] = {
        "link_mode": "link_only",
        "active_model_version": "v0001",
        "sources": [{"name": "A"}, {"name": "B"}],
    }
    temp_project_store.write_config(cfg)

    with temp_project_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_ci", name="CI", kind="human"))
        s.flush()
        s.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash="h_ci",
                applied=True,
                threshold_weight=0.0,
                label_set_id="ls_ci",
                settings_json={"link_type": "link_only"},
            )
        )
        s.add(
            Label(
                label_set_id="ls_ci",
                uid_l="1",
                src_l="SRC_A",
                uid_r="2",
                src_r="NORM_B",
                clerical_match_score=1.0,
                reviewer="user",
                queue_source="manual",
            )
        )
        s.add(
            Label(
                label_set_id="ls_ci",
                uid_l="10",
                src_l="DEFAULT",
                uid_r="10",
                src_r="src_b",
                clerical_match_score=0.0,
                reviewer="user",
                queue_source="manual",
            )
        )
        s.commit()

    with temp_project_store.get_sqlite_session() as s:
        metrics = compute_metrics_from_sqlite_labels(con, s, 0.0, label_set_id="ls_ci")
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(1.0)
    r_curves = await client.get("/api/v1/dashboard/curves", params={"model_version": "v0001", "label_set_id": "ls_ci"})
    assert r_curves.status_code == 200
    assert len(r_curves.json()["precision_recall"]) >= 2


@pytest.mark.asyncio
async def test_dashboard_curves_duckdb_cluster_metrics_and_single_pass_int_labels(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify GET /dashboard/curves NaN/Inf/clamping, DuckDB GET /dashboard/cluster-metrics fallback, and single-pass BIGINT label join."""

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE clusters_v1 (cluster_id VARCHAR, unique_id BIGINT); "
        "INSERT INTO clusters_v1 VALUES ('c1', 1), ('c1', 2), ('c2', 3); "
        "CREATE TABLE scored_pairs (unique_id_l BIGINT, unique_id_r BIGINT, source_dataset_l VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES (20, 10, 'src_a', 'src_a', 3.25)"
    )
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version="v1", kind="em", blocking_hash="0" * 16, applied=True, settings_json={}, metrics_json={}
            )
        )
        sess.add(LabelSet(id="ls_sp", name="SinglePass", kind="human"))
        sess.flush()
        sess.add_all(
            [
                Label(
                    id="lsp_1",
                    label_set_id="ls_sp",
                    uid_l="10",
                    src_l="a",
                    uid_r="20",
                    src_r="a",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="random",
                ),
                Label(
                    id="lsp_2",
                    label_set_id="ls_sp",
                    uid_l="not_an_int",
                    src_l="a",
                    uid_r="99",
                    src_r="a",
                    clerical_match_score=0.0,
                    reviewer="u",
                    queue_source="random",
                ),
            ]
        )
        sess.commit()

    r_curves = await client.get("/api/v1/dashboard/curves")
    assert r_curves.status_code == 200
    assert len(r_curves.json()["precision_recall"]) >= 1

    r_cm = await client.get("/api/v1/dashboard/cluster-metrics")
    assert r_cm.status_code == 200
    assert r_cm.json() == {
        "total_clusters": 2,
        "singletons": 1,
        "multi_record_clusters": 1,
        "max_cluster_size": 2,
        "size_histogram": {"1": 1, "2": 1},
        "suspicious_clusters": [],
        "density_summary": {"mean_density": 1.0, "min_density": 1.0, "max_density": 1.0},
        "ktruss_hairball_count": 0,
        "min_maxst_confidence": None,
    }

    with (
        temp_project_store.get_sqlite_session() as sess,
        sqlite_labels_predictions_sql(con, sess, label_set_id="ls_sp") as sql,
    ):
        assert sql is not None
        plan = str(con.execute(f"EXPLAIN {sql}").fetchall()[0][1])
        assert plan.count("SEQ_SCAN") == 1
        assert sorted(con.execute(sql).fetchall(), key=lambda r: r[0]) == [(0.0, False, -999.0), (1.0, True, 3.25)]


def test_dashboard_curves_truth_col_fallback_and_compare_models_parameter_diffs(
    temp_project_store: ProjectStore,
) -> None:
    """Verify get_dashboard_curves falls back to truth_col and compare_models populates parameter_diffs."""

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_people (unique_id BIGINT, first_name VARCHAR, cluster BIGINT); "
        "INSERT INTO src_people VALUES (1, 'Alice', 100), (2, 'Alice', 100), (3, 'Bob', 200), (4, 'Carol', 300); "
        "CREATE TABLE scored_pairs (unique_id_l BIGINT, unique_id_r BIGINT, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES (1, 2, 5.5), (1, 3, -1.2), (3, 4, 2.1)"
    )
    cfg = temp_project_store.read_config()
    cfg["sources"] = [{"name": "people", "table": "src_people", "unique_id_col": "unique_id", "truth_col": "cluster"}]
    temp_project_store.write_config(cfg)

    s1 = {
        "probability_two_random_records_match": 0.001,
        "comparisons": [
            {
                "output_column_name": "first_name",
                "comparison_levels": [
                    {
                        "sql_condition": '"first_name_l" IS NULL OR "first_name_r" IS NULL',
                        "is_null_level": True,
                        "label_for_charts": "Null",
                    },
                    {
                        "sql_condition": '"first_name_l" = "first_name_r"',
                        "label_for_charts": "Exact match",
                        "m_probability": 0.8,
                        "u_probability": 0.05,
                    },
                    {
                        "sql_condition": "ELSE",
                        "label_for_charts": "All other",
                        "m_probability": 0.2,
                        "u_probability": 0.95,
                    },
                ],
            }
        ],
    }
    s2 = {
        "probability_two_random_records_match": 0.0025,
        "comparisons": [
            {
                "output_column_name": "first_name",
                "comparison_levels": [
                    {
                        "sql_condition": '"first_name_l" IS NULL OR "first_name_r" IS NULL',
                        "is_null_level": True,
                        "label_for_charts": "Null",
                    },
                    {
                        "sql_condition": '"first_name_l" = "first_name_r"',
                        "label_for_charts": "Exact match",
                        "m_probability": 0.9,
                        "u_probability": 0.025,
                    },
                    {
                        "sql_condition": "ELSE",
                        "label_for_charts": "All other",
                        "m_probability": 0.1,
                        "u_probability": 0.975,
                    },
                ],
            }
        ],
    }
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version="v1",
                kind="em",
                blocking_hash="0" * 16,
                settings_json=s1,
                threshold_weight=0.0,
                metrics_json={"f1": 0.8, "precision": 0.85, "recall": 0.75, "mcc": -0.1},
                applied=False,
            )
        )
        sess.add(
            ModelVersion(
                version="v2",
                kind="retrain_round",
                blocking_hash="0" * 16,
                settings_json=s2,
                threshold_weight=0.0,
                metrics_json={"f1": 0.92, "precision": 0.94, "recall": 0.9, "mcc": 0.82},
                applied=True,
            )
        )
        sess.commit()

    # 1. Truth column fallback computes PR/ROC/threshold curves when metrics_json lacks precomputed curves
    curves_auto = get_dashboard_curves(store=temp_project_store)
    assert len(curves_auto.precision_recall) >= 2
    assert len(curves_auto.roc) == len(curves_auto.precision_recall)
    assert len(curves_auto.threshold_selection) == len(curves_auto.precision_recall)
    assert any(pt.y == pytest.approx(1.0) and pt.x == pytest.approx(1.0) for pt in curves_auto.precision_recall)

    # Training mode suppresses truth_col fallback
    curves_train = get_dashboard_curves(store=temp_project_store, evaluation_mode="training")
    assert curves_train.precision_recall == []

    # 2. compare_models populates parameter_diffs with prior and per-level m/u/weight deltas
    cmp_res = compare_models(left_version="v1", right_version="v2", store=temp_project_store)
    assert cmp_res.metric_deltas["f1"] == pytest.approx(0.12)
    assert cmp_res.metric_deltas["mcc"] == pytest.approx(0.92)
    prior = cast("dict[str, Any]", cmp_res.parameter_diffs["probability_two_random_records_match"])
    assert prior["delta"] == pytest.approx(0.0015)
    comps = cast("list[dict[str, Any]]", cmp_res.parameter_diffs["comparisons"])
    assert comps[0]["column"] == "first_name"
    exact = cast("dict[str, Any]", comps[0]["levels"][0])
    assert exact["label"] == "Exact match"
    assert exact["m_left"] == pytest.approx(0.8)
    assert exact["m_right"] == pytest.approx(0.9)
    assert exact["m_delta"] == pytest.approx(0.1)
    assert exact["u_left"] == pytest.approx(0.05)
    assert exact["u_right"] == pytest.approx(0.025)
    assert exact["u_delta"] == pytest.approx(-0.025)
    assert exact["changed"] is True
    w_r = float(exact["weight_right"])
    w_l = float(exact["weight_left"])
    assert exact["weight_delta"] == pytest.approx(w_r - w_l, abs=1e-3)


def test_dashboard_curves_from_clerical_labels_and_error_srcs(temp_project_store: ProjectStore) -> None:
    """Verify get_dashboard_curves computes PR/ROC/threshold_selection from clerical labels in training/auto modes and get_dashboard_errors populates src_l/src_r across all 3 paths."""

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_alpha (unique_id VARCHAR, name VARCHAR, cluster VARCHAR); "
        "INSERT INTO src_alpha VALUES ('1', 'Alice', 'c1'), ('2', 'Bob', 'c2'); "
        "CREATE TABLE src_beta (unique_id VARCHAR, name VARCHAR, cluster VARCHAR); "
        "INSERT INTO src_beta VALUES ('1', 'Alice', 'c2'), ('2', 'Bob', 'c2'); "
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('alpha', '1', 'beta', '1', 4.5), ('alpha', '2', 'beta', '2', -2.5)"
    )
    temp_project_store.write_config(
        {
            "link_mode": "link_only",
            "sources": [
                {"name": "alpha", "table": "src_alpha", "unique_id_col": "unique_id", "truth_col": "cluster"},
                {"name": "beta", "table": "src_beta", "unique_id_col": "unique_id", "truth_col": "cluster"},
            ],
        }
    )

    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version="v1", kind="em", blocking_hash="0" * 16, settings_json={}, threshold_weight=0.0, applied=True
            )
        )
        sess.add(LabelSet(id="ls_tr", name="Training", kind="human"))
        sess.flush()
        sess.add_all(
            [
                Label(
                    id="l_fp",
                    label_set_id="ls_tr",
                    uid_l="1",
                    src_l="alpha",
                    uid_r="1",
                    src_r="beta",
                    clerical_match_score=0.0,
                    reviewer="u",
                    queue_source="random",
                ),
                Label(
                    id="l_fn",
                    label_set_id="ls_tr",
                    uid_l="2",
                    src_l="alpha",
                    uid_r="2",
                    src_r="beta",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="random",
                ),
            ]
        )
        sess.commit()

    # 1. Truth-column errors populate real src_l/src_r
    errs_truth = get_dashboard_errors(store=temp_project_store, evaluation_mode="auto")
    assert errs_truth.total_errors == 2
    assert {(e.left_id, e.src_l, e.right_id, e.src_r, e.error_type) for e in errs_truth.errors} == {
        ("1", "alpha", "1", "beta", "false_positive"),
        ("2", "alpha", "2", "beta", "false_negative"),
    }

    # 2. Training mode computes PR/ROC/threshold_selection curves and clerical-label errors with src_l/src_r
    curves_tr = get_dashboard_curves(store=temp_project_store, evaluation_mode="training")
    assert len(curves_tr.precision_recall) >= 2
    assert len(curves_tr.roc) == len(curves_tr.precision_recall)
    assert len(curves_tr.threshold_selection) == len(curves_tr.precision_recall)

    errs_tr = get_dashboard_errors(store=temp_project_store, evaluation_mode="training")
    assert errs_tr.total_errors == 2
    assert {(e.left_id, e.src_l, e.right_id, e.src_r, e.error_type) for e in errs_tr.errors} == {
        ("1", "alpha", "1", "beta", "false_positive"),
        ("2", "alpha", "2", "beta", "false_negative"),
    }

    # 3. Auto mode without truth_col or holdout falls back to clerical labels for both curves and errors
    temp_project_store.write_config(
        {
            "link_mode": "link_only",
            "sources": [
                {"name": "alpha", "table": "src_alpha", "unique_id_col": "unique_id", "truth_col": "__none__"},
                {"name": "beta", "table": "src_beta", "unique_id_col": "unique_id", "truth_col": "__none__"},
            ],
        }
    )
    curves_auto = get_dashboard_curves(store=temp_project_store, evaluation_mode="auto")
    assert len(curves_auto.precision_recall) >= 2
    assert len(curves_auto.threshold_selection) >= 2
    errs_auto = get_dashboard_errors(store=temp_project_store, evaluation_mode="auto")
    assert errs_auto.total_errors == 2
    assert all(e.src_l == "alpha" and e.src_r == "beta" for e in errs_auto.errors)

    # 4. Holdout path also populates src_l/src_r (and defaults empty source to "default")
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(LabelSet(id="ls_ho_src", name="Holdout", kind="holdout"))
        sess.flush()
        sess.add(
            ReviewRound(
                id="rr_ho_src",
                label_set_id="ls_ho_src",
                model_in_version="v1",
                status="completed",
                record_ids_json=["alpha:::1:::beta:::1", "default:::2:::default:::2"],
                metrics_delta_json={
                    "kind": "holdout_4band",
                    "cutpoints": [-4.0, 0.0, 4.0],
                    "N_h": [0, 1, 0, 1],
                    "pair_band": {"alpha:::1:::beta:::1": 3, "default:::2:::default:::2": 1},
                },
            )
        )
        sess.flush()
        sess.add(
            Label(
                id="ho_1",
                label_set_id="ls_ho_src",
                round_id="rr_ho_src",
                uid_l="1",
                src_l="alpha",
                uid_r="1",
                src_r="beta",
                clerical_match_score=0.0,
                reviewer="u",
                queue_source="holdout",
            )
        )
        sess.add(
            Label(
                id="ho_2",
                label_set_id="ls_ho_src",
                round_id="rr_ho_src",
                uid_l="2",
                src_l="",
                uid_r="2",
                src_r="",
                clerical_match_score=1.0,
                reviewer="u",
                queue_source="holdout",
            )
        )
        sess.commit()
    errs_ho = get_dashboard_errors(store=temp_project_store, evaluation_mode="holdout")
    assert errs_ho.total_errors >= 1
    assert any(e.left_id == "1" and e.src_l == "alpha" and e.src_r == "beta" for e in errs_ho.errors)


@pytest.mark.asyncio
async def test_concurrent_multisource_dashboard_curves_auto_truth_and_live_suspicious_filter(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify 4-way concurrent dashboard/charts requests on 2-source truth_col, charts auto-mode truth priority with labels > 0, and live suspicious_clusters filtering."""
    import asyncio

    from fused_engine.cache import invalidate_cache_sync

    invalidate_cache_sync("charts")
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_alpha (unique_id VARCHAR, name VARCHAR, cluster VARCHAR); "
        "INSERT INTO src_alpha VALUES ('1', 'Alice', 'c1'), ('2', 'Bob', 'c2'); "
        "CREATE TABLE src_beta (unique_id VARCHAR, name VARCHAR, cluster VARCHAR); "
        "INSERT INTO src_beta VALUES ('1', 'Alice', 'c1'), ('2', 'Bob', 'c2'); "
        "CREATE TABLE scored_v1 (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
        "INSERT INTO scored_v1 VALUES ('alpha', '1', 'beta', '1', 5.0, 0.99), ('alpha', '2', 'beta', '2', -3.0, 0.05); "
        "CREATE TABLE clusters_v1 (cluster_id VARCHAR, unique_id VARCHAR); "
        "INSERT INTO clusters_v1 VALUES ('cl_multi', 'alpha:1'), ('cl_multi', 'beta:1'), ('cl_multi', 'alpha:2'), ('cl_single', 'beta:2')"
    )
    temp_project_store.write_config(
        {
            "link_mode": "link_only",
            "sources": [
                {"name": "alpha", "table": "src_alpha", "unique_id_col": "unique_id", "truth_col": "cluster"},
                {"name": "beta", "table": "src_beta", "unique_id_col": "unique_id", "truth_col": "cluster"},
            ],
        }
    )
    stale_cm = {
        "total_clusters": 3,
        "singletons": 0,
        "multi_record_clusters": 3,
        "max_cluster_size": 5,
        "size_histogram": {"5": 1},
        "suspicious_clusters": [
            {"cluster_id": "cl_multi", "size": 5, "reason": "Low internal density"},
            {"cluster_id": "cl_single", "size": 2, "reason": "Singleton after split"},
            {"cluster_id": "cl_dissolved", "size": 4, "reason": "Dissolved"},
        ],
    }
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version="v1",
                kind="em",
                blocking_hash="0" * 16,
                settings_json={"link_type": "link_only"},
                threshold_weight=0.0,
                applied=True,
                metrics_json={"cluster_metrics": stale_cm},
            )
        )
        sess.add(LabelSet(id="ls_mix", name="Mixed", kind="human"))
        sess.flush()
        # Add only a negative non-holdout label so training-only chart would 409/fail, proving auto mode uses truth_col even when lbl_count > 0.
        sess.add(
            Label(
                label_set_id="ls_mix",
                uid_l="2",
                src_l="alpha",
                uid_r="2",
                src_r="beta",
                clerical_match_score=0.0,
                reviewer="u",
                queue_source="random",
            )
        )
        sess.commit()

    r_kpi, r_curves = await asyncio.gather(
        client.get("/api/v1/dashboard/kpis", params={"model_version": "v1"}),
        client.get("/api/v1/dashboard/curves", params={"model_version": "v1"}),
    )
    assert r_kpi.status_code == 200
    assert r_kpi.json()["precision"] == pytest.approx(1.0)
    assert r_curves.status_code == 200
    assert len(r_curves.json()["precision_recall"]) >= 2
    assert len(r_curves.json()["roc"]) >= 2

    r_cm = await client.get("/api/v1/dashboard/cluster-metrics", params={"model_version": "v1"})
    assert r_cm.status_code == 200
    assert r_cm.json()["suspicious_clusters"] == [
        {"cluster_id": "cl_multi", "size": 3, "reason": "Low internal density"}
    ]


@pytest.mark.asyncio
async def test_holdout_blind_lock_ignores_unsure_and_excludes_holdout_from_training_charts(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify unsure labels keep holdout blind-locked, _load_non_holdout_all_rows excludes holdout, and charts use _count_non_holdout_labels."""

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE scored_v1 (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); INSERT INTO scored_v1 VALUES ('1', '2', 2.0, 0.8)"
    )
    comp = {
        "output_column_name": "name",
        "comparison_levels": [
            {"sql_condition": '"name_l" = "name_r"', "m_probability": 0.9, "u_probability": 0.1},
            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
        ],
    }
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version="v1",
                kind="em",
                blocking_hash="0" * 16,
                settings_json={"link_type": "dedupe_only", "unique_id_column_name": "unique_id", "comparisons": [comp]},
                applied=True,
            )
        )
        sess.add(LabelSet(id="ls_ho_blind", name="Holdout", kind="holdout"))
        sess.flush()
        rr = ReviewRound(
            id="rr_ho_blind",
            label_set_id="ls_ho_blind",
            model_in_version="v1",
            status="in_progress",
            record_ids_json=["default:::1:::default:::2", "default:::3:::default:::4"],
        )
        sess.add(rr)
        sess.flush()
        sess.add(
            Label(
                label_set_id="ls_ho_blind",
                round_id="rr_ho_blind",
                uid_l="1",
                src_l="default",
                uid_r="2",
                src_r="default",
                clerical_match_score=1.0,
                reviewer="u",
                queue_source="holdout",
            )
        )
        sess.add(
            Label(
                label_set_id="ls_ho_blind",
                round_id="rr_ho_blind",
                uid_l="3",
                src_l="default",
                uid_r="4",
                src_r="default",
                clerical_match_score=None,
                reviewer="u",
                queue_source="holdout",
            )
        )
        sess.commit()

    r_tr_kpi = await client.get("/api/v1/dashboard/kpis", params={"model_version": "v1", "evaluation_mode": "training"})
    assert r_tr_kpi.status_code == 200
    assert r_tr_kpi.json()["labels_count"] == 0

    r_sp = await client.post("/api/v1/charts/score-pair", json={"uid_l": "1", "uid_r": "2", "model_version": "v1"})
    assert r_sp.status_code == 409
    assert r_sp.json()["code"] == "HOLDOUT_BLIND_LOCKED"

    r_rep_err = await client.get(
        "/api/v1/dashboard/report", params={"model_version": "v1", "include_error_pairs": True}
    )
    assert r_rep_err.status_code == 409
    assert r_rep_err.json()["code"] == "HOLDOUT_BLIND_LOCKED"

    r_err = await client.get("/api/v1/dashboard/errors", params={"model_version": "v1"})
    assert r_err.status_code == 409
    assert r_err.json()["code"] == "HOLDOUT_BLIND_LOCKED"

    for mode in ("auto", "holdout", "training"):
        r_curves = await client.get("/api/v1/dashboard/curves", params={"model_version": "v1", "evaluation_mode": mode})
        assert r_curves.status_code == 200
        assert r_curves.json() == {"precision_recall": [], "roc": [], "threshold_selection": []}


@pytest.mark.asyncio
async def test_dashboard_kpis_typed_fields_and_evaluation_report_endpoint(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify /dashboard/kpis typed fields (round_history, ci_95) and /dashboard/report (DSH-07) offline HTML/Markdown + blind-holdout lock."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_rep (unique_id VARCHAR, name VARCHAR, cluster VARCHAR); "
        "INSERT INTO src_rep VALUES ('1', 'Ada', 'c1'), ('2', 'Ada', 'c1'), ('3', 'Bob', 'c2'), ('4', 'Cara', 'c3'); "
        "CREATE TABLE scored_v1 (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
        "INSERT INTO scored_v1 VALUES ('rep', '1', 'rep', '2', 4.5, 0.96), ('rep', '1', 'rep', '3', 1.0, 0.66), ('rep', '3', 'rep', '4', -5.0, 0.03); "
        "CREATE TABLE clusters_v1 (cluster_id VARCHAR, unique_id VARCHAR); "
        "INSERT INTO clusters_v1 VALUES ('g1', '1'), ('g1', '2'), ('g1', '3'), ('g2', '4')"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "name": "Report Test Project",
            "sources": [{"name": "rep", "truth_col": "cluster"}],
        }
    )
    pb = {"rep:::1:::rep:::2": 3, "rep:::1:::rep:::3": 2, "rep:::3:::rep:::4": 0}
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version="v1",
                kind="em",
                blocking_hash="abcd1234abcd1234",
                threshold_weight=0.0,
                applied=True,
                metrics_json={
                    "f1": 0.67,
                    "cluster_metrics": {
                        "density_summary": {"mean_density": 0.67, "min_density": 0.67, "max_density": 0.67}
                    },
                },
            )
        )
        sess.add(LabelSet(id="ls_h_rep", name="Human", kind="human"))
        sess.add(LabelSet(id="ls_ho_rep", name="Holdout", kind="holdout"))
        sess.flush()
        sess.add(
            ReviewRound(
                id="rr_h1",
                label_set_id="ls_h_rep",
                model_in_version="v1",
                status="completed",
                pool_pair_flips=4,
                pool_flip_rate=0.02,
                record_ids_json=["rep:1:rep:2"],
            )
        )
        sess.add(
            ReviewRound(
                id="rr_ho_rep",
                label_set_id="ls_ho_rep",
                model_in_version="v1",
                status="in_progress",
                record_ids_json=list(pb.keys()),
                metrics_delta_json={
                    "kind": "holdout_4band",
                    "cutpoints": [-4.0, 0.0, 4.0],
                    "N_h": [10, 0, 10, 10],
                    "pair_band": pb,
                },
            )
        )
        sess.flush()
        sess.add(
            Label(
                label_set_id="ls_h_rep",
                round_id="rr_h1",
                uid_l="1",
                src_l="rep",
                uid_r="2",
                src_r="rep",
                clerical_match_score=1.0,
                reviewer="u",
                queue_source="uncertain",
            )
        )
        sess.commit()

    # While blind holdout is in_progress: include_error_pairs=true raises 409 HOLDOUT_BLIND_LOCKED, default aggregate succeeds with 0 error pairs
    r_locked = await client.get("/api/v1/dashboard/report", params={"include_error_pairs": True})
    assert r_locked.status_code == 409
    assert r_locked.json()["code"] == "HOLDOUT_BLIND_LOCKED"

    r_agg = await client.get("/api/v1/dashboard/report")
    assert r_agg.status_code == 200
    assert r_agg.json()["blind_holdout_locked"] is True
    assert r_agg.json()["error_pairs"] == []

    # Complete holdout round and verify HT ci_95, round_history, and full offline report
    with temp_project_store.get_sqlite_session() as sess:
        rr = sess.get(ReviewRound, "rr_ho_rep")
        assert rr is not None
        rr.status = "completed"
        sess.add_all(
            [
                Label(
                    label_set_id="ls_ho_rep",
                    round_id="rr_ho_rep",
                    uid_l="1",
                    src_l="rep",
                    uid_r="2",
                    src_r="rep",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_ho_rep",
                    round_id="rr_ho_rep",
                    uid_l="2",
                    src_l="rep",
                    uid_r="1",
                    src_r="rep",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_ho_rep",
                    round_id="rr_ho_rep",
                    uid_l="1",
                    src_l="rep",
                    uid_r="3",
                    src_r="rep",
                    clerical_match_score=0.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_ho_rep",
                    round_id="rr_ho_rep",
                    uid_l="3",
                    src_l="rep",
                    uid_r="4",
                    src_r="rep",
                    clerical_match_score=0.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
            ]
        )
        sess.commit()

    r_kpi_ho = await client.get("/api/v1/dashboard/kpis", params={"evaluation_mode": "holdout"})
    assert r_kpi_ho.status_code == 200
    kpi_body = r_kpi_ho.json()
    assert kpi_body["evaluation_source"] == "holdout"
    assert len(kpi_body["round_history"]) >= 1
    assert "ci_95" in kpi_body

    r_rep = await client.get("/api/v1/dashboard/report")
    assert r_rep.status_code == 200
    rep = r_rep.json()
    assert rep["project_name"] == "Report Test Project"
    assert rep["blind_holdout_locked"] is False
    assert rep["kpis"]["b3_f1"] > 0.0
    assert rep["holdout_metrics"] is not None
    assert "Report Test Project" in rep["markdown_report"]
    assert "<!DOCTYPE html>" in rep["html_report"]
    assert "https://fonts.googleapis.com" not in rep["html_report"]
    assert len(rep["error_pairs"]) >= 1


@pytest.mark.asyncio
async def test_holdout_linker_tf_evaluation_kpis_errors_and_report(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify holdout Splink linker + TF subset evaluation across /dashboard/{kpis,curves,errors,report} with prefixed UIDs."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_hlk (unique_id VARCHAR, name VARCHAR); INSERT INTO src_hlk VALUES ('1', 'Ada'), ('2', 'Ada'), ('3', 'Ada'), ('4', 'Bob'), ('5', 'Cara'), ('6', 'Dan')"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "name": "Holdout Linker Eval",
            "sources": [{"name": "hlk", "unique_id_col": "unique_id"}],
        }
    )
    comp = {
        "output_column_name": "name",
        "comparison_levels": [
            {
                "sql_condition": '"name_l" IS NULL OR "name_r" IS NULL',
                "label_for_charts": "Null",
                "is_null_level": True,
            },
            {
                "sql_condition": '"name_l" = "name_r"',
                "label_for_charts": "Exact",
                "m_probability": 0.92,
                "u_probability": 0.05,
                "tf_adjustment_column": "name",
            },
            {"sql_condition": "ELSE", "label_for_charts": "Else", "m_probability": 0.08, "u_probability": 0.95},
        ],
    }
    settings = {
        "link_type": "dedupe_only",
        "unique_id_column_name": "unique_id",
        "probability_two_random_records_match": 0.1,
        "blocking_rules_to_generate_predictions": ['l."name" = r."name"'],
        "comparisons": [comp],
    }
    pb = {"hlk:::1:::hlk:::2": 3, "hlk:2:hlk:3": 3, "hlk:::4:::hlk:::5": 0, "hlk:::5:::hlk:::6": 0}
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version="v1",
                kind="em",
                blocking_hash="1111222233334444",
                threshold_weight=0.0,
                applied=True,
                settings_json=settings,
            )
        )
        sess.add(LabelSet(id="ls_hlk", name="Holdout Linker", kind="holdout"))
        sess.flush()
        sess.add(
            ReviewRound(
                id="rr_hlk",
                label_set_id="ls_hlk",
                model_in_version="v1",
                status="completed",
                record_ids_json=list(pb.keys()),
                metrics_delta_json={
                    "kind": "holdout_4band",
                    "cutpoints": [-4.0, 0.0, 4.0],
                    "N_h": [8, 0, 0, 4],
                    "pair_band": pb,
                },
            )
        )
        sess.flush()
        sess.add_all(
            [
                Label(
                    label_set_id="ls_hlk",
                    round_id="rr_hlk",
                    uid_l="hlk:1",
                    src_l="hlk",
                    uid_r="hlk:2",
                    src_r="hlk",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_hlk",
                    round_id="rr_hlk",
                    uid_l="2",
                    src_l="src_hlk",
                    uid_r="3",
                    src_r="src_hlk",
                    clerical_match_score=0.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_hlk",
                    round_id="rr_hlk",
                    uid_l="4",
                    src_l="default",
                    uid_r="5",
                    src_r="default",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_hlk",
                    round_id="rr_hlk",
                    uid_l="5",
                    src_l="hlk",
                    uid_r="6",
                    src_r="hlk",
                    clerical_match_score=0.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
            ]
        )
        sess.commit()

    r_kpi = await client.get("/api/v1/dashboard/kpis", params={"evaluation_mode": "holdout"})
    r_curves = await client.get("/api/v1/dashboard/curves", params={"evaluation_mode": "holdout"})
    r_errs = await client.get("/api/v1/dashboard/errors", params={"evaluation_mode": "holdout"})
    r_rep = await client.get(
        "/api/v1/dashboard/report", params={"evaluation_mode": "holdout", "include_error_pairs": True}
    )
    assert (r_kpi.status_code, r_curves.status_code, r_errs.status_code, r_rep.status_code) == (200, 200, 200, 200)
    assert r_kpi.json()["evaluation_source"] == "holdout"
    assert len(r_curves.json()["precision_recall"]) >= 1
    assert r_errs.json()["total_errors"] >= 1
    assert r_rep.json()["holdout_metrics"] is not None
    assert len(r_rep.json()["error_pairs"]) >= 1


@pytest.mark.asyncio
async def test_evaluation_report_destination_path_writes_and_guards(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify GET /api/v1/dashboard/report writes UTF-8 files to destination_path and rejects unsafe paths."""
    r_md = await client.get("/api/v1/dashboard/report", params={"destination_path": "eval_summary.md", "format": "md"})
    assert r_md.status_code == 200
    rel_out = temp_project_store.project_dir / "exports" / "eval_summary.md"
    assert rel_out.is_file()
    md_text = rel_out.read_text(encoding="utf-8")
    assert md_text == r_md.json()["markdown_report"]
    assert "# FUSE Evaluation Report" in md_text

    ext_html = tmp_path / "external_report.html"
    r_html = await client.get("/api/v1/dashboard/report", params={"destination_path": str(ext_html), "format": "html"})
    assert r_html.status_code == 200
    assert ext_html.is_file()
    html_text = ext_html.read_text(encoding="utf-8")
    assert html_text == r_html.json()["html_report"]
    assert "<!DOCTYPE html>" in html_text

    for bad_params in (
        {"destination_path": "../escape.md", "format": "md"},
        {"destination_path": "wrong_ext.exe", "format": "html"},
        {"destination_path": str(temp_project_store.project_dir / "outside_exports.html"), "format": "html"},
    ):
        r_bad = await client.get("/api/v1/dashboard/report", params=bad_params)
        assert (r_bad.status_code, r_bad.json()["code"]) == (422, "INVALID_REPORT_DESTINATION")


@pytest.mark.asyncio
async def test_dashboard_kpis_unscored_model_with_truth_col_never_masquerades_as_ground_truth(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify unscored model with ground-truth truth_col clears biased training metrics_json instead of reporting ground_truth or model_metrics."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_people (unique_id VARCHAR, name VARCHAR, cluster VARCHAR); INSERT INTO src_people VALUES ('1', 'Ada', 'c1'), ('2', 'Ada', 'c1'), ('3', 'Bob', 'c2')"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "people", "unique_id_col": "unique_id", "truth_col": "cluster"}],
        }
    )
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version="v2",
                kind="labels",
                blocking_hash="0" * 16,
                threshold_weight=0.0,
                applied=True,
                metrics_json={"f1": 0.99, "precision": 0.99, "recall": 0.99},
            )
        )
        sess.commit()

    r_kpi = await client.get("/api/v1/dashboard/kpis", params={"model_version": "v2"})
    assert r_kpi.status_code == 200
    body = r_kpi.json()
    assert body["evaluation_source"] == "none"
    assert body["f1"] == pytest.approx(0.0)


def test_load_sqlite_label_rows_unsure_override_and_source_case_canonical_dedup(
    temp_project_store: ProjectStore,
) -> None:
    """Verify load_sqlite_label_rows suppresses Unsure-overridden labels and deduplicates default/src_/norm_/case/reversed pairs."""
    from datetime import UTC, datetime, timedelta

    t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "link_mode": "dedupe_only", "sources": [{"name": "customers"}]}
    )
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(LabelSet(id="ls_imp_d", name="Imported", kind="imported"))
        sess.add(LabelSet(id="ls_hum_d", name="Human", kind="human"))
        sess.flush()
        sess.add(
            Label(
                id="l_imp_12",
                label_set_id="ls_imp_d",
                uid_l="1",
                src_l="customers",
                uid_r="2",
                src_r="customers",
                clerical_match_score=1.0,
                reviewer="imp",
                queue_source="imported",
                created_at=t0,
            )
        )
        sess.add(
            Label(
                id="l_hum_12_unsure",
                label_set_id="ls_hum_d",
                uid_l="1",
                src_l="default",
                uid_r="2",
                src_r="default",
                clerical_match_score=None,
                reviewer="hum",
                queue_source="uncertain",
                created_at=t0 + timedelta(seconds=1),
            )
        )
        sess.add(
            Label(
                id="l_ora_34",
                label_set_id="ls_hum_d",
                uid_l="3",
                src_l="customers",
                uid_r="4",
                src_r="customers",
                clerical_match_score=1.0,
                reviewer="simulation_oracle",
                queue_source="simulation",
                created_at=t0,
            )
        )
        sess.add(
            Label(
                id="l_hum_43_neg",
                label_set_id="ls_hum_d",
                uid_l="4",
                src_l="default",
                uid_r="3",
                src_r="src_customers",
                clerical_match_score=0.0,
                reviewer="hum",
                queue_source="uncertain",
                created_at=t0 + timedelta(seconds=2),
            )
        )
        sess.commit()

        dedupe_rows = load_sqlite_label_rows(sess, "ls_hum_d")
    assert len(dedupe_rows) == 1
    assert {str(dedupe_rows[0][0]), str(dedupe_rows[0][1])} == {"3", "4"}
    assert float(dedupe_rows[0][2]) == pytest.approx(0.0)

    temp_project_store.write_config(
        {**temp_project_store.read_config(), "link_mode": "link_only", "sources": [{"name": "CRM"}, {"name": "ERP"}]}
    )
    with temp_project_store.get_sqlite_session() as sess:
        sess.query(Label).delete()
        sess.query(LabelSet).delete()
        sess.flush()
        sess.add(LabelSet(id="ls_imp_ms", name="ImpMS", kind="imported"))
        sess.add(LabelSet(id="ls_hum_ms", name="HumMS", kind="human"))
        sess.flush()
        sess.add(
            Label(
                id="l_ms_imp",
                label_set_id="ls_imp_ms",
                uid_l="10",
                src_l="crm",
                uid_r="20",
                src_r="erp",
                clerical_match_score=1.0,
                reviewer="imp",
                queue_source="imported",
                created_at=t0 + timedelta(seconds=5),
            )
        )
        sess.add(
            Label(
                id="l_ms_hum",
                label_set_id="ls_hum_ms",
                uid_l="20",
                src_l="NORM_ERP",
                uid_r="10",
                src_r="SRC_CRM",
                clerical_match_score=0.0,
                reviewer="hum",
                queue_source="manual",
                created_at=t0,
            )
        )
        sess.commit()

        ms_rows = load_sqlite_label_rows(sess, "ls_hum_ms")
    assert len(ms_rows) == 1
    assert float(ms_rows[0][2]) == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_clerical_labels_outside_pool_band_scored_via_unfloored_linker(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify clerical KPIs, curves, and errors score pairs outside the +-6 review_pool band via unfloored Linker when full scored_src is absent."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_cler (unique_id VARCHAR, name VARCHAR); INSERT INTO src_cler VALUES ('1', 'Ada Lovelace'), ('2', 'Ada Lovelace'), ('3', 'Ada Lovelace'), ('4', 'Bob Jones')"
    )
    bhash = "h_cler_unfl_0001"
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "cler", "unique_id_col": "unique_id"}],
            "active_blocking_hash": bhash,
        }
    )

    pool_dir = temp_project_store.pairs_dir / bhash / "pool"
    pool_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"unique_id_l": ["3"], "unique_id_r": ["4"], "match_weight": [-2.0]}),
        pool_dir / "review_pool_v1.parquet",
    )

    comp = {
        "output_column_name": "name",
        "comparison_levels": [
            {"sql_condition": '"name_l" IS NULL OR "name_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"name_l" = "name_r"', "m_probability": 0.99, "u_probability": 0.001},
            {"sql_condition": "ELSE", "m_probability": 0.01, "u_probability": 0.999},
        ],
    }
    settings = {
        "link_type": "dedupe_only",
        "unique_id_column_name": "unique_id",
        "probability_two_random_records_match": 0.5,
        "comparisons": [comp],
    }
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(LabelSet(id="ls_cler_unfl", name="ClericalUnfloored", kind="human"))
        sess.flush()
        sess.add(
            ModelVersion(
                version="v1",
                kind="labels",
                blocking_hash=bhash,
                threshold_weight=0.0,
                label_set_id="ls_cler_unfl",
                applied=True,
                settings_json=settings,
            )
        )
        sess.add(
            Label(
                id="cl_pos_hi",
                label_set_id="ls_cler_unfl",
                uid_l="1",
                src_l="cler",
                uid_r="2",
                src_r="cler",
                clerical_match_score=1.0,
                reviewer="u",
                queue_source="imported",
            )
        )
        sess.add(
            Label(
                id="cl_neg_lo",
                label_set_id="ls_cler_unfl",
                uid_l="3",
                src_l="cler",
                uid_r="4",
                src_r="cler",
                clerical_match_score=0.0,
                reviewer="u",
                queue_source="uncertain",
            )
        )
        sess.commit()

    r_kpi = await client.get("/api/v1/dashboard/kpis", params={"model_version": "v1", "evaluation_mode": "training"})
    assert r_kpi.status_code == 200
    assert r_kpi.json()["evaluation_source"] == "clerical_labels"
    assert r_kpi.json()["recall"] == pytest.approx(1.0)
    assert r_kpi.json()["f1"] == pytest.approx(1.0)

    r_curves = await client.get(
        "/api/v1/dashboard/curves", params={"model_version": "v1", "evaluation_mode": "training"}
    )
    assert r_curves.status_code == 200
    assert any(pt["x"] == pytest.approx(1.0) for pt in r_curves.json()["precision_recall"])

    r_errs = await client.get("/api/v1/dashboard/errors", params={"model_version": "v1", "evaluation_mode": "training"})
    assert r_errs.status_code == 200
    assert r_errs.json()["total_errors"] == 0


@pytest.mark.asyncio
async def test_cluster_metrics_cache_hit_persist_and_invalidation(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify /dashboard/cluster-metrics serves cached ModelVersion.metrics_json on hit and invalidates on threshold, artifact, or version change."""
    from unittest.mock import patch

    con = temp_project_store.get_duckdb_connection()
    pq_v1 = temp_project_store.cache_dir / "clusters_v0001.parquet"
    temp_project_store.write_parquet_atomic(
        "SELECT 'c1' AS cluster_id, 1 AS unique_id UNION ALL SELECT 'c1', 2 UNION ALL SELECT 'c2', 3",
        pq_v1,
        con=con,
        mount_view_as="clusters_v0001",
    )
    con.execute('CREATE OR REPLACE VIEW clusters AS SELECT cluster_id, unique_id FROM "clusters_v0001"')

    seed_cm = {
        "density_summary": {"mean_density": 0.9, "min_density": 0.8, "max_density": 1.0},
        "suspicious_clusters": [
            {"cluster_id": "c1", "size": 99, "reason": "low_density"},
            {"cluster_id": "c_gone", "size": 4, "reason": "dissolved"},
        ],
    }
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash="0" * 16,
                threshold_weight=1.5,
                applied=True,
                metrics_json={"cluster_metrics": seed_cm},
            )
        )
        sess.commit()

    # 1. Cold/unstamped call recomputes, filters live suspicious clusters, and persists fresh cache.
    r1 = await client.get("/api/v1/dashboard/cluster-metrics")
    assert r1.status_code == 200
    expected_v1 = {
        "total_clusters": 2,
        "singletons": 1,
        "multi_record_clusters": 1,
        "max_cluster_size": 2,
        "size_histogram": {"1": 1, "2": 1},
        "suspicious_clusters": [{"cluster_id": "c1", "size": 2, "reason": "low_density"}],
        "density_summary": {"mean_density": 0.9, "min_density": 0.8, "max_density": 1.0},
        "ktruss_hairball_count": 0,
        "min_maxst_confidence": None,
    }
    assert r1.json() == expected_v1

    # 2. Warm hit must NOT call summarize_cluster_sizes in DuckDB.
    with patch(
        "fused_engine.api.routers.dashboard_curves.summarize_cluster_sizes",
        side_effect=AssertionError("expected cache hit"),
    ):
        r2 = await client.get("/api/v1/dashboard/cluster-metrics")
    assert r2.status_code == 200
    assert r2.json() == expected_v1

    # 3. Threshold change invalidates cache and recomputes once, then hits cache again.
    with temp_project_store.get_sqlite_session() as sess:
        mv = sess.get(ModelVersion, "v0001")
        assert mv is not None
        mv.threshold_weight = 3.0
        sess.add(mv)
        sess.commit()
    from fused_engine.cluster.runner import summarize_cluster_sizes

    with patch(
        "fused_engine.api.routers.dashboard_curves.summarize_cluster_sizes", wraps=summarize_cluster_sizes
    ) as spy_sum:
        r3 = await client.get("/api/v1/dashboard/cluster-metrics")
        assert r3.status_code == 200
        assert spy_sum.call_count == 1
    with patch(
        "fused_engine.api.routers.dashboard_curves.summarize_cluster_sizes",
        side_effect=AssertionError("expected cache hit after threshold refresh"),
    ):
        r4 = await client.get("/api/v1/dashboard/cluster-metrics")
        assert r4.status_code == 200

    # 4. Atomic Parquet replacement with identical row count (3 rows -> 1 cluster of 3) invalidates cache.
    temp_project_store.write_parquet_atomic(
        "SELECT 'c1' AS cluster_id, 1 AS unique_id UNION ALL SELECT 'c1', 2 UNION ALL SELECT 'c1', 3",
        pq_v1,
        con=con,
        mount_view_as="clusters_v0001",
    )
    r5 = await client.get("/api/v1/dashboard/cluster-metrics")
    assert r5.status_code == 200
    assert r5.json()["total_clusters"] == 1
    assert r5.json()["max_cluster_size"] == 3
    assert r5.json()["suspicious_clusters"] == [{"cluster_id": "c1", "size": 3, "reason": "low_density"}]

    # 5. Distinct model version does not reuse v0001 cache.
    pq_v2 = temp_project_store.cache_dir / "clusters_v0002.parquet"
    temp_project_store.write_parquet_atomic(
        "SELECT 'a' AS cluster_id, 1 AS unique_id UNION ALL SELECT 'b', 2 UNION ALL SELECT 'c', 3 UNION ALL SELECT 'd', 4",
        pq_v2,
        con=con,
        mount_view_as="clusters_v0002",
    )
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(ModelVersion(version="v0002", kind="em", blocking_hash="0" * 16, threshold_weight=1.5, applied=False))
        sess.commit()
    r_v2 = await client.get("/api/v1/dashboard/cluster-metrics", params={"model_version": "v0002"})
    assert r_v2.status_code == 200
    assert r_v2.json()["total_clusters"] == 4
    assert r_v2.json()["singletons"] == 4


@pytest.mark.asyncio
async def test_dashboard_holdout_staleness_blocking_hash_and_source_row_counts_with_h1_ci(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify H2+X3 skip stale holdout in auto mode, flag holdout_stale in explicit holdout/report, and surface H1 asymmetric ci_95."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_st (unique_id VARCHAR, name VARCHAR); INSERT INTO src_st VALUES ('1', 'Ada'), ('2', 'Ada'), ('3', 'Bob'), ('4', 'Bob'), ('5', 'Cara'), ('6', 'Dan')"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "st", "unique_id_col": "unique_id"}],
            "link_mode": "dedupe_only",
        }
    )
    comp = {
        "output_column_name": "name",
        "comparison_levels": [
            {"sql_condition": '"name_l" IS NULL OR "name_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"name_l" = "name_r"', "m_probability": 0.95, "u_probability": 0.02},
            {"sql_condition": "ELSE", "m_probability": 0.05, "u_probability": 0.98},
        ],
    }
    st_settings = {
        "link_type": "dedupe_only",
        "unique_id_column_name": "unique_id",
        "probability_two_random_records_match": 0.1,
        "comparisons": [comp],
    }
    pb = {"st:::1:::st:::2": 3, "st:::3:::st:::4": 3, "st:::5:::st:::6": 0, "st:::1:::st:::5": 0}
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version="v1",
                kind="em",
                blocking_hash="aaaa1111bbbb2222",
                threshold_weight=0.0,
                applied=True,
                settings_json=st_settings,
            )
        )
        sess.add(
            ModelVersion(
                version="v2",
                kind="em",
                blocking_hash="cccc3333dddd4444",
                threshold_weight=0.0,
                applied=False,
                settings_json=st_settings,
            )
        )
        sess.add(LabelSet(id="ls_st", name="HoldoutStale", kind="holdout"))
        sess.flush()
        sess.add(
            ReviewRound(
                id="rr_st",
                label_set_id="ls_st",
                model_in_version="v1",
                status="completed",
                record_ids_json=list(pb.keys()),
                metrics_delta_json={
                    "kind": "holdout_4band",
                    "cutpoints": [-4.0, 0.0, 4.0],
                    "N_h": [10_000, 0, 0, 2],
                    "pair_band": pb,
                    "blocking_hash": "aaaa1111bbbb2222",
                    "source_row_counts": {"st": 6},
                },
            )
        )
        sess.flush()
        sess.add_all(
            [
                Label(
                    label_set_id="ls_st",
                    round_id="rr_st",
                    uid_l="1",
                    src_l="st",
                    uid_r="2",
                    src_r="st",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_st",
                    round_id="rr_st",
                    uid_l="3",
                    src_l="st",
                    uid_r="4",
                    src_r="st",
                    clerical_match_score=0.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_st",
                    round_id="rr_st",
                    uid_l="5",
                    src_l="st",
                    uid_r="6",
                    src_r="st",
                    clerical_match_score=0.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_st",
                    round_id="rr_st",
                    uid_l="1",
                    src_l="st",
                    uid_r="5",
                    src_r="st",
                    clerical_match_score=0.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
            ]
        )
        sess.commit()

    # Fresh model v1: auto selects holdout, holdout_stale=False, H1 returns f1_ci95=None with asymmetric ci_95
    r_fresh = await client.get("/api/v1/dashboard/kpis", params={"model_version": "v1"})
    assert r_fresh.status_code == 200
    bf = r_fresh.json()
    assert bf["evaluation_source"] == "holdout"
    assert bf["holdout_stale"] is False
    assert bf["holdout_stale_reason"] is None
    assert bf["response_rate"] == pytest.approx(1.0)
    assert bf["n_unsure"] == 0
    assert bf["f1_ci95"] is None
    assert bf["ci_95"] is not None
    assert bf["ci_95"]["lower"] < bf["f1"]

    # H2: model v2 has different blocking_hash -> auto skips stale holdout; explicit holdout flags holdout_stale=True
    r_auto_v2 = await client.get("/api/v1/dashboard/kpis", params={"model_version": "v2"})
    assert r_auto_v2.status_code == 200
    assert r_auto_v2.json()["evaluation_source"] != "holdout"

    r_exp_v2 = await client.get("/api/v1/dashboard/kpis", params={"model_version": "v2", "evaluation_mode": "holdout"})
    assert r_exp_v2.status_code == 200
    b2 = r_exp_v2.json()
    assert b2["evaluation_source"] == "holdout"
    assert b2["holdout_stale"] is True
    assert "blocking rules changed" in str(b2["holdout_stale_reason"])

    # X3: mutating source row count invalidates holdout even for v1 (matching blocking_hash)
    con.execute("INSERT INTO src_st VALUES ('7', 'Eve')")
    temp_project_store.update_table_count("src_st", 7)
    r_auto_rc = await client.get("/api/v1/dashboard/kpis", params={"model_version": "v1"})
    assert r_auto_rc.status_code == 200
    assert r_auto_rc.json()["evaluation_source"] != "holdout"

    r_rep_rc = await client.get(
        "/api/v1/dashboard/report", params={"model_version": "v1", "evaluation_mode": "holdout"}
    )
    assert r_rep_rc.status_code == 200
    rep = r_rep_rc.json()
    assert rep["kpis"]["holdout_stale"] is True
    assert "row counts changed" in str(rep["kpis"]["holdout_stale_reason"])
    assert rep["holdout_metrics"]["holdout_stale"] is True
    assert rep["holdout_metrics"]["ci_95"] is not None


@pytest.mark.asyncio
async def test_dashboard_report_auto_prefers_older_fresh_holdout_over_newer_stale_round(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify GET /dashboard/report in auto mode agrees with /dashboard/kpis when a newer stale holdout coexists with an older fresh round."""
    from datetime import UTC, datetime, timedelta

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_ag (unique_id VARCHAR, name VARCHAR); INSERT INTO src_ag VALUES ('1', 'Ada'), ('2', 'Ada'), ('3', 'Bob'), ('4', 'Bob')"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "ag", "unique_id_col": "unique_id"}],
            "link_mode": "dedupe_only",
        }
    )
    comp = {
        "output_column_name": "name",
        "comparison_levels": [
            {"sql_condition": '"name_l" IS NULL OR "name_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"name_l" = "name_r"', "m_probability": 0.95, "u_probability": 0.02},
            {"sql_condition": "ELSE", "m_probability": 0.05, "u_probability": 0.98},
        ],
    }
    ag_settings = {
        "link_type": "dedupe_only",
        "unique_id_column_name": "unique_id",
        "probability_two_random_records_match": 0.1,
        "comparisons": [comp],
    }
    pb = {"ag:::1:::ag:::2": 3, "ag:::3:::ag:::4": 3}
    t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version="v1",
                kind="em",
                blocking_hash="fresh111122223333",
                threshold_weight=0.0,
                applied=True,
                settings_json=ag_settings,
            )
        )
        sess.add(LabelSet(id="ls_ag_fresh", name="FreshHO", kind="holdout", created_at=t0))
        sess.add(LabelSet(id="ls_ag_stale", name="StaleHO", kind="holdout", created_at=t0 + timedelta(minutes=5)))
        sess.flush()
        sess.add(
            ReviewRound(
                id="rr_ag_fresh",
                label_set_id="ls_ag_fresh",
                model_in_version="v1",
                status="completed",
                started_at=t0,
                record_ids_json=list(pb.keys()),
                metrics_delta_json={
                    "kind": "holdout_4band",
                    "cutpoints": [-4.0, 0.0, 4.0],
                    "N_h": [0, 0, 0, 2],
                    "pair_band": pb,
                    "blocking_hash": "fresh111122223333",
                    "source_row_counts": {"ag": 4},
                },
            )
        )
        sess.add(
            ReviewRound(
                id="rr_ag_stale",
                label_set_id="ls_ag_stale",
                model_in_version="v1",
                status="completed",
                started_at=t0 + timedelta(minutes=5),
                record_ids_json=list(pb.keys()),
                metrics_delta_json={
                    "kind": "holdout_4band",
                    "cutpoints": [-4.0, 0.0, 4.0],
                    "N_h": [0, 0, 0, 2],
                    "pair_band": pb,
                    "blocking_hash": "stale999988887777",
                    "source_row_counts": {"ag": 4},
                },
            )
        )
        sess.flush()
        sess.add_all(
            [
                Label(
                    label_set_id="ls_ag_fresh",
                    round_id="rr_ag_fresh",
                    uid_l="1",
                    src_l="ag",
                    uid_r="2",
                    src_r="ag",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_ag_fresh",
                    round_id="rr_ag_fresh",
                    uid_l="3",
                    src_l="ag",
                    uid_r="4",
                    src_r="ag",
                    clerical_match_score=0.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_ag_stale",
                    round_id="rr_ag_stale",
                    uid_l="1",
                    src_l="ag",
                    uid_r="2",
                    src_r="ag",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_ag_stale",
                    round_id="rr_ag_stale",
                    uid_l="3",
                    src_l="ag",
                    uid_r="4",
                    src_r="ag",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
            ]
        )
        sess.commit()

    r_rep = await client.get("/api/v1/dashboard/report", params={"model_version": "v1"})
    assert r_rep.status_code == 200
    rep = r_rep.json()
    assert rep["evaluation_source"] == "holdout"
    assert rep["kpis"]["holdout_stale"] is False
    assert rep["holdout_metrics"]["round_id"] == "rr_ag_fresh"
    assert rep["holdout_metrics"]["holdout_stale"] is False
    assert rep["total_errors"] == 1


def _seed_h5_holdout_project(
    store: ProjectStore, *, settings_json: dict[str, Any], n_h: list[int], pair_band: dict[str, int], tag: str
) -> str:
    con = store.get_duckdb_connection()
    con.execute(
        f"CREATE OR REPLACE TABLE src_{tag} (unique_id VARCHAR, name VARCHAR); "
        f"INSERT INTO src_{tag} VALUES ('1', 'Ada'), ('2', 'Ada'), ('3', 'Bob'), ('4', 'Cara'); "
        f"CREATE OR REPLACE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
        f"INSERT INTO scored_pairs VALUES ('{tag}', '1', '{tag}', '2', 5.0, 0.96), ('{tag}', '3', '{tag}', '4', -5.0, 0.03);"
    )
    store.write_config(
        {**store.read_config(), "sources": [{"name": tag, "unique_id_col": "unique_id"}], "link_mode": "dedupe_only"}
    )
    rid = f"rr_h5_{tag}"
    lsid = f"ls_h5_{tag}"
    with store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version=f"v_{tag}",
                kind="em",
                blocking_hash="h555111122223333",
                threshold_weight=0.0,
                applied=True,
                settings_json=settings_json,
            )
        )
        sess.add(LabelSet(id=lsid, name=f"HO_{tag}", kind="holdout"))
        sess.flush()
        sess.add(
            ReviewRound(
                id=rid,
                label_set_id=lsid,
                model_in_version=f"v_{tag}",
                status="completed",
                record_ids_json=[f"{tag}:::1:::{tag}:::2", f"{tag}:::3:::{tag}:::4"],
                metrics_delta_json={
                    "kind": "holdout_4band",
                    "cutpoints": [-4.0, 0.0, 4.0],
                    "N_h": n_h,
                    "pair_band": pair_band,
                    "blocking_hash": "h555111122223333",
                    "source_row_counts": {tag: 4},
                },
            )
        )
        sess.flush()
        sess.add_all(
            [
                Label(
                    label_set_id=lsid,
                    round_id=rid,
                    uid_l="1",
                    src_l=tag,
                    uid_r="2",
                    src_r=tag,
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id=lsid,
                    round_id=rid,
                    uid_l="3",
                    src_l=tag,
                    uid_r="4",
                    src_r=tag,
                    clerical_match_score=0.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
            ]
        )
        sess.commit()
    return rid


_H5_LINKER_SETTINGS: dict[str, Any] = {
    "link_type": "dedupe_only",
    "unique_id_column_name": "unique_id",
    "probability_two_random_records_match": 0.1,
    "comparisons": [
        {
            "output_column_name": "name",
            "comparison_levels": [
                {"sql_condition": '"name_l" IS NULL OR "name_r" IS NULL', "is_null_level": True},
                {"sql_condition": '"name_l" = "name_r"', "m_probability": 0.95, "u_probability": 0.02},
                {"sql_condition": "ELSE", "m_probability": 0.05, "u_probability": 0.98},
            ],
        }
    ],
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case_tag", "settings_json", "n_h", "pair_band"),
    [
        ("lnk_partial", _H5_LINKER_SETTINGS, [10, 0, 0, 10], {"lnk_partial:::1:::lnk_partial:::2": 3}),
        ("lnk_empty", _H5_LINKER_SETTINGS, [10, 0, 0, 10], {}),
        ("fb_partial", {}, [10, 0, 0, 10], {"fb_partial:::1:::fb_partial:::2": 3}),
        ("fb_empty", {}, [10, 0, 0, 10], {}),
        (
            "lnk_zero_nh",
            _H5_LINKER_SETTINGS,
            [10, 0, 0, 0],
            {"lnk_zero_nh:::1:::lnk_zero_nh:::2": 3, "lnk_zero_nh:::3:::lnk_zero_nh:::4": 0},
        ),
        ("fb_zero_nh", {}, [10, 0, 0, 0], {"fb_zero_nh:::1:::fb_zero_nh:::2": 3, "fb_zero_nh:::3:::fb_zero_nh:::4": 0}),
    ],
)
async def test_dashboard_h5_invalid_holdout_bands_returns_422_across_all_endpoints(
    client: AsyncClient,
    temp_project_store: ProjectStore,
    case_tag: str,
    settings_json: dict[str, Any],
    n_h: list[int],
    pair_band: dict[str, int],
) -> None:
    """Verify H5 rejects missing/partial pair_band or non-positive N_h with 422 HOLDOUT_INVALID_BANDS across /kpis, /curves, /errors, and /report on both Linker and scored-fallback paths."""
    rid = _seed_h5_holdout_project(
        temp_project_store, settings_json=settings_json, n_h=n_h, pair_band=pair_band, tag=case_tag
    )
    params = {"model_version": f"v_{case_tag}", "evaluation_mode": "holdout", "holdout_round_id": rid}
    for ep in (
        "/api/v1/dashboard/kpis",
        "/api/v1/dashboard/curves",
        "/api/v1/dashboard/errors",
        "/api/v1/dashboard/report",
    ):
        resp = await client.get(ep, params=params)
        assert resp.status_code == 422, f"{ep} ({case_tag}) returned {resp.status_code}: {resp.text}"
        assert resp.json()["code"] == "HOLDOUT_INVALID_BANDS"


@pytest.mark.asyncio
@pytest.mark.parametrize(("case_tag", "settings_json"), [("imp_lnk", _H5_LINKER_SETTINGS), ("imp_fb", {})])
async def test_dashboard_h5_unstratified_imported_holdout_remains_valid(
    client: AsyncClient, temp_project_store: ProjectStore, case_tag: str, settings_json: dict[str, Any]
) -> None:
    """Verify unstratified imported holdout (empty N_h and empty pair_band) still evaluates cleanly with 200 OK on both Linker and scored-fallback paths."""
    rid = _seed_h5_holdout_project(temp_project_store, settings_json=settings_json, n_h=[], pair_band={}, tag=case_tag)
    params = {"model_version": f"v_{case_tag}", "evaluation_mode": "holdout", "holdout_round_id": rid}
    r_kpi = await client.get("/api/v1/dashboard/kpis", params=params)
    assert r_kpi.status_code == 200
    assert r_kpi.json()["evaluation_source"] == "holdout"
    assert r_kpi.json()["f1"] == pytest.approx(1.0)
    r_curves = await client.get("/api/v1/dashboard/curves", params=params)
    assert r_curves.status_code == 200
    assert len(r_curves.json()["precision_recall"]) >= 1
    r_errs = await client.get("/api/v1/dashboard/errors", params=params)
    assert r_errs.status_code == 200
    assert r_errs.json()["total_errors"] == 0


def _seed_manski_ci_holdout_project(store: ProjectStore, *, include_unsure: bool, use_linker: bool, tag: str) -> str:
    con = store.get_duckdb_connection()
    con.execute(
        f"CREATE OR REPLACE TABLE src_{tag} (unique_id VARCHAR, name VARCHAR); "
        f"INSERT INTO src_{tag} VALUES "
        f"('1','Ada'),('2','Ada'),('3','Ada'),('4','Ada'),('5','Ada'),('6','Ada'),"
        f"('7','Bob'),('8','Cara'),('9','Dan'),('10','Eve'),('11','Fay'),('12','Gus'); "
        f"CREATE OR REPLACE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
        f"INSERT INTO scored_pairs VALUES "
        f"('{tag}','1','{tag}','2',5.0,0.96),('{tag}','3','{tag}','4',5.0,0.96),('{tag}','5','{tag}','6',5.0,0.96),"
        f"('{tag}','7','{tag}','8',-5.0,0.03),('{tag}','9','{tag}','10',-5.0,0.03),('{tag}','11','{tag}','12',-5.0,0.03);"
    )
    store.write_config(
        {**store.read_config(), "sources": [{"name": tag, "unique_id_col": "unique_id"}], "link_mode": "dedupe_only"}
    )
    rid, lsid = f"rr_m_{tag}", f"ls_m_{tag}"
    pairs: list[tuple[str, str, int, float | None]] = [
        ("1", "2", 3, 1.0),
        ("3", "4", 3, 0.0),
        ("7", "8", 0, 0.0),
        ("9", "10", 0, 1.0),
    ]
    if include_unsure:
        pairs.extend([("5", "6", 3, None), ("11", "12", 0, None)])
    pair_band = {f"{tag}:::{ul}:::{tag}:::{ur}": b for ul, ur, b, _ in pairs}
    with store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version=f"v_{tag}",
                kind="em",
                blocking_hash="aaaa1111bbbb2222",
                threshold_weight=0.0,
                applied=True,
                settings_json=_H5_LINKER_SETTINGS if use_linker else {},
            )
        )
        sess.add(LabelSet(id=lsid, name=f"HO_{tag}", kind="holdout"))
        sess.flush()
        sess.add(
            ReviewRound(
                id=rid,
                label_set_id=lsid,
                model_in_version=f"v_{tag}",
                status="completed",
                record_ids_json=list(pair_band),
                metrics_delta_json={
                    "kind": "holdout_4band",
                    "cutpoints": [-4.0, 0.0, 4.0],
                    "N_h": [100, 0, 0, 50],
                    "pair_band": pair_band,
                    "blocking_hash": "aaaa1111bbbb2222",
                    "source_row_counts": {tag: 12},
                },
            )
        )
        sess.flush()
        sess.add_all(
            [
                Label(
                    label_set_id=lsid,
                    round_id=rid,
                    uid_l=ul,
                    src_l=tag,
                    uid_r=ur,
                    src_r=tag,
                    clerical_match_score=sc,
                    reviewer="u",
                    queue_source="holdout",
                )
                for ul, ur, _, sc in pairs
            ]
        )
        sess.commit()
    return rid


@pytest.mark.asyncio
@pytest.mark.parametrize(("tag", "use_linker"), [("lnk", True), ("fb", False)])
async def test_dashboard_kpis_and_report_manski_unsure_bounds_and_pr_cis(
    client: AsyncClient, temp_project_store: ProjectStore, tag: str, use_linker: bool
) -> None:
    """Verify Manski Unsure bounds and HT Precision/Recall 95% CIs on /kpis and /report for both Linker and scored-fallback paths."""
    rid_dec = _seed_manski_ci_holdout_project(
        temp_project_store, include_unsure=False, use_linker=use_linker, tag=f"{tag}_d"
    )
    p_dec = {"model_version": f"v_{tag}_d", "evaluation_mode": "holdout", "holdout_round_id": rid_dec}
    kpi_dec = (await client.get("/api/v1/dashboard/kpis", params=p_dec)).json()
    assert kpi_dec["n_unsure"] == 0
    assert kpi_dec["f1_manski_lower"] is None
    assert kpi_dec["f1_manski_upper"] is None
    assert kpi_dec["precision_ci_95"] is not None
    assert kpi_dec["recall_ci_95"] is not None
    assert (
        0.0 <= kpi_dec["precision_ci_95"]["lower"] <= kpi_dec["precision"] <= kpi_dec["precision_ci_95"]["upper"] <= 1.0
    )
    assert 0.0 <= kpi_dec["recall_ci_95"]["lower"] <= kpi_dec["recall"] <= kpi_dec["recall_ci_95"]["upper"] <= 1.0

    rid_uns = _seed_manski_ci_holdout_project(
        temp_project_store, include_unsure=True, use_linker=use_linker, tag=f"{tag}_u"
    )
    p_uns = {"model_version": f"v_{tag}_u", "evaluation_mode": "holdout", "holdout_round_id": rid_uns}
    kpi_uns = (await client.get("/api/v1/dashboard/kpis", params=p_uns)).json()
    assert kpi_uns["n_unsure"] == 2
    # Band 0: N0=100, n_tot=3 (1 TN, 1 FN, 1 unsure pred0) => w0=100/3; Band 3: N3=50, n_tot=3 (1 TP, 1 FP, 1 unsure pred1) => w3=50/3
    w0, w3 = 100.0 / 3.0, 50.0 / 3.0
    exp_lo = (2.0 * w3) / (2.0 * w3 + (w3 + w0) + w3 + w0)
    exp_hi = (2.0 * (w3 + w3)) / (2.0 * (w3 + w3) + (w3 + w0))
    assert kpi_uns["f1_manski_lower"] == pytest.approx(exp_lo, abs=1e-6)
    assert kpi_uns["f1_manski_upper"] == pytest.approx(exp_hi, abs=1e-6)
    assert 0.0 <= kpi_uns["f1_manski_lower"] <= kpi_uns["f1"] <= kpi_uns["f1_manski_upper"] <= 1.0
    assert kpi_uns["precision_ci_95"] is not None
    assert kpi_uns["recall_ci_95"] is not None

    rep = (await client.get("/api/v1/dashboard/report", params=p_uns)).json()
    for blk in (rep["kpis"], rep["holdout_metrics"]):
        assert blk["f1_manski_lower"] == pytest.approx(exp_lo, abs=1e-6)
        assert blk["f1_manski_upper"] == pytest.approx(exp_hi, abs=1e-6)
        assert blk["precision_ci_95"] == kpi_uns["precision_ci_95"]
        assert blk["recall_ci_95"] == kpi_uns["recall_ci_95"]

    kpi_tr = (
        await client.get(
            "/api/v1/dashboard/kpis", params={"model_version": f"v_{tag}_u", "evaluation_mode": "training"}
        )
    ).json()
    assert kpi_tr["f1_manski_lower"] is None
    assert kpi_tr["f1_manski_upper"] is None
    assert kpi_tr["precision_ci_95"] is None
    assert kpi_tr["recall_ci_95"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("tag", "use_linker"), [("ulnk", True), ("ufb", False)])
async def test_dashboard_kpis_unstratified_manski_does_not_double_count_high_weight_unsure(
    client: AsyncClient, temp_project_store: ProjectStore, tag: str, use_linker: bool
) -> None:
    """Verify unstratified holdouts (empty N_h & pair_band) with high-weight (w=5) Unsure pairs compute exact Manski bounds without phantom missing pred0 double-counting."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        f"CREATE OR REPLACE TABLE src_{tag} (unique_id VARCHAR, name VARCHAR); "
        f"INSERT INTO src_{tag} VALUES ('1','Ada'),('2','Ada'),('3','Ada'),('4','Ada'),('5','Bob'),('6','Cara'),('7','Ada'),('8','Ada'); "
        f"CREATE OR REPLACE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
        f"INSERT INTO scored_pairs VALUES "
        f"('{tag}','1','{tag}','2',5.0,0.96),('{tag}','3','{tag}','4',5.0,0.96),('{tag}','5','{tag}','6',-5.0,0.03),('{tag}','7','{tag}','8',5.0,0.96);"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": tag, "unique_id_col": "unique_id"}],
            "link_mode": "dedupe_only",
        }
    )
    rid, lsid = f"rr_um_{tag}", f"ls_um_{tag}"
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version=f"v_{tag}",
                kind="em",
                blocking_hash="bbbb1111cccc2222",
                threshold_weight=0.0,
                applied=True,
                settings_json=_H5_LINKER_SETTINGS if use_linker else {},
            )
        )
        sess.add(LabelSet(id=lsid, name=f"UHO_{tag}", kind="holdout"))
        sess.flush()
        sess.add(
            ReviewRound(
                id=rid,
                label_set_id=lsid,
                model_in_version=f"v_{tag}",
                status="completed",
                record_ids_json=[
                    f"{tag}:::1:::{tag}:::2",
                    f"{tag}:::3:::{tag}:::4",
                    f"{tag}:::5:::{tag}:::6",
                    f"{tag}:::7:::{tag}:::8",
                ],
                metrics_delta_json={
                    "kind": "holdout_4band",
                    "cutpoints": [-4.0, 0.0, 4.0],
                    "N_h": [],
                    "pair_band": {},
                    "blocking_hash": "bbbb1111cccc2222",
                    "source_row_counts": {tag: 8},
                },
            )
        )
        sess.flush()
        # 1 TP (w=5), 1 FP (w=5), 1 TN (w=-5), 1 Unsure (w=5 -> pred1)
        sess.add_all(
            [
                Label(
                    label_set_id=lsid,
                    round_id=rid,
                    uid_l="1",
                    src_l=tag,
                    uid_r="2",
                    src_r=tag,
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id=lsid,
                    round_id=rid,
                    uid_l="3",
                    src_l=tag,
                    uid_r="4",
                    src_r=tag,
                    clerical_match_score=0.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id=lsid,
                    round_id=rid,
                    uid_l="5",
                    src_l=tag,
                    uid_r="6",
                    src_r=tag,
                    clerical_match_score=0.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id=lsid,
                    round_id=rid,
                    uid_l="7",
                    src_l=tag,
                    uid_r="8",
                    src_r=tag,
                    clerical_match_score=None,
                    reviewer="u",
                    queue_source="holdout",
                ),
            ]
        )
        sess.commit()

    kpi = (
        await client.get(
            "/api/v1/dashboard/kpis",
            params={"model_version": f"v_{tag}", "evaluation_mode": "holdout", "holdout_round_id": rid},
        )
    ).json()
    assert kpi["n_unsure"] == 1
    assert kpi["f1_manski_lower"] == pytest.approx(2.0 / 4.0, abs=1e-6)
    assert kpi["f1_manski_upper"] == pytest.approx(4.0 / 5.0, abs=1e-6)


def test_dashboard_source_row_counts_fallback_and_holdout_ctx_edges(temp_project_store: ProjectStore) -> None:
    """Verify compute_source_row_counts fallback precedence and resolve_holdout_evaluation_context unannotated/roundless unsure edges."""
    temp_project_store.update_table_count("norm_a", 5)
    temp_project_store.update_table_count("src_a", 99)
    temp_project_store.update_table_count("src_c", 0)
    cfg_fb: dict[str, Any] = {
        "sources": ["bad", {"name": ""}, {"name": "a", "row_count": True}, {"name": "b", "row_count": 7}, {"name": "c"}]
    }
    assert compute_source_row_counts(None, cfg_fb, temp_project_store) == {"a": 5, "b": 7, "c": 0}

    with temp_project_store.get_sqlite_session() as sess:
        sess.add(ModelVersion(version="v1", kind="em", blocking_hash="0" * 16, applied=True))
        sess.add_all([LabelSet(id="ls_e1", name="E1", kind="holdout"), LabelSet(id="ls_e2", name="E2", kind="holdout")])
        sess.flush()
        sess.add(
            Label(
                id="le_null",
                label_set_id="ls_e2",
                round_id=None,
                uid_l="10",
                src_l="a",
                uid_r="11",
                src_r="a",
                clerical_match_score=None,
                reviewer="u",
                queue_source="holdout",
            )
        )
        sess.add(
            ReviewRound(
                id="rr_e1",
                label_set_id="ls_e1",
                model_in_version="v1",
                status="completed",
                record_ids_json=["a:::1:::a:::2", "bad_tok", "a:::3:::a:::4", "a:::5:::a:::6"],
                metrics_delta_json={
                    "kind": "holdout_4band",
                    "cutpoints": [-4.0, 0.0, 4.0],
                    "N_h": [10, 0, 0, 10],
                    "pair_band": {},
                },
            )
        )
        sess.flush()
        sess.add_all(
            [
                Label(
                    id="le_1",
                    label_set_id="ls_e1",
                    round_id="rr_e1",
                    uid_l="1",
                    src_l="a",
                    uid_r="2",
                    src_r="a",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    id="le_u1",
                    label_set_id="ls_e1",
                    round_id="rr_e1",
                    uid_l="3",
                    src_l="a",
                    uid_r="4",
                    src_r="a",
                    clerical_match_score=None,
                    reviewer="u",
                    queue_source="holdout",
                ),
            ]
        )
        sess.commit()

        ctx_e1 = resolve_holdout_evaluation_context(sess, holdout_round_id="rr_e1")
        assert ctx_e1 is not None
        assert len(ctx_e1.rows) == 1
        assert len(ctx_e1.unsure_rows) == 2
        assert (ctx_e1.total_sampled, ctx_e1.n_unsure, ctx_e1.response_rate) == (4, 3, 0.25)

    with temp_project_store.get_sqlite_session() as sess:
        sess.query(Label).filter(Label.round_id == "rr_e1").delete()
        sess.commit()
        ctx_auto = resolve_holdout_evaluation_context(sess, skip_stale=False)
        assert ctx_auto is not None
        assert ctx_auto.round_id == "rr_e1"
        ctx_roundless = resolve_holdout_evaluation_context(sess, holdout_round_id=None, skip_stale=True)
        assert ctx_roundless is None


@pytest.mark.asyncio
async def test_dashboard_cluster_kpi_dup_rate_view_sig_and_report_stale_branches(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify _collect_cluster_kpis dup rate, chained view artifact sigs, exact 8-char hash staleness, and /report stale holdout branches."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE raw_cl (cluster_id VARCHAR, unique_id INT); "
        "INSERT INTO raw_cl VALUES ('c1',1),('c1',2),('c1',3),('c2',4),('c2',5),('c2',6); "
        "CREATE VIEW v_cl1 AS SELECT cluster_id, unique_id FROM raw_cl; "
        "CREATE VIEW clusters_v1 AS SELECT cluster_id, unique_id FROM v_cl1; "
        "CREATE VIEW clusters AS SELECT cluster_id, unique_id FROM clusters_v1; "
        "CREATE TABLE src_rp (unique_id VARCHAR, name VARCHAR); INSERT INTO src_rp VALUES ('1','Ada'),('2','Ada'),('3','Bob'); "
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('rp','1','rp','2',5.0),('rp','1','rp','3',-5.0)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "rp", "unique_id_col": "unique_id"}],
            "link_mode": "dedupe_only",
        }
    )
    pb = {"rp:::1:::rp:::2": 3, "rp:::1:::rp:::3": 0}
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version="v1",
                kind="em",
                blocking_hash="1234567890abcdef",
                threshold_weight=0.0,
                applied=True,
                metrics_json={"cluster_metrics": {"size_histogram": "bad"}},
            )
        )
        sess.add(LabelSet(id="ls_rp_st", name="RpSt", kind="holdout"))
        sess.flush()
        sess.add(
            ReviewRound(
                id="rr_rp_st",
                label_set_id="ls_rp_st",
                model_in_version="v1",
                status="completed",
                record_ids_json=list(pb),
                metrics_delta_json={
                    "kind": "holdout_4band",
                    "cutpoints": [-4.0, 0.0, 4.0],
                    "N_h": [10, 0, 0, 10],
                    "pair_band": pb,
                    "blocking_hash": "abcdef1234567890",
                    "source_row_counts": {"rp": 3},
                },
            )
        )
        sess.flush()
        sess.add_all(
            [
                Label(
                    label_set_id="ls_rp_st",
                    round_id="rr_rp_st",
                    uid_l="1",
                    src_l="rp",
                    uid_r="2",
                    src_r="rp",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_rp_st",
                    round_id="rr_rp_st",
                    uid_l="1",
                    src_l="rp",
                    uid_r="3",
                    src_r="rp",
                    clerical_match_score=0.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
            ]
        )
        sess.commit()

    r_cm = await client.get("/api/v1/dashboard/cluster-metrics")
    assert r_cm.status_code == 200
    assert r_cm.json()["total_clusters"] == 2
    r_kpi = await client.get("/api/v1/dashboard/kpis", params={"evaluation_mode": "holdout"})
    assert r_kpi.status_code == 200
    assert r_kpi.json()["estimated_duplicate_rate"] == pytest.approx(0.6667)
    assert "model 12345678)" in str(r_kpi.json()["holdout_stale_reason"])

    r_tr = await client.get("/api/v1/dashboard/kpis", params={"evaluation_mode": "training"})
    assert (r_tr.json()["holdout_stale"], r_tr.json()["n_unsure"]) == (False, 0)

    r_rep_auto = await client.get("/api/v1/dashboard/report")
    assert r_rep_auto.status_code == 200
    assert r_rep_auto.json()["evaluation_source"] != "holdout"
    assert r_rep_auto.json()["holdout_metrics"]["holdout_stale"] is True

    r_rep_rid = await client.get(
        "/api/v1/dashboard/report", params={"evaluation_mode": "auto", "holdout_round_id": "rr_rp_st"}
    )
    assert r_rep_rid.status_code == 200
    assert r_rep_rid.json()["holdout_metrics"]["holdout_stale"] is True
    assert r_rep_rid.json()["total_errors"] == 0


def test_dashboard_ht_ci95_and_recall_precision_exact_boundaries() -> None:
    """Verify HT F1/Precision/Recall CI95 exact rounding, zero-denom complete vs incomplete, CP-vs-Wald selection, and zero-hit upper bounds."""
    assert ht_linearized_recall_variance({0: 10.0}, {0: [2, 1, 0, 0]}, 0.0, 0.0) == 0.0
    assert ht_linearized_recall_variance({0: 10.0}, {0: [2, 1, 0, 1]}, 0.3, 0.2) > 0.0

    # Complete census (N_h == n_h): zero-denom returns 0.0, nonzero returns exact 4-decimal point estimate
    tn_row = [{"band_id": 0, "clerical_match_score": 0.0, "match_weight": -2.0}]
    assert compute_ht_f1_ci95_bounds(tn_row, [1.0], 0.0) == (0.0, (0.0, 0.0, 0.0))
    assert compute_ht_precision_recall_ci95(tn_row, [1.0], 0.0) == ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    comp_rows = [
        {"band_id": 0, "clerical_match_score": 1.0, "match_weight": 2.0},
        {"band_id": 0, "clerical_match_score": 0.0, "match_weight": 2.0},
        {"band_id": 0, "clerical_match_score": 0.0, "match_weight": 2.0},
    ]
    assert compute_ht_precision_recall_ci95(comp_rows, [3.0], 0.0) == ((0.3333, 0.3333, 0.0), (1.0, 1.0, 0.0))

    # Incomplete with zero-denom -> (None, None); e_zero > 0 with tp_hat == 0 -> (None, None)
    assert compute_ht_f1_ci95_bounds(tn_row, [10.0], 0.0) == (None, None)
    fp_only = [
        {"band_id": 0, "clerical_match_score": 0.0, "match_weight": -2.0},
        {"band_id": 1, "clerical_match_score": 0.0, "match_weight": 2.0},
    ]
    assert compute_ht_f1_ci95_bounds(fp_only, [10.0, 5.0], 0.0) == (None, None)
    assert compute_ht_precision_recall_ci95(fp_only, [10.0, 5.0], 0.0)[1] is None

    # e_zero == 0 with incomplete sampling: clamping (0.0/1.0) and interior 4-decimal Wald bounds
    wald_rows = [
        {"band_id": 0, "clerical_match_score": 1.0, "match_weight": 2.0},
        {"band_id": 0, "clerical_match_score": 0.0, "match_weight": 2.0},
        {"band_id": 0, "clerical_match_score": 1.0, "match_weight": -2.0},
        {"band_id": 0, "clerical_match_score": 0.0, "match_weight": -2.0},
    ]
    assert compute_ht_f1_ci95_bounds(wald_rows, [20.0], 0.0) == (0.4752, (0.0248, 0.9752, 0.4752))
    assert compute_ht_precision_recall_ci95(wald_rows, [20.0], 0.0) == ((0.01, 0.99, 0.49), (0.01, 0.99, 0.49))

    tight_rows = (
        [{"band_id": 0, "clerical_match_score": 1.0, "match_weight": 2.0}] * 6
        + [{"band_id": 0, "clerical_match_score": 0.0, "match_weight": 2.0}] * 2
        + [{"band_id": 0, "clerical_match_score": 1.0, "match_weight": -2.0}] * 2
        + [{"band_id": 0, "clerical_match_score": 0.0, "match_weight": -2.0}] * 6
    )
    assert compute_ht_f1_ci95_bounds(tight_rows, [40.0], 0.0) == (0.2022, (0.509, 0.9134, 0.2022))
    assert compute_ht_precision_recall_ci95(tight_rows, [40.0], 0.0) == (
        (0.4354, 0.9427, 0.2536),
        (0.4354, 0.9427, 0.2536),
    )

    # e_zero > 0 when Wald hw is None (err_hat == 0) with incomplete zero-hit FN & zero-FP TP strata
    no_err_rows = [{"band_id": 0, "clerical_match_score": 0.0, "match_weight": -2.0}] * 2 + [
        {"band_id": 1, "clerical_match_score": 1.0, "match_weight": 2.0}
    ] * 2
    assert compute_ht_f1_ci95_bounds(no_err_rows, [10.0, 4.0], 0.0) == (None, (0.2857, 1.0, 0.3571))
    assert compute_ht_precision_recall_ci95(no_err_rows, [10.0, 4.0], 0.0)[1] == (0.3636, 1.0, 0.3182)

    # e_zero > 0 with var==0 (wald_hw=None) and complete error band -> has_inc_err=False -> hi=round(f1_hat, 4) < 1.0
    no_inc_err_rows = no_err_rows + [{"band_id": 2, "clerical_match_score": 0.0, "match_weight": 2.0}] * 2
    assert compute_ht_f1_ci95_bounds(no_inc_err_rows, [10.0, 2.0, 2.0], 0.0) == (None, (0.3077, 0.6667, 0.1795))

    # e_zero > 0 when Wald dominates CP ((f1_hat - cp_lower) <= wald_hw)
    dom_rows = [
        *tight_rows,
        {"band_id": 1, "clerical_match_score": 0.0, "match_weight": -2.0},
        {"band_id": 1, "clerical_match_score": 0.0, "match_weight": -2.0},
    ]
    assert compute_ht_f1_ci95_bounds(dom_rows, [40.0, 2.5], 0.0) == (0.2043, (0.5061, 0.9147, 0.2043))

    # e_zero > 0 when CP dominates Wald (large zero-hit band 1, small Wald variance in band 0)
    assert compute_ht_f1_ci95_bounds(dom_rows, [40.0, 100.0], 0.0) == (None, (0.2439, 0.9147, 0.3354))
    assert compute_ht_precision_recall_ci95(dom_rows, [40.0, 100.0], 0.0)[1] == (0.1456, 0.9439, 0.3992)


def test_dashboard_ht_manski_strata_and_edge_cases() -> None:
    """Verify Manski F1 bounds handle empty unsure, exact threshold equality, unstratified pred0, and incomplete strata."""
    assert compute_ht_manski_f1_bounds(
        [{"band_id": 0, "clerical_match_score": 1.0, "match_weight": 2.0}], [], [10.0], 0.0
    ) == (None, None)

    # Unstratified with 0 decided TP and unsure (pred0 via found_by_blocking_rules=False and match_weight=None) -> f1_lo=0.0, f1_hi=0.0
    uns_pred0: list[dict[str, Any]] = [{"match_weight": None}, {"match_weight": 2.0, "found_by_blocking_rules": False}]
    assert compute_ht_manski_f1_bounds([], uns_pred0, [], 0.0) == (0.0, 0.0)

    # Exact threshold_w equality counts as pred1 -> f1_hi == 1.0
    assert compute_ht_manski_f1_bounds([], [{"match_weight": 1.5}], [], 1.5) == (0.0, 1.0)

    # Stratified: band 1 has ONLY missing_unsure_by_band (no decided rows in band 1), band 0 has decided + unsure + FP error
    dec = [
        {"band_id": 0, "clerical_match_score": 1.0, "match_weight": 2.0},
        {"band_id": 0, "clerical_match_score": 0.0, "match_weight": 2.0},
        {"band_id": 0, "clerical_match_score": 0.0, "match_weight": -2.0},
    ]
    uns = [{"band_id": 0, "match_weight": 2.0}]
    lo, hi = compute_ht_manski_f1_bounds(dec, uns, [10.0, 5.0], 0.0, missing_unsure_by_band={1: 2})
    assert lo == pytest.approx(1.0 / 3.0)
    assert hi == pytest.approx(0.8)

    # Invalid strata: unsure band missing population -> (None, None)
    assert compute_ht_manski_f1_bounds(dec, [{"band_id": 2, "match_weight": 2.0}], [10.0, 0.0], 0.0) == (None, None)


def test_dashboard_ht_ci95_recall_wald_zero_var_and_manski_strata_guards() -> None:
    """Verify HT Recall CI95 Wald dominance, denom==1.0, zero-variance incomplete bounds, and Manski strata checks."""
    tight_rows = (
        [{"band_id": 0, "clerical_match_score": 1.0, "match_weight": 2.0}] * 6
        + [{"band_id": 0, "clerical_match_score": 0.0, "match_weight": 2.0}] * 2
        + [{"band_id": 0, "clerical_match_score": 1.0, "match_weight": -2.0}] * 2
        + [{"band_id": 0, "clerical_match_score": 0.0, "match_weight": -2.0}] * 6
    )
    dom_rows = [
        *tight_rows,
        {"band_id": 1, "clerical_match_score": 0.0, "match_weight": -2.0},
        {"band_id": 1, "clerical_match_score": 0.0, "match_weight": -2.0},
    ]
    p_ci, r_ci = compute_ht_precision_recall_ci95(dom_rows, [40.0, 2.5], 0.0)
    assert p_ci == (0.4318, 0.9439, 0.256)
    assert r_ci == (0.4318, 0.9439, 0.256)

    # Clamped (0.0, 1.0) on Wald-dominates-CP (L1031) and CP-dominates-Wald (L1034), plus 4-decimal interior hi (0.9943)
    wald_c = [
        {"band_id": 0, "clerical_match_score": 1.0, "match_weight": 2.0},
        {"band_id": 0, "clerical_match_score": 0.0, "match_weight": 2.0},
        {"band_id": 0, "clerical_match_score": 1.0, "match_weight": -2.0},
        {"band_id": 0, "clerical_match_score": 0.0, "match_weight": -2.0},
        {"band_id": 1, "clerical_match_score": 0.0, "match_weight": -2.0},
        {"band_id": 1, "clerical_match_score": 0.0, "match_weight": -2.0},
    ]
    assert compute_ht_precision_recall_ci95(wald_c, [20.0, 2.5], 0.0)[1] == (0.0014, 0.9986, 0.4986)
    r3_hi1 = (
        [{"band_id": 0, "clerical_match_score": 1.0, "match_weight": 2.0}] * 3
        + [{"band_id": 0, "clerical_match_score": 1.0, "match_weight": -2.0}]
        + [{"band_id": 1, "clerical_match_score": 0.0, "match_weight": -2.0}] * 2
    )
    assert compute_ht_precision_recall_ci95(r3_hi1, [20.0, 200.0], 0.0)[1] == (0.0802, 0.9992, 0.4595)
    r5_4d = (
        [{"band_id": 0, "clerical_match_score": 1.0, "match_weight": 2.0}] * 5
        + [{"band_id": 0, "clerical_match_score": 0.0, "match_weight": 2.0}] * 2
        + [{"band_id": 0, "clerical_match_score": 1.0, "match_weight": -2.0}] * 2
        + [{"band_id": 0, "clerical_match_score": 0.0, "match_weight": -2.0}] * 5
        + [{"band_id": 1, "clerical_match_score": 0.0, "match_weight": -2.0}] * 2
    )
    assert compute_ht_precision_recall_ci95(r5_4d, [40.0, 100.0], 0.0)[1] == (0.1387, 0.942, 0.4016)

    # Complete single-row census (denom == 1.0) -> point estimate (1.0, 1.0, 0.0)
    assert compute_ht_precision_recall_ci95(
        [{"band_id": 0, "clerical_match_score": 1.0, "match_weight": 2.0}], [1.0], 0.0
    ) == ((1.0, 1.0, 0.0), (1.0, 1.0, 0.0))

    # Zero-variance incomplete strata: prec returns None; recall has incomplete FN -> hi==1.0 vs complete FN -> hi<1.0
    zv_prec = [
        {"band_id": 0, "clerical_match_score": 1.0, "match_weight": 2.0},
        {"band_id": 0, "clerical_match_score": 0.0, "match_weight": 2.0},
        {"band_id": 1, "clerical_match_score": 0.0, "match_weight": -2.0},
        {"band_id": 1, "clerical_match_score": 0.0, "match_weight": -2.0},
    ]
    assert compute_ht_precision_recall_ci95(zv_prec, [2.0, 10.0], 0.0)[0] is None
    zv_rec_inc = [
        {"band_id": 0, "clerical_match_score": 1.0, "match_weight": 2.0},
        {"band_id": 1, "clerical_match_score": 1.0, "match_weight": -2.0},
        {"band_id": 1, "clerical_match_score": 1.0, "match_weight": -2.0},
        {"band_id": 2, "clerical_match_score": 0.0, "match_weight": -2.0},
        {"band_id": 2, "clerical_match_score": 0.0, "match_weight": -2.0},
    ]
    rec_inc = compute_ht_precision_recall_ci95(zv_rec_inc, [1.0, 10.0, 10.0], 0.0)[1]
    assert rec_inc is not None
    assert rec_inc[1] == 1.0
    zv_rec_comp = [
        {"band_id": 0, "clerical_match_score": 1.0, "match_weight": 2.0},
        {"band_id": 0, "clerical_match_score": 1.0, "match_weight": -2.0},
        {"band_id": 1, "clerical_match_score": 0.0, "match_weight": -2.0},
        {"band_id": 1, "clerical_match_score": 0.0, "match_weight": -2.0},
    ]
    rec_comp = compute_ht_precision_recall_ci95(zv_rec_comp, [2.0, 10.0], 0.0)[1]
    assert rec_comp is not None
    assert rec_comp[1] == 0.5

    # Manski strata guards: band in both dec & uns with pop==0 -> (None, None); pop>0 with 0 rows -> (None, None); pred0-only unsure -> (0.0, 0.0)
    dec0 = [{"band_id": 0, "clerical_match_score": 1.0, "match_weight": 2.0}]
    both_b1_dec = [*dec0, {"band_id": 1, "clerical_match_score": 0.0, "match_weight": -2.0}]
    assert compute_ht_manski_f1_bounds(both_b1_dec, [{"band_id": 1, "match_weight": 2.0}], [10.0, 0.0], 0.0) == (
        None,
        None,
    )
    assert compute_ht_manski_f1_bounds(dec0, [{"band_id": 0, "match_weight": 2.0}], [10.0, 5.0], 0.0) == (None, None)
    assert compute_ht_manski_f1_bounds([], [{"band_id": 0, "match_weight": -1.0}], [10.0], 0.0) == (0.0, 0.0)


@pytest.mark.asyncio
async def test_dashboard_holdout_unsure_missing_strata_view_sig_and_band_errors(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify missing-unsure per-band subtraction, view-over-table cache invalidation, n_unsure==1 Manski, bool count noise, and holdout band errors."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_s1 (unique_id VARCHAR, name VARCHAR); "
        "INSERT INTO src_s1 VALUES ('1','Ada'),('2','Ada'),('3','Bob'),('4','Cara'),('5','Dan'),('6','Dan'),('7','Eve'),('8','Eve'),('9','Fay'),('10','Fay'),('11','Zoe'),('12','Max'),"
        "('13','Ada'),('14','Ada'),('15','Bob'),('16','Cara'),('19','Ada'),('20','Ada'),('21','Bob'),('22','Cara'),('23','Dan'),('24','Dan'); "
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
        "INSERT INTO scored_pairs VALUES "
        "('s1','1','s1','2',5.0,0.96),('s1','3','s1','4',-5.0,0.03),('s1','5','s1','6',5.0,0.96),('s1','11','s1','12',5.0,0.96),"
        "('s1','13','s1','14',5.0,0.96),('s1','15','s1','16',-5.0,0.03),('s1','19','s1','20',5.0,0.96),('s1','21','s1','22',-5.0,0.03),('s1','23','s1','24',5.0,0.96); "
        "CREATE TABLE clusters_backing (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters_backing VALUES ('c1', '1'); "
        "CREATE VIEW clusters_v0001 AS SELECT cluster_id, unique_id FROM clusters_backing; "
        "CREATE VIEW clusters AS SELECT cluster_id, unique_id FROM clusters_v0001"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "s1", "unique_id_col": "unique_id"}],
            "link_mode": "dedupe_only",
        }
    )
    pb = {"s1:::1:::s1:::2": 3, "s1:::3:::s1:::4": 0, "s1:::5:::s1:::6": 3, "s1:::7:::s1:::8": 3}
    pb_n1 = {"s1:::19:::s1:::20": 3, "s1:::21:::s1:::22": 0, "s1:::23:::s1:::24": 3}
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v0001", kind="em", blocking_hash="aaaa1111bbbb2222", threshold_weight=0.0, applied=True
            )
        )
        s.add(LabelSet(id="ls_um", name="HO_UM", kind="holdout"))
        s.flush()
        s.add_all(
            [
                ReviewRound(
                    id="rr_b_target",
                    label_set_id="ls_um",
                    model_in_version="v0001",
                    status="completed",
                    record_ids_json=list(pb),
                    metrics_delta_json={
                        "kind": "holdout_4band",
                        "cutpoints": [-4.0, 0.0, 4.0],
                        "N_h": [10, 0, 0, 10],
                        "pair_band": pb,
                        "blocking_hash": "aaaa1111bbbb2222",
                        "source_row_counts": {"s1": 22, "flag": True},
                    },
                ),
                ReviewRound(
                    id="rr_z_other",
                    label_set_id="ls_um",
                    model_in_version="v0001",
                    status="completed",
                    record_ids_json=["s1:::13:::s1:::14", "s1:::15:::s1:::16"],
                    metrics_delta_json={
                        "kind": "holdout_4band",
                        "cutpoints": [-4.0, 0.0, 4.0],
                        "N_h": [10, 0, 10, 10],
                        "pair_band": {"s1:::13:::s1:::14": 1, "s1:::15:::s1:::16": 2},
                        "blocking_hash": "aaaa1111bbbb2222",
                        "source_row_counts": {"s1": 22},
                    },
                ),
                ReviewRound(
                    id="rr_n1_edge",
                    label_set_id="ls_um",
                    model_in_version="v0001",
                    status="completed",
                    record_ids_json=["s1:::19:::s1:::20", "s1:::21:::s1:::22"],
                    metrics_delta_json={
                        "kind": "holdout_4band",
                        "cutpoints": [-4.0, 0.0, 4.0],
                        "N_h": [10, 0, 0, 10],
                        "pair_band": pb_n1,
                        "blocking_hash": "aaaa1111bbbb2222",
                        "source_row_counts": {"s1": 22},
                    },
                ),
                ReviewRound(
                    id="rr_zz_stale_err",
                    label_set_id="ls_um",
                    model_in_version="v0001",
                    status="completed",
                    record_ids_json=["s1:::9:::s1:::10", "s1:::11:::s1:::12"],
                    metrics_delta_json={
                        "kind": "holdout_4band",
                        "cutpoints": [-4.0, 0.0, 4.0],
                        "N_h": [10, 0, 0, 10],
                        "pair_band": {"s1:::9:::s1:::10": 0, "s1:::11:::s1:::12": 3},
                        "blocking_hash": "bad_hash",
                        "source_row_counts": {"s1": 22, "flag": True},
                    },
                ),
            ]
        )
        s.flush()
        s.add_all(
            [
                Label(
                    label_set_id="ls_um",
                    round_id="rr_zz_stale_err",
                    uid_l="9",
                    src_l="s1",
                    uid_r="10",
                    src_r="s1",
                    clerical_match_score=None,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_um",
                    round_id="rr_zz_stale_err",
                    uid_l="11",
                    src_l="s1",
                    uid_r="12",
                    src_r="s1",
                    clerical_match_score=0.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_um",
                    round_id="rr_b_target",
                    uid_l="1",
                    src_l="s1",
                    uid_r="2",
                    src_r="s1",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_um",
                    round_id="rr_b_target",
                    uid_l="3",
                    src_l="s1",
                    uid_r="4",
                    src_r="s1",
                    clerical_match_score=0.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_um",
                    round_id="rr_b_target",
                    uid_l="5",
                    src_l="s1",
                    uid_r="6",
                    src_r="s1",
                    clerical_match_score=None,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_um",
                    round_id="rr_b_target",
                    uid_l="7",
                    src_l="s1",
                    uid_r="8",
                    src_r="s1",
                    clerical_match_score=None,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_um",
                    round_id="rr_z_other",
                    uid_l="13",
                    src_l="s1",
                    uid_r="14",
                    src_r="s1",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_um",
                    round_id="rr_z_other",
                    uid_l="15",
                    src_l="s1",
                    uid_r="16",
                    src_r="s1",
                    clerical_match_score=None,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_um",
                    round_id="rr_n1_edge",
                    uid_l="19",
                    src_l="s1",
                    uid_r="20",
                    src_r="s1",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_um",
                    round_id="rr_n1_edge",
                    uid_l="21",
                    src_l="s1",
                    uid_r="22",
                    src_r="s1",
                    clerical_match_score=0.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_um",
                    round_id="rr_n1_edge",
                    uid_l="23",
                    src_l="s1",
                    uid_r="24",
                    src_r="s1",
                    clerical_match_score=None,
                    reviewer="u",
                    queue_source="holdout",
                ),
            ]
        )
        s.commit()

    # Band 3 has 2 expected unsure (5-6 scored, 7-8 missing -> 2 - 1 = 1 missing) and 1 decided TP
    r_kpi = (
        await client.get(
            "/api/v1/dashboard/kpis", params={"evaluation_mode": "holdout", "holdout_round_id": "rr_b_target"}
        )
    ).json()
    assert (r_kpi["n_unsure"], r_kpi["holdout_stale"]) == (2, False)
    assert r_kpi["f1_manski_lower"] == pytest.approx(0.5)
    assert r_kpi["f1_manski_upper"] == pytest.approx(1.0)

    r_n1 = (
        await client.get(
            "/api/v1/dashboard/kpis", params={"evaluation_mode": "holdout", "holdout_round_id": "rr_n1_edge"}
        )
    ).json()
    assert r_n1["n_unsure"] == 1
    assert r_n1["f1_manski_lower"] == pytest.approx(2.0 / 3.0)
    assert r_n1["response_rate"] == pytest.approx(2.0 / 3.0, abs=1e-4)

    # Stale latest round rr_zz_stale_err (1 FP) is skipped in auto mode (0 errors); explicit invalid zero-pop band on rr_z_other raises 409/422
    r_err = await client.get("/api/v1/dashboard/errors", params={"evaluation_mode": "auto"})
    assert r_err.status_code == 200
    assert r_err.json()["total_errors"] == 0
    r_bad = await client.get(
        "/api/v1/dashboard/kpis", params={"evaluation_mode": "holdout", "holdout_round_id": "rr_z_other"}
    )
    assert r_bad.status_code in (409, 422)

    # View-over-table cluster metrics cache: backing table insert invalidates cache; absent-table fallback defaults multi_record_clusters & max_cluster_size to 0
    assert (await client.get("/api/v1/dashboard/cluster-metrics")).json()["total_clusters"] == 1
    con.execute("INSERT INTO clusters_backing VALUES ('c2', '2')")
    assert (await client.get("/api/v1/dashboard/cluster-metrics")).json()["total_clusters"] == 2
    con.execute("DROP VIEW clusters; DROP VIEW clusters_v0001")
    with temp_project_store.get_sqlite_session() as s:
        mv = s.get(ModelVersion, "v0001")
        assert mv is not None
        cm = dict((mv.metrics_json or {}).get("cluster_metrics") or {})
        cm.pop("multi_record_clusters", None)
        cm.pop("max_cluster_size", None)
        mv.metrics_json = {**(mv.metrics_json or {}), "cluster_metrics": cm}
        s.add(mv)
        s.commit()
    cm_resp = (await client.get("/api/v1/dashboard/cluster-metrics")).json()
    assert (cm_resp["total_clusters"], cm_resp["multi_record_clusters"], cm_resp["max_cluster_size"]) == (2, 0, 0)


@pytest.mark.asyncio
async def test_dashboard_linker_missing_unsure_per_band_stale_report_and_ci_rounding(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch, temp_project_store: ProjectStore
) -> None:
    """Verify Linker missing-unsure per-band counts, plain ValueError fallback, holdout-mode stale /report, and exact 4-decimal recall CI95 rounding."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_lm (unique_id VARCHAR, name VARCHAR); "
        "INSERT INTO src_lm VALUES ('1','Ada'),('2','Ada'),('3','Bob'),('4','Cara'),('5','Ada'),('6','Ada'),('7','Dan'),('8','Eve'); "
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('lm','1','lm','2',5.0),('lm','3','lm','4',-5.0),('lm','5','lm','6',5.0),('lm','7','lm','8',-5.0)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "lm", "unique_id_col": "unique_id"}],
            "link_mode": "dedupe_only",
        }
    )
    pb = {
        "lm:::1:::lm:::2": 3,
        "lm:::3:::lm:::4": 0,
        "lm:::5:::lm:::6": 3,
        "lm:::7:::lm:::8": 2,
        "lm:::99:::lm:::98": 3,
        "lm:::97:::lm:::96": 2,
    }
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v_lm",
                kind="em",
                blocking_hash="aaaa1111bbbb2222",
                threshold_weight=0.0,
                settings_json=_H5_LINKER_SETTINGS,
                applied=True,
            )
        )
        s.add(LabelSet(id="ls_lm", name="HO_LM", kind="holdout"))
        s.flush()
        s.add(
            ReviewRound(
                id="rr_lm",
                label_set_id="ls_lm",
                model_in_version="v_lm",
                status="completed",
                record_ids_json=list(pb),
                metrics_delta_json={
                    "kind": "holdout_4band",
                    "cutpoints": [-4.0, 0.0, 4.0],
                    "N_h": [10, 0, 10, 10],
                    "pair_band": pb,
                    "blocking_hash": "stale_hash",
                    "source_row_counts": {"lm": 8},
                },
            )
        )
        s.flush()
        s.add_all(
            [
                Label(
                    label_set_id="ls_lm",
                    round_id="rr_lm",
                    uid_l="1",
                    src_l="lm",
                    uid_r="2",
                    src_r="lm",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_lm",
                    round_id="rr_lm",
                    uid_l="3",
                    src_l="lm",
                    uid_r="4",
                    src_r="lm",
                    clerical_match_score=0.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_lm",
                    round_id="rr_lm",
                    uid_l="7",
                    src_l="lm",
                    uid_r="8",
                    src_r="lm",
                    clerical_match_score=0.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_lm",
                    round_id="rr_lm",
                    uid_l="5",
                    src_l="lm",
                    uid_r="6",
                    src_r="lm",
                    clerical_match_score=None,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_lm",
                    round_id="rr_lm",
                    uid_l="99",
                    src_l="lm",
                    uid_r="98",
                    src_r="lm",
                    clerical_match_score=None,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_lm",
                    round_id="rr_lm",
                    uid_l="97",
                    src_l="lm",
                    uid_r="96",
                    src_r="lm",
                    clerical_match_score=None,
                    reviewer="u",
                    queue_source="holdout",
                ),
            ]
        )
        s.commit()

    # Non-band ValueError inside Linker falls back cleanly to scored_pairs (200) instead of rethrowing
    def _raise_plain(*_args: Any, **_kwargs: Any) -> Any:
        raise ValueError("plain linker error")

    with monkeypatch.context() as mp:
        mp.setattr("fused_engine.api.routers.dashboard_holdout_eval.score_holdout_labels_with_linker", _raise_plain)
        r_fb = await client.get(
            "/api/v1/dashboard/kpis", params={"evaluation_mode": "holdout", "holdout_round_id": "rr_lm"}
        )
    assert r_fb.status_code == 200

    # Linker scores 5-6 (seen[3]=1) and drops missing 99-98 (expected[3]=2 -> missing=1) and 97-96 (expected[2]=1, seen[2]=0 -> missing=1)
    r_lm = (
        await client.get("/api/v1/dashboard/kpis", params={"evaluation_mode": "holdout", "holdout_round_id": "rr_lm"})
    ).json()
    assert r_lm["f1_manski_lower"] == pytest.approx(4.0 / 11.0, abs=1e-4)
    assert r_lm["f1_manski_upper"] == pytest.approx(1.0)

    # /report with evaluation_mode=holdout (no rid) keeps stale holdout context visible instead of skipping stale
    r_rep_ho = await client.get("/api/v1/dashboard/report", params={"evaluation_mode": "holdout"})
    assert r_rep_ho.status_code == 200
    assert r_rep_ho.json()["holdout_metrics"]["holdout_stale"] is True

    # 4-decimal recall CI95 where (hi - lo)/2.0 (0.4170) differs from exact half_width (0.4169)
    con.execute(
        "CREATE OR REPLACE TABLE src_c4 (unique_id VARCHAR, name VARCHAR); CREATE OR REPLACE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE)"
    )
    pairs_4 = (
        [(f"p{i}", f"q{i}", 2.0, 1.0, 0) for i in range(6)]
        + [(f"r{i}", f"s{i}", 2.0, 0.0, 0) for i in range(2)]
        + [(f"t{i}", f"u{i}", -2.0, 1.0, 0) for i in range(2)]
        + [(f"v{i}", f"w{i}", -2.0, 0.0, 0) for i in range(6)]
        + [("z0", "z1", -2.0, 0.0, 1), ("z2", "z3", -2.0, 0.0, 1)]
    )
    con.executemany("INSERT INTO src_c4 VALUES (?, 'Ada')", [(u,) for a, b, *_ in pairs_4 for u in (a, b)])
    con.executemany("INSERT INTO scored_pairs VALUES ('c4', ?, 'c4', ?, ?)", [(a, b, w) for a, b, w, _, _ in pairs_4])
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "c4", "unique_id_col": "unique_id"}],
            "link_mode": "dedupe_only",
        }
    )
    pb4 = {f"c4:::{a}:::c4:::{b}": bd for a, b, _, _, bd in pairs_4}
    with temp_project_store.get_sqlite_session() as s:
        mv_lm = s.get(ModelVersion, "v_lm")
        assert mv_lm is not None
        mv_lm.applied = False
        s.add(mv_lm)
        s.add(
            ModelVersion(
                version="v_c4", kind="em", blocking_hash="cccc1111dddd2222", threshold_weight=0.0, applied=True
            )
        )
        s.add(LabelSet(id="ls_c4", name="HO_C4", kind="holdout"))
        s.flush()
        s.add(
            ReviewRound(
                id="rr_c4",
                label_set_id="ls_c4",
                model_in_version="v_c4",
                status="completed",
                record_ids_json=list(pb4),
                metrics_delta_json={
                    "kind": "holdout_4band",
                    "cutpoints": [-4.0, 0.0, 4.0],
                    "N_h": [40, 100, 0, 0],
                    "pair_band": pb4,
                    "blocking_hash": "cccc1111dddd2222",
                    "source_row_counts": {"c4": len(pairs_4) * 2},
                },
            )
        )
        s.flush()
        s.add_all(
            [
                Label(
                    label_set_id="ls_c4",
                    round_id="rr_c4",
                    uid_l=a,
                    src_l="c4",
                    uid_r=b,
                    src_r="c4",
                    clerical_match_score=sc,
                    reviewer="u",
                    queue_source="holdout",
                )
                for a, b, _, sc, _ in pairs_4
            ]
        )
        s.commit()
    r4 = (
        await client.get("/api/v1/dashboard/kpis", params={"evaluation_mode": "holdout", "holdout_round_id": "rr_c4"})
    ).json()
    assert r4["recall_ci_95"] == {"lower": 0.1456, "upper": 0.9439, "half_width": 0.3992}


@pytest.mark.asyncio
async def test_dashboard_unsure_orm_fallback_and_unstratified_pair_band_strict_mode(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch, temp_project_store: ProjectStore
) -> None:
    """Verify ORM unsure-query fallback isolates exact round_id and unstratified pair_band >= 0 enables strict_bands."""
    from sqlalchemy.orm import Session

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_ub (unique_id VARCHAR, name VARCHAR); INSERT INTO src_ub VALUES ('1','Ada'),('2','Ada'),('3','Bob'),('4','Cara'),('13','Ada'),('14','Ada'),('15','Bob'),('16','Cara'),('17','Ada'),('18','Ada'),('19','Bob'),('20','Cara'); "
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('ub','1','ub','2',5.0),('ub','13','ub','14',5.0),('ub','17','ub','18',5.0)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "ub", "unique_id_col": "unique_id"}],
            "link_mode": "dedupe_only",
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v_ub", kind="em", blocking_hash="aaaa1111bbbb2222", threshold_weight=0.0, applied=True
            )
        )
        s.add(LabelSet(id="ls_ub", name="HO_UB", kind="holdout"))
        s.flush()
        s.add_all(
            [
                ReviewRound(
                    id="rr_a",
                    label_set_id="ls_ub",
                    model_in_version="v_ub",
                    status="completed",
                    record_ids_json=["ub:::9:::ub:::10"],
                    metrics_delta_json={
                        "kind": "holdout_4band",
                        "N_h": [],
                        "pair_band": {},
                        "blocking_hash": "aaaa1111bbbb2222",
                        "source_row_counts": {"ub": 4},
                    },
                ),
                ReviewRound(
                    id="rr_b",
                    label_set_id="ls_ub",
                    model_in_version="v_ub",
                    status="completed",
                    record_ids_json=["ub:::1:::ub:::2", "ub:::3:::ub:::4"],
                    metrics_delta_json={
                        "kind": "holdout_4band",
                        "cutpoints": [-4.0, 0.0, 4.0],
                        "N_h": [],
                        "pair_band": {},
                        "blocking_hash": "aaaa1111bbbb2222",
                        "source_row_counts": {"ub": 4},
                    },
                ),
                ReviewRound(
                    id="rr_strict0",
                    label_set_id="ls_ub",
                    model_in_version="v_ub",
                    status="completed",
                    record_ids_json=["ub:::13:::ub:::14", "ub:::15:::ub:::16"],
                    metrics_delta_json={
                        "kind": "holdout_4band",
                        "cutpoints": [-4.0, 0.0, 4.0],
                        "N_h": [],
                        "pair_band": {"ub:::13:::ub:::14": 0},
                        "blocking_hash": "aaaa1111bbbb2222",
                        "source_row_counts": {"ub": 12},
                    },
                ),
                ReviewRound(
                    id="rr_strict1",
                    label_set_id="ls_ub",
                    model_in_version="v_ub",
                    status="completed",
                    record_ids_json=["ub:::17:::ub:::18", "ub:::19:::ub:::20"],
                    metrics_delta_json={
                        "kind": "holdout_4band",
                        "cutpoints": [-4.0, 0.0, 4.0],
                        "N_h": [],
                        "pair_band": {"ub:::17:::ub:::18": 1},
                        "blocking_hash": "aaaa1111bbbb2222",
                        "source_row_counts": {"ub": 12},
                    },
                ),
                ReviewRound(
                    id="rr_z",
                    label_set_id="ls_ub",
                    model_in_version="v_ub",
                    status="completed",
                    record_ids_json=["ub:::11:::ub:::12"],
                    metrics_delta_json={
                        "kind": "holdout_4band",
                        "N_h": [],
                        "pair_band": {},
                        "blocking_hash": "aaaa1111bbbb2222",
                        "source_row_counts": {"ub": 4},
                    },
                ),
            ]
        )
        s.flush()
        s.add_all(
            [
                Label(
                    label_set_id="ls_ub",
                    round_id="rr_a",
                    uid_l="9",
                    src_l="ub",
                    uid_r="10",
                    src_r="ub",
                    clerical_match_score=None,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_ub",
                    round_id="rr_b",
                    uid_l="1",
                    src_l="ub",
                    uid_r="2",
                    src_r="ub",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_ub",
                    round_id="rr_b",
                    uid_l="3",
                    src_l="ub",
                    uid_r="4",
                    src_r="ub",
                    clerical_match_score=None,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_ub",
                    round_id="rr_strict0",
                    uid_l="13",
                    src_l="ub",
                    uid_r="14",
                    src_r="ub",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_ub",
                    round_id="rr_strict1",
                    uid_l="17",
                    src_l="ub",
                    uid_r="18",
                    src_r="ub",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_ub",
                    round_id="rr_z",
                    uid_l="11",
                    src_l="ub",
                    uid_r="12",
                    src_r="ub",
                    clerical_match_score=None,
                    reviewer="u",
                    queue_source="holdout",
                ),
            ]
        )
        s.commit()

    orig_exec = Session.execute

    def _fail_unsure_view(self: Session, stmt: Any, *args: Any, **kwargs: Any) -> Any:
        if "FROM labels_current" in str(stmt) and "clerical_match_score IS NULL" in str(stmt):
            raise RuntimeError("view missing")
        return orig_exec(self, stmt, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(Session, "execute", _fail_unsure_view)
        r_b = await client.get(
            "/api/v1/dashboard/kpis", params={"evaluation_mode": "holdout", "holdout_round_id": "".join(list("rr_b"))}
        )
    assert r_b.status_code == 200
    assert r_b.json()["n_unsure"] == 1
    assert (
        await client.get(
            "/api/v1/dashboard/kpis", params={"evaluation_mode": "holdout", "holdout_round_id": "rr_strict0"}
        )
    ).status_code == 422
    assert (
        await client.get(
            "/api/v1/dashboard/kpis", params={"evaluation_mode": "holdout", "holdout_round_id": "rr_strict1"}
        )
    ).status_code == 422


@pytest.mark.asyncio
async def test_dashboard_stale_error_report_curves_and_f1_ci95_kpis(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify stale holdout skipping on /errors vs holdout-mode preservation on /report and /curves, plus exact f1_ci95 on /kpis."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_se (unique_id VARCHAR, name VARCHAR); "
        "INSERT INTO src_se VALUES ('1','Ada'),('2','Ada'),('3','Bob'),('4','Cara'),('5','Dan'),('6','Eve'),('7','Fay'),('8','Gus'); "
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('se','1','se','2',2.0),('se','3','se','4',2.0),('se','5','se','6',-2.0),('se','7','se','8',-2.0)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "se", "unique_id_col": "unique_id"}],
            "link_mode": "dedupe_only",
        }
    )
    pb = {"se:::1:::se:::2": 0, "se:::3:::se:::4": 0, "se:::5:::se:::6": 0, "se:::7:::se:::8": 0}
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v_se", kind="em", blocking_hash="aaaa1111bbbb2222", threshold_weight=0.0, applied=True
            )
        )
        s.add(LabelSet(id="ls_se", name="HO_SE", kind="holdout"))
        s.flush()
        s.add(
            ReviewRound(
                id="rr_se",
                label_set_id="ls_se",
                model_in_version="v_se",
                status="completed",
                record_ids_json=list(pb),
                metrics_delta_json={
                    "kind": "holdout_4band",
                    "cutpoints": [-4.0, 0.0, 4.0],
                    "N_h": [20, 0, 0, 0],
                    "pair_band": pb,
                    "blocking_hash": "stale_hash",
                    "source_row_counts": {"se": 8},
                },
            )
        )
        s.flush()
        s.add_all(
            [
                Label(
                    label_set_id="ls_se",
                    round_id="rr_se",
                    uid_l="1",
                    src_l="se",
                    uid_r="2",
                    src_r="se",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_se",
                    round_id="rr_se",
                    uid_l="3",
                    src_l="se",
                    uid_r="4",
                    src_r="se",
                    clerical_match_score=0.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_se",
                    round_id="rr_se",
                    uid_l="5",
                    src_l="se",
                    uid_r="6",
                    src_r="se",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_se",
                    round_id="rr_se",
                    uid_l="7",
                    src_l="se",
                    uid_r="8",
                    src_r="se",
                    clerical_match_score=0.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
            ]
        )
        s.commit()

    assert (await client.get("/api/v1/dashboard/errors", params={"evaluation_mode": "auto"})).json()[
        "total_errors"
    ] == 0
    assert (await client.get("/api/v1/dashboard/errors", params={"evaluation_mode": "holdout"})).json()[
        "total_errors"
    ] == 2
    rep_ho = (await client.get("/api/v1/dashboard/report", params={"evaluation_mode": "holdout"})).json()
    assert (rep_ho["total_errors"], rep_ho["holdout_metrics"]["holdout_stale"]) == (2, True)
    assert (
        len(
            (await client.get("/api/v1/dashboard/curves", params={"evaluation_mode": "holdout"})).json()[
                "precision_recall"
            ]
        )
        >= 1
    )
    assert (await client.get("/api/v1/dashboard/kpis", params={"evaluation_mode": "holdout"})).json()[
        "f1_ci95"
    ] == pytest.approx(0.4752, abs=1e-4)


@pytest.mark.asyncio
async def test_dashboard_unstratified_linker_missing_unsure_and_unsure_only_meta(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify unstratified missing-unsure subtraction, unsure-only holdout meta, and missing pair_band fallback to band 0."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_u2 (unique_id VARCHAR, name VARCHAR); INSERT INTO src_u2 VALUES ('1','Ada'),('2','Ada'),('3','Bob'),('4','Cara'),('5','Ada'),('6','Ada')"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "u2", "unique_id_col": "unique_id"}],
            "link_mode": "dedupe_only",
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v_u2",
                kind="em",
                blocking_hash="aaaa1111bbbb2222",
                threshold_weight=0.0,
                settings_json=_H5_LINKER_SETTINGS,
                applied=True,
            )
        )
        s.add_all(
            [
                LabelSet(id="ls_u2", name="HO_U2", kind="holdout"),
                LabelSet(id="ls_u2_nb", name="HO_U2_NB", kind="holdout"),
            ]
        )
        s.flush()
        s.add_all(
            [
                ReviewRound(
                    id="rr_u2_unstr",
                    label_set_id="ls_u2",
                    model_in_version="v_u2",
                    status="completed",
                    record_ids_json=[
                        "u2:::1:::u2:::2",
                        "u2:::5:::u2:::6",
                        "u2:::91:::u2:::92",
                        "u2:::93:::u2:::94",
                        "u2:::95:::u2:::96",
                    ],
                    metrics_delta_json={
                        "kind": "holdout_4band",
                        "N_h": [],
                        "pair_band": {},
                        "blocking_hash": "aaaa1111bbbb2222",
                        "source_row_counts": {"u2": 6},
                    },
                ),
                ReviewRound(
                    id="rr_u2_onlyu",
                    label_set_id="ls_u2",
                    model_in_version="v_u2",
                    status="completed",
                    record_ids_json=["u2:::71:::u2:::72"],
                    metrics_delta_json={
                        "kind": "holdout_4band",
                        "N_h": [],
                        "pair_band": {},
                        "blocking_hash": "aaaa1111bbbb2222",
                        "source_row_counts": {"u2": 6},
                    },
                ),
                ReviewRound(
                    id="rr_u2_noband",
                    label_set_id="ls_u2_nb",
                    model_in_version="v_u2",
                    status="completed",
                    record_ids_json=["u2:::1:::u2:::2", "u2:::3:::u2:::4", "u2:::5:::u2:::6"],
                    metrics_delta_json={
                        "kind": "holdout_4band",
                        "cutpoints": [-4.0, 0.0, 4.0],
                        "N_h": [10, 0, 0, 10],
                        "pair_band": {"u2:::1:::u2:::2": 3, "u2:::3:::u2:::4": 0},
                        "blocking_hash": "aaaa1111bbbb2222",
                        "source_row_counts": {"u2": 6},
                    },
                ),
            ]
        )
        s.flush()
        s.add_all(
            [
                Label(
                    label_set_id="ls_u2",
                    round_id="rr_u2_unstr",
                    uid_l="1",
                    src_l="u2",
                    uid_r="2",
                    src_r="u2",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_u2",
                    round_id="rr_u2_unstr",
                    uid_l="5",
                    src_l="u2",
                    uid_r="6",
                    src_r="u2",
                    clerical_match_score=None,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_u2",
                    round_id="rr_u2_unstr",
                    uid_l="91",
                    src_l="u2",
                    uid_r="92",
                    src_r="u2",
                    clerical_match_score=None,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_u2",
                    round_id="rr_u2_unstr",
                    uid_l="93",
                    src_l="u2",
                    uid_r="94",
                    src_r="u2",
                    clerical_match_score=None,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_u2",
                    round_id="rr_u2_unstr",
                    uid_l="95",
                    src_l="u2",
                    uid_r="96",
                    src_r="u2",
                    clerical_match_score=None,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_u2",
                    round_id="rr_u2_onlyu",
                    uid_l="71",
                    src_l="u2",
                    uid_r="72",
                    src_r="u2",
                    clerical_match_score=None,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_u2_nb",
                    round_id="rr_u2_noband",
                    uid_l="1",
                    src_l="u2",
                    uid_r="2",
                    src_r="u2",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_u2_nb",
                    round_id="rr_u2_noband",
                    uid_l="3",
                    src_l="u2",
                    uid_r="4",
                    src_r="u2",
                    clerical_match_score=0.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_u2_nb",
                    round_id="rr_u2_noband",
                    uid_l="5",
                    src_l="u2",
                    uid_r="6",
                    src_r="u2",
                    clerical_match_score=None,
                    reviewer="u",
                    queue_source="holdout",
                ),
            ]
        )
        s.commit()

    r_un = (
        await client.get(
            "/api/v1/dashboard/kpis", params={"evaluation_mode": "holdout", "holdout_round_id": "rr_u2_unstr"}
        )
    ).json()
    assert r_un["n_unsure"] == 4
    assert r_un["f1_manski_lower"] == pytest.approx(2.0 / 6.0, abs=1e-4)

    r_onlyu = (
        await client.get(
            "/api/v1/dashboard/kpis", params={"evaluation_mode": "holdout", "holdout_round_id": "rr_u2_onlyu"}
        )
    ).json()
    assert r_onlyu["n_unsure"] == 1

    r_nb = await client.get(
        "/api/v1/dashboard/kpis", params={"evaluation_mode": "holdout", "holdout_round_id": "rr_u2_noband"}
    )
    assert r_nb.status_code == 422


def test_dashboard_kg_ws_high_precision_and_dominant_stratum_zero_error_protection() -> None:
    """Verify kg_ws produces strictly interior asymmetric CIs at Prec~0.98 and protects against dominant-stratum zero-error dips."""
    # High-precision regime (98 TP, 2 FP out of N=1000): Korn-Graubard is asymmetric & stays strictly in (0, 1)
    hi_prec = [{"band_id": 0, "clerical_match_score": 1.0, "match_weight": 3.0}] * 98 + [
        {"band_id": 0, "clerical_match_score": 0.0, "match_weight": 3.0}
    ] * 2
    p_ci, _ = compute_ht_precision_recall_ci95(hi_prec, [1000.0], 0.0)
    assert p_ci is not None
    lo, hi, hw = p_ci
    assert 0.92 < lo < 0.98 < hi < 1.0
    assert (0.98 - lo) > (hi - 0.98)  # Left tail strictly wider than right tail near 1.0
    assert hw == pytest.approx((hi - lo) / 2.0, abs=1e-4)

    # Dominant Stratum 0 (N=5000, n=50) has 0 errors while tiny Stratum 1 (N=500, n=50) has 1 FP:
    # Wendell-Schmee hypergeometric floor pulls lower bound down below naive KG-only bound
    dom_zero = (
        [{"band_id": 0, "clerical_match_score": 0.0, "match_weight": -4.0}] * 50
        + [{"band_id": 1, "clerical_match_score": 1.0, "match_weight": 4.0}] * 49
        + [{"band_id": 1, "clerical_match_score": 0.0, "match_weight": 4.0}]
    )
    hw_f1, f1_bounds = compute_ht_f1_ci95_bounds(dom_zero, [5000.0, 500.0], 0.0)
    assert hw_f1 is None  # One-sided Wendell-Schmee lower bound dominates
    assert f1_bounds is not None
    assert 0.50 < f1_bounds[0] < 0.85
    assert f1_bounds[1] <= 1.0


def test_dashboard_kg_ws_boundary_zero_hit_non_integer_pop_and_df1() -> None:
    """Verify non-integer Wendell-Schmee fallback, exact WS==0 bound (N=25, n=24), and df=1 Korn-Graubard path."""
    non_int_rows = [{"band_id": 0, "clerical_match_score": 0.0, "match_weight": -2.0}] * 2 + [
        {"band_id": 1, "clerical_match_score": 1.0, "match_weight": 2.0}
    ] * 2
    hw_ni, b_ni = compute_ht_f1_ci95_bounds(non_int_rows, [10.5, 2.0], 0.0)
    assert hw_ni is None
    assert b_ni is not None
    assert b_ni[0] == pytest.approx(0.32, abs=1e-3)

    ws_zero_rows = [{"band_id": 0, "clerical_match_score": 0.0, "match_weight": -2.0}] * 24 + [
        {"band_id": 1, "clerical_match_score": 1.0, "match_weight": 2.0}
    ] * 2
    assert compute_ht_f1_ci95_bounds(ws_zero_rows, [25.0, 2.0], 0.0) == (None, (0.8, 1.0, 0.1))

    df1_rows = [
        {"band_id": 0, "clerical_match_score": 1.0, "match_weight": 2.0},
        {"band_id": 0, "clerical_match_score": 0.0, "match_weight": 2.0},
    ]
    p_df1, _ = compute_ht_precision_recall_ci95(df1_rows, [10.0], 0.0)
    assert p_df1 is not None
    assert 0.0 <= p_df1[0] < 0.5 < p_df1[1] <= 1.0


@pytest.mark.asyncio
async def test_dashboard_zero_holdout_errors_no_fallthrough_round_history_and_auto_curves(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify T1-03 (0-error holdout does not fall through to training errors), P2-A1-02 (labels_current round history), and P3-A1-01 (holdout curves when truth_col lacks scored pairs)."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_z0 (unique_id VARCHAR, name VARCHAR, gt VARCHAR); INSERT INTO src_z0 VALUES ('1','Ada','g1'),('2','Ada','g1'),('3','Bob','g2'),('4','Cara','g3')"
    )
    temp_project_store.update_config(
        lambda c: c.update(
            {"sources": [{"name": "z0", "unique_id_col": "unique_id", "truth_col": "gt"}], "link_mode": "dedupe_only"}
        )
    )
    pb = {"z0:::1:::z0:::2": 3, "z0:::3:::z0:::4": 0}
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v_z0",
                kind="em",
                blocking_hash="aaaa1111bbbb2222",
                threshold_weight=0.0,
                settings_json=_H5_LINKER_SETTINGS,
                applied=True,
            )
        )
        s.add_all(
            [LabelSet(id="ls_ho_z0", name="HO", kind="holdout"), LabelSet(id="ls_tr_z0", name="TR", kind="human")]
        )
        s.flush()
        s.add_all(
            [
                ReviewRound(
                    id="rr_ho_z0",
                    label_set_id="ls_ho_z0",
                    model_in_version="v_z0",
                    status="completed",
                    record_ids_json=list(pb),
                    metrics_delta_json={
                        "kind": "holdout_4band",
                        "cutpoints": [-4.0, 0.0, 4.0],
                        "N_h": [10, 0, 0, 10],
                        "pair_band": pb,
                    },
                ),
                ReviewRound(
                    id="rr_tr_z0",
                    label_set_id="ls_tr_z0",
                    model_in_version="v_z0",
                    status="completed",
                    record_ids_json=[],
                ),
            ]
        )
        s.flush()
        s.add_all(
            [
                Label(
                    label_set_id="ls_ho_z0",
                    round_id="rr_ho_z0",
                    uid_l="1",
                    src_l="z0",
                    uid_r="2",
                    src_r="z0",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    label_set_id="ls_ho_z0",
                    round_id="rr_ho_z0",
                    uid_l="3",
                    src_l="z0",
                    uid_r="4",
                    src_r="z0",
                    clerical_match_score=0.0,
                    reviewer="u",
                    queue_source="holdout",
                ),
                Label(
                    id="l_tr_1",
                    label_set_id="ls_tr_z0",
                    round_id="rr_tr_z0",
                    uid_l="3",
                    src_l="z0",
                    uid_r="4",
                    src_r="z0",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="active",
                ),
                Label(
                    id="l_tr_2",
                    label_set_id="ls_tr_z0",
                    round_id="rr_tr_z0",
                    uid_l="3",
                    src_l="z0",
                    uid_r="4",
                    src_r="z0",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="active",
                ),
                Label(
                    id="l_tr_u1",
                    label_set_id="ls_tr_z0",
                    round_id="rr_tr_z0",
                    uid_l="1",
                    src_l="z0",
                    uid_r="2",
                    src_r="z0",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="active",
                ),
                Label(
                    id="l_tr_u2",
                    label_set_id="ls_tr_z0",
                    round_id="rr_tr_z0",
                    uid_l="1",
                    src_l="z0",
                    uid_r="2",
                    src_r="z0",
                    clerical_match_score=None,
                    reviewer="u",
                    queue_source="active",
                ),
            ]
        )
        s.commit()

    # P3-A1-01: truth_col="gt" is configured, but no scored_pairs exist -> auto curves must use holdout round instead of returning empty!
    curves_auto = (await client.get("/api/v1/dashboard/curves", params={"evaluation_mode": "auto"})).json()
    assert len(curves_auto["precision_recall"]) >= 1

    # T1-03: holdout round has 100% accuracy (0 errors), while training labels have 1 FN (3-4 scored < 0, clerical=1.0) -> auto errors must stay 0!
    errs_auto = (await client.get("/api/v1/dashboard/errors", params={"evaluation_mode": "auto"})).json()
    assert errs_auto["total_errors"] == 0
    assert errs_auto["errors"] == []

    # P2-A1-02: rr_tr_z0 had 2 decided labels for (3,4) and 1 reverted-to-None pair (1,2) -> labels_current count is 1, not 3!
    kpis = (await client.get("/api/v1/dashboard/kpis", params={"evaluation_mode": "training"})).json()
    tr_hist = next(r for r in kpis["round_history"] if r["round_id"] == "rr_tr_z0")
    assert tr_hist["labeled_count"] == 1


@pytest.mark.asyncio
async def test_dashboard_curves_truth_explosion_and_view_signature_fallbacks(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify truth_curves_fallback 422 explosion vs plain ValueError fallback and cluster view signature edge cases."""
    from fused_engine.api.routers import dashboard_curves as dc_mod

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_ce (unique_id VARCHAR, gt VARCHAR); INSERT INTO src_ce VALUES ('1','g1'),('2','g1')")
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('1','2',3.0)"
    )
    con.execute("CREATE VIEW clusters_v_ce AS SELECT 'c1' AS cluster_id, '1' AS unique_id")
    temp_project_store.update_config(
        lambda c: c.update({"sources": [{"name": "ce", "unique_id_col": "unique_id", "truth_col": "gt"}]})
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v_ce", kind="em", threshold_weight=0.0, applied=True))
        s.commit()

    assert (await client.get("/api/v1/dashboard/cluster-metrics")).json()["total_clusters"] == 1
    with monkeypatch.context() as mp:
        mp.setattr(
            dc_mod,
            "compute_pairwise_truth_space",
            lambda **_kw: (_ for _ in ()).throw(ValueError("TRUTH_CLUSTER_EXPLOSION: boom")),
        )
        r_422 = await client.get("/api/v1/dashboard/curves")
        assert r_422.status_code == 422
    with monkeypatch.context() as mp:
        mp.setattr(
            dc_mod, "compute_pairwise_truth_space", lambda **_kw: (_ for _ in ()).throw(ValueError("minor truth error"))
        )
        r_fb = await client.get("/api/v1/dashboard/curves")
        assert r_fb.status_code == 200


def test_f083_dashboard_holdout_eval_ignores_stale_blocking_hash_pool(tmp_path: Path) -> None:
    """Verify F-083: evaluate_clerical_kpis and compute_holdout_evaluation ignore older blocking hash review_pool/scored files."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from fused_engine.api.routers.dashboard_holdout_context import HoldoutEvalContext
    from fused_engine.api.routers.dashboard_holdout_eval import compute_holdout_evaluation, evaluate_clerical_kpis

    with ProjectStore.open_project(tmp_path / "f083_dash") as st:
        old_bh = "3" * 16
        new_bh = "4" * 16
        pool_dir = st.project_dir / "pairs" / old_bh / "pool"
        pool_dir.mkdir(parents=True)
        pq.write_table(
            pa.table(
                {
                    "unique_id_l": ["1", "3"],
                    "unique_id_r": ["2", "4"],
                    "match_weight": [5.0, -5.0],
                    "match_probability": [0.97, 0.03],
                }
            ),
            pool_dir / "review_pool_v0001.parquet",
        )
        with st.uow() as s:
            s.add(ModelVersion(version="v0001", kind="em", blocking_hash=old_bh, settings_json={}, applied=True))
            s.add(LabelSet(id="ls_f083", name="Clerical", kind="clerical"))
            s.flush()
            s.add(
                Label(
                    label_set_id="ls_f083",
                    uid_l="1",
                    src_l="default",
                    uid_r="2",
                    src_r="default",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="uncertainty",
                )
            )
            s.add(
                Label(
                    label_set_id="ls_f083",
                    uid_l="3",
                    src_l="default",
                    uid_r="4",
                    src_r="default",
                    clerical_match_score=0.0,
                    reviewer="u",
                    queue_source="uncertainty",
                )
            )

        st.write_config({**st.read_config(), "active_blocking_hash": old_bh, "active_model_version": "v0001"})
        con = st.get_duckdb_connection()
        mv = st.get_active_or_latest_model("v0001")
        ctx_ho = HoldoutEvalContext(
            round_id="r1",
            label_set_id="ls_f083",
            cutpoints=[-4.0, 0.0, 4.0],
            band_populations=[],
            pair_band_ci={},
            rows=[("1", "2", 1.0, "default", "default"), ("3", "4", 0.0, "default", "default")],
        )
        with st.get_sqlite_session() as s:
            kpis_old = evaluate_clerical_kpis(con, st, s, mv, st.read_config(), "v0001", "ls_f083", 0.0, None)
            assert kpis_old is not None
            assert kpis_old["f1"] == pytest.approx(1.0)
        recs_old, _m_old, _e_old, _t_old = compute_holdout_evaluation(
            con, st, mv, st.read_config(), ctx_ho, threshold_w=0.0
        )
        assert len(recs_old) > 0

        st.write_config({**st.read_config(), "active_blocking_hash": new_bh, "active_model_version": "v0001"})
        with st.get_sqlite_session() as s:
            assert evaluate_clerical_kpis(con, st, s, mv, st.read_config(), "v0001", "ls_f083", 0.0, None) is None
        recs_new, _m_new, _e_new, _t_new = compute_holdout_evaluation(
            con, st, mv, st.read_config(), ctx_ho, threshold_w=0.0
        )
        assert recs_new == []


@pytest.mark.asyncio
async def test_f035_dashboard_errors_preserves_benchmark_errors_when_nan_weight_exists(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify F-035: GET /api/v1/dashboard/errors returns all legitimate benchmark errors even when NaN/+Inf match_weight rows exist."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_err (unique_id VARCHAR, gt VARCHAR); "
        "INSERT INTO src_err VALUES ('1', 'c1'), ('2', 'c1'), ('3', 'c2'), ('4', 'c3'), ('5', 'c4');"
    )
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES "
        "('1', '2', -2.5), "
        "('2', '3', 3.5), "
        "('3', '4', 'NaN'::DOUBLE), "
        "('4', '5', 'Infinity'::DOUBLE);"
    )
    temp_project_store.update_config(
        lambda c: c.update({"sources": [{"name": "err", "unique_id_col": "unique_id", "truth_col": "gt"}]})
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v_f035", kind="em", threshold_weight=0.0, applied=True))
        s.commit()

    resp = await client.get("/api/v1/dashboard/errors", params={"evaluation_mode": "auto"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_errors"] == 2
    got = {(e["left_id"], e["right_id"], e["error_type"]) for e in body["errors"]}
    assert got == {("1", "2", "false_negative"), ("2", "3", "false_positive")}


@pytest.mark.asyncio
async def test_dashboard_kpis_oasis_mcc_clamping_fbeta_and_sources_metadata(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify KPI assembly for oasis_metrics, MCC clamping, f0_5/f2 fbeta fallback, label_set_kind, and __row stripping."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_m ( __row BIGINT, unique_id VARCHAR, name VARCHAR ); INSERT INTO src_m VALUES (1, '1', 'Ada')"
    )
    temp_project_store.update_config(
        lambda c: c.update({"sources": [{"name": "m", "unique_id_col": "unique_id"}], "link_mode": "dedupe_only"})
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_k1", name="Clerical", kind="clerical"))
        s.flush()
        s.add(
            ModelVersion(
                version="v_oasis_1",
                kind="em",
                blocking_hash="a" * 16,
                threshold_weight=1.25,
                label_set_id="ls_k1",
                applied=True,
                metrics_json={
                    "precision": 0.8,
                    "recall": 0.6,
                    "f1": 0.6857,
                    "f1_ci95": float("nan"),
                    "mcc": 1.75,
                    "pr_auc": 0.77,
                    "b3_precision": 0.81,
                    "b3_recall": 0.62,
                    "b3_f1": 0.7,
                    "oasis_precision": 0.82,
                    "oasis_recall": 0.71,
                    "oasis_f1": 0.76,
                    "oasis_tp": 14.5,
                    "oasis_fp": 3.2,
                    "oasis_fn": 5.8,
                    "oasis_total_matches": 20.3,
                    "oasis_sample_size": 30,
                    "oasis_population_size": 400,
                },
            )
        )
        s.add(
            ModelVersion(
                version="v_oasis_neg",
                kind="em",
                blocking_hash="a" * 16,
                threshold_weight=0.0,
                applied=False,
                metrics_json={
                    "precision": 0.5,
                    "recall": 0.5,
                    "f1": 0.5,
                    "f0_5": 0.61,
                    "f2": 0.62,
                    "f1_ci95": 0.04,
                    "mcc": -1.5,
                    "oasis_f1": 0.0,
                    "oasis_tp": -3.0,
                    "oasis_fp": -1.0,
                    "oasis_fn": -2.0,
                    "oasis_total_matches": -5.0,
                    "oasis_sample_size": -4,
                    "oasis_population_size": -9,
                },
            )
        )
        s.commit()

    k1 = (await client.get("/api/v1/dashboard/kpis", params={"model_version": "v_oasis_1"})).json()
    assert k1["source_name"] == "m"
    assert k1["source_columns"] == ["unique_id", "name"]
    assert k1["label_set_kind"] == "clerical"
    assert k1["evaluation_source"] == "model_metrics"
    assert k1["effective_sample_size"] is None
    assert k1["f1_ci95"] is None
    assert k1["mcc"] == pytest.approx(1.0)
    assert k1["pr_auc"] == pytest.approx(0.77)
    assert k1["b3_precision"] == pytest.approx(0.81)
    assert k1["b3_recall"] == pytest.approx(0.62)
    assert k1["b3_f1"] == pytest.approx(0.7)
    assert k1["f0_5"] == pytest.approx(0.75, abs=0.01)
    assert k1["f2"] == pytest.approx(0.6316, abs=0.01)
    assert k1["oasis_metrics"] == {
        "precision": pytest.approx(0.82),
        "recall": pytest.approx(0.71),
        "f1": pytest.approx(0.76),
        "tp": pytest.approx(14.5),
        "fp": pytest.approx(3.2),
        "fn": pytest.approx(5.8),
        "total_matches": pytest.approx(20.3),
        "sample_size": 30,
        "population_size": 400,
    }

    k2 = (await client.get("/api/v1/dashboard/kpis", params={"model_version": "v_oasis_neg"})).json()
    assert k2["mcc"] == pytest.approx(-1.0)
    assert k2["f0_5"] == pytest.approx(0.61)
    assert k2["f2"] == pytest.approx(0.62)
    assert k2["f1_ci95"] == pytest.approx(0.04)
    assert k2["oasis_metrics"] == {
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "tp": 0.0,
        "fp": 0.0,
        "fn": 0.0,
        "total_matches": 0.0,
        "sample_size": 0,
        "population_size": 0,
    }


@pytest.mark.asyncio
async def test_dashboard_truth_none_holdout_empty_training_mode_and_cursor_fallback(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify truth_col=__none__ clears stale metrics, mode=holdout empty returns truth_col, mode=training skips truth, and cursor failure."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_t (unique_id VARCHAR, gt VARCHAR); INSERT INTO src_t VALUES ('1','g1'),('2','g1')")
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('1','2',3.0)"
    )
    con.execute(
        "CREATE TABLE clusters_v_t1 (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters_v_t1 VALUES ('c1','1'),('c1','2')"
    )

    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v_t1",
                kind="em",
                blocking_hash="b" * 16,
                threshold_weight=0.0,
                applied=True,
                metrics_json={"f1": 0.91, "precision": 0.91, "recall": 0.91},
            )
        )
        s.add(LabelSet(id="ls_t1", name="Human", kind="human"))
        s.flush()
        s.add(
            Label(
                label_set_id="ls_t1",
                uid_l="1",
                src_l="t",
                uid_r="2",
                src_r="t",
                clerical_match_score=1.0,
                reviewer="u",
                queue_source="random",
            )
        )
        s.commit()

    temp_project_store.update_config(
        lambda c: c.update({"sources": [{"name": "t", "unique_id_col": "unique_id", "truth_col": "__none__"}]})
    )
    k_none = (await client.get("/api/v1/dashboard/kpis", params={"evaluation_mode": "auto"})).json()
    assert k_none["truth_col"] is None
    assert k_none["evaluation_source"] == "clerical_labels"
    assert k_none["effective_sample_size"] == pytest.approx(1.0)

    temp_project_store.update_config(
        lambda c: c.update({"sources": [{"name": "t", "unique_id_col": "unique_id", "truth_col": "gt"}]})
    )
    k_ho_empty = (await client.get("/api/v1/dashboard/kpis", params={"evaluation_mode": "holdout"})).json()
    assert k_ho_empty["evaluation_source"] == "none"
    assert k_ho_empty["truth_col"] == "gt"
    assert k_ho_empty["f1"] == 0.0
    assert k_ho_empty["labels_count"] == 0

    c_train = (await client.get("/api/v1/dashboard/curves", params={"evaluation_mode": "training"})).json()
    assert len(c_train["precision_recall"]) >= 1
    k_train = (await client.get("/api/v1/dashboard/kpis", params={"evaluation_mode": "training"})).json()
    assert k_train["evaluation_source"] == "clerical_labels"

    monkeypatch.setattr(
        temp_project_store, "get_duckdb_cursor", lambda: (_ for _ in ()).throw(RuntimeError("duck down"))
    )
    k_err_auto = (await client.get("/api/v1/dashboard/kpis", params={"evaluation_mode": "auto"})).json()
    assert k_err_auto["labels_count"] == 1
    assert k_err_auto["total_records"] == 0
    k_err_ho = (await client.get("/api/v1/dashboard/kpis", params={"evaluation_mode": "holdout"})).json()
    assert k_err_ho["labels_count"] == 0


@pytest.mark.asyncio
async def test_dashboard_routes_compare_models_cluster_metrics_errors_and_report_guards(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify compare-models HTTP routes, cluster-metrics DuckDB error fallback, errors mv=None, and report blind/error flags."""
    from fused_engine.api.routers import dashboard as dash_router

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE clusters_v_duck_only (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters_v_duck_only VALUES ('c1','1'),('c2','2')"
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v_cmp_1",
                kind="em",
                blocking_hash="c" * 16,
                threshold_weight=0.0,
                applied=True,
                metrics_json={
                    "f1": 0.7,
                    "cluster_metrics": {
                        "total_clusters": 4,
                        "singletons": 2,
                        "multi_record_clusters": 2,
                        "max_cluster_size": 3,
                    },
                },
                settings_json={"probability_two_random_records_match": 0.001, "comparisons": []},
            )
        )
        s.add(
            ModelVersion(
                version="v_cmp_2",
                kind="em",
                blocking_hash="c" * 16,
                threshold_weight=0.5,
                applied=False,
                metrics_json={"f1": 0.85},
                settings_json={"probability_two_random_records_match": 0.002, "comparisons": []},
            )
        )
        s.commit()

    r_cmp = await client.get(
        "/api/v1/dashboard/compare-models", params={"left_version": "v_cmp_1", "right_version": "v_cmp_2"}
    )
    assert r_cmp.status_code == 200
    assert r_cmp.json()["metric_deltas"]["f1"] == pytest.approx(0.15)
    assert (
        await client.get(
            "/api/v1/dashboard/compare-models", params={"left_version": "missing", "right_version": "v_cmp_2"}
        )
    ).status_code == 404
    assert (
        await client.get(
            "/api/v1/dashboard/compare-models", params={"left_version": "v_cmp_1", "right_version": "missing"}
        )
    ).status_code == 404

    with monkeypatch.context() as mp:
        mp.setattr(dash_router, "get_model_version", lambda _s, _v: None)
        r_cm_duck = await client.get("/api/v1/dashboard/cluster-metrics", params={"model_version": "v_duck_only"})
        assert r_cm_duck.status_code == 200
        assert r_cm_duck.json()["total_clusters"] == 2

    with monkeypatch.context() as mp:
        mp.setattr(
            dash_router,
            "resolve_version_clusters_table",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("cluster lookup boom")),
        )
        r_cm_fb = await client.get("/api/v1/dashboard/cluster-metrics", params={"model_version": "v_cmp_1"})
        assert r_cm_fb.status_code == 200
        assert r_cm_fb.json()["total_clusters"] == 4

    with monkeypatch.context() as mp:
        mp.setattr(dash_router, "get_model_version", lambda _s, _v: None)
        r_errs_none = await client.get("/api/v1/dashboard/errors")
        assert r_errs_none.status_code == 200
        assert r_errs_none.json()["run_id"] == "active"

    with temp_project_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_ho_blind", name="BlindHO", kind="holdout"))
        s.flush()
        s.add(
            ReviewRound(
                id="rr_ho_blind",
                label_set_id="ls_ho_blind",
                model_in_version="v_cmp_1",
                status="in_progress",
                record_ids_json=["1:2"],
                metrics_delta_json={"kind": "holdout_4band", "cutpoints": [-4.0, 0.0, 4.0], "N_h": [1, 0, 0, 0]},
            )
        )
        s.commit()

    r_rep_locked = await client.get("/api/v1/dashboard/report", params={"include_error_pairs": "true"})
    assert r_rep_locked.status_code == 409
    assert r_rep_locked.json()["code"] == "HOLDOUT_BLIND_LOCKED"

    r_rep_safe = await client.get("/api/v1/dashboard/report", params={"include_error_pairs": "false"})
    assert r_rep_safe.status_code == 200
    rep_body = r_rep_safe.json()
    assert rep_body["blind_holdout_locked"] is True
    assert rep_body["holdout_metrics"] is None
    assert rep_body["error_pairs"] == []
    assert rep_body["total_errors"] == 0


@pytest.mark.asyncio
async def test_dashboard_stale_holdout_auto_vs_holdout_and_report_error_collection(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify skip_stale=(mode=='auto') across kpis/curves/errors and report error fallback when DuckDB fails."""
    from fused_engine.api.routers import dashboard as dash_router

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_s (unique_id VARCHAR, name VARCHAR); INSERT INTO src_s VALUES ('1','Ada'),('2','Ada')"
    )
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('1','2',5.0)"
    )
    temp_project_store.update_config(
        lambda c: c.update({"sources": [{"name": "s", "unique_id_col": "unique_id"}], "link_mode": "dedupe_only"})
    )
    pb = {"s:::1:::s:::2": 3}
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v_stale_1",
                kind="em",
                blocking_hash="new_bhash_1111",
                threshold_weight=0.0,
                applied=True,
                metrics_json={"f1": 0.44},
            )
        )
        s.add(LabelSet(id="ls_ho_st", name="StaleHO", kind="holdout"))
        s.flush()
        s.add(
            ReviewRound(
                id="rr_ho_st",
                label_set_id="ls_ho_st",
                model_in_version="v_stale_1",
                status="completed",
                record_ids_json=list(pb),
                metrics_delta_json={
                    "kind": "holdout_4band",
                    "blocking_hash": "old_bhash_0000",
                    "cutpoints": [-4.0, 0.0, 4.0],
                    "N_h": [0, 0, 0, 10],
                    "pair_band": pb,
                },
            )
        )
        s.flush()
        s.add(
            Label(
                label_set_id="ls_ho_st",
                round_id="rr_ho_st",
                uid_l="1",
                src_l="s",
                uid_r="2",
                src_r="s",
                clerical_match_score=0.0,
                reviewer="u",
                queue_source="holdout",
            )
        )
        s.commit()

    k_ho = (await client.get("/api/v1/dashboard/kpis", params={"evaluation_mode": "holdout"})).json()
    assert k_ho["evaluation_source"] == "holdout"
    assert k_ho["holdout_stale"] is True
    assert k_ho["holdout_stale_reason"]

    k_auto = (await client.get("/api/v1/dashboard/kpis", params={"evaluation_mode": "auto"})).json()
    assert k_auto["evaluation_source"] == "model_metrics"
    assert k_auto["holdout_stale"] is False

    c_ho = (await client.get("/api/v1/dashboard/curves", params={"evaluation_mode": "holdout"})).json()
    assert len(c_ho["precision_recall"]) >= 1
    c_auto = (await client.get("/api/v1/dashboard/curves", params={"evaluation_mode": "auto"})).json()
    assert c_auto["precision_recall"] == []

    e_ho = (await client.get("/api/v1/dashboard/errors", params={"evaluation_mode": "holdout"})).json()
    assert e_ho["total_errors"] == 1
    e_auto = (await client.get("/api/v1/dashboard/errors", params={"evaluation_mode": "auto"})).json()
    assert e_auto["total_errors"] == 0

    r_rep_tr = await client.get(
        "/api/v1/dashboard/report", params={"evaluation_mode": "training", "include_error_pairs": "true"}
    )
    assert r_rep_tr.status_code == 200
    assert r_rep_tr.json()["holdout_metrics"] is not None

    with monkeypatch.context() as mp:
        mp.setattr(
            dash_router, "collect_dashboard_errors", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("err boom"))
        )
        r_rep_err_fb = await client.get(
            "/api/v1/dashboard/report", params={"evaluation_mode": "holdout", "include_error_pairs": "true"}
        )
        assert r_rep_err_fb.status_code == 200
        assert r_rep_err_fb.json()["error_pairs"] == []


def _add_lbl(
    sess: Any,
    lsid: str,
    ul: str,
    sl: str,
    ur: str,
    sr: str,
    score: float | None,
    *,
    rid: str | None = None,
    ts: datetime | None = None,
) -> None:
    sess.add(
        Label(
            label_set_id=lsid,
            round_id=rid,
            uid_l=ul,
            src_l=sl,
            uid_r=ur,
            src_r=sr,
            clerical_match_score=score,
            reviewer="u",
            queue_source="manual",
            created_at=ts or datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC),
        )
    )


def test_count_non_holdout_labels_sql_cfg_sources_and_orm_fallback(temp_project_store: ProjectStore) -> None:
    """Verify count_non_holdout_labels_sql cfg/Meta dedupe-source precedence, link_only default isolation, and ORM fallback."""
    with temp_project_store.get_sqlite_session() as sess:
        meta = sess.get(Meta, 1)
        assert meta is not None
        meta.draft_config_json = {"link_mode": "dedupe_only", "sources": [{"name": "OTHER"}]}
        sess.add_all([LabelSet(id="ls_h", name="H", kind="human"), LabelSet(id="ls_ho", name="HO", kind="holdout")])
        sess.flush()
        _add_lbl(sess, "ls_h", "1", "cust_a", "2", "cust_a", 1.0)
        _add_lbl(sess, "ls_h", "1", "default", "2", "default", 1.0)
        _add_lbl(sess, "ls_h", "1", "other", "2", "other", 1.0)
        _add_lbl(sess, "ls_h", "5", "cust_a", "6", "cust_a", None)
        _add_lbl(sess, "ls_h", "11", "default", "12", "default", 1.0)
        _add_lbl(sess, "ls_h", "12", "default", "11", "default", 1.0)
        _add_lbl(sess, "ls_ho", "9", "cust_a", "10", "cust_a", 1.0)
        sess.commit()

        cfg_dedupe = {"link_mode": "dedupe_only", "sources": [{"name": "CUST_A"}, {"name": "CUST_B"}]}
        assert count_non_holdout_labels_sql(sess, cfg_dedupe) == 3

        cfg_link = {"link_mode": "link_only", "sources": [{"name": "cust_a"}, {"name": "cust_b"}]}
        assert count_non_holdout_labels_sql(sess, cfg_link) == 4
        assert count_non_holdout_labels_sql(sess, {"sources": []}) == 3
        assert count_non_holdout_labels_sql(sess, None) == 3

        sess.execute(text("DROP VIEW IF EXISTS labels_current"))
        assert count_non_holdout_labels_sql(sess, None) == 3


def test_cfg_single_dedupe_source_and_infer_single_label_source_edges(temp_project_store: ProjectStore) -> None:
    """Verify Meta(1) lookup vs missing-Meta single-source inference across left/right/multi-source rows."""
    with temp_project_store.get_sqlite_session() as sess:
        meta = sess.get(Meta, 1)
        assert meta is not None
        meta.draft_config_json = {"link_mode": "dedupe_only", "sources": [{"name": "cust_a"}]}
        sess.add(LabelSet(id="ls_inf", name="Inf", kind="human"))
        sess.flush()
        _add_lbl(sess, "ls_inf", "1", "cust_a", "2", "cust_a", 1.0)
        _add_lbl(sess, "ls_inf", "1", "other", "2", "other", 1.0)
        _add_lbl(sess, "ls_inf", "1", "default", "2", "default", 1.0)
        sess.commit()
        assert count_non_holdout_labels_sql(sess, None) == 2

        meta.draft_config_json = cast("Any", ["not_a_mapping"])
        sess.commit()
        assert count_non_holdout_labels_sql(sess, None) == 3

    with temp_project_store.get_sqlite_session() as sess:
        sess.query(Label).delete()
        sess.query(Meta).delete()
        sess.flush()
        _add_lbl(sess, "ls_inf", "1", "CUST_A", "2", "default", 1.0)
        _add_lbl(sess, "ls_inf", "1", "default", "2", "default", 1.0)
        sess.commit()
        rows_l = load_sqlite_label_rows(sess, None)
        assert rows_l == [("1", "2", 1.0, "cust_a", "cust_a")]

    with temp_project_store.get_sqlite_session() as sess:
        sess.query(Label).delete()
        sess.flush()
        _add_lbl(sess, "ls_inf", "1", "default", "2", "CUST_A", 1.0)
        _add_lbl(sess, "ls_inf", "1", "default", "2", "default", 1.0)
        sess.commit()
        rows_r = load_sqlite_label_rows(sess, None)
        assert rows_r == [("1", "2", 1.0, "cust_a", "cust_a")]

    with temp_project_store.get_sqlite_session() as sess:
        sess.query(Label).delete()
        sess.flush()
        _add_lbl(sess, "ls_inf", "1", "src_a", "2", "src_b", 1.0)
        _add_lbl(sess, "ls_inf", "3", "default", "4", "default", 1.0)
        sess.commit()
        rows_multi = load_sqlite_label_rows(sess, None)
        assert len(rows_multi) == 2
        assert ("3", "4", 1.0, "default", "default") in rows_multi


def test_load_sqlite_label_rows_canon_dedup_and_orm_fallback(
    temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify load_sqlite_label_rows ORM fallback (dropped view), active_lsid=None/empty/non-empty, priority, and pair canonicalization."""
    t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    with temp_project_store.get_sqlite_session() as sess:
        sess.add_all(
            [
                LabelSet(id="ls_a", name="Holdout", kind="holdout"),
                LabelSet(id="ls_b", name="HumanTarget", kind="human"),
                LabelSet(id="ls_c", name="AutoLow", kind="auto"),
                LabelSet(id="ls_d", name="HumanOther", kind="human"),
                LabelSet(id="ls_m", name="EmptyHuman", kind="human"),
                LabelSet(id="ls_z", name="Imported", kind="imported"),
            ]
        )
        sess.flush()
        _add_lbl(sess, "ls_a", "5", "crm", "6", "erp", 1.0, ts=t0)
        _add_lbl(sess, "ls_b", "2", "ERP", "1", "CRM", 0.0, ts=t0)
        _add_lbl(sess, "ls_b", "1", "crm", "2", "erp", 1.0, ts=t0 - timedelta(seconds=10))
        _add_lbl(sess, "ls_b", "7", "crm", "8", "erp", 1.0, ts=t0)
        _add_lbl(sess, "ls_c", "11", "crm", "12", "erp", 1.0, ts=t0)
        _add_lbl(sess, "ls_d", "9", "crm", "10", "erp", 1.0, ts=t0)
        _add_lbl(sess, "ls_z", "1", "crm", "2", "erp", 1.0, ts=t0 + timedelta(seconds=10))
        _add_lbl(sess, "ls_z", "3", "crm", "4", "erp", 1.0, ts=t0)
        sess.commit()

        assert load_sqlite_label_rows(sess, "ls_m") == []

        raw_exec = sess.execute

        def _exec_no_text(stmt: Any, *args: Any, **kwargs: Any) -> Any:
            if isinstance(stmt, TextClause):
                raise RuntimeError("view unavailable")
            return raw_exec(stmt, *args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(sess, "execute", _exec_no_text)
            assert load_sqlite_label_rows(sess, "ls_m") == []

        sess.execute(text("DROP VIEW IF EXISTS labels_current"))
        active_rows = load_sqlite_label_rows(sess, "ls_b")
        assert sorted(active_rows) == [
            ("1", "2", 0.0, "crm", "erp"),
            ("3", "4", 1.0, "crm", "erp"),
            ("7", "8", 1.0, "crm", "erp"),
        ]

        all_rows = load_sqlite_label_rows(sess, None)
        assert sorted(all_rows) == [
            ("1", "2", 0.0, "crm", "erp"),
            ("11", "12", 1.0, "crm", "erp"),
            ("3", "4", 1.0, "crm", "erp"),
            ("7", "8", 1.0, "crm", "erp"),
            ("9", "10", 1.0, "crm", "erp"),
        ]


def test_resolve_single_holdout_src_and_source_row_counts_edges(
    temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify resolve_single_holdout_src and compute_source_row_counts keyword args, casing, and negative-count guards."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_a (unique_id VARCHAR); INSERT INTO src_a VALUES ('1'), ('2')")
    con.execute("CREATE TABLE src_b (unique_id VARCHAR); INSERT INTO src_b VALUES ('1'), ('2'), ('3')")

    assert compute_source_row_counts(con=con, cfg={"sources": []}, input_tables={"MIXED_A": "src_a", "": "src_a"}) == {
        "mixed_a": 2
    }
    temp_project_store.update_table_count("norm_mixed_x", -1)
    temp_project_store.update_table_count("src_mixed_x", 7)
    assert compute_source_row_counts(None, {"sources": [{"name": "MIXED_X"}]}, temp_project_store) == {"mixed_x": 7}
    assert compute_source_row_counts(None, {"sources": [{"name": "missing_rc"}]}, temp_project_store) == {}
    assert compute_source_row_counts(None, {"sources": [{"name": "missing_rc"}]}, None) == {}
    with monkeypatch.context() as mp:
        mp.setattr(temp_project_store, "get_duckdb_cursor", lambda: (_ for _ in ()).throw(RuntimeError("cursor boom")))
        assert store_source_row_counts(temp_project_store, {"sources": [{"name": "MIXED_X"}]}) == {"mixed_x": 7}

    assert (
        resolve_single_holdout_src(
            con=con, cfg={"sources": [{"name": "a"}, {"name": "b"}]}, input_tables={"ONLY_ONE": "src_a"}
        )
        == "only_one"
    )
    assert (
        resolve_single_holdout_src(con, {"link_mode": "link_only", "sources": [{"name": "a"}, {"name": "b"}]}) is None
    )
    con.execute("DROP TABLE src_b")
    assert resolve_single_holdout_src(con, {}) == "a"
    assert resolve_single_holdout_src(None, {"sources": ["bad", {"name": ""}, {"name": "MY_SRC"}]}) == "my_src"
    assert resolve_single_holdout_src(None, {"sources": [{"name": "a"}, {"name": "b"}]}) is None


def test_holdout_context_orm_fallback_and_blind_lock(temp_project_store: ProjectStore) -> None:
    """Verify HoldoutEvalContext blind-lock boundary and ORM fallback when labels_current view is dropped."""
    t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(ModelVersion(version="v1", kind="em", blocking_hash="0" * 16, applied=True))
        sess.add_all(
            [
                LabelSet(id="ls_a", name="A", kind="holdout"),
                LabelSet(id="ls_b", name="B", kind="holdout"),
                LabelSet(id="ls_c", name="C", kind="holdout"),
            ]
        )
        sess.flush()
        sess.add_all(
            [
                ReviewRound(
                    id="rr_a",
                    label_set_id="ls_a",
                    model_in_version="v1",
                    status="pending",
                    record_ids_json=["alpha:::9:::beta:::9"],
                    started_at=t0,
                ),
                ReviewRound(
                    id="rr_empty",
                    label_set_id="ls_a",
                    model_in_version="v1",
                    status="in_progress",
                    record_ids_json=[],
                    started_at=t0 + timedelta(seconds=1),
                ),
                ReviewRound(
                    id="rr_b",
                    label_set_id="ls_b",
                    model_in_version="v1",
                    status="in_progress",
                    record_ids_json=["alpha:::1:::beta:::2", "alpha:::3:::beta:::4"],
                    started_at=t0 + timedelta(seconds=2),
                ),
                ReviewRound(
                    id="rr_c",
                    label_set_id="ls_c",
                    model_in_version="v1",
                    status="completed",
                    record_ids_json=["alpha:::7:::beta:::8"],
                    started_at=t0 + timedelta(seconds=3),
                ),
            ]
        )
        sess.flush()
        assert has_blind_locked_holdout_round(sess) is True
        sess.execute(text("DROP VIEW IF EXISTS labels_current"))
        _add_lbl(sess, "ls_a", "9", "alpha", "9", "beta", 1.0, rid="rr_a")
        _add_lbl(sess, "ls_c", "7", "alpha", "8", "beta", 1.0, rid="rr_c")
        _add_lbl(sess, "ls_b", "1", "alpha", "2", "beta", 1.0, rid="rr_b")
        _add_lbl(sess, "ls_b", "3", "alpha", "4", "beta", None, rid="rr_b")
        sess.commit()

        assert has_blind_locked_holdout_round(sess) is True
        ctx_b = resolve_holdout_evaluation_context(session=sess, holdout_round_id="rr_b")
        assert ctx_b is not None
        assert ctx_b.rows == []

        _add_lbl(sess, "ls_b", "3", "alpha", "4", "beta", 0.0, rid="rr_b", ts=t0 + timedelta(seconds=5))
        sess.commit()
        assert has_blind_locked_holdout_round(sess) is False

        _add_lbl(sess, "ls_b", "5", "", "6", "", 1.0, rid="rr_b")
        sess.commit()
        assert has_blind_locked_holdout_round(sess) is False
        ctx_b_open = resolve_holdout_evaluation_context(session=sess, holdout_round_id="rr_b")
        assert ctx_b_open is not None
        assert sorted(ctx_b_open.rows) == [
            ("1", "2", 1.0, "alpha", "beta"),
            ("3", "4", 0.0, "alpha", "beta"),
            ("5", "6", 1.0, "", ""),
        ]
        assert ctx_b_open.unsure_rows == [("3", "4", "alpha", "beta")]


def test_holdout_context_roundless_response_rate_and_defaults(temp_project_store: ProjectStore) -> None:
    """Verify HoldoutEvalContext defaults and roundless holdout total_sampled/response_rate edge cases."""
    default_ctx = HoldoutEvalContext(
        round_id=None, label_set_id="ls", cutpoints=[-4.0, 0.0, 4.0], band_populations=[], pair_band_ci={}, rows=[]
    )
    assert (default_ctx.total_sampled, default_ctx.n_unsure, default_ctx.stale) == (0, 0, False)

    with temp_project_store.get_sqlite_session() as sess:
        sess.add(LabelSet(id="ls_rl", name="RL", kind="holdout"))
        sess.commit()
        ctx_zero = resolve_holdout_evaluation_context(session=sess)
        assert ctx_zero is not None
        assert (ctx_zero.stale, ctx_zero.total_sampled, ctx_zero.n_unsure, ctx_zero.response_rate) == (
            False,
            0,
            0,
            None,
        )

        _add_lbl(sess, "ls_rl", "1", "alpha", "2", "beta", 1.0, rid=None)
        sess.commit()
        ctx_one = resolve_holdout_evaluation_context(session=sess)
        assert ctx_one is not None
        assert ctx_one.response_rate == pytest.approx(1.0)

        _add_lbl(sess, "ls_rl", "3", "alpha", "4", "beta", 0.0, rid=None)
        _add_lbl(sess, "ls_rl", "5", "alpha", "6", "beta", None, rid=None)
        _add_lbl(sess, "ls_rl", "7", "alpha", "8", "beta", None, rid=None)
        sess.commit()
        ctx_four = resolve_holdout_evaluation_context(session=sess)
        assert ctx_four is not None
        assert (ctx_four.total_sampled, ctx_four.n_unsure, ctx_four.response_rate) == (4, 2, 0.5)


def test_holdout_context_unannotated_boundary_and_staleness(temp_project_store: ProjectStore) -> None:
    """Verify unannotated pair fallback boundaries and cutpoints/staleness formatting."""
    t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    with temp_project_store.get_sqlite_session() as sess:
        sess.query(Meta).delete()
        sess.add(ModelVersion(version="v1", kind="em", blocking_hash="1234567890abcdef", applied=True))
        lsids = ["ls_u1", "ls_u2", "ls_u3", "ls_mul", "ls_sub", "ls_eq"]
        sess.add_all([LabelSet(id=lid, name=lid, kind="holdout") for lid in lsids])
        sess.flush()
        sess.add_all(
            [
                ReviewRound(
                    id="rr_u1",
                    label_set_id="ls_u1",
                    model_in_version="v1",
                    status="completed",
                    record_ids_json=["default:::1:::default:::2", "default:::3:::default:::4", "a:::5:::b:::6:::extra"],
                    metrics_delta_json={
                        "kind": "holdout_4band",
                        "cutpoints": [],
                        "blocking_hash": "abcdef1234567890",
                        "source_row_counts": {"ignored": True, "src_": 5, "MIXED": 3},
                    },
                    started_at=t0,
                ),
                ReviewRound(
                    id="rr_u2",
                    label_set_id="ls_u2",
                    model_in_version="v1",
                    status="completed",
                    record_ids_json=["default:::1:::default:::2", "default:::3:::default:::4"],
                    metrics_delta_json={"kind": "holdout_4band", "cutpoints": "not_a_list"},
                    started_at=t0 + timedelta(seconds=1),
                ),
                ReviewRound(
                    id="rr_u3",
                    label_set_id="ls_u3",
                    model_in_version="v1",
                    status="completed",
                    record_ids_json=["alpha:::1:::beta:::2", "alpha:::3:::beta:::4", "alpha:::5:::beta:::6"],
                    started_at=t0 + timedelta(seconds=2),
                ),
                ReviewRound(
                    id="rr_mul",
                    label_set_id="ls_mul",
                    model_in_version="v1",
                    status="completed",
                    record_ids_json=[f"alpha:::{i}:::beta:::{i + 1}" for i in range(1, 13, 2)],
                    started_at=t0 + timedelta(seconds=3),
                ),
                ReviewRound(
                    id="rr_sub",
                    label_set_id="ls_sub",
                    model_in_version="v1",
                    status="completed",
                    record_ids_json=[f"alpha:::{i}:::beta:::{i + 1}" for i in range(1, 11, 2)],
                    started_at=t0 + timedelta(seconds=4),
                ),
                ReviewRound(
                    id="rr_eq",
                    label_set_id="ls_eq",
                    model_in_version="v1",
                    status="completed",
                    record_ids_json=[f"alpha:::{i}:::beta:::{i + 1}" for i in range(1, 11, 2)],
                    started_at=t0 + timedelta(seconds=5),
                ),
            ]
        )
        sess.flush()
        _add_lbl(sess, "ls_u1", "1", "alpha", "2", "default", 1.0, rid="rr_u1")
        _add_lbl(sess, "ls_u2", "1", "default", "2", "alpha", 1.0, rid="rr_u2")
        _add_lbl(sess, "ls_u3", "1", "alpha", "2", "beta", 1.0, rid="rr_u3")
        _add_lbl(sess, "ls_u3", "3", "alpha", "4", "beta", None, rid="rr_u3")
        for uid_l, uid_r, sc in [
            ("1", "2", 1.0),
            ("3", "4", 0.0),
            ("5", "6", None),
            ("7", "8", None),
            ("9", "10", None),
        ]:
            _add_lbl(sess, "ls_mul", uid_l, "alpha", uid_r, "beta", sc, rid="rr_mul")
        for uid_l, uid_r, sc in [
            ("1", "2", 1.0),
            ("3", "4", 0.0),
            ("99", "100", 1.0),
            ("5", "6", None),
            ("7", "8", None),
        ]:
            _add_lbl(sess, "ls_sub", uid_l, "alpha", uid_r, "beta", sc, rid="rr_sub")
        for uid_l, uid_r, sc in [
            ("1", "2", 1.0),
            ("3", "4", 0.0),
            ("99", "100", 1.0),
            ("5", "6", None),
            ("7", "8", None),
            ("11", "12", None),
        ]:
            _add_lbl(sess, "ls_eq", uid_l, "alpha", uid_r, "beta", sc, rid="rr_eq")
        sess.commit()

        c1 = resolve_holdout_evaluation_context(
            sess, holdout_round_id="rr_u1", mv_blocking_hash="1234567890abcdef", cur_row_counts={"mixed": 3}
        )
        assert c1 is not None
        assert c1.cutpoints == [-4.0, 0.0, 4.0]
        assert c1.stale is True
        assert "holdout abcdef12 vs model 12345678)" in (c1.stale_reason or "")
        assert "row counts" not in (c1.stale_reason or "")
        assert c1.unsure_rows == [("3", "4", "default", "default")]
        assert c1.response_rate == pytest.approx(0.3333)

        c2 = resolve_holdout_evaluation_context(sess, holdout_round_id="rr_u2")
        assert c2 is not None
        assert c2.cutpoints == [-4.0, 0.0, 4.0]
        assert len(c2.unsure_rows) == 1
        c3 = resolve_holdout_evaluation_context(sess, holdout_round_id="rr_u3")
        assert c3 is not None
        assert len(c3.unsure_rows) == 2

        cmul = resolve_holdout_evaluation_context(sess, holdout_round_id="rr_mul")
        assert cmul is not None
        assert len(cmul.unsure_rows) == 4
        csub = resolve_holdout_evaluation_context(sess, holdout_round_id="rr_sub")
        assert csub is not None
        assert len(csub.unsure_rows) == 2
        ceq = resolve_holdout_evaluation_context(sess, holdout_round_id="rr_eq")
        assert ceq is not None
        assert len(ceq.unsure_rows) == 3


def test_holdout_context_candidate_filtering_and_blind_skip(temp_project_store: ProjectStore) -> None:
    """Verify auto holdout candidate filtering excludes non-holdout/aborted/blind rounds and honors skip_stale=False."""
    t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(ModelVersion(version="v1", kind="em", blocking_hash="1234567890abcdef", applied=True))
        sess.add(LabelSet(id="ls_gold", name="Gold", kind="gold"))
        sess.flush()
        sess.add(
            ReviewRound(id="rr_gold", label_set_id="ls_gold", model_in_version="v1", status="completed", started_at=t0)
        )
        sess.flush()
        _add_lbl(sess, "ls_gold", "1", "a", "2", "a", 1.0, rid="rr_gold")
        sess.commit()
        assert resolve_holdout_evaluation_context(sess) is None

        sess.add(LabelSet(id="ls_ab", name="HOAb", kind="holdout"))
        sess.flush()
        sess.add(
            ReviewRound(
                id="rr_ab",
                label_set_id="ls_ab",
                model_in_version="v1",
                status="aborted",
                started_at=t0 + timedelta(seconds=1),
            )
        )
        sess.flush()
        _add_lbl(sess, "ls_ab", "1", "a", "2", "a", 1.0, rid="rr_ab")
        sess.commit()
        ctx_ab = resolve_holdout_evaluation_context(sess)
        assert ctx_ab is not None
        assert ctx_ab.round_id is None

        sess.add_all(
            [LabelSet(id="ls_4b", name="Hum4B", kind="human"), LabelSet(id="ls_bl", name="HOBl", kind="holdout")]
        )
        sess.flush()

        sess.add(
            ReviewRound(
                id="rr_4b",
                label_set_id="ls_4b",
                model_in_version="v1",
                status="completed",
                metrics_delta_json={"kind": "holdout_4band", "blocking_hash": "old_1111"},
                started_at=t0 + timedelta(seconds=2),
            )
        )
        sess.add(
            ReviewRound(
                id="rr_bl",
                label_set_id="ls_bl",
                model_in_version="v1",
                status="in_progress",
                record_ids_json=["a:::1:::a:::2", "a:::3:::a:::4"],
                started_at=t0 + timedelta(seconds=3),
            )
        )
        sess.flush()
        _add_lbl(sess, "ls_4b", "1", "a", "2", "a", 1.0, rid="rr_4b")
        _add_lbl(sess, "ls_bl", "1", "a", "2", "a", 1.0, rid="rr_bl")
        sess.commit()

        ctx_auto = resolve_holdout_evaluation_context(sess, mv_blocking_hash="new_2222")
        assert ctx_auto is not None
        assert ctx_auto.round_id == "rr_4b"
        assert ctx_auto.stale is True
        with pytest.raises(HTTPException) as exc_404:
            resolve_holdout_evaluation_context(sess, holdout_round_id="missing_round_id")
        assert exc_404.value.status_code == 404


def test_dashboard_holdout_errors_source_dataset_and_empty_fallbacks(temp_project_store: ProjectStore) -> None:
    """Verify query_benchmark_errors and collect_dashboard_errors source_dataset truth and empty fallback paths."""
    from fused_engine.api.routers.dashboard_holdout import collect_dashboard_errors

    con = temp_project_store.get_duckdb_connection()
    assert query_benchmark_errors(con, [], 0.0) == ([], 0)
    con.execute(
        "CREATE TABLE src_mix (unique_id VARCHAR, source_dataset VARCHAR, cluster VARCHAR); "
        "INSERT INTO src_mix VALUES ('1', 'alpha', 'c1'), ('2', 'beta', 'c1'), ('3', 'alpha', 'c2'), ('4', 'alpha', 'c1'); "
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('alpha', '1', 'beta', '2', 3.0), ('alpha', '1', 'alpha', '4', -2.0)"
    )
    cfg_ded = {"link_mode": "dedupe_only", "sources": [{"name": "alpha"}, {"name": "beta"}]}
    errs, total = query_benchmark_errors(con, [("src_mix", "unique_id", "cluster")], threshold_w=0.0, cfg=cfg_ded)
    assert total == 2
    assert {e.error_type for e in errs} == {"false_positive", "false_negative"}

    con.execute("DROP TABLE scored_pairs")
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(LabelSet(id="ls_err", name="Err", kind="human"))
        sess.flush()
        _add_lbl(sess, "ls_err", "1", "alpha", "2", "beta", 1.0)
        sess.commit()
        assert collect_dashboard_errors(con, temp_project_store, sess, None, None, 0.0, "holdout", None) == ([], 0)
        assert collect_dashboard_errors(
            con, temp_project_store, sess, None, None, 0.0, "training", None, cfg=cfg_ded
        ) == ([], 0)


def test_dashboard_kpis_oasis_and_metric_defaults_fbeta_and_cols(temp_project_store: ProjectStore) -> None:
    """Verify KPI defaults, OASIS fallback zeros, fbeta fallback, __none__ truth_col, and __a column filter."""
    from fused_engine.api.routers.dashboard import fbeta

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_people (unique_id VARCHAR, __a VARCHAR, __row INT); INSERT INTO src_people VALUES ('1', 'x', 0)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "people", "unique_id_col": "unique_id", "truth_col": "__none__"}],
        }
    )
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version="v1",
                kind="em",
                blocking_hash="0" * 16,
                settings_json={},
                metrics_json={"precision": 0.9, "oasis_f1": 0.0},
                applied=True,
            )
        )
        sess.commit()

    k_none_truth = get_dashboard_kpis(store=temp_project_store, evaluation_mode="auto")
    assert k_none_truth.source_columns == ["unique_id", "__a"]
    assert k_none_truth.evaluation_source == "none"
    assert k_none_truth.precision == 0.0
    assert k_none_truth.recall == 0.0
    assert k_none_truth.f1 == 0.0
    assert k_none_truth.f0_5 == 0.0
    assert k_none_truth.f2 == 0.0
    assert k_none_truth.mcc == 0.0
    assert k_none_truth.pr_auc == 0.0
    assert k_none_truth.b3_precision == 0.0
    assert k_none_truth.b3_recall == 0.0
    assert k_none_truth.b3_f1 == 0.0
    assert k_none_truth.optimal_threshold_weight == 0.0
    assert k_none_truth.oasis_metrics is None

    con.execute("DROP TABLE src_people")
    temp_project_store.write_config({**temp_project_store.read_config(), "sources": [{"name": "people"}]})
    with temp_project_store.get_sqlite_session() as sess:
        mv = sess.get(ModelVersion, "v1")
        assert mv is not None
        mv.metrics_json = {"precision": 0.8, "recall": 0.2, "oasis_f1": 0.0}
        sess.commit()

    k_mod = get_dashboard_kpis(store=temp_project_store, evaluation_mode="auto")
    assert k_mod.evaluation_source == "model_metrics"
    assert k_mod.total_records == 0
    assert k_mod.clusters_count == 0
    assert k_mod.estimated_duplicate_rate == 0.0
    assert k_mod.f1 == 0.0
    assert k_mod.f0_5 == pytest.approx(fbeta(0.8, 0.2, 0.5))
    assert k_mod.f2 == pytest.approx(fbeta(0.8, 0.2, 2.0))
    assert k_mod.oasis_metrics is not None
    assert k_mod.oasis_metrics.precision == 0.0
    assert k_mod.oasis_metrics.recall == 0.0
    assert k_mod.oasis_metrics.f1 == 0.0
    assert k_mod.oasis_metrics.tp == 0.0
    assert k_mod.oasis_metrics.fp == 0.0
    assert k_mod.oasis_metrics.fn == 0.0
    assert k_mod.oasis_metrics.total_matches == 0.0
    assert k_mod.oasis_metrics.sample_size == 0
    assert k_mod.oasis_metrics.population_size == 0


def test_dashboard_kpis_training_clears_metrics_and_con_none_fallbacks(temp_project_store: ProjectStore) -> None:
    """Verify training mode clears model metrics, ground truth saved threshold_w, and DuckDB-down label count fallbacks."""
    from unittest.mock import patch

    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version="v1",
                kind="em",
                blocking_hash="0" * 16,
                settings_json={},
                metrics_json={"precision": 0.9, "f1": 0.9},
                applied=True,
            )
        )
        sess.add(LabelSet(id="ls_fb", name="FB", kind="human"))
        sess.flush()
        _add_lbl(sess, "ls_fb", "1", "people", "2", "people", 1.0)
        sess.commit()

    k_tr = get_dashboard_kpis(store=temp_project_store, evaluation_mode="training")
    assert k_tr.evaluation_source == "none"
    assert k_tr.f1 == 0.0

    k_ho_empty = get_dashboard_kpis(store=temp_project_store, evaluation_mode="holdout")
    assert k_ho_empty.labels_count == 0
    assert k_ho_empty.evaluation_source == "none"

    with patch.object(temp_project_store, "get_duckdb_cursor", side_effect=RuntimeError("duck down")):
        k_down_tr = get_dashboard_kpis(store=temp_project_store, evaluation_mode="training")
        assert k_down_tr.labels_count == 1
        assert k_down_tr.total_records == 0
        assert k_down_tr.clusters_count == 0
        assert k_down_tr.estimated_duplicate_rate == 0.0
        assert k_down_tr.evaluation_source == "model_metrics"

        k_down_ho = get_dashboard_kpis(store=temp_project_store, evaluation_mode="holdout")
        assert k_down_ho.labels_count == 0


def test_dashboard_kpis_saved_threshold_and_holdout_meta_modes(temp_project_store: ProjectStore) -> None:
    """Verify saved threshold_weight vs None on ground-truth KPIs and holdout meta clearing outside holdout."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_people (unique_id VARCHAR, cluster VARCHAR); "
        "INSERT INTO src_people VALUES ('1', 'c1'), ('2', 'c1'), ('3', 'c2'); "
        "CREATE TABLE clusters_v1 (cluster_id VARCHAR, unique_id VARCHAR); "
        "INSERT INTO clusters_v1 VALUES ('g1', '1'), ('g1', '2'), ('g2', '3'); "
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('1', '2', 1.0)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "people", "unique_id_col": "unique_id", "truth_col": "cluster"}],
        }
    )
    k_unsaved = get_dashboard_kpis(store=temp_project_store, evaluation_mode="auto")
    assert k_unsaved.evaluation_source == "ground_truth"
    assert k_unsaved.recall == pytest.approx(1.0)

    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version="v1", kind="em", blocking_hash="0" * 16, settings_json={}, threshold_weight=5.0, applied=True
            )
        )
        sess.add(LabelSet(id="ls_ho_m", name="HO", kind="holdout"))
        sess.flush()
        sess.add(
            ReviewRound(
                id="rr_ho_m",
                label_set_id="ls_ho_m",
                model_in_version="v1",
                status="completed",
                record_ids_json=["people:::1:::people:::2", "people:::2:::people:::3"],
                metrics_delta_json={
                    "kind": "holdout_4band",
                    "cutpoints": [-4.0, 0.0, 4.0],
                    "N_h": [10, 0, 0, 0],
                    "pair_band": {"people:::1:::people:::2": 0},
                },
            )
        )
        sess.flush()
        _add_lbl(sess, "ls_ho_m", "1", "people", "2", "people", 1.0, rid="rr_ho_m")
        sess.commit()

    k_saved = get_dashboard_kpis(model_version="v1", store=temp_project_store, evaluation_mode="auto")
    assert k_saved.evaluation_source == "ground_truth"
    assert k_saved.recall == 0.0
    assert k_saved.response_rate is None
    assert k_saved.n_unsure == 0


def test_dashboard_stale_holdout_auto_skip_default_threshold_and_error_fallbacks(
    temp_project_store: ProjectStore,
) -> None:
    """Verify auto mode skips stale holdout in curves/errors, default threshold=0.0, and safe error/report fallbacks."""
    from unittest.mock import patch

    from fused_engine.api.routers.dashboard import get_evaluation_report

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_a (unique_id VARCHAR, cluster VARCHAR); "
        "INSERT INTO src_a VALUES ('1', 'c1'), ('2', 'c1'), ('3', 'c2'); "
        "CREATE TABLE src_b (unique_id VARCHAR); INSERT INTO src_b VALUES ('1'); "
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('src_a', '1', 'src_a', '2', -0.5), ('src_a', '1', 'src_a', '3', 0.5)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "link_only",
            "sources": [{"name": "a", "truth_col": "cluster"}, {"name": "b"}],
        }
    )
    errs_no_mv = get_dashboard_errors(store=temp_project_store, evaluation_mode="auto")
    assert errs_no_mv.total_errors == 2
    assert {e.error_type for e in errs_no_mv.errors} == {"false_positive", "false_negative"}

    rep_no_mv = get_evaluation_report(store=temp_project_store, evaluation_mode="auto")
    assert rep_no_mv.total_errors == 2
    assert rep_no_mv.link_mode == "link_only"

    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version="v1", kind="em", blocking_hash="0" * 16, settings_json={}, threshold_weight=0.0, applied=True
            )
        )
        sess.add(LabelSet(id="ls_st", name="StaleHO", kind="holdout"))
        sess.flush()
        sess.add(
            ReviewRound(
                id="rr_st",
                label_set_id="ls_st",
                model_in_version="v1",
                status="completed",
                record_ids_json=["a:::1:::a:::2"],
                metrics_delta_json={
                    "kind": "holdout_4band",
                    "cutpoints": [-4.0, 0.0, 4.0],
                    "N_h": [10, 0, 0, 0],
                    "source_row_counts": {"a": 999},
                    "pair_band": {"a:::1:::a:::2": 0},
                },
            )
        )
        sess.flush()
        _add_lbl(sess, "ls_st", "1", "a", "2", "a", 1.0, rid="rr_st")
        sess.commit()

    errs = get_dashboard_errors(store=temp_project_store, evaluation_mode="auto")
    assert errs.total_errors == 2

    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "a", "truth_col": "cluster"}],
        }
    )
    curves = get_dashboard_curves(store=temp_project_store, evaluation_mode="auto")
    assert len(curves.precision_recall) >= 1

    with patch("fused_engine.api.routers.dashboard.collect_dashboard_errors", side_effect=RuntimeError("err boom")):
        err_safe = get_dashboard_errors(store=temp_project_store, evaluation_mode="auto")
        assert (err_safe.total_errors, err_safe.errors) == (0, [])
        rep_safe = get_evaluation_report(store=temp_project_store, evaluation_mode="auto")
        assert (rep_safe.total_errors, rep_safe.error_pairs) == (0, [])

    with patch.object(temp_project_store, "get_duckdb_cursor", side_effect=RuntimeError("no duck")):
        rep_noduck = get_evaluation_report(store=temp_project_store, evaluation_mode="auto")
        assert (rep_noduck.total_errors, rep_noduck.error_pairs) == (0, [])


def _seed_holdout_round(
    store: ProjectStore,
    *,
    ls_id: str,
    rr_id: str,
    pairs: list[tuple[str, str, float | None]],
    source_row_counts: dict[str, int] | None = None,
    status: str = "completed",
) -> None:
    with store.get_sqlite_session() as sess:
        if sess.get(ModelVersion, "v1") is None:
            sess.add(ModelVersion(version="v1", kind="em", blocking_hash="0" * 16, settings_json={}, applied=True))
        sess.add(LabelSet(id=ls_id, name=ls_id, kind="holdout"))
        sess.flush()
        delta: dict[str, Any] = {
            "kind": "holdout_4band",
            "cutpoints": [-4.0, 0.0, 4.0],
            "N_h": [10, 0, 0, 0],
            "pair_band": {f"people:::{u1}:::people:::{u2}": 0 for u1, u2, _ in pairs},
        }
        if source_row_counts is not None:
            delta["source_row_counts"] = source_row_counts
        sess.add(
            ReviewRound(
                id=rr_id,
                label_set_id=ls_id,
                model_in_version="v1",
                status=status,
                record_ids_json=[f"people:::{u1}:::people:::{u2}" for u1, u2, _ in pairs],
                metrics_delta_json=delta,
            )
        )
        sess.flush()
        for u1, u2, sc in pairs:
            _add_lbl(sess, ls_id, u1, "people", u2, "people", sc, rid=rr_id)
        sess.commit()


def test_dashboard_kpis_mode_truth_col_bounds_and_eval_guards(temp_project_store: ProjectStore) -> None:
    """Verify KPI mode comparisons, __none__ truth_col identity/bounds, CI gating, and label_set_kind."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_people (unique_id VARCHAR); INSERT INTO src_people VALUES ('1')")
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(LabelSet(id="ls_hum", name="Hum", kind="human"))
        sess.flush()
        sess.add(
            ModelVersion(
                version="v1",
                kind="em",
                blocking_hash="0" * 16,
                settings_json={},
                label_set_id="ls_hum",
                metrics_json={"f1": 0.8, "precision_ci_95_lower": 0.7, "precision_ci_95_upper": 0.9},
                applied=True,
            )
        )
        _add_lbl(sess, "ls_hum", "1", "people", "2", "people", 1.0)
        _add_lbl(sess, "ls_hum", "3", "people", "4", "people", 0.0)
        sess.commit()

    # Non-training mode keeps model_metrics and non-holdout CI/effective_n guards
    for t_col in ("Cluster", "cluster"):
        temp_project_store.write_config(
            {**temp_project_store.read_config(), "sources": [{"name": "people", "truth_col": t_col}]}
        )
        k_mod = get_dashboard_kpis(store=temp_project_store, evaluation_mode=cast("Any", "z_mode"))
        assert k_mod.evaluation_source == "model_metrics"
        assert k_mod.f1 == pytest.approx(0.8)
        assert k_mod.precision_ci_95 is None
        assert k_mod.effective_sample_size == pytest.approx(2.0)
        assert k_mod.label_set_kind == "human"

    # Non-interned "__none__" still triggers metric clearing
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "people", "truth_col": "".join(["__no", "ne__"])}]}
    )
    k_none = get_dashboard_kpis(store=temp_project_store, evaluation_mode="auto")
    assert k_none.evaluation_source == "none"
    assert k_none.f1 == 0.0

    # Ground-truth mode with custom mode > "training" and human label_set_kind + suppressed holdout CIs
    con.execute(
        "DROP TABLE src_people; "
        "CREATE TABLE src_people (unique_id VARCHAR, cluster VARCHAR); INSERT INTO src_people VALUES ('1', 'c1'); "
        "CREATE TABLE clusters_v1 (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters_v1 VALUES ('g1', '1')"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "people", "truth_col": "cluster"}]}
    )
    k_gt = get_dashboard_kpis(store=temp_project_store, evaluation_mode=cast("Any", "z_mode"))
    assert k_gt.evaluation_source == "ground_truth"
    assert k_gt.label_set_kind == "human"
    assert k_gt.precision_ci_95 is None


def test_dashboard_kpis_holdout_meta_non_interned_modes_and_default_threshold(temp_project_store: ProjectStore) -> None:
    """Verify non-interned AUTO/HOLDOUT modes, unsure-only holdout meta, default threshold 0.0, and holdout label_count."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_people (unique_id VARCHAR); INSERT INTO src_people VALUES ('1'), ('2'), ('3'), ('4'); "
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('1', '2', 0.5), ('3', '4', -0.5)"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "people", "unique_id_col": "unique_id"}]}
    )

    # Unsure-only holdout round: rows=[] so eval_source != "holdout"
    _seed_holdout_round(temp_project_store, ls_id="ls_u", rr_id="rr_u", pairs=[("1", "2", None)])
    with temp_project_store.get_sqlite_session() as sess:
        mv = sess.get(ModelVersion, "v1")
        assert mv is not None
        mv.metrics_json = {"f1": 0.77}
        sess.commit()
    k_auto_u = get_dashboard_kpis(store=temp_project_store, evaluation_mode="auto")
    assert k_auto_u.evaluation_source == "model_metrics"
    assert k_auto_u.n_unsure == 0
    assert k_auto_u.response_rate is None

    k_ho_u = get_dashboard_kpis(store=temp_project_store, evaluation_mode=cast("Any", "HOLDOUT"))
    assert k_ho_u.evaluation_source == "none"
    assert k_ho_u.n_unsure == 1
    assert k_ho_u.response_rate == 0.0

    # Active holdout round with mv=None tests default threshold_w == 0.0 (separates 0.5 and -0.5) and labels_count == 2
    from unittest.mock import patch

    _seed_holdout_round(temp_project_store, ls_id="ls_ho2", rr_id="rr_ho2", pairs=[("1", "2", 1.0), ("3", "4", 0.0)])
    with patch("fused_engine.api.routers.dashboard.get_model_version", return_value=None):
        k_auto_ci = get_dashboard_kpis(store=temp_project_store, evaluation_mode=cast("Any", "AUTO"))
    assert k_auto_ci.evaluation_source == "holdout"
    assert k_auto_ci.labels_count == 2
    assert k_auto_ci.precision == pytest.approx(1.0)
    assert k_auto_ci.recall == pytest.approx(1.0)


def test_dashboard_kpis_spies_cache_single_pass_and_exception_fallback(temp_project_store: ProjectStore) -> None:
    """Verify snapshot forwarding, single label-count call, single-src skip, include_errors=False, and RuntimeError guard."""
    from types import SimpleNamespace
    from unittest.mock import patch

    import fused_engine.api.routers.dashboard as dash_mod
    from fused_engine.api.routers.dashboard_holdout import compute_holdout_evaluation, resolve_single_holdout_src

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_people (unique_id VARCHAR, cluster VARCHAR); "
        "INSERT INTO src_people VALUES ('1', 'c1'), ('2', 'c1'); "
        "CREATE TABLE clusters_v1 (cluster_id VARCHAR, unique_id VARCHAR); "
        "INSERT INTO clusters_v1 VALUES ('g1', '1'), ('g1', '2'); "
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('1', '2', 2.0)"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "people", "truth_col": "cluster"}]}
    )
    _seed_holdout_round(temp_project_store, ls_id="ls_spy", rr_id="rr_spy", pairs=[("1", "2", 1.0)])

    orig_snap = dash_mod.snapshot_model_for_cluster_cache
    snap_calls: list[Any] = []
    cnt_calls = 0
    ho_include_flags: list[bool] = []
    single_calls = 0

    def _wrap_snap(mv: Any) -> Any:
        snap_calls.append(mv)
        return orig_snap(mv)

    def _wrap_cnt(sess: Any, cfg: Any) -> int:
        nonlocal cnt_calls
        cnt_calls += 1
        return count_non_holdout_labels_sql(sess, cfg)

    def _wrap_ho(*args: Any, **kwargs: Any) -> Any:
        ho_include_flags.append(bool(kwargs.get("include_errors")))
        return compute_holdout_evaluation(*args, **kwargs)

    def _wrap_single(*args: Any, **kwargs: Any) -> Any:
        nonlocal single_calls
        single_calls += 1
        return resolve_single_holdout_src(*args, **kwargs)

    kpis_prefix = "fused_engine.api.routers.dashboard.kpis"
    with (
        patch(f"{kpis_prefix}.snapshot_model_for_cluster_cache", side_effect=_wrap_snap),
        patch(f"{kpis_prefix}.count_non_holdout_labels_sql", side_effect=_wrap_cnt),
        patch(f"{kpis_prefix}.resolve_single_holdout_src", side_effect=_wrap_single),
    ):
        k_gt = get_dashboard_kpis(store=temp_project_store, evaluation_mode="auto")
        assert k_gt.evaluation_source == "ground_truth"
        assert len(snap_calls) == 1
        assert cnt_calls == 1
        assert single_calls == 0

    # Zero-label auto mode still calls count_non_holdout_labels_sql only once when truth_col absent
    temp_project_store.write_config({**temp_project_store.read_config(), "sources": [{"name": "people"}]})
    cnt_calls = 0
    with (
        patch(f"{kpis_prefix}.count_non_holdout_labels_sql", side_effect=_wrap_cnt),
        patch(f"{kpis_prefix}.compute_holdout_evaluation", side_effect=_wrap_ho),
    ):
        get_dashboard_kpis(store=temp_project_store, evaluation_mode="holdout")
        assert ho_include_flags == [False]
    with (
        patch(f"{kpis_prefix}.count_non_holdout_labels_sql", side_effect=_wrap_cnt),
        temp_project_store.get_sqlite_session() as sess,
    ):
        sess.query(Label).delete()
        sess.query(ReviewRound).delete()
        sess.commit()
    cnt_calls = 0
    with patch(f"{kpis_prefix}.count_non_holdout_labels_sql", side_effect=_wrap_cnt):
        get_dashboard_kpis(store=temp_project_store, evaluation_mode="auto")
        assert cnt_calls == 1

    # None threshold_weight on returned mv object must not call float(None); RuntimeError inside try is caught
    fake_mv = SimpleNamespace(
        version="v1", threshold_weight=None, metrics_json={}, label_set_id=None, blocking_hash=None
    )
    with patch("fused_engine.api.routers.dashboard.get_model_version", return_value=fake_mv):
        assert get_dashboard_kpis(store=temp_project_store, evaluation_mode="auto").active_model_version == "v1"
    with patch(f"{kpis_prefix}.resolve_truth_table_and_col", side_effect=RuntimeError("truth boom")):
        assert get_dashboard_kpis(store=temp_project_store, evaluation_mode="auto").evaluation_source == "none"


def test_dashboard_curves_errors_cluster_metrics_and_report_guards(
    temp_project_store: ProjectStore, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify holdout row-count staleness in curves/errors, debug exc_info, blind flags, and report precomputed reuse."""
    import logging
    from dataclasses import replace
    from unittest.mock import patch

    from fused_engine.api.routers.dashboard import ClusterModelSnapshot, get_cluster_metrics, get_evaluation_report
    from fused_engine.api.routers.dashboard_holdout import collect_dashboard_errors
    from fused_engine.api.routers.dashboard_report import build_holdout_summary

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_people (unique_id VARCHAR); "
        "INSERT INTO src_people VALUES ('1'), ('2'), ('3'); "
        "CREATE TABLE clusters_v1 (cluster_id VARCHAR, unique_id VARCHAR); "
        "INSERT INTO clusters_v1 VALUES ('g1', '1'), ('g1', '2'), ('g2', '3'); "
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('1', '2', -1.5), ('1', '3', 2.5)"
    )
    temp_project_store.write_config({**temp_project_store.read_config(), "sources": [{"name": "people"}]})
    _seed_holdout_round(
        temp_project_store, ls_id="ls_cr", rr_id="rr_cr", pairs=[("1", "2", 1.0)], source_row_counts={"people": 999}
    )

    # Row-count mismatch in auto curves & auto errors (no truth_col) skips stale holdout
    c_auto = get_dashboard_curves(store=temp_project_store, evaluation_mode="auto")
    assert c_auto.precision_recall == []
    e_auto = get_dashboard_errors(store=temp_project_store, evaluation_mode="auto")
    assert e_auto.total_errors == 0

    # Custom mode > "training" triggers truth_curves_fallback
    con.execute(
        "DROP TABLE src_people; "
        "CREATE TABLE src_people (unique_id VARCHAR, cluster VARCHAR); "
        "INSERT INTO src_people VALUES ('1', 'c1'), ('2', 'c1'), ('3', 'c2')"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "people", "truth_col": "cluster"}]}
    )
    c_custom = get_dashboard_curves(store=temp_project_store, evaluation_mode=cast("Any", "z_mode"))
    assert len(c_custom.precision_recall) >= 1

    # Cluster metrics DuckDB error logs exc_info=True
    with (
        caplog.at_level(logging.DEBUG, logger="fused_engine.api.routers.dashboard"),
        patch("fused_engine.api.routers.dashboard.resolve_cached_cluster_metrics", side_effect=RuntimeError("cm boom")),
    ):
        get_cluster_metrics(model_version=None, store=temp_project_store)
    assert any(r.exc_info is not None for r in caplog.records if "cluster metrics" in r.getMessage())

    # Report reuse of precomputed errors/metrics, mv_snap skip, None threshold_weight, and non-bool include_error_pairs
    precomp_errs: list[Any] = []
    precomp_metrics: list[Any] = []

    def _wrap_collect(*args: Any, **kwargs: Any) -> Any:
        precomp_errs.append(kwargs.get("precomputed_ho_errors"))
        return collect_dashboard_errors(*args, **kwargs)

    def _wrap_summary(*args: Any, **kwargs: Any) -> Any:
        precomp_metrics.append(kwargs.get("precomputed_metrics"))
        return build_holdout_summary(*args, **kwargs)

    with (
        patch("fused_engine.api.routers.dashboard.collect_dashboard_errors", side_effect=_wrap_collect),
        patch("fused_engine.api.routers.dashboard.build_holdout_summary", side_effect=_wrap_summary),
        patch(
            "fused_engine.api.routers.dashboard.kpis.snapshot_model_for_cluster_cache",
            side_effect=AssertionError("should reuse mv_snap"),
        ),
    ):
        rep_ho = get_evaluation_report(
            store=temp_project_store, evaluation_mode="holdout", include_error_pairs=cast("Any", 0)
        )
        assert rep_ho.total_errors >= 1
        assert len(precomp_errs) == 1
        assert precomp_errs[0] is not None
        assert len(precomp_metrics) == 1
        assert precomp_metrics[0] is not None

    ctx = HoldoutEvalContext(
        round_id="rr_cr",
        label_set_id="ls_cr",
        cutpoints=[-4.0, 0.0, 4.0],
        band_populations=[10.0, 0.0, 0.0, 0.0],
        pair_band_ci={"people:::1:::people:::2": 0},
        rows=[("1", "2", 1.0, "people", "people")],
    )
    precomp_metrics.clear()
    with (
        patch("fused_engine.api.routers.dashboard.resolve_report_holdout_contexts", return_value=(ctx, replace(ctx))),
        patch("fused_engine.api.routers.dashboard.build_holdout_summary", side_effect=_wrap_summary),
    ):
        get_evaluation_report(store=temp_project_store, evaluation_mode="holdout")
        assert precomp_metrics == [None]

    none_tw_mv = ModelVersion(version="v1", kind="em", blocking_hash="0" * 16, settings_json={}, threshold_weight=0.0)
    none_tw_mv.threshold_weight = cast("Any", None)
    fake_snap = ClusterModelSnapshot(version="v1", threshold_weight=0.0, metrics_json={})
    with (
        patch("fused_engine.api.routers.dashboard.get_model_version", return_value=none_tw_mv),
        patch("fused_engine.api.routers.dashboard.snapshot_model_for_cluster_cache", return_value=fake_snap),
    ):
        assert get_evaluation_report(store=temp_project_store, evaluation_mode="auto").active_model_version == "v1"

    _seed_holdout_round(
        temp_project_store,
        ls_id="ls_bl2",
        rr_id="rr_bl2",
        pairs=[("1", "2", 1.0), ("3", "4", None)],
        status="in_progress",
    )
    rep_bl = get_evaluation_report(store=temp_project_store, evaluation_mode="auto", include_error_pairs=cast("Any", 1))
    assert rep_bl.blind_holdout_locked is True
