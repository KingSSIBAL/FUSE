"""Unit tests for Dashboard router endpoints and guards (/api/v1/dashboard/*, curves, KPIs, metrics)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import pytest

from fused_engine.api.routers.dashboard import compare_models, compute_metrics_from_sqlite_labels, get_dashboard_curves, get_dashboard_errors, get_dashboard_kpis, load_sqlite_label_rows, query_benchmark_errors, sqlite_labels_predictions_sql
from fused_engine.storage.models import Label, LabelSet, ModelVersion, ReviewRound

if TYPE_CHECKING:
    from pathlib import Path

    from httpx import AsyncClient

    from fused_engine.storage.store import ProjectStore


def test_dashboard_custom_uid_labels_and_errors_sql(temp_project_store: ProjectStore) -> None:
    """Verify sqlite_labels_predictions_sql and query_benchmark_errors resolve custom _l/_r UID columns."""

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE scored_pairs (person_id_l VARCHAR, person_id_r VARCHAR, match_weight DOUBLE)")
    con.execute("INSERT INTO scored_pairs VALUES ('p1', 'p2', 3.5), ('p1', 'p3', -2.0)")
    con.execute("CREATE TABLE src_people (person_id VARCHAR, cluster VARCHAR); INSERT INTO src_people VALUES ('p1', 'c1'), ('p2', 'c2'), ('p3', 'c1')")
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(LabelSet(id="ls_cust", name="Custom", kind="human"))
        sess.flush()
        sess.add(Label(id="lbl_cust_1", label_set_id="ls_cust", uid_l="p1", src_l="people", uid_r="p2", src_r="people", clerical_match_score=1.0, reviewer="human", queue_source="random"))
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
    con.execute("CREATE TABLE clusters_v0001 (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters_v0001 VALUES ('g1', 'c1'), ('g1', 'c2'), ('g2', 'c3')")
    con.execute("CREATE TABLE scored_pairs (cust_code_l VARCHAR, cust_code_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('c1', 'c2', 4.0)")
    cfg = temp_project_store.read_config()
    cfg["sources"] = [{"name": "people", "unique_id_col": "cust_code", "columns": ["first_name", "cust_code", "cluster"]}]
    temp_project_store.write_config(cfg)
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, settings_json={}, threshold_weight=0.0, applied=True))
        sess.commit()

    kpis = get_dashboard_kpis(model_version="v0001", store=temp_project_store)
    assert kpis.b3_f1 == pytest.approx(1.0)
    assert kpis.f1 == pytest.approx(1.0)
    assert kpis.truth_col == "cluster"


def test_dashboard_kpis_v1_vs_v0001_clusters_table(temp_project_store: ProjectStore) -> None:
    """Verify get_dashboard_kpis resolves padded clusters_v0001 from v1 and unpadded clusters_v1 from v0001."""

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_people (unique_id VARCHAR, cluster VARCHAR); INSERT INTO src_people VALUES ('1', 'c1'), ('2', 'c1'), ('3', 'c2')")
    con.execute("CREATE TABLE clusters_v0001 (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters_v0001 VALUES ('g1', '1'), ('g1', '2'), ('g2', '3')")
    temp_project_store.write_config({**temp_project_store.read_config(), "sources": [{"name": "people", "unique_id_col": "unique_id", "truth_col": "cluster"}]})
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v1", kind="em", blocking_hash="0" * 16, settings_json={}, threshold_weight=0.0, applied=True))
        s.commit()

    kpis_v1 = get_dashboard_kpis(model_version="v1", store=temp_project_store)
    assert kpis_v1.clusters_count == 2
    assert kpis_v1.estimated_duplicate_rate > 0.0
    assert kpis_v1.b3_f1 == pytest.approx(1.0)

    con.execute("DROP TABLE clusters_v0001; CREATE TABLE clusters_v1 (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters_v1 VALUES ('g1', '1'), ('g1', '2'), ('g2', '3')")
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, settings_json={}, threshold_weight=0.0, applied=False))
        s.commit()

    kpis_v0001 = get_dashboard_kpis(model_version="v0001", store=temp_project_store)
    assert kpis_v0001.clusters_count == 2
    assert kpis_v0001.b3_f1 == pytest.approx(1.0)


def test_dashboard_kpis_and_compare_models_padding_variants(temp_project_store: ProjectStore) -> None:
    """Verify get_dashboard_kpis and compare_models resolve padded query versions against unpadded SQLite ModelVersion rows."""

    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v1", kind="em", blocking_hash="0" * 16, settings_json={}, threshold_weight=0.0, metrics_json={"f1": 0.8, "precision": 0.85, "recall": 0.75}, applied=True))
        s.add(ModelVersion(version="v2", kind="em", blocking_hash="0" * 16, settings_json={}, threshold_weight=0.0, metrics_json={"f1": 0.9, "precision": 0.9, "recall": 0.9}, applied=False))
        s.commit()

    kpis = get_dashboard_kpis(model_version="v0001", store=temp_project_store)
    assert kpis.active_model_version == "v1"
    assert kpis.f1 == pytest.approx(0.8)

    cmp_res = compare_models(left_version="v0001", right_version="v0002", store=temp_project_store)
    assert cmp_res.left_version == "v1"
    assert cmp_res.right_version == "v2"
    assert cmp_res.metric_deltas["f1"] == pytest.approx(0.1)


def test_query_benchmark_errors_single_truth_source_with_multisource_scored_pairs(temp_project_store: ProjectStore) -> None:
    """Verify query_benchmark_errors qualifies source joins when len(tbl_list)==1 but scored_pairs or cfg is multi-source."""

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_a (unique_id VARCHAR, cluster VARCHAR); INSERT INTO src_a VALUES ('1', 'c1'), ('2', 'c2')")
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
    ms_cfg: dict[str, Any] = {"link_mode": "link_only", "sources": [{"name": "a", "truth_col": "cluster"}, {"name": "b"}]}
    errs_cfg, total_cfg = query_benchmark_errors(con, [("src_a", "unique_id", "cluster")], threshold_w=0.0, cfg=ms_cfg)
    assert total_cfg == 0
    assert errs_cfg == []


@pytest.mark.asyncio
async def test_case_insensitive_src_across_dashboard_review_outputs_and_charts(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify mixed-case source names/prefixes work in dashboard metrics/accuracy, _add_seen_uid, outputs cluster enrichment, and charts _find_record."""

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_A (unique_id VARCHAR, name VARCHAR); INSERT INTO src_A VALUES ('1', 'AdaA'), ('10', 'AliceA')")
    con.execute("CREATE TABLE src_B (unique_id VARCHAR, name VARCHAR); INSERT INTO src_B VALUES ('2', 'AdaB'), ('10', 'WrongB')")
    con.execute(
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('src_a', '1', 'src_b', '2', 4.0, 0.94), ('src_a', '10', 'src_b', '10', -3.0, 0.1)"
    )
    con.execute("CREATE TABLE clusters_v0001 (cluster_id VARCHAR, unique_id VARCHAR, source_dataset VARCHAR); INSERT INTO clusters_v0001 VALUES ('c1', 'SRC_A:1', 'SRC_A'), ('c1', '2', 'NORM_B'), ('c2', '10', 'SRC_A')")
    cfg: dict[str, Any] = {"link_mode": "link_only", "active_model_version": "v0001", "sources": [{"name": "A"}, {"name": "B"}]}
    temp_project_store.write_config(cfg)

    with temp_project_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_ci", name="CI", kind="human"))
        s.flush()
        s.add(ModelVersion(version="v0001", kind="em", blocking_hash="h_ci", applied=True, threshold_weight=0.0, label_set_id="ls_ci", settings_json={"link_type": "link_only"}))
        s.add(Label(label_set_id="ls_ci", uid_l="1", src_l="SRC_A", uid_r="2", src_r="NORM_B", clerical_match_score=1.0, reviewer="user", queue_source="manual"))
        s.add(Label(label_set_id="ls_ci", uid_l="10", src_l="DEFAULT", uid_r="10", src_r="src_b", clerical_match_score=0.0, reviewer="user", queue_source="manual"))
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
async def test_dashboard_curves_duckdb_cluster_metrics_and_single_pass_int_labels(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify GET /dashboard/curves NaN/Inf/clamping, DuckDB GET /dashboard/cluster-metrics fallback, and single-pass BIGINT label join."""

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE clusters_v1 (cluster_id VARCHAR, unique_id BIGINT); "
        "INSERT INTO clusters_v1 VALUES ('c1', 1), ('c1', 2), ('c2', 3); "
        "CREATE TABLE scored_pairs (unique_id_l BIGINT, unique_id_r BIGINT, source_dataset_l VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES (20, 10, 'src_a', 'src_a', 3.25)"
    )
    curves_payload = {
        "precision_recall": [{"x": -0.2, "y": 1.4, "threshold": "inf"}, {"x": "nan", "y": 0.5, "threshold": 2.5}, "bad"],
        "roc": [{"x": 1.5, "y": 0.8, "threshold": "nan"}],
        "threshold_selection": [{"x": -4.5, "y": 0.9, "threshold": -4.5}, {"x": "nan", "y": 0.5}, {"x": "inf", "y": 0.2}],
    }
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(ModelVersion(version="v1", kind="em", blocking_hash="0" * 16, applied=True, settings_json={}, metrics_json={"curves": curves_payload}))
        sess.add(LabelSet(id="ls_sp", name="SinglePass", kind="human"))
        sess.flush()
        sess.add_all(
            [
                Label(id="lsp_1", label_set_id="ls_sp", uid_l="10", src_l="a", uid_r="20", src_r="a", clerical_match_score=1.0, reviewer="u", queue_source="random"),
                Label(id="lsp_2", label_set_id="ls_sp", uid_l="not_an_int", src_l="a", uid_r="99", src_r="a", clerical_match_score=0.0, reviewer="u", queue_source="random"),
            ]
        )
        sess.commit()

    r_curves = await client.get("/api/v1/dashboard/curves")
    assert r_curves.status_code == 200
    assert r_curves.json() == {
        "precision_recall": [{"x": 0.0, "y": 1.0, "threshold": None}, {"x": 0.0, "y": 0.5, "threshold": 2.5}],
        "roc": [{"x": 1.0, "y": 0.8, "threshold": None}],
        "threshold_selection": [{"x": -4.5, "y": 0.9, "threshold": -4.5}],
    }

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
    }

    with temp_project_store.get_sqlite_session() as sess, sqlite_labels_predictions_sql(con, sess, label_set_id="ls_sp") as sql:
        assert sql is not None
        plan = str(con.execute(f"EXPLAIN {sql}").fetchall()[0][1])
        assert plan.count("SEQ_SCAN") == 1
        assert sorted(con.execute(sql).fetchall(), key=lambda r: r[0]) == [(0.0, False, -999.0), (1.0, True, 3.25)]


def test_dashboard_curves_truth_col_fallback_and_compare_models_parameter_diffs(temp_project_store: ProjectStore) -> None:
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
                    {"sql_condition": '"first_name_l" IS NULL OR "first_name_r" IS NULL', "is_null_level": True, "label_for_charts": "Null"},
                    {"sql_condition": '"first_name_l" = "first_name_r"', "label_for_charts": "Exact match", "m_probability": 0.8, "u_probability": 0.05},
                    {"sql_condition": "ELSE", "label_for_charts": "All other", "m_probability": 0.2, "u_probability": 0.95},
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
                    {"sql_condition": '"first_name_l" IS NULL OR "first_name_r" IS NULL', "is_null_level": True, "label_for_charts": "Null"},
                    {"sql_condition": '"first_name_l" = "first_name_r"', "label_for_charts": "Exact match", "m_probability": 0.9, "u_probability": 0.025},
                    {"sql_condition": "ELSE", "label_for_charts": "All other", "m_probability": 0.1, "u_probability": 0.975},
                ],
            }
        ],
    }
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(ModelVersion(version="v1", kind="em", blocking_hash="0" * 16, settings_json=s1, threshold_weight=0.0, metrics_json={"f1": 0.8, "precision": 0.85, "recall": 0.75, "mcc": -0.1}, applied=False))
        sess.add(ModelVersion(version="v2", kind="retrain_round", blocking_hash="0" * 16, settings_json=s2, threshold_weight=0.0, metrics_json={"f1": 0.92, "precision": 0.94, "recall": 0.9, "mcc": 0.82}, applied=True))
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
        {"link_mode": "link_only", "sources": [{"name": "alpha", "table": "src_alpha", "unique_id_col": "unique_id", "truth_col": "cluster"}, {"name": "beta", "table": "src_beta", "unique_id_col": "unique_id", "truth_col": "cluster"}]}
    )

    with temp_project_store.get_sqlite_session() as sess:
        sess.add(ModelVersion(version="v1", kind="em", blocking_hash="0" * 16, settings_json={}, threshold_weight=0.0, applied=True))
        sess.add(LabelSet(id="ls_tr", name="Training", kind="human"))
        sess.flush()
        sess.add_all(
            [
                Label(id="l_fp", label_set_id="ls_tr", uid_l="1", src_l="alpha", uid_r="1", src_r="beta", clerical_match_score=0.0, reviewer="u", queue_source="random"),
                Label(id="l_fn", label_set_id="ls_tr", uid_l="2", src_l="alpha", uid_r="2", src_r="beta", clerical_match_score=1.0, reviewer="u", queue_source="random"),
            ]
        )
        sess.commit()

    # 1. Truth-column errors populate real src_l/src_r
    errs_truth = get_dashboard_errors(store=temp_project_store, evaluation_mode="auto")
    assert errs_truth.total_errors == 2
    assert {(e.left_id, e.src_l, e.right_id, e.src_r, e.error_type) for e in errs_truth.errors} == {("1", "alpha", "1", "beta", "false_positive"), ("2", "alpha", "2", "beta", "false_negative")}

    # 2. Training mode computes PR/ROC/threshold_selection curves and clerical-label errors with src_l/src_r
    curves_tr = get_dashboard_curves(store=temp_project_store, evaluation_mode="training")
    assert len(curves_tr.precision_recall) >= 2
    assert len(curves_tr.roc) == len(curves_tr.precision_recall)
    assert len(curves_tr.threshold_selection) == len(curves_tr.precision_recall)

    errs_tr = get_dashboard_errors(store=temp_project_store, evaluation_mode="training")
    assert errs_tr.total_errors == 2
    assert {(e.left_id, e.src_l, e.right_id, e.src_r, e.error_type) for e in errs_tr.errors} == {("1", "alpha", "1", "beta", "false_positive"), ("2", "alpha", "2", "beta", "false_negative")}

    # 3. Auto mode without truth_col or holdout falls back to clerical labels for both curves and errors
    temp_project_store.write_config(
        {"link_mode": "link_only", "sources": [{"name": "alpha", "table": "src_alpha", "unique_id_col": "unique_id", "truth_col": "__none__"}, {"name": "beta", "table": "src_beta", "unique_id_col": "unique_id", "truth_col": "__none__"}]}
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
                metrics_delta_json={"kind": "holdout_4band", "cutpoints": [-4.0, 0.0, 4.0], "N_h": [0, 1, 0, 1], "pair_band": {"alpha:::1:::beta:::1": 3, "default:::2:::default:::2": 1}},
            )
        )
        sess.flush()
        sess.add(Label(id="ho_1", label_set_id="ls_ho_src", round_id="rr_ho_src", uid_l="1", src_l="alpha", uid_r="1", src_r="beta", clerical_match_score=0.0, reviewer="u", queue_source="holdout"))
        sess.add(Label(id="ho_2", label_set_id="ls_ho_src", round_id="rr_ho_src", uid_l="2", src_l="", uid_r="2", src_r="", clerical_match_score=1.0, reviewer="u", queue_source="holdout"))
        sess.commit()
    errs_ho = get_dashboard_errors(store=temp_project_store, evaluation_mode="holdout")
    assert errs_ho.total_errors >= 1
    assert any(e.left_id == "1" and e.src_l == "alpha" and e.src_r == "beta" for e in errs_ho.errors)


@pytest.mark.asyncio
async def test_concurrent_multisource_dashboard_curves_auto_truth_and_live_suspicious_filter(client: AsyncClient, temp_project_store: ProjectStore) -> None:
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
        {"link_mode": "link_only", "sources": [{"name": "alpha", "table": "src_alpha", "unique_id_col": "unique_id", "truth_col": "cluster"}, {"name": "beta", "table": "src_beta", "unique_id_col": "unique_id", "truth_col": "cluster"}]}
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
        sess.add(ModelVersion(version="v1", kind="em", blocking_hash="0" * 16, settings_json={"link_type": "link_only"}, threshold_weight=0.0, applied=True, metrics_json={"cluster_metrics": stale_cm}))
        sess.add(LabelSet(id="ls_mix", name="Mixed", kind="human"))
        sess.flush()
        # Add only a negative non-holdout label so training-only chart would 409/fail, proving auto mode uses truth_col even when lbl_count > 0.
        sess.add(Label(label_set_id="ls_mix", uid_l="2", src_l="alpha", uid_r="2", src_r="beta", clerical_match_score=0.0, reviewer="u", queue_source="random"))
        sess.commit()

    r_kpi, r_curves = await asyncio.gather(client.get("/api/v1/dashboard/kpis", params={"model_version": "v1"}), client.get("/api/v1/dashboard/curves", params={"model_version": "v1"}))
    assert r_kpi.status_code == 200
    assert r_kpi.json()["precision"] == pytest.approx(1.0)
    assert r_curves.status_code == 200
    assert len(r_curves.json()["precision_recall"]) >= 2
    assert len(r_curves.json()["roc"]) >= 2

    r_cm = await client.get("/api/v1/dashboard/cluster-metrics", params={"model_version": "v1"})
    assert r_cm.status_code == 200
    assert r_cm.json()["suspicious_clusters"] == [{"cluster_id": "cl_multi", "size": 3, "reason": "Low internal density"}]


@pytest.mark.asyncio
async def test_holdout_blind_lock_ignores_unsure_and_excludes_holdout_from_training_charts(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify unsure labels keep holdout blind-locked, _load_non_holdout_all_rows excludes holdout, and charts use _count_non_holdout_labels."""

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE scored_v1 (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); INSERT INTO scored_v1 VALUES ('1', '2', 2.0, 0.8)")
    comp = {"output_column_name": "name", "comparison_levels": [{"sql_condition": '"name_l" = "name_r"', "m_probability": 0.9, "u_probability": 0.1}, {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9}]}
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(ModelVersion(version="v1", kind="em", blocking_hash="0" * 16, settings_json={"link_type": "dedupe_only", "unique_id_column_name": "unique_id", "comparisons": [comp]}, applied=True))
        sess.add(LabelSet(id="ls_ho_blind", name="Holdout", kind="holdout"))
        sess.flush()
        rr = ReviewRound(id="rr_ho_blind", label_set_id="ls_ho_blind", model_in_version="v1", status="in_progress", record_ids_json=["default:::1:::default:::2", "default:::3:::default:::4"])
        sess.add(rr)
        sess.flush()
        sess.add(Label(label_set_id="ls_ho_blind", round_id="rr_ho_blind", uid_l="1", src_l="default", uid_r="2", src_r="default", clerical_match_score=1.0, reviewer="u", queue_source="holdout"))
        sess.add(Label(label_set_id="ls_ho_blind", round_id="rr_ho_blind", uid_l="3", src_l="default", uid_r="4", src_r="default", clerical_match_score=None, reviewer="u", queue_source="holdout"))
        sess.commit()

    r_tr_kpi = await client.get("/api/v1/dashboard/kpis", params={"model_version": "v1", "evaluation_mode": "training"})
    assert r_tr_kpi.status_code == 200
    assert r_tr_kpi.json()["labels_count"] == 0

    r_sp = await client.post("/api/v1/charts/score-pair", json={"uid_l": "1", "uid_r": "2", "model_version": "v1"})
    assert r_sp.status_code == 409
    assert r_sp.json()["code"] == "HOLDOUT_BLIND_LOCKED"

    r_rep_err = await client.get("/api/v1/dashboard/report", params={"model_version": "v1", "include_error_pairs": True})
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
async def test_dashboard_kpis_typed_fields_and_evaluation_report_endpoint(client: AsyncClient, temp_project_store: ProjectStore) -> None:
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
    temp_project_store.write_config({**temp_project_store.read_config(), "name": "Report Test Project", "sources": [{"name": "rep", "truth_col": "cluster"}]})
    pb = {"rep:::1:::rep:::2": 3, "rep:::1:::rep:::3": 2, "rep:::3:::rep:::4": 0}
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version="v1",
                kind="em",
                blocking_hash="abcd1234abcd1234",
                threshold_weight=0.0,
                applied=True,
                metrics_json={"f1": 0.67, "cluster_metrics": {"density_summary": {"mean_density": 0.67, "min_density": 0.67, "max_density": 0.67}}},
            )
        )
        sess.add(LabelSet(id="ls_h_rep", name="Human", kind="human"))
        sess.add(LabelSet(id="ls_ho_rep", name="Holdout", kind="holdout"))
        sess.flush()
        sess.add(ReviewRound(id="rr_h1", label_set_id="ls_h_rep", model_in_version="v1", status="completed", pool_pair_flips=4, pool_flip_rate=0.02, record_ids_json=["rep:1:rep:2"]))
        sess.add(
            ReviewRound(
                id="rr_ho_rep",
                label_set_id="ls_ho_rep",
                model_in_version="v1",
                status="in_progress",
                record_ids_json=list(pb.keys()),
                metrics_delta_json={"kind": "holdout_4band", "cutpoints": [-4.0, 0.0, 4.0], "N_h": [10, 0, 10, 10], "pair_band": pb},
            )
        )
        sess.flush()
        sess.add(Label(label_set_id="ls_h_rep", round_id="rr_h1", uid_l="1", src_l="rep", uid_r="2", src_r="rep", clerical_match_score=1.0, reviewer="u", queue_source="uncertain"))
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
                Label(label_set_id="ls_ho_rep", round_id="rr_ho_rep", uid_l="1", src_l="rep", uid_r="2", src_r="rep", clerical_match_score=1.0, reviewer="u", queue_source="holdout"),
                Label(label_set_id="ls_ho_rep", round_id="rr_ho_rep", uid_l="2", src_l="rep", uid_r="1", src_r="rep", clerical_match_score=1.0, reviewer="u", queue_source="holdout"),
                Label(label_set_id="ls_ho_rep", round_id="rr_ho_rep", uid_l="1", src_l="rep", uid_r="3", src_r="rep", clerical_match_score=0.0, reviewer="u", queue_source="holdout"),
                Label(label_set_id="ls_ho_rep", round_id="rr_ho_rep", uid_l="3", src_l="rep", uid_r="4", src_r="rep", clerical_match_score=0.0, reviewer="u", queue_source="holdout"),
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
async def test_holdout_linker_tf_evaluation_kpis_errors_and_report(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify holdout Splink linker + TF subset evaluation across /dashboard/{kpis,curves,errors,report} with prefixed UIDs."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_hlk (unique_id VARCHAR, name VARCHAR); INSERT INTO src_hlk VALUES ('1', 'Ada'), ('2', 'Ada'), ('3', 'Ada'), ('4', 'Bob'), ('5', 'Cara'), ('6', 'Dan')")
    temp_project_store.write_config({**temp_project_store.read_config(), "name": "Holdout Linker Eval", "sources": [{"name": "hlk", "unique_id_col": "unique_id"}]})
    comp = {
        "output_column_name": "name",
        "comparison_levels": [
            {"sql_condition": '"name_l" IS NULL OR "name_r" IS NULL', "label_for_charts": "Null", "is_null_level": True},
            {"sql_condition": '"name_l" = "name_r"', "label_for_charts": "Exact", "m_probability": 0.92, "u_probability": 0.05, "tf_adjustment_column": "name"},
            {"sql_condition": "ELSE", "label_for_charts": "Else", "m_probability": 0.08, "u_probability": 0.95},
        ],
    }
    settings = {"link_type": "dedupe_only", "unique_id_column_name": "unique_id", "probability_two_random_records_match": 0.1, "blocking_rules_to_generate_predictions": ['l."name" = r."name"'], "comparisons": [comp]}
    pb = {"hlk:::1:::hlk:::2": 3, "hlk:2:hlk:3": 3, "hlk:::4:::hlk:::5": 0, "hlk:::5:::hlk:::6": 0}
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(ModelVersion(version="v1", kind="em", blocking_hash="1111222233334444", threshold_weight=0.0, applied=True, settings_json=settings))
        sess.add(LabelSet(id="ls_hlk", name="Holdout Linker", kind="holdout"))
        sess.flush()
        sess.add(
            ReviewRound(
                id="rr_hlk",
                label_set_id="ls_hlk",
                model_in_version="v1",
                status="completed",
                record_ids_json=list(pb.keys()),
                metrics_delta_json={"kind": "holdout_4band", "cutpoints": [-4.0, 0.0, 4.0], "N_h": [8, 0, 0, 4], "pair_band": pb},
            )
        )
        sess.flush()
        sess.add_all(
            [
                Label(label_set_id="ls_hlk", round_id="rr_hlk", uid_l="hlk:1", src_l="hlk", uid_r="hlk:2", src_r="hlk", clerical_match_score=1.0, reviewer="u", queue_source="holdout"),
                Label(label_set_id="ls_hlk", round_id="rr_hlk", uid_l="2", src_l="src_hlk", uid_r="3", src_r="src_hlk", clerical_match_score=0.0, reviewer="u", queue_source="holdout"),
                Label(label_set_id="ls_hlk", round_id="rr_hlk", uid_l="4", src_l="default", uid_r="5", src_r="default", clerical_match_score=1.0, reviewer="u", queue_source="holdout"),
                Label(label_set_id="ls_hlk", round_id="rr_hlk", uid_l="5", src_l="hlk", uid_r="6", src_r="hlk", clerical_match_score=0.0, reviewer="u", queue_source="holdout"),
            ]
        )
        sess.commit()

    r_kpi = await client.get("/api/v1/dashboard/kpis", params={"evaluation_mode": "holdout"})
    r_curves = await client.get("/api/v1/dashboard/curves", params={"evaluation_mode": "holdout"})
    r_errs = await client.get("/api/v1/dashboard/errors", params={"evaluation_mode": "holdout"})
    r_rep = await client.get("/api/v1/dashboard/report", params={"evaluation_mode": "holdout", "include_error_pairs": True})
    assert (r_kpi.status_code, r_curves.status_code, r_errs.status_code, r_rep.status_code) == (200, 200, 200, 200)
    assert r_kpi.json()["evaluation_source"] == "holdout"
    assert len(r_curves.json()["precision_recall"]) >= 1
    assert r_errs.json()["total_errors"] >= 1
    assert r_rep.json()["holdout_metrics"] is not None
    assert len(r_rep.json()["error_pairs"]) >= 1


@pytest.mark.asyncio
async def test_evaluation_report_destination_path_writes_and_guards(client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path) -> None:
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

    for bad_params in ({"destination_path": "../escape.md", "format": "md"}, {"destination_path": "wrong_ext.exe", "format": "html"}, {"destination_path": str(temp_project_store.project_dir / "outside_exports.html"), "format": "html"}):
        r_bad = await client.get("/api/v1/dashboard/report", params=bad_params)
        assert (r_bad.status_code, r_bad.json()["code"]) == (422, "INVALID_REPORT_DESTINATION")


@pytest.mark.asyncio
async def test_dashboard_kpis_unscored_model_with_truth_col_never_masquerades_as_ground_truth(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify unscored model with ground-truth truth_col clears biased training metrics_json instead of reporting ground_truth or model_metrics."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_people (unique_id VARCHAR, name VARCHAR, cluster VARCHAR); INSERT INTO src_people VALUES ('1', 'Ada', 'c1'), ('2', 'Ada', 'c1'), ('3', 'Bob', 'c2')")
    temp_project_store.write_config({**temp_project_store.read_config(), "sources": [{"name": "people", "unique_id_col": "unique_id", "truth_col": "cluster"}]})
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(ModelVersion(version="v2", kind="labels", blocking_hash="0" * 16, threshold_weight=0.0, applied=True, metrics_json={"f1": 0.99, "precision": 0.99, "recall": 0.99}))
        sess.commit()

    r_kpi = await client.get("/api/v1/dashboard/kpis", params={"model_version": "v2"})
    assert r_kpi.status_code == 200
    body = r_kpi.json()
    assert body["evaluation_source"] == "none"
    assert body["f1"] == pytest.approx(0.0)


def test_load_sqlite_label_rows_unsure_override_and_source_case_canonical_dedup(temp_project_store: ProjectStore) -> None:
    """Verify load_sqlite_label_rows suppresses Unsure-overridden labels and deduplicates default/src_/norm_/case/reversed pairs."""
    from datetime import UTC, datetime, timedelta

    t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    temp_project_store.write_config({**temp_project_store.read_config(), "link_mode": "dedupe_only", "sources": [{"name": "customers"}]})
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(LabelSet(id="ls_imp_d", name="Imported", kind="imported"))
        sess.add(LabelSet(id="ls_hum_d", name="Human", kind="human"))
        sess.flush()
        sess.add(Label(id="l_imp_12", label_set_id="ls_imp_d", uid_l="1", src_l="customers", uid_r="2", src_r="customers", clerical_match_score=1.0, reviewer="imp", queue_source="imported", created_at=t0))
        sess.add(Label(id="l_hum_12_unsure", label_set_id="ls_hum_d", uid_l="1", src_l="default", uid_r="2", src_r="default", clerical_match_score=None, reviewer="hum", queue_source="uncertain", created_at=t0 + timedelta(seconds=1)))
        sess.add(Label(id="l_ora_34", label_set_id="ls_hum_d", uid_l="3", src_l="customers", uid_r="4", src_r="customers", clerical_match_score=1.0, reviewer="simulation_oracle", queue_source="simulation", created_at=t0))
        sess.add(Label(id="l_hum_43_neg", label_set_id="ls_hum_d", uid_l="4", src_l="default", uid_r="3", src_r="src_customers", clerical_match_score=0.0, reviewer="hum", queue_source="uncertain", created_at=t0 + timedelta(seconds=2)))
        sess.commit()

        dedupe_rows = load_sqlite_label_rows(sess, "ls_hum_d")
    assert len(dedupe_rows) == 1
    assert {str(dedupe_rows[0][0]), str(dedupe_rows[0][1])} == {"3", "4"}
    assert float(dedupe_rows[0][2]) == pytest.approx(0.0)

    temp_project_store.write_config({**temp_project_store.read_config(), "link_mode": "link_only", "sources": [{"name": "CRM"}, {"name": "ERP"}]})
    with temp_project_store.get_sqlite_session() as sess:
        sess.query(Label).delete()
        sess.query(LabelSet).delete()
        sess.flush()
        sess.add(LabelSet(id="ls_imp_ms", name="ImpMS", kind="imported"))
        sess.add(LabelSet(id="ls_hum_ms", name="HumMS", kind="human"))
        sess.flush()
        sess.add(Label(id="l_ms_imp", label_set_id="ls_imp_ms", uid_l="10", src_l="crm", uid_r="20", src_r="erp", clerical_match_score=1.0, reviewer="imp", queue_source="imported", created_at=t0 + timedelta(seconds=5)))
        sess.add(Label(id="l_ms_hum", label_set_id="ls_hum_ms", uid_l="20", src_l="NORM_ERP", uid_r="10", src_r="SRC_CRM", clerical_match_score=0.0, reviewer="hum", queue_source="manual", created_at=t0))
        sess.commit()

        ms_rows = load_sqlite_label_rows(sess, "ls_hum_ms")
    assert len(ms_rows) == 1
    assert float(ms_rows[0][2]) == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_clerical_labels_outside_pool_band_scored_via_unfloored_linker(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify clerical KPIs, curves, and errors score pairs outside the +-6 review_pool band via unfloored Linker when full scored_src is absent."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_cler (unique_id VARCHAR, name VARCHAR); INSERT INTO src_cler VALUES ('1', 'Ada Lovelace'), ('2', 'Ada Lovelace'), ('3', 'Ada Lovelace'), ('4', 'Bob Jones')")
    bhash = "h_cler_unfl_0001"
    temp_project_store.write_config({**temp_project_store.read_config(), "sources": [{"name": "cler", "unique_id_col": "unique_id"}], "active_blocking_hash": bhash})

    pool_dir = temp_project_store.pairs_dir / bhash / "pool"
    pool_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"unique_id_l": ["3"], "unique_id_r": ["4"], "match_weight": [-2.0]}), pool_dir / "review_pool_v1.parquet")

    comp = {
        "output_column_name": "name",
        "comparison_levels": [
            {"sql_condition": '"name_l" IS NULL OR "name_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"name_l" = "name_r"', "m_probability": 0.99, "u_probability": 0.001},
            {"sql_condition": "ELSE", "m_probability": 0.01, "u_probability": 0.999},
        ],
    }
    settings = {"link_type": "dedupe_only", "unique_id_column_name": "unique_id", "probability_two_random_records_match": 0.5, "comparisons": [comp]}
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(LabelSet(id="ls_cler_unfl", name="ClericalUnfloored", kind="human"))
        sess.flush()
        sess.add(ModelVersion(version="v1", kind="labels", blocking_hash=bhash, threshold_weight=0.0, label_set_id="ls_cler_unfl", applied=True, settings_json=settings))
        sess.add(Label(id="cl_pos_hi", label_set_id="ls_cler_unfl", uid_l="1", src_l="cler", uid_r="2", src_r="cler", clerical_match_score=1.0, reviewer="u", queue_source="imported"))
        sess.add(Label(id="cl_neg_lo", label_set_id="ls_cler_unfl", uid_l="3", src_l="cler", uid_r="4", src_r="cler", clerical_match_score=0.0, reviewer="u", queue_source="uncertain"))
        sess.commit()

    r_kpi = await client.get("/api/v1/dashboard/kpis", params={"model_version": "v1", "evaluation_mode": "training"})
    assert r_kpi.status_code == 200
    assert r_kpi.json()["evaluation_source"] == "clerical_labels"
    assert r_kpi.json()["recall"] == pytest.approx(1.0)
    assert r_kpi.json()["f1"] == pytest.approx(1.0)

    r_curves = await client.get("/api/v1/dashboard/curves", params={"model_version": "v1", "evaluation_mode": "training"})
    assert r_curves.status_code == 200
    assert any(pt["x"] == pytest.approx(1.0) for pt in r_curves.json()["precision_recall"])

    r_errs = await client.get("/api/v1/dashboard/errors", params={"model_version": "v1", "evaluation_mode": "training"})
    assert r_errs.status_code == 200
    assert r_errs.json()["total_errors"] == 0


@pytest.mark.asyncio
async def test_cluster_metrics_cache_hit_persist_and_invalidation(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify /dashboard/cluster-metrics serves cached ModelVersion.metrics_json on hit and invalidates on threshold, artifact, or version change."""
    from unittest.mock import patch

    con = temp_project_store.get_duckdb_connection()
    pq_v1 = temp_project_store.cache_dir / "clusters_v0001.parquet"
    temp_project_store.write_parquet_atomic("SELECT 'c1' AS cluster_id, 1 AS unique_id UNION ALL SELECT 'c1', 2 UNION ALL SELECT 'c2', 3", pq_v1, con=con, mount_view_as="clusters_v0001")
    con.execute('CREATE OR REPLACE VIEW clusters AS SELECT cluster_id, unique_id FROM "clusters_v0001"')

    seed_cm = {"density_summary": {"mean_density": 0.9, "min_density": 0.8, "max_density": 1.0}, "suspicious_clusters": [{"cluster_id": "c1", "size": 99, "reason": "low_density"}, {"cluster_id": "c_gone", "size": 4, "reason": "dissolved"}]}
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, threshold_weight=1.5, applied=True, metrics_json={"cluster_metrics": seed_cm}))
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
    }
    assert r1.json() == expected_v1

    # 2. Warm hit must NOT call summarize_cluster_sizes in DuckDB.
    with patch("fused_engine.api.routers.dashboard.summarize_cluster_sizes", side_effect=AssertionError("expected cache hit")):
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

    with patch("fused_engine.api.routers.dashboard.summarize_cluster_sizes", wraps=summarize_cluster_sizes) as spy_sum:
        r3 = await client.get("/api/v1/dashboard/cluster-metrics")
        assert r3.status_code == 200
        assert spy_sum.call_count == 1
    with patch("fused_engine.api.routers.dashboard.summarize_cluster_sizes", side_effect=AssertionError("expected cache hit after threshold refresh")):
        r4 = await client.get("/api/v1/dashboard/cluster-metrics")
        assert r4.status_code == 200

    # 4. Atomic Parquet replacement with identical row count (3 rows -> 1 cluster of 3) invalidates cache.
    temp_project_store.write_parquet_atomic("SELECT 'c1' AS cluster_id, 1 AS unique_id UNION ALL SELECT 'c1', 2 UNION ALL SELECT 'c1', 3", pq_v1, con=con, mount_view_as="clusters_v0001")
    r5 = await client.get("/api/v1/dashboard/cluster-metrics")
    assert r5.status_code == 200
    assert r5.json()["total_clusters"] == 1
    assert r5.json()["max_cluster_size"] == 3
    assert r5.json()["suspicious_clusters"] == [{"cluster_id": "c1", "size": 3, "reason": "low_density"}]

    # 5. Distinct model version does not reuse v0001 cache.
    pq_v2 = temp_project_store.cache_dir / "clusters_v0002.parquet"
    temp_project_store.write_parquet_atomic("SELECT 'a' AS cluster_id, 1 AS unique_id UNION ALL SELECT 'b', 2 UNION ALL SELECT 'c', 3 UNION ALL SELECT 'd', 4", pq_v2, con=con, mount_view_as="clusters_v0002")
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(ModelVersion(version="v0002", kind="em", blocking_hash="0" * 16, threshold_weight=1.5, applied=False))
        sess.commit()
    r_v2 = await client.get("/api/v1/dashboard/cluster-metrics", params={"model_version": "v0002"})
    assert r_v2.status_code == 200
    assert r_v2.json()["total_clusters"] == 4
    assert r_v2.json()["singletons"] == 4


@pytest.mark.asyncio
async def test_dashboard_holdout_staleness_blocking_hash_and_source_row_counts_with_h1_ci(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify H2+X3 skip stale holdout in auto mode, flag holdout_stale in explicit holdout/report, and surface H1 asymmetric ci_95."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_st (unique_id VARCHAR, name VARCHAR); INSERT INTO src_st VALUES ('1', 'Ada'), ('2', 'Ada'), ('3', 'Bob'), ('4', 'Bob'), ('5', 'Cara'), ('6', 'Dan')")
    temp_project_store.write_config({**temp_project_store.read_config(), "sources": [{"name": "st", "unique_id_col": "unique_id"}], "link_mode": "dedupe_only"})
    comp = {
        "output_column_name": "name",
        "comparison_levels": [
            {"sql_condition": '"name_l" IS NULL OR "name_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"name_l" = "name_r"', "m_probability": 0.95, "u_probability": 0.02},
            {"sql_condition": "ELSE", "m_probability": 0.05, "u_probability": 0.98},
        ],
    }
    st_settings = {"link_type": "dedupe_only", "unique_id_column_name": "unique_id", "probability_two_random_records_match": 0.1, "comparisons": [comp]}
    pb = {"st:::1:::st:::2": 3, "st:::3:::st:::4": 3, "st:::5:::st:::6": 0, "st:::1:::st:::5": 0}
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(ModelVersion(version="v1", kind="em", blocking_hash="aaaa1111bbbb2222", threshold_weight=0.0, applied=True, settings_json=st_settings))
        sess.add(ModelVersion(version="v2", kind="em", blocking_hash="cccc3333dddd4444", threshold_weight=0.0, applied=False, settings_json=st_settings))
        sess.add(LabelSet(id="ls_st", name="HoldoutStale", kind="holdout"))
        sess.flush()
        sess.add(
            ReviewRound(
                id="rr_st",
                label_set_id="ls_st",
                model_in_version="v1",
                status="completed",
                record_ids_json=list(pb.keys()),
                metrics_delta_json={"kind": "holdout_4band", "cutpoints": [-4.0, 0.0, 4.0], "N_h": [10_000, 0, 0, 2], "pair_band": pb, "blocking_hash": "aaaa1111bbbb2222", "source_row_counts": {"st": 6}},
            )
        )
        sess.flush()
        sess.add_all(
            [
                Label(label_set_id="ls_st", round_id="rr_st", uid_l="1", src_l="st", uid_r="2", src_r="st", clerical_match_score=1.0, reviewer="u", queue_source="holdout"),
                Label(label_set_id="ls_st", round_id="rr_st", uid_l="3", src_l="st", uid_r="4", src_r="st", clerical_match_score=0.0, reviewer="u", queue_source="holdout"),
                Label(label_set_id="ls_st", round_id="rr_st", uid_l="5", src_l="st", uid_r="6", src_r="st", clerical_match_score=0.0, reviewer="u", queue_source="holdout"),
                Label(label_set_id="ls_st", round_id="rr_st", uid_l="1", src_l="st", uid_r="5", src_r="st", clerical_match_score=0.0, reviewer="u", queue_source="holdout"),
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
    temp_project_store.set_table_count("src_st", 7)
    r_auto_rc = await client.get("/api/v1/dashboard/kpis", params={"model_version": "v1"})
    assert r_auto_rc.status_code == 200
    assert r_auto_rc.json()["evaluation_source"] != "holdout"

    r_rep_rc = await client.get("/api/v1/dashboard/report", params={"model_version": "v1", "evaluation_mode": "holdout"})
    assert r_rep_rc.status_code == 200
    rep = r_rep_rc.json()
    assert rep["kpis"]["holdout_stale"] is True
    assert "row counts changed" in str(rep["kpis"]["holdout_stale_reason"])
    assert rep["holdout_metrics"]["holdout_stale"] is True
    assert rep["holdout_metrics"]["ci_95"] is not None


@pytest.mark.asyncio
async def test_dashboard_report_auto_prefers_older_fresh_holdout_over_newer_stale_round(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify GET /dashboard/report in auto mode agrees with /dashboard/kpis when a newer stale holdout coexists with an older fresh round."""
    from datetime import UTC, datetime, timedelta

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_ag (unique_id VARCHAR, name VARCHAR); INSERT INTO src_ag VALUES ('1', 'Ada'), ('2', 'Ada'), ('3', 'Bob'), ('4', 'Bob')")
    temp_project_store.write_config({**temp_project_store.read_config(), "sources": [{"name": "ag", "unique_id_col": "unique_id"}], "link_mode": "dedupe_only"})
    comp = {
        "output_column_name": "name",
        "comparison_levels": [
            {"sql_condition": '"name_l" IS NULL OR "name_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"name_l" = "name_r"', "m_probability": 0.95, "u_probability": 0.02},
            {"sql_condition": "ELSE", "m_probability": 0.05, "u_probability": 0.98},
        ],
    }
    ag_settings = {"link_type": "dedupe_only", "unique_id_column_name": "unique_id", "probability_two_random_records_match": 0.1, "comparisons": [comp]}
    pb = {"ag:::1:::ag:::2": 3, "ag:::3:::ag:::4": 3}
    t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(ModelVersion(version="v1", kind="em", blocking_hash="fresh111122223333", threshold_weight=0.0, applied=True, settings_json=ag_settings))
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
                metrics_delta_json={"kind": "holdout_4band", "cutpoints": [-4.0, 0.0, 4.0], "N_h": [0, 0, 0, 2], "pair_band": pb, "blocking_hash": "fresh111122223333", "source_row_counts": {"ag": 4}},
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
                metrics_delta_json={"kind": "holdout_4band", "cutpoints": [-4.0, 0.0, 4.0], "N_h": [0, 0, 0, 2], "pair_band": pb, "blocking_hash": "stale999988887777", "source_row_counts": {"ag": 4}},
            )
        )
        sess.flush()
        sess.add_all(
            [
                Label(label_set_id="ls_ag_fresh", round_id="rr_ag_fresh", uid_l="1", src_l="ag", uid_r="2", src_r="ag", clerical_match_score=1.0, reviewer="u", queue_source="holdout"),
                Label(label_set_id="ls_ag_fresh", round_id="rr_ag_fresh", uid_l="3", src_l="ag", uid_r="4", src_r="ag", clerical_match_score=0.0, reviewer="u", queue_source="holdout"),
                Label(label_set_id="ls_ag_stale", round_id="rr_ag_stale", uid_l="1", src_l="ag", uid_r="2", src_r="ag", clerical_match_score=1.0, reviewer="u", queue_source="holdout"),
                Label(label_set_id="ls_ag_stale", round_id="rr_ag_stale", uid_l="3", src_l="ag", uid_r="4", src_r="ag", clerical_match_score=1.0, reviewer="u", queue_source="holdout"),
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


def _seed_h5_holdout_project(store: ProjectStore, *, settings_json: dict[str, Any], n_h: list[int], pair_band: dict[str, int], tag: str) -> str:
    con = store.get_duckdb_connection()
    con.execute(
        f"CREATE OR REPLACE TABLE src_{tag} (unique_id VARCHAR, name VARCHAR); "
        f"INSERT INTO src_{tag} VALUES ('1', 'Ada'), ('2', 'Ada'), ('3', 'Bob'), ('4', 'Cara'); "
        f"CREATE OR REPLACE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
        f"INSERT INTO scored_pairs VALUES ('{tag}', '1', '{tag}', '2', 5.0, 0.96), ('{tag}', '3', '{tag}', '4', -5.0, 0.03);"
    )
    store.write_config({**store.read_config(), "sources": [{"name": tag, "unique_id_col": "unique_id"}], "link_mode": "dedupe_only"})
    rid = f"rr_h5_{tag}"
    lsid = f"ls_h5_{tag}"
    with store.get_sqlite_session() as sess:
        sess.add(ModelVersion(version=f"v_{tag}", kind="em", blocking_hash="h555111122223333", threshold_weight=0.0, applied=True, settings_json=settings_json))
        sess.add(LabelSet(id=lsid, name=f"HO_{tag}", kind="holdout"))
        sess.flush()
        sess.add(
            ReviewRound(
                id=rid,
                label_set_id=lsid,
                model_in_version=f"v_{tag}",
                status="completed",
                record_ids_json=[f"{tag}:::1:::{tag}:::2", f"{tag}:::3:::{tag}:::4"],
                metrics_delta_json={"kind": "holdout_4band", "cutpoints": [-4.0, 0.0, 4.0], "N_h": n_h, "pair_band": pair_band, "blocking_hash": "h555111122223333", "source_row_counts": {tag: 4}},
            )
        )
        sess.flush()
        sess.add_all(
            [
                Label(label_set_id=lsid, round_id=rid, uid_l="1", src_l=tag, uid_r="2", src_r=tag, clerical_match_score=1.0, reviewer="u", queue_source="holdout"),
                Label(label_set_id=lsid, round_id=rid, uid_l="3", src_l=tag, uid_r="4", src_r=tag, clerical_match_score=0.0, reviewer="u", queue_source="holdout"),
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
        ("lnk_zero_nh", _H5_LINKER_SETTINGS, [10, 0, 0, 0], {"lnk_zero_nh:::1:::lnk_zero_nh:::2": 3, "lnk_zero_nh:::3:::lnk_zero_nh:::4": 0}),
        ("fb_zero_nh", {}, [10, 0, 0, 0], {"fb_zero_nh:::1:::fb_zero_nh:::2": 3, "fb_zero_nh:::3:::fb_zero_nh:::4": 0}),
    ],
)
async def test_dashboard_h5_invalid_holdout_bands_returns_422_across_all_endpoints(client: AsyncClient, temp_project_store: ProjectStore, case_tag: str, settings_json: dict[str, Any], n_h: list[int], pair_band: dict[str, int]) -> None:
    """Verify H5 rejects missing/partial pair_band or non-positive N_h with 422 HOLDOUT_INVALID_BANDS across /kpis, /curves, /errors, and /report on both Linker and scored-fallback paths."""
    rid = _seed_h5_holdout_project(temp_project_store, settings_json=settings_json, n_h=n_h, pair_band=pair_band, tag=case_tag)
    params = {"model_version": f"v_{case_tag}", "evaluation_mode": "holdout", "holdout_round_id": rid}
    for ep in ("/api/v1/dashboard/kpis", "/api/v1/dashboard/curves", "/api/v1/dashboard/errors", "/api/v1/dashboard/report"):
        resp = await client.get(ep, params=params)
        assert resp.status_code == 422, f"{ep} ({case_tag}) returned {resp.status_code}: {resp.text}"
        assert resp.json()["code"] == "HOLDOUT_INVALID_BANDS"


@pytest.mark.asyncio
@pytest.mark.parametrize(("case_tag", "settings_json"), [("imp_lnk", _H5_LINKER_SETTINGS), ("imp_fb", {})])
async def test_dashboard_h5_unstratified_imported_holdout_remains_valid(client: AsyncClient, temp_project_store: ProjectStore, case_tag: str, settings_json: dict[str, Any]) -> None:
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
    store.write_config({**store.read_config(), "sources": [{"name": tag, "unique_id_col": "unique_id"}], "link_mode": "dedupe_only"})
    rid, lsid = f"rr_m_{tag}", f"ls_m_{tag}"
    pairs: list[tuple[str, str, int, float | None]] = [("1", "2", 3, 1.0), ("3", "4", 3, 0.0), ("7", "8", 0, 0.0), ("9", "10", 0, 1.0)]
    if include_unsure:
        pairs.extend([("5", "6", 3, None), ("11", "12", 0, None)])
    pair_band = {f"{tag}:::{ul}:::{tag}:::{ur}": b for ul, ur, b, _ in pairs}
    with store.get_sqlite_session() as sess:
        sess.add(ModelVersion(version=f"v_{tag}", kind="em", blocking_hash="aaaa1111bbbb2222", threshold_weight=0.0, applied=True, settings_json=_H5_LINKER_SETTINGS if use_linker else {}))
        sess.add(LabelSet(id=lsid, name=f"HO_{tag}", kind="holdout"))
        sess.flush()
        sess.add(
            ReviewRound(
                id=rid,
                label_set_id=lsid,
                model_in_version=f"v_{tag}",
                status="completed",
                record_ids_json=list(pair_band),
                metrics_delta_json={"kind": "holdout_4band", "cutpoints": [-4.0, 0.0, 4.0], "N_h": [100, 0, 0, 50], "pair_band": pair_band, "blocking_hash": "aaaa1111bbbb2222", "source_row_counts": {tag: 12}},
            )
        )
        sess.flush()
        sess.add_all([Label(label_set_id=lsid, round_id=rid, uid_l=ul, src_l=tag, uid_r=ur, src_r=tag, clerical_match_score=sc, reviewer="u", queue_source="holdout") for ul, ur, _, sc in pairs])
        sess.commit()
    return rid


@pytest.mark.asyncio
@pytest.mark.parametrize(("tag", "use_linker"), [("lnk", True), ("fb", False)])
async def test_dashboard_kpis_and_report_manski_unsure_bounds_and_pr_cis(client: AsyncClient, temp_project_store: ProjectStore, tag: str, use_linker: bool) -> None:
    """Verify Manski Unsure bounds and HT Precision/Recall 95% CIs on /kpis and /report for both Linker and scored-fallback paths."""
    rid_dec = _seed_manski_ci_holdout_project(temp_project_store, include_unsure=False, use_linker=use_linker, tag=f"{tag}_d")
    p_dec = {"model_version": f"v_{tag}_d", "evaluation_mode": "holdout", "holdout_round_id": rid_dec}
    kpi_dec = (await client.get("/api/v1/dashboard/kpis", params=p_dec)).json()
    assert kpi_dec["n_unsure"] == 0
    assert kpi_dec["f1_manski_lower"] is None
    assert kpi_dec["f1_manski_upper"] is None
    assert kpi_dec["precision_ci_95"] is not None
    assert kpi_dec["recall_ci_95"] is not None
    assert 0.0 <= kpi_dec["precision_ci_95"]["lower"] <= kpi_dec["precision"] <= kpi_dec["precision_ci_95"]["upper"] <= 1.0
    assert 0.0 <= kpi_dec["recall_ci_95"]["lower"] <= kpi_dec["recall"] <= kpi_dec["recall_ci_95"]["upper"] <= 1.0

    rid_uns = _seed_manski_ci_holdout_project(temp_project_store, include_unsure=True, use_linker=use_linker, tag=f"{tag}_u")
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

    kpi_tr = (await client.get("/api/v1/dashboard/kpis", params={"model_version": f"v_{tag}_u", "evaluation_mode": "training"})).json()
    assert kpi_tr["f1_manski_lower"] is None
    assert kpi_tr["f1_manski_upper"] is None
    assert kpi_tr["precision_ci_95"] is None
    assert kpi_tr["recall_ci_95"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("tag", "use_linker"), [("ulnk", True), ("ufb", False)])
async def test_dashboard_kpis_unstratified_manski_does_not_double_count_high_weight_unsure(client: AsyncClient, temp_project_store: ProjectStore, tag: str, use_linker: bool) -> None:
    """Verify unstratified holdouts (empty N_h & pair_band) with high-weight (w=5) Unsure pairs compute exact Manski bounds without phantom missing pred0 double-counting."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        f"CREATE OR REPLACE TABLE src_{tag} (unique_id VARCHAR, name VARCHAR); "
        f"INSERT INTO src_{tag} VALUES ('1','Ada'),('2','Ada'),('3','Ada'),('4','Ada'),('5','Bob'),('6','Cara'),('7','Ada'),('8','Ada'); "
        f"CREATE OR REPLACE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
        f"INSERT INTO scored_pairs VALUES "
        f"('{tag}','1','{tag}','2',5.0,0.96),('{tag}','3','{tag}','4',5.0,0.96),('{tag}','5','{tag}','6',-5.0,0.03),('{tag}','7','{tag}','8',5.0,0.96);"
    )
    temp_project_store.write_config({**temp_project_store.read_config(), "sources": [{"name": tag, "unique_id_col": "unique_id"}], "link_mode": "dedupe_only"})
    rid, lsid = f"rr_um_{tag}", f"ls_um_{tag}"
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(ModelVersion(version=f"v_{tag}", kind="em", blocking_hash="bbbb1111cccc2222", threshold_weight=0.0, applied=True, settings_json=_H5_LINKER_SETTINGS if use_linker else {}))
        sess.add(LabelSet(id=lsid, name=f"UHO_{tag}", kind="holdout"))
        sess.flush()
        sess.add(
            ReviewRound(
                id=rid,
                label_set_id=lsid,
                model_in_version=f"v_{tag}",
                status="completed",
                record_ids_json=[f"{tag}:::1:::{tag}:::2", f"{tag}:::3:::{tag}:::4", f"{tag}:::5:::{tag}:::6", f"{tag}:::7:::{tag}:::8"],
                metrics_delta_json={"kind": "holdout_4band", "cutpoints": [-4.0, 0.0, 4.0], "N_h": [], "pair_band": {}, "blocking_hash": "bbbb1111cccc2222", "source_row_counts": {tag: 8}},
            )
        )
        sess.flush()
        # 1 TP (w=5), 1 FP (w=5), 1 TN (w=-5), 1 Unsure (w=5 -> pred1)
        sess.add_all(
            [
                Label(label_set_id=lsid, round_id=rid, uid_l="1", src_l=tag, uid_r="2", src_r=tag, clerical_match_score=1.0, reviewer="u", queue_source="holdout"),
                Label(label_set_id=lsid, round_id=rid, uid_l="3", src_l=tag, uid_r="4", src_r=tag, clerical_match_score=0.0, reviewer="u", queue_source="holdout"),
                Label(label_set_id=lsid, round_id=rid, uid_l="5", src_l=tag, uid_r="6", src_r=tag, clerical_match_score=0.0, reviewer="u", queue_source="holdout"),
                Label(label_set_id=lsid, round_id=rid, uid_l="7", src_l=tag, uid_r="8", src_r=tag, clerical_match_score=None, reviewer="u", queue_source="holdout"),
            ]
        )
        sess.commit()

    kpi = (await client.get("/api/v1/dashboard/kpis", params={"model_version": f"v_{tag}", "evaluation_mode": "holdout", "holdout_round_id": rid})).json()
    assert kpi["n_unsure"] == 1
    assert kpi["f1_manski_lower"] == pytest.approx(2.0 / 4.0, abs=1e-6)
    assert kpi["f1_manski_upper"] == pytest.approx(4.0 / 5.0, abs=1e-6)
