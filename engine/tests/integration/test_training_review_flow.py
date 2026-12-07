"""Consolidated Splink Training, 1D Blocking/Skinny Predict, Review Pool & Retrain Integration Tests."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import patch

import pyarrow.parquet as pq
import pytest
import splink.comparison_library as cl
from fastapi import status
from httpx import Headers
from splink import SettingsCreator, block_on
from sqlalchemy import select

from fused_engine.api.routers import blocking as blocking_router
from fused_engine.api.routers import dashboard as dashboard_router
from fused_engine.api.routers import review as review_router
from fused_engine.api.routers.dashboard import sqlite_labels_predictions_sql
from fused_engine.cluster.runner import cluster_predictions
from fused_engine.jobs.context import JobContext
from fused_engine.jobs.manager import boot_recover, job_manager
from fused_engine.predict import (
    block_pairs_chunked,
    compute_pool_flip_rate,
    estimate_predict_resources,
    generate_review_pool,
    run_predict_job,
    score_pairs_chunked,
)
from fused_engine.review import materialize_round_candidates, sample_review_batch_cte
from fused_engine.schemas import ComparisonConfig, ComparisonLevel
from fused_engine.splink_layer._compat import SplinkException
from fused_engine.splink_layer.predict import create_splink_linker
from fused_engine.splink_layer.settings import compile_settings
from fused_engine.splink_layer.slt_scoring import score_pairs_wide
from fused_engine.splink_layer.training import (
    estimate_m_from_pairwise_labels,
    estimate_parameters_using_expectation_maximisation,
    estimate_probability_two_random_records_match,
    estimate_u_using_random_sampling,
    evaluate_thresholds_from_labels,
)
from fused_engine.storage.models import BlockingCache, Job, Label, LabelSet, ModelVersion, ReviewRound
from fused_engine.storage.store import ProjectStore
from fused_engine.training import rollback_model_version, run_retrain_round_job

from .conftest import default_people_comparisons, run_job_sync, wait_for_job, wait_for_job_async

if TYPE_CHECKING:
    from pathlib import Path

    import duckdb
    from httpx import AsyncClient


@pytest.fixture
def people_duckdb(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> tuple[duckdb.DuckDBPyConnection, str]:
    ephemeral_duckdb_con.execute(
        "CREATE TABLE people_synth (unique_id INT, first_name VARCHAR, surname VARCHAR, dob VARCHAR, city VARCHAR, email VARCHAR, cluster INT); "
        "INSERT INTO people_synth VALUES "
        "(1,'John','Smith','1980-01-01','London','john.smith@example.com',1),"
        "(2,'Jon','Smith','1980-01-01','London','john.smith@example.com',1),"
        "(3,'John','Smyth','1980-01-01','London','j.smith@example.com',1),"
        "(4,'Alice','Walker','1992-05-12','Bristol','alice.w@example.com',2),"
        "(5,'Alicia','Walker','1992-05-12','Bristol','alice.w@example.com',2),"
        "(6,'Robert','Jones','1975-11-20','Leeds','rob.jones@example.com',3),"
        "(7,'Bob','Jones','1975-11-20','Leeds','b.jones@example.com',3),"
        "(8,'Emma','Taylor','1988-08-08','York','emma.t@example.com',4)"
    )
    return ephemeral_duckdb_con, "people_synth"


def test_linker_factory_tf_and_settings_compiler(
    people_duckdb: tuple[duckdb.DuckDBPyConnection, str], tmp_path: Path
) -> None:
    con, tbl = people_duckdb
    spill_dir = tmp_path / "spill_dir"
    settings = SettingsCreator(
        link_type="dedupe_only",
        comparisons=[cl.ExactMatch("first_name"), cl.ExactMatch("surname").configure(term_frequency_adjustments=True)],
        blocking_rules_to_generate_predictions=[block_on("surname")],
    )
    linker = create_splink_linker(con=con, input_tables={tbl: tbl}, settings=settings, temp_dir=spill_dir)
    assert linker._settings_obj is not None
    assert spill_dir.is_dir()
    assert con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone() == (8,)
    with pytest.raises(ValueError, match=r"Input table 'missing_xyz'.*missing"):
        create_splink_linker(con=con, input_tables={"m": "missing_xyz"}, settings=settings, temp_dir=tmp_path)

    tf_sdf = linker.table_management.compute_tf_table("surname")
    row = con.execute(f"SELECT tf_surname FROM {tf_sdf.physical_name} WHERE surname = 'Smith'").fetchone()
    assert row is not None
    assert abs(float(row[0]) - 0.25) < 0.05
    with pytest.raises(SplinkException, match="nonexistent_col_xyz"):
        linker.table_management.compute_tf_table("nonexistent_col_xyz")

    comp = ComparisonConfig(
        output_column_name="dob",
        comparison_levels=[
            ComparisonLevel(sql_condition='"dob_l" IS NULL OR "dob_r" IS NULL', is_null_level=True),
            ComparisonLevel(sql_condition='"dob_l" = "dob_r"'),
            ComparisonLevel(sql_condition="ELSE"),
        ],
    )
    s_dict = compile_settings(
        {
            "link_type": "dedupe_only",
            "comparisons": [comp.model_dump()],
            "blocking_rules": ["l.dob = r.dob"],
            "probability_two_random_records_match": 0.005,
        }
    ).create_settings_dict("duckdb")
    assert "comparisons" in s_dict
    assert "blocking_rules_to_generate_predictions" in s_dict
    with pytest.raises(ValueError, match="At least one comparison is required"):
        compile_settings(
            {
                "link_type": "dedupe_only",
                "blocking_rules": ["l.surname = r.surname"],
                "comparisons": [],
                "probability_two_random_records_match": 1.5,
            }
        )


def test_fast_em_preserves_u_positive_label_clamping_and_cold_resumption(
    people_duckdb: tuple[duckdb.DuckDBPyConnection, str], tmp_path: Path
) -> None:
    con, tbl = people_duckdb
    p1 = estimate_probability_two_random_records_match(
        con, tbl, deterministic_matching_rules=["l.surname = r.surname AND l.dob = r.dob"], deterministic_seed=123
    )
    assert 0.0 < p1 < 1.0
    assert p1 == estimate_probability_two_random_records_match(
        con, tbl, deterministic_matching_rules=["l.surname = r.surname AND l.dob = r.dob"], deterministic_seed=123
    )

    settings = compile_settings(
        {
            "link_type": "dedupe_only",
            "blocking_rules": ["l.surname = r.surname", "l.dob = r.dob"],
            "comparisons": default_people_comparisons(),
            "probability_two_random_records_match": p1,
        }
    )
    linker = create_splink_linker(con, {tbl: tbl}, settings, tmp_path / "em_work")
    linker = estimate_u_using_random_sampling(linker, max_pairs=500, seed=42, target_rows_per_sample_chunk=250)
    u_before = [
        lv.u_probability for lv in linker._settings_obj.comparisons[0].comparison_levels if not lv.is_null_level
    ]
    assert abs(sum(u for u in u_before if u is not None) - 1.0) < 0.05
    _, linker = estimate_parameters_using_expectation_maximisation(linker, training_rule="l.surname = r.surname")
    u_after = [lv.u_probability for lv in linker._settings_obj.comparisons[0].comparison_levels if not lv.is_null_level]
    assert u_before == u_after
    with pytest.raises(ValueError, match="EM training failed on rule"):
        estimate_parameters_using_expectation_maximisation(
            linker, training_rule="l.first_name = 'NONE_XYZ' AND r.first_name = 'NONE'"
        )

    con.execute(
        "CREATE TABLE pairwise_labels (unique_id_l INT, unique_id_r INT, source_dataset_l VARCHAR, source_dataset_r VARCHAR, clerical_match_score DOUBLE); "
        f"INSERT INTO pairwise_labels VALUES (1,2,'{tbl}','{tbl}',1.0),(1,3,'{tbl}','{tbl}',1.0),(4,5,'{tbl}','{tbl}',1.0),(6,7,'{tbl}','{tbl}',1.0),(1,4,'{tbl}','{tbl}',0.0),(2,6,'{tbl}','{tbl}',0.0)"
    )
    linker = estimate_m_from_pairwise_labels(linker, labels_table="pairwise_labels")
    eval_rows = evaluate_thresholds_from_labels(linker, labels_table="pairwise_labels")
    assert len(eval_rows) > 0
    assert 0.0 <= float(eval_rows[0]["f1"]) <= 1.0
    probs = [
        p
        for c in cast("Any", linker._settings_obj).as_dict()["comparisons"]
        for lv in c["comparison_levels"]
        if not lv.get("is_null_level")
        for p in (lv.get("m_probability"), lv.get("u_probability"))
        if p is not None
    ]
    assert probs
    assert all(1e-6 <= float(p) <= 1.0 - 1e-6 for p in probs)

    with ProjectStore.open_project(tmp_path / "cold_resume_proj") as store:
        store.get_duckdb_connection().execute(
            "CREATE TABLE crash_people (unique_id INT, surname VARCHAR); INSERT INTO crash_people VALUES (1,'Smith'),(2,'Smith'),(3,'Jones')"
        )
        comp_sn = cast("dict[str, Any]", cast("Any", cl.ExactMatch("surname").get_comparison("duckdb")).as_dict())
        store.write_config(
            {
                **store.read_config(),
                "sources": [{"name": "crash_people"}],
                "link_mode": "dedupe_only",
                "blocking": ["l.surname = r.surname"],
                "comparisons": [comp_sn],
            }
        )
        params = {"kind": "em", "max_pairs": 1000, "training_rule": "l.surname = r.surname"}
        with store.get_sqlite_session() as sess:
            sess.add(Job(id="job_crash_em", kind="train_em", status="running", params_json=params))
            sess.commit()
        pctx = JobContext(
            job_id="job_crash_em", kind="train_em", params=params, store=store, cancel_flag=threading.Event()
        )
        pctx.record_checkpoint("init", "0", output_path="", row_count=0, duration_ms=10)
        pctx.record_checkpoint("prior", "0", output_path="", row_count=0, duration_ms=10)
        boot_recover(store)
        assert job_manager.resume_job(store, "job_crash_em") == "job_crash_em"
        done_job = wait_for_job(store, "job_crash_em")
        active_mv = store.get_active_or_latest_model()
        assert done_job.status == "done"
        assert active_mv is not None
        assert active_mv.version == "v1"


def test_preflight_1d_blocking_and_skinny_wide_scoring(
    people_duckdb: tuple[duckdb.DuckDBPyConnection, str], tmp_path: Path
) -> None:
    con, tbl = people_duckdb
    with patch("shutil.disk_usage", return_value=(10_000_000_000, 9_000_000_000, 1_000_000_000)):
        assert (
            estimate_predict_resources(con=con, input_tables={tbl: tbl}, rules=["l.surname = r.surname"]).is_feasible
            is False
        )
    with patch("shutil.disk_usage", return_value=(1_000_000_000_000, 500_000_000_000, 500_000_000_000)):
        ok = estimate_predict_resources(con=con, input_tables={tbl: tbl}, rules=["l.surname = r.surname"])
        assert ok.is_feasible is True
        assert ok.estimated_pairs > 0

    settings = SettingsCreator(
        link_type="dedupe_only",
        probability_two_random_records_match=0.05,
        comparisons=[cl.ExactMatch("first_name"), cl.ExactMatch("surname"), cl.ExactMatch("dob")],
        blocking_rules_to_generate_predictions=[block_on("surname"), block_on("dob")],
        retain_matching_columns=True,
        retain_intermediate_calculation_columns=True,
    )
    linker = create_splink_linker(con, {tbl: tbl}, settings, tmp_path / "pred_work")
    b_files = block_pairs_chunked(
        con=con,
        table_name=tbl,
        output_dir=tmp_path / "b_1d",
        num_chunks=2,
        linker=linker,
        rules=["l.surname = r.surname", "l.dob = r.dob"],
    )
    assert {"match_key", "join_key_l", "join_key_r"}.issubset(set(pq.read_metadata(b_files[0]).schema.names))
    s_files = score_pairs_chunked(
        con=con,
        blocked_dir=tmp_path / "b_1d",
        output_dir=tmp_path / "s_skinny",
        linker=linker,
        threshold_match_weight=-10.0,
    )
    scols = set(pq.read_metadata(s_files[0]).schema.names)
    assert {"match_weight", "match_probability"}.issubset(scols)
    assert "bf_first_name" not in scols
    r1 = {"unique_id": 1, "first_name": "John", "surname": "Smith", "dob": "1980-01-01"}
    r2 = {"unique_id": 2, "first_name": "Jon", "surname": "Smith", "dob": "1980-01-01"}
    wide = score_pairs_wide(
        con=con, settings=settings.create_settings_dict("duckdb"), temp_dir=tmp_path / "wide", pairs=[(r1, r2)]
    )
    assert len(wide) == 1
    assert any(k.startswith(("gamma_", "bf_")) for k in wide[0])


def test_reservoir_pool_flip_rate_and_round_candidates(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    con = ephemeral_duckdb_con
    s_v1 = tmp_path / "s_v1.parquet"
    s_v2 = tmp_path / "s_v2.parquet"
    for path, shift in ((s_v1, 5), (s_v2, 2)):
        con.execute(
            f"COPY (SELECT '0' AS match_key, i AS unique_id_l, i + 1000 AS unique_id_r, 'customers' AS source_dataset_l, 'customers' AS source_dataset_r, "
            f"CAST((i % 11) - {shift} AS DOUBLE) AS match_weight, 1.0 / (1.0 + pow(2.0, -CAST((i % 11) - {shift} AS DOUBLE))) AS match_probability FROM range(1, 201) t(i)) TO '{path.as_posix()}' (FORMAT PARQUET)"
        )
    p_v1 = tmp_path / "p_v1.parquet"
    p_v2 = tmp_path / "p_v2.parquet"
    generate_review_pool(
        con=con,
        scored_dir_or_files=s_v1,
        output_path=p_v1,
        threshold_weight=0.0,
        pool_size=500,
        boundary_width=6.0,
        seed=42,
    )
    generate_review_pool(
        con=con,
        scored_dir_or_files=s_v2,
        output_path=p_v2,
        threshold_weight=0.0,
        pool_size=500,
        boundary_width=6.0,
        seed=42,
    )
    meta = pq.read_metadata(p_v1)
    assert meta.num_rows == 200
    assert "pair_id" in meta.schema.names
    flips, flip_rate = compute_pool_flip_rate(con=con, pool_prev_path=p_v1, pool_curr_path=p_v2, threshold_weight=0.0)
    assert flips > 0
    assert 0.0 < flip_rate < 1.0

    pool_pq = tmp_path / "pool_sample.parquet"
    con.execute(
        f"COPY (SELECT CAST(i AS VARCHAR) AS unique_id_l, CAST(i + 500 AS VARCHAR) AS unique_id_r, 'src_a' AS source_dataset_l, 'src_a' AS source_dataset_r, "
        f"CASE WHEN i <= 20 THEN CAST((i - 10) * 0.15 AS DOUBLE) ELSE CAST(4.0 + (i % 5) AS DOUBLE) END AS match_weight FROM range(1, 61) t(i)) TO '{pool_pq.as_posix()}' (FORMAT PARQUET)"
    )
    b1 = sample_review_batch_cte(
        con=con, pool_table_or_path=pool_pq, batch_size=10, threshold_weight=0.0, seed=42, suspicious_uids=["55", "56"]
    )
    b2 = sample_review_batch_cte(
        con=con, pool_table_or_path=pool_pq, batch_size=10, threshold_weight=0.0, seed=42, suspicious_uids=["55", "56"]
    )
    strata = [r["stratum"] for r in b1]
    assert len(b1) == 10
    assert [r["unique_id"] for r in b1] == [r["unique_id"] for r in b2]
    assert (strata.count("uncertain"), strata.count("stratified"), strata.count("suspicious")) == (7, 2, 1)
    seen = [r["unique_id"] for r in b1[:3]]
    b_unseen = sample_review_batch_cte(
        con=con, pool_table_or_path=pool_pq, batch_size=10, threshold_weight=0.0, seed=42, seen_uids=seen
    )
    assert {r["unique_id"] for r in b_unseen}.isdisjoint(set(seen))

    scored_pq = tmp_path / "sc.parquet"
    cand_pq = tmp_path / "round_r1_candidates.parquet"
    con.execute(
        f"COPY (SELECT '1' AS unique_id_l, CAST(i AS VARCHAR) AS unique_id_r, CAST(10.0 - i * 0.2 AS DOUBLE) AS match_weight, 0.9 AS match_probability FROM range(2, 80) t(i)) TO '{scored_pq.as_posix()}' (FORMAT PARQUET)"
    )
    out = materialize_round_candidates(
        con=con, scored_dir_or_table=scored_pq, sampled_uids=["1"], output_path=cand_pq, min_weight=-4.0, top_k=50
    )
    assert pq.read_metadata(out).num_rows == 50
    top10_weights = [
        float(r[0])
        for r in con.execute(
            f"SELECT match_weight FROM read_parquet('{out.as_posix()}') WHERE match_weight >= 5.0 ORDER BY match_weight DESC LIMIT 10"
        ).fetchall()
    ]
    assert len(top10_weights) == 10
    assert top10_weights == sorted(top10_weights, reverse=True)


def test_chained_em_predict_cluster_review_and_retrain_flow(trained_people_store: ProjectStore) -> None:
    store = trained_people_store
    scon = store.get_duckdb_connection()
    run_job_sync(
        store, "score_full", {"mode": "full", "model_version": "v1", "num_chunks": 1}, run_predict_job, job_id="j_full"
    )
    run_job_sync(
        store, "score_pool", {"mode": "pool", "model_version": "v1", "pool_size": 100}, run_predict_job, job_id="j_pool"
    )
    scored = list(store.project_dir.glob("pairs/**/scored/**/scored_*.parquet"))
    assert len(scored) >= 1
    assert len(list(store.project_dir.glob("pairs/**/pool/review_pool_*.parquet"))) >= 1
    scon.execute(f"CREATE VIEW sp_v1 AS SELECT * FROM read_parquet('{scored[0].as_posix()}')")
    csum = cluster_predictions(
        con=scon,
        scored_table="sp_v1",
        threshold_match_weight=-5.0,
        output_table="c_out",
        input_tables=["norm_people_records"],
    )
    assert csum.total_records == 8
    assert csum.multi_record_clusters >= 1
    assert csum.singletons >= 2

    with store.get_sqlite_session() as sess:
        sess.add(LabelSet(id="ls_r1", name="R1", kind="human"))
        sess.add(
            ReviewRound(
                id="rr_int_1",
                label_set_id="ls_r1",
                model_in_version="v1",
                status="ready_to_retrain",
                record_ids_json=["1:2"],
            )
        )
        sess.flush()
        sess.add_all(
            [
                Label(
                    id=f"l_{i}",
                    label_set_id="ls_r1",
                    round_id="rr_int_1",
                    uid_l=u1,
                    src_l="people_records",
                    uid_r=u2,
                    src_r="people_records",
                    clerical_match_score=sc,
                    reviewer="user",
                    queue_source="active_learning",
                )
                for i, (u1, u2, sc) in enumerate([("1", "2", 1.0), ("3", "4", 1.0), ("1", "7", 0.0)])
            ]
        )
        sess.commit()
    run_job_sync(
        store,
        "train_retrain_round",
        {"kind": "retrain_round", "label_set_id": "ls_r1", "round_id": "rr_int_1", "applied": True},
        run_retrain_round_job,
        job_id="j_rt",
    )
    assert (store.project_dir / "project.sqlite.bak").is_file()
    pool_v2_files = list(store.project_dir.glob("pairs/**/pool/review_pool_v2.parquet"))
    assert len(pool_v2_files) == 1
    from fused_engine.predict.pool import read_pool_link_type

    pool_v2_meta = read_pool_link_type(pool_v2_files[0])
    assert pool_v2_meta is not None
    assert pool_v2_meta[0] == "dedupe_only"
    assert not pool_v2_files[0].with_suffix(".link_type").exists()
    with store.get_sqlite_session() as sess:
        v2 = sess.scalar(select(ModelVersion).where(ModelVersion.version == "v2"))
        assert v2 is not None
        assert (v2.kind, v2.parent_version, v2.label_count, v2.applied) == ("labels", "v1", 3, True)
        rolled = rollback_model_version(sess, store, target_version="v1")
        all_versions = list(sess.scalars(select(ModelVersion)).all())
        assert rolled.version == "v1"
        assert len(all_versions) == 2


@pytest.mark.asyncio
async def test_api_sql_auth_ticket_review_and_retrain_guards(
    client: AsyncClient, temp_project_store: ProjectStore, clean_env_token: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    del clean_env_token
    for sql in (
        "SELECT 1; SELECT 2",
        "SELECT 1; DROP TABLE x",
        "TRUNCATE x",
        "SET memory_limit='2GB'",
        "PRAGMA database_list",
        "VALUES (1, 2)",
        "VACUUM",
    ):
        assert (
            await client.post("/api/v1/queries/execute", json={"sql": sql, "limit": 10, "offset": 0})
        ).status_code == status.HTTP_403_FORBIDDEN
    ok = await client.post("/api/v1/queries/execute", json={"sql": "SELECT 42 AS num;  ", "limit": 10, "offset": 0})
    assert ok.status_code == 200
    assert ok.json()["rows"][0]["num"] == 42

    for bad in ("source;DROP TABLE x", "source--comment", "source$special"):
        assert (await client.get(f"/api/v1/sources/{bad}/preview")).status_code == 400
    for payload in (
        {"kind": "retrain_round"},
        {"kind": "retrain_round", "label_set_id": ""},
        {"kind": "retrain_round", "label_set_id": "missing_999"},
    ):
        assert (await client.post("/api/v1/training/run", json=payload)).status_code == 400

    monkeypatch.setenv("FUSED_TOKEN", "m4-test-secret-token-2026")
    auth_hdr = {"Authorization": "Bearer m4-test-secret-token-2026"}
    assert (
        await client.get("/api/v1/system/info", headers=Headers([(b"authorization", b"Bearer token-\xe9\xf1")]))
    ).status_code == 401
    rt = await client.get("/api/v1/review/tool-ticket?record_id=rec_42", headers=auth_hdr)
    tid = rt.json()["ticket_id"]
    r_html = await client.get(f"/api/v1/review/tool/{tid}")
    assert r_html.status_code == 200
    assert "FUSE Labelling Tool" in r_html.text
    assert (await client.get(f"/api/v1/review/tool/{tid}")).status_code == 401
    monkeypatch.setenv("FUSED_TOKEN", "pytest-default-fused-token")

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE api_people (unique_id INT, first_name VARCHAR, surname VARCHAR, dob VARCHAR, cluster INT); "
        "INSERT INTO api_people VALUES (1,'John','Smith','1980-01-01',10),(2,'Jon','Smith','1980-01-01',10),(3,'Jane','Doe','1990-05-15',20),(4,'Jane','Doe','1990-05-15',20); "
        "CREATE TABLE review_pool (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO review_pool VALUES ('api_people','1','api_people','2',2.5),('api_people','3','api_people','4',1.8)"
    )
    comps = default_people_comparisons()
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "api_people"}],
            "link_mode": "dedupe_only",
            "blocking": ["l.surname = r.surname"],
            "comparisons": comps,
        }
    )
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version="v0001",
                kind="em",
                applied=True,
                threshold_weight=0.0,
                settings_json={
                    "link_type": "dedupe_only",
                    "blocking_rules_to_generate_predictions": ["l.surname = r.surname"],
                    "comparisons": comps,
                },
            )
        )
        sess.commit()

    r_ls = await client.post("/api/v1/review/label-sets", json={"name": "Sim", "kind": "simulation"})
    assert r_ls.status_code == status.HTTP_201_CREATED
    ls_id = r_ls.json()["id"]
    r_rr = await client.post("/api/v1/review/rounds", json={"label_set_id": ls_id, "sample_size": 2})
    assert r_rr.status_code == 200
    assert r_rr.json()["id"]
    for u1, u2, sc in (("1", "2", 1.0), ("1", "3", 0.0)):
        assert (
            await client.post(
                "/api/v1/review/labels",
                json={
                    "label_set_id": ls_id,
                    "uid_l": u1,
                    "src_l": "api_people",
                    "uid_r": u2,
                    "src_r": "api_people",
                    "clerical_match_score": sc,
                },
            )
        ).status_code in (200, 201)
    r_rt = await client.post("/api/v1/training/run", json={"kind": "retrain_round", "label_set_id": ls_id})
    assert r_rt.status_code == status.HTTP_202_ACCEPTED
    await wait_for_job_async(temp_project_store, r_rt.json()["job_id"])
    r_m = await client.get("/api/v1/training/models")
    assert r_m.status_code == 200
    assert len(r_m.json()["rows"]) >= 1
    assert (temp_project_store.project_dir / "project.sqlite.bak").is_file()


@pytest.mark.asyncio
async def test_blocking_suggestions_truth_leak_schema_mismatch_and_skew_cache(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_alpha (__row BIGINT, rec_id VARCHAR, __raw_rec_id VARCHAR, __internal_tag VARCHAR, custom_uid VARCHAR, custom_truth VARCHAR, a_only VARCHAR, surname VARCHAR, city VARCHAR); "
        "INSERT INTO src_alpha SELECT i, 'c' || (i % 3), 'r' || (i % 3), 'x', 'u' || i, 't' || (i % 2), 'a', CASE WHEN i < 20 THEN 'Smith' ELSE 'Doe' END, 'London' FROM range(30) t(i); "
        "CREATE TABLE src_beta (__row BIGINT, rec_id VARCHAR, b_only VARCHAR, city VARCHAR, surname VARCHAR); "
        "INSERT INTO src_beta SELECT i, 'c' || (i % 3), 'b', 'London', CASE WHEN i < 15 THEN 'Smith' ELSE 'Jones' END FROM range(30) t(i);"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "link_and_dedupe",
            "truth_col": "custom_truth",
            "sources": [{"name": "alpha", "unique_id_col": "custom_uid"}, {"name": "beta"}],
        }
    )
    sug_resp = await client.get("/api/v1/blocking/suggestions")
    assert sug_resp.status_code == 200
    sugs = sug_resp.json()
    assert sugs
    sqls = " ".join(s["rule_sql"] for s in sugs)
    for forbidden in ("rec_id", "__raw_rec_id", "__internal_tag", "custom_uid", "custom_truth", "a_only", "b_only"):
        assert forbidden not in sqls
    assert "surname" in sqls
    assert "city" in sqls

    temp_project_store.write_config(
        {**temp_project_store.read_config(), "link_mode": "dedupe_only", "sources": [{"name": "alpha"}]}
    )
    req_body = {"rules": [{"id": "r_sn", "rule_sql": "l.surname = r.surname"}]}
    with patch.object(blocking_router, "_SKEW_SAMPLE_LIMIT", 15):
        first = await client.post("/api/v1/blocking/analyse", json=req_body)
    assert first.status_code == 200
    assert first.json()["results"][0]["skew_estimate"] > 0.0
    with temp_project_store.get_sqlite_session() as sess:
        cached_rows = list(sess.scalars(select(BlockingCache)).all())
        assert cached_rows
        assert any(
            isinstance(r.largest_block_json, dict) and "skew_estimate" in r.largest_block_json for r in cached_rows
        )

    with patch.object(blocking_router, "detect_block_skew", side_effect=AssertionError("skew cache miss")):
        second = await client.post("/api/v1/blocking/analyse", json=req_body)
    assert second.status_code == 200
    assert second.json()["results"][0]["skew_estimate"] == first.json()["results"][0]["skew_estimate"]

    dis_res = await client.post(
        "/api/v1/blocking/analyse", json={"rules": [{"id": "r_city", "rule_sql": "l.city = r.city", "enabled": False}]}
    )
    assert dis_res.status_code == 200
    assert dis_res.json()["results"][0]["pair_count"] == 0
    assert dis_res.json()["results"][0]["skew_estimate"] == 0.0

    en_res = await client.post(
        "/api/v1/blocking/analyse", json={"rules": [{"id": "r_city", "rule_sql": "l.city = r.city", "enabled": True}]}
    )
    assert en_res.status_code == 200
    assert en_res.json()["results"][0]["pair_count"] > 0
    assert en_res.json()["results"][0]["skew_estimate"] > 0.0


@pytest.mark.asyncio
async def test_charts_tf_multi_comparison_no_splink_leak_and_409(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_tf_people (unique_id INT, dob VARCHAR, surname VARCHAR); INSERT INTO src_tf_people VALUES (1,'1980-01-01','Smith'),(2,'1981-02-02','Smith'),(3,'1982-03-03','Jones'),(4,'1983-04-04','Brown')"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "tf_people"}], "link_mode": "dedupe_only"}
    )
    no_tf_comps = [cast("dict[str, Any]", cast("Any", cl.ExactMatch("dob").get_comparison("duckdb")).as_dict())]
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version="v1",
                kind="em",
                applied=True,
                settings_json={
                    "link_type": "dedupe_only",
                    "comparisons": no_tf_comps,
                    "blocking_rules_to_generate_predictions": ["l.dob = r.dob"],
                },
            )
        )
        sess.commit()
    r_409 = await client.get("/api/v1/charts/tf_adjustment", params={"model_version": "v1"})
    assert r_409.status_code == 409
    assert r_409.json()["code"] == "NO_TF_COMPARISONS"

    tf_comp = cast(
        "dict[str, Any]",
        cast(
            "Any", cl.ExactMatch("surname").configure(term_frequency_adjustments=True).get_comparison("duckdb")
        ).as_dict(),
    )
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version="v2",
                kind="em",
                applied=True,
                settings_json={
                    "link_type": "dedupe_only",
                    "comparisons": [no_tf_comps[0], tf_comp],
                    "blocking_rules_to_generate_predictions": ["l.surname = r.surname"],
                },
            )
        )
        sess.commit()
    r_ok = await client.get("/api/v1/charts/tf_adjustment", params={"model_version": "v2"})
    assert r_ok.status_code == 200
    assert isinstance(r_ok.json()["spec"], dict)
    leaked = con.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '\\_\\_splink\\_\\_%' ESCAPE '\\'"
    ).fetchall()
    assert leaked == []


@pytest.mark.asyncio
async def test_dashboard_hash_join_dedup_and_truth_explosion_422(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l INT, unique_id_r INT, source_dataset_l VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES (1,2,'src_a','src_a',4.0),(2,1,'src_a','src_a',4.0);"
        "CREATE TABLE exp_truth (unique_id INT, first_name VARCHAR, cluster VARCHAR); "
        "INSERT INTO exp_truth VALUES (1,'A','c1'),(2,'B','c1'),(3,'C','c1'),(4,'D','c1'),(5,'E','c1');"
    )
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(LabelSet(id="ls_hj", name="HJ", kind="human"))
        sess.flush()
        sess.add_all(
            [
                Label(
                    id="hl_1",
                    label_set_id="ls_hj",
                    uid_l="1",
                    src_l="src_a",
                    uid_r="2",
                    src_r="src_a",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="human",
                ),
                Label(
                    id="hl_2",
                    label_set_id="ls_hj",
                    uid_l="9",
                    src_l="src_a",
                    uid_r="10",
                    src_r="src_a",
                    clerical_match_score=0.0,
                    reviewer="u",
                    queue_source="human",
                ),
            ]
        )
        sess.commit()
        with sqlite_labels_predictions_sql(con, sess, label_set_id="ls_hj") as sql:
            assert sql is not None
            plan = str(con.execute(f"EXPLAIN {sql}").fetchall()[0][1])
            assert "HASH_JOIN" in plan
            assert "BLOCKWISE_NL_JOIN" not in plan
            rows = sorted(con.execute(sql).fetchall(), key=lambda r: r[0])
            assert rows == [(0.0, False, -999.0), (1.0, True, 4.0)]

    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "exp_truth"}], "link_mode": "dedupe_only"}
    )
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version="v1", kind="em", applied=True, threshold_weight=0.0, settings_json={"link_type": "dedupe_only"}
            )
        )
        sess.add(LabelSet(id="ls_exp", name="Exp", kind="simulation"))
        sess.commit()
    boom = ValueError("TRUTH_CLUSTER_EXPLOSION: exceeds 50M pair cap")
    with (
        patch.object(dashboard_router, "verify_truth_cluster_cardinality", side_effect=boom),
        patch.object(review_router, "verify_truth_cluster_cardinality", side_effect=boom),
    ):
        r_kpi = await client.get("/api/v1/dashboard/kpis")
        assert r_kpi.status_code == 422
        assert r_kpi.json()["code"] == "TRUTH_CLUSTER_EXPLOSION"
        r_err = await client.get("/api/v1/dashboard/errors")
        assert r_err.status_code == 422
        assert r_err.json()["code"] == "TRUTH_CLUSTER_EXPLOSION"
        with temp_project_store.get_sqlite_session() as sess:
            sess.add(ReviewRound(id="rr_exp", label_set_id="ls_exp", model_in_version="v1", record_ids_json=["1:2"]))
            sess.commit()
        r_auto = await client.post("/api/v1/review/rounds/rr_exp/auto-label")
        assert r_auto.status_code == 422
        assert r_auto.json()["code"] == "TRUTH_CLUSTER_EXPLOSION"


@pytest.mark.asyncio
async def test_review_round_guards_seen_uids_seed_mix_and_csv_charset_import(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    r_ls = await client.post("/api/v1/review/label-sets", json={"name": "R2", "kind": "human"})
    assert r_ls.status_code == 201
    ls_id = r_ls.json()["id"]

    r_no_model = await client.post("/api/v1/review/rounds", json={"label_set_id": ls_id, "sample_size": 2})
    assert r_no_model.status_code == 409
    assert r_no_model.json()["code"] == "NO_TRAINED_MODEL"

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE review_pool (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO review_pool VALUES ('1','2',0.1),('3','4',0.2);"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "people_src"}],
            "link_mode": "dedupe_only",
            "seed": 77,
        }
    )
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version="v1", kind="em", applied=False, threshold_weight=0.0, settings_json={"link_type": "dedupe_only"}
            )
        )
        sess.add(
            Label(
                id="lbl_seen_1",
                label_set_id=ls_id,
                uid_l="1",
                src_l="people_src",
                uid_r="2",
                src_r="people_src",
                clerical_match_score=1.0,
                reviewer="u",
                queue_source="human",
            )
        )
        sess.commit()

    captured: dict[str, Any] = {}
    orig_sampler = sample_review_batch_cte

    def _spy_sampler(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        captured.update(kwargs)
        return orig_sampler(*args, **kwargs)

    with patch.object(review_router, "sample_review_batch_cte", side_effect=_spy_sampler):
        r_rr = await client.post(
            "/api/v1/review/rounds",
            json={
                "label_set_id": ls_id,
                "sample_size": 1,
                "mix_uncertain": 0.5,
                "mix_random": 0.3,
                "mix_suspicious": 0.2,
            },
        )
    assert r_rr.status_code == 200
    assert r_rr.json()["model_in_version"] == "v1"
    assert r_rr.json()["record_ids"] == ["3:4"]
    assert captured["seed"] == 77
    assert (captured["mix_uncertain"], captured["mix_random"], captured["mix_suspicious"]) == (0.5, 0.3, 0.2)

    for fname, enc, bom in (("labels_cp1252.csv", "cp1252", b""), ("labels_utf16.csv", "utf-16le", b"\xff\xfe")):
        csv_p = tmp_path / fname
        csv_p.write_bytes(
            bom + "unique_id_l,unique_id_r,clerical_match_score,note\n10,20,1.0,Café\n30,40,0.0,Naïve\n".encode(enc)
        )
        imp = await client.post(
            "/api/v1/review/labels/import", json={"file_path": str(csv_p), "label_set_name": f"imp_{enc}"}
        )
        assert imp.status_code == 200
        imp_body = imp.json()
        assert imp_body["imported_count"] == 2
        assert imp_body["positive_count"] == 1
        assert imp_body["negative_count"] == 1
