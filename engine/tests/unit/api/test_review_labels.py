"""Unit tests for Review Labels endpoints and guards (/api/v1/review/labels/*, import, auto-label, retrain)."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import duckdb
import pytest
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm.attributes import get_history

from fused_engine.api.routers.dashboard import sqlite_labels_predictions_sql
from fused_engine.api.routers.outputs import submit_incremental_match
from fused_engine.api.routers.projects import update_project_settings
from fused_engine.api.routers.review import auto_label_round, create_review_round
from fused_engine.jobs.context import JobContext
from fused_engine.schemas import IncrementalMatchRequest, ProjectSettings, ReviewRoundCreateRequest
from fused_engine.storage.models import Job, Label, LabelSet, ModelVersion, ReviewRound

if TYPE_CHECKING:
    from pathlib import Path

    from httpx import AsyncClient
    from sqlalchemy.orm import Session

    from fused_engine.storage.store import ProjectStore


def _exec_inc_job(ctx: JobContext, store: ProjectStore, req: IncrementalMatchRequest) -> None:
    captured: list[Any] = []

    def fake_submit(store: Any, kind: Any, params: Any, runner: Any) -> str:
        captured.append(runner)
        return "j_inc_mock"

    with patch("fused_engine.api.routers.outputs_export.job_manager.submit_job", side_effect=fake_submit):
        submit_incremental_match(req, store=store)
    if captured:
        captured[0](ctx)


def test_sqlite_labels_predictions_sql_null_source_with_named_labels(temp_project_store: ProjectStore) -> None:
    """Verify sqlite_labels_predictions_sql retains named label rows when scored_pairs has NULL source_dataset_l/r."""
    from fused_engine.storage.models import Label

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES (NULL, '1', NULL, '2', 3.5)"
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_null_src", name="NullSrc", kind="human"))
        s.flush()
        s.add(
            Label(
                label_set_id="ls_null_src",
                uid_l="1",
                src_l="src_a",
                uid_r="2",
                src_r="src_b",
                clerical_match_score=1.0,
                reviewer="human",
                queue_source="uncertain",
            )
        )
        s.commit()

    with (
        temp_project_store.get_sqlite_session() as s,
        sqlite_labels_predictions_sql(con, s, label_set_id="ls_null_src") as sql,
    ):
        assert sql is not None
        rows = con.execute(sql).fetchall()
    assert rows == [(1.0, True, 3.5)]


def test_auto_label_no_cross_source_uid_fallback_and_ci_source(temp_project_store: ProjectStore) -> None:
    """Verify auto_label_round never falls back to cross-source truth_by_uid, skips null truth IDs, and matches source variants case-insensitively."""
    from fused_engine.storage.models import Label

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_a (unique_id VARCHAR, first_name VARCHAR, cluster VARCHAR); INSERT INTO src_a VALUES ('10', 'AdaA', 'c1'), ('20', 'BobA', 'c1'), ('30', 'NullA', NULL), ('40', 'PhA', 'unknown')"
    )
    con.execute("CREATE TABLE src_b (unique_id VARCHAR, first_name VARCHAR); INSERT INTO src_b VALUES ('10', 'WrongB')")
    con.execute(
        "CREATE TABLE src_c (unique_id VARCHAR, first_name VARCHAR, cluster VARCHAR); INSERT INTO src_c VALUES ('10', 'DiffC', 'c2')"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "link_and_dedupe",
            "sources": [{"name": "a", "truth_col": "cluster"}, {"name": "b"}, {"name": "c", "truth_col": "cluster"}],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_nofb", name="NoFallback", kind="simulation"))
        s.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash="h_nofb",
                applied=True,
                threshold_weight=0.0,
                settings_json={"link_type": "link_and_dedupe"},
            )
        )
        s.add(
            ReviewRound(
                id="rr_nofb",
                label_set_id="ls_nofb",
                model_in_version="v0001",
                status="in_progress",
                record_ids_json=[
                    "SRC_A:10:SRC_B:10",
                    "SRC_A:10:SRC_C:10",
                    "SRC_A:10:a:20",
                    "SRC_A:10:a:30",
                    "SRC_A:10:a:40",
                ],
            )
        )
        s.commit()

    resp = auto_label_round("rr_nofb", store=temp_project_store)
    assert resp.status == "ready_to_retrain"
    with temp_project_store.get_sqlite_session() as s:
        scores = {
            (lbl.src_l, lbl.uid_l, lbl.src_r, lbl.uid_r): lbl.clerical_match_score
            for lbl in s.query(Label).filter(Label.round_id == "rr_nofb").all()
        }
    assert ("SRC_A", "10", "SRC_B", "10") not in scores
    assert ("SRC_A", "10", "a", "30") not in scores
    assert ("SRC_A", "10", "a", "40") not in scores
    assert scores[("SRC_A", "10", "SRC_C", "10")] == 0.0
    assert scores[("SRC_A", "10", "a", "20")] == 1.0


@pytest.mark.asyncio
async def test_settings_chart_invalidation_and_review_self_pairs_cursor_retrain(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify settings chart cache invalidation, canonical self-pair guards in submit/import, cursor @with_db_retry, and retrain backup + job."""

    with patch("fused_engine.api.routers.projects_crud.invalidate_cache_sync") as mock_inv:
        update_project_settings(ProjectSettings(seed=99), store=temp_project_store)
        mock_inv.assert_called_with("charts")

    with temp_project_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_sp", name="SP", kind="human"))
        s.add(ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, applied=True))
        s.add(
            ReviewRound(
                id="rr_cur",
                label_set_id="ls_sp",
                model_in_version="v0001",
                status="in_progress",
                record_ids_json=["1:2"],
            )
        )
        s.commit()

    r_self = await client.post(
        "/api/v1/review/labels",
        json={
            "label_set_id": "ls_sp",
            "uid_l": "7",
            "src_l": "src_x",
            "uid_r": "7",
            "src_r": "NORM_X",
            "clerical_match_score": 1.0,
        },
    )
    assert r_self.status_code == 400
    r_cross = await client.post(
        "/api/v1/review/labels",
        json={
            "label_set_id": "ls_sp",
            "uid_l": "7",
            "src_l": "src_a",
            "uid_r": "7",
            "src_r": "src_b",
            "clerical_match_score": 1.0,
        },
    )
    assert r_cross.status_code == 200

    imp_csv = tmp_path / "self_and_blank.csv"
    imp_csv.write_text(
        "unique_id_l,src_l,unique_id_r,src_r,clerical_match_score\n   ,src_a,2,src_a,1.0\n5,src_a,5,NORM_A,1.0\n5,src_a,5,src_b,1.0\n1,src_a,2,src_a,0.0\n1,src_a,2,NORM_B,1.0\n2,B,1,a,1.0\n",
        encoding="utf-8",
    )
    r_imp = await client.post(
        "/api/v1/review/labels/import", json={"file_path": str(imp_csv), "src_l_col": "src_l", "src_r_col": "src_r"}
    )
    assert r_imp.status_code == 200
    assert (r_imp.json()["imported_count"], r_imp.json()["skipped_count"]) == (3, 3)

    conflict_src_csv = tmp_path / "conflict_canon_src.csv"
    conflict_src_csv.write_text(
        "unique_id_l,src_l,unique_id_r,src_r,clerical_match_score\n1,src_a,2,b,1.0\n1,a,2,NORM_B,0.0\n",
        encoding="utf-8",
    )
    r_conf_src = await client.post(
        "/api/v1/review/labels/import",
        json={"file_path": str(conflict_src_csv), "src_l_col": "src_l", "src_r_col": "src_r"},
    )
    assert r_conf_src.status_code == 422

    assert (await client.put("/api/v1/review/rounds/missing_rr/cursor", json={"current_index": 1})).status_code == 404
    orig_get_session = temp_project_store.get_sqlite_session
    calls = 0

    def _flaky_session() -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OperationalError("UPDATE review_rounds", {}, Exception("database is locked"))
        return orig_get_session()

    with (
        patch.object(temp_project_store, "get_sqlite_session", side_effect=_flaky_session),
        patch("fused_engine.storage.database.time.sleep", lambda _s: None),
    ):
        r_cur = await client.put(
            "/api/v1/review/rounds/rr_cur/cursor", json={"current_index": 1, "status": "completed"}
        )
    assert r_cur.status_code == 200
    assert r_cur.json()["current_index"] == 1
    assert r_cur.json()["status"] == "completed"
    assert calls == 2

    assert (await client.post("/api/v1/review/rounds/missing_rr/retrain")).status_code == 404
    calls = 0
    with (
        patch.object(temp_project_store, "get_sqlite_session", side_effect=_flaky_session),
        patch("fused_engine.storage.database.time.sleep", lambda _s: None),
        patch.object(temp_project_store, "backup_sqlite") as spy_bak,
        patch("fused_engine.api.routers.review.job_manager.submit_job", return_value="job_ret_1") as mock_ret,
    ):
        r_ret = await client.post("/api/v1/review/rounds/rr_cur/retrain")
        assert r_ret.status_code == 202
        assert r_ret.json()["job_id"] == "job_ret_1"
        assert calls == 2
        spy_bak.assert_called_once()
        assert mock_ret.call_args.kwargs["kind"] == "retrain_round"
        assert mock_ret.call_args.kwargs["params"]["round_id"] == "rr_cur"


@pytest.mark.asyncio
async def test_fractional_label_import_null_sources_and_unknown_dashboard_model(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify fractional label scores stay intact, null cfg['sources'] never 500s, and unknown dashboard model_version returns 404."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    frac_pq = tmp_path / "frac_labels.parquet"
    pq.write_table(
        pa.table(
            {
                "unique_id_l": ["1", "3", "5", "7"],
                "unique_id_r": ["2", "4", "6", "8"],
                "clerical_match_score": [0.2, 0.5, 0.0, 1.0],
            }
        ),
        frac_pq,
    )
    bool_pq = tmp_path / "bool_labels.parquet"
    pq.write_table(
        pa.table({"unique_id_l": ["10", "30"], "unique_id_r": ["20", "40"], "clerical_match_score": [True, False]}),
        bool_pq,
    )

    r_frac = await client.post(
        "/api/v1/review/labels/import", json={"file_path": str(frac_pq), "label_set_name": "frac_set"}
    )
    assert r_frac.status_code == 200
    assert (r_frac.json()["imported_count"], r_frac.json()["positive_count"], r_frac.json()["negative_count"]) == (
        4,
        2,
        2,
    )
    with temp_project_store.get_sqlite_session() as sess:
        by_pair = {
            (lbl.uid_l, lbl.uid_r): lbl.clerical_match_score
            for lbl in sess.query(Label).filter(Label.label_set_id == r_frac.json()["label_set_id"]).all()
        }
    assert by_pair[("1", "2")] == pytest.approx(0.2)
    assert by_pair[("3", "4")] == pytest.approx(0.5)
    assert by_pair[("5", "6")] == pytest.approx(0.0)
    assert by_pair[("7", "8")] == pytest.approx(1.0)

    r_bool = await client.post(
        "/api/v1/review/labels/import", json={"file_path": str(bool_pq), "label_set_name": "bool_set"}
    )
    assert r_bool.status_code == 200
    assert (r_bool.json()["positive_count"], r_bool.json()["negative_count"]) == (1, 1)

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE OR REPLACE VIEW src_default AS SELECT 1 AS __row, 'u1' AS unique_id")
    temp_project_store.write_config({**temp_project_store.read_config(), "sources": None})
    assert (await client.get("/api/v1/sources/default/preview")).status_code == 200
    assert (
        await client.put("/api/v1/sources/mapping", json={"source_name": "missing", "mapping": {"a": "b"}})
    ).status_code == 404
    assert (
        await client.put("/api/v1/sources/unique-id", json={"source_name": "missing", "unique_id_col": "id"})
    ).status_code == 404
    assert (
        await client.put("/api/v1/sources/truth-column", json={"source_name": "missing", "truth_col": "cluster"})
    ).status_code == 404

    con.execute(
        "CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c1', 'u1'), ('c1', 'u2')"
    )
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version="v0002", kind="em", blocking_hash="0" * 16, applied=True, threshold_weight=0.0, settings_json={}
            )
        )
        sess.commit()
    assert (await client.get("/api/v1/dashboard/cluster-metrics?model_version=v0002")).json()["total_clusters"] == 0
    for ep in ("/api/v1/dashboard/kpis", "/api/v1/dashboard/cluster-metrics", "/api/v1/dashboard/errors"):
        assert (await client.get(f"{ep}?model_version=v9999")).status_code == 404


def test_round_creation_and_incremental_stats_retry_and_corrupt_parquet(
    temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify create_review_round and _execute_incremental_job retry SQLite locks and surface corrupt Parquet errors."""

    from sqlalchemy.exc import OperationalError
    from sqlalchemy.orm import Session

    from fused_engine.storage.models import LabelSet, ReviewRound

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_inc (unique_id VARCHAR, name VARCHAR); INSERT INTO src_inc VALUES ('1', 'Ada'), ('2', 'Bob')"
    )
    con.execute(
        "CREATE TABLE clusters_v0001 (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters_v0001 VALUES ('c1', '1')"
    )
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); INSERT INTO scored_pairs VALUES ('1', '2', 0.4, 0.57)"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "inc", "unique_id_col": "unique_id"}]}
    )
    with temp_project_store.get_sqlite_session() as sess:
        sess.add_all(
            [
                LabelSet(id="ls_rt", name="RetrySet", kind="human"),
                ModelVersion(
                    version="v0001",
                    kind="em",
                    blocking_hash="0" * 16,
                    applied=True,
                    threshold_weight=0.0,
                    settings_json={},
                ),
                Job(id="j_inc_rt", kind="incremental_match", status="running", params_json={"source_name": "inc"}),
            ]
        )
        sess.commit()

    orig_commit = Session.commit
    rr_commits, job_commits = 0, 0

    def _flaky_commit(session_self: Session) -> None:
        nonlocal rr_commits, job_commits
        if any(isinstance(obj, ReviewRound) for obj in session_self.new):
            rr_commits += 1
            if rr_commits == 1:
                raise OperationalError("INSERT review_rounds", {}, Exception("database is locked"))
        if any(
            isinstance(obj, Job) and obj.id == "j_inc_rt" and get_history(obj, "params_json").has_changes()
            for obj in session_self.dirty
        ):
            job_commits += 1
            if job_commits == 1:
                raise OperationalError("UPDATE jobs", {}, Exception("database is locked"))
        orig_commit(session_self)

    delta_csv = tmp_path / "delta_inc.csv"
    delta_csv.write_text("unique_id,name\n3,Clara\n", encoding="utf-8")
    with (
        patch.object(Session, "commit", _flaky_commit),
        patch("fused_engine.storage.database.time.sleep", lambda _s: None),
    ):
        rr = create_review_round(
            ReviewRoundCreateRequest(label_set_id="ls_rt", sample_size=1), store=temp_project_store
        )
        ctx = JobContext("j_inc_rt", "incremental_match", {}, temp_project_store, threading.Event())
        _exec_inc_job(
            ctx,
            temp_project_store,
            IncrementalMatchRequest(source_name="inc", file_path=str(delta_csv), model_version="v0001"),
        )

    assert rr.record_ids in (["1:2"], ["2:1"])
    assert rr_commits == 2
    assert job_commits == 2
    with temp_project_store.get_sqlite_session() as sess:
        saved_job = sess.get(Job, "j_inc_rt")
        assert saved_job is not None
        assert saved_job.params_json["new_records_ingested"] == 1

    bad_pq = temp_project_store.pairs_dir / "pool" / "pool_v0001.parquet"
    bad_pq.parent.mkdir(parents=True, exist_ok=True)
    bad_pq.write_bytes(b"NOT_A_PARQUET_FILE")
    with pytest.raises(duckdb.Error):
        create_review_round(ReviewRoundCreateRequest(label_set_id="ls_rt", sample_size=1), store=temp_project_store)


@pytest.mark.asyncio
async def test_import_labels_jsonl_json_and_format_errors(client: AsyncClient, tmp_path: Path) -> None:
    """Verify .jsonl/.json label import works end-to-end and empty/corrupt/unsupported files return Problem Details."""

    jsonl_p = tmp_path / "labels.jsonl"
    jsonl_p.write_text(
        '{"unique_id_l":"1","unique_id_r":"2","clerical_match_score":1.0}\n{"unique_id_l":"2","unique_id_r":"1","clerical_match_score":1.0}\n{"unique_id_l":"3","unique_id_r":"4","clerical_match_score":0.0}\n',
        encoding="utf-8",
    )
    r_jsonl = await client.post(
        "/api/v1/review/labels/import", json={"file_path": str(jsonl_p), "label_set_name": "jsonl_set"}
    )
    assert r_jsonl.status_code == 200
    assert (
        r_jsonl.json()["imported_count"],
        r_jsonl.json()["skipped_count"],
        r_jsonl.json()["positive_count"],
        r_jsonl.json()["negative_count"],
    ) == (2, 1, 1, 1)

    json_p = tmp_path / "labels.json"
    json_p.write_text('[{"unique_id_l":"5","unique_id_r":"6","clerical_match_score":1.0}]', encoding="utf-8")
    r_json = await client.post(
        "/api/v1/review/labels/import", json={"file_path": str(json_p), "label_set_name": "json_set"}
    )
    assert r_json.status_code == 200
    assert r_json.json()["imported_count"] == 1

    empty_jsonl = tmp_path / "empty.jsonl"
    empty_jsonl.write_bytes(b"")
    r_empty = await client.post("/api/v1/review/labels/import", json={"file_path": str(empty_jsonl)})
    assert r_empty.status_code == 422
    assert r_empty.json()["code"] == "EMPTY_FILE"

    bad_jsonl = tmp_path / "corrupt.jsonl"
    bad_jsonl.write_text('{"unique_id_l": "1",\n', encoding="utf-8")
    r_corrupt = await client.post("/api/v1/review/labels/import", json={"file_path": str(bad_jsonl)})
    assert r_corrupt.status_code == 422
    assert r_corrupt.json()["code"] == "CORRUPTED_FILE"

    bad_txt = tmp_path / "bad.txt"
    bad_txt.write_text("1,2,1.0\n", encoding="utf-8")
    r_txt = await client.post("/api/v1/review/labels/import", json={"file_path": str(bad_txt)})
    assert r_txt.status_code == 400
    assert r_txt.json()["code"] == "UNSUPPORTED_FORMAT"


@pytest.mark.asyncio
async def test_clusters_context_sqlite_retry(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify _resolve_clusters_context retries SQLite locks instead of falling back to 0.0, and surfaces 500 when locks persist."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE OR REPLACE TABLE clusters_v0001 (cluster_id VARCHAR, unique_id INT); INSERT INTO clusters_v0001 VALUES ('c1', 1), ('c1', 2)"
    )
    con.execute(
        "CREATE OR REPLACE TABLE scored_v0001 (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); INSERT INTO scored_v0001 VALUES (1, 2, 1.0)"
    )
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version="v0001", kind="em", blocking_hash="0" * 16, settings_json={}, threshold_weight=2.5, applied=True
            )
        )
        sess.commit()

    orig_get_session = temp_project_store.get_sqlite_session
    calls = 0

    def _flaky_once() -> Any:
        nonlocal calls
        calls += 1
        if calls in (1, 3):
            raise OperationalError("SELECT model_versions", {}, Exception("database is locked"))
        return orig_get_session()

    with (
        patch.object(temp_project_store, "get_sqlite_session", side_effect=_flaky_once),
        patch("fused_engine.storage.database.time.sleep", lambda _s: None),
    ):
        r_list = await client.get("/api/v1/outputs/clusters", params={"model_version": "v1"})
        assert r_list.status_code == 200
        assert calls == 2
        assert r_list.json()[0]["density"] == pytest.approx(0.0)

        r_det = await client.get("/api/v1/outputs/clusters/c1", params={"model_version": "v1"})
        assert r_det.status_code == 200
        assert calls == 4
        assert r_det.json()["edges"] == []

    with (
        patch.object(
            temp_project_store,
            "get_sqlite_session",
            side_effect=OperationalError("SELECT model_versions", {}, Exception("database is locked")),
        ),
        patch("fused_engine.storage.database.time.sleep", lambda _s: None),
    ):
        r_fail = await client.get("/api/v1/outputs/clusters", params={"model_version": "v1"})
        assert r_fail.status_code == 500
        assert r_fail.json()["code"] == "CLUSTER_QUERY_FAILED"


@pytest.mark.asyncio
async def test_submit_label_blind_lock_no_phantom_model_and_bridge_ticket(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify submit_label avoids phantom ModelVersion, enforces scores_visible=False under blind holdout, and supports bridge queue_source."""
    from fused_engine.storage.models import BridgeResolution, Job

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_main (unique_id VARCHAR, first_name VARCHAR, cluster VARCHAR); "
        "INSERT INTO src_main VALUES ('1', 'AdaMain', 'c1'), ('2', 'BobMain', 'c2'); "
        "CREATE TABLE src_delta (unique_id VARCHAR, first_name VARCHAR); "
        "INSERT INTO src_delta VALUES ('d9', 'AdaDelta'); "
        "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
        "INSERT INTO clusters VALUES ('cl_1', '1'), ('cl_2', '2');"
    )
    comp = {
        "output_column_name": "first_name",
        "comparison_levels": [
            {"sql_condition": '"first_name_l" IS NULL OR "first_name_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"first_name_l" = "first_name_r"', "m_probability": 0.9, "u_probability": 0.1},
            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
        ],
    }
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "main", "truth_col": "cluster"}, {"name": "delta", "incremental_delta": True}],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash="0" * 16,
                settings_json={"link_type": "dedupe_only", "comparisons": [comp]},
                applied=True,
            )
        )
        s.add(Job(id="j_br_rev", kind="incremental_match", status="done"))
        s.add(LabelSet(id="ls_hum", name="HumanSet", kind="human"))
        s.add(LabelSet(id="ls_ho", name="Measuring Dataset (Holdout)", kind="holdout"))
        s.flush()
        s.add(
            ReviewRound(
                id="rr_hum",
                label_set_id="ls_hum",
                model_in_version="v0001",
                status="in_progress",
                record_ids_json=["main:1:main:2"],
            )
        )
        s.add(
            ReviewRound(
                id="rr_ho",
                label_set_id="ls_ho",
                model_in_version="v0001",
                status="in_progress",
                record_ids_json=["main:::1:::main:::2"],
                metrics_delta_json={"kind": "holdout_4band", "pair_band": {"main:::1:::main:::2": 1}},
            )
        )
        s.add(
            BridgeResolution(
                id="br_rev_1",
                incremental_job_id="j_br_rev",
                uid="d9",
                src="delta",
                candidate_cluster_ids_json=["cl_1", "cl_2"],
                status="pending",
            )
        )
        s.commit()

    r_sub = await client.post(
        "/api/v1/review/labels",
        json={
            "label_set_id": "ls_hum",
            "round_id": "rr_hum",
            "uid_l": "1",
            "src_l": "main",
            "uid_r": "2",
            "src_r": "main",
            "clerical_match_score": 1.0,
            "model_version": "v99",
            "scores_visible": True,
        },
    )
    assert r_sub.status_code == 200
    active_mv = temp_project_store.get_active_or_latest_model()
    assert active_mv is not None
    assert active_mv.version == "v0001"

    assert (await client.post("/api/v1/review/tool-ticket", params={"record_id": "1:2"})).status_code in (404, 405)
    assert (await client.post("/api/v1/rounds/rr_hum/auto-label")).status_code in (404, 405)
    assert (
        await client.post(
            "/api/v1/labels",
            json={"label_set_id": "ls_hum", "uid_l": "1", "src_l": "main", "uid_r": "2", "src_r": "main"},
        )
    ).status_code in (404, 405)

    tk_br = (
        await client.get("/api/v1/review/tool-ticket", params={"bridge_id": "br_rev_1", "queue_source": "bridge"})
    ).json()
    pg_br = await client.get(tk_br["url"])
    assert pg_br.status_code == 200
    assert "AdaDelta" in pg_br.text
    assert "AdaMain" in pg_br.text
    r_br_lbl = await client.post(
        "/api/v1/review/labels",
        json={
            "label_set_id": "ls_hum",
            "uid_l": "d9",
            "src_l": "delta",
            "uid_r": "1",
            "src_r": "main",
            "clerical_match_score": 1.0,
            "queue_source": "bridge",
        },
    )
    assert r_br_lbl.status_code == 200

    with temp_project_store.get_sqlite_session() as s:
        saved_lbl = s.get(Label, r_sub.json()["label_id"])
        assert saved_lbl is not None
        assert saved_lbl.model_version is None
        assert saved_lbl.scores_visible is False
        assert s.get(ModelVersion, "v0099") is None
        assert s.get(ModelVersion, "v99") is None


@pytest.mark.asyncio
async def test_import_kind_conflict_is_holdout_and_round_completion_backups(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify ReviewRoundDetailResponse exposes is_holdout, import rejects kind conflicts with 409, and round completion triggers backup_sqlite."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_main (unique_id VARCHAR, first_name VARCHAR, cluster VARCHAR); INSERT INTO src_main VALUES ('1', 'AdaMain', 'c1'), ('2', 'BobMain', 'c2')"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "main", "truth_col": "cluster"}],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, applied=True))
        s.add(LabelSet(id="ls_hum", name="HumanSet", kind="human"))
        s.add(LabelSet(id="ls_ho", name="Measuring Dataset (Holdout)", kind="holdout"))
        s.flush()
        s.add(
            ReviewRound(
                id="rr_hum",
                label_set_id="ls_hum",
                model_in_version="v0001",
                status="in_progress",
                record_ids_json=["main:1:main:2"],
            )
        )
        s.add(
            ReviewRound(
                id="rr_auto",
                label_set_id="ls_hum",
                model_in_version="v0001",
                status="in_progress",
                record_ids_json=["main:1:main:2"],
            )
        )
        s.add(
            ReviewRound(
                id="rr_ho",
                label_set_id="ls_ho",
                model_in_version="v0001",
                status="in_progress",
                record_ids_json=["main:::1:::main:::2"],
                metrics_delta_json={"kind": "holdout_4band", "pair_band": {"main:::1:::main:::2": 1}},
            )
        )
        s.commit()

    rounds_json = {r["id"]: r for r in (await client.get("/api/v1/review/rounds")).json()}
    assert rounds_json["rr_ho"]["is_holdout"] is True
    assert rounds_json["rr_hum"]["is_holdout"] is False

    imp_csv = tmp_path / "imp_collision.csv"
    imp_csv.write_text("unique_id_l,unique_id_r,clerical_match_score\n1,2,1.0\n", encoding="utf-8")
    r_conflict = await client.post(
        "/api/v1/review/labels/import",
        json={"file_path": str(imp_csv), "kind": "imported", "label_set_name": "Measuring Dataset (Holdout)"},
    )
    assert r_conflict.status_code == 409
    assert r_conflict.json()["code"] == "LABEL_SET_KIND_CONFLICT"

    with patch.object(temp_project_store, "backup_sqlite", wraps=temp_project_store.backup_sqlite) as spy_bak:
        assert (
            await client.put("/api/v1/review/rounds/rr_hum/cursor", json={"current_index": 1, "status": "completed"})
        ).status_code == 200
        assert (await client.post("/api/v1/review/rounds/rr_auto/auto-label")).status_code == 200
        ho_csv = tmp_path / "ho_done.csv"
        ho_csv.write_text(
            "source_dataset_l,unique_id_l,source_dataset_r,unique_id_r,clerical_match_score\nmain,1,main,2,1.0\n",
            encoding="utf-8",
        )
        assert (
            await client.post(
                "/api/v1/review/labels/import", json={"file_path": str(ho_csv), "kind": "holdout", "round_id": "rr_ho"}
            )
        ).status_code == 200
        assert spy_bak.call_count == 3


@pytest.mark.asyncio
async def test_import_labels_src_aliases_and_two_source_link_only_default(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify label import recognizes src_l/src_r column aliases and defaults omitted right source to sources[1] in 2-source link_only."""
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "link_mode": "link_only", "sources": [{"name": "crm"}, {"name": "erp"}]}
    )

    alias_csv = tmp_path / "src_alias_labels.csv"
    alias_csv.write_text(
        "src_l,unique_id_l,src_r,unique_id_r,clerical_match_score\nsrc_crm,10,norm_erp,200,1.0\n", encoding="utf-8"
    )
    r_alias = await client.post(
        "/api/v1/review/labels/import", json={"file_path": str(alias_csv), "label_set_name": "alias_set"}
    )
    assert r_alias.status_code == 200
    assert r_alias.json()["imported_count"] == 1

    omitted_csv = tmp_path / "omitted_src_labels.csv"
    omitted_csv.write_text("unique_id_l,unique_id_r,clerical_match_score\n11,201,0.0\n", encoding="utf-8")
    r_omitted = await client.post(
        "/api/v1/review/labels/import", json={"file_path": str(omitted_csv), "label_set_name": "omitted_link_only_set"}
    )
    assert r_omitted.status_code == 200
    assert r_omitted.json()["imported_count"] == 1

    with temp_project_store.get_sqlite_session() as sess:
        alias_rows = [
            (lbl.src_l, lbl.uid_l, lbl.src_r, lbl.uid_r, lbl.clerical_match_score)
            for lbl in sess.query(Label).filter(Label.label_set_id == r_alias.json()["label_set_id"]).all()
        ]
        omitted_rows = [
            (lbl.src_l, lbl.uid_l, lbl.src_r, lbl.uid_r, lbl.clerical_match_score)
            for lbl in sess.query(Label).filter(Label.label_set_id == r_omitted.json()["label_set_id"]).all()
        ]
    assert alias_rows == [("crm", "10", "erp", "200", 1.0)]
    assert omitted_rows == [("crm", "11", "erp", "201", 0.0)]


@pytest.mark.asyncio
async def test_f084_and_f114_stack_c_null_scored_src_holdout_quarantine_and_cross_set_dedup(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify F-084 (NULL source_dataset in scored_pairs matches labeled source) and F-114 (holdout quarantine 409 + cross-set dedup)."""
    from datetime import UTC, datetime, timedelta

    con = temp_project_store.get_duckdb_connection()
    con.execute("DROP TABLE IF EXISTS scored_pairs")
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_probability DOUBLE, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES "
        "('1', NULL, '2', NULL, 0.92, 3.5), "
        "('3', NULL, '4', NULL, 0.08, -3.5), "
        "('5', NULL, '6', NULL, 0.88, 2.8), "
        "('7', NULL, '8', NULL, 0.12, -2.8), "
        "('9', NULL, '10', NULL, 0.75, 1.5), "
        "('99', 'customers', '100', 'customers', 0.99, 6.0)"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "customers", "unique_id_col": "unique_id"}],
        }
    )
    t0 = datetime.now(UTC)
    with temp_project_store.get_sqlite_session() as sess:
        sess.add_all(
            [
                LabelSet(id="ls_hum_f114", name="human", kind="human", created_at=t0),
                LabelSet(id="ls_imp_f114", name="imported", kind="imported", created_at=t0),
                LabelSet(id="ls_ho_f114", name="holdout", kind="holdout", created_at=t0),
            ]
        )
        sess.flush()
        sess.add_all(
            [
                # 4 decided pairs in human set (using 'customers' while scored_pairs has NULL source_dataset -> tests F-084)
                Label(
                    id="l_f1",
                    label_set_id="ls_hum_f114",
                    uid_l="1",
                    src_l="customers",
                    uid_r="2",
                    src_r="customers",
                    clerical_match_score=1.0,
                    reviewer="human",
                    queue_source="manual",
                    created_at=t0,
                ),
                Label(
                    id="l_f2",
                    label_set_id="ls_hum_f114",
                    uid_l="3",
                    src_l="customers",
                    uid_r="4",
                    src_r="customers",
                    clerical_match_score=0.0,
                    reviewer="human",
                    queue_source="manual",
                    created_at=t0 + timedelta(seconds=1),
                ),
                Label(
                    id="l_f3",
                    label_set_id="ls_hum_f114",
                    uid_l="5",
                    src_l="customers",
                    uid_r="6",
                    src_r="customers",
                    clerical_match_score=1.0,
                    reviewer="human",
                    queue_source="manual",
                    created_at=t0 + timedelta(seconds=2),
                ),
                Label(
                    id="l_f4",
                    label_set_id="ls_hum_f114",
                    uid_l="7",
                    src_l="customers",
                    uid_r="8",
                    src_r="customers",
                    clerical_match_score=0.0,
                    reviewer="human",
                    queue_source="manual",
                    created_at=t0 + timedelta(seconds=3),
                ),
                # Duplicate of (1,2) in imported set (swapped + src_ prefix) -> MUST NOT double count
                Label(
                    id="l_dup",
                    label_set_id="ls_imp_f114",
                    uid_l="2",
                    src_l="src_customers",
                    uid_r="1",
                    src_r="norm_customers",
                    clerical_match_score=0.0,
                    reviewer="import",
                    queue_source="imported",
                    created_at=t0 + timedelta(seconds=4),
                ),
                # Pair (9,10) decided in imported, superseded by NULL (unsure) in human -> MUST be excluded
                Label(
                    id="l_imp_9",
                    label_set_id="ls_imp_f114",
                    uid_l="9",
                    src_l="customers",
                    uid_r="10",
                    src_r="customers",
                    clerical_match_score=1.0,
                    reviewer="import",
                    queue_source="imported",
                    created_at=t0,
                ),
                Label(
                    id="l_uns_9",
                    label_set_id="ls_hum_f114",
                    uid_l="9",
                    src_l="customers",
                    uid_r="10",
                    src_r="customers",
                    clerical_match_score=None,
                    reviewer="human",
                    queue_source="manual",
                    created_at=t0 + timedelta(seconds=5),
                ),
                # Holdout pair (99,100) -> MUST NEVER leak into label-noise/calibrate-beta/ltt-thresholds
                Label(
                    id="l_ho_99",
                    label_set_id="ls_ho_f114",
                    uid_l="99",
                    src_l="customers",
                    uid_r="100",
                    src_r="customers",
                    clerical_match_score=1.0,
                    reviewer="human",
                    queue_source="holdout",
                    created_at=t0,
                ),
            ]
        )
        sess.commit()

    # Explicit holdout label_set_id is rejected with 409 across all 3 Stack C endpoints
    r_ho_noise = await client.get("/api/v1/review/label-noise", params={"label_set_id": "ls_ho_f114"})
    r_ho_beta = await client.post("/api/v1/review/calibrate-beta", json={"label_set_id": "ls_ho_f114"})
    r_ho_ltt = await client.post("/api/v1/review/ltt-thresholds", json={"label_set_id": "ls_ho_f114"})
    for resp in (r_ho_noise, r_ho_beta, r_ho_ltt):
        assert resp.status_code == 409
        assert resp.json()["code"] == "HOLDOUT_QUARANTINE_FORBIDDEN"

    # Omitted label_set_id excludes holdout (99,100), deduplicates (1,2) with human winning, drops unsure-overridden (9,10), and matches NULL scored_pairs sources (F-084)
    r_all_noise = await client.get("/api/v1/review/label-noise", params={"folds": 2})
    assert r_all_noise.status_code == 200
    body = r_all_noise.json()
    assert body["total_labeled"] == 4
    returned_pairs = {(it["uid_l"], it["uid_r"]): it["clerical_match_score"] for it in body["items"]}
    assert ("99", "100") not in returned_pairs
    assert ("9", "10") not in returned_pairs
    assert returned_pairs[("1", "2")] == 1.0

    r_beta = await client.post("/api/v1/review/calibrate-beta", json={"exclude_suspected_mislabels": False})
    assert r_beta.status_code == 200
    assert r_beta.json()["sample_count"] == 4

    r_ltt = await client.post("/api/v1/review/ltt-thresholds", json={"use_beta_calibration": False})
    assert r_ltt.status_code == 200
    assert r_ltt.json()["sample_count"] == 4


@pytest.mark.asyncio
async def test_f004_submit_label_and_labels_current_canonicalize_sources(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify F-004: POST /review/labels persists canonical sources and labels_current collapses prefixed/mixed-case duplicates."""
    from datetime import UTC, datetime, timedelta

    from sqlalchemy import text

    # Arrange
    t0 = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    with temp_project_store.get_sqlite_session() as sess:
        sess.add_all(
            [LabelSet(id="ls_f004_api", name="API", kind="human"), LabelSet(id="ls_f004_orm", name="ORM", kind="human")]
        )
        sess.flush()
        sess.add_all(
            [
                Label(
                    id="l_raw_1",
                    label_set_id="ls_f004_orm",
                    uid_l="1",
                    src_l="SRC_A",
                    uid_r="2",
                    src_r="NORM_B",
                    clerical_match_score=1.0,
                    reviewer="h",
                    queue_source="manual",
                    created_at=t0,
                ),
                Label(
                    id="l_raw_2",
                    label_set_id="ls_f004_orm",
                    uid_l="2",
                    src_l="src_b",
                    uid_r="1",
                    src_r="norm_src_A",
                    clerical_match_score=0.0,
                    reviewer="h",
                    queue_source="manual",
                    created_at=t0 + timedelta(seconds=1),
                ),
            ]
        )
        sess.commit()

    # Act
    r1 = await client.post(
        "/api/v1/review/labels",
        json={
            "label_set_id": "ls_f004_api",
            "uid_l": "10",
            "src_l": "SRC_Alpha",
            "uid_r": "20",
            "src_r": "norm_Beta",
            "clerical_match_score": 1.0,
        },
    )
    r2 = await client.post(
        "/api/v1/review/labels",
        json={
            "label_set_id": "ls_f004_api",
            "uid_l": "20",
            "src_l": "BETA",
            "uid_r": "10",
            "src_r": "alpha",
            "clerical_match_score": 0.0,
        },
    )

    # Assert
    assert (r1.status_code, r2.status_code) == (200, 200)
    with temp_project_store.get_sqlite_session() as sess:
        stored_srcs = [(r.src_l, r.src_r) for r in sess.query(Label).filter(Label.label_set_id == "ls_f004_api").all()]
        api_cur = sess.execute(
            text(
                "SELECT src_l, uid_l, src_r, uid_r, clerical_match_score FROM labels_current WHERE label_set_id = 'ls_f004_api'"
            )
        ).all()
        orm_cur = sess.execute(
            text(
                "SELECT src_l, uid_l, src_r, uid_r, clerical_match_score FROM labels_current WHERE label_set_id = 'ls_f004_orm'"
            )
        ).all()
    assert stored_srcs == [("alpha", "beta"), ("alpha", "beta")]
    assert api_cur == [("alpha", "10", "beta", "20", 0.0)]
    assert orm_cur == [("a", "1", "b", "2", 0.0)]


@pytest.mark.asyncio
async def test_f090_certify_ltt_uses_store_update_config_without_clobber(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify F-090: POST /review/ltt-thresholds persists ltt via store.update_config and preserves concurrent config keys."""
    import concurrent.futures

    # Arrange
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE)"
    )
    rows = [(f"{i * 2}", f"{i * 2 + 1}", 8.0 if i < 25 else -8.0, 0.99 if i < 25 else 0.01) for i in range(50)]
    con.executemany("INSERT INTO scored_pairs VALUES ('c', ?, 'c', ?, ?, ?)", rows)
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "c"}], "link_mode": "dedupe_only"}
    )
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(LabelSet(id="ls_ltt_f090", name="LttF090", kind="human"))
        sess.add(ModelVersion(version="v1", kind="em", blocking_hash="0" * 16, applied=True))
        sess.flush()
        sess.add_all(
            [
                Label(
                    id=f"l_f090_{i}",
                    label_set_id="ls_ltt_f090",
                    uid_l=f"{i * 2}",
                    src_l="c",
                    uid_r=f"{i * 2 + 1}",
                    src_r="c",
                    clerical_match_score=1.0 if i < 25 else 0.0,
                    reviewer="h",
                    queue_source="manual",
                )
                for i in range(50)
            ]
        )
        sess.commit()

    orig_update = temp_project_store.update_config
    update_calls = 0

    def _spy_update(mutator: Any) -> Any:
        nonlocal update_calls
        update_calls += 1
        return orig_update(mutator)

    # Act
    with (
        patch.object(temp_project_store, "update_config", side_effect=_spy_update),
        concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool,
    ):
        fut = pool.submit(orig_update, lambda cfg: cfg.update({"concurrent_marker": "kept"}))
        resp = await client.post(
            "/api/v1/review/ltt-thresholds",
            json={
                "label_set_id": "ls_ltt_f090",
                "use_beta_calibration": False,
                "alpha_fdr": 0.25,
                "alpha_fnr": 0.25,
                "delta": 0.25,
            },
        )
        fut.result(timeout=5.0)

    # Assert
    assert resp.status_code == 200
    assert resp.json()["certified"] is True
    assert update_calls >= 1
    cfg_after = temp_project_store.read_config()
    assert cfg_after["concurrent_marker"] == "kept"
    assert cfg_after["ltt"]["enabled"] is True


@pytest.mark.asyncio
async def test_f009_label_csv_import_preserves_gt64bit_and_int_ids_with_canonical_order(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify F-009: CSV label import avoids DOUBLE inference and preserves arbitrary-precision canonical pair ordering."""
    csv_path = tmp_path / "gt64_labels.csv"
    csv_path.write_text(
        "unique_id_l,unique_id_r,source_dataset_l,source_dataset_r,clerical_match_score\n"
        "100000000000000000000,99999999999999999999,input_src_A,NORM_A,1.0\n"
        "99999999999999999999,100000000000000000000,a,a,1.0\n"
        "12345678901234567890,1,a,a,1.0\n"
        "2,3,a,a,0.0\n"
        "1,-12345678901234567890,a,a,1.0\n"
        "-10000000000000000000,-20000000000000000000,a,a,0.0\n"
        "abc,12345678901234567890,a,a,1.0\n",
        encoding="utf-8",
    )

    resp = await client.post(
        "/api/v1/review/labels/import", json={"file_path": str(csv_path), "label_set_name": "gt64_set"}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["imported_count"] == 6
    assert body["skipped_count"] == 1

    with temp_project_store.get_sqlite_session() as sess:
        rows = [
            (r.src_l, r.uid_l, r.src_r, r.uid_r, r.clerical_match_score)
            for r in sess.query(Label).filter(Label.label_set_id == body["label_set_id"]).all()
        ]
    assert set(rows) == {
        ("a", "99999999999999999999", "a", "100000000000000000000", 1.0),
        ("a", "1", "a", "12345678901234567890", 1.0),
        ("a", "2", "a", "3", 0.0),
        ("a", "-12345678901234567890", "a", "1", 1.0),
        ("a", "-20000000000000000000", "a", "-10000000000000000000", 0.0),
        ("a", "12345678901234567890", "a", "abc", 1.0),
    }


@pytest.mark.asyncio
async def test_review_labels_empty_calibration_ltt_guards_and_import_branches(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify empty noise/calibration/LTT 422s, LTT split fallbacks, and label import error/holdout branches."""
    import fused_engine.api.routers.review_labels.calibration as cal_mod
    import fused_engine.api.routers.review_labels.importing as imp_mod

    # Empty noise, calibrate-beta, ltt-thresholds
    r_noise_0 = await client.get("/api/v1/review/label-noise")
    assert r_noise_0.status_code == 200
    assert r_noise_0.json()["total_labeled"] == 0
    assert (await client.post("/api/v1/review/calibrate-beta", json={})).json()["code"] == "INSUFFICIENT_LABELS"
    assert (await client.post("/api/v1/review/ltt-thresholds", json={})).json()["code"] == "INSUFFICIENT_LABELS"

    # Import error branches: positive_only, missing score_col, missing uid_l_col, invalid_ltt_params, orphaned round label_set
    pos_csv = tmp_path / "pos_only.csv"
    pos_csv.write_text("unique_id_l,unique_id_r\n1,2\n", encoding="utf-8")
    assert (
        await client.post("/api/v1/review/labels/import", json={"file_path": str(pos_csv), "positive_only": True})
    ).json()["positive_count"] == 1
    assert (await client.post("/api/v1/review/labels/import", json={"file_path": str(pos_csv)})).json()[
        "code"
    ] == "INVALID_LABEL_SCHEMA"

    no_uid_csv = tmp_path / "no_uid.csv"
    no_uid_csv.write_text("foo,bar\n1,2\n", encoding="utf-8")
    assert (await client.post("/api/v1/review/labels/import", json={"file_path": str(no_uid_csv)})).json()[
        "code"
    ] == "INVALID_LABEL_SCHEMA"

    bad_duck_csv = tmp_path / "bad_duck.csv"
    bad_duck_csv.write_text("unique_id_l,unique_id_r,clerical_match_score\n1,2,1.0\n", encoding="utf-8")
    with patch(
        "fused_engine.api.routers.review_labels._prepare_deduped_import", side_effect=duckdb.BinderException("bad")
    ):
        assert (
            await client.post("/api/v1/review/labels/import", json={"file_path": str(bad_duck_csv)})
        ).status_code == 422

    # Calibration helper branches
    assert cal_mod._scored_src_match_clause(False) == ""
    assert cal_mod._to_prob_and_weight(None, 2.0)[1] == 2.0
    assert cal_mod._apply_saved_beta(None, [0.4])[0] == 0.4
    assert (
        cal_mod._apply_saved_beta(
            ModelVersion(version="v0", kind="em", metrics_json={"beta_calibration": "bad"}), [0.4]
        )[0]
        == 0.4
    )
    assert imp_mod._parse_pair_band_key("a:::1:::b:::2") == ("a", "1", "b", "2")
    assert imp_mod._parse_record_id_to_canon_key("1:2", "a", {"a"}, single_src=True) == (("a", "1"), ("a", "2"))


@pytest.mark.asyncio
async def test_review_labels_calibration_split_importance_weights_and_invalid_ltt(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify calibration split reuse/disjoint/stratified paths, importance weight guards, and invalid LTT params."""
    import fused_engine.api.routers.review_labels as rl_mod
    import fused_engine.api.routers.review_labels.calibration as cal_mod
    from fused_engine.schemas import LttThresholdsRequest

    assert cal_mod._infer_single_label_src({}, []) == "default"
    assert cal_mod._infer_single_label_src(None, [("1", "src_a", "2", "a")]) == "a"
    assert cal_mod._oof_beta_calibrated_probs([0.2, 0.8], [0, 1], max_eta=0.2, weights=None, seed=42)
    assert cal_mod._zone_empirical_stats([0.5], [1], None, 0.2, 0.8) == (0, 1, 0, None, None)
    assert len(rl_mod._fit_beta_compat([0.1, 0.9], [0, 1], max_eta=0.2, weights=[1.0, 1.0])) == 4

    pair_rows = [
        cal_mod._LabeledScoredPair("1", "a", "2", "a", 1.0, 1, 0.9, (0.9,), "ls", None, "uncertain"),
        cal_mod._LabeledScoredPair("3", "a", "4", "a", 0.0, 0, 0.1, (0.1,), "ls", None, "uncertain"),
        cal_mod._LabeledScoredPair("5", "a", "6", "a", 1.0, 1, 0.8, (0.8,), "ls", None, "uncertain"),
        cal_mod._LabeledScoredPair("7", "a", "8", "a", 0.0, 0, 0.2, (0.2,), "ls", None, "uncertain"),
    ]
    assert cal_mod._compute_active_importance_weights(temp_project_store, "v_none", pair_rows) == (None, None)
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR)")
    assert cal_mod._compute_active_importance_weights(temp_project_store, "v_none", pair_rows) == (None, None)
    con.execute(
        "CREATE OR REPLACE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('1','2',2.0,0.9),('3','4',-2.0,0.1)"
    )
    mv_cal = ModelVersion(
        version="v1",
        kind="em",
        applied=True,
        metrics_json={
            "beta_calibration": {"a": 1.0, "b": 0.0, "c": 0.0, "fitted_pair_keys": [r.pair_key for r in pair_rows]}
        },
    )
    req_w_bad = LttThresholdsRequest(weights=[1.0])
    assert len(rl_mod._prepare_ltt_calibration_split(temp_project_store, mv_cal, pair_rows, req_w_bad)[0]) == 4
    req_split = LttThresholdsRequest(use_beta_calibration=True)
    cert_r, _, _, _ = rl_mod._prepare_ltt_calibration_split(temp_project_store, mv_cal, pair_rows, req_split)
    assert 0 < len(cert_r) < 4
    mv_disj = ModelVersion(
        version="v2",
        kind="em",
        applied=False,
        metrics_json={"beta_calibration": {"a": 1.0, "b": 0.0, "c": 0.0, "fitted_pair_keys": [pair_rows[0].pair_key]}},
    )
    disj_r, _, _, _ = rl_mod._prepare_ltt_calibration_split(temp_project_store, mv_disj, pair_rows, req_split)
    assert len(disj_r) == 3
    small_r, _, _, _ = rl_mod._prepare_ltt_calibration_split(temp_project_store, mv_cal, pair_rows[:2], req_split)
    assert len(small_r) == 2

    with temp_project_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_inv_ltt", name="InvLtt", kind="human"))
        s.add(ModelVersion(version="v1_ltt", kind="em", blocking_hash="h", applied=True))
        s.flush()
        s.add_all(
            [
                Label(
                    id="il1",
                    label_set_id="ls_inv_ltt",
                    uid_l="1",
                    src_l="default",
                    uid_r="2",
                    src_r="default",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="manual",
                ),
                Label(
                    id="il2",
                    label_set_id="ls_inv_ltt",
                    uid_l="3",
                    src_l="default",
                    uid_r="4",
                    src_r="default",
                    clerical_match_score=0.0,
                    reviewer="u",
                    queue_source="manual",
                ),
            ]
        )
        s.commit()
    r_bad_ltt = await client.post(
        "/api/v1/review/ltt-thresholds", json={"label_set_id": "ls_inv_ltt", "weights": [1.0]}
    )
    assert r_bad_ltt.status_code == 422
    assert r_bad_ltt.json()["code"] == "INVALID_LTT_PARAMS"
    assert "remediation" in r_bad_ltt.json()


@pytest.mark.asyncio
async def test_submit_label_canonicalization_model_resolution_blind_locks_and_errors(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify submit_label source/uid canonicalization, model resolution, blind-lock guards, and exact 400/404 errors."""
    with temp_project_store.get_sqlite_session() as s:
        s.add_all(
            [
                LabelSet(id="ls_hum_s", name="HumS", kind="human"),
                LabelSet(id="ls_ho_s", name="HoS", kind="holdout"),
                ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, applied=True),
            ]
        )
        s.flush()
        s.add(
            ReviewRound(
                id="rr_hum_ho",
                label_set_id="ls_hum_s",
                model_in_version="v0001",
                status="completed",
                metrics_delta_json={"kind": "holdout_4band"},
            )
        )
        s.commit()

    r_self = await client.post(
        "/api/v1/review/labels",
        json={"label_set_id": "ls_hum_s", "uid_l": "5", "src_l": "src_", "uid_r": "5", "src_r": "NORM_"},
    )
    assert (r_self.status_code, r_self.json()["detail"]) == (400, "Cannot label a record against itself")

    r_no_ls = await client.post(
        "/api/v1/review/labels",
        json={"label_set_id": "missing_ls", "uid_l": "1", "src_l": "a", "uid_r": "2", "src_r": "a"},
    )
    assert (r_no_ls.status_code, r_no_ls.json()["code"]) == (404, "LABEL_SET_NOT_FOUND")
    assert "missing_ls" in r_no_ls.json()["detail"]
    assert r_no_ls.json()["remediation"]

    r_no_rr = await client.post(
        "/api/v1/review/labels",
        json={
            "label_set_id": "ls_hum_s",
            "round_id": "missing_rr",
            "uid_l": "1",
            "src_l": "a",
            "uid_r": "2",
            "src_r": "a",
        },
    )
    assert (r_no_rr.status_code, r_no_rr.json()["code"]) == (404, "ROUND_NOT_FOUND")
    assert "missing_rr" in r_no_rr.json()["detail"]
    assert r_no_rr.json()["remediation"]

    with patch("fused_engine.api.routers.review_labels.invalidate_cache_sync") as spy_inv:
        r_ok = await client.post(
            "/api/v1/review/labels",
            json={
                "label_set_id": "ls_hum_s",
                "uid_l": "10",
                "src_l": "src_",
                "uid_r": "2",
                "src_r": "NORM_",
                "clerical_match_score": 1.0,
                "model_version": "v1",
                "scores_visible": True,
                "reviewer": "alice",
                "queue_source": "uncertain",
                "note": "exact match",
            },
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["status"] == "saved"
        spy_inv.assert_called_with("charts")

    r_swap_src = await client.post(
        "/api/v1/review/labels",
        json={
            "label_set_id": "ls_hum_s",
            "uid_l": "1",
            "src_l": "src_b",
            "uid_r": "2",
            "src_r": "norm_a",
            "clerical_match_score": 0.0,
            "model_version": "   ",
            "scores_visible": False,
        },
    )
    assert r_swap_src.status_code == 200

    r_ho_ls = await client.post(
        "/api/v1/review/labels",
        json={
            "label_set_id": "ls_ho_s",
            "uid_l": "3",
            "src_l": "a",
            "uid_r": "4",
            "src_r": "a",
            "clerical_match_score": 1.0,
            "scores_visible": True,
        },
    )
    r_ho_rr = await client.post(
        "/api/v1/review/labels",
        json={
            "label_set_id": "ls_hum_s",
            "round_id": "rr_hum_ho",
            "uid_l": "5",
            "src_l": "a",
            "uid_r": "6",
            "src_r": "a",
            "clerical_match_score": 0.0,
            "scores_visible": True,
        },
    )
    assert (r_ho_ls.status_code, r_ho_rr.status_code) == (200, 200)

    with temp_project_store.get_sqlite_session() as s:
        l_ok = s.get(Label, r_ok.json()["label_id"])
        l_sw = s.get(Label, r_swap_src.json()["label_id"])
        l_ho1 = s.get(Label, r_ho_ls.json()["label_id"])
        l_ho2 = s.get(Label, r_ho_rr.json()["label_id"])
        assert l_ok is not None
        assert l_sw is not None
        assert l_ho1 is not None
        assert l_ho2 is not None
        assert (l_ok.src_l, l_ok.uid_l, l_ok.src_r, l_ok.uid_r) == ("default", "2", "default", "10")
        assert (l_ok.model_version, l_ok.scores_visible, l_ok.reviewer, l_ok.note) == (
            "v0001",
            True,
            "alice",
            "exact match",
        )
        assert (l_sw.src_l, l_sw.uid_l, l_sw.src_r, l_sw.uid_r, l_sw.model_version, l_sw.scores_visible) == (
            "a",
            "2",
            "b",
            "1",
            None,
            False,
        )
        assert l_ho1.scores_visible is False
        assert l_ho2.scores_visible is False
        assert temp_project_store.get_table_counts().get("labels") == 4


@pytest.mark.asyncio
async def test_import_labels_scores_interrupt_notes_and_large_batch_flush(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify score bounds/synonyms, InterruptException re-raise, 0-row dedup, dedupe_only defaults, and >=10k batch flush."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    for bad_score in ("-0.01", "1.01", "inf"):
        bad_csv = tmp_path / f"bad_{bad_score}.csv"
        bad_csv.write_text(f"unique_id_l,unique_id_r,clerical_match_score\n1,2,{bad_score}\n", encoding="utf-8")
        r_bad = await client.post("/api/v1/review/labels/import", json={"file_path": str(bad_csv)})
        assert (r_bad.status_code, r_bad.json()["code"]) == (422, "INVALID_LABEL_SCORE")
        assert "between 0.0 and 1.0" in r_bad.json()["detail"]
        assert r_bad.json()["remediation"]

    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "src_"}, {"name": "secondary"}],
        }
    )
    syn_csv = tmp_path / "synonyms_notes.csv"
    syn_csv.write_text(
        "unique_id_l,unique_id_r,source_dataset_l,source_dataset_r,clerical_match_score,note\n"
        "1,2, , ,yes,kept note\n"
        "3,4,a,a,non-match,   \n"
        "5,6,a,a,matched,\n"
        "7,8,a,a,neg,neg note\n"
        "9,10,a,a,unsure,skip me\n",
        encoding="utf-8",
    )
    r_syn = await client.post(
        "/api/v1/review/labels/import", json={"file_path": str(syn_csv), "label_set_name": "syn_set"}
    )
    assert r_syn.status_code == 200
    assert (r_syn.json()["imported_count"], r_syn.json()["skipped_count"]) == (4, 1)
    assert (r_syn.json()["positive_count"], r_syn.json()["negative_count"]) == (2, 2)
    with temp_project_store.get_sqlite_session() as s:
        lbls = {
            (r.uid_l, r.uid_r): (r.src_l, r.src_r, r.clerical_match_score, r.note)
            for r in s.query(Label).filter(Label.label_set_id == r_syn.json()["label_set_id"]).all()
        }
        assert lbls[("1", "2")] == ("default", "default", 1.0, "kept note")
        assert lbls[("3", "4")] == ("a", "a", 0.0, "Imported from synonyms_notes.csv")
        assert lbls[("5", "6")] == ("a", "a", 1.0, "Imported from synonyms_notes.csv")
        assert lbls[("7", "8")] == ("a", "a", 0.0, "neg note")

    only_self = tmp_path / "only_self.csv"
    only_self.write_text("unique_id_l,unique_id_r,clerical_match_score\n1,1,1.0\n", encoding="utf-8")
    r_zero = await client.post(
        "/api/v1/review/labels/import", json={"file_path": str(only_self), "label_set_name": "syn_set"}
    )
    assert r_zero.status_code == 200
    assert (r_zero.json()["imported_count"], r_zero.json()["skipped_count"]) == (0, 1)

    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, applied=True))
        s.commit()

    n_rows = 10_005
    big_pq = tmp_path / "big_labels.parquet"
    pq.write_table(
        pa.table(
            {
                "unique_id_l": [str(i) for i in range(n_rows)],
                "unique_id_r": [str(i + n_rows) for i in range(n_rows)],
                "clerical_match_score": [1.0] * n_rows,
            }
        ),
        big_pq,
    )
    with patch.object(temp_project_store, "backup_sqlite") as spy_bak:
        r_big = await client.post(
            "/api/v1/review/labels/import", json={"file_path": str(big_pq), "label_set_name": "big_set"}
        )
        assert r_big.status_code == 200
        assert (r_big.json()["imported_count"], r_big.json()["positive_count"], r_big.json()["negative_count"]) == (
            n_rows,
            n_rows,
            0,
        )
        spy_bak.assert_not_called()

    from fused_engine.api.routers.review import import_labels
    from fused_engine.schemas import LabelImportRequest

    with (
        patch(
            "fused_engine.api.routers.review_labels._prepare_deduped_import", side_effect=duckdb.InterruptException()
        ),
        pytest.raises(duckdb.InterruptException),
    ):
        import_labels(LabelImportRequest(file_path=str(only_self)), store=temp_project_store)


@pytest.mark.asyncio
async def test_import_labels_holdout_targets_alignment_and_round_sync(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify holdout import lookup (skipping aborted rounds, fallback set, Excel alignment, partial/complete sync)."""
    from datetime import UTC, datetime, timedelta

    t0 = datetime(2026, 5, 1, tzinfo=UTC)
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "link_mode": "link_only", "sources": [{"name": "a"}, {"name": "b"}]}
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v1", kind="em", blocking_hash="h", applied=True))
        s.add_all(
            [
                LabelSet(id="ls_ho_active", name="ActiveHoldout", kind="holdout", created_at=t0),
                LabelSet(id="ls_ho_aborted", name="AbortedHoldout", kind="holdout", created_at=t0 + timedelta(days=1)),
            ]
        )
        s.flush()
        s.add_all(
            [
                ReviewRound(
                    id="rr_ho_aborted",
                    label_set_id="ls_ho_aborted",
                    model_in_version="v1",
                    status="aborted",
                    started_at=t0 + timedelta(days=1),
                ),
                ReviewRound(
                    id="rr_ho_live",
                    label_set_id="ls_ho_active",
                    model_in_version="v1",
                    status="in_progress",
                    record_ids_json=["nocolon", "a:::1:::b:::2", "a:::3:::b:::4"],
                    metrics_delta_json={"kind": "holdout_4band", "pair_band": {"bad_key": 1, "a:::1:::b:::2": 1}},
                    started_at=t0,
                ),
            ]
        )
        s.commit()

    part_csv = tmp_path / "ho_partial.csv"
    part_csv.write_text(
        "source_dataset_l,unique_id_l,source_dataset_r,unique_id_r,clerical_match_score\n'src_a,'1,'b,'2,1.0\n",
        encoding="utf-8",
    )
    with patch.object(temp_project_store, "backup_sqlite") as spy_bak:
        r_part = await client.post(
            "/api/v1/review/labels/import",
            json={"file_path": str(part_csv), "kind": "holdout", "label_set_name": "MissingHoldoutName"},
        )
        assert r_part.status_code == 200
        assert r_part.json()["label_set_id"] == "ls_ho_active"
        assert r_part.json()["imported_count"] == 1
        spy_bak.assert_not_called()

    with temp_project_store.get_sqlite_session() as s:
        rr = s.get(ReviewRound, "rr_ho_live")
        assert rr is not None
        assert rr.status == "in_progress"
        assert rr.current_index == 0
        assert (rr.metrics_delta_json or {})["decided_indices"] == [1]
        lbl = s.query(Label).filter(Label.round_id == "rr_ho_live").one()
        assert (lbl.src_l, lbl.uid_l, lbl.src_r, lbl.uid_r, lbl.queue_source, lbl.model_version) == (
            "a",
            "1",
            "b",
            "2",
            "holdout",
            "v1",
        )

    rest_csv = tmp_path / "ho_rest.csv"
    rest_csv.write_text(
        "source_dataset_l,unique_id_l,source_dataset_r,unique_id_r,clerical_match_score\na,3,b,4,0.0\n",
        encoding="utf-8",
    )
    with temp_project_store.get_sqlite_session() as s:
        rr = s.get(ReviewRound, "rr_ho_live")
        assert rr is not None
        rr.record_ids_json = ["a:::1:::b:::2", "a:::3:::b:::4"]
        s.commit()
    with patch.object(temp_project_store, "backup_sqlite") as spy_bak:
        r_done = await client.post(
            "/api/v1/review/labels/import",
            json={"file_path": str(rest_csv), "kind": "holdout", "round_id": "rr_ho_live"},
        )
        assert r_done.status_code == 200
        spy_bak.assert_called_once()
        r_reimport = await client.post(
            "/api/v1/review/labels/import",
            json={"file_path": str(rest_csv), "kind": "holdout", "label_set_name": "ActiveHoldout"},
        )
        assert r_reimport.status_code == 200
        assert r_reimport.json()["label_set_id"] == "ls_ho_active"
        assert spy_bak.call_count == 1

    with temp_project_store.get_sqlite_session() as s:
        rr_done = s.get(ReviewRound, "rr_ho_live")
        assert rr_done is not None
        assert rr_done.status == "completed"
        assert rr_done.current_index == 2
        assert rr_done.finished_at is not None


@pytest.mark.asyncio
async def test_import_labels_sequential_append_kind_conflict_and_orphaned_round(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify sequential append to imported set, round kind conflict 409, orphaned round 404, and holdout missing pair_band."""
    from sqlalchemy import text

    b1 = tmp_path / "b1.csv"
    b2 = tmp_path / "b2.csv"
    b1.write_text("unique_id_l,unique_id_r,clerical_match_score\n1,2,1.0\n", encoding="utf-8")
    b2.write_text("unique_id_l,unique_id_r,clerical_match_score\n3,4,0.0\n", encoding="utf-8")

    r1 = await client.post("/api/v1/review/labels/import", json={"file_path": str(b1)})
    r2 = await client.post("/api/v1/review/labels/import", json={"file_path": str(b2)})
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r1.json()["label_set_id"] == r2.json()["label_set_id"]

    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v1", kind="em", blocking_hash="h", applied=True))
        s.add(LabelSet(id="ls_hum_imp", name="HumImp", kind="human"))
        s.add(LabelSet(id="ls_ho_nopb", name="NoPbHo", kind="holdout"))
        s.flush()
        s.add(
            ReviewRound(
                id="rr_hum_imp",
                label_set_id="ls_hum_imp",
                model_in_version="v1",
                status="in_progress",
                record_ids_json=[],
            )
        )
        s.add(
            ReviewRound(
                id="rr_ho_nopb",
                label_set_id="ls_ho_nopb",
                model_in_version="v1",
                status="in_progress",
                record_ids_json=[],
                metrics_delta_json={"kind": "holdout_4band"},
            )
        )
        s.commit()

    r_conf = await client.post("/api/v1/review/labels/import", json={"file_path": str(b1), "round_id": "rr_hum_imp"})
    assert (r_conf.status_code, r_conf.json()["code"]) == (409, "LABEL_SET_KIND_CONFLICT")
    assert r_conf.json()["remediation"]

    r_nopb = await client.post(
        "/api/v1/review/labels/import", json={"file_path": str(b1), "kind": "holdout", "round_id": "rr_ho_nopb"}
    )
    assert r_nopb.status_code == 200

    with temp_project_store.get_sqlite_session() as s:
        s.execute(text("PRAGMA foreign_keys = OFF"))
        s.execute(text("DELETE FROM label_sets WHERE id = 'ls_hum_imp'"))
        s.commit()

    r_orph = await client.post("/api/v1/review/labels/import", json={"file_path": str(b1), "round_id": "rr_hum_imp"})
    assert (r_orph.status_code, r_orph.json()["code"]) == (404, "LABEL_SET_NOT_FOUND")
    assert r_orph.json()["remediation"]


@pytest.mark.asyncio
async def test_label_noise_and_beta_calibration_error_and_weight_branches(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify missing scored_pairs, pop_tot<=0 active weight fallback, all-mislabel 422, hook compat, and no-MV calibration."""
    import fused_engine.api.routers.review_labels as rl_mod

    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "a"}], "link_mode": "dedupe_only"}
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_cal_e", name="CalEdge", kind="human"))
        s.flush()
        s.add_all(
            [
                Label(
                    id="lce_1",
                    label_set_id="ls_cal_e",
                    uid_l="1",
                    src_l="a",
                    uid_r="2",
                    src_r="a",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="uncertain",
                ),
                Label(
                    id="lce_2",
                    label_set_id="ls_cal_e",
                    uid_l="3",
                    src_l="a",
                    uid_r="4",
                    src_r="a",
                    clerical_match_score=0.0,
                    reviewer="u",
                    queue_source="uncertain",
                ),
                Label(
                    id="lce_3",
                    label_set_id="ls_cal_e",
                    uid_l="5",
                    src_l="a",
                    uid_r="6",
                    src_r="a",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="suspicious",
                ),
                Label(
                    id="lce_4",
                    label_set_id="ls_cal_e",
                    uid_l="7",
                    src_l="a",
                    uid_r="8",
                    src_r="a",
                    clerical_match_score=0.0,
                    reviewer="u",
                    queue_source="bridge",
                ),
            ]
        )
        s.commit()

    # No scored_pairs -> label-noise returns empty 200; calibrate-beta/ltt return 422
    r_no_sp = await client.get("/api/v1/review/label-noise", params={"label_set_id": "ls_cal_e"})
    assert r_no_sp.status_code == 200
    assert (r_no_sp.json()["total_labeled"], r_no_sp.json()["suspected_count"], r_no_sp.json()["items"]) == (0, 0, [])

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l BIGINT, unique_id_r BIGINT, match_weight DOUBLE, match_probability DOUBLE); "
        "INSERT INTO scored_pairs VALUES (1, 2, 4.0, NULL), (3, 4, -4.0, NULL), (5, 6, 3.0, NULL), (7, 8, -3.0, NULL)"
    )

    # Active queue labels with all-NULL match_probability -> pop_tot <= 0 -> importance_weighted=False, mv=None -> persisted=False
    r_null_p = await client.post(
        "/api/v1/review/calibrate-beta", json={"label_set_id": "ls_cal_e", "exclude_suspected_mislabels": False}
    )
    assert r_null_p.status_code == 200
    assert (r_null_p.json()["persisted"], r_null_p.json()["model_version"], r_null_p.json()["sample_count"]) == (
        False,
        None,
        4,
    )

    # All labels flagged as mislabels -> 422 INSUFFICIENT_LABELS
    monkeypatch.setattr(
        rl_mod,
        "detect_noisy_labels_confident_learning",
        lambda _f, _y, **_kw: ([False, False, False, False], [0.1] * 4),
    )
    r_all_noisy = await client.post(
        "/api/v1/review/calibrate-beta", json={"label_set_id": "ls_cal_e", "exclude_suspected_mislabels": True}
    )
    assert (r_all_noisy.status_code, r_all_noisy.json()["code"]) == (422, "INSUFFICIENT_LABELS")

    # Replace scored_pairs with non-uniform valid match_probability + ModelVersion + patched fit_noise_aware_beta_calibration
    con.execute(
        "CREATE OR REPLACE TABLE scored_pairs (unique_id_l BIGINT, unique_id_r BIGINT, match_weight DOUBLE, match_probability DOUBLE); "
        "INSERT INTO scored_pairs VALUES "
        "(1, 2, 4.0, 0.95), (3, 4, -4.0, 0.05), (5, 6, 1.0, 0.65), (7, 8, -4.0, 0.05), "
        "(10, 11, -5.0, 0.02), (12, 13, -5.0, 0.02), (14, 15, -5.0, 0.02)"
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v0001", kind="em", blocking_hash="h", applied=True, metrics_json={"existing": "keep_me"}
            )
        )
        s.commit()

    with monkeypatch.context() as mp:
        mp.setattr(rl_mod, "fit_noise_aware_beta_calibration", lambda _p, _y, **_kw: (1.1, 0.9, -0.05, 0.65))
        r_hook = await client.post("/api/v1/review/calibrate-beta", json={"label_set_id": "ls_cal_e", "bins": 4})
        assert r_hook.status_code == 200
        body_hook = r_hook.json()
        assert (body_hook["persisted"], body_hook["model_version"], body_hook["eta"]) == (True, "v0001", 0.499999)
        assert body_hook["sample_count"] == 4
    with temp_project_store.get_sqlite_session() as s:
        mv = s.get(ModelVersion, "v0001")
        assert mv is not None
        assert mv.metrics_json is not None
        assert mv.metrics_json["existing"] == "keep_me"
        bc = mv.metrics_json["beta_calibration"]
        assert (bc["importance_weighted"], bc["sample_count"], bc["eta"]) == (True, 4, 0.499999)
    r_asym_w = await client.post("/api/v1/review/calibrate-beta", json={"label_set_id": "ls_cal_e", "bins": 4})
    assert r_asym_w.status_code == 200
    assert r_asym_w.json()["persisted"] is True


@pytest.mark.asyncio
async def test_ltt_thresholds_no_model_disjoint_beta_and_uncertified_paths(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify LTT without ModelVersion, matching weights list, uncertified alpha=max, and disjoint saved beta reuse."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE)"
    )
    rows = [
        (f"{i * 2}", "a", f"{i * 2 + 1}", "a", 8.0 if i < 20 else -8.0, 0.99 if i < 20 else 0.01) for i in range(40)
    ]
    con.executemany("INSERT INTO scored_pairs VALUES (?, ?, ?, ?, ?, ?)", rows)
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "a"}], "link_mode": "dedupe_only"}
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_ltt_b", name="LttB", kind="human"))
        s.flush()
        s.add_all(
            [
                Label(
                    id=f"lb_{i}",
                    label_set_id="ls_ltt_b",
                    uid_l=f"{i * 2}",
                    src_l="a",
                    uid_r=f"{i * 2 + 1}",
                    src_r="a",
                    clerical_match_score=1.0 if i < 20 else 0.0,
                    reviewer="u",
                    queue_source="manual",
                )
                for i in range(40)
            ]
        )
        s.commit()

    # 1) Uncertified path checks alpha = max(alpha_fdr, alpha_fnr), persisted=False, clerical_count == sample_count
    r_uncert = await client.post(
        "/api/v1/review/ltt-thresholds",
        json={
            "label_set_id": "ls_ltt_b",
            "use_beta_calibration": False,
            "alpha_fdr": 0.001,
            "alpha_fnr": 0.003,
            "delta": 0.001,
        },
    )
    assert r_uncert.status_code == 200
    bu = r_uncert.json()
    assert (bu["certified"], bu["persisted"], bu["alpha"], bu["clerical_count"], bu["tau_lo"], bu["tau_hi"]) == (
        False,
        False,
        0.003,
        40,
        None,
        None,
    )

    # 2) Certified with mv=None and explicit matching weights + max_weight
    r_nomv = await client.post(
        "/api/v1/review/ltt-thresholds",
        json={
            "label_set_id": "ls_ltt_b",
            "use_beta_calibration": False,
            "alpha_fdr": 0.25,
            "alpha_fnr": 0.20,
            "delta": 0.25,
            "upper_grid": [0.9],
            "lower_grid": [0.1],
            "weights": [1.0] * 40,
            "max_weight": 1.0,
        },
    )
    assert r_nomv.status_code == 200
    bn = r_nomv.json()
    assert (bn["certified"], bn["persisted"], bn["model_version"], bn["alpha"], bn["sample_count"]) == (
        True,
        True,
        None,
        0.25,
        40,
    )
    assert bn["auto_accept_count"] + bn["clerical_count"] + bn["auto_reject_count"] == 40
    assert temp_project_store.read_config()["ltt"]["enabled"] is True

    # 3) Disjoint saved beta_calibration applies saved beta without splitting (sample_count == 40)
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash="h",
                applied=True,
                metrics_json={"beta_calibration": {"a": 1.0, "b": 1.0, "c": 0.0, "fitted_pair_keys": ["a:999:a:998"]}},
            )
        )
        s.commit()
    r_disj = await client.post(
        "/api/v1/review/ltt-thresholds",
        json={
            "label_set_id": "ls_ltt_b",
            "use_beta_calibration": True,
            "alpha_fdr": 0.25,
            "alpha_fnr": 0.25,
            "delta": 0.25,
            "upper_grid": [0.9],
            "lower_grid": [0.1],
        },
    )
    assert r_disj.status_code == 200
    assert (r_disj.json()["certified"], r_disj.json()["sample_count"]) == (True, 40)
    assert (r_disj.json()["empirical_fdr"], r_disj.json()["empirical_fnr"]) == (0.0, 0.0)

    # 4) Full-overlap beta_calibration without active weights exercises _fit_beta_compat(weights=None)
    r_ov_cal = await client.post("/api/v1/review/calibrate-beta", json={"label_set_id": "ls_ltt_b"})
    assert r_ov_cal.status_code == 200
    r_ov_ltt = await client.post(
        "/api/v1/review/ltt-thresholds",
        json={
            "label_set_id": "ls_ltt_b",
            "use_beta_calibration": True,
            "alpha_fdr": 0.25,
            "alpha_fnr": 0.25,
            "delta": 0.25,
            "upper_grid": [0.9],
            "lower_grid": [0.1],
        },
    )
    assert r_ov_ltt.status_code == 200
    assert 0 < r_ov_ltt.json()["sample_count"] < 40


def _sqlite_lock_once_patch(store: ProjectStore) -> Any:
    orig_get_session = store.get_sqlite_session
    calls = {"n": 0}

    def _flaky_session() -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise OperationalError("BEGIN", {}, Exception("database is locked"))
        return orig_get_session()

    return patch.object(store, "get_sqlite_session", side_effect=_flaky_session)


@pytest.mark.asyncio
async def test_submit_label_case_cross_source_uid_tie_holdout_set_only_and_retry(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify submit_label lowercasing, dynamic self-UID check, cross-src >= comparison, uid tie, holdout-only lock, and UoW retry."""
    with temp_project_store.get_sqlite_session() as s:
        s.add_all(
            [
                LabelSet(id="ls_hum_u", name="HumU", kind="human"),
                LabelSet(id="ls_ho_only", name="HoOnly", kind="holdout"),
            ]
        )
        s.commit()

    dyn_self = "".join(["uid", "-self-", "991"])
    r_self = await client.post(
        "/api/v1/review/labels",
        json={"label_set_id": "ls_hum_u", "uid_l": dyn_self, "src_l": "SRC_UP", "uid_r": dyn_self, "src_r": "src_up"},
    )
    assert r_self.status_code == 400

    r_rev = await client.post(
        "/api/v1/review/labels",
        json={
            "label_set_id": "ls_hum_u",
            "uid_l": "77",
            "src_l": "SRC_BETA",
            "uid_r": "77",
            "src_r": "NORM_ALPHA",
            "scores_visible": True,
        },
    )
    assert r_rev.status_code == 200

    with _sqlite_lock_once_patch(temp_project_store):
        r_tie = await client.post(
            "/api/v1/review/labels",
            json={
                "label_set_id": "ls_hum_u",
                "uid_l": "01",
                "src_l": "A",
                "uid_r": "1",
                "src_r": "a",
                "scores_visible": True,
            },
        )
    assert r_tie.status_code == 200

    r_ho = await client.post(
        "/api/v1/review/labels",
        json={
            "label_set_id": "ls_ho_only",
            "uid_l": "10",
            "src_l": "a",
            "uid_r": "20",
            "src_r": "a",
            "scores_visible": True,
        },
    )
    assert r_ho.status_code == 200

    with temp_project_store.get_sqlite_session() as s:
        l_rev = s.get(Label, r_rev.json()["label_id"])
        l_tie = s.get(Label, r_tie.json()["label_id"])
        l_ho = s.get(Label, r_ho.json()["label_id"])
        assert l_rev is not None
        assert l_tie is not None
        assert l_ho is not None
        assert (l_rev.src_l, l_rev.uid_l, l_rev.src_r, l_rev.uid_r) == ("alpha", "77", "beta", "77")
        assert (l_tie.uid_l, l_tie.uid_r, l_tie.scores_visible) == ("01", "1", True)
        assert l_ho.scores_visible is False


def _duckdb_fetch_size_proxy(store: ProjectStore, fetch_sizes: list[int]) -> Any:
    orig_get_cursor = store.get_duckdb_cursor

    class _CurProxy:
        def __init__(self, cur: Any, is_deduped: bool) -> None:
            self._cur = cur
            self._is_deduped = is_deduped

        def fetchmany(self, size: int = 1) -> Any:
            if self._is_deduped:
                fetch_sizes.append(size)
            return self._cur.fetchmany(size)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._cur, name)

    class _ConProxy:
        def __init__(self, con: Any) -> None:
            self._con = con

        def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
            res = self._con.execute(sql, *args, **kwargs)
            return _CurProxy(res, "FROM _fused_deduped_labels" in sql) if "SELECT src_l, uid_l" in sql else res

        def __getattr__(self, name: str) -> Any:
            return getattr(self._con, name)

    return patch.object(store, "get_duckdb_cursor", side_effect=lambda: _ConProxy(orig_get_cursor()))


@pytest.mark.asyncio
async def test_import_labels_10k_batch_flush_boundaries(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify _bulk_insert_imported_labels flushes executemany INSERT batches at exact >= 10,000 boundary."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from sqlalchemy import event

    n_rows = 10_005
    big_pq = tmp_path / "batch_10005.parquet"
    pq.write_table(
        pa.table(
            {
                "unique_id_l": [str(i) for i in range(n_rows)],
                "unique_id_r": [str(i + n_rows) for i in range(n_rows)],
                "clerical_match_score": [1.0] * n_rows,
            }
        ),
        big_pq,
    )
    with temp_project_store.get_sqlite_session() as s:
        eng = s.get_bind()
    insert_batches: list[int] = []

    def _on_before_exec(_conn: Any, _cur: Any, stmt: str, params: Any, _ctx: Any, executemany: bool) -> None:
        if executemany and "INSERT INTO labels" in stmt:
            insert_batches.append(len(params))

    event.listen(eng, "before_cursor_execute", _on_before_exec)
    fetch_sizes: list[int] = []
    try:
        with _duckdb_fetch_size_proxy(temp_project_store, fetch_sizes):
            r_big = await client.post(
                "/api/v1/review/labels/import", json={"file_path": str(big_pq), "label_set_name": "batch_set"}
            )
    finally:
        event.remove(eng, "before_cursor_execute", _on_before_exec)
    assert r_big.status_code == 200
    assert r_big.json()["imported_count"] == n_rows
    assert insert_batches == [10_000, 5]
    assert fetch_sizes == [10_000, 10_000, 10_000]


@pytest.mark.asyncio
async def test_label_noise_query_bounds_sorting_rounding_and_cal_ltt_retries(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify /label-noise folds/l2 bounds, sorting, 6-decimal rounding, and calibrate-beta / ltt-thresholds UoW retries."""
    from datetime import UTC, datetime

    import fused_engine.api.routers.review_labels as rl_mod

    for params, expected in (
        ({"folds": 1}, 422),
        ({"folds": 2}, 200),
        ({"folds": 20}, 200),
        ({"folds": 21}, 422),
        ({"l2": -0.01}, 422),
        ({"l2": 0.0}, 200),
        ({"l2": 1000.0}, 200),
        ({"l2": 1000.01}, 422),
    ):
        assert (await client.get("/api/v1/review/label-noise", params=params)).status_code == expected

    t0 = datetime(2026, 6, 10, tzinfo=UTC)
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "a"}], "link_mode": "dedupe_only"}
    )
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_probability DOUBLE, match_weight DOUBLE)"
    )
    con.executemany(
        "INSERT INTO scored_pairs VALUES (?, 'a', ?, 'a', ?, ?)",
        [
            ("1", "2", 1.0 / 3.0, -0.7),
            ("3", "4", 0.02, -5.0),
            ("5", "6", 0.03, -4.5),
            ("7", "8", 0.97, 4.5),
            ("9", "90", 0.98, 5.0),
            ("11", "12", 0.99, 6.0),
        ],
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v1", kind="em", blocking_hash="h", applied=True))
        s.add(LabelSet(id="ls_noise_q", name="NoiseQ", kind="human"))
        s.flush()
        s.add(ReviewRound(id="rr_noise_q", label_set_id="ls_noise_q", model_in_version="v1", status="completed"))
        s.flush()
        scores = [(1, 2, 1.0), (3, 4, 0.0), (5, 6, 0.0), (7, 8, 1.0), (9, 90, 0.0), (11, 12, 1.0)]
        s.add_all(
            [
                Label(
                    id=f"lnq_{ul:02d}",
                    label_set_id="ls_noise_q",
                    round_id="rr_noise_q",
                    uid_l=str(ul),
                    src_l="a",
                    uid_r=str(ur),
                    src_r="a",
                    clerical_match_score=sc,
                    reviewer="u",
                    queue_source="manual",
                    created_at=t0,
                )
                for ul, ur, sc in scores
            ]
        )
        s.commit()

    monkeypatch.setattr(
        rl_mod,
        "detect_noisy_labels_confident_learning",
        lambda _f, ys, **_kw: (
            [i not in (0, 4) for i in range(len(ys))],
            [0.1234567 + 0.1 * i for i in range(len(ys))],
        ),
    )
    r_ln = await client.get("/api/v1/review/label-noise", params={"label_set_id": "ls_noise_q", "folds": 2, "l2": 0.5})
    assert r_ln.status_code == 200
    body_ln = r_ln.json()
    assert body_ln["suspected_count"] == 2
    items = body_ln["items"]
    assert [(it["suspected_mislabel"], it["uid_l"]) for it in items[:2]] == [(True, "1"), (True, "9")]
    assert items == sorted(items, key=lambda it: (not it["suspected_mislabel"], it["self_confidence"]))
    by_uid = {it["uid_l"]: it for it in items}
    assert by_uid["1"]["predicted_probability"] == 0.333333
    assert by_uid["1"]["self_confidence"] == 0.123457
    assert (by_uid["1"]["label_set_id"], by_uid["1"]["round_id"]) == ("ls_noise_q", "rr_noise_q")

    monkeypatch.setattr(
        rl_mod,
        "fit_noise_aware_beta_calibration",
        lambda _p, _y, **_kw: (1.12345678, 0.98765432, -0.12345678, 0.21234567),
    )
    with _sqlite_lock_once_patch(temp_project_store):
        r_cal = await client.post(
            "/api/v1/review/calibrate-beta", json={"label_set_id": "ls_noise_q", "exclude_suspected_mislabels": False}
        )
    assert r_cal.status_code == 200
    bc_resp = r_cal.json()
    assert (bc_resp["a"], bc_resp["b"], bc_resp["c"], bc_resp["eta"]) == (1.123457, 0.987654, -0.123457, 0.212346)
    with temp_project_store.get_sqlite_session() as s:
        mv = s.get(ModelVersion, "v1")
        assert mv is not None
        assert mv.metrics_json is not None
        bc = mv.metrics_json["beta_calibration"]
        assert (bc["a"], bc["b"], bc["c"], bc["eta"]) == (1.123457, 0.987654, -0.123457, 0.212346)

    with _sqlite_lock_once_patch(temp_project_store):
        r_ltt = await client.post(
            "/api/v1/review/ltt-thresholds", json={"label_set_id": "ls_noise_q", "use_beta_calibration": False}
        )
    assert r_ltt.status_code == 200


@pytest.mark.asyncio
async def test_import_labels_schema_conflict_multi_source_and_kind_routing(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify missing uid_r 422, conflict message fields, 3-src defaults, applied mv, non-holdout no-sync, and kind 409."""
    from datetime import UTC, datetime, timedelta

    t0 = datetime(2026, 6, 1, tzinfo=UTC)
    miss_csv = tmp_path / "missing_ur.csv"
    miss_csv.write_text("unique_id_l,clerical_match_score\n1,1.0\n", encoding="utf-8")
    r_miss = await client.post("/api/v1/review/labels/import", json={"file_path": str(miss_csv)})
    assert (r_miss.status_code, r_miss.json()["code"]) == (422, "INVALID_LABEL_SCHEMA")

    conf_csv = tmp_path / "conflict.csv"
    conf_csv.write_text(
        "source_dataset_l,unique_id_l,source_dataset_r,unique_id_r,clerical_match_score\na,1,b,2,0.0\na,1,b,2,1.0\n",
        encoding="utf-8",
    )
    r_conf = await client.post("/api/v1/review/labels/import", json={"file_path": str(conf_csv)})
    assert r_conf.status_code == 422
    assert r_conf.json()["detail"] == "Conflicting clerical_match_score for pair a:1 - b:2: 0.0 vs 1.0"

    temp_project_store.write_config(
        {**temp_project_store.read_config(), "link_mode": "link_only", "sources": [{"name": "CRM_Prod"}]}
    )
    ok_csv = tmp_path / "ok.csv"
    ok_csv.write_text("source_dataset_l,unique_id_l,unique_id_r,clerical_match_score\nsrc_,1,2,1.0\n", encoding="utf-8")
    with temp_project_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(version="v_unapplied", kind="em", blocking_hash="0" * 16, applied=False),
                ModelVersion(version="v_applied", kind="em", blocking_hash="1" * 16, applied=True),
                LabelSet(id="ls_sim", name="SimEarly", kind="simulation", created_at=t0),
                LabelSet(id="ls_imp_a", name="AlphaImp", kind="imported", created_at=t0),
                LabelSet(id="ls_imp_z", name="ZetaImp", kind="imported", created_at=t0 + timedelta(seconds=10)),
            ]
        )
        s.flush()
        s.add_all(
            [
                ReviewRound(
                    id="rr_sim",
                    label_set_id="ls_sim",
                    model_in_version="v_applied",
                    status="in_progress",
                    record_ids_json=["1:2"],
                ),
                ReviewRound(
                    id="rr_imp_a",
                    label_set_id="ls_imp_a",
                    model_in_version="v_applied",
                    status="in_progress",
                    record_ids_json=["1:2"],
                ),
            ]
        )
        s.commit()

    with _sqlite_lock_once_patch(temp_project_store):
        r_one = await client.post(
            "/api/v1/review/labels/import",
            json={"file_path": str(ok_csv), "label_set_name": "AlphaImp", "round_id": "rr_imp_a"},
        )
    assert r_one.status_code == 200

    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "link_only",
            "sources": [{"name": "S1"}, {"name": "S2"}, {"name": "S3"}],
        }
    )
    r_3s = await client.post(
        "/api/v1/review/labels/import", json={"file_path": str(ok_csv), "label_set_name": "AlphaImp"}
    )
    assert r_3s.status_code == 200
    assert r_3s.json()["label_set_id"] == "ls_imp_a"

    r_conf_name = await client.post(
        "/api/v1/review/labels/import", json={"file_path": str(ok_csv), "label_set_name": "SimEarly"}
    )
    r_conf_rr = await client.post("/api/v1/review/labels/import", json={"file_path": str(ok_csv), "round_id": "rr_sim"})
    assert (r_conf_name.status_code, r_conf_name.json()["code"]) == (409, "LABEL_SET_KIND_CONFLICT")
    assert (r_conf_rr.status_code, r_conf_rr.json()["code"]) == (409, "LABEL_SET_KIND_CONFLICT")

    with temp_project_store.get_sqlite_session() as s:
        rr = s.get(ReviewRound, "rr_imp_a")
        assert rr is not None
        assert rr.status == "in_progress"
        assert rr.current_index == 0
        assert rr.metrics_delta_json is None
        lbls = s.query(Label).filter(Label.label_set_id == "ls_imp_a").all()
        assert {(lbl.src_l, lbl.src_r, lbl.model_version, lbl.queue_source, lbl.scores_visible) for lbl in lbls} == {
            ("crm_prod", "crm_prod", "v_applied", "imported", False),
            ("s1", "s1", "v_applied", "imported", False),
        }


@pytest.mark.asyncio
async def test_import_labels_holdout_set_selection_and_pair_band_variants(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify holdout set/round selection by name/recency and colon/empty-src pair_band variants."""
    from datetime import UTC, datetime, timedelta

    t0 = datetime(2026, 6, 5, tzinfo=UTC)
    csv_p = tmp_path / "ho_check.csv"
    csv_p.write_text(
        "source_dataset_l,unique_id_l,source_dataset_r,unique_id_r,clerical_match_score\n"
        "'x,'10,'y,'20,1.0\n'u,'1,'v,'2,1.0\ndefault,2,m,1,1.0\n",
        encoding="utf-8",
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v1", kind="em", blocking_hash="h", applied=True))
        s.add_all(
            [
                LabelSet(id="ls_only_imp", name="OnlyImp", kind="imported", created_at=t0),
                LabelSet(id="ls_bm_early", name="CreatedHo", kind="benchmark", created_at=t0 + timedelta(seconds=1)),
            ]
        )
        s.commit()

    r_new_ho = await client.post(
        "/api/v1/review/labels/import", json={"file_path": str(csv_p), "kind": "holdout", "label_set_name": "CreatedHo"}
    )
    assert r_new_ho.status_code == 200
    assert r_new_ho.json()["label_set_id"] not in ("ls_only_imp", "ls_bm_early")

    with temp_project_store.get_sqlite_session() as s:
        s.add_all(
            [
                LabelSet(id="ls_ho_a", name="AlphaHo", kind="holdout", created_at=t0 + timedelta(hours=1)),
                LabelSet(id="ls_ho_m", name="MidHo", kind="holdout", created_at=t0 + timedelta(hours=2)),
                LabelSet(id="ls_ho_z", name="ZetaHoNoRr", kind="holdout", created_at=t0 + timedelta(hours=3)),
            ]
        )
        s.flush()
        s.add_all(
            [
                ReviewRound(
                    id="rr_ho_a",
                    label_set_id="ls_ho_a",
                    model_in_version="v1",
                    status="in_progress",
                    record_ids_json=["x:10:y:20"],
                ),
                ReviewRound(
                    id="rr_ho_m",
                    label_set_id="ls_ho_m",
                    model_in_version="v1",
                    status="in_progress",
                    record_ids_json=["x:10:src_y:20", "m:1::2"],
                    metrics_delta_json={
                        "pair_band": {
                            "x:10:src_y:20": 1,
                            "u:1:v:2:extra": 1,
                            "k:::1": 1,
                            "a::::::b:::2": 1,
                            "c:::1:::d:::": 1,
                            "m:1::2": 1,
                        }
                    },
                ),
            ]
        )
        s.commit()

    with patch.object(temp_project_store, "backup_sqlite") as spy_z:
        r_zeta = await client.post(
            "/api/v1/review/labels/import",
            json={"file_path": str(csv_p), "kind": "holdout", "label_set_name": "ZetaHoNoRr"},
        )
        assert r_zeta.status_code == 200
        assert r_zeta.json()["label_set_id"] == "ls_ho_z"
        spy_z.assert_not_called()
    with temp_project_store.get_sqlite_session() as s:
        assert all(lbl.round_id is None for lbl in s.query(Label).filter(Label.label_set_id == "ls_ho_z").all())

    r_alpha = await client.post(
        "/api/v1/review/labels/import", json={"file_path": str(csv_p), "kind": "holdout", "label_set_name": "AlphaHo"}
    )
    assert (r_alpha.status_code, r_alpha.json()["label_set_id"]) == (200, "ls_ho_a")

    r_mid = await client.post(
        "/api/v1/review/labels/import", json={"file_path": str(csv_p), "kind": "holdout", "label_set_name": "MidHo"}
    )
    assert r_mid.status_code == 200
    assert r_mid.json()["label_set_id"] == "ls_ho_m"
    with temp_project_store.get_sqlite_session() as s:
        mid_pairs = {
            (lbl.src_l, lbl.uid_l, lbl.src_r, lbl.uid_r)
            for lbl in s.query(Label).filter(Label.round_id == "rr_ho_m").all()
        }
        assert ("src_y", "20", "x", "10") in mid_pairs
        assert ("'u", "'1", "'v", "'2") in mid_pairs
        assert ("default", "2", "m", "1") in mid_pairs


@pytest.mark.asyncio
async def test_import_labels_holdout_single_source_empty_cfg_and_large_sync(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify single-source dedupe_only holdout sync, empty sources config, and >256 first_unlabeled check."""
    from datetime import UTC, datetime, timedelta

    t0 = datetime(2026, 6, 5, tzinfo=UTC)
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "link_mode": "dedupe_only", "sources": [{"name": "CRM_Main"}]}
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v1", kind="em", blocking_hash="h", applied=True))
        s.add(LabelSet(id="ls_ho_single", name="SingleHo", kind="holdout", created_at=t0 + timedelta(hours=5)))
        s.flush()
        s.add(
            ReviewRound(
                id="rr_ho_single",
                label_set_id="ls_ho_single",
                model_in_version="v1",
                status="in_progress",
                record_ids_json=["default:1:default:2", "default:::3:::crm_main:::4"],
            )
        )
        s.commit()

    single_csv = tmp_path / "ho_single.csv"
    single_csv.write_text("unique_id_l,unique_id_r,clerical_match_score\n1,2,1.0\n3,4,0.0\n", encoding="utf-8")
    with patch.object(temp_project_store, "backup_sqlite") as spy_single:
        r_single = await client.post(
            "/api/v1/review/labels/import",
            json={"file_path": str(single_csv), "kind": "holdout", "round_id": "rr_ho_single"},
        )
        assert r_single.status_code == 200
        spy_single.assert_called_once()
    with temp_project_store.get_sqlite_session() as s:
        rr_s = s.get(ReviewRound, "rr_ho_single")
        assert rr_s is not None
        assert rr_s.status == "completed"
        assert rr_s.current_index == 2

    temp_project_store.write_config({**temp_project_store.read_config(), "sources": None})
    with temp_project_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_ho_300", name="Ho300", kind="holdout", created_at=t0 + timedelta(hours=6)))
        s.flush()
        s.add(
            ReviewRound(
                id="rr_ho_300",
                label_set_id="ls_ho_300",
                model_in_version="v1",
                status="in_progress",
                record_ids_json=[f"default:{i}:default:{i + 1000}" for i in range(300)],
            )
        )
        s.commit()

    other_csv = tmp_path / "ho_other.csv"
    other_csv.write_text("unique_id_l,unique_id_r,clerical_match_score\n9000,9001,1.0\n", encoding="utf-8")
    r_300 = await client.post(
        "/api/v1/review/labels/import", json={"file_path": str(other_csv), "kind": "holdout", "round_id": "rr_ho_300"}
    )
    assert r_300.status_code == 200
    with temp_project_store.get_sqlite_session() as s:
        rr_300 = s.get(ReviewRound, "rr_ho_300")
        assert rr_300 is not None
        assert rr_300.current_index == 0
        assert rr_300.status == "in_progress"


@pytest.mark.asyncio
async def test_import_labels_split_limit_empty_src_multi_dedupe_and_complete_boundaries(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify split(':::', 3), empty-source canon, multi-src dedupe_only guard, active->completed backup, and >256 full match."""
    from datetime import UTC, datetime, timedelta

    t0 = datetime(2026, 6, 6, tzinfo=UTC)
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "link_mode": "dedupe_only", "sources": [{"name": "CRM_Main"}]}
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v1", kind="em", blocking_hash="h", applied=True))
        s.add_all(
            [
                LabelSet(id="ls_ho_s", name="SingleAct", kind="holdout", created_at=t0),
                LabelSet(id="ls_ho_260", name="Ho260", kind="holdout", created_at=t0 + timedelta(seconds=5)),
                LabelSet(id="ls_ho_m2", name="MultiDed", kind="holdout", created_at=t0 + timedelta(seconds=10)),
            ]
        )
        s.flush()
        s.add_all(
            [
                ReviewRound(
                    id="rr_ho_act",
                    label_set_id="ls_ho_s",
                    model_in_version="v1",
                    status="active",
                    record_ids_json=[":5::6", "px:::10:::py:::20:::extra", ":::10:::py:::20"],
                    metrics_delta_json={"pair_band": {"px:::10:::py:::20:::extra": 1, ":::10:::py:::20": 1}},
                ),
                ReviewRound(
                    id="rr_ho_260",
                    label_set_id="ls_ho_260",
                    model_in_version="v1",
                    status="in_progress",
                    record_ids_json=[f"default:{i}:default:{i + 1000}" for i in range(260)],
                ),
                ReviewRound(
                    id="rr_ho_m2",
                    label_set_id="ls_ho_m2",
                    model_in_version="v1",
                    status="in_progress",
                    record_ids_json=["default:1:default:2"],
                ),
            ]
        )
        s.commit()

    act_csv = tmp_path / "act_split.csv"
    act_csv.write_text(
        "source_dataset_l,unique_id_l,source_dataset_r,unique_id_r,clerical_match_score\n"
        ",5,,6,1.0\n'px,'10,'py,'20:::extra,1.0\n'default,'10,'py,'20,1.0\n",
        encoding="utf-8",
    )
    with patch.object(temp_project_store, "backup_sqlite") as spy_act:
        r_act = await client.post(
            "/api/v1/review/labels/import", json={"file_path": str(act_csv), "kind": "holdout", "round_id": "rr_ho_act"}
        )
        assert r_act.status_code == 200
        spy_act.assert_called_once()

    csv_260 = tmp_path / "ho_260.csv"
    lines_260 = ["unique_id_l,unique_id_r,clerical_match_score"] + [f"{i},{i + 1000},1.0" for i in range(260)]
    csv_260.write_text("\n".join(lines_260) + "\n", encoding="utf-8")
    r_260 = await client.post(
        "/api/v1/review/labels/import", json={"file_path": str(csv_260), "kind": "holdout", "round_id": "rr_ho_260"}
    )
    assert r_260.status_code == 200

    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "CRM_Main"}, {"name": "ERP_Sub"}],
        }
    )
    m2_csv = tmp_path / "ho_m2.csv"
    m2_csv.write_text(
        "source_dataset_l,unique_id_l,source_dataset_r,unique_id_r,clerical_match_score\ncrm_main,1,crm_main,2,1.0\n",
        encoding="utf-8",
    )
    r_m2 = await client.post(
        "/api/v1/review/labels/import", json={"file_path": str(m2_csv), "kind": "holdout", "round_id": "rr_ho_m2"}
    )
    assert r_m2.status_code == 200

    with temp_project_store.get_sqlite_session() as s:
        rr_act = s.get(ReviewRound, "rr_ho_act")
        rr_260 = s.get(ReviewRound, "rr_ho_260")
        rr_m2 = s.get(ReviewRound, "rr_ho_m2")
        assert rr_act is not None
        assert rr_260 is not None
        assert rr_m2 is not None
        assert rr_act.status == "completed"
        assert rr_260.status == "completed"
        assert rr_m2.status == "in_progress"


@pytest.mark.asyncio
async def test_label_noise_default_folds_distinguishes_5_from_4_and_6(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify GET /review/label-noise default folds=5 differs from folds=4 and folds=6 when >=6 pos and >=6 neg."""
    from datetime import UTC, datetime

    t0 = datetime(2026, 6, 12, tzinfo=UTC)
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "a"}], "link_mode": "dedupe_only"}
    )
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_probability DOUBLE)"
    )
    probs = [0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.65, 0.72, 0.80, 0.88, 0.92, 0.96]
    ys = [0, 0, 0, 1, 0, 0, 1, 0, 1, 1, 1, 1]
    con.executemany(
        "INSERT INTO scored_pairs VALUES (?, 'a', ?, 'a', ?)", [(str(i), str(100 + i), p) for i, p in enumerate(probs)]
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_def5", name="Def5", kind="human"))
        s.flush()
        s.add_all(
            [
                Label(
                    id=f"d5_{i}",
                    label_set_id="ls_def5",
                    uid_l=str(i),
                    src_l="a",
                    uid_r=str(100 + i),
                    src_r="a",
                    clerical_match_score=float(y),
                    reviewer="u",
                    queue_source="manual",
                    created_at=t0,
                )
                for i, y in enumerate(ys)
            ]
        )
        s.commit()

    r_def = await client.get("/api/v1/review/label-noise", params={"label_set_id": "ls_def5"})
    r_f4 = await client.get("/api/v1/review/label-noise", params={"label_set_id": "ls_def5", "folds": 4})
    r_f6 = await client.get("/api/v1/review/label-noise", params={"label_set_id": "ls_def5", "folds": 6})
    assert (r_def.status_code, r_f4.status_code, r_f6.status_code) == (200, 200, 200)
    sc_def = [it["self_confidence"] for it in r_def.json()["items"]]
    sc_f4 = [it["self_confidence"] for it in r_f4.json()["items"]]
    sc_f6 = [it["self_confidence"] for it in r_f6.json()["items"]]
    assert sc_def != sc_f4
    assert sc_def != sc_f6


@pytest.mark.asyncio
async def test_submit_label_case_and_holdout_sync_source_boundaries(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify submit_label lowercases src_l/src_r, newest no-round holdout fallback, and holdout sync source boundaries."""
    from datetime import UTC, datetime, timedelta

    t0 = datetime(2026, 6, 15, tzinfo=UTC)
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "link_mode": "link_only", "sources": [{"name": "CRM_Main"}]}
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v1", kind="em", blocking_hash="h", applied=True))
        s.add_all(
            [
                LabelSet(id="ls_case", name="CaseSet", kind="human", created_at=t0),
                LabelSet(id="ls_ho_old", name="HoOldNoRr", kind="holdout", created_at=t0 + timedelta(hours=1)),
                LabelSet(id="ls_ho_new", name="HoNewNoRr", kind="holdout", created_at=t0 + timedelta(hours=2)),
            ]
        )
        s.commit()

    r_sub = await client.post(
        "/api/v1/review/labels",
        json={
            "label_set_id": "ls_case",
            "uid_l": "1",
            "src_l": "SRC_CRM_Main",
            "uid_r": "2",
            "src_r": "NORM_ERP_Sub",
            "clerical_match_score": 1.0,
        },
    )
    assert r_sub.status_code == 200
    with temp_project_store.get_sqlite_session() as s:
        saved = s.get(Label, r_sub.json()["label_id"])
        assert saved is not None
        assert (saved.src_l, saved.src_r) == ("crm_main", "erp_sub")

    fb_csv = tmp_path / "ho_fb_norr.csv"
    fb_csv.write_text("unique_id_l,unique_id_r,clerical_match_score\n1,2,1.0\n", encoding="utf-8")
    r_fb = await client.post(
        "/api/v1/review/labels/import",
        json={"file_path": str(fb_csv), "kind": "holdout", "label_set_name": "MissingHoName"},
    )
    assert (r_fb.status_code, r_fb.json()["label_set_id"]) == (200, "ls_ho_new")

    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ReviewRound(
                id="rr_ho_b",
                label_set_id="ls_ho_new",
                model_in_version="v1",
                status="in_progress",
                record_ids_json=[
                    "default:1:default:2",
                    "px:::10::::::20",
                    "crm_main:101:crm_main:102",
                    "crm_main:103:crm_main:104",
                    "aa_src:105:crm_main:106",
                    "crm_main:107:zz_src:108",
                ],
            )
        )
        s.commit()

    bnd_csv = tmp_path / "ho_bnd.csv"
    bnd_csv.write_text(
        "source_dataset_l,unique_id_l,source_dataset_r,unique_id_r,clerical_match_score\n"
        "crm_main,1,crm_main,2,1.0\n"
        "px,10,crm_main,20,1.0\n"
        "alpha,101,crm_main,102,1.0\n"
        "crm_main,103,zeta,104,1.0\n"
        "aa_src,105,alpha,106,1.0\n"
        "zeta,107,zz_src,108,1.0\n",
        encoding="utf-8",
    )
    r_bnd = await client.post(
        "/api/v1/review/labels/import", json={"file_path": str(bnd_csv), "kind": "holdout", "round_id": "rr_ho_b"}
    )
    assert r_bnd.status_code == 200
    with temp_project_store.get_sqlite_session() as s:
        rr_b = s.get(ReviewRound, "rr_ho_b")
        assert rr_b is not None
        assert rr_b.status == "in_progress"
        assert rr_b.current_index == 2
        assert rr_b.metrics_delta_json is not None
        assert rr_b.metrics_delta_json["decided_indices"] == [0, 1]
