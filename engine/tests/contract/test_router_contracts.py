"""Focused single-behavior HTTP router contract tests unpacked from legacy grab-bags."""

from __future__ import annotations

import contextlib
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow.parquet as pq
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from fused_engine.api.deps import get_optional_store, set_active_store
from fused_engine.cache import invalidate_cache_sync
from fused_engine.jobs.manager import job_manager
from fused_engine.schemas import ComparisonPaletteResponse, EvaluationReportResponse
from fused_engine.storage.models import BridgeResolution, Job, JobCheckpoint, Label, LabelSet, ModelVersion, ReviewRound

from .migrated_router_cases import (
    seed_canary_duckdb_tables,
    seed_isolated_label_sets,
    seed_link_only_two_source_project,
    verify_deps_config_models_and_none_uids,
    verify_fetch_records_explicit_cfg_and_aliases,
)

if TYPE_CHECKING:
    from httpx import AsyncClient

    from fused_engine.storage.store import ProjectStore

pytestmark = pytest.mark.contract


@pytest.mark.asyncio
async def test_sql_injection_guards_preserve_canary_table(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    # Arrange
    seed_canary_duckdb_tables(temp_project_store)

    # Act
    schema_resp = await client.get("/api/v1/tables/dup_t/schema")
    bad_type = await client.get("/api/v1/tables?table_type=x'; DROP TABLE norm_canary; --")
    bad_tbl = await client.post(
        "/api/v1/outputs/export", json={"destination_path": "exports/o.csv", "table_name": "c; DROP TABLE x"}
    )
    bad_where = await client.post(
        "/api/v1/outputs/export",
        json={"destination_path": "exports/o.csv", "table_name": "norm_canary", "where_clause": "1=1; DROP TABLE x"},
    )
    bad_block = await client.put("/api/v1/blocking/rules", json=[{"id": "b", "rule_sql": "l.id = r.id; DROP TABLE x"}])
    literal_resp = await client.post("/api/v1/queries/execute", json={"sql": "SELECT 'a; DROP TABLE b -- c' AS v"})

    # Assert
    assert [col["name"] for col in schema_resp.json()["columns"]] == ["a"]
    assert bad_type.status_code == 422
    assert bad_tbl.status_code == 400
    assert bad_where.status_code == 403
    assert bad_block.status_code == 400
    for forbidden_sql in (
        "DROP TABLE norm_canary",
        "SELECT * FROM read_text('x')",
        "SELECT * FROM read_csv('x')",
        "SELECT * FROM glob('*')",
    ):
        blocked_resp = await client.post("/api/v1/queries/execute", json={"sql": forbidden_sql})
        assert blocked_resp.status_code == 403
    assert literal_resp.json()["rows"][0]["v"] == "a; DROP TABLE b -- c"
    with contextlib.closing(temp_project_store.get_duckdb_cursor()) as con:
        assert con.execute("SELECT COUNT(*) FROM norm_canary").fetchone() == (3,)


@pytest.mark.asyncio
async def test_project_open_and_create_reject_blank_or_file_paths(client: AsyncClient, tmp_path: Path) -> None:
    # Arrange
    existing_file = tmp_path / "existing.csv"
    existing_file.write_text("id,name\n1,alice\n", encoding="utf-8")

    # Act
    open_blank = await client.post("/api/v1/projects/open", json={"path": "  "})
    create_blank = await client.post("/api/v1/projects/create", json={"name": "B", "path": " "})
    create_on_file = await client.post("/api/v1/projects/create", json={"name": "F", "path": str(existing_file)})

    # Assert
    assert open_blank.status_code == 422
    assert create_blank.status_code == 422
    assert create_on_file.status_code == 400


@pytest.mark.asyncio
async def test_active_running_job_blocks_project_switch_with_409(
    client: AsyncClient, temp_project_store: ProjectStore, temp_project_dir: Path, tmp_path: Path
) -> None:
    # Arrange
    with temp_project_store.get_sqlite_session() as session:
        session.add(Job(id="j_run", kind="test", status="running", progress=0.5))
        session.commit()

    try:
        # Act
        close_resp = await client.post("/api/v1/projects/close")
        open_resp = await client.post("/api/v1/projects/open", json={"path": str(temp_project_dir)})
        create_resp = await client.post(
            "/api/v1/projects/create", json={"path": str(tmp_path / "other_proj"), "name": "S"}
        )

        # Assert
        assert close_resp.status_code == 409
        assert open_resp.status_code == 409
        assert create_resp.status_code == 409
    finally:
        with temp_project_store.get_sqlite_session() as session:
            running_job = session.get(Job, "j_run")
            if running_job is not None:
                session.delete(running_job)
                session.commit()


@pytest.mark.asyncio
async def test_job_resume_states_and_parent_model_delete_conflict(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    # Arrange
    with temp_project_store.get_sqlite_session() as session:
        session.add(Job(id="j_int", kind="profile", status="interrupted"))
        session.add(Job(id="j_q", kind="profile", status="queued"))
        session.add(ModelVersion(version="vp", kind="em", blocking_hash="h", applied=False))
        session.commit()
        session.add(ModelVersion(version="vc", parent_version="vp", kind="em", blocking_hash="h", applied=False))
        session.commit()

    try:
        # Act
        resume_interrupted = await client.post("/api/v1/jobs/j_int/resume")
        resume_queued = await client.post("/api/v1/jobs/j_q/resume")
        delete_parent = await client.delete("/api/v1/training/models/vp")

        # Assert
        assert resume_interrupted.status_code == 200
        assert resume_queued.status_code == 400
        assert delete_parent.status_code == 409
    finally:
        job_manager.cancel_store_jobs(temp_project_store)


@pytest.mark.asyncio
async def test_comparisons_palette_templates_and_blocking_analyse_contracts(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    # Arrange
    seed_canary_duckdb_tables(temp_project_store)

    # Act
    palette_resp = await client.get("/api/v1/comparisons/palette")
    settings_resp = await client.get("/api/v1/comparisons/settings-json")
    templates_resp = await client.get("/api/v1/comparisons/templates")
    analyse_resp = await client.post(
        "/api/v1/blocking/analyse", json={"rules": [{"id": "r1", "rule_sql": "l.surname = r.surname"}]}
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "comparisons": [{"output_column_name": "x", "comparison_levels": [{"bad": 1}]}],
            "blocking": ["bad ???"],
        }
    )
    invalidate_cache_sync("comparisons")
    invalid_settings_resp = await client.get("/api/v1/comparisons/settings-json")

    # Assert
    palette = ComparisonPaletteResponse.model_validate(palette_resp.json())
    assert len(palette.comparisons) == 19
    assert len(palette.levels) == 23
    assert settings_resp.json()["comparisons"] == []
    template_ids = {item["id"] for item in templates_resp.json()}
    assert {"person_template", "company_template"} <= template_ids
    assert analyse_resp.json()["results"][0]["pair_count"] == 1
    assert invalid_settings_resp.status_code == 422


@pytest.mark.asyncio
async def test_csv_charset_preview_and_async_job_submission_contracts(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    # Arrange
    cp1252_csv = tmp_path / "cp.csv"
    utf16_csv = tmp_path / "u16.csv"
    cp1252_csv.write_bytes("id,name\n1,café\n".encode("cp1252"))
    utf16_csv.write_bytes("id,name\n1,alice\n".encode("utf-16"))

    try:
        # Act
        cp_preview = await client.post("/api/v1/sources/preview", json={"file_path": str(cp1252_csv)})
        u16_preview = await client.post("/api/v1/sources/preview", json={"file_path": str(utf16_csv)})
        missing_cluster = await client.get("/api/v1/outputs/clusters/missing")
        missing_compare = await client.get("/api/v1/dashboard/compare-models?left_version=a&right_version=b")
        bridges_resp = await client.get("/api/v1/outputs/bridges")
        inc_resp = await client.post(
            "/api/v1/outputs/incremental", json={"source_name": "s", "file_path": str(cp1252_csv)}
        )
        src_resp = await client.post("/api/v1/sources", json={"name": "as", "file_path": str(cp1252_csv)})
        pred_resp = await client.post("/api/v1/predict", json={"mode": "pool", "model_version": "v1"})

        # Assert
        assert "caf" in str(cp_preview.json()["rows"][0]["name"])
        assert u16_preview.json()["rows"][0]["name"] == "alice"
        assert missing_cluster.status_code == 404
        assert missing_compare.status_code == 404
        assert bridges_resp.json() == []
        assert inc_resp.status_code == 202
        assert src_resp.status_code == 202
        assert pred_resp.status_code == 202
    finally:
        job_manager.cancel_store_jobs(temp_project_store)


@pytest.mark.asyncio
async def test_link_only_charts_preflight_and_review_round_contracts(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    # Arrange
    seed_link_only_two_source_project(temp_project_store)
    with temp_project_store.get_sqlite_session() as session:
        round_kw: dict[str, Any] = {
            "label_set_id": "ls1",
            "model_in_version": "v_lo",
            "record_ids_json": ["src_a:1:src_b:1"],
        }
        session.add(LabelSet(id="ls1", name="S", kind="human"))
        session.add(ReviewRound(id="rr1", status="in_progress", **round_kw))
        session.add(ReviewRound(id="rr_p", status="completed", **round_kw))
        session.commit()

    # Act
    unlinkables = await client.get("/api/v1/charts/unlinkables?model_version=v_lo")
    tf_chart = await client.get("/api/v1/charts/tf_adjustment?model_version=v_lo")
    preflight = await client.post("/api/v1/predict/preflight", json={"threshold_match_weight": 3.0})
    auto_label = await client.post("/api/v1/review/rounds/rr1/auto-label")
    with contextlib.closing(temp_project_store.get_duckdb_cursor()) as con:
        con.execute("INSERT INTO scored_pairs VALUES ('src_a', '2', 'src_b', '2', 0.1, 0.52)")
    next_round = await client.post("/api/v1/review/rounds", json={"label_set_id": "ls1", "sample_size": 1})
    with contextlib.closing(temp_project_store.get_duckdb_cursor()) as con:
        con.execute("DROP TABLE scored_pairs")
        con.execute("CREATE TABLE review_pool (unique_id_l VARCHAR)")
    malformed_pool_round = await client.post("/api/v1/review/rounds", json={"label_set_id": "ls1", "sample_size": 1})

    # Assert
    assert unlinkables.json()["kind"] == "unlinkables"
    assert tf_chart.json()["kind"] == "tf_adjustment"
    pf_body = preflight.json()
    assert pf_body["estimated_pairs"] == 1
    assert pf_body["estimated_clusters"] == 1
    assert pf_body["estimated_singletons"] == 2
    assert auto_label.json()["status"] == "ready_to_retrain"
    assert "1" not in " ".join(next_round.json()["record_ids"])
    assert malformed_pool_round.status_code == 422


@pytest.mark.asyncio
async def test_canonical_outputs_cluster_and_dashboard_report_contracts(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    # Arrange & Act
    try:
        exp_resp = await client.post(
            "/api/v1/outputs/export",
            json={"export_type": "clusters", "format": "csv", "destination_path": "exports/canon.csv"},
        )
        pkg_get = await client.get("/api/v1/outputs/model-package")
        cls_resp = await client.post("/api/v1/predict/cluster", json={"threshold": 0.8})
        rep_resp = await client.get("/api/v1/dashboard/report")

        # Assert
        assert exp_resp.status_code == 202
        assert pkg_get.status_code == 200
        assert "model_version" in pkg_get.json()
        assert cls_resp.status_code == 202
        assert rep_resp.status_code == 200
        report = EvaluationReportResponse.model_validate(rep_resp.json())
        assert report.markdown_report.startswith("# FUSE")
        assert "<html" in report.html_report.lower()
    finally:
        job_manager.cancel_store_jobs(temp_project_store)


@pytest.mark.asyncio
async def test_label_submit_and_model_delete_canonicalize_numeric_version(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    # Arrange
    with temp_project_store.get_sqlite_session() as session:
        session.add(LabelSet(id="ls_alias", name="LS Alias", kind="human"))
        session.add(
            ModelVersion(
                version="v1", kind="initial", blocking_hash="h1", settings_json={}, metrics_json={}, applied=True
            )
        )
        session.add(
            ModelVersion(
                version="v9", kind="initial", blocking_hash="h9", settings_json={}, metrics_json={}, applied=False
            )
        )
        session.commit()

    # Act
    lbl_resp = await client.post(
        "/api/v1/review/labels",
        json={
            "label_set_id": "ls_alias",
            "uid_l": "u1",
            "src_l": "s1",
            "uid_r": "u2",
            "src_r": "s1",
            "clerical_match_score": 1.0,
            "model_version": "1",
        },
    )
    unknown_mv_resp = await client.post(
        "/api/v1/review/labels",
        json={
            "label_set_id": "ls_alias",
            "uid_l": "u3",
            "src_l": "s1",
            "uid_r": "u4",
            "src_r": "s1",
            "clerical_match_score": 0.0,
            "model_version": "99",
        },
    )
    del_resp = await client.delete("/api/v1/training/models/9")

    # Assert
    assert lbl_resp.status_code == 200
    assert lbl_resp.json()["status"] == "saved"
    assert unknown_mv_resp.status_code == 200
    assert del_resp.status_code == 200
    assert del_resp.json()["status"] == "deleted"
    with temp_project_store.get_sqlite_session() as session:
        assert session.get(ModelVersion, "v1") is not None
        assert session.get(ModelVersion, "v99") is None
        saved_lbl = session.scalar(select(Label).where(Label.uid_l == "u1", Label.uid_r == "u2"))
        assert saved_lbl is not None
        assert saved_lbl.model_version == "v1"
        unknown_lbl = session.scalar(select(Label).where(Label.uid_l == "u3", Label.uid_r == "u4"))
        assert unknown_lbl is not None
        assert unknown_lbl.model_version is None
        assert session.get(ModelVersion, "v9") is None


@pytest.mark.asyncio
async def test_predict_status_counts_only_completed_job_checkpoints(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    # Arrange
    with temp_project_store.get_sqlite_session() as session:
        session.add(Job(id="j_failed", kind="score_full", status="failed", params_json={"model_version": "v1"}))
        session.flush()
        session.add(
            JobCheckpoint(
                job_id="j_failed",
                step="score",
                chunk_key="c1",
                status="done",
                output_path="out1.parquet",
                row_count=999,
                duration_ms=10,
            )
        )
        session.commit()

    # Act
    failed_only_status = await client.get("/api/v1/predict/status")
    with temp_project_store.get_sqlite_session() as session:
        session.add(Job(id="j_done", kind="score_full", status="done", params_json={"model_version": "v1"}))
        session.flush()
        session.add(
            JobCheckpoint(
                job_id="j_done",
                step="score",
                chunk_key="c2",
                status="done",
                output_path="out2.parquet",
                row_count=123,
                duration_ms=10,
            )
        )
        session.commit()
    completed_status = await client.get("/api/v1/predict/status")

    # Assert
    assert failed_only_status.json()["scored_pairs_count"] == 0
    assert completed_status.json()["scored_pairs_count"] == 123


@pytest.mark.asyncio
async def test_settings_null_seed_fallback_and_febrl3_split_load(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    # Arrange
    cfg = temp_project_store.read_config()
    cfg["seed"] = None
    temp_project_store.write_config(cfg)
    split_dir = tmp_path / "febrl3_split_proj"

    try:
        # Act
        settings_resp = await client.put("/api/v1/projects/settings", json={"name": "Test"})
        status_resp = await client.get("/api/v1/projects/status")
        split_resp = await client.post(
            "/api/v1/projects/datasets/febrl3_link_and_dedupe/load",
            json={"create_or_switch": True, "path": str(split_dir)},
        )

        # Assert
        assert settings_resp.status_code == 200
        assert settings_resp.json()["seed"] == 42
        assert status_resp.json()["is_open"] is True
        assert split_resp.status_code == 200
        split_body = split_resp.json()
        assert split_body["status"] == "loaded"
        assert len(split_body["sources"]) == 2
        active = get_optional_store()
        assert active is not None
        for src_entry in active.read_config()["sources"]:
            src_p = Path(src_entry["file_path"])
            assert (src_p if src_p.is_absolute() else active.project_dir / src_p).exists()
    finally:
        if (active := get_optional_store()) is not None and active is not temp_project_store:
            job_manager.cancel_store_jobs(active)
            active.close()
        set_active_store(temp_project_store)


@pytest.mark.asyncio
async def test_cold_start_preset_load_initializes_store_when_closed(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    # Arrange
    await client.post("/api/v1/projects/close")
    preset_dir = tmp_path / "welcome_preset"

    try:
        # Act
        response = await client.post("/api/v1/projects/datasets/fake_1000/load", json={"path": str(preset_dir)})

        # Assert
        assert response.status_code == 200
        assert response.json()["status"] == "loaded"
    finally:
        if (active := get_optional_store()) is not None and active is not temp_project_store:
            job_manager.cancel_store_jobs(active)
            active.close()
        set_active_store(temp_project_store)


@pytest.mark.asyncio
async def test_mutation_routes_invalidate_charts_and_tables_caches(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    # Arrange
    cache_header = "x-fastapi-cache"
    chart_url = "/api/v1/charts/completeness?source_name=c_inv"
    with contextlib.closing(temp_project_store.get_duckdb_cursor()) as con:
        con.execute("CREATE TABLE src_c_inv (unique_id VARCHAR, fn VARCHAR)")
        con.execute("INSERT INTO src_c_inv VALUES ('1', 'Ada')")
    temp_project_store.write_config({**temp_project_store.read_config(), "sources": [{"name": "c_inv"}]})
    with temp_project_store.get_sqlite_session() as session:
        session.add(ModelVersion(version="v_del_test", kind="initial", blocking_hash="h", applied=False))
        session.add(Job(id="job_test", kind="incremental_match", status="done"))
        session.flush()
        session.add(
            BridgeResolution(
                id="br_test",
                incremental_job_id="job_test",
                uid="uid_test",
                src="src_test",
                candidate_cluster_ids_json=["c1", "c2"],
                status="pending",
            )
        )
        session.commit()

    # Act & Assert — model delete invalidates charts cache
    await client.get(chart_url)
    assert (await client.get(chart_url)).headers.get(cache_header) == "HIT"
    del_resp = await client.delete("/api/v1/training/models/v_del_test")
    assert del_resp.status_code == 200
    assert (await client.get(chart_url)).headers.get(cache_header) == "MISS"

    # Act & Assert — comparisons update invalidates charts cache
    assert (await client.get(chart_url)).headers.get(cache_header) == "HIT"
    cmp_payload = [
        {
            "output_column_name": "fn",
            "comparison_levels": [{"sql_condition": '"fn_l" = "fn_r"'}, {"sql_condition": "ELSE"}],
        }
    ]
    cmp_resp = await client.put("/api/v1/comparisons", json=cmp_payload)
    assert cmp_resp.status_code == 200
    assert (await client.get(chart_url)).headers.get(cache_header) == "MISS"

    # Act & Assert — bridge resolution invalidates tables cache
    await client.get("/api/v1/tables")
    assert (await client.get("/api/v1/tables")).headers.get(cache_header) == "HIT"
    bridge_resp = await client.post("/api/v1/outputs/bridges/br_test/resolve", json={"action": "new_cluster"})
    assert bridge_resp.status_code == 200
    assert (await client.get("/api/v1/tables")).headers.get(cache_header) == "MISS"


@pytest.mark.asyncio
async def test_auto_label_round_retries_transient_sqlite_operational_error(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    with temp_project_store.get_sqlite_session() as session:
        session.add(LabelSet(id="ls_rev", name="LS Rev", kind="human"))
        session.add(ModelVersion(version="v_rev_model", kind="initial", blocking_hash="h", applied=True))
        session.flush()
        session.add(
            ReviewRound(
                id="rr_rev",
                label_set_id="ls_rev",
                model_in_version="v_rev_model",
                status="in_progress",
                record_ids_json=["src_rev:1:src_rev:1"],
            )
        )
        session.commit()
    with contextlib.closing(temp_project_store.get_duckdb_cursor()) as con:
        con.execute("CREATE TABLE src_rev (unique_id VARCHAR, cluster VARCHAR)")
        con.execute("INSERT INTO src_rev VALUES ('1', 'c1')")
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "src_rev", "truth_col": "cluster"}]}
    )

    original_commit = Session.commit
    attempts = 0

    def _flaky_commit(session_self: Session) -> None:
        nonlocal attempts
        if attempts == 0:
            attempts += 1
            raise sqlite3.OperationalError("database is locked")
        original_commit(session_self)

    monkeypatch.setattr(Session, "commit", _flaky_commit)

    # Act
    response = await client.post("/api/v1/review/rounds/rr_rev/auto-label")

    # Assert
    assert response.status_code == 200
    assert response.json()["status"] == "ready_to_retrain"
    assert attempts == 1


@pytest.mark.asyncio
async def test_dashboard_kpis_empty_label_set_does_not_leak_other_labels(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    # Arrange
    seed_isolated_label_sets(temp_project_store)
    with contextlib.closing(temp_project_store.get_duckdb_cursor()) as con:
        con.execute("CREATE TABLE src_iso (unique_id VARCHAR, fn VARCHAR)")
        con.execute("INSERT INTO src_iso VALUES ('1', 'Ada'), ('2', 'Ada')")
        con.execute(
            "CREATE TABLE scored_pairs AS SELECT 'src_iso' AS source_dataset_l, '1' AS unique_id_l, 'src_iso' AS source_dataset_r, '2' AS unique_id_r, 3.0::DOUBLE AS match_weight, 0.88::DOUBLE AS match_probability"
        )
    with temp_project_store.get_sqlite_session() as session:
        session.add(
            ModelVersion(
                version="v_empty_ls",
                kind="em",
                blocking_hash="h",
                applied=True,
                label_set_id="ls_empty",
                threshold_weight=0.0,
                settings_json={"link_type": "dedupe_only", "unique_id_column_name": "unique_id"},
            )
        )
        session.add(
            ModelVersion(
                version="v_populated_ls",
                kind="em",
                blocking_hash="h",
                applied=False,
                label_set_id="ls_has_labels",
                threshold_weight=0.0,
                settings_json={"link_type": "dedupe_only", "unique_id_column_name": "unique_id"},
            )
        )
        session.commit()

    # Act
    empty_resp = await client.get("/api/v1/dashboard/kpis?model_version=v_empty_ls")
    populated_resp = await client.get("/api/v1/dashboard/kpis?model_version=v_populated_ls")

    # Assert
    assert empty_resp.status_code == 200
    assert populated_resp.status_code == 200
    assert empty_resp.json()["precision"] == 0.0
    assert populated_resp.json()["precision"] == 1.0


def test_migrated_deps_helper_contracts(tmp_path: Path) -> None:
    # Arrange, Act & Assert
    verify_deps_config_models_and_none_uids(tmp_path)
    verify_fetch_records_explicit_cfg_and_aliases()


@pytest.mark.asyncio
async def test_create_review_round_uses_preferred_uid_over_decoy_id_columns(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    # Arrange
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "unique_id_column_name": "person_ref",
            "sources": [{"name": "src_cust", "unique_id_col": "person_ref"}],
        }
    )
    with contextlib.closing(temp_project_store.get_duckdb_cursor()) as con:
        con.execute(
            "CREATE TABLE scored_pairs AS SELECT 'src_cust' AS source_dataset_l, 'src_cust' AS source_dataset_r, "
            "'DECOY_L' AS id_l, 'DECOY_R' AS id_r, 'PREF_1' AS person_ref_l, 'PREF_2' AS person_ref_r, "
            "0.5::DOUBLE AS match_weight, 0.6::DOUBLE AS match_probability"
        )
    with temp_project_store.get_sqlite_session() as session:
        session.add(LabelSet(id="ls_pref_uid", name="LS Pref UID", kind="human"))
        session.add(
            ModelVersion(
                version="v_pref_uid",
                kind="em",
                blocking_hash="h_pref",
                applied=True,
                threshold_weight=0.0,
                settings_json={},
            )
        )
        session.commit()

    # Act
    response = await client.post("/api/v1/review/rounds", json={"label_set_id": "ls_pref_uid", "sample_size": 1})
    body = response.json()

    # Assert
    assert response.status_code == 200
    assert body["record_ids"] in (["src_cust:PREF_1:src_cust:PREF_2"], ["src_cust:PREF_2:src_cust:PREF_1"])
    cand_pq = temp_project_store.project_dir / "review" / f"round_{body['id']}_candidates.parquet"
    assert cand_pq.is_file()
    assert pq.ParquetFile(cand_pq).metadata.num_rows == 1


@pytest.mark.asyncio
async def test_dashboard_curves_and_report_use_custom_uid_over_decoy_columns(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    # Arrange
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "unique_id_column_name": "record_ref",
            "sources": [{"name": "src_pr", "unique_id_col": "record_ref"}],
        }
    )
    with contextlib.closing(temp_project_store.get_duckdb_cursor()) as con:
        con.execute(
            "CREATE TABLE scored_pairs AS "
            "SELECT 'src_pr' AS source_dataset_l, 'src_pr' AS source_dataset_r, 'JK_1' AS join_key_l, 'JK_2' AS join_key_r, "
            "'DID_1' AS decoy_id_l, 'DID_2' AS decoy_id_r, 'REC_1' AS record_ref_l, 'REC_2' AS record_ref_r, "
            "3.5::DOUBLE AS match_weight, 0.92::DOUBLE AS match_probability "
            "UNION ALL "
            "SELECT 'src_pr', 'src_pr', 'JK_3', 'JK_4', 'DID_3', 'DID_4', 'REC_3', 'REC_4', -2.5::DOUBLE, 0.15::DOUBLE"
        )
    with temp_project_store.get_sqlite_session() as session:
        session.add(LabelSet(id="ls_pr_cust", name="LS PR Custom", kind="human"))
        session.flush()
        session.add(
            ModelVersion(
                version="v_pr_cust",
                kind="em",
                blocking_hash="h_pr",
                applied=True,
                label_set_id="ls_pr_cust",
                settings_json={"link_type": "dedupe_only", "unique_id_column_name": "record_ref"},
            )
        )
        session.add(
            Label(
                label_set_id="ls_pr_cust",
                uid_l="REC_1",
                src_l="src_pr",
                uid_r="REC_2",
                src_r="src_pr",
                clerical_match_score=1.0,
                reviewer="human",
                queue_source="manual",
            )
        )
        session.add(
            Label(
                label_set_id="ls_pr_cust",
                uid_l="REC_3",
                src_l="src_pr",
                uid_r="REC_4",
                src_r="src_pr",
                clerical_match_score=0.0,
                reviewer="human",
                queue_source="manual",
            )
        )
        session.commit()

    # Act
    curves_resp = await client.get("/api/v1/dashboard/curves?model_version=v_pr_cust")
    report_resp = await client.get("/api/v1/dashboard/report?model_version=v_pr_cust")
    curves_body = curves_resp.json()

    # Assert
    assert curves_resp.status_code == 200
    assert len(curves_body["precision_recall"]) >= 2
    assert len(curves_body["roc"]) >= 2
    assert report_resp.status_code == 200
    report = EvaluationReportResponse.model_validate(report_resp.json())
    assert report.kpis.precision == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_outputs_clusters_pagination_and_min_density_contracts(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    # Arrange
    from fused_engine.schemas.review_outputs import ClusterSummaryItem

    with contextlib.closing(temp_project_store.get_duckdb_cursor()) as con:
        con.execute(
            "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO clusters VALUES ('c_dense', '1'), ('c_dense', '2'), ('c_sparse', '3'), ('c_sparse', '4'), ('c_sparse', '5'), ('c_single', '6'); "
            "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO scored_pairs VALUES ('1', '2', 4.0), ('3', '4', 4.0)"
        )

    # Act
    page_resp = await client.get("/api/v1/outputs/clusters", params={"limit": 2, "offset": 1})
    filt_resp = await client.get("/api/v1/outputs/clusters", params={"min_density": 0.8, "limit": 2, "offset": 0})
    bad_offset = await client.get("/api/v1/outputs/clusters", params={"offset": -1})
    bad_density = await client.get("/api/v1/outputs/clusters", params={"min_density": 1.5})

    # Assert
    assert page_resp.status_code == 200
    page_items = [ClusterSummaryItem.model_validate(item) for item in page_resp.json()]
    assert [item.cluster_id for item in page_items] == ["c_dense", "c_single"]
    assert filt_resp.status_code == 200
    filt_items = [ClusterSummaryItem.model_validate(item) for item in filt_resp.json()]
    assert [item.cluster_id for item in filt_items] == ["c_dense", "c_single"]
    assert bad_offset.status_code == 422
    assert "application/problem+json" in bad_offset.headers.get("content-type", "")
    assert bad_density.status_code == 422
    assert "application/problem+json" in bad_density.headers.get("content-type", "")
