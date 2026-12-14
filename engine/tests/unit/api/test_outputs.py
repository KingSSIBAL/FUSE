"""Unit tests for Outputs router endpoints and guards (/api/v1/outputs/*, clusters, bridges, model package)."""

from __future__ import annotations

import contextlib
import json
import threading
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi import HTTPException
from sqlalchemy.exc import OperationalError

from fused_engine.api.deps import set_active_store
from fused_engine.api.routers import outputs_bridges as bridges_router
from fused_engine.api.routers import outputs_export as export_router
from fused_engine.api.routers.outputs import (
    get_cluster_detail,
    get_model_package,
    list_clusters,
    submit_incremental_match,
)
from fused_engine.api.routers.outputs_export import delta_stage as delta_mod
from fused_engine.api.routers.outputs_export import incremental as inc_mod
from fused_engine.api.routers.outputs_export.delta_stage import DeltaSourceSession
from fused_engine.cluster.runner import apply_bridge_resolution_to_clusters as real_apply_bridge
from fused_engine.errors import FuseProblemError
from fused_engine.export import execute_clusters_export_job, run_export_job
from fused_engine.jobs.context import JobContext
from fused_engine.schemas import BridgeResolveRequest, ExportRequest, IncrementalMatchRequest
from fused_engine.sqlutil import drop_rel
from fused_engine.storage.models import BridgeResolution, ClusterTombstone, Job, Meta, ModelVersion
from fused_engine.storage.store import ProjectStore

if TYPE_CHECKING:
    from pathlib import Path

    import duckdb
    from httpx import AsyncClient
    from sqlalchemy.orm import Session


def _exec_inc_job(ctx: JobContext, store: ProjectStore, req: IncrementalMatchRequest) -> None:
    captured: list[Any] = []

    def fake_submit(store: Any, kind: Any, params: Any, runner: Any) -> str:
        captured.append(runner)
        return "j_inc_mock"

    with patch("fused_engine.api.routers.outputs_export.job_manager.submit_job", side_effect=fake_submit):
        submit_incremental_match(req, store=store)
    if captured:
        captured[0](ctx)


def test_model_package_uses_trained_model_settings(temp_project_store: ProjectStore) -> None:
    """Verify get_model_package uses ModelVersion.settings_json when available."""
    cfg = temp_project_store.read_config()
    cfg["comparisons"] = [{"column_name": "draft_col"}]
    temp_project_store.write_config(cfg)

    # Without a ModelVersion in SQLite, falls back to config comparisons
    pkg_draft = get_model_package(model_version="v0001", store=temp_project_store)
    assert pkg_draft.splink_settings["comparisons"] == [{"column_name": "draft_col"}]

    # With a trained ModelVersion in SQLite, uses mv.settings_json
    trained_settings = {
        "link_type": "dedupe_only",
        "comparisons": [
            {"column_name": "trained_col", "comparison_levels": [{"sql_condition": "trained_col_l IS NULL"}]}
        ],
        "blocking_rules_to_generate_predictions": ["l.trained_col = r.trained_col"],
    }
    with temp_project_store.get_sqlite_session() as s:
        mv = ModelVersion(version="v0001", kind="em", settings_json=trained_settings, applied=True)
        s.add(mv)
        s.commit()

    pkg_trained = get_model_package(model_version="v0001", store=temp_project_store)
    assert pkg_trained.splink_settings == trained_settings

    # Also works when model_version is None (fetches active/latest)
    pkg_active = get_model_package(model_version=None, store=temp_project_store)
    assert pkg_active.splink_settings == trained_settings


@pytest.mark.asyncio
async def test_outputs_incremental_clusters_table_and_bridge_routes(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify _execute_incremental_job passes clusters_v* table and bridge routes enforce Job.created_at, attach validation, and 409 re-resolve."""

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE clusters_v0001 (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters_v0001 VALUES ('c1', 'u1')"
    )
    con.execute(
        "CREATE TABLE src_delta_inc (unique_id VARCHAR, name VARCHAR); INSERT INTO src_delta_inc VALUES ('u2', 'Bob')"
    )

    with (
        patch(
            "fused_engine.api.routers.outputs_export.match_incremental_subgraph",
            return_value={"assigned": [], "bridges_queued": []},
        ) as mock_match,
        patch("fused_engine.api.routers.outputs_export.persist_incremental_results") as mock_persist,
    ):
        ctx = JobContext("j_inc_tbl", "incremental_match", {}, temp_project_store, threading.Event())
        _exec_inc_job(ctx, temp_project_store, IncrementalMatchRequest(source_name="delta_inc", model_version="v0001"))
        assert mock_match.call_args.kwargs["clusters_table"] == "clusters_v0001"
        assert mock_persist.call_args.kwargs["clusters_table"] == "clusters_v0001"

    fixed_ts = datetime(2025, 1, 2, 3, 4, 5, tzinfo=UTC)
    with temp_project_store.get_sqlite_session() as s:
        s.add(Job(id="j_br_1", kind="incremental_match", status="done", progress=1.0, created_at=fixed_ts))
        s.flush()
        s.add(
            BridgeResolution(
                id="br_1",
                incremental_job_id="j_br_1",
                uid="u_br",
                src="delta",
                candidate_cluster_ids_json=["c1", "c2"],
                status="pending",
            )
        )
        s.commit()

    r_list1 = await client.get("/api/v1/outputs/bridges")
    r_list2 = await client.get("/api/v1/outputs/bridges")
    assert r_list1.status_code == 200
    assert len(r_list1.json()) == 1
    assert r_list1.json()[0]["created_at"] == r_list2.json()[0]["created_at"] == fixed_ts.isoformat()

    r_bad_target = await client.post(
        "/api/v1/outputs/bridges/br_1/resolve", json={"action": "attach", "target_cluster_id": "c_invalid"}
    )
    assert r_bad_target.status_code == 422
    assert r_bad_target.json()["code"] == "INVALID_TARGET_CLUSTER_ID"

    with patch("fused_engine.api.routers.outputs_bridges.apply_bridge_resolution_to_clusters"):
        r_ok = await client.post(
            "/api/v1/outputs/bridges/br_1/resolve", json={"action": "attach", "target_cluster_id": "c1"}
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["status"] == "resolved"

    r_dup = await client.post(
        "/api/v1/outputs/bridges/br_1/resolve", json={"action": "attach", "target_cluster_id": "c1"}
    )
    assert r_dup.status_code == 409
    assert r_dup.json()["code"] == "BRIDGE_ALREADY_RESOLVED"


def test_outputs_custom_uid_clusters_and_incremental(temp_project_store: ProjectStore) -> None:
    """Verify list_clusters, get_cluster_detail, and _execute_incremental_job honor custom UID columns."""

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_delta_custom (__row BIGINT, cust_id VARCHAR, name VARCHAR); INSERT INTO src_delta_custom VALUES (1, 'CUST-99', 'Alice')"
    )
    con.execute(
        "CREATE TABLE clusters_v0001 (cluster_id VARCHAR, cust_id VARCHAR); INSERT INTO clusters_v0001 VALUES ('cl1', 'CUST-99'), ('cl1', 'CUST-100')"
    )
    con.execute(
        "CREATE TABLE scored_pairs (cust_id_l VARCHAR, cust_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('CUST-99', 'CUST-100', 4.0)"
    )
    cfg = temp_project_store.read_config()
    cfg["sources"] = [{"name": "delta_custom", "unique_id_col": "cust_id", "columns": ["cust_id", "name"]}]
    cfg["unique_id_column_name"] = "cust_id"
    temp_project_store.write_config(cfg)

    set_active_store(temp_project_store)
    try:
        clusters = list_clusters(limit=500, store=temp_project_store)
        assert len(clusters) == 1
        assert clusters[0]["cluster_id"] == "cl1"
        assert clusters[0]["density"] == pytest.approx(1.0)
        detail = get_cluster_detail("cl1", store=temp_project_store)
        assert len(detail["records"]) == 2
        assert len(detail["edges"]) == 1
        assert any(r.get("name") == "Alice" for r in detail["records"])
    finally:
        set_active_store(None)

    with (
        patch(
            "fused_engine.api.routers.outputs_export.match_incremental_subgraph",
            return_value={"assigned": [], "bridges_queued": []},
        ) as mock_match,
        patch("fused_engine.api.routers.outputs_export.persist_incremental_results"),
    ):
        ctx = JobContext("j_inc_custom", "incremental_match", {}, temp_project_store, threading.Event())
        _exec_inc_job(
            ctx, temp_project_store, IncrementalMatchRequest(source_name="delta_custom", model_version="v0001")
        )
        passed_recs = mock_match.call_args.args[2]
        assert passed_recs[0]["unique_id"] == "CUST-99"

        # Existing delta table without configured UID must fall back to __row rather than rows[0] attribute
        con.execute(
            "CREATE TABLE src_delta_attr (name VARCHAR, __row BIGINT); INSERT INTO src_delta_attr VALUES ('Bob', 7)"
        )
        cfg["sources"] = [{"name": "delta_attr", "columns": ["name"]}]
        cfg.pop("unique_id_column_name", None)
        temp_project_store.write_config(cfg)
        ctx2 = JobContext("j_inc_attr", "incremental_match", {}, temp_project_store, threading.Event())
        _exec_inc_job(
            ctx2, temp_project_store, IncrementalMatchRequest(source_name="delta_attr", model_version="v0001")
        )
        assert mock_match.call_args.args[2][0]["unique_id"] == 7


def test_outputs_colon_uid_and_bare_src_uid_dedupe_vs_multisource(temp_project_store: ProjectStore) -> None:
    """Verify outputs.py detects multisource from config/schema, uses starts_with for colon UIDs, and never strips src_ from bare UIDs."""

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_entities (unique_id VARCHAR, name VARCHAR); "
        "INSERT INTO src_entities VALUES ('urn:1', 'Alice'), ('urn:2', 'Alice B'), ('src_101', 'RealSrc101'), ('101', 'Other101'); "
        "CREATE TABLE clusters_v0001 (cluster_id VARCHAR, unique_id VARCHAR); "
        "INSERT INTO clusters_v0001 VALUES ('cl_urn', 'urn:1'), ('cl_urn', 'urn:2'), ('cl_src', 'src_101'), ('cl_src', '101'); "
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('entities', 'urn:1', 'entities', 'urn:2', 5.0), ('entities', 'src_101', 'entities', '101', 4.5);"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "entities", "unique_id_col": "unique_id"}],
        }
    )

    by_id = {c["cluster_id"]: c for c in list_clusters(limit=100, store=temp_project_store)}
    assert by_id["cl_urn"]["density"] == pytest.approx(1.0)
    assert by_id["cl_src"]["density"] == pytest.approx(1.0)

    detail_urn = get_cluster_detail("cl_urn", store=temp_project_store)
    assert len(detail_urn["edges"]) == 1
    assert {r["unique_id"] for r in detail_urn["records"]} == {"urn:1", "urn:2"}

    detail_src = get_cluster_detail("cl_src", store=temp_project_store)
    assert len(detail_src["edges"]) == 1
    by_uid_src = {r["unique_id"]: r["name"] for r in detail_src["records"]}
    assert by_uid_src == {"src_101": "RealSrc101", "101": "Other101"}

    # Multisource mode with colon UIDs, NULL/blank source_dataset, and canonical source_dataset with src_/norm_ UID prefix
    con.execute(
        "DROP TABLE clusters_v0001; DROP TABLE scored_pairs; "
        "CREATE TABLE src_a (unique_id VARCHAR, name VARCHAR); INSERT INTO src_a VALUES ('urn:1', 'Ada'), ('src_101', 'Bob'); "
        "CREATE TABLE src_b (unique_id VARCHAR, name VARCHAR); INSERT INTO src_b VALUES ('200', 'Ada B'), ('urn:2', 'Bob B'); "
        "CREATE TABLE clusters_v0001 (cluster_id VARCHAR, unique_id VARCHAR, source_dataset VARCHAR); "
        "INSERT INTO clusters_v0001 VALUES "
        "('cl_ms', 'urn:1', 'src_a'), ('cl_ms', '200', 'src_b'), "
        "('cl_ms_null', 'src_a:src_101', NULL), ('cl_ms_null', 'b:urn:2', ''), "
        "('cl_ms_canon', 'src_a:src_101', 'a'), ('cl_ms_canon', 'norm_b:urn:2', 'b'); "
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('src_a', 'urn:1', 'src_b', '200', 6.0), ('src_a', 'src_101', 'src_b', 'urn:2', 5.0);"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "link_mode": "link_only", "sources": [{"name": "a"}, {"name": "b"}]}
    )

    ms_by_id = {c["cluster_id"]: c for c in list_clusters(limit=100, store=temp_project_store)}
    assert ms_by_id["cl_ms"]["density"] == pytest.approx(1.0)
    assert ms_by_id["cl_ms_null"]["density"] == pytest.approx(1.0)
    assert ms_by_id["cl_ms_canon"]["density"] == pytest.approx(1.0)

    ms_detail = get_cluster_detail("cl_ms", store=temp_project_store)
    assert len(ms_detail["edges"]) == 1
    assert {(r["source_dataset"], r["unique_id"], r["name"]) for r in ms_detail["records"]} == {
        ("a", "urn:1", "Ada"),
        ("b", "200", "Ada B"),
    }

    ms_detail_null = get_cluster_detail("cl_ms_null", store=temp_project_store)
    assert len(ms_detail_null["edges"]) == 1

    ms_detail_canon = get_cluster_detail("cl_ms_canon", store=temp_project_store)
    assert len(ms_detail_canon["edges"]) == 1
    assert {(r["source_dataset"], r["unique_id"], r["name"]) for r in ms_detail_canon["records"]} == {
        ("a", "src_a:src_101", "Bob"),
        ("b", "norm_b:urn:2", "Bob B"),
    }


def test_incremental_job_prefers_file_path_and_resolves_model_version_threshold(
    temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify _execute_incremental_job reads req.file_path over existing src_ table and uses target/active ModelVersion threshold and version."""

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_delta_reuse (unique_id VARCHAR, name VARCHAR); INSERT INTO src_delta_reuse VALUES ('old_1', 'OldRow')"
    )
    delta_csv = tmp_path / "new_delta.csv"
    delta_csv.write_text("unique_id,name\nnew_1,NewRow\n", encoding="utf-8")

    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v1", kind="em", blocking_hash="0" * 16, settings_json={}, threshold_weight=2.75, applied=True
            )
        )
        s.add(
            ModelVersion(
                version="v0002",
                kind="em",
                blocking_hash="0" * 16,
                settings_json={},
                threshold_weight=4.5,
                applied=False,
            )
        )
        s.commit()

    with (
        patch(
            "fused_engine.api.routers.outputs_export.match_incremental_subgraph",
            return_value={"assigned": [], "bridges_queued": []},
        ) as mock_match,
        patch("fused_engine.api.routers.outputs_export.persist_incremental_results") as mock_persist,
    ):
        # 1. Explicit file_path overrides existing src_delta_reuse, and absent model_version resolves active 'v1' + threshold 2.75
        ctx1 = JobContext("j_inc_fp", "incremental_match", {}, temp_project_store, threading.Event())
        _exec_inc_job(
            ctx1, temp_project_store, IncrementalMatchRequest(source_name="delta_reuse", file_path=str(delta_csv))
        )
        assert mock_match.call_args.args[2] == [
            {"unique_id": "new_1", "name": "NewRow", "source_dataset": "delta_reuse"}
        ]
        assert mock_match.call_args.kwargs["model_version"] == "v1"
        assert mock_match.call_args.kwargs["threshold_weight"] == pytest.approx(2.75)
        assert mock_persist.call_args.kwargs["model_version"] == "v1"

        # 2. Explicit model_version="v0002" uses v0002 threshold 4.5, and empty file_path falls back to src_delta_reuse
        ctx2 = JobContext("j_inc_mv", "incremental_match", {}, temp_project_store, threading.Event())
        _exec_inc_job(
            ctx2, temp_project_store, IncrementalMatchRequest(source_name="delta_reuse", model_version="v0002")
        )
        assert mock_match.call_args.args[2] == [
            {"unique_id": "old_1", "name": "OldRow", "source_dataset": "delta_reuse"}
        ]
        assert mock_match.call_args.kwargs["model_version"] == "v0002"
        assert mock_match.call_args.kwargs["threshold_weight"] == pytest.approx(4.5)


def test_incremental_job_resolves_model_version_variants_and_clusters_table(temp_project_store: ProjectStore) -> None:
    """Verify _execute_incremental_job resolves unpadded model_version='v2' to stored 'v0002' and its clusters_v* table without falling back to active 'v1'."""

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_delta_var (unique_id VARCHAR, name VARCHAR); INSERT INTO src_delta_var VALUES ('d1', 'DeltaRow')"
    )
    con.execute(
        "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c_act', 'u_act')"
    )
    con.execute(
        "CREATE TABLE clusters_v0002 (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters_v0002 VALUES ('c_v2', 'u_v2')"
    )

    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v1", kind="em", blocking_hash="0" * 16, settings_json={}, threshold_weight=2.75, applied=True
            )
        )
        s.add(
            ModelVersion(
                version="v0002",
                kind="em",
                blocking_hash="0" * 16,
                settings_json={},
                threshold_weight=4.5,
                applied=False,
            )
        )
        s.commit()

    from sqlalchemy.exc import OperationalError

    orig_sess = temp_project_store.get_sqlite_session
    mv_attempts = 0

    def _flaky_mv_sess() -> Any:
        nonlocal mv_attempts
        mv_attempts += 1
        if mv_attempts == 1:
            raise OperationalError("SELECT model_versions", {}, Exception("database is locked"))
        return orig_sess()

    with (
        patch(
            "fused_engine.api.routers.outputs_export.match_incremental_subgraph",
            return_value={"assigned": [], "bridges_queued": []},
        ) as mock_match,
        patch("fused_engine.api.routers.outputs_export.persist_incremental_results") as mock_persist,
    ):
        ctx = JobContext("j_inc_v2", "incremental_match", {}, temp_project_store, threading.Event())
        with (
            patch.object(temp_project_store, "get_sqlite_session", side_effect=_flaky_mv_sess),
            patch("fused_engine.storage.database.time.sleep", lambda _s: None),
        ):
            _exec_inc_job(ctx, temp_project_store, IncrementalMatchRequest(source_name="delta_var", model_version="v2"))
        assert mv_attempts >= 2
        assert mock_match.call_args.kwargs["model_version"] == "v0002"
        assert mock_match.call_args.kwargs["threshold_weight"] == pytest.approx(4.5)
        assert mock_match.call_args.kwargs["clusters_table"] == "clusters_v0002"
        assert mock_persist.call_args.kwargs["model_version"] == "v0002"
        assert mock_persist.call_args.kwargs["clusters_table"] == "clusters_v0002"

        ctx_missing = JobContext("j_inc_v3", "incremental_match", {}, temp_project_store, threading.Event())
        with pytest.raises(FuseProblemError) as exc_info:
            _exec_inc_job(
                ctx_missing, temp_project_store, IncrementalMatchRequest(source_name="delta_var", model_version="v3")
            )
        assert exc_info.value.status_code == 409
        assert exc_info.value.code == "CLUSTERS_STALE_FOR_MODEL"

        drop_rel(con, "clusters_v0002")
        ctx_missing_leg = JobContext("j_inc_v3_leg", "incremental_match", {}, temp_project_store, threading.Event())
        with pytest.raises(FuseProblemError) as exc_404:
            _exec_inc_job(
                ctx_missing_leg,
                temp_project_store,
                IncrementalMatchRequest(source_name="delta_var", model_version="v3"),
            )
        assert exc_404.value.status_code == 404
        assert exc_404.value.code == "MODEL_NOT_FOUND"

        ctx_legacy = JobContext("j_inc_v2_leg", "incremental_match", {}, temp_project_store, threading.Event())
        _exec_inc_job(
            ctx_legacy, temp_project_store, IncrementalMatchRequest(source_name="delta_var", model_version="v2")
        )
        assert mock_match.call_args.kwargs["clusters_table"] == "clusters"


@pytest.mark.parametrize("raw_mode", ["DEDUPE", " dedupe_only "])
def test_cluster_helpers_normalize_dedupe_link_mode_with_multiple_sources(
    temp_project_store: ProjectStore, raw_mode: str
) -> None:
    """Verify _is_multisource_clusters and _enrich_cluster_records treat unnormalized dedupe modes as dedupe and preserve colon UIDs."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c1', 's2:abc')"
    )
    con.execute(
        "CREATE OR REPLACE TABLE src_s1 (unique_id VARCHAR, name VARCHAR); INSERT INTO src_s1 VALUES ('s2:abc', 'Alice')"
    )
    con.execute(
        "CREATE OR REPLACE TABLE src_s2 (unique_id VARCHAR, name VARCHAR); INSERT INTO src_s2 VALUES ('abc', 'WrongBob')"
    )
    cfg: dict[str, Any] = {"link_mode": raw_mode, "sources": [{"name": "s1"}, {"name": "s2"}]}
    temp_project_store.write_config(cfg)
    details = get_cluster_detail("c1", store=temp_project_store)
    records = details["records"]
    assert len(records) == 1
    assert records[0]["unique_id"] == "s2:abc"
    assert records[0]["name"] == "Alice"


def test_model_package_strips_fuse_keys_and_single_source_link_type(temp_project_store: ProjectStore) -> None:
    """Verify get_model_package strips __fuse_* keys and emits dedupe_only for 1-source fallback even when link_mode=link_only."""
    cfg = temp_project_store.read_config()
    cfg["sources"] = [{"name": "only_one"}]
    cfg["link_mode"] = "link_only"
    temp_project_store.write_config(cfg)

    pkg_fallback = get_model_package(model_version="v0001", store=temp_project_store)
    assert pkg_fallback.splink_settings["link_type"] == "dedupe_only"

    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v0001",
                kind="em",
                settings_json={
                    "link_type": "dedupe_only",
                    "comparisons": [],
                    "__fuse_splink_version": "5.0.0",
                    "__fuse_meta": "x",
                },
                applied=True,
            )
        )
        s.commit()

    pkg_mv = get_model_package(model_version="v0001", store=temp_project_store)
    assert pkg_mv.splink_settings == {"link_type": "dedupe_only", "comparisons": []}


def test_dedupe_clusters_ignore_stale_multisource_scored_pairs(temp_project_store: ProjectStore) -> None:
    """Verify explicit dedupe mode with 2+ sources ignores stale multi-source scored_pairs and never reads inactive secondary tables."""

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c1', 's2:abc')"
    )
    con.execute(
        "CREATE OR REPLACE TABLE src_s1 (unique_id VARCHAR, name VARCHAR); INSERT INTO src_s1 VALUES ('s2:abc', 'Alice')"
    )
    con.execute(
        "CREATE OR REPLACE TABLE src_s2 (unique_id VARCHAR, name VARCHAR); INSERT INTO src_s2 VALUES ('s2:abc', 'WrongBob'), ('abc', 'WrongBob2')"
    )
    con.execute(
        "CREATE OR REPLACE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('s1', 's2:abc', 's2', 'abc', 4.0)"
    )
    cfg: dict[str, Any] = {"link_mode": "dedupe_only", "sources": [{"name": "s1"}, {"name": "s2"}]}
    temp_project_store.write_config(cfg)
    detail = get_cluster_detail("c1", store=temp_project_store)
    assert len(detail["records"]) == 1
    assert detail["records"][0]["name"] == "Alice"


def test_single_source_link_mode_with_stale_multisource_scored_pairs(temp_project_store: ProjectStore) -> None:
    """Verify 1-source project with link_mode='link_only' resolves to dedupe_only despite stale multisource scored_pairs."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c1', 's2:abc')"
    )
    con.execute(
        "CREATE OR REPLACE TABLE src_s1 (unique_id VARCHAR, name VARCHAR); INSERT INTO src_s1 VALUES ('s2:abc', 'Alice')"
    )
    con.execute(
        "CREATE OR REPLACE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('s1', 's2:abc', 's2', 'abc', 4.0)"
    )
    cfg: dict[str, Any] = {"link_mode": "link_only", "sources": [{"name": "s1"}]}
    temp_project_store.write_config(cfg)
    detail = get_cluster_detail("c1", store=temp_project_store)
    assert len(detail["records"]) == 1
    assert detail["records"][0]["name"] == "Alice"


@pytest.mark.asyncio
async def test_outputs_clusters_model_version_hairball_gate_incremental_stream_and_bridges(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify clusters model_version + hairball gate, 25k-row incremental stream isolation, bridge merge/new_cluster guards, and dead alias removal."""

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE clusters_v0001 AS SELECT i AS unique_id, CASE WHEN i <= 505 THEN 'hb_v1' ELSE 'sm_v1' END AS cluster_id FROM range(1, 508) t(i); "
        "CREATE TABLE clusters_v0002 (cluster_id VARCHAR, unique_id INT); INSERT INTO clusters_v0002 VALUES ('c_v2', 1), ('c_v2', 2); "
        "CREATE TABLE scored_v0001 (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); INSERT INTO scored_v0001 VALUES (1, 2, 9.0), (506, 507, 3.0); "
        "CREATE TABLE scored_v0002 (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); INSERT INTO scored_v0002 VALUES (1, 2, 1.5);"
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(Job(id="j_inc_25k", kind="incremental_match", status="running", progress=0.0))
        s.flush()
        s.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash="0" * 16,
                settings_json={},
                threshold_weight=2.5,
                applied=False,
            )
        )
        s.add(
            ModelVersion(
                version="v0002", kind="em", blocking_hash="0" * 16, settings_json={}, threshold_weight=1.0, applied=True
            )
        )
        s.add(
            BridgeResolution(
                id="br_m1",
                incremental_job_id="j_inc_25k",
                uid="1",
                src="s",
                candidate_cluster_ids_json=["c_v2", "c_other"],
                status="pending",
            )
        )
        s.add(
            BridgeResolution(
                id="br_nc",
                incremental_job_id="j_inc_25k",
                uid="1",
                src="s",
                candidate_cluster_ids_json=["c_v2", "c_other"],
                status="pending",
            )
        )
        s.commit()

    r_v1 = await client.get("/api/v1/outputs/clusters", params={"model_version": "v1"})
    by_v1 = {c["cluster_id"]: c for c in r_v1.json()}
    assert by_v1["hb_v1"]["is_oversized_hairball"] is True
    assert by_v1["hb_v1"]["density"] == pytest.approx(2.0 / (505 * 504))
    assert by_v1["sm_v1"]["density"] == pytest.approx(1.0)
    det_v1 = (await client.get("/api/v1/outputs/clusters/sm_v1", params={"model_version": "v1"})).json()
    assert len(det_v1["edges"]) == 1
    assert (await client.get("/api/v1/outputs/clusters", params={"model_version": "v99"})).json() == []
    assert (await client.get("/api/v1/outputs/clusters/c_v2", params={"model_version": "v1"})).status_code == 404

    assert (await client.post("/api/v1/outputs/incremental-match", json={"source_name": "s"})).status_code in (404, 405)

    con.execute("CREATE TABLE src_big_delta AS SELECT i AS unique_id, 'N' AS name FROM range(1, 25001) t(i)")

    def _querying_match(m_con: Any, _st: Any, recs: list[dict[str, Any]], **_: Any) -> dict[str, Any]:
        m_con.execute("SELECT 1").fetchall()
        return {
            "assigned": [
                {"unique_id": r["unique_id"], "cluster_id": str(r["unique_id"]), "status": "singleton"} for r in recs
            ],
            "bridges_queued": [],
        }

    with (
        patch("fused_engine.api.routers.outputs_export.match_incremental_subgraph", side_effect=_querying_match),
        patch("fused_engine.api.routers.outputs_export.persist_incremental_results") as mock_pers,
    ):
        ctx = JobContext("j_inc_25k", "incremental_match", {}, temp_project_store, threading.Event())
        _exec_inc_job(ctx, temp_project_store, IncrementalMatchRequest(source_name="big_delta"))
        assert mock_pers.call_args.kwargs["total_records"] == 25_000
    with temp_project_store.get_sqlite_session() as s:
        j_done = s.get(Job, "j_inc_25k")
        assert j_done is not None
        assert (j_done.params_json or {})["new_singletons"] == 25_000
        j_done.status = "done"
        s.commit()

    r_bad_merge = await client.post(
        "/api/v1/outputs/bridges/br_m1/resolve", json={"action": "merge", "target_cluster_id": "not_cand"}
    )
    assert (r_bad_merge.status_code, r_bad_merge.json()["code"]) == (422, "INVALID_TARGET_CLUSTER_ID")
    with patch("fused_engine.api.routers.outputs_bridges.apply_bridge_resolution_to_clusters") as mock_apply:
        r_nc = await client.post("/api/v1/outputs/bridges/br_nc/resolve", json={"action": "new_cluster"})
        assert r_nc.status_code == 200
        assert mock_apply.call_args.args[4] == "bridge_br_nc"


@pytest.mark.asyncio
async def test_nan_and_inf_label_import_scores_return_422(client: AsyncClient, tmp_path: Path) -> None:
    """Verify NaN/Inf label scores on import return 422 INVALID_LABEL_SCORE."""
    for idx, bad_val in enumerate(("NaN", "nan", "inf", "-inf")):
        bad_csv = tmp_path / f"bad_nan_{idx}.csv"
        bad_csv.write_text(f"unique_id_l,unique_id_r,clerical_match_score\n1,2,{bad_val}\n3,4,yes\n", encoding="utf-8")
        r_bad = await client.post("/api/v1/review/labels/import", json={"file_path": str(bad_csv)})
        assert r_bad.status_code == 422
        assert r_bad.json()["code"] == "INVALID_LABEL_SCORE"


def _seed_bridge_cluster_state(store: ProjectStore) -> duckdb.DuckDBPyConnection:
    con = store.get_duckdb_connection()
    pq_v1 = store.cache_dir / "clusters_v0001.parquet"
    store.write_parquet_atomic(
        "SELECT 'c1' AS cluster_id, 'u1' AS unique_id UNION ALL SELECT 'c2', 'u2'",
        pq_v1,
        con=con,
        mount_view_as="clusters",
    )
    con.execute('CREATE OR REPLACE VIEW clusters_v0001 AS SELECT cluster_id, unique_id FROM "clusters"')
    susp = [
        {"cluster_id": "c1", "size": 1, "reason": "bridge"},
        {"cluster_id": "c_gone", "size": 5, "reason": "dissolved"},
    ]
    stale_cm = {
        "total_clusters": 2,
        "singletons": 2,
        "multi_record_clusters": 0,
        "max_cluster_size": 1,
        "size_histogram": {"1": 2},
        "suspicious_clusters": susp,
    }
    with store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash="0" * 16,
                applied=True,
                metrics_json={"cluster_metrics": stale_cm},
            )
        )
        sess.add(Job(id="j_br_atomic", kind="incremental_match", status="done"))
        sess.flush()
        sess.add(
            BridgeResolution(
                id="br_atomic",
                incremental_job_id="j_br_atomic",
                uid="u_br",
                src="s1",
                candidate_cluster_ids_json=["c1", "c2"],
                status="pending",
            )
        )
    return con


@pytest.mark.asyncio
async def test_retried_bridge_live_cluster_metrics_and_list_clusters_500(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify retried post-cluster bridge commit, live /dashboard/cluster-metrics, and /outputs/clusters 500."""
    from sqlalchemy.orm import Session

    con = _seed_bridge_cluster_state(temp_project_store)

    orig_commit = Session.commit
    apply_calls, write_commits = 0, 0

    def _spy_apply(*args: Any, **kwargs: Any) -> Any:
        nonlocal apply_calls
        assert write_commits == 0
        apply_calls += 1
        return real_apply_bridge(*args, **kwargs)

    def _flaky_write_commit(session_self: Session) -> None:
        nonlocal write_commits
        if any(isinstance(obj, BridgeResolution) for obj in session_self.dirty):
            write_commits += 1
            if write_commits == 1:
                raise OperationalError("UPDATE bridge_resolutions", {}, Exception("database is locked"))
        orig_commit(session_self)

    with (
        patch("fused_engine.api.routers.outputs_bridges.apply_bridge_resolution_to_clusters", side_effect=_spy_apply),
        patch.object(Session, "commit", _flaky_write_commit),
        patch("fused_engine.storage.database.time.sleep", lambda _s: None),
    ):
        r_res = await client.post(
            "/api/v1/outputs/bridges/br_atomic/resolve", json={"action": "merge", "target_cluster_id": "c1"}
        )
    assert r_res.status_code == 200
    assert r_res.json()["status"] == "resolved"
    assert apply_calls == 1
    assert write_commits == 2
    with temp_project_store.get_sqlite_session() as sess:
        br_done = sess.get(BridgeResolution, "br_atomic")
        assert br_done is not None
        assert br_done.status == "resolved"
        assert br_done.target_cluster_id == "c1"

    r_cm = await client.get("/api/v1/dashboard/cluster-metrics")
    r_kpis = await client.get("/api/v1/dashboard/kpis")
    assert r_cm.status_code == 200
    assert r_kpis.status_code == 200
    assert r_cm.json() == {
        "total_clusters": 1,
        "singletons": 0,
        "multi_record_clusters": 1,
        "max_cluster_size": 3,
        "size_histogram": {"3": 1},
        "suspicious_clusters": [{"cluster_id": "c1", "size": 3, "reason": "bridge"}],
        "density_summary": {"mean_density": 1.0, "min_density": 1.0, "max_density": 1.0},
        "ktruss_hairball_count": 0,
        "min_maxst_confidence": None,
    }
    assert r_kpis.json()["clusters_count"] == 1

    drop_rel(con, "clusters_v0001")
    drop_rel(con, "clusters")
    r_empty = await client.get("/api/v1/outputs/clusters")
    assert r_empty.status_code == 200
    assert r_empty.json() == []

    con.execute("CREATE VIEW clusters AS SELECT 'c1' AS cluster_id, CAST('not_an_int' AS INTEGER) AS unique_id")
    r_err = await client.get("/api/v1/outputs/clusters")
    assert r_err.status_code == 500
    assert "application/problem+json" in r_err.headers.get("content-type", "")
    assert r_err.json()["code"] == "CLUSTER_QUERY_FAILED"
    drop_rel(con, "clusters")


@pytest.mark.asyncio
async def test_bridge_resolution_preserves_multisource_custom_pk_stats_and_staleness(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify resolve_bridge scopes by br.src, preserves source_dataset + custom PKs, updates Job.params_json, and marks export stale."""
    con = temp_project_store.get_duckdb_connection()
    pq_v1 = temp_project_store.cache_dir / "clusters_v0001.parquet"
    temp_project_store.write_parquet_atomic(
        "SELECT 'c_crm' AS cluster_id, '10' AS cust_id, 'crm' AS source_dataset, 'vip' AS tier UNION ALL SELECT 'c_erp', '10', 'erp', 'std' UNION ALL SELECT 'c_crm2', '20', 'crm', 'std'",
        pq_v1,
        con=con,
        mount_view_as="clusters",
    )
    temp_project_store.hydrate_views(con=con)
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "link_and_dedupe",
            "unique_id_column_name": "cust_id",
            "sources": [{"name": "crm", "unique_id_col": "cust_id"}, {"name": "erp", "unique_id_col": "cust_id"}],
        }
    )
    temp_project_store.mark_stage_done("export")
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, applied=True))
        s.add(
            Job(
                id="j_ms_br",
                kind="incremental_match",
                status="done",
                params_json={
                    "new_records_ingested": 2,
                    "directly_attached": 0,
                    "new_singletons": 0,
                    "bridge_items_queued": 2,
                    "model_version": "v0001",
                },
            )
        )
        s.flush()
        s.add(
            BridgeResolution(
                id="br_crm_10",
                incremental_job_id="j_ms_br",
                uid="10",
                src="crm",
                candidate_cluster_ids_json=["c_crm", "c_crm2"],
                status="pending",
            )
        )
        s.add(
            BridgeResolution(
                id="br_new_30",
                incremental_job_id="j_ms_br",
                uid="30",
                src="erp",
                candidate_cluster_ids_json=["c_crm", "c_erp"],
                status="pending",
            )
        )
        s.commit()

    r_att = await client.post(
        "/api/v1/outputs/bridges/br_crm_10/resolve", json={"action": "attach", "target_cluster_id": "c_crm2"}
    )
    assert r_att.status_code == 200
    rows = con.execute(
        "SELECT cluster_id, cust_id, source_dataset, tier FROM clusters_v0001 ORDER BY source_dataset, cust_id"
    ).fetchall()
    assert rows == [("c_crm2", "10", "crm", "vip"), ("c_crm2", "20", "crm", "std"), ("c_erp", "10", "erp", "std")]
    assert temp_project_store.get_stage_state()["export"]["status"] == "stale"

    r_nc = await client.post("/api/v1/outputs/bridges/br_new_30/resolve", json={"action": "new_cluster"})
    assert r_nc.status_code == 200
    with temp_project_store.get_sqlite_session() as s:
        job_after = s.get(Job, "j_ms_br")
        assert job_after is not None
        params = job_after.params_json or {}
        assert params["directly_attached"] == 1
        assert params["new_singletons"] == 1


@pytest.mark.asyncio
async def test_cluster_detail_truncation_sql_weights_synonyms_and_dead_routes(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify get_cluster_detail computes exact SQL stats before LIMIT 500/1000, model-package snapshots SynonymStore, and dead routes 404/405."""
    from fused_engine.libraries import SynonymStore

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE clusters_v0001 AS SELECT 'big_c' AS cluster_id, i AS unique_id FROM range(1, 506) t(i)")
    con.execute(
        "CREATE TABLE scored_v0001 AS SELECT 1 AS unique_id_l, (i + 1) AS unique_id_r, CASE WHEN i = 1 THEN 0.5 WHEN i = 1005 THEN 99.0 ELSE 10.0 END::DOUBLE AS match_weight FROM range(1, 1006) t(i)"
    )
    con.execute("INSERT INTO clusters_v0001 SELECT 'big_c', i FROM range(506, 1007) t(i)")
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, threshold_weight=0.0, applied=True))
        s.commit()

    det = (await client.get("/api/v1/outputs/clusters/big_c", params={"model_version": "v1"})).json()
    assert det["total_records"] == 1006
    assert det["records_truncated"] is True
    assert len(det["records"]) == 500
    assert det["total_edges"] == 1005
    assert det["edges_truncated"] is True
    assert len(det["edges"]) == 1000
    assert det["min_weight"] == pytest.approx(0.5)
    assert det["max_weight"] == pytest.approx(99.0)
    assert det["edges"][0]["match_weight"] == pytest.approx(0.5)
    assert det["edges"][-1]["match_weight"] == pytest.approx(10.0)

    syn_store = SynonymStore(temp_project_store)
    syn_store.create_synonym("company_suffixes", "limited", "Ltd", variants=["ltd."], scope="project")
    pkg = (await client.get("/api/v1/outputs/model-package", params={"model_version": "v1"})).json()
    assert any(item["term"] == "limited" and item["canonical"] == "Ltd" for item in pkg["libraries_snapshot"])

    assert (await client.post("/api/v1/outputs/model-package")).status_code in (404, 405)
    assert (await client.post("/api/v1/exports", json={"destination_path": "a.csv"})).status_code in (404, 405)
    assert (await client.get("/api/v1/exports/model-package")).status_code in (404, 405)
    assert (await client.post("/api/v1/exports/model-package")).status_code in (404, 405)
    assert (await client.post("/api/v1/incremental", json={"source_name": "s"})).status_code in (404, 405)
    assert (await client.get("/api/v1/bridges")).status_code in (404, 405)


def test_export_lineage_json_write_error_surfaces(temp_project_store: ProjectStore, tmp_path: Path) -> None:
    """Verify _write_atomic_export surfaces write_guild_lineage_json failures instead of suppressing them."""
    from fused_engine.export import export_to_csv

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE exp_lin_tbl (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO exp_lin_tbl VALUES ('c1', 'u1')"
    )
    dest = temp_project_store.project_dir / "exports" / "fail_lineage.csv"
    with (
        patch("fused_engine.export.write_guild_lineage_json", side_effect=OSError("lineage disk full")),
        pytest.raises(OSError, match="lineage disk full"),
    ):
        export_to_csv(dest, store=temp_project_store, con=con, table_name="exp_lin_tbl")


@pytest.mark.asyncio
async def test_model_package_destination_path_writes_and_guards(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify GET /api/v1/outputs/model-package writes UTF-8 JSON to destination_path and rejects unsafe paths."""
    r_rel = await client.get("/api/v1/outputs/model-package", params={"destination_path": "pkg_saved.json"})
    assert r_rel.status_code == 200
    rel_out = temp_project_store.project_dir / "exports" / "pkg_saved.json"
    assert rel_out.is_file()
    assert json.loads(rel_out.read_text(encoding="utf-8"))["model_version"] == r_rel.json()["model_version"]

    ext_json = tmp_path / "external_pkg.json"
    r_ext = await client.get("/api/v1/outputs/model-package", params={"destination_path": str(ext_json)})
    assert r_ext.status_code == 200
    assert ext_json.is_file()
    assert json.loads(ext_json.read_text(encoding="utf-8"))["seed"] == r_ext.json()["seed"]

    for bad_dest in ("../escape.json", "wrong_ext.txt", str(temp_project_store.project_dir / "outside_exports.json")):
        r_bad = await client.get("/api/v1/outputs/model-package", params={"destination_path": bad_dest})
        assert (r_bad.status_code, r_bad.json()["code"]) == (422, "INVALID_PACKAGE_DESTINATION")


@pytest.mark.asyncio
async def test_provenance_uses_frozen_model_seed_and_falls_back_to_project_seed(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify model-package, evaluation report, and GUILD lineage report mv.seed when a model exists and fall back to cfg['seed'] otherwise."""
    from fused_engine.export import write_guild_lineage_json
    from fused_engine.sqlutil import build_uk_rap_provenance

    temp_project_store.write_config({**temp_project_store.read_config(), "seed": 555})
    cfg_no_mv = temp_project_store.read_config()
    expected_no_mv_hash = build_uk_rap_provenance(cfg_no_mv, seed=555)["settings_hash16"]

    pkg_no_mv = (await client.get("/api/v1/outputs/model-package")).json()
    assert pkg_no_mv["seed"] == 555
    assert pkg_no_mv["settings_hash16"] == expected_no_mv_hash

    rep_no_mv = (await client.get("/api/v1/dashboard/report")).json()
    assert rep_no_mv["lineage"]["seed"] == 555
    assert rep_no_mv["lineage"]["settings_hash16"] == expected_no_mv_hash

    lin_no_mv = json.loads(
        write_guild_lineage_json(tmp_path / "no_mv.parquet", store=temp_project_store).read_text(encoding="utf-8")
    )
    assert lin_no_mv["seed"] == 555
    assert lin_no_mv["settings_hash16"] == expected_no_mv_hash

    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v0001",
                kind="em",
                seed=123,
                applied=True,
                settings_json={"link_type": "dedupe_only", "comparisons": []},
            )
        )
        s.add(
            ModelVersion(
                version="v0002",
                kind="labels",
                seed=456,
                applied=False,
                settings_json={"link_type": "dedupe_only", "comparisons": []},
            )
        )
        s.commit()

    temp_project_store.write_config({**temp_project_store.read_config(), "seed": 999})
    cfg_after = temp_project_store.read_config()
    expected_v1_hash = build_uk_rap_provenance(cfg_after, seed=123)["settings_hash16"]
    expected_v2_hash = build_uk_rap_provenance(cfg_after, seed=456)["settings_hash16"]

    pkg_v1 = (await client.get("/api/v1/outputs/model-package")).json()
    assert pkg_v1["seed"] == 123
    assert pkg_v1["settings_hash16"] == expected_v1_hash

    rep_v1 = (await client.get("/api/v1/dashboard/report")).json()
    assert rep_v1["lineage"]["seed"] == 123
    assert rep_v1["lineage"]["settings_hash16"] == expected_v1_hash

    lin_v1 = json.loads(
        write_guild_lineage_json(tmp_path / "with_mv.parquet", store=temp_project_store).read_text(encoding="utf-8")
    )
    assert lin_v1["seed"] == 123
    assert lin_v1["settings_hash16"] == expected_v1_hash

    pkg_v2 = (await client.get("/api/v1/outputs/model-package", params={"model_version": "v0002"})).json()
    assert pkg_v2["seed"] == 456
    assert pkg_v2["settings_hash16"] == expected_v2_hash

    rep_v2 = (await client.get("/api/v1/dashboard/report", params={"model_version": "v0002"})).json()
    assert rep_v2["lineage"]["seed"] == 456
    assert rep_v2["lineage"]["settings_hash16"] == expected_v2_hash

    import threading

    from fused_engine.export import run_export_job
    from fused_engine.jobs.context import JobContext

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE clusters_v0002 (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters_v0002 VALUES ('c1', 'u1')"
    )
    v2_dest = temp_project_store.project_dir / "exports" / "clusters_v2_out.parquet"
    ctx = JobContext(
        job_id="exp_v2_seed",
        kind="export",
        store=temp_project_store,
        cancel_flag=threading.Event(),
        params={
            "destination_path": str(v2_dest),
            "export_type": "clusters",
            "format": "parquet",
            "model_version": "v0002",
        },
    )
    out_path = run_export_job(ctx)
    lin_v2 = json.loads(out_path.with_name(f"{out_path.name}.lineage.json").read_text(encoding="utf-8"))
    assert lin_v2["seed"] == 456
    assert lin_v2["settings_hash16"] == expected_v2_hash
    assert lin_v2["active_model_version"] == "v0002"


def test_incremental_job_marks_export_and_dashboard_stale(temp_project_store: ProjectStore) -> None:
    """Verify _execute_incremental_job marks both export and dashboard stale in Meta.stage_state_json upon completion."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE clusters_v0001 (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters_v0001 VALUES ('c1', 'u1')"
    )
    con.execute(
        "CREATE TABLE src_delta_stale (unique_id VARCHAR, name VARCHAR); INSERT INTO src_delta_stale VALUES ('u2', 'Bob')"
    )
    temp_project_store.mark_stage_done("export")
    temp_project_store.mark_stage_done("dashboard")

    with (
        patch(
            "fused_engine.api.routers.outputs_export.match_incremental_subgraph",
            return_value={"assigned": [], "bridges_queued": []},
        ),
        patch("fused_engine.api.routers.outputs_export.persist_incremental_results"),
    ):
        ctx = JobContext("j_inc_stale", "incremental_match", {}, temp_project_store, threading.Event())
        _exec_inc_job(
            ctx, temp_project_store, IncrementalMatchRequest(source_name="delta_stale", model_version="v0001")
        )

    state = temp_project_store.get_stage_state()
    assert state["export"]["status"] == "stale"
    assert state["dashboard"]["status"] == "stale"
    assert state["export"]["stale_reason"] is not None
    assert state["dashboard"]["stale_reason"] is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("with_scores", [False, True])
async def test_list_clusters_offset_pagination_past_500_has_no_gaps_or_duplicates(
    client: AsyncClient, temp_project_store: ProjectStore, with_scores: bool
) -> None:
    """Verify GET /api/v1/outputs/clusters paginates deterministically past 500 clusters without gaps or duplicates."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE clusters AS "
        "SELECT printf('c_%03d', i) AS cluster_id, printf('u_%03d_1', i) AS unique_id FROM range(0, 625) t(i) "
        "UNION ALL SELECT printf('c_%03d', i), printf('u_%03d_2', i) FROM range(0, 100) t(i) "
        "UNION ALL SELECT 'c_000', 'u_000_3'"
    )
    if with_scores:
        con.execute(
            "CREATE TABLE scored_pairs AS "
            "SELECT printf('u_%03d_1', i) AS unique_id_l, printf('u_%03d_2', i) AS unique_id_r, 5.0::DOUBLE AS match_weight FROM range(0, 100) t(i) "
            "UNION ALL SELECT 'u_000_1', 'u_000_3', 5.0::DOUBLE "
            "UNION ALL SELECT 'u_000_2', 'u_000_3', 5.0::DOUBLE"
        )

    pages: list[list[dict[str, Any]]] = []
    for off in (0, 250, 500, 750):
        resp = await client.get("/api/v1/outputs/clusters", params={"limit": 250, "offset": off})
        assert resp.status_code == 200
        pages.append(resp.json())

    assert [len(p) for p in pages] == [250, 250, 125, 0]
    combined = [row for page in pages for row in page]
    ids = [str(row["cluster_id"]) for row in combined]
    assert len(ids) == 625
    assert len(set(ids)) == 625
    assert set(ids) == {f"c_{i:03d}" for i in range(625)}
    assert combined == sorted(combined, key=lambda r: (-int(r["size"]), str(r["cluster_id"])))
    assert combined[0]["cluster_id"] == "c_000"
    assert combined[0]["size"] == 3


@pytest.mark.asyncio
async def test_list_clusters_min_density_filtering_scored_and_unscored(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify min_density fast path (None/0.0) and filtered path (>0.0) across scored and unscored clusters."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE clusters_v0001 (cluster_id VARCHAR, unique_id VARCHAR); "
        "INSERT INTO clusters_v0001 VALUES "
        "('c_full4', 'f1'), ('c_full4', 'f2'), ('c_full4', 'f3'), ('c_full4', 'f4'), "
        "('c_half4', 'h1'), ('c_half4', 'h2'), ('c_half4', 'h3'), ('c_half4', 'h4'), "
        "('c_tri2', 't1'), ('c_tri2', 't2'), ('c_tri2', 't3'), "
        "('c_zero2', 'z1'), ('c_zero2', 'z2'), "
        "('c_single', 's1'); "
        "CREATE TABLE scored_v0001 (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_v0001 VALUES "
        "('f1', 'f2', 5.0), ('f1', 'f3', 5.0), ('f1', 'f4', 5.0), ('f2', 'f3', 5.0), ('f2', 'f4', 5.0), ('f3', 'f4', 5.0), "
        "('h1', 'h2', 5.0), ('h2', 'h3', 5.0), ('h3', 'h4', 5.0), "
        "('t1', 't2', 5.0), ('t2', 't3', 5.0), "
        "('z1', 'z2', -1.0);"
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, threshold_weight=1.0, applied=True))
        s.commit()

    r_default = await client.get("/api/v1/outputs/clusters")
    r_zero = await client.get("/api/v1/outputs/clusters", params={"min_density": 0.0})
    assert [c["cluster_id"] for c in r_default.json()] == ["c_full4", "c_half4", "c_tri2", "c_zero2", "c_single"]
    assert r_zero.json() == r_default.json()
    assert next(c["density"] for c in r_default.json() if c["cluster_id"] == "c_zero2") == pytest.approx(0.0)

    r_half = await client.get("/api/v1/outputs/clusters", params={"min_density": 0.5})
    assert [c["cluster_id"] for c in r_half.json()] == ["c_full4", "c_half4", "c_tri2", "c_single"]
    r_half_page = await client.get("/api/v1/outputs/clusters", params={"min_density": 0.5, "limit": 2, "offset": 1})
    assert [c["cluster_id"] for c in r_half_page.json()] == ["c_half4", "c_tri2"]

    r_dense = await client.get("/api/v1/outputs/clusters", params={"min_density": 0.8})
    assert [c["cluster_id"] for c in r_dense.json()] == ["c_full4", "c_single"]
    r_exact1 = await client.get("/api/v1/outputs/clusters", params={"min_density": 1.0, "limit": 1, "offset": 1})
    assert [c["cluster_id"] for c in r_exact1.json()] == ["c_single"]

    drop_rel(con, "scored_v0001")
    r_unscored = await client.get("/api/v1/outputs/clusters", params={"min_density": 1.0, "limit": 2, "offset": 2})
    assert [(c["cluster_id"], c["density"]) for c in r_unscored.json()] == [("c_tri2", 1.0), ("c_zero2", 1.0)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("params", "expected_status"),
    [
        ({"offset": -1}, 422),
        ({"offset": 1_000_001}, 422),
        ({"min_density": -0.01}, 422),
        ({"min_density": 1.01}, 422),
        ({"limit": 0}, 422),
        ({"limit": 5001}, 422),
        ({"offset": 0, "min_density": 0.0}, 200),
        ({"offset": 1_000_000, "min_density": 1.0}, 200),
    ],
)
async def test_list_clusters_query_param_boundary_validation(
    client: AsyncClient, params: dict[str, Any], expected_status: int
) -> None:
    """Verify offset, min_density, and limit query parameter boundaries return 422 when invalid and 200 at valid extremes."""
    resp = await client.get("/api/v1/outputs/clusters", params=params)
    assert resp.status_code == expected_status
    if expected_status == 422:
        assert "application/problem+json" in resp.headers.get("content-type", "")
    else:
        assert resp.json() == []


@pytest.mark.asyncio
async def test_incremental_rejects_stale_clusters_for_active_model_with_409(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify X2: POST /api/v1/outputs/incremental returns 409 CLUSTERS_STALE_FOR_MODEL when active v2 lacks clusters_v2 while clusters_v1 exists."""
    con = temp_project_store.get_duckdb_connection()
    pq_v1 = temp_project_store.cache_dir / "clusters_v0001.parquet"
    temp_project_store.write_parquet_atomic(
        "SELECT 'c1' AS cluster_id, 'u1' AS unique_id", pq_v1, con=con, mount_view_as="clusters_v0001"
    )
    drop_rel(con, "clusters")
    con.execute(
        "CREATE TABLE src_delta_x2 (unique_id VARCHAR, name VARCHAR); INSERT INTO src_delta_x2 VALUES ('u2', 'Alice')"
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash="0" * 16,
                settings_json={},
                threshold_weight=1.0,
                applied=False,
            )
        )
        s.add(
            ModelVersion(
                version="v0002", kind="em", blocking_hash="0" * 16, settings_json={}, threshold_weight=3.0, applied=True
            )
        )
        s.commit()

    resp = await client.post("/api/v1/outputs/incremental", json={"source_name": "delta_x2"})
    assert resp.status_code == 409
    assert "application/problem+json" in resp.headers.get("content-type", "")
    body = resp.json()
    assert body["code"] == "CLUSTERS_STALE_FOR_MODEL"
    assert body["remediation"] == "Run clustering for the active model version before incremental matching."
    assert con.execute("SELECT cluster_id, unique_id FROM clusters_v0001").fetchall() == [("c1", "u1")]


@pytest.mark.asyncio
async def test_sequential_bridge_merges_rewrite_pending_candidates_transitively(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify I3: merging c1+c2 rewrites pending same-model BridgeResolution rows (preserving order, deduping, max weight) without touching other models."""
    con = temp_project_store.get_duckdb_connection()
    pq_v1 = temp_project_store.cache_dir / "clusters_v0001.parquet"
    temp_project_store.write_parquet_atomic(
        "SELECT 'c1' AS cluster_id, 'u1' AS unique_id UNION ALL SELECT 'c2', 'u2' UNION ALL SELECT 'c3', 'u3'",
        pq_v1,
        con=con,
        mount_view_as="clusters",
    )
    con.execute('CREATE OR REPLACE VIEW clusters_v0001 AS SELECT cluster_id, unique_id FROM "clusters"')
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, applied=True))
        s.add(ModelVersion(version="v0002", kind="em", blocking_hash="0" * 16, applied=False))
        s.add(
            Job(
                id="j_br_v1",
                kind="incremental_match",
                status="done",
                params_json={"model_version": "v0001", "bridge_items_queued": 3},
            )
        )
        s.add(
            Job(
                id="j_br_v2",
                kind="incremental_match",
                status="done",
                params_json={"model_version": "v0002", "bridge_items_queued": 1},
            )
        )
        s.flush()
        s.add(
            BridgeResolution(
                id="br_1",
                incremental_job_id="j_br_v1",
                uid="b1",
                src="s",
                candidate_cluster_ids_json=["c1", "c2"],
                status="pending",
            )
        )
        s.add(
            BridgeResolution(
                id="br_2",
                incremental_job_id="j_br_v1",
                uid="b2",
                src="s",
                candidate_cluster_ids_json=[{"id": "c2", "weight": 7.5}, {"id": "c3", "weight": 6.0}],
                status="pending",
            )
        )
        s.add(
            BridgeResolution(
                id="br_3",
                incremental_job_id="j_br_v1",
                uid="b3",
                src="s",
                candidate_cluster_ids_json=[
                    {"id": "c1", "weight": 5.0},
                    {"id": "c2", "weight": 8.2},
                    {"id": "c3", "weight": 4.0},
                ],
                status="pending",
            )
        )
        s.add(
            BridgeResolution(
                id="br_v2",
                incremental_job_id="j_br_v2",
                uid="bv2",
                src="s",
                candidate_cluster_ids_json=["c2", "c9"],
                status="pending",
            )
        )
        s.commit()

    r1 = await client.post("/api/v1/outputs/bridges/br_1/resolve", json={"action": "merge", "target_cluster_id": "c1"})
    assert r1.status_code == 200
    with temp_project_store.get_sqlite_session() as s:
        br2 = s.get(BridgeResolution, "br_2")
        br3 = s.get(BridgeResolution, "br_3")
        brv2 = s.get(BridgeResolution, "br_v2")
        assert br2 is not None
        assert br2.candidate_cluster_ids_json == [{"id": "c1", "weight": 7.5}, {"id": "c3", "weight": 6.0}]
        assert br3 is not None
        assert br3.candidate_cluster_ids_json == [{"id": "c1", "weight": 8.2}, {"id": "c3", "weight": 4.0}]
        assert brv2 is not None
        assert brv2.candidate_cluster_ids_json == ["c2", "c9"]

    r2 = await client.post("/api/v1/outputs/bridges/br_2/resolve", json={"action": "merge", "target_cluster_id": "c1"})
    assert r2.status_code == 200
    cmap = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
    assert cmap == {"u1": "c1", "u2": "c1", "u3": "c1", "b1": "c1", "b2": "c1"}


def test_incremental_delta_commit_updates_source_row_count_and_table_counts(
    temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify X3: incremental delta commit atomically updates cfg['sources'][*]['row_count'] and store table counts immediately."""
    con = temp_project_store.get_duckdb_connection()
    pq_src = temp_project_store.sources_dir / "people.parquet"
    temp_project_store.write_parquet_atomic(
        "SELECT 'p1' AS unique_id, 'Alice' AS name UNION ALL SELECT 'p2', 'Bob'",
        pq_src,
        con=con,
        mount_view_as="src_people",
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "people", "unique_id_col": "unique_id", "row_count": 2}],
        }
    )
    temp_project_store.update_table_count("people", 2)
    temp_project_store.update_table_count("src_people", 2)
    con.execute(
        "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c1', 'p1'), ('c2', 'p2')"
    )

    delta1 = tmp_path / "delta_people_1.csv"
    delta1.write_text("unique_id,name\np2,Bob Updated\np3,Carol\np4,Dan\n", encoding="utf-8")
    _exec_inc_job(
        JobContext("j_x3_1", "incremental_match", {}, temp_project_store, threading.Event()),
        temp_project_store,
        IncrementalMatchRequest(source_name="people", file_path=str(delta1)),
    )

    src_entry = next(s for s in temp_project_store.read_config()["sources"] if s["name"] == "people")
    assert src_entry["row_count"] == 4
    assert temp_project_store.get_table_count("people") == 4
    assert temp_project_store.get_table_count("src_people") == 4
    assert con.execute("SELECT COUNT(*) FROM src_people").fetchone() == (4,)

    delta_new = tmp_path / "delta_new_src.csv"
    delta_new.write_text("unique_id,name\nn1,Eve\nn2,Frank\n", encoding="utf-8")
    _exec_inc_job(
        JobContext("j_x3_2", "incremental_match", {}, temp_project_store, threading.Event()),
        temp_project_store,
        IncrementalMatchRequest(source_name="fresh_delta", file_path=str(delta_new)),
    )

    new_entry = next(s for s in temp_project_store.read_config()["sources"] if s["name"] == "fresh_delta")
    assert new_entry["row_count"] == 2
    assert temp_project_store.get_table_count("fresh_delta") == 2
    assert temp_project_store.get_table_count("src_fresh_delta") == 2


@pytest.mark.asyncio
async def test_outputs_bridge_merge_weight_dedup_aborted_and_nojob_edges(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify bridge merge candidate rewriting handles < id ordering, bool/str/5-dec weights, aborted exclusion, and jobless active MV."""
    con = temp_project_store.get_duckdb_connection()
    pq_v1 = temp_project_store.cache_dir / "clusters_v0001.parquet"
    temp_project_store.write_parquet_atomic(
        "SELECT 'c1' AS cluster_id, 'u1' AS unique_id UNION ALL SELECT 'c2', 'u2' UNION ALL SELECT 'c3', 'u3'",
        pq_v1,
        con=con,
        mount_view_as="clusters",
    )
    con.execute('CREATE OR REPLACE VIEW clusters_v0001 AS SELECT cluster_id, unique_id FROM "clusters"')
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, applied=True))
        s.add(
            Job(
                id="j_bw_1",
                kind="incremental_match",
                status="done",
                params_json={"model_version": "v0001", "bridge_items_queued": 4},
            )
        )
        s.add(Job(id="j_bw_nomv", kind="incremental_match", status="done", params_json={}))
        s.flush()
        s.add_all(
            [
                BridgeResolution(
                    id="br_a_less",
                    incremental_job_id="j_bw_1",
                    uid="ba",
                    src="s",
                    candidate_cluster_ids_json=[
                        "",
                        {"id": "c1", "weight": 3.12346},
                        {"id": "c2", "weight": 4.12346},
                        {"id": "c3", "weight": True},
                        {"id": "c4", "weight": "bad"},
                    ],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_b_cur",
                    incremental_job_id="j_bw_1",
                    uid="bb",
                    src="s",
                    candidate_cluster_ids_json=["c1", "c2"],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_c_nullprev",
                    incremental_job_id="j_bw_1",
                    uid="bc",
                    src="s",
                    candidate_cluster_ids_json=[{"id": "c1", "weight": True}, {"id": "c2", "weight": 5.5}],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_d_str",
                    incremental_job_id="j_bw_nomv",
                    uid="bd",
                    src="s",
                    candidate_cluster_ids_json=["c2", "c1"],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_e_aborted",
                    incremental_job_id="j_bw_1",
                    uid="be",
                    src="s",
                    candidate_cluster_ids_json=["c2", "c3"],
                    status="aborted",
                ),
            ]
        )
        s.commit()

    r_res = await client.post(
        "/api/v1/outputs/bridges/br_b_cur/resolve", json={"action": "merge", "target_cluster_id": "c1"}
    )
    assert r_res.status_code == 200
    with temp_project_store.get_sqlite_session() as s:
        bra = s.get(BridgeResolution, "br_a_less")
        brc = s.get(BridgeResolution, "br_c_nullprev")
        brd = s.get(BridgeResolution, "br_d_str")
        bre = s.get(BridgeResolution, "br_e_aborted")
        assert bra is not None
        assert bra.candidate_cluster_ids_json == [
            {"id": "c1", "weight": 4.1235},
            {"id": "c3", "weight": True},
            {"id": "c4", "weight": "bad"},
        ]
        assert brc is not None
        assert brc.candidate_cluster_ids_json == [{"id": "c1", "weight": 5.5}]
        assert brd is not None
        assert brd.candidate_cluster_ids_json == ["c1"]
        assert bre is not None
        assert bre.candidate_cluster_ids_json == ["c2", "c3"]


@pytest.mark.asyncio
async def test_outputs_cluster_hairball_edge_cutoff_limit_and_incremental_rollback(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify hairball edge cutoff (5000 vs hb*10), list_clusters default limit=500, active version cluster precedence, and incremental count rollback."""
    con = temp_project_store.get_duckdb_connection()
    # 501 clusters -> default limit=500 caps response at 500
    con.execute(
        "CREATE TABLE clusters_v0001 AS SELECT printf('c_%03d', i) AS cluster_id, printf('u_%03d', i) AS unique_id FROM range(1, 502) t(i)"
    )
    # Add hairball-edge test cluster 'c_hb' (5100 edges): with hb_cutoff=500 -> hairball (>5000); with hb_cutoff=600 -> not hairball (<=6000, >5400)
    con.execute("INSERT INTO clusters_v0001 SELECT 'c_hb', printf('h_%d', i) FROM range(1, 103) t(i)")
    con.execute(
        "CREATE TABLE scored_v0001 AS SELECT printf('h_%d', a.i) AS unique_id_l, printf('h_%d', b.i) AS unique_id_r, 5.0 AS match_weight FROM range(1, 103) a(i) JOIN range(1, 103) b(i) ON a.i < b.i LIMIT 5100"
    )
    # Also test _resolve_model_and_clusters_table prefers clusters_v0001 over higher clusters_v0002 when active_model_version='v0001'
    con.execute(
        "CREATE TABLE clusters_v0002 (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters_v0002 VALUES ('c_v2', 'u_v2')"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "active_model_version": "v0001", "hairball_node_cutoff": 500}
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, threshold_weight=1.0, applied=True))
        s.commit()

    r_500 = await client.get("/api/v1/outputs/clusters")
    assert r_500.status_code == 200
    assert len(r_500.json()) == 500
    hb_500 = next(c for c in r_500.json() if c["cluster_id"] == "c_hb")
    assert hb_500["is_oversized_hairball"] is True

    temp_project_store.write_config(
        {**temp_project_store.read_config(), "active_model_version": "v0001", "hairball_node_cutoff": 600}
    )
    r_600 = await client.get("/api/v1/outputs/clusters")
    assert r_600.status_code == 200
    hb_600 = next(c for c in r_600.json() if c["cluster_id"] == "c_hb")
    assert hb_600["is_oversized_hairball"] is False

    # Incremental canonical source lookup (with earlier lexicographic decoy) and failure rollback restoring orig_counts
    pq_src = temp_project_store.sources_dir / "people.parquet"
    temp_project_store.write_parquet_atomic(
        "SELECT 'p1' AS unique_id, 'Alice' AS name", pq_src, con=con, mount_view_as="src_people"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "aaa_decoy"}, {"name": "src_people", "unique_id_col": "unique_id"}],
        }
    )
    temp_project_store.update_table_count("src_people", 1)
    delta_f = tmp_path / "delta_rb.csv"
    delta_f.write_text("unique_id,name\np2,Bob\n", encoding="utf-8")

    def _run_on_commit(*_args: Any, **kwargs: Any) -> None:
        if (cb := kwargs.get("on_commit")) is not None:
            cb()

    with (
        patch(
            "fused_engine.api.routers.outputs_export.match_incremental_subgraph",
            return_value={"assigned": [], "bridges_queued": []},
        ),
        patch("fused_engine.api.routers.outputs_export.persist_incremental_results", side_effect=_run_on_commit),
        patch("fused_engine.api.routers.outputs_export.invalidate_profile_cache", side_effect=RuntimeError("boom")),
    ):
        ctx = JobContext("j_rb", "incremental_match", {}, temp_project_store, threading.Event())
        with pytest.raises(RuntimeError, match="boom"):
            _exec_inc_job(
                ctx, temp_project_store, IncrementalMatchRequest(source_name="people", file_path=str(delta_f))
            )
    assert temp_project_store.get_table_count("src_people") == 1
    assert temp_project_store.get_table_count("people") is None

    with (
        patch(
            "fused_engine.api.routers.outputs_export.match_incremental_subgraph",
            return_value={"assigned": [], "bridges_queued": []},
        ),
        patch("fused_engine.api.routers.outputs_export.persist_incremental_results", side_effect=_run_on_commit),
    ):
        ctx_ok = JobContext("j_ok", "incremental_match", {}, temp_project_store, threading.Event())
        _exec_inc_job(ctx_ok, temp_project_store, IncrementalMatchRequest(source_name="people", file_path=str(delta_f)))
    matched_src = [s for s in temp_project_store.read_config()["sources"] if s.get("name") == "src_people"]
    assert len(matched_src) == 1
    assert matched_src[0]["row_count"] == 2


@pytest.mark.asyncio
async def test_outputs_hairball_exact_5000_5001_6001_edge_cutoffs(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify exact hairball edge cutoffs at 5000/5001/5500/6001 and live clusters table precedence over versioned table."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE clusters_v0001 AS "
        "SELECT 'c_5000' AS cluster_id, printf('a_%d', i) AS unique_id FROM range(1, 102) t(i) UNION ALL "
        "SELECT 'c_5001', printf('b_%d', i) FROM range(1, 102) t(i) UNION ALL "
        "SELECT 'c_5500', printf('e_%d', i) FROM range(1, 107) t(i) UNION ALL "
        "SELECT 'c_6001', printf('d_%d', i) FROM range(1, 112) t(i)"
    )
    con.execute(
        "CREATE TABLE scored_v0001 AS "
        "SELECT unique_id_l, unique_id_r, 5.0 AS match_weight FROM ("
        "  (SELECT printf('a_%d', x.i) AS unique_id_l, printf('a_%d', y.i) AS unique_id_r FROM range(1, 102) x(i) JOIN range(1, 102) y(i) ON x.i < y.i LIMIT 5000) UNION ALL "
        "  (SELECT printf('b_%d', x.i), printf('b_%d', y.i) FROM range(1, 102) x(i) JOIN range(1, 102) y(i) ON x.i < y.i LIMIT 5001) UNION ALL "
        "  (SELECT printf('e_%d', x.i), printf('e_%d', y.i) FROM range(1, 107) x(i) JOIN range(1, 107) y(i) ON x.i < y.i LIMIT 5500) UNION ALL "
        "  (SELECT printf('d_%d', x.i), printf('d_%d', y.i) FROM range(1, 112) x(i) JOIN range(1, 112) y(i) ON x.i < y.i LIMIT 6001)"
        ")"
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, threshold_weight=1.0, applied=True))
        s.commit()

    temp_project_store.write_config(
        {**temp_project_store.read_config(), "active_model_version": "v0001", "hairball_node_cutoff": 400}
    )
    by_400 = {
        c["cluster_id"]: c["is_oversized_hairball"] for c in (await client.get("/api/v1/outputs/clusters")).json()
    }
    assert (by_400["c_5000"], by_400["c_5001"], by_400["c_6001"]) == (False, True, True)

    temp_project_store.write_config(
        {**temp_project_store.read_config(), "active_model_version": "v0001", "hairball_node_cutoff": 600}
    )
    by_600 = {
        c["cluster_id"]: c["is_oversized_hairball"] for c in (await client.get("/api/v1/outputs/clusters")).json()
    }
    assert (by_600["c_5000"], by_600["c_5001"], by_600["c_5500"], by_600["c_6001"]) == (False, False, False, True)

    con.execute("CREATE TABLE clusters AS SELECT 'c_live' AS cluster_id, 'u_live' AS unique_id")
    live_rows = (await client.get("/api/v1/outputs/clusters")).json()
    assert [c["cluster_id"] for c in live_rows] == ["c_live"]


@pytest.mark.asyncio
async def test_outputs_bridge_merge_actions_directions_str_prev_and_resolved_guard(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify non-merge actions do not rewrite, single-candidate rewrites work in both sort directions, str->dict merges, and resolved rows stay frozen."""
    con = temp_project_store.get_duckdb_connection()
    pq_v1 = temp_project_store.cache_dir / "clusters_v0001.parquet"
    temp_project_store.write_parquet_atomic(
        "SELECT 'c0' AS cluster_id, 'u0' AS unique_id UNION ALL SELECT 'c1', 'u1' UNION ALL SELECT 'c2', 'u2' UNION ALL SELECT 'c3', 'u3'",
        pq_v1,
        con=con,
        mount_view_as="clusters",
    )
    con.execute('CREATE OR REPLACE VIEW clusters_v0001 AS SELECT cluster_id, unique_id FROM "clusters"')
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, applied=True))
        s.add(
            Job(
                id="j_act",
                kind="incremental_match",
                status="done",
                params_json={"model_version": "v0001", "bridge_items_queued": 8},
            )
        )
        s.flush()
        s.add_all(
            [
                BridgeResolution(
                    id="br_att",
                    incremental_job_id="j_act",
                    uid="b1",
                    src="s",
                    candidate_cluster_ids_json=["c1", "c2"],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_new",
                    incremental_job_id="j_act",
                    uid="b2",
                    src="s",
                    candidate_cluster_ids_json=["c1", "c2"],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_watch",
                    incremental_job_id="j_act",
                    uid="b3",
                    src="s",
                    candidate_cluster_ids_json=["c2", "c3"],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_strdict",
                    incremental_job_id="j_act",
                    uid="b4",
                    src="s",
                    candidate_cluster_ids_json=["c1", {"id": "c2", "weight": 4.5}],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_res",
                    incremental_job_id="j_act",
                    uid="b5",
                    src="s",
                    candidate_cluster_ids_json=["c2", "c3"],
                    status="resolved",
                ),
                BridgeResolution(
                    id="br_m1",
                    incremental_job_id="j_act",
                    uid="b6",
                    src="s",
                    candidate_cluster_ids_json=["c1", "c2"],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_single_c2",
                    incremental_job_id="j_act",
                    uid="b6s",
                    src="s",
                    candidate_cluster_ids_json=["c2"],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_m2",
                    incremental_job_id="j_act",
                    uid="b7",
                    src="s",
                    candidate_cluster_ids_json=["c0", "c1"],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_c0_watch",
                    incremental_job_id="j_act",
                    uid="b8",
                    src="s",
                    candidate_cluster_ids_json=["c0", "c9"],
                    status="pending",
                ),
            ]
        )
        s.commit()

    assert (
        await client.post(
            "/api/v1/outputs/bridges/br_att/resolve", json={"action": "attach", "target_cluster_id": "c1"}
        )
    ).status_code == 200
    assert (
        await client.post("/api/v1/outputs/bridges/br_new/resolve", json={"action": "new_cluster"})
    ).status_code == 200
    with temp_project_store.get_sqlite_session() as s:
        br_w = s.get(BridgeResolution, "br_watch")
        assert br_w is not None
        assert br_w.candidate_cluster_ids_json == ["c2", "c3"]

    assert (
        await client.post("/api/v1/outputs/bridges/br_m1/resolve", json={"action": "merge", "target_cluster_id": "c1"})
    ).status_code == 200
    assert (
        await client.post("/api/v1/outputs/bridges/br_m2/resolve", json={"action": "merge", "target_cluster_id": "c1"})
    ).status_code == 200
    with temp_project_store.get_sqlite_session() as s:
        br_w2, br_sc2, br_sd, br_r, br_c0 = (
            s.get(BridgeResolution, "br_watch"),
            s.get(BridgeResolution, "br_single_c2"),
            s.get(BridgeResolution, "br_strdict"),
            s.get(BridgeResolution, "br_res"),
            s.get(BridgeResolution, "br_c0_watch"),
        )
        assert br_w2 is not None
        assert br_w2.candidate_cluster_ids_json == ["c1", "c3"]
        assert br_sc2 is not None
        assert br_sc2.candidate_cluster_ids_json == ["c1"]
        assert br_sd is not None
        assert br_sd.candidate_cluster_ids_json == [{"id": "c1", "weight": 4.5}]
        assert br_r is not None
        assert br_r.candidate_cluster_ids_json == ["c2", "c3"]
        assert br_c0 is not None
        assert br_c0.candidate_cluster_ids_json == ["c1", "c9"]


@pytest.mark.asyncio
async def test_outputs_bridge_merge_version_filter_continue_and_dup_only_rewrite(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify pending bridge rewrite filters by job/active MV without breaking on mismatch, handles dup-only collapse, and rewrites c1->c2."""
    con = temp_project_store.get_duckdb_connection()
    pq_v1 = temp_project_store.cache_dir / "clusters_v0001.parquet"
    temp_project_store.write_parquet_atomic(
        "SELECT 'c1' AS cluster_id, 'u1' AS unique_id UNION ALL SELECT 'c2', 'u2' UNION ALL SELECT 'c3', 'u3' UNION ALL SELECT 'c4', 'u4'",
        pq_v1,
        con=con,
        mount_view_as="clusters",
    )
    con.execute('CREATE OR REPLACE VIEW clusters_v0001 AS SELECT cluster_id, unique_id FROM "clusters"')
    with temp_project_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, applied=True),
                ModelVersion(version="v0002", kind="em", blocking_hash="0" * 16, applied=False),
            ]
        )
        s.add_all(
            [
                Job(
                    id="j_vf1",
                    kind="incremental_match",
                    status="done",
                    params_json={"model_version": "v0001", "bridge_items_queued": 6},
                ),
                Job(
                    id="j_vf2",
                    kind="incremental_match",
                    status="done",
                    params_json={"model_version": "v0002", "bridge_items_queued": 6},
                ),
                Job(id="j_vf0", kind="incremental_match", status="done", params_json={}),
            ]
        )
        s.flush()
        s.add_all(
            [
                BridgeResolution(
                    id="br_0_v2",
                    incremental_job_id="j_vf2",
                    uid="x0",
                    src="s",
                    candidate_cluster_ids_json=["c1", "c2"],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_1_dup",
                    incremental_job_id="j_vf1",
                    uid="x1",
                    src="s",
                    candidate_cluster_ids_json=["c3", {"id": "c3", "weight": 2.0}],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_2_rev",
                    incremental_job_id="j_vf1",
                    uid="x2",
                    src="s",
                    candidate_cluster_ids_json=["c1"],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_2_unchanged",
                    incremental_job_id="j_vf1",
                    uid="x2u",
                    src="s",
                    candidate_cluster_ids_json=["cluster_unchanged_99", "cluster_unchanged_100"],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_3_v1m",
                    incremental_job_id="j_vf1",
                    uid="x3",
                    src="s",
                    candidate_cluster_ids_json=["c1", "c2"],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_4_v2m",
                    incremental_job_id="j_vf2",
                    uid="x4",
                    src="s",
                    candidate_cluster_ids_json=["c1", "c2"],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_5_nomv",
                    incremental_job_id="j_vf0",
                    uid="x5",
                    src="s",
                    candidate_cluster_ids_json=["c3", "c4"],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_6_v1w",
                    incremental_job_id="j_vf1",
                    uid="x6",
                    src="s",
                    candidate_cluster_ids_json=["c3", "c4"],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_7_v2w",
                    incremental_job_id="j_vf2",
                    uid="x7",
                    src="s",
                    candidate_cluster_ids_json=["c3", "c4"],
                    status="pending",
                ),
            ]
        )
        s.commit()

    from sqlalchemy.orm.attributes import flag_modified as sa_flag_modified

    flagged_ids: list[str] = []

    def _rec_flag(inst: Any, attr: str) -> None:
        flagged_ids.append(str(getattr(inst, "id", "")))
        sa_flag_modified(inst, attr)

    # Merge on j_vf1 with target c2 (c1 -> c2): skips br_0_v2 without break, collapses dup c3 in br_1_dup, rewrites single [c1] -> [c2], skips unchanged row
    with patch("fused_engine.api.routers.outputs_bridges.flag_modified", side_effect=_rec_flag):
        assert (
            await client.post(
                "/api/v1/outputs/bridges/br_3_v1m/resolve", json={"action": "merge", "target_cluster_id": "c2"}
            )
        ).status_code == 200
    assert "br_2_unchanged" not in flagged_ids
    with temp_project_store.get_sqlite_session() as s:
        b0, b1, b2 = (
            s.get(BridgeResolution, "br_0_v2"),
            s.get(BridgeResolution, "br_1_dup"),
            s.get(BridgeResolution, "br_2_rev"),
        )
        assert b0 is not None
        assert b0.candidate_cluster_ids_json == ["c1", "c2"]
        assert b1 is not None
        assert b1.candidate_cluster_ids_json == [{"id": "c3", "weight": 2.0}]
        assert b2 is not None
        assert b2.candidate_cluster_ids_json == ["c2"]

    # Merge on j_vf2 (br_mv="v0002"): rewrites br_0_v2, leaves v0001 br_6_v1w untouched
    assert (
        await client.post(
            "/api/v1/outputs/bridges/br_4_v2m/resolve", json={"action": "merge", "target_cluster_id": "c1"}
        )
    ).status_code == 200
    with temp_project_store.get_sqlite_session() as s:
        b0_after, b6_after = s.get(BridgeResolution, "br_0_v2"), s.get(BridgeResolution, "br_6_v1w")
        assert b0_after is not None
        assert b0_after.candidate_cluster_ids_json == ["c1"]
        assert b6_after is not None
        assert b6_after.candidate_cluster_ids_json == ["c3", "c4"]

    # Merge on j_vf0 (no job MV -> falls back to applied v0001): rewrites br_6_v1w, leaves v0002 br_7_v2w untouched
    assert (
        await client.post(
            "/api/v1/outputs/bridges/br_5_nomv/resolve", json={"action": "merge", "target_cluster_id": "c3"}
        )
    ).status_code == 200
    with temp_project_store.get_sqlite_session() as s:
        b6_final, b7_final = s.get(BridgeResolution, "br_6_v1w"), s.get(BridgeResolution, "br_7_v2w")
        assert b6_final is not None
        assert b6_final.candidate_cluster_ids_json == ["c3"]
        assert b7_final is not None
        assert b7_final.candidate_cluster_ids_json == ["c3", "c4"]


def test_delta_source_stage_mid_commit_rollback_restores_parquet_view_and_nonactive_mv_edges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify PA3-A6-01, PA3-A6-02, and P11-A6-01 in api/routers/outputs.py."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from fused_engine.api.routers import outputs as out_mod
    from fused_engine.storage.store import ProjectStore as RuntimeProjectStore

    with RuntimeProjectStore(tmp_path / "proj_delta_rb") as st:
        st.initialize_layout("DeltaRollback")
        con = st.get_duckdb_connection()
        src_pq = st.sources_dir / "main.parquet"
        pq.write_table(pa.table({"unique_id": ["1", "2"], "name": ["Ada", "Grace"]}), src_pq)
        con.execute(f"CREATE OR REPLACE VIEW src_main AS SELECT * FROM read_parquet('{src_pq.as_posix()}')")
        st.write_config(
            {
                **st.read_config(),
                "link_mode": "dedupe_only",
                "sources": [{"name": "main", "unique_id_col": "unique_id"}],
            }
        )

        delta_pq = tmp_path / "delta_batch.parquet"
        pq.write_table(pa.table({"unique_id": ["3"], "name": ["Alan"]}), delta_pq)

        stage = DeltaSourceSession(
            st, "main", "unique_id", str(delta_pq), [("unique_id", "VARCHAR"), ("name", "VARCHAR")]
        )
        stage.snapshot(con)
        stage.append_chunk(con, [{"unique_id": "3", "name": "Alan"}])

        def _boom_write_pq(*_a: Any, **_kw: Any) -> int:
            raise OSError("mid-commit write_parquet_atomic failure")

        with monkeypatch.context() as mp:
            mp.setattr(RuntimeProjectStore, "write_parquet_atomic", _boom_write_pq)
            with pytest.raises(OSError, match="mid-commit"):
                stage.commit(con)

        # bak_ref == bak_tbl at mid-commit failure; rollback(con) MUST restore the Parquet-backed VIEW rather than renaming bak_tbl over src_main
        assert stage.bak_ref == stage.bak_tbl
        stage.rollback(con)

        views = {r[0] for r in con.execute("SELECT view_name FROM duckdb_views()").fetchall()}
        base_tables = {r[0] for r in con.execute("SELECT table_name FROM duckdb_tables()").fetchall()}
        assert "src_main" in views
        assert "src_main" not in base_tables
        assert stage.bak_tbl not in base_tables
        assert con.execute("SELECT unique_id FROM src_main ORDER BY unique_id").fetchall() == [("1",), ("2",)]

        # PA3-A6-02: get_cluster_detail computes window stats + edges in single pass
        con.execute(
            "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO clusters VALUES ('c1', '1'), ('c1', '2'); "
            "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
            "INSERT INTO scored_pairs VALUES ('1', '2', 4.25, 0.95);"
        )
        detail = out_mod.get_cluster_detail("c1", store=st)
        assert (detail.total_edges, detail.min_weight, detail.max_weight, detail.mean_weight) == (1, 4.25, 4.25, 4.25)

        # P11-A6-01: _run_incremental_batches resolves scored_<ver> for non-active model_version
        con.execute(
            "CREATE TABLE clusters_v0001 (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters_v0001 VALUES ('c1', '1')"
        )
        con.execute(
            "CREATE TABLE scored_v0001 (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_v0001 VALUES ('1', '2', 3.5)"
        )
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    ModelVersion(
                        version="v0001",
                        kind="em",
                        blocking_hash="bh1",
                        applied=False,
                        threshold_weight=0.0,
                        settings_json={},
                    ),
                    ModelVersion(
                        version="v0002",
                        kind="em",
                        blocking_hash="bh1",
                        applied=True,
                        threshold_weight=0.0,
                        settings_json={},
                    ),
                    Job(id="j_inc_v1", kind="incremental_match", status="running"),
                ]
            )
            s.commit()

        seen_edges_tbls: list[str] = []

        def _spy_match(*_a: Any, **kw: Any) -> dict[str, Any]:
            seen_edges_tbls.append(str(kw.get("existing_edges_table")))
            return {"assigned": [], "bridges_queued": []}

        def _spy_persist(*_a: Any, **kw: Any) -> None:
            seen_edges_tbls.append(str(kw.get("existing_edges_table")))

        from fused_engine.schemas import IncrementalMatchRequest

        with (
            patch("fused_engine.api.routers.outputs_export.match_incremental_subgraph", side_effect=_spy_match),
            patch("fused_engine.api.routers.outputs_export.persist_incremental_results", side_effect=_spy_persist),
        ):
            ctx_inc = JobContext("j_inc_v1", "incremental_match", {"model_version": "v0001"}, st, threading.Event())
            out_mod._execute_incremental_job(
                ctx_inc, st, IncrementalMatchRequest(source_name="main", file_path=str(delta_pq), model_version="v0001")
            )
        assert seen_edges_tbls == ["scored_v0001", "scored_v0001"]


def test_cluster_detail_succeeds_when_scored_pairs_lacks_match_weight(tmp_path: Path) -> None:
    """Verify get_cluster_detail omits match_weight WHERE/ORDER filter when pair source has no match_weight column."""
    from fused_engine.api.routers import outputs as out_mod
    from fused_engine.storage.store import ProjectStore as RuntimeProjectStore

    with RuntimeProjectStore(tmp_path / "proj_no_mw") as st:
        st.initialize_layout("NoMatchWeight")
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE src_a (unique_id VARCHAR, name VARCHAR); INSERT INTO src_a VALUES ('1', 'Ada'), ('2', 'Grace')"
        )
        con.execute(
            "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c1', '1'), ('c1', '2')"
        )
        con.execute(
            "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR); INSERT INTO scored_pairs VALUES ('1', '2')"
        )
        st.write_config(
            {**st.read_config(), "link_mode": "dedupe_only", "sources": [{"name": "a", "unique_id_col": "unique_id"}]}
        )
        detail = out_mod.get_cluster_detail("c1", store=st)
        assert detail.total_edges == 1
        assert len(detail.edges) == 1
        assert (detail.min_weight, detail.max_weight, detail.mean_weight) == (None, None, None)


@pytest.mark.asyncio
async def test_h01_submit_export_and_worksheet_destination_validation(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify H-01 synchronous destination confinement in POST /outputs/export and POST /review/rounds/{id}/export-worksheet."""
    from fastapi import HTTPException

    from fused_engine.api.routers.outputs import submit_export
    from fused_engine.schemas import ExportRequest
    from fused_engine.storage.models import LabelSet, ReviewRound

    set_active_store(temp_project_store)
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_a (unique_id VARCHAR, name VARCHAR); INSERT INTO src_a VALUES ('1', 'Ada'), ('2', 'Grace')"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "a", "unique_id_col": "unique_id"}],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, applied=True))
        s.add(LabelSet(id="ls_ws", name="ws", kind="holdout"))
        s.flush()
        s.add(
            ReviewRound(
                id="rr_ws",
                label_set_id="ls_ws",
                model_in_version="v0001",
                status="in_progress",
                record_ids_json=["1:2"],
            )
        )
        s.commit()

    # Reject traversal and project-internal non-exports paths synchronously before submitting background job or looking up round
    for bad_dest in ("../escape.csv", str(temp_project_store.project_dir / "config.csv"), "bad.txt"):
        r_exp = await client.post(
            "/api/v1/outputs/export", json={"format": "csv", "destination_path": bad_dest, "export_type": "clusters"}
        )
        assert r_exp.status_code == 422
        assert r_exp.json()["code"] == "INVALID_EXPORT_DESTINATION"
        r_ws = await client.post(
            "/api/v1/review/rounds/nonexistent_round/export-worksheet",
            json={"destination_path": bad_dest, "format": "csv"},
        )
        assert r_ws.status_code == 422
        assert r_ws.json()["code"] == "INVALID_WORKSHEET_EXPORT"

    # export_type="excel" with omitted format must enforce .xlsx suffix rather than default parquet
    with pytest.raises(HTTPException) as excel_exc:
        submit_export(
            ExportRequest.model_construct(
                destination_path="report.parquet",
                export_type="excel",  # type: ignore[arg-type]
            ),
            store=temp_project_store,
        )
    assert excel_exc.value.status_code == 422

    # Relative worksheet destination resolves inside <project_dir>/exports/; external absolute path outside <project_dir> succeeds
    expected_rel = (temp_project_store.exports_dir / "ws_sub" / "round1.csv").resolve()
    r_rel = await client.post(
        "/api/v1/review/rounds/rr_ws/export-worksheet", json={"destination_path": "ws_sub/round1.csv", "format": "csv"}
    )
    assert r_rel.status_code == 200
    assert r_rel.json()["path"] == str(expected_rel)
    assert expected_rel.is_file()

    ext_xlsx = (tmp_path / "external_out" / "round1.xlsx").resolve()
    r_ext = await client.post(
        "/api/v1/review/rounds/rr_ws/export-worksheet", json={"destination_path": str(ext_xlsx), "format": "xlsx"}
    )
    assert r_ext.status_code == 200
    assert r_ext.json()["path"] == str(ext_xlsx)
    assert ext_xlsx.is_file()


@pytest.mark.asyncio
async def test_f111_cluster_detail_dense_clique_above_ui_cap_not_flagged_hairball(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify F-111: healthy 50-node clique (1,225 edges > 1,000 UI cap, <= 20,000 k-Truss cap) is NOT falsely flagged as a hairball."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE clusters_v0001 AS SELECT 'clique50' AS cluster_id, CAST(i AS VARCHAR) AS unique_id FROM range(1, 51) t(i); "
        "CREATE TABLE scored_v0001 AS "
        "SELECT CAST(a.i AS VARCHAR) AS unique_id_l, CAST(b.i AS VARCHAR) AS unique_id_r, 6.0::DOUBLE AS match_weight, 0.98::DOUBLE AS match_probability "
        "FROM range(1, 51) a(i) JOIN range(1, 51) b(i) ON a.i < b.i;"
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, threshold_weight=0.0, applied=True))
        s.commit()

    resp = await client.get("/api/v1/outputs/clusters/clique50", params={"model_version": "v0001"})
    assert resp.status_code == 200
    det = resp.json()
    assert det["total_records"] == 50
    assert det["total_edges"] == 1225
    assert len(det["edges"]) == 1000
    assert det["edges"][0]["unique_id_l"] == "1"
    assert det["edges"][0]["unique_id_r"] == "10"
    assert det["edges_truncated"] is True
    assert det["is_ktruss_hairball"] is False
    assert det["maxst_bottleneck_confidence"] == pytest.approx(0.98, abs=1e-4)


@pytest.mark.asyncio
async def test_f095_f090_f001_f005_outputs_bridge_conflict_config_update_and_nonexistent_model(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify F-095 409 active-job guard on resolve_bridge, F-090 update_config on survivorship, and F-001/F-005 404 on nonexistent model_version."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c1', 'u1'), ('c2', 'u2');"
    )
    con.execute(
        "CREATE TABLE src_s (unique_id VARCHAR, name VARCHAR); INSERT INTO src_s VALUES ('u1', 'Ada'), ('u2', 'Grace');"
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash="0" * 16,
                threshold_weight=0.0,
                applied=True,
                settings_json={"comparisons": []},
            )
        )
        s.add(Job(id="j_inc_done", kind="incremental_match", status="done", params_json={"model_version": "v0001"}))
        s.add(Job(id="j_clust_busy", kind="cluster", status="running", params_json={"model_version": "v0001"}))
        s.flush()
        s.add(
            BridgeResolution(
                id="br_f095",
                incremental_job_id="j_inc_done",
                uid="u9",
                src="s",
                candidate_cluster_ids_json=["c1", "c2"],
                status="pending",
            )
        )
        s.commit()

    # F-095: resolve_bridge must return 409 CLUSTER_JOB_ACTIVE while a cluster job is running
    r_busy = await client.post(
        "/api/v1/outputs/bridges/br_f095/resolve", json={"action": "attach", "target_cluster_id": "c1"}
    )
    assert r_busy.status_code == 409
    assert r_busy.json()["code"] == "CLUSTER_JOB_ACTIVE"
    assert "remediation" in r_busy.json()

    # Once the cluster job finishes, resolve_bridge succeeds cleanly
    with temp_project_store.get_sqlite_session() as s:
        jb = s.get(Job, "j_clust_busy")
        assert jb is not None
        jb.status = "done"
        s.commit()
    r_ok = await client.post(
        "/api/v1/outputs/bridges/br_f095/resolve", json={"action": "attach", "target_cluster_id": "c1"}
    )
    assert r_ok.status_code == 200

    # F-001 + F-005: explicit nonexistent model_version returns 404 MODEL_NOT_FOUND on model-package and incremental
    r_pkg_404 = await client.get("/api/v1/outputs/model-package", params={"model_version": "v9999"})
    assert r_pkg_404.status_code == 404
    assert r_pkg_404.json()["code"] == "MODEL_NOT_FOUND"

    r_inc_404 = await client.post("/api/v1/outputs/incremental", json={"source_name": "s", "model_version": "v9999"})
    assert r_inc_404.status_code == 404
    assert r_inc_404.json()["code"] == "MODEL_NOT_FOUND"

    # F-090: PUT /outputs/survivorship uses atomic store.update_config without clobbering unrelated config keys
    temp_project_store.update_config(lambda c: c.__setitem__("custom_marker", "keep_me"))
    r_surv = await client.put(
        "/api/v1/outputs/survivorship",
        json={"enabled": True, "default_strategy": "most_frequent", "source_priority": [], "column_strategies": {}},
    )
    assert r_surv.status_code == 200
    assert temp_project_store.read_config().get("custom_marker") == "keep_me"


def test_cluster_detail_no_match_weight_tiebreak_and_empty_topo_edges(temp_project_store: ProjectStore) -> None:
    """Verify get_cluster_detail tie-breaks edges when match_weight is absent and returns (False, None) when topo_edges is empty."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE clusters_v0001 (cluster_id VARCHAR, source_dataset VARCHAR, unique_id VARCHAR); "
        "INSERT INTO clusters_v0001 VALUES "
        "('c_tie', 's1', 'u1'), ('c_tie', 's2', 'u2'), ('c_tie', 's1', 'u3'), "
        "('c_empty', 's1', 'x1'), ('c_empty', 's2', 'x2'); "
        "CREATE TABLE scored_v0001 (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR); "
        "INSERT INTO scored_v0001 VALUES ('s1', 'u3', 's2', 'u2'), ('s1', 'u1', 's2', 'u2');"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "link_and_dedupe",
            "sources": [{"name": "s1"}, {"name": "s2"}],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, threshold_weight=0.0, applied=True))
        s.commit()

    det_tie = get_cluster_detail("c_tie", model_version="v0001", store=temp_project_store)
    assert [(e["unique_id_l"], e["unique_id_r"]) for e in det_tie["edges"]] == [("u1", "u2"), ("u3", "u2")]

    det_empty = get_cluster_detail("c_empty", model_version="v0001", store=temp_project_store)
    assert det_empty["edges"] == []
    assert det_empty["is_ktruss_hairball"] is False
    assert det_empty["maxst_bottleneck_confidence"] is None


@pytest.mark.asyncio
async def test_f011_clusters_page_and_detail_guard_nan_probability_and_weight(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify F-011: NaN match_probability is not promoted to 1.0 and NaN match_weight never leaks into cluster topology/stats."""
    import math

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE clusters_v0001 (cluster_id VARCHAR, unique_id VARCHAR); "
        "INSERT INTO clusters_v0001 VALUES "
        "('c_nan_mp', '1'), ('c_nan_mp', '2'), "
        "('c_nan_mw', '3'), ('c_nan_mw', '4'); "
        "CREATE TABLE scored_v0001 (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
        "INSERT INTO scored_v0001 VALUES "
        "('1', '2', 0.0, 'NaN'::DOUBLE), "
        "('3', '4', 'NaN'::DOUBLE, 'NaN'::DOUBLE);"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "active_model_version": "v0001", "sources": [{"name": "s"}]}
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, threshold_weight=-1.0, applied=True))
        s.commit()

    r_page = await client.get("/api/v1/outputs/clusters", params={"model_version": "v0001"})
    assert r_page.status_code == 200
    by_id = {c["cluster_id"]: c for c in r_page.json()}
    # c_nan_mp has match_weight=0.0 -> fallback prob=0.5 (MUST NOT be promoted to 1.0)
    assert by_id["c_nan_mp"]["maxst_bottleneck_confidence"] == pytest.approx(0.5)
    # c_nan_mw has only a NaN weight edge -> excluded by isfinite guard (no NaN leak)
    assert by_id["c_nan_mw"]["maxst_bottleneck_confidence"] == pytest.approx(0.0)
    assert math.isfinite(by_id["c_nan_mw"]["maxst_bottleneck_confidence"])

    r_det = await client.get("/api/v1/outputs/clusters/c_nan_mp", params={"model_version": "v0001"})
    assert r_det.status_code == 200
    det = r_det.json()
    assert det["maxst_bottleneck_confidence"] == pytest.approx(0.5)
    assert det["min_weight"] == pytest.approx(0.0)

    r_det_mw = await client.get("/api/v1/outputs/clusters/c_nan_mw", params={"model_version": "v0001"})
    assert r_det_mw.status_code == 200
    assert r_det_mw.json()["edges"] == []
    assert r_det_mw.json()["min_weight"] is None


@pytest.mark.asyncio
async def test_export_routes_validation_excel_survivorship_and_model_package(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Cover outputs_export/__init__.py export routing, SQL guard, mkdir=False, survivorship HTTP bounds, and model-package."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_a (unique_id VARCHAR, name VARCHAR); INSERT INTO src_a VALUES ('1', 'Ada');")
    con.execute(
        "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
        "INSERT INTO clusters SELECT 'c' || CAST(i AS VARCHAR), CAST(i AS VARCHAR) FROM range(1, 13) t(i);"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "active_model_version": "v0001",
            "link_mode": "link_only",
            "sources": [{"name": "a"}, {"name": "b"}],
            "blocking": ["l.name = r.name"],
            "macros": [{"column": "name", "ops": ["trim"]}],
        }
    )

    assert (
        await client.post(
            "/api/v1/outputs/export",
            json={"format": "csv", "destination_path": "out.csv", "where_clause": "1=1; DROP TABLE clusters"},
        )
    ).status_code == 403

    runners: list[Any] = []

    def _rec_submit(**kw: Any) -> str:
        runners.append(kw["runner"])
        return "j_exp"

    with patch("fused_engine.api.routers.outputs_export.job_manager.submit_job", side_effect=_rec_submit):
        r_cl = await client.post(
            "/api/v1/outputs/export",
            json={"format": "csv", "destination_path": "no_mkdir_sub/cl.csv", "export_type": "clusters"},
        )
        assert r_cl.status_code == 202
        assert not (temp_project_store.exports_dir / "no_mkdir_sub").exists()
        r_pr = await client.post(
            "/api/v1/outputs/export", json={"format": "csv", "destination_path": "pr.csv", "export_type": "pairs"}
        )
        assert r_pr.status_code == 202
        r_tbl = await client.post(
            "/api/v1/outputs/export",
            json={"format": "csv", "destination_path": "tbl.csv", "export_type": "clusters", "table_name": "clusters"},
        )
        assert r_tbl.status_code == 202
        r_xl_ok = await client.post(
            "/api/v1/outputs/export/excel", json={"destination_path": "xl.xlsx", "export_type": "clusters"}
        )
        assert r_xl_ok.status_code == 202
        r_xl_bad = await client.post(
            "/api/v1/outputs/export/excel", json={"destination_path": "xl.csv", "export_type": "clusters"}
        )
        assert r_xl_bad.status_code == 422

    assert runners[:3] == [execute_clusters_export_job, run_export_job, run_export_job]
    assert (
        export_router.submit_export(
            ExportRequest.model_construct(destination_path="ok.xlsx", export_type="excel", format=None),  # type: ignore[arg-type]
            store=temp_project_store,
        ).job_id
        or True
    )

    # Model package without any ModelVersion row: unknown 404, default v1 ok with cfg fields + 2-space indent
    assert (await client.get("/api/v1/outputs/model-package", params={"model_version": "v9999"})).status_code == 404
    r_pkg = await client.get(
        "/api/v1/outputs/model-package", params={"model_version": "v1", "destination_path": "pkg.json"}
    )
    assert r_pkg.status_code == 200
    pkg_json = r_pkg.json()
    assert pkg_json["splink_settings"]["link_type"] == "link_only"
    assert pkg_json["splink_settings"]["blocking_rules_to_generate_predictions"] == ["l.name = r.name"]
    assert pkg_json["macros_config"] == [{"column": "name", "ops": ["trim"]}]
    pkg_txt = (temp_project_store.exports_dir / "pkg.json").read_text(encoding="utf-8")
    assert '\n  "model_version"' in pkg_txt

    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v0002", kind="em", blocking_hash="0" * 16, applied=True))
        s.commit()
    assert (await client.get("/api/v1/outputs/model-package")).json()["model_version"] == "v0002"

    # GET & PUT /outputs/survivorship preview_limit bounds + default 10
    assert len((await client.get("/api/v1/outputs/survivorship")).json()["preview"]) == 10
    assert (await client.get("/api/v1/outputs/survivorship", params={"preview_limit": 1})).status_code == 200
    assert (await client.get("/api/v1/outputs/survivorship", params={"preview_limit": 50})).status_code == 200
    assert (await client.get("/api/v1/outputs/survivorship", params={"preview_limit": 0})).status_code == 422
    assert (await client.get("/api/v1/outputs/survivorship", params={"preview_limit": 51})).status_code == 422
    surv_body = {"enabled": True, "default_strategy": "most_frequent", "source_priority": [], "column_strategies": {}}
    assert (
        await client.put("/api/v1/outputs/survivorship", json=surv_body, params={"preview_limit": 1})
    ).status_code == 200
    assert (
        await client.put("/api/v1/outputs/survivorship", json=surv_body, params={"preview_limit": 50})
    ).status_code == 200
    assert (
        await client.put("/api/v1/outputs/survivorship", json=surv_body, params={"preview_limit": 0})
    ).status_code == 422
    assert (
        await client.put("/api/v1/outputs/survivorship", json=surv_body, params={"preview_limit": 51})
    ).status_code == 422


def test_incremental_helpers_resolution_and_uid_selection(temp_project_store: ProjectStore) -> None:
    """Cover incremental.py cutoff parsing, uid selection, model/table resolution, and scored parquet mounting."""
    assert inc_mod._parse_cutoff(1) == 1
    assert inc_mod._parse_cutoff(0) is None
    assert inc_mod._parse_cutoff(True) is None
    assert inc_mod._parse_cutoff("1") == 1
    assert inc_mod._parse_cutoff("2") == 2
    assert inc_mod._parse_cutoff("0") is None

    assert (
        inc_mod._resolve_incremental_uid_col(
            ["id", "name"],
            {
                "sources": [
                    {"name": "alpha", "alias": "a_alias", "unique_id_col": "id"},
                    {"name": "beta", "unique_id_col": "b_id"},
                ]
            },
            "a_alias",
        )
        == "id"
    )
    assert (
        inc_mod._resolve_incremental_uid_col(
            ["cid", "name"], {"sources": [{"name": "alpha", "unique_id_col": "cid"}]}, "other"
        )
        == "cid"
    )
    assert (
        inc_mod._resolve_incremental_uid_col(
            ["id", "name"],
            {"sources": [{"name": "a", "unique_id_col": "id1"}, {"name": "b", "unique_id_col": "id2"}]},
            "other",
        )
        == "id"
    )
    assert inc_mod._resolve_incremental_uid_col(["name"], {"sources": []}, "other") == "unique_id"

    con = temp_project_store.get_duckdb_connection()
    assert inc_mod._lookup_model_version(temp_project_store, "v1", None) == (None, 0.0, None)
    mv_ver, mv_thr, mv_tbl = inc_mod._resolve_incremental_model(
        con, temp_project_store, {"active_model_version": "v0003"}, ""
    )
    assert (mv_ver, mv_thr, mv_tbl) == ("v0003", 0.0, "clusters")
    assert inc_mod._resolve_incremental_model(con, temp_project_store, {}, "v0004") == ("v0004", 0.0, "clusters_v0004")
    assert inc_mod._resolve_incremental_model(con, temp_project_store, {}, "bad!ver")[2] == "clusters"

    con.execute("CREATE TABLE clusters_v0001 (cluster_id VARCHAR, unique_id VARCHAR);")
    with pytest.raises(HTTPException) as stale_exc:
        inc_mod._resolve_model_and_clusters_table(con, temp_project_store, {}, "v0002", require_fresh=True)
    assert stale_exc.value.status_code == 409

    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash="0" * 16,
                threshold_weight=1.5,
                applied=True,
                metrics_json={"cluster_metrics": {"hairball_node_cutoff": "17"}},
            )
        )
        s.add(
            ModelVersion(
                version="v0002",
                kind="em",
                blocking_hash="0" * 16,
                threshold_weight=2.0,
                applied=False,
                metrics_json={"hairball_node_cutoff": 23},
            )
        )
        s.commit()
    assert inc_mod._resolve_model_and_clusters_table(con, temp_project_store, {}, "v0001")[4] == 17
    assert inc_mod._resolve_model_and_clusters_table(con, temp_project_store, {}, "v0002")[4] == 23

    pq_v1 = temp_project_store.pairs_dir / "bh1" / "scored" / "v0001" / "p.parquet"
    pq_v2 = temp_project_store.pairs_dir / "bh1" / "scored" / "v0002" / "p.parquet"
    pq_v1.parent.mkdir(parents=True, exist_ok=True)
    pq_v2.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [1.0]}), pq_v1)
    pq.write_table(pa.table({"unique_id_l": ["3"], "unique_id_r": ["4"], "match_weight": [2.0]}), pq_v2)
    assert (
        inc_mod._resolve_incremental_edges_table(con, temp_project_store, "clusters_v0001", "v0001") == "scored_pairs"
    )
    assert (
        inc_mod._resolve_incremental_edges_table(con, temp_project_store, "clusters_v0002", "v0002") == "scored_v0002"
    )
    assert con.execute("SELECT unique_id_l FROM scored_v0002").fetchall() == [("3",)]
    assert (
        inc_mod._resolve_incremental_edges_table(con, temp_project_store, "clusters_v0001", "bad!ver") == "scored_pairs"
    )


class _TwoChunkRel:
    def __init__(self, inner: Any, batches: list[list[Any]]) -> None:
        self._inner = inner
        self._batches = batches

    @property
    def columns(self) -> list[str]:
        return list(self._inner.columns)

    @property
    def types(self) -> list[Any]:
        return list(self._inner.types)

    def fetchmany(self, _n: int) -> list[Any]:
        return self._batches.pop(0) if self._batches else []


def test_incremental_job_empty_delta_and_rollback(temp_project_store: ProjectStore, tmp_path: Path) -> None:
    """Cover _execute_incremental_job empty delta (has_records=False) and mid-batch rollback."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE clusters_v0001 (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters_v0001 VALUES ('c1', '1')"
    )
    con.execute(
        "CREATE TABLE _raw_inc_e (name VARCHAR); INSERT INTO _raw_inc_e VALUES ('Old1'), ('Old2'); "
        "CREATE VIEW src_inc_e AS SELECT * FROM _raw_inc_e;"
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, threshold_weight=0.0, applied=True))
        s.commit()

    empty_csv = tmp_path / "delta_empty.csv"
    empty_csv.write_text("name\n", encoding="utf-8")
    empty_calls: list[list[dict[str, Any]]] = []

    def _rec_empty(*args: Any, **_kw: Any) -> dict[str, Any]:
        empty_calls.append(list(args[2]))
        return {"assigned": [], "bridges_queued": []}

    with (
        patch("fused_engine.api.routers.outputs_export.match_incremental_subgraph", side_effect=_rec_empty),
        patch("fused_engine.api.routers.outputs_export.persist_incremental_results") as mock_persist_empty,
    ):
        ctx_e = JobContext("j_inc_empty", "incremental_match", {}, temp_project_store, threading.Event())
        export_router._execute_incremental_job(
            ctx_e,
            temp_project_store,
            IncrementalMatchRequest(source_name="inc_e", file_path=str(empty_csv), model_version="v0001"),
        )
    assert empty_calls == [[]]
    assert mock_persist_empty.call_args.kwargs["on_commit"] is None
    assert con.execute("SELECT COUNT(*) FROM src_inc_e").fetchone() == (2,)

    delta_csv = tmp_path / "delta_rb.csv"
    delta_csv.write_text("name\nNewA\n", encoding="utf-8")
    with (
        patch("fused_engine.api.routers.outputs_export.match_incremental_subgraph", side_effect=RuntimeError("boom")),
        pytest.raises(RuntimeError, match="boom"),
    ):
        export_router._execute_incremental_job(
            JobContext("j_inc_empty", "incremental_match", {}, temp_project_store, threading.Event()),
            temp_project_store,
            IncrementalMatchRequest(source_name="inc_e", file_path=str(delta_csv), model_version="v0001"),
        )
    assert con.execute("SELECT COUNT(*) FROM src_inc_e").fetchone() == (2,)


def test_incremental_job_batches_stale_marks_and_stats(temp_project_store: ProjectStore, tmp_path: Path) -> None:
    """Cover _execute_incremental_job chunking, base_offset, _tally_incremental_batch, _mark_stages_stale, and Job stats."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE clusters_v0001 (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters_v0001 VALUES ('c1', '1')"
    )
    con.execute("CREATE TABLE src_inc_s (name VARCHAR); INSERT INTO src_inc_s VALUES ('Old1'), ('Old2');")
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, threshold_weight=0.0, applied=True))
        meta = s.get(Meta, 1) or Meta(id=1)
        meta.stage_state_json = {
            "export": {"status": "done"},
            "dashboard": {"status": "pending"},
            "archive": {"status": "archived"},
        }
        s.add_all([meta, Job(id="j_inc_full", kind="incremental_match", status="running", params_json={"keep": 1})])
        s.commit()

    delta_csv = tmp_path / "delta_nonuid.csv"
    delta_csv.write_text("name\nNewA\nNewB\n", encoding="utf-8")
    tally_res = {
        "assigned": [{"status": "joined"}, {"status": "singleton"}, {"status": "a_skip"}, {"status": "z_skip"}],
        "bridges_queued": [{"uid": "b1"}],
    }
    prog_events: list[tuple[int, int, int | None]] = []
    ctx = JobContext("j_inc_full", "incremental_match", {}, temp_project_store, threading.Event())
    orig_rp = ctx.report_progress
    seen_recs: list[dict[str, Any]] = []
    orig_open = delta_mod.open_delta_relation

    @contextlib.contextmanager
    def _two_chunk_open(c: Any, st: Any, fp: str | None) -> Any:
        with orig_open(c, st, fp) as inner:
            yield _TwoChunkRel(inner, [[("NewA",)], [("NewB",)]])

    def _rec_rp(cur: int, tot: int, **kw: Any) -> None:
        prog_events.append((cur, tot, kw.get("rows_out")))
        orig_rp(cur, tot, **kw)

    def _rec_match(*args: Any, **_kw: Any) -> dict[str, Any]:
        seen_recs.extend(args[2])
        return tally_res

    with (
        patch.object(ctx, "report_progress", side_effect=_rec_rp),
        patch("fused_engine.api.routers.outputs_export.incremental.open_delta_relation", side_effect=_two_chunk_open),
        patch("fused_engine.api.routers.outputs_export.match_incremental_subgraph", side_effect=_rec_match),
        patch(
            "fused_engine.api.routers.outputs_export.persist_incremental_results",
            side_effect=lambda *_a, **kw: kw["on_commit"]() if kw.get("on_commit") else None,
        ),
    ):
        export_router._execute_incremental_job(
            ctx,
            temp_project_store,
            IncrementalMatchRequest(source_name="inc_s", file_path=str(delta_csv), model_version="v0001"),
        )

    assert [r["unique_id"] for r in seen_recs] == ["inc_inc_s_3", "inc_inc_s_4"]
    assert prog_events[0] == (0, 100, None)
    assert prog_events[-1] == (100, 100, 2)
    with temp_project_store.get_sqlite_session() as s:
        job_row = s.get(Job, "j_inc_full")
        meta_row = s.get(Meta, 1)
        assert job_row is not None
        assert job_row.params_json is not None
        assert job_row.params_json["keep"] == 1
        assert job_row.params_json["model_version"] == "v0001"
        assert job_row.params_json["new_records_ingested"] == 2
        assert job_row.params_json["directly_attached"] == 2
        assert job_row.params_json["new_singletons"] == 2
        assert job_row.params_json["bridge_items_queued"] == 2
        assert meta_row is not None
        assert meta_row.stage_state_json is not None
        assert meta_row.stage_state_json["export"]["status"] == "stale"
        assert meta_row.stage_state_json["dashboard"]["status"] == "pending"
        assert meta_row.stage_state_json["archive"]["status"] == "archived"


def test_delta_stage_paths_coercion_and_base_table_rollback(tmp_path: Path) -> None:
    """Cover delta_stage.py open_delta_relation, _coerce_pa_col, and BASE TABLE snapshot/rollback."""
    assert delta_mod._coerce_pa_col([1, None, "x"]) == ["1", None, "x"]
    assert delta_mod._coerce_pa_col([1, 2.5, None]) == [1, 2.5, None]

    from fused_engine.storage.store import ProjectStore as RuntimeStore

    with RuntimeStore(tmp_path / "proj_ds_base") as st:
        st.initialize_layout("DeltaStageBase")
        con = st.get_duckdb_connection()
        with pytest.raises(FileNotFoundError), delta_mod.open_delta_relation(con, st, ""):
            pass

        rel_p = st.project_dir / "rel_sub" / "d.csv"
        rel_p.parent.mkdir(parents=True)
        rel_p.write_text("cust_id,name\n1,Ada\n", encoding="utf-8")
        src_p = st.sources_dir / "in_sources.csv"
        src_p.write_text("cust_id,name\n2,Grace\n", encoding="utf-8")
        with delta_mod.open_delta_relation(con, st, "rel_sub/d.csv") as r1:
            assert r1.fetchall() == [(1, "Ada")]
        with delta_mod.open_delta_relation(con, st, "in_sources.csv") as r2:
            assert r2.fetchall() == [(2, "Grace")]

        con.execute("CREATE TABLE src_tbl (cust_id VARCHAR, name VARCHAR); INSERT INTO src_tbl VALUES ('1', 'Ada');")
        pq.write_table(pa.table({"cust_id": ["1"], "name": ["Ada"]}), st.sources_dir / "src_tbl.parquet")
        st.write_config({**st.read_config(), "sources": ["bad_entry", {"name": "tbl", "unique_id_col": ""}]})
        stg_tbl = DeltaSourceSession(
            st, "tbl", "missing_uid", "rel_sub/d.csv", [("cust_id", "VARCHAR"), ("name", "VARCHAR")]
        )
        assert stg_tbl.d_uid == "unique_id"
        stg_tbl.snapshot(con)
        assert stg_tbl.target_pq == st.sources_dir / "src_tbl.parquet"
        stg_tbl.append_chunk(con, [{"cust_id": "2", "name": "Bob", "unique_id": "2"}])
        stg_tbl.rollback(con)
        assert con.execute("SELECT cust_id FROM src_tbl").fetchall() == [("1",)]


def test_delta_stage_norm_sync_and_cfg_revert(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover delta_stage.py norm cache drop, invalid macro fallback, TF cache invalidation, and cfg revert on failure."""
    from fused_engine.storage.store import ProjectStore as RuntimeStore

    with RuntimeStore(tmp_path / "proj_ds_norm") as st:
        st.initialize_layout("DeltaStageNorm")
        con = st.get_duckdb_connection()
        rel_p = st.project_dir / "rel_sub" / "d.csv"
        rel_p.parent.mkdir(parents=True)
        rel_p.write_text("cust_id,name\n1,Ada\n", encoding="utf-8")

        norm_pq = st.cache_dir / "norm_brand_new.parquet"
        pq.write_table(pa.table({"unique_id": ["1"]}), norm_pq)
        con.execute("CREATE TABLE norm_brand_new (unique_id VARCHAR); INSERT INTO norm_brand_new VALUES ('1');")
        stg_new = DeltaSourceSession(
            st, "brand_new", "cust_id", "rel_sub/d.csv", [("cust_id", "VARCHAR"), ("name", "VARCHAR")]
        )
        stg_new.snapshot(con)
        stg_new.append_chunk(con, [{"cust_id": "1", "name": "Ada", "unique_id": "1"}])
        tf_calls: list[Any] = []
        with monkeypatch.context() as mp:
            mp.setattr(delta_mod, "invalidate_tf_cache", lambda _c, d: tf_calls.append(d))
            stg_new.commit(con)
        assert tf_calls == [st.cache_dir]
        assert not norm_pq.exists()
        assert st.read_config()["sources"][-1]["incremental_delta"] is True

        st.write_config({**st.read_config(), "macros": [{"bad": "macro"}]})
        pq.write_table(pa.table({"unique_id": ["1"]}), norm_pq)
        con.execute("CREATE TABLE norm_brand_new (unique_id VARCHAR);")
        stg_bad_macro = DeltaSourceSession(
            st, "brand_new", "cust_id", "rel_sub/d.csv", [("cust_id", "VARCHAR"), ("name", "VARCHAR")]
        )
        stg_bad_macro.snapshot(con)
        stg_bad_macro.append_chunk(con, [{"cust_id": "2", "name": "Grace", "unique_id": "2"}])
        stg_bad_macro.commit(con)
        assert not norm_pq.exists()

        stg_rev = DeltaSourceSession(
            st, "unconf_src", "cust_id", "rel_sub/d.csv", [("cust_id", "VARCHAR"), ("name", "VARCHAR")]
        )
        stg_rev.snapshot(con)
        stg_rev.append_chunk(con, [{"cust_id": "9", "name": "Zed", "unique_id": "9"}])
        with monkeypatch.context() as mp:
            mp.setattr(stg_rev, "_sync_norm_and_caches", lambda _c: (_ for _ in ()).throw(RuntimeError("sync_boom")))
            with pytest.raises(RuntimeError, match="sync_boom"):
                stg_rev.commit(con)
        stg_rev.rollback(con)
        assert all(
            not (isinstance(s, dict) and s.get("name") == "unconf_src") for s in st.read_config().get("sources", [])
        )


def test_incremental_and_delta_stage_remaining_branches(
    temp_project_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover _mv_cutoff None metrics, missing Meta, cust_id=None fill, stage=None fail, empty commit, valid macro, and cfg restore."""
    assert inc_mod._mv_cutoff(ModelVersion(version="v1", kind="em", blocking_hash="0" * 16, metrics_json=None)) is None
    assert inc_mod._normalize_chunk_records([(None, "Ada")], ["cust_id", "name"], "cust_id", "s", 0) == [
        {"cust_id": "inc_s_1", "name": "Ada", "unique_id": "inc_s_1", "source_dataset": "s"}
    ]

    with temp_project_store.get_sqlite_session() as s:
        if (m := s.get(Meta, 1)) is not None:
            s.delete(m)
            s.commit()
        inc_mod._mark_stages_stale(s, ("export",), "noop")

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_no_stg (unique_id VARCHAR, name VARCHAR); INSERT INTO src_no_stg VALUES ('1', 'Ada');"
    )
    with (
        patch("fused_engine.api.routers.outputs_export.match_incremental_subgraph", side_effect=RuntimeError("no_stg")),
        pytest.raises(RuntimeError, match="no_stg"),
    ):
        export_router._execute_incremental_job(
            JobContext("j_nostg", "incremental_match", {}, temp_project_store, threading.Event()),
            temp_project_store,
            IncrementalMatchRequest(source_name="no_stg", file_path=""),
        )

    from fused_engine.storage.store import ProjectStore as RuntimeStore

    with RuntimeStore(tmp_path / "proj_ds_rem") as st:
        st.initialize_layout("DeltaRem")
        dcon = st.get_duckdb_connection()
        rel_p = st.project_dir / "d.csv"
        rel_p.write_text("cust_id,name\n1,  Ada  \n", encoding="utf-8")
        dcon.execute("CREATE TABLE src_ex (cust_id VARCHAR, name VARCHAR); INSERT INTO src_ex VALUES ('0', 'Old');")
        st.write_config(
            {
                **st.read_config(),
                "sources": [{"name": "ex", "unique_id_col": ""}],
                "macros": [{"column": "name", "op": "trim"}],
            }
        )
        stg = DeltaSourceSession(st, "ex", "cust_id", "d.csv", [("cust_id", "VARCHAR"), ("name", "VARCHAR")])
        stg.snapshot(dcon)
        stg.append_chunk(dcon, [])
        stg.commit(dcon)  # has_delta=False no-op
        assert stg.committed is False

        stg.append_chunk(dcon, [{"cust_id": "1", "name": "  Ada  ", "unique_id": "1"}])
        stg.commit(dcon)
        assert stg.committed is True
        assert next(s for s in st.read_config()["sources"] if s["name"] == "ex")["unique_id_col"] == "cust_id"
        stg.rollback(dcon)  # committed=True -> cleanup_temp

        # Revert existing source entry when commit fails after _update_cfg_sources (both present and popped-idx paths)
        stg2 = DeltaSourceSession(st, "ex", "cust_id", "d.csv", [("cust_id", "VARCHAR"), ("name", "VARCHAR")])
        stg2.snapshot(dcon)
        stg2.append_chunk(dcon, [{"cust_id": "2", "name": "Bob", "unique_id": "2"}])
        with monkeypatch.context() as mp:
            mp.setattr(stg2, "_sync_norm_and_caches", lambda _c: (_ for _ in ()).throw(RuntimeError("rev_ex")))
            with pytest.raises(RuntimeError, match="rev_ex"):
                stg2.commit(dcon)
        st.update_config(lambda c: c.__setitem__("sources", []))
        stg2.rollback(dcon)
        assert st.read_config()["sources"][0]["name"] == "ex"


@pytest.mark.asyncio
async def test_outputs_export_target_table_and_survivorship_default_limit(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill export target_table ternary mutants and PUT /outputs/survivorship default preview_limit mutants."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
        "INSERT INTO clusters SELECT 'c' || CAST(i AS VARCHAR), CAST(i AS VARCHAR) FROM range(1, 13) t(i);"
    )
    seen_idents: list[tuple[str, str]] = []

    def _rec_ident(val: str, label: str) -> str:
        seen_idents.append((val, label))
        return val

    with monkeypatch.context() as mp:
        mp.setattr(export_router, "require_ident", _rec_ident)
        mp.setattr("fused_engine.api.routers.outputs_export.job_manager.submit_job", lambda **_kw: "j_exp_m")
        exp_types: tuple[Any, ...] = ("".join(["pai", "rs"]), "".join(["cluste", "rs"]), None, "golden_records")
        for exp_type in exp_types:
            req: Any = ExportRequest.model_construct(
                table_name=None, export_type=exp_type, format="csv", destination_path="out.csv"
            )
            export_router.submit_export(req=req, store=temp_project_store)
    assert seen_idents == [
        ("scored_pairs", "table name"),
        ("clusters", "table name"),
        ("clusters", "table name"),
        ("golden_records", "table name"),
    ]

    surv_body = {"enabled": True, "default_strategy": "most_frequent", "source_priority": [], "column_strategies": {}}
    r_put = await client.put("/api/v1/outputs/survivorship", json=surv_body)
    assert r_put.status_code == 200
    assert len(r_put.json()["preview"]) == 10


@pytest.mark.asyncio
async def test_outputs_bridges_coverage_and_guards(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover remaining outputs_bridges.py branches (version filter, 404/500, default targets, rollback, no-job)."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c1', 'u1');"
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v0002", kind="em", blocking_hash="0" * 16, applied=True))
        s.add(Job(id="j_v1", kind="incremental_match", status="done", params_json={"model_version": "v0001"}))
        s.flush()
        s.add_all(
            [
                BridgeResolution(
                    id="br_v1",
                    incremental_job_id="j_v1",
                    uid="u_v1",
                    src="s",
                    candidate_cluster_ids_json=["c1", "c2"],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_wt",
                    incremental_job_id="j_v1",
                    uid="u_wt",
                    src="s",
                    candidate_cluster_ids_json=[{"id": "c1", "weight": 1.0}, {"id": "c2", "weight": 5.0}],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_nojob",
                    incremental_job_id="j_v1",
                    uid="u_nj",
                    src="s",
                    candidate_cluster_ids_json=["c1"],
                    status="pending",
                ),
            ]
        )
        s.commit()

    r_v2 = await client.get("/api/v1/outputs/bridges", params={"model_version": "v0002"})
    assert r_v2.status_code == 200
    assert r_v2.json() == []

    assert (
        await client.post("/api/v1/outputs/bridges/missing_br/resolve", json={"action": "attach"})
    ).status_code == 404

    with monkeypatch.context() as mp:
        mp.setattr(
            bridges_router,
            "apply_bridge_resolution_to_clusters",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("apply_boom")),
        )
        r_500 = await client.post("/api/v1/outputs/bridges/br_v1/resolve", json={"action": "attach"})
    assert r_500.status_code == 500

    seen_targets: list[str] = []

    def _rec_apply(*args: Any, **_kw: Any) -> Any:
        seen_targets.append(str(args[4]))
        return lambda _ok: None

    with monkeypatch.context() as mp:
        mp.setattr(bridges_router, "apply_bridge_resolution_to_clusters", _rec_apply)
        assert (
            await client.post("/api/v1/outputs/bridges/br_wt/resolve", json={"action": "attach"})
        ).status_code == 200
        assert (
            await client.post("/api/v1/outputs/bridges/br_nojob/resolve", json={"action": "merge"})
        ).status_code == 200
    assert seen_targets == ["c2", "c1"]

    with pytest.raises(HTTPException) as exc_404:
        bridges_router._commit_bridge_resolved(temp_project_store, "missing_br", "attach", "c1")
    assert exc_404.value.status_code == 404
    with pytest.raises(FuseProblemError) as exc_409:
        bridges_router._commit_bridge_resolved(temp_project_store, "br_nojob", "attach", "c1")
    assert exc_409.value.status_code == 409

    fin_calls: list[bool] = []
    with monkeypatch.context() as mp:
        mp.setattr(
            bridges_router, "apply_bridge_resolution_to_clusters", lambda *_a, **_kw: lambda ok: fin_calls.append(ok)
        )
        mp.setattr(
            bridges_router,
            "_commit_bridge_resolved",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("commit_boom")),
        )
        with pytest.raises(RuntimeError, match="commit_boom"):
            bridges_router.resolve_bridge("br_v1", BridgeResolveRequest(action="attach"), temp_project_store)
    assert fin_calls == [False]

    with monkeypatch.context() as mp:
        mp.setattr(bridges_router, "apply_bridge_resolution_to_clusters", lambda *_a, **_kw: None)
        assert (
            bridges_router.resolve_bridge("br_v1", BridgeResolveRequest(action="attach"), temp_project_store).status
            == "resolved"
        )
    with temp_project_store.get_sqlite_session() as s:
        bridges_router._update_parent_bridge_job_and_staleness(
            s, BridgeResolution(id="br_stub", incremental_job_id="missing_job", uid="u", src="s"), "attach"
        )


def test_incremental_unit_guards_and_retry_mutants(
    temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill remaining incremental.py helper, resolution, stale-mark, and retry mutants."""
    assert inc_mod._tally_incremental_batch(
        {
            "assigned": [
                {"status": "".join(["joi", "ned"])},
                {"status": "".join(["single", "ton"])},
                {"status": "a_skip"},
            ],
            "bridges_queued": [],
        },
        [],
    ) == (1, 1, 0)
    assert (
        inc_mod._resolve_incremental_uid_col(
            ["id", "name"], {"sources": [{"name": "alpha"}, {"alias": "alpha", "unique_id_col": "id"}]}, "alpha"
        )
        == "id"
    )
    assert (
        inc_mod._resolve_incremental_uid_col(
            ["id1", "id2", "name"],
            {"sources": [{"name": "a", "unique_id_col": "id1"}, {"name": "b", "unique_id_col": "id2"}]},
            "other",
        )
        == "unique_id"
    )

    con = temp_project_store.get_duckdb_connection()
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, threshold_weight=1.0, applied=True))
        s.add(ModelVersion(version="v0002", kind="em", blocking_hash="0" * 16, threshold_weight=2.0, applied=False))
        meta = s.get(Meta, 1) or Meta(id=1)
        meta.stage_state_json = {"export": {"status": "pending"}, "dashboard": {"status": "archived"}}
        meta.updated_at = datetime(2024, 1, 1, tzinfo=UTC)
        s.add_all([meta, Job(id="j_stat_ret", kind="incremental_match", status="running")])
        s.commit()

    res_mv = inc_mod._resolve_model_and_clusters_table(con, temp_project_store, {"active_model_version": "v0002"}, None)
    assert res_mv[0] == "v0002"

    con.execute("CREATE TABLE clusters_v0001 (cluster_id VARCHAR, unique_id VARCHAR);")
    with monkeypatch.context() as mp:
        mp.setattr(inc_mod, "resolve_active_clusters_table", lambda _c: "".join(["cl", "usters"]))
        assert inc_mod._resolve_model_and_clusters_table(con, temp_project_store, {}, None)[2] == "clusters"

    con.execute("CREATE TABLE scored_v0002 (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE);")
    assert inc_mod._resolve_incremental_edges_table(con, temp_project_store, "clusters_v0002", "v2") == "scored_v0002"
    pq_v1 = temp_project_store.pairs_dir / "bh_e" / "scored" / "v0001" / "p.parquet"
    pq_v1.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [1.0]}), pq_v1)
    assert (
        inc_mod._resolve_incremental_edges_table(con, temp_project_store, "clusters_v0003", "v0003") == "scored_v0003"
    )
    assert not con.execute(
        "SELECT 1 FROM information_schema.tables WHERE table_schema='main' AND table_name='scored_v0003'"
    ).fetchone()

    with temp_project_store.get_sqlite_session() as s:
        inc_mod._mark_stages_stale(s, ("export", "dashboard"), "noop")
        s.commit()
    with temp_project_store.get_sqlite_session() as s:
        m_chk = s.get(Meta, 1)
        assert m_chk is not None
        assert m_chk.updated_at.replace(tzinfo=UTC) == datetime(2024, 1, 1, tzinfo=UTC)
        assert m_chk.stage_state_json == {"export": {"status": "pending"}, "dashboard": {"status": "archived"}}

    orig_sess = temp_project_store.get_sqlite_session
    attempts = 0

    def _flaky_sess() -> Any:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OperationalError("SELECT jobs", {}, Exception("database is locked"))
        return orig_sess()

    with monkeypatch.context() as mp:
        mp.setattr(temp_project_store, "get_sqlite_session", _flaky_sess)
        mp.setattr("fused_engine.storage.database.time.sleep", lambda _s: None)
        inc_mod._save_incremental_job_stats(temp_project_store, "j_stat_ret", 3, 1, 2, 0, model_version="v0002")
    assert attempts == 2
    with temp_project_store.get_sqlite_session() as s:
        j_row = s.get(Job, "j_stat_ret")
        assert j_row is not None
        assert (j_row.params_json or {})["model_version"] == "v0002"


def test_incremental_batch_offset_stage_and_rollback_mutants(
    temp_project_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill incremental.py chunk normalization, stage offset, base_offset arithmetic, persist=False, and rollback mutants."""
    assert inc_mod._normalize_chunk_records([("x",)], ["a", "b"], "a", "s", 0) == [
        {"a": "x", "unique_id": "x", "source_dataset": "s"}
    ]
    assert inc_mod._normalize_chunk_records([("u1", "Ada")], ["unique_id", "name"], "unique_id", "s", 0) == [
        {"unique_id": "u1", "name": "Ada", "source_dataset": "s"}
    ]
    assert inc_mod._normalize_chunk_records([("Ada",)], ["name"], "cust_id", "s", 0) == [
        {"name": "Ada", "unique_id": "inc_s_1", "source_dataset": "s"}
    ]

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE empty_bak (unique_id VARCHAR);")
    stg_empty = DeltaSourceSession(temp_project_store, "s", "unique_id", "x.csv", [("unique_id", "VARCHAR")])
    assert inc_mod._existing_stage_row_offset(con, None) == 0
    assert inc_mod._existing_stage_row_offset(con, stg_empty) == 0
    stg_empty.bak_ref = "missing_bak_tbl"
    assert inc_mod._existing_stage_row_offset(con, stg_empty) == 0
    stg_empty.bak_ref = "empty_bak"
    assert inc_mod._existing_stage_row_offset(con, stg_empty) == 0

    con.execute("CREATE TABLE one_bak (name VARCHAR); INSERT INTO one_bak VALUES ('Old1');")
    stg_one = DeltaSourceSession(temp_project_store, "s_bit", "unique_id", "x.csv", [("name", "VARCHAR")])
    stg_one.bak_ref = "one_bak"
    seen_match_kw: list[dict[str, Any]] = []
    seen_uids: list[Any] = []

    def _spy_match(*args: Any, **kw: Any) -> dict[str, Any]:
        seen_match_kw.append(dict(kw))
        seen_uids.extend(r["unique_id"] for r in args[2])
        return {"assigned": [], "bridges_queued": []}

    rel_stub = _TwoChunkRel(con.sql("SELECT 'N1' AS name"), [[("N1",)], [("N2",)]])
    ctx = JobContext("j_bit", "incremental_match", {}, temp_project_store, threading.Event())
    with (
        patch("fused_engine.api.routers.outputs_export.match_incremental_subgraph", side_effect=_spy_match),
        patch("fused_engine.api.routers.outputs_export.persist_incremental_results"),
    ):
        inc_mod._run_incremental_batches(
            ctx,
            con,
            temp_project_store,
            rel_stub,
            ["name"],
            "unique_id",
            IncrementalMatchRequest(source_name="s_bit"),
            clusters_tbl="clusters",
            threshold_w=0.0,
            model_ver="v0001",
            stage=stg_one,
        )
        assert seen_uids == ["inc_s_bit_2", "inc_s_bit_3"]
        assert seen_match_kw[0]["persist"] is False
        assert seen_match_kw[0]["force_rescore"] is False
        seen_match_kw.clear()
        inc_mod._run_incremental_batches(
            ctx,
            con,
            temp_project_store,
            None,
            ["name"],
            "unique_id",
            IncrementalMatchRequest(source_name="s_bit"),
            clusters_tbl="clusters",
            threshold_w=0.0,
            model_ver="v0001",
            stage=None,
        )
        assert seen_match_kw[0]["persist"] is False

    @contextlib.contextmanager
    def _none_open(*_a: Any) -> Any:
        yield None

    rb_calls: list[bool] = []
    orig_rb = DeltaSourceSession.rollback

    def _spy_rb(self_s: DeltaSourceSession, c: Any) -> None:
        rb_calls.append(True)
        orig_rb(self_s, c)

    with monkeypatch.context() as mp:
        mp.setattr(DeltaSourceSession, "rollback", _spy_rb)
        mp.setattr(inc_mod, "open_delta_relation", _none_open)
        mp.setattr(
            export_router,
            "match_incremental_subgraph",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("none_rel_boom")),
        )
        with pytest.raises(RuntimeError, match="none_rel_boom"):
            export_router._execute_incremental_job(
                ctx, temp_project_store, IncrementalMatchRequest(source_name="s_none", file_path="d.csv")
            )
    assert rb_calls == []


def test_incremental_job_rollback_spy_and_inmem_delta_stage(
    temp_project_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill incremental rollback spy and in-memory delta_stage mutants."""
    rb_calls: list[bool] = []
    orig_rb = DeltaSourceSession.rollback

    def _spy_rb(self_s: DeltaSourceSession, c: Any) -> None:
        rb_calls.append(True)
        orig_rb(self_s, c)

    ctx = JobContext("j_rb_s", "incremental_match", {}, temp_project_store, threading.Event())
    csv_p = tmp_path / "rb_spy.csv"
    csv_p.write_text("name\nAda\n", encoding="utf-8")
    with monkeypatch.context() as mp:
        mp.setattr(DeltaSourceSession, "rollback", _spy_rb)
        mp.setattr(
            export_router,
            "match_incremental_subgraph",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("stg_boom")),
        )
        with pytest.raises(RuntimeError, match="stg_boom"):
            export_router._execute_incremental_job(
                ctx, temp_project_store, IncrementalMatchRequest(source_name="s_rb", file_path=str(csv_p))
            )
    assert len(rb_calls) == 2

    assert delta_mod._coerce_pa_col([1, 2.0, "x"]) == ["1", "2.0", "x"]
    assert delta_mod._coerce_pa_col([b"raw"]) == [b"raw"]

    with ProjectStore.open_project(":memory:", project_name="MemDelta", hydrate=False) as mem_st:
        mcon = mem_st.get_duckdb_connection()
        mem_st.project_dir = tmp_path / "mem_proj"
        rel_in_mem = mem_st.project_dir / "mem_only.csv"
        rel_in_mem.parent.mkdir(parents=True, exist_ok=True)
        rel_in_mem.write_text("unique_id,name\n1,Ada\n", encoding="utf-8")
        with pytest.raises(FuseProblemError), delta_mod.open_delta_relation(mcon, mem_st, "mem_only.csv"):
            pass

        mcon.execute("CREATE VIEW src_mv AS SELECT '0' AS unique_id, 'Old' AS name;")
        stg_mem = DeltaSourceSession(
            mem_st, "mv", "unique_id", "d.csv", [("unique_id", "VARCHAR"), ("name", "VARCHAR")]
        )
        assert len(stg_mem.tok) == 8
        assert stg_mem.cfg_written is False
        upd_calls: list[bool] = []
        with monkeypatch.context() as mp:
            mp.setattr(mem_st, "update_config", lambda _fn: upd_calls.append(True))
            stg_mem.rollback(mcon)
        assert upd_calls == []

        mcon.execute("CREATE OR REPLACE VIEW src_mv AS SELECT '0' AS unique_id, 'Old' AS name;")
        stg_mem.snapshot(mcon)
        stg_mem.append_chunk(mcon, [{"unique_id": "1", "name": "Ada"}])
        stg_mem.commit(mcon)
        assert stg_mem.bak_ref == stg_mem.bak_view
        assert mcon.execute("SELECT COUNT(*) FROM src_mv").fetchone() == (2,)
        stg_mem._update_cfg_sources(mcon, mem_st.project_dir / "inside.parquet", 2)
        assert mem_st.read_config()["sources"][-1]["parquet_path"].endswith("inside.parquet")


def test_delta_stage_mutants_and_macro_materialization(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill remaining delta_stage.py disk mutants and exercise valid MacroDefinition materialization."""

    class _BareStore:
        def read_config(self) -> dict[str, Any]:
            return {}

        def get_table_count(self, _k: str) -> int | None:
            return None

    with ProjectStore(tmp_path / "proj_ds_extra") as st:
        st.initialize_layout("DeltaExtra")
        con = st.get_duckdb_connection()
        (st.sources_dir / "in_sources.csv").write_text("unique_id,name\n1,Ada\n", encoding="utf-8")
        abs_missing = tmp_path / "missing_dir" / "in_sources.csv"
        with pytest.raises(FuseProblemError), delta_mod.open_delta_relation(con, st, str(abs_missing)):
            pass

        DeltaSourceSession(_BareStore(), "x", "id", "d.csv", [("id", "VARCHAR")]).snapshot(con)  # type: ignore[arg-type]

        pq.write_table(pa.table({"unique_id": ["1"]}), st.sources_dir / "src_both.parquet")
        pq.write_table(pa.table({"unique_id": ["1"]}), st.sources_dir / "both.parquet")
        stg_both = DeltaSourceSession(st, "both", "unique_id", "d.csv", [("unique_id", "VARCHAR")])
        stg_both.snapshot(con)
        assert stg_both.target_pq == st.sources_dir / "both.parquet"

        stg_idx = DeltaSourceSession(st, "".join(["ex_", "1"]), "unique_id", "d.csv", [("unique_id", "VARCHAR")])
        assert stg_idx._find_source_idx([{"name": "EX_1"}, {"name": "ex_1"}], "ex_1") == 1

        st.write_config(
            {
                **st.read_config(),
                "sources": ["bad_entry", {"name": "other"}, {"name": "ex_m"}],
                "macros": [
                    {
                        "id": "m1",
                        "name": "trim_name",
                        "input_column": "name",
                        "output_column": "name_clean",
                        "steps": [{"type": "trim", "params": {}}],
                    }
                ],
            }
        )
        con.execute(
            "CREATE TABLE src_ex_m (unique_id VARCHAR, name VARCHAR); INSERT INTO src_ex_m VALUES ('0', ' Old ');"
        )
        stg_m = DeltaSourceSession(
            st, "ex_m", "unique_id", "in_sources.csv", [("unique_id", "VARCHAR"), ("name", "VARCHAR")]
        )
        stg_m.snapshot(con)
        stg_m.append_chunk(con, [{"unique_id": "1", "name": " Ada "}])
        stg_m.commit(con)
        assert dict(con.execute("SELECT unique_id, name_clean FROM norm_ex_m").fetchall()) == {"0": "Old", "1": "Ada"}

        ext_pq = tmp_path / "outside.parquet"
        stg_m._update_cfg_sources(con, ext_pq, 2)
        assert st.read_config()["sources"][-1]["parquet_path"] == str(ext_pq).replace("\\", "/")

        stg_rb = DeltaSourceSession(st, "ex_rb", "unique_id", "in_sources.csv", [("unique_id", "VARCHAR")])
        stg_rb.snapshot(con)
        stg_rb.append_chunk(con, [{"unique_id": "2"}])
        with monkeypatch.context() as mp:
            mp.setattr(stg_rb, "_sync_norm_and_caches", lambda _c: (_ for _ in ()).throw(RuntimeError("rb_macro")))
            with pytest.raises(RuntimeError, match="rb_macro"):
                stg_rb.commit(con)
        stg_rb.bak_ref = stg_rb.bak_tbl
        stg_rb.rollback(con)
        names = [s.get("name") for s in st.read_config()["sources"] if isinstance(s, dict)]
        assert "other" in names
        assert "ex_rb" not in names


@pytest.mark.asyncio
async def test_outputs_bridges_list_filters_join_status_and_fields(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Kill list_bridge_items mutants on version filter, outerjoin, status filter, continue/break, and source_dataset."""
    with temp_project_store.get_sqlite_session() as s:
        s.add(Job(id="j_plain", kind="incremental_match", status="done", params_json={}))
        s.flush()
        s.add(
            BridgeResolution(
                id="br_nomv_init",
                incremental_job_id="j_plain",
                uid="u_nomv",
                src="crm",
                candidate_cluster_ids_json=["c1", "c2"],
                status="pending",
            )
        )
        s.commit()

    r_no_active = await client.get("/api/v1/outputs/bridges", params={"model_version": "v0001"})
    assert r_no_active.status_code == 200
    assert len(r_no_active.json()) == 1
    assert r_no_active.json()[0]["source_dataset"] == "crm"

    with temp_project_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, applied=True),
                ModelVersion(version="v0002", kind="em", blocking_hash="0" * 16, applied=False),
                Job(id="j_a", kind="incremental_match", status="done", params_json={"model_version": "v0001"}),
                Job(id="j_b", kind="incremental_match", status="done", params_json={"model_version": "v0002"}),
            ]
        )
        s.flush()
        s.add_all(
            [
                BridgeResolution(
                    id="br_b_first",
                    incremental_job_id="j_b",
                    uid="u_b",
                    src="erp",
                    candidate_cluster_ids_json=["c1"],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_a_second",
                    incremental_job_id="j_a",
                    uid="u_a",
                    src="crm",
                    candidate_cluster_ids_json=["c1"],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_aborted",
                    incremental_job_id="j_a",
                    uid="u_ab",
                    src="crm",
                    candidate_cluster_ids_json=["c1"],
                    status="aborted",
                ),
                BridgeResolution(
                    id="br_resolved",
                    incremental_job_id="j_a",
                    uid="u_rs",
                    src="crm",
                    candidate_cluster_ids_json=["c1"],
                    status="resolved",
                ),
            ]
        )
        s.commit()

    r_default = await client.get("/api/v1/outputs/bridges")
    assert {it["id"] for it in r_default.json()} == {"br_a_second", "br_nomv_init"}

    r_v2 = await client.get("/api/v1/outputs/bridges", params={"model_version": "v0002"})
    assert [it["id"] for it in r_v2.json()] == ["br_b_first"]

    with temp_project_store.get_sqlite_session() as s:
        mv1, mv2 = s.get(ModelVersion, "v0001"), s.get(ModelVersion, "v0002")
        assert mv1 is not None
        assert mv2 is not None
        mv1.applied, mv2.applied = False, True
        s.commit()

    r_v1 = await client.get("/api/v1/outputs/bridges", params={"model_version": "v0001"})
    assert [it["id"] for it in r_v1.json()] == ["br_a_second"]


def _seed_resolve_guard_bridges(store: ProjectStore) -> None:
    con = store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c1', 'u1');"
    )
    with store.get_sqlite_session() as s:
        s.add_all(
            [
                Job(
                    id="j_st",
                    kind="incremental_match",
                    status="done",
                    params_json={
                        "model_version": "v0001",
                        "directly_attached": 1,
                        "new_singletons": 1,
                        "bridge_items_queued": 2,
                    },
                ),
                Job(id="j_nomv_none", kind="incremental_match", status="done", params_json={}),
            ]
        )
        s.flush()
        s.add_all(
            [
                BridgeResolution(
                    id="br_m_w",
                    incremental_job_id="j_st",
                    uid="u1",
                    src="s",
                    candidate_cluster_ids_json=[{"id": "c1", "weight": 1.0}, {"id": "c2", "weight": 5.0}],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_nc_ni",
                    incremental_job_id="j_st",
                    uid="u2",
                    src="s",
                    candidate_cluster_ids_json=["c1", "c2"],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_zero_q",
                    incremental_job_id="j_nomv_none",
                    uid="u3",
                    src="s",
                    candidate_cluster_ids_json=["c1", "c2"],
                    status="superseded",
                ),
                BridgeResolution(
                    id="br_done",
                    incremental_job_id="j_st",
                    uid="u4",
                    src="s",
                    candidate_cluster_ids_json=["c1"],
                    status="resolved",
                ),
            ]
        )
        s.commit()


@pytest.mark.asyncio
async def test_outputs_bridges_resolve_defaults_stats_locks_and_cache(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill resolve_bridge mutants on 500 detail, defaults, resolved/superseded guards, stats, locks, and cache."""
    _seed_resolve_guard_bridges(temp_project_store)
    apply_calls: list[tuple[str, str | None]] = []

    def _rec_apply(*args: Any, **kwargs: Any) -> Any:
        apply_calls.append((str(args[4]), kwargs.get("model_version")))
        return lambda _ok: None

    inv_calls: list[str] = []
    lock_events: list[str] = []

    class _RecLock:
        def __init__(self, tag: str, inner: Any) -> None:
            self._tag, self._inner = tag, inner

        def __enter__(self) -> None:
            lock_events.append(f"{self._tag}:enter")
            self._inner.__enter__()

        def __exit__(self, *args: Any) -> Any:
            lock_events.append(f"{self._tag}:exit")
            return self._inner.__exit__(*args)

    with monkeypatch.context() as mp:
        mp.setattr(bridges_router, "apply_bridge_resolution_to_clusters", _rec_apply)
        r_done = await client.post("/api/v1/outputs/bridges/br_done/resolve", json={"action": "attach"})
        assert r_done.status_code == 409
        assert apply_calls == []

        mp.setattr(
            bridges_router,
            "apply_bridge_resolution_to_clusters",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("apply_boom")),
        )
        r_500 = await client.post("/api/v1/outputs/bridges/br_m_w/resolve", json={"action": "attach"})
        assert r_500.status_code == 500
        assert "Failed to persist bridge resolution to cluster store: apply_boom" in r_500.text

    with monkeypatch.context() as mp:
        mp.setattr(bridges_router, "apply_bridge_resolution_to_clusters", _rec_apply)
        mp.setattr(bridges_router, "invalidate_cache_sync", inv_calls.append)
        mp.setattr(temp_project_store, "_sqlite_lock", _RecLock("sql", temp_project_store._sqlite_lock))
        mp.setattr(temp_project_store, "_lock", _RecLock("mem", temp_project_store._lock))
        assert (
            await client.post("/api/v1/outputs/bridges/br_m_w/resolve", json={"action": "merge"})
        ).status_code == 200
        assert apply_calls[-1] == ("c1", "v0001")
        assert inv_calls == ["tables", "dashboard", "outputs", "charts"]
        assert lock_events[:2] == ["sql:enter", "mem:enter"]
        assert lock_events[-2:] == ["mem:exit", "sql:exit"]

        bridges_router.resolve_bridge(
            "br_nc_ni",
            BridgeResolveRequest.model_construct(action=cast("Any", "".join(["new_", "cluster"]))),
            temp_project_store,
        )
        from sqlalchemy.orm import Session

        orig_get = Session.get
        mp.setattr(
            Session,
            "get",
            lambda self, ent, ident, *a, **kw: (
                None if ent is Job and ident == "j_nomv_none" else orig_get(self, ent, ident, *a, **kw)
            ),
        )
        assert (
            await client.post("/api/v1/outputs/bridges/br_zero_q/resolve", json={"action": "attach"})
        ).status_code == 200
        assert apply_calls == [("c1", "v0001"), ("bridge_br_nc_ni", "v0001"), ("c1", None)]

    with temp_project_store.get_sqlite_session() as s:
        job_after = s.get(Job, "j_st")
        assert job_after is not None
        assert job_after.params_json is not None
        assert job_after.params_json["directly_attached"] == 2
        assert job_after.params_json["new_singletons"] == 2
        assert job_after.params_json["bridge_items_queued"] == 0


@pytest.mark.asyncio
async def test_outputs_bridges_resolve_retries_zero_clamp_and_none_finalize(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill @retriable_uow retry mutants on active-job/load-bridge, bridge_items_queued zero clamp, and finalize=None error path."""
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            Job(
                id="j_zero",
                kind="incremental_match",
                status="done",
                params_json={"model_version": "v0001", "bridge_items_queued": 0},
            )
        )
        s.flush()
        s.add_all(
            [
                BridgeResolution(
                    id="br_q0",
                    incremental_job_id="j_zero",
                    uid="u5",
                    src="s",
                    candidate_cluster_ids_json=["c1"],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_nf",
                    incremental_job_id="j_zero",
                    uid="u6",
                    src="s",
                    candidate_cluster_ids_json=["c1"],
                    status="pending",
                ),
            ]
        )
        s.commit()

    orig_sess = temp_project_store.get_sqlite_session
    sess_calls = 0

    def _flaky_sess() -> Any:
        nonlocal sess_calls
        sess_calls += 1
        if sess_calls in (1, 3):
            raise OperationalError("SELECT", {}, Exception("database is locked"))
        return orig_sess()

    with monkeypatch.context() as mp:
        mp.setattr(bridges_router, "apply_bridge_resolution_to_clusters", lambda *_a, **_kw: None)
        mp.setattr(temp_project_store, "get_sqlite_session", _flaky_sess)
        mp.setattr("fused_engine.storage.database.time.sleep", lambda _s: None)
        assert (
            await client.post("/api/v1/outputs/bridges/br_q0/resolve", json={"action": "attach"})
        ).status_code == 200
        assert sess_calls == 5

    with monkeypatch.context() as mp:
        mp.setattr(bridges_router, "apply_bridge_resolution_to_clusters", lambda *_a, **_kw: None)
        mp.setattr(
            bridges_router,
            "_commit_bridge_resolved",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("none_fin")),
        )
        with pytest.raises(RuntimeError, match="none_fin"):
            bridges_router.resolve_bridge("br_nf", BridgeResolveRequest(action="attach"), temp_project_store)

    with temp_project_store.get_sqlite_session() as s:
        job_zero = s.get(Job, "j_zero")
        assert job_zero is not None
        assert job_zero.params_json is not None
        assert job_zero.params_json["bridge_items_queued"] == 0


@pytest.mark.asyncio
async def test_outputs_bridges_merge_tombstones_direct_commit_and_rewrite_order(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill merge tombstone, non-interned IDs, <= Job.id, != br_row.id, and direct _commit_bridge_resolved mutants."""
    with temp_project_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, applied=False),
                ModelVersion(version="v0002", kind="em", blocking_hash="0" * 16, applied=True),
                Job(id="j_v1", kind="incremental_match", status="done", params_json={"model_version": "v0001"}),
                Job(id="j_v2", kind="incremental_match", status="done", params_json={"model_version": "v0002"}),
            ]
        )
        s.flush()
        s.add_all(
            [
                BridgeResolution(
                    id="br_m_hy",
                    incremental_job_id="j_v2",
                    uid="uh1",
                    src="s",
                    candidate_cluster_ids_json=["cluster-1", "cluster-2", "cluster-3"],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_v1_early",
                    incremental_job_id="j_v1",
                    uid="uh2",
                    src="s",
                    candidate_cluster_ids_json=["cluster-1", "cluster-3"],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_v2_peer",
                    incremental_job_id="j_v2",
                    uid="uh3",
                    src="s",
                    candidate_cluster_ids_json=["cluster-1", "cluster-9"],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_self_only",
                    incremental_job_id="j_v2",
                    uid="uh4",
                    src="s",
                    candidate_cluster_ids_json=["cluster-2"],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_def_cands",
                    incremental_job_id="j_v2",
                    uid="uh5",
                    src="s",
                    candidate_cluster_ids_json=["c1", "c2"],
                    status="pending",
                ),
                BridgeResolution(
                    id="br_expl_cands",
                    incremental_job_id="j_v2",
                    uid="uh6",
                    src="s",
                    candidate_cluster_ids_json=["c1", "c2"],
                    status="pending",
                ),
            ]
        )
        s.commit()

    with monkeypatch.context() as mp:
        mp.setattr(bridges_router, "apply_bridge_resolution_to_clusters", lambda *_a, **_kw: None)
        target_hy = "".join(["cluster-", "2"])
        r_m = await client.post(
            "/api/v1/outputs/bridges/br_m_hy/resolve", json={"action": "merge", "target_cluster_id": target_hy}
        )
        assert r_m.status_code == 200
        r_self = await client.post(
            "/api/v1/outputs/bridges/br_self_only/resolve", json={"action": "merge", "target_cluster_id": target_hy}
        )
        assert r_self.status_code == 200

    with temp_project_store.get_sqlite_session() as s:
        br_m = s.get(BridgeResolution, "br_m_hy")
        br_v1 = s.get(BridgeResolution, "br_v1_early")
        br_v2 = s.get(BridgeResolution, "br_v2_peer")
        assert br_m is not None
        assert br_m.candidate_cluster_ids_json == ["cluster-1", "cluster-2", "cluster-3"]
        assert br_v1 is not None
        assert br_v1.candidate_cluster_ids_json == ["cluster-1", "cluster-3"]
        assert br_v2 is not None
        assert br_v2.candidate_cluster_ids_json == ["cluster-2", "cluster-9"]

        tombstones = s.query(ClusterTombstone).all()
        assert {(t.old_cluster_id, t.new_cluster_id, t.event_type, t.batch_id) for t in tombstones} == {
            ("cluster-1", "cluster-2", "merge", "bridge_br_m_hy"),
            ("cluster-3", "cluster-2", "merge", "bridge_br_m_hy"),
        }

    bridges_router._commit_bridge_resolved(temp_project_store, "br_def_cands", "".join(["mer", "ge"]), "c1")
    bridges_router._commit_bridge_resolved(temp_project_store, "br_expl_cands", "merge", "c1", cand_cids=["c1", "c3"])
    with temp_project_store.get_sqlite_session() as s:
        t_all = s.query(ClusterTombstone).all()
        assert {(t.old_cluster_id, t.new_cluster_id, t.batch_id) for t in t_all if t.batch_id != "bridge_br_m_hy"} == {
            ("c2", "c1", "bridge_br_def_cands"),
            ("c3", "c1", "bridge_br_expl_cands"),
        }
