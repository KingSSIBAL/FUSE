"""Unit tests for Ingest and Sources router endpoints and guards (/api/v1/sources/*)."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi import HTTPException
from sqlalchemy.orm.attributes import flag_modified

import fused_engine.ingest as ing_mod
from fused_engine.api.routers.ingest import preview_source, update_source_mapping, update_source_truth_column, update_source_unique_id
from fused_engine.errors import FuseProblemError
from fused_engine.schemas import SourceMappingRequest, SourceTruthColumnRequest, SourceUniqueIdRequest
from fused_engine.sqlutil import drop_rel
from fused_engine.storage.models import Meta

if TYPE_CHECKING:
    from httpx import AsyncClient

    from fused_engine.storage.store import ProjectStore


def test_unique_id_prefers_duckdb_mapped_columns(temp_project_store: ProjectStore) -> None:
    """Verify update_source_unique_id checks mounted DuckDB view when prefer_duckdb=True."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE OR REPLACE VIEW src_people AS SELECT 1 AS __row, 'u1' AS canonical_uid, 'Alice' AS name")
    cfg = temp_project_store.read_config()
    cfg["sources"] = [{"name": "people", "columns": ["old_raw_id", "name"], "mapping": {"old_raw_id": "canonical_uid"}}]
    temp_project_store.write_config(cfg)

    req = SourceUniqueIdRequest(source_name="people", unique_id_col="canonical_uid")
    res = update_source_unique_id(req, store=temp_project_store)
    assert res.status == "updated"
    assert res.unique_id_col == "canonical_uid"


def test_preview_source_preserves_fuse_problem_error_and_http_exception(temp_project_store: ProjectStore) -> None:
    """Verify preview_source preserves FuseProblemError and HTTPException instead of masking with 500."""
    with patch("fused_engine.api.routers.ingest.get_source_preview", side_effect=FuseProblemError(404, "Source not found", code="SOURCE_NOT_FOUND")):
        with pytest.raises(FuseProblemError) as exc:
            preview_source("missing_src", store=temp_project_store)
        assert exc.value.status_code == 404
        assert exc.value.code == "SOURCE_NOT_FOUND"

    with patch("fused_engine.api.routers.ingest.get_source_preview", side_effect=HTTPException(status_code=400, detail="Invalid request")):
        with pytest.raises(HTTPException) as exc_http:
            preview_source("bad_src", store=temp_project_store)
        assert exc_http.value.status_code == 400


def test_update_source_truth_column_empty_string_returns_none(temp_project_store: ProjectStore) -> None:
    """Verify update_source_truth_column returns truth_col=None when passed empty string or __none__."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE OR REPLACE VIEW src_customers AS SELECT 1 AS __row, 'c1' AS uid, 'label' AS cluster")
    cfg = temp_project_store.read_config()
    cfg["sources"] = [{"name": "customers", "columns": ["uid", "cluster"], "truth_col": "cluster"}]
    temp_project_store.write_config(cfg)

    req_empty = SourceTruthColumnRequest(source_name="customers", truth_col="")
    res_empty = update_source_truth_column(req_empty, store=temp_project_store)
    assert res_empty.status == "updated"
    assert res_empty.truth_col is None

    req_none = SourceTruthColumnRequest(source_name="customers", truth_col="__none__")
    res_none = update_source_truth_column(req_none, store=temp_project_store)
    assert res_none.status == "updated"
    assert res_none.truth_col is None


@pytest.mark.asyncio
async def test_refresh_mapped_source_views_overwrites_existing_table(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify mapping update successfully replaces pre-existing Table without DuckDB catalog error."""
    eff_dir = temp_project_store.sources_dir
    eff_dir.mkdir(parents=True, exist_ok=True)
    pq_path = eff_dir / "ds.parquet"
    pq.write_table(pa.Table.from_pydict({"unique_id": ["u1"], "col_a": ["val1"]}), pq_path)

    con = temp_project_store.get_duckdb_connection()
    drop_rel(con, "src_ds")
    con.execute("CREATE TABLE src_ds (old_id INT, val VARCHAR)")

    cfg = temp_project_store.read_config()
    cfg["sources"] = [{"name": "ds", "columns": ["unique_id", "col_a"], "mapping": {}}]
    temp_project_store.write_config(cfg)

    resp = await client.put("/api/v1/sources/mapping", json={"source_name": "ds", "mapping": {"col_a": "canonical_a"}})
    assert resp.status_code == 200

    res = con.execute("SELECT * FROM src_ds").fetchall()
    assert len(res) == 1


def test_unique_id_case_insensitive_fallback(temp_project_store: ProjectStore) -> None:
    """Verify update_source_unique_id falls back case-insensitively when casing differs."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE OR REPLACE VIEW src_people_case AS SELECT 1 AS __row, 'u1' AS canonical_uid, 'Alice' AS name")
    cfg = temp_project_store.read_config()
    cfg["sources"] = [{"name": "people_case", "columns": ["CANONICAL_UID", "name"]}]
    temp_project_store.write_config(cfg)

    req = SourceUniqueIdRequest(source_name="people_case", unique_id_col="canonical_uid")
    res = update_source_unique_id(req, store=temp_project_store)
    assert res.status == "updated"
    assert res.unique_id_col == "canonical_uid"

    req2 = SourceUniqueIdRequest(source_name="people_case", unique_id_col="CANONICAL_UID")
    res2 = update_source_unique_id(req2, store=temp_project_store)
    assert res2.status == "updated"
    assert res2.unique_id_col == "canonical_uid"


@pytest.mark.asyncio
async def test_mapping_rejects_row_or_duplicate_targets_and_unique_id_invalidates_caches(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify update_source_mapping rejects __row and duplicate targets with 400 and unique-id invalidates charts/comparisons."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE OR REPLACE VIEW src_people AS SELECT 1 AS __row, 'u1' AS uid, 'A' AS a, 'B' AS b")
    cfg = temp_project_store.read_config()
    cfg["sources"] = [{"name": "people", "columns": ["uid", "a", "b"]}]
    temp_project_store.write_config(cfg)

    r_row = await client.put("/api/v1/sources/mapping", json={"source_name": "people", "mapping": {"a": "__row"}})
    assert r_row.status_code == 400
    assert r_row.json()["code"] == "INVALID_COLUMN_MAPPING"

    r_dup = await client.put("/api/v1/sources/mapping", json={"source_name": "people", "mapping": {"a": "full_name", "b": "FULL_NAME"}})
    assert r_dup.status_code == 400
    assert r_dup.json()["code"] == "INVALID_COLUMN_MAPPING"

    for col_target in ("b", "B"):
        r_col = await client.put("/api/v1/sources/mapping", json={"source_name": "people", "mapping": {"a": col_target}})
        assert r_col.status_code == 400
        assert r_col.json()["code"] == "INVALID_COLUMN_MAPPING"

    r_ok = await client.put("/api/v1/sources/mapping", json={"source_name": "people", "mapping": {"a": "A"}})
    assert r_ok.status_code == 200

    r_def_prev = await client.get("/api/v1/sources/default/preview")
    assert r_def_prev.status_code == 200
    assert r_def_prev.json()["rows"][0]["uid"] == "u1"

    with patch("fused_engine.api.routers.ingest.get_source_preview", side_effect=ing_mod.EmptyFileError("empty")):
        r_prev_err = await client.get("/api/v1/sources/default/preview")
    assert r_prev_err.status_code == 422
    assert r_prev_err.json()["code"] == "EMPTY_FILE"

    with patch("fused_engine.api.routers.ingest.invalidate_cache_sync") as mock_inv:
        r_uid = await client.put("/api/v1/sources/unique-id", json={"source_name": "people", "unique_id_col": "uid"})
        assert r_uid.status_code == 200
        mock_inv.assert_any_call("charts")
        mock_inv.assert_any_call("comparisons")


def test_update_source_unique_id_syncs_top_level_key(temp_project_store: ProjectStore) -> None:
    """Verify update_source_unique_id sets cfg['unique_id_column_name'] when all sources agree and pops it when sources disagree."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE OR REPLACE VIEW src_a AS SELECT 1 AS __row, 'a1' AS person_id, 'Alice' AS name")
    con.execute("CREATE OR REPLACE VIEW src_b AS SELECT 1 AS __row, 'b1' AS person_id, 'b2' AS cust_id, 'Bob' AS name")
    cfg = temp_project_store.read_config()
    cfg["sources"] = [{"name": "a", "columns": ["person_id", "name"]}, {"name": "b", "columns": ["person_id", "cust_id", "name"]}]
    temp_project_store.write_config(cfg)

    update_source_unique_id(SourceUniqueIdRequest(source_name="a", unique_id_col="person_id"), store=temp_project_store)
    assert temp_project_store.read_config().get("unique_id_column_name") == "person_id"

    update_source_unique_id(SourceUniqueIdRequest(source_name="b", unique_id_col="person_id"), store=temp_project_store)
    assert temp_project_store.read_config().get("unique_id_column_name") == "person_id"

    update_source_unique_id(SourceUniqueIdRequest(source_name="b", unique_id_col="cust_id"), store=temp_project_store)
    assert "unique_id_column_name" not in temp_project_store.read_config()


def test_update_source_mapping_remaps_uid_truth_and_surfaces_view_errors(temp_project_store: ProjectStore) -> None:
    """Verify update_source_mapping remaps unique_id_col/truth_col, re-syncs unique_id_column_name, and surfaces view errors."""
    temp_project_store.sources_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"raw_id": ["1"], "raw_truth": ["c1"], "name": ["Ada"]}), temp_project_store.sources_dir / "a.parquet")
    pq.write_table(pa.table({"alt_id": ["2"], "name": ["Bob"]}), temp_project_store.sources_dir / "b.parquet")
    cfg = temp_project_store.read_config()
    cfg["sources"] = [{"name": "a", "unique_id_col": "raw_id", "truth_col": "raw_truth", "columns": ["raw_id", "raw_truth", "name"]}, {"name": "b", "unique_id_col": "alt_id", "columns": ["alt_id", "name"]}]
    temp_project_store.write_config(cfg)

    update_source_mapping(SourceMappingRequest(source_name="a", mapping={"raw_id": "person_id", "raw_truth": "cluster"}), store=temp_project_store)
    cfg_after_a = temp_project_store.read_config()
    assert cfg_after_a["sources"][0]["unique_id_col"] == "person_id"
    assert cfg_after_a["sources"][0]["truth_col"] == "cluster"
    assert "unique_id_column_name" not in cfg_after_a

    update_source_mapping(SourceMappingRequest(source_name="b", mapping={"alt_id": "person_id"}), store=temp_project_store)
    cfg_after_b = temp_project_store.read_config()
    assert cfg_after_b["sources"][1]["unique_id_col"] == "person_id"
    assert cfg_after_b.get("unique_id_column_name") == "person_id"

    update_source_mapping(SourceMappingRequest(source_name="a", mapping={"raw_id": "entity_id", "raw_truth": "cluster"}), store=temp_project_store)
    cfg_remapped = temp_project_store.read_config()
    assert cfg_remapped["sources"][0]["unique_id_col"] == "entity_id"
    assert "unique_id_column_name" not in cfg_remapped

    (temp_project_store.sources_dir / "a.parquet").write_bytes(b"not-a-parquet")
    with pytest.raises(duckdb.Error):
        update_source_mapping(SourceMappingRequest(source_name="a", mapping={"raw_id": "entity_id"}), store=temp_project_store)


@pytest.mark.asyncio
async def test_truth_column_and_unique_id_validation_and_staleness(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify PUT /sources/truth-column and PUT /sources/unique-id schema validation, case resolution, 400/404 guards, and review staleness."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE OR REPLACE VIEW src_customers AS SELECT 1 AS __row, 'c1' AS uid, 'grp1' AS cluster_id, 'Alice' AS name")
    cfg = temp_project_store.read_config()
    cfg["sources"] = [{"name": "customers", "columns": ["uid", "cluster_id", "name"]}]
    temp_project_store.write_config(cfg)
    for st_done in ("ingest", "normalize", "blocking", "comparisons", "training"):
        temp_project_store.mark_stage_done(st_done)
    with temp_project_store.get_sqlite_session() as sess:
        meta = sess.get(Meta, 1)
        assert meta is not None
        meta.stage_state_json = {**dict(meta.stage_state_json or {}), "dashboard": {"status": "done", "stale_reason": None, "stale_since": None}, "review": {"status": "done", "stale_reason": None, "stale_since": None}}
        flag_modified(meta, "stage_state_json")
        sess.add(meta)
        sess.commit()

    r_ok = await client.put("/api/v1/sources/truth-column", json={"source_name": "customers", "truth_col": "cluster_id"})
    assert r_ok.status_code == 200
    assert r_ok.json()["truth_col"] == "cluster_id"
    state = temp_project_store.get_stage_state()
    assert state["dashboard"]["status"] == "stale"
    assert state["review"]["status"] == "stale"
    assert state["ingest"]["status"] == "done"
    assert state["normalize"]["status"] == "done"
    assert state["training"]["status"] == "done"

    r_case = await client.put("/api/v1/sources/truth-column", json={"source_name": "customers", "truth_col": "CLUSTER_ID"})
    assert r_case.status_code == 200
    assert r_case.json()["truth_col"] == "cluster_id"
    assert temp_project_store.read_config()["sources"][0]["truth_col"] == "cluster_id"

    r_bad_col = await client.put("/api/v1/sources/truth-column", json={"source_name": "customers", "truth_col": "no_such_col"})
    assert r_bad_col.status_code == 400
    assert r_bad_col.json()["code"] == "COLUMN_NOT_FOUND"

    r_bad_src = await client.put("/api/v1/sources/truth-column", json={"source_name": "missing_src", "truth_col": "cluster_id"})
    assert r_bad_src.status_code == 404
    assert r_bad_src.json()["code"] == "SOURCE_NOT_FOUND"

    r_uid_col = await client.put("/api/v1/sources/unique-id", json={"source_name": "customers", "unique_id_col": "no_such_uid"})
    assert r_uid_col.status_code == 400
    assert r_uid_col.json()["code"] == "COLUMN_NOT_FOUND"

    r_uid_src = await client.put("/api/v1/sources/unique-id", json={"source_name": "missing_src", "unique_id_col": "uid"})
    assert r_uid_src.status_code == 404
    assert r_uid_src.json()["code"] == "SOURCE_NOT_FOUND"


@pytest.mark.asyncio
async def test_preview_source_post_requires_file_path_and_handles_exceptions(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify POST /sources/preview requires file_path (rejects dead source_name branch) and handles preview errors."""
    for missing_payload in ({"limit": 10}, {"source_name": "customers", "limit": 5}, {"file_path": "   ", "limit": 5}):
        r_missing = await client.post("/api/v1/sources/preview", json=missing_payload)
        assert r_missing.status_code == 422
        assert r_missing.json()["code"] == "MISSING_FILE_PATH"

    with patch("fused_engine.api.routers.ingest.get_source_preview", side_effect=RuntimeError("unexpected_io")):
        r_file_err = await client.post("/api/v1/sources/preview", json={"file_path": "fake.csv", "limit": 5})
        assert r_file_err.status_code == 400
        assert r_file_err.json()["code"] == "PREVIEW_FAILED"

    with patch("fused_engine.api.routers.ingest.get_source_preview", side_effect=ing_mod.EmptyFileError("empty")):
        r_empty = await client.post("/api/v1/sources/preview", json={"file_path": "empty.csv", "limit": 5})
        assert r_empty.status_code == 422
        assert r_empty.json()["code"] == "EMPTY_FILE"


@pytest.mark.asyncio
async def test_mapping_refresh_uses_file_row_number_pushdown_and_colliding_fallback(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify refresh_mapped_source_views builds file_row_number+1 views without leaking file_row_number and falls back when raw Parquet has file_row_number."""
    eff_dir = temp_project_store.sources_dir
    eff_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"raw_id": [10, 20, 30], "raw_name": ["a", "b", "c"]}), eff_dir / "mapped_ds.parquet")
    pq.write_table(pa.table({"file_row_number": [50, 60], "raw_name": ["x", "y"]}), eff_dir / "frn_ds.parquet")

    cfg = temp_project_store.read_config()
    cfg["sources"] = [{"name": "mapped_ds", "columns": ["raw_id", "raw_name"], "mapping": {}}, {"name": "frn_ds", "columns": ["file_row_number", "raw_name"], "mapping": {}}]
    temp_project_store.write_config(cfg)

    r1 = await client.put("/api/v1/sources/mapping", json={"source_name": "mapped_ds", "mapping": {"raw_id": "uid", "raw_name": "full_name"}})
    assert r1.status_code == 200
    con = temp_project_store.get_duckdb_connection()
    desc1 = [(str(r[0]), str(r[1])) for r in con.execute('DESCRIBE "src_mapped_ds"').fetchall()]
    assert desc1 == [("__row", "BIGINT"), ("uid", "BIGINT"), ("full_name", "VARCHAR")]
    assert con.execute('SELECT __row, uid, full_name FROM "src_mapped_ds" ORDER BY __row').fetchall() == [(1, 10, "a"), (2, 20, "b"), (3, 30, "c")]
    plan = str(con.execute('EXPLAIN SELECT * FROM "src_mapped_ds" WHERE uid = 20').fetchall()[0][1])
    assert "READ_PARQUET" in plan
    assert "WINDOW" not in plan
    assert "raw_id=20" in plan

    r2 = await client.put("/api/v1/sources/mapping", json={"source_name": "frn_ds", "mapping": {"raw_name": "full_name"}})
    assert r2.status_code == 200
    desc2 = [(str(r[0]), str(r[1])) for r in con.execute('DESCRIBE "src_frn_ds"').fetchall()]
    assert desc2 == [("__row", "BIGINT"), ("file_row_number", "BIGINT"), ("full_name", "VARCHAR")]
    assert con.execute('SELECT __row, file_row_number, full_name FROM "src_frn_ds" ORDER BY __row').fetchall() == [(1, 50, "x"), (2, 60, "y")]
