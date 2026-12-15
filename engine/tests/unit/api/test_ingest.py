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
from fused_engine.api.routers.ingest import (
    preview_source,
    refresh_mapped_source_views,
    update_source_mapping,
    update_source_truth_column,
    update_source_unique_id,
)
from fused_engine.errors import FuseProblemError
from fused_engine.schemas import SourceMappingRequest, SourceTruthColumnRequest, SourceUniqueIdRequest
from fused_engine.sqlutil import drop_rel
from fused_engine.storage.models import Meta

if TYPE_CHECKING:
    from pathlib import Path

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
    with patch(
        "fused_engine.api.routers.ingest.get_source_preview",
        side_effect=FuseProblemError(404, "Source not found", code="SOURCE_NOT_FOUND"),
    ):
        with pytest.raises(FuseProblemError) as exc:
            preview_source("missing_src", store=temp_project_store)
        assert exc.value.status_code == 404
        assert exc.value.code == "SOURCE_NOT_FOUND"

    with patch(
        "fused_engine.api.routers.ingest.get_source_preview",
        side_effect=HTTPException(status_code=400, detail="Invalid request"),
    ):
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
async def test_refresh_mapped_source_views_overwrites_existing_table(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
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
async def test_mapping_rejects_row_or_duplicate_targets_and_unique_id_invalidates_caches(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify update_source_mapping rejects __row and duplicate targets with 400 and unique-id invalidates charts/comparisons."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE OR REPLACE VIEW src_people AS SELECT 1 AS __row, 'u1' AS uid, 'A' AS a, 'B' AS b")
    cfg = temp_project_store.read_config()
    cfg["sources"] = [{"name": "people", "columns": ["uid", "a", "b"]}]
    temp_project_store.write_config(cfg)

    r_row = await client.put("/api/v1/sources/mapping", json={"source_name": "people", "mapping": {"a": "__row"}})
    assert r_row.status_code == 400
    assert r_row.json()["code"] == "INVALID_COLUMN_MAPPING"

    r_dup = await client.put(
        "/api/v1/sources/mapping", json={"source_name": "people", "mapping": {"a": "full_name", "b": "FULL_NAME"}}
    )
    assert r_dup.status_code == 400
    assert r_dup.json()["code"] == "INVALID_COLUMN_MAPPING"

    for col_target in ("b", "B"):
        r_col = await client.put(
            "/api/v1/sources/mapping", json={"source_name": "people", "mapping": {"a": col_target}}
        )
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
    cfg["sources"] = [
        {"name": "a", "columns": ["person_id", "name"]},
        {"name": "b", "columns": ["person_id", "cust_id", "name"]},
    ]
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
    pq.write_table(
        pa.table({"raw_id": ["1"], "raw_truth": ["c1"], "name": ["Ada"]}), temp_project_store.sources_dir / "a.parquet"
    )
    pq.write_table(pa.table({"alt_id": ["2"], "name": ["Bob"]}), temp_project_store.sources_dir / "b.parquet")
    cfg = temp_project_store.read_config()
    cfg["sources"] = [
        {"name": "a", "unique_id_col": "raw_id", "truth_col": "raw_truth", "columns": ["raw_id", "raw_truth", "name"]},
        {"name": "b", "unique_id_col": "alt_id", "columns": ["alt_id", "name"]},
    ]
    temp_project_store.write_config(cfg)

    update_source_mapping(
        SourceMappingRequest(source_name="a", mapping={"raw_id": "person_id", "raw_truth": "cluster"}),
        store=temp_project_store,
    )
    cfg_after_a = temp_project_store.read_config()
    assert cfg_after_a["sources"][0]["unique_id_col"] == "person_id"
    assert cfg_after_a["sources"][0]["truth_col"] == "cluster"
    assert "unique_id_column_name" not in cfg_after_a

    update_source_mapping(
        SourceMappingRequest(source_name="b", mapping={"alt_id": "person_id"}), store=temp_project_store
    )
    cfg_after_b = temp_project_store.read_config()
    assert cfg_after_b["sources"][1]["unique_id_col"] == "person_id"
    assert cfg_after_b.get("unique_id_column_name") == "person_id"

    update_source_mapping(
        SourceMappingRequest(source_name="a", mapping={"raw_id": "entity_id", "raw_truth": "cluster"}),
        store=temp_project_store,
    )
    cfg_remapped = temp_project_store.read_config()
    assert cfg_remapped["sources"][0]["unique_id_col"] == "entity_id"
    assert "unique_id_column_name" not in cfg_remapped

    (temp_project_store.sources_dir / "a.parquet").write_bytes(b"not-a-parquet")
    with pytest.raises(duckdb.Error):
        update_source_mapping(
            SourceMappingRequest(source_name="a", mapping={"raw_id": "entity_id"}), store=temp_project_store
        )


@pytest.mark.asyncio
async def test_truth_column_and_unique_id_validation_and_staleness(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify PUT /sources/truth-column and PUT /sources/unique-id schema validation, case resolution, 400/404 guards, and review staleness."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE OR REPLACE VIEW src_customers AS SELECT 1 AS __row, 'c1' AS uid, 'grp1' AS cluster_id, 'Alice' AS name"
    )
    cfg = temp_project_store.read_config()
    cfg["sources"] = [{"name": "customers", "columns": ["uid", "cluster_id", "name"]}]
    temp_project_store.write_config(cfg)
    for st_done in ("ingest", "normalize", "blocking", "comparisons", "training"):
        temp_project_store.mark_stage_done(st_done)
    with temp_project_store.get_sqlite_session() as sess:
        meta = sess.get(Meta, 1)
        assert meta is not None
        meta.stage_state_json = {
            **dict(meta.stage_state_json or {}),
            "dashboard": {"status": "done", "stale_reason": None, "stale_since": None},
            "review": {"status": "done", "stale_reason": None, "stale_since": None},
        }
        flag_modified(meta, "stage_state_json")
        sess.add(meta)
        sess.commit()

    r_ok = await client.put(
        "/api/v1/sources/truth-column", json={"source_name": "customers", "truth_col": "cluster_id"}
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["truth_col"] == "cluster_id"
    state = temp_project_store.get_stage_state()
    assert state["dashboard"]["status"] == "stale"
    assert state["review"]["status"] == "stale"
    assert state["ingest"]["status"] == "done"
    assert state["normalize"]["status"] == "done"
    assert state["training"]["status"] == "done"

    r_case = await client.put(
        "/api/v1/sources/truth-column", json={"source_name": "customers", "truth_col": "CLUSTER_ID"}
    )
    assert r_case.status_code == 200
    assert r_case.json()["truth_col"] == "cluster_id"
    assert temp_project_store.read_config()["sources"][0]["truth_col"] == "cluster_id"

    r_bad_col = await client.put(
        "/api/v1/sources/truth-column", json={"source_name": "customers", "truth_col": "no_such_col"}
    )
    assert r_bad_col.status_code == 400
    assert r_bad_col.json()["code"] == "COLUMN_NOT_FOUND"

    r_bad_src = await client.put(
        "/api/v1/sources/truth-column", json={"source_name": "missing_src", "truth_col": "cluster_id"}
    )
    assert r_bad_src.status_code == 404
    assert r_bad_src.json()["code"] == "SOURCE_NOT_FOUND"

    r_uid_col = await client.put(
        "/api/v1/sources/unique-id", json={"source_name": "customers", "unique_id_col": "no_such_uid"}
    )
    assert r_uid_col.status_code == 400
    assert r_uid_col.json()["code"] == "COLUMN_NOT_FOUND"

    r_uid_src = await client.put(
        "/api/v1/sources/unique-id", json={"source_name": "missing_src", "unique_id_col": "uid"}
    )
    assert r_uid_src.status_code == 404
    assert r_uid_src.json()["code"] == "SOURCE_NOT_FOUND"


@pytest.mark.asyncio
async def test_preview_source_post_requires_file_path_and_handles_exceptions(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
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
async def test_mapping_refresh_uses_file_row_number_pushdown_and_colliding_fallback(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify refresh_mapped_source_views builds file_row_number+1 views without leaking file_row_number and falls back when raw Parquet has file_row_number."""
    eff_dir = temp_project_store.sources_dir
    eff_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"raw_id": [10, 20, 30], "raw_name": ["a", "b", "c"]}), eff_dir / "mapped_ds.parquet")
    pq.write_table(pa.table({"file_row_number": [50, 60], "raw_name": ["x", "y"]}), eff_dir / "frn_ds.parquet")

    cfg = temp_project_store.read_config()
    cfg["sources"] = [
        {"name": "mapped_ds", "columns": ["raw_id", "raw_name"], "mapping": {}},
        {"name": "frn_ds", "columns": ["file_row_number", "raw_name"], "mapping": {}},
    ]
    temp_project_store.write_config(cfg)

    r1 = await client.put(
        "/api/v1/sources/mapping",
        json={"source_name": "mapped_ds", "mapping": {"raw_id": "uid", "raw_name": "full_name"}},
    )
    assert r1.status_code == 200
    con = temp_project_store.get_duckdb_connection()
    desc1 = [(str(r[0]), str(r[1])) for r in con.execute('DESCRIBE "src_mapped_ds"').fetchall()]
    assert desc1 == [("__row", "BIGINT"), ("uid", "BIGINT"), ("full_name", "VARCHAR")]
    assert con.execute('SELECT __row, uid, full_name FROM "src_mapped_ds" ORDER BY __row').fetchall() == [
        (1, 10, "a"),
        (2, 20, "b"),
        (3, 30, "c"),
    ]
    plan = str(con.execute('EXPLAIN SELECT * FROM "src_mapped_ds" WHERE uid = 20').fetchall()[0][1])
    assert "READ_PARQUET" in plan
    assert "WINDOW" not in plan
    assert "raw_id=20" in plan

    r2 = await client.put(
        "/api/v1/sources/mapping", json={"source_name": "frn_ds", "mapping": {"raw_name": "full_name"}}
    )
    assert r2.status_code == 200
    desc2 = [(str(r[0]), str(r[1])) for r in con.execute('DESCRIBE "src_frn_ds"').fetchall()]
    assert desc2 == [("__row", "BIGINT"), ("file_row_number", "BIGINT"), ("full_name", "VARCHAR")]
    assert con.execute('SELECT __row, file_row_number, full_name FROM "src_frn_ds" ORDER BY __row').fetchall() == [
        (1, 50, "x"),
        (2, 60, "y"),
    ]


@pytest.mark.asyncio
async def test_ingest_source_endpoint_and_preview_default_resolution_guards(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify POST /sources validation/submission and GET /sources/{name}/preview default resolution & 500 fallback."""
    csv_file = tmp_path / "sample.csv"
    csv_file.write_text("uid,fn,cluster\n1,Ada,c1\n", encoding="utf-8")

    with patch("fused_engine.api.routers.ingest.job_manager.submit_job", return_value="job_ing_1") as mock_sub:
        r_with_tc = await client.post(
            "/api/v1/sources",
            json={"name": "ds1", "file_path": str(csv_file), "unique_id_col": "uid", "truth_col": "cluster"},
        )
        assert r_with_tc.status_code == 202
        assert r_with_tc.json()["job_id"] == "job_ing_1"
        assert "ds1" in r_with_tc.json()["message"]
        assert mock_sub.call_args.kwargs["kind"] == "import"
        assert mock_sub.call_args.kwargs["params"]["truth_col"] == "cluster"

        r_no_tc = await client.post(
            "/api/v1/sources", json={"name": "ds2", "file_path": str(csv_file), "unique_id_col": "uid"}
        )
        assert r_no_tc.status_code == 202
        assert mock_sub.call_args.kwargs["params"]["truth_col"] is None

        r_bad_tc = await client.post(
            "/api/v1/sources",
            json={"name": "ds1", "file_path": str(csv_file), "unique_id_col": "uid", "truth_col": "   "},
        )
        assert r_bad_tc.status_code == 400
        assert r_bad_tc.json()["code"] == "INVALID_COLUMN_NAME"


@pytest.mark.asyncio
async def test_preview_source_default_resolution_and_error_guards(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify GET /sources/{name}/preview default resolution, limit=50 default, and 500 error fallback."""
    con = temp_project_store.get_duckdb_connection()
    temp_project_store.write_config({**temp_project_store.read_config(), "sources": []})
    r_zero = await client.get("/api/v1/sources/default/preview")
    assert r_zero.status_code == 200
    assert r_zero.json()["name"] == "default"
    assert r_zero.json()["total_rows"] == 0

    con.execute("CREATE OR REPLACE VIEW src_zebra AS SELECT 1 AS __row, 'z1' AS uid, 'Z' AS fn")
    con.execute("CREATE OR REPLACE VIEW src_beta AS SELECT 1 AS __row, 'b1' AS uid, 'B' AS fn")
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "zebra", "columns": ["uid", "fn"]}]}
    )
    r_alpha = await client.get("/api/v1/sources/alpha/preview")
    assert r_alpha.status_code == 200
    assert r_alpha.json()["name"] == "alpha"
    assert r_alpha.json()["total_rows"] == 0

    with patch(
        "fused_engine.api.routers.ingest.get_source_preview", side_effect=RuntimeError("disk_io_fail")
    ) as mock_err:
        r_500 = await client.get("/api/v1/sources/zebra/preview?limit=7&offset=2")
        assert r_500.status_code == 500
        assert r_500.json()["code"] == "PREVIEW_FAILED"
        assert "disk_io_fail" in r_500.json()["detail"]
        assert mock_err.call_args.kwargs["limit"] == 7
        assert mock_err.call_args.kwargs["offset"] == 2

    with patch("fused_engine.api.routers.ingest.get_source_preview", wraps=ing_mod.get_source_preview) as spy_def:
        r_def_lim = await client.get("/api/v1/sources/zebra/preview")
        assert r_def_lim.status_code == 200
        assert spy_def.call_args.kwargs["limit"] == 50

    temp_project_store.write_config({**temp_project_store.read_config(), "sources": [{"name": "alpha"}]})
    r_z_ge = await client.get("/api/v1/sources/zebra/preview")
    assert r_z_ge.status_code == 200
    assert r_z_ge.json()["name"] == "zebra"
    assert r_z_ge.json()["total_rows"] == 1

    temp_project_store.write_config({**temp_project_store.read_config(), "sources": [{"columns": ["x"]}]})
    r_no_name = await client.get("/api/v1/sources/default/preview")
    assert r_no_name.status_code == 200
    assert r_no_name.json()["name"] == "default"
    assert r_no_name.json()["total_rows"] == 0

    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "zebra"}, {"name": "beta"}]}
    )
    r_two = await client.get("/api/v1/sources/default/preview")
    assert r_two.status_code == 200
    assert r_two.json()["name"] == "default"
    assert r_two.json()["total_rows"] == 0


@pytest.mark.asyncio
async def test_default_source_lookup_mapping_cleanup_and_reverse_collision(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify default single-source resolution, norm parquet cleanup, uppercase cols, reverse mapping collision, and view skip."""
    eff_dir = temp_project_store.sources_dir
    eff_dir.mkdir(parents=True, exist_ok=True)
    temp_project_store.cache_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"__row": [1]}), eff_dir / "only_row.parquet")
    pq.write_table(pa.table({"ID": ["u1"], "z": ["zv"], "a": ["av"]}), eff_dir / "main_ds.parquet")
    norm_pq = temp_project_store.cache_dir / "norm_main_ds.parquet"
    norm_pq.write_bytes(b"stale-norm")

    cfg = temp_project_store.read_config()
    cfg["sources"] = [{"name": "main_ds", "unique_id_col": "ID", "columns": ["ID", "z", "a"]}]
    temp_project_store.write_config(cfg)

    r_def_uid = await client.put("/api/v1/sources/unique-id", json={"source_name": "default", "unique_id_col": "__row"})
    assert r_def_uid.status_code == 200
    assert r_def_uid.json()["unique_id_col"] == "__row"

    r_rev_col = await client.put("/api/v1/sources/mapping", json={"source_name": "main_ds", "mapping": {"z": "a"}})
    assert r_rev_col.status_code == 400
    assert r_rev_col.json()["code"] == "INVALID_COLUMN_MAPPING"

    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [
                {"name": ""},
                {"name": "missing_pq"},
                {"name": "only_row"},
                {"name": "main_ds", "unique_id_col": "ID", "columns": ["ID", "z", "a"]},
            ],
        }
    )
    r_def_two = await client.put("/api/v1/sources/unique-id", json={"source_name": "default", "unique_id_col": "ID"})
    assert r_def_two.status_code == 404

    with patch("fused_engine.api.routers.ingest.invalidate_cache_sync") as mock_inv:
        r_map = await client.put(
            "/api/v1/sources/mapping", json={"source_name": "main_ds", "mapping": {"ID": "person_id"}}
        )
        assert r_map.status_code == 200
        for ns in ("profile", "tables", "charts", "comparisons"):
            mock_inv.assert_any_call(ns)
    assert not norm_pq.exists()
    updated_src = next(s for s in temp_project_store.read_config()["sources"] if s.get("name") == "main_ds")
    assert updated_src["unique_id_col"] == "person_id"
    assert "truth_col" not in updated_src

    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "main_ds", "mapping": {"ID": "person_id"}}]}
    )
    with patch("fused_engine.api.routers.ingest.invalidate_cache_sync") as mock_skip:
        refresh_mapped_source_views(temp_project_store, [{"name": "main_ds", "mapping": {"ID": "person_id"}}])
        mock_skip.assert_called()

    pq.write_table(pa.table({"ID": ["u1"], "z": ["zv"]}), eff_dir / "plain_ds.parquet")
    pq.write_table(pa.table({"raw_a": ["1"]}), eff_dir / "mapped_too.parquet")
    refresh_mapped_source_views(temp_project_store, [{"name": "plain_ds"}])
    assert [c[0] for c in temp_project_store.get_duckdb_connection().execute('DESCRIBE "src_plain_ds"').fetchall()] == [
        "__row",
        "ID",
        "z",
    ]
    with patch("fused_engine.api.routers.ingest.invalidate_cache_sync") as mock_noop:
        refresh_mapped_source_views(
            temp_project_store, [{"name": "plain_ds"}, {"name": "mapped_too", "mapping": {"raw_a": "canon_a"}}]
        )
        mock_noop.assert_called()
    assert [
        c[0] for c in temp_project_store.get_duckdb_connection().execute('DESCRIBE "src_mapped_too"').fetchall()
    ] == ["__row", "canon_a"]

    with patch("fused_engine.api.routers.ingest.invalidate_cache_sync") as mock_noop2:
        refresh_mapped_source_views(temp_project_store, [{"name": "plain_ds"}])
        mock_noop2.assert_not_called()

    with patch("fused_engine.api.routers.ingest.invalidate_cache_sync") as mock_only_row:
        refresh_mapped_source_views(temp_project_store, [{"name": "only_row"}])
        mock_only_row.assert_not_called()

    with patch("fused_engine.sqlutil.invalidate_tf_cache") as mock_tf:
        r_tf = await client.put(
            "/api/v1/sources/mapping", json={"source_name": "main_ds", "mapping": {"z": "_id", "a": "z_new"}}
        )
        assert r_tf.status_code == 200
        assert mock_tf.call_args.args[1] == temp_project_store.cache_dir


@pytest.mark.asyncio
async def test_ingest_mutation_guards_find_collision_resolve_and_staleness(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify _find_source_or_404 guards, unmapped/truth collisions, prefer_duckdb scoping, parquet fallback, and staleness boundaries."""
    eff_dir = temp_project_store.sources_dir
    eff_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"ID": ["1"], "z": ["zv"], "a": ["av"]}), eff_dir / "main_ds.parquet")

    temp_project_store.write_config({**temp_project_store.read_config(), "sources": []})
    assert (
        await client.put("/api/v1/sources/unique-id", json={"source_name": "default", "unique_id_col": "ID"})
    ).status_code == 404

    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "zebra", "columns": ["ID"]}]}
    )
    assert (
        await client.put("/api/v1/sources/unique-id", json={"source_name": "alpha", "unique_id_col": "ID"})
    ).status_code == 404

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE OR REPLACE VIEW src_split_src AS SELECT 1 AS __row, 'a1' AS raw_a, 'b1' AS raw_b")
    con.execute(
        "CREATE OR REPLACE VIEW norm_split_src AS SELECT 1 AS __row, 'a1' AS raw_a, 'b1' AS raw_b, 'na' AS norm_a"
    )
    con.execute("CREATE OR REPLACE VIEW src_duck_only AS SELECT 1 AS __row, 'a1' AS raw_a, 'b1' AS raw_b")
    con.execute("CREATE OR REPLACE TABLE duck_only (raw_a VARCHAR, raw_b VARCHAR, extra_c VARCHAR)")
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [
                {"name": "main_ds", "columns": ["ID", "z", "a"]},
                {"name": "no_pq_src", "columns": ["__row", "ID", "z", "Cluster"], "truth_col": "Cluster"},
                {"name": "split_src", "columns": ["raw_a", "raw_b"]},
                {"name": "duck_only", "columns": []},
            ],
        }
    )

    r_col_main = await client.put("/api/v1/sources/mapping", json={"source_name": "main_ds", "mapping": {"z": "id"}})
    assert r_col_main.status_code == 400
    assert "on source 'main_ds'" in r_col_main.json()["detail"]

    r_col_nopq = await client.put("/api/v1/sources/mapping", json={"source_name": "no_pq_src", "mapping": {"z": "id"}})
    assert r_col_nopq.status_code == 400
    assert "on source 'no_pq_src'" in r_col_nopq.json()["detail"]

    r_swap = await client.put(
        "/api/v1/sources/mapping", json={"source_name": "main_ds", "mapping": {"z": "a", "a": "z_new"}}
    )
    assert r_swap.status_code == 200

    with patch("fused_engine.api.routers.ingest.invalidate_cache_sync") as mock_inv:
        r_nopq_ok = await client.put(
            "/api/v1/sources/mapping", json={"source_name": "no_pq_src", "mapping": {"Cluster": "truth_lbl"}}
        )
        assert r_nopq_ok.status_code == 200
        for ns in ("profile", "tables", "charts", "comparisons"):
            mock_inv.assert_any_call(ns)
    nopq_cfg = next(s for s in temp_project_store.read_config()["sources"] if s.get("name") == "no_pq_src")
    assert nopq_cfg["truth_col"] == "truth_lbl"
    assert "unique_id_col" not in nopq_cfg

    assert (
        await client.put("/api/v1/sources/mapping", json={"source_name": "split_src", "mapping": {"raw_a": "norm_a"}})
    ).status_code == 200
    assert (
        await client.put("/api/v1/sources/mapping", json={"source_name": "duck_only", "mapping": {"raw_a": "extra_c"}})
    ).status_code == 200


@pytest.mark.asyncio
async def test_ingest_default_uid_truth_empty_schema_and_review_completed(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify default source resolution for unique-id/truth-column, empty-schema pass-through, Cluster casing, and completed review preservation."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE OR REPLACE VIEW src_customers AS SELECT 1 AS __row, 'c1' AS uid, 'c2' AS alt_uid, 'grp' AS cluster_id"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "customers", "columns": ["wrong_col"]}]}
    )

    for st_done in ("ingest", "normalize", "training"):
        temp_project_store.mark_stage_done(st_done)
    assert (
        await client.put("/api/v1/sources/unique-id", json={"source_name": "default", "unique_id_col": "uid"})
    ).status_code == 200
    assert temp_project_store.get_stage_state()["training"]["status"] == "stale"

    with temp_project_store.get_sqlite_session() as sess:
        meta = sess.get(Meta, 1)
        assert meta is not None
        meta.stage_state_json = {
            **dict(meta.stage_state_json or {}),
            "dashboard": {"status": "done", "stale_reason": None, "stale_since": None},
            "review": {"status": "completed", "stale_reason": None, "stale_since": None},
        }
        flag_modified(meta, "stage_state_json")
        sess.add(meta)
        sess.commit()

    with patch("fused_engine.api.routers.ingest.invalidate_cache_sync") as mock_tc_inv:
        r_def_tc = await client.put(
            "/api/v1/sources/truth-column", json={"source_name": "default", "truth_col": "cluster_id"}
        )
        assert r_def_tc.status_code == 200
        mock_tc_inv.assert_any_call("charts")
        mock_tc_inv.assert_any_call("dashboard")
    assert temp_project_store.get_stage_state()["review"]["status"] == "completed"

    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "empty_schema", "columns": []}]}
    )
    assert (
        await client.put("/api/v1/sources/unique-id", json={"source_name": "empty_schema", "unique_id_col": "any_uid"})
    ).status_code == 200
    r_up_tc = await client.put(
        "/api/v1/sources/truth-column", json={"source_name": "empty_schema", "truth_col": "Cluster"}
    )
    assert r_up_tc.status_code == 200
    assert r_up_tc.json()["truth_col"] == "Cluster"
    assert temp_project_store.read_config()["sources"][0]["truth_col"] == "Cluster"

    r_empty_tc = await client.put("/api/v1/sources/truth-column", json={"source_name": "empty_schema", "truth_col": ""})
    assert r_empty_tc.status_code == 200
    assert r_empty_tc.json()["truth_col"] is None
    assert temp_project_store.read_config()["sources"][0]["truth_col"] == "__none__"


@pytest.mark.asyncio
async def test_resolve_cols_fallback_same_uid_noop_and_truth_column_edge_cases(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify norm_* & parquet schema fallback, unchanged unique_id staleness guard, JSON __none__, and missing Meta safety."""
    eff_dir = temp_project_store.sources_dir
    eff_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"pq_uid": ["1"], "pq_truth": ["c1"]}), eff_dir / "pq_only.parquet")

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE OR REPLACE VIEW src_duck_src AS SELECT 1 AS __row, 'a1' AS ID, 'Alice' AS fn")
    con.execute("CREATE OR REPLACE VIEW norm_duck_src AS SELECT 1 AS __row, 'a1' AS ID, 'alice' AS fn_norm")
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [
                {"name": "", "columns": []},
                {"name": "pq_only", "columns": []},
                {"name": "cfg_only", "columns": ["cfg_uid"]},
                {"name": "duck_src", "unique_id_col": "ID", "truth_col": "__none__", "columns": []},
            ],
        }
    )

    con.execute('DROP VIEW IF EXISTS "src_pq_only"')
    assert (
        await client.put("/api/v1/sources/unique-id", json={"source_name": "pq_only", "unique_id_col": "bad_uid"})
    ).status_code == 400
    assert (
        await client.put("/api/v1/sources/unique-id", json={"source_name": "pq_only", "unique_id_col": "pq_uid"})
    ).status_code == 200
    assert (
        await client.put("/api/v1/sources/unique-id", json={"source_name": "cfg_only", "unique_id_col": "cfg_uid"})
    ).status_code == 200
    assert (
        await client.put("/api/v1/sources/unique-id", json={"source_name": "duck_src", "unique_id_col": "fn_norm"})
    ).status_code == 200
    assert (
        await client.put("/api/v1/sources/mapping", json={"source_name": "duck_src", "mapping": {"ID": "entity_id"}})
    ).status_code == 200
    duck_cfg = next(s for s in temp_project_store.read_config()["sources"] if s.get("name") == "duck_src")
    assert duck_cfg["truth_col"] == "__none__"

    for st_done in ("ingest", "normalize", "training"):
        temp_project_store.mark_stage_done(st_done)
    same_uid = "fn" + "_norm"
    r_same = await client.put("/api/v1/sources/unique-id", json={"source_name": "duck_src", "unique_id_col": same_uid})
    assert r_same.status_code == 200
    assert temp_project_store.get_stage_state()["training"]["status"] == "done"

    with temp_project_store.get_sqlite_session() as sess:
        meta = sess.get(Meta, 1)
        assert meta is not None
        meta.stage_state_json = {
            **dict(meta.stage_state_json or {}),
            "dashboard": {"status": "done", "stale_reason": None, "stale_since": None},
            "review": {"status": "in_progress", "stale_reason": None, "stale_since": None},
        }
        flag_modified(meta, "stage_state_json")
        sess.add(meta)
        sess.commit()

    r_none = await client.put(
        "/api/v1/sources/truth-column", json={"source_name": "duck_src", "truth_col": "__" + "none__"}
    )
    assert r_none.status_code == 200
    assert r_none.json()["truth_col"] is None
    st_after = temp_project_store.get_stage_state()
    assert st_after["dashboard"]["status"] == "stale"
    assert st_after["review"]["status"] == "in_progress"

    with temp_project_store.get_sqlite_session() as sess:
        meta_del = sess.get(Meta, 1)
        if meta_del is not None:
            sess.delete(meta_del)
            sess.commit()
    assert (
        await client.put("/api/v1/sources/truth-column", json={"source_name": "pq_only", "truth_col": "pq_truth"})
    ).status_code == 200


@pytest.mark.asyncio
async def test_ingest_utf32_bom_preview_past_10k_and_trimmed_path(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify T3-02 (resolved file_path), T3-05 (UTF-32LE/BE BOM), and PA2-A3-01 (offset > 10000)."""
    from typing import Any

    from fused_engine.ingest import IngestPipeline, get_source_preview, sniff_csv_charset

    u32_le = tmp_path / "u32_le.csv"
    u32_be = tmp_path / "u32_be.csv"
    csv_body = "id,name\n1,Ada\n2,Grace\n"
    u32_le.write_bytes(b"\xff\xfe\x00\x00" + csv_body.encode("utf-32-le"))
    u32_be.write_bytes(b"\x00\x00\xfe\xff" + csv_body.encode("utf-32-be"))
    assert sniff_csv_charset(u32_le) == "utf-32le"
    assert sniff_csv_charset(u32_be) == "utf-32be"

    res_u32 = IngestPipeline(temp_project_store).ingest_source("u32_src", f"  {u32_le}  ", unique_id_col="id")
    assert res_u32.row_count == 2
    assert temp_project_store.get_duckdb_connection().execute(
        'SELECT id, name FROM "src_u32_src" ORDER BY id'
    ).fetchall() == [(1, "Ada"), (2, "Grace")]

    captured_params: list[dict[str, Any]] = []

    def _fake_submit(**kw: Any) -> str:
        captured_params.append(kw["params"])
        return "j_mock_ing"

    monkeypatch.setattr("fused_engine.api.routers.ingest.job_manager.submit_job", _fake_submit)
    r_sub = await client.post(
        "/api/v1/sources", json={"name": "ws_src", "file_path": f"   {u32_le}   ", "unique_id_col": "id"}
    )
    assert r_sub.status_code == 202
    assert captured_params[0]["file_path"] == str(u32_le.resolve())
    monkeypatch.undo()

    big_pq = temp_project_store.sources_dir / "big_src.parquet"
    big_pq.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"id": list(range(10_010))}), big_pq)
    IngestPipeline(temp_project_store).ingest_source("big_src", big_pq, unique_id_col="id")
    prev = get_source_preview(temp_project_store, source_name="big_src", limit=5, offset=10_005)
    assert [r["id"] for r in prev.rows] == [10_005, 10_006, 10_007, 10_008, 10_009]


@pytest.mark.asyncio
async def test_ingest_locked_dashboard_stage_and_precatalog_cancel_rollback(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify P2-A3-03 (locked dashboard stage preserved) and P2-A3-02 (pre-catalog cancel rollback)."""
    import threading
    from typing import Any

    from fused_engine.ingest import IngestPipeline
    from fused_engine.jobs.context import JobCancelledException, JobContext
    from fused_engine.storage.models import Job

    csv_f = tmp_path / "in_lock.csv"
    csv_f.write_text("id,name\n1,Ada\n2,Grace\n", encoding="utf-8")
    IngestPipeline(temp_project_store).ingest_source("lock_src", csv_f, unique_id_col="id")

    with temp_project_store.get_sqlite_session() as sess:
        meta = sess.get(Meta, 1)
        assert meta is not None
        meta.stage_state_json = {
            **dict(meta.stage_state_json or {}),
            "dashboard": {"status": "locked", "stale_reason": None, "stale_since": None},
        }
        flag_modified(meta, "stage_state_json")
        sess.add(meta)
        sess.commit()
    assert (
        await client.put("/api/v1/sources/truth-column", json={"source_name": "lock_src", "truth_col": "name"})
    ).status_code == 200
    assert temp_project_store.get_stage_state()["dashboard"]["status"] == "locked"

    with temp_project_store.get_sqlite_session() as sess:
        sess.add(Job(id="j_canc_pre", kind="import", status="running"))
        sess.commit()
    cancel_evt = threading.Event()
    ctx = JobContext("j_canc_pre", "import", {"name": "canc_src"}, temp_project_store, cancel_evt)
    orig_step = ctx.record_checkpoint

    def _trip_on_step2(step_name: str, *a: Any, **kw: Any) -> None:
        orig_step(step_name, *a, **kw)
        if step_name == "synthesize_view":
            cancel_evt.set()

    monkeypatch.setattr(ctx, "record_checkpoint", _trip_on_step2)
    with pytest.raises(JobCancelledException):
        IngestPipeline(temp_project_store).ingest_source("canc_src", csv_f, unique_id_col="id", job_ctx=ctx)
    assert not any(s.get("name") == "canc_src" for s in temp_project_store.read_config().get("sources", []))
    assert not (temp_project_store.sources_dir / "canc_src.parquet").exists()


@pytest.mark.asyncio
async def test_source_preview_post_and_resolve_target_source_fallbacks(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify POST /api/v1/sources/preview and resolve_target_source profile_ fallback."""
    from fused_engine.ingest import resolve_target_source

    csv_p = tmp_path / "prev_post.csv"
    csv_p.write_text("id,val\n1,a\n2,b\n", encoding="utf-8")
    r_prev = await client.post("/api/v1/sources/preview", json={"file_path": str(csv_p), "limit": 10})
    assert r_prev.status_code == 200
    assert len(r_prev.json()["rows"]) == 2

    temp_project_store.update_config(lambda c: c.update({"sources": []}))
    temp_project_store.cache_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"column_name": ["a"]}), temp_project_store.cache_dir / "profile_sole_prof.parquet")
    assert resolve_target_source(temp_project_store, "default", include_profile_cache=True) == "sole_prof"


@pytest.mark.asyncio
async def test_update_source_mapping_rolls_back_config_on_view_refresh_failure(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify PUT /api/v1/sources/mapping runs refresh_mapped_source_views inside store.update_config so SQLite config rolls back on view error."""
    from fused_engine.ingest import IngestPipeline

    csv_p = tmp_path / "map_atomic.csv"
    csv_p.write_text("id,raw_name\n1,Ada\n2,Grace\n", encoding="utf-8")
    IngestPipeline(temp_project_store).ingest_source("map_atomic", csv_p, unique_id_col="id")

    def _boom_refresh(*_a: object, **_kw: object) -> None:
        raise RuntimeError("duckdb view refresh failed")

    monkeypatch.setattr("fused_engine.api.routers.ingest.refresh_mapped_source_views", _boom_refresh)
    r_err = await client.put(
        "/api/v1/sources/mapping", json={"source_name": "map_atomic", "mapping": {"raw_name": "full_name"}}
    )
    assert r_err.status_code == 500
    src_entry = next(s for s in temp_project_store.read_config()["sources"] if s["name"] == "map_atomic")
    assert src_entry.get("mapping") is None


@pytest.mark.asyncio
async def test_h05_unique_id_and_mapping_reject_duplicate_or_null_ids(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify H-05: PUT /sources/unique-id and PUT /sources/mapping reject duplicate or NULL unique_id columns with 422 DUPLICATE_UNIQUE_ID."""
    eff_dir = temp_project_store.sources_dir
    eff_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"good_id": ["u1", "u2"], "dup_id": ["x", "x"], "null_id": ["u1", None]}), eff_dir / "h05_ds.parquet"
    )
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE OR REPLACE VIEW src_view_dup AS SELECT 1 AS __row, 'v1' AS ok_uid, 'same' AS bad_uid UNION ALL SELECT 2, 'v2', 'same'"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [
                {"name": "h05_ds", "unique_id_col": "good_id", "columns": ["good_id", "dup_id", "null_id"]},
                {"name": "view_dup", "unique_id_col": "ok_uid", "columns": ["ok_uid", "bad_uid"]},
            ],
        }
    )

    for bad_col in ("dup_id", "null_id"):
        r_bad = await client.put("/api/v1/sources/unique-id", json={"source_name": "h05_ds", "unique_id_col": bad_col})
        assert r_bad.status_code == 422
        assert r_bad.json()["code"] == "DUPLICATE_UNIQUE_ID"

    r_view_bad = await client.put(
        "/api/v1/sources/unique-id", json={"source_name": "view_dup", "unique_id_col": "bad_uid"}
    )
    assert r_view_bad.status_code == 422
    assert r_view_bad.json()["code"] == "DUPLICATE_UNIQUE_ID"

    assert (
        await client.put("/api/v1/sources/unique-id", json={"source_name": "h05_ds", "unique_id_col": "__row"})
    ).status_code == 200
    assert (
        await client.put("/api/v1/sources/unique-id", json={"source_name": "h05_ds", "unique_id_col": "good_id"})
    ).status_code == 200

    # If legacy config had unique_id_col='dup_id', PUT /sources/mapping validates the mapped unique_id_col and rolls back with 422.
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "h05_ds", "unique_id_col": "dup_id", "columns": ["good_id", "dup_id", "null_id"]}],
        }
    )
    r_map_dup = await client.put(
        "/api/v1/sources/mapping", json={"source_name": "h05_ds", "mapping": {"dup_id": "canon_uid"}}
    )
    assert r_map_dup.status_code == 422
    assert r_map_dup.json()["code"] == "DUPLICATE_UNIQUE_ID"
    assert temp_project_store.read_config()["sources"][0].get("mapping") is None


@pytest.mark.asyncio
async def test_ingest_source_endpoint_validates_ole2_xlsx_empty_and_reserved_paths(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify POST /sources exercises _validate_source_file for XLSX, 1-byte CSV, OLE2 CSV, empty, unsupported, directory, and null bytes."""
    valid_xlsx = tmp_path / "valid.xlsx"
    with duckdb.connect(":memory:") as con0:
        ing_mod.ensure_excel_extension(con0)
        con0.execute(f"COPY (SELECT 1 AS id, 'Ada' AS name) TO '{valid_xlsx.as_posix()}' (FORMAT xlsx, HEADER true)")

    one_byte = tmp_path / "one.csv"
    one_byte.write_bytes(b"a")

    ole_csv = tmp_path / "ole_disguised.csv"
    ole_csv.write_bytes(ing_mod.OLE2_MAGIC + b"trailing")

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_bytes(b"")

    bad_ext = tmp_path / "notes.json"
    bad_ext.write_text("{}", encoding="utf-8")

    with patch("fused_engine.api.routers.ingest.job_manager.submit_job", return_value="job_ok"):
        r_xlsx = await client.post(
            "/api/v1/sources", json={"name": "xlsx_src", "file_path": str(valid_xlsx), "unique_id_col": "id"}
        )
        assert r_xlsx.status_code == 202
        r_one = await client.post(
            "/api/v1/sources", json={"name": "one_src", "file_path": str(one_byte), "unique_id_col": "a"}
        )
        assert r_one.status_code == 202

    for bad_path, expected_code in (
        (str(ole_csv), "LEGACY_EXCEL_FORMAT"),
        (str(empty_csv), "EMPTY_FILE"),
        (str(bad_ext), "UNSUPPORTED_FORMAT"),
        (str(tmp_path), "INVALID_FILE_TYPE"),
        ("bad\0path.csv", "PATH_TRAVERSAL_DETECTED"),
        ("CON.csv", "INVALID_FILE_PATH"),
    ):
        resp = await client.post(
            "/api/v1/sources", json={"name": "bad_src", "file_path": bad_path, "unique_id_col": "id"}
        )
        assert resp.status_code in (400, 422)
        assert resp.json()["code"] == expected_code

    r_prev_xlsx = await client.post("/api/v1/sources/preview", json={"file_path": str(valid_xlsx), "limit": 5})
    assert r_prev_xlsx.status_code == 200
    assert r_prev_xlsx.json()["rows"] == [{"id": 1, "name": "Ada"}]


@pytest.mark.asyncio
async def test_mapping_validates_uid_when_parquet_only_has_row_or_lacks_uid_col(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Cover _validate_parquet_uid returning False when parquet only has __row or omits unique_id_col."""
    eff_dir = temp_project_store.sources_dir
    eff_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"__row": [1, 2]}), eff_dir / "row_only.parquet")
    pq.write_table(pa.table({"other_col": ["a", "b"]}), eff_dir / "missing_uid.parquet")

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE OR REPLACE VIEW src_row_only AS SELECT 1 AS __row, 'u1' AS uid UNION ALL SELECT 2, 'u2'")
    con.execute("CREATE OR REPLACE VIEW src_missing_uid AS SELECT 1 AS __row, 'u1' AS uid UNION ALL SELECT 2, 'u2'")
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [
                {"name": "row_only", "unique_id_col": "uid", "columns": ["uid"]},
                {"name": "missing_uid", "unique_id_col": "uid", "columns": ["uid"]},
            ],
        }
    )

    assert (
        await client.put("/api/v1/sources/mapping", json={"source_name": "row_only", "mapping": {}})
    ).status_code == 200
    assert (
        await client.put("/api/v1/sources/mapping", json={"source_name": "missing_uid", "mapping": {}})
    ).status_code == 200

    with temp_project_store.get_sqlite_session() as sess:
        meta_del = sess.get(Meta, 1)
        if meta_del is not None:
            sess.delete(meta_del)
            sess.commit()
    with patch.object(temp_project_store, "update_config", return_value="pq_truth"):
        r_no_meta = await client.put(
            "/api/v1/sources/truth-column", json={"source_name": "pq_only", "truth_col": "pq_truth"}
        )
    assert r_no_meta.status_code == 200
    assert r_no_meta.json()["truth_col"] == "pq_truth"


@pytest.mark.asyncio
async def test_preview_source_query_bounds_mapping_cache_and_staleness_noop(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Cover GET /sources/{name}/preview Query bounds/defaults, __a != __row mapping, mapping cache loop, and pending truth-col no-op."""
    from fused_engine.schemas import SourcePreviewResponse

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE OR REPLACE VIEW src_bnd AS SELECT 1 AS __row, 'u1' AS uid, 'c1' AS cluster, 'v' AS a")
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "bnd", "columns": ["uid", "cluster", "a"]}]}
    )

    stub_prev = SourcePreviewResponse(name="bnd", columns=["uid"], rows=[], total_rows=0)
    with patch("fused_engine.api.routers.ingest.get_source_preview", return_value=stub_prev) as mock_prev:
        assert (await client.get("/api/v1/sources/bnd/preview")).status_code == 200
        assert mock_prev.call_args.kwargs["limit"] == 50
        assert mock_prev.call_args.kwargs["offset"] == 0
        for q_ok in ("limit=1&offset=0", "limit=1000&offset=2147483647"):
            assert (await client.get(f"/api/v1/sources/bnd/preview?{q_ok}")).status_code == 200
        for q_bad in ("limit=0", "limit=1001", "offset=-1", "offset=2147483648"):
            assert (await client.get(f"/api/v1/sources/bnd/preview?{q_bad}")).status_code == 422

    # Mapping target '__a' ('__a' <= '__row' is True) must NOT trigger __row rejection; sole non-parquet source still invalidates caches
    with patch("fused_engine.api.routers.ingest.invalidate_cache_sync") as mock_inv:
        r_map = await client.put("/api/v1/sources/mapping", json={"source_name": "bnd", "mapping": {"a": "__a"}})
        assert r_map.status_code == 200
        for ns in ("profile", "tables", "charts", "comparisons"):
            mock_inv.assert_any_call(ns)

    # Pending dashboard/review stages must NOT trigger _utc_now / meta write in _mark_evaluation_stages_stale (changed = False)
    with patch("fused_engine.api.routers.ingest._utc_now") as mock_now:
        r_tc = await client.put("/api/v1/sources/truth-column", json={"source_name": "bnd", "truth_col": "cluster"})
    assert r_tc.status_code == 200
    assert mock_now.call_count == 0
    assert temp_project_store.get_stage_state()["dashboard"]["status"] != "stale"


@pytest.mark.asyncio
async def test_mapping_uid_validation_parquet_vs_stale_view_fallbacks(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Cover _validate_parquet_uid False/True paths with duplicate-UID views, uppercase ID ('I'<'_'), and valid parquet precedence."""
    eff_dir = temp_project_store.sources_dir
    eff_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"__row": [1, 2]}), eff_dir / "row_only_dup.parquet")
    pq.write_table(pa.table({"other_col": ["a", "b"]}), eff_dir / "missing_uid_dup.parquet")
    pq.write_table(pa.table({"ID": ["dup", "dup"], "x": ["1", "2"]}), eff_dir / "upper_dup.parquet")
    pq.write_table(pa.table({"uid": ["u1", "u2"], "x": ["1", "2"]}), eff_dir / "good_pq.parquet")

    con = temp_project_store.get_duckdb_connection()
    for view_name in ("src_no_pq_dup", "src_row_only_dup", "src_missing_uid_dup", "src_good_pq"):
        con.execute(
            f"CREATE OR REPLACE VIEW \"{view_name}\" AS SELECT 1 AS __row, 'dup' AS uid, '1' AS x UNION ALL SELECT 2, 'dup', '2'"
        )

    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [
                {"name": "no_pq_dup", "unique_id_col": "uid", "columns": ["uid", "x"]},
                {"name": "row_only_dup", "unique_id_col": "uid", "columns": ["uid", "x"]},
                {"name": "missing_uid_dup", "unique_id_col": "uid", "columns": ["uid", "x"]},
                {"name": "upper_dup", "unique_id_col": "ID", "columns": ["ID", "x"]},
                {"name": "good_pq", "unique_id_col": "uid", "columns": ["uid", "x"]},
            ],
        }
    )

    for bad_src in ("no_pq_dup", "row_only_dup", "missing_uid_dup", "upper_dup"):
        r_dup = await client.put("/api/v1/sources/mapping", json={"source_name": bad_src, "mapping": {"x": "canon_x"}})
        assert r_dup.status_code == 422
        assert r_dup.json()["code"] == "DUPLICATE_UNIQUE_ID"

    # Valid parquet takes precedence over stale duplicate src_good_pq view (kills line 176 AddNot/IsNot_Is and 166 True->False)
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "good_pq", "unique_id_col": "uid", "columns": ["uid", "x"]}],
        }
    )
    r_good = await client.put("/api/v1/sources/mapping", json={"source_name": "good_pq", "mapping": {"x": "canon_x"}})
    assert r_good.status_code == 200
