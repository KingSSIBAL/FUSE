"""Unit tests for Profile router endpoints and guards (/api/v1/profile/*)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from fused_engine.api.routers.profile import update_semantic_types
from fused_engine.profile import ColumnProfile, save_column_profile
from fused_engine.schemas import JunkStats, SemanticTypesUpdateRequest
from fused_engine.sqlutil import sql_str
from fused_engine.storage.models import Job

if TYPE_CHECKING:
    from httpx import AsyncClient

    from fused_engine.storage.store import ProjectStore


@pytest.mark.asyncio
async def test_load_profile_handles_none_job_progress(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify profile endpoint coalesces None progress to 0% without TypeError."""
    with temp_project_store.get_sqlite_session() as session:
        job = Job(
            id="job_prof_test_none",
            kind="profile",
            status="queued",
            progress=None,
            params_json={"source_name": "test_src"},
        )
        session.add(job)
        session.commit()

    resp = await client.get("/api/v1/profile", params={"source_name": "test_src"})
    assert resp.status_code == 404
    data = resp.json()
    assert data["code"] == "PROFILE_IN_PROGRESS"
    assert "progress: 0%" in data["detail"]


@pytest.mark.asyncio
async def test_profile_cache_headers_default_source_and_dead_run_removed(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify GET /profile emits x-fuse-cache MISS/HIT, /profile/run is gone, and POST /profile uses submit_profile_job."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE OR REPLACE VIEW src_customers AS SELECT 1 AS __row, 'Alice' AS name")
    save_column_profile(
        con,
        "customers",
        ColumnProfile(
            "name",
            "VARCHAR",
            1,
            0,
            0.0,
            1,
            "Alice",
            "Alice",
            5.0,
            [],
            [],
            JunkStats(),
            "person_name",
            0.9,
            datetime.now(UTC),
        ),
    )
    temp_project_store.write_config({**temp_project_store.read_config(), "sources": [{"name": "customers"}]})

    r_miss = await client.get("/api/v1/profile")
    assert r_miss.status_code == 200
    assert r_miss.headers.get("x-fuse-cache") == "MISS"
    assert r_miss.json()["source"] == "customers"

    r_hit = await client.get("/api/v1/profile")
    assert r_hit.status_code == 200
    assert r_hit.headers.get("x-fuse-cache") == "HIT"

    r_dead = await client.post("/api/v1/profile/run", json={"source_name": "customers"})
    assert r_dead.status_code in (404, 405)

    with patch("fused_engine.api.routers.profile.submit_profile_job", return_value="job_prof_sub") as mock_sub:
        r_post = await client.post("/api/v1/profile", json={"source_name": "customers"})
        assert r_post.status_code == 202
        assert r_post.json()["job_id"] == "job_prof_sub"
        mock_sub.assert_called_once()

    r_sem = await client.put(
        "/api/v1/profile/semantic-types", json={"source_name": "customers", "semantic_types": {"name": "person_name"}}
    )
    assert r_sem.status_code == 200
    sem = r_sem.json()["semantic_types"]
    assert sem["customers.name"] == "person_name"
    assert sem["name"] == "person_name"


@pytest.mark.asyncio
async def test_update_semantic_types_handles_null_config_and_default_qualified_shadowing(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify update_semantic_types handles semantic_types=None and updates single-source qualified keys on default."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE OR REPLACE VIEW src_customers AS SELECT 1 AS __row, 'Alice' AS name")
    save_column_profile(
        con,
        "customers",
        ColumnProfile(
            "name",
            "VARCHAR",
            1,
            0,
            0.0,
            1,
            "Alice",
            "Alice",
            5.0,
            [],
            [],
            JunkStats(),
            "unknown",
            0.5,
            datetime.now(UTC),
        ),
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "customers"}], "semantic_types": None}
    )

    res_null = update_semantic_types(
        SemanticTypesUpdateRequest(source_name="customers", semantic_types={"name": "email"}), store=temp_project_store
    )
    assert res_null.semantic_types == {"customers.name": "email", "name": "email"}

    res_def = update_semantic_types(
        SemanticTypesUpdateRequest(source_name="default", semantic_types={"name": "person_name"}),
        store=temp_project_store,
    )
    assert res_def.semantic_types["name"] == "person_name"
    assert res_def.semantic_types["customers.name"] == "person_name"

    r_prof = await client.get("/api/v1/profile", params={"source_name": "default"})
    assert r_prof.status_code == 200
    assert r_prof.json()["columns"][0]["suggested_semantic_type"] == "person_name"

    res_none = update_semantic_types(
        SemanticTypesUpdateRequest(source_name=None, semantic_types={"name": "company_name"}), store=temp_project_store
    )
    assert res_none.semantic_types["customers.name"] == "company_name"

    r_prof2 = await client.get("/api/v1/profile", params={"source_name": "default"})
    assert r_prof2.status_code == 200
    assert r_prof2.json()["columns"][0]["suggested_semantic_type"] == "company_name"


@pytest.mark.asyncio
async def test_profile_trigger_default_temp_parquet_filter_and_default_column_fallback(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify POST /profile handles 400/404/'default' and GET /profile/default/{column} resolves."""
    pdir = temp_project_store.project_dir
    temp_project_store.write_config({**temp_project_store.read_config(), "sources": []})
    for tmp_rel in (
        "cache/profile_aaa.tmp.parquet",
        "cache/profile_bbb.part.parquet",
        "sources/aaa.tmp.parquet",
        "sources/bbb.part.parquet",
        "sources/ccc.tmp_1.parquet",
    ):
        f = pdir / tmp_rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"tmp")

    r_400 = await client.post("/api/v1/profile")
    assert r_400.status_code == 400
    assert r_400.json()["code"] == "MISSING_PARAMETER"

    for missing_name in ("default", "no_such_src"):
        r_404 = await client.post("/api/v1/profile", json={"source_name": missing_name})
        assert r_404.status_code == 404
        assert r_404.json()["code"] == "SOURCE_NOT_FOUND"

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        f"COPY (SELECT 'u1' AS unique_id, 'Alice' AS name) TO {sql_str(pdir / 'sources' / 'people.parquet')} (FORMAT PARQUET)"
    )
    temp_project_store.hydrate_views()
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "people"}],
            "semantic_types": {"people.name": "person_name"},
        }
    )

    with patch("fused_engine.api.routers.profile.submit_profile_job", return_value="job_prof_def") as mock_prof:
        r_q = await client.post("/api/v1/profile", params={"source_name": "default"})
        r_b = await client.post("/api/v1/profile", json={"source_name": "default", "columns": ["name"]})
        assert r_q.status_code == 202
        assert r_b.status_code == 202
        assert [c.args[1] for c in mock_prof.call_args_list] == ["people", "people"]

    save_column_profile(
        con,
        "people",
        ColumnProfile(
            "name",
            "VARCHAR",
            1,
            0,
            0.0,
            1,
            "Alice",
            "Alice",
            5.0,
            [],
            [],
            JunkStats(),
            "unknown",
            0.8,
            datetime.now(UTC),
        ),
    )
    r_prof = await client.get("/api/v1/profile", params={"source_name": "default"})
    assert r_prof.status_code == 200
    assert r_prof.json()["source"] == "people"
    assert r_prof.json()["columns"][0]["column"] == "name"
    assert r_prof.json()["columns"][0]["suggested_semantic_type"] == "person_name"

    assert (await client.get("/api/v1/profile/default/name")).status_code == 404


@pytest.mark.asyncio
async def test_profile_semantic_types_override(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify updated GET /api/v1/profile?source_name={src} route and per-source semantic overrides."""
    con = temp_project_store.get_duckdb_connection()
    col = ColumnProfile(
        "code",
        "VARCHAR",
        50,
        0,
        0.0,
        40,
        "10001",
        "99999",
        5.0,
        [],
        [],
        JunkStats(),
        "numeric_id",
        0.85,
        datetime.now(UTC),
    )
    for sn in ("src_a", "src_b"):
        save_column_profile(con, sn, col)
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "src_a"}, {"name": "src_b"}]}
    )

    await client.put(
        "/api/v1/profile/semantic-types", json={"source_name": "src_a", "semantic_types": {"code": "postal_code"}}
    )
    pa_res = (await client.get("/api/v1/profile", params={"source_name": "src_a"})).json()
    pb_res = (await client.get("/api/v1/profile", params={"source_name": "src_b"})).json()
    assert pa_res["columns"][0]["suggested_semantic_type"] == "postal_code"
    assert pb_res["columns"][0]["suggested_semantic_type"] == "numeric_id"


@pytest.mark.asyncio
async def test_profile_rejects_non_src_table_and_ignores_parquet_directory(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify T3-08 (non-src_ table rejected) and PA1-A3-04 (.parquet directory ignored during default-source resolution)."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR)")
    (temp_project_store.sources_dir / "fake_dir.parquet").mkdir(parents=True, exist_ok=True)
    temp_project_store.update_config(lambda c: c.update({"sources": []}))

    r_non_src = await client.post("/api/v1/profile", json={"source_name": "scored_pairs"})
    assert r_non_src.status_code == 404
    assert r_non_src.json()["code"] == "SOURCE_NOT_FOUND"

    r_def = await client.post("/api/v1/profile", json={"source_name": "default"})
    assert r_def.status_code == 404
    assert r_def.json()["code"] == "SOURCE_NOT_FOUND"


@pytest.mark.asyncio
async def test_semantic_types_default_source_scoping_single_vs_multi_source(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify PUT /api/v1/profile/semantic-types with source_name='default' mirrors single-source prefix only on 1-source projects."""
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "only_src"}], "semantic_types": {}}
    )
    r_single = await client.put(
        "/api/v1/profile/semantic-types", json={"source_name": "default", "semantic_types": {"code": "postal_code"}}
    )
    assert r_single.status_code == 200
    assert temp_project_store.read_config()["semantic_types"] == {"code": "postal_code", "only_src.code": "postal_code"}

    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "src_a"}, {"name": "src_b"}], "semantic_types": {}}
    )
    r_multi = await client.put(
        "/api/v1/profile/semantic-types", json={"source_name": "default", "semantic_types": {"code": "email"}}
    )
    assert r_multi.status_code == 200
    assert temp_project_store.read_config()["semantic_types"] == {"code": "email"}
    assert (
        await client.put(
            "/api/v1/profile/semantic-types", json={"source_name": "bad!src", "semantic_types": {"code": "email"}}
        )
    ).status_code == 400
