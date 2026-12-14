"""Unit tests for Profile router endpoints and guards (/api/v1/profile/*)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from fused_engine.api.routers.profile import update_semantic_types
from fused_engine.profile import ColumnProfile, get_recommended_normalizations, save_column_profile
from fused_engine.schemas import FrequencyItem, HistogramBucket, JunkStats, SemanticTypesUpdateRequest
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


@pytest.mark.asyncio
async def test_profile_not_found_with_unrelated_jobs_and_progress_percentage(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify GET /profile returns PROFILE_NOT_FOUND when only unrelated/completed jobs exist, and formats running progress."""
    with temp_project_store.get_sqlite_session() as session:
        session.add_all(
            [
                Job(id="j_prof_null", kind="profile", status="queued", progress=None, params_json=None),
                Job(
                    id="j_prof_other",
                    kind="profile",
                    status="running",
                    progress=0.5,
                    params_json={"source_name": "other_src"},
                ),
                Job(
                    id="j_prof_done",
                    kind="profile",
                    status="completed",
                    progress=1.0,
                    params_json={"source_name": "missing_src"},
                ),
            ]
        )
        session.commit()

    r_404 = await client.get("/api/v1/profile", params={"source_name": "missing_src"})
    assert r_404.status_code == 404
    assert r_404.json()["code"] == "PROFILE_NOT_FOUND"
    assert "missing_src" in r_404.json()["detail"]

    with temp_project_store.get_sqlite_session() as session:
        session.add(
            Job(
                id="j_prof_run",
                kind="profile",
                status="running",
                progress=0.45,
                params_json={"source_name": "missing_src"},
            )
        )
        session.commit()

    r_prog = await client.get("/api/v1/profile", params={"source_name": "missing_src"})
    assert r_prog.status_code == 404
    assert r_prog.json()["code"] == "PROFILE_IN_PROGRESS"
    assert "status: running, progress: 45%" in r_prog.json()["detail"]


@pytest.mark.asyncio
async def test_profile_trigger_validation_cache_invalidation_and_schema_fields(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify POST /profile validation, sample_size/columns forwarding, cache invalidation, and all ProfileResponse fields."""
    con = temp_project_store.get_duckdb_connection()
    ts = datetime(2025, 3, 1, 12, 0, tzinfo=UTC)
    save_column_profile(
        con,
        "cfg_only",
        ColumnProfile(
            "name",
            "VARCHAR",
            10,
            2,
            20.0,
            8,
            "Alice",
            "Zed",
            4.5,
            [FrequencyItem(value="Alice", count=3, percentage=30.0)],
            [HistogramBucket(bucket_index=0, bucket_min=0.0, bucket_max=5.0, count=5, percentage=50.0)],
            JunkStats(detected_patterns=["all_caps"]),
            "",
            0.75,
            ts,
        ),
    )
    temp_project_store.write_config({**temp_project_store.read_config(), "sources": [{"name": "cfg_only"}]})

    r_miss = await client.get("/api/v1/profile", params={"source_name": "cfg_only"})
    assert r_miss.status_code == 200
    assert r_miss.headers.get("x-fuse-cache") == "MISS"
    body = r_miss.json()
    assert body["row_count"] == 10
    assert body["profiled_at"] == ts.isoformat()
    col0 = body["columns"][0]
    assert col0["column"] == "name"
    assert col0["dtype"] == "VARCHAR"
    assert col0["total_count"] == 10
    assert col0["null_count"] == 2
    assert col0["null_percentage"] == 20.0
    assert col0["distinct_count"] == 8
    assert col0["min_value"] == "Alice"
    assert col0["max_value"] == "Zed"
    assert col0["avg_string_length"] == 4.5
    assert col0["top_frequencies"] == [{"value": "Alice", "count": 3, "percentage": 30.0}]
    assert col0["histogram_buckets"] == [
        {"bucket_index": 0, "bucket_min": 0.0, "bucket_max": 5.0, "count": 5, "percentage": 50.0}
    ]
    assert col0["patterns"] == ["all_caps"]
    assert col0["confidence"] == 0.75
    assert col0["recommended_normalizations"] == get_recommended_normalizations("unknown")

    assert (await client.get("/api/v1/profile", params={"source_name": "cfg_only"})).headers.get(
        "x-fuse-cache"
    ) == "HIT"

    assert (await client.post("/api/v1/profile", json={"source_name": "bad!src"})).status_code == 400
    assert (
        await client.post("/api/v1/profile", json={"source_name": "cfg_only", "columns": ["   "]})
    ).status_code == 400

    with patch("fused_engine.api.routers.profile.submit_profile_job", return_value="job_p_opts") as mock_sub:
        r_trig = await client.post(
            "/api/v1/profile", params={"source_name": "cfg_only"}, json={"columns": ["name"], "sample_size": 50}
        )
        assert r_trig.status_code == 202
        assert r_trig.json() == {"job_id": "job_p_opts", "message": "Profiling job for 'cfg_only' queued"}
        assert mock_sub.call_args.args[1] == "cfg_only"
        assert mock_sub.call_args.kwargs == {"columns": ["name"], "sample_size": 50}

    assert (await client.get("/api/v1/profile", params={"source_name": "cfg_only"})).headers.get(
        "x-fuse-cache"
    ) == "MISS"

    con.execute("CREATE OR REPLACE VIEW src_view_only AS SELECT 1 AS __row, 'Bob' AS name")
    with patch("fused_engine.api.routers.profile.submit_profile_job", return_value="job_p_view") as mock_sub_v:
        r_view = await client.post("/api/v1/profile", json={"source_name": "view_only"})
        assert r_view.status_code == 202
        assert mock_sub_v.call_args.args[1] == "view_only"


@pytest.mark.asyncio
async def test_semantic_types_bare_fallback_multi_source_isolation_and_staleness(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify multi-source semantic_types do not leak bare keys, bare fallback works, and stage staleness/cache fire."""
    con = temp_project_store.get_duckdb_connection()
    save_column_profile(
        con,
        "src_a",
        ColumnProfile(
            "code", "VARCHAR", 5, 0, 0.0, 5, "1", "5", 1.0, [], [], JunkStats(), "unknown", 0.5, datetime.now(UTC)
        ),
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "src_a"}, {"name": "src_b"}], "semantic_types": {}}
    )
    temp_project_store.mark_stage_done("ingest")
    temp_project_store.mark_stage_done("normalize")
    assert (await client.get("/api/v1/profile", params={"source_name": "src_a"})).headers.get("x-fuse-cache") == "MISS"
    assert (await client.get("/api/v1/profile", params={"source_name": "src_a"})).headers.get("x-fuse-cache") == "HIT"

    r_bad_col = await client.put(
        "/api/v1/profile/semantic-types", json={"source_name": "src_a", "semantic_types": {"   ": "email"}}
    )
    assert r_bad_col.status_code == 400

    r_multi_a = await client.put(
        "/api/v1/profile/semantic-types", json={"source_name": "src_a", "semantic_types": {"code": "postal_code"}}
    )
    assert r_multi_a.status_code == 200
    assert r_multi_a.json() == {"status": "updated", "semantic_types": {"src_a.code": "postal_code"}}
    assert temp_project_store.get_stage_state()["normalize"]["status"] == "stale"
    assert temp_project_store.get_stage_state()["normalize"]["stale_reason"] == "Semantic types updated"
    assert (await client.get("/api/v1/profile", params={"source_name": "src_a"})).headers.get("x-fuse-cache") == "MISS"

    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "  "}], "semantic_types": {}}
    )
    r_blank_src = await client.put(
        "/api/v1/profile/semantic-types", json={"source_name": "default", "semantic_types": {"code": "email"}}
    )
    assert r_blank_src.status_code == 200
    assert r_blank_src.json()["semantic_types"] == {"code": "email"}

    r_bare = await client.get("/api/v1/profile", params={"source_name": "src_a"})
    assert r_bare.status_code == 200
    assert r_bare.json()["columns"][0]["suggested_semantic_type"] == "email"
    assert r_bare.json()["columns"][0]["recommended_normalizations"] == get_recommended_normalizations("email")


@pytest.mark.asyncio
async def test_profile_cache_ttl_and_include_profile_cache_fallback(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify 300s profile cache TTL, include_profile_cache fallback on POST/GET, and exact 'default' check."""
    now = [1000.0]
    monkeypatch.setattr("fused_engine.cache.time.monotonic", lambda: now[0])

    con = temp_project_store.get_duckdb_connection()
    save_column_profile(
        con,
        "cached_only",
        ColumnProfile(
            "name", "VARCHAR", 2, 0, 0.0, 2, "A", "B", 1.0, [], [], JunkStats(), "unknown", 0.5, datetime.now(UTC)
        ),
    )
    pq_path = temp_project_store.cache_dir / "profile_cached_only.parquet"
    pq_path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY profile_cached_only TO {sql_str(pq_path)} (FORMAT PARQUET)")
    temp_project_store.write_config({**temp_project_store.read_config(), "sources": []})

    r_post = await client.post("/api/v1/profile", json={"source_name": "default"})
    assert r_post.status_code == 404
    assert "cached_only" in r_post.json()["detail"]

    for missing in ("aaa_missing", "zzz_missing"):
        r_miss = await client.get("/api/v1/profile", params={"source_name": missing})
        assert r_miss.status_code == 404
        assert r_miss.json()["code"] == "PROFILE_NOT_FOUND"

    r_def = await client.get("/api/v1/profile")
    assert r_def.status_code == 200
    assert r_def.headers.get("x-fuse-cache") == "MISS"
    assert r_def.json()["source"] == "cached_only"

    now[0] = 1299.5
    assert (await client.get("/api/v1/profile")).headers.get("x-fuse-cache") == "HIT"

    now[0] = 1300.5
    assert (await client.get("/api/v1/profile")).headers.get("x-fuse-cache") == "MISS"


@pytest.mark.asyncio
async def test_profile_in_progress_filters_by_kind_and_source_name_and_progress(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify PROFILE_IN_PROGRESS matches only kind=='profile', exact source_name, and int(progress*100)."""
    with temp_project_store.get_sqlite_session() as session:
        session.add_all(
            [
                Job(
                    id="j_norm", kind="normalize", status="queued", progress=0.1, params_json={"source_name": "target"}
                ),
                Job(id="j_trn", kind="training", status="running", progress=0.2, params_json={"source_name": "target"}),
                Job(
                    id="j_lt", kind="profile", status="running", progress=0.3, params_json={"source_name": "aaa_other"}
                ),
            ]
        )
        session.commit()

    r_404 = await client.get("/api/v1/profile", params={"source_name": "target"})
    assert r_404.status_code == 404
    assert r_404.json()["code"] == "PROFILE_NOT_FOUND"

    with temp_project_store.get_sqlite_session() as session:
        session.add(
            Job(id="j_hit", kind="profile", status="running", progress=0.995, params_json={"source_name": "target"})
        )
        session.commit()

    r_prog = await client.get("/api/v1/profile", params={"source_name": "target"})
    assert r_prog.status_code == 404
    assert r_prog.json()["code"] == "PROFILE_IN_PROGRESS"
    assert "progress: 99%" in r_prog.json()["detail"]


@pytest.mark.asyncio
async def test_semantic_types_empty_sources_lexicographic_bounds_and_validation(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify empty sources[], <'default' source names, and >'default' invalid source validation."""
    temp_project_store.write_config({**temp_project_store.read_config(), "sources": [], "semantic_types": {}})
    r_def_empty = await client.put(
        "/api/v1/profile/semantic-types", json={"source_name": "default", "semantic_types": {"code": "email"}}
    )
    assert r_def_empty.status_code == 200
    assert r_def_empty.json()["semantic_types"] == {"code": "email"}

    temp_project_store.write_config({**temp_project_store.read_config(), "sources": [], "semantic_types": {}})
    r_custom_empty = await client.put(
        "/api/v1/profile/semantic-types", json={"source_name": "custom_src", "semantic_types": {"code": "email"}}
    )
    assert r_custom_empty.status_code == 200
    assert r_custom_empty.json()["semantic_types"] == {"custom_src.code": "email", "code": "email"}

    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "alpha"}, {"name": "beta"}], "semantic_types": {}}
    )
    r_alpha = await client.put(
        "/api/v1/profile/semantic-types", json={"source_name": "alpha", "semantic_types": {"code": "postal_code"}}
    )
    assert r_alpha.status_code == 200
    assert r_alpha.json()["semantic_types"] == {"alpha.code": "postal_code"}

    r_bad_high = await client.put(
        "/api/v1/profile/semantic-types", json={"source_name": "zzz!bad", "semantic_types": {"code": "email"}}
    )
    assert r_bad_high.status_code == 400
