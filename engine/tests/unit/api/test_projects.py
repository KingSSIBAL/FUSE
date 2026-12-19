"""Unit tests for Projects router endpoints and guards (/api/v1/projects/*, /tables/*, /grid/*, /queries/*)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch

import pytest

from fused_engine.api.deps import get_optional_store, set_active_store
from fused_engine.api.routers.projects import get_project_config, update_project_settings
from fused_engine.schemas import ProjectSettings
from fused_engine.storage.models import Job
from fused_engine.storage.store import ProjectLockError, ProjectStore

if TYPE_CHECKING:
    from httpx import AsyncClient


@pytest.mark.asyncio
async def test_relative_project_path_traversal_rejected_by_endpoints(
    client: AsyncClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify relative project paths cannot escape the managed projects directory via create or open endpoints."""
    monkeypatch.setenv("FUSED_DATA_DIR", str(tmp_path))
    for bad_path in (
        "../outside",
        "projects/../WebView2Data",
        "projects/..",
        "projects",
        ".",
        "C:relative",
        r"\\evil-smb\share\proj",
        r"\\.\C:\proj",
        "a" * 35_000,
    ):
        r_create = await client.post("/api/v1/projects/create", json={"name": "Bad", "path": bad_path})
        assert r_create.status_code == 400, (bad_path, r_create.text)
        assert r_create.json()["code"] == "INVALID_PROJECT_PATH"
        r_open = await client.post("/api/v1/projects/open", json={"path": bad_path})
        assert r_open.status_code == 400, (bad_path, r_open.text)
        assert r_open.json()["code"] == "INVALID_PROJECT_PATH"


@pytest.mark.asyncio
async def test_febrl3_split_in_memory_temp_dir_does_not_crash(client: AsyncClient, tmp_path: Path) -> None:
    """Verify loading febrl3 preset when store is in-memory uses tempfile.gettempdir() avoiding WinError 123."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    store = ProjectStore(":memory:", in_memory=True)
    store.initialize_layout("In-Memory Preset Test")
    set_active_store(store)
    try:
        assert store.in_memory is True
        assert store.temp_dir.as_posix() == ":memory:"

        dummy_febrl3 = tmp_path / "febrl3.parquet"
        table = pa.Table.from_pydict({"unique_id": ["u1", "u2"], "name": ["A", "B"]})
        pq.write_table(table, dummy_febrl3)

        mock_pipe = MagicMock()
        mock_pipe.ingest_source.side_effect = lambda source_name, file_path, unique_id_col: MagicMock(
            source_name=source_name, row_count=1
        )

        with (
            patch("fused_engine.api.routers.projects_query.resolve_resources_dir", return_value=tmp_path),
            patch("fused_engine.ingest.IngestPipeline", return_value=mock_pipe),
            patch("fused_engine.profile.submit_profile_job", return_value="mock_job_febrl3"),
        ):
            resp = await client.post("/api/v1/projects/datasets/febrl3_link_and_dedupe/load")
            assert resp.status_code == 200
            data = resp.json()
            assert data["sources"] == ["febrl3_a", "febrl3_b"]
            assert data["row_count"] == 2
    finally:
        set_active_store(None)
        store.close()


@pytest.mark.asyncio
async def test_preset_load_preserves_open_store_on_error_invalidates_cache_and_commented_explain(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify preset load validates before closing open store, invalidates cache, and commented EXPLAIN succeeds."""
    bad_file = tmp_path / "not_a_dir.txt"
    bad_file.write_text("x", encoding="utf-8")

    r_file = await client.post(
        "/api/v1/projects/datasets/fake_1000/load",
        params={"create_or_switch": "true"},
        json={"create_or_switch": True, "path": str(bad_file)},
    )
    assert r_file.status_code == 400
    assert r_file.json()["code"] == "INVALID_PROJECT_PATH"
    assert get_optional_store() is temp_project_store

    locked_dir = tmp_path / "locked_preset"
    locked_dir.mkdir()
    with patch(
        "fused_engine.api.routers.projects_crud.ProjectStore.open_project", side_effect=ProjectLockError("locked")
    ):
        r_lock = await client.post(
            "/api/v1/projects/datasets/fake_1000/load",
            params={"create_or_switch": "true"},
            json={"create_or_switch": True, "path": str(locked_dir)},
        )
    assert r_lock.status_code == 409
    assert r_lock.json()["code"] == "PROJECT_LOCKED"
    assert get_optional_store() is temp_project_store

    new_dir = tmp_path / "activated_proj"
    r_act = await client.post("/api/v1/projects/create", json={"path": str(new_dir), "name": "Activated Proj"})
    assert r_act.status_code == 200
    assert (
        await client.post("/api/v1/projects", json={"path": str(tmp_path / "dead_alias"), "name": "Dead"})
    ).status_code in (404, 405)
    reopened_store: ProjectStore | None = None
    try:
        active_store = get_optional_store()
        assert active_store is not None
        assert active_store.read_config()["name"] == "Activated Proj"
        assert temp_project_store.is_closed is True
    finally:
        if (cur := get_optional_store()) is not None and cur is not temp_project_store:
            cur.close()
        reopened_store = ProjectStore.open_project(temp_project_store.project_dir)
        set_active_store(reopened_store)

    try:
        with (
            patch("fused_engine.api.routers.projects_query.invalidate_cache_sync") as mock_inv,
            patch("fused_engine.profile.submit_profile_job", return_value="job_prof_preset") as mock_prof,
        ):
            r_load = await client.post("/api/v1/projects/datasets/fake_1000/load")
            assert r_load.status_code == 200
            mock_inv.assert_called()
            mock_prof.assert_called_once()

        for sql_stmt in ("-- leading comment\nEXPLAIN SELECT 1 AS x", "/* block */ EXPLAIN SELECT 1 AS x"):
            r_q = await client.post("/api/v1/queries/execute", json={"sql": sql_stmt})
            assert r_q.status_code == 200
    finally:
        if reopened_store is not None:
            reopened_store.close()
        set_active_store(None)


def test_update_project_settings_normalizes_and_maps_link_mode(temp_project_store: ProjectStore) -> None:
    """Verify update_project_settings strips whitespace and maps link_dedupe -> link_and_dedupe."""
    for raw, expected in (
        (" link_only ", "link_only"),
        ("link_dedupe", "link_and_dedupe"),
        ("dedupe_only", "dedupe_only"),
    ):
        update_project_settings(ProjectSettings(link_mode=raw), store=temp_project_store)
        assert temp_project_store.read_config()["link_mode"] == expected


def test_projects_seed_zero_preserved_in_settings_and_config(temp_project_store: ProjectStore) -> None:
    """Verify seed=0 is preserved (not overwritten to 42) in update_project_settings and get_project_config."""
    cfg = temp_project_store.read_config()
    cfg["seed"] = 0
    temp_project_store.write_config(cfg)
    assert get_project_config(store=temp_project_store).seed == 0

    update_project_settings(ProjectSettings(seed=0), store=temp_project_store)
    assert temp_project_store.read_config()["seed"] == 0
    assert get_project_config(store=temp_project_store).seed == 0


@pytest.mark.asyncio
async def test_preset_load_rejects_whitespace_path_without_cwd_write(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify whitespace-only body.path is rejected with 400 INVALID_PROJECT_PATH without writing project files to CWD."""
    cwd_probe = tmp_path / "cwd_probe"
    cwd_probe.mkdir()
    monkeypatch.chdir(cwd_probe)

    for blank in ("   ", "\t\n"):
        for create_or_switch in (False, True):
            r = await client.post(
                "/api/v1/projects/datasets/fake_1000/load",
                params={"create_or_switch": str(create_or_switch).lower()},
                json={"create_or_switch": create_or_switch, "path": blank},
            )
            assert r.status_code == 400
            assert r.json()["code"] == "INVALID_PROJECT_PATH"
            assert get_optional_store() is temp_project_store

    assert not any(cwd_probe.iterdir())


@pytest.mark.asyncio
async def test_update_project_settings_governor_overrides_and_charts_cache_invalidation(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify PUT /api/v1/projects/settings sets/clears governor overrides and invalidates charts cache."""
    cases: list[tuple[dict[str, Any], int | None, int | None, dict[str, Any]]] = [
        (
            {"governor_memory_limit_mb": 1024, "governor_threads": 4},
            1024 * 1024 * 1024,
            4,
            {"governor_memory_limit_mb": 1024, "governor_threads": 4},
        ),
        (
            {"link_mode": "link_only"},
            1024 * 1024 * 1024,
            4,
            {"governor_memory_limit_mb": 1024, "governor_threads": 4, "link_mode": "link_only"},
        ),
        ({"governor_memory_limit_mb": None}, None, 4, {"governor_threads": 4}),
        ({"governor_threads": None}, None, None, {}),
    ]
    for payload, exp_mem_bytes, exp_threads, exp_cfg in cases:
        r_put = await client.put("/api/v1/projects/settings", json=payload)
        assert r_put.status_code == 200
        assert temp_project_store.governor.override_mem_limit == exp_mem_bytes
        assert temp_project_store.governor.override_threads == exp_threads
        cfg = temp_project_store.read_config()
        for k in ("governor_memory_limit_mb", "governor_threads"):
            if k in exp_cfg:
                assert cfg[k] == exp_cfg[k]
                assert r_put.json()[k] == exp_cfg[k]
            else:
                assert k not in cfg
                assert r_put.json()[k] is None
        if "link_mode" in exp_cfg:
            assert cfg["link_mode"] == exp_cfg["link_mode"]


def test_null_config_lists_in_normalize_outputs_projects_and_review(temp_project_store: ProjectStore) -> None:
    """Verify null config list keys do not trigger TypeError/ValidationError."""
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "macros": None, "comparisons": None, "blocking": None, "sources": None}
    )
    cfg_pydantic = get_project_config(store=temp_project_store)
    assert cfg_pydantic.macros == []
    assert cfg_pydantic.comparisons == []
    assert cfg_pydantic.blocking == []
    assert cfg_pydantic.sources == []


def test_get_project_config_and_update_settings_tolerate_null_yaml_fields(temp_project_store: ProjectStore) -> None:
    """Verify get_project_config and update_project_settings coalesce null project.yaml fields into defaults."""
    temp_project_store.write_config(
        {
            "name": None,
            "description": None,
            "link_mode": None,
            "default_reviewer": None,
            "seed": None,
            "sources": None,
            "blocking": None,
            "comparisons": None,
            "macros": None,
            "libraries": None,
            "semantic_types": None,
            "governor_memory_limit_mb": None,
            "governor_threads": None,
        }
    )

    cfg = get_project_config(store=temp_project_store)
    assert cfg.name == "Active Project"
    assert cfg.description == ""
    assert cfg.link_mode == "dedupe"
    assert cfg.default_reviewer == "reviewer"
    assert cfg.seed == 42
    assert cfg.sources == []
    assert cfg.blocking == []
    assert cfg.comparisons == []
    assert cfg.macros == []
    assert cfg.libraries == []
    assert cfg.semantic_types == {}

    updated = update_project_settings(ProjectSettings(seed=7), store=temp_project_store)
    assert updated.name == "Active Project"
    assert updated.description == ""
    assert updated.link_mode == "dedupe"
    assert updated.default_reviewer == "reviewer"
    assert updated.seed == 7


@pytest.mark.asyncio
async def test_null_sources_profile_null_name_force_switch_drain_and_preset_invalidation(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify null sources in POST /profile, null name coalescing, undrained force-switch 409, and preset downstream invalidation."""
    temp_project_store.write_config({**temp_project_store.read_config(), "sources": None, "name": None})

    r_prof_404 = await client.post("/api/v1/profile", json={"source_name": "missing_src"})
    assert r_prof_404.status_code == 404
    assert r_prof_404.json()["code"] == "SOURCE_NOT_FOUND"

    temp_project_store.get_duckdb_connection().execute("CREATE OR REPLACE VIEW src_default AS SELECT 1 AS unique_id")
    with patch("fused_engine.api.routers.profile.submit_profile_job", return_value="job_null_src"):
        r_prof_202 = await client.post("/api/v1/profile", json={"source_name": "default"})
    assert r_prof_202.status_code == 202
    assert r_prof_202.json()["job_id"] == "job_null_src"

    assert (await client.get("/api/v1/projects")).json()[0]["name"] == "Active Project"
    assert (await client.get("/api/v1/projects/current")).status_code == 404
    assert (await client.get("/api/v1/projects/status")).json()["project_name"] == "Active Project"

    with temp_project_store.get_sqlite_session() as sess:
        sess.add(Job(id="j_undrained", kind="score_full", status="running"))
        sess.commit()
    with (
        patch("fused_engine.api.routers.projects_crud.job_manager.cancel_job") as mock_cancel,
        patch("fused_engine.api.routers.projects_crud.job_manager.cancel_store_jobs", return_value=False) as mock_drain,
        patch.object(temp_project_store, "close", side_effect=AssertionError("must not close undrained store")),
    ):
        r_preset1 = await client.post("/api/v1/projects/datasets/fake_1000/load", params={"create_or_switch": "true"})
        assert r_preset1.status_code == 409
        assert r_preset1.json()["code"] == "ACTIVE_JOB_RUNNING"

        r_preset2 = await client.post(
            "/api/v1/projects/datasets/historical_50k/load", params={"create_or_switch": "true"}
        )
        assert r_preset2.status_code == 409
        assert r_preset2.json()["code"] == "ACTIVE_JOB_RUNNING"
    assert mock_drain.call_count == 2
    mock_cancel.assert_called_with("j_undrained")
    assert get_optional_store() is temp_project_store
    with temp_project_store.get_sqlite_session() as sess:
        if (job_row := sess.get(Job, "j_undrained")) is not None:
            job_row.status = "cancelled"
            sess.commit()


@pytest.mark.asyncio
async def test_execute_query_with_trailing_line_comment(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify POST /api/v1/queries/execute handles comments, EXPLAIN ANALYZE, and blocks SELECT INTO / escape-string injection."""
    r_comment = await client.post(
        "/api/v1/queries/execute", json={"sql": "SELECT 1 AS num -- trailing line comment without newline"}
    )
    assert r_comment.status_code == 200, r_comment.text
    assert r_comment.json()["rows"] == [{"num": 1}]

    r_explain = await client.post("/api/v1/queries/execute", json={"sql": "EXPLAIN ANALYZE SELECT 1 AS num"})
    assert r_explain.status_code == 200, r_explain.text
    assert len(r_explain.json()["rows"]) > 0

    r_into = await client.post("/api/v1/queries/execute", json={"sql": "EXPLAIN ANALYZE SELECT 1 AS a INTO pwned_into"})
    assert r_into.status_code == 403, r_into.text

    escape_sql = r"SELECT E'\\' AS a, ') AS _q; CREATE TABLE pwned_exec (x INT); --' AS b"
    r_escape = await client.post("/api/v1/queries/execute", json={"sql": escape_sql})
    assert r_escape.status_code == 200, r_escape.text
    assert r_escape.json()["rows"] == [{"a": "\\", "b": ") AS _q; CREATE TABLE pwned_exec (x INT); --"}]
    con = temp_project_store.get_duckdb_connection()
    assert (
        con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name IN ('pwned_exec', 'pwned_into')"
        ).fetchall()
        == []
    )


@pytest.mark.asyncio
async def test_grid_query_filter_offset_cap_and_sqlite_fallback(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify POST /api/v1/grid/query filtering, SORTED_OFFSET_CAP_EXCEEDED, invalid filter_col, and SQLite table fallback."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE grid_items (id INT, label VARCHAR); INSERT INTO grid_items VALUES (1, 'Alpha Item'), (2, 'Beta Row'), (3, 'alpha second')"
    )

    r_duck = await client.post(
        "/api/v1/grid/query",
        json={
            "table_name": "grid_items",
            "filter_col": "label",
            "filter_val": "ALPHA",
            "sort_col": "id",
            "sort_dir": "desc",
            "limit": 10,
            "offset": 0,
        },
    )
    assert r_duck.status_code == 200
    assert r_duck.json()["total_rows"] == 2
    assert r_duck.json()["rows"] == [{"id": 3, "label": "alpha second"}, {"id": 1, "label": "Alpha Item"}]

    r_bad_col = await client.post(
        "/api/v1/grid/query", json={"table_name": "grid_items", "filter_col": "no_such_col", "filter_val": "x"}
    )
    assert r_bad_col.status_code == 400

    r_cap = await client.post(
        "/api/v1/grid/query", json={"table_name": "grid_items", "sort_col": "id", "offset": 10_001}
    )
    assert r_cap.status_code == 400
    assert r_cap.json()["code"] == "SORTED_OFFSET_CAP_EXCEEDED"

    with temp_project_store.get_sqlite_session() as sess:
        sess.add_all(
            [
                Job(id="j_1", kind="profile", status="done"),
                Job(id="j_2", kind="train", status="failed"),
                Job(id="j_3", kind="profile", status="queued"),
            ]
        )
        sess.commit()

    r_schema = await client.get("/api/v1/tables/jobs/schema")
    assert r_schema.status_code == 200
    assert r_schema.json()["backend"] == "sqlite"
    assert any(c["name"] == "id" and c["primary_key"] for c in r_schema.json()["columns"])

    assert (await client.get("/api/v1/tables/jobs/stats")).status_code == 404
    assert (await client.get("/api/v1/tables/jobs")).status_code == 404
    assert (await client.get("/api/v1/tables/jobs/preview")).status_code == 404

    r_sql = await client.post(
        "/api/v1/grid/query",
        json={
            "table_name": "jobs",
            "filter_col": "kind",
            "filter_val": "PROF",
            "sort_col": "id",
            "sort_dir": "asc",
            "limit": 1,
            "offset": 1,
        },
    )
    assert r_sql.status_code == 200
    assert r_sql.json()["total_rows"] == 2
    assert [row["id"] for row in r_sql.json()["rows"]] == ["j_3"]


@pytest.mark.asyncio
async def test_relative_project_path_recent_projects_metadata_and_sql_403(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify FUSED_DATA_DIR relative path resolution, recent_projects.json metadata + stale normalize, and 403 SQL_READ_ONLY_VIOLATION."""
    import shutil

    from fused_engine.storage.models import Label, LabelSet, ModelVersion

    data_dir, cwd_dir = tmp_path / "fuse_appdata", tmp_path / "readonly_stage_cwd"
    cwd_dir.mkdir()
    monkeypatch.setenv("FUSED_DATA_DIR", str(data_dir))
    monkeypatch.chdir(cwd_dir)

    r_mut_sql = await client.post("/api/v1/queries/execute", json={"sql": "DROP TABLE jobs"})
    assert r_mut_sql.status_code == 403
    assert r_mut_sql.json()["code"] == "SQL_READ_ONLY_VIOLATION"

    r_rel = await client.post(
        "/api/v1/projects/create",
        json={"name": "Rel Customer Proj", "path": "projects/rel_customer_proj", "description": "desc"},
    )
    expected_proj_dir = (data_dir / "projects" / "rel_customer_proj").resolve()
    assert r_rel.status_code == 200
    assert r_rel.json()["path"] == str(expected_proj_dir)
    assert expected_proj_dir.is_dir()
    assert not any(cwd_dir.iterdir())

    active = get_optional_store()
    assert active is not None
    active.write_config(
        {
            **active.read_config(),
            "link_mode": "link_only",
            "sources": [{"name": "s1", "row_count": 42, "columns": ["id", "name"]}],
        }
    )
    active.mark_stage_done("ingest")
    active.mark_stage_done("normalize")
    with active.get_sqlite_session() as sess:
        sess.add_all(
            [
                LabelSet(id="ls1", name="Human", kind="human"),
                ModelVersion(version="v1", kind="em", applied=True, settings_json={"link_type": "link_only"}),
            ]
        )
        sess.flush()
        sess.add(
            Label(
                id="lb1",
                label_set_id="ls1",
                uid_l="1",
                src_l="s1",
                uid_r="2",
                src_r="s1",
                clerical_match_score=1.0,
                reviewer="ana",
                queue_source="manual",
            )
        )
        sess.commit()

    st_open = (await client.get("/api/v1/projects/status")).json()
    assert (
        st_open["labels_count"],
        st_open["total_rows"],
        st_open["is_normalized"],
        st_open["active_model_version"],
        st_open["is_model_applied"],
    ) == (1, 42, True, "v1", True)

    active.invalidate_downstream_stages("ingest", reason="Macros edited")
    assert (await client.get("/api/v1/projects/status")).json()["is_normalized"] is False
    assert (await client.post("/api/v1/projects/close")).status_code == 200

    recents = (await client.get("/api/v1/projects")).json()
    assert len(recents) == 1
    card = recents[0]
    assert (
        card["path"],
        card["link_mode"],
        card["row_count"],
        card["label_count"],
        card["has_sources"],
        card["is_normalized"],
        card["active_model_version"],
    ) == (str(expected_proj_dir), "link_only", 42, 1, True, False, "v1")
    assert card["updated_at"] is not None

    assert (await client.post("/api/v1/projects/open", json={"path": "  "})).status_code == 422
    assert (
        await client.post("/api/v1/projects/open", json={"path": str(tmp_path / "missing_sqlite_dir")})
    ).status_code == 404
    reopened = await client.post("/api/v1/projects/open", json={"path": "projects/rel_customer_proj"})
    assert reopened.status_code == 200
    assert reopened.json()["path"] == str(expected_proj_dir)
    assert (await client.post("/api/v1/projects/close")).status_code == 200

    shutil.rmtree(expected_proj_dir)
    assert (await client.get("/api/v1/projects")).json() == []
    set_active_store(temp_project_store)


@pytest.mark.asyncio
async def test_preset_load_active_job_guard_and_default_dir_reuse(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify datasets/{id}/load checks active jobs before creating custom folders and reuses default preset dir without hex leaks."""
    data_dir = tmp_path / "fuse_preset_appdata"
    monkeypatch.setenv("FUSED_DATA_DIR", str(data_dir))
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(Job(id="j_busy_custom", kind="score_full", status="running"))
        sess.commit()
    custom_preset_target = tmp_path / "custom_preset_clean"
    with (
        patch("fused_engine.api.routers.projects_crud.job_manager.cancel_job"),
        patch("fused_engine.api.routers.projects_crud.job_manager.cancel_store_jobs", return_value=False),
    ):
        r_busy = await client.post(
            "/api/v1/projects/datasets/fake_1000/load",
            params={"create_or_switch": "true"},
            json={"create_or_switch": True, "path": str(custom_preset_target)},
        )
    assert r_busy.status_code == 409
    assert not custom_preset_target.exists()
    with temp_project_store.get_sqlite_session() as sess:
        if (jb := sess.get(Job, "j_busy_custom")) is not None:
            jb.status = "cancelled"
            sess.commit()

    with patch("fused_engine.profile.submit_profile_job", return_value="jp1"):
        r_p1 = await client.post("/api/v1/projects/datasets/fake_1000/load", params={"create_or_switch": "true"})
        r_p2 = await client.post("/api/v1/projects/datasets/fake_1000/load", params={"create_or_switch": "true"})
    assert (r_p1.status_code, r_p2.status_code) == (200, 200)
    assert r_p1.json()["path"] == r_p2.json()["path"]
    assert len(list((data_dir / "presets").glob("preset_fake_1000*"))) == 1
    if (opened_preset := get_optional_store()) is not None and opened_preset is not temp_project_store:
        opened_preset.close()
    set_active_store(temp_project_store)


@pytest.mark.asyncio
async def test_update_project_settings_seed_staleness_caches_and_corrupt_yaml_seed(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify seed changes mark training..export stale, invalidate charts+profile caches, and tolerate corrupt/out-of-range YAML seeds."""
    from fused_engine.cache import cache, invalidate_cache_sync

    all_stages = (
        "ingest",
        "normalize",
        "blocking",
        "comparisons",
        "training",
        "predict",
        "review",
        "dashboard",
        "outputs",
        "export",
    )
    for stage in all_stages:
        temp_project_store.mark_stage_done(stage)  # type: ignore[arg-type]

    counts = {"charts": 0, "profile": 0}

    @cache(namespace="charts")
    def _cached_chart() -> int:
        counts["charts"] += 1
        return counts["charts"]

    @cache(namespace="profile")
    def _cached_profile() -> int:
        counts["profile"] += 1
        return counts["profile"]

    invalidate_cache_sync()
    assert _cached_chart() == 1
    assert _cached_profile() == 1

    r_same = await client.put("/api/v1/projects/settings", json={"seed": 42})
    assert r_same.status_code == 200
    assert r_same.json()["seed"] == 42
    assert _cached_chart() == 2
    assert _cached_profile() == 1
    assert all(temp_project_store.get_stage_state()[s]["status"] == "done" for s in all_stages)

    r_changed = await client.put("/api/v1/projects/settings", json={"seed": 777})
    assert r_changed.status_code == 200
    assert r_changed.json()["seed"] == 777
    assert temp_project_store.read_config()["seed"] == 777
    assert _cached_chart() == 3
    assert _cached_profile() == 2

    st_after = temp_project_store.get_stage_state()
    for upstream in ("ingest", "normalize", "blocking", "comparisons"):
        assert st_after[upstream]["status"] == "done"
    for downstream in ("training", "predict", "review", "dashboard", "outputs", "export"):
        assert st_after[downstream]["status"] == "stale"
        assert st_after[downstream]["stale_reason"] == "Random seed changed to 777"

    temp_project_store.write_config({**temp_project_store.read_config(), "seed": "not-an-int"})
    r_corrupt = await client.put("/api/v1/projects/settings", json={"name": "Recovered Name"})
    assert r_corrupt.status_code == 200
    assert r_corrupt.json()["seed"] == 42

    temp_project_store.write_config({**temp_project_store.read_config(), "seed": -50})
    r_neg = await client.put("/api/v1/projects/settings", json={"name": "Normalized Negative"})
    assert r_neg.status_code == 200
    assert r_neg.json()["seed"] == 50
    assert (await client.get("/api/v1/projects/config")).json()["seed"] == 50

    temp_project_store.write_config({**temp_project_store.read_config(), "seed": 3_000_000_000})
    assert (await client.get("/api/v1/projects/config")).json()["seed"] == 2_147_483_647

    temp_project_store.write_config({**temp_project_store.read_config(), "seed": float("inf")})
    assert (await client.get("/api/v1/projects/config")).json()["seed"] == 42

    temp_project_store.write_config({**temp_project_store.read_config(), "seed": True})
    assert (await client.get("/api/v1/projects/config")).json()["seed"] == 42


@pytest.mark.asyncio
async def test_closed_project_summary_prefers_sqlite_over_stale_yaml(
    client: AsyncClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify GET /api/v1/projects reads closed project metadata from SQLite meta.draft_config_json and only falls back to legacy project.yaml when empty."""
    from fused_engine.storage.models import Meta

    monkeypatch.setenv("FUSED_DATA_DIR", str(tmp_path / "data"))
    proj_dir = tmp_path / "closed_authority"
    r_create = await client.post("/api/v1/projects/create", json={"name": "SQLite Canonical", "path": str(proj_dir)})
    assert r_create.status_code == 200
    assert (await client.put("/api/v1/projects/settings", json={"link_mode": "link_only"})).status_code == 200
    assert (await client.post("/api/v1/projects/close")).status_code == 200
    (proj_dir / "project.yaml").write_text("name: Stale YAML\nlink_mode: dedupe_only\n", encoding="utf-8")

    items = (await client.get("/api/v1/projects")).json()
    match = next(x for x in items if x["path"] == str(proj_dir.resolve()))
    assert match["name"] == "SQLite Canonical"
    assert match["link_mode"] == "link_only"

    with ProjectStore.open_project(proj_dir) as st, st.get_sqlite_session() as sess:
        meta = sess.get(Meta, 1)
        assert meta is not None
        meta.draft_config_json = {}
        sess.add(meta)

    legacy_items = (await client.get("/api/v1/projects")).json()
    legacy_match = next(x for x in legacy_items if x["path"] == str(proj_dir.resolve()))
    assert legacy_match["name"] == "Stale YAML"
    assert legacy_match["link_mode"] == "dedupe_only"


@pytest.mark.asyncio
async def test_closed_project_summary_handles_hash_and_percent_in_path(
    client: AsyncClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify GET /api/v1/projects opens read-only SQLite via file URI when folder name contains # and %."""
    monkeypatch.setenv("FUSED_DATA_DIR", str(tmp_path / "data_special"))
    proj_dir = tmp_path / "Proj #1 %20"
    assert (
        await client.post("/api/v1/projects/create", json={"name": "Hash Percent Canonical", "path": str(proj_dir)})
    ).status_code == 200
    assert (await client.put("/api/v1/projects/settings", json={"link_mode": "link_only"})).status_code == 200
    assert (await client.post("/api/v1/projects/close")).status_code == 200
    (proj_dir / "project.yaml").write_text("name: Stale Fallback\nlink_mode: dedupe_only\n", encoding="utf-8")

    items = (await client.get("/api/v1/projects")).json()
    match = next(x for x in items if x["path"] == str(proj_dir.resolve()))
    assert match["name"] == "Hash Percent Canonical"
    assert match["link_mode"] == "link_only"


@pytest.mark.asyncio
async def test_project_win_drive_in_memory_close_and_parquet_dir_guards(
    client: AsyncClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify T1-02 lowercase drive root via public endpoints, PA1-A1-01 in-memory close, P2-A1-01 .is_file() parquet guards, and PA4-A1-01 status bytes."""
    import os
    from pathlib import PosixPath

    import pyarrow as pa
    import pyarrow.parquet as pq

    with monkeypatch.context() as mp:
        if os.name != "nt":
            mp.setattr("fused_engine.api.routers.projects_crud.Path", PosixPath)
            mp.setattr("fused_engine.sqlutil.paths.Path", PosixPath)
        mp.setattr(os, "name", "nt")
        mp.setattr(os.path, "realpath", lambda p: r"\\evil\share\proj" if "sym" in str(p) else str(p))
        mp.setattr(os.path, "normpath", lambda p: str(p))
        r_ok_drive = await client.post("/api/v1/projects/open", json={"path": r"c:\Users\alice\missing_proj"})
        assert r_ok_drive.status_code == 404
        r_sym_unc = await client.post(
            "/api/v1/projects/create", json={"name": "SymUnc", "path": r"c:\Users\alice\sym_proj"}
        )
        assert r_sym_unc.status_code == 400
        assert "local drive root" in r_sym_unc.json()["detail"]

    mem_store = ProjectStore(":memory:", in_memory=True)
    mem_store.initialize_layout("Transient Mem")
    closed_calls: list[bool] = []
    orig_close = mem_store.close

    def _track_close() -> None:
        closed_calls.append(True)
        orig_close()

    monkeypatch.setattr(mem_store, "close", _track_close)
    set_active_store(mem_store)
    try:
        proj_dir = tmp_path / "disk_proj_guards"
        r_cr = await client.post(
            "/api/v1/projects/create", json={"name": "DiskGuards", "path": str(proj_dir), "description": "desc1"}
        )
        assert r_cr.status_code == 200
        assert closed_calls == [True]
        assert (r_cr.json()["has_clusters"], r_cr.json()["is_profiled"]) == (False, False)

        (proj_dir / "cache" / "clusters.parquet").mkdir(parents=True, exist_ok=True)
        (proj_dir / "cache" / "profile_s1.parquet").mkdir(parents=True, exist_ok=True)
        st_dir = (await client.get("/api/v1/projects/status")).json()
        cur_proj = next(
            x for x in (await client.get("/api/v1/projects")).json() if x["path"] == str(proj_dir.resolve())
        )
        assert (cur_proj["has_clusters"], cur_proj["is_profiled"], st_dir["duckdb_size_bytes"]) == (False, False, 0)

        real_pq = proj_dir / "pairs" / "scored" / "part0.parquet"
        real_pq.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"x": [1, 2, 3]}), real_pq)
        assert (await client.get("/api/v1/projects/status")).json()["duckdb_size_bytes"] == real_pq.stat().st_size
        assert (await client.post("/api/v1/projects/close")).status_code == 200
    finally:
        if (rem := get_optional_store()) is not None:
            set_active_store(None)
            rem.close()
        orig_close()


@pytest.mark.asyncio
async def test_preset_reload_lock_release_orphan_cleanup_and_store_switch(
    client: AsyncClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify P5-A1-01 orphan regex, active-preset lock release on reload, and load_project_dataset store-switch conditions via HTTP."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    data_dir, res_dir = tmp_path / "preset_data", tmp_path / "res_bundle"
    presets_dir = data_dir / "presets"
    orphan_hex = presets_dir / "preset_febrl3_a1b2c3"
    keep_sibling = presets_dir / "preset_febrl3_link_and_dedupe"
    orphan_hex.mkdir(parents=True)
    keep_sibling.mkdir(parents=True)
    res_dir.mkdir(parents=True)
    for fname in ("febrl3.parquet", "fake_1000.parquet"):
        pq.write_table(
            pa.table({"unique_id": ["u1", "u2"], "given_name": ["Ada", "Bob"], "cluster": ["c1", "c2"]}),
            res_dir / fname,
        )

    monkeypatch.setenv("FUSED_DATA_DIR", str(data_dir))
    set_active_store(None)
    try:
        with (
            patch("fused_engine.api.routers.projects_query.resolve_resources_dir", return_value=res_dir),
            patch("fused_engine.profile.submit_profile_job", return_value="jp_febrl3"),
        ):
            r1 = await client.post("/api/v1/projects/datasets/febrl3/load", params={"create_or_switch": "true"})
            assert r1.status_code == 200
            assert not orphan_hex.exists()
            assert keep_sibling.exists()
            first_store = get_optional_store()
            assert first_store is not None
            first_closed: list[bool] = []
            orig_first_close = first_store.close

            def _close_first() -> None:
                first_closed.append(True)
                orig_first_close()

            monkeypatch.setattr(first_store, "close", _close_first)

            r2 = await client.post("/api/v1/projects/datasets/febrl3/load", params={"create_or_switch": "true"})
            assert r2.status_code == 200
            assert first_closed == [True]
            assert r1.json()["path"] == r2.json()["path"]

            active_preset = get_optional_store()
            r_in_place = await client.post("/api/v1/projects/datasets/fake_1000/load", json={"create_or_switch": False})
            assert r_in_place.status_code == 200
            assert get_optional_store() is active_preset

            custom_dir = tmp_path / "custom_ds_dir"
            r_custom = await client.post(
                "/api/v1/projects/datasets/fake_1000/load", json={"create_or_switch": False, "path": str(custom_dir)}
            )
            assert r_custom.status_code == 200
            assert r_custom.json()["path"] == str(custom_dir.resolve())
            assert (
                await client.post("/api/v1/projects/datasets/fake_1000/load", json={"path": str(custom_dir)})
            ).status_code == 409
            assert (await client.post("/api/v1/projects/datasets/no_such_dataset/load")).status_code == 404
    finally:
        if (cur := get_optional_store()) is not None:
            set_active_store(None)
            cur.close()


@pytest.mark.asyncio
async def test_in_memory_flags_and_query_timeout_watchdog(client: AsyncClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify closed status, in-memory DuckDB artifact flags, elapsed-ms math, cursor closed guard, and real/boundary query timeouts via HTTP."""
    import time
    from types import SimpleNamespace

    set_active_store(None)
    assert (await client.get("/api/v1/projects/status")).json()["is_open"] is False

    mem = ProjectStore(":memory:", in_memory=True)
    mem.initialize_layout("MemFlags")
    mem.get_duckdb_connection().execute(
        "CREATE TABLE src_m (id INT); CREATE TABLE profile_m (c VARCHAR); CREATE TABLE scored_pairs (l INT); CREATE TABLE clusters (c VARCHAR)"
    )
    orig_get_cur = mem.get_duckdb_cursor
    interrupt_after_close: list[bool] = []

    class _TrackedCursor:
        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self.closed = False

        def interrupt(self) -> None:
            if self.closed:
                interrupt_after_close.append(True)
                return
            self._inner.interrupt()

        def close(self) -> None:
            self.closed = True
            self._inner.close()

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    import fused_engine.api.routers.projects_query as pq_router

    orig_open_console = pq_router._open_readonly_console_connection
    monkeypatch.setattr(mem, "get_duckdb_cursor", lambda: _TrackedCursor(orig_get_cur()))
    monkeypatch.setattr(pq_router, "_open_readonly_console_connection", lambda s: _TrackedCursor(orig_open_console(s)))
    set_active_store(mem)
    try:
        st = (await client.get("/api/v1/projects/status")).json()
        assert (st["has_sources"], st["is_profiled"], st["has_predictions"], st["has_clusters"]) == (
            True,
            True,
            True,
            True,
        )
        assert (await client.get("/api/v1/projects/stages")).status_code == 200

        with monkeypatch.context() as mp:
            mp.setattr(
                "fused_engine.api.routers.projects_query.time",
                SimpleNamespace(perf_counter=iter([10.0, 10.1234]).__next__),
            )
            r_fast = await client.post(
                "/api/v1/queries/execute", json={"sql": "SELECT 42 AS v", "limit": 5, "offset": 0, "timeout_s": 5.0}
            )
        assert r_fast.status_code == 200
        assert (r_fast.json()["rows"], r_fast.json()["duration_ms"]) == ([{"v": 42}], 123.4)

        r_slow = await client.post(
            "/api/v1/queries/execute",
            json={
                "sql": "SELECT sum(i) FROM range(50000000) t(i), range(200) u(j)",
                "limit": 5,
                "offset": 0,
                "timeout_s": 1.0,
            },
        )
        assert r_slow.status_code == 400
        assert interrupt_after_close == []

        with monkeypatch.context() as mp:

            def _slow_page(_c: Any, _s: str, _p: Any = None) -> tuple[list[str], list[dict[str, Any]]]:
                time.sleep(1.03)
                return ["v"], [{"v": 1}]

            mp.setattr("fused_engine.api.routers.projects_query.fetch_arrow_page", _slow_page)
            r_late = await client.post(
                "/api/v1/queries/execute", json={"sql": "SELECT 1 AS v", "limit": 5, "offset": 0, "timeout_s": 1.0}
            )
        assert r_late.status_code == 400
        assert "timed out" in r_late.json()["detail"]
        assert interrupt_after_close == []
    finally:
        set_active_store(None)
        mem.close()


@pytest.mark.asyncio
async def test_project_settings_validation_and_table_route_edges(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify settings validation bounds, create guards, table list filters, missing schema 404, and table_counts row fallback."""
    temp_project_store.get_duckdb_connection().execute(
        "CREATE TABLE tbl_edge (id INT); INSERT INTO tbl_edge VALUES (1)"
    )
    assert (await client.get("/api/v1/projects/datasets")).status_code == 200
    assert (await client.put("/api/v1/projects/settings", json={"link_mode": "not_a_mode"})).status_code == 400
    from fused_engine.errors import FuseProblemError

    assert (await client.put("/api/v1/projects/settings", json={"seed": -1})).status_code == 422
    with pytest.raises(FuseProblemError):
        update_project_settings(
            ProjectSettings.model_construct(seed=-1, _fields_set={"seed"}), store=temp_project_store
        )
    assert (await client.post("/api/v1/projects/create", json={"name": "Blank", "path": "   "})).status_code == 422
    f_path = tmp_path / "is_a_file.txt"
    f_path.write_text("x", encoding="utf-8")
    ne_dir = tmp_path / "non_empty_proj"
    ne_dir.mkdir()
    (ne_dir / "keep.txt").write_text("x", encoding="utf-8")
    assert (
        await client.post("/api/v1/projects/create", json={"name": "FileP", "path": str(f_path)})
    ).status_code == 400
    assert (
        await client.post("/api/v1/projects/create", json={"name": "NonEmp", "path": str(ne_dir)})
    ).status_code == 400
    for b_mode in ("all", "duckdb", "sqlite"):
        assert (await client.get("/api/v1/tables", params={"backend": b_mode})).status_code == 200
    assert any(
        t["name"] == "tbl_edge"
        for t in (await client.get("/api/v1/tables", params={"backend": "all", "table_type": "table"})).json()
    )
    assert (await client.get("/api/v1/tables/no_such_tbl/schema")).status_code == 404
    assert (
        await client.post("/api/v1/grid/query", json={"table_name": "tbl_edge", "sort_col": "missing_col"})
    ).status_code == 400
    assert (
        await client.post(
            "/api/v1/grid/query",
            json={"table_name": "tbl_edge", "sort_col": "id", "sort_dir": "asc; DROP TABLE tbl_edge"},
        )
    ).status_code == 422
    temp_project_store.update_config(lambda c: c.update({"sources": [{"name": "tbl_edge"}]}))
    temp_project_store.update_table_count("tbl_edge", 7)
    assert (await client.get("/api/v1/projects/status")).json()["total_rows"] == 7


@pytest.mark.asyncio
async def test_m05_explain_analyze_pagination_and_non_select_rejection(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify M-05: EXPLAIN ANALYZE bounds inner SELECT/UNION via LIMIT/OFFSET and rejects EXPLAIN ANALYZE on non-SELECT statements."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE big_scan AS SELECT i AS x FROM range(500) t(i)")

    r_bounded = await client.post(
        "/api/v1/queries/execute",
        json={"sql": "-- lead\nEXPLAIN ANALYZE SELECT x FROM big_scan", "limit": 5, "offset": 2},
    )
    assert r_bounded.status_code == 200
    plan_text = str(r_bounded.json()["rows"])
    assert "LIMIT" in plan_text.upper()

    r_union = await client.post(
        "/api/v1/queries/execute",
        json={"sql": "/* c */ EXPLAIN (ANALYZE) SELECT 1 AS x UNION ALL SELECT 2 AS x", "limit": 1, "offset": 0},
    )
    assert r_union.status_code == 200

    for bad_ea in ("EXPLAIN ANALYZE SUMMARIZE big_scan", "EXPLAIN ANALYZE DESCRIBE big_scan"):
        r_bad = await client.post("/api/v1/queries/execute", json={"sql": bad_ea})
        assert r_bad.status_code == 403
        assert r_bad.json()["code"] == "SQL_READ_ONLY_VIOLATION"

    assert (
        await client.post("/api/v1/queries/execute", json={"sql": "SUMMARIZE big_scan", "limit": 5})
    ).status_code == 200


@pytest.mark.parametrize(
    "raw_unc",
    [
        r"\\server\share\proj",
        "//server/share/proj",
        r"\/server/share/proj",
        r"/\server/share/proj",
        r"\\?\C:\proj",
        "//?/C:/proj",
        r"\\.\pipe\fuse",
        "//./pipe/fuse",
        r"\??\C:\proj",
        "/??/C:/proj",
    ],
)
@pytest.mark.asyncio
async def test_f053_resolve_project_path_rejects_unc_and_device_before_realpath(
    client: AsyncClient, raw_unc: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify F-053: UNC, mixed-slash UNC, NT namespace, and Win32 device paths are rejected before os.path.realpath is ever called."""
    import os

    realpath_calls: list[str] = []
    orig_realpath = os.path.realpath

    def _spy_realpath(p: Any) -> str:
        realpath_calls.append(str(p))
        return str(orig_realpath(p))

    monkeypatch.setattr(os.path, "realpath", _spy_realpath)
    r_open = await client.post("/api/v1/projects/open", json={"path": raw_unc})
    assert r_open.status_code == 400
    assert r_open.json()["code"] == "INVALID_PROJECT_PATH"
    r_create = await client.post("/api/v1/projects/create", json={"name": "BadUNC", "path": raw_unc})
    assert r_create.status_code == 400
    assert r_create.json()["code"] == "INVALID_PROJECT_PATH"
    assert realpath_calls == []


@pytest.mark.asyncio
async def test_f061_project_switch_clears_event_bus_buffer_and_updates_scope(
    client: AsyncClient, tmp_path: Path
) -> None:
    """Verify F-061: switching projects clears Project A SSE replay events and scopes EventBus to Project B."""
    from fused_engine.jobs.events import event_bus

    proj_a = tmp_path / "proj_a_sse"
    proj_b = tmp_path / "proj_b_sse"
    with ProjectStore.open_project(proj_a, project_name="ProjA"):
        pass
    with ProjectStore.open_project(proj_b, project_name="ProjB"):
        pass

    assert (await client.post("/api/v1/projects/open", json={"path": str(proj_a)})).status_code == 200
    ev_a = event_bus.publish_job_event(
        "job.done", "j_from_a", "predict", 1.0, "A finished", project_id=str(proj_a.resolve())
    )
    assert len(event_bus.get_replay_events(ev_a.seq - 1)) == 1

    assert (await client.post("/api/v1/projects/open", json={"path": str(proj_b)})).status_code == 200
    assert event_bus.active_project_id == str(proj_b.resolve())
    replayed_after_switch = event_bus.get_replay_events(0)
    assert [ev.event_type for ev in replayed_after_switch] == ["engine.restarted"]
    assert replayed_after_switch[0].project_id == str(proj_b.resolve())
    event_bus.publish_job_event("job.done", "j_late_a", "train", 1.0, "Late A", project_id=str(proj_a.resolve()))
    assert event_bus.get_replay_events(0) == replayed_after_switch


def _make_open_with_state(state: dict[str, Any], update_calls: list[int]) -> Any:
    real_open = ProjectStore.open_project

    def _wrapped_open(path: Path, project_name: str = "FUSE Project", *, hydrate: bool = False) -> ProjectStore:
        st = real_open(path, project_name=project_name, hydrate=hydrate)

        def _upd(fn: Any) -> dict[str, Any]:
            update_calls.append(1)
            fn(state)
            return dict(state)

        mp_ctx = patch.object(st, "read_config", side_effect=lambda: dict(state))
        mp_ctx2 = patch.object(st, "update_config", side_effect=_upd)
        mp_ctx.__enter__()
        mp_ctx2.__enter__()
        return st

    return _wrapped_open


@pytest.mark.asyncio
async def test_create_project_initial_config_seed_and_description_branches(client: AsyncClient, tmp_path: Path) -> None:
    """Verify create_project sets description and seed across present/absent seed and description combinations."""
    try:
        r_both = await client.post(
            "/api/v1/projects/create",
            json={"name": "PBoth", "path": str(tmp_path / "p_both"), "description": "Alpha", "seed": 0},
        )
        assert r_both.status_code == 200
        cfg_both = (await client.get("/api/v1/projects/config")).json()
        assert cfg_both["description"] == "Alpha"
        assert cfg_both["seed"] == 0

        r_seed_only = await client.post(
            "/api/v1/projects/create", json={"name": "PSeed", "path": str(tmp_path / "p_seed"), "seed": 77}
        )
        assert r_seed_only.status_code == 200
        cfg_seed = (await client.get("/api/v1/projects/config")).json()
        assert cfg_seed["description"] == ""
        assert cfg_seed["seed"] == 77

        r_desc_only = await client.post(
            "/api/v1/projects/create",
            json={"name": "PDesc", "path": str(tmp_path / "p_desc"), "description": "OnlyDesc"},
        )
        assert r_desc_only.status_code == 200
        cfg_desc = (await client.get("/api/v1/projects/config")).json()
        assert cfg_desc["description"] == "OnlyDesc"
        assert cfg_desc["seed"] == 42
    finally:
        await client.post("/api/v1/projects/close")
        set_active_store(None)


@pytest.mark.asyncio
async def test_create_project_existing_config_seed_preservation_and_noop(client: AsyncClient, tmp_path: Path) -> None:
    """Verify create_project backfills missing seed=42, preserves non-default seed, and skips noop config writes."""
    try:
        no_seed_state: dict[str, Any] = {"name": "PNoSeed", "description": "keep", "link_mode": "dedupe_only"}
        no_seed_updates: list[int] = []
        with patch(
            "fused_engine.api.routers.projects_crud.ProjectStore.open_project",
            side_effect=_make_open_with_state(no_seed_state, no_seed_updates),
        ):
            r_ns = await client.post(
                "/api/v1/projects/create", json={"name": "PNoSeed", "path": str(tmp_path / "p_ns")}
            )
            assert r_ns.status_code == 200
        assert no_seed_updates == [1]
        assert no_seed_state["seed"] == 42
        assert no_seed_state["description"] == "keep"

        keep_seed_state: dict[str, Any] = {
            "name": "PKeepSeed",
            "description": "old",
            "seed": 99,
            "link_mode": "dedupe_only",
        }
        keep_updates: list[int] = []
        with patch(
            "fused_engine.api.routers.projects_crud.ProjectStore.open_project",
            side_effect=_make_open_with_state(keep_seed_state, keep_updates),
        ):
            r_ks = await client.post(
                "/api/v1/projects/create",
                json={"name": "PKeepSeed", "path": str(tmp_path / "p_ks"), "description": "NewDesc"},
            )
            assert r_ks.status_code == 200
            assert keep_updates == [1]
            assert keep_seed_state["seed"] == 99
            assert keep_seed_state["description"] == "NewDesc"

            r_noop = await client.post(
                "/api/v1/projects/create", json={"name": "PKeepSeed", "path": str(tmp_path / "p_noop")}
            )
            assert r_noop.status_code == 200
            assert keep_updates == [1]
    finally:
        await client.post("/api/v1/projects/close")
        set_active_store(None)


@pytest.mark.asyncio
async def test_f028_link_mode_change_invalidates_normalize_stage_and_purges_norm_artifacts(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify F-028: PUT /api/v1/projects/settings invalidates normalize stage and drops stale norm_<source> artifacts on link_mode change."""
    from fused_engine.sqlutil import table_exists

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_a (unique_id INT, name VARCHAR); INSERT INTO src_a VALUES (1, 'Acme');")
    con.execute("CREATE TABLE src_b (unique_id INT, name VARCHAR); INSERT INTO src_b VALUES (2, 'Beta');")
    temp_project_store.write_parquet_atomic(
        "SELECT 1 AS unique_id, 'acme' AS name",
        temp_project_store.cache_dir / "norm_a.parquet",
        con=con,
        mount_view_as="norm_a",
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "link_mode": "dedupe_only", "sources": [{"name": "a"}, {"name": "b"}]}
    )
    for stage in ("ingest", "normalize", "blocking", "training"):
        temp_project_store.mark_stage_done(stage)

    resp = await client.put("/api/v1/projects/settings", json={"link_mode": "link_only"})
    assert resp.status_code == 200
    assert resp.json()["link_mode"] == "link_only"

    stages = temp_project_store.get_stage_state()
    assert stages["ingest"]["status"] == "done"
    assert stages["normalize"]["status"] == "stale"
    assert stages["blocking"]["status"] == "stale"
    assert stages["training"]["status"] == "stale"
    assert not table_exists(con, "norm_a")
    assert not (temp_project_store.cache_dir / "norm_a.parquet").exists()


@pytest.mark.asyncio
async def test_project_path_resolution_open_query_param_and_active_job_guards(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _resolve_project_path edges, open via query param, reopen active project, and active-job 409 guards."""
    monkeypatch.setenv("FUSED_DATA_DIR", str(tmp_path))
    assert (
        await client.post("/api/v1/projects/create", json={"name": "NullByte", "path": "bad\x00dir"})
    ).status_code == 400
    assert (
        await client.post("/api/v1/projects/create", json={"name": "TooLong", "path": "p" * 4097})
    ).status_code == 400

    r_rel_proj = await client.post("/api/v1/projects/create", json={"name": "RelProj", "path": "projects/sub_one"})
    assert r_rel_proj.status_code == 200
    assert (tmp_path / "projects" / "sub_one" / "project.sqlite").is_file()

    r_reopen_same = await client.post("/api/v1/projects/open", params={"path": "projects/sub_one"})
    assert r_reopen_same.status_code == 200
    assert r_reopen_same.json()["name"] == "RelProj"

    empty_dir = tmp_path / "no_sqlite_dir"
    empty_dir.mkdir()
    assert (await client.post("/api/v1/projects/open", json={"path": str(empty_dir)})).status_code == 404
    assert (await client.post("/api/v1/projects/open", json={"path": "   "})).status_code == 422

    active_store = get_optional_store()
    assert active_store is not None
    with active_store.get_sqlite_session() as sess:
        sess.add(Job(id="j_blk_1", kind="predict", status="running"))
        sess.commit()
    try:
        r_blk = await client.post("/api/v1/projects/close")
        assert r_blk.status_code == 409
        assert r_blk.json()["code"] == "ACTIVE_JOB_RUNNING"
        assert (
            await client.post("/api/v1/projects/open", json={"path": str(temp_project_store.project_dir)})
        ).status_code == 409
    finally:
        with active_store.get_sqlite_session() as sess:
            if (j := sess.get(Job, "j_blk_1")) is not None:
                j.status = "done"
                sess.commit()
        await client.post("/api/v1/projects/close")
        set_active_store(None)


@pytest.mark.asyncio
async def test_project_status_disk_in_memory_and_stages(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify /projects/status for closed/disk/in-memory stores and /projects/stages stale flags."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    set_active_store(None)
    try:
        assert (await client.get("/api/v1/projects/status")).json()["is_open"] is False
    finally:
        set_active_store(temp_project_store)

    pq.write_table(pa.table({"unique_id": ["1", "2"]}), temp_project_store.sources_dir / "src_a.parquet")
    pq.write_table(pa.table({"col": ["x"]}), temp_project_store.cache_dir / "profile_a.parquet")
    with temp_project_store.get_sqlite_session() as sess:
        sess.add_all(
            [Job(id="j_st_run", kind="profile", status="queued"), Job(id="j_st_done", kind="profile", status="done")]
        )
        sess.commit()

    st_disk = (await client.get("/api/v1/projects/status")).json()
    assert st_disk["is_open"] is True
    assert st_disk["sqlite_size_bytes"] > 0
    assert st_disk["duckdb_size_bytes"] > 0
    assert st_disk["sources_count"] == 1
    assert st_disk["sources_size_bytes"] > 0
    assert (st_disk["active_jobs_count"], st_disk["total_jobs_count"]) == (1, 2)
    assert st_disk["disk_free_bytes"] > 0
    assert st_disk["disk_total_bytes"] > 0

    temp_project_store.mark_stage_done("ingest")
    temp_project_store.mark_stage_done("blocking")
    temp_project_store.invalidate_downstream_stages("ingest", reason="seed updated")
    stages = (await client.get("/api/v1/projects/stages")).json()["stages"]
    assert stages["ingest"]["stale"] is False
    assert stages["blocking"]["stale"] is True
    assert stages["blocking"]["reason"] == "seed updated"

    mem = ProjectStore(":memory:", in_memory=True)
    mem.initialize_layout("MemStat")
    mem.update_config(lambda c: c.update({"sources": [{"name": "a"}, {"name": "b"}]}))
    set_active_store(mem)
    try:
        st_mem = (await client.get("/api/v1/projects/status")).json()
        assert st_mem["in_memory"] is True
        assert st_mem["sources_count"] == 2
        assert st_mem["sqlite_size_bytes"] == 0
    finally:
        set_active_store(temp_project_store)
        mem.close()


@pytest.mark.asyncio
async def test_project_status_returns_closed_when_store_closes_concurrently(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify /projects/status returns 200 with is_open=False if ProjectStoreClosedError occurs during inspection."""
    from fused_engine.storage.store import ProjectStoreClosedError

    mem = ProjectStore(":memory:", in_memory=True)
    mem.initialize_layout("RaceClose")
    mem.close()
    set_active_store(mem)
    try:
        resp_closed = await client.get("/api/v1/projects/status")
        assert resp_closed.status_code == 200
        assert resp_closed.json()["is_open"] is False
    finally:
        set_active_store(temp_project_store)

    with patch.object(
        temp_project_store, "get_sqlite_session", side_effect=ProjectStoreClosedError("closed mid-status")
    ):
        resp_mid = await client.get("/api/v1/projects/status")
    assert resp_mid.status_code == 200
    assert resp_mid.json()["is_open"] is False


@pytest.mark.asyncio
async def test_project_settings_bounds_and_config_parsing(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify /projects/settings bounds, clear-overrides, seed stale invalidation, and /projects/config parsing."""
    from fused_engine.libraries import SynonymStore

    assert (await client.put("/api/v1/projects/settings", json={"governor_memory_limit_mb": 255})).status_code == 400
    assert (
        await client.put("/api/v1/projects/settings", json={"governor_memory_limit_mb": 1_048_577})
    ).status_code == 400
    assert (await client.put("/api/v1/projects/settings", json={"governor_threads": 0})).status_code == 400
    assert (await client.put("/api/v1/projects/settings", json={"governor_threads": 257})).status_code == 400
    temp_project_store.mark_stage_done("training")
    assert (
        await client.put(
            "/api/v1/projects/settings",
            json={"governor_memory_limit_mb": 256, "governor_threads": 1, "seed": 2_147_483_647},
        )
    ).status_code == 200
    assert temp_project_store.get_stage_state()["training"]["status"] == "stale"
    assert (
        await client.put(
            "/api/v1/projects/settings",
            json={"governor_memory_limit_mb": None, "governor_threads": None, "name": "Renamed"},
        )
    ).status_code == 200

    temp_project_store.update_config(
        lambda c: c.update(
            {
                "governor_memory_limit_mb": True,
                "governor_threads": "bad_int",
                "deterministic_matching_rules": ["  exact  ", "", 99],
            }
        )
    )
    SynonymStore(temp_project_store).create_synonym(category="name", term="bob", canonical="robert", variants=None)
    cfg = (await client.get("/api/v1/projects/config")).json()
    assert cfg["governor_memory_limit_mb"] is None
    assert cfg["governor_threads"] is None
    assert cfg["deterministic_matching_rules"] == ["exact"]
    assert cfg["libraries"][0]["term"] == "bob"


@pytest.mark.asyncio
async def test_recent_projects_registry_cleanup_and_closed_summary_flags(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify /projects deduplication, dirty recent_projects.json cleanup, closed artifact flags, and env dir fallbacks."""
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    from fused_engine.storage.models import Label, LabelSet, ModelVersion

    data_dir = tmp_path / "data_root"
    monkeypatch.setenv("FUSED_DATA_DIR", str(data_dir))

    p_closed = tmp_path / "closed_proj"
    with ProjectStore.open_project(p_closed, project_name="ClosedRich") as st:
        pq.write_table(pa.table({"unique_id": ["1", "2", "3"]}), st.sources_dir / "people.parquet")
        (st.sources_dir / "corrupt.parquet").write_text("not_parquet", encoding="utf-8")
        pq.write_table(pa.table({"col": ["a"]}), st.cache_dir / "profile_people.parquet")
        pq.write_table(pa.table({"unique_id": ["1"]}), st.cache_dir / "norm_people.parquet")
        pq.write_table(pa.table({"cluster_id": ["c1"], "unique_id": ["1"]}), st.cache_dir / "clusters_v1.parquet")
        sdir = st.pairs_dir / "h1" / "scored" / "v1"
        sdir.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [2.0]}), sdir / "s.parquet"
        )
        st.update_config(lambda c: c.update({"sources": [{"name": "people"}]}))
        st.mark_stage_done("normalize")
        with st.get_sqlite_session() as sess:
            sess.add(LabelSet(id="ls_c", name="H", kind="human"))
            sess.flush()
            sess.add(
                Label(
                    label_set_id="ls_c",
                    uid_l="1",
                    src_l="people",
                    uid_r="2",
                    src_r="people",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="manual",
                )
            )
            sess.add(ModelVersion(version="v1", kind="em", blocking_hash="h1", applied=True, settings_json={}))
            sess.commit()

    p_second = tmp_path / "closed_proj_2"
    with ProjectStore.open_project(p_second, project_name="ClosedSecond") as st2:
        st2.update_config(
            lambda c: c.update({"sources": [{"name": "s1", "row_count": 5}, {"name": "s2", "row_count": -3}]})
        )

    reg = data_dir / "recent_projects.json"
    reg.parent.mkdir(parents=True, exist_ok=True)
    reg.write_text(
        json.dumps(
            [
                "",
                123,
                str(tmp_path / "missing_dir"),
                {"path": str(p_closed)},
                str(p_closed),
                str(p_second),
                str(temp_project_store.project_dir),
            ]
        ),
        encoding="utf-8",
    )

    items = (await client.get("/api/v1/projects")).json()
    by_name = {it["name"]: it for it in items}
    assert len(items) == 3
    rich = by_name["ClosedRich"]
    assert (rich["row_count"], rich["label_count"]) == (3, 1)
    assert (rich["has_sources"], rich["is_profiled"], rich["is_normalized"]) == (True, True, True)
    assert (rich["has_model"], rich["active_model_version"], rich["is_model_applied"]) == (True, "v1", True)
    assert (rich["has_predictions"], rich["has_clusters"]) == (True, True)
    assert by_name["ClosedSecond"]["row_count"] == 5

    cleaned = json.loads(reg.read_text(encoding="utf-8"))
    assert len(cleaned) == 3

    monkeypatch.delenv("FUSED_DATA_DIR", raising=False)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata_probe"))
    assert (await client.get("/api/v1/projects/datasets")).status_code == 200
    assert (await client.get("/api/v1/projects")).status_code == 200


@pytest.mark.asyncio
async def test_projects_summary_preset_dir_blocking_hash_and_null_updated_at(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _preset_base_dir pytest/APPDATA branches, active_blocking_hash prediction gate, missing cache_dir, and NULL updated_at fallback."""
    import json
    import shutil
    import sqlite3

    captured_paths: list[Path] = []

    def _capture_open(p: Path, **_kw: Any) -> ProjectStore:
        captured_paths.append(p)
        raise ProjectLockError("probe")

    monkeypatch.delenv("FUSED_DATA_DIR", raising=False)
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "test_probe")
    with patch("fused_engine.api.routers.projects_crud.ProjectStore.open_project", side_effect=_capture_open):
        r1 = await client.post("/api/v1/projects/datasets/fake_1000/load", json={"create_or_switch": True})
        assert r1.status_code == 409
    assert captured_paths[-1].parent.name == "fuse_presets"

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    appd = tmp_path / "fake_appdata"
    monkeypatch.setenv("APPDATA", str(appd))
    with patch("fused_engine.api.routers.projects_crud.ProjectStore.open_project", side_effect=_capture_open):
        r2 = await client.post("/api/v1/projects/datasets/fake_1000/load", json={"create_or_switch": True})
        assert r2.status_code == 409
    assert captured_paths[-1].parent == appd / "FUSE" / "presets"

    temp_project_store.update_config(lambda c: c.update({"active_blocking_hash": "missing_hash_1234"}))
    shutil.rmtree(temp_project_store.cache_dir, ignore_errors=True)
    st = (await client.get("/api/v1/projects/status")).json()
    assert st["has_predictions"] is False
    assert st["has_clusters"] is False

    p_null = tmp_path / "null_upd_proj"
    with ProjectStore.open_project(p_null, project_name="NullUpd"):
        pass
    with sqlite3.connect(p_null / "project.sqlite") as con:
        con.execute("DELETE FROM meta")
        con.commit()
    data_dir = tmp_path / "reg_null"
    data_dir.mkdir()
    (data_dir / "recent_projects.json").write_text(json.dumps([str(p_null)]), encoding="utf-8")
    monkeypatch.setenv("FUSED_DATA_DIR", str(data_dir))
    projs = (await client.get("/api/v1/projects")).json()
    null_entry = next(p for p in projs if p["name"] == "null_upd_proj")
    assert null_entry["updated_at"] is not None


@pytest.mark.asyncio
async def test_projects_path_boundaries_and_reopen(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify path length 4096/4097, relative 'projects/' vs 'other/'/'zebra/', and reopen same dir."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    monkeypatch.setenv("FUSED_DATA_DIR", str(tmp_path))
    other_r = await client.post("/api/v1/projects/create", json={"name": "Other", "path": "other/p1"})
    assert other_r.status_code == 200
    assert Path(other_r.json()["path"]).resolve() == (tmp_path / "projects" / "other" / "p1").resolve()

    zebra_r = await client.post("/api/v1/projects/create", json={"name": "Zebra", "path": "zebra/p2"})
    assert zebra_r.status_code == 200
    assert Path(zebra_r.json()["path"]).resolve() == (tmp_path / "projects" / "zebra" / "p2").resolve()

    pref_r = await client.post("/api/v1/projects/create", json={"name": "Pref", "path": "projects/p3"})
    assert pref_r.status_code == 200
    assert Path(pref_r.json()["path"]).resolve() == (tmp_path / "projects" / "p3").resolve()

    base_s = str(tmp_path / "p_")
    exact_4096 = base_s + "a" * (4096 - len(base_s))
    over_4097 = base_s + "b" * (4097 - len(base_s))
    r_4097 = await client.post("/api/v1/projects/open", json={"path": over_4097})
    assert r_4097.status_code == 400
    assert r_4097.json()["code"] == "INVALID_PROJECT_PATH"

    r_4096 = await client.post("/api/v1/projects/open", json={"path": exact_4096})
    assert r_4096.status_code in (400, 404)
    if r_4096.status_code == 400:
        assert (
            r_4096.json()["code"] != "INVALID_PROJECT_PATH" or "exceeds maximum length" not in r_4096.json()["detail"]
        )

    active_dir = Path(pref_r.json()["path"])
    pq.write_table(pa.table({"col": ["x"]}), active_dir / "cache" / "profile_hyd.parquet")
    r_reopen = await client.post("/api/v1/projects/open", json={"path": str(active_dir)})
    assert r_reopen.status_code == 200
    reopened = get_optional_store()
    assert reopened is not None
    assert "profile_hyd" in reopened.hydrated_views


@pytest.mark.asyncio
async def test_projects_status_zeros_jobs_stages_and_in_memory(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify status zero counts, active/total job counts, stage staleness, and in-memory status."""
    st_zero = (await client.get("/api/v1/projects/status")).json()
    assert (st_zero["sources_count"], st_zero["active_jobs_count"], st_zero["total_jobs_count"]) == (0, 0, 0)
    assert (st_zero["duckdb_size_bytes"], st_zero["sources_size_bytes"]) == (0, 0)

    with temp_project_store.get_sqlite_session() as sess:
        sess.add_all(
            [Job(id="j_run", kind="profile", status="running"), Job(id="j_done", kind="profile", status="done")]
        )
        sess.commit()
    st_jobs = (await client.get("/api/v1/projects/status")).json()
    assert (st_jobs["active_jobs_count"], st_jobs["total_jobs_count"]) == (1, 2)

    stages = (await client.get("/api/v1/projects/stages")).json()["stages"]
    assert stages["ingest"]["stale"] is False
    assert stages["training"]["stale"] is False

    mem = ProjectStore(":memory:", in_memory=True)
    mem.initialize_layout("MemStatus")
    set_active_store(mem)
    try:
        st_mem = (await client.get("/api/v1/projects/status")).json()
        assert (st_mem["sqlite_size_bytes"], st_mem["duckdb_size_bytes"], st_mem["sources_size_bytes"]) == (0, 0, 0)
        assert (st_mem["disk_free_bytes"], st_mem["disk_total_bytes"]) == (0, 0)
    finally:
        set_active_store(None)
        mem.close()


@pytest.mark.asyncio
async def test_projects_settings_boundaries_scalar_directions_and_opt_int(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify settings upper bounds, scalar fields, seed/link_mode decrease, cache preservation, and _opt_int."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    import fused_engine.api.routers.projects_crud as pcrud_mod
    from fused_engine.errors import FuseProblemError

    for bad_payload, code, http_code in (
        ({"seed": 2_147_483_648}, "INVALID_SEED", 422),
        ({"governor_memory_limit_mb": 1_048_577}, "INVALID_GOVERNOR_LIMIT", 400),
        ({"governor_threads": 257}, "INVALID_GOVERNOR_THREADS", 400),
    ):
        r_bad = await client.put("/api/v1/projects/settings", json=bad_payload)
        assert r_bad.status_code == http_code
        ps_bad = ProjectSettings()
        for k, v in bad_payload.items():
            object.__setattr__(ps_bad, k, v)
        with pytest.raises(FuseProblemError) as exc_info:
            pcrud_mod._validate_settings_update(ps_bad, set(bad_payload.keys()))
        assert exc_info.value.code == code

    r_max = await client.put(
        "/api/v1/projects/settings",
        json={
            "name": "AlphaName",
            "description": "DescText",
            "default_reviewer": "alice",
            "link_mode": "link_only",
            "seed": 2_147_483_647,
            "governor_memory_limit_mb": 1_048_576,
            "governor_threads": 256,
        },
    )
    assert r_max.status_code == 200
    body = r_max.json()
    assert (body["name"], body["description"], body["default_reviewer"]) == ("AlphaName", "DescText", "alice")
    assert (body["seed"], body["governor_memory_limit_mb"], body["governor_threads"]) == (2_147_483_647, 1_048_576, 256)

    prof_pq = temp_project_store.cache_dir / "profile_keep.parquet"
    pq.write_table(pa.table({"col": ["a"]}), prof_pq)
    temp_project_store.mark_stage_done("normalize")
    temp_project_store.mark_stage_done("ingest")

    r_dec = await client.put("/api/v1/projects/settings", json={"link_mode": "dedupe_only", "seed": 7})
    assert r_dec.status_code == 200
    assert prof_pq.is_file()
    assert temp_project_store.get_stage_state()["normalize"]["status"] == "stale"

    temp_project_store.mark_stage_done("normalize")
    assert (await client.put("/api/v1/projects/settings", json={"name": "SameLink", "seed": 7})).status_code == 200
    assert temp_project_store.get_stage_state()["normalize"]["status"] == "done"

    temp_project_store.update_config(lambda c: c.update({"governor_memory_limit_mb": True, "governor_threads": "8"}))
    cfg_resp = get_project_config(store=temp_project_store)
    assert cfg_resp.governor_memory_limit_mb is None
    assert cfg_resp.governor_threads == 8

    temp_project_store.update_config(lambda c: c.update({"governor_threads": ["bad"]}))
    assert get_project_config(store=temp_project_store).governor_threads is None


def test_projects_summary_recent_registry_and_scalars(
    temp_project_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _fuse_data_dir, recent registry caps/cleanup, _fmt_iso, _parse_json_dict, and _sum_source_rows."""
    import json
    from datetime import datetime, timedelta, timezone

    import fused_engine.api.routers.projects_crud.summary as sum_mod

    monkeypatch.delenv("FUSED_DATA_DIR", raising=False)
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "tests/a.py::test_fn (setup)")
    d1 = sum_mod._fuse_data_dir()
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "tests/a.py::test_fn (call)")
    assert sum_mod._fuse_data_dir() == d1
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    appd = tmp_path / "appdata_dir"
    monkeypatch.setenv("APPDATA", str(appd))
    assert sum_mod._fuse_data_dir() == appd / "FUSE"

    reg = tmp_path / "nested" / "sub" / "recent_projects.json"
    sum_mod._write_recent_paths(reg, [str(tmp_path / "p")])
    assert "\n  " in reg.read_text(encoding="utf-8")
    assert list(reg.parent.glob("*.tmp")) == []

    monkeypatch.setenv("FUSED_DATA_DIR", str(tmp_path / "fdata"))
    assert sum_mod._read_recent_paths() == []
    reg2 = sum_mod._fuse_data_dir() / "recent_projects.json"
    reg2.parent.mkdir(parents=True, exist_ok=True)
    reg2.write_text('{"not": "a_list"}', encoding="utf-8")
    assert sum_mod._read_recent_paths() == []

    no_sqlite_dir = tmp_path / "dir_without_sqlite"
    no_sqlite_dir.mkdir()
    proj_pool: list[Path] = []
    for idx in range(52):
        pd = tmp_path / f"rp_{idx:02d}"
        with ProjectStore.open_project(pd, project_name=f"RP{idx}"):
            pass
        proj_pool.append(pd)
    reg2.write_text(json.dumps([str(no_sqlite_dir), *(str(p) for p in proj_pool)]), encoding="utf-8")
    assert len(sum_mod._read_recent_paths()) == 52
    assert str(no_sqlite_dir) not in reg2.read_text(encoding="utf-8")

    sum_mod._record_recent_project(temp_project_store)
    recorded = json.loads(reg2.read_text(encoding="utf-8"))
    assert len(recorded) == 50
    assert Path(recorded[0]).resolve() == temp_project_store.project_dir.resolve()

    naive_dt = datetime.fromisoformat("2026-05-01T12:00:00")
    plus2_dt = datetime(2026, 5, 1, 14, 0, tzinfo=timezone(timedelta(hours=2)))
    assert sum_mod._fmt_iso(naive_dt) == "2026-05-01T12:00:00+00:00"
    assert sum_mod._fmt_iso(plus2_dt) == "2026-05-01T12:00:00+00:00"
    assert sum_mod._fmt_iso("   ") is None
    assert sum_mod._parse_json_dict("   ") == {}
    assert sum_mod._sum_source_rows([{"name": "s", "row_count": -1}], {}, None) == 0
    assert sum_mod._sum_source_rows([], {"a": 5}, None) == 0
    assert sum_mod._safe_stat_size(tmp_path / "nonexistent.bin") == 0


def test_projects_summary_artifacts_and_libraries(temp_project_store: ProjectStore, tmp_path: Path) -> None:
    """Verify _load_project_library_entries, pool/clusters.parquet flags, norm mismatch, and unapplied model summary."""
    from datetime import UTC, datetime

    import pyarrow as pa
    import pyarrow.parquet as pq

    import fused_engine.api.routers.projects_crud.summary as sum_mod
    from fused_engine.libraries import SynonymStore
    from fused_engine.storage.models import ModelVersion

    SynonymStore(temp_project_store).create_synonym(
        category="name", term="bob", canonical="robert", variants=["rob"], scope="project"
    )
    libs = sum_mod._load_project_library_entries(temp_project_store, {})
    assert len(libs) == 1
    assert libs[0].variants == ["rob"]

    p_art = tmp_path / "art_proj"
    with ProjectStore.open_project(p_art, project_name="ArtProj") as st:
        pool_d = st.pairs_dir / "h1" / "pool"
        pool_d.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"]}), pool_d / "review_pool_v1.parquet")
        pq.write_table(pa.table({"cluster_id": ["c1"], "unique_id": ["1"]}), st.cache_dir / "clusters.parquet")
        pq.write_table(pa.table({"unique_id": ["1"]}), st.sources_dir / "a.parquet")
        st.update_config(lambda c: c.update({"sources": [{"name": "a"}]}))
        st.mark_stage_done("normalize")
        with st.get_sqlite_session() as sess:
            sess.add_all(
                [
                    ModelVersion(
                        version="v2",
                        kind="em",
                        blocking_hash="h1",
                        applied=False,
                        settings_json={},
                        created_at=datetime(2026, 1, 2, tzinfo=UTC),
                    ),
                    ModelVersion(
                        version="v1",
                        kind="em",
                        blocking_hash="h1",
                        applied=False,
                        settings_json={},
                        created_at=datetime(2026, 1, 1, tzinfo=UTC),
                    ),
                ]
            )
            sess.commit()
        open_sum = sum_mod._project_summary(st)
        assert (open_sum.has_predictions, open_sum.has_clusters, open_sum.is_normalized) == (True, True, False)
        assert (open_sum.has_model, open_sum.active_model_version, open_sum.is_model_applied) == (True, "v2", False)
    closed_sum = sum_mod._closed_project_summary(p_art)
    assert closed_sum is not None
    assert (closed_sum.has_predictions, closed_sum.has_clusters, closed_sum.is_normalized) == (True, True, False)
    assert (closed_sum.has_model, closed_sum.active_model_version, closed_sum.is_model_applied) == (True, "v2", False)


@pytest.mark.asyncio
async def test_presets_validation_missing_files_and_rel_paths(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify preset custom path validation, missing parquet 404s, and relative path formatting."""
    import fused_engine.api.routers.projects_query.presets as presets_mod

    del temp_project_store
    for bad_path in ("bad\x00dir", "a" * 4097, r"\\evil-smb\share\proj"):
        r_bad = await client.post(
            "/api/v1/projects/datasets/fake_1000/load", json={"create_or_switch": True, "path": bad_path}
        )
        assert r_bad.status_code == 400
        assert r_bad.json()["code"] == "INVALID_PROJECT_PATH"

    with patch("fused_engine.api.routers.projects_query.resolve_resources_dir", return_value=tmp_path):
        r_miss_std = await client.post("/api/v1/projects/datasets/fake_1000/load")
        assert r_miss_std.status_code == 404
        assert r_miss_std.json()["code"] == "DATASET_FILE_NOT_FOUND"

        r_miss_febrl = await client.post("/api/v1/projects/datasets/febrl3_link_and_dedupe/load")
        assert r_miss_febrl.status_code == 404
        assert r_miss_febrl.json()["code"] == "DATASET_FILE_NOT_FOUND"

    p_dir = tmp_path / "proj_rel"
    assert presets_mod._format_project_rel_path(p_dir, p_dir / "sources" / "a.parquet") == "sources/a.parquet"
    outside = tmp_path / "outside.parquet"
    assert presets_mod._format_project_rel_path(p_dir, outside) == str(outside.resolve())


@pytest.mark.asyncio
async def test_presets_febrl3_disk_and_partial_or_none_preset_cfg(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify disk febrl3 split file_path config, partial/None preset_cfg, and unsorted grid query."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    import fused_engine.api.routers.projects_query.presets as presets_mod

    pq.write_table(
        pa.table(
            {
                "unique_id": ["u1", "u2", "u3", "u4"],
                "given_name": ["Ada", "Bob", "Ada", "Cal"],
                "cluster": ["c1", "c2", "c1", "c3"],
            }
        ),
        tmp_path / "febrl3.parquet",
    )
    with (
        patch("fused_engine.api.routers.projects_query.resolve_resources_dir", return_value=tmp_path),
        patch("fused_engine.profile.submit_profile_job", return_value="jp_febrl"),
    ):
        r_load = await client.post("/api/v1/projects/datasets/febrl3_link_and_dedupe/load")
    assert r_load.status_code == 200
    sources_cfg = temp_project_store.read_config()["sources"]
    assert {s["file_path"] for s in sources_cfg} == {"sources/febrl3_a.parquet", "sources/febrl3_b.parquet"}
    assert all(s["truth_col"] == "cluster" for s in sources_cfg)

    r_unsorted = await client.post("/api/v1/grid/query", json={"table_name": "src_febrl3_a"})
    assert r_unsorted.status_code == 200
    assert r_unsorted.json()["total_rows"] == 2

    assert presets_mod._materialize_preset_norm_tables(temp_project_store, ["febrl3_a"], {}) is False
    presets_mod._apply_preset_config(temp_project_store, "custom_ds", ["febrl3_a"], None)
    presets_mod._apply_preset_config(temp_project_store, "custom_ds", ["febrl3_a"], {"link_mode": "dedupe_only"})
    with patch("fused_engine.profile.submit_profile_job", return_value="jp_none"):
        jobs = presets_mod._finalize_preset_stages(temp_project_store, "custom_ds", ["febrl3_a"], None)
    assert jobs == ["jp_none"]


def test_projects_summary_recent_registry_and_type_guards(
    temp_project_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify recent_projects.json indent=2, dirty=False clean skip, _record_recent_project filtering, and scalar guards."""
    import json

    import fused_engine.api.routers.projects_crud.summary as sum_mod

    data_dir = tmp_path / "fdata_sum"
    monkeypatch.setenv("FUSED_DATA_DIR", str(data_dir))
    reg = data_dir / "recent_projects.json"
    store_a_dir = tmp_path / "a_proj"
    store_z_dir = tmp_path / "z_proj"
    with (
        ProjectStore.open_project(store_a_dir, project_name="ProjA") as store_a,
        ProjectStore.open_project(store_z_dir, project_name="ProjZ"),
    ):
        reg.parent.mkdir(parents=True, exist_ok=True)
        reg.write_text(json.dumps([str(store_a_dir.resolve())], indent=2), encoding="utf-8")
        assert '\n  "' in reg.read_text(encoding="utf-8")

        with patch.object(sum_mod, "_write_recent_paths") as mock_write:
            assert sum_mod._read_recent_paths() == [store_a_dir.resolve()]
            mock_write.assert_not_called()

        reg.write_text(json.dumps(["   "]), encoding="utf-8")
        assert sum_mod._read_recent_paths() == []
        assert json.loads(reg.read_text(encoding="utf-8")) == []

        reg.write_text(
            json.dumps([123, str(store_a_dir), str(store_z_dir), str(tmp_path / "missing_dir")]), encoding="utf-8"
        )
        sum_mod._record_recent_project(store_a)
        assert json.loads(reg.read_text(encoding="utf-8")) == [str(store_a_dir.resolve()), str(store_z_dir.resolve())]

    assert sum_mod._fmt_iso(123) is None
    assert sum_mod._fmt_iso("2026-01-01") == "2026-01-01"
    assert sum_mod._parse_json_dict(123) == {}
    del temp_project_store


def test_projects_summary_predictions_clusters_and_in_memory_flags(temp_project_store: ProjectStore) -> None:
    """Verify _disk_has_predictions, _disk_has_clusters, _in_memory_artifact_flags, and _compute_artifact_flags."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    import fused_engine.api.routers.projects_crud.summary as sum_mod

    scored_dir = temp_project_store.pairs_dir / "h_old" / "scored" / "v1"
    scored_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"]}), scored_dir / "s.parquet")
    temp_project_store.update_config(lambda c: c.update({"active_blocking_hash": "h_old"}))
    assert sum_mod._disk_has_predictions(temp_project_store.project_dir, temp_project_store, "v2") is True

    temp_project_store.update_config(lambda c: c.update({"active_blocking_hash": "h_missing"}))
    assert sum_mod._disk_has_predictions(temp_project_store.project_dir, temp_project_store, "v2") is False

    for f in scored_dir.glob("*.parquet"):
        f.unlink()
    pool_dir = temp_project_store.pairs_dir / "h_old" / "pool"
    pool_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"]}), pool_dir / "review_pool_v1.parquet")
    temp_project_store.update_config(lambda c: c.update({"active_blocking_hash": "h_old"}))
    assert sum_mod._disk_has_predictions(temp_project_store.project_dir, temp_project_store, "v2") is True

    with patch.object(ProjectStore, "hydrated_views", new=property(lambda _s: frozenset({"clusters"}))):
        assert sum_mod._disk_has_clusters(temp_project_store.project_dir, temp_project_store, "v1") is True
    assert sum_mod._disk_has_clusters(temp_project_store.project_dir, temp_project_store, "v1") is False

    assert sum_mod._in_memory_artifact_flags(False, False, None) == (False, False, False, False, False)
    mem = ProjectStore(":memory:", in_memory=True)
    mem.initialize_layout("EmptyMem")
    try:
        assert sum_mod._in_memory_artifact_flags(False, False, mem) == (False, False, False, False, False)
    finally:
        mem.close()


def test_projects_summary_profile_fallback_sqlite_errors_and_libs(
    temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify disk profile DuckDB fallback, SQLite fallback defaults, closed timestamps/counts, and >50 synonyms."""
    from datetime import datetime

    import pyarrow as pa
    import pyarrow.parquet as pq

    import fused_engine.api.routers.projects_crud.summary as sum_mod
    from fused_engine.libraries import SynonymStore
    from fused_engine.storage.models import Meta

    temp_project_store.get_duckdb_connection().execute("CREATE TABLE profile_mem (col VARCHAR)")
    flags_duck = sum_mod._compute_artifact_flags(
        temp_project_store.project_dir,
        False,
        [{"name": "mem"}],
        {"normalize": {"status": "cancelled"}},
        None,
        temp_project_store,
    )
    assert flags_duck[1] is True
    assert flags_duck[2] is False

    pq.write_table(pa.table({"col": ["x"]}), temp_project_store.cache_dir / "profile_diskonly.parquet")
    flags_disk = sum_mod._compute_artifact_flags(
        temp_project_store.project_dir, False, [{"name": "diskonly"}], {}, None, temp_project_store
    )
    assert flags_disk[1] is True

    with patch(
        "fused_engine.api.routers.projects_crud.summary.count_decided_labels", side_effect=RuntimeError("db down")
    ):
        broken_sum = sum_mod._project_summary(temp_project_store)
    assert (broken_sum.label_count, broken_sum.has_model, broken_sum.is_model_applied) == (0, False, False)

    normal_sum = sum_mod._project_summary(temp_project_store)
    assert normal_sum.created_at is not None
    assert normal_sum.updated_at is not None

    corrupt_dir = tmp_path / "corrupt_sqlite_proj"
    corrupt_dir.mkdir()
    (corrupt_dir / "project.sqlite").write_text("not a sqlite file", encoding="utf-8")
    corrupt_sum = sum_mod._closed_project_summary(corrupt_dir)
    assert corrupt_sum is not None
    assert (corrupt_sum.label_count, corrupt_sum.has_model, corrupt_sum.is_model_applied) == (0, False, False)

    rich_closed = tmp_path / "rich_closed_counts"
    with ProjectStore.open_project(rich_closed, project_name="RichCounts") as st:
        st.update_config(lambda c: c.update({"sources": [{"name": "s1"}]}))
        st.update_table_count("s1", 19)
        with st.get_sqlite_session() as sess:
            meta = sess.get(Meta, 1)
            assert meta is not None
            meta.created_at = datetime.fromisoformat("2026-01-01T00:00:00+00:00")
            meta.updated_at = datetime.fromisoformat("2026-02-02T00:00:00+00:00")
            sess.commit()
    closed_meta = sum_mod._closed_project_summary(rich_closed)
    assert closed_meta is not None
    assert closed_meta.row_count == 19
    assert str(closed_meta.created_at).startswith("2026-01-01")
    assert str(closed_meta.updated_at).startswith("2026-02-02")

    syn_store = SynonymStore(temp_project_store)
    for idx in range(55):
        syn_store.create_synonym(category="bulk", term=f"t{idx}", canonical=f"c{idx}", scope="project")
    assert len(sum_mod._load_project_library_entries(temp_project_store, {})) == 55


@pytest.mark.asyncio
async def test_projects_crud_path_guards(client: AsyncClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify path length/null detail and os.name == 'nt' / non-interned 'nt' path resolution."""
    import os
    from pathlib import PosixPath, WindowsPath

    import fused_engine.api.routers.projects_crud as pcrud_mod
    import fused_engine.api.routers.projects_crud.summary as sum_mod
    import fused_engine.sqlutil.paths as paths_mod

    r_null = await client.post("/api/v1/projects/create", json={"name": "NullB", "path": "bad\x00dir"})
    assert r_null.status_code == 400
    assert "exceeds maximum length" in r_null.json()["detail"]

    r_4097 = await client.post("/api/v1/projects/open", json={"path": "p" * 4097})
    assert r_4097.status_code == 400
    assert "exceeds maximum length" in r_4097.json()["detail"]

    native_path_cls: Any = WindowsPath if os.name == "nt" else PosixPath
    monkeypatch.setenv("FUSED_DATA_DIR", str(tmp_path / "rel_data"))
    abs_hit, rel_hit = tmp_path / "abs_hit", tmp_path / "rel_hit"
    for os_val in ("posix", "aa"):
        with monkeypatch.context() as mp:
            mp.setattr(pcrud_mod, "Path", native_path_cls)
            mp.setattr(sum_mod, "Path", native_path_cls)
            mp.setattr(paths_mod, "Path", native_path_cls)
            mp.setattr(pcrud_mod, "resolve_local_abs_path", lambda *_a, **_kw: abs_hit)
            mp.setattr(pcrud_mod, "confine_path_to_root", lambda *_a, **_kw: rel_hit)
            mp.setattr(os, "name", os_val)
            assert pcrud_mod._resolve_project_path(r"\sub_rel") == rel_hit

    non_interned_nt = "".join(["n", "t"])
    with monkeypatch.context() as mp:
        mp.setattr(pcrud_mod, "Path", native_path_cls)
        mp.setattr(sum_mod, "Path", native_path_cls)
        mp.setattr(paths_mod, "Path", native_path_cls)
        mp.setattr(pcrud_mod, "resolve_local_abs_path", lambda *_a, **_kw: abs_hit)
        mp.setattr(pcrud_mod, "confine_path_to_root", lambda *_a, **_kw: rel_hit)
        mp.setattr(os, "name", non_interned_nt)
        assert pcrud_mod._resolve_project_path(r"\abs_sub") == abs_hit


@pytest.mark.asyncio
async def test_projects_crud_lifecycle_switches(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify force=False active jobs guard and _switch_store/_activate_project_store defaults."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    import fused_engine.api.routers.projects_crud as pcrud_mod
    from fused_engine.jobs.manager import job_manager

    with (
        patch("fused_engine.api.routers.projects_crud.job_manager.has_store_jobs", return_value=True),
        patch("fused_engine.api.routers.projects_crud.job_manager.cancel_store_jobs", return_value=True),
    ):
        r_busy = await client.post("/api/v1/projects/close")
    assert r_busy.status_code == 409
    assert r_busy.json()["code"] == "ACTIVE_JOB_RUNNING"

    seen_closing: list[object] = []
    orig_closing = job_manager.closing_store

    def _spy_closing(target: object) -> Any:
        seen_closing.append(target)
        return orig_closing(target)  # type: ignore[arg-type]

    with patch("fused_engine.api.routers.projects_crud.job_manager.closing_store", side_effect=_spy_closing):
        pcrud_mod._switch_store(temp_project_store, force=True)
    assert seen_closing == [None]
    assert temp_project_store.is_closed is False

    p_hyd = tmp_path / "hyd_defaults"
    with ProjectStore.open_project(p_hyd, project_name="HydDef") as st:
        pq.write_table(pa.table({"col": ["x"]}), st.cache_dir / "profile_x.parquet")
    st_act = pcrud_mod._activate_project_store(p_hyd, project_name="HydDef")
    try:
        assert "profile_x" not in st_act.hydrated_views
    finally:
        set_active_store(None)
        st_act.close()


@pytest.mark.asyncio
async def test_projects_crud_open_errors_and_list_continue(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify open_project OSError/ValueError, switch cleanup, file/non-empty detail, and list continue."""
    import fused_engine.api.routers.projects_crud as pcrud_mod

    for exc in (OSError("disk err"), ValueError("bad path")):
        with patch("fused_engine.api.routers.projects_crud.ProjectStore.open_project", side_effect=exc):
            r_err = await client.post("/api/v1/projects/create", json={"name": "Err", "path": str(tmp_path / "e_dir")})
        assert r_err.status_code == 400
        assert r_err.json()["code"] == "INVALID_PROJECT_PATH"

    opened_holder: list[ProjectStore] = []
    real_open = ProjectStore.open_project

    def _capture_open(path: Path, project_name: str = "FUSE Project", *, hydrate: bool = False) -> ProjectStore:
        st = real_open(path, project_name=project_name, hydrate=hydrate)
        opened_holder.append(st)
        return st

    with (
        patch("fused_engine.api.routers.projects_crud.ProjectStore.open_project", side_effect=_capture_open),
        patch("fused_engine.api.routers.projects_crud._switch_store", side_effect=RuntimeError("switch fail")),
        pytest.raises(RuntimeError),
    ):
        pcrud_mod._activate_project_store(tmp_path / "cleanup_on_err")
    assert opened_holder[0].is_closed is True

    f_path = tmp_path / "file_target.txt"
    f_path.write_text("x", encoding="utf-8")
    ne_dir = tmp_path / "nonempty_target"
    ne_dir.mkdir()
    (ne_dir / "keep.txt").write_text("x", encoding="utf-8")
    assert (
        "file"
        in (await client.post("/api/v1/projects/create", json={"name": "F", "path": str(f_path)})).json()["detail"]
    )
    ne_resp = await client.post("/api/v1/projects/create", json={"name": "N", "path": str(ne_dir)})
    assert ne_resp.status_code == 400
    assert "application/problem+json" in ne_resp.headers["content-type"]
    assert ne_resp.json()["code"] == "PROJECT_DIR_NOT_EMPTY"
    assert "not empty" in ne_resp.json()["detail"]
    assert "rename" in ne_resp.json()["remediation"].lower()

    closed_dir = tmp_path / "closed_second_list"
    with ProjectStore.open_project(closed_dir, project_name="SecondListed"):
        pass
    with patch(
        "fused_engine.api.routers.projects_crud._read_recent_paths",
        return_value=[temp_project_store.project_dir, closed_dir],
    ):
        listed = (await client.get("/api/v1/projects")).json()
    assert len(listed) == 2


@pytest.mark.asyncio
async def test_projects_crud_status_stages_and_settings_comparisons(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify status fallbacks, stage >= 'stale', and settings seed/link_mode comparison edges."""
    from fused_engine.schemas.ingest_projects import ProjectDetailSummary

    with (
        patch(
            "fused_engine.api.routers.projects_crud._project_summary",
            return_value=ProjectDetailSummary(id="x", name="X", path="x"),
        ),
        patch.object(temp_project_store, "read_config", return_value={}),
        patch.object(temp_project_store, "get_sqlite_session", side_effect=RuntimeError("sqlite err")),
    ):
        st_sql_err = (await client.get("/api/v1/projects/status")).json()
    assert (st_sql_err["active_jobs_count"], st_sql_err["total_jobs_count"]) == (0, 0)

    temp_project_store.update_config(lambda c: c.update({"sources": [{"name": "a"}, {"name": "b"}]}))
    assert (await client.get("/api/v1/projects/status")).json()["sources_count"] == 2

    with patch.object(temp_project_store, "project_dir", tmp_path / "never_created"):
        assert (await client.get("/api/v1/projects/status")).json()["sources_count"] == 2

    with patch.object(temp_project_store, "get_stage_state", return_value={"ingest": {"status": "unknown"}}):
        assert (await client.get("/api/v1/projects/stages")).json()["stages"]["ingest"]["stale"] is False

    temp_project_store.mark_stage_done("normalize")
    temp_project_store.mark_stage_done("training")
    temp_project_store.update_config(lambda c: c.update({"seed": 777, "link_mode": None}))
    assert (await client.put("/api/v1/projects/settings", json={"name": "NoChange", "seed": 777})).status_code == 200
    assert temp_project_store.get_stage_state()["normalize"]["status"] == "done"
    assert temp_project_store.get_stage_state()["training"]["status"] == "done"

    assert (await client.put("/api/v1/projects/settings", json={"link_mode": "link_only"})).status_code == 200
    temp_project_store.mark_stage_done("normalize")
    assert (await client.put("/api/v1/projects/settings", json={"link_mode": "link_only"})).status_code == 200
    assert temp_project_store.get_stage_state()["normalize"]["status"] == "done"

    assert (await client.put("/api/v1/projects/settings", json={"seed": 7})).status_code == 200
    assert temp_project_store.get_stage_state()["training"]["status"] == "stale"


def _write_preset_parquets(res_dir: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(
        pa.table(
            {
                "unique_id": ["1", "2"],
                "first_name": ["Ada", "Bob"],
                "surname": ["Lovelace", "Builder"],
                "dob": ["1990-01-01", "1991-02-02"],
                "city": ["London", "Bristol"],
                "email": ["ada@example.com", "bob@example.com"],
                "cluster": ["c1", "c2"],
            }
        ),
        res_dir / "fake_1000.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "unique_id": ["h1", "h2"],
                "first_name": ["Ada", "Bob"],
                "surname": ["Smith", "Jones"],
                "dob": ["1850-01-01", "1851-02-02"],
                "birth_place": ["York", "Bath"],
                "postcode_fake": ["AB1 2CD", "EF3 4GH"],
                "occupation": ["Clerk", "Baker"],
                "gender": ["F", "M"],
                "cluster": ["hc1", "hc2"],
            }
        ),
        res_dir / "historical_50k.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "unique_id": ["u1", "u2", "u3", "u4"],
                "given_name": ["Ada", "Bob", "Ada", "Cal"],
                "surname": ["S", "J", "S", "K"],
                "date_of_birth": ["19900101", "19910202", "19900101", "19920303"],
                "postcode": ["1000", "2000", "1000", "3000"],
                "suburb": ["A", "B", "A", "C"],
                "street_number": ["1", "2", "1", "3"],
                "address_1": ["St1", "St2", "St1", "St3"],
                "soc_sec_id": ["11", "22", "11", "33"],
                "state": ["NSW", "VIC", "NSW", "QLD"],
                "cluster": ["c1", "c2", "c1", "c3"],
            }
        ),
        res_dir / "febrl3.parquet",
    )


@pytest.mark.asyncio
async def test_projects_query_tables_list_schema_and_cache_ttl(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify /tables listing types/counts/backends, DuckDB/SQLite schema columns, and @cache TTL bounds."""
    from typing import Literal, cast

    from fused_engine.api.routers.projects_query import list_tables
    from fused_engine.cache import invalidate_cache_sync

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE tbl_view_name (id INTEGER NOT NULL, label VARCHAR)")
    con.execute("CREATE VIEW v_plain AS SELECT 1 AS vcol")
    con.execute("CREATE TABLE src_prefixed_tbl (x INTEGER)")
    temp_project_store.update_table_count("tbl_view_name", 42)

    now = [100.0]
    invalidate_cache_sync()
    monkeypatch.setattr("fused_engine.cache.time.monotonic", lambda: now[0])
    try:
        duck_rows = (await client.get("/api/v1/tables", params={"backend": "duckdb"})).json()
        by_name = {r["name"]: r for r in duck_rows}
        assert by_name["tbl_view_name"] == {
            "name": "tbl_view_name",
            "type": "table",
            "backend": "duckdb",
            "approx_row_count": 42,
        }
        assert by_name["v_plain"]["type"] == "view"
        assert all(r["backend"] == "duckdb" for r in duck_rows)

        con.execute("CREATE TABLE tbl_after_cache (id INT)")
        now[0] = 159.5
        assert "tbl_after_cache" not in {
            r["name"] for r in (await client.get("/api/v1/tables", params={"backend": "duckdb"})).json()
        }
        now[0] = 160.5
        assert "tbl_after_cache" in {
            r["name"] for r in (await client.get("/api/v1/tables", params={"backend": "duckdb"})).json()
        }

        view_only = (await client.get("/api/v1/tables", params={"backend": "duckdb", "table_type": "view"})).json()
        assert [r["name"] for r in view_only] == ["v_plain"]
        non_interned_view = cast("Literal['table', 'view']", "".join(["v", "i", "e", "w"]))
        assert [
            r.name for r in list_tables(backend="duckdb", table_type=non_interned_view, store=temp_project_store)
        ] == ["v_plain"]

        sql_rows = (await client.get("/api/v1/tables", params={"backend": "sqlite"})).json()
        sql_by_name = {r["name"]: r for r in sql_rows}
        assert sql_by_name["jobs"] == {"name": "jobs", "type": "table", "backend": "sqlite", "approx_row_count": None}
        assert sql_by_name["labels_current"]["type"] == "view"

        now[0] = 100.0
        sch_duck = (await client.get("/api/v1/tables/tbl_view_name/schema")).json()
        cols_duck = {c["name"]: c for c in sch_duck["columns"]}
        assert cols_duck["id"] == {"name": "id", "type": "INTEGER", "nullable": False, "primary_key": False}
        assert cols_duck["label"] == {"name": "label", "type": "VARCHAR", "nullable": True, "primary_key": False}
        assert (await client.get("/api/v1/tables/prefixed_tbl/schema")).json()["table_name"] == "src_prefixed_tbl"

        con.execute("ALTER TABLE tbl_view_name ADD COLUMN extra_c INT")
        now[0] = 219.5
        assert [c["name"] for c in (await client.get("/api/v1/tables/tbl_view_name/schema")).json()["columns"]] == [
            "id",
            "label",
        ]
        now[0] = 220.5
        assert [c["name"] for c in (await client.get("/api/v1/tables/tbl_view_name/schema")).json()["columns"]] == [
            "id",
            "label",
            "extra_c",
        ]

        sch_sql = (await client.get("/api/v1/tables/jobs/schema")).json()
        cols_sql = {c["name"]: c for c in sch_sql["columns"]}
        assert cols_sql["id"] == {"name": "id", "type": "VARCHAR", "nullable": False, "primary_key": True}
        assert cols_sql["error"] == {"name": "error", "type": "TEXT", "nullable": True, "primary_key": False}
    finally:
        invalidate_cache_sync()


@pytest.mark.asyncio
async def test_projects_query_grid_clauses_and_offset_cap(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify grid offset cap boundary (10_000), empty/None filter clauses on DuckDB+SQLite, and require_col checks."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE grid_nulls (id INT, label VARCHAR); INSERT INTO grid_nulls VALUES (1, 'Alpha'), (2, NULL)"
    )

    r_cap_ok = await client.post(
        "/api/v1/grid/query", json={"table_name": "grid_nulls", "sort_col": "id", "offset": 10_000}
    )
    assert r_cap_ok.status_code == 200

    for f_col, f_val in (("label", ""), ("label", None), (None, "Alpha")):
        r_duck = await client.post(
            "/api/v1/grid/query", json={"table_name": "grid_nulls", "filter_col": f_col, "filter_val": f_val}
        )
        assert r_duck.status_code == 200
        assert r_duck.json()["total_rows"] == 2

    for payload in ({"table_name": "grid_nulls", "sort_col": "   "}, {"table_name": "grid_nulls", "filter_col": "   "}):
        r_bad = await client.post("/api/v1/grid/query", json=payload)
        assert r_bad.status_code == 400
        assert r_bad.json()["code"] == "INVALID_COLUMN_NAME"

    with temp_project_store.get_sqlite_session() as sess:
        sess.add(Job(id="j_sql_null_f", kind="profile", status="queued"))
        sess.commit()
    r_sql = await client.post(
        "/api/v1/grid/query", json={"table_name": "jobs", "filter_col": "kind", "filter_val": None}
    )
    assert r_sql.status_code == 200
    assert r_sql.json()["total_rows"] >= 1

    from typing import cast

    from fastapi import HTTPException

    from fused_engine.api.routers.projects_query import query_grid
    from fused_engine.schemas import GridQueryRequest

    with pytest.raises(HTTPException, match="Invalid sort direction"):
        query_grid(
            GridQueryRequest.model_construct(
                table_name="grid_nulls", limit=10, offset=0, sort_col="id", sort_dir=cast("Any", "sideways")
            ),
            store=temp_project_store,
        )


class _InterruptSpyCursor:
    def __init__(self, inner: Any, allow_finish: Any, state: dict[str, Any]) -> None:
        self._inner, self._allow_finish, self._state = inner, allow_finish, state

    def interrupt(self) -> None:
        self._state["interrupts"] += 1
        if self._state["interrupts"] >= 2:
            self._allow_finish.set()
        self._inner.interrupt()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _make_spy_event_cls(query_entered: Any, state: dict[str, Any], orig_event: Any) -> type[Any]:
    class _SpyEvent:
        def __init__(self) -> None:
            self._ev = orig_event()

        def set(self) -> None:
            self._ev.set()

        def wait(self, timeout: float | None = None) -> bool:
            if timeout is None:
                return bool(self._ev.wait(timeout))
            state["wait_calls"].append(timeout)
            if timeout == 1.0:
                query_entered.wait(timeout=2.0)
                return False
            return bool(self._ev.is_set())

        def __getattr__(self, name: str) -> Any:
            return getattr(self._ev, name)

    return _SpyEvent


def _make_spy_thread_cls(state: dict[str, Any]) -> type[Any]:
    import threading

    class _SpyThread(threading.Thread):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            state["daemons"].append(kwargs.get("daemon"))
            super().__init__(*args, **kwargs)

        def join(self, timeout: float | None = None) -> None:
            state["joins"].append(timeout)
            super().join(timeout=timeout)

    return _SpyThread


def _install_watchdog_spies(store: ProjectStore, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    import threading

    orig_event = threading.Event
    query_entered, allow_finish = orig_event(), orig_event()
    state: dict[str, Any] = {"interrupts": 0, "wait_calls": [], "daemons": [], "joins": []}
    import fused_engine.api.routers.projects_query as pq_router

    orig_open_console = pq_router._open_readonly_console_connection

    def _blocking_page(_c: Any, _s: str, _p: Any = None) -> tuple[list[str], list[dict[str, Any]]]:
        query_entered.set()
        allow_finish.wait(timeout=2.0)
        return ["v"], [{"v": 1}]

    monkeypatch.setattr(
        pq_router,
        "_open_readonly_console_connection",
        lambda s: _InterruptSpyCursor(orig_open_console(s), allow_finish, state),
    )
    monkeypatch.setattr(
        "fused_engine.api.routers.projects_query.threading.Event", _make_spy_event_cls(query_entered, state, orig_event)
    )
    monkeypatch.setattr("fused_engine.api.routers.projects_query.threading.Thread", _make_spy_thread_cls(state))
    monkeypatch.setattr("fused_engine.api.routers.projects_query.fetch_arrow_page", _blocking_page)
    return state


@pytest.mark.asyncio
async def test_projects_query_execute_watchdog_and_timing(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify duration_ms precision/subtraction and watchdog loop/daemon/join/wait behavior without sleeps."""
    from types import SimpleNamespace

    with monkeypatch.context() as mp:
        mp.setattr(
            "fused_engine.api.routers.projects_query.time",
            SimpleNamespace(perf_counter=iter([10.0, 25.123456]).__next__),
        )
        r_ok = await client.post("/api/v1/queries/execute", json={"sql": "SELECT 1 AS v"})
    assert r_ok.status_code == 200
    assert r_ok.json()["duration_ms"] == 15123.46

    spy = _install_watchdog_spies(temp_project_store, monkeypatch)
    r_to = await client.post("/api/v1/queries/execute", json={"sql": "SELECT 1 AS v", "timeout_s": 1.0})
    assert r_to.status_code == 400
    assert "timed out" in r_to.json()["detail"]
    assert spy["interrupts"] >= 2
    assert spy["wait_calls"][0] == 1.0
    assert 0.01 in spy["wait_calls"]
    assert spy["daemons"] == [True]
    assert spy["joins"] == [0.05]


@pytest.mark.asyncio
async def test_projects_query_dataset_not_found_and_canonical_dispatch(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify unknown dataset 404 remediation lists all presets, canonical dispatch, config keys, and stage updates."""
    import fused_engine.api.routers.projects_query.presets as presets_mod

    r_404 = await client.post("/api/v1/projects/datasets/nonexistent_ds/load")
    assert r_404.status_code == 404
    remediation = r_404.json()["remediation"]
    for ds_id in (
        "fake_1000",
        "febrl3",
        "febrl3_link_and_dedupe",
        "febrl4",
        "historical_50k",
        "transactions_origin_destination",
    ):
        assert ds_id in remediation

    res_dir = tmp_path / "res_bundle"
    res_dir.mkdir()
    _write_preset_parquets(res_dir)
    temp_project_store.update_config(
        lambda c: c.update({"sources": [{"name": "other_src", "truth_col": "keep_truth"}]})
    )
    temp_project_store.mark_stage_done("training")

    with (
        patch("fused_engine.api.routers.projects_query.resolve_resources_dir", return_value=res_dir),
        patch("fused_engine.profile.submit_profile_job", return_value="jp_std"),
    ):
        r_fake = await client.post("/api/v1/projects/datasets/fake_1000/load")
        assert r_fake.status_code == 200
        assert r_fake.json()["row_count"] == 2
        cfg = temp_project_store.read_config()
        by_src = {s["name"]: s for s in cfg["sources"]}
        assert by_src["other_src"]["truth_col"] == "keep_truth"
        assert by_src["fake_1000"]["truth_col"] == "cluster"
        assert by_src["fake_1000"]["file_path"] != "sources/fake_1000.parquet"
        for k in (
            "link_mode",
            "semantic_types",
            "macros",
            "blocking",
            "comparisons",
            "training_rules",
            "deterministic_matching_rules",
            "deterministic_recall",
        ):
            assert cfg.get(k)
        stages = temp_project_store.get_stage_state()
        assert stages["training"]["status"] == "stale"
        assert (stages["normalize"]["status"], stages["blocking"]["status"], stages["comparisons"]["status"]) == (
            "done",
            "done",
            "done",
        )
        assert temp_project_store.get_duckdb_connection().execute("SELECT COUNT(*) FROM norm_fake_1000").fetchone() == (
            2,
        )

        r_hist = await client.post("/api/v1/projects/datasets/historical_50k/load")
        assert r_hist.status_code == 200
        assert (r_hist.json()["sources"], r_hist.json()["row_count"]) == (["historical_50k"], 2)
        hist_src = next(s for s in temp_project_store.read_config()["sources"] if s["name"] == "historical_50k")
        assert hist_src["file_path"] != "sources/historical_50k.parquet"

        monkeypatch.setitem(
            presets_mod._CANONICAL_DATASET_IDS, "febrl3_link_and_dedupe", "".join(list("febrl3_link_and_dedupe"))
        )
        r_febrl = await client.post("/api/v1/projects/datasets/febrl3_link_and_dedupe/load")
        assert r_febrl.status_code == 200
        assert r_febrl.json()["sources"] == ["febrl3_a", "febrl3_b"]
        feb_src = next(s for s in temp_project_store.read_config()["sources"] if s["name"] == "febrl3_a")
        assert feb_src["file_path"] == "sources/febrl3_a.parquet"


@pytest.mark.asyncio
async def test_presets_store_lock_force_orphan_and_fallback_hex_dir(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify force=True job cancellation, prev-close before rmtree, ignore_errors=True, and 6-hex fallback dir."""
    import re
    import shutil

    del temp_project_store
    data_dir, res_dir = tmp_path / "data_force", tmp_path / "res_force"
    res_dir.mkdir()
    _write_preset_parquets(res_dir)
    monkeypatch.setenv("FUSED_DATA_DIR", str(data_dir))
    custom_dir = tmp_path / "custom_force_dir"

    try:
        with (
            patch("fused_engine.api.routers.projects_query.resolve_resources_dir", return_value=res_dir),
            patch("fused_engine.profile.submit_profile_job", return_value="jp_force"),
            patch("fused_engine.api.routers.projects_crud.job_manager.has_store_jobs", return_value=True),
            patch("fused_engine.api.routers.projects_crud.job_manager.cancel_store_jobs", return_value=True),
        ):
            r_custom = await client.post("/api/v1/projects/datasets/fake_1000/load", json={"path": str(custom_dir)})
            assert r_custom.status_code == 200

            r_def = await client.post("/api/v1/projects/datasets/fake_1000/load", json={"create_or_switch": True})
            assert r_def.status_code == 200
            default_dir = Path(r_def.json()["path"])
            prev_store = get_optional_store()
            assert prev_store is not None

            orphan = data_dir / "presets" / "preset_fake_1000_abcdef"
            orphan.mkdir(parents=True, exist_ok=True)
            seen_rmtree: list[tuple[Path, bool, bool]] = []
            real_rmtree = shutil.rmtree

            def _locked_rmtree(path: Any, ignore_errors: bool = False, *_a: Any, **_kw: Any) -> None:
                p = Path(path)
                seen_rmtree.append((p.resolve(), ignore_errors, prev_store.is_closed))
                if not ignore_errors:
                    raise PermissionError("locked")
                if p.resolve() == orphan.resolve():
                    real_rmtree(p, ignore_errors=True)

            monkeypatch.setattr("fused_engine.api.routers.projects_query.presets.shutil.rmtree", _locked_rmtree)
            r_fallback = await client.post("/api/v1/projects/datasets/fake_1000/load", json={"create_or_switch": True})
            assert r_fallback.status_code == 200
            fb_path = Path(r_fallback.json()["path"])
            assert fb_path.parent.resolve() == (data_dir / "presets").resolve()
            assert re.fullmatch(r"preset_fake_1000_[0-9a-f]{6}", fb_path.name)
            assert any(p == default_dir.resolve() and ign and closed for p, ign, closed in seen_rmtree)
            assert any(p == orphan.resolve() and ign for p, ign, _ in seen_rmtree)
    finally:
        if (cur := get_optional_store()) is not None:
            set_active_store(None)
            cur.close()


@pytest.mark.asyncio
async def test_presets_febrl3_split_parity_and_temp_cleanup(
    client: AsyncClient,
    temp_project_store: ProjectStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify febrl3 parity split (u1/u3 vs u2/u4), store.temp_dir usage, nested temp mkdir, and cleanup."""
    import logging
    import tempfile

    from fused_engine.ingest import IngestPipeline

    res_dir = tmp_path / "res_febrl_split"
    res_dir.mkdir()
    _write_preset_parquets(res_dir)
    ingested_parents: list[Path] = []
    orig_ingest = IngestPipeline.ingest_source

    def _spy_ingest(self: IngestPipeline, source_name: str, file_path: Any, **kwargs: Any) -> Any:
        ingested_parents.append(Path(file_path).parent.resolve())
        return orig_ingest(self, source_name=source_name, file_path=file_path, **kwargs)

    with (
        patch("fused_engine.api.routers.projects_query.resolve_resources_dir", return_value=res_dir),
        patch("fused_engine.profile.submit_profile_job", return_value="jp_split"),
        monkeypatch.context() as mp,
    ):
        mp.setattr(IngestPipeline, "ingest_source", _spy_ingest)
        r_load = await client.post("/api/v1/projects/datasets/febrl3_link_and_dedupe/load")
    assert r_load.status_code == 200
    assert ingested_parents == [temp_project_store.temp_dir.resolve(), temp_project_store.temp_dir.resolve()]
    assert list(temp_project_store.temp_dir.glob("febrl3_*.parquet")) == []

    r_a = await client.post(
        "/api/v1/grid/query", json={"table_name": "src_febrl3_a", "sort_col": "unique_id", "sort_dir": "asc"}
    )
    r_b = await client.post(
        "/api/v1/grid/query", json={"table_name": "src_febrl3_b", "sort_col": "unique_id", "sort_dir": "asc"}
    )
    assert [row["unique_id"] for row in r_a.json()["rows"]] == ["u1", "u3"]
    assert [row["unique_id"] for row in r_b.json()["rows"]] == ["u2", "u4"]

    mem_store = ProjectStore(":memory:", in_memory=True)
    mem_store.initialize_layout("MemNestedTmp")
    set_active_store(mem_store)
    try:
        nested_tmp = tmp_path / "missing_parent" / "sub_tmp"
        with (
            patch("fused_engine.api.routers.projects_query.resolve_resources_dir", return_value=res_dir),
            patch("fused_engine.profile.submit_profile_job", return_value="jp_mem"),
            monkeypatch.context() as mp,
        ):
            mp.setattr(tempfile, "gettempdir", lambda: str(nested_tmp))
            assert (await client.post("/api/v1/projects/datasets/febrl3_link_and_dedupe/load")).status_code == 200
        assert nested_tmp.is_dir()

        import duckdb

        (res_dir / "febrl3.parquet").write_text("not a parquet file", encoding="utf-8")
        with (
            caplog.at_level(logging.ERROR, logger="fused_engine.app"),
            patch("fused_engine.api.routers.projects_query.resolve_resources_dir", return_value=res_dir),
        ):
            r_corrupt = await client.post("/api/v1/projects/datasets/febrl3_link_and_dedupe/load")
        assert r_corrupt.status_code == 500
        assert any(rec.exc_info and isinstance(rec.exc_info[1], duckdb.InvalidInputException) for rec in caplog.records)
    finally:
        set_active_store(temp_project_store)
        mem_store.close()


@pytest.mark.asyncio
async def test_presets_norm_failure_logging_and_stage_isolation(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify norm failure logs exc_info, omits normalize from done stages, and preserves stages when ingest fails."""
    import logging

    import pyarrow as pa
    import pyarrow.parquet as pq

    import fused_engine.api.routers.projects_query.presets as presets_mod
    import fused_engine.presets as presets_cfg_mod

    assert presets_mod._materialize_preset_norm_tables(temp_project_store, [], {"macros": []}) is False

    res_dir = tmp_path / "res_bad_norm"
    res_dir.mkdir()
    pq.write_table(pa.table({"unique_id": ["1", "2"], "cluster": ["c1", "c2"]}), res_dir / "fake_1000.parquet")

    with (
        caplog.at_level(logging.DEBUG, logger="fused_engine.api.routers.projects_query.presets"),
        patch("fused_engine.api.routers.projects_query.resolve_resources_dir", return_value=res_dir),
        patch("fused_engine.normalize.materialize_source_norm", side_effect=RuntimeError("norm boom")),
        patch("fused_engine.profile.submit_profile_job", return_value="jp_bad_norm"),
    ):
        r_load = await client.post("/api/v1/projects/datasets/fake_1000/load")
    assert r_load.status_code == 200
    stages = temp_project_store.get_stage_state()
    assert stages["normalize"]["status"] != "done"
    assert (stages["blocking"]["status"], stages["comparisons"]["status"]) == ("done", "done")
    assert any(
        "Failed to materialize normalized table" in rec.message and rec.exc_info is not None for rec in caplog.records
    )

    temp_project_store.mark_stage_done("training")
    orig_mark = temp_project_store.mark_stage_done

    def _fail_ingest_mark(stage: Any, *, invalidate_downstream: bool = False, reason: str | None = None) -> Any:
        if stage == "ingest":
            raise RuntimeError("ingest mark failed")
        return orig_mark(stage, invalidate_downstream=invalidate_downstream, reason=reason)

    with (
        patch.object(temp_project_store, "mark_stage_done", side_effect=_fail_ingest_mark),
        patch("fused_engine.profile.submit_profile_job", return_value="jp_iso"),
    ):
        presets_mod._finalize_preset_stages(
            temp_project_store, "fake_1000", ["fake_1000"], presets_cfg_mod._PRESET_CONFIGS["fake_1000"]
        )
    assert temp_project_store.get_stage_state()["training"]["status"] == "done"


@pytest.mark.asyncio
async def test_w1b_sql_console_duckdb_sandbox_blocks_external_access_even_without_ast(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify SQL Console runs on a locked-down :memory: DuckDB connection that blocks external file/env access."""
    import contextlib

    import duckdb
    import sqlglot

    import fused_engine.api.routers.projects_query as pq_router
    from fused_engine.sqlutil import sql_str

    pq_path = temp_project_store.sources_dir / "people.parquet"
    temp_project_store.write_parquet_atomic(
        "SELECT 1 AS id, 'Ada' AS name UNION ALL SELECT 2 AS id, 'Grace' AS name", pq_path, mount_view_as="src_people"
    )
    outside_dir = tmp_path / "outside_secret_dir"
    outside_dir.mkdir()
    outside_csv = outside_dir / "secret.csv"
    outside_csv.write_text("k,v\n1,topsecret\n", encoding="utf-8")

    r_valid = await client.post("/api/v1/queries/execute", json={"sql": "SELECT id, name FROM src_people ORDER BY id"})
    assert r_valid.status_code == 200
    assert r_valid.json()["rows"] == [{"id": 1, "name": "Ada"}, {"id": 2, "name": "Grace"}]

    with monkeypatch.context() as mp:
        mp.setattr(pq_router, "validate_read_only_sql", lambda sql: sqlglot.parse_one(sql, read="duckdb"))
        r_csv = await client.post(
            "/api/v1/queries/execute", json={"sql": f"SELECT * FROM read_csv_auto({sql_str(outside_csv)})"}
        )
        assert r_csv.status_code == 400
        assert "Cannot access file" in r_csv.json()["detail"] or "Permission" in r_csv.json()["detail"]

        r_env = await client.post("/api/v1/queries/execute", json={"sql": "SELECT getenv('PATH') AS p"})
        assert r_env.status_code == 400

    with (
        contextlib.closing(pq_router._open_readonly_console_connection(temp_project_store)) as locked_con,
        pytest.raises(duckdb.InvalidInputException, match="configuration has been locked"),
    ):
        locked_con.execute("SET enable_external_access = true")

    mem_store = ProjectStore(":memory:", in_memory=True)
    mem_store.initialize_layout("MemSandbox")
    mem_store.get_duckdb_connection().execute("CREATE TABLE mem_tbl (id INT); INSERT INTO mem_tbl VALUES (7)")
    prev_store = temp_project_store
    set_active_store(mem_store)
    try:
        r_mem_ok = await client.post("/api/v1/queries/execute", json={"sql": "SELECT id FROM mem_tbl"})
        assert r_mem_ok.status_code == 200
        assert r_mem_ok.json()["rows"] == [{"id": 7}]

        with monkeypatch.context() as mp:
            mp.setattr(pq_router, "validate_read_only_sql", lambda sql: sqlglot.parse_one(sql, read="duckdb"))
            r_mem_csv = await client.post(
                "/api/v1/queries/execute", json={"sql": f"SELECT * FROM read_csv_auto({sql_str(outside_csv)})"}
            )
            assert r_mem_csv.status_code == 400
            r_mem_env = await client.post("/api/v1/queries/execute", json={"sql": "SELECT getenv('PATH') AS p"})
            assert r_mem_env.status_code == 400
    finally:
        set_active_store(prev_store)
        mem_store.close()


@pytest.mark.asyncio
async def test_w1b_sql_console_skips_internal_and_vanishing_base_tables(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify SQL Console skips __splink__/__fuse_tmp_ scratch tables and ignores transient base-table drop races."""
    import duckdb

    import fused_engine.api.routers.projects_query as pq_router

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE __splink__scratch (x INT); INSERT INTO __splink__scratch VALUES (1)")
    con.execute("CREATE TABLE __fuse_tmp_stage (x INT); INSERT INTO __fuse_tmp_stage VALUES (2)")
    con.execute("CREATE TABLE user_tbl (x INT); INSERT INTO user_tbl VALUES (9)")
    con.execute("CREATE TABLE vanishing_tbl (x INT); INSERT INTO vanishing_tbl VALUES (3)")

    assert (await client.post("/api/v1/queries/execute", json={"sql": "SELECT x FROM user_tbl"})).json()["rows"] == [
        {"x": 9}
    ]
    assert (
        await client.post("/api/v1/queries/execute", json={"sql": "SELECT * FROM __splink__scratch"})
    ).status_code == 400
    assert (
        await client.post("/api/v1/queries/execute", json={"sql": "SELECT * FROM __fuse_tmp_stage"})
    ).status_code == 400

    orig_get_cur = temp_project_store.get_duckdb_cursor

    class _VanishingCursor:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def table(self, name: str) -> Any:
            if name == "vanishing_tbl":
                raise duckdb.CatalogException("Table with name vanishing_tbl does not exist!")
            return self._inner.table(name)

        def __getattr__(self, attr: str) -> Any:
            return getattr(self._inner, attr)

    monkeypatch.setattr(temp_project_store, "get_duckdb_cursor", lambda: _VanishingCursor(orig_get_cur()))
    with monkeypatch.context():
        r_resilient = await client.post("/api/v1/queries/execute", json={"sql": "SELECT x FROM user_tbl"})
    assert r_resilient.status_code == 200
    assert r_resilient.json()["rows"] == [{"x": 9}]
    assert pq_router._copy_store_relations is not None
