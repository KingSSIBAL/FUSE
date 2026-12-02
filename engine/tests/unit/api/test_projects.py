"""Unit tests for Projects router endpoints and guards (/api/v1/projects/*, /tables/*, /grid/*, /queries/*)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch

import pytest

from fused_engine.api.deps import get_optional_store, set_active_store
from fused_engine.api.routers.projects import get_project_config, update_project_settings
from fused_engine.schemas import ProjectSettings
from fused_engine.storage.models import Job
from fused_engine.storage.store import ProjectLockError, ProjectStore

if TYPE_CHECKING:
    from pathlib import Path

    from httpx import AsyncClient


@pytest.mark.asyncio
async def test_relative_project_path_traversal_rejected_by_endpoints(client: AsyncClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify relative project paths cannot escape the managed projects directory via create or open endpoints."""
    monkeypatch.setenv("FUSED_DATA_DIR", str(tmp_path))
    for bad_path in ("../outside", "projects/../WebView2Data", "projects/..", "projects", ".", "C:relative", r"\\evil-smb\share\proj", r"\\.\C:\proj", "a" * 35_000):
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
        mock_pipe.ingest_source.side_effect = lambda source_name, file_path, unique_id_col: MagicMock(source_name=source_name, row_count=1)

        with (
            patch("fused_engine.api.routers.projects.resolve_resources_dir", return_value=tmp_path),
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
async def test_preset_load_preserves_open_store_on_error_invalidates_cache_and_commented_explain(client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path) -> None:
    """Verify preset load validates before closing open store, invalidates cache, and commented EXPLAIN succeeds."""
    bad_file = tmp_path / "not_a_dir.txt"
    bad_file.write_text("x", encoding="utf-8")

    r_file = await client.post("/api/v1/projects/datasets/fake_1000/load", params={"create_or_switch": "true"}, json={"create_or_switch": True, "path": str(bad_file)})
    assert r_file.status_code == 400
    assert r_file.json()["code"] == "INVALID_PROJECT_PATH"
    assert get_optional_store() is temp_project_store

    locked_dir = tmp_path / "locked_preset"
    locked_dir.mkdir()
    with patch("fused_engine.api.routers.projects.ProjectStore.open_project", side_effect=ProjectLockError("locked")):
        r_lock = await client.post("/api/v1/projects/datasets/fake_1000/load", params={"create_or_switch": "true"}, json={"create_or_switch": True, "path": str(locked_dir)})
    assert r_lock.status_code == 409
    assert r_lock.json()["code"] == "PROJECT_LOCKED"
    assert get_optional_store() is temp_project_store

    new_dir = tmp_path / "activated_proj"
    r_act = await client.post("/api/v1/projects/create", json={"path": str(new_dir), "name": "Activated Proj"})
    assert r_act.status_code == 200
    assert (await client.post("/api/v1/projects", json={"path": str(tmp_path / "dead_alias"), "name": "Dead"})).status_code in (404, 405)
    try:
        active_store = get_optional_store()
        assert active_store is not None
        assert active_store.read_config()["name"] == "Activated Proj"
    finally:
        set_active_store(temp_project_store)

    with patch("fused_engine.api.routers.projects.invalidate_cache_sync") as mock_inv, patch("fused_engine.profile.submit_profile_job", return_value="job_prof_preset") as mock_prof:
        r_load = await client.post("/api/v1/projects/datasets/fake_1000/load")
        assert r_load.status_code == 200
        mock_inv.assert_called()
        mock_prof.assert_called_once()

    for sql_stmt in ("-- leading comment\nEXPLAIN SELECT 1 AS x", "/* block */ EXPLAIN SELECT 1 AS x"):
        r_q = await client.post("/api/v1/queries/execute", json={"sql": sql_stmt})
        assert r_q.status_code == 200


def test_update_project_settings_normalizes_and_maps_link_mode(temp_project_store: ProjectStore) -> None:
    """Verify update_project_settings strips whitespace and maps link_dedupe -> link_and_dedupe."""
    for raw, expected in ((" link_only ", "link_only"), ("link_dedupe", "link_and_dedupe"), ("dedupe_only", "dedupe_only")):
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
async def test_preset_load_rejects_whitespace_path_without_cwd_write(client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify whitespace-only body.path is rejected with 400 INVALID_PROJECT_PATH without writing project files to CWD."""
    cwd_probe = tmp_path / "cwd_probe"
    cwd_probe.mkdir()
    monkeypatch.chdir(cwd_probe)

    for blank in ("   ", "\t\n"):
        for create_or_switch in (False, True):
            r = await client.post("/api/v1/projects/datasets/fake_1000/load", params={"create_or_switch": str(create_or_switch).lower()}, json={"create_or_switch": create_or_switch, "path": blank})
            assert r.status_code == 400
            assert r.json()["code"] == "INVALID_PROJECT_PATH"
            assert get_optional_store() is temp_project_store

    assert not any(cwd_probe.iterdir())


@pytest.mark.asyncio
async def test_update_project_settings_governor_overrides_and_charts_cache_invalidation(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify PUT /api/v1/projects/settings sets/clears governor overrides and invalidates charts cache."""
    cases: list[tuple[dict[str, Any], int | None, int | None, dict[str, Any]]] = [
        ({"governor_memory_limit_mb": 1024, "governor_threads": 4}, 1024 * 1024 * 1024, 4, {"governor_memory_limit_mb": 1024, "governor_threads": 4}),
        ({"link_mode": "link_only"}, 1024 * 1024 * 1024, 4, {"governor_memory_limit_mb": 1024, "governor_threads": 4, "link_mode": "link_only"}),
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
    temp_project_store.write_config({**temp_project_store.read_config(), "macros": None, "comparisons": None, "blocking": None, "sources": None})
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
async def test_null_sources_profile_null_name_force_switch_drain_and_preset_invalidation(client: AsyncClient, temp_project_store: ProjectStore) -> None:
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
        patch("fused_engine.api.routers.projects.job_manager.cancel_job") as mock_cancel,
        patch("fused_engine.api.routers.projects.job_manager.cancel_store_jobs", return_value=False) as mock_drain,
        patch.object(temp_project_store, "close", side_effect=AssertionError("must not close undrained store")),
    ):
        r_preset1 = await client.post("/api/v1/projects/datasets/fake_1000/load", params={"create_or_switch": "true"})
        assert r_preset1.status_code == 409
        assert r_preset1.json()["code"] == "ACTIVE_JOB_RUNNING"

        r_preset2 = await client.post("/api/v1/projects/datasets/historical_50k/load", params={"create_or_switch": "true"})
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
    r_comment = await client.post("/api/v1/queries/execute", json={"sql": "SELECT 1 AS num -- trailing line comment without newline"})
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
    assert con.execute("SELECT table_name FROM information_schema.tables WHERE table_name IN ('pwned_exec', 'pwned_into')").fetchall() == []


@pytest.mark.asyncio
async def test_grid_query_filter_offset_cap_and_sqlite_fallback(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify POST /api/v1/grid/query filtering, SORTED_OFFSET_CAP_EXCEEDED, invalid filter_col, and SQLite table fallback."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE grid_items (id INT, label VARCHAR); INSERT INTO grid_items VALUES (1, 'Alpha Item'), (2, 'Beta Row'), (3, 'alpha second')")

    r_duck = await client.post("/api/v1/grid/query", json={"table_name": "grid_items", "filter_col": "label", "filter_val": "ALPHA", "sort_col": "id", "sort_dir": "desc", "limit": 10, "offset": 0})
    assert r_duck.status_code == 200
    assert r_duck.json()["total_rows"] == 2
    assert r_duck.json()["rows"] == [{"id": 3, "label": "alpha second"}, {"id": 1, "label": "Alpha Item"}]

    r_bad_col = await client.post("/api/v1/grid/query", json={"table_name": "grid_items", "filter_col": "no_such_col", "filter_val": "x"})
    assert r_bad_col.status_code == 400

    r_cap = await client.post("/api/v1/grid/query", json={"table_name": "grid_items", "sort_col": "id", "offset": 10_001})
    assert r_cap.status_code == 400
    assert r_cap.json()["code"] == "SORTED_OFFSET_CAP_EXCEEDED"

    with temp_project_store.get_sqlite_session() as sess:
        sess.add_all([Job(id="j_1", kind="profile", status="done"), Job(id="j_2", kind="train", status="failed"), Job(id="j_3", kind="profile", status="queued")])
        sess.commit()

    r_schema = await client.get("/api/v1/tables/jobs/schema")
    assert r_schema.status_code == 200
    assert r_schema.json()["backend"] == "sqlite"
    assert any(c["name"] == "id" and c["primary_key"] for c in r_schema.json()["columns"])

    assert (await client.get("/api/v1/tables/jobs/stats")).status_code == 404
    assert (await client.get("/api/v1/tables/jobs")).status_code == 404
    assert (await client.get("/api/v1/tables/jobs/preview")).status_code == 404

    r_sql = await client.post("/api/v1/grid/query", json={"table_name": "jobs", "filter_col": "kind", "filter_val": "PROF", "sort_col": "id", "sort_dir": "asc", "limit": 1, "offset": 1})
    assert r_sql.status_code == 200
    assert r_sql.json()["total_rows"] == 2
    assert [row["id"] for row in r_sql.json()["rows"]] == ["j_3"]


@pytest.mark.asyncio
async def test_relative_project_path_recent_projects_metadata_and_sql_403(client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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

    r_rel = await client.post("/api/v1/projects/create", json={"name": "Rel Customer Proj", "path": "projects/rel_customer_proj", "description": "desc"})
    expected_proj_dir = (data_dir / "projects" / "rel_customer_proj").resolve()
    assert r_rel.status_code == 200
    assert r_rel.json()["path"] == str(expected_proj_dir)
    assert expected_proj_dir.is_dir()
    assert not any(cwd_dir.iterdir())

    active = get_optional_store()
    assert active is not None
    active.write_config({**active.read_config(), "link_mode": "link_only", "sources": [{"name": "s1", "row_count": 42, "columns": ["id", "name"]}]})
    active.mark_stage_done("ingest")
    active.mark_stage_done("normalize")
    with active.get_sqlite_session() as sess:
        sess.add_all([LabelSet(id="ls1", name="Human", kind="human"), ModelVersion(version="v1", kind="em", applied=True, settings_json={"link_type": "link_only"})])
        sess.flush()
        sess.add(Label(id="lb1", label_set_id="ls1", uid_l="1", src_l="s1", uid_r="2", src_r="s1", clerical_match_score=1.0, reviewer="ana", queue_source="manual"))
        sess.commit()

    st_open = (await client.get("/api/v1/projects/status")).json()
    assert (st_open["labels_count"], st_open["total_rows"], st_open["is_normalized"], st_open["active_model_version"], st_open["is_model_applied"]) == (1, 42, True, "v1", True)

    active.invalidate_downstream_stages("ingest", reason="Macros edited")
    assert (await client.get("/api/v1/projects/status")).json()["is_normalized"] is False
    assert (await client.post("/api/v1/projects/close")).status_code == 200

    recents = (await client.get("/api/v1/projects")).json()
    assert len(recents) == 1
    card = recents[0]
    assert (card["path"], card["link_mode"], card["row_count"], card["label_count"], card["has_sources"], card["is_normalized"], card["active_model_version"]) == (str(expected_proj_dir), "link_only", 42, 1, True, False, "v1")
    assert card["updated_at"] is not None

    assert (await client.post("/api/v1/projects/open", json={"path": "  "})).status_code == 422
    assert (await client.post("/api/v1/projects/open", json={"path": str(tmp_path / "missing_sqlite_dir")})).status_code == 404
    reopened = await client.post("/api/v1/projects/open", json={"path": "projects/rel_customer_proj"})
    assert reopened.status_code == 200
    assert reopened.json()["path"] == str(expected_proj_dir)
    assert (await client.post("/api/v1/projects/close")).status_code == 200

    shutil.rmtree(expected_proj_dir)
    assert (await client.get("/api/v1/projects")).json() == []
    set_active_store(temp_project_store)


@pytest.mark.asyncio
async def test_preset_load_active_job_guard_and_default_dir_reuse(client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify datasets/{id}/load checks active jobs before creating custom folders and reuses default preset dir without hex leaks."""
    data_dir = tmp_path / "fuse_preset_appdata"
    monkeypatch.setenv("FUSED_DATA_DIR", str(data_dir))
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(Job(id="j_busy_custom", kind="score_full", status="running"))
        sess.commit()
    custom_preset_target = tmp_path / "custom_preset_clean"
    with patch("fused_engine.api.routers.projects.job_manager.cancel_job"), patch("fused_engine.api.routers.projects.job_manager.cancel_store_jobs", return_value=False):
        r_busy = await client.post("/api/v1/projects/datasets/fake_1000/load", params={"create_or_switch": "true"}, json={"create_or_switch": True, "path": str(custom_preset_target)})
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
async def test_update_project_settings_seed_staleness_caches_and_corrupt_yaml_seed(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify seed changes mark training..export stale, invalidate charts+profile caches, and tolerate corrupt/out-of-range YAML seeds."""
    from fused_engine.cache import cache, invalidate_cache_sync

    all_stages = ("ingest", "normalize", "blocking", "comparisons", "training", "predict", "review", "dashboard", "outputs", "export")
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
async def test_closed_project_summary_prefers_sqlite_over_stale_yaml(client: AsyncClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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
async def test_closed_project_summary_handles_hash_and_percent_in_path(client: AsyncClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify GET /api/v1/projects opens read-only SQLite via file URI when folder name contains # and %."""
    monkeypatch.setenv("FUSED_DATA_DIR", str(tmp_path / "data_special"))
    proj_dir = tmp_path / "Proj #1 %20"
    assert (await client.post("/api/v1/projects/create", json={"name": "Hash Percent Canonical", "path": str(proj_dir)})).status_code == 200
    assert (await client.put("/api/v1/projects/settings", json={"link_mode": "link_only"})).status_code == 200
    assert (await client.post("/api/v1/projects/close")).status_code == 200
    (proj_dir / "project.yaml").write_text("name: Stale Fallback\nlink_mode: dedupe_only\n", encoding="utf-8")

    items = (await client.get("/api/v1/projects")).json()
    match = next(x for x in items if x["path"] == str(proj_dir.resolve()))
    assert match["name"] == "Hash Percent Canonical"
    assert match["link_mode"] == "link_only"
