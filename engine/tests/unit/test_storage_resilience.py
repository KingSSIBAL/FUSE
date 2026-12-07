"""Unit tests for PR 0.5-02 storage & crash-resilience foundation."""

from __future__ import annotations

import errno
import json
import shutil
import sqlite3
import threading
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.exc import DatabaseError, OperationalError

import fused_engine.storage.database as sdb
from fused_engine.app import create_app
from fused_engine.errors import FuseProblemError
from fused_engine.ingest import IngestPipeline, get_source_preview
from fused_engine.jobs.context import JobContext
from fused_engine.schemas import (
    LttConfig,
    MetablockingConfig,
    ProjectConfigV1,
    SurvivorshipConfig,
    upcast_project_config,
)
from fused_engine.storage.manifest import (
    CURRENT_FORMAT_VERSION,
    MANIFEST_FILENAME,
    parse_semver,
    validate_or_create_manifest,
)
from fused_engine.storage.models import ClusterTombstone, Job, JobCheckpoint
from fused_engine.storage.store import ProjectStore, duckdb_platform_dir


@pytest.mark.parametrize(
    ("plat", "mach", "expected"),
    [
        ("win32", "AMD64", "windows_amd64"),
        ("darwin", "arm64", "osx_arm64"),
        ("darwin", "x86_64", "osx_amd64"),
        ("linux", "aarch64", "linux_arm64"),
        ("linux", "x86_64", "linux_amd64"),
    ],
)
def test_duckdb_platform_dir_mapping(monkeypatch: pytest.MonkeyPatch, plat: str, mach: str, expected: str) -> None:
    import platform
    import sys

    monkeypatch.setattr(sys, "platform", plat)
    monkeypatch.setattr(platform, "machine", lambda: mach)
    assert duckdb_platform_dir() == expected


def test_manifest_creation_and_fail_closed_on_newer_versions(tmp_path: Path) -> None:
    proj = tmp_path / "new_proj"
    with ProjectStore.open_project(proj, project_name="Manifest Test") as st:
        mpath = proj / MANIFEST_FILENAME
        assert mpath.is_file()
        data = json.loads(mpath.read_text(encoding="utf-8"))
        assert data["format_version"] == CURRENT_FORMAT_VERSION
        assert data["schema_version"] == sdb.CURRENT_SCHEMA_VERSION
        assert st.manifest_path == mpath

    for newer in ("1.0.1", "1.1.0", "2.0.0"):
        bad_proj = tmp_path / f"proj_{newer.replace('.', '_')}"
        bad_proj.mkdir()
        (bad_proj / MANIFEST_FILENAME).write_text(
            json.dumps({"format_version": newer, "app_version": newer, "schema_version": "2.0.0"}), encoding="utf-8"
        )
        with pytest.raises(FuseProblemError) as exc_info:
            ProjectStore.open_project(bad_proj)
        assert exc_info.value.status_code == 409
        assert exc_info.value.code == "PROJECT_FORMAT_NEWER_THAN_APP"
        assert not (bad_proj / "project.sqlite").exists()

    corrupt_proj = tmp_path / "corrupt_manifest"
    corrupt_proj.mkdir()
    (corrupt_proj / MANIFEST_FILENAME).write_text("{not-json", encoding="utf-8")
    with pytest.raises(FuseProblemError) as c_exc:
        validate_or_create_manifest(corrupt_proj, schema_version=sdb.CURRENT_SCHEMA_VERSION)
    assert c_exc.value.code == "PROJECT_MANIFEST_INVALID"

    bad_type = tmp_path / "bad_type_manifest"
    bad_type.mkdir()
    (bad_type / MANIFEST_FILENAME).write_text(json.dumps({"format_version": 123}), encoding="utf-8")
    with pytest.raises(FuseProblemError) as t_exc:
        validate_or_create_manifest(bad_type, schema_version=sdb.CURRENT_SCHEMA_VERSION)
    assert t_exc.value.code == "PROJECT_MANIFEST_INVALID"

    with pytest.raises(FuseProblemError) as sv_exc:
        parse_semver("0.5.beta")
    assert sv_exc.value.code == "PROJECT_MANIFEST_INVALID"


def test_project_config_v1_and_v04_upcaster() -> None:
    legacy_v04: dict[str, Any] = {
        "name": None,
        "description": None,
        "link_mode": None,
        "sources": None,
        "macros": [],
        "blocking": [],
        "comparisons": [],
        "semantic_types": None,
        "default_reviewer": None,
        "seed": None,
        "legacy_unknown_v04_flag": True,
    }
    cfg = upcast_project_config(legacy_v04)
    assert isinstance(cfg, ProjectConfigV1)
    assert cfg.schema_version == "1.0.0"
    for leg_ver in ("0.3.0", "0.4.0", "0.5.0", "1.0.0"):
        assert upcast_project_config({"schema_version": leg_ver, "name": "Up"}).schema_version == "1.0.0"
    assert cfg.name == "Untitled Project"
    assert cfg.description == ""
    assert cfg.link_mode == "dedupe"
    assert cfg.sources == []
    assert cfg.semantic_types == {}
    assert cfg.default_reviewer == "reviewer"
    assert cfg.seed == 42
    assert cfg.metablocking is None
    assert cfg.ltt is None
    assert cfg.survivorship is None

    with_waves = ProjectConfigV1(
        name="Wave23",
        metablocking=MetablockingConfig(enabled=True, weighting_scheme="jaccard", pruning_method="cep", top_k=10),
        ltt=LttConfig(enabled=True, lower_threshold=-2.0, upper_threshold=5.0, alpha=0.05),
        survivorship=SurvivorshipConfig(enabled=True, default_strategy="source_priority", source_priority=["a", "b"]),
    )
    assert with_waves.metablocking is not None
    assert with_waves.metablocking.top_k == 10
    assert with_waves.ltt is not None
    assert with_waves.ltt.alpha == 0.05
    assert with_waves.survivorship is not None
    assert with_waves.survivorship.source_priority == ["a", "b"]

    with pytest.raises(ValidationError):
        ProjectConfigV1.model_validate({"name": "Strict", "unexpected_key": 1})

    with pytest.raises(ValueError, match="Unsupported project config schema_version"):
        upcast_project_config({"schema_version": "0.6.0", "name": "Future"})


def _create_v12_db(db_path: Path) -> None:
    raw = sqlite3.connect(str(db_path))
    raw.executescript(
        "CREATE TABLE meta (id INT PRIMARY KEY, schema_version VARCHAR NOT NULL, fused_version VARCHAR NOT NULL, "
        "draft_config_json JSON NOT NULL, stage_state_json JSON NOT NULL, table_counts_json JSON NOT NULL, "
        "created_at DATETIME NOT NULL, updated_at DATETIME NOT NULL); "
        "INSERT INTO meta VALUES (1,'1.2.0','0.4.0','{}','{}','{}','2026-01-01T00:00:00Z','2026-01-01T00:00:00Z');"
    )
    raw.close()


def test_migration_120_to_130_and_fail_closed_backup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_fail = tmp_path / "fail_closed" / "project.sqlite"
    db_fail.parent.mkdir()
    _create_v12_db(db_fail)
    monkeypatch.setattr(
        sdb, "backup_sqlite", lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.ENOSPC, "No space left"))
    )
    eng_fail = sdb.create_sqlite_engine(db_fail)
    try:
        with pytest.raises(FuseProblemError) as exc_info:
            sdb.run_migrations(eng_fail, db_fail)
        assert exc_info.value.code == "MIGRATION_BACKUP_FAILED"
        with eng_fail.connect() as conn:
            assert conn.execute(text("SELECT schema_version FROM meta WHERE id = 1")).scalar() == "1.2.0"
            tbl = conn.execute(
                text("SELECT name FROM sqlite_master WHERE type='table' AND name='cluster_tombstones'")
            ).fetchone()
            assert tbl is None
    finally:
        eng_fail.dispose()

    monkeypatch.undo()
    db_ok = tmp_path / "ok_migrate" / "project.sqlite"
    db_ok.parent.mkdir()
    _create_v12_db(db_ok)
    eng_ok = sdb.create_sqlite_engine(db_ok)
    try:
        assert sdb.run_migrations(eng_ok, db_ok) == "1.3.0"
        assert db_ok.with_name("project.sqlite.pre_migrate.bak").is_file()
        with eng_ok.connect() as conn:
            cols = {str(r[1]) for r in conn.execute(text("PRAGMA table_info(cluster_tombstones)")).fetchall()}
            assert {"id", "old_cluster_id", "new_cluster_id", "event_type", "batch_id", "created_at"} <= cols
        # Idempotent re-run
        assert sdb.run_migrations(eng_ok, db_ok) == "1.3.0"
        sf = sdb.create_session_factory(eng_ok)
        with sf() as sess:
            sess.add(ClusterTombstone(old_cluster_id="c1", new_cluster_id="c2", event_type="merge", batch_id="b1"))
            sess.add(ClusterTombstone(old_cluster_id="c3", new_cluster_id=None, event_type="retire", batch_id="b1"))
            sess.commit()
            rows = sess.query(ClusterTombstone).all()
            assert len(rows) == 2
    finally:
        eng_ok.dispose()


def test_wal_checkpoint_truncate_on_clean_close(tmp_path: Path) -> None:
    proj = tmp_path / "wal_proj"
    st = ProjectStore.open_project(proj, project_name="WAL Test")
    st.write_config({**st.read_config(), "description": "trigger wal write"})
    wal_file = proj / "project.sqlite-wal"
    eng = st.get_sqlite_engine()
    executed_sql: list[str] = []
    orig_connect = eng.connect

    def _spy_connect(*args: Any, **kwargs: Any) -> Any:
        conn = orig_connect(*args, **kwargs)
        orig_exec = conn.execute

        def _exec(stmt: Any, *a: Any, **kw: Any) -> Any:
            executed_sql.append(str(stmt))
            return orig_exec(stmt, *a, **kw)

        conn.execute = _exec  # type: ignore[method-assign,assignment]
        return conn

    with patch.object(eng, "connect", side_effect=_spy_connect):
        st.close()
    assert any("PRAGMA wal_checkpoint(TRUNCATE)" in q for q in executed_sql)
    assert not wal_file.exists() or wal_file.stat().st_size == 0


def test_disk_full_maps_to_rfc9457_507() -> None:
    mini = create_app()

    @mini.get("/enospc")
    async def _enospc() -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    @mini.get("/sqlite-full-op")
    async def _sqlite_full_op() -> None:
        orig = sqlite3.OperationalError("database or disk is full")
        raise OperationalError("INSERT", {}, orig)

    @mini.get("/sqlite-full-db")
    async def _sqlite_full_db() -> None:
        class _FakeErr(Exception):
            sqlite_errorname = "SQLITE_FULL"
            sqlite_errorcode = 13

        raise DatabaseError("COMMIT", {}, _FakeErr("disk full"))

    client = TestClient(mini, base_url="http://127.0.0.1", raise_server_exceptions=False)
    for route in ("/enospc", "/sqlite-full-op", "/sqlite-full-db"):
        resp = client.get(route)
        assert resp.status_code == 507
        assert resp.headers["content-type"].startswith("application/problem+json")
        body = resp.json()
        assert body["status"] == 507
        assert body["code"] == "DISK_FULL"
        assert body["title"] == "Insufficient Storage"


def test_portable_project_move_preserves_checkpoints_and_views(tmp_path: Path) -> None:
    src_csv = tmp_path / "external_people.csv"
    src_csv.write_text("unique_id,name\n1,Alice\n2,Bob\n", encoding="utf-8")

    orig_dir = tmp_path / "project_orig"
    moved_dir = tmp_path / "moved_location" / "project_relocated"
    moved_dir.parent.mkdir(parents=True)

    with ProjectStore.open_project(orig_dir, project_name="Portable") as st1:
        with st1.get_sqlite_session() as s:
            job = Job(id="job_move_1", kind="ingest", status="running")
            s.add(job)
        ctx1 = JobContext(job_id="job_move_1", kind="ingest", params={}, store=st1, cancel_flag=threading.Event())
        IngestPipeline(st1).ingest_source("people", src_csv, unique_id_col="unique_id", job_ctx=ctx1)

        # Also record a checkpoint using an absolute path inside project_dir + a legacy absolute path outside
        cache_pq = st1.cache_dir / "clusters_v1.parquet"
        pq.write_table(pa.table({"cluster_id": ["c1", "c2"]}), cache_pq)
        ctx1.record_checkpoint("cluster", "main", str(cache_pq), row_count=2, duration_ms=10)
        ctx1.record_checkpoint("rel_input", "k1", r"cache\clusters_v1.parquet", row_count=2, duration_ms=5)
        ctx1.record_checkpoint("ext_abs", "k2", str(src_csv), row_count=2, duration_ms=5)

        with st1.get_sqlite_session() as s:
            cps = s.query(JobCheckpoint).filter_by(job_id="job_move_1").all()
            by_step = {c.step: c.output_path for c in cps}
            assert by_step["convert"] == "sources/people.parquet"
            assert by_step["register"] == "project.sqlite"
            assert by_step["cluster"] == "cache/clusters_v1.parquet"
            assert by_step["rel_input"] == "cache/clusters_v1.parquet"
            assert by_step["ext_abs"] == str(src_csv)
            assert not Path(by_step["convert"]).is_absolute()

        cfg = st1.read_config()
        assert cfg["sources"][0]["parquet_path"] == "sources/people.parquet"

    shutil.move(str(orig_dir), str(moved_dir))

    with ProjectStore.open_project(moved_dir) as st2:
        ctx2 = JobContext(job_id="job_move_1", kind="ingest", params={}, store=st2, cancel_flag=threading.Event())
        assert ctx2.is_checkpoint_done("convert", "people") is True
        assert ctx2.is_checkpoint_done("cluster", "main") is True
        assert "src_people" in st2.hydrated_views
        assert "clusters" in st2.hydrated_views
        con = st2.get_duckdb_connection()
        assert con.execute("SELECT COUNT(*) FROM src_people").fetchone() == (2,)
        assert con.execute("SELECT COUNT(*) FROM clusters").fetchone() == (2,)


def test_legacy_v04_open_project_manifest_written_only_after_migration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    legacy_dir = tmp_path / "legacy_v04_proj"
    legacy_dir.mkdir()
    _create_v12_db(legacy_dir / "project.sqlite")
    assert not (legacy_dir / MANIFEST_FILENAME).exists()

    monkeypatch.setattr(
        sdb, "backup_sqlite", lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.ENOSPC, "No space left"))
    )
    with pytest.raises(FuseProblemError) as fail_exc:
        ProjectStore.open_project(legacy_dir)
    assert fail_exc.value.code == "MIGRATION_BACKUP_FAILED"
    assert not (legacy_dir / MANIFEST_FILENAME).exists()

    monkeypatch.undo()
    with ProjectStore.open_project(legacy_dir) as st:
        mpath = legacy_dir / MANIFEST_FILENAME
        assert mpath.is_file()
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        assert manifest["format_version"] == CURRENT_FORMAT_VERSION
        assert manifest["schema_version"] == "1.3.0"
        with st.get_sqlite_engine().connect() as conn:
            assert conn.execute(text("SELECT schema_version FROM meta WHERE id = 1")).scalar() == "1.3.0"
            assert (
                conn.execute(
                    text("SELECT name FROM sqlite_master WHERE type='table' AND name='cluster_tombstones'")
                ).fetchone()
                is not None
            )


def test_preview_fallback_resolves_relative_file_path_outside_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other_cwd = tmp_path / "unrelated_cwd"
    other_cwd.mkdir()
    proj_dir = tmp_path / "rel_preview_proj"

    with ProjectStore.open_project(proj_dir, project_name="RelPreview") as st:
        raw_dir = proj_dir / "raw_inputs"
        raw_dir.mkdir()
        in_proj_csv = raw_dir / "customers.csv"
        in_proj_csv.write_text("unique_id,name\n1,Alice\n2,Bob\n", encoding="utf-8")
        IngestPipeline(st).ingest_source("customers", in_proj_csv, unique_id_col="unique_id")
        cfg = st.read_config()
        assert cfg["sources"][0]["file_path"] == "raw_inputs/customers.csv"

        # Drop mounted view and delete materialized parquet so preview must fall back to catalog file_path
        con = st.get_duckdb_connection()
        con.execute('DROP VIEW IF EXISTS "src_customers"')
        (st.sources_dir / "customers.parquet").unlink()

        monkeypatch.chdir(other_cwd)
        preview = get_source_preview(st, source_name="customers", limit=10)
        assert len(preview.rows) == 2
        assert preview.rows[0]["name"] == "Alice"


def test_json_blob_upcasters_and_path_normalization(tmp_path: Path) -> None:
    """Verify explicit Meta/ModelVersion JSON blob upcasters and POSIX path normalization."""
    from fused_engine.storage.manifest import (
        normalize_project_rel_posix,
        upcast_meta_payloads,
        upcast_model_version_payloads,
    )

    proj = tmp_path / "upcast_proj"
    (proj / "sources").mkdir(parents=True)
    pq_src = proj / "sources" / "people.parquet"
    pq.write_table(pa.table({"unique_id": [1]}), pq_src)

    assert normalize_project_rel_posix("", proj) == ""
    assert normalize_project_rel_posix(":memory:", proj) == ":memory:"
    assert normalize_project_rel_posix("virtual_table", proj) == "virtual_table"
    assert normalize_project_rel_posix(r".\sources\people.parquet", proj) == "sources/people.parquet"
    assert normalize_project_rel_posix(str(pq_src), proj) == "sources/people.parquet"
    assert (
        normalize_project_rel_posix(r"C:\old_machine\old_proj\sources\people.parquet", proj) == "sources/people.parquet"
    )
    ext = tmp_path / "external.csv"
    assert normalize_project_rel_posix(str(ext), proj) == str(ext)

    cfg, stage, counts = upcast_meta_payloads(
        {"name": None, "sources": [{"name": "people", "path": r"sources\people.parquet"}, "raw_str"]},
        '{"ingest": {"status": "done"}}',
        {"src_people": "4", "bad_bool": True, "bad_none": None, "bad_str": "nan"},
        project_dir=proj,
    )
    assert cfg["schema_version"] == "1.0.0"
    assert cfg["name"] == "Untitled Project"
    assert cfg["sources"][0]["path"] == "sources/people.parquet"
    assert stage["ingest"]["status"] == "done"
    assert counts == {"src_people": 4}

    with pytest.raises(FuseProblemError) as bad_cfg_exc:
        upcast_meta_payloads({"schema_version": "2.0.0"}, {}, {})
    assert bad_cfg_exc.value.code == "PROJECT_SCHEMA_NEWER_THAN_APP"

    sdict, mdict, ldict = upcast_model_version_payloads(
        {"link_type": "link_dedupe"}, {"f1": 0.9}, {"schema_version": "1.1.0", "tool": "FUSE"}
    )
    assert sdict == {"link_type": "link_and_dedupe", "__fuse_splink_version": "5.0.0"}
    assert mdict == {"f1": 0.9, "schema_version": "1.0.0"}
    assert ldict == {"schema_version": "1.1.0", "tool": "FUSE"}

    bad_cases: tuple[tuple[dict[str, Any], dict[str, Any], dict[str, Any]], ...] = (
        ({"__fuse_splink_version": "6.0.0"}, {}, {}),
        ({}, {"schema_version": "2.0.0"}, {}),
        ({}, {}, {"schema_version": "2.0.0"}),
    )
    for args in bad_cases:
        with pytest.raises(FuseProblemError) as exc_info:
            upcast_model_version_payloads(*args)
        assert exc_info.value.code == "PROJECT_SCHEMA_NEWER_THAN_APP"

    upcast_cfg = upcast_project_config(
        {
            "sources": [
                {"name": "s1", "path": r".\sources\people.parquet", "parquet_path": str(pq_src), "file_path": ""},
                {"name": "s2", "path": str(ext)},
            ]
        },
        project_dir=proj,
    )
    assert upcast_cfg.sources[0].path == "sources/people.parquet"
    assert upcast_cfg.sources[0].parquet_path == "sources/people.parquet"
    assert upcast_cfg.sources[0].file_path == ""
    assert upcast_cfg.sources[1].path == str(ext)
    assert upcast_project_config({"sources": [{"name": "s3", "path": str(ext)}]}).sources[0].path == str(ext)
    with pytest.raises(ValueError, match="Unsupported project config schema_version"):
        upcast_project_config({"schema_version": "0.5.beta"})


def test_pool_parquet_metadata_and_legacy_sidecar_migration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Parquet schema metadata write, atomic failure cleanup, and legacy .link_type sidecar migration."""
    from fused_engine import sqlutil as su
    from fused_engine.predict.pool import read_pool_link_type, write_pool_link_type
    from fused_engine.storage.manifest import migrate_legacy_pool_sidecars

    proj = tmp_path / "pool_meta_proj"
    pool_dir = proj / "pairs" / "abcd" / "pool"
    pool_dir.mkdir(parents=True)
    pool_pq = pool_dir / "review_pool_v1.parquet"
    pq.write_table(pa.table({"unique_id_l": [1], "unique_id_r": [2], "match_weight": [1.0]}), pool_pq)
    assert read_pool_link_type(pool_pq) is None
    write_pool_link_type(pool_pq, "link_only", seed=42)
    assert read_pool_link_type(pool_pq) == ("link_only", 42)
    assert not pool_pq.with_suffix(".link_type").exists()

    monkeypatch.setattr(su, "replace_atomic", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("disk full")))
    write_pool_link_type(pool_pq, "dedupe_only", seed=99)
    assert read_pool_link_type(pool_pq) == ("link_only", 42)
    assert list(pool_dir.glob("*.tmp")) == []
    monkeypatch.undo()

    pool_pq.with_suffix(".link_type").write_text("link_only|42", encoding="utf-8")
    (pool_dir / "bad.link_type").write_text("dedupe_only|notanint", encoding="utf-8")
    assert migrate_legacy_pool_sidecars(proj / "pairs") == 1
    assert list((proj / "pairs").rglob("*.link_type")) == []
    assert migrate_legacy_pool_sidecars(proj / "nonexistent_pairs") == 0


def test_project_config_v1_validates_all_six_bundled_presets() -> None:
    """Verify all 6 bundled preset configs pass ProjectConfigV1 validation and lossless upcasting."""
    import fused_engine.presets as presets_mod

    presets_map = presets_mod._PRESET_CONFIGS
    assert len(presets_map) == 6
    for preset in presets_map.values():
        validated = ProjectConfigV1.model_validate(preset)
        upcasted = upcast_project_config({**preset, "schema_version": "0.5.0"})
        assert validated.schema_version == "1.0.0"
        assert upcasted.schema_version == "1.0.0"
        assert validated.training_rules == preset["training_rules"]
        assert upcasted.training_rules == preset["training_rules"]
        assert validated.deterministic_recall == pytest.approx(preset["deterministic_recall"])
        assert upcasted.deterministic_recall == pytest.approx(preset["deterministic_recall"])
        assert validated.truth_col == preset["truth_col"] == "cluster"
        assert upcasted.truth_col == preset["truth_col"] == "cluster"
