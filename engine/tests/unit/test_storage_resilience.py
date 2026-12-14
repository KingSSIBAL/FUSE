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
import fused_engine.storage.manifest as sman
import fused_engine.storage.models as mdl
import fused_engine.storage.parquet_backup as pq_bak
import fused_engine.storage.store_bootstrap as sboot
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


def test_schema_probe_and_raw_snapshot_wal_guard(tmp_path: Path) -> None:
    """Verify read-only schema probe and raw-snapshot WAL size guard."""
    assert sdb.validate_existing_schema_version(None) is None
    assert sdb.validate_existing_schema_version(Path(":memory:")) is None
    assert sdb.validate_existing_schema_version(tmp_path / "missing.sqlite") is None

    db_empty = tmp_path / "empty.sqlite"
    sqlite3.connect(db_empty).close()
    assert sdb.validate_existing_schema_version(db_empty) is None

    db_cur = tmp_path / "cur.sqlite"
    with sqlite3.connect(db_cur) as c:
        c.execute("CREATE TABLE meta (id INTEGER PRIMARY KEY, schema_version TEXT)")
        assert sdb.validate_existing_schema_version(db_cur) is None
        c.execute("INSERT INTO meta (id, schema_version) VALUES (1, '')")
        c.commit()
    assert sdb.validate_existing_schema_version(db_cur) == "1.0.0"

    with sqlite3.connect(db_cur) as c:
        c.execute("UPDATE meta SET schema_version = ? WHERE id = 1", (sdb.CURRENT_SCHEMA_VERSION,))
        c.commit()
    assert sdb.validate_existing_schema_version(db_cur) == sdb.CURRENT_SCHEMA_VERSION

    with sqlite3.connect(db_cur) as c:
        c.execute("UPDATE meta SET schema_version = '2.0.0' WHERE id = 1")
        c.commit()
    with pytest.raises(FuseProblemError) as hi_exc:
        sdb.validate_existing_schema_version(db_cur)
    assert hi_exc.value.status_code == 409
    assert hi_exc.value.code == "PROJECT_SCHEMA_NEWER_THAN_APP"

    assert sdb._snapshot_pre_migrate_raw(None) is None
    assert sdb._snapshot_pre_migrate_raw(Path(":memory:")) is None
    assert sdb._snapshot_pre_migrate_raw(tmp_path / "absent.sqlite") is None
    wal = db_cur.with_name(f"{db_cur.name}-wal")
    wal.write_bytes(b"x")
    assert sdb._snapshot_pre_migrate_raw(db_cur) is None
    wal.write_bytes(b"")
    snap = sdb._snapshot_pre_migrate_raw(db_cur)
    assert snap is not None
    assert snap.is_file()
    snap.unlink()

    # _read_existing_schema_version falls back to engine.connect() for :memory: DBs
    mem_eng = sdb.create_sqlite_engine(":memory:")
    try:
        with mem_eng.begin() as conn:
            conn.execute(text("CREATE TABLE meta (id INTEGER PRIMARY KEY, schema_version TEXT)"))
            conn.execute(text("INSERT INTO meta (id, schema_version) VALUES (1, '1.2.0')"))
        assert sdb._read_existing_schema_version(mem_eng, Path(":memory:")) == "1.2.0"
    finally:
        mem_eng.dispose()


def test_failed_migration_restore_and_legacy_payload_rollback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify pre_migrate.bak fallback restore and rollback on upgrade_legacy_sqlite_payloads failure."""
    from fused_engine.storage.manifest import upcast_database_json_blobs

    proj = tmp_path / "restore_proj"
    proj.mkdir()
    db_path = proj / "project.sqlite"
    eng = sdb.create_sqlite_engine(db_path)
    try:
        sdb.run_migrations(eng, db_path)
        sdb._restore_sqlite_after_failed_migration(eng, None, None)
        sdb._restore_sqlite_after_failed_migration(eng, Path(":memory:"), None)
        sdb.backup_sqlite(eng, proj / "project.sqlite.pre_migrate.bak")
        bak_bytes = (proj / "project.sqlite.pre_migrate.bak").read_bytes()
        eng.dispose()
        db_path.write_bytes(b"corrupted-by-failed-migration")
        db_path.with_name("project.sqlite-wal").write_bytes(b"junk")
        sdb._restore_sqlite_after_failed_migration(eng, db_path, None)
        assert db_path.read_bytes() == bak_bytes
        assert not db_path.with_name("project.sqlite-wal").exists()
        assert list(proj.glob("*.restore")) == []

        # Rollback with clean WAL uses raw_snap; rollback with non-empty WAL falls back to pre_migrate.bak
        before_upgrade = db_path.read_bytes()
        monkeypatch.setattr(
            sdb, "upcast_database_json_blobs", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom"))
        )
        with pytest.raises(RuntimeError, match="boom"):
            sdb.upgrade_legacy_sqlite_payloads(eng, db_path, proj)
        assert db_path.read_bytes() == before_upgrade
        assert list(proj.glob("*.rollback")) == []

        db_path.with_name("project.sqlite-wal").write_bytes(b"x")
        with pytest.raises(RuntimeError, match="boom"):
            sdb.upgrade_legacy_sqlite_payloads(eng, db_path, proj)
        assert db_path.read_bytes() == (proj / "project.sqlite.pre_migrate.bak").read_bytes()
        assert list(proj.glob("*.rollback")) == []
        monkeypatch.undo()
        with eng.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO meta (id, schema_version, fused_version, draft_config_json, stage_state_json, "
                    "table_counts_json, created_at, updated_at) VALUES "
                    "(1, '1.3.0', '0.5.0', '{\"name\": null}', '{\"ingest\": {\"status\": \"done\"}}', "
                    "'{\"t\": \"4\"}', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
                )
            )
            upcast_database_json_blobs(conn, project_dir=proj)
            m_row = conn.execute(
                text("SELECT draft_config_json, stage_state_json, table_counts_json FROM meta WHERE id = 1")
            ).fetchone()
            assert m_row is not None
            assert json.loads(m_row[0])["name"] == "Untitled Project"
            assert json.loads(m_row[1])["ingest"]["status"] == "done"
            assert json.loads(m_row[2]) == {"t": 4}
    finally:
        eng.dispose()


def test_manifest_semver_and_blob_version_boundaries(tmp_path: Path) -> None:
    """Verify manifest.json validation, no-op caching, and blob schema_version boundary checks."""
    from fused_engine.storage.manifest import (
        upcast_meta_payloads,
        upcast_model_version_payloads,
        validate_existing_manifest,
    )

    assert parse_semver(" 1 . 2 . 3 ") == (1, 2, 3)
    for bad_sem in ("", "1..0", "1.a.0", "1.\uff12.0"):
        with pytest.raises(FuseProblemError) as exc:
            parse_semver(bad_sem)
        assert exc.value.status_code == 409
        assert exc.value.code == "PROJECT_MANIFEST_INVALID"

    mdir = tmp_path / "man_proj"
    mdir.mkdir()
    mpath = mdir / MANIFEST_FILENAME
    assert validate_existing_manifest(mdir) is None

    for raw_text in ("{not-json", "[]", json.dumps({"format_version": 1})):
        mpath.write_text(raw_text, encoding="utf-8")
        with pytest.raises(FuseProblemError) as exc:
            validate_existing_manifest(mdir)
        assert exc.value.status_code == 409
        assert exc.value.code == "PROJECT_MANIFEST_INVALID"

    mpath.write_text(json.dumps({"format_version": "2.0.0"}), encoding="utf-8")
    with pytest.raises(FuseProblemError) as hi:
        validate_existing_manifest(mdir)
    assert hi.value.status_code == 409
    assert hi.value.code == "PROJECT_FORMAT_NEWER_THAN_APP"

    # Matching format_version + schema_version returns existing without rewriting
    mpath.write_text(
        json.dumps({"format_version": CURRENT_FORMAT_VERSION, "schema_version": "1.3.0", "marker": "keep"}),
        encoding="utf-8",
    )
    existing = validate_or_create_manifest(mdir, schema_version="1.3.0")
    assert existing["marker"] == "keep"
    # Changed schema_version (both higher and lower) rewrites atomically
    updated = validate_or_create_manifest(mdir, schema_version="1.4.0")
    assert "marker" not in updated
    assert updated["schema_version"] == "1.4.0"
    mpath.write_text(
        json.dumps({"format_version": CURRENT_FORMAT_VERSION, "schema_version": "1.3.0", "marker": "keep"}),
        encoding="utf-8",
    )
    downgraded = validate_or_create_manifest(mdir, schema_version="1.2.0")
    assert "marker" not in downgraded
    assert downgraded["schema_version"] == "1.2.0"

    for ok_ver in (None, "", "1.0", "1.0.0", "0.3", "0.4.0", "0.5.0"):
        cfg, _, _ = upcast_meta_payloads({"schema_version": ok_ver, "name": "ok"}, {}, {})
        assert cfg["schema_version"] == "1.0.0"
    for bad_ver in ("0", "0.3.1.2", "0.2.0", "0.6.0", "1.1.0", "1.3.0", "0.\uff14.0"):
        with pytest.raises(FuseProblemError) as exc:
            upcast_meta_payloads({"schema_version": bad_ver, "name": "bad"}, {}, {})
        assert exc.value.status_code == 409
    s_v4, _, _ = upcast_model_version_payloads({"__fuse_splink_version": "4.0.0"}, {}, {})
    assert s_v4["__fuse_splink_version"] == "4.0.0"
    with pytest.raises(FuseProblemError) as bad_sv:
        upcast_model_version_payloads({"__fuse_splink_version": "6.0.0"}, {}, {})
    assert bad_sv.value.status_code == 409
    _, _, lin_11 = upcast_model_version_payloads({}, {}, {"schema_version": "1.1"})
    assert lin_11["schema_version"] == "1.1"
    _, _, lin_old = upcast_model_version_payloads({}, {}, {"schema_version": "0.4.0"})
    assert lin_old["schema_version"] == "1.0.0"


def test_sidecar_migration_and_json_upcaster_edges(tmp_path: Path) -> None:
    """Verify legacy sidecar migration continue/skip paths and JSON blob upcaster edges."""
    from fused_engine.predict.pool import read_pool_link_type
    from fused_engine.storage import manifest as sman

    pairs = tmp_path / "pairs"
    pool_dir = pairs / "h1" / "pool"
    pool_dir.mkdir(parents=True)
    # Directory ending in .link_type and blank sidecar must continue without halting migration
    (pool_dir / "00_dir.link_type").mkdir()
    pq_blank = pool_dir / "01_blank.parquet"
    pq.write_table(pa.table({"pair_id": [0]}), pq_blank)
    (pool_dir / "01_blank.link_type").write_text("   |42", encoding="utf-8")
    (pool_dir / "02_orphan.link_type").write_text("dedupe_only|11", encoding="utf-8")
    pq_a = pool_dir / "03_default_seed.parquet"
    pq_b = pool_dir / "04_custom_seed.parquet"
    pq.write_table(pa.table({"pair_id": [1]}), pq_a)
    pq.write_table(pa.table({"pair_id": [2]}), pq_b)
    pq_a.with_suffix(".link_type").write_text("dedupe_only", encoding="utf-8")
    pq_b.with_suffix(".link_type").write_text("link_only|77", encoding="utf-8")

    assert sman.migrate_legacy_pool_sidecars(pairs) == 2
    assert read_pool_link_type(pq_a) == ("dedupe_only", 42)
    assert read_pool_link_type(pq_b) == ("link_only", 77)
    # Re-migrating identical metadata takes the early-return path without rewriting the Parquet file
    mtime_before = pq_a.stat().st_mtime_ns
    pq_a.with_suffix(".link_type").write_text("dedupe_only|42", encoding="utf-8")
    assert sman.migrate_legacy_pool_sidecars(pairs) == 1
    assert pq_a.stat().st_mtime_ns == mtime_before

    # _parse_json_dict, copied defaults, non-dict source continue, table_counts continue, model_version edges
    empty_inputs: tuple[Any, ...] = ({}, "  ", "[1, 2]", "{bad")
    for empty_raw in empty_inputs:
        cfg_e, _, _ = sman.upcast_meta_payloads(empty_raw, empty_raw, empty_raw)
        assert cfg_e == {}
    cfg_def, _, counts = sman.upcast_meta_payloads(
        {"sources": None, "semantic_types": None, "seed": None},
        {},
        {"flag": True, "skip": None, "bad": "x", "valid": "7"},
    )
    cfg_def["sources"].append("mut")
    cfg_def["semantic_types"]["k"] = "v"
    assert sman._CONFIG_NONE_DEFAULTS["sources"] == []
    assert sman._CONFIG_NONE_DEFAULTS["semantic_types"] == {}
    assert cfg_def["seed"] == 42
    assert counts == {"valid": 7}

    proj = tmp_path / "rel"
    (proj / "sources").mkdir(parents=True)
    f_pq = proj / "sources" / "x.parquet"
    f_pq.write_bytes(b"PAR1")
    norm_s = sman._normalize_source_entries(["raw_item", {"name": "x", "path": str(f_pq)}], proj)
    assert norm_s[0] == "raw_item"
    assert norm_s[1]["path"] == "sources/x.parquet"

    s_empty, _, _ = sman.upcast_model_version_payloads({}, {}, {})
    assert s_empty == {}
    s_ok, _, _ = sman.upcast_model_version_payloads({"__fuse_splink_version": "5.9.0", "link_type": "  "}, {}, {})
    assert s_ok == {"__fuse_splink_version": "5.9.0", "link_type": "  "}


def test_store_upgrade_skip_checkpoint_and_hydration_warnings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify store upgrade gating, failed-init close guard, and checkpoint path upcasting."""
    from fused_engine.storage import store as store_mod
    from fused_engine.storage.manifest import upcast_database_json_blobs

    # Empty SQLite without tables safely runs upcast_database_json_blobs; checkpoints update only when path changes
    bare_db = tmp_path / "bare.sqlite"
    bare_eng = sdb.create_sqlite_engine(bare_db)
    try:
        with bare_eng.begin() as conn:
            upcast_database_json_blobs(conn, project_dir=tmp_path)
            conn.execute(text("CREATE TABLE job_checkpoints (id TEXT PRIMARY KEY, output_path TEXT)"))
            abs_out = tmp_path / "pairs" / "p.parquet"
            abs_out.parent.mkdir(parents=True, exist_ok=True)
            abs_out.write_bytes(b"PAR1")
            conn.execute(
                text("INSERT INTO job_checkpoints (id, output_path) VALUES ('c1', 'pairs/p.parquet'), ('c2', :abs)"),
                {"abs": str(abs_out)},
            )
            upcast_database_json_blobs(conn, project_dir=tmp_path)
            rows: dict[str, str] = {
                str(k): str(v) for k, v in conn.execute(text("SELECT id, output_path FROM job_checkpoints")).fetchall()
            }
            assert rows == {"c1": "pairs/p.parquet", "c2": "pairs/p.parquet"}
    finally:
        bare_eng.dispose()

    # Brand-new project and format_version 1.0.0 project must NOT invoke upgrade_legacy_sqlite_payloads
    monkeypatch.setattr(
        store_mod,
        "upgrade_legacy_sqlite_payloads",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not upgrade fresh or format 1.0.0")),
    )
    pdir = tmp_path / "fmt_v1_proj"
    with ProjectStore.open_project(pdir, project_name="FmtV1") as st:
        raw_src = pdir / "sources" / "a.parquet"
        pq.write_table(pa.table({"unique_id": [1]}), raw_src)
        cfg = st.read_config()
        cfg["sources"] = [{"name": "a", "path": str(raw_src)}]
        st.write_config(cfg)
        assert st.read_config()["sources"][0]["path"] == "sources/a.parquet"

    with ProjectStore.open_project(pdir):
        pass
    monkeypatch.undo()

    # Failed initialize_layout sets _skip_wal_checkpoint_on_close so close() skips WAL checkpoint
    fail_dir = tmp_path / "fail_init_proj"
    st_fail = ProjectStore(fail_dir)
    monkeypatch.setattr(store_mod, "run_migrations", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("mig_fail")))
    with pytest.raises(RuntimeError, match="mig_fail"):
        st_fail.initialize_layout()
    assert st_fail._skip_wal_checkpoint_on_close is True
    assert st_fail._sqlite_engine is not None
    chk_calls = 0
    orig_conn = st_fail._sqlite_engine.connect

    def _spy_conn(*args: Any, **kwargs: Any) -> Any:
        nonlocal chk_calls
        chk_calls += 1
        return orig_conn(*args, **kwargs)

    monkeypatch.setattr(st_fail._sqlite_engine, "connect", _spy_conn)
    st_fail.close()
    assert chk_calls == 0
    monkeypatch.undo()


def test_store_in_memory_write_config_and_hydration_warnings(caplog: pytest.LogCaptureFixture) -> None:
    """Verify in-memory write_config preserves paths and hydration logs missing-source artifact fallbacks."""
    from fused_engine.storage import view_hydration as vh

    with ProjectStore.open_project(":memory:") as mem:
        mem_cfg = mem.read_config()
        mem_cfg["sources"] = [{"name": "m", "path": r"C:\abs\src.parquet"}]
        mem.write_config(mem_cfg)
        assert mem.read_config()["sources"][0]["path"] == r"C:\abs\src.parquet"

    caplog.set_level("WARNING", logger="fused_engine.storage.view_hydration")
    vh._warn_missing_configured_sources(
        [
            {"name": "   "},
            {"name": "s0", "parquet_path": "sources/s0_pq.parquet"},
            {"name": "s1", "path": "sources/s1.parquet"},
            {"name": "src_s2"},
        ],
        mounted=[],
    )
    msgs = [r.getMessage() for r in caplog.records]
    assert any("src_s0" in m and "sources/s0_pq.parquet" in m for m in msgs)
    assert any("src_s1" in m and "sources/s1.parquet" in m for m in msgs)
    assert any("src_s2" in m and "sources/src_s2.parquet" in m for m in msgs)


def test_store_bootstrap_load_existing_meta_dirty_flags(tmp_path: Path) -> None:
    """Verify _load_existing_meta independently detects cfg, stage_state, and table_counts dirty transitions."""
    from fused_engine.storage import store_bootstrap as sb
    from fused_engine.storage.models import Meta

    with (
        ProjectStore.open_project(tmp_path / "dirty_proj", project_name="DirtyTest") as st,
        st.get_sqlite_session() as s,
    ):
        meta = s.get(Meta, 1)
        assert meta is not None
        _, dirty_clean = sb._load_existing_meta(st, meta)
        assert dirty_clean is False

        meta.draft_config_json = {**dict(meta.draft_config_json or {}), "name": None}
        cfg_after, dirty_cfg = sb._load_existing_meta(st, meta)
        assert dirty_cfg is True
        assert cfg_after["name"] == "Untitled Project"

        meta.stage_state_json = {}
        _, dirty_stage = sb._load_existing_meta(st, meta)
        assert dirty_stage is True
        assert "ingest" in (meta.stage_state_json or {})

        meta.table_counts_json = {"src_a": "9"}
        _, dirty_counts = sb._load_existing_meta(st, meta)
        assert dirty_counts is True
        assert meta.table_counts_json == {"src_a": 9}

        # File-backed _load_existing_meta relativizes absolute source paths inside project_dir
        abs_src = st.sources_dir / "abs_rel.parquet"
        abs_src.write_bytes(b"PAR1")
        meta.draft_config_json = {
            **dict(meta.draft_config_json or {}),
            "sources": [{"name": "abs_rel", "path": str(abs_src)}],
        }
        cfg_rel, dirty_rel = sb._load_existing_meta(st, meta)
        assert dirty_rel is True
        assert cfg_rel["sources"][0]["path"] == "sources/abs_rel.parquet"

    # Legacy project.yaml bootstrap relativizes absolute source paths on initial seed
    yaml_proj = tmp_path / "yaml_seed_proj"
    (yaml_proj / "sources").mkdir(parents=True)
    y_pq = yaml_proj / "sources" / "y.parquet"
    pq.write_table(pa.table({"unique_id": [1]}), y_pq)
    (yaml_proj / "project.yaml").write_text(
        f'name: YamlSeed\nsources:\n  - name: y\n    path: "{y_pq.as_posix()}"\n', encoding="utf-8"
    )
    with ProjectStore.open_project(yaml_proj) as yst:
        assert yst.read_config()["sources"][0]["path"] == "sources/y.parquet"

    # Migrating a v1.2 disk DB passes project_dir=sqlite_path.parent and skips duplicate legacy payload upgrade
    v12_dir = tmp_path / "v12_rel_proj"
    (v12_dir / "sources").mkdir(parents=True)
    v12_pq = v12_dir / "sources" / "legacy.parquet"
    pq.write_table(pa.table({"unique_id": [1]}), v12_pq)
    _create_v12_db(v12_dir / "project.sqlite")
    with sqlite3.connect(v12_dir / "project.sqlite") as c:
        c.execute(
            "UPDATE meta SET draft_config_json = ? WHERE id = 1",
            (json.dumps({"sources": [{"name": "legacy", "path": str(v12_pq)}]}),),
        )
        c.commit()
    with ProjectStore.open_project(v12_dir) as mst:
        assert mst.read_config()["sources"][0]["path"] == "sources/legacy.parquet"


def test_manifest_atomic_format_older_upgrade_sidecar_errors_and_mv_upcast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify manifest formatting, older-version rewrite, sidecar error tolerance, and model_versions JSON upcast."""
    nested_m = tmp_path / "deep" / "m_dir" / MANIFEST_FILENAME
    sman._write_manifest_atomic(nested_m, {"z": "2", "a": "1"})
    raw_text = nested_m.read_text(encoding="utf-8")
    assert raw_text == '{\n  "a": "1",\n  "z": "2"\n}\n'

    monkeypatch.setattr(sman, "replace_atomic", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("swap fail")))
    with pytest.raises(OSError, match="swap fail"):
        sman._write_manifest_atomic(nested_m, {"a": "1"})
    assert list(nested_m.parent.glob("*.tmp")) == []
    monkeypatch.undo()

    old_dir = tmp_path / "old_fmt"
    old_dir.mkdir()
    (old_dir / MANIFEST_FILENAME).write_text(
        json.dumps({"format_version": "0.9.0", "schema_version": sdb.CURRENT_SCHEMA_VERSION}), encoding="utf-8"
    )
    assert sman.validate_existing_manifest(old_dir) is not None
    upgraded = sman.validate_or_create_manifest(old_dir, schema_version=sdb.CURRENT_SCHEMA_VERSION)
    assert upgraded["format_version"] == CURRENT_FORMAT_VERSION

    pairs = tmp_path / "err_pairs"
    pdir = pairs / "h1" / "pool"
    pdir.mkdir(parents=True)
    (pdir / "bad_enc.link_type").write_bytes(b"\xff\xfe\x00\x00")
    (pdir / "bad_pq.parquet").write_bytes(b"not_parquet")
    (pdir / "bad_pq.link_type").write_text("dedupe_only|42", encoding="utf-8")
    assert sman.migrate_legacy_pool_sidecars(pairs) == 0

    mv_db = tmp_path / "mv_upcast.sqlite"
    eng = sdb.create_sqlite_engine(mv_db)
    try:
        with eng.begin() as conn:
            conn.execute(
                text(
                    "CREATE TABLE model_versions (version TEXT PRIMARY KEY, settings_json TEXT, metrics_json TEXT, lineage_json TEXT)"
                )
            )
            conn.execute(
                text(
                    'INSERT INTO model_versions VALUES (\'v1\', \'{"__fuse_splink_version": "4.0.0", "link_type": "dedupe"}\', \'{}\', \'{"schema_version": "1.1.0"}\')'
                )
            )
            sman.upcast_database_json_blobs(conn, project_dir=tmp_path)
            row = conn.execute(
                text("SELECT settings_json, metrics_json, lineage_json FROM model_versions WHERE version = 'v1'")
            ).one()
            assert json.loads(row[0])["link_type"] == "dedupe_only"
            assert json.loads(row[1])["schema_version"] == "1.0.0"
            assert json.loads(row[2])["schema_version"] == "1.1.0"
    finally:
        eng.dispose()


def test_models_version_variants_utc_datetime_and_large_version_lookup(tmp_path: Path) -> None:
    """Verify version_variants flags, UTCDateTime tz normalization, and >256 ModelVersion lookup."""
    from datetime import UTC, datetime, timedelta, timezone

    assert mdl.version_variants(" v1 ", include_bare=False) == [" v1 "]
    assert mdl.version_variants(" v1 ", include_bare=True) == ["v1", "v0001", "1", "0001"]
    assert mdl.version_variants("1", include_bare=False) == ["v1", "1", "v0001"]
    assert mdl.version_variants("V12") == ["V12", "v12", "v0012", "12", "0012"]
    assert mdl.version_variants("".join(["v", "12"])) == ["v12", "v0012", "12", "0012"]
    assert mdl.version_variants("a12") == ["a12"]
    assert mdl.version_variants("z12") == ["z12"]

    dt_type = mdl.UTCDateTime()
    assert dt_type.impl.timezone is True
    assert dt_type.cache_ok is True
    assert dt_type.process_bind_param(None, None) is None
    naive = datetime(2026, 1, 1, 12, 0, tzinfo=UTC).replace(tzinfo=None)
    assert dt_type.process_bind_param(naive, None) == datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    plus2 = datetime(2026, 1, 1, 12, 0, tzinfo=timezone(timedelta(hours=2)))
    assert dt_type.process_bind_param(plus2, None) == datetime(2026, 1, 1, 10, 0, tzinfo=UTC)

    assert mdl._parse_version_num("a12") is None
    assert mdl._parse_version_num("z12") is None
    assert mdl._parse_version_num("v01000") == 1000

    with ProjectStore.open_project(tmp_path / "large_mv") as st:
        with st.uow() as s:
            s.add(mdl.ModelVersion(version="v01000", kind="em", applied=False))
        with st.get_sqlite_session() as s:
            hit = mdl.resolve_model_version(s, "1000", fallback_active=False)
            assert hit is not None
            assert hit.version == "v01000"


def test_parquet_backup_stage_multi_entry_and_missing_cleanup(tmp_path: Path) -> None:
    """Verify ParquetBackupStage handles multi-file staging, idempotent Path copies, and missing-file restore/cleanup."""
    stage = pq_bak.ParquetBackupStage()
    assert len(stage.tok) == 8

    f1 = tmp_path / "a.parquet"
    f2 = tmp_path / "b.parquet"
    f_new = tmp_path / "new.parquet"
    f1.write_bytes(b"one")
    f2.write_bytes(b"two")

    bak1 = stage.stage(f1)
    bak2 = stage.stage(f2)
    assert stage.stage(Path(str(f1))) == bak1
    assert stage.stage(Path(str(f2))) == bak2
    assert stage.stage(f_new) is None
    assert bak1 is not None
    assert bak2 is not None

    f1.write_bytes(b"one-mut")
    f2.write_bytes(b"two-mut")
    bak2.unlink()
    restored = stage.restore()
    assert restored == [f1]
    assert f1.read_bytes() == b"one"
    assert not f_new.exists()
    stage.cleanup()


def test_store_bootstrap_missing_table_ro_probe_governor_and_calibration(tmp_path: Path) -> None:
    """Verify store_bootstrap error predicates, RO JSON edge cases, invalid governor overrides, and calibration flag."""
    assert (
        sboot._is_missing_sqlite_table(OperationalError("SELECT 1", {}, sqlite3.OperationalError("database is locked")))
        is False
    )
    assert sboot._is_missing_sqlite_table(ValueError("no such table: x")) is False
    assert (
        sboot._is_missing_sqlite_table(
            OperationalError("SELECT 1", {}, sqlite3.OperationalError("no such table: meta"))
        )
        is True
    )

    ro_db = tmp_path / "ro_edge.sqlite"
    with sqlite3.connect(ro_db) as raw:
        raw.execute("CREATE TABLE meta (id INT PRIMARY KEY, draft_config_json TEXT)")
        raw.execute("INSERT INTO meta VALUES (1, '')")
        raw.commit()
    assert sboot._read_sqlite_config_ro(ro_db) is None
    with sqlite3.connect(ro_db) as raw:
        raw.execute("UPDATE meta SET draft_config_json = '{}' WHERE id = 1")
        raw.commit()
    assert sboot._read_sqlite_config_ro(ro_db) is None

    yaml_bad_val = tmp_path / "bad_val.yaml"
    yaml_bad_val.write_text("governor_memory_limit_mb: not_an_int\n", encoding="utf-8")
    gov1 = sboot._load_initial_governor(tmp_path / "missing.sqlite", yaml_bad_val, in_memory=False)
    assert gov1.override_mem_limit is None

    yaml_bad_type = tmp_path / "bad_type.yaml"
    yaml_bad_type.write_text("governor_memory_limit_mb: [1, 2]\n", encoding="utf-8")
    gov2 = sboot._load_initial_governor(tmp_path / "missing.sqlite", yaml_bad_type, in_memory=False)
    assert gov2.override_mem_limit is None

    with ProjectStore.open_project(":memory:") as mem:
        cfg_cal: dict[str, Any] = {}
        assert sboot._ensure_calibration(mem, cfg_cal) is True
        assert "calibration" in cfg_cal
        assert sboot._ensure_calibration(mem, cfg_cal) is False
