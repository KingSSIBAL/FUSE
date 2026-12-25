"""Unit and property tests for storage: F-01 .fuse.lock, S-09 WAL/backup, C-04 @retriable_uow, WinError 5/32 Parquet retry, and Governor hysteresis."""

from __future__ import annotations

import asyncio
import os
import random
import sqlite3
import sys
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager, suppress
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

from tests.conftest import capped_examples

if TYPE_CHECKING:
    from collections.abc import Generator

import duckdb
import portalocker
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import tenacity
from httpx import ASGITransport, AsyncClient
from hypothesis import example, given, settings
from hypothesis import strategies as st
from sqlalchemy import URL, event, select, text
from sqlalchemy import create_engine as sa_create_engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.exc import OperationalError as SAOperationalError
from sqlalchemy.orm import Session
from sqlalchemy.pool import QueuePool, StaticPool

import fused_engine.sqlutil as su
import fused_engine.storage.database as sdb
import fused_engine.storage.locking as lock_mod
import fused_engine.storage.models as mdl
import fused_engine.storage.staleness as stale_mod
import fused_engine.storage.store as store_mod
import fused_engine.storage.store_metadata as smeta
import fused_engine.storage.udfs as udfs_mod
from fused_engine import __version__
from fused_engine.api.deps import set_active_store
from fused_engine.app import FuseProblemError, _mount_all_routers, create_app
from fused_engine.governor import LOW_MEMORY_THRESHOLD_BYTES, MIN_DUCKDB_MEMORY_BYTES, MemoryGovernor, MemoryInfo
from fused_engine.storage.store import ProjectLockError, ProjectStore, StalenessGraph

_PROP_SETTINGS = settings(max_examples=capped_examples(50), deadline=None)


@given(
    total_b=st.integers(min_value=1024 * 1024**2, max_value=128 * 1024**3),
    samples=st.lists(
        st.tuples(
            st.integers(min_value=64 * 1024**2, max_value=128 * 1024**3),
            st.integers(min_value=256 * 1024**2, max_value=64 * 1024**3),
        ),
        min_size=2,
        max_size=12,
    ),
    est_spill=st.integers(min_value=0, max_value=8 * 1024**3),
)
@example(
    total_b=8 * 1024**3,
    samples=[(LOW_MEMORY_THRESHOLD_BYTES - 1, 1024**3), (LOW_MEMORY_THRESHOLD_BYTES, 10 * 1024**3)],
    est_spill=2 * 1024**3,
)
@_PROP_SETTINGS
def test_memory_governor_hysteresis_and_monotonic_bounds_properties(
    total_b: int, samples: list[tuple[int, int]], est_spill: int
) -> None:
    """Property test: MemoryGovernor enforces exact low-memory/thread thresholds, >=256 MiB clamping, and spill hysteresis."""
    gov = MemoryGovernor()
    proj_tmp = Path("/virtual_proj/temp")
    fallback_tmp = Path(tempfile.gettempdir()) / "fused_temp"
    cpu_cnt = max(1, os.cpu_count() or 1)
    prev_avail: int | None = None
    prev_limit: int | None = None

    for raw_avail, proj_free in samples:
        avail_b = min(raw_avail, total_b)
        with (
            patch.object(gov, "get_memory_info", return_value=MemoryInfo(total_b, avail_b)),
            patch.object(
                gov,
                "get_disk_free_bytes",
                side_effect=lambda p, pf=proj_free: 32 * 1024**3 if str(fallback_tmp) in str(p) else pf,
            ),
        ):
            low_flag = gov.is_low_memory()
            threads = gov.calculate_threads()
            limit_b = gov.calculate_duckdb_memory_limit()
            chosen_dir, max_spill = gov.resolve_temp_directory(proj_tmp, est_spill)

        assert low_flag is (avail_b < LOW_MEMORY_THRESHOLD_BYTES)
        assert threads == min(cpu_cnt, max(1, limit_b // (384 << 20)))
        assert limit_b >= MIN_DUCKDB_MEMORY_BYTES
        assert max_spill >= MIN_DUCKDB_MEMORY_BYTES
        expected_dir = fallback_tmp if (proj_free < est_spill + (2 << 30) and proj_free < 32 * 1024**3) else proj_tmp
        assert chosen_dir == expected_dir
        if prev_avail is not None and prev_limit is not None and avail_b >= prev_avail:
            assert limit_b >= prev_limit
        prev_avail = avail_b
        prev_limit = limit_b


def test_parquet_os_replace_retries_winerror_5_and_32_permission_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify replace_atomic and write_parquet_atomic retry transient WinError 5/32 PermissionErrors and clean up on exhaustion."""
    monkeypatch.setattr(su.replace_atomic.retry, "wait", tenacity.wait_none())
    real_path_replace = Path.replace
    attempts = 0
    win_errors = (
        PermissionError(13, "Access is denied", None, 5),
        PermissionError(13, "The process cannot access the file because it is being used by another process", None, 32),
    )

    def _flaky_replace(self_path: Path, target: Path) -> Path:
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise win_errors[attempts - 1]
        return real_path_replace(self_path, target)

    with ProjectStore.open_project(tmp_path / "winerr_proj") as store:
        out_pq = store.cache_dir / "retried.parquet"
        with patch.object(Path, "replace", _flaky_replace):
            rows = store.write_parquet_atomic(
                "SELECT 1 AS unique_id, 'Ada' AS fn UNION ALL SELECT 2, 'Bob'", out_pq, mount_view_as="norm_retried"
            )
        assert attempts == 3
        assert rows == 2
        assert pq.read_metadata(out_pq).row_group(0).column(0).compression == "ZSTD"
        assert list(store.cache_dir.glob("*.tmp*")) == []
        assert store.get_duckdb_connection().execute("SELECT COUNT(*) FROM norm_retried").fetchone() == (2,)

        fail_pq = store.cache_dir / "locked_forever.parquet"
        always_win5 = PermissionError(13, "Access is denied", str(fail_pq), 5)
        fail_attempts = 0

        def _always_denied(_self_path: Path, _target: Path) -> Path:
            nonlocal fail_attempts
            fail_attempts += 1
            raise always_win5

        with patch.object(Path, "replace", _always_denied), pytest.raises(PermissionError, match="Access is denied"):
            store.write_parquet_atomic("SELECT 1 AS a", fail_pq)
        assert fail_attempts == 5
        assert not fail_pq.exists()
        assert list(store.cache_dir.glob("*.tmp*")) == []


def test_write_parquet_atomic_rejects_output_outside_project(tmp_path: Path) -> None:
    """Verify a project-backed Parquet write cannot escape its project directory."""
    store = type("Store", (), {"in_memory": False, "project_dir": tmp_path})()

    for bad_target in ("../outside.parquet", tmp_path.parent / "outside.parquet", ".", "C:outside.parquet"):
        with pytest.raises(ValueError, match=r"project directory|drive-relative"):
            store_mod.write_parquet_atomic(store, "SELECT 1", bad_target)


def test_sqlite_backup_uses_parameterized_vacuum_for_untrusted_destination(tmp_path: Path) -> None:
    """Verify SQLite backup uses parameterized VACUUM INTO without leaking file handles on Windows."""
    source = sdb.create_sqlite_engine(tmp_path / "source.sqlite")
    target_path = tmp_path / "backup'; DROP TABLE records;--.sqlite"
    try:
        with source.begin() as conn:
            conn.execute(text("CREATE TABLE records (id INTEGER PRIMARY KEY, value TEXT)"))
            conn.execute(text("INSERT INTO records VALUES (1, 'copied')"))
        sdb.backup_sqlite(source, target_path)
        assert list(tmp_path.glob("*.tmp")) == []
        with sqlite3.connect(target_path) as raw_bak:
            journal_mode = str(raw_bak.execute("PRAGMA journal_mode").fetchone()[0]).lower()
            val = raw_bak.execute("SELECT value FROM records").fetchone()[0]
        raw_bak.close()
        assert journal_mode == "delete"
        assert val == "copied"
    finally:
        source.dispose()


@pytest.mark.parametrize(
    ("msg", "is_op", "expected"),
    [
        ("database is locked", True, True),
        ("database is busy", True, True),
        ("database table is locked", True, True),
        ("no such table: test", True, False),
        ("invalid", False, False),
    ],
)
def test_c04_sqlite_retry_uow_and_g05_staleness_dag(msg: str, is_op: bool, expected: bool, tmp_path: Path) -> None:
    """Verify C-04 @retriable_uow / retry_sqlite SQLITE_BUSY handling and G-05 stage staleness DAG invalidation."""
    exc = sqlite3.OperationalError(msg) if is_op else ValueError(msg)
    assert sdb._is_sqlite_lock_contention(exc) is expected
    assert sdb.retriable_uow is not None

    state = StalenessGraph.ensure_initialized(None)
    assert state["ingest"]["status"] == "ready"
    assert state["training"]["status"] == "locked"
    for stage in (
        "ingest",
        "blocking",
        "comparisons",
        "training",
        "predict",
        "review",
        "dashboard",
        "outputs",
        "export",
    ):
        state = StalenessGraph.mark_stage_done(state, stage)
    state = StalenessGraph.invalidate_downstream(state, "blocking")
    assert state["training"]["status"] == "done"
    for blk_dep in ("predict", "review", "dashboard", "outputs", "export"):
        assert state[blk_dep]["status"] == "stale"
        assert str(state[blk_dep]["stale_since"]).endswith("Z")
    state = StalenessGraph.invalidate_downstream(state, "comparisons")
    assert state["training"]["status"] == "stale"
    assert str(state["training"]["stale_since"]).endswith("Z")

    attempts = 0
    sa_busy = SAOperationalError("INSERT", {}, sqlite3.OperationalError("database is locked"))

    @sdb.retriable_uow(max_retries=3, base_delay=0.002, jitter=False)
    def _flaky_uow() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise sa_busy
        return "committed"

    assert _flaky_uow() == "committed"
    assert attempts == 3

    eng = sdb.create_sqlite_engine(tmp_path / "contend.sqlite", timeout=0.02)
    sdb.init_db(eng)
    with eng.begin() as c:
        c.execute(text("CREATE TABLE ctr (id INT PRIMARY KEY, v INT)"))
        c.execute(text("INSERT INTO ctr VALUES (1, 0)"))

    @sdb.retriable_uow(max_retries=20, base_delay=0.005, max_delay=0.1, jitter=True)
    def _inc() -> None:
        with eng.begin() as c:
            c.execute(text("UPDATE ctr SET v = v + 1 WHERE id = 1"))

    threads = [threading.Thread(target=lambda: [_inc() for _ in range(4)]) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    with eng.connect() as c:
        assert c.execute(text("SELECT v FROM ctr WHERE id = 1")).scalar() == 16
    eng.dispose()


def test_read_config_mtime_ns_cache_and_invalidation(tmp_path: Path) -> None:
    """Verify ProjectStore.read_config uses SQLite meta.draft_config_json as canonical authority, returns deep copies, and ignores stale project.yaml."""
    with ProjectStore.open_project(tmp_path / "cfg_cache_proj") as cst:
        assert not cst.yaml_path.exists()
        c1 = cst.read_config()
        c1["name"] = "MutatedCopy"
        c2 = cst.read_config()
        assert c2["name"] != "MutatedCopy"
        cst.write_config({**c2, "name": "SavedName"})
        assert cst.read_config()["name"] == "SavedName"
        assert not cst.yaml_path.exists()
        cst.yaml_path.write_text(
            "name: ManualDiskEdit\ndescription: edited_externally\nlink_mode: link_only\n", encoding="utf-8"
        )
        assert cst.read_config()["name"] == "SavedName"


def test_f01_lockfile_s09_wal_pragmas_and_backup(tmp_path: Path) -> None:
    """Verify F-01 .fuse.lock exclusivity, RFC 9562 uuid7 PKs, S-09 6-pragma WAL suite + VACUUM INTO backup, and uow busy retry."""
    uuids = [mdl._uuid7_str() for _ in range(16)]
    assert uuids == sorted(uuids)
    assert all(uuid.UUID(u).version == 7 for u in uuids)
    assert len(store_mod.hash16("det_42")) == 16
    assert store_mod.hash16("det_42") == store_mod.hash16(b"det_42")

    st = ProjectStore.open_project(tmp_path / "sp")
    try:
        assert (tmp_path / "sp" / ".fuse.lock").exists()
        assert st.holds_lock is True
        with pytest.raises(ProjectLockError):
            ProjectStore.open_project(tmp_path / "sp", allow_reentrant_lock=False)

        pragmas = ("journal_mode", "synchronous", "foreign_keys", "busy_timeout", "trusted_schema", "cell_size_check")
        with st.uow() as s:
            vals = [s.execute(text(f"PRAGMA {p}")).scalar() for p in pragmas]
            assert (str(vals[0]).lower(), *vals[1:]) == ("wal", 2, 1, 15000, 0, 1)
            s.add(mdl.LabelSet(id="ls1", name="R", kind="human"))
            s.flush()
            s.add(
                mdl.Label(
                    id="l1",
                    label_set_id="ls1",
                    uid_l="10",
                    src_l="c",
                    uid_r="20",
                    src_r="e",
                    clerical_match_score=1.0,
                    reviewer="a",
                    queue_source="u",
                    scores_visible=True,
                )
            )

        bak = st.backup_sqlite()
        assert bak is not None
        assert bak.name == "project.sqlite.bak"
        assert bak.is_file()

        with st.get_sqlite_session() as s:
            row = (
                s.execute(
                    text(
                        "SELECT unique_id_l, source_dataset_l, unique_id_r, source_dataset_r, scores_visible FROM labels_current WHERE label_set_id='ls1'"
                    )
                )
                .mappings()
                .one()
            )
            assert (
                row["unique_id_l"],
                row["source_dataset_l"],
                row["unique_id_r"],
                row["source_dataset_r"],
                bool(row["scores_visible"]),
            ) == ("10", "c", "20", "e", True)

        assert not hasattr(sdb, "retry_sqlite")
    finally:
        st.close()
        assert st.holds_lock is False


def test_f01_external_lock_and_schema_migrations(tmp_path: Path) -> None:
    """Verify external portalocker lock blocks open_project and run_migrations upgrades 1.0.0 and rejects 9.0.0."""
    ext_dir = tmp_path / "ext_p"
    ext_dir.mkdir()
    ext_lock = portalocker.Lock(str(ext_dir / ".fuse.lock"), mode="a+", flags=portalocker.LOCK_EX | portalocker.LOCK_NB)
    ext_lock.acquire(fail_when_locked=True)
    try:
        with pytest.raises(ProjectLockError, match="locked by another FUSE instance"):
            ProjectStore.open_project(ext_dir)
    finally:
        ext_lock.release()

    db_p = tmp_path / "legacy.sqlite"
    raw = sqlite3.connect(db_p)
    raw.executescript(
        "CREATE TABLE meta (id INT PRIMARY KEY, schema_version VARCHAR NOT NULL, fused_version VARCHAR NOT NULL, draft_config_json JSON NOT NULL, created_at DATETIME NOT NULL, updated_at DATETIME NOT NULL); "
        "INSERT INTO meta VALUES (1,'1.0.0','0.1.0','{}','2026-01-01T00:00:00Z','2026-01-01T00:00:00Z'); "
        "CREATE TABLE labels (id VARCHAR PRIMARY KEY, label_set_id VARCHAR NOT NULL, uid_l VARCHAR NOT NULL, src_l VARCHAR NOT NULL, uid_r VARCHAR NOT NULL, src_r VARCHAR NOT NULL, clerical_match_score FLOAT, reviewer VARCHAR NOT NULL, model_version VARCHAR, queue_source VARCHAR NOT NULL, round_id VARCHAR, note TEXT, created_at DATETIME NOT NULL); "
        "CREATE TABLE model_versions (version VARCHAR PRIMARY KEY, parent_version VARCHAR, kind VARCHAR NOT NULL, settings_json JSON NOT NULL, blocking_hash VARCHAR NOT NULL, label_set_id VARCHAR, label_count INT NOT NULL, threshold_weight FLOAT NOT NULL, metrics_json JSON NOT NULL, applied BOOLEAN NOT NULL, created_at DATETIME NOT NULL); "
        "INSERT INTO model_versions VALUES ('v1', NULL, 'em', '{}', '0000000000000000', NULL, 0, 0.0, '{}', 1, '2026-01-01T00:00:00Z'); "
        "CREATE VIEW labels_current AS SELECT * FROM labels;"
    )
    raw.close()
    eng = sdb.create_sqlite_engine(db_p)
    try:
        assert sdb.run_migrations(eng, db_p) == sdb.CURRENT_SCHEMA_VERSION
        with Session(eng) as s:
            mvs = s.scalars(select(mdl.ModelVersion)).all()
            assert len(mvs) == 1
            assert mvs[0].version == "v1"
            assert mvs[0].description is None
            assert mvs[0].project_id is None
        with eng.begin() as c:
            c.execute(text("UPDATE meta SET schema_version = '9.0.0' WHERE id = 1"))
        with pytest.raises(FuseProblemError) as exc_info:
            sdb.run_migrations(eng, db_p)
        assert (exc_info.value.status_code, exc_info.value.code) == (409, "PROJECT_SCHEMA_NEWER_THAN_APP")
    finally:
        eng.dispose()


@pytest.mark.asyncio
async def test_a11_warmup_gate_immediate_light_routes_vs_awaited_heavy_routes(temp_project_store: ProjectStore) -> None:
    """Verify A-11 warmup gate: /api/v1/health & /api/v1/projects respond immediately while /api/v1/tables awaits warmup_complete."""
    set_active_store(temp_project_store)
    app = create_app(defer_warmup=True)
    _mount_all_routers(app)
    app.state.routers_mounted = False
    assert not app.state.warmup_complete.is_set()

    auth_hdrs = {"Authorization": f"Bearer {os.environ['FUSED_TOKEN']}"}
    async with AsyncClient(
        transport=ASGITransport(app=app, raise_app_exceptions=False), base_url="http://127.0.0.1", headers=auth_hdrs
    ) as c:
        r_health = await asyncio.wait_for(c.get("/api/v1/health"), timeout=10.0)
        r_info = await asyncio.wait_for(c.get("/api/v1/system/info"), timeout=10.0)
        r_proj = await asyncio.wait_for(c.get("/api/v1/projects"), timeout=10.0)
        assert r_health.status_code == 200
        assert r_info.status_code == 200
        assert r_proj.status_code == 200

        tables_task = asyncio.create_task(c.get("/api/v1/tables"))
        await asyncio.sleep(0)
        assert not tables_task.done()

        app.state.routers_mounted = True
        app.state.warmup_complete.set()
        r_tables = await asyncio.wait_for(tables_task, timeout=10.0)
        assert r_tables.status_code == 200
        assert isinstance(r_tables.json(), list)

        app.state.warmup_error = RuntimeError("warmup_boom")
        r_err = await c.get("/api/v1/tables")
        assert (r_err.status_code, r_err.json()["code"]) == (500, "WARMUP_FAILED")


def test_governor_calibrate_hardware_disables_network_extensions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify MemoryGovernor.calibrate_hardware disables DuckDB network extension install/load when con is None."""
    executed_sql: list[str] = []
    observed_settings: dict[str, str] = {}
    orig_connect = duckdb.connect

    class _SpyCon:
        def __init__(self, real: duckdb.DuckDBPyConnection) -> None:
            self._real = real

        def execute(self, sql: str, *args: object, **kwargs: object) -> object:
            executed_sql.append(sql)
            res = self._real.execute(sql, *args, **kwargs)
            if "jaro_winkler_similarity" in sql:
                rows = self._real.execute(
                    "SELECT name, value FROM duckdb_settings() WHERE name IN ('autoinstall_known_extensions', 'autoload_known_extensions')"
                ).fetchall()
                observed_settings.update({str(k): str(v) for k, v in rows})
            return res

        def close(self) -> None:
            self._real.close()

    monkeypatch.setattr(duckdb, "connect", lambda *a, **kw: _SpyCon(orig_connect(*a, **kw)))
    res = MemoryGovernor().calibrate_hardware(sample_pairs=1000, force=True)
    assert res.pairs_per_sec >= 5000.0
    assert any(
        "autoinstall_known_extensions=false" in s and "autoload_known_extensions=false" in s for s in executed_sql
    )
    assert observed_settings == {"autoinstall_known_extensions": "false", "autoload_known_extensions": "false"}


def test_phone_e164_requires_country_or_plus() -> None:
    """Verify _format_phone_e164 returns None for bare national digits without region or '+' prefix."""
    assert store_mod._format_phone_e164("5551234567", "") is None
    assert store_mod._format_phone_e164("555-123-4567 ext. 42", None) is None
    assert store_mod._format_phone_e164("+1 555-123-4567", "") == "+15551234567"
    assert store_mod._format_phone_e164("555-123-4567", "US") == "+15551234567"


def test_sqlite_url_special_paths_and_single_pool_run_migrations(tmp_path: Path) -> None:
    """Verify create_sqlite_engine handles '%' and Windows '\\\\?\\' paths and run_migrations avoids nested pool deadlocks."""
    pct_dir = tmp_path / "dir%20with%pct"
    pct_dir.mkdir(parents=True)
    db_file = pct_dir / "project.sqlite"
    raw_target = f"\\\\?\\{db_file.resolve()}" if sys.platform == "win32" else str(db_file.resolve())

    eng = sdb.create_sqlite_engine(raw_target)
    try:
        assert sdb.run_migrations(eng, db_file) == sdb.CURRENT_SCHEMA_VERSION
        assert db_file.is_file()
    finally:
        eng.dispose()

    single_db = tmp_path / "single_pool.sqlite"
    single_eng = sa_create_engine(
        URL.create("sqlite", database=str(single_db.resolve())),
        poolclass=QueuePool,
        pool_size=1,
        max_overflow=0,
        pool_timeout=0.2,
    )
    try:
        assert sdb.run_migrations(single_eng, single_db) == sdb.CURRENT_SCHEMA_VERSION
        with single_eng.connect() as conn:
            assert (
                conn.execute(
                    text("SELECT name FROM sqlite_master WHERE type='view' AND name='labels_current'")
                ).scalar()
                == "labels_current"
            )
    finally:
        single_eng.dispose()


@pytest.mark.parametrize("fail_target", ["apply_governor_limits", "load_bundled_extensions"])
def test_get_duckdb_connection_closes_connection_on_init_failure(
    fail_target: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify ProjectStore.get_duckdb_connection closes the new DuckDB connection if post-connect setup raises."""
    orig_connect = duckdb.connect
    created: list[Any] = []

    class _SpyCon:
        def __init__(self, real: duckdb.DuckDBPyConnection) -> None:
            self._real = real
            self.closed = False

        def close(self) -> None:
            self.closed = True
            self._real.close()

        def __getattr__(self, name: str) -> Any:
            return getattr(self._real, name)

    def _spy_connect(*args: Any, **kwargs: Any) -> _SpyCon:
        spy = _SpyCon(orig_connect(*args, **kwargs))
        created.append(spy)
        return spy

    monkeypatch.setattr(duckdb, "connect", _spy_connect)
    store = ProjectStore(":memory:", in_memory=True)
    try:
        if fail_target == "apply_governor_limits":
            monkeypatch.setattr(
                store, "apply_governor_limits", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("gov_fail"))
            )
            with pytest.raises(RuntimeError, match="gov_fail"):
                store.get_duckdb_connection()
        else:
            monkeypatch.setattr(
                store_mod,
                "load_bundled_extensions",
                lambda *_a, **_kw: (_ for _ in ()).throw(
                    FuseProblemError(500, "ext_fail", code="DUCKDB_EXTENSION_MISSING")
                ),
            )
            with pytest.raises(FuseProblemError, match="ext_fail"):
                store.get_duckdb_connection()

        assert len(created) == 1
        assert created[0].closed is True
        assert store.is_closed is True
    finally:
        store.close()


def test_write_config_yaml_failure_preserves_sqlite_and_read_config_locks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify write_config persists exclusively to SQLite, read_config synchronizes via store lock, and reopen loads governor overrides from SQLite."""
    proj_dir = tmp_path / "cfg_atomic"
    with ProjectStore.open_project(proj_dir, project_name="Stable") as st:
        st.write_config({**st.read_config(), "governor_memory_limit_mb": 1024, "governor_threads": 3})
        assert not st.yaml_path.exists()

        with st.get_sqlite_session() as sess:
            meta = sess.get(mdl.Meta, 1)
            assert meta is not None
            assert meta.draft_config_json["name"] == "Stable"
            assert meta.draft_config_json["governor_memory_limit_mb"] == 1024

        real_lock = st._lock

        class _CountingLock:
            def __init__(self) -> None:
                self.enters = 0

            def __enter__(self) -> None:
                self.enters += 1
                real_lock.acquire()

            def __exit__(self, *exc: object) -> None:
                del exc
                real_lock.release()

        spy = _CountingLock()
        monkeypatch.setattr(st, "_lock", spy)
        assert st.read_config()["name"] == "Stable"
        assert spy.enters >= 1

    with ProjectStore.open_project(proj_dir) as reopened:
        assert not reopened.yaml_path.exists()
        assert reopened.governor.override_mem_limit == 1024 * 1024 * 1024
        assert reopened.governor.override_threads == 3


def test_initialize_layout_failure_releases_lock_and_mapped_sources_and_temp_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify lock release on initialize_layout failure, mapped source hydration on reopen, and temp_directory OSError fallback."""
    fail_dir = tmp_path / "init_fail"
    st_fail = ProjectStore(fail_dir)
    try:
        with (
            patch.object(store_mod, "run_migrations", side_effect=RuntimeError("mig_boom")),
            pytest.raises(RuntimeError, match="mig_boom"),
        ):
            st_fail.initialize_layout("FailProj")
        assert st_fail.holds_lock is False
        assert store_mod.is_path_locked_in_process(fail_dir / ".fuse.lock") is False
    finally:
        st_fail.close()

    with ProjectStore.open_project(fail_dir, allow_reentrant_lock=False) as recovered:
        assert recovered.holds_lock is True

    map_dir = tmp_path / "mapped_reopen"
    with ProjectStore.open_project(map_dir) as s1:
        pq.write_table(pa.table({"id": [1], "first_name": ["Ada"]}), s1.sources_dir / "crm.parquet")
        pq.write_table(pa.table({"id": [2], "fname": ["Bob"]}), s1.sources_dir / "erp.parquet")
        sources_cfg = [
            {"name": "crm", "columns": ["id", "first_name"], "mapping": {"first_name": "given_name"}},
            {"name": "erp", "columns": ["id", "fname"], "mapping": {"fname": "given_name"}},
        ]
        s1.write_config({**s1.read_config(), "sources": sources_cfg})

    with ProjectStore.open_project(map_dir) as s2:
        con = s2.get_duckdb_connection()
        assert [r[0] for r in con.execute("DESCRIBE src_crm").fetchall()] == ["__row", "id", "given_name"]
        assert con.execute("SELECT __row, id, given_name FROM src_crm").fetchone() == (1, 1, "Ada")
        assert con.execute("SELECT __row, id, given_name FROM src_erp").fetchone() == (1, 2, "Bob")

        bad_spill = tmp_path / "not_a_dir"
        bad_spill.write_bytes(b"blocker")
        monkeypatch.setattr(s2.governor, "resolve_temp_directory", lambda *_a, **_kw: (bad_spill, 1024**3))
        monkeypatch.setattr(s2.governor, "get_disk_free_bytes", lambda *_a, **_kw: 9 * 1024**3)
        s2.apply_governor_limits(con)
        cur_tmp = con.execute("SELECT current_setting('temp_directory')").fetchone()
        cur_max = con.execute("SELECT current_setting('max_temp_directory_size')").fetchone()
        assert cur_tmp is not None
        assert Path(str(cur_tmp[0])).resolve() == s2.temp_dir.resolve()
        assert cur_max is not None
        assert "7.0" in str(cur_max[0])


def test_sqlite_engine_memory_timeout_clamp_and_session_factory(tmp_path: Path) -> None:
    """Verify :memory: engine, timeout pragma clamping, expire_on_commit=False, and :memory: backup no-op."""
    mem_eng = sdb.create_sqlite_engine(":memory:", timeout=0.0)
    try:
        sdb.init_db(mem_eng)
        sf = sdb.create_session_factory(mem_eng)
        assert (sf.kw["autoflush"], sf.kw["autocommit"], sf.kw["expire_on_commit"]) == (False, False, False)
        with mem_eng.connect() as c:
            assert c.execute(text("PRAGMA busy_timeout")).scalar() == 1
        with sf() as s:
            ls = mdl.LabelSet(name="InMem", kind="human")
            s.add(ls)
            s.commit()
            assert ls.name == "InMem"
        sdb.backup_sqlite(mem_eng, ":memory:")
    finally:
        mem_eng.dispose()

    disk_eng = sdb.create_sqlite_engine(tmp_path / "t2500.sqlite", timeout=2.5)
    try:
        with disk_eng.connect() as c:
            assert c.execute(text("PRAGMA busy_timeout")).scalar() == 2500
    finally:
        disk_eng.dispose()


def test_sqlite_lock_contention_error_codes() -> None:
    """Verify sqlite_errorname, sqlite_errorcode, and retry_sqlite max_retries validation."""
    with pytest.raises(ValueError, match="max_retries must be at least 1"):
        sdb.retriable_uow(max_retries=0)

    class _ErrName:
        sqlite_errorname = "SQLITE_LOCKED"

    class _ErrCode:
        sqlite_errorcode = 5

    class _Other:
        sqlite_errorname = "SQLITE_CONSTRAINT"
        sqlite_errorcode = 19

    assert sdb._is_sqlite_lock_contention(SAOperationalError("Q", {}, _ErrName())) is True  # type: ignore[arg-type]
    assert sdb._is_sqlite_lock_contention(SAOperationalError("Q", {}, _ErrCode())) is True  # type: ignore[arg-type]
    assert sdb._is_sqlite_lock_contention(SAOperationalError("Q", {}, _Other())) is False  # type: ignore[arg-type]
    assert sdb._is_sqlite_lock_contention(sqlite3.OperationalError("temporarily unavailable")) is True


def test_retry_sqlite_backoff_and_rollback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify retry_sqlite exponential backoff cap and session rollback on contention."""
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", sleeps.append)

    class _FakeSess:
        def __init__(self, fail_rollback: bool = False) -> None:
            self.rollbacks = 0
            self.fail_rollback = fail_rollback

        def rollback(self) -> None:
            self.rollbacks += 1
            if self.fail_rollback:
                raise RuntimeError("rb_err")

    class _Holder:
        def __init__(self, session: _FakeSess) -> None:
            self.session = session

    sess_direct, sess_held = _FakeSess(), _FakeSess(fail_rollback=True)
    calls = 0

    @sdb.retriable_uow(
        max_retries=3, base_delay=0.1, max_delay=0.15, backoff_factor=2.0, jitter=False, rollback_on_retry=True
    )
    def _step(_s: _FakeSess, _h: _Holder) -> str:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise sqlite3.OperationalError("database is locked")
        return "ok"

    assert _step(sess_direct, _Holder(sess_held)) == "ok"
    assert (sess_direct.rollbacks, sess_held.rollbacks) == (2, 2)
    assert sleeps == [pytest.approx(0.1), pytest.approx(0.15)]


def test_retry_sqlite_jitter_and_max_retries_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify retry_sqlite jitter scaling, max_retries=1 boundary, and rollback_on_retry=False."""
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    monkeypatch.setattr(random, "uniform", lambda _a, _b: 1.25)

    @sdb.retriable_uow(max_retries=1, base_delay=0.2, jitter=True, rollback_on_retry=False)
    def _once() -> None:
        raise sqlite3.OperationalError("database is busy")

    with pytest.raises(sqlite3.OperationalError, match="database is busy"):
        _once()
    assert sleeps == []

    class _NoRollbackSess:
        def __init__(self) -> None:
            self.rollbacks = 0

        def rollback(self) -> None:
            self.rollbacks += 1

    @sdb.retriable_uow(
        max_retries=2, base_delay=0.2, max_delay=1.0, backoff_factor=2.0, jitter=True, rollback_on_retry=False
    )
    def _jitter_fail(s: _NoRollbackSess) -> None:
        del s
        raise sqlite3.OperationalError("database is locked")

    no_rb = _NoRollbackSess()
    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        _jitter_fail(no_rb)
    assert no_rb.rollbacks == 0
    assert sleeps == [pytest.approx(0.25)]


def test_run_migrations_versions_and_backup_failure_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify run_migrations skips <=current versions on 1.1.0->1.2.0 upgrade, tolerates backup failure, and cleans tmp on backup error."""
    db_v11 = tmp_path / "v11.sqlite"
    raw = sqlite3.connect(db_v11)
    raw.executescript(
        "CREATE TABLE meta (id INT PRIMARY KEY, schema_version VARCHAR NOT NULL, fused_version VARCHAR NOT NULL, draft_config_json JSON NOT NULL, stage_state_json JSON NOT NULL DEFAULT '{}', created_at DATETIME NOT NULL, updated_at DATETIME NOT NULL); "
        "INSERT INTO meta VALUES (1,'1.1.0','0.1.0','{}','{}','2026-01-01T00:00:00Z','2026-01-01T00:00:00Z'); "
        "CREATE TABLE model_versions (version VARCHAR PRIMARY KEY, parent_version VARCHAR, kind VARCHAR NOT NULL, settings_json JSON NOT NULL, blocking_hash VARCHAR NOT NULL, seed INT NOT NULL DEFAULT 42, label_set_id VARCHAR, label_count INT NOT NULL, threshold_weight FLOAT NOT NULL, metrics_json JSON NOT NULL, lineage_json JSON NOT NULL DEFAULT '{}', applied BOOLEAN NOT NULL, created_at DATETIME NOT NULL); "
        "INSERT INTO model_versions VALUES ('v1', NULL, 'em', '{}', '0000000000000000', 42, NULL, 0, 0.0, '{}', '{}', 1, '2026-01-01T00:00:00Z'); "
        "CREATE TABLE labels (id VARCHAR PRIMARY KEY, label_set_id VARCHAR NOT NULL, uid_l VARCHAR NOT NULL, src_l VARCHAR NOT NULL, uid_r VARCHAR NOT NULL, src_r VARCHAR NOT NULL, clerical_match_score FLOAT, reviewer VARCHAR NOT NULL, model_version VARCHAR, queue_source VARCHAR NOT NULL, scores_visible BOOLEAN NOT NULL DEFAULT 0, round_id VARCHAR, note TEXT, created_at DATETIME NOT NULL);"
    )
    raw.close()

    m11_calls = 0
    orig_m11 = sdb.MIGRATIONS["1.1.0"]

    def _spy_m11(conn: Any) -> None:
        nonlocal m11_calls
        m11_calls += 1
        orig_m11(conn)

    monkeypatch.setitem(sdb.MIGRATIONS, "1.1.0", _spy_m11)
    monkeypatch.setattr(sdb, "backup_sqlite", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("disk_full")))
    eng = sdb.create_sqlite_engine(db_v11)
    try:
        with pytest.raises(FuseProblemError) as bak_exc:
            sdb.run_migrations(eng, db_v11)
        assert bak_exc.value.code == "MIGRATION_BACKUP_FAILED"
        assert m11_calls == 0
        with eng.connect() as conn:
            assert conn.execute(text("SELECT schema_version FROM meta WHERE id = 1")).scalar() == "1.1.0"
        monkeypatch.undo()
        monkeypatch.setitem(sdb.MIGRATIONS, "1.1.0", _spy_m11)
        assert sdb.run_migrations(eng, db_v11) == sdb.CURRENT_SCHEMA_VERSION
        assert m11_calls == 0
        assert sdb.run_migrations(eng, db_v11) == sdb.CURRENT_SCHEMA_VERSION
    finally:
        eng.dispose()

    monkeypatch.undo()
    bak_fail_eng = sdb.create_sqlite_engine(tmp_path / "bak_src.sqlite")
    try:
        sdb.init_db(bak_fail_eng)
        with (
            patch.object(sdb, "replace_atomic", side_effect=RuntimeError("swap_boom")),
            pytest.raises(RuntimeError, match="swap_boom"),
        ):
            sdb.backup_sqlite(bak_fail_eng, tmp_path / "bak_dst.sqlite")
        assert list(tmp_path.glob("*.tmp")) == []
    finally:
        bak_fail_eng.dispose()


def test_orm_models_utc_constraints_cascade_and_labels_current_view() -> None:
    """Verify UTCDateTime conversion, DB check/unique/cascade constraints, canonical version IDs, and labels_current canonicalization."""
    assert (mdl.canonical_model_version_id("1"), mdl.canonical_model_version_id("v2")) == ("v1", "v2")
    eng = sdb.create_sqlite_engine(":memory:")
    try:
        sdb.init_db(eng)
        sf = sdb.create_session_factory(eng)
        with sf() as s:
            s.add(mdl.Meta(id=1, draft_config_json={"name": "M"}))
            job = mdl.Job(id="j1", kind="predict", progress=1.0)
            s.add(job)
            s.flush()
            s.add(
                mdl.JobCheckpoint(
                    job_id="j1",
                    step="score",
                    chunk_key="c0",
                    status="done",
                    output_path="p.parquet",
                    row_count=5,
                    duration_ms=12,
                )
            )
            s.add(mdl.BridgeResolution(incremental_job_id="j1", uid="u1", src="crm"))
            s.add(mdl.LabelSet(id="ls1", name="R1", kind="human"))
            s.add(mdl.Synonym(category="fn", term="bob", canonical="robert", scope="global"))
            s.flush()
            t_plus2 = timezone(timedelta(hours=2))
            s.add(
                mdl.Label(
                    id="l_a",
                    label_set_id="ls1",
                    uid_l="20",
                    src_l="erp",
                    uid_r="10",
                    src_r="crm",
                    clerical_match_score=0.0,
                    reviewer="r",
                    queue_source="q",
                    created_at=datetime(2026, 1, 1, 12, 0, tzinfo=t_plus2),
                )
            )
            s.add(
                mdl.Label(
                    id="l_b",
                    label_set_id="ls1",
                    uid_l="10",
                    src_l="crm",
                    uid_r="20",
                    src_r="erp",
                    clerical_match_score=1.0,
                    reviewer="r",
                    queue_source="q",
                    created_at=datetime(2026, 1, 1, 13, 0, tzinfo=UTC),
                )
            )
            s.commit()

        with sf() as s:
            latest = (
                s.execute(
                    text(
                        "SELECT id, unique_id_l, source_dataset_l, unique_id_r, source_dataset_r, clerical_match_score FROM labels_current"
                    )
                )
                .mappings()
                .one()
            )
            assert (
                latest["id"],
                latest["unique_id_l"],
                latest["source_dataset_l"],
                latest["unique_id_r"],
                latest["source_dataset_r"],
                latest["clerical_match_score"],
            ) == ("l_b", "10", "crm", "20", "erp", 1.0)
            lbl_a = s.get(mdl.Label, "l_a")
            assert lbl_a is not None
            assert lbl_a.created_at == datetime(2026, 1, 1, 10, 0, tzinfo=UTC)
            s.delete(s.get(mdl.Job, "j1"))
            s.commit()
            assert s.scalars(select(mdl.JobCheckpoint)).all() == []
            assert s.scalars(select(mdl.BridgeResolution)).all() == []

        with sf() as s:
            s.add(mdl.Job(kind="bad", progress=1.2))
            with pytest.raises(IntegrityError):
                s.flush()
        with sf() as s:
            s.add(mdl.Synonym(category="fn", term="bob", canonical="robert", scope="bad_scope"))
            with pytest.raises(IntegrityError):
                s.flush()
    finally:
        eng.dispose()


def test_staleness_graph_unlocking_and_in_memory_store() -> None:
    """Verify StalenessGraph transitions and in-memory ProjectStore lock/uow/run_in_transaction/model lookup."""
    st_init = StalenessGraph.ensure_initialized({"ingest": "ignored", "custom": {"status": "done"}})
    assert (st_init["ingest"]["status"], st_init["custom"]["status"]) == ("ready", "done")
    s1 = StalenessGraph.mark_stage_done(st_init, "ingest")
    assert (s1["normalize"]["status"], s1["blocking"]["status"], s1["comparisons"]["status"]) == (
        "ready",
        "ready",
        "ready",
    )
    s2 = StalenessGraph.mark_stage_done(s1, "blocking")
    assert s2["training"]["status"] == "locked"
    s3 = StalenessGraph.mark_stage_done(s2, "comparisons")
    assert s3["training"]["status"] == "ready"
    s4 = StalenessGraph.mark_stage_done(s3, "training")
    assert (s4["predict"]["status"], s4["outputs"]["status"], s4["export"]["status"]) == ("ready", "ready", "ready")
    s5 = StalenessGraph.mark_stage_done(s4, "predict", invalidate_downstream=True, reason="Re-scored")
    assert (s5["review"]["status"], s5["dashboard"]["status"]) == ("ready", "ready")
    assert StalenessGraph.invalidate_downstream(s5, "ingest", reason="Reload")["training"]["status"] == "stale"

    mem_store = ProjectStore(":memory:", in_memory=True)
    try:
        assert mem_store.is_closed is True
        mem_store.acquire_lock(allow_reentrant=False)
        assert mem_store.holds_lock is False
        mem_store.initialize_layout("MemProj")
        assert mem_store.is_closed is False
        assert mem_store.backup_sqlite() is None
        assert (
            mem_store.run_in_transaction(
                lambda sess, v: (sess.add(mdl.LabelSet(id="ls_tx", name=v, kind="human")), v)[1], "TxName"
            )
            == "TxName"
        )

        def _abort_uow() -> None:
            with mem_store.uow() as sess:
                sess.add(mdl.LabelSet(id="ls_abort", name="Abort", kind="human"))
                raise RuntimeError("uow_abort")

        with pytest.raises(RuntimeError, match="uow_abort"):
            _abort_uow()
        with mem_store.get_sqlite_session() as s:
            assert s.get(mdl.LabelSet, "ls_tx") is not None
            assert s.get(mdl.LabelSet, "ls_abort") is None
            s.add(mdl.ModelVersion(version="v1", kind="em", applied=False))
            s.add(mdl.ModelVersion(version="v2", kind="retrained", applied=True))
        mv1 = mem_store.get_active_or_latest_model("1")
        mv_act = mem_store.get_active_or_latest_model()
        assert mv1 is not None
        assert mv1.version == "v1"
        assert mv_act is not None
        assert mv_act.version == "v2"
    finally:
        mem_store.close()
        assert mem_store.is_closed is True


def test_project_store_lock_table_counts_and_stage_persistence(tmp_path: Path) -> None:
    """Verify ProjectStore lock reentrancy, table_counts SQLite persistence, stage updates, and write_config Meta recreation."""
    disk_dir = tmp_path / "store_ops"
    with ProjectStore.open_project(disk_dir) as st:
        st.acquire_lock(allow_reentrant=True)
        with pytest.raises(ProjectLockError):
            st.acquire_lock(allow_reentrant=False)
        st.update_table_count("src_a", 42)
        st.update_table_count("src_a", 42)
        st.update_table_count("src_b", 7)
        st.clear_table_counts()
        assert st.get_table_counts() == {"src_a": 42, "src_b": 7}
        st.clear_table_counts("src_b")
        assert st.get_table_count("src_b") is None
        st.mark_stage_done("ingest", invalidate_downstream=True, reason="Fresh")
        assert st.get_stage_state()["ingest"]["status"] == "done"
        assert st.invalidate_downstream_stages("ingest")["ingest"]["status"] == "done"
    assert (disk_dir / ".fuse.lock").read_text(encoding="utf-8").strip().isdigit()
    with ProjectStore.open_project(disk_dir, hydrate=False) as reopened:
        assert reopened.get_table_count("src_a") == 42
        with reopened.get_sqlite_session() as s:
            s.delete(s.get(mdl.Meta, 1))
        reopened.write_config({"name": "RecreatedMeta"})
        assert reopened.read_config()["name"] == "RecreatedMeta"


def test_phonetic_helpers_and_yaml_ro_config_edge_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _format_phone_e164, double_metaphone, soundex, YAML/SQLite RO loaders, and governor OSError handling."""
    assert store_mod._format_phone_e164(None, "US") is None
    assert store_mod._format_phone_e164("   ", "US") is None
    assert store_mod._format_phone_e164("020 7946 0958", "uk") == "+442079460958"
    assert store_mod.double_metaphone(None) is None
    assert store_mod.double_metaphone("   ") == []
    assert store_mod.double_metaphone(12345) == []
    assert store_mod.double_metaphone("Ada") == ["AT"]
    assert store_mod.double_metaphone("Smith") == ["SM0", "XMT"]
    assert store_mod.soundex(None) is None
    assert store_mod.soundex("123") == ""
    assert (store_mod.soundex("Robert"), store_mod.soundex("Ashcraft"), store_mod.soundex("Honeyman")) == (
        "R163",
        "A261",
        "H555",
    )
    assert (
        store_mod.soundex("Zack"),
        store_mod.soundex("Pfister"),
        store_mod.soundex("Tymczak"),
        store_mod.soundex("Lloyd"),
        store_mod.soundex("A1B"),
    ) == ("Z200", "P236", "T522", "L300", "A100")

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(": [unclosed", encoding="utf-8")
    assert store_mod._read_yaml_dict(bad_yaml) is None
    bad_yaml.write_text("- item1\n- item2\n", encoding="utf-8")
    assert store_mod._read_yaml_dict(bad_yaml) is None
    assert store_mod._read_sqlite_config_ro(tmp_path / "missing.sqlite") is None

    yaml_gov_dir = tmp_path / "yaml_gov"
    yaml_gov_dir.mkdir()
    (yaml_gov_dir / "project.yaml").write_text(
        "name: YamlGov\ngovernor_memory_limit_mb: 512\ngovernor_threads: 2\n", encoding="utf-8"
    )
    gov_st = ProjectStore(yaml_gov_dir)
    assert (gov_st.governor.override_mem_limit, gov_st.governor.override_threads) == (512 * 1024**2, 2)

    monkeypatch.setattr(
        gov_st.governor, "calibrate_hardware", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("cal_err"))
    )
    cfg_cal: dict[str, Any] = {}
    assert store_mod._ensure_calibration(gov_st, cfg_cal) is False
    assert "calibration" not in cfg_cal


def test_sqlite_pool_defaults_and_backup_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify QueuePool/StaticPool defaults and backup_sqlite nested parent mkdir + retry on SQLITE_BUSY."""
    mem_eng = sdb.create_sqlite_engine(":memory:")
    disk_eng = sdb.create_sqlite_engine(tmp_path / "pool_def.sqlite")
    try:
        assert isinstance(mem_eng.pool, StaticPool)
        assert isinstance(disk_eng.pool, QueuePool)
        assert disk_eng.pool.size() == 5
        assert getattr(disk_eng.pool, "_max_overflow", None) == 10
        sdb.init_db(disk_eng)
        nested_bak = tmp_path / "nested_bak" / "sub" / "bak.sqlite"
        bak_attempts = 0
        orig_replace = sdb.replace_atomic

        def _flaky_bak(src: Path, dst: Path) -> None:
            nonlocal bak_attempts
            bak_attempts += 1
            if bak_attempts == 1:
                raise sqlite3.OperationalError("database is locked")
            orig_replace(src, dst)

        monkeypatch.setattr(sdb, "replace_atomic", _flaky_bak)
        monkeypatch.setattr(time, "sleep", lambda _s: None)
        sdb.backup_sqlite(disk_eng, nested_bak)
        assert bak_attempts == 2
        assert nested_bak.is_file()
    finally:
        mem_eng.dispose()
        disk_eng.dispose()


def test_retry_sqlite_default_params_and_exponential_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify retry_sqlite default max_retries/delays/jitter bounds and multi-attempt exponential backoff."""
    sleeps: list[float] = []
    uni_calls: list[tuple[float, float]] = []

    def _rec_uni(a: float, b: float) -> float:
        uni_calls.append((a, b))
        return 1.0

    monkeypatch.setattr(time, "sleep", sleeps.append)
    monkeypatch.setattr(random, "uniform", _rec_uni)

    def_attempts = 0

    @sdb.retriable_uow()
    def _default_retry() -> str:
        nonlocal def_attempts
        def_attempts += 1
        raise sqlite3.OperationalError("database is locked")

    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        _default_retry()
    assert def_attempts == 5
    assert uni_calls == [(0.5, 1.5)] * 5
    assert sleeps == [pytest.approx(0.05), pytest.approx(0.1), pytest.approx(0.2), pytest.approx(0.4)]

    @sdb.retriable_uow(max_retries=7, base_delay=0.5, jitter=False)
    def _cap_retry() -> str:
        raise sqlite3.OperationalError("database is locked")

    cap_sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", cap_sleeps.append)
    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        _cap_retry()
    assert cap_sleeps == [
        pytest.approx(0.5),
        pytest.approx(1.0),
        pytest.approx(1.0),
        pytest.approx(1.0),
        pytest.approx(1.0),
        pytest.approx(1.0),
    ]

    exp_sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", exp_sleeps.append)
    exp_calls = 0

    @sdb.retriable_uow(max_retries=4, base_delay=0.1, max_delay=1.0, backoff_factor=2.0, jitter=False)
    def _exp_retry() -> str:
        nonlocal exp_calls
        exp_calls += 1
        if exp_calls < 4:
            raise sqlite3.OperationalError("database is locked")
        return "done"

    assert _exp_retry() == "done"
    assert exp_sleeps == [pytest.approx(0.1), pytest.approx(0.2), pytest.approx(0.4)]


def test_run_migrations_pre_backup_file_none_and_patch_version(tmp_path: Path) -> None:
    """Verify run_migrations writes pre_migrate.bak for 1.0.0 on disk, skips backup for None/:memory:, and skips <=1.1.5."""
    db_v10 = tmp_path / "v10_prebak.sqlite"
    raw = sqlite3.connect(db_v10)
    raw.executescript(
        "CREATE TABLE meta (id INT PRIMARY KEY, schema_version VARCHAR NOT NULL, fused_version VARCHAR NOT NULL, draft_config_json JSON NOT NULL, created_at DATETIME NOT NULL, updated_at DATETIME NOT NULL); "
        "INSERT INTO meta VALUES (1,'1.0.0','0.1.0','{}','2026-01-01T00:00:00Z','2026-01-01T00:00:00Z');"
    )
    raw.close()
    eng = sdb.create_sqlite_engine(db_v10)
    try:
        assert sdb.run_migrations(eng, db_v10) == sdb.CURRENT_SCHEMA_VERSION
        assert db_v10.with_name("project.sqlite.pre_migrate.bak").is_file()
    finally:
        eng.dispose()

    sub_none = tmp_path / "sub_none"
    sub_none.mkdir()
    db_v115 = sub_none / "v115.sqlite"
    raw2 = sqlite3.connect(db_v115)
    raw2.executescript(
        "CREATE TABLE meta (id INT PRIMARY KEY, schema_version VARCHAR NOT NULL, fused_version VARCHAR NOT NULL, draft_config_json JSON NOT NULL, stage_state_json JSON NOT NULL DEFAULT '{}', created_at DATETIME NOT NULL, updated_at DATETIME NOT NULL); "
        "INSERT INTO meta VALUES (1,'1.1.5','0.1.0','{}','{}','2026-01-01T00:00:00Z','2026-01-01T00:00:00Z'); "
        "CREATE TABLE model_versions (version VARCHAR PRIMARY KEY, parent_version VARCHAR, kind VARCHAR NOT NULL, settings_json JSON NOT NULL, blocking_hash VARCHAR NOT NULL, seed INT NOT NULL DEFAULT 42, label_set_id VARCHAR, label_count INT NOT NULL, threshold_weight FLOAT NOT NULL, metrics_json JSON NOT NULL, lineage_json JSON NOT NULL DEFAULT '{}', applied BOOLEAN NOT NULL, created_at DATETIME NOT NULL); "
        "CREATE TABLE labels (id VARCHAR PRIMARY KEY, label_set_id VARCHAR NOT NULL, uid_l VARCHAR NOT NULL, src_l VARCHAR NOT NULL, uid_r VARCHAR NOT NULL, src_r VARCHAR NOT NULL, clerical_match_score FLOAT, reviewer VARCHAR NOT NULL, model_version VARCHAR, queue_source VARCHAR NOT NULL, scores_visible BOOLEAN NOT NULL DEFAULT 0, round_id VARCHAR, note TEXT, created_at DATETIME NOT NULL);"
    )
    raw2.close()
    eng2 = sdb.create_sqlite_engine(db_v115)
    m11_calls = 0
    orig_m11 = sdb.MIGRATIONS["1.1.0"]

    def _spy_m11(conn: Any) -> None:
        nonlocal m11_calls
        m11_calls += 1
        orig_m11(conn)

    try:
        with patch.dict(sdb.MIGRATIONS, {"1.1.0": _spy_m11}):
            assert sdb.run_migrations(eng2, None) == sdb.CURRENT_SCHEMA_VERSION
        assert m11_calls == 0
        assert not db_v115.with_name("project.sqlite.pre_migrate.bak").exists()
    finally:
        eng2.dispose()


def test_orm_column_defaults_and_staleness_graph_non_invalidating_done() -> None:
    """Verify all ORM default column values and StalenessGraph mark_stage_done default non-invalidation."""
    eng = sdb.create_sqlite_engine(":memory:")
    try:
        sdb.init_db(eng)
        sf = sdb.create_session_factory(eng)
        with sf() as s:
            meta = mdl.Meta(draft_config_json={})
            bc = mdl.BlockingCache(rule_hash="h0", input_fingerprint="fp0")
            job = mdl.Job(kind="em")
            ls = mdl.LabelSet(id="ls_d", name="Defaults", kind="human")
            mv = mdl.ModelVersion(version="v_def", kind="em")
            s.add_all([meta, bc, job, ls, mv])
            s.flush()
            rr = mdl.ReviewRound(label_set_id="ls_d", model_in_version="v_def")
            lbl = mdl.Label(
                label_set_id="ls_d", uid_l="1", src_l="a", uid_r="2", src_r="b", reviewer="r", queue_source="q"
            )
            s.add_all([rr, lbl])
            s.commit()
            assert (
                meta.id,
                bc.est_pairs,
                job.progress,
                mv.seed,
                mv.label_count,
                mv.threshold_weight,
                mv.applied,
                rr.current_index,
                lbl.scores_visible,
            ) == (1, None, 0.0, 42, 0, 0.0, False, 0, False)
    finally:
        eng.dispose()

    st = StalenessGraph.ensure_initialized(None)
    for sg in ("ingest", "blocking", "comparisons", "training", "predict"):
        st = StalenessGraph.mark_stage_done(st, sg)
    kept = StalenessGraph.mark_stage_done(st, "blocking")
    assert kept["predict"]["status"] == "done"
    inv = StalenessGraph.mark_stage_done(kept, "blocking", invalidate_downstream=True)
    assert inv["predict"]["status"] == "stale"
    assert inv["predict"]["stale_reason"] == store_mod.DEFAULT_STALE_REASONS["blocking"]


def test_project_store_sqlite_retry_decorators(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify @with_db_retry decorators on ProjectStore methods and table_counts no-op guard for ints > 256."""
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    proj_dir = tmp_path / "retry_proj"
    with ProjectStore.open_project(proj_dir, hydrate=False) as st:
        st.initialize_layout("RetryProj")
        eng = st.get_sqlite_engine()
        fail_next = False

        def _inject_busy(*_a: Any, **_kw: Any) -> None:
            nonlocal fail_next
            if fail_next:
                fail_next = False
                raise sqlite3.OperationalError("database is locked")

        event.listen(eng, "before_cursor_execute", _inject_busy)
        try:
            fail_next = True
            assert st.run_in_transaction(lambda _s: "tx_ok") == "tx_ok"
            fail_next = True
            st.update_table_count("big_tbl", 1000)
            with st.get_sqlite_session() as s:
                m = s.get(mdl.Meta, 1)
                assert m is not None
                ts_before = m.updated_at
            st.update_table_count("big_tbl", 1000)
            with st.get_sqlite_session() as s:
                m = s.get(mdl.Meta, 1)
                assert m is not None
                assert m.updated_at == ts_before
            fail_next = True
            st.clear_table_counts("big_tbl")
            assert st.get_table_count("big_tbl") is None
            fail_next = True
            assert st.mark_stage_done("ingest")["ingest"]["status"] == "done"
            fail_next = True
            st.write_config({**st.read_config(), "name": "RetriedName"})
            st._config_cache = None
            fail_next = True
            assert st.read_config()["name"] == "RetriedName"
        finally:
            event.remove(eng, "before_cursor_execute", _inject_busy)


def test_project_store_edge_lifecycle_calibration_and_ro_sqlite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify relative path in_memory=False, lazy session/uow init, calibration persistence, close(), and RO SQLite invalid JSON."""
    monkeypatch.chdir(tmp_path)
    rel_st = ProjectStore("0_rel_proj")
    assert rel_st.in_memory is False

    ro_db = tmp_path / "ro_bad.sqlite"
    raw = sqlite3.connect(ro_db)
    raw.executescript(
        "CREATE TABLE meta (id INT PRIMARY KEY, draft_config_json TEXT); INSERT INTO meta VALUES (1, '{bad_json');"
    )
    raw.close()
    assert store_mod._read_sqlite_config_ro(ro_db) is None

    proj_dir = tmp_path / "cal_persist"
    with ProjectStore.open_project(proj_dir, hydrate=False) as st, st.get_sqlite_session() as s:
        m = s.get(mdl.Meta, 1)
        assert m is not None
        m.draft_config_json = {"name": "NoCal"}
        m.stage_state_json = {}
        s.add(m)

    with ProjectStore.open_project(proj_dir) as reop:
        con = reop.get_duckdb_connection()
        with reop.get_sqlite_session() as s:
            m = s.get(mdl.Meta, 1)
            assert m is not None
            assert "calibration" in m.draft_config_json
            assert m.stage_state_json["ingest"]["status"] == "ready"
        reop.close()
        with pytest.raises(duckdb.ConnectionException):
            con.execute("SELECT 1")

    raw_st = ProjectStore(tmp_path / "lazy_sess")
    try:
        raw_st.project_dir.mkdir(parents=True, exist_ok=True)

        def _boom_sess() -> None:
            with raw_st.get_sqlite_session() as sess:
                sess.execute(text("SELECT 1"))
                raise RuntimeError("sess_boom")

        with pytest.raises(RuntimeError, match="sess_boom"):
            _boom_sess()
        with raw_st.uow() as s:
            s.execute(text("SELECT 1"))
    finally:
        raw_st.close()


def test_storage_ver_key_meta_noop_and_reinit_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _ver_key suffix/digit edge cases, default apply_governor_limits spill=0, clean_orphan_spills idempotency, and empty Meta read_config."""
    assert store_mod._ver_key(Path("v1.0")) == (0, 0, "v1.0")
    assert store_mod._ver_key(Path("v1.zz")) == (0, 0, "v1.zz")
    assert store_mod._ver_key(Path("clusters_v12.parquet")) == (1, 12, "clusters_v12")
    assert store_mod._ver_key(Path("v3")) == (1, 3, "v3")
    assert store_mod._ver_key(Path("alpha")) == (0, 0, "alpha")

    proj_dir = tmp_path / "reinit_guard"
    with ProjectStore.open_project(proj_dir) as st:
        assert st._duckdb_con is not None
        store_mod.acquire_project_lock(st)
        cal_calls = 0

        def _count_cal(*_a: Any, **_kw: Any) -> int:
            nonlocal cal_calls
            cal_calls += 1
            return cal_calls

        monkeypatch.setattr(st.governor, "calibrate_hardware", _count_cal)
        assert store_mod._ensure_calibration(st, {"calibration": {"ok": 1}}) is False
        assert cal_calls == 0

        est_seen: list[int] = []
        orig_res = st.governor.resolve_temp_directory

        def _rec_res(p: Path, est: int = 0) -> Any:
            est_seen.append(est)
            return orig_res(p, est)

        monkeypatch.setattr(st.governor, "resolve_temp_directory", _rec_res)
        st.apply_governor_limits(st.get_duckdb_connection())
        assert est_seen == [0]

        sweep_calls = 0

        def _count_sweep() -> None:
            nonlocal sweep_calls
            sweep_calls += 1

        monkeypatch.setattr(st, "clean_orphan_spills", _count_sweep)
        st.initialize_layout("Reinit")
        assert sweep_calls == 0

        with st.get_sqlite_session() as s:
            m = s.get(mdl.Meta, 1)
            assert m is not None
            ts_orig = m.updated_at

    with ProjectStore.open_project(proj_dir) as st2:
        with st2.get_sqlite_session() as s:
            m2 = s.get(mdl.Meta, 1)
            assert m2 is not None
            assert m2.updated_at == ts_orig
            s.delete(m2)
        st2._config_cache = None
        assert st2.read_config() == {}


def test_sqlite_ro_uri_special_chars_and_seed_meta_commit_race(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _read_sqlite_config_ro handles '#'/'%' paths via as_uri() and _seed_or_load_meta caches only after SQLite commit."""
    # Arrange
    proj_dir = tmp_path / "Proj #1 %20"
    with ProjectStore.open_project(proj_dir, project_name="HashProj") as st:
        st.write_config({**st.read_config(), "governor_memory_limit_mb": 512, "governor_threads": 2})
        assert not st.yaml_path.exists()

    # Act
    ro_cfg = store_mod._read_sqlite_config_ro(proj_dir / "project.sqlite")
    with ProjectStore.open_project(proj_dir, hydrate=False) as reopened:
        gov_mem = reopened.governor.override_mem_limit
        gov_threads = reopened.governor.override_threads

    # Assert
    assert ro_cfg is not None
    assert ro_cfg["name"] == "HashProj"
    assert (gov_mem, gov_threads) == (512 * 1024**2, 2)

    # Commit failure during _seed_or_load_meta must not poison _config_cache
    race_store = ProjectStore(":memory:", in_memory=True)
    try:
        sdb.run_migrations(race_store.get_sqlite_engine())
        orig_sess = race_store.get_sqlite_session

        @contextmanager
        def _failing_commit() -> Generator[Any, None, None]:
            with orig_sess() as s:
                yield s
                raise RuntimeError("commit_boom")

        monkeypatch.setattr(race_store, "get_sqlite_session", _failing_commit)
        with pytest.raises(RuntimeError, match="commit_boom"):
            store_mod._seed_or_load_meta(race_store, "Uncommitted")
        assert race_store._config_cache is None
    finally:
        race_store.close()


def test_uow_driver_commit_contention_retries_fresh_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify T2-01 deactivated session on driver commit failure propagates cleanly so @retriable_uow retries with a fresh session."""
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    with ProjectStore.open_project(tmp_path / "uow_deact") as st:
        commit_fails = 0
        uow_runs = 0
        eng = st.get_sqlite_engine()

        def _fail_driver_commit(_conn: Any) -> None:
            nonlocal commit_fails
            if commit_fails < 2:
                commit_fails += 1
                raise sqlite3.OperationalError("database is locked")

        event.listen(eng, "commit", _fail_driver_commit)
        try:

            @sdb.retriable_uow(max_retries=5, base_delay=0.001, jitter=False)
            def _write_uow() -> None:
                nonlocal uow_runs
                uow_runs += 1
                with st.uow() as s:
                    s.add(mdl.LabelSet(id="ls_retry", name="Retry", kind="human"))

            _write_uow()
        finally:
            event.remove(eng, "commit", _fail_driver_commit)
        assert commit_fails == 2
        assert uow_runs == 3
        with st.get_sqlite_session() as s:
            assert s.get(mdl.LabelSet, "ls_retry") is not None


def test_batch_table_counts_padded_model_lookup_and_close_reset(tmp_path: Path) -> None:
    """Verify PA1-A2-04 batch table counts, PA3-A2-01 padded model lookup, and PA2-A2-05 close() cache reset."""
    with ProjectStore.open_project(tmp_path / "batch_pad_proj") as st:
        st.write_parquet_atomic("SELECT 1 AS id", st.cache_dir / "v_tbl.parquet", mount_view_as="v_tbl")
        st.update_table_count("src_known", 12)
        assert "v_tbl" in st.hydrated_views

        sql_queries = 0
        eng = st.get_sqlite_engine()

        def _count_sql(*_a: Any, **_kw: Any) -> None:
            nonlocal sql_queries
            sql_queries += 1

        event.listen(eng, "before_cursor_execute", _count_sql)
        try:
            for i in range(10):
                assert st.get_table_count(f"uncached_view_{i}") is None
            assert st.get_table_count("src_known") == 12
            assert sql_queries == 0

            with st._lock:
                st._table_counts_loaded = False
                st._table_counts_cache.clear()
            assert st.get_table_count("uncached_cold_1") is None
            q_after_first = sql_queries
            assert st.get_table_count("uncached_cold_2") is None
            assert st.get_table_count("src_known") == 12
            assert sql_queries == q_after_first
        finally:
            event.remove(eng, "before_cursor_execute", _count_sql)

        with st.uow() as s:
            s.add(
                mdl.ModelVersion(version="v01", kind="em", applied=False, created_at=datetime(2026, 1, 1, tzinfo=UTC))
            )
            s.add(
                mdl.ModelVersion(version="v0002", kind="em", applied=False, created_at=datetime(2026, 1, 2, tzinfo=UTC))
            )
            s.add(mdl.ModelVersion(version="v3", kind="em", applied=False, created_at=datetime(2026, 1, 3, tzinfo=UTC)))
        m_p1 = st.get_active_or_latest_model("v1")
        m_p1_4d = st.get_active_or_latest_model("v0001")
        m_p2 = st.get_active_or_latest_model("v2")
        m_non_num = st.get_active_or_latest_model("custom_missing")
        from types import SimpleNamespace

        assert (m_p1.version if m_p1 else None) == "v01"
        assert (m_p1_4d.version if m_p1_4d else None) == "v01"
        assert (m_p2.version if m_p2 else None) == "v0002"
        assert m_non_num is None
        st.update_config(lambda c: c.__setitem__("active_model_version", "v1"))
        m_cfg = st.get_active_or_latest_model()
        assert (m_cfg.version if m_cfg else None) == "v01"

    assert st.hydrated_views == frozenset()
    assert st._table_counts_cache == {}
    assert st._table_counts_loaded is False
    assert st._config_cache is None
    assert st.is_closed is True
    non_set = SimpleNamespace(_hydrated_views=["existing"])
    store_mod._record_hydrated_view(non_set, "ignored")
    assert non_set._hydrated_views == ["existing"]


def _conc_uow_worker(st: ProjectStore, barrier: threading.Barrier) -> None:
    barrier.wait(timeout=5.0)
    for i in range(16):
        with st.uow() as s:
            s.add(mdl.AuditLog(actor="t", action="step", target=str(i)))
        _ = st.read_config()


def _set_cfg_iter(st: ProjectStore, val: int) -> None:
    st.update_config(lambda c: c.__setitem__("iter", val))


def _conc_cfg_worker(st: ProjectStore, barrier: threading.Barrier) -> None:
    barrier.wait(timeout=5.0)
    for i in range(16):
        _set_cfg_iter(st, i)


def _conc_legacy_locked_write_worker(st: ProjectStore, barrier: threading.Barrier) -> None:
    barrier.wait(timeout=5.0)
    for i in range(16):
        with st._sqlite_lock, st._lock:
            cfg = st.read_config()
            cfg["legacy_settings"] = i
            st.write_config(cfg)
            st.apply_governor_limits()
            st.update_table_count("legacy_tbl", i)


def _conc_cnt_worker(st: ProjectStore, barrier: threading.Barrier) -> None:
    barrier.wait(timeout=5.0)
    for i in range(16):
        st.update_table_count("conc_tbl", i)


def _conc_view_worker(st: ProjectStore, barrier: threading.Barrier) -> None:
    barrier.wait(timeout=5.0)
    for _ in range(16):
        assert isinstance(st.hydrated_views, frozenset)


def test_store_concurrent_uow_config_and_hydrated_views_lock_order(tmp_path: Path) -> None:
    """Verify F-062 _sqlite_lock -> _lock -> _duckdb_lock order across update_config, uow(), and locked metadata writes."""
    import concurrent.futures

    with ProjectStore.open_project(tmp_path / "conc_lock_proj") as st:
        st.get_duckdb_connection()
        barrier = threading.Barrier(5)
        workers = (
            _conc_uow_worker,
            _conc_cfg_worker,
            _conc_legacy_locked_write_worker,
            _conc_cnt_worker,
            _conc_view_worker,
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
            for fut in [pool.submit(fn, st, barrier) for fn in workers]:
                fut.result(timeout=10.0)
        final_cfg = st.read_config()
        assert final_cfg["iter"] == 15
        assert final_cfg["legacy_settings"] == 15
        assert st.get_table_count("legacy_tbl") == 15
        assert st.get_table_count("conc_tbl") == 15


def test_commit_uow_active_vs_deactivated_session_retry_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _commit_uow raises immediately on deactivated sessions/non-contention and retries up to 5 attempts when active."""
    from types import SimpleNamespace

    sleeps: list[float] = []
    monkeypatch.setattr("fused_engine.storage.store.time.sleep", sleeps.append)

    deactivated_calls = 0

    def _deactivated_commit() -> None:
        nonlocal deactivated_calls
        deactivated_calls += 1
        raise sqlite3.OperationalError("database is locked")

    deact_sess = SimpleNamespace(is_active=False, commit=_deactivated_commit)
    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        store_mod._commit_uow(deact_sess)  # type: ignore[arg-type]
    assert deactivated_calls == 1
    assert sleeps == []

    non_lock_sess = SimpleNamespace(is_active=True, commit=lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        store_mod._commit_uow(non_lock_sess)  # type: ignore[arg-type]
    assert sleeps == []

    active_calls = 0

    def _flaky_active_commit() -> None:
        nonlocal active_calls
        active_calls += 1
        if active_calls <= 2:
            raise sqlite3.OperationalError("database is locked")

    store_mod._commit_uow(SimpleNamespace(is_active=True, commit=_flaky_active_commit))  # type: ignore[arg-type]
    assert active_calls == 3
    assert sleeps == [pytest.approx(0.05), pytest.approx(0.10)]

    sleeps.clear()
    exhaust_calls = 0

    def _always_locked() -> None:
        nonlocal exhaust_calls
        exhaust_calls += 1
        raise sqlite3.OperationalError("database is locked")

    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        store_mod._commit_uow(SimpleNamespace(is_active=True, commit=_always_locked))  # type: ignore[arg-type]
    assert exhaust_calls == 5
    assert len(sleeps) == 4


def _in_mem_session_nested_worker(st: ProjectStore, barrier: threading.Barrier) -> None:
    barrier.wait(timeout=5.0)
    for i in range(20):
        with st.get_sqlite_session() as sess:
            sess.add(mdl.AuditLog(actor="mem", action="nested", target=str(i)))
            st.update_table_count("labels", i)
            _ = st.read_config()
            st.get_duckdb_cursor().close()


def _in_mem_update_cfg_worker(st: ProjectStore, barrier: threading.Barrier) -> None:
    barrier.wait(timeout=5.0)
    for i in range(20):
        _set_cfg_iter(st, i)


def test_in_memory_sqlite_session_nested_store_calls_race_update_config(tmp_path: Path) -> None:
    """Verify in_memory ProjectStore aliases _sqlite_lock to _lock so nested store calls inside get_sqlite_session() never deadlock update_config()."""
    import concurrent.futures

    with ProjectStore(tmp_path / "disk_lock_identity") as disk_st:
        assert disk_st._sqlite_lock is not disk_st._lock

    with ProjectStore.open_project(":memory:") as mem_st:
        assert mem_st._sqlite_lock is mem_st._lock
        barrier = threading.Barrier(2)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_in_mem_session_nested_worker, mem_st, barrier)
            f2 = pool.submit(_in_mem_update_cfg_worker, mem_st, barrier)
            f1.result(timeout=10.0)
            f2.result(timeout=10.0)
        assert mem_st.read_config()["iter"] == 19
        assert mem_st.get_table_count("labels") == 19


def test_invalidate_normalization_artifacts_clears_blocking_cache(tmp_path: Path) -> None:
    """Verify ProjectStore.invalidate_normalization_artifacts purges cached BlockingCache rows."""
    with ProjectStore(tmp_path / "norm_inv_bc") as st:
        st.initialize_layout("NormBC")
        with st.uow() as u:
            u.add(mdl.BlockingCache(rule_hash="h_stale", input_fingerprint="fp1", est_pairs=42))
        st.invalidate_normalization_artifacts()
        with st.get_sqlite_session() as s:
            assert s.get(mdl.BlockingCache, "h_stale") is None


def test_w3_store_version_community_ext_inmem_cleanup_and_deterministic_row(tmp_path: Path) -> None:
    """Verify W3-S5-08 Meta.fused_version, H-04 post-load allow_community_extensions=false, L-01 _in_memory_base_dir cleanup, and M-03 deterministic __row."""
    proj_dir = tmp_path / "w3_store_checks"
    with ProjectStore.open_project(proj_dir, project_name="W3Checks") as st:
        with st.get_sqlite_session() as s:
            meta = s.get(mdl.Meta, 1)
            assert meta is not None
            assert meta.fused_version == __version__
        pq.write_table(
            pa.table({"file_row_number": [20, 10], "name": ["Zoe", "Ada"]}), st.sources_dir / "frn_src.parquet"
        )
        st.write_config({**st.read_config(), "sources": [{"name": "frn_src", "columns": ["file_row_number", "name"]}]})
        con = st.get_duckdb_connection()
        st.hydrate_views(con=con)
        assert con.execute(
            "SELECT value FROM duckdb_settings() WHERE name = 'allow_community_extensions'"
        ).fetchone() == ("false",)
        assert con.execute("SELECT damerau_levenshtein('ab', 'ba')").fetchone() == (1,)
        assert con.execute('SELECT __row, file_row_number, name FROM "src_frn_src" ORDER BY __row').fetchall() == [
            (1, 10, "Ada"),
            (2, 20, "Zoe"),
        ]

    mem_st = ProjectStore(":memory:", in_memory=True)
    mem_st.initialize_layout("InMemLeakCheck")
    assert not hasattr(mem_st, "_in_memory_base_dir")
    scratch = tmp_path / "inmem_scratch_dir"
    scratch.mkdir()
    (scratch / "spill.parquet").write_bytes(b"tmp")
    mem_st._in_memory_base_dir = scratch
    assert hasattr(mem_st, "_in_memory_base_dir")
    mem_st.close()
    assert not scratch.exists()
    assert not hasattr(mem_st, "_in_memory_base_dir")


def test_f001_explicit_nonexistent_model_version_returns_none(tmp_path: Path) -> None:
    """Verify F-001: get_active_or_latest_model never falls back when an explicit nonexistent version is requested."""
    with ProjectStore.open_project(tmp_path / "f001_mv") as st:
        with st.uow() as s:
            s.add(mdl.ModelVersion(version="v0001", kind="em", applied=True))
        st.update_config(lambda c: c.__setitem__("active_model_version", "v0001"))

        assert st.get_active_or_latest_model("v999") is None
        assert st.get_active_or_latest_model("nonexistent") is None
        applied = st.get_active_or_latest_model()
        assert applied is not None
        assert applied.version == "v0001"
        blank = st.get_active_or_latest_model("   ")
        assert blank is not None
        assert blank.version == "v0001"


def test_f016_resolve_model_version_variants_and_strict_non_fallback(tmp_path: Path) -> None:
    """Verify F-016: canonical resolve_model_version resolves all numeric/padded variants and strictly enforces F-001 non-fallback."""
    from fused_engine.api.deps import get_model_version, lookup_model_version
    from fused_engine.cluster import incremental_common as ic
    from fused_engine.cluster import runner as cluster_runner
    from fused_engine.training import model_registry

    assert not hasattr(ic, "_model_version_variants")
    assert not hasattr(cluster_runner, "_model_version_variants")
    with ProjectStore.open_project(tmp_path / "f016_mv") as st:
        with st.uow() as s:
            s.add(
                mdl.ModelVersion(version="v01", kind="em", applied=False, created_at=datetime(2026, 1, 1, tzinfo=UTC))
            )
            s.add(
                mdl.ModelVersion(version="v0002", kind="em", applied=True, created_at=datetime(2026, 1, 2, tzinfo=UTC))
            )
            s.add(
                mdl.ModelVersion(
                    version="custom_tag", kind="em", applied=False, created_at=datetime(2026, 1, 3, tzinfo=UTC)
                )
            )

        with st.get_sqlite_session() as s:
            # Variant resolution across padded/unpadded/bare forms
            for q in ("v01", "v1", "v0001", "1", 1, "0001", "V1"):
                hit = mdl.resolve_model_version(s, q)
                assert hit is not None
                assert hit.version == "v01"
            for q in ("v0002", "v2", "2", 2):
                hit = mdl.resolve_model_version(s, q)
                assert hit is not None
                assert hit.version == "v0002"
            custom = mdl.resolve_model_version(s, "custom_tag")
            assert custom is not None
            assert custom.version == "custom_tag"

            # F-001 strict non-fallback: explicit nonexistent version returns None even with fallback_active=True
            for missing in ("v999", "999", "nonexistent", "v¹"):
                assert mdl.resolve_model_version(s, missing) is None
                assert mdl.resolve_model_version(s, missing, fallback_active=True, cfg_active_version="v2") is None
                assert lookup_model_version(s, missing) is None

            # Blank / None respects fallback_active
            assert mdl.resolve_model_version(s, None) is None
            assert mdl.resolve_model_version(s, "   ") is None
            act = mdl.resolve_model_version(s, None, fallback_active=True)
            assert act is not None
            assert act.version == "v0002"
            act_deps = get_model_version(s, None)
            assert act_deps is not None
            assert act_deps.version == "v0002"
            tr_hit = model_registry._get_model_version(s, "v0001")
            assert tr_hit is not None
            assert tr_hit.version == "v01"

        # Without applied flag, cfg_active_version wins over latest created_at
        with st.uow() as s:
            mv2 = mdl.resolve_model_version(s, "v2")
            assert mv2 is not None
            mv2.applied = False
            s.add(mv2)
        with st.get_sqlite_session() as s:
            cfg_hit = mdl.resolve_model_version(s, None, fallback_active=True, cfg_active_version="v1")
            assert cfg_hit is not None
            assert cfg_hit.version == "v01"
            latest_hit = mdl.resolve_model_version(s, None, fallback_active=True, cfg_active_version="v999")
            assert latest_hit is not None
            assert latest_hit.version == "custom_tag"


def test_f018_metadata_and_invalidation_errors_propagate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify F-018: store metadata, invalidation, and view hydration propagate real DB errors instead of silently suppressing them."""
    with ProjectStore.open_project(tmp_path / "f018_err") as st:
        st.update_table_count("src_ok", 10)
        _ = st.get_duckdb_connection()

        def _boom(*_a: Any, **_kw: Any) -> Any:
            raise RuntimeError("sqlite_io_failure")

        monkeypatch.setattr(st, "get_sqlite_session", _boom)
        with pytest.raises(RuntimeError, match="sqlite_io_failure"):
            st.get_active_or_latest_model()
        st._table_counts_loaded = False
        with pytest.raises(RuntimeError, match="sqlite_io_failure"):
            st.get_table_counts()
        monkeypatch.undo()

        monkeypatch.setattr(st, "uow", _boom)
        with pytest.raises(RuntimeError, match="sqlite_io_failure"):
            st.update_table_count("src_ok", 99)
        assert st._table_counts_cache["src_ok"] == 10
        with pytest.raises(RuntimeError, match="sqlite_io_failure"):
            st.clear_table_counts("src_ok")
        assert st._table_counts_cache["src_ok"] == 10
        with pytest.raises(RuntimeError, match="sqlite_io_failure"):
            st.invalidate_normalization_artifacts()
        monkeypatch.undo()

        pq.write_table(pa.table({"id": [1]}), st.cache_dir / "clusters_v1.parquet")
        closed_con = duckdb.connect(":memory:")
        closed_con.close()
        with pytest.raises(duckdb.ConnectionException):
            st.hydrate_views(closed_con)


def test_f058_closed_store_never_recreates_engines_or_bypasses_lock(tmp_path: Path) -> None:
    """Verify F-058: closed ProjectStore permanently raises ProjectStoreClosedError without recreating SQLite/DuckDB."""
    from fused_engine.storage.store import ProjectStoreClosedError

    proj_dir = tmp_path / "f058_closed"
    st = ProjectStore.open_project(proj_dir, project_name="ClosedCheck")
    _ = st.get_duckdb_connection()
    st.close()

    assert st.is_closed is True
    assert st.holds_lock is False
    for call in (
        st.get_sqlite_engine,
        st.get_duckdb_connection,
        st.get_duckdb_cursor,
        st.read_config,
        lambda: st.write_config({"name": "Illegal"}),
        lambda: st.acquire_lock(allow_reentrant=True),
        st.get_active_or_latest_model,
    ):
        with pytest.raises(ProjectStoreClosedError):
            call()
    assert st._sqlite_engine is None
    assert st._duckdb_con is None
    assert st.holds_lock is False


def test_f062_uow_and_close_preserve_lock_order_without_deadlock(tmp_path: Path) -> None:
    """Verify F-062: uow() calling read_config()/get_duckdb_cursor() concurrently with close() has no AB-BA deadlock."""
    proj_dir = tmp_path / "f062_lock_order"
    st = ProjectStore.open_project(proj_dir, project_name="LockOrder")
    _ = st.get_duckdb_connection()
    in_uow = threading.Event()
    close_started = threading.Event()
    errors: list[BaseException] = []

    def _uow_worker() -> None:
        try:
            with st.uow() as sess:
                in_uow.set()
                assert close_started.wait(timeout=5.0)
                cfg = st.read_config()
                assert cfg["name"] == "LockOrder"
                cur = st.get_duckdb_cursor()
                cur.close()
                sess.add(mdl.AuditLog(actor="f062", action="uow_ok", target="lock"))
        except BaseException as exc:
            errors.append(exc)

    def _close_worker() -> None:
        try:
            assert in_uow.wait(timeout=5.0)
            close_started.set()
            st.close()
        except BaseException as exc:
            errors.append(exc)

    t_uow = threading.Thread(target=_uow_worker)
    t_close = threading.Thread(target=_close_worker)
    t_uow.start()
    t_close.start()
    t_uow.join(timeout=5.0)
    t_close.join(timeout=5.0)

    assert not t_uow.is_alive()
    assert not t_close.is_alive()
    assert errors == []
    assert st.is_closed is True


def test_f026_parquet_backup_stage_commit_and_rollback(tmp_path: Path) -> None:
    """Verify ParquetBackupStage snapshots existing files, unlinks newly created targets on rollback, and cleans .bak on commit."""
    from fused_engine.storage.parquet_backup import ParquetBackupStage

    existing = tmp_path / "clusters_v1.parquet"
    created = tmp_path / "inc_part.parquet"
    existing.write_bytes(b"original-bytes")

    stage = ParquetBackupStage()
    assert stage.has_staged is False
    bak = stage.stage(existing)
    assert bak is not None
    assert bak.is_file()
    assert stage.stage(existing) == bak
    assert stage.stage(created) is None
    assert stage.has_staged is True

    existing.write_bytes(b"mutated-bytes")
    created.write_bytes(b"new-bytes")

    restored = stage.restore()
    assert restored == [existing]
    assert existing.read_bytes() == b"original-bytes"
    assert not created.exists()
    assert not bak.exists()

    # Second restore() must be idempotent and never delete the restored pre-existing file.
    assert stage.restore() == []
    assert existing.is_file()
    assert existing.read_bytes() == b"original-bytes"

    stage2 = ParquetBackupStage()
    bak2 = stage2.stage(existing)
    assert bak2 is not None
    assert bak2.is_file()
    stage2.cleanup()
    assert not bak2.exists()
    assert existing.read_bytes() == b"original-bytes"


def test_store_metadata_uninitialized_and_missing_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify store_metadata safely handles uninitialized stores and missing-table SQLite DBs."""
    uninit = ProjectStore(tmp_path / "uninit_meta")
    assert uninit.get_active_or_latest_model() is None
    uninit.update_table_count("t1", 5)
    assert uninit.get_table_count("t1") == 5
    assert uninit.get_table_counts() == {"t1": 5}
    uninit.clear_table_counts()
    uninit.clear_table_counts("t1")
    assert uninit.get_table_count("t1") is None
    uninit.cache_dir.mkdir(parents=True)
    (uninit.cache_dir / "norm_a.parquet").write_bytes(b"p")
    (uninit.cache_dir / "tf_col.parquet").write_bytes(b"t")
    uninit._config_cache = {}
    monkeypatch.setattr(uninit, "invalidate_downstream_stages", lambda *_a, **_kw: {})
    uninit.invalidate_normalization_artifacts()
    assert not (uninit.cache_dir / "norm_a.parquet").exists()
    assert not (uninit.cache_dir / "tf_col.parquet").exists()
    uninit.close()

    no_tbl_dir = tmp_path / "no_meta_tbl"
    no_tbl_dir.mkdir()
    sqlite3.connect(no_tbl_dir / "project.sqlite").close()
    no_tbl = ProjectStore(no_tbl_dir)
    assert no_tbl.get_active_or_latest_model() is None
    no_tbl.update_table_count("t1", 7)
    no_tbl.clear_table_counts("t1")
    assert no_tbl.get_table_counts() == {}
    smeta._clear_blocking_cache_rows(no_tbl)
    no_tbl.close()


def test_store_metadata_cache_invalidation_and_error_propagation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify live metadata caching, blocking-hash sync, and real OperationalError propagation."""
    with ProjectStore.open_project(tmp_path / "meta_live") as st:
        st.update_table_count("t1", 5)
        st.update_table_count("t1", 5)
        st.clear_table_counts("nonexistent")
        assert st.get_table_count("t1") == 5
        st.clear_table_counts("t1")
        assert st._table_counts_loaded is True
        assert st.get_table_count("t1") is None

        con = st.get_duckdb_connection()
        con.execute("CREATE TABLE norm_src1 AS SELECT 1 AS id")
        st._hydrated_views.add("norm_src1")
        st.mark_stage_done("ingest")
        st.mark_stage_done("normalize")
        st.invalidate_normalization_artifacts(reason="custom_norm")
        assert st.get_stage_state()["normalize"]["stale_reason"] == "custom_norm"
        assert "norm_src1" not in st.hydrated_views

        st._config_cache = None
        st.write_config({**st.read_config(), "active_blocking_hash": "h1"})
        st.write_config({**st.read_config(), "active_blocking_hash": ""})

        bad_op = SAOperationalError("SELECT 1", {}, sqlite3.OperationalError("database disk image is malformed"))
        monkeypatch.setattr(st, "get_sqlite_session", lambda: (_ for _ in ()).throw(bad_op))
        for call in (st.get_active_or_latest_model, lambda: smeta.get_table_counts(st)):
            st._table_counts_loaded = False
            with pytest.raises(SAOperationalError):
                call()
        monkeypatch.setattr(st, "uow", lambda: (_ for _ in ()).throw(bad_op))
        for write_call in (
            lambda: st.update_table_count("t2", 9),
            lambda: st.clear_table_counts("t2"),
            st.invalidate_normalization_artifacts,
        ):
            st._table_counts_loaded = False
            with pytest.raises(SAOperationalError):
                write_call()


def test_database_busy_timeouts_and_errorcode_detection(tmp_path: Path) -> None:
    """Verify non-default busy_timeout PRAGMA and sqlite_errorcode lock detection."""
    for timeout_s, expected_ms in ((5.0, 5000), (20.0, 20000)):
        eng = sdb.create_sqlite_engine(tmp_path / f"to_{expected_ms}.sqlite", timeout=timeout_s)
        try:
            with eng.connect() as conn:
                assert conn.execute(text("PRAGMA busy_timeout")).scalar() == expected_ms
        finally:
            eng.dispose()

    for code, expected in ((5, True), (6, True), (7, False)):
        err_obj = type("Err", (), {"sqlite_errorcode": code})()
        assert sdb._is_sqlite_lock_contention(SAOperationalError("Q", {}, err_obj)) is expected


def test_database_retriable_uow_rollback_on_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify retriable_uow rolls back arg/kwarg sessions only when rollback_on_retry=True."""
    monkeypatch.setattr("fused_engine.storage.database.time.sleep", lambda _d: None)
    rollbacks: list[str] = []

    class _Sess:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def rollback(self) -> None:
            rollbacks.append(self.tag)

    class _Holder:
        def __init__(self, tag: str) -> None:
            self.session = _Sess(tag)

    for do_rb in (True, False):
        attempts = 0
        rollbacks.clear()

        @sdb.retriable_uow(max_retries=2, base_delay=0.0, jitter=False, rollback_on_retry=do_rb)
        def _target(_s: Any, *, holder: Any) -> str:
            del holder
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise SAOperationalError("Q", {}, sqlite3.OperationalError("database is locked"))
            return "ok"

        assert _target.__name__ == "_target"
        assert _target(_Sess("pos"), holder=_Holder("kw")) == "ok"
        assert rollbacks == (["pos", "kw"] if do_rb else [])


def test_database_backup_and_ensure_current_views(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify :memory: backup no-op, missing tmp cleanup on error, and _ensure_current_views drift check."""
    db_p = tmp_path / "mig_edges.sqlite"
    eng = sdb.create_sqlite_engine(db_p)
    try:
        sdb.init_db(eng)
        sdb.backup_sqlite(eng, ":memory:")
        assert not (tmp_path / ":memory:").exists()

        with (
            patch.object(eng, "connect", side_effect=RuntimeError("conn_boom")),
            pytest.raises(RuntimeError, match="conn_boom"),
        ):
            sdb.backup_sqlite(eng, tmp_path / "never_written.sqlite")

        recreate_calls = 0
        orig_recreate = sdb._recreate_views

        def _spy_recreate(c: Any) -> None:
            nonlocal recreate_calls
            recreate_calls += 1
            orig_recreate(c)

        monkeypatch.setattr(sdb, "_recreate_views", _spy_recreate)
        sdb._ensure_current_views(eng)
        assert recreate_calls == 0
        with eng.begin() as c:
            c.execute(text("DROP VIEW labels_current"))
            c.execute(text("CREATE VIEW labels_current AS SELECT 1 AS x"))
        sdb._ensure_current_views(eng)
        assert recreate_calls == 1
    finally:
        eng.dispose()


def test_database_ro_schema_probe_wal_snapshot_and_pre_migrate_restore(tmp_path: Path) -> None:
    """Verify RO schema probe edge cases, non-empty WAL snapshot skip, and pre_migrate.bak restore."""
    no_meta_db = tmp_path / "no_meta.sqlite"
    sqlite3.connect(no_meta_db).close()
    assert sdb._probe_sqlite_schema_version_ro(no_meta_db) == (True, None)

    empty_ver_db = tmp_path / "empty_ver.sqlite"
    with sqlite3.connect(empty_ver_db) as raw:
        raw.execute("CREATE TABLE meta (id INT PRIMARY KEY, schema_version TEXT)")
        raw.execute("INSERT INTO meta VALUES (1, '')")
        raw.commit()
    assert sdb._probe_sqlite_schema_version_ro(empty_ver_db) == (True, "1.0.0")

    wal_db = tmp_path / "wal_restore.sqlite"
    eng_wal = sdb.create_sqlite_engine(wal_db)
    try:
        with eng_wal.begin() as c:
            c.execute(text("CREATE TABLE t (x INT)"))
            c.execute(text("INSERT INTO t VALUES (1)"))
        sdb.backup_sqlite(eng_wal, wal_db.with_name("project.sqlite.pre_migrate.bak"))
        wal_db.with_name("wal_restore.sqlite-wal").write_bytes(b"nonempty")
        assert sdb._snapshot_pre_migrate_raw(wal_db) is None
        with eng_wal.begin() as c:
            c.execute(text("INSERT INTO t VALUES (2)"))
        sdb._restore_sqlite_after_failed_migration(eng_wal, wal_db, None)
    finally:
        eng_wal.dispose()
    with sqlite3.connect(wal_db) as raw:
        assert raw.execute("SELECT x FROM t").fetchall() == [(1,)]


def test_store_commit_retry_reentrant_lock_legacy_upgrade_and_duckdb_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _commit_uow 5-attempt retry/exhaustion, acquire_lock(allow_reentrant=False), legacy upgrade gate, and DuckDB init cleanup."""
    monkeypatch.setattr("fused_engine.storage.store.time.sleep", lambda _d: None)

    class _FlakySess:
        def __init__(self, fail_times: int) -> None:
            self.is_active = True
            self.attempts = 0
            self.fail_times = fail_times

        def commit(self) -> None:
            self.attempts += 1
            if self.attempts <= self.fail_times:
                raise SAOperationalError("COMMIT", {}, sqlite3.OperationalError("database is locked"))

    s_ok = _FlakySess(fail_times=4)
    store_mod._commit_uow(s_ok)  # type: ignore[arg-type]
    assert s_ok.attempts == 5

    s_fail = _FlakySess(fail_times=5)
    with pytest.raises(SAOperationalError):
        store_mod._commit_uow(s_fail)  # type: ignore[arg-type]
    assert s_fail.attempts == 5

    with ProjectStore.open_project(tmp_path / "lock_reent") as st:
        with pytest.raises(ProjectLockError):
            st.acquire_lock(allow_reentrant=False)

        up_calls = 0
        monkeypatch.setattr(
            store_mod, "upgrade_legacy_sqlite_payloads", lambda *_a: (_ for _ in ()).throw(RuntimeError("up_called"))
        )
        with pytest.raises(RuntimeError, match="up_called"):
            st._upgrade_legacy_format_artifacts(
                {"format_version": "0.9.0"}, had_existing_sqlite=True, ran_schema_migration=False
            )
        st._upgrade_legacy_format_artifacts(
            {"format_version": "2.0.0"}, had_existing_sqlite=True, ran_schema_migration=False
        )
        assert up_calls == 0

    st_duck = ProjectStore(tmp_path / "duck_cleanup")
    st_duck.initialize_layout("DuckClean")
    try:
        st_duck._spills_cleaned = False
        orphan = st_duck.temp_dir / "spill.tmp"
        orphan.write_bytes(b"spill")
        monkeypatch.setattr(
            store_mod, "load_bundled_extensions", lambda _c: (_ for _ in ()).throw(RuntimeError("ext_fail"))
        )
        with pytest.raises(RuntimeError, match="ext_fail"):
            st_duck.get_duckdb_connection()
        assert not orphan.exists()
        assert st_duck._duckdb_con is None
    finally:
        st_duck.close()


def test_locking_staleness_and_udfs_edge_cases(tmp_path: Path) -> None:
    """Verify locking PID/release guards, StalenessGraph gating, and phonetic soundex/UDF probes."""
    with ProjectStore.open_project(tmp_path / "pid_lock", hydrate=False) as st:
        lock_mod.release_project_lock(st)
        assert st.holds_lock is False
        assert int((tmp_path / "pid_lock" / ".fuse.lock").read_text(encoding="utf-8").strip()) == os.getpid()
        lock_mod.release_project_lock(st)

    with ProjectStore.open_project(":memory:") as mem:
        lock_mod.release_project_lock(mem)
        assert mem.holds_lock is False

    s = StalenessGraph.ensure_initialized(None)
    s = StalenessGraph.mark_stage_done(s, "ingest")
    s = StalenessGraph.mark_stage_done(s, "blocking")
    s = StalenessGraph.mark_stage_done(s, "normalize")
    assert s["training"]["status"] == "locked"
    s = StalenessGraph.mark_stage_done(s, "comparisons")
    assert s["training"]["status"] == "ready"
    s = StalenessGraph.mark_stage_done(s, "ingest", invalidate_downstream=True, reason="src_edit")
    assert s["blocking"]["status"] == "stale"
    assert s["blocking"]["stale_reason"] == "src_edit"
    assert s["training"]["status"] == "ready"

    assert udfs_mod.soundex(None) is None
    assert udfs_mod.soundex("") == ""
    assert udfs_mod.soundex("123") == ""
    assert udfs_mod.soundex("Robert") == "R163"
    assert udfs_mod.soundex("Rupert") == "R163"
    assert udfs_mod.soundex("Ashcraft") == "A261"
    assert udfs_mod.soundex("Pfister") == "P236"
    assert stale_mod.StalenessGraph.ensure_initialized(None)["ingest"]["status"] == "ready"

    con = duckdb.connect(":memory:")
    try:
        assert udfs_mod._ok(con, "SELECT 1") is True
        assert udfs_mod._ok(con, "SELECT * FROM nonexistent_table") is False
    finally:
        con.close()


def test_w1b_metadata_writes_route_through_uow_begin_immediate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify write_config, update_table_count, clear_table_counts, and stage mutations serialize via store.uow()."""
    with ProjectStore.open_project(tmp_path / "uow_meta_proj") as st:
        uow_calls = 0
        orig_uow = st.uow

        @contextmanager
        def _counting_uow() -> Any:
            nonlocal uow_calls
            uow_calls += 1
            with orig_uow() as s:
                yield s

        monkeypatch.setattr(st, "uow", _counting_uow)

        st.write_config({**st.read_config(), "uow_check": 1})
        assert uow_calls == 1

        st.update_table_count("src_a", 42)
        assert uow_calls == 2

        st.clear_table_counts("src_a")
        assert uow_calls == 3

        st.mark_stage_done("ingest")
        assert uow_calls == 4

        st.invalidate_downstream_stages("ingest", reason="edited")
        assert uow_calls == 5


def _race_duck_cursor(store: ProjectStore, bar: threading.Barrier) -> None:
    bar.wait(timeout=5.0)
    with suppress(store_mod.ProjectStoreClosedError):
        cur = store.get_duckdb_cursor()
        cur.close()


def _race_uow_writes(store: ProjectStore, bar: threading.Barrier) -> None:
    bar.wait(timeout=5.0)
    with suppress(store_mod.ProjectStoreClosedError):
        for i in range(6):
            with store.uow() as s:
                s.add(mdl.AuditLog(actor="race", action="uow", target=str(i)))


def _race_cfg_writes(store: ProjectStore, bar: threading.Barrier) -> None:
    bar.wait(timeout=5.0)
    with suppress(store_mod.ProjectStoreClosedError):
        for i in range(6):
            store.write_config({**store.read_config(), "race_iter": i})


def _race_conn_or_close(store: ProjectStore, bar: threading.Barrier, close_now: bool) -> None:
    bar.wait(timeout=5.0)
    if close_now:
        store.close()
    else:
        _ = store.get_duckdb_connection()


def test_w1b_lazy_duckdb_hydration_and_sqlite_uow_no_deadlock(tmp_path: Path) -> None:
    """Verify unhydrated disk get_duckdb_connection()/get_duckdb_cursor() never deadlocks with uow()/write_config()/close()."""
    import concurrent.futures

    for round_idx in range(4):
        proj_dir = tmp_path / f"lazy_hydrate_race_{round_idx}"
        with ProjectStore.open_project(proj_dir, project_name="RaceProj", hydrate=False) as seed_st:
            pq.write_table(pa.table({"id": [1, 2]}), seed_st.cache_dir / "clusters_v1.parquet")
            scored_dir = seed_st.pairs_dir / "scored" / "v1"
            scored_dir.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table({"unique_id_l": [1], "unique_id_r": [2]}), scored_dir / "part_0.parquet")
            seed_st.update_table_count("clusters", 2)
            seed_st.update_table_count("scored_pairs", 1)

        st = ProjectStore.open_project(proj_dir, hydrate=False)
        assert st._duckdb_con is None
        barrier = threading.Barrier(4)
        close_now = round_idx >= 2
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                futs = [
                    pool.submit(_race_duck_cursor, st, barrier),
                    pool.submit(_race_uow_writes, st, barrier),
                    pool.submit(_race_cfg_writes, st, barrier),
                    pool.submit(_race_conn_or_close, st, barrier, close_now),
                ]
                for fut in futs:
                    fut.result(timeout=10.0)
        finally:
            if not st.is_closed:
                st.close()


@pytest.mark.parametrize(
    ("raw_val", "expected"),
    [
        (None, None),
        ("", []),
        ("   ", []),
        ("12345", []),
        (12345, []),
        ("Ada", ["AT"]),
        ("Smith", ["SM0", "XMT"]),
        ("John Smith", ["JN SM0", "AN XMT"]),
        ("Acme Corp", ["AKM KRP"]),
        ("Mary Jane Watson", ["MR JN ATSN", "MR AN FTSN"]),
        ("John   Smith", ["JN SM0", "AN XMT"]),
        ("John 123 Smith", ["JN SM0", "AN XMT"]),
    ],
)
def test_double_metaphone_multiword_and_edge_cases(raw_val: Any, expected: list[str] | None) -> None:
    """Verify udfs.double_metaphone encodes each word independently while keeping single-word and empty/None behavior identical."""
    assert udfs_mod.double_metaphone(raw_val) == expected
