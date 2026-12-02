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
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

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
import fused_engine.storage.models as mdl
import fused_engine.storage.store as store_mod
from fused_engine.api.deps import set_active_store
from fused_engine.app import FuseProblemError, _mount_all_routers, create_app
from fused_engine.governor import LOW_MEMORY_THRESHOLD_BYTES, MIN_DUCKDB_MEMORY_BYTES, MemoryGovernor, MemoryInfo
from fused_engine.storage.store import ProjectLockError, ProjectStore, StalenessGraph

_PROP_SETTINGS = settings(max_examples=50, deadline=None)


@given(
    samples=st.lists(
        st.tuples(st.integers(min_value=1024 * 1024**2, max_value=128 * 1024**3), st.integers(min_value=64 * 1024**2, max_value=128 * 1024**3), st.integers(min_value=256 * 1024**2, max_value=64 * 1024**3)), min_size=2, max_size=12
    ),
    est_spill=st.integers(min_value=0, max_value=8 * 1024**3),
)
@example(samples=[(8 * 1024**3, LOW_MEMORY_THRESHOLD_BYTES - 1, 1024**3), (8 * 1024**3, LOW_MEMORY_THRESHOLD_BYTES, 10 * 1024**3)], est_spill=2 * 1024**3)
@_PROP_SETTINGS
def test_memory_governor_hysteresis_and_monotonic_bounds_properties(samples: list[tuple[int, int, int]], est_spill: int) -> None:
    """Property test: MemoryGovernor enforces exact low-memory/thread thresholds, >=256 MiB clamping, and spill hysteresis."""
    gov = MemoryGovernor()
    proj_tmp = Path("/virtual_proj/temp")
    fallback_tmp = Path(tempfile.gettempdir()) / "fused_temp"
    cpu_cnt = max(1, os.cpu_count() or 1)
    prev_total: int | None = None
    prev_avail: int | None = None
    prev_limit: int | None = None

    for raw_total, raw_avail, proj_free in samples:
        total_b = max(raw_total, raw_avail)
        with patch.object(gov, "get_memory_info", return_value=MemoryInfo(total_b, raw_avail)), patch.object(gov, "get_disk_free_bytes", side_effect=lambda p, pf=proj_free: 32 * 1024**3 if str(fallback_tmp) in str(p) else pf):
            low_flag = gov.is_low_memory()
            threads = gov.calculate_threads()
            limit_b = gov.calculate_duckdb_memory_limit()
            chosen_dir, max_spill = gov.resolve_temp_directory(proj_tmp, est_spill)

        assert low_flag is (raw_avail < LOW_MEMORY_THRESHOLD_BYTES)
        assert threads == min(cpu_cnt, max(1, limit_b // (384 << 20)))
        assert limit_b >= MIN_DUCKDB_MEMORY_BYTES
        assert max_spill >= MIN_DUCKDB_MEMORY_BYTES
        expected_dir = fallback_tmp if (proj_free < est_spill + (2 << 30) and proj_free < 32 * 1024**3) else proj_tmp
        assert chosen_dir == expected_dir
        if prev_total is not None and prev_avail is not None and prev_limit is not None and total_b == prev_total and raw_avail >= prev_avail:
            assert limit_b >= prev_limit
        prev_total = total_b
        prev_avail = raw_avail
        prev_limit = limit_b


def test_parquet_os_replace_retries_winerror_5_and_32_permission_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify replace_atomic and write_parquet_atomic retry transient WinError 5/32 PermissionErrors and clean up on exhaustion."""
    monkeypatch.setattr(su.replace_atomic.retry, "wait", tenacity.wait_none())
    real_path_replace = Path.replace
    attempts = 0
    win_errors = (PermissionError(13, "Access is denied", None, 5), PermissionError(13, "The process cannot access the file because it is being used by another process", None, 32))

    def _flaky_replace(self_path: Path, target: Path) -> Path:
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise win_errors[attempts - 1]
        return real_path_replace(self_path, target)

    with ProjectStore.open_project(tmp_path / "winerr_proj") as store:
        out_pq = store.cache_dir / "retried.parquet"
        with patch.object(Path, "replace", _flaky_replace):
            rows = store.write_parquet_atomic("SELECT 1 AS unique_id, 'Ada' AS fn UNION ALL SELECT 2, 'Bob'", out_pq, mount_view_as="norm_retried")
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


@pytest.mark.parametrize(("msg", "is_op", "expected"), [("database is locked", True, True), ("database is busy", True, True), ("database table is locked", True, True), ("no such table: test", True, False), ("invalid", False, False)])
def test_c04_sqlite_retry_uow_and_g05_staleness_dag(msg: str, is_op: bool, expected: bool, tmp_path: Path) -> None:
    """Verify C-04 @retriable_uow / retry_sqlite SQLITE_BUSY handling and G-05 stage staleness DAG invalidation."""
    exc = sqlite3.OperationalError(msg) if is_op else ValueError(msg)
    assert sdb._is_sqlite_lock_contention(exc) is expected
    assert sdb.retriable_uow is not None

    state = StalenessGraph.ensure_initialized(None)
    assert state["ingest"]["status"] == "ready"
    assert state["training"]["status"] == "locked"
    for stage in ("ingest", "blocking", "comparisons", "training", "predict", "review", "dashboard", "outputs", "export"):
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

    @sdb.retry_sqlite(max_retries=20, base_delay=0.005, max_delay=0.1, jitter=True)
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
        cst.yaml_path.write_text("name: ManualDiskEdit\ndescription: edited_externally\nlink_mode: link_only\n", encoding="utf-8")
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
            s.add(mdl.Label(id="l1", label_set_id="ls1", uid_l="10", src_l="c", uid_r="20", src_r="e", clerical_match_score=1.0, reviewer="a", queue_source="u", scores_visible=True))

        bak = st.backup_sqlite()
        assert bak is not None
        assert bak.name == "project.sqlite.bak"
        assert bak.is_file()

        with st.get_sqlite_session() as s:
            row = s.execute(text("SELECT unique_id_l, source_dataset_l, unique_id_r, source_dataset_r, scores_visible FROM labels_current WHERE label_set_id='ls1'")).mappings().one()
            assert (row["unique_id_l"], row["source_dataset_l"], row["unique_id_r"], row["source_dataset_r"], bool(row["scores_visible"])) == ("10", "c", "20", "e", True)

        commit_calls = 0
        orig_commit_uow = store_mod._commit_uow.__wrapped__  # type: ignore[attr-defined]

        def _flaky_commit(sess: Session) -> None:
            nonlocal commit_calls
            commit_calls += 1
            if commit_calls == 1:
                raise sqlite3.OperationalError("database is locked")
            orig_commit_uow(sess)

        with patch.object(store_mod, "_commit_uow", sdb.with_db_retry(rollback_on_retry=False)(_flaky_commit)), st.uow() as s:
            s.add(mdl.LabelSet(id="ls_retry", name="Retry", kind="human"))
        assert commit_calls == 2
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

    async with AsyncClient(transport=ASGITransport(app=app, raise_app_exceptions=False), base_url="http://test") as c:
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
                rows = self._real.execute("SELECT name, value FROM duckdb_settings() WHERE name IN ('autoinstall_known_extensions', 'autoload_known_extensions')").fetchall()
                observed_settings.update({str(k): str(v) for k, v in rows})
            return res

        def close(self) -> None:
            self._real.close()

    monkeypatch.setattr(duckdb, "connect", lambda *a, **kw: _SpyCon(orig_connect(*a, **kw)))
    res = MemoryGovernor().calibrate_hardware(sample_pairs=1000, force=True)
    assert res.pairs_per_sec >= 5000.0
    assert any("autoinstall_known_extensions=false" in s and "autoload_known_extensions=false" in s for s in executed_sql)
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
    single_eng = sa_create_engine(URL.create("sqlite", database=str(single_db.resolve())), poolclass=QueuePool, pool_size=1, max_overflow=0, pool_timeout=0.2)
    try:
        assert sdb.run_migrations(single_eng, single_db) == sdb.CURRENT_SCHEMA_VERSION
        with single_eng.connect() as conn:
            assert conn.execute(text("SELECT name FROM sqlite_master WHERE type='view' AND name='labels_current'")).scalar() == "labels_current"
    finally:
        single_eng.dispose()


@pytest.mark.parametrize("fail_target", ["apply_governor_limits", "load_bundled_extensions"])
def test_get_duckdb_connection_closes_connection_on_init_failure(fail_target: str, monkeypatch: pytest.MonkeyPatch) -> None:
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
            monkeypatch.setattr(store, "apply_governor_limits", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("gov_fail")))
            with pytest.raises(RuntimeError, match="gov_fail"):
                store.get_duckdb_connection()
        else:
            monkeypatch.setattr(store_mod, "load_bundled_extensions", lambda *_a, **_kw: (_ for _ in ()).throw(FuseProblemError(500, "ext_fail", code="DUCKDB_EXTENSION_MISSING")))
            with pytest.raises(FuseProblemError, match="ext_fail"):
                store.get_duckdb_connection()

        assert len(created) == 1
        assert created[0].closed is True
        assert store.is_closed is True
    finally:
        store.close()


def test_write_config_yaml_failure_preserves_sqlite_and_read_config_locks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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


def test_initialize_layout_failure_releases_lock_and_mapped_sources_and_temp_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify lock release on initialize_layout failure, mapped source hydration on reopen, and temp_directory OSError fallback."""
    fail_dir = tmp_path / "init_fail"
    st_fail = ProjectStore(fail_dir)
    try:
        with patch.object(store_mod, "run_migrations", side_effect=RuntimeError("mig_boom")), pytest.raises(RuntimeError, match="mig_boom"):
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
        sources_cfg = [{"name": "crm", "columns": ["id", "first_name"], "mapping": {"first_name": "given_name"}}, {"name": "erp", "columns": ["id", "fname"], "mapping": {"fname": "given_name"}}]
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
        sdb.retry_sqlite(max_retries=0)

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

    @sdb.retry_sqlite(max_retries=3, base_delay=0.1, max_delay=0.15, backoff_factor=2.0, jitter=False, rollback_on_retry=True)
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

    @sdb.retry_sqlite(max_retries=1, base_delay=0.2, jitter=True, rollback_on_retry=False)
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

    @sdb.retry_sqlite(max_retries=2, base_delay=0.2, max_delay=1.0, backoff_factor=2.0, jitter=True, rollback_on_retry=False)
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
        assert sdb.run_migrations(eng, db_v11) == sdb.CURRENT_SCHEMA_VERSION
        assert m11_calls == 0
        assert sdb.run_migrations(eng, db_v11) == sdb.CURRENT_SCHEMA_VERSION
    finally:
        eng.dispose()

    monkeypatch.undo()
    bak_fail_eng = sdb.create_sqlite_engine(tmp_path / "bak_src.sqlite")
    try:
        sdb.init_db(bak_fail_eng)
        with patch.object(sdb, "replace_atomic", side_effect=RuntimeError("swap_boom")), pytest.raises(RuntimeError, match="swap_boom"):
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
            s.add(mdl.JobCheckpoint(job_id="j1", step="score", chunk_key="c0", status="done", output_path="p.parquet", row_count=5, duration_ms=12))
            s.add(mdl.BridgeResolution(incremental_job_id="j1", uid="u1", src="crm"))
            s.add(mdl.LabelSet(id="ls1", name="R1", kind="human"))
            s.add(mdl.Synonym(category="fn", term="bob", canonical="robert", scope="global"))
            s.flush()
            t_plus2 = timezone(timedelta(hours=2))
            s.add(mdl.Label(id="l_a", label_set_id="ls1", uid_l="20", src_l="erp", uid_r="10", src_r="crm", clerical_match_score=0.0, reviewer="r", queue_source="q", created_at=datetime(2026, 1, 1, 12, 0, tzinfo=t_plus2)))
            s.add(mdl.Label(id="l_b", label_set_id="ls1", uid_l="10", src_l="crm", uid_r="20", src_r="erp", clerical_match_score=1.0, reviewer="r", queue_source="q", created_at=datetime(2026, 1, 1, 13, 0, tzinfo=UTC)))
            s.commit()

        with sf() as s:
            latest = s.execute(text("SELECT id, unique_id_l, source_dataset_l, unique_id_r, source_dataset_r, clerical_match_score FROM labels_current")).mappings().one()
            assert (latest["id"], latest["unique_id_l"], latest["source_dataset_l"], latest["unique_id_r"], latest["source_dataset_r"], latest["clerical_match_score"]) == ("l_b", "10", "crm", "20", "erp", 1.0)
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
    assert (s1["normalize"]["status"], s1["blocking"]["status"], s1["comparisons"]["status"]) == ("ready", "ready", "ready")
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
        assert mem_store.run_in_transaction(lambda sess, v: (sess.add(mdl.LabelSet(id="ls_tx", name=v, kind="human")), v)[1], "TxName") == "TxName"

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
        st.set_table_count("src_a", 42)
        st.set_table_count("src_a", 42)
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
    assert (store_mod.soundex("Robert"), store_mod.soundex("Ashcraft"), store_mod.soundex("Honeyman")) == ("R163", "A261", "H555")
    assert (store_mod.soundex("Zack"), store_mod.soundex("Pfister"), store_mod.soundex("Tymczak"), store_mod.soundex("Lloyd"), store_mod.soundex("A1B")) == ("Z200", "P236", "T522", "L300", "A100")

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(": [unclosed", encoding="utf-8")
    assert store_mod._read_yaml_dict(bad_yaml) is None
    bad_yaml.write_text("- item1\n- item2\n", encoding="utf-8")
    assert store_mod._read_yaml_dict(bad_yaml) is None
    assert store_mod._read_sqlite_config_ro(tmp_path / "missing.sqlite") is None

    yaml_gov_dir = tmp_path / "yaml_gov"
    yaml_gov_dir.mkdir()
    (yaml_gov_dir / "project.yaml").write_text("name: YamlGov\ngovernor_memory_limit_mb: 512\ngovernor_threads: 2\n", encoding="utf-8")
    gov_st = ProjectStore(yaml_gov_dir)
    assert (gov_st.governor.override_mem_limit, gov_st.governor.override_threads) == (512 * 1024**2, 2)

    monkeypatch.setattr(gov_st.governor, "calibrate_hardware", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("cal_err")))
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

    @sdb.retry_sqlite()
    def _default_retry() -> str:
        nonlocal def_attempts
        def_attempts += 1
        raise sqlite3.OperationalError("database is locked")

    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        _default_retry()
    assert def_attempts == 5
    assert uni_calls == [(0.5, 1.5)] * 5
    assert sleeps == [pytest.approx(0.05), pytest.approx(0.1), pytest.approx(0.2), pytest.approx(0.4)]

    @sdb.retry_sqlite(max_retries=7, base_delay=0.5, jitter=False)
    def _cap_retry() -> str:
        raise sqlite3.OperationalError("database is locked")

    cap_sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", cap_sleeps.append)
    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        _cap_retry()
    assert cap_sleeps == [pytest.approx(0.5), pytest.approx(1.0), pytest.approx(1.0), pytest.approx(1.0), pytest.approx(1.0), pytest.approx(1.0)]

    exp_sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", exp_sleeps.append)
    exp_calls = 0

    @sdb.retry_sqlite(max_retries=4, base_delay=0.1, max_delay=1.0, backoff_factor=2.0, jitter=False)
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
            lbl = mdl.Label(label_set_id="ls_d", uid_l="1", src_l="a", uid_r="2", src_r="b", reviewer="r", queue_source="q")
            s.add_all([rr, lbl])
            s.commit()
            assert (meta.id, bc.est_pairs, job.progress, mv.seed, mv.label_count, mv.threshold_weight, mv.applied, rr.current_index, lbl.scores_visible) == (1, 0, 0.0, 42, 0, 0.0, False, 0, False)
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


def test_project_store_edge_lifecycle_calibration_and_ro_sqlite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify relative path in_memory=False, lazy session/uow init, calibration persistence, close(), and RO SQLite invalid JSON."""
    monkeypatch.chdir(tmp_path)
    rel_st = ProjectStore("0_rel_proj")
    assert rel_st.in_memory is False

    ro_db = tmp_path / "ro_bad.sqlite"
    raw = sqlite3.connect(ro_db)
    raw.executescript("CREATE TABLE meta (id INT PRIMARY KEY, draft_config_json TEXT); INSERT INTO meta VALUES (1, '{bad_json');")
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
