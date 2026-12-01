"""Unit and property tests for storage: F-01 .fuse.lock, S-09 WAL/backup, C-04 @retriable_uow, WinError 5/32 Parquet retry, and Governor hysteresis."""

from __future__ import annotations

import asyncio
import os
import sqlite3
import sys
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any
from unittest.mock import patch

import duckdb
import portalocker
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import tenacity
from httpx import ASGITransport, AsyncClient
from hypothesis import example, given, settings
from hypothesis import strategies as st
from sqlalchemy import URL, select, text
from sqlalchemy import create_engine as sa_create_engine
from sqlalchemy.exc import OperationalError as SAOperationalError
from sqlalchemy.orm import Session
from sqlalchemy.pool import QueuePool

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
        assert threads == (1 if raw_avail < 1024**3 else cpu_cnt)
        assert limit_b >= MIN_DUCKDB_MEMORY_BYTES
        assert max_spill >= MIN_DUCKDB_MEMORY_BYTES
        expected_dir = fallback_tmp if (proj_free < est_spill + (2 << 30) and proj_free < 32 * 1024**3) else proj_tmp
        assert chosen_dir == expected_dir
        if prev_avail is not None and prev_limit is not None and total_b == samples[0][0] and raw_avail >= prev_avail:
            assert limit_b >= prev_limit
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
        s2.apply_governor_limits(con)
        cur_tmp = con.execute("SELECT current_setting('temp_directory')").fetchone()
        assert cur_tmp is not None
        assert Path(str(cur_tmp[0])).resolve() == s2.temp_dir.resolve()
