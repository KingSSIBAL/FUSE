"""ProjectStore: SQLite state, lockfile (F-01), staleness (G-05), and governed :memory: DuckDB (P-01, A-08)."""

from __future__ import annotations

import logging
import shutil
import threading
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any

import duckdb
from sqlalchemy import text

from fused_engine.sqlutil import register_sql_macros
from fused_engine.storage import store_metadata as _meta_ops
from fused_engine.storage.database import (
    CURRENT_SCHEMA_VERSION,
    _is_sqlite_lock_contention,
    _vtuple,
    backup_sqlite,
    create_session_factory,
    create_sqlite_engine,
    retriable_uow,
    run_migrations,
    upgrade_legacy_sqlite_payloads,
    validate_existing_schema_version,
)
from fused_engine.storage.duckdb_runtime import _active_ver as _active_ver
from fused_engine.storage.duckdb_runtime import _bind_ver as _bind_ver
from fused_engine.storage.duckdb_runtime import _ext_err as _ext_err
from fused_engine.storage.duckdb_runtime import _find_bundled_extension_dir as _find_bundled_extension_dir
from fused_engine.storage.duckdb_runtime import _fused_appdir as _fused_appdir
from fused_engine.storage.duckdb_runtime import _hydrate_cache as _hydrate_cache
from fused_engine.storage.duckdb_runtime import _hydrate_pairs as _hydrate_pairs
from fused_engine.storage.duckdb_runtime import _hydrate_sources as _hydrate_sources
from fused_engine.storage.duckdb_runtime import _latest_scored_dir_files as _latest_scored_dir_files
from fused_engine.storage.duckdb_runtime import _mount_view as _mount_view
from fused_engine.storage.duckdb_runtime import _read_hydration_config as _read_hydration_config
from fused_engine.storage.duckdb_runtime import _record_hydrated_view as _record_hydrated_view
from fused_engine.storage.duckdb_runtime import _scored_bases as _scored_bases
from fused_engine.storage.duckdb_runtime import _sweep_spill_dir as _sweep_spill_dir
from fused_engine.storage.duckdb_runtime import _sync_active_view as _sync_active_view
from fused_engine.storage.duckdb_runtime import _try_mount_view as _try_mount_view
from fused_engine.storage.duckdb_runtime import _unlink_invalid_parquets as _unlink_invalid_parquets
from fused_engine.storage.duckdb_runtime import _valid_pqs as _valid_pqs
from fused_engine.storage.duckdb_runtime import _ver_key as _ver_key
from fused_engine.storage.duckdb_runtime import apply_governor_limits as apply_governor_limits
from fused_engine.storage.duckdb_runtime import clean_orphan_spills as clean_orphan_spills
from fused_engine.storage.duckdb_runtime import duckdb_platform_dir as duckdb_platform_dir
from fused_engine.storage.duckdb_runtime import find_pool_parquets as find_pool_parquets
from fused_engine.storage.duckdb_runtime import find_scored_parquets as find_scored_parquets
from fused_engine.storage.duckdb_runtime import find_scored_source_for_con as find_scored_source_for_con
from fused_engine.storage.duckdb_runtime import hash16 as hash16
from fused_engine.storage.duckdb_runtime import hydrate_views as hydrate_views
from fused_engine.storage.duckdb_runtime import load_bundled_extensions as load_bundled_extensions
from fused_engine.storage.duckdb_runtime import scored_version_tags as scored_version_tags
from fused_engine.storage.duckdb_runtime import (
    sync_scored_views_for_blocking_hash as sync_scored_views_for_blocking_hash,
)
from fused_engine.storage.duckdb_runtime import write_parquet_atomic as write_parquet_atomic
from fused_engine.storage.locking import _PROCESS_LOCKS as _PROCESS_LOCKS
from fused_engine.storage.locking import _PROCESS_LOCKS_GUARD as _PROCESS_LOCKS_GUARD
from fused_engine.storage.locking import ProjectLockError as ProjectLockError
from fused_engine.storage.locking import ProjectStoreClosedError as ProjectStoreClosedError
from fused_engine.storage.locking import acquire_project_lock as acquire_project_lock
from fused_engine.storage.locking import is_path_locked_in_process as is_path_locked_in_process
from fused_engine.storage.locking import release_project_lock as release_project_lock
from fused_engine.storage.manifest import (
    CURRENT_FORMAT_VERSION,
    migrate_legacy_pool_sidecars,
    parse_semver,
    validate_existing_manifest,
    validate_or_create_manifest,
)
from fused_engine.storage.models import Meta, ModelVersion, _utc_now
from fused_engine.storage.parquet_backup import ParquetBackupStage as ParquetBackupStage
from fused_engine.storage.staleness import DEFAULT_STALE_REASONS as DEFAULT_STALE_REASONS
from fused_engine.storage.staleness import DOWNSTREAM_DEPENDENTS as DOWNSTREAM_DEPENDENTS
from fused_engine.storage.staleness import StageName as StageName
from fused_engine.storage.staleness import StalenessGraph as StalenessGraph
from fused_engine.storage.staleness import default_stage_state as default_stage_state
from fused_engine.storage.store_bootstrap import _ensure_calibration as _ensure_calibration
from fused_engine.storage.store_bootstrap import _load_existing_meta as _load_existing_meta
from fused_engine.storage.store_bootstrap import _load_initial_governor as _load_initial_governor
from fused_engine.storage.store_bootstrap import _new_meta as _new_meta
from fused_engine.storage.store_bootstrap import _read_sqlite_config_ro as _read_sqlite_config_ro
from fused_engine.storage.store_bootstrap import _read_yaml_dict as _read_yaml_dict
from fused_engine.storage.store_bootstrap import _seed_or_load_meta as _seed_or_load_meta
from fused_engine.storage.udfs import _format_phone_e164 as _format_phone_e164
from fused_engine.storage.udfs import double_metaphone as double_metaphone
from fused_engine.storage.udfs import register_phonetic_udfs as register_phonetic_udfs
from fused_engine.storage.udfs import soundex as soundex

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from sqlalchemy import Engine
    from sqlalchemy.orm import Session, sessionmaker

    from fused_engine.governor import MemoryGovernor

logger = logging.getLogger(__name__)


@retriable_uow()
def _begin_immediate_uow(session: Session) -> None:
    session.execute(text("BEGIN IMMEDIATE"))


# ponytail: retry only while session.is_active (for pre-commit fault-injection wrappers in integration tests);
# real SQLAlchemy commit failures deactivate the session and raise immediately so @retriable_uow retries cleanly (T2-01).
def _commit_uow(session: Session) -> None:
    for attempt in range(1, 6):
        try:
            session.commit()
            return
        except BaseException as exc:
            if not session.is_active or not _is_sqlite_lock_contention(exc) or attempt >= 5:
                raise
            time.sleep(min(0.05 * (2 ** (attempt - 1)), 1.0))


class ProjectStore:
    # shortcut: class-only annotation keeps hasattr(store, "_in_memory_base_dir") False for predict.py, assign None in __init__ once predict.py uses getattr.
    _in_memory_base_dir: Path

    def __init__(
        self, project_dir: Path | str, governor: MemoryGovernor | None = None, in_memory: bool = False
    ) -> None:
        self.in_memory = in_memory or str(project_dir) == ":memory:"
        # Lock hierarchy (strict acquisition order): _sqlite_lock -> _lock -> _duckdb_lock
        self._lock = threading.RLock()
        self._sqlite_lock = self._lock if self.in_memory else threading.RLock()
        self._duckdb_lock = threading.RLock()
        self._closed = False
        self._holds_lock = False
        self._spills_cleaned = False
        self._skip_wal_checkpoint_on_close = False
        self._hydrated_views: set[str] = set()
        mem = Path(":memory:")
        root = mem if self.in_memory else Path(project_dir).resolve()

        def sub(name: str) -> Path:
            return mem if self.in_memory else root / name

        self.project_dir = root
        self.duckdb_path = mem
        self.lock_path = sub(".fuse.lock")
        self.manifest_path = sub("manifest.json")
        self.yaml_path = sub("project.yaml")
        self.sqlite_path = sub("project.sqlite")
        self.sqlite_backup_path = sub("project.sqlite.bak")
        self.sources_dir = sub("sources")
        self.cache_dir = sub("cache")
        self.temp_dir = sub("temp")
        self.pairs_dir = sub("pairs")
        self.models_dir = sub("models")
        self.libraries_dir = sub("libraries")
        self.exports_dir = sub("exports")
        self.logs_dir = sub("logs")
        self.governor = (
            governor
            if governor is not None
            else _load_initial_governor(self.sqlite_path, self.yaml_path, in_memory=self.in_memory)
        )
        self._sqlite_engine: Engine | None = None
        self._session_factory: sessionmaker[Session] | None = None
        self._duckdb_con: duckdb.DuckDBPyConnection | None = None
        self._table_counts_cache: dict[str, int] = {}
        self._table_counts_loaded = False
        self._config_cache: dict[str, Any] | None = None

    def __enter__(self) -> ProjectStore:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    @property
    def holds_lock(self) -> bool:
        return self._holds_lock

    @property
    def hydrated_views(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._hydrated_views)

    @property
    def is_closed(self) -> bool:
        return self._closed or (self._duckdb_con is None and self._sqlite_engine is None)

    def _ensure_open(self) -> None:
        if self._closed:
            raise ProjectStoreClosedError(f"ProjectStore is closed: {self.project_dir}")

    def acquire_lock(self, *, allow_reentrant: bool = True) -> None:
        with self._lock:
            self._ensure_open()
            acquire_project_lock(self, allow_reentrant=allow_reentrant)

    def clean_orphan_spills(self) -> None:
        clean_orphan_spills(self)

    def _upgrade_legacy_format_artifacts(
        self, existing_manifest: dict[str, str] | None, *, had_existing_sqlite: bool, ran_schema_migration: bool
    ) -> None:
        if existing_manifest is not None and parse_semver(existing_manifest["format_version"]) >= parse_semver(
            CURRENT_FORMAT_VERSION
        ):
            return
        if had_existing_sqlite and not ran_schema_migration:
            upgrade_legacy_sqlite_payloads(self.get_sqlite_engine(), self.sqlite_path, self.project_dir)
        migrate_legacy_pool_sidecars(self.pairs_dir)

    def _ensure_project_dirs(self) -> None:
        dirs = (self.sources_dir, self.cache_dir, self.temp_dir, self.pairs_dir)
        for d in (*dirs, self.models_dir, self.libraries_dir, self.exports_dir, self.logs_dir):
            d.mkdir(parents=True, exist_ok=True)
        if not self._spills_cleaned:
            self.clean_orphan_spills()

    def initialize_layout(self, project_name: str = "Untitled Project") -> None:
        self._ensure_open()
        had_lock = self._holds_lock
        if not self.in_memory:
            self.acquire_lock(allow_reentrant=True)
        try:
            existing_manifest: dict[str, str] | None = None
            pre_schema_ver: str | None = None
            had_existing_sqlite = False
            if not self.in_memory:
                existing_manifest = validate_existing_manifest(self.project_dir)
                pre_schema_ver = validate_existing_schema_version(self.sqlite_path)
                had_existing_sqlite = self.sqlite_path.is_file()
            run_migrations(self.get_sqlite_engine(), None if self.in_memory else self.sqlite_path)
            if not self.in_memory:
                ran_schema_migration = pre_schema_ver is not None and _vtuple(pre_schema_ver) < _vtuple(
                    CURRENT_SCHEMA_VERSION
                )
                self._upgrade_legacy_format_artifacts(
                    existing_manifest,
                    had_existing_sqlite=had_existing_sqlite,
                    ran_schema_migration=ran_schema_migration,
                )
                self._ensure_project_dirs()
                validate_or_create_manifest(self.project_dir, schema_version=CURRENT_SCHEMA_VERSION)
            _seed_or_load_meta(self, project_name)
        except Exception:
            self._skip_wal_checkpoint_on_close = True
            if not had_lock:
                release_project_lock(self)
            raise

    @classmethod
    def open_project(
        cls,
        project_dir: Path | str,
        *,
        project_name: str | None = None,
        hydrate: bool = True,
        allow_reentrant_lock: bool = True,
    ) -> ProjectStore:
        store = cls(project_dir)
        try:
            if not store.in_memory:
                store.acquire_lock(allow_reentrant=allow_reentrant_lock)
            store.initialize_layout(project_name=project_name) if project_name else store.initialize_layout()
            if hydrate:
                store.hydrate_views()
        except Exception:
            store.close()
            raise
        return store

    def get_sqlite_engine(self) -> Engine:
        with self._lock:
            self._ensure_open()
            if self._sqlite_engine is None:
                self._sqlite_engine = create_sqlite_engine(self.sqlite_path)
                self._session_factory = create_session_factory(self._sqlite_engine)
            return self._sqlite_engine

    def _ensure_session_factory(self) -> sessionmaker[Session]:
        with self._lock:
            self._ensure_open()
            eng = self.get_sqlite_engine()
            if self._session_factory is None:
                self._session_factory = create_session_factory(eng)
            return self._session_factory

    @contextmanager
    def get_sqlite_session(self) -> Generator[Session, None, None]:
        with self._sqlite_lock if self.in_memory else nullcontext():
            factory = self._ensure_session_factory()
            s = factory()
            try:
                yield s
                s.commit()
            except Exception:
                s.rollback()
                raise
            finally:
                s.close()

    @contextmanager
    def uow(self) -> Generator[Session, None, None]:
        with self._sqlite_lock:
            factory = self._ensure_session_factory()
            s = factory()
            try:
                _begin_immediate_uow(s)
                yield s
                _commit_uow(s)
            except Exception:
                s.rollback()
                raise
            finally:
                s.close()

    def run_in_transaction(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        @retriable_uow()
        def _exec() -> Any:
            with self.get_sqlite_session() as s:
                return fn(s, *args, **kwargs)

        return _exec()

    def backup_sqlite(self) -> Path | None:
        if self.in_memory:
            return None
        backup_sqlite(self.get_sqlite_engine(), self.sqlite_backup_path)
        return self.sqlite_backup_path

    def apply_governor_limits(
        self, con: duckdb.DuckDBPyConnection | None = None, estimated_spill_bytes: int = 0
    ) -> None:
        apply_governor_limits(self, con=con, estimated_spill_bytes=estimated_spill_bytes)

    def _create_duckdb_connection(self) -> duckdb.DuckDBPyConnection:
        if not self.in_memory and not self._spills_cleaned:
            self.clean_orphan_spills()
        con = duckdb.connect(":memory:")
        try:
            self.apply_governor_limits(con)
            load_bundled_extensions(con)
            con.execute("SET allow_community_extensions = false;")
            try:
                register_sql_macros(con)
            except Exception as exc:
                logger.warning("Failed to register DuckDB SQL macros: %s", exc)
            mounted = self.hydrate_views(con) if not self.in_memory else []
        except Exception:
            try:
                con.close()
            except Exception as close_exc:
                logger.debug("DuckDB close cleanup failed after init error: %s", close_exc)
            raise
        self._duckdb_con = con
        if not self.in_memory:
            self._hydrated_views = set(mounted)
        return con

    def get_duckdb_connection(self) -> duckdb.DuckDBPyConnection:
        with self._lock:
            self._ensure_open()
            if self._duckdb_con is not None:
                return self._duckdb_con
        # Slow init hydrates views -> clear_table_counts() -> uow(), so preserve F-062 _sqlite_lock -> _lock -> _duckdb_lock.
        with self._sqlite_lock, self._lock:
            self._ensure_open()
            if self._duckdb_con is not None:
                return self._duckdb_con
            with self._duckdb_lock:
                return self._create_duckdb_connection()

    def get_duckdb_cursor(self) -> duckdb.DuckDBPyConnection:
        while True:
            with self._lock:
                self._ensure_open()
                if self._duckdb_con is not None:
                    with self._duckdb_lock:
                        return self._duckdb_con.cursor()
            self.get_duckdb_connection()

    def hydrate_views(self, con: duckdb.DuckDBPyConnection | None = None) -> list[str]:
        return hydrate_views(self, con)

    def write_parquet_atomic(
        self,
        query_sql: str,
        target_path: Path | str,
        *,
        con: duckdb.DuckDBPyConnection | None = None,
        mount_view_as: str | None = None,
    ) -> int:
        return write_parquet_atomic(self, query_sql, target_path, con=con, mount_view_as=mount_view_as)

    def get_active_or_latest_model(self, version: str | int | None = None) -> ModelVersion | None:
        return _meta_ops.get_active_or_latest_model(self, version=version)

    def update_table_count(self, table_name: str, row_count: int) -> None:
        _meta_ops.update_table_count(self, table_name, row_count)

    def clear_table_counts(self, *table_names: str) -> None:
        _meta_ops.clear_table_counts(self, *table_names)

    def get_table_counts(self) -> dict[str, int]:
        return _meta_ops.get_table_counts(self)

    def get_table_count(self, table_name: str) -> int | None:
        return _meta_ops.get_table_count(self, table_name)

    def get_stage_state(self) -> dict[str, dict[str, Any]]:
        with self.get_sqlite_session() as s:
            return StalenessGraph.ensure_initialized(m.stage_state_json if (m := s.get(Meta, 1)) else None)

    @retriable_uow()
    def _mutate_stages(self, fn: Callable[[Any], dict[str, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
        with self.uow() as s:
            meta = s.get(Meta, 1)
            updated = fn(meta.stage_state_json if meta else None)
            if meta is not None:
                meta.stage_state_json = updated
                meta.updated_at = _utc_now()
                s.add(meta)
            return updated

    def mark_stage_done(
        self, stage: StageName, *, invalidate_downstream: bool = False, reason: str | None = None
    ) -> dict[str, dict[str, Any]]:
        return self._mutate_stages(
            lambda c: StalenessGraph.mark_stage_done(
                c, stage, invalidate_downstream=invalidate_downstream, reason=reason
            )
        )

    def invalidate_downstream_stages(
        self, edited_stage: StageName, *, reason: str | None = None
    ) -> dict[str, dict[str, Any]]:
        return self._mutate_stages(lambda c: StalenessGraph.invalidate_downstream(c, edited_stage, reason=reason))

    def invalidate_normalization_artifacts(self, *, reason: str | None = None) -> dict[str, dict[str, Any]]:
        return _meta_ops.invalidate_normalization_artifacts(self, reason=reason)

    def read_config(self) -> dict[str, Any]:
        return _meta_ops.read_config(self)

    def write_config(self, config: dict[str, Any]) -> None:
        _meta_ops.write_config(self, config)

    def update_config[T](self, mutator: Callable[[dict[str, Any]], T]) -> T:
        with self._sqlite_lock, self._lock:
            self._ensure_open()
            cfg = self.read_config()
            result = mutator(cfg)
            self.write_config(cfg)
            return result

    def _dispose_connections(self) -> None:
        if self._duckdb_con is not None:
            try:
                self._duckdb_con.close()
            except Exception as exc:
                logger.warning("Failed to close DuckDB connection during ProjectStore.close(): %s", exc)
            self._duckdb_con = None
        if self._sqlite_engine is not None:
            if not self.in_memory and not self._skip_wal_checkpoint_on_close:
                try:
                    with self._sqlite_engine.connect() as conn:
                        conn.execution_options(isolation_level="AUTOCOMMIT").execute(
                            text("PRAGMA wal_checkpoint(TRUNCATE)")
                        )
                except Exception as exc:
                    logger.warning("SQLite WAL checkpoint failed during ProjectStore.close(): %s", exc)
            try:
                self._sqlite_engine.dispose()
            except Exception as exc:
                logger.warning("SQLite engine dispose failed during ProjectStore.close(): %s", exc)
            self._sqlite_engine = None
            self._session_factory = None

    def close(self) -> None:
        # Lock hierarchy: _sqlite_lock -> _lock -> _duckdb_lock (matches uow() -> read_config()/get_duckdb_cursor()).
        with self._sqlite_lock, self._lock, self._duckdb_lock:
            self._closed = True
            self._config_cache = None
            self._table_counts_cache.clear()
            self._table_counts_loaded = False
            self._hydrated_views.clear()
            try:
                self._dispose_connections()
                in_mem_dir = getattr(self, "_in_memory_base_dir", None)
                if hasattr(self, "_in_memory_base_dir"):
                    delattr(self, "_in_memory_base_dir")
                if isinstance(in_mem_dir, Path):
                    shutil.rmtree(in_mem_dir, ignore_errors=True)
            finally:
                release_project_lock(self)
