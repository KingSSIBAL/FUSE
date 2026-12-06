"""ProjectStore: SQLite state, lockfile (F-01), staleness (G-05), and governed :memory: DuckDB (P-01, A-08)."""

from __future__ import annotations

import copy
import json
import logging
import os
import shutil
import sqlite3
import threading
import time
from contextlib import closing, contextmanager, nullcontext, suppress
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import duckdb
import portalocker
import yaml
from sqlalchemy import delete, select, text
from sqlalchemy.exc import OperationalError

from fused_engine import __version__
from fused_engine.governor import MemoryGovernor
from fused_engine.logging import _format_utc_z
from fused_engine.sqlutil import drop_rel, invalidate_tf_cache, register_sql_macros
from fused_engine.storage.database import CURRENT_SCHEMA_VERSION, _is_sqlite_lock_contention, backup_sqlite, create_session_factory, create_sqlite_engine, retriable_uow, run_migrations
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
from fused_engine.storage.duckdb_runtime import sync_scored_views_for_blocking_hash as sync_scored_views_for_blocking_hash
from fused_engine.storage.duckdb_runtime import write_parquet_atomic as write_parquet_atomic
from fused_engine.storage.manifest import validate_existing_manifest, validate_or_create_manifest
from fused_engine.storage.models import AuditLog, BlockingCache, Meta, ModelVersion, _utc_now, canonical_model_version_id
from fused_engine.storage.udfs import _format_phone_e164 as _format_phone_e164
from fused_engine.storage.udfs import double_metaphone as double_metaphone
from fused_engine.storage.udfs import register_phonetic_udfs as register_phonetic_udfs
from fused_engine.storage.udfs import soundex as soundex

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from sqlalchemy import Engine
    from sqlalchemy.orm import Session, sessionmaker

logger = logging.getLogger(__name__)
StageName = Literal["ingest", "normalize", "blocking", "comparisons", "training", "predict", "review", "dashboard", "outputs", "export"]
DOWNSTREAM_DEPENDENTS: dict[StageName, tuple[StageName, ...]] = {
    "ingest": ("normalize", "blocking", "comparisons", "training", "predict", "review", "dashboard", "outputs", "export"),
    "normalize": ("blocking", "comparisons", "training", "predict", "review", "dashboard", "outputs", "export"),
    "blocking": ("predict", "review", "dashboard", "outputs", "export"),
    "comparisons": ("training", "predict", "review", "dashboard", "outputs", "export"),
    "training": ("predict", "review", "dashboard", "outputs", "export"),
    "predict": ("review", "dashboard", "outputs", "export"),
    "review": ("dashboard", "outputs", "export"),
    "dashboard": (),
    "outputs": ("export",),
    "export": (),
}
DEFAULT_STALE_REASONS: dict[StageName, str] = {
    "ingest": "Source dataset modified",
    "normalize": "Normalization macros or libraries modified",
    "blocking": "Blocking rules modified",
    "comparisons": "Comparison levels modified",
    "training": "Active model or review round modified",
    "predict": "Predictions or clustering modified",
    "review": "Clerical review labels modified",
    "dashboard": "Evaluation metrics modified",
    "outputs": "Cluster outputs modified",
    "export": "Export configuration modified",
}
_STAGE_INIT = (
    ("ingest", "ready"),
    ("normalize", "not_started"),
    ("blocking", "not_started"),
    ("comparisons", "not_started"),
    ("training", "locked"),
    ("predict", "locked"),
    ("review", "locked"),
    ("dashboard", "locked"),
    ("outputs", "locked"),
    ("export", "locked"),
)
_PROCESS_LOCKS_GUARD = threading.Lock()
_PROCESS_LOCKS: dict[Path, portalocker.Lock] = {}


class ProjectLockError(RuntimeError):
    """Raised when <project>/.fuse.lock is already held by another process or handle (F-01)."""


class ProjectStoreClosedError(RuntimeError):
    """Raised when an operation is attempted on a closed ProjectStore."""


def _is_missing_sqlite_table(exc: BaseException) -> bool:
    return isinstance(exc, OperationalError) and "no such table" in str(exc).lower()


def default_stage_state() -> dict[str, dict[str, Any]]:
    return {k: {"status": st, "stale_reason": None, "stale_since": None} for k, st in _STAGE_INIT}


_UNLOCK_ON_DONE: dict[StageName, tuple[StageName, ...]] = {"ingest": ("normalize", "blocking", "comparisons"), "training": ("predict", "outputs", "export"), "predict": ("review", "dashboard", "outputs", "export")}


def _unlock_ready_stages(norm: dict[str, dict[str, Any]], stage: StageName) -> None:
    targets: tuple[StageName, ...] = _UNLOCK_ON_DONE.get(stage, ())
    if not targets and stage in ("normalize", "blocking", "comparisons") and norm["blocking"]["status"] == "done" and norm["comparisons"]["status"] == "done":
        targets = ("training",)
    for nxt in targets:
        if norm[nxt]["status"] in ("not_started", "locked"):
            norm[nxt]["status"] = "ready"


class StalenessGraph:
    @staticmethod
    def ensure_initialized(state: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
        base = default_stage_state()
        for k, v in (state or {}).items():
            if isinstance(v, dict):
                st = str(v.get("status", base[k]["status"] if k in base else "stale"))
                base[k] = {"status": st, "stale_reason": v.get("stale_reason"), "stale_since": v.get("stale_since")}
        return base

    @classmethod
    def mark_stage_done(cls, state: dict[str, Any] | None, stage: StageName, *, invalidate_downstream: bool = False, reason: str | None = None) -> dict[str, dict[str, Any]]:
        norm = cls.ensure_initialized(state)
        norm[stage] = {"status": "done", "stale_reason": None, "stale_since": None}
        if invalidate_downstream:
            norm = cls.invalidate_downstream(norm, stage, reason=reason)
        _unlock_ready_stages(norm, stage)
        return norm

    @classmethod
    def invalidate_downstream(cls, state: dict[str, Any] | None, edited_stage: StageName, *, reason: str | None = None) -> dict[str, dict[str, Any]]:
        norm = cls.ensure_initialized(state)
        now_iso = _format_utc_z()
        msg = reason or DEFAULT_STALE_REASONS.get(edited_stage, "Upstream stage modified")
        for dep in DOWNSTREAM_DEPENDENTS.get(edited_stage, ()):
            if norm[dep]["status"] == "done":
                norm[dep] = {"status": "stale", "stale_reason": msg, "stale_since": now_iso}
        return norm


def acquire_project_lock(store: Any, *, allow_reentrant: bool = True) -> None:
    if store.in_memory:
        return
    store.project_dir.mkdir(parents=True, exist_ok=True)
    resolved = store.lock_path.resolve()
    with _PROCESS_LOCKS_GUARD:
        if store._holds_lock:
            if not allow_reentrant:
                raise ProjectLockError(f"Project folder is already locked: {store.project_dir}")
            return
        if resolved in _PROCESS_LOCKS:
            raise ProjectLockError(f"Project folder is already locked: {store.project_dir}")
        lk = portalocker.Lock(str(resolved), mode="a+", flags=portalocker.LOCK_EX | portalocker.LOCK_NB)
        try:
            fh = lk.acquire(timeout=0, check_interval=0.01, fail_when_locked=True)
            with suppress(OSError):
                fh.seek(0)
                fh.truncate()
                fh.write(f"{os.getpid()}\n")
                fh.flush()
        except (portalocker.exceptions.BaseLockException, OSError) as exc:
            with suppress(portalocker.exceptions.BaseLockException, OSError):
                lk.release()
            raise ProjectLockError(f"Project folder is locked by another FUSE instance: {store.project_dir}") from exc
        _PROCESS_LOCKS[resolved] = lk
        store._holds_lock = True


def release_project_lock(store: Any) -> None:
    if not store.in_memory and store._holds_lock:
        with _PROCESS_LOCKS_GUARD:
            store._holds_lock = False
            if (lk := _PROCESS_LOCKS.pop(store.lock_path.resolve(), None)) is not None:
                with suppress(portalocker.exceptions.BaseLockException, OSError):
                    lk.release()


def is_path_locked_in_process(lock_path: Path | str) -> bool:
    with _PROCESS_LOCKS_GUARD:
        return Path(lock_path).resolve() in _PROCESS_LOCKS


def _new_meta(cfg: dict[str, Any]) -> Meta:
    return Meta(id=1, schema_version=CURRENT_SCHEMA_VERSION, fused_version=__version__, draft_config_json=cfg, stage_state_json=default_stage_state(), table_counts_json={})


def _read_yaml_dict(yaml_path: Path) -> dict[str, Any] | None:
    if not yaml_path.exists():
        return None
    with suppress(OSError, yaml.YAMLError), yaml_path.open(encoding="utf-8") as f:
        if isinstance(loaded := yaml.safe_load(f), dict):
            return loaded
    return None


def _read_sqlite_config_ro(sqlite_path: Path) -> dict[str, Any] | None:
    if not sqlite_path.is_file():
        return None
    try:
        with closing(sqlite3.connect(f"{sqlite_path.resolve().as_uri()}?mode=ro", uri=True, timeout=1.0)) as con:
            if row := con.execute("SELECT draft_config_json FROM meta WHERE id = 1").fetchone():
                raw = row[0]
                parsed = raw if isinstance(raw, dict) else (json.loads(raw) if isinstance(raw, str) and raw.strip() else None)
                if isinstance(parsed, dict) and parsed:
                    return parsed
    except (sqlite3.Error, OSError, ValueError) as exc:
        logger.debug("Read-only SQLite config probe skipped for %s: %s", sqlite_path, exc)
    return None


def _load_initial_governor(sqlite_path: Path, yaml_path: Path, *, in_memory: bool) -> MemoryGovernor:
    mem_lim: int | None = None
    threads: int | None = None
    if not in_memory:
        cfg = _read_sqlite_config_ro(sqlite_path) or _read_yaml_dict(yaml_path) or {}
        try:
            if cfg.get("governor_memory_limit_mb") is not None:
                mem_lim = int(cfg["governor_memory_limit_mb"]) * 1024**2
            threads = cfg.get("governor_threads")
        except (ValueError, TypeError) as exc:
            logger.warning("Ignoring invalid governor overrides in project config: %s", exc)
    return MemoryGovernor(override_mem_limit=mem_lim, override_threads=threads)


def _ensure_calibration(store: Any, cfg: dict[str, Any]) -> bool:
    if "calibration" in cfg:
        return False
    try:
        cfg["calibration"] = asdict(store.governor.calibrate_hardware())
        return True
    except Exception as exc:
        logger.warning("Hardware calibration skipped during project open: %s", exc)
        return False


def _load_existing_meta(store: Any, meta: Meta) -> tuple[dict[str, Any], bool]:
    cfg = dict(meta.draft_config_json or {})
    cfg_dirty = False
    if not cfg and not store.in_memory and (disk := _read_yaml_dict(store.yaml_path)):
        cfg = dict(disk)
        cfg_dirty = True
    if _ensure_calibration(store, cfg):
        cfg_dirty = True
    if cfg_dirty:
        meta.draft_config_json = cfg
    stage_dirty = not meta.stage_state_json
    if stage_dirty:
        meta.stage_state_json = default_stage_state()
    return cfg, cfg_dirty or stage_dirty


def _seed_or_load_meta(store: Any, project_name: str) -> dict[str, Any]:
    def_cfg: dict[str, Any] = {"name": project_name, "description": "", "link_mode": "dedupe", "sources": [], "macros": [], "blocking": [], "comparisons": []}
    counts: dict[str, int] = {}
    with store.get_sqlite_session() as s:
        if not (meta := s.get(Meta, 1)):
            cfg = dict((None if store.in_memory else _read_yaml_dict(store.yaml_path)) or def_cfg)
            _ensure_calibration(store, cfg)
            s.add(_new_meta(cfg))
            s.add(AuditLog(actor="system", action="project_created", target=project_name))
        else:
            cfg, dirty = _load_existing_meta(store, meta)
            if isinstance(meta.table_counts_json, dict):
                counts = {k: int(v) for k, v in meta.table_counts_json.items()}
            if dirty:
                s.add(meta)
    with store._lock:
        store._config_cache = copy.deepcopy(cfg)
        store._table_counts_cache = counts
        store._table_counts_loaded = True
    return cfg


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


def _version_lookup_candidates(raw: str) -> tuple[list[str], int | None]:
    v = raw.strip()
    if not v:
        return [], None
    cands = [v, canonical_model_version_id(v)]
    d = v[1:] if v[:1].lower() == "v" else v
    if d.isascii() and d.isdigit():
        n = int(d)
        cands.extend((f"v{n}", f"v{n:04d}", str(n), f"{n:04d}"))
        return list(dict.fromkeys(cands)), n
    return list(dict.fromkeys(cands)), None


def _find_model_by_version(session: Session, raw: str) -> ModelVersion | None:
    cands, num = _version_lookup_candidates(raw)
    if (hit := next((mv for c in cands if (mv := session.get(ModelVersion, c)) is not None), None)) is not None:
        return hit
    if num is None:
        return None
    for mv in session.scalars(select(ModelVersion)):
        rv = str(mv.version)
        rd = rv[1:] if rv[:1].lower() == "v" else rv
        if rd.isascii() and rd.isdigit() and int(rd) == num:
            return mv
    return None


class ProjectStore:
    # shortcut: class-only annotation keeps hasattr(store, "_in_memory_base_dir") False for predict.py, assign None in __init__ once predict.py uses getattr.
    _in_memory_base_dir: Path

    def __init__(self, project_dir: Path | str, governor: MemoryGovernor | None = None, in_memory: bool = False) -> None:
        self.in_memory = in_memory or str(project_dir) == ":memory:"
        # Lock hierarchy (strict acquisition order): _sqlite_lock -> _lock -> _duckdb_lock
        self._lock = threading.RLock()
        self._sqlite_lock = self._lock if self.in_memory else threading.RLock()
        self._duckdb_lock = threading.RLock()
        self._closed = False
        self._holds_lock = False
        self._spills_cleaned = False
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
        self.governor = governor if governor is not None else _load_initial_governor(self.sqlite_path, self.yaml_path, in_memory=self.in_memory)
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

    def initialize_layout(self, project_name: str = "Untitled Project") -> None:
        self._ensure_open()
        had_lock = self._holds_lock
        if not self.in_memory:
            self.acquire_lock(allow_reentrant=True)
        try:
            if not self.in_memory:
                validate_existing_manifest(self.project_dir)
                dirs = (self.sources_dir, self.cache_dir, self.temp_dir, self.pairs_dir)
                for d in (*dirs, self.models_dir, self.libraries_dir, self.exports_dir, self.logs_dir):
                    d.mkdir(parents=True, exist_ok=True)
                if not self._spills_cleaned:
                    self.clean_orphan_spills()
            run_migrations(self.get_sqlite_engine(), None if self.in_memory else self.sqlite_path)
            if not self.in_memory:
                validate_or_create_manifest(self.project_dir, schema_version=CURRENT_SCHEMA_VERSION)
            _seed_or_load_meta(self, project_name)
        except Exception:
            if not had_lock:
                release_project_lock(self)
            raise

    @classmethod
    def open_project(cls, project_dir: Path | str, *, project_name: str | None = None, hydrate: bool = True, allow_reentrant_lock: bool = True) -> ProjectStore:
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

    def apply_governor_limits(self, con: duckdb.DuckDBPyConnection | None = None, estimated_spill_bytes: int = 0) -> None:
        apply_governor_limits(self, con=con, estimated_spill_bytes=estimated_spill_bytes)

    def get_duckdb_connection(self) -> duckdb.DuckDBPyConnection:
        with self._lock:
            self._ensure_open()
            if self._duckdb_con is not None:
                return self._duckdb_con
            with self._duckdb_lock:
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

    def get_duckdb_cursor(self) -> duckdb.DuckDBPyConnection:
        with self._lock:
            con = self.get_duckdb_connection()
            with self._duckdb_lock:
                return con.cursor()

    def hydrate_views(self, con: duckdb.DuckDBPyConnection | None = None) -> list[str]:
        return hydrate_views(self, con)

    def write_parquet_atomic(self, query_sql: str, target_path: Path | str, *, con: duckdb.DuckDBPyConnection | None = None, mount_view_as: str | None = None) -> int:
        return write_parquet_atomic(self, query_sql, target_path, con=con, mount_view_as=mount_view_as)

    def get_active_or_latest_model(self, version: str | int | None = None) -> ModelVersion | None:
        self._ensure_open()
        if not self.in_memory and not self.sqlite_path.is_file():
            return None
        try:
            with self.get_sqlite_session() as s:
                vs = str(version).strip() if version is not None else ""
                if vs:
                    return _find_model_by_version(s, vs)
                if (applied := s.scalar(select(ModelVersion).where(ModelVersion.applied.is_(True)))) is not None:
                    return applied
                if (meta := s.get(Meta, 1)) is not None and isinstance(meta.draft_config_json, dict):
                    cfg_av = str(meta.draft_config_json.get("active_model_version") or "").strip()
                    if cfg_av and (mv_cfg := _find_model_by_version(s, cfg_av)) is not None:
                        return mv_cfg
                return s.scalar(select(ModelVersion).order_by(ModelVersion.created_at.desc()))
        except OperationalError as exc:
            if _is_missing_sqlite_table(exc):
                return None
            raise

    def update_table_count(self, table_name: str, row_count: int) -> None:
        rc = int(row_count)

        @retriable_uow()
        def _save() -> None:
            with self.get_sqlite_session() as s:
                if (meta := s.get(Meta, 1)) is not None:
                    counts = dict(meta.table_counts_json or {})
                    if counts.get(table_name) != rc:
                        counts[table_name] = rc
                        meta.table_counts_json = counts
                        meta.updated_at = _utc_now()
                        s.add(meta)

        with self._lock:
            self._ensure_open()
            if self._table_counts_cache.get(table_name) == rc:
                return
            if not self.in_memory and not self.sqlite_path.is_file():
                self._table_counts_cache[table_name] = rc
                return
            try:
                _save()
            except OperationalError as exc:
                if not _is_missing_sqlite_table(exc):
                    raise
                logger.debug("Skipping SQLite table_counts persist for uninitialized store (%s): %s", table_name, exc)
            self._table_counts_cache[table_name] = rc

    # ponytail: keep set_table_count alias until Wave 2 callers standardize on update_table_count
    set_table_count = update_table_count

    @retriable_uow()
    def _clear_table_counts_in_db(self, table_names: tuple[str, ...]) -> None:
        with self.get_sqlite_session() as s:
            if (meta := s.get(Meta, 1)) is not None and isinstance(meta.table_counts_json, dict):
                counts = dict(meta.table_counts_json)
                if any(k in counts for k in table_names):
                    for k in table_names:
                        counts.pop(k, None)
                    meta.table_counts_json = counts
                    meta.updated_at = _utc_now()
                    s.add(meta)

    def clear_table_counts(self, *table_names: str) -> None:
        if not table_names:
            return
        with self._lock:
            self._ensure_open()
            had_cached = any(k in self._table_counts_cache for k in table_names)
            if (had_cached or not self._table_counts_loaded) and (self.in_memory or self.sqlite_path.is_file()):
                try:
                    self._clear_table_counts_in_db(table_names)
                except OperationalError as exc:
                    if not _is_missing_sqlite_table(exc):
                        raise
                    logger.debug("Skipping SQLite table_counts clear for uninitialized store: %s", exc)
            for k in table_names:
                self._table_counts_cache.pop(k, None)

    def get_table_counts(self) -> dict[str, int]:
        with self._lock:
            self._ensure_open()
            if self._table_counts_loaded:
                return dict(self._table_counts_cache)
            if not self.in_memory and not self.sqlite_path.is_file():
                return dict(self._table_counts_cache)
            try:
                with self.get_sqlite_session() as s:
                    m = s.get(Meta, 1)
                    loaded = {k: int(v) for k, v in m.table_counts_json.items()} if m and isinstance(m.table_counts_json, dict) else {}
            except OperationalError as exc:
                if not _is_missing_sqlite_table(exc):
                    raise
                return dict(self._table_counts_cache)
            self._table_counts_cache = {**loaded, **self._table_counts_cache}
            self._table_counts_loaded = True
            return dict(self._table_counts_cache)

    def get_table_count(self, table_name: str) -> int | None:
        with self._lock:
            if table_name in self._table_counts_cache or self._table_counts_loaded:
                return self._table_counts_cache.get(table_name)
        return self.get_table_counts().get(table_name)

    def get_stage_state(self) -> dict[str, dict[str, Any]]:
        with self.get_sqlite_session() as s:
            return StalenessGraph.ensure_initialized(m.stage_state_json if (m := s.get(Meta, 1)) else None)

    @retriable_uow()
    def _mutate_stages(self, fn: Callable[[Any], dict[str, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
        with self.get_sqlite_session() as s:
            meta = s.get(Meta, 1)
            updated = fn(meta.stage_state_json if meta else None)
            if meta is not None:
                meta.stage_state_json = updated
                meta.updated_at = _utc_now()
                s.add(meta)
            return updated

    def mark_stage_done(self, stage: StageName, *, invalidate_downstream: bool = False, reason: str | None = None) -> dict[str, dict[str, Any]]:
        return self._mutate_stages(lambda c: StalenessGraph.mark_stage_done(c, stage, invalidate_downstream=invalidate_downstream, reason=reason))

    def invalidate_downstream_stages(self, edited_stage: StageName, *, reason: str | None = None) -> dict[str, dict[str, Any]]:
        return self._mutate_stages(lambda c: StalenessGraph.invalidate_downstream(c, edited_stage, reason=reason))

    def _unlink_cache_glob(self, pattern: str) -> set[str]:
        stems: set[str] = set()
        if not self.in_memory and self.cache_dir.is_dir():
            for pq_f in self.cache_dir.glob(pattern):
                stems.add(pq_f.stem)
                try:
                    pq_f.unlink(missing_ok=True)
                except OSError as exc:
                    logger.warning("Failed to remove cached parquet %s: %s", pq_f, exc)
        return stems

    def _clear_blocking_cache_rows(self) -> None:
        if not self.in_memory and not self.sqlite_path.is_file():
            return
        try:
            with self.uow() as u:
                u.execute(delete(BlockingCache))
        except OperationalError as exc:
            if not _is_missing_sqlite_table(exc):
                raise
            logger.debug("Skipping BlockingCache clear on uninitialized store: %s", exc)

    def invalidate_normalization_artifacts(self, *, reason: str | None = None) -> dict[str, dict[str, Any]]:
        self._ensure_open()
        norm_names = {f"norm_{s['name']}" for s in (self.read_config().get("sources") or []) if isinstance(s, dict) and s.get("name")}
        norm_names.update(self._unlink_cache_glob("norm_*.parquet"))
        if self._duckdb_con is not None:
            with closing(self.get_duckdb_cursor()) as cur:
                rows = cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'main' AND starts_with(table_name, 'norm_')").fetchall()
                norm_names.update(str(r[0]) for r in rows)
                for nt in norm_names:
                    drop_rel(cur, nt)
                invalidate_tf_cache(cur, None if self.in_memory else self.cache_dir)
        else:
            self._unlink_cache_glob("tf_*.parquet")
        with self._lock:
            self._hydrated_views.difference_update(norm_names)
        if norm_names:
            self.clear_table_counts(*sorted(norm_names))
        self._clear_blocking_cache_rows()
        return self.invalidate_downstream_stages("ingest", reason=reason or DEFAULT_STALE_REASONS["normalize"])

    def read_config(self) -> dict[str, Any]:
        @retriable_uow()
        def _load() -> dict[str, Any]:
            with self.get_sqlite_session() as s:
                return dict(m.draft_config_json) if (m := s.get(Meta, 1)) and isinstance(m.draft_config_json, dict) else {}

        with self._lock:
            self._ensure_open()
            if self._config_cache is not None:
                return copy.deepcopy(self._config_cache)
            loaded = _load()
            self._config_cache = copy.deepcopy(loaded)
            return loaded

    def write_config(self, config: dict[str, Any]) -> None:
        payload = copy.deepcopy(config)

        @retriable_uow()
        def _save() -> None:
            with self.get_sqlite_session() as s:
                if meta := s.get(Meta, 1):
                    meta.draft_config_json = payload
                    meta.updated_at = _utc_now()
                    s.add(meta)
                else:
                    s.add(_new_meta(payload))

        with self._lock:
            self._ensure_open()
            prev_ah = str((self._config_cache or {}).get("active_blocking_hash") or "").strip() if self._config_cache is not None else None
            self._config_cache = None
            _save()
            self._config_cache = copy.deepcopy(payload)
            new_ah = str(payload.get("active_blocking_hash") or "").strip()
            sync_pairs = not self.in_memory and self._duckdb_con is not None and (prev_ah is None or prev_ah != new_ah) and bool(new_ah or prev_ah)
        if sync_pairs:
            sync_scored_views_for_blocking_hash(self)

    def update_config[T](self, mutator: Callable[[dict[str, Any]], T]) -> T:
        with self._lock:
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
            if not self.in_memory:
                try:
                    with self._sqlite_engine.connect() as conn:
                        conn.execution_options(isolation_level="AUTOCOMMIT").execute(text("PRAGMA wal_checkpoint(TRUNCATE)"))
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
