"""SQLite connection, 6-pragma WAL suite (S-09), retry logic (C-04), and schema migrations (G-10)."""

from __future__ import annotations

import functools
import logging
import random
import sqlite3
import time
import uuid
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar

from sqlalchemy import URL, Connection, Engine, create_engine, event, text
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool
from tenacity import RetryCallState, Retrying, retry_if_exception, stop_after_attempt
from tenacity.wait import wait_base

from fused_engine.errors import FuseProblemError
from fused_engine.sqlutil import replace_atomic as replace_atomic
from fused_engine.storage.models import CREATE_LABELS_CURRENT_VIEW_SQL, Base

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)
P = ParamSpec("P")
R = TypeVar("R")
CURRENT_SCHEMA_VERSION = "1.3.0"
_LOCK_PHRASES = ("database is locked", "database table is locked", "database is busy", "temporarily unavailable")
_V1_1_COLS = (
    ("meta", "stage_state_json", "JSON NOT NULL DEFAULT '{}'"),
    ("labels", "scores_visible", "BOOLEAN NOT NULL DEFAULT 0"),
    ("model_versions", "seed", "INTEGER NOT NULL DEFAULT 42"),
    ("model_versions", "lineage_json", "JSON NOT NULL DEFAULT '{}'"),
    ("review_rounds", "status", "VARCHAR NOT NULL DEFAULT 'in_progress'"),
    ("review_rounds", "current_index", "INTEGER NOT NULL DEFAULT 0"),
    ("review_rounds", "pool_pair_flips", "INTEGER"),
    ("review_rounds", "pool_flip_rate", "FLOAT"),
)
_CREATE_CLUSTER_TOMBSTONES_SQL = """CREATE TABLE IF NOT EXISTS cluster_tombstones (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    old_cluster_id VARCHAR NOT NULL,
    new_cluster_id VARCHAR,
    event_type VARCHAR NOT NULL CHECK (event_type IN ('merge', 'split', 'retire')),
    batch_id VARCHAR NOT NULL,
    created_at DATETIME NOT NULL
)"""


def set_sqlite_pragmas(dbapi_connection: Any, connection_record: Any, busy_timeout_ms: int = 15000) -> None:
    del connection_record
    cur = dbapi_connection.cursor()
    pragmas = ("journal_mode=WAL", "synchronous=FULL", "foreign_keys=ON", f"busy_timeout={int(busy_timeout_ms)}")
    for p in (*pragmas, "trusted_schema=OFF", "cell_size_check=ON"):
        cur.execute(f"PRAGMA {p};")
    cur.close()


def create_sqlite_engine(
    db_path: Path | str,
    timeout: float = 15.0,
    pool_size: int = 5,
    max_overflow: int = 10,
    poolclass: type | None = None,
) -> Engine:
    is_mem = str(db_path) == ":memory:"
    url: str | URL = "sqlite:///:memory:" if is_mem else URL.create("sqlite", database=str(Path(db_path).resolve()))
    cargs = {"check_same_thread": False, "timeout": timeout}
    kw: dict[str, Any] = {"connect_args": cargs, "future": True}
    kw.update(
        {"poolclass": poolclass or StaticPool}
        if poolclass or is_mem
        else {"pool_size": pool_size, "max_overflow": max_overflow}
    )
    eng = create_engine(url, **kw)
    busy_ms = max(1, int(timeout * 1000))
    event.listen(
        eng, "connect", set_sqlite_pragmas if busy_ms == 15000 else lambda c, r: set_sqlite_pragmas(c, r, busy_ms)
    )
    return eng


def init_db(engine: Engine) -> None:
    Base.metadata.create_all(bind=engine)
    with engine.begin() as conn:
        conn.execute(text(CREATE_LABELS_CURRENT_VIEW_SQL))


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def _is_sqlite_lock_contention(exc: BaseException) -> bool:
    orig = getattr(exc, "orig", exc)
    if getattr(orig, "sqlite_errorname", None) in ("SQLITE_BUSY", "SQLITE_LOCKED"):
        return True
    if getattr(orig, "sqlite_errorcode", None) in (
        getattr(sqlite3, "SQLITE_BUSY", 5),
        getattr(sqlite3, "SQLITE_LOCKED", 6),
    ):
        return True
    return any(p in str(exc).lower() for p in _LOCK_PHRASES)


class _SQLiteWaitBackoff(wait_base):
    def __init__(self, base_delay: float, max_delay: float, backoff_factor: float, jitter: bool) -> None:
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.backoff_factor = backoff_factor
        self.jitter = jitter

    def __call__(self, rs: RetryCallState) -> float:
        d = min(self.base_delay * (self.backoff_factor ** (rs.attempt_number - 1)), self.max_delay)
        return d * random.uniform(0.5, 1.5) if self.jitter else d


def _rollback_sessions(objs: tuple[Any, ...]) -> None:
    for obj in objs:
        for cand in (obj, getattr(obj, "session", None)):
            if cand is not None and (isinstance(cand, Session) or hasattr(cand, "rollback")):
                try:
                    cand.rollback()
                except Exception as exc:
                    logger.debug("Session rollback failed before retry: %s", exc)


def retriable_uow(
    max_retries: int = 5,
    base_delay: float = 0.05,
    max_delay: float = 1.0,
    backoff_factor: float = 2.0,
    jitter: bool = True,
    rollback_on_retry: bool = True,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    if max_retries < 1:
        raise ValueError("max_retries must be at least 1")
    wait_s = _SQLiteWaitBackoff(base_delay, max_delay, backoff_factor, jitter)
    stop_s = stop_after_attempt(max_retries)
    retry_s = retry_if_exception(_is_sqlite_lock_contention)

    def _on_sleep(rs: RetryCallState, a: tuple[Any, ...], kw: dict[str, Any]) -> None:
        if rollback_on_retry:
            _rollback_sessions((*(rs.args or a), *(rs.kwargs or kw).values()))
        logger.warning(
            "Database locked (attempt %d/%d). Retrying in %.3fs...",
            rs.attempt_number,
            max_retries,
            rs.next_action.sleep if rs.next_action else 0.0,
        )

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(func)
        def sync_w(*args: P.args, **kwargs: P.kwargs) -> R:
            r = Retrying(
                stop=stop_s,
                retry=retry_s,
                wait=wait_s,
                before_sleep=lambda rs: _on_sleep(rs, args, kwargs),
                sleep=time.sleep,
                reraise=True,
            )
            return r(func, *args, **kwargs)

        return sync_w

    return decorator


# ponytail: keep with_db_retry alias until Wave 4C routers/modules migrate to retriable_uow
with_db_retry = retriable_uow


@retriable_uow()
def backup_sqlite(engine: Engine, backup_path: Path | str) -> None:
    if str(backup_path) == ":memory:":
        return
    target = Path(backup_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with engine.connect() as conn:
            conn.execution_options(isolation_level="AUTOCOMMIT").execute(
                text("VACUUM INTO :dest"), {"dest": tmp.as_posix()}
            )
        replace_atomic(tmp, target)
    finally:
        with suppress(OSError):
            tmp.unlink(missing_ok=True)


def _add_col(conn: Connection, tbl: str, col: str, ddl: str) -> None:
    if not any(str(r[1]) == col for r in conn.execute(text(f"PRAGMA table_info({tbl})")).fetchall()):
        conn.execute(text(f"ALTER TABLE {tbl} ADD COLUMN {col} {ddl}"))


def _recreate_views(conn: Connection) -> None:
    for stmt in (
        "DROP VIEW IF EXISTS labels_current",
        "DROP VIEW IF EXISTS labels_current_positive",
        CREATE_LABELS_CURRENT_VIEW_SQL,
    ):
        conn.execute(text(stmt))


def _m_1_1(conn: Connection) -> None:
    for tbl, col, ddl in _V1_1_COLS:
        _add_col(conn, tbl, col, ddl)


def _m_1_2(conn: Connection) -> None:
    _add_col(conn, "meta", "table_counts_json", "JSON NOT NULL DEFAULT '{}'")
    _add_col(conn, "model_versions", "description", "VARCHAR")
    _add_col(conn, "model_versions", "project_id", "VARCHAR")
    _recreate_views(conn)


def _m_1_3(conn: Connection) -> None:
    conn.execute(text(_CREATE_CLUSTER_TOMBSTONES_SQL))
    conn.execute(
        text("CREATE INDEX IF NOT EXISTS ix_cluster_tombstones_old_cluster ON cluster_tombstones (old_cluster_id)")
    )
    conn.execute(text("CREATE INDEX IF NOT EXISTS ix_cluster_tombstones_batch ON cluster_tombstones (batch_id)"))


MIGRATIONS: dict[str, Callable[[Connection], None]] = {"1.1.0": _m_1_1, "1.2.0": _m_1_2, "1.3.0": _m_1_3}


def _vtuple(v: str) -> tuple[int, ...]:
    return tuple(int("".join(c for c in t if c.isascii() and c.isdigit()) or "0") for t in v.strip().split("."))


def _read_existing_schema_version(engine: Engine) -> str | None:
    with engine.connect() as conn:
        has_meta = conn.execute(text("SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'")).fetchone()
        if has_meta is None:
            return None
        row = conn.execute(text("SELECT schema_version FROM meta WHERE id = 1")).fetchone()
        return None if row is None else str(row[0] or "1.0.0")


def _backup_before_migration(engine: Engine, sqlite_path: Path | None) -> None:
    if sqlite_path is None or str(sqlite_path) == ":memory:" or not sqlite_path.exists():
        return
    try:
        backup_sqlite(engine, sqlite_path.with_name("project.sqlite.pre_migrate.bak"))
    except Exception as exc:
        raise FuseProblemError(
            500,
            f"Pre-migration backup failed; aborting migration without modifying project.sqlite: {exc}",
            title="Migration Backup Failed",
            code="MIGRATION_BACKUP_FAILED",
            remediation="Free disk space or verify write permissions on the project directory before retrying.",
        ) from exc


def run_migrations(engine: Engine, sqlite_path: Path | None = None) -> str:
    cur = _read_existing_schema_version(engine)
    if cur is None:
        Base.metadata.create_all(bind=engine)
        with engine.begin() as tx:
            _recreate_views(tx)
        return CURRENT_SCHEMA_VERSION
    if _vtuple(cur) > _vtuple(CURRENT_SCHEMA_VERSION):
        raise FuseProblemError(
            409,
            f"Project schema {cur} is newer than engine schema {CURRENT_SCHEMA_VERSION}.",
            code="PROJECT_SCHEMA_NEWER_THAN_APP",
            remediation="Upgrade FUSE to open this project.",
        )
    if _vtuple(cur) == _vtuple(CURRENT_SCHEMA_VERSION):
        return cur
    _backup_before_migration(engine, sqlite_path)
    Base.metadata.create_all(bind=engine)
    with engine.begin() as conn:
        for tv in sorted(MIGRATIONS, key=_vtuple):
            if _vtuple(tv) > _vtuple(cur):
                MIGRATIONS[tv](conn)
                cur = tv
        conn.execute(text("UPDATE meta SET schema_version = :ver WHERE id = 1"), {"ver": CURRENT_SCHEMA_VERSION})
    return CURRENT_SCHEMA_VERSION
