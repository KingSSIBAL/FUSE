"""DuckDB runtime helpers: platform extension discovery, governor limits, spill cleanup, and atomic writes."""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import platform
import shutil
import sqlite3
import sys
import tempfile
import uuid
from contextlib import closing, nullcontext, suppress
from pathlib import Path
from typing import Any

import duckdb

from fused_engine.errors import FuseProblemError
from fused_engine.governor import MIN_DUCKDB_MEMORY_BYTES
from fused_engine.sqlutil import (
    confine_path_to_root,
    copy_parquet_atomic,
    drop_rel,
    escape_identifier,
    is_valid_parquet,
    project_select_sql,
    resolve_resources_dir,
    sql_str,
)
from fused_engine.storage.pair_discovery import _latest_scored_dir_files as _latest_scored_dir_files
from fused_engine.storage.pair_discovery import _pool_bases as _pool_bases
from fused_engine.storage.pair_discovery import _scored_bases as _scored_bases
from fused_engine.storage.pair_discovery import _valid_pqs as _valid_pqs
from fused_engine.storage.pair_discovery import _ver_key as _ver_key
from fused_engine.storage.pair_discovery import find_pool_parquets as find_pool_parquets
from fused_engine.storage.pair_discovery import find_scored_parquets as find_scored_parquets
from fused_engine.storage.pair_discovery import find_scored_source_for_con as find_scored_source_for_con
from fused_engine.storage.pair_discovery import scored_version_tags as scored_version_tags
from fused_engine.storage.view_hydration import _active_ver as _active_ver
from fused_engine.storage.view_hydration import _bind_ver as _bind_ver
from fused_engine.storage.view_hydration import _hydrate_cache as _hydrate_cache
from fused_engine.storage.view_hydration import _hydrate_pairs as _hydrate_pairs
from fused_engine.storage.view_hydration import _hydrate_sources as _hydrate_sources
from fused_engine.storage.view_hydration import _mount_view as _mount_view
from fused_engine.storage.view_hydration import _read_hydration_config as _read_hydration_config
from fused_engine.storage.view_hydration import _record_hydrated_view as _record_hydrated_view
from fused_engine.storage.view_hydration import _sync_active_view as _sync_active_view
from fused_engine.storage.view_hydration import _try_mount_view as _try_mount_view
from fused_engine.storage.view_hydration import hydrate_views as hydrate_views
from fused_engine.storage.view_hydration import (
    sync_scored_views_for_blocking_hash as sync_scored_views_for_blocking_hash,
)

logger = logging.getLogger(__name__)
_RESUMABLE_JOB_STATUSES = ("running", "queued", "pending", "interrupted", "failed", "cancelled")

# Canonical SHA-256 digests synced with tools/pins.toml [duckdb_extensions] (enforced by tools/check_drift.py).
BUNDLED_EXTENSION_SHA256: dict[tuple[str, str, str], str] = {
    ("1.5.6", "windows_amd64", "splink_udfs.duckdb_extension"): (
        "7d844372e47ac611176440f618f20bc4013c09638f6b43d47c0f7aebe512219b"
    ),
    ("1.5.6", "windows_amd64", "excel.duckdb_extension"): (
        "c22ea1d85cf50654772e3b0b41ed2d534df0f05d4072ae3c678dc26fbd954682"
    ),
}


def hash16(payload: str | bytes) -> str:
    return hashlib.sha256(payload.encode("utf-8") if isinstance(payload, str) else payload).hexdigest()[:16]


def _fused_appdir() -> Path | None:
    return Path(v) if (v := os.environ.get("FUSED_APPDIR", "").strip()) else None


def duckdb_platform_dir() -> str:
    """Return DuckDB's platform directory name for the active OS and CPU architecture."""
    if sys.platform == "win32":
        return "windows_amd64"
    is_arm = platform.machine().lower() in ("arm64", "aarch64")
    if sys.platform == "darwin":
        return "osx_arm64" if is_arm else "osx_amd64"
    return "linux_arm64" if is_arm else "linux_amd64"


def _protected_temp_paths(store: Any) -> set[Path]:
    if getattr(store, "in_memory", True):
        return set()
    sqlite_path = getattr(store, "sqlite_path", None)
    if not isinstance(sqlite_path, Path) or not sqlite_path.is_file():
        return set()
    temp_dir = Path(store.temp_dir).resolve()
    proj_dir = Path(store.project_dir).resolve()
    protected: set[Path] = set()
    placeholders = ", ".join("?" for _ in _RESUMABLE_JOB_STATUSES)
    try:
        with closing(sqlite3.connect(f"{sqlite_path.resolve().as_uri()}?mode=ro", uri=True, timeout=1.0)) as con:
            for (jid,) in con.execute(
                f"SELECT id FROM jobs WHERE status IN ({placeholders})",  # noqa: S608
                _RESUMABLE_JOB_STATUSES,
            ).fetchall():
                protected.add((temp_dir / f"train_ckpt_{jid}.json").resolve())
                protected.add((temp_dir / f"retrain_ckpt_{jid}.json").resolve())
            rows = con.execute(
                f"SELECT jc.output_path FROM job_checkpoints jc JOIN jobs j ON j.id = jc.job_id "  # noqa: S608
                f"WHERE j.status IN ({placeholders}) AND jc.status = 'done' AND jc.output_path != ''",
                _RESUMABLE_JOB_STATUSES,
            ).fetchall()
            for (raw_out,) in rows:
                out_s = str(raw_out or "").strip()
                if out_s and out_s != ":memory:":
                    cand = Path(out_s) if Path(out_s).is_absolute() else proj_dir / out_s
                    protected.add(cand.resolve())
    except (sqlite3.Error, OSError) as exc:
        logger.debug("Skipping resumable checkpoint scan for %s: %s", sqlite_path, exc)
    return protected


def _is_preserved_path(path: Path, preserve: set[Path]) -> bool:
    if not preserve:
        return False
    resolved = path.resolve()
    return resolved in preserve or any(resolved in p.parents for p in preserve)


def _sweep_spill_dir(directory: Path, preserve: set[Path] | None = None) -> bool:
    if not directory.exists():
        return True
    try:
        items = list(directory.iterdir())
    except OSError as exc:
        logger.warning("Failed to list %s for orphan spills: %s", directory, exc)
        return False
    keep = preserve or set()
    for it in items:
        if keep and it.resolve() in keep:
            continue
        if it.is_dir() and not it.is_symlink():
            if _is_preserved_path(it, keep):
                _sweep_spill_dir(it, keep)
                continue
            with suppress(OSError):
                shutil.rmtree(it, ignore_errors=True)
        else:
            with suppress(OSError):
                it.unlink(missing_ok=True)
    return True


_ORPHAN_GLOBS = ("*.tmp", "*.part", "*.tmp_*")


def _unlink_invalid_parquets(paths: Any) -> None:
    with suppress(OSError):
        for p in paths:
            if p.is_file() and not is_valid_parquet(p):
                with suppress(OSError):
                    p.unlink(missing_ok=True)


def _should_unlink_orphan(path: Path, preserve: set[Path]) -> bool:
    if path.name.startswith("project.sqlite") or path.name == ".fuse.lock":
        return False
    if preserve and path.resolve() in preserve:
        return False
    return path.is_file()


def _unlink_orphan_files(directory: Path, *, recursive: bool, preserve: set[Path]) -> None:
    if not directory.is_dir():
        return
    finder = directory.rglob if recursive else directory.glob
    for pattern in _ORPHAN_GLOBS:
        with suppress(OSError):
            for p in finder(pattern):
                if _should_unlink_orphan(p, preserve):
                    with suppress(OSError):
                        p.unlink()


def _orphan_artifact_dirs(store: Any) -> tuple[Path, ...]:
    dirs = [store.sources_dir, store.cache_dir, store.pairs_dir, store.exports_dir, store.project_dir / "review"]
    if (models_dir := getattr(store, "models_dir", None)) is not None:
        dirs.append(models_dir)
    return tuple(dirs)


def clean_orphan_spills(store: Any) -> None:
    if store.in_memory:
        store._spills_cleaned = True
    elif store._duckdb_con is None:
        preserve = _protected_temp_paths(store)
        cleaned = _sweep_spill_dir(store.temp_dir, preserve=preserve)
        fb = Path(tempfile.gettempdir()) / "fused_temp" / hash16(str(store.project_dir.resolve()))
        if fb.resolve() != store.temp_dir.resolve():
            _sweep_spill_dir(fb, preserve=preserve)
        _unlink_invalid_parquets(store.project_dir.glob("*.parquet"))
        _unlink_orphan_files(store.project_dir, recursive=False, preserve=preserve)
        for d in _orphan_artifact_dirs(store):
            if d.is_dir():
                _unlink_invalid_parquets(d.rglob("*.parquet"))
                _unlink_orphan_files(d, recursive=True, preserve=preserve)
        store._spills_cleaned = store._spills_cleaned or cleaned


def _has_duckdb_ext(p: Path) -> bool:
    return p.is_dir() and any(p.glob("*.duckdb_extension"))


def _non_env_extension_candidates(ver_dir: str, plat_dir: str) -> list[Path]:
    cands: list[Path] = []
    try:
        r = resolve_resources_dir()
        cands.extend((r / "duckdb_extensions" / ver_dir / plat_dir, r / "duckdb_extensions", r / "extensions"))
    except (OSError, RuntimeError) as exc:
        logger.debug("Resource directory lookup failed during extension discovery: %s", exc)
    h4 = Path(__file__).resolve().parents[4] / "resources"
    cands.extend((h4 / "duckdb_extensions" / ver_dir / plat_dir, h4 / "duckdb_extensions", h4 / "extensions"))
    cands.append(Path(__file__).resolve().parent.parent / "resources" / "extensions")
    return cands


def _env_extension_candidates(ver_dir: str, plat_dir: str) -> tuple[Path, ...]:
    if ext_env := os.environ.get("FUSE_DUCKDB_EXTENSIONS_DIR", "").strip():
        ep = Path(ext_env).expanduser()
        return (ep / ver_dir / plat_dir, ep)
    return ()


def is_env_extension_dir(ext_dir: Path, ver: str, plat_dir: str) -> bool:
    if _fused_appdir() is not None:
        return False
    resolved = ext_dir.resolve()
    return any(c.resolve() == resolved for c in _env_extension_candidates(f"v{ver}", plat_dir))


def _resolve_bundled_extension_dir() -> tuple[Path | None, bool]:
    ver_dir = f"v{duckdb.__version__}"
    plat_dir = duckdb_platform_dir()
    app_dir = _fused_appdir()
    if app_dir is not None:
        p = app_dir / "resources" / "duckdb_extensions" / ver_dir / plat_dir
        return (p, False) if _has_duckdb_ext(p) else (None, False)
    if found := next((c for c in _non_env_extension_candidates(ver_dir, plat_dir) if _has_duckdb_ext(c)), None):
        return found, False
    if env_found := next((c for c in _env_extension_candidates(ver_dir, plat_dir) if _has_duckdb_ext(c)), None):
        return env_found, True
    return None, False


def _find_bundled_extension_dir() -> Path | None:
    return _resolve_bundled_extension_dir()[0]


def _ext_err(code: str, detail: str, rem: str) -> FuseProblemError:
    return FuseProblemError(status_code=500, detail=detail, code=code, remediation=rem)


def _sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest().lower()


def verify_bundled_extension_sha256(ef: Path, *, ver: str, plat_dir: str, app_dir: Path | None, from_env: bool) -> None:
    reinstall = f"Reinstall FUSE with DuckDB v{ver} offline extensions intact."
    expected = BUNDLED_EXTENSION_SHA256.get((ver, plat_dir, ef.name))
    if expected is None:
        if app_dir is not None or not from_env or plat_dir.startswith("windows_"):
            msg = (
                f"Bundled DuckDB extension '{ef.name}' at '{ef}' has no pinned SHA-256 digest "
                f"for DuckDB v{ver}/{plat_dir}."
            )
            raise _ext_err("DUCKDB_EXTENSION_UNPINNED", msg, reinstall)
        return
    try:
        actual = _sha256_file(ef)
    except OSError as exc:
        msg = f"Failed to hash bundled DuckDB extension '{ef.name}' at '{ef}': {exc}"
        raise _ext_err("DUCKDB_EXTENSION_CHECKSUM_MISMATCH", msg, reinstall) from exc
    if not hmac.compare_digest(actual, expected.lower()):
        msg = (
            f"SHA-256 mismatch for bundled DuckDB extension '{ef.name}' at '{ef}': "
            f"expected {expected.lower()}, got {actual}."
        )
        raise _ext_err("DUCKDB_EXTENSION_CHECKSUM_MISMATCH", msg, reinstall)


def load_bundled_extensions(con: duckdb.DuckDBPyConnection) -> None:
    app_dir = _fused_appdir()
    ext_dir, from_env = _resolve_bundled_extension_dir()
    ver = duckdb.__version__
    plat_dir = duckdb_platform_dir()
    reinstall = f"Reinstall FUSE with DuckDB v{ver} offline extensions intact."
    if ext_dir is None:
        if app_dir is not None:
            msg = f"Bundled DuckDB extension 'resources/duckdb_extensions/v{ver}/{plat_dir}' is missing under '{app_dir}' for DuckDB v{ver}."
            raise _ext_err("DUCKDB_EXTENSION_MISSING", msg, reinstall)
        return
    for name in ("splink_udfs", "excel"):
        if (ef := ext_dir / f"{name}.duckdb_extension").is_file():
            verify_bundled_extension_sha256(ef, ver=ver, plat_dir=plat_dir, app_dir=app_dir, from_env=from_env)
            try:
                con.execute(f"LOAD {sql_str(ef)};")
            except Exception as exc:
                msg = f"Failed to load bundled DuckDB extension '{name}' from '{ef}' for DuckDB v{ver}: {exc}"
                raise _ext_err(
                    "DUCKDB_EXTENSION_ABI_MISMATCH",
                    msg,
                    f"Bundle '{name}.duckdb_extension' compiled for DuckDB v{ver}.",
                ) from exc
        elif app_dir is not None:
            msg = f"Bundled DuckDB extension '{name}.duckdb_extension' is missing under '{app_dir}' for DuckDB v{ver}."
            raise _ext_err("DUCKDB_EXTENSION_MISSING", msg, reinstall)


def apply_governor_limits(
    store: Any, con: duckdb.DuckDBPyConnection | None = None, estimated_spill_bytes: int = 0
) -> None:
    if con is None and store._duckdb_con is None:
        return
    with nullcontext(con) if con is not None else closing(store.get_duckdb_cursor()) as tc:
        mem_s = store.governor.format_bytes_for_duckdb(store.governor.calculate_duckdb_memory_limit())
        ext_lock = ("SET allow_community_extensions = false",) if store._duckdb_con is not None else ()
        stmts = (
            f"SET memory_limit = {sql_str(mem_s)}",
            f"SET threads = {store.governor.calculate_threads()}",
            "SET preserve_insertion_order = false",
            # Atomic local os.replace() Parquet overwrites can collide on same size + 1s Linux st_mtime in ExternalFileCache -> TProtocolException.
            "SET enable_external_file_cache = false",
            "PRAGMA autoinstall_known_extensions=false",
            "PRAGMA autoload_known_extensions=false",
            *ext_lock,
        )
        for stmt in stmts:
            tc.execute(f"{stmt};")
        if store.in_memory:
            return
        tdir, max_s = store.governor.resolve_temp_directory(store.temp_dir, estimated_spill_bytes)
        tdir = tdir / hash16(str(store.project_dir.resolve())) if tdir != store.temp_dir else tdir
        try:
            tdir.mkdir(parents=True, exist_ok=True)
        except OSError:
            tdir = store.temp_dir
            tdir.mkdir(parents=True, exist_ok=True)
            max_s = max(MIN_DUCKDB_MEMORY_BYTES, store.governor.get_disk_free_bytes(str(tdir)) - 2 * 1024**3)
        tc.execute(f"SET temp_directory = {sql_str(tdir)};")
        tc.execute(f"SET max_temp_directory_size = {sql_str(store.governor.format_bytes_for_duckdb(max_s))};")


def write_parquet_atomic(
    store: Any,
    query_sql: str,
    target_path: Path | str,
    *,
    con: duckdb.DuckDBPyConnection | None = None,
    mount_view_as: str | None = None,
) -> int:
    if store.in_memory:
        with nullcontext(con) if con is not None else closing(store.get_duckdb_cursor()) as tc:
            if not mount_view_as:
                return 0
            q_mv = escape_identifier(mount_view_as)
            tmp_name = f"__fuse_tmp_{uuid.uuid4().hex[:12]}"
            q_tmp = escape_identifier(tmp_name)
            tc.execute(f"CREATE OR REPLACE TEMP TABLE {q_tmp} AS {query_sql}")
            try:
                drop_rel(tc, mount_view_as)
                tc.execute(f"CREATE OR REPLACE TABLE {q_mv} AS {project_select_sql(tc, tmp_name)}")
            finally:
                drop_rel(tc, tmp_name)
            cnt = int((tc.execute(f"SELECT COUNT(*) FROM {q_mv}").fetchone() or [0])[0])  # noqa: S608
            store.update_table_count(mount_view_as, cnt)
            _record_hydrated_view(store, mount_view_as)
            return cnt
    fp = confine_path_to_root(
        target_path, store.project_dir, subject="Parquet output path", root_label="project directory"
    )
    with nullcontext(con) if con is not None else closing(store.get_duckdb_cursor()) as tc:
        rows = copy_parquet_atomic(tc, query_sql, fp)
        if mount_view_as:
            _mount_view(tc, mount_view_as, f"SELECT * FROM read_parquet({sql_str(fp)})")  # noqa: S608
            store.update_table_count(mount_view_as, rows)
            _record_hydrated_view(store, mount_view_as)
        return rows
