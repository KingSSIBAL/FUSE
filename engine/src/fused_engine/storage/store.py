"""ProjectStore: SQLite state, lockfile (F-01), staleness (G-05), and governed :memory: DuckDB (P-01, A-08)."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import shutil
import sqlite3
import tempfile
import threading
import time
import uuid
from contextlib import closing, contextmanager, nullcontext, suppress
from dataclasses import asdict
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING, Any, Literal

import duckdb
import portalocker
import yaml
from sqlalchemy import delete, select, text

from fused_engine import __version__
from fused_engine.errors import FuseProblemError
from fused_engine.governor import MIN_DUCKDB_MEMORY_BYTES, MemoryGovernor
from fused_engine.logging import _format_utc_z
from fused_engine.sqlutil import (
    copy_parquet_atomic,
    drop_rel,
    escape_identifier,
    format_mapped_select_cols,
    invalidate_tf_cache,
    is_valid_parquet,
    project_select_sql,
    register_sql_macros,
    resolve_resources_dir,
    resolve_source_column_mapping,
    sql_str,
    table_exists,
)
from fused_engine.storage.database import CURRENT_SCHEMA_VERSION, _is_sqlite_lock_contention, backup_sqlite, create_session_factory, create_sqlite_engine, retriable_uow, run_migrations
from fused_engine.storage.models import AuditLog, BlockingCache, Meta, ModelVersion, _utc_now, canonical_model_version_id, version_variants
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


def hash16(payload: str | bytes) -> str:
    return hashlib.sha256(payload.encode("utf-8") if isinstance(payload, str) else payload).hexdigest()[:16]


def _fused_appdir() -> Path | None:
    return Path(v) if (v := os.environ.get("FUSED_APPDIR", "").strip()) else None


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


def _sweep_spill_dir(directory: Path) -> bool:
    if not directory.exists():
        return True
    try:
        items = list(directory.iterdir())
    except OSError as exc:
        logger.warning("Failed to list %s for orphan spills: %s", directory, exc)
        return False
    for it in items:
        with suppress(OSError):
            shutil.rmtree(it, ignore_errors=True) if it.is_dir() and not it.is_symlink() else it.unlink(missing_ok=True)
    return True


def _unlink_invalid_parquets(paths: Any) -> None:
    with suppress(OSError):
        for p in paths:
            if p.is_file() and not is_valid_parquet(p):
                with suppress(OSError):
                    p.unlink(missing_ok=True)


def clean_orphan_spills(store: Any) -> None:
    if store.in_memory:
        store._spills_cleaned = True
    elif store._duckdb_con is None:
        cleaned = _sweep_spill_dir(store.temp_dir)
        fb = Path(tempfile.gettempdir()) / "fused_temp" / hash16(str(store.project_dir.resolve()))
        if fb.resolve() != store.temp_dir.resolve():
            _sweep_spill_dir(fb)
        _unlink_invalid_parquets(store.project_dir.glob("*.parquet"))
        for d in (store.sources_dir, store.cache_dir, store.pairs_dir, store.exports_dir, store.project_dir / "review"):
            if d.is_dir():
                _unlink_invalid_parquets(d.rglob("*.parquet"))
        store._spills_cleaned = store._spills_cleaned or cleaned


def _find_bundled_extension_dir() -> Path | None:
    ver_dir = f"v{duckdb.__version__}"
    app_dir = _fused_appdir()
    if app_dir is not None:
        p = app_dir / "resources" / "duckdb_extensions" / ver_dir / "windows_amd64"
        return p if p.is_dir() and any(p.glob("*.duckdb_extension")) else None
    cands: list[Path] = []
    with suppress(Exception):
        r = resolve_resources_dir()
        cands.extend((r / "duckdb_extensions" / ver_dir / "windows_amd64", r / "duckdb_extensions", r / "extensions"))
    h4 = Path(__file__).resolve().parents[4] / "resources"
    cands.extend((h4 / "duckdb_extensions" / ver_dir / "windows_amd64", h4 / "duckdb_extensions", h4 / "extensions"))
    cands.append(Path(__file__).resolve().parent.parent / "resources" / "extensions")
    return next((c for c in cands if c.is_dir() and any(c.glob("*.duckdb_extension"))), None)


def _ext_err(code: str, detail: str, rem: str) -> FuseProblemError:
    return FuseProblemError(status_code=500, detail=detail, code=code, remediation=rem)


def load_bundled_extensions(con: duckdb.DuckDBPyConnection) -> None:
    app_dir = _fused_appdir()
    ext_dir = _find_bundled_extension_dir()
    ver = duckdb.__version__
    reinstall = f"Reinstall FUSE with DuckDB v{ver} offline extensions intact."
    if ext_dir is None:
        if app_dir is not None:
            msg = f"Bundled DuckDB extension 'resources/duckdb_extensions/v{ver}/windows_amd64' is missing under '{app_dir}' for DuckDB v{ver}."
            raise _ext_err("DUCKDB_EXTENSION_MISSING", msg, reinstall)
        return
    for name in ("splink_udfs", "excel"):
        if (ef := ext_dir / f"{name}.duckdb_extension").is_file():
            try:
                con.execute(f"LOAD {sql_str(ef)};")
            except Exception as exc:
                msg = f"Failed to load bundled DuckDB extension '{name}' from '{ef}' for DuckDB v{ver}: {exc}"
                raise _ext_err("DUCKDB_EXTENSION_ABI_MISMATCH", msg, f"Bundle '{name}.duckdb_extension' compiled for DuckDB v{ver}.") from exc
        elif app_dir is not None:
            msg = f"Bundled DuckDB extension '{name}.duckdb_extension' is missing under '{app_dir}' for DuckDB v{ver}."
            raise _ext_err("DUCKDB_EXTENSION_MISSING", msg, reinstall)


def apply_governor_limits(store: Any, con: duckdb.DuckDBPyConnection | None = None, estimated_spill_bytes: int = 0) -> None:
    if con is None and store._duckdb_con is None:
        return
    with nullcontext(con) if con is not None else closing(store.get_duckdb_cursor()) as tc:
        mem_s = store.governor.format_bytes_for_duckdb(store.governor.calculate_duckdb_memory_limit())
        ext_lock = ("SET allow_community_extensions = false",) if store._duckdb_con is not None else ()
        stmts = (
            f"SET memory_limit = {sql_str(mem_s)}",
            f"SET threads = {store.governor.calculate_threads()}",
            "SET preserve_insertion_order = false",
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


def _ver_key(path: Path) -> tuple[int, int, str]:
    s = path.stem if path.suffix == ".parquet" else path.name
    v = s[1:] if s.startswith("v") and s[1:].isascii() and s[1:].isdigit() else (r if "_v" in s and (r := s.rsplit("_v", 1)[1]).isascii() and r.isdigit() else "")
    return (1, int(v), s) if v else (0, 0, s)


def _valid_pqs(d: Path) -> list[Path]:
    return [p for p in d.glob("*.parquet") if p.is_file() and is_valid_parquet(p)]


def _mount_view(con: duckdb.DuckDBPyConnection, name: str, select_sql: str, mounted: list[str] | None = None) -> None:
    with suppress(Exception):
        con.execute(f"DROP TABLE IF EXISTS {escape_identifier(name)}")
    con.execute(f"CREATE OR REPLACE VIEW {escape_identifier(name)} AS {select_sql}")
    if mounted is not None and name not in mounted:
        mounted.append(name)


def _try_mount_view(con: duckdb.DuckDBPyConnection, name: str, select_sql: str, artifact: Path, mounted: list[str]) -> bool:
    try:
        _mount_view(con, name, select_sql, mounted)
        return True
    except duckdb.ConnectionException:
        raise
    except Exception as exc:
        logger.warning("Failed to hydrate view %s from %s: %s", name, artifact, exc, extra={"structured_data": {"view": name, "artifact": str(artifact)}})
        return False


def _sync_active_view(con: duckdb.DuckDBPyConnection, name: str, chosen_sql: str | None, artifact: Path, mounted: list[str]) -> None:
    if chosen_sql:
        _try_mount_view(con, name, chosen_sql, artifact, mounted)
        return
    try:
        drop_rel(con, name)
    except duckdb.ConnectionException:
        raise
    except Exception as exc:
        logger.warning("Failed to drop stale %s view in %s: %s", name, artifact, exc, extra={"structured_data": {"view": name, "artifact": str(artifact)}})


def _record_hydrated_view(store: Any, view_name: str) -> None:
    if isinstance(views := getattr(store, "_hydrated_views", None), set):
        with getattr(store, "_lock", nullcontext()):
            views.add(view_name)


def _hydrate_sources(tc: duckdb.DuckDBPyConnection, sdir: Path, cfg: dict[str, Any], mounted: list[str]) -> None:
    cfg_srcs = [s for s in (cfg.get("sources") or []) if isinstance(s, dict)]
    for pq_f in sorted(_valid_pqs(sdir)):
        vn = pq_f.stem if pq_f.stem.startswith("src_") else f"src_{pq_f.stem}"
        rpq = pq_f.resolve()
        try:
            cols = [r[0] for r in tc.execute(f"DESCRIBE SELECT * FROM read_parquet({sql_str(rpq)})").fetchall()]  # noqa: S608
            cmap = resolve_source_column_mapping(cfg_srcs, pq_f.stem, cols)
            if "__row" not in cols and cols and "file_row_number" not in {c.lower() for c in cols}:
                sel = ", ".join(format_mapped_select_cols(cols, cmap))
                _mount_view(tc, vn, f"SELECT file_row_number + 1 AS __row, {sel} FROM read_parquet({sql_str(rpq)}, file_row_number=true)", mounted)  # noqa: S608
            else:
                # shortcut: uningested raw Parquets with a user file_row_number column lack persisted __row, re-ingest via IngestPipeline to persist __row.
                sel = ", ".join(format_mapped_select_cols(cols, cmap)) if cols else "*"
                ord_sql = f"ORDER BY {', '.join(escape_identifier(c) for c in cols)}" if cols else ""
                row_expr = "" if "__row" in cols else f"row_number() OVER ({ord_sql}) AS __row, "
                _mount_view(tc, vn, f"SELECT {row_expr}{sel} FROM read_parquet({sql_str(rpq)})", mounted)  # noqa: S608
        except duckdb.ConnectionException:
            raise
        except Exception as exc:
            logger.warning("Failed to hydrate source view %s from %s: %s", vn, rpq, exc, extra={"structured_data": {"view": vn, "artifact": str(rpq)}})


def _active_ver(cfg: dict[str, Any]) -> str:
    raw_av = str(cfg.get("active_model_version") or "").strip()
    return canonical_model_version_id(raw_av) if raw_av else ""


def _bind_ver(by_ver: dict[str, str], prefix: str, d: str, sql: str) -> None:
    if d.isascii() and d.isdigit():
        by_ver.setdefault(f"{prefix}v{int(d)}", sql)
        by_ver.setdefault(f"{prefix}v{int(d):04d}", sql)


def _hydrate_cache(tc: duckdb.DuckDBPyConnection, cdir: Path, cfg: dict[str, Any], mounted: list[str], store: Any) -> None:
    by_ver: dict[str, str] = {}
    last_cs = ""
    av = _active_ver(cfg)
    for pq_f in sorted(_valid_pqs(cdir), key=_ver_key):
        rpq = pq_f.resolve()
        sql = f"SELECT * FROM read_parquet({sql_str(rpq)})"  # noqa: S608
        if pq_f.stem == "clusters":
            by_ver["clusters"] = sql
        elif _try_mount_view(tc, pq_f.stem, sql, rpq, mounted):
            by_ver[pq_f.stem] = sql
            if pq_f.stem.startswith("clusters_v"):
                last_cs = sql
                _bind_ver(by_ver, "clusters_", pq_f.stem[10:], sql)
    has_v = any(k.startswith("clusters_v") for k in by_ver)
    chosen = by_ver.get(f"clusters_{av}") if av else None
    if not chosen and (not av or not has_v):
        chosen = by_ver.get("clusters") or last_cs
    store.clear_table_counts("clusters")
    _sync_active_view(tc, "clusters", chosen, cdir, mounted)


def _scored_bases(pdir: Path, ah: Any) -> list[Path]:
    if isinstance(ah, str) and ah and (asc := pdir / ah / "scored").is_dir():
        return [asc]
    return [b for b in (pdir / "scored", *(s / "scored" for s in pdir.iterdir() if s.is_dir() and s.name != "scored")) if b.is_dir()]


def _latest_scored_dir_files(files_with_base: list[tuple[Path, Path]]) -> list[Path]:
    if not files_with_base:
        return []
    by_dir: dict[Path, list[Path]] = {}
    for base, f in files_with_base:
        rel = f.relative_to(base)
        vdir = base / rel.parts[0] if len(rel.parts) > 1 or _ver_key(f)[0] else base
        by_dir.setdefault(vdir, []).append(f)
    return by_dir[max(by_dir, key=lambda d: (_ver_key(d), str(d)))]


def scored_version_tags(model_version: str) -> list[str]:
    return list(dict.fromkeys(v if v.startswith("v") else f"v{v}" for v in version_variants(model_version)))


def find_scored_parquets(store: Any, model_version: str | None = None, *, fallback_any: bool = True) -> list[Path]:
    if getattr(store, "in_memory", True) or not hasattr(store, "project_dir") or not (pdir := store.project_dir / "pairs").is_dir():
        return []
    ah = store.read_config().get("active_blocking_hash")
    found_pairs = [(b, f) for b in _scored_bases(pdir, ah) for f in sorted(b.glob("**/*.parquet")) if f.is_file() and is_valid_parquet(f)]
    if not found_pairs:
        return []
    if not model_version:
        return _latest_scored_dir_files(found_pairs)
    forms = scored_version_tags(model_version)
    tags = set(forms) | {f"scored_{f}" for f in forms}
    scoped = [(b, f) for b, f in found_pairs if any(t in f.relative_to(b).parts or f.stem == t or f.stem.endswith(f"_{t}") for t in tags)]
    return _latest_scored_dir_files(scoped) if scoped else (_latest_scored_dir_files(found_pairs) if fallback_any else [])


def find_scored_source_for_con(con: Any, store: Any, model_version: str | None = None, *, fallback_any: bool = True) -> str | None:
    if target_files := find_scored_parquets(store, model_version, fallback_any=fallback_any):
        return f"read_parquet([{', '.join(sql_str(p.resolve()) for p in target_files)}], union_by_name=true)"
    if model_version:
        forms = scored_version_tags(model_version)
        if hit := next((escape_identifier(c) for c in dict.fromkeys([*(f"scored_{f}" for f in forms), *forms]) if table_exists(con, c)), None):
            return hit
        has_other = bool(find_scored_parquets(store, None, fallback_any=True)) or bool(con.execute("SELECT 1 FROM information_schema.tables WHERE table_schema = 'main' AND regexp_matches(table_name, '^scored_v[0-9]+$') LIMIT 1").fetchone())
        if not fallback_any and has_other:
            return None
    return '"scored_pairs"' if table_exists(con, "scored_pairs") else None


def _hydrate_pairs(tc: duckdb.DuckDBPyConnection, pdir: Path, cfg: dict[str, Any], mounted: list[str], store: Any) -> None:
    sdirs = [p for b in _scored_bases(pdir, cfg.get("active_blocking_hash")) for p in b.iterdir() if p.is_dir()]
    by_ver: dict[str, str] = {}
    last_ss = ""
    has_v = False
    av = _active_ver(cfg)
    for vd in sorted(sdirs, key=_ver_key):
        if (vf := sorted(_valid_pqs(vd))) and _try_mount_view(tc, f"scored_{vd.name}", sql := f"SELECT * FROM read_parquet([{', '.join(sql_str(p.resolve()) for p in vf)}], union_by_name=true)", vd, mounted):  # noqa: S608
            by_ver[vd.name] = by_ver[canonical_model_version_id(vd.name)] = last_ss = sql
            if (d := vd.name.removeprefix("v")).isascii() and d.isdigit():
                has_v = True
                _bind_ver(by_ver, "", d, sql)
    chosen = by_ver.get(av) if av else None
    if not chosen and (not av or not has_v):
        chosen = last_ss
    store.clear_table_counts("scored_pairs")
    _sync_active_view(tc, "scored_pairs", chosen, pdir, mounted)


def _read_hydration_config(store: Any) -> dict[str, Any]:
    if getattr(store, "_config_cache", None) is None and not getattr(store, "in_memory", False) and not store.sqlite_path.is_file():
        return {}
    try:
        return dict(store.read_config() or {})
    except Exception as exc:
        logger.warning("Failed to read project config from %s during view hydration: %s", store.sqlite_path, exc, extra={"structured_data": {"artifact": str(store.sqlite_path)}})
        return {}


def hydrate_views(store: Any, con: duckdb.DuckDBPyConnection | None = None) -> list[str]:
    if store.in_memory:
        return []
    if con is None and store._duckdb_con is None:
        store.get_duckdb_connection()
        with getattr(store, "_lock", nullcontext()):
            return list(getattr(store, "_hydrated_views", []))
    mounted: list[str] = []
    cfg = _read_hydration_config(store)
    with nullcontext(con) if con is not None else closing(store.get_duckdb_cursor()) as tc:
        if store.sources_dir.is_dir():
            _hydrate_sources(tc, store.sources_dir, cfg, mounted)
        if store.cache_dir.is_dir():
            _hydrate_cache(tc, store.cache_dir, cfg, mounted, store)
        if store.pairs_dir.is_dir():
            _hydrate_pairs(tc, store.pairs_dir, cfg, mounted, store)
    with getattr(store, "_lock", nullcontext()):
        store._hydrated_views = set(mounted)
    return mounted


def write_parquet_atomic(store: Any, query_sql: str, target_path: Path | str, *, con: duckdb.DuckDBPyConnection | None = None, mount_view_as: str | None = None) -> int:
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
    project_root = os.path.realpath(store.project_dir)
    raw_target = Path(target_path)
    win_target = PureWindowsPath(str(target_path))
    if (raw_target.drive and not raw_target.is_absolute()) or (win_target.drive and not win_target.is_absolute()):
        raise ValueError("Parquet output path must not use a drive-relative path.")
    target = raw_target if raw_target.is_absolute() else Path(project_root) / raw_target
    resolved_target = os.path.realpath(target)
    root_for_check = os.path.normcase(project_root)
    target_for_check = os.path.normcase(resolved_target)
    root_prefix = root_for_check if root_for_check.endswith(os.sep) else root_for_check + os.sep
    if not target_for_check.startswith(root_prefix):
        raise ValueError("Parquet output path must remain inside the project directory.")
    fp = Path(resolved_target)
    with nullcontext(con) if con is not None else closing(store.get_duckdb_cursor()) as tc:
        rows = copy_parquet_atomic(tc, query_sql, fp)
        if mount_view_as:
            _mount_view(tc, mount_view_as, f"SELECT * FROM read_parquet({sql_str(fp)})")  # noqa: S608
            store.update_table_count(mount_view_as, rows)
            _record_hydrated_view(store, mount_view_as)
        return rows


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
    with suppress(Exception), closing(sqlite3.connect(f"{sqlite_path.resolve().as_uri()}?mode=ro", uri=True, timeout=1.0)) as con:
        if row := con.execute("SELECT draft_config_json FROM meta WHERE id = 1").fetchone():
            raw = row[0]
            parsed = raw if isinstance(raw, dict) else (json.loads(raw) if isinstance(raw, str) and raw.strip() else None)
            if isinstance(parsed, dict) and parsed:
                return parsed
    return None


def _load_initial_governor(sqlite_path: Path, yaml_path: Path, *, in_memory: bool) -> MemoryGovernor:
    mem_lim: int | None = None
    threads: int | None = None
    if not in_memory:
        cfg = _read_sqlite_config_ro(sqlite_path) or _read_yaml_dict(yaml_path) or {}
        with suppress(Exception):
            if cfg.get("governor_memory_limit_mb") is not None:
                mem_lim = int(cfg["governor_memory_limit_mb"]) * 1024**2
            threads = cfg.get("governor_threads")
    return MemoryGovernor(override_mem_limit=mem_lim, override_threads=threads)


def _ensure_calibration(store: Any, cfg: dict[str, Any]) -> bool:
    if "calibration" in cfg:
        return False
    with suppress(Exception):
        cfg["calibration"] = asdict(store.governor.calibrate_hardware())
        return True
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
        self._lock = threading.RLock()
        self._sqlite_lock = self._lock if self.in_memory else threading.RLock()
        self._duckdb_lock = threading.RLock()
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
        return self._duckdb_con is None and self._sqlite_engine is None

    def acquire_lock(self, *, allow_reentrant: bool = True) -> None:
        acquire_project_lock(self, allow_reentrant=allow_reentrant)

    def clean_orphan_spills(self) -> None:
        clean_orphan_spills(self)

    def initialize_layout(self, project_name: str = "Untitled Project") -> None:
        had_lock = self._holds_lock
        if not self.in_memory:
            self.acquire_lock(allow_reentrant=True)
        try:
            if not self.in_memory:
                dirs = (self.sources_dir, self.cache_dir, self.temp_dir, self.pairs_dir)
                for d in (*dirs, self.models_dir, self.libraries_dir, self.exports_dir, self.logs_dir):
                    d.mkdir(parents=True, exist_ok=True)
                if not self._spills_cleaned:
                    self.clean_orphan_spills()
            run_migrations(self.get_sqlite_engine(), None if self.in_memory else self.sqlite_path)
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
            if self._sqlite_engine is None:
                self._sqlite_engine = create_sqlite_engine(self.sqlite_path)
                self._session_factory = create_session_factory(self._sqlite_engine)
            return self._sqlite_engine

    def _ensure_session_factory(self) -> sessionmaker[Session]:
        eng = self.get_sqlite_engine()
        with self._lock:
            if self._session_factory is None:
                self._session_factory = create_session_factory(eng)
            return self._session_factory

    @contextmanager
    def get_sqlite_session(self) -> Generator[Session, None, None]:
        factory = self._ensure_session_factory()
        with self._sqlite_lock if self.in_memory else nullcontext():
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
        factory = self._ensure_session_factory()
        with self._sqlite_lock:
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
                    with suppress(Exception):
                        register_sql_macros(con)
                    mounted = self.hydrate_views(con) if not self.in_memory else []
                except Exception:
                    with suppress(Exception):
                        con.close()
                    raise
                self._duckdb_con = con
                if not self.in_memory:
                    self._hydrated_views = set(mounted)
                return con

    def get_duckdb_cursor(self) -> duckdb.DuckDBPyConnection:
        con = self.get_duckdb_connection()
        with self._duckdb_lock:
            return con.cursor()

    def hydrate_views(self, con: duckdb.DuckDBPyConnection | None = None) -> list[str]:
        return hydrate_views(self, con)

    def write_parquet_atomic(self, query_sql: str, target_path: Path | str, *, con: duckdb.DuckDBPyConnection | None = None, mount_view_as: str | None = None) -> int:
        return write_parquet_atomic(self, query_sql, target_path, con=con, mount_view_as=mount_view_as)

    def get_active_or_latest_model(self, version: str | int | None = None) -> ModelVersion | None:
        with suppress(Exception), self.get_sqlite_session() as s:
            vs = str(version).strip() if version is not None else ""
            if vs and (mv := _find_model_by_version(s, vs)) is not None:
                return mv
            if (applied := s.scalar(select(ModelVersion).where(ModelVersion.applied.is_(True)))) is not None:
                return applied
            if not vs and (meta := s.get(Meta, 1)) is not None and isinstance(meta.draft_config_json, dict):
                cfg_av = str(meta.draft_config_json.get("active_model_version") or "").strip()
                if cfg_av and (mv_cfg := _find_model_by_version(s, cfg_av)) is not None:
                    return mv_cfg
            return s.scalar(select(ModelVersion).order_by(ModelVersion.created_at.desc()))
        return None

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
            if self._table_counts_cache.get(table_name) == rc:
                return
            with suppress(Exception):
                _save()
                self._table_counts_cache[table_name] = rc

    # ponytail: keep set_table_count alias until Wave 2 callers standardize on update_table_count
    set_table_count = update_table_count

    def clear_table_counts(self, *table_names: str) -> None:
        if not table_names:
            return

        @retriable_uow()
        def _clear() -> None:
            with self.get_sqlite_session() as s:
                if (meta := s.get(Meta, 1)) is not None and isinstance(meta.table_counts_json, dict):
                    counts = dict(meta.table_counts_json)
                    if any(k in counts for k in table_names):
                        for k in table_names:
                            counts.pop(k, None)
                        meta.table_counts_json = counts
                        meta.updated_at = _utc_now()
                        s.add(meta)

        with self._lock:
            had_cached = any(k in self._table_counts_cache for k in table_names)
            was_loaded = self._table_counts_loaded
            for k in table_names:
                self._table_counts_cache.pop(k, None)
            if had_cached or not was_loaded:
                with suppress(Exception):
                    _clear()

    def get_table_counts(self) -> dict[str, int]:
        with self._lock:
            if self._table_counts_loaded:
                return dict(self._table_counts_cache)
            loaded: dict[str, int] | None = None
            with suppress(Exception), self.get_sqlite_session() as s:
                m = s.get(Meta, 1)
                loaded = {k: int(v) for k, v in m.table_counts_json.items()} if m and isinstance(m.table_counts_json, dict) else {}
            if loaded is not None:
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

    def invalidate_normalization_artifacts(self, *, reason: str | None = None) -> dict[str, dict[str, Any]]:
        norm_names = {f"norm_{s['name']}" for s in (self.read_config().get("sources") or []) if isinstance(s, dict) and s.get("name")}
        if not self.in_memory and self.cache_dir.is_dir():
            for pq_f in self.cache_dir.glob("norm_*.parquet"):
                norm_names.add(pq_f.stem)
                with suppress(OSError):
                    pq_f.unlink(missing_ok=True)
        if self._duckdb_con is not None:
            with suppress(Exception), closing(self.get_duckdb_cursor()) as cur:
                rows = cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'main' AND starts_with(table_name, 'norm_')").fetchall()
                norm_names.update(str(r[0]) for r in rows)
                for nt in norm_names:
                    drop_rel(cur, nt)
                invalidate_tf_cache(cur, None if self.in_memory else self.cache_dir)
        elif not self.in_memory and self.cache_dir.is_dir():
            for tf_f in self.cache_dir.glob("tf_*.parquet"):
                with suppress(OSError):
                    tf_f.unlink(missing_ok=True)
        with self._lock:
            self._hydrated_views.difference_update(norm_names)
        if norm_names:
            self.clear_table_counts(*sorted(norm_names))
        with suppress(Exception), self.uow() as u:
            u.execute(delete(BlockingCache))
        return self.invalidate_downstream_stages("ingest", reason=reason or DEFAULT_STALE_REASONS["normalize"])

    def read_config(self) -> dict[str, Any]:
        @retriable_uow()
        def _load() -> dict[str, Any]:
            with self.get_sqlite_session() as s:
                return dict(m.draft_config_json) if (m := s.get(Meta, 1)) and isinstance(m.draft_config_json, dict) else {}

        with self._lock:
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
            self._config_cache = None
            _save()
            self._config_cache = copy.deepcopy(payload)

    def update_config[T](self, mutator: Callable[[dict[str, Any]], T]) -> T:
        with self._lock:
            cfg = self.read_config()
            result = mutator(cfg)
            self.write_config(cfg)
            return result

    def close(self) -> None:
        with self._lock, self._duckdb_lock, self._sqlite_lock:
            self._config_cache = None
            self._table_counts_cache.clear()
            self._table_counts_loaded = False
            self._hydrated_views.clear()
            if self._duckdb_con is not None:
                with suppress(Exception):
                    self._duckdb_con.close()
                self._duckdb_con = None
            if self._sqlite_engine is not None:
                with suppress(Exception):
                    self._sqlite_engine.dispose()
                self._sqlite_engine = None
                self._session_factory = None
            in_mem_dir = getattr(self, "_in_memory_base_dir", None)
            if hasattr(self, "_in_memory_base_dir"):
                delattr(self, "_in_memory_base_dir")
            if isinstance(in_mem_dir, Path):
                shutil.rmtree(in_mem_dir, ignore_errors=True)
            release_project_lock(self)
