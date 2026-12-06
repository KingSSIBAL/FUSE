"""DuckDB runtime helpers: platform extension discovery, governor limits, spill cleanup, and view hydration."""

from __future__ import annotations

import hashlib
import logging
import os
import platform
import shutil
import sqlite3
import sys
import tempfile
import uuid
from contextlib import closing, nullcontext, suppress
from pathlib import Path, PureWindowsPath
from typing import Any

import duckdb

from fused_engine.errors import FuseProblemError
from fused_engine.governor import MIN_DUCKDB_MEMORY_BYTES
from fused_engine.sqlutil import (
    copy_parquet_atomic,
    drop_rel,
    escape_identifier,
    format_mapped_select_cols,
    is_valid_parquet,
    project_select_sql,
    resolve_resources_dir,
    resolve_source_column_mapping,
    sql_str,
    table_exists,
)
from fused_engine.storage.models import canonical_model_version_id, version_variants

logger = logging.getLogger(__name__)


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


_RESUMABLE_JOB_STATUSES = ("running", "queued", "pending", "interrupted", "failed", "cancelled")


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
        preserve = _protected_temp_paths(store)
        cleaned = _sweep_spill_dir(store.temp_dir, preserve=preserve)
        fb = Path(tempfile.gettempdir()) / "fused_temp" / hash16(str(store.project_dir.resolve()))
        if fb.resolve() != store.temp_dir.resolve():
            _sweep_spill_dir(fb, preserve=preserve)
        _unlink_invalid_parquets(store.project_dir.glob("*.parquet"))
        for d in (store.sources_dir, store.cache_dir, store.pairs_dir, store.exports_dir, store.project_dir / "review"):
            if d.is_dir():
                _unlink_invalid_parquets(d.rglob("*.parquet"))
        store._spills_cleaned = store._spills_cleaned or cleaned


def _find_bundled_extension_dir() -> Path | None:
    ver_dir = f"v{duckdb.__version__}"
    plat_dir = duckdb_platform_dir()
    app_dir = _fused_appdir()
    if app_dir is not None:
        p = app_dir / "resources" / "duckdb_extensions" / ver_dir / plat_dir
        return p if p.is_dir() and any(p.glob("*.duckdb_extension")) else None
    cands: list[Path] = []
    try:
        r = resolve_resources_dir()
        cands.extend((r / "duckdb_extensions" / ver_dir / plat_dir, r / "duckdb_extensions", r / "extensions"))
    except (OSError, RuntimeError) as exc:
        logger.debug("Resource directory lookup failed during extension discovery: %s", exc)
    h4 = Path(__file__).resolve().parents[4] / "resources"
    cands.extend((h4 / "duckdb_extensions" / ver_dir / plat_dir, h4 / "duckdb_extensions", h4 / "extensions"))
    cands.append(Path(__file__).resolve().parent.parent / "resources" / "extensions")
    return next((c for c in cands if c.is_dir() and any(c.glob("*.duckdb_extension"))), None)


def _ext_err(code: str, detail: str, rem: str) -> FuseProblemError:
    return FuseProblemError(status_code=500, detail=detail, code=code, remediation=rem)


def load_bundled_extensions(con: duckdb.DuckDBPyConnection) -> None:
    app_dir = _fused_appdir()
    ext_dir = _find_bundled_extension_dir()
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
    v = (
        s[1:]
        if s.startswith("v") and s[1:].isascii() and s[1:].isdigit()
        else (r if "_v" in s and (r := s.rsplit("_v", 1)[1]).isascii() and r.isdigit() else "")
    )
    return (1, int(v), s) if v else (0, 0, s)


def _valid_pqs(d: Path) -> list[Path]:
    return [p for p in d.glob("*.parquet") if p.is_file() and is_valid_parquet(p)]


def _mount_view(con: duckdb.DuckDBPyConnection, name: str, select_sql: str, mounted: list[str] | None = None) -> None:
    with suppress(duckdb.CatalogException):
        con.execute(f"DROP TABLE IF EXISTS {escape_identifier(name)}")
    con.execute(f"CREATE OR REPLACE VIEW {escape_identifier(name)} AS {select_sql}")
    if mounted is not None and name not in mounted:
        mounted.append(name)


def _try_mount_view(
    con: duckdb.DuckDBPyConnection, name: str, select_sql: str, artifact: Path, mounted: list[str]
) -> bool:
    try:
        _mount_view(con, name, select_sql, mounted)
        return True
    except duckdb.ConnectionException:
        raise
    except Exception as exc:
        logger.warning(
            "Failed to hydrate view %s from %s: %s",
            name,
            artifact,
            exc,
            extra={"structured_data": {"view": name, "artifact": str(artifact)}},
        )
        return False


def _sync_active_view(
    con: duckdb.DuckDBPyConnection, name: str, chosen_sql: str | None, artifact: Path, mounted: list[str]
) -> None:
    if chosen_sql:
        _try_mount_view(con, name, chosen_sql, artifact, mounted)
        return
    try:
        drop_rel(con, name)
    except duckdb.ConnectionException:
        raise
    except Exception as exc:
        logger.warning(
            "Failed to drop stale %s view in %s: %s",
            name,
            artifact,
            exc,
            extra={"structured_data": {"view": name, "artifact": str(artifact)}},
        )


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
                _mount_view(
                    tc,
                    vn,
                    f"SELECT file_row_number + 1 AS __row, {sel} FROM read_parquet({sql_str(rpq)}, file_row_number=true)",  # noqa: S608
                    mounted,
                )
            else:
                # shortcut: uningested raw Parquets with a user file_row_number column lack persisted __row, re-ingest via IngestPipeline to persist __row.
                sel = ", ".join(format_mapped_select_cols(cols, cmap)) if cols else "*"
                ord_sql = f"ORDER BY {', '.join(escape_identifier(c) for c in cols)}" if cols else ""
                row_expr = "" if "__row" in cols else f"row_number() OVER ({ord_sql}) AS __row, "
                _mount_view(tc, vn, f"SELECT {row_expr}{sel} FROM read_parquet({sql_str(rpq)})", mounted)  # noqa: S608
        except duckdb.ConnectionException:
            raise
        except Exception as exc:
            logger.warning(
                "Failed to hydrate source view %s from %s: %s",
                vn,
                rpq,
                exc,
                extra={"structured_data": {"view": vn, "artifact": str(rpq)}},
            )


def _active_ver(cfg: dict[str, Any]) -> str:
    raw_av = str(cfg.get("active_model_version") or "").strip()
    return canonical_model_version_id(raw_av) if raw_av else ""


def _bind_ver(by_ver: dict[str, str], prefix: str, d: str, sql: str) -> None:
    if d.isascii() and d.isdigit():
        by_ver.setdefault(f"{prefix}v{int(d)}", sql)
        by_ver.setdefault(f"{prefix}v{int(d):04d}", sql)


def _hydrate_cache(
    tc: duckdb.DuckDBPyConnection, cdir: Path, cfg: dict[str, Any], mounted: list[str], store: Any
) -> None:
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
    if isinstance(ah, str) and (clean := ah.strip()):
        asc = pdir / clean / "scored"
        return [asc] if asc.is_dir() else []
    return [
        b
        for b in (pdir / "scored", *(s / "scored" for s in pdir.iterdir() if s.is_dir() and s.name != "scored"))
        if b.is_dir()
    ]


def _pool_bases(pdir: Path, ah: Any) -> list[Path]:
    if isinstance(ah, str) and (clean := ah.strip()):
        ap = pdir / clean / "pool"
        return [ap] if ap.is_dir() else []
    return [
        b
        for b in (pdir / "pool", *(s / "pool" for s in sorted(pdir.iterdir()) if s.is_dir() and s.name != "pool"))
        if b.is_dir()
    ]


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
    if (
        getattr(store, "in_memory", True)
        or not hasattr(store, "project_dir")
        or not (pdir := store.project_dir / "pairs").is_dir()
    ):
        return []
    ah = store.read_config().get("active_blocking_hash")
    found_pairs = [
        (b, f)
        for b in _scored_bases(pdir, ah)
        for f in sorted(b.glob("**/*.parquet"))
        if f.is_file() and is_valid_parquet(f)
    ]
    if not found_pairs:
        return []
    if not model_version:
        return _latest_scored_dir_files(found_pairs)
    forms = scored_version_tags(model_version)
    tags = set(forms) | {f"scored_{f}" for f in forms}
    scoped = [
        (b, f)
        for b, f in found_pairs
        if any(t in f.relative_to(b).parts or f.stem == t or f.stem.endswith(f"_{t}") for t in tags)
    ]
    return (
        _latest_scored_dir_files(scoped) if scoped else (_latest_scored_dir_files(found_pairs) if fallback_any else [])
    )


def find_pool_parquets(store: Any, model_version: str | None = None, *, fallback_any: bool = True) -> list[Path]:
    if (
        getattr(store, "in_memory", True)
        or not hasattr(store, "project_dir")
        or not (pdir := store.project_dir / "pairs").is_dir()
    ):
        return []
    ah = store.read_config().get("active_blocking_hash")
    found = [
        f for b in _pool_bases(pdir, ah) for f in sorted(b.glob("**/*.parquet")) if f.is_file() and is_valid_parquet(f)
    ]
    if not found:
        return []
    if not model_version:
        return [max(found, key=lambda f: (_ver_key(f), str(f)))]
    forms = set(scored_version_tags(model_version))
    stems = forms | {f"review_pool_{v}" for v in forms} | {f"pool_{v}" for v in forms}
    scoped = [f for f in found if f.stem in stems or any(p in forms for p in f.parent.parts)]
    return scoped if scoped else ([max(found, key=lambda f: (_ver_key(f), str(f)))] if fallback_any else [])


def _is_duckdb_view(con: Any, name: str) -> bool:
    row = con.execute(
        "SELECT 1 FROM duckdb_views() WHERE schema_name = 'main' AND view_name = ? LIMIT 1", [name]
    ).fetchone()
    return row is not None


def _allow_duckdb_scored_fallback(con: Any, store: Any, table_name: str) -> bool:
    if getattr(store, "in_memory", True):
        return True
    ah = str((store.read_config() or {}).get("active_blocking_hash") or "").strip()
    if not ah:
        return True
    # Only reject stale Parquet-backed views when active_blocking_hash has no Parquets; keep direct base tables.
    return not _is_duckdb_view(con, table_name)


def _parquet_list_sql(paths: list[Path]) -> str:
    return f"read_parquet([{', '.join(sql_str(p.resolve()) for p in paths)}], union_by_name=true)"


def _find_model_scoped_source_for_con(
    con: Any, store: Any, model_version: str, *, fallback_any: bool, include_pool: bool
) -> tuple[bool, str | None]:
    forms = scored_version_tags(model_version)
    if hit := next(
        (
            c
            for c in dict.fromkeys([*(f"scored_{f}" for f in forms), *forms])
            if table_exists(con, c) and _allow_duckdb_scored_fallback(con, store, c)
        ),
        None,
    ):
        return True, escape_identifier(hit)
    if include_pool and (pool_files := find_pool_parquets(store, model_version, fallback_any=fallback_any)):
        return True, _parquet_list_sql(pool_files)
    has_other = bool(find_scored_parquets(store, None, fallback_any=True)) or bool(
        con.execute(
            "SELECT 1 FROM information_schema.tables WHERE table_schema = 'main' AND regexp_matches(table_name, '^scored_v[0-9]+$') LIMIT 1"
        ).fetchone()
    )
    if not fallback_any and has_other:
        return True, None
    return False, None


def find_scored_source_for_con(
    con: Any, store: Any, model_version: str | None = None, *, fallback_any: bool = True, include_pool: bool = False
) -> str | None:
    if target_files := find_scored_parquets(store, model_version, fallback_any=fallback_any):
        return _parquet_list_sql(target_files)
    if model_version:
        handled, scoped = _find_model_scoped_source_for_con(
            con, store, model_version, fallback_any=fallback_any, include_pool=include_pool
        )
        if handled:
            return scoped
    if table_exists(con, "scored_pairs") and _allow_duckdb_scored_fallback(con, store, "scored_pairs"):
        return '"scored_pairs"'
    if include_pool:
        if pool_files := find_pool_parquets(store, model_version, fallback_any=fallback_any):
            return _parquet_list_sql(pool_files)
        if (
            fallback_any
            and table_exists(con, "review_pool")
            and _allow_duckdb_scored_fallback(con, store, "review_pool")
        ):
            return '"review_pool"'
    return None


def _drop_stale_scored_views(tc: duckdb.DuckDBPyConnection, keep_views: set[str], pdir: Path) -> set[str]:
    rows = tc.execute(
        "SELECT view_name FROM duckdb_views() WHERE schema_name = 'main' AND regexp_matches(view_name, '^scored_v[0-9]+$')"
    ).fetchall()
    dropped: set[str] = set()
    for (vname,) in rows:
        vn = str(vname)
        if vn not in keep_views:
            _sync_active_view(tc, vn, None, pdir, [])
            dropped.add(vn)
    return dropped


def _mount_scored_version_dirs(
    tc: duckdb.DuckDBPyConnection, pdir: Path, cfg: dict[str, Any], mounted: list[str]
) -> tuple[str | None, set[str]]:
    sdirs = (
        [p for b in _scored_bases(pdir, cfg.get("active_blocking_hash")) for p in b.iterdir() if p.is_dir()]
        if pdir.is_dir()
        else []
    )
    by_ver: dict[str, str] = {}
    mounted_vers: set[str] = set()
    last_ss, has_v, av = "", False, _active_ver(cfg)
    for vd in sorted(sdirs, key=_ver_key):
        vname = f"scored_{vd.name}"
        if (vf := sorted(_valid_pqs(vd))) and _try_mount_view(
            tc,
            vname,
            sql := f"SELECT * FROM read_parquet([{', '.join(sql_str(p.resolve()) for p in vf)}], union_by_name=true)",  # noqa: S608
            vd,
            mounted,
        ):
            mounted_vers.add(vname)
            by_ver[vd.name] = by_ver[canonical_model_version_id(vd.name)] = last_ss = sql
            if (d := vd.name.removeprefix("v")).isascii() and d.isdigit():
                has_v = True
                _bind_ver(by_ver, "", d, sql)
    chosen = by_ver.get(av) if av else None
    if not chosen and (not av or not has_v):
        chosen = last_ss
    return chosen or None, mounted_vers


def _hydrate_pairs(
    tc: duckdb.DuckDBPyConnection, pdir: Path, cfg: dict[str, Any], mounted: list[str], store: Any
) -> None:
    chosen, mounted_vers = _mount_scored_version_dirs(tc, pdir, cfg, mounted)
    _drop_stale_scored_views(tc, mounted_vers, pdir)
    store.clear_table_counts("scored_pairs")
    _sync_active_view(tc, "scored_pairs", chosen, pdir, mounted)


def sync_scored_views_for_blocking_hash(store: Any) -> None:
    if getattr(store, "in_memory", True) or getattr(store, "_duckdb_con", None) is None:
        return
    pdir, cfg, mounted = store.pairs_dir, _read_hydration_config(store), list[str]()
    with closing(store.get_duckdb_cursor()) as tc:
        chosen, mounted_vers = _mount_scored_version_dirs(tc, pdir, cfg, mounted)
        dropped = _drop_stale_scored_views(tc, mounted_vers, pdir)
        if chosen:
            _sync_active_view(tc, "scored_pairs", chosen, pdir, mounted)
        elif _is_duckdb_view(tc, "scored_pairs"):
            _sync_active_view(tc, "scored_pairs", None, pdir, mounted)
            dropped.add("scored_pairs")
    store.clear_table_counts("scored_pairs")
    if isinstance(views := getattr(store, "_hydrated_views", None), set):
        with getattr(store, "_lock", nullcontext()):
            views.difference_update(dropped)
            views.update(mounted)


def _read_hydration_config(store: Any) -> dict[str, Any]:
    if (
        getattr(store, "_config_cache", None) is None
        and not getattr(store, "in_memory", False)
        and not store.sqlite_path.is_file()
    ):
        return {}
    try:
        return dict(store.read_config() or {})
    except Exception as exc:
        logger.warning(
            "Failed to read project config from %s during view hydration: %s",
            store.sqlite_path,
            exc,
            extra={"structured_data": {"artifact": str(store.sqlite_path)}},
        )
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
