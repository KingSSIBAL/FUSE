"""Source path validation, identifier resolution, view registration, and cache invalidation."""

from __future__ import annotations

import contextlib
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import duckdb

from fused_engine import sqlutil as su
from fused_engine.errors import FuseProblemError
from fused_engine.ingest.formats import (
    _LEGACY_XLS_MSG,
    ALLOWED_EXTENSIONS,
    OLE2_MAGIC,
    CorruptedFileError,
    EmptyFileError,
    LegacyExcelFormatError,
    _prob,
)
from fused_engine.profile import invalidate_profile_cache
from fused_engine.sqlutil import build_source_view_select_sql as build_source_view_select_sql

_WIN_DEV_RE = su.WIN_RESERVED_DEVICE_RE


def _check_local_file_lexical(s: str, label: str) -> Path:
    if not s or not (stripped := s.strip()):
        _prob(
            "INVALID_FILE_PATH",
            f"{label} path cannot be empty.",
            f"Provide an absolute or relative path to a valid {label.lower()}.",
        )
    if "\0" in s:
        _prob(
            "PATH_TRAVERSAL_DETECTED",
            f"{label} path contains invalid null bytes.",
            "Provide a clean filesystem path without null bytes.",
        )
    if su.is_unc_or_device_path(stripped):
        _prob(
            "INVALID_FILE_PATH",
            f"{label} path cannot use UNC or Windows device prefixes: {s}",
            f"Provide a local filesystem path to a valid {label.lower()}.",
        )
    raw_p = Path(stripped)
    if su.is_reserved_windows_device_name(raw_p.name):
        _prob(
            "INVALID_FILE_PATH",
            f"Reserved Windows device name is not allowed: {s}",
            "Provide a regular file path without reserved Windows device names.",
        )
    return raw_p


def validate_local_file_path(file_path: str | Path, *, label: str = "Source file") -> Path:
    s = str(file_path)
    raw_p = _check_local_file_lexical(s, label)
    try:
        path = raw_p.expanduser().resolve()
        if su.is_unc_or_device_path(path):
            _prob(
                "INVALID_FILE_PATH",
                f"{label} path must reside on a local filesystem: {s}",
                f"Provide a local filesystem path to a valid {label.lower()}.",
            )
        path_exists = path.exists()
        path_is_file = path_exists and path.is_file()
    except (ValueError, OSError) as exc:
        _prob("INVALID_FILE_PATH", f"Invalid file path: {s}", "Provide a valid, accessible filesystem path.", exc)
    if su.is_reserved_windows_device_name(path.name):
        _prob(
            "INVALID_FILE_PATH",
            f"Reserved Windows device name is not allowed: {s}",
            "Provide a regular file path without reserved Windows device names.",
        )
    if not path_exists:
        _prob(
            "FILE_NOT_FOUND",
            f"{label} not found: {s}",
            f"Verify that the {label.lower()} path exists and is accessible.",
        )
    if not path_is_file:
        _prob(
            "INVALID_FILE_TYPE",
            f"{label} path is a directory or special file: {s}",
            f"Provide a path to a regular {label.lower()}.",
        )
    return path


def _validate_source_file(file_path_str: str) -> Path:
    path = validate_local_file_path(file_path_str)
    if path.stat().st_size == 0:
        raise EmptyFileError(f"Source file is empty: {path.name}")
    if (ext := path.suffix.lower()) == ".xls":
        raise LegacyExcelFormatError(_LEGACY_XLS_MSG)
    with contextlib.suppress(OSError), path.open("rb") as f:
        if f.read(8) == OLE2_MAGIC:
            raise LegacyExcelFormatError(_LEGACY_XLS_MSG)
    if ext not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        _prob(
            "UNSUPPORTED_FORMAT",
            f"Unsupported file format '{ext}'. Allowed formats: {allowed}",
            f"Provide a supported file format ({allowed}).",
        )
    return path


def _resolve_ingest_source_path(source_name: str, file_path: Path | str) -> Path:
    if not su.SAFE_IDENTIFIER_REGEX.match(source_name):
        raise ValueError(f"Invalid source name: {source_name}")
    raw_s = str(file_path).strip()
    if su.is_unc_or_device_path(raw_s):
        raise ValueError(f"Source file path cannot use UNC or Windows device prefixes: {raw_s}")
    src_path = Path(raw_s).expanduser().resolve()
    if su.is_unc_or_device_path(src_path):
        raise ValueError(f"Source file path must reside on a local filesystem: {raw_s}")
    if not src_path.is_file():
        raise FileNotFoundError(f"Source file not found: {src_path}")
    return src_path


def _to_project_rel_posix(store: Any, path: Path) -> str:
    if not getattr(store, "in_memory", True):
        try:
            return path.resolve().relative_to(store.project_dir.resolve()).as_posix()
        except ValueError:
            pass
    return str(path).replace("\\", "/")


def get_effective_sources_dir(store: Any) -> Path:
    d = (
        Path(tempfile.gettempdir()) / "fused_in_memory" / "sources"
        if store.in_memory or str(store.sources_dir) == ":memory:"
        else Path(store.sources_dir)
    )
    d.mkdir(parents=True, exist_ok=True)
    return d


def sync_unique_id_column_name(cfg: dict[str, Any], sources: Sequence[Any]) -> None:
    uids = {str(u).strip() for s in sources if isinstance(s, dict) and (u := s.get("unique_id_col")) and str(u).strip()}
    if len(uids) == 1:
        cfg["unique_id_column_name"] = next(iter(uids))
    else:
        cfg.pop("unique_id_column_name", None)


def _single_disk_source(store: Any, *, include_profile_cache: bool) -> str | None:
    pdir = Path(store.project_dir)
    scans = (
        ((pdir / "cache", "profile_*.parquet", "profile_"), (pdir / "sources", "*.parquet", ""))
        if include_profile_cache
        else ((pdir / "sources", "*.parquet", ""),)
    )
    for d, pat, pfx in scans:
        if d.is_dir():
            matches = [
                s
                for f in sorted(d.glob(pat))
                if f.is_file()
                and su.is_valid_parquet(f)
                and su.SAFE_IDENTIFIER_REGEX.match(s := f.stem.removeprefix(pfx))
                and s != "default"
            ]
            if len(matches) == 1:
                return matches[0]
    return None


def resolve_target_source(
    store: Any, source_name: str, *, cfg: Mapping[str, Any | None] | None = None, include_profile_cache: bool = False
) -> str:
    if source_name != "default":
        return source_name
    eff_cfg = cfg if cfg is not None else (store.read_config() if hasattr(store, "read_config") else {})
    raw_sources = (eff_cfg.get("sources") or []) if isinstance(eff_cfg, Mapping) else []
    named = [
        str(s["name"])
        for s in raw_sources
        if isinstance(s, Mapping) and isinstance(s.get("name"), str) and s["name"].strip()
    ]
    if len(named) == 1:
        return named[0]
    if len(named) > 1 or getattr(store, "in_memory", True):
        return source_name
    with contextlib.suppress(Exception), contextlib.closing(store.get_duckdb_cursor()) as cur:
        if su.table_exists(cur, "src_default") or (include_profile_cache and su.table_exists(cur, "profile_default")):
            return source_name
    return _single_disk_source(store, include_profile_cache=include_profile_cache) or source_name


def resolve_unique_id_col(uid: str | None, cols: list[str]) -> str:
    if uid and uid not in ("__row", "id") and uid not in cols:
        raise ValueError(f"Configured unique_id_col '{uid}' missing from {cols}")
    return uid if uid and uid != "__row" and uid in cols else "__row"


def validate_unique_id_column(cur: Any, relation_sql: str, uid_col: str) -> None:
    if not uid_col or uid_col == "__row":
        return
    q_col = su.escape_identifier(uid_col)
    row = cur.execute(f"SELECT COUNT(*), COUNT({q_col}), COUNT(DISTINCT {q_col}) FROM {relation_sql}").fetchone()  # noqa: S608
    tot, nn, dist = (int(row[0] or 0), int(row[1] or 0), int(row[2] or 0)) if row else (0, 0, 0)
    if nn < tot or dist < nn:
        raise FuseProblemError(
            status_code=422,
            detail=f"Column '{uid_col}' cannot be used as unique_id_col ({tot - nn} NULL and {nn - dist} duplicate values across {tot} rows).",
            code="DUPLICATE_UNIQUE_ID",
            remediation="Select '__row' (auto-generated row number) or choose a column with unique, non-null values.",
        )


def _describe_source_select(
    store: Any, cur: Any, source_name: str, p_path: Path
) -> tuple[str, dict[str, str], dict[str, str]]:
    try:
        existing_cols = cur.read_parquet(str(p_path)).columns
        if not [c for c in existing_cols if c != "__row"]:
            raise ValueError(f"Cannot build view 'src_{source_name}': no columns (C-07).")
        raw_s = store.read_config().get("sources", []) if hasattr(store, "read_config") else []
        cfg_s = [s for s in raw_s if isinstance(s, dict)] if isinstance(raw_s, list) else []
        col_map = su.resolve_source_column_mapping(cfg_s, source_name, existing_cols)
        select_sql = build_source_view_select_sql(p_path, existing_cols, col_map)
        schema = {str(r[0]): str(r[1]) for r in cur.execute(f"DESCRIBE {select_sql}").fetchall()}
        return select_sql, col_map, schema
    except duckdb.InterruptException:
        raise
    except duckdb.Error as e:
        raise CorruptedFileError(f"Failed to register view 'src_{source_name}': {e}") from e


def _resolve_truth_col(truth_col: str | None, col_map: dict[str, str], columns: list[str]) -> str | None:
    if not truth_col:
        return None
    tc = str(truth_col)
    if tc != "__none__":
        tc = col_map.get(tc, tc)
        if tc not in columns:
            raise ValueError(f"Configured truth_col '{tc}' missing from {columns}")
    return tc


def invalidate_source_caches(store: Any, cur: Any, source_name: str) -> None:
    raw = r if isinstance(r := getattr(cur, "_raw", None), duckdb.DuckDBPyConnection) else cur
    invalidate_profile_cache(raw, source_name, project_store=store)
    invalidate_profile_cache(raw, f"src_{source_name}", project_store=store)
    norm_name = f"norm_{source_name}"
    su.drop_rel(raw, norm_name)
    c_dir = Path(store.cache_dir) if not getattr(store, "in_memory", True) and hasattr(store, "cache_dir") else None
    su.invalidate_tf_cache(raw, c_dir)
    if c_dir is not None:
        with contextlib.suppress(OSError, TypeError):
            (c_dir / f"{norm_name}.parquet").unlink(missing_ok=True)
    stale_views = (norm_name, f"profile_{source_name}", f"profile_src_{source_name}")
    if isinstance(hv := getattr(store, "_hydrated_views", None), set):
        lock = getattr(store, "_lock", None)
        with lock if lock is not None else contextlib.nullcontext():
            hv.difference_update(stale_views)
    if callable(clear_counts := getattr(store, "clear_table_counts", None)):
        clear_counts(*stale_views)


_invalidate_source_caches = invalidate_source_caches


def register_source_view(
    store: Any,
    source_name: str,
    parquet_path: Path | str,
    unique_id_col: str | None = None,
    *,
    con: Any = None,
    invalidate_caches: bool = True,
) -> str:
    if not su.SAFE_IDENTIFIER_REGEX.match(source_name):
        raise ValueError(f"Invalid source identifier: '{source_name}'")
    cur, owns, p_path, view_name = (
        (con, False, Path(parquet_path), f"src_{source_name}")
        if con is not None
        else (store.get_duckdb_cursor(), True, Path(parquet_path), f"src_{source_name}")
    )
    try:
        select_sql, _, schema = _describe_source_select(store, cur, source_name, p_path)
        resolve_unique_id_col(unique_id_col, list(schema))
        cur.execute(f'CREATE OR REPLACE VIEW "{view_name}" AS {select_sql};')
        cur.execute(f'SELECT 1 FROM "{view_name}" LIMIT 0').fetchone()  # noqa: S608
        if invalidate_caches:
            invalidate_source_caches(store, cur, source_name)
        return view_name
    except duckdb.InterruptException:
        raise
    except duckdb.Error as e:
        raise CorruptedFileError(f"Failed to register view '{view_name}': {e}") from e
    finally:
        if owns:
            cur.close()
