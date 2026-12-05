"""Projects, datasets, tables, grid query, and read-only SQL router."""

from __future__ import annotations

import contextlib
import json
import logging
import ntpath
import os
import re
import shutil
import sqlite3
import tempfile
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select, text
from sqlglot import exp

from fused_engine.api.deps import (
    count_decided_labels,
    find_pool_parquets,
    find_scored_parquets,
    get_current_store,
    get_optional_store,
    mark_seed_dependents_stale,
    parse_blocking_rules,
    parse_config_models,
    prob,
    require_col,
    require_ident,
    set_active_store,
    verify_token,
)
from fused_engine.api.responses import CustomORJSONResponse
from fused_engine.cache import cache, invalidate_cache_sync
from fused_engine.errors import FuseProblemError
from fused_engine.jobs.manager import job_manager
from fused_engine.presets import _BUNDLED_DATASETS, _PRESET_CONFIGS
from fused_engine.schemas import (
    BenchmarkDatasetInfo,
    ColumnSchema,
    ComparisonConfig,
    GridQueryRequest,
    LoadDatasetRequest,
    LoadDatasetResponse,
    MacroDefinition,
    ProjectCloseResponse,
    ProjectCreateRequest,
    ProjectOpenRequest,
    ProjectSettings,
    ProjectStagesResponse,
    QueryExecuteRequest,
    QueryExecuteResponse,
    StageStatusEntry,
    SynonymEntry,
    TablePreviewResponse,
    TableSchemaResponse,
    TableSummary,
)
from fused_engine.schemas.ingest_projects import ProjectConfigDetailResponse, ProjectDetailSummary, ProjectStatusDetailResponse, SourceCatalogEntry
from fused_engine.sqlutil import (
    ReadOnlySQLViolationError,
    count_table_rows,
    escape_identifier,
    explain_prefix,
    fetch_arrow_page,
    is_explain_analyze,
    is_valid_parquet,
    normalize_link_mode,
    replace_atomic,
    resolve_project_seed,
    resolve_resources_dir,
    sql_str,
    validate_read_only_sql,
)
from fused_engine.storage.models import Job, Meta, ModelVersion
from fused_engine.storage.store import ProjectLockError, ProjectStore, StageName, StalenessGraph, _read_yaml_dict, hash16, is_path_locked_in_process

if TYPE_CHECKING:
    from collections.abc import Mapping, MutableMapping

    from fused_engine.ingest import IngestPipeline

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Projects"], dependencies=[Depends(verify_token)])
SORTED_OFFSET_CAP = 10_000
VALID_LINK_MODES = frozenset({"dedupe", "dedupe_only", "link", "link_only", "link_and_dedupe", "link_dedupe"})
_RECENT_LOCK = threading.Lock()
_PROJECT_LIFECYCLE_LOCK = threading.RLock()
_DATASET_FILES: dict[str, list[tuple[str, str]]] = {
    "fake_1000": [("fake_1000", "fake_1000.parquet")],
    "historical_50k": [("historical_50k", "historical_50k.parquet")],
    "febrl3": [("febrl3", "febrl3.parquet")],
    "febrl4": [("febrl4a", "febrl4a.parquet"), ("febrl4b", "febrl4b.parquet")],
    "transactions_origin_destination": [("transactions_origin", "transactions_origin.parquet"), ("transactions_destination", "transactions_destination.parquet")],
}


def _fuse_data_dir() -> Path:
    if data_env := os.environ.get("FUSED_DATA_DIR", "").strip():
        return Path(data_env)
    if pt := os.environ.get("PYTEST_CURRENT_TEST", "").strip():
        return Path(tempfile.gettempdir()) / "fuse_test_data" / hash16(f"{os.getpid()}:{pt.split(' (')[0]}")
    return Path(os.environ.get("APPDATA") or Path.home()) / "FUSE"


def _preset_base_dir() -> Path:
    if data_env := os.environ.get("FUSED_DATA_DIR", "").strip():
        return Path(data_env) / "presets"
    if "PYTEST_CURRENT_TEST" in os.environ:
        return Path(tempfile.gettempdir()) / "fuse_presets"
    return Path(os.environ.get("APPDATA") or Path.home()) / "FUSE" / "presets"


_WIN_DRIVE_ROOTS: tuple[str, ...] = tuple(f"{c}:\\" for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def _is_parquet_file(p: Path) -> bool:
    return p.is_file() and is_valid_parquet(p)


def _resolve_local_abs_path(stripped: str) -> Path:
    resolved_abs = os.path.normpath(os.path.realpath(stripped))
    if os.name == "nt":
        if resolved_abs.startswith("\\\\") or resolved_abs[:3].upper() not in _WIN_DRIVE_ROOTS:
            raise ValueError("Absolute project paths must reside on a local drive root.")
    elif not resolved_abs.startswith(os.sep):
        raise ValueError("Absolute project paths must reside under the local filesystem root.")
    return Path(resolved_abs)


def _resolve_project_path(raw_path: str) -> Path:
    if "\0" in raw_path or len(raw_path) > 4096:
        raise prob(status.HTTP_400_BAD_REQUEST, "INVALID_PROJECT_PATH", "Project path contains invalid characters or exceeds maximum length.", "Provide a valid filesystem path without null bytes.")
    stripped = raw_path.strip()
    if stripped.startswith("\\\\"):
        raise ValueError("UNC and Windows device paths are not permitted for project directories.")
    p = Path(stripped)
    if p.is_absolute() or (os.name == "nt" and ntpath.isabs(stripped)):
        return _resolve_local_abs_path(stripped)
    if p.drive or ntpath.splitdrive(stripped)[0]:
        raise ValueError("Relative project paths must not specify a drive letter.")
    base = _fuse_data_dir()
    projects_root = os.path.normpath(os.path.realpath(base / "projects"))
    rel_base = base if (p.parts and p.parts[0].lower() == "projects") else base / "projects"
    resolved_path = os.path.normpath(os.path.realpath(rel_base / p))
    root_prefix = projects_root if projects_root.endswith(os.sep) else projects_root + os.sep
    if not resolved_path.startswith(root_prefix) and os.path.normcase(resolved_path).startswith(os.path.normcase(root_prefix)):
        resolved_path = projects_root + resolved_path[len(projects_root) :]
    if not resolved_path.startswith(root_prefix):
        raise ValueError("Relative project paths must remain inside the managed projects directory.")
    return Path(resolved_path)


def _write_recent_paths(reg_path: Path, paths: list[str]) -> None:
    with contextlib.suppress(OSError):
        reg_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = reg_path.with_suffix(f".json.{uuid.uuid4().hex[:8]}.tmp")
        try:
            tmp.write_text(json.dumps(paths, indent=2), encoding="utf-8")
            replace_atomic(tmp, reg_path)
        finally:
            tmp.unlink(missing_ok=True)


def _read_recent_paths() -> list[Path]:
    reg = _fuse_data_dir() / "recent_projects.json"
    with _RECENT_LOCK:
        if not reg.is_file():
            return []
        raw_list: list[Any] = []
        with contextlib.suppress(OSError, ValueError):
            if isinstance(parsed := json.loads(reg.read_text(encoding="utf-8")), list):
                raw_list = parsed
        valid, seen, dirty = list[Path](), set[str](), False
        for item in raw_list:
            raw_s = item.get("path") if isinstance(item, dict) else (item if isinstance(item, str) else None)
            if not isinstance(raw_s, str) or not raw_s.strip():
                dirty = True
                continue
            p = Path(raw_s).resolve()
            key = os.path.normcase(str(p))
            if key in seen or not p.is_dir() or not (p / "project.sqlite").is_file():
                dirty = True
                continue
            seen.add(key)
            valid.append(p)
        if dirty:
            _write_recent_paths(reg, [str(p) for p in valid])
        return valid


def _record_recent_project(store: ProjectStore) -> None:
    if store.in_memory:
        return
    reg = _fuse_data_dir() / "recent_projects.json"
    cur_str = str(store.project_dir.resolve())
    cur_key = os.path.normcase(cur_str)
    with _RECENT_LOCK:
        existing: list[str] = []
        if reg.is_file():
            with contextlib.suppress(OSError, ValueError):
                if isinstance(parsed := json.loads(reg.read_text(encoding="utf-8")), list):
                    existing = [s for x in parsed if isinstance(s := (x.get("path") if isinstance(x, dict) else x), str) and s.strip()]
        merged = [cur_str, *(p for p in existing if os.path.normcase(str(Path(p).resolve())) != cur_key and (Path(p) / "project.sqlite").is_file())][:50]
        _write_recent_paths(reg, merged)


def _fmt_iso(val: Any) -> str | None:
    if isinstance(val, datetime):
        return (val.astimezone(UTC) if val.tzinfo else val.replace(tzinfo=UTC)).isoformat()
    return str(val) if isinstance(val, str) and val.strip() else None


def _parse_json_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        with contextlib.suppress(ValueError):
            if isinstance(parsed := json.loads(raw), dict):
                return parsed
    return {}


def _sum_source_rows(cfg_sources: list[dict[str, Any]], table_counts: Mapping[str, Any], proj_dir: Path | None) -> int:
    if any(isinstance(s.get("row_count"), int) for s in cfg_sources):
        return sum(int(s["row_count"]) for s in cfg_sources if isinstance(s.get("row_count"), int) and int(s["row_count"]) >= 0)
    src_names = [str(s["name"]) for s in cfg_sources if s.get("name")]
    if src_names and table_counts:
        vals = [int(v) for n in src_names if isinstance(v := (table_counts.get(n) if n in table_counts else table_counts.get(f"src_{n}")), int)]
        if vals:
            return sum(vals)
    if proj_dir is not None and (sdir := proj_dir / "sources").is_dir():
        import pyarrow.parquet as pq

        total = 0
        for f in sdir.glob("*.parquet"):
            with contextlib.suppress(Exception):
                if _is_parquet_file(f):
                    total += int(pq.read_metadata(f).num_rows)
        return total
    return 0


def _disk_has_predictions(proj_dir: Path, store: ProjectStore | None, active_ver: str | None) -> bool:
    if store is not None and ("scored_pairs" in store.hydrated_views or find_scored_parquets(store, active_ver, fallback_any=True) or find_pool_parquets(store, active_ver, fallback_any=True)):
        return True
    pdir = proj_dir / "pairs"
    return pdir.is_dir() and any(_is_parquet_file(f) for f in pdir.rglob("*.parquet") if "scored" in f.parts or "pool" in f.parts)


def _disk_has_clusters(proj_dir: Path, store: ProjectStore | None, active_ver: str | None) -> bool:
    if store is not None and "clusters" in store.hydrated_views:
        return True
    cdir = proj_dir / "cache"
    if not cdir.is_dir():
        return False
    if active_ver and _is_parquet_file(cdir / f"clusters_{active_ver}.parquet"):
        return True
    return _is_parquet_file(cdir / "clusters.parquet") or any(_is_parquet_file(f) for f in cdir.glob("clusters_v*.parquet"))


def _in_memory_artifact_flags(has_sources: bool, norm_done: bool, store: ProjectStore | None) -> tuple[bool, bool, bool, bool, bool]:
    prof_ok, has_pred, has_clust = False, False, False
    if store is not None and store._duckdb_con is not None:
        with contextlib.suppress(Exception), contextlib.closing(store.get_duckdb_cursor()) as cur:
            tbls = {str(r[0]) for r in cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'").fetchall()}
            has_sources = has_sources or any(t.startswith("src_") for t in tbls)
            prof_ok = any(t.startswith("profile_") for t in tbls)
            has_pred = "scored_pairs" in tbls or any(t.startswith("scored_v") for t in tbls)
            has_clust = "clusters" in tbls or any(t.startswith("clusters_v") for t in tbls)
    return has_sources, prof_ok, norm_done, has_pred, has_clust


def _compute_artifact_flags(proj_dir: Path | None, in_memory: bool, cfg_sources: list[dict[str, Any]], stage_state: Mapping[str, Any], active_ver: str | None, store: ProjectStore | None) -> tuple[bool, bool, bool, bool, bool]:
    src_names = [str(s["name"]) for s in cfg_sources if s.get("name")]
    has_src_pqs = bool(proj_dir is not None and not in_memory and (proj_dir / "sources").is_dir() and any(_is_parquet_file(f) for f in (proj_dir / "sources").glob("*.parquet")))
    has_sources = bool(cfg_sources or has_src_pqs)
    norm_done = isinstance(ns := stage_state.get("normalize"), dict) and ns.get("status") == "done"
    if proj_dir is None or in_memory:
        return _in_memory_artifact_flags(has_sources, norm_done, store)
    cdir = proj_dir / "cache"
    prof_ok = (bool(src_names) and all(_is_parquet_file(cdir / f"profile_{n}.parquet") for n in src_names)) or (not src_names and cdir.is_dir() and any(_is_parquet_file(f) for f in cdir.glob("profile_*.parquet")))
    if not prof_ok and store is not None and store._duckdb_con is not None:
        with contextlib.suppress(Exception), contextlib.closing(store.get_duckdb_cursor()) as cur:
            prof_ok = bool(cur.execute("SELECT 1 FROM information_schema.tables WHERE table_schema = 'main' AND starts_with(table_name, 'profile_') LIMIT 1").fetchone())
    norm_files_ok = (not has_src_pqs) or (bool(src_names) and all(_is_parquet_file(cdir / f"norm_{n}.parquet") for n in src_names))
    return has_sources, prof_ok, bool(norm_done and norm_files_ok), _disk_has_predictions(proj_dir, store, active_ver), _disk_has_clusters(proj_dir, store, active_ver)


def _build_project_summary(
    path_str: str, name: str, cfg: Mapping[str, Any], created_at: str | None, updated_at: str | None, row_cnt: int, labels_cnt: int, flags: tuple[bool, bool, bool, bool, bool], has_model: bool, active_ver: str | None, is_applied: bool
) -> ProjectDetailSummary:
    has_src, is_prof, is_norm, has_pred, has_clust = flags
    return ProjectDetailSummary(
        id=path_str,
        name=name,
        path=path_str,
        created_at=created_at,
        updated_at=updated_at,
        link_mode=normalize_link_mode(cfg.get("link_mode"), "dedupe_only"),
        row_count=row_cnt,
        label_count=labels_cnt,
        has_sources=has_src,
        is_profiled=is_prof,
        is_normalized=is_norm,
        has_model=has_model,
        active_model_version=active_ver,
        is_model_applied=is_applied,
        has_predictions=has_pred,
        has_clusters=has_clust,
    )


def _project_summary(store: ProjectStore, name: str | None = None, default_name: str = "Active Project") -> ProjectDetailSummary:
    cfg = store.read_config()
    p = str(store.project_dir)
    proj_name = name or str(cfg.get("name") or default_name)
    cfg_sources = [s for s in (cfg.get("sources") or []) if isinstance(s, dict)]
    stage_state = store.get_stage_state()
    labels_cnt, has_model, active_ver, is_applied, created_at, updated_at = 0, False, None, False, None, None
    with contextlib.suppress(Exception), store.get_sqlite_session() as s:
        labels_cnt = count_decided_labels(s)
        mvs = list(s.scalars(select(ModelVersion).order_by(ModelVersion.applied.desc(), ModelVersion.created_at.desc())))
        has_model = bool(mvs)
        applied_mv = next((m for m in mvs if m.applied), None)
        chosen_mv = applied_mv or (mvs[0] if mvs else None)
        active_ver = chosen_mv.version if chosen_mv else None
        is_applied = applied_mv is not None
        if (meta := s.get(Meta, 1)) is not None:
            created_at, updated_at = _fmt_iso(meta.created_at), _fmt_iso(meta.updated_at)
    proj_dir = None if store.in_memory else store.project_dir
    row_cnt = _sum_source_rows(cfg_sources, store.get_table_counts(), proj_dir)
    flags = _compute_artifact_flags(proj_dir, store.in_memory, cfg_sources, stage_state, active_ver, store)
    return _build_project_summary(p, proj_name, cfg, created_at, updated_at, row_cnt, labels_cnt, flags, has_model, active_ver, is_applied)


def _closed_project_summary(proj_dir: Path) -> ProjectDetailSummary | None:
    sqlite_path = proj_dir / "project.sqlite"
    if not sqlite_path.is_file():
        return None
    draft_cfg, stage_raw, counts_raw = dict[str, Any](), dict[str, Any](), dict[str, Any]()
    labels_cnt, has_model, active_ver, is_applied, created_at, updated_at = 0, False, None, False, None, None
    with contextlib.suppress(Exception), contextlib.closing(sqlite3.connect(f"{sqlite_path.resolve().as_uri()}?mode=ro", uri=True, timeout=1.0)) as con:
        if mrow := con.execute("SELECT draft_config_json, stage_state_json, table_counts_json, created_at, updated_at FROM meta WHERE id = 1").fetchone():
            draft_cfg, stage_raw, counts_raw = _parse_json_dict(mrow[0]), _parse_json_dict(mrow[1]), _parse_json_dict(mrow[2])
            created_at, updated_at = _fmt_iso(mrow[3]), _fmt_iso(mrow[4])
        with contextlib.suppress(sqlite3.Error):
            lrow = con.execute("SELECT COUNT(*) FROM labels_current WHERE clerical_match_score IS NOT NULL").fetchone()
            labels_cnt = int(lrow[0]) if lrow and lrow[0] is not None else 0
        with contextlib.suppress(sqlite3.Error):
            mv_rows = con.execute("SELECT version, applied FROM model_versions ORDER BY applied DESC, created_at DESC").fetchall()
            has_model = bool(mv_rows)
            applied_row = next((r for r in mv_rows if bool(r[1])), None)
            chosen_row = applied_row or (mv_rows[0] if mv_rows else None)
            active_ver = str(chosen_row[0]) if chosen_row and chosen_row[0] else None
            is_applied = applied_row is not None
    if updated_at is None:
        with contextlib.suppress(OSError):
            updated_at = datetime.fromtimestamp(sqlite_path.stat().st_mtime, tz=UTC).isoformat()
    cfg = draft_cfg if draft_cfg else (_read_yaml_dict(proj_dir / "project.yaml") or {})
    cfg_sources = [s for s in (cfg.get("sources") or []) if isinstance(s, dict)]
    stage_state = StalenessGraph.ensure_initialized(stage_raw)
    row_cnt = _sum_source_rows(cfg_sources, counts_raw, proj_dir)
    flags = _compute_artifact_flags(proj_dir, False, cfg_sources, stage_state, active_ver, None)
    p = str(proj_dir.resolve())
    return _build_project_summary(p, str(cfg.get("name") or proj_dir.name), cfg, created_at, updated_at, row_cnt, labels_cnt, flags, has_model, active_ver, is_applied)


def _check_no_active_jobs(force: bool = False, store: ProjectStore | None = None) -> ProjectStore | None:
    if (prev := store if store is not None else get_optional_store()) is None:
        return None
    with prev.get_sqlite_session() as session:
        active_ids = list(session.scalars(select(Job.id).where(Job.status.in_(["running", "queued"]))).all())
    has_live = job_manager.has_store_jobs(prev)
    if force and (active_ids or has_live):
        for j_id in active_ids:
            job_manager.cancel_job(j_id)
        if job_manager.cancel_store_jobs(prev):
            return prev
    if active_ids or has_live:
        raise prob(
            status.HTTP_409_CONFLICT,
            "ACTIVE_JOB_RUNNING",
            f"Cannot close project while background jobs are running or queued ({max(len(active_ids), int(has_live))} active)",
            "Wait for running background jobs to finish or cancel them before switching projects.",
        )
    return prev


def _switch_store(new_store: ProjectStore | None, *, force: bool = False) -> None:
    with _PROJECT_LIFECYCLE_LOCK:
        prev_store = _check_no_active_jobs(force=force)
        set_active_store(new_store)
        if prev_store is not None and prev_store is not new_store:
            with contextlib.suppress(Exception):
                prev_store.close()
        if new_store is not None:
            job_manager.boot_recover(new_store)
            with contextlib.suppress(Exception):
                new_store.apply_governor_limits()
        invalidate_cache_sync()


def _activate_project_store(proj_path: Path, *, project_name: str | None = None, hydrate: bool = False, force: bool = False) -> ProjectStore:
    with _PROJECT_LIFECYCLE_LOCK:
        _check_no_active_jobs(force=force)
        existing = get_optional_store()
        if existing is not None and not existing.in_memory and existing.project_dir.resolve() == proj_path.resolve():
            _switch_store(None, force=force)
        try:
            store = ProjectStore.open_project(proj_path, project_name=project_name, hydrate=hydrate)
        except ProjectLockError as exc:
            raise prob(status.HTTP_409_CONFLICT, "PROJECT_LOCKED", str(exc), "Close the other FUSE instance holding the project lock and retry.") from exc
        except (OSError, ValueError) as exc:
            raise prob(status.HTTP_400_BAD_REQUEST, "INVALID_PROJECT_PATH", f"Invalid or unwritable project directory path: {exc}", "Provide a valid, writable directory path within Windows path limits.") from exc
        try:
            _switch_store(store, force=force)
            return store
        except Exception:
            store.close()
            raise


@router.post("/projects/create", response_model=ProjectDetailSummary)
def create_project(req: ProjectCreateRequest) -> ProjectDetailSummary:
    with _PROJECT_LIFECYCLE_LOCK:
        _check_no_active_jobs()
        if not req.path or not req.path.strip():
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail="Project path cannot be empty")
        try:
            proj_path = _resolve_project_path(req.path)
            is_file = proj_path.exists() and proj_path.is_file()
            is_non_empty = proj_path.exists() and not is_file and any(proj_path.iterdir())
        except (HTTPException, FuseProblemError):
            raise
        except (OSError, ValueError) as exc:
            raise prob(status.HTTP_400_BAD_REQUEST, "INVALID_PROJECT_PATH", f"Invalid project directory path: {exc}", "Provide a valid directory path within Windows path limits.") from exc
        if is_file:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Project path exists and is a file, not a directory")
        if is_non_empty:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Target directory already exists and is not empty")
        store = _activate_project_store(proj_path, project_name=req.name)
        if req.description:
            desc = req.description

            def _set_desc(cfg: dict[str, Any]) -> None:
                cfg["description"] = desc

            store.update_config(_set_desc)
        _record_recent_project(store)
        return _project_summary(store, name=req.name)


@router.post("/projects/open", response_model=ProjectDetailSummary)
def open_project(req: ProjectOpenRequest | None = None, path: str | None = Query(None, description="Absolute path to project directory")) -> ProjectDetailSummary:
    with _PROJECT_LIFECYCLE_LOCK:
        target_path_str = (req.path if req else path or "").strip()
        if not target_path_str:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail="Project directory path cannot be empty")
        try:
            proj_path = _resolve_project_path(target_path_str)
            has_sqlite = (proj_path / "project.sqlite").exists()
        except HTTPException:
            raise
        except (OSError, ValueError) as exc:
            raise prob(status.HTTP_400_BAD_REQUEST, "INVALID_PROJECT_PATH", f"Invalid project directory path: {exc}", "Provide a valid directory path within Windows path limits.") from exc
        if not has_sqlite:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="project.sqlite not found in target directory")
        _check_no_active_jobs()
        store = _activate_project_store(proj_path, hydrate=True)
        _record_recent_project(store)
        return _project_summary(store, default_name=proj_path.name)


@router.post("/projects/close", response_model=ProjectCloseResponse)
def close_project(store: ProjectStore = Depends(get_current_store)) -> ProjectCloseResponse:
    del store
    _switch_store(None)
    return ProjectCloseResponse(status="closed", message="Project closed successfully")


@router.get("/projects", response_model=list[ProjectDetailSummary])
def list_recent_projects(store: ProjectStore | None = Depends(get_optional_store)) -> list[ProjectDetailSummary]:
    items: list[ProjectDetailSummary] = []
    seen_keys: set[str] = set()
    if store is not None:
        items.append(_project_summary(store))
        if not store.in_memory:
            seen_keys.add(os.path.normcase(str(store.project_dir.resolve())))
    for recent_dir in _read_recent_paths():
        key = os.path.normcase(str(recent_dir.resolve()))
        if key in seen_keys:
            continue
        if (summary := _closed_project_summary(recent_dir)) is not None:
            seen_keys.add(key)
            items.append(summary)
    return items


def _safe_stat_size(p: Path) -> int:
    try:
        return p.stat().st_size
    except OSError:
        return 0


def _duckdb_artifact_bytes(store: ProjectStore) -> int:
    total = 0
    for d in (store.cache_dir, store.pairs_dir):
        if d.is_dir():
            total += sum(_safe_stat_size(f) for f in d.rglob("*.parquet") if _is_parquet_file(f))
    return total


@router.get("/projects/status", response_model=ProjectStatusDetailResponse)
def get_project_status(store: ProjectStore | None = Depends(get_optional_store)) -> ProjectStatusDetailResponse:
    if store is None:
        return ProjectStatusDetailResponse(is_open=False)
    summary = _project_summary(store)
    sqlite_size, duckdb_size, sources_count, sources_size, disk_free, disk_total = 0, 0, 0, 0, 0, 0
    if not store.in_memory and store.project_dir.exists():
        sqlite_size = sum(_safe_stat_size(p) for p in (store.sqlite_path, store.project_dir / "project.sqlite-wal") if p.is_file())
        duckdb_size = _duckdb_artifact_bytes(store)
        pqs = [f for f in store.sources_dir.glob("*.parquet") if _is_parquet_file(f)] if store.sources_dir.is_dir() else []
        sources_count, sources_size = len(pqs), sum(_safe_stat_size(f) for f in pqs)
        if sources_count == 0:
            sources_count = len(store.read_config().get("sources") or [])
        with contextlib.suppress(Exception):
            usage = shutil.disk_usage(store.project_dir)
            disk_free, disk_total = int(usage.free), int(usage.total)
    else:
        sources_count = len(store.read_config().get("sources") or [])
    active_jobs, total_jobs = 0, 0
    with contextlib.suppress(Exception), store.get_sqlite_session() as session:
        active_jobs = session.scalar(select(func.count(Job.id)).where(Job.status.in_(["running", "queued"]))) or 0
        total_jobs = session.scalar(select(func.count(Job.id))) or 0
    return ProjectStatusDetailResponse(
        is_open=True,
        project_name=summary.name,
        project_dir=str(store.project_dir),
        in_memory=store.in_memory,
        sqlite_size_bytes=sqlite_size,
        duckdb_size_bytes=duckdb_size,
        sources_count=sources_count,
        sources_size_bytes=sources_size,
        active_jobs_count=active_jobs,
        total_jobs_count=total_jobs,
        disk_free_bytes=disk_free,
        disk_total_bytes=disk_total,
        link_mode=summary.link_mode,
        total_rows=summary.row_count,
        labels_count=summary.label_count,
        label_count=summary.label_count,
        has_sources=summary.has_sources,
        is_profiled=summary.is_profiled,
        is_normalized=summary.is_normalized,
        has_model=summary.has_model,
        active_model_version=summary.active_model_version,
        is_model_applied=summary.is_model_applied,
        has_predictions=summary.has_predictions,
        has_clusters=summary.has_clusters,
        updated_at=summary.updated_at,
    )


@router.get("/projects/stages", response_model=ProjectStagesResponse)
def get_project_stages(store: ProjectStore = Depends(get_current_store)) -> ProjectStagesResponse:
    return ProjectStagesResponse(
        stages={name: StageStatusEntry(stage=name, stale=str(info.get("status", "")) == "stale", reason=info.get("stale_reason"), stale_since=info.get("stale_since")) for name, info in store.get_stage_state().items()}
    )


def _check_int_range(val: int | None, low: int, high: int, code: str, label: str) -> None:
    if val is None:
        return
    try:
        iv = int(val)
        if not (low <= iv <= high):
            raise ValueError
    except (ValueError, TypeError) as err:
        raise prob(status.HTTP_400_BAD_REQUEST, code, f"Invalid {label} '{val}': must be between {low} and {high}.", f"Provide {label} between {low} and {high}.") from err


def _validate_settings_update(settings: ProjectSettings, fs: set[str]) -> None:
    _check_int_range(settings.seed if "seed" in fs else None, 0, 2_147_483_647, "INVALID_SEED", "seed")
    if "link_mode" in fs and str(settings.link_mode).strip().lower() not in VALID_LINK_MODES:
        raise prob(status.HTTP_400_BAD_REQUEST, "INVALID_LINK_MODE", f"Invalid link_mode '{settings.link_mode}'. Must be one of: {sorted(VALID_LINK_MODES)}.", "Set link_mode to 'dedupe', 'link_only', or 'link_and_dedupe'.")
    _check_int_range(settings.governor_memory_limit_mb if "governor_memory_limit_mb" in fs else None, 256, 1_048_576, "INVALID_GOVERNOR_LIMIT", "governor_memory_limit_mb")
    _check_int_range(settings.governor_threads if "governor_threads" in fs else None, 1, 256, "INVALID_GOVERNOR_THREADS", "governor_threads")


def _apply_governor_overrides(cfg: MutableMapping[str, object], store: ProjectStore, settings: ProjectSettings, fs: set[str]) -> None:
    if "governor_memory_limit_mb" in fs:
        if settings.governor_memory_limit_mb is not None:
            cfg["governor_memory_limit_mb"] = settings.governor_memory_limit_mb
            store.governor.override_mem_limit = settings.governor_memory_limit_mb * 1024 * 1024
        else:
            cfg.pop("governor_memory_limit_mb", None)
            store.governor.override_mem_limit = None
    if "governor_threads" in fs:
        if settings.governor_threads is not None:
            cfg["governor_threads"] = settings.governor_threads
            store.governor.override_threads = settings.governor_threads
        else:
            cfg.pop("governor_threads", None)
            store.governor.override_threads = None


def _apply_scalar_settings(cfg: MutableMapping[str, Any], settings: ProjectSettings, fs: set[str]) -> tuple[bool, bool]:
    old_link_mode = normalize_link_mode(cfg.get("link_mode"), "dedupe")
    old_seed = resolve_project_seed(cfg)
    for k in ("name", "description", "link_mode", "default_reviewer"):
        if k in fs:
            cfg[k] = normalize_link_mode(settings.link_mode, "dedupe") if k == "link_mode" else getattr(settings, k)
    seed_changed = False
    if "seed" in fs:
        new_seed = int(settings.seed)
        cfg["seed"] = new_seed
        seed_changed = new_seed != old_seed
    link_changed = "link_mode" in fs and str(cfg.get("link_mode")) != old_link_mode
    return link_changed, seed_changed


@router.put("/projects/settings", response_model=ProjectSettings)
def update_project_settings(settings: ProjectSettings, store: ProjectStore = Depends(get_current_store)) -> ProjectSettings:
    fs = settings.model_fields_set
    _validate_settings_update(settings, fs)

    def _mutate(cfg: dict[str, Any]) -> tuple[bool, bool, dict[str, Any]]:
        lc, sc = _apply_scalar_settings(cfg, settings, fs)
        _apply_governor_overrides(cfg, store, settings, fs)
        return lc, sc, dict(cfg)

    link_changed, seed_changed, updated_cfg = store.update_config(_mutate)
    if link_changed:
        with contextlib.suppress(Exception):
            store.invalidate_downstream_stages("normalize", reason=f"Link mode changed to '{updated_cfg['link_mode']}'")
    if seed_changed:
        mark_seed_dependents_stale(store, int(updated_cfg["seed"]), clear_caches=False)
    with contextlib.suppress(Exception):
        store.apply_governor_limits()
    if seed_changed:
        invalidate_cache_sync("profile")
    invalidate_cache_sync("charts")
    return ProjectSettings(
        name=updated_cfg.get("name") or "Active Project",
        description=updated_cfg.get("description") or "",
        link_mode=updated_cfg.get("link_mode") or "dedupe",
        governor_memory_limit_mb=updated_cfg.get("governor_memory_limit_mb"),
        governor_threads=updated_cfg.get("governor_threads"),
        default_reviewer=updated_cfg.get("default_reviewer") or "reviewer",
        seed=resolve_project_seed(updated_cfg),
    )


def _opt_int(val: object) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float, str)):
        with contextlib.suppress(ValueError, TypeError):
            return int(val)
    return None


def _load_project_library_entries(store: ProjectStore, cfg: Mapping[str, Any]) -> list[SynonymEntry]:
    from fused_engine.libraries import SynonymStore

    with contextlib.suppress(Exception):
        rows, _ = SynonymStore(store).list_synonyms(scope="project", unconstrained_export=True)
        if rows:
            return [
                SynonymEntry(
                    id=r.id, category=r.category, term=r.term, canonical=r.canonical, variants=r.variants_json or [], scope="project", created_at=_fmt_iso(getattr(r, "created_at", None)), updated_at=_fmt_iso(getattr(r, "updated_at", None))
                )
                for r in rows
            ]
    return parse_config_models(cfg, "libraries", SynonymEntry)


@router.get("/projects/config", response_model=ProjectConfigDetailResponse)
def get_project_config(store: ProjectStore = Depends(get_current_store)) -> ProjectConfigDetailResponse:
    cfg = store.read_config()
    seed_val = resolve_project_seed(cfg)
    raw_st = cfg.get("semantic_types")
    semantic_types = {str(k): str(v) for k, v in raw_st.items()} if isinstance(raw_st, dict) else {}
    mv = store.get_active_or_latest_model()
    raw_uid = cfg.get("unique_id_column_name")
    return ProjectConfigDetailResponse(
        name=str(cfg["name"]) if cfg.get("name") is not None else "Active Project",
        description=str(cfg["description"]) if cfg.get("description") is not None else "",
        link_mode=str(cfg["link_mode"]) if cfg.get("link_mode") is not None else "dedupe",
        unique_id_column_name=str(raw_uid) if isinstance(raw_uid, str) and raw_uid.strip() else None,
        active_model_version=mv.version if mv is not None else None,
        sources=parse_config_models(cfg, "sources", SourceCatalogEntry),
        macros=parse_config_models(cfg, "macros", MacroDefinition),
        blocking=parse_blocking_rules(cfg),
        comparisons=parse_config_models(cfg, "comparisons", ComparisonConfig),
        deterministic_matching_rules=[s for r in (cfg.get("deterministic_matching_rules") or ()) if isinstance(r, str) and (s := r.strip())],
        libraries=_load_project_library_entries(store, cfg),
        semantic_types=semantic_types,
        governor_memory_limit_mb=_opt_int(cfg.get("governor_memory_limit_mb")),
        governor_threads=_opt_int(cfg.get("governor_threads")),
        default_reviewer=str(cfg["default_reviewer"]) if cfg.get("default_reviewer") is not None else "reviewer",
        seed=seed_val,
    )


@router.get("/projects/datasets", response_model=list[BenchmarkDatasetInfo])
def list_project_datasets() -> list[BenchmarkDatasetInfo]:
    return _BUNDLED_DATASETS


def _open_and_activate_preset(target_dir: Path, canonical_id: str) -> ProjectStore:
    return _activate_project_store(target_dir, project_name=canonical_id, force=True)


def _resolve_custom_preset_dir(path: str) -> Path:
    if "\0" in path:
        raise prob(status.HTTP_400_BAD_REQUEST, "INVALID_PROJECT_PATH", "Custom project path contains invalid characters.", "Provide a valid filesystem path without null bytes.")
    stripped = path.strip()
    if not stripped:
        raise prob(status.HTTP_400_BAD_REQUEST, "INVALID_PROJECT_PATH", "Custom project path cannot be whitespace.", "Provide a valid directory path or omit 'path'.")
    try:
        preset_dir = _resolve_project_path(stripped)
        is_file = preset_dir.exists() and preset_dir.is_file()
        is_non_empty = preset_dir.exists() and not is_file and any(preset_dir.iterdir())
    except HTTPException:
        raise
    except (ValueError, OSError) as exc:
        raise prob(status.HTTP_400_BAD_REQUEST, "INVALID_PROJECT_PATH", f"Invalid project path: {path}", "Provide a valid, accessible filesystem path.") from exc
    if is_file:
        raise prob(status.HTTP_400_BAD_REQUEST, "INVALID_PROJECT_PATH", f"Project path exists and is a file: {path}", "Provide a directory path, not an existing file.")
    if is_non_empty:
        raise prob(status.HTTP_409_CONFLICT, "PROJECT_DIR_NOT_EMPTY", f"Target directory already exists and is not empty: {path}", "Provide an empty directory path or omit 'path' to use an app-managed preset directory.")
    return preset_dir


def _cleanup_orphan_preset_dirs(base_presets: Path, canonical_id: str) -> None:
    if not base_presets.is_dir():
        return
    orphan_re = re.compile(rf"^preset_{re.escape(canonical_id)}_[0-9a-f]{{6}}$")
    for orphan in base_presets.iterdir():
        if orphan_re.match(orphan.name) and orphan.is_dir() and not is_path_locked_in_process(orphan / ".fuse.lock"):
            shutil.rmtree(orphan, ignore_errors=True)


def _ensure_preset_store(canonical_id: str, path: str | None = None) -> ProjectStore:
    with _PROJECT_LIFECYCLE_LOCK:
        if path is not None:
            custom_dir = _resolve_custom_preset_dir(path)
            _check_no_active_jobs(force=True)
            return _open_and_activate_preset(custom_dir, canonical_id)
        _check_no_active_jobs(force=True)
        base_presets = _preset_base_dir()
        default_dir = base_presets / f"preset_{canonical_id}"
        prev = get_optional_store()
        if prev is not None and not prev.in_memory and prev.project_dir.resolve() == default_dir.resolve():
            _switch_store(None, force=True)
        _cleanup_orphan_preset_dirs(base_presets, canonical_id)
        if default_dir.exists():
            shutil.rmtree(default_dir, ignore_errors=True)
        target = default_dir if not default_dir.exists() else base_presets / f"preset_{canonical_id}_{uuid.uuid4().hex[:6]}"
        return _open_and_activate_preset(target, canonical_id)


def _materialize_preset_norm_tables(store: ProjectStore, loaded_sources: list[str], preset_cfg: Mapping[str, object]) -> bool:
    from fused_engine.libraries import SynonymStore
    from fused_engine.normalize import materialize_source_norm

    if not loaded_sources or not isinstance(raw_macros := preset_cfg.get("macros"), list):
        return False
    ok = True
    with contextlib.closing(store.get_duckdb_cursor()) as cur:
        syn_store = SynonymStore(store)
        macros_objs = [MacroDefinition.model_validate(m) for m in raw_macros]
        for src_name in loaded_sources:
            try:
                materialize_source_norm(store, cur, src_name, macros_objs, syn_store)
            except Exception:
                ok = False
                logger.debug("Failed to materialize normalized table for %s", src_name, exc_info=True)
    return ok


def _ingest_febrl3_split(store: ProjectStore, pipeline: IngestPipeline, datasets_dir: Path) -> tuple[list[str], int]:
    base_pq = datasets_dir / "febrl3.parquet"
    if not base_pq.is_file():
        raise prob(status.HTTP_404_NOT_FOUND, "DATASET_FILE_NOT_FOUND", f"Bundled dataset file 'febrl3.parquet' not found at {datasets_dir}", "Ensure the FUSE resources directory is installed or set FUSE_RESOURCES_DIR.")
    temp_dir = Path(tempfile.gettempdir()) if store.in_memory else store.temp_dir
    temp_dir.mkdir(parents=True, exist_ok=True)
    split_id = uuid.uuid4().hex
    pq_a, pq_b = temp_dir / f"febrl3_a_{split_id}.parquet", temp_dir / f"febrl3_b_{split_id}.parquet"
    loaded_sources, total_rows = list[str](), 0
    try:
        with contextlib.closing(store.get_duckdb_cursor()) as split_cur:
            base_pq_sql = sql_str(base_pq.as_posix())
            cols_sql = ", ".join(escape_identifier(str(r[0])) for r in split_cur.execute(f"DESCRIBE SELECT * FROM read_parquet({base_pq_sql})").fetchall())  # noqa: S608
            for mod_val, out_pq in ((1, pq_a), (0, pq_b)):
                split_cur.execute(
                    f"COPY (SELECT {cols_sql} FROM (SELECT {cols_sql}, ROW_NUMBER() OVER (ORDER BY unique_id) AS _rn FROM read_parquet({base_pq_sql})) WHERE _rn % 2 = {mod_val}) TO {sql_str(out_pq.as_posix())} (FORMAT PARQUET, COMPRESSION ZSTD)"  # noqa: S608
                )
        for src_name, split_pq in (("febrl3_a", pq_a), ("febrl3_b", pq_b)):
            res = pipeline.ingest_source(source_name=src_name, file_path=split_pq, unique_id_col="unique_id")
            loaded_sources.append(res.source_name)
            total_rows += res.row_count
    finally:
        for tmp_pq in (pq_a, pq_b):
            with contextlib.suppress(OSError):
                tmp_pq.unlink(missing_ok=True)
    return loaded_sources, total_rows


def _ingest_standard_dataset(canonical_id: str, pipeline: IngestPipeline, datasets_dir: Path) -> tuple[list[str], int]:
    loaded_sources, total_rows = list[str](), 0
    for src_name, filename in _DATASET_FILES.get(canonical_id, [(canonical_id, f"{canonical_id}.parquet")]):
        pq_path = datasets_dir / filename
        if not pq_path.is_file():
            raise prob(status.HTTP_404_NOT_FOUND, "DATASET_FILE_NOT_FOUND", f"Bundled dataset file '{filename}' not found at {datasets_dir}", "Ensure the FUSE resources directory is installed or set FUSE_RESOURCES_DIR.")
        res = pipeline.ingest_source(source_name=src_name, file_path=pq_path, unique_id_col="unique_id")
        loaded_sources.append(res.source_name)
        total_rows += res.row_count
    return loaded_sources, total_rows


def _apply_preset_config(store: ProjectStore, canonical_id: str, loaded_sources: list[str], preset_cfg: Mapping[str, object] | None) -> None:
    from fused_engine.ingest import get_effective_sources_dir

    eff_sources_dir = get_effective_sources_dir(store) if canonical_id == "febrl3_link_and_dedupe" else None

    def _mutate(cfg: dict[str, Any]) -> None:
        for src in cfg.get("sources") or []:
            if isinstance(src, dict) and src.get("name") in loaded_sources:
                src["truth_col"] = "cluster"
                if eff_sources_dir is not None:
                    src["file_path"] = str((eff_sources_dir / f"{src['name']}.parquet").resolve())
        if preset_cfg:
            for k in ("link_mode", "semantic_types", "macros", "blocking", "comparisons", "training_rules", "deterministic_matching_rules", "deterministic_recall"):
                if k in preset_cfg:
                    cfg[k] = preset_cfg[k]

    store.update_config(_mutate)


def _finalize_preset_stages(store: ProjectStore, canonical_id: str, loaded_sources: list[str], preset_cfg: Mapping[str, object] | None) -> list[str]:
    from fused_engine.profile import submit_profile_job

    with contextlib.suppress(Exception):
        store.mark_stage_done("ingest", invalidate_downstream=True, reason=f"Preset '{canonical_id}' loaded")
    if preset_cfg:
        norm_ok = _materialize_preset_norm_tables(store, loaded_sources, preset_cfg)
        stages_to_mark: tuple[StageName, ...] = ("normalize", "blocking", "comparisons") if norm_ok else ("blocking", "comparisons")
        for stage_name in stages_to_mark:
            with contextlib.suppress(Exception):
                store.mark_stage_done(stage_name, invalidate_downstream=False, reason=f"Preset '{canonical_id}' applied")
    profile_job_ids: list[str] = []
    for src_name in loaded_sources:
        with contextlib.suppress(Exception):
            profile_job_ids.append(submit_profile_job(store, src_name))
    return profile_job_ids


@router.post("/projects/datasets/{dataset_id}/load", response_model=LoadDatasetResponse)
def load_project_dataset(dataset_id: str, create_or_switch: bool = False, body: LoadDatasetRequest | None = None, store: ProjectStore | None = Depends(get_optional_store)) -> LoadDatasetResponse:
    from fused_engine.ingest import IngestPipeline

    canonical_id = "febrl4" if dataset_id == "febrl4a_4b" else dataset_id
    known_ids = {d.name for d in _BUNDLED_DATASETS}
    if canonical_id not in known_ids and canonical_id not in _DATASET_FILES:
        raise prob(status.HTTP_404_NOT_FOUND, "DATASET_NOT_FOUND", f"Bundled dataset '{dataset_id}' not found", f"Choose from available bundled datasets: {', '.join(sorted(known_ids))}.")
    with _PROJECT_LIFECYCLE_LOCK:
        if store is None or create_or_switch or (body.create_or_switch if body else False) or bool(body and body.path is not None):
            active_store = _ensure_preset_store(canonical_id, path=body.path if body else None)
        else:
            _check_no_active_jobs(store=store)
            active_store = store
    res_dir = resolve_resources_dir()
    datasets_dir = (res_dir / "datasets") if (res_dir / "datasets").is_dir() or not res_dir.is_dir() else res_dir
    pipeline = IngestPipeline(active_store)
    if canonical_id == "febrl3_link_and_dedupe":
        loaded_sources, total_rows = _ingest_febrl3_split(active_store, pipeline, datasets_dir)
    else:
        loaded_sources, total_rows = _ingest_standard_dataset(canonical_id, pipeline, datasets_dir)
    preset_cfg = _PRESET_CONFIGS.get(canonical_id)
    _apply_preset_config(active_store, canonical_id, loaded_sources, preset_cfg)
    profile_job_ids = _finalize_preset_stages(active_store, canonical_id, loaded_sources, preset_cfg)
    _record_recent_project(active_store)
    invalidate_cache_sync()
    return LoadDatasetResponse(status="loaded", dataset=canonical_id, path=str(active_store.project_dir), sources=loaded_sources, row_count=total_rows, preset_applied=bool(preset_cfg), profile_job_ids=profile_job_ids)


@router.get("/tables", response_model=list[TableSummary], tags=["Tables"])
@cache(expire=60, namespace="tables")
def list_tables(
    backend: str = Query("duckdb", pattern="^(duckdb|sqlite|all)$"), table_type: Literal["table", "view"] | None = Query(None, description="'table' | 'view'"), store: ProjectStore = Depends(get_current_store)
) -> list[TableSummary]:
    summaries: list[TableSummary] = []
    if backend in ("duckdb", "all"):
        with contextlib.closing(store.get_duckdb_cursor()) as con:
            rows = (
                con.execute("SELECT table_name, table_type FROM information_schema.tables WHERE table_schema = 'main' AND lower(table_type) IN (?, ?)", [table_type.lower(), "view" if table_type == "view" else "base table"]).fetchall()
                if table_type
                else con.execute("SELECT table_name, table_type FROM information_schema.tables WHERE table_schema = 'main'").fetchall()
            )
            summaries.extend(TableSummary(name=str(r[0]), type="view" if "view" in str(r[1]).lower() else "table", backend="duckdb", approx_row_count=store.get_table_count(str(r[0]))) for r in rows)
    if backend in ("sqlite", "all"):
        with store.get_sqlite_session() as session:
            sqlite_rows = (
                session.execute(text("SELECT name, type FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' AND type = :ttype"), {"ttype": table_type.lower()}).fetchall()
                if table_type
                else session.execute(text("SELECT name, type FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%'")).fetchall()
            )
            summaries.extend(TableSummary(name=str(sr[0]), type=str(sr[1]), backend="sqlite") for sr in sqlite_rows)
    return summaries


def _fetch_table_schema(table_name: str, store: ProjectStore) -> TableSchemaResponse:
    with contextlib.suppress(Exception), contextlib.closing(store.get_duckdb_cursor()) as cur:
        q = "SELECT column_name, data_type, is_nullable FROM information_schema.columns WHERE table_schema = 'main' AND table_name = ?"
        for cand in (table_name, f"src_{table_name}"):
            if duck_rows := cur.execute(q, [cand]).fetchall():
                return TableSchemaResponse(table_name=cand, backend="duckdb", columns=[ColumnSchema(name=str(r[0]), type=str(r[1]), nullable=str(r[2]).upper() == "YES", primary_key=False) for r in duck_rows])
    with contextlib.suppress(Exception), store.get_sqlite_session() as session:
        sql_rows = session.execute(text(f"PRAGMA table_info({escape_identifier(table_name)})")).fetchall()
        if sql_rows:
            return TableSchemaResponse(table_name=table_name, backend="sqlite", columns=[ColumnSchema(name=str(r[1]), type=str(r[2]), nullable=not bool(r[3]), primary_key=bool(r[5])) for r in sql_rows])
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Table or view '{table_name}' not found in DuckDB or SQLite")


@router.get("/tables/{table_name}/schema", response_model=TableSchemaResponse, tags=["Tables"])
@cache(expire=120, namespace="tables")
def get_table_schema(table_name: str, store: ProjectStore = Depends(get_current_store)) -> TableSchemaResponse:
    require_ident(table_name, "table name")
    return _fetch_table_schema(table_name, store)


def _query_table_page(table_name: str, limit: int, offset: int, sort_col: str | None, sort_dir: str, store: ProjectStore, filter_col: str | None = None, filter_val: str | None = None) -> TablePreviewResponse:
    require_ident(table_name, "table name")
    for col_arg, label in ((sort_col, "sort_col"), (filter_col, "filter_col")):
        if col_arg:
            require_col(col_arg, label)
    schema = _fetch_table_schema(table_name, store)
    resolved = schema.table_name
    col_names = [c.name for c in schema.columns]
    if sort_col and sort_col not in col_names:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Invalid sort column '{sort_col}'. Available columns: {col_names}")
    if filter_col and filter_col not in col_names:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Invalid filter column '{filter_col}'. Available columns: {col_names}")
    if sort_col and offset > SORTED_OFFSET_CAP:
        raise prob(status.HTTP_400_BAD_REQUEST, "SORTED_OFFSET_CAP_EXCEEDED", f"Sorted pagination offset ({offset}) cannot exceed {SORTED_OFFSET_CAP} rows (P-08).", "Filter the dataset or use an unsorted preview for offsets > 10,000.")
    esc_table, col_proj = escape_identifier(resolved), ", ".join(escape_identifier(c) for c in col_names)
    order_sql = f" ORDER BY {escape_identifier(sort_col)} {sort_dir.upper()}" if sort_col else ""
    has_filter = bool(filter_col and filter_val is not None and filter_val != "")
    if schema.backend == "duckdb":
        with contextlib.closing(store.get_duckdb_cursor()) as cur:
            where_sql = f" WHERE contains(lower(CAST({escape_identifier(filter_col)} AS VARCHAR)), lower(?))" if has_filter and filter_col else ""
            params = [filter_val] if has_filter else None
            total_rows = int((cur.execute(f"SELECT COUNT(*) FROM {esc_table}{where_sql}", params).fetchone() or (0,))[0]) if has_filter else count_table_rows(cur, resolved, store)  # noqa: S608
            _, rows = fetch_arrow_page(cur, f"SELECT {col_proj} FROM {esc_table}{where_sql}{order_sql} LIMIT {int(limit)} OFFSET {int(offset)}", params)  # noqa: S608
            return TablePreviewResponse(table_name=resolved, columns=col_names, rows=rows, total_rows=total_rows, offset=offset, limit=limit)
    with store.get_sqlite_session() as session:
        where_sql = f" WHERE instr(lower(CAST({escape_identifier(filter_col)} AS TEXT)), lower(:fval)) > 0" if has_filter and filter_col else ""
        bind = {"fval": filter_val} if has_filter else {}
        total_rows = int((session.execute(text(f"SELECT COUNT(*) FROM {esc_table}{where_sql}"), bind).fetchone() or (0,))[0])  # noqa: S608
        res = session.execute(text(f"SELECT {col_proj} FROM {esc_table}{where_sql}{order_sql} LIMIT {int(limit)} OFFSET {int(offset)}"), bind)  # noqa: S608
        return TablePreviewResponse(table_name=resolved, columns=col_names, rows=[dict(r._mapping) for r in res], total_rows=total_rows, offset=offset, limit=limit)


@router.post("/grid/query", response_model=TablePreviewResponse, response_class=CustomORJSONResponse, tags=["Tables"])
def query_grid(req: GridQueryRequest, store: ProjectStore = Depends(get_current_store)) -> TablePreviewResponse:
    return _query_table_page(req.table_name, req.limit, req.offset, req.sort_col, req.sort_dir, store, filter_col=req.filter_col, filter_val=req.filter_val)


def _interrupt_until_done(cur: Any, cur_lock: threading.Lock, done: threading.Event, state: dict[str, bool], timeout_s: float) -> None:
    if done.wait(timeout_s):
        return
    state["timed_out"] = True
    while True:
        with cur_lock:
            if state["closed"]:
                return
            with contextlib.suppress(Exception):
                cur.interrupt()
        done.wait(0.01)


def _run_duckdb_query_with_timeout(cur: Any, exec_sql: str, timeout_s: float) -> tuple[list[str], list[dict[str, Any]], float]:
    cur_lock = threading.Lock()
    done = threading.Event()
    state = {"closed": False, "timed_out": False}
    start_time = time.perf_counter()
    watchdog = threading.Thread(target=_interrupt_until_done, args=(cur, cur_lock, done, state, timeout_s), daemon=True)
    watchdog.start()
    try:
        columns, rows = fetch_arrow_page(cur, exec_sql)
        duration_ms = (time.perf_counter() - start_time) * 1000.0
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Query execution error: {exc}") from exc
    finally:
        with cur_lock:
            state["closed"] = True
            done.set()
            cur.close()
        watchdog.join(timeout=0.05)
    if state["timed_out"]:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Query execution error: Query timed out after {timeout_s}s")
    return columns, rows, duration_ms


def _build_bounded_query_sql(clean_sql: str, st: exp.Expression, limit: int, offset: int) -> str:
    ex_end = explain_prefix(clean_sql)
    if ex_end is None:
        return f"SELECT * FROM ({clean_sql}\n) AS _user_query LIMIT {limit} OFFSET {offset}"  # noqa: S608
    if is_explain_analyze(clean_sql):
        if not isinstance(st, (exp.Select, exp.SetOperation)):
            raise ReadOnlySQLViolationError("EXPLAIN ANALYZE is only permitted on SELECT queries")
        return f"{clean_sql[:ex_end]}SELECT * FROM ({clean_sql[ex_end:]}\n) AS _user_query LIMIT {limit} OFFSET {offset}"  # noqa: S608
    return clean_sql


@router.post("/queries/execute", response_model=QueryExecuteResponse, response_class=CustomORJSONResponse, tags=["Queries"])
def execute_query(req: QueryExecuteRequest, store: ProjectStore = Depends(get_current_store)) -> QueryExecuteResponse:
    clean_sql = req.sql.strip().rstrip(";")
    try:
        st = validate_read_only_sql(clean_sql)
        exec_sql = _build_bounded_query_sql(clean_sql, st, req.limit, req.offset)
    except ReadOnlySQLViolationError as exc:
        raise prob(status.HTTP_403_FORBIDDEN, "SQL_READ_ONLY_VIOLATION", str(exc), "Only read-only SELECT expressions and approved macros are permitted.") from exc
    columns, rows, duration_ms = _run_duckdb_query_with_timeout(store.get_duckdb_cursor(), exec_sql, req.timeout_s)
    return QueryExecuteResponse(columns=columns, rows=rows, row_count=len(rows), duration_ms=round(duration_ms, 2))
