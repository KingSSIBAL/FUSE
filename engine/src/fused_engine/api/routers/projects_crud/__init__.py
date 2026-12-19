"""Project lifecycle, recent list, status, stages, and settings routes."""

from __future__ import annotations

import contextlib
import logging
import ntpath
import os
import shutil
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select

from fused_engine.api.deps import (
    get_current_store,
    get_optional_store,
    mark_seed_dependents_stale,
    parse_blocking_rules,
    parse_config_models,
    prob,
    set_active_store,
    verify_token,
)
from fused_engine.api.routers.projects_crud.summary import (
    _closed_project_summary,
    _duckdb_artifact_bytes,
    _fuse_data_dir,
    _is_parquet_file,
    _load_project_library_entries,
    _project_summary,
    _read_recent_paths,
    _safe_stat_size,
)
from fused_engine.api.routers.projects_crud.summary import _preset_base_dir as _preset_base_dir
from fused_engine.api.routers.projects_crud.summary import _record_recent_project as _record_recent_project
from fused_engine.cache import invalidate_cache_sync
from fused_engine.errors import FuseProblemError
from fused_engine.jobs.events import event_bus
from fused_engine.jobs.manager import boot_recover, job_manager
from fused_engine.schemas import (
    ComparisonConfig,
    MacroDefinition,
    ProjectCloseResponse,
    ProjectCreateRequest,
    ProjectOpenRequest,
    ProjectSettings,
    ProjectStagesResponse,
    StageStatusEntry,
)
from fused_engine.schemas.ingest_projects import (
    ProjectConfigDetailResponse,
    ProjectDetailSummary,
    ProjectStatusDetailResponse,
    SourceCatalogEntry,
)
from fused_engine.sqlutil import (
    confine_path_to_root,
    is_unc_or_device_path,
    normalize_link_mode,
    resolve_local_abs_path,
    resolve_project_seed,
)
from fused_engine.storage.models import Job
from fused_engine.storage.store import ProjectLockError, ProjectStore, ProjectStoreClosedError

if TYPE_CHECKING:
    from collections.abc import MutableMapping


logger = logging.getLogger(__name__)
router = APIRouter(tags=["Projects"], dependencies=[Depends(verify_token)])
VALID_LINK_MODES = frozenset({"dedupe", "dedupe_only", "link", "link_only", "link_and_dedupe", "link_dedupe"})
_PROJECT_LIFECYCLE_LOCK = threading.RLock()


def _resolve_project_path(raw_path: str) -> Path:
    if "\0" in raw_path or len(raw_path) > 4096:
        raise prob(
            status.HTTP_400_BAD_REQUEST,
            "INVALID_PROJECT_PATH",
            "Project path contains invalid characters or exceeds maximum length.",
            "Provide a valid filesystem path without null bytes.",
        )
    stripped = raw_path.strip()
    if is_unc_or_device_path(stripped):
        raise ValueError("UNC and Windows device paths are not permitted for project directories.")
    p = Path(stripped)
    if p.is_absolute() or (os.name == "nt" and ntpath.isabs(stripped)):
        return resolve_local_abs_path(stripped, subject="Absolute project paths")
    if p.drive or ntpath.splitdrive(stripped)[0]:
        raise ValueError("Relative project paths must not specify a drive letter.")
    base = _fuse_data_dir()
    rel_base = base if (p.parts and p.parts[0].lower() == "projects") else base / "projects"
    return confine_path_to_root(
        rel_base / p, base / "projects", subject="Relative project paths", root_label="managed projects directory"
    )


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
        prev_cur = get_optional_store()
        closing_target = prev_cur if prev_cur is not None and prev_cur is not new_store else None
        with job_manager.closing_store(closing_target):
            prev_store = _check_no_active_jobs(force=force, store=prev_cur)
            set_active_store(new_store)
            event_bus.set_active_project(str(new_store.project_dir) if new_store is not None else None)
            if prev_store is not None and prev_store is not new_store:
                with contextlib.suppress(Exception):
                    prev_store.close()
        if new_store is not None:
            boot_recover(new_store)
            with contextlib.suppress(Exception):
                new_store.apply_governor_limits()
        invalidate_cache_sync()


def _activate_project_store(
    proj_path: Path, *, project_name: str | None = None, hydrate: bool = False, force: bool = False
) -> ProjectStore:
    with _PROJECT_LIFECYCLE_LOCK:
        _check_no_active_jobs(force=force)
        existing = get_optional_store()
        if existing is not None and not existing.in_memory and existing.project_dir.resolve() == proj_path.resolve():
            _switch_store(None, force=force)
        try:
            store = ProjectStore.open_project(proj_path, project_name=project_name, hydrate=hydrate)
        except ProjectLockError as exc:
            raise prob(
                status.HTTP_409_CONFLICT,
                "PROJECT_LOCKED",
                str(exc),
                "Close the other FUSE instance holding the project lock and retry.",
            ) from exc
        except (OSError, ValueError) as exc:
            raise prob(
                status.HTTP_400_BAD_REQUEST,
                "INVALID_PROJECT_PATH",
                f"Invalid or unwritable project directory path: {exc}",
                "Provide a valid, writable directory path within Windows path limits.",
            ) from exc
        try:
            _switch_store(store, force=force)
            return store
        except Exception:
            store.close()
            raise


def _apply_initial_project_config(store: ProjectStore, req: ProjectCreateRequest) -> None:
    desc = req.description
    seed_val = 42 if req.seed is None else int(req.seed)

    def _set_initial(cfg: dict[str, Any]) -> None:
        if desc:
            cfg["description"] = desc
        if req.seed is not None or "seed" not in cfg:
            cfg["seed"] = seed_val

    if desc or req.seed is not None or "seed" not in store.read_config():
        store.update_config(_set_initial)


@router.post("/projects/create", response_model=ProjectDetailSummary)
def create_project(req: ProjectCreateRequest) -> ProjectDetailSummary:
    with _PROJECT_LIFECYCLE_LOCK:
        _check_no_active_jobs()
        if not req.path or not req.path.strip():
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail="Project path cannot be empty"
            )
        try:
            proj_path = _resolve_project_path(req.path)
            is_file = proj_path.exists() and proj_path.is_file()
            is_non_empty = proj_path.exists() and not is_file and any(proj_path.iterdir())
        except (HTTPException, FuseProblemError):
            raise
        except (OSError, ValueError) as exc:
            raise prob(
                status.HTTP_400_BAD_REQUEST,
                "INVALID_PROJECT_PATH",
                f"Invalid project directory path: {exc}",
                "Provide a valid directory path within Windows path limits.",
            ) from exc
        if is_file:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail="Project path exists and is a file, not a directory"
            )
        if is_non_empty:
            raise prob(
                status.HTTP_400_BAD_REQUEST,
                "PROJECT_DIR_NOT_EMPTY",
                "Target directory already exists and is not empty",
                "Choose an empty or new folder, or rename the project if using the default projects directory.",
            )
        store = _activate_project_store(proj_path, project_name=req.name)
        _apply_initial_project_config(store, req)
        _record_recent_project(store)
        return _project_summary(store, name=req.name)


@router.post("/projects/open", response_model=ProjectDetailSummary)
def open_project(
    req: ProjectOpenRequest | None = None,
    path: str | None = Query(None, description="Absolute path to project directory"),
) -> ProjectDetailSummary:
    with _PROJECT_LIFECYCLE_LOCK:
        target_path_str = (req.path if req else path or "").strip()
        if not target_path_str:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail="Project directory path cannot be empty"
            )
        try:
            proj_path = _resolve_project_path(target_path_str)
            has_sqlite = (proj_path / "project.sqlite").exists()
        except HTTPException:
            raise
        except (OSError, ValueError) as exc:
            raise prob(
                status.HTTP_400_BAD_REQUEST,
                "INVALID_PROJECT_PATH",
                f"Invalid project directory path: {exc}",
                "Provide a valid directory path within Windows path limits.",
            ) from exc
        if not has_sqlite:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="project.sqlite not found in target directory"
            )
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


def _count_project_jobs(store: ProjectStore) -> tuple[int, int]:
    try:
        with store.get_sqlite_session() as session:
            active = session.scalar(select(func.count(Job.id)).where(Job.status.in_(["running", "queued"]))) or 0
            total = session.scalar(select(func.count(Job.id))) or 0
            return int(active), int(total)
    except ProjectStoreClosedError:
        raise
    except Exception:
        return 0, 0


def _build_project_status(store: ProjectStore) -> ProjectStatusDetailResponse:
    summary = _project_summary(store)
    sqlite_size, duckdb_size, sources_count, sources_size, disk_free, disk_total = 0, 0, 0, 0, 0, 0
    if not store.in_memory and store.project_dir.exists():
        sqlite_size = sum(
            _safe_stat_size(p) for p in (store.sqlite_path, store.project_dir / "project.sqlite-wal") if p.is_file()
        )
        duckdb_size = _duckdb_artifact_bytes(store)
        pqs = (
            [f for f in store.sources_dir.glob("*.parquet") if _is_parquet_file(f)]
            if store.sources_dir.is_dir()
            else []
        )
        sources_count, sources_size = len(pqs), sum(_safe_stat_size(f) for f in pqs)
        if sources_count == 0:
            sources_count = len(store.read_config().get("sources") or [])
        with contextlib.suppress(Exception):
            usage = shutil.disk_usage(store.project_dir)
            disk_free, disk_total = int(usage.free), int(usage.total)
    else:
        sources_count = len(store.read_config().get("sources") or [])
    active_jobs, total_jobs = _count_project_jobs(store)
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


@router.get("/projects/status", response_model=ProjectStatusDetailResponse)
def get_project_status(store: ProjectStore | None = Depends(get_optional_store)) -> ProjectStatusDetailResponse:
    if store is None:
        return ProjectStatusDetailResponse(is_open=False)
    try:
        return _build_project_status(store)
    except ProjectStoreClosedError:
        return ProjectStatusDetailResponse(is_open=False)


@router.get("/projects/stages", response_model=ProjectStagesResponse)
def get_project_stages(store: ProjectStore = Depends(get_current_store)) -> ProjectStagesResponse:
    return ProjectStagesResponse(
        stages={
            name: StageStatusEntry(
                stage=name,
                stale=str(info.get("status", "")) == "stale",
                reason=info.get("stale_reason"),
                stale_since=info.get("stale_since"),
            )
            for name, info in store.get_stage_state().items()
        }
    )


def _check_int_range(val: int | None, low: int, high: int, code: str, label: str) -> None:
    if val is None:
        return
    try:
        iv = int(val)
        if not (low <= iv <= high):
            raise ValueError
    except (ValueError, TypeError) as err:
        raise prob(
            status.HTTP_400_BAD_REQUEST,
            code,
            f"Invalid {label} '{val}': must be between {low} and {high}.",
            f"Provide {label} between {low} and {high}.",
        ) from err


def _validate_settings_update(settings: ProjectSettings, fs: set[str]) -> None:
    _check_int_range(settings.seed if "seed" in fs else None, 0, 2_147_483_647, "INVALID_SEED", "seed")
    if "link_mode" in fs and str(settings.link_mode).strip().lower() not in VALID_LINK_MODES:
        raise prob(
            status.HTTP_400_BAD_REQUEST,
            "INVALID_LINK_MODE",
            f"Invalid link_mode '{settings.link_mode}'. Must be one of: {sorted(VALID_LINK_MODES)}.",
            "Set link_mode to 'dedupe', 'link_only', or 'link_and_dedupe'.",
        )
    _check_int_range(
        settings.governor_memory_limit_mb if "governor_memory_limit_mb" in fs else None,
        256,
        1_048_576,
        "INVALID_GOVERNOR_LIMIT",
        "governor_memory_limit_mb",
    )
    _check_int_range(
        settings.governor_threads if "governor_threads" in fs else None,
        1,
        256,
        "INVALID_GOVERNOR_THREADS",
        "governor_threads",
    )


def _apply_governor_overrides(
    cfg: MutableMapping[str, object], store: ProjectStore, settings: ProjectSettings, fs: set[str]
) -> None:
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
def update_project_settings(
    settings: ProjectSettings, store: ProjectStore = Depends(get_current_store)
) -> ProjectSettings:
    fs = settings.model_fields_set
    _validate_settings_update(settings, fs)

    def _mutate(cfg: dict[str, Any]) -> tuple[bool, bool, dict[str, Any]]:
        lc, sc = _apply_scalar_settings(cfg, settings, fs)
        _apply_governor_overrides(cfg, store, settings, fs)
        return lc, sc, dict(cfg)

    link_changed, seed_changed, updated_cfg = store.update_config(_mutate)
    if link_changed:
        with contextlib.suppress(Exception):
            store.invalidate_normalization_artifacts(reason=f"Link mode changed to '{updated_cfg['link_mode']}'")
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
        deterministic_matching_rules=[
            s for r in (cfg.get("deterministic_matching_rules") or ()) if isinstance(r, str) and (s := r.strip())
        ],
        libraries=_load_project_library_entries(store, cfg),
        semantic_types=semantic_types,
        governor_memory_limit_mb=_opt_int(cfg.get("governor_memory_limit_mb")),
        governor_threads=_opt_int(cfg.get("governor_threads")),
        default_reviewer=str(cfg["default_reviewer"]) if cfg.get("default_reviewer") is not None else "reviewer",
        seed=seed_val,
    )
