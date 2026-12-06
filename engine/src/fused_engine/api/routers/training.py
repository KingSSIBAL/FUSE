"""Training router: model training jobs and model version registry management."""

from __future__ import annotations

import contextlib
import re
import shutil
import threading
from typing import TYPE_CHECKING, Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from fused_engine.api.deps import get_current_store, paginate_stmt, persist_project_seed, verify_token
from fused_engine.cache import invalidate_cache_sync
from fused_engine.jobs.manager import job_manager
from fused_engine.schemas import JobSubmitResponse, ModelVersionSummary, PagedResponse, TrainModelRequest
from fused_engine.schemas.matching_models import ModelDeleteResponse
from fused_engine.sqlutil import drop_rel
from fused_engine.storage.database import retriable_uow
from fused_engine.storage.models import (
    Job,
    ModelVersion,
    canonical_model_version_id,
    resolve_model_version,
    version_variants,
)
from fused_engine.storage.store import ProjectStore
from fused_engine.training import (
    ModelVersionNotFoundError,
    ModelVersionRollbackError,
    rollback_model_version,
    run_retrain_round_job,
    run_training_job,
    validate_training_params,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from sqlalchemy.orm import Session

router = APIRouter(prefix="/training", tags=["Training"], dependencies=[Depends(verify_token)])
_RETRAIN_KINDS = ("labels", "retrain_round", "train_labels", "train_retrain_round")
_ACTIVE_JOBS_DETAIL = "Cannot modify or delete model versions while background jobs are running or queued."


def _to_summary(m: ModelVersion, *, applied: bool | None = None) -> ModelVersionSummary:
    return ModelVersionSummary(
        version=m.version,
        kind=m.kind,
        parent_version=m.parent_version,
        label_count=m.label_count,
        threshold_weight=m.threshold_weight,
        metrics=m.metrics_json or {},
        applied=m.applied if applied is None else applied,
        created_at=m.created_at.isoformat(),
    )


@router.post("/run", response_model=JobSubmitResponse, status_code=status.HTTP_202_ACCEPTED)
def submit_training(req: TrainModelRequest, store: ProjectStore = Depends(get_current_store)) -> JobSubmitResponse:
    if req.kind in _RETRAIN_KINDS and not req.label_set_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=f"label_set_id is required for {req.kind} job."
        )
    try:
        params = req.model_dump()
        is_retrain = req.kind in _RETRAIN_KINDS
        if is_retrain:
            params["kind"] = "retrain_round"
        else:
            params.setdefault("kind", req.kind)
            params.setdefault("applied", True)
        validate_training_params(params, store)
        if req.seed is not None:
            persist_project_seed(store, req.seed)
        job_kind = (
            "train_retrain_round"
            if is_retrain
            else (req.kind if req.kind.startswith("train_") else f"train_{req.kind}")
        )
        runner = run_retrain_round_job if is_retrain else run_training_job
        job_id = job_manager.submit_job(store=store, kind=job_kind, params=params, runner=runner)
        return JobSubmitResponse(job_id=job_id, message=f"Training job ({req.kind}) queued")
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e


@router.get("/models", response_model=PagedResponse[ModelVersionSummary])
def list_models(
    offset: Annotated[int, Query(ge=0, le=2_147_483_647)] = 0,
    limit: Annotated[int, Query(ge=1, le=1000)] = 50,
    store: ProjectStore = Depends(get_current_store),
) -> PagedResponse[ModelVersionSummary]:
    with store.get_sqlite_session() as session:
        return paginate_stmt(
            session,
            select(ModelVersion).order_by(ModelVersion.created_at.desc()),
            select(func.count(ModelVersion.version)),
            offset,
            limit,
            _to_summary,
        )


def _ensure_no_active_jobs(session: Session) -> None:
    if session.scalar(select(Job.id).where(Job.status.in_(["running", "queued", "pending"])).limit(1)) is not None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=_ACTIVE_JOBS_DETAIL)


@contextlib.contextmanager
def _serialized_model_mutation(store: ProjectStore) -> Iterator[None]:
    cond = getattr(job_manager, "_condition", None)
    is_cond = isinstance(cond, threading.Condition)
    pending = getattr(job_manager, "_pending_ids", None)
    with cond if is_cond and cond is not None else contextlib.nullcontext():
        if (
            is_cond
            and cond is not None
            and isinstance(pending, set)
            and pending
            and not cond.wait_for(lambda: not pending, timeout=2.0)
        ):
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=_ACTIVE_JOBS_DETAIL)
        if callable(hsj := getattr(job_manager, "has_store_jobs", None)) and hsj(store) is True:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=_ACTIVE_JOBS_DETAIL)
        yield


def _switch_model(
    version: str, store: ProjectStore, reason: str, *, strict_rollback: bool = False
) -> ModelVersionSummary:
    with _serialized_model_mutation(store), store.get_sqlite_session() as session:
        _ensure_no_active_jobs(session)
        resolved_ver = mv.version if (mv := resolve_model_version(session, version)) is not None else version
        try:
            target = rollback_model_version(session, store, target_version=resolved_ver)
        except ModelVersionNotFoundError as e:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(e) if strict_rollback else f"Model version '{version}' not found: {e}",
            ) from e
        except (ModelVersionRollbackError, ValueError) as e:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e
        with contextlib.suppress(Exception):
            store.invalidate_downstream_stages("training", reason=reason)
        with contextlib.suppress(Exception):
            invalidate_cache_sync("charts")
            invalidate_cache_sync("tables")
        return _to_summary(target, applied=True)


@router.post("/models/{version}/apply", response_model=ModelVersionSummary)
def activate_model(version: str, store: ProjectStore = Depends(get_current_store)) -> ModelVersionSummary:
    return _switch_model(version, store, f"Model version {version} activated")


@router.post("/models/{version}/rollback", response_model=ModelVersionSummary)
def rollback_model(version: str, store: ProjectStore = Depends(get_current_store)) -> ModelVersionSummary:
    return _switch_model(version, store, f"Model version rolled back to {version}", strict_rollback=True)


def _rm_within_project(root: Path, path: Path) -> None:
    with contextlib.suppress(OSError):
        resolved = path.resolve()
        if resolved != root and resolved.is_relative_to(root):
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(resolved, ignore_errors=True)
            elif path.exists() or path.is_symlink():
                path.unlink(missing_ok=True)


def _version_tags(*versions: str) -> tuple[set[str], set[str]]:
    v_tags, raw_safe = set[str](), set[str]()
    for raw in versions:
        s = raw.strip()
        if not s or "/" in s or "\\" in s or s in {".", ".."}:
            continue
        raw_safe.add(s)
        v_tags.update(canonical_model_version_id(v) for v in version_variants(s))
    return v_tags, v_tags | raw_safe


def _purge_scored_and_pool_artifacts(root: Path, pairs_dir: Path, v_tags: set[str]) -> None:
    for sbase in pairs_dir.glob("**/scored"):
        for v in v_tags:
            _rm_within_project(root, sbase / v)
            _rm_within_project(root, sbase / f"{v}.parquet")
            _rm_within_project(root, sbase / f"scored_{v}.parquet")
    pool_re = re.compile(rf"(?:^|[_-])(?:{'|'.join(map(re.escape, sorted(v_tags)))})(?:$|[_-])")
    for entry in pairs_dir.glob("**/pool/*"):
        if entry.name in v_tags or (
            entry.suffix in {".parquet", ".link_type"} and pool_re.search(re.sub(r"\.(?:tmp|part)$", "", entry.stem))
        ):
            _rm_within_project(root, entry)


def _purge_disk_version_artifacts(project_dir: Path, v_tags: set[str], all_names: set[str]) -> set[str]:
    root, extra_rels = project_dir.resolve(), set[str]()
    for v in all_names:
        _rm_within_project(root, project_dir / "models" / v)
    for v in v_tags:
        _rm_within_project(root, project_dir / "cache" / f"clusters_{v}.parquet")
    for ef in (project_dir / "cache").glob("edges_*_above_min.parquet"):
        if any(ef.stem.endswith(f"_{v}_above_min") for v in v_tags):
            extra_rels.add(ef.stem)
            _rm_within_project(root, ef)
    _purge_scored_and_pool_artifacts(root, project_dir / "pairs", v_tags)
    return extra_rels


def _cleanup_deleted_model(store: ProjectStore, *versions: str) -> None:
    v_tags, all_names = _version_tags(*versions)
    rels = {f"{pfx}_{v}" for v in v_tags for pfx in ("clusters", "scored")}
    has_dir = not store.in_memory and store.project_dir.exists()
    if has_dir and v_tags:
        rels |= _purge_disk_version_artifacts(store.project_dir, v_tags, all_names)
    if getattr(store, "_duckdb_con", None) is not None and rels:
        with contextlib.suppress(Exception), contextlib.closing(store.get_duckdb_cursor()) as cur:
            for rel in rels:
                drop_rel(cur, rel)
            if hasattr(store, "_hydrated_views"):
                store._hydrated_views.difference_update(rels)
    with contextlib.suppress(Exception):
        store.clear_table_counts(*rels)
    if has_dir:
        with contextlib.suppress(Exception):
            store.hydrate_views()


@router.delete("/models/{version}", response_model=ModelDeleteResponse)
def delete_model(version: str, store: ProjectStore = Depends(get_current_store)) -> ModelDeleteResponse:
    @retriable_uow()
    def _delete() -> str:
        with store.get_sqlite_session() as session:
            _ensure_no_active_jobs(session)
            if (target := resolve_model_version(session, version)) is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND, detail=f"Model version '{version}' not found"
                )
            if target.applied:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST, detail="Cannot delete the currently applied model version"
                )
            target_ver = target.version
            try:
                session.delete(target)
                session.commit()
            except IntegrityError as exc:
                session.rollback()
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Cannot delete model version '{version}' because it is still referenced",
                ) from exc
            return target_ver

    with _serialized_model_mutation(store):
        target_ver = _delete()
        _cleanup_deleted_model(store, version, target_ver)
    invalidate_cache_sync("charts")
    invalidate_cache_sync("tables")
    return ModelDeleteResponse(status="deleted", version=version)
