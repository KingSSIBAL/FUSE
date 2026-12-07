"""System, SSE events, and job management router (cold-start fast-boot safe, P-15)."""

from __future__ import annotations

import contextlib
import importlib.metadata
import os
import platform
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, status
from sse_starlette.event import ServerSentEvent
from sse_starlette.sse import EventSourceResponse

from fused_engine import __version__
from fused_engine.api.deps import get_current_store, get_optional_store, paginate_stmt, verify_token
from fused_engine.governor import MemoryGovernor
from fused_engine.jobs.events import event_bus
from fused_engine.logging import _format_utc_z, _jl, redact_sql_literals, scrub_value
from fused_engine.schemas import (
    DiagnosticsSnapshotResponse,
    HealthResponse,
    JobCancelResponse,
    JobEventEnvelope,
    JobResponse,
    JobResumeResponse,
    PagedResponse,
    SystemInfoResponse,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

router = APIRouter(tags=["System"])
governor = MemoryGovernor()
_SSE_RESP = {
    200: {
        "model": JobEventEnvelope,
        "content": {"text/event-stream": {"schema": {"$ref": "#/components/schemas/JobEventEnvelope"}}},
    }
}


def resolve_last_event_id(header_val: str | None, query_val: int | None) -> int | None:
    if query_val is not None:
        return query_val
    if header_val is not None:
        with contextlib.suppress(ValueError):
            return int(header_val.strip())
    return None


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    return HealthResponse(status="ok", version=__version__)


@router.post("/system/shutdown", dependencies=[Depends(verify_token)])
async def shutdown_engine(request: Request) -> dict[str, str]:
    if (ev := getattr(request.app.state, "shutdown_event", None)) is not None:
        ev.set()
    event_bus.shutdown()
    if (server := getattr(request.app.state, "server", None)) is not None:
        server.should_exit = True
    return {"status": "shutting_down"}


def _read_system_resources(store: Any) -> tuple[Any, MemoryGovernor]:
    duckdb_con = None
    if store is not None:
        with contextlib.suppress(Exception):
            duckdb_con = store.get_duckdb_cursor()
    active_gov = store.governor if store is not None else governor
    try:
        return active_gov.get_system_resources(duckdb_con), active_gov
    finally:
        if duckdb_con is not None:
            duckdb_con.close()


@router.get("/system/info", response_model=SystemInfoResponse, dependencies=[Depends(verify_token)])
def system_info(store: Any = Depends(get_optional_store)) -> SystemInfoResponse:
    calibration: dict[str, Any] | None = None
    if store is not None:
        with contextlib.suppress(Exception):
            if isinstance(cfg := store.read_config(), dict) and isinstance(cal := cfg.get("calibration"), dict):
                calibration = cal
    res, active_gov = _read_system_resources(store)
    disk_free: int | None = None
    with contextlib.suppress(Exception):
        disk_target = (
            store.project_dir
            if store is not None and not store.in_memory and store.project_dir.exists()
            else (Path(d) if (d := os.environ.get("FUSED_DATA_DIR", "").strip()) and Path(d).exists() else Path.cwd())
        )
        disk_free = int(shutil.disk_usage(disk_target).free)
    return SystemInfoResponse(
        version=__version__,
        ram_total_bytes=res.ram_total_bytes,
        ram_available_bytes=res.ram_available_bytes,
        duckdb_memory_limit_bytes=res.duckdb_memory_limit_bytes,
        threads=active_gov.calculate_threads(),
        is_low_memory=active_gov.is_low_memory(),
        cpu_percent=res.cpu_percent,
        ram_used_bytes=res.ram_used_bytes,
        duckdb_memory_usage_bytes=res.duckdb_memory_usage_bytes,
        disk_free_bytes=disk_free,
        pid=os.getpid(),
        calibration=calibration,
    )


def _pkg_version(dist_name: str) -> str:
    with contextlib.suppress(Exception):
        return importlib.metadata.version(dist_name)
    return "unknown"


def _read_tail_lines(path: Path, max_bytes: int = 32768, max_lines: int = 40) -> list[str]:
    with path.open("rb") as fh:
        fh.seek(0, 2)
        size = fh.tell()
        fh.seek(max(0, size - max_bytes))
        lines = fh.read().decode("utf-8", errors="replace").splitlines()
    return (lines[1:] if size > max_bytes and len(lines) > 1 else lines)[-max_lines:]


def _collect_recent_jobs(store: Any) -> list[dict[str, Any]]:
    from sqlalchemy import select

    from fused_engine.storage.models import Job, JobCheckpoint

    recent: list[dict[str, Any]] = []
    with contextlib.suppress(Exception), store.get_sqlite_session() as session:
        jobs = session.execute(select(Job).order_by(Job.created_at.desc()).limit(20)).scalars().all()
        cps_by_job: dict[str, list[Any]] = {j.id: [] for j in jobs}
        if cps_by_job:
            for cp in session.execute(
                select(JobCheckpoint).where(JobCheckpoint.job_id.in_(list(cps_by_job))).order_by(JobCheckpoint.id.asc())
            ).scalars():
                cps_by_job.setdefault(cp.job_id, []).append(cp)
        for j in jobs:
            cps = [
                {
                    "step": cp.step,
                    "chunk_key": cp.chunk_key,
                    "status": cp.status,
                    "artifact_name": Path(str(cp.output_path).replace("\\", "/")).name if cp.output_path else "",
                    "row_count": cp.row_count,
                    "duration_ms": cp.duration_ms,
                }
                for cp in cps_by_job.get(j.id, [])
            ]
            recent.append(
                {
                    "id": j.id,
                    "kind": j.kind,
                    "status": j.status,
                    "progress": j.progress,
                    "param_keys": sorted(j.params_json.keys()) if isinstance(j.params_json, dict) else [],
                    "error": str(scrub_value(redact_sql_literals(j.error))) if j.error else None,
                    "created_at": j.created_at.isoformat() if j.created_at else None,
                    "started_at": j.started_at.isoformat() if j.started_at else None,
                    "finished_at": j.finished_at.isoformat() if j.finished_at else None,
                    "checkpoints": cps,
                }
            )
    return recent


def _collect_project_diagnostics(store: Any) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, list[str]]]:
    from fused_engine.sqlutil import canonical_link_type

    cfg = store.read_config() if hasattr(store, "read_config") else {}
    macros = cfg.get("macros", []) if isinstance(cfg, dict) else []
    step_types = [
        str(st["type"])
        for m in (macros if isinstance(macros, list) else [])
        if isinstance(m, dict)
        for st in (m.get("steps", []) if isinstance(m.get("steps"), list) else [])
        if isinstance(st, dict) and st.get("type")
    ]
    stages: dict[str, str] = {}
    with contextlib.suppress(Exception):
        getter = getattr(store, "get_stage_state", None) or getattr(store, "get_stage_statuses", None)
        if callable(getter) and isinstance(raw := getter(), dict):
            stages = {
                str(k): str(
                    (v.get("status") or v.get("state"))
                    if isinstance(v, dict)
                    else getattr(v, "status", getattr(v, "state", v))
                )
                for k, v in raw.items()
            }
    summary = {
        "is_open": True,
        "in_memory": bool(getattr(store, "in_memory", False)),
        "link_type": canonical_link_type(cfg.get("link_mode") or cfg.get("link_type"))
        if isinstance(cfg, dict)
        else "unknown",
        "source_count": len(cfg.get("sources") or []) if isinstance(cfg, dict) else 0,
        "blocking_rule_count": len(cfg.get("blocking") or []) if isinstance(cfg, dict) else 0,
        "comparison_count": len(cfg.get("comparisons") or []) if isinstance(cfg, dict) else 0,
        "macro_step_types": step_types,
        "stage_states": stages,
    }
    logs: dict[str, list[str]] = {}
    if (
        isinstance(logs_dir := getattr(store, "logs_dir", None), Path)
        and str(logs_dir) != ":memory:"
        and logs_dir.is_dir()
    ):
        tok = os.environ.get("FUSED_TOKEN") or None
        with contextlib.suppress(OSError):
            for lf in sorted(logs_dir.glob("job-*.log"), key=lambda p: p.stat().st_mtime, reverse=True)[:5]:
                logs[lf.name] = [_jl(ln, tok) for ln in _read_tail_lines(lf)]
    return summary, _collect_recent_jobs(store), logs


@router.get(
    "/system/diagnostics-snapshot", response_model=DiagnosticsSnapshotResponse, dependencies=[Depends(verify_token)]
)
def diagnostics_snapshot(store: Any = Depends(get_optional_store)) -> DiagnosticsSnapshotResponse:
    from fused_engine.jobs.context import get_recent_sql_traces
    from fused_engine.storage.database import CURRENT_SCHEMA_VERSION

    res, active_gov = _read_system_resources(store)
    proj_summary, recent_jobs, recent_logs = (
        _collect_project_diagnostics(store) if store is not None else (None, [], {})
    )
    return DiagnosticsSnapshotResponse(
        generated_at=_format_utc_z(),
        versions={
            "fuse": __version__,
            "python": platform.python_version(),
            "duckdb": _pkg_version("duckdb"),
            "splink": _pkg_version("splink"),
            "schema_version": str(CURRENT_SCHEMA_VERSION),
            "platform": platform.platform(),
        },
        resources={
            "cpu_percent": res.cpu_percent,
            "ram_total_bytes": res.ram_total_bytes,
            "ram_used_bytes": res.ram_used_bytes,
            "ram_available_bytes": res.ram_available_bytes,
            "process_rss_bytes": res.process_rss_bytes,
            "duckdb_memory_usage_bytes": res.duckdb_memory_usage_bytes,
            "duckdb_memory_limit_bytes": res.duckdb_memory_limit_bytes,
            "threads": active_gov.calculate_threads(),
            "is_low_memory": active_gov.is_low_memory(),
        },
        project=proj_summary,
        recent_jobs=recent_jobs,
        recent_sql_traces=get_recent_sql_traces(),
        recent_job_logs=recent_logs,
    )


@router.get(
    "/jobs/events",
    response_class=EventSourceResponse,
    tags=["Jobs"],
    dependencies=[Depends(verify_token)],
    responses=_SSE_RESP,  # type: ignore[arg-type]
)
async def get_system_events(
    request: Request,
    job_id: Annotated[str | None, Query(description="Optional job ID filter")] = None,
    limit: Annotated[int | None, Query(description="Optional maximum events before closing stream")] = None,
    last_event_id: Annotated[int | None, Query(description="Optional Last-Event-ID query param")] = None,
    last_event_id_header: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
) -> EventSourceResponse:
    resolved_last_id = resolve_last_event_id(last_event_id_header, last_event_id)

    async def event_generator() -> AsyncGenerator[ServerSentEvent, None]:
        yield ServerSentEvent(comment="connected")
        if limit is not None and limit <= 0:
            return
        count, shutdown_ev = 0, getattr(request.app.state, "shutdown_event", None)
        async for ev in event_bus.subscribe_events(job_id=job_id, last_event_id=resolved_last_id):
            if shutdown_ev is not None and shutdown_ev.is_set():
                break
            yield ev.to_sse_event()
            count += 1
            if limit is not None and count >= limit:
                break

    return EventSourceResponse(
        event_generator(),
        ping=15,
        sep="\n",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


def _job_to_response(j: Any) -> JobResponse:
    return JobResponse(
        id=j.id,
        kind=j.kind,
        params=j.params_json,
        status=j.status,
        progress=j.progress,
        eta_s=j.eta_s,
        error=j.error,
        created_at=j.created_at.isoformat(),
        started_at=j.started_at.isoformat() if j.started_at else None,
        finished_at=j.finished_at.isoformat() if j.finished_at else None,
    )


def _get_job_or_404(session: Any, job_id: str) -> Any:
    from fused_engine.storage.models import Job

    if (j := session.get(Job, job_id)) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job '{job_id}' not found")
    return j


@router.get("/jobs", response_model=PagedResponse[JobResponse], tags=["Jobs"], dependencies=[Depends(verify_token)])
def list_jobs(
    offset: Annotated[int, Query(ge=0, le=2_147_483_647)] = 0,
    limit: Annotated[int, Query(ge=1, le=1000)] = 50,
    status: Annotated[str | None, Query(description="Filter by status")] = None,
    kind: Annotated[str | None, Query(description="Filter by job kind")] = None,
    store: Any = Depends(get_current_store),
) -> PagedResponse[JobResponse]:
    from sqlalchemy import func, select

    from fused_engine.storage.models import Job

    with store.get_sqlite_session() as session:
        q, cq = select(Job).order_by(Job.created_at.desc()), select(func.count(Job.id))
        if status:
            q, cq = q.where(Job.status == status), cq.where(Job.status == status)
        if kind:
            q, cq = q.where(Job.kind == kind), cq.where(Job.kind == kind)
        return paginate_stmt(session, q, cq, offset, limit, _job_to_response)


@router.get("/jobs/{job_id}", response_model=JobResponse, tags=["Jobs"], dependencies=[Depends(verify_token)])
def get_job(job_id: str, store: Any = Depends(get_current_store)) -> JobResponse:
    with store.get_sqlite_session() as session:
        return _job_to_response(_get_job_or_404(session, job_id))


@router.post(
    "/jobs/{job_id}/cancel", response_model=JobCancelResponse, tags=["Jobs"], dependencies=[Depends(verify_token)]
)
def cancel_job(job_id: str, store: Any = Depends(get_current_store)) -> JobCancelResponse:
    from fused_engine.jobs.manager import job_manager

    with store.get_sqlite_session() as session:
        j = _get_job_or_404(session, job_id)
        if j.status in ("done", "failed", "cancelled", "interrupted"):
            return JobCancelResponse(
                job_id=job_id, status=str(j.status), message="Job has already finished", cancelled=False
            )
    if job_manager.cancel_job(job_id):
        return JobCancelResponse(
            job_id=job_id, status="cancelled", message="Job cancellation requested", cancelled=True
        )
    with store.get_sqlite_session() as session:
        st = str(_get_job_or_404(session, job_id).status)
    done = st in ("done", "failed", "cancelled", "interrupted")
    return JobCancelResponse(
        job_id=job_id,
        status=st,
        message="Job has already finished" if done else "Failed to cancel job",
        cancelled=False,
    )


@router.post(
    "/jobs/{job_id}/resume",
    response_model=JobResumeResponse,
    status_code=status.HTTP_200_OK,
    tags=["Jobs"],
    dependencies=[Depends(verify_token)],
)
def resume_job(job_id: str, store: Any = Depends(get_current_store)) -> JobResumeResponse:
    from fused_engine.jobs.manager import job_manager

    try:
        resumed_id = job_manager.resume_job(store=store, job_id=job_id)
    except ValueError as e:
        sc = status.HTTP_404_NOT_FOUND if "not found" in str(e).lower() else status.HTTP_400_BAD_REQUEST
        raise HTTPException(status_code=sc, detail=str(e)) from e
    return JobResumeResponse(job_id=resumed_id, message="Job resumed and queued")
