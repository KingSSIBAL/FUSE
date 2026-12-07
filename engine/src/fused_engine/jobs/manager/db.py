"""SQLite job state transitions, boot recovery, and store matching helpers."""

from __future__ import annotations

import logging
from contextlib import suppress
from typing import TYPE_CHECKING, Any

from sqlalchemy import select

from fused_engine.jobs.context import _utc_now
from fused_engine.jobs.events import event_bus
from fused_engine.storage.database import retriable_uow
from fused_engine.storage.models import Job

if TYPE_CHECKING:
    import threading
    from collections.abc import Callable
    from datetime import datetime

    from fused_engine.storage.store import ProjectStore

logger = logging.getLogger("fused_engine.jobs.manager")
_DONE_STATES = ("done", "failed", "cancelled", "interrupted")


def _store_project_id(store: ProjectStore | None) -> str | None:
    p = getattr(store, "project_dir", None)
    return str(p) if p is not None else None


def _store_matches(target: ProjectStore, candidate: ProjectStore | None) -> bool:
    if candidate is None:
        return False
    if candidate is target:
        return True
    p1 = getattr(target, "project_dir", None)
    p2 = getattr(candidate, "project_dir", None)
    if p1 is not None and p2 is not None and str(p1) != ":memory:" and not getattr(target, "in_memory", False):
        return bool(p1 == p2)
    return False


@retriable_uow()
def _upsert_queued(store: ProjectStore, jid: str, kind: str, params: dict[str, Any]) -> None:
    with store.get_sqlite_session() as s:
        if (ex := s.get(Job, jid)) is not None:
            ex.kind = kind
            ex.params_json = params
            ex.status = "queued"
            ex.progress = 0.0
            ex.error = None
            ex.started_at = None
            ex.finished_at = None
            ex.eta_s = None
            s.add(ex)
        else:
            s.add(
                Job(
                    id=jid,
                    kind=kind,
                    params_json=params,
                    status="queued",
                    progress=0.0,
                    eta_s=None,
                    created_at=_utc_now(),
                )
            )


@retriable_uow()
def _cancel_in_db(store: ProjectStore, job_id: str) -> tuple[bool, str, float, bool]:
    with store.get_sqlite_session() as s:
        if (j := s.get(Job, job_id)) is None or j.status in _DONE_STATES:
            return False, "unknown", 0.0, False
        if j.status in ("queued", "pending"):
            j.status = "cancelled"
            j.error = "Cancelled while queued"
            j.finished_at = _utc_now()
            j.eta_s = None
            s.add(j)
            return True, j.kind, j.progress, True
        return True, j.kind, j.progress, False


@retriable_uow()
def _job_status_in_db(store: ProjectStore, job_id: str) -> str | None:
    with store.get_sqlite_session() as s:
        return str(j.status) if (j := s.get(Job, job_id)) is not None else None


def _cancel_queued_in_db(
    store: ProjectStore,
    job_id: str,
    *,
    cancel_in_db: Callable[[ProjectStore, str], tuple[bool, str, float, bool]] = _cancel_in_db,
) -> None:
    with suppress(Exception):
        ok, c_kind, c_prog, is_queued = cancel_in_db(store, job_id)
        if ok and is_queued:
            event_bus.publish_job_event(
                "job.cancelled",
                job_id,
                c_kind,
                c_prog,
                "Job cancelled while queued",
                project_id=_store_project_id(store),
            )


@retriable_uow()
def _mark_done(store: ProjectStore, jid: str, cancel_ev: threading.Event) -> bool:
    with store.get_sqlite_session() as sess:
        if (j := sess.get(Job, jid)) and j.status in ("cancelled", "interrupted"):
            return True
        if cancel_ev.is_set():
            if j:
                j.status = "cancelled"
                j.error = "Cancelled during completion"
                j.finished_at = _utc_now()
                j.eta_s = None
                sess.add(j)
            return True
        if j:
            j.status = "done"
            j.progress = 1.0
            j.finished_at = _utc_now()
            j.eta_s = None
            sess.add(j)
        return False


@retriable_uow()
def _queued_meta(store: ProjectStore, jid: str) -> tuple[bool, str, dict[str, Any]]:
    with store.get_sqlite_session() as sess:
        if (j := sess.get(Job, jid)) is not None and j.status == "queued":
            return True, j.kind, dict(j.params_json or {})
        return False, "unknown", {}


def _can_transition_job(j: Job | None, status: str, cancel_ev: threading.Event | None) -> bool:
    if j is None or (cancel_ev is not None and cancel_ev.is_set()):
        return False
    if status == "running":
        return j.status == "queued"
    return not (status == "failed" and j.status in ("cancelled", "done"))


@retriable_uow()
def _mark_job_status(
    store: ProjectStore,
    job_id: str,
    status: str,
    progress: float | None = None,
    error: str | None = None,
    started_at: datetime | None = None,
    finished_at: datetime | None = None,
    *,
    cancel_ev: threading.Event | None = None,
) -> bool:
    with store.get_sqlite_session() as s:
        if (j := s.get(Job, job_id)) is None or not _can_transition_job(j, status, cancel_ev):
            return False
        j.status = status
        if status in _DONE_STATES:
            j.eta_s = None
        for k, v in (
            ("progress", progress),
            ("error", error),
            ("started_at", started_at),
            ("finished_at", finished_at),
        ):
            if v is not None:
                setattr(j, k, v)
        s.add(j)
        return True


def boot_recover(store: ProjectStore) -> None:
    @retriable_uow()
    def _recover() -> list[str]:
        with store.get_sqlite_session() as s:
            ids: list[str] = []
            for j in s.execute(select(Job).where(Job.status.in_(["running", "queued", "pending"]))).scalars():
                ids.append(j.id)
                j.status = "interrupted" if j.status == "running" else "failed"
                j.error = "Process terminated unexpectedly during execution (engine process terminated or restarted)"
                j.finished_at = _utc_now()
                j.eta_s = None
                s.add(j)
            return ids

    ids = _recover()
    store.clean_orphan_spills()
    if ids:
        logger.info("Recovered %d orphaned jobs on boot", len(ids))
        msg = f"Recovered {len(ids)} orphaned jobs on engine restart"
    else:
        msg = "Engine restarted with no orphaned jobs"
    event_bus.publish_job_event(
        "engine.restarted", None, None, None, msg, project_id=_store_project_id(store), interrupted_jobs=ids
    )
