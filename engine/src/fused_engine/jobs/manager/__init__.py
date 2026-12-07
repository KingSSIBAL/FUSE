"""Serial FIFO Job Queue, background worker, boot recovery, and DuckDB interruption (G-01, F-03)."""

from __future__ import annotations

import logging
import queue
import threading
from contextlib import contextmanager, suppress
from typing import TYPE_CHECKING, Any

from fused_engine.cache import invalidate_cache_sync as invalidate_cache_sync
from fused_engine.errors import FuseProblemError
from fused_engine.jobs.context import JobCancelledException, JobContext, _utc_now
from fused_engine.jobs.context import _set_thread_sleep_prevention as _set_thread_sleep_prevention
from fused_engine.jobs.events import event_bus
from fused_engine.jobs.manager.db import (
    _can_transition_job,
    _cancel_queued_in_db,
    _job_status_in_db,
    _mark_job_status,
    _store_project_id,
    boot_recover,
)
from fused_engine.jobs.manager.db import _cancel_in_db as _cancel_in_db
from fused_engine.jobs.manager.db import _mark_done as _mark_done
from fused_engine.jobs.manager.db import _queued_meta as _queued_meta
from fused_engine.jobs.manager.db import _store_matches as _store_matches
from fused_engine.jobs.manager.db import _upsert_queued as _upsert_queued
from fused_engine.jobs.manager.execution import _activate_job_context, _run_worker_item
from fused_engine.jobs.manager.execution import _resolve_runner as _resolve_runner
from fused_engine.logging import redact_sql_literals
from fused_engine.storage.database import retriable_uow
from fused_engine.storage.models import Job, _uuid7_str
from fused_engine.storage.store import ProjectStoreClosedError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from datetime import datetime

    from fused_engine.schemas.common import JobContext as JobContextProtocol
    from fused_engine.storage.store import ProjectStore

    type WorkQueueItem = tuple[str, Callable[[JobContext], Any], ProjectStore, threading.Event]

logger = logging.getLogger(__name__)
# Must stay well below Rust Supervisor::GRACEFUL_SHUTDOWN_WAIT (6s) to leave headroom for SQLite WAL truncation.
_ACTIVE_WAIT_TIMEOUT_S = 2.0


class JobManager:
    def __init__(
        self, *, work_queue: queue.Queue[WorkQueueItem | None] | None = None, active_wait_timeout_s: float | None = None
    ) -> None:
        self._work_queue: queue.Queue[WorkQueueItem | None] = work_queue if work_queue is not None else queue.Queue()
        self._active_wait_timeout_s = active_wait_timeout_s
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._shutdown_in_progress = False
        self._shutdown_permanent = False
        self._cancel_events: dict[str, threading.Event] = {}
        self._job_stores: dict[str, ProjectStore] = {}
        self._pending_ids: set[str] = set()
        self._pending_stores: dict[str, ProjectStore] = {}
        self._closing_stores: set[int] = set()
        self._active_ctx: JobContextProtocol | None = None
        self._worker_thread: threading.Thread | None = None

    @property
    def _shutting_down(self) -> bool:
        return self._shutdown_in_progress or self._shutdown_permanent

    def reset(self) -> None:
        with self._condition:
            self._shutdown_permanent = False
            self._condition.notify_all()

    def _ensure_accepting(self, store: ProjectStore) -> None:
        if self._shutting_down:
            raise FuseProblemError(
                409,
                "Job manager is shutting down.",
                code="JOB_WORKER_SHUTTING_DOWN",
                remediation="Wait for shutdown to finish or restart the engine before submitting a new job.",
            )
        if getattr(store, "_closed", False) or id(store) in self._closing_stores:
            raise ProjectStoreClosedError(f"ProjectStore is closed or closing: {store.project_dir}")

    @contextmanager
    def closing_store(self, store: ProjectStore | None) -> Iterator[None]:
        if store is None:
            yield
            return
        sid = id(store)
        with self._condition:
            self._closing_stores.add(sid)
        try:
            yield
        finally:
            with self._condition:
                self._closing_stores.discard(sid)
                self._condition.notify_all()

    def _effective_wait_timeout(self) -> float:
        return self._active_wait_timeout_s if self._active_wait_timeout_s is not None else _ACTIVE_WAIT_TIMEOUT_S

    def _is_id_free(self, job_id: str) -> bool:
        return (
            job_id not in self._job_stores
            and job_id not in self._pending_ids
            and (self._active_ctx is None or self._active_ctx.job_id != job_id)
        )

    def is_job_id_free(self, job_id: str) -> bool:
        with self._lock:
            return self._is_id_free(job_id)

    def is_job_tracked(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._job_stores or (self._active_ctx is not None and self._active_ctx.job_id == job_id)

    def pending_queue_size(self) -> int:
        return self._work_queue.qsize()

    def wait_for_job_idle(self, job_id: str, timeout: float = 5.0) -> bool:
        with self._condition:
            return self._condition.wait_for(lambda: self._is_id_free(job_id), timeout=timeout)

    def wait_for_store_idle(self, store: ProjectStore, timeout: float = 5.0) -> bool:
        with self._condition:
            return self._condition.wait_for(lambda: not self.has_store_jobs(store), timeout=timeout)

    def signal_cancel_flag(self, job_id: str) -> bool:
        with self._lock:
            if (ev := self._cancel_events.get(job_id)) is not None:
                ev.set()
                return True
            return False

    @contextmanager
    def _reserve_id(self, job_id: str, store: ProjectStore) -> Iterator[None]:
        with self._condition:
            self._ensure_accepting(store)
            if not self._condition.wait_for(
                lambda: self._shutting_down or self._is_id_free(job_id), timeout=self._effective_wait_timeout()
            ):
                raise FuseProblemError(
                    409,
                    f"Job '{job_id}' is currently active or queued.",
                    code="JOB_ALREADY_ACTIVE",
                    remediation="Wait for the previous job to finish or cancel it before resubmitting.",
                )
            self._ensure_accepting(store)
            self._pending_ids.add(job_id)
            self._pending_stores[job_id] = store
        try:
            yield
        finally:
            with self._condition:
                self._pending_ids.discard(job_id)
                self._pending_stores.pop(job_id, None)
                self._condition.notify_all()

    @property
    def _active_context(self) -> JobContextProtocol | None:
        return self._active_ctx

    @_active_context.setter
    def _active_context(self, ctx: JobContextProtocol | None) -> None:
        self._active_ctx = ctx
        with self._lock:
            self._condition.notify_all()

    def has_store_jobs(self, store: ProjectStore) -> bool:
        with self._condition:
            return (
                any(_store_matches(store, st) for st in self._job_stores.values())
                or any(_store_matches(store, st) for st in self._pending_stores.values())
                or bool(self._active_ctx and _store_matches(store, self._active_ctx.store))
            )

    def cancel_store_jobs(self, store: ProjectStore, timeout: float = 2.0) -> bool:
        with self._condition:
            jids = [jid for jid, st in self._job_stores.items() if _store_matches(store, st)]
            if (
                self._active_ctx
                and _store_matches(store, self._active_ctx.store)
                and self._active_ctx.job_id not in jids
            ):
                jids.append(self._active_ctx.job_id)
        for jid in jids:
            self.cancel_job(jid)
        with self._condition:
            drained = self._condition.wait_for(lambda: not self.has_store_jobs(store), timeout=timeout)
        if not drained:
            logger.warning("Timed out after %.2fs waiting for store jobs to drain", timeout)
        return drained

    def resume_job(self, store: ProjectStore, job_id: str) -> str:
        @retriable_uow()
        def _validate() -> tuple[str, dict[str, Any], Callable[[JobContext], Any]]:
            with store.get_sqlite_session() as s:
                if (job := s.get(Job, job_id)) is None:
                    raise ValueError(f"Job '{job_id}' not found")
                if job.status not in ("interrupted", "failed", "cancelled"):
                    msg = f"Cannot resume job '{job_id}' with status '{job.status}'. "
                    raise ValueError(msg + "Only interrupted, failed, or cancelled jobs can be resumed.")
                kind = job.kind
                params = dict(job.params_json or {})
                if (runner := _resolve_runner(kind, params)) is None:
                    raise ValueError(f"No runner registered for job kind '{kind}'")
                job.status = "queued"
                job.progress = 0.0
                job.error = None
                job.started_at = None
                job.finished_at = None
                job.eta_s = None
                return kind, params, runner

        with self._reserve_id(job_id, store):
            kind, params, runner = _validate()
            return self._enqueue(job_id, kind, params, runner, store)

    def _activate_job_context(
        self, store: ProjectStore, jid: str, kind: str, params: dict[str, Any], cancel_ev: threading.Event
    ) -> JobContext | None:
        return _activate_job_context(self, store, jid, kind, params, cancel_ev, cancel_in_db=_cancel_in_db)

    def _run_worker_item(
        self, jid: str, runner: Callable[[JobContext], Any], store: ProjectStore, cancel_ev: threading.Event
    ) -> None:
        _run_worker_item(self, jid, runner, store, cancel_ev, cancel_in_db=_cancel_in_db, mark_done=_mark_done)

    def _worker_loop(self, stop_ev: threading.Event) -> None:
        while not stop_ev.is_set():
            try:
                item = self._work_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if item is None or stop_ev.is_set():
                break
            jid, runner, store, cancel_ev = item
            if not jid:
                break
            self._run_worker_item(jid, runner, store, cancel_ev)

    def _ensure_worker_alive(self) -> None:
        with self._lock:
            if self._shutting_down:
                raise FuseProblemError(
                    409,
                    "Job manager is shutting down.",
                    code="JOB_WORKER_SHUTTING_DOWN",
                    remediation="Wait for shutdown to finish or restart the engine before submitting a new job.",
                )
            existing = self._worker_thread
            stopping = self._stop_event.is_set()
        if existing is not None and existing.is_alive() and stopping and existing is not threading.current_thread():
            existing.join(timeout=self._effective_wait_timeout())
        with self._lock:
            if self._shutting_down:
                raise FuseProblemError(
                    409,
                    "Job manager is shutting down.",
                    code="JOB_WORKER_SHUTTING_DOWN",
                    remediation="Wait for shutdown to finish or restart the engine before submitting a new job.",
                )
            if self._worker_thread is not None and self._worker_thread.is_alive():
                if self._stop_event.is_set():
                    raise FuseProblemError(
                        409,
                        "Previous worker thread is still shutting down.",
                        code="JOB_WORKER_SHUTTING_DOWN",
                        remediation="Wait for the cancelled job to finish shutting down before submitting a new job.",
                    )
                return
            stop_ev = threading.Event()
            self._stop_event = stop_ev
            self._worker_thread = threading.Thread(
                target=self._worker_loop, args=(stop_ev,), daemon=True, name="JobWorker"
            )
            self._worker_thread.start()

    def _enqueue(
        self, job_id: str, kind: str, params: dict[str, Any], runner: Callable[[JobContext], Any], store: ProjectStore
    ) -> str:
        cancel_ev = threading.Event()
        try:
            with self._condition:
                self._ensure_accepting(store)
            self._ensure_worker_alive()
            with self._condition:
                self._ensure_accepting(store)
                self._cancel_events[job_id] = cancel_ev
                self._job_stores[job_id] = store
                self._work_queue.put((job_id, runner, store, cancel_ev))
            event_bus.publish_job_event(
                "job.queued",
                job_id,
                kind,
                0.0,
                f"Job {job_id} queued",
                project_id=_store_project_id(store),
                params=params,
            )
        except Exception as exc:
            with suppress(Exception):
                self._mark_job_status(
                    store, job_id, "failed", error=redact_sql_literals(str(exc)), finished_at=_utc_now()
                )
            self._cleanup_active(job_id, cancel_ev)
            raise
        return job_id

    def submit_job(
        self,
        store: ProjectStore,
        kind: str,
        params: dict[str, Any],
        runner: Callable[[JobContext], Any],
        job_id: str | None = None,
    ) -> str:
        actual_id = job_id or _uuid7_str()
        with self._reserve_id(actual_id, store):
            _upsert_queued(store, actual_id, kind, params)
            return self._enqueue(actual_id, kind, params, runner, store)

    def _lookup_cancel_target(
        self, job_id: str
    ) -> tuple[ProjectStore | None, threading.Event | None, JobContextProtocol | None, bool]:
        with self._lock:
            active_ctx = self._active_ctx if self._active_ctx and self._active_ctx.job_id == job_id else None
            store = self._job_stores.get(job_id) or (active_ctx.store if active_ctx else None)
            cancel_ev = self._cancel_events.get(job_id)
            claimed_cancel = bool(cancel_ev is not None and not cancel_ev.is_set())
            if cancel_ev is not None:
                cancel_ev.set()
            return store, cancel_ev, active_ctx, claimed_cancel

    def _finish_running_cancel(self, job_id: str, active_ctx: JobContextProtocol | None) -> None:
        with self._lock:
            if self._active_ctx and self._active_ctx.job_id == job_id:
                active_ctx = self._active_ctx
        if active_ctx:
            active_ctx.cancel()

    def cancel_job(self, job_id: str) -> bool:
        store, cancel_ev, active_ctx, claimed_cancel = self._lookup_cancel_target(job_id)
        if store is None:
            return False
        try:
            ok, c_kind, c_prog, is_queued = _cancel_in_db(store, job_id)
        except Exception as exc:
            logger.warning("Error cancelling job %s in SQLite: %s", job_id, exc)
            return False
        if not ok:
            if claimed_cancel:
                with suppress(Exception):
                    return _job_status_in_db(store, job_id) == "cancelled"
            return False
        if cancel_ev:
            cancel_ev.set()
        if is_queued:
            self._cleanup_active(job_id, cancel_ev)
            event_bus.publish_job_event(
                "job.cancelled",
                job_id,
                c_kind,
                c_prog,
                "Job cancelled while queued",
                project_id=_store_project_id(store),
            )
            return True
        self._finish_running_cancel(job_id, active_ctx)
        return True

    def _drain_pending_queue(self) -> list[tuple[str, ProjectStore, threading.Event]]:
        drained: list[tuple[str, ProjectStore, threading.Event]] = []
        while True:
            try:
                item = self._work_queue.get_nowait()
                if item is not None:
                    q_jid, _, q_store, q_ev = item
                    if q_jid:
                        drained.append((q_jid, q_store, q_ev))
            except queue.Empty:
                return drained

    def _cancel_drained_queue(self) -> None:
        for q_jid, q_store, q_ev in self._drain_pending_queue():
            q_ev.set()
            if q_store is not None:
                _cancel_queued_in_db(q_store, q_jid, cancel_in_db=_cancel_in_db)
            self._cleanup_active(q_jid, q_ev)

    def shutdown(self, *, permanent: bool = False) -> None:
        with self._condition:
            self._shutdown_in_progress = True
            if permanent:
                self._shutdown_permanent = True
            jids = list(self._job_stores)
            if self._active_ctx and self._active_ctx.job_id not in jids:
                jids.append(self._active_ctx.job_id)
            worker = self._worker_thread
            stop_ev = self._stop_event
            stop_ev.set()
        try:
            for jid in jids:
                self.cancel_job(jid)
            if worker is not None and worker.is_alive():
                self._work_queue.put(None)
                worker.join(timeout=self._effective_wait_timeout())
            self._cancel_drained_queue()
            with self._condition:
                if worker is not None and worker.is_alive():
                    logger.warning(
                        "JobWorker thread did not exit within %.2fs shutdown timeout; retaining active tracking until exit",
                        self._effective_wait_timeout(),
                    )
                    return
                self._job_stores.clear()
                self._cancel_events.clear()
                self._pending_ids.clear()
                self._pending_stores.clear()
                self._active_ctx = None
                self._worker_thread = None
                if not permanent:
                    self._shutdown_permanent = False
        finally:
            with self._condition:
                self._shutdown_in_progress = False
                self._condition.notify_all()

    def _cleanup_active(self, job_id: str, expected_cancel_ev: threading.Event | None = None) -> None:
        with self._condition:
            if expected_cancel_ev is not None and self._cancel_events.get(job_id) is not expected_cancel_ev:
                return
            if self._active_ctx and self._active_ctx.job_id == job_id:
                self._active_ctx = None
            self._cancel_events.pop(job_id, None)
            self._job_stores.pop(job_id, None)
            self._condition.notify_all()

    @staticmethod
    def _can_transition_job(j: Job | None, status: str, cancel_ev: threading.Event | None) -> bool:
        return _can_transition_job(j, status, cancel_ev)

    def _mark_job_status(
        self,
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
        return _mark_job_status(
            store,
            job_id,
            status,
            progress=progress,
            error=error,
            started_at=started_at,
            finished_at=finished_at,
            cancel_ev=cancel_ev,
        )


job_manager = JobManager()
__all__ = ["JobCancelledException", "JobContext", "JobManager", "boot_recover", "job_manager"]
