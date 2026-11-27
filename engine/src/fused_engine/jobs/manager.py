"""Serial FIFO Job Queue, background worker, boot recovery, and DuckDB interruption (G-01, F-03)."""

from __future__ import annotations

import importlib
import logging
import queue
import threading
from contextlib import contextmanager, suppress
from typing import TYPE_CHECKING, Any

import duckdb
from sqlalchemy import select

from fused_engine.cache import invalidate_cache_sync
from fused_engine.errors import FuseProblemError
from fused_engine.governor import LOW_MEMORY_THRESHOLD_BYTES
from fused_engine.jobs.context import JobCancelledException, JobContext, _set_thread_sleep_prevention, _utc_now
from fused_engine.jobs.events import event_bus
from fused_engine.logging import bind_context_vars, job_file_log_context, redact_sql_literals, scrub_pii_paths_and_tokens, unbind_context_vars
from fused_engine.storage.database import with_db_retry
from fused_engine.storage.models import Job, _uuid7_str

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from datetime import datetime

    from fused_engine.storage.store import ProjectStore

logger = logging.getLogger(__name__)
_ACTIVE_WAIT_TIMEOUT_S = 2.0
_RUNNER_GROUPS: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (("import", "ingest"), "fused_engine.ingest", "run_ingest_job"),
    (("profile",), "fused_engine.profile", "run_profile_job"),
    (("normalize",), "fused_engine.normalize", "run_normalize_job"),
    (("retrain_round", "train_retrain_round", "retrain"), "fused_engine.training", "run_retrain_round_job"),
    (("train", "training", "train_em", "tf_tables"), "fused_engine.training", "run_training_job"),
    (("predict", "score_full", "score_pool", "block"), "fused_engine.predict", "run_predict_job"),
    (("cluster", "graph_metrics"), "fused_engine.cluster.runner", "run_cluster_job"),
    (("export",), "fused_engine.export", "run_export_job"),
)
_EXACT_RUNNERS: dict[str, tuple[str, str]] = {k: (m, f) for ks, m, f in _RUNNER_GROUPS for k in ks}
_DONE_STATES = ("done", "failed", "cancelled", "interrupted")


def _resolve_runner(kind: str) -> Callable[[JobContext], Any] | None:
    if kind in ("incremental_match", "benchmark"):
        rem = "Restart the benchmark or incremental match job from the beginning."
        msg = f"Resuming '{kind}' jobs is not supported. {rem}"
        raise FuseProblemError(409, msg, title="Job Resume Unsupported", code="JOB_RESUME_UNSUPPORTED", remediation=rem)
    spec = _EXACT_RUNNERS.get(kind)
    if spec is None and kind.startswith("train_"):
        spec = ("fused_engine.training", "run_training_job")
    elif spec is None and kind.startswith("predict_"):
        spec = ("fused_engine.predict", "run_predict_job")
    if spec is not None:
        fn: Callable[[JobContext], Any] = getattr(importlib.import_module(spec[0]), spec[1])
        return fn
    return None


@with_db_retry()
def _upsert_queued(store: ProjectStore, jid: str, kind: str, params: dict[str, Any]) -> None:
    with store.get_sqlite_session() as s:
        if (ex := s.get(Job, jid)) is not None:
            ex.kind, ex.params_json, ex.status, ex.progress = kind, params, "queued", 0.0
            ex.error = ex.started_at = ex.finished_at = ex.eta_s = None
            s.add(ex)
        else:
            s.add(Job(id=jid, kind=kind, params_json=params, status="queued", progress=0.0, eta_s=None, created_at=_utc_now()))


@with_db_retry()
def _cancel_in_db(store: ProjectStore, job_id: str) -> tuple[bool, str, float, bool]:
    with store.get_sqlite_session() as s:
        if (j := s.get(Job, job_id)) is None or j.status in _DONE_STATES:
            return False, "unknown", 0.0, False
        if j.status in ("queued", "pending"):
            j.status, j.error, j.finished_at, j.eta_s = "cancelled", "Cancelled while queued", _utc_now(), None
            s.add(j)
            return True, j.kind, j.progress, True
        return True, j.kind, j.progress, False


def _cancel_queued_in_db(store: ProjectStore, job_id: str) -> None:
    with suppress(Exception):
        ok, c_kind, c_prog, is_queued = _cancel_in_db(store, job_id)
        if ok and is_queued:
            event_bus.publish_job_event("job.cancelled", job_id, c_kind, c_prog, "Job cancelled while queued")


@with_db_retry()
def _mark_done(store: ProjectStore, jid: str, cancel_ev: threading.Event) -> bool:
    with store.get_sqlite_session() as sess:
        if (j := sess.get(Job, jid)) and j.status in ("cancelled", "interrupted"):
            return True
        if cancel_ev.is_set():
            if j:
                j.status, j.error, j.finished_at, j.eta_s = ("cancelled", "Cancelled during completion", _utc_now(), None)
                sess.add(j)
            return True
        if j:
            j.status, j.progress, j.finished_at, j.eta_s = "done", 1.0, _utc_now(), None
            sess.add(j)
        return False


@with_db_retry()
def _queued_meta(store: ProjectStore, jid: str) -> tuple[bool, str, dict[str, Any]]:
    with store.get_sqlite_session() as sess:
        if (j := sess.get(Job, jid)) is not None and j.status == "queued":
            return True, j.kind, dict(j.params_json or {})
        return False, "unknown", {}


def _emit_cancelled(mgr: JobManager, store: ProjectStore, ctx: JobContext, msg: str) -> None:
    logger.info("Job %s cancelled %s", ctx.job_id, msg if msg.startswith("via") else f"({msg})")
    ctx.cleanup()
    with suppress(Exception):
        invalidate_cache_sync()
    mgr._mark_job_status(store, ctx.job_id, "cancelled", finished_at=_utc_now())
    m = f"Job {ctx.job_id} was cancelled ({msg})"
    _set_thread_sleep_prevention(False)
    mgr._cleanup_active(ctx.job_id, ctx.cancel_flag)
    event_bus.publish_job_event("job.cancelled", ctx.job_id, ctx.kind, ctx._last_progress, m)


def _format_job_error(exc: Exception) -> str:
    if any(c.__name__ == "IngestReaderError" for c in type(exc).__mro__):
        return scrub_pii_paths_and_tokens(str(exc))
    return redact_sql_literals(str(exc))


def _execute_ctx(mgr: JobManager, store: ProjectStore, ctx: JobContext, runner: Callable[[JobContext], Any], cancel_ev: threading.Event) -> None:
    bind_context_vars(job_id=ctx.job_id)
    _set_thread_sleep_prevention(True)
    with job_file_log_context(store.logs_dir, ctx.job_id):
        try:
            logger.info("Starting job %s (kind=%s)", ctx.job_id, ctx.kind)
            ctx.check_cancelled()
            runner(ctx)
            with mgr._lock:
                cancelled = ctx.is_cancelled() or cancel_ev.is_set()
            if not cancelled:
                ctx.cleanup()
                with suppress(Exception):
                    invalidate_cache_sync()
                cancelled = _mark_done(store, ctx.job_id, cancel_ev)
            if cancelled:
                _emit_cancelled(mgr, store, ctx, "during execution")
            else:
                logger.info("Completed job %s (kind=%s)", ctx.job_id, ctx.kind)
                m = f"Job {ctx.job_id} completed successfully"
                _set_thread_sleep_prevention(False)
                mgr._cleanup_active(ctx.job_id, cancel_ev)
                event_bus.publish_job_event("job.done", ctx.job_id, ctx.kind, 1.0, m)
        except (JobCancelledException, duckdb.InterruptException):
            _emit_cancelled(mgr, store, ctx, "via interruption")
        except Exception as exc:
            safe_err = _format_job_error(exc)
            if ctx.is_cancelled() or isinstance(exc, duckdb.InterruptException):
                _emit_cancelled(mgr, store, ctx, f"caught exception: {safe_err}")
            else:
                logger.exception("Job %s failed: %s", ctx.job_id, exc)
                ctx.cleanup()
                with suppress(Exception):
                    invalidate_cache_sync()
                mgr._mark_job_status(store, ctx.job_id, "failed", error=safe_err, finished_at=_utc_now())
                m = f"Job {ctx.job_id} failed: {safe_err}"
                _set_thread_sleep_prevention(False)
                mgr._cleanup_active(ctx.job_id, cancel_ev)
                event_bus.publish_job_event("job.failed", ctx.job_id, ctx.kind, ctx._last_progress, m, error=safe_err)
        finally:
            ctx.cleanup()
            with suppress(Exception):
                invalidate_cache_sync()
            _set_thread_sleep_prevention(False)
            mgr._cleanup_active(ctx.job_id, cancel_ev)
            unbind_context_vars("job_id")


def boot_recover(store: ProjectStore) -> None:
    store.clean_orphan_spills()

    @with_db_retry()
    def _recover() -> list[str]:
        with store.get_sqlite_session() as s:
            ids: list[str] = []
            for j in s.execute(select(Job).where(Job.status.in_(["running", "queued", "pending"]))).scalars():
                ids.append(j.id)
                j.status = "interrupted" if j.status == "running" else "failed"
                j.error = "Process terminated unexpectedly during execution (engine process terminated or restarted)"
                j.finished_at, j.eta_s = _utc_now(), None
                s.add(j)
            return ids

    if ids := _recover():
        logger.info("Recovered %d orphaned jobs on boot", len(ids))
        msg = f"Recovered {len(ids)} orphaned jobs on engine restart"
        event_bus.publish_job_event("engine.restarted", None, None, None, msg, interrupted_jobs=ids)


def _store_matches(target: ProjectStore, candidate: ProjectStore | None) -> bool:
    if candidate is None:
        return False
    if candidate is target:
        return True
    p1, p2 = getattr(target, "project_dir", None), getattr(candidate, "project_dir", None)
    if p1 is not None and p2 is not None and str(p1) != ":memory:" and not getattr(target, "in_memory", False):
        return bool(p1 == p2)
    return False


class JobManager:
    def __init__(self, *, work_queue: queue.Queue[tuple[str, Callable[[JobContext], Any], ProjectStore, threading.Event]] | None = None, active_wait_timeout_s: float | None = None) -> None:
        self._work_queue: queue.Queue[tuple[str, Callable[[JobContext], Any], ProjectStore, threading.Event]] = work_queue if work_queue is not None else queue.Queue()
        self._active_wait_timeout_s = active_wait_timeout_s
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._cancel_events: dict[str, threading.Event] = {}
        self._job_stores: dict[str, ProjectStore] = {}
        self._pending_ids: set[str] = set()
        self._active_ctx: JobContext | None = None
        self._worker_thread: threading.Thread | None = None

    def _effective_wait_timeout(self) -> float:
        return self._active_wait_timeout_s if self._active_wait_timeout_s is not None else _ACTIVE_WAIT_TIMEOUT_S

    def _is_id_free(self, job_id: str) -> bool:
        return job_id not in self._job_stores and job_id not in self._pending_ids and (self._active_ctx is None or self._active_ctx.job_id != job_id)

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
    def _reserve_id(self, job_id: str) -> Iterator[None]:
        with self._condition:
            if not self._condition.wait_for(lambda: self._is_id_free(job_id), timeout=self._effective_wait_timeout()):
                raise FuseProblemError(409, f"Job '{job_id}' is currently active or queued.", code="JOB_ALREADY_ACTIVE", remediation="Wait for the previous job to finish or cancel it before resubmitting.")
            self._pending_ids.add(job_id)
        try:
            yield
        finally:
            with self._condition:
                self._pending_ids.discard(job_id)
                self._condition.notify_all()

    @property
    def _active_context(self) -> JobContext | None:
        return self._active_ctx

    @_active_context.setter
    def _active_context(self, ctx: JobContext | None) -> None:
        self._active_ctx = ctx
        with self._lock:
            self._condition.notify_all()

    def boot_recover(self, store: ProjectStore) -> None:
        boot_recover(store)

    def has_store_jobs(self, store: ProjectStore) -> bool:
        with self._condition:
            return any(_store_matches(store, st) for st in self._job_stores.values()) or bool(self._active_ctx and _store_matches(store, self._active_ctx.store))

    def cancel_store_jobs(self, store: ProjectStore, timeout: float = 2.0) -> bool:
        with self._condition:
            jids = [jid for jid, st in self._job_stores.items() if _store_matches(store, st)]
            if self._active_ctx and _store_matches(store, self._active_ctx.store) and self._active_ctx.job_id not in jids:
                jids.append(self._active_ctx.job_id)
        for jid in jids:
            self.cancel_job(jid)
        with self._condition:
            drained = self._condition.wait_for(lambda: not self.has_store_jobs(store), timeout=timeout)
        if not drained:
            logger.warning("Timed out after %.2fs waiting for store jobs to drain", timeout)
        return drained

    def resume_job(self, store: ProjectStore, job_id: str) -> str:
        @with_db_retry()
        def _validate() -> tuple[str, dict[str, Any], Callable[[JobContext], Any]]:
            with store.get_sqlite_session() as s:
                if (job := s.get(Job, job_id)) is None:
                    raise ValueError(f"Job '{job_id}' not found")
                if job.status not in ("interrupted", "failed", "cancelled"):
                    msg = f"Cannot resume job '{job_id}' with status '{job.status}'. "
                    raise ValueError(msg + "Only interrupted, failed, or cancelled jobs can be resumed.")
                kind, params = job.kind, dict(job.params_json or {})
                if (runner := _resolve_runner(kind)) is None:
                    raise ValueError(f"No runner registered for job kind '{kind}'")
                job.status, job.progress = "queued", 0.0
                job.error = job.started_at = job.finished_at = job.eta_s = None
                return kind, params, runner

        with self._reserve_id(job_id):
            kind, params, runner = _validate()
            return self._enqueue(job_id, kind, params, runner, store)

    def _worker_loop(self, stop_ev: threading.Event) -> None:  # noqa: C901  # ponytail: split when next touched
        while not stop_ev.is_set():
            try:
                jid, runner, store, cancel_ev = self._work_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if stop_ev.is_set() or not jid:
                break
            kind = "unknown"
            try:
                with self._lock:
                    is_current = self._cancel_events.get(jid) is cancel_ev
                    is_cancelled = cancel_ev.is_set()
                if is_cancelled:
                    if is_current:
                        _cancel_queued_in_db(store, jid)
                    self._cleanup_active(jid, cancel_ev)
                    continue
                ok, kind, params = _queued_meta(store, jid)
                if not ok:
                    self._cleanup_active(jid, cancel_ev)
                    continue
                with suppress(Exception):
                    store.apply_governor_limits()
                if store.governor.is_low_memory():
                    invalidate_cache_sync()
                    event_bus.publish_job_event("governor.low_memory", jid, kind, 0.0, "Available system memory below threshold", available_bytes=store.governor.get_memory_info().available_bytes, threshold_bytes=LOW_MEMORY_THRESHOLD_BYTES)
                ctx = JobContext(job_id=jid, kind=kind, params=params, store=store, cancel_flag=cancel_ev)
                with self._lock:
                    is_current = self._cancel_events.get(jid) is cancel_ev
                    should_cancel = cancel_ev.is_set()
                    started = is_current and not should_cancel and self._mark_job_status(store, jid, "running", started_at=_utc_now())
                    if started:
                        self._active_context = ctx
                if not started:
                    if should_cancel and is_current:
                        _cancel_queued_in_db(store, jid)
                    self._cleanup_active(jid, cancel_ev)
                    continue
                event_bus.publish_job_event("job.started", jid, kind, 0.0, f"Job {jid} started")
                _execute_ctx(self, store, ctx, runner, cancel_ev)
            except Exception as exc:
                logger.exception("Unexpected error in JobWorker loop for job %s: %s", jid, exc)
                err = f"Internal worker loop error: {redact_sql_literals(str(exc))}"
                emit_failed = True
                with suppress(Exception):
                    emit_failed = self._mark_job_status(store, jid, "failed", error=err, finished_at=_utc_now())
                if emit_failed:
                    with suppress(Exception):
                        event_bus.publish_job_event("job.failed", jid, kind, 0.0, f"Job {jid} failed: {err}", error=err)
                self._cleanup_active(jid, cancel_ev)

    def _ensure_worker_alive(self) -> None:
        with self._lock:
            if self._worker_thread is None or not self._worker_thread.is_alive():
                stop_ev = threading.Event()
                self._stop_event = stop_ev
                self._worker_thread = threading.Thread(target=self._worker_loop, args=(stop_ev,), daemon=True, name="JobWorker")
                self._worker_thread.start()

    def _enqueue(self, job_id: str, kind: str, params: dict[str, Any], runner: Callable[[JobContext], Any], store: ProjectStore) -> str:
        cancel_ev = threading.Event()
        try:
            self._ensure_worker_alive()
            with self._condition:
                self._cancel_events[job_id], self._job_stores[job_id] = cancel_ev, store
            event_bus.publish_job_event("job.queued", job_id, kind, 0.0, f"Job {job_id} queued", params=params)
            self._work_queue.put((job_id, runner, store, cancel_ev))
        except Exception as exc:
            with suppress(Exception):
                self._mark_job_status(store, job_id, "failed", error=redact_sql_literals(str(exc)), finished_at=_utc_now())
            self._cleanup_active(job_id, cancel_ev)
            raise
        return job_id

    def submit_job(self, store: ProjectStore, kind: str, params: dict[str, Any], runner: Callable[[JobContext], Any], job_id: str | None = None) -> str:
        actual_id = job_id or _uuid7_str()
        with self._reserve_id(actual_id):
            _upsert_queued(store, actual_id, kind, params)
            return self._enqueue(actual_id, kind, params, runner, store)

    def cancel_job(self, job_id: str) -> bool:  # noqa: C901  # ponytail: split when next touched
        with self._lock:
            active_ctx = self._active_ctx if self._active_ctx and self._active_ctx.job_id == job_id else None
            store = self._job_stores.get(job_id) or (active_ctx.store if active_ctx else None)
            cancel_ev = self._cancel_events.get(job_id)
            if cancel_ev:
                cancel_ev.set()
        if store is None:
            return False
        try:
            ok, c_kind, c_prog, is_queued = _cancel_in_db(store, job_id)
        except Exception as exc:
            logger.warning("Error cancelling job %s in SQLite: %s", job_id, exc)
            return False
        if not ok:
            return False
        if cancel_ev:
            cancel_ev.set()
        if is_queued:
            self._cleanup_active(job_id, cancel_ev)
            event_bus.publish_job_event("job.cancelled", job_id, c_kind, c_prog, "Job cancelled while queued")
            return True
        with self._lock:
            if self._active_ctx and self._active_ctx.job_id == job_id:
                active_ctx = self._active_ctx
        if active_ctx:
            active_ctx.cancel()
        return True

    def shutdown(self) -> None:
        with self._lock:
            jids = list(self._job_stores)
            if self._active_ctx and self._active_ctx.job_id not in jids:
                jids.append(self._active_ctx.job_id)
            worker = self._worker_thread
            stop_ev = self._stop_event
        for jid in jids:
            self.cancel_job(jid)
        stop_ev.set()
        if worker is not None and worker.is_alive():
            self._work_queue.put(("", lambda _c: None, None, threading.Event()))  # type: ignore[arg-type]
            worker.join(timeout=self._effective_wait_timeout())
        with self._lock:
            while True:
                try:
                    self._work_queue.get_nowait()
                except queue.Empty:
                    break
            self._job_stores.clear()
            self._cancel_events.clear()
            self._pending_ids.clear()
            self._active_context = None
            self._worker_thread = None

    def _cleanup_active(self, job_id: str, expected_cancel_ev: threading.Event | None = None) -> None:
        with self._condition:
            if expected_cancel_ev is not None and self._cancel_events.get(job_id) is not expected_cancel_ev:
                return
            if self._active_ctx and self._active_ctx.job_id == job_id:
                self._active_ctx = None
            self._cancel_events.pop(job_id, None)
            self._job_stores.pop(job_id, None)
            self._condition.notify_all()

    @with_db_retry()
    def _mark_job_status(self, store: ProjectStore, job_id: str, status: str, progress: float | None = None, error: str | None = None, started_at: datetime | None = None, finished_at: datetime | None = None) -> bool:
        with store.get_sqlite_session() as s:
            j = s.get(Job, job_id)
            bad = (status == "running" and j and j.status in ("cancelled", "done", "failed")) or (status == "failed" and j and j.status in ("cancelled", "done"))
            if j is None or bad:
                return False
            j.status = status
            if status in _DONE_STATES:
                j.eta_s = None
            for k, v in (("progress", progress), ("error", error), ("started_at", started_at), ("finished_at", finished_at)):
                if v is not None:
                    setattr(j, k, v)
            s.add(j)
            return True


job_manager = JobManager()
__all__ = ["JobCancelledException", "JobContext", "JobManager", "boot_recover", "job_manager"]
