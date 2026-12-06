"""Serial FIFO Job Queue, background worker, boot recovery, and DuckDB interruption (G-01, F-03)."""

from __future__ import annotations

import importlib
import logging
import queue
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, suppress
from typing import TYPE_CHECKING, Any

import duckdb
from sqlalchemy import select

from fused_engine.cache import invalidate_cache_sync
from fused_engine.errors import FuseProblemError
from fused_engine.governor import LOW_MEMORY_THRESHOLD_BYTES
from fused_engine.jobs.context import JobCancelledException, JobContext, _set_thread_sleep_prevention, _utc_now
from fused_engine.jobs.events import event_bus
from fused_engine.logging import (
    bind_context_vars,
    job_file_log_context,
    redact_sql_literals,
    scrub_pii_paths_and_tokens,
    unbind_context_vars,
)
from fused_engine.storage.database import retriable_uow
from fused_engine.storage.models import Job, _uuid7_str
from fused_engine.storage.store import ProjectStoreClosedError

if TYPE_CHECKING:
    from datetime import datetime

    from fused_engine.storage.store import ProjectStore

logger = logging.getLogger(__name__)
# Must stay well below Rust Supervisor::GRACEFUL_SHUTDOWN_WAIT (6s) to leave headroom for SQLite WAL truncation.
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


def _is_weighted_clusters_export(params: Mapping[str, Any] | None) -> bool:
    return (
        isinstance(params, Mapping)
        and params.get("table_name") is None
        and params.get("export_type") in (None, "clusters", "excel")
    )


def _resolve_runner(kind: str, params: Mapping[str, Any] | None = None) -> Callable[[JobContext], Any] | None:
    if kind in ("incremental_match", "benchmark"):
        rem = "Restart the benchmark or incremental match job from the beginning."
        msg = f"Resuming '{kind}' jobs is not supported. {rem}"
        raise FuseProblemError(409, msg, title="Job Resume Unsupported", code="JOB_RESUME_UNSUPPORTED", remediation=rem)
    if kind == "export" and _is_weighted_clusters_export(params):
        exp_mod = importlib.import_module("fused_engine.export")
        # ponytail: fallback to api.routers.outputs until Wave 2 moves execute_clusters_export_job into export.py
        target_mod = (
            "fused_engine.export"
            if hasattr(exp_mod, "execute_clusters_export_job")
            else "fused_engine.api.routers.outputs"
        )
        spec: tuple[str, str] | None = (target_mod, "execute_clusters_export_job")
    else:
        spec = _EXACT_RUNNERS.get(kind)
    if spec is None and kind.startswith("train_"):
        spec = ("fused_engine.training", "run_training_job")
    elif spec is None and kind.startswith("predict_"):
        spec = ("fused_engine.predict", "run_predict_job")
    if spec is not None:
        fn: Callable[[JobContext], Any] = getattr(importlib.import_module(spec[0]), spec[1])
        return fn
    return None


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


def _store_project_id(store: ProjectStore | None) -> str | None:
    p = getattr(store, "project_dir", None)
    return str(p) if p is not None else None


@retriable_uow()
def _job_status_in_db(store: ProjectStore, job_id: str) -> str | None:
    with store.get_sqlite_session() as s:
        return str(j.status) if (j := s.get(Job, job_id)) is not None else None


def _cancel_queued_in_db(store: ProjectStore, job_id: str) -> None:
    with suppress(Exception):
        ok, c_kind, c_prog, is_queued = _cancel_in_db(store, job_id)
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


def _teardown_ctx_once(ctx: JobContext, state: list[bool]) -> None:
    if not state[0]:
        state[0] = True
        ctx.cleanup()
        with suppress(Exception):
            invalidate_cache_sync()


def _emit_cancelled(
    mgr: JobManager, store: ProjectStore, ctx: JobContext, msg: str, cleaned: list[bool] | None = None
) -> None:
    logger.info("Job %s cancelled %s", ctx.job_id, msg if msg.startswith("via") else f"({msg})")
    _teardown_ctx_once(ctx, cleaned if cleaned is not None else [False])
    mgr._mark_job_status(store, ctx.job_id, "cancelled", finished_at=_utc_now())
    m = f"Job {ctx.job_id} was cancelled ({msg})"
    _set_thread_sleep_prevention(False)
    mgr._cleanup_active(ctx.job_id, ctx.cancel_flag)
    event_bus.publish_job_event(
        "job.cancelled", ctx.job_id, ctx.kind, ctx._last_progress, m, project_id=_store_project_id(store)
    )


def _format_job_error(exc: Exception) -> str:
    if any(c.__name__ == "IngestReaderError" for c in type(exc).__mro__):
        return scrub_pii_paths_and_tokens(str(exc))
    return redact_sql_literals(str(exc))


def _execute_ctx(
    mgr: JobManager,
    store: ProjectStore,
    ctx: JobContext,
    runner: Callable[[JobContext], Any],
    cancel_ev: threading.Event,
) -> None:
    bind_context_vars(job_id=ctx.job_id)
    _set_thread_sleep_prevention(True)
    cleaned = [False]
    with job_file_log_context(store.logs_dir, ctx.job_id):
        try:
            logger.info("Starting job %s (kind=%s)", ctx.job_id, ctx.kind)
            ctx.check_cancelled()
            runner(ctx)
            with mgr._lock:
                cancelled = ctx.is_cancelled() or cancel_ev.is_set()
            if not cancelled:
                _teardown_ctx_once(ctx, cleaned)
                cancelled = _mark_done(store, ctx.job_id, cancel_ev)
            if cancelled:
                _emit_cancelled(mgr, store, ctx, "during execution", cleaned)
            else:
                logger.info("Completed job %s (kind=%s)", ctx.job_id, ctx.kind)
                m = f"Job {ctx.job_id} completed successfully"
                _set_thread_sleep_prevention(False)
                mgr._cleanup_active(ctx.job_id, cancel_ev)
                event_bus.publish_job_event(
                    "job.done", ctx.job_id, ctx.kind, 1.0, m, project_id=_store_project_id(store)
                )
        except (JobCancelledException, duckdb.InterruptException):
            _emit_cancelled(mgr, store, ctx, "via interruption", cleaned)
        except Exception as exc:
            safe_err = _format_job_error(exc)
            if ctx.is_cancelled() or isinstance(exc, duckdb.InterruptException):
                _emit_cancelled(mgr, store, ctx, f"caught exception: {safe_err}", cleaned)
            else:
                logger.exception("Job %s failed: %s", ctx.job_id, exc)
                _teardown_ctx_once(ctx, cleaned)
                mgr._mark_job_status(store, ctx.job_id, "failed", error=safe_err, finished_at=_utc_now())
                m = f"Job {ctx.job_id} failed: {safe_err}"
                _set_thread_sleep_prevention(False)
                mgr._cleanup_active(ctx.job_id, cancel_ev)
                event_bus.publish_job_event(
                    "job.failed",
                    ctx.job_id,
                    ctx.kind,
                    ctx._last_progress,
                    m,
                    error=safe_err,
                    project_id=_store_project_id(store),
                )
        finally:
            _teardown_ctx_once(ctx, cleaned)
            _set_thread_sleep_prevention(False)
            mgr._cleanup_active(ctx.job_id, cancel_ev)
            unbind_context_vars("job_id")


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


class JobManager:
    def __init__(
        self,
        *,
        work_queue: queue.Queue[tuple[str, Callable[[JobContext], Any], ProjectStore, threading.Event]] | None = None,
        active_wait_timeout_s: float | None = None,
    ) -> None:
        self._work_queue: queue.Queue[tuple[str, Callable[[JobContext], Any], ProjectStore, threading.Event]] = (
            work_queue if work_queue is not None else queue.Queue()
        )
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
        self._active_ctx: JobContext | None = None
        self._worker_thread: threading.Thread | None = None

    # ponytail: keep staticmethod alias until Wave 2 migrates projects.py:403 and integration tests to boot_recover(store)
    boot_recover = staticmethod(boot_recover)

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
    def _active_context(self) -> JobContext | None:
        return self._active_ctx

    @_active_context.setter
    def _active_context(self, ctx: JobContext | None) -> None:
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
        with self._lock:
            is_current = self._cancel_events.get(jid) is cancel_ev
            should_cancel = cancel_ev.is_set()
        if not is_current or should_cancel:
            if should_cancel and is_current:
                _cancel_queued_in_db(store, jid)
            self._cleanup_active(jid, cancel_ev)
            return None
        ctx = JobContext(job_id=jid, kind=kind, params=params, store=store, cancel_flag=cancel_ev)
        if not self._mark_job_status(store, jid, "running", started_at=_utc_now(), cancel_ev=cancel_ev):
            if cancel_ev.is_set():
                with self._lock:
                    still_cur = self._cancel_events.get(jid) is cancel_ev
                if still_cur:
                    _cancel_queued_in_db(store, jid)
            self._cleanup_active(jid, cancel_ev)
            return None
        with self._lock:
            if self._cancel_events.get(jid) is not cancel_ev:
                return None
            self._active_context = ctx
            raced_cancel = cancel_ev.is_set()
        if raced_cancel:
            _emit_cancelled(self, store, ctx, "before execution", [False])
            return None
        return ctx

    def _run_worker_item(
        self, jid: str, runner: Callable[[JobContext], Any], store: ProjectStore, cancel_ev: threading.Event
    ) -> None:
        kind = "unknown"
        try:
            with self._lock:
                is_current = self._cancel_events.get(jid) is cancel_ev
                is_cancelled = cancel_ev.is_set()
            if is_cancelled:
                if is_current:
                    _cancel_queued_in_db(store, jid)
                self._cleanup_active(jid, cancel_ev)
                return
            ok, kind, params = _queued_meta(store, jid)
            if not ok:
                self._cleanup_active(jid, cancel_ev)
                return
            with suppress(Exception):
                store.apply_governor_limits()
            if store.governor.is_low_memory():
                invalidate_cache_sync()
                event_bus.publish_job_event(
                    "governor.low_memory",
                    jid,
                    kind,
                    0.0,
                    "Available system memory below threshold",
                    project_id=_store_project_id(store),
                    available_bytes=store.governor.get_memory_info().available_bytes,
                    threshold_bytes=LOW_MEMORY_THRESHOLD_BYTES,
                )
            if (ctx := self._activate_job_context(store, jid, kind, params, cancel_ev)) is None:
                return
            event_bus.publish_job_event(
                "job.started", jid, kind, 0.0, f"Job {jid} started", project_id=_store_project_id(store)
            )
            _execute_ctx(self, store, ctx, runner, cancel_ev)
        except Exception as exc:
            logger.exception("Unexpected error in JobWorker loop for job %s: %s", jid, exc)
            err = f"Internal worker loop error: {redact_sql_literals(str(exc))}"
            emit_failed = True
            with suppress(Exception):
                emit_failed = self._mark_job_status(
                    store, jid, "failed", error=err, finished_at=_utc_now(), cancel_ev=cancel_ev
                )
            if emit_failed:
                with suppress(Exception):
                    event_bus.publish_job_event(
                        "job.failed",
                        jid,
                        kind,
                        0.0,
                        f"Job {jid} failed: {err}",
                        error=err,
                        project_id=_store_project_id(store),
                    )
            self._cleanup_active(jid, cancel_ev)

    def _worker_loop(self, stop_ev: threading.Event) -> None:
        while not stop_ev.is_set():
            try:
                jid, runner, store, cancel_ev = self._work_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if stop_ev.is_set() or not jid:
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
    ) -> tuple[ProjectStore | None, threading.Event | None, JobContext | None, bool]:
        with self._lock:
            active_ctx = self._active_ctx if self._active_ctx and self._active_ctx.job_id == job_id else None
            store = self._job_stores.get(job_id) or (active_ctx.store if active_ctx else None)
            cancel_ev = self._cancel_events.get(job_id)
            claimed_cancel = bool(cancel_ev is not None and not cancel_ev.is_set())
            if cancel_ev is not None:
                cancel_ev.set()
            return store, cancel_ev, active_ctx, claimed_cancel

    def _finish_running_cancel(self, job_id: str, active_ctx: JobContext | None) -> None:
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
                q_jid, _, q_store, q_ev = self._work_queue.get_nowait()
                if q_jid:
                    drained.append((q_jid, q_store, q_ev))
            except queue.Empty:
                return drained

    def _cancel_drained_queue(self) -> None:
        for q_jid, q_store, q_ev in self._drain_pending_queue():
            q_ev.set()
            if q_store is not None:
                _cancel_queued_in_db(q_store, q_jid)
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
                self._work_queue.put(("", lambda _c: None, None, threading.Event()))  # type: ignore[arg-type]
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
        if j is None or (cancel_ev is not None and cancel_ev.is_set()):
            return False
        if status == "running":
            return j.status == "queued"
        return not (status == "failed" and j.status in ("cancelled", "done"))

    @retriable_uow()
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
        with store.get_sqlite_session() as s:
            if (j := s.get(Job, job_id)) is None or not self._can_transition_job(j, status, cancel_ev):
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


job_manager = JobManager()
__all__ = ["JobCancelledException", "JobContext", "JobManager", "boot_recover", "job_manager"]
