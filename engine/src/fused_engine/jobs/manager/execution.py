"""Job runner resolution and single-job execution lifecycle helpers."""

from __future__ import annotations

import importlib
import logging
import sys
from collections.abc import Callable, Mapping
from contextlib import suppress
from typing import TYPE_CHECKING, Any

import duckdb

from fused_engine.cache import invalidate_cache_sync
from fused_engine.errors import FuseProblemError
from fused_engine.governor import LOW_MEMORY_THRESHOLD_BYTES
from fused_engine.jobs.context import JobCancelledException, JobContext, _set_thread_sleep_prevention, _utc_now
from fused_engine.jobs.events import event_bus
from fused_engine.jobs.manager.db import (
    _cancel_in_db,
    _cancel_queued_in_db,
    _mark_done,
    _queued_meta,
    _store_project_id,
)
from fused_engine.logging import (
    bind_context_vars,
    job_file_log_context,
    redact_sql_literals,
    scrub_pii_paths_and_tokens,
    unbind_context_vars,
)

if TYPE_CHECKING:
    import threading

    from fused_engine.jobs.manager import JobManager
    from fused_engine.schemas.common import JobContext as JobContextProtocol
    from fused_engine.storage.store import ProjectStore

logger = logging.getLogger("fused_engine.jobs.manager")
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
        spec: tuple[str, str] | None = ("fused_engine.export", "execute_clusters_export_job")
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


def _pkg_attr(name: str, default: Any) -> Any:
    pkg = sys.modules.get("fused_engine.jobs.manager")
    return getattr(pkg, name, default) if pkg is not None else default


def _teardown_ctx_once(ctx: JobContextProtocol, state: list[bool]) -> None:
    if not state[0]:
        state[0] = True
        ctx.cleanup()
        with suppress(Exception):
            _pkg_attr("invalidate_cache_sync", invalidate_cache_sync)()


def _emit_cancelled(
    mgr: JobManager, store: ProjectStore, ctx: JobContextProtocol, msg: str, cleaned: list[bool] | None = None
) -> None:
    logger.info("Job %s cancelled %s", ctx.job_id, msg if msg.startswith("via") else f"({msg})")
    _teardown_ctx_once(ctx, cleaned if cleaned is not None else [False])
    mgr._mark_job_status(store, ctx.job_id, "cancelled", finished_at=_utc_now())
    m = f"Job {ctx.job_id} was cancelled ({msg})"
    _pkg_attr("_set_thread_sleep_prevention", _set_thread_sleep_prevention)(False)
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
    *,
    mark_done: Callable[[ProjectStore, str, threading.Event], bool] = _mark_done,
) -> None:
    sleep_fn = _pkg_attr("_set_thread_sleep_prevention", _set_thread_sleep_prevention)
    bind_context_vars(job_id=ctx.job_id)
    sleep_fn(True)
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
                cancelled = mark_done(store, ctx.job_id, cancel_ev)
            if cancelled:
                _emit_cancelled(mgr, store, ctx, "during execution", cleaned)
            else:
                logger.info("Completed job %s (kind=%s)", ctx.job_id, ctx.kind)
                m = f"Job {ctx.job_id} completed successfully"
                sleep_fn(False)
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
                sleep_fn(False)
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
            sleep_fn(False)
            mgr._cleanup_active(ctx.job_id, cancel_ev)
            unbind_context_vars("job_id")


def _activate_job_context(
    mgr: JobManager,
    store: ProjectStore,
    jid: str,
    kind: str,
    params: dict[str, Any],
    cancel_ev: threading.Event,
    *,
    cancel_in_db: Callable[[ProjectStore, str], tuple[bool, str, float, bool]] = _cancel_in_db,
) -> JobContext | None:
    with mgr._lock:
        is_current = mgr._cancel_events.get(jid) is cancel_ev
        should_cancel = cancel_ev.is_set()
    if not is_current or should_cancel:
        if should_cancel and is_current:
            _cancel_queued_in_db(store, jid, cancel_in_db=cancel_in_db)
        mgr._cleanup_active(jid, cancel_ev)
        return None
    ctx: JobContext = _pkg_attr("JobContext", JobContext)(
        job_id=jid, kind=kind, params=params, store=store, cancel_flag=cancel_ev
    )
    if not mgr._mark_job_status(store, jid, "running", started_at=_utc_now(), cancel_ev=cancel_ev):
        if cancel_ev.is_set():
            with mgr._lock:
                still_cur = mgr._cancel_events.get(jid) is cancel_ev
            if still_cur:
                _cancel_queued_in_db(store, jid, cancel_in_db=cancel_in_db)
        mgr._cleanup_active(jid, cancel_ev)
        return None
    with mgr._lock:
        if mgr._cancel_events.get(jid) is not cancel_ev:
            return None
        mgr._active_context = ctx
        raced_cancel = cancel_ev.is_set()
    if raced_cancel:
        _emit_cancelled(mgr, store, ctx, "before execution", [False])
        return None
    return ctx


def _run_worker_item(
    mgr: JobManager,
    jid: str,
    runner: Callable[[JobContext], Any],
    store: ProjectStore,
    cancel_ev: threading.Event,
    *,
    cancel_in_db: Callable[[ProjectStore, str], tuple[bool, str, float, bool]] = _cancel_in_db,
    mark_done: Callable[[ProjectStore, str, threading.Event], bool] = _mark_done,
) -> None:
    kind = "unknown"
    try:
        with mgr._lock:
            is_current = mgr._cancel_events.get(jid) is cancel_ev
            is_cancelled = cancel_ev.is_set()
        if is_cancelled:
            if is_current:
                _cancel_queued_in_db(store, jid, cancel_in_db=cancel_in_db)
            mgr._cleanup_active(jid, cancel_ev)
            return
        ok, kind, params = _pkg_attr("_queued_meta", _queued_meta)(store, jid)
        if not ok:
            mgr._cleanup_active(jid, cancel_ev)
            return
        with suppress(Exception):
            store.apply_governor_limits()
        if store.governor.is_low_memory():
            _pkg_attr("invalidate_cache_sync", invalidate_cache_sync)()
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
        if (ctx := _activate_job_context(mgr, store, jid, kind, params, cancel_ev, cancel_in_db=cancel_in_db)) is None:
            return
        event_bus.publish_job_event(
            "job.started", jid, kind, 0.0, f"Job {jid} started", project_id=_store_project_id(store)
        )
        _execute_ctx(mgr, store, ctx, runner, cancel_ev, mark_done=mark_done)
    except Exception as exc:
        logger.exception("Unexpected error in JobWorker loop for job %s: %s", jid, exc)
        err = f"Internal worker loop error: {redact_sql_literals(str(exc))}"
        emit_failed = True
        with suppress(Exception):
            emit_failed = mgr._mark_job_status(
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
        mgr._cleanup_active(jid, cancel_ev)
