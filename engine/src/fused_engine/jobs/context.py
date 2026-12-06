"""JobContext & CancellableCursor: 4 Hz progress, checkpoints, and SQL traces (P-18, F-02, G-08)."""

from __future__ import annotations

import ctypes
import json
import logging
import stat
import sys
import threading
import time
from collections import deque
from contextlib import nullcontext, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import duckdb
from sqlalchemy import select

from fused_engine.governor import LOW_MEMORY_THRESHOLD_BYTES
from fused_engine.jobs.events import event_bus
from fused_engine.logging import _format_utc_z, _utc_now, redact_sql_literals
from fused_engine.storage.database import retriable_uow
from fused_engine.storage.models import Job, JobCheckpoint

if TYPE_CHECKING:
    from fused_engine.storage.store import ProjectStore

logger = logging.getLogger(__name__)
SSE_PROGRESS_MIN_INTERVAL_S = 0.25
SLOW_QUERY_THRESHOLD_MS = 2000.0
_SQL_TRACE_LOCK = threading.Lock()
_SQL_TRACE_BUFFER: deque[dict[str, Any]] = deque(maxlen=25)


def get_recent_sql_traces() -> list[dict[str, Any]]:
    with _SQL_TRACE_LOCK:
        snap = [dict(it) for it in _SQL_TRACE_BUFFER]
    for e in snap:
        if (raw := str(e.pop("raw_sql", "") or "")) and not e.get("masked_sql"):
            e["masked_sql"] = redact_sql_literals(raw)
    return snap


def _record_trace(job_id: Any, ms: float, status: str, **extra: Any) -> None:
    entry = {"timestamp": _format_utc_z(), "job_id": job_id, "duration_ms": ms, "status": status}
    with _SQL_TRACE_LOCK:
        _SQL_TRACE_BUFFER.append({**entry, **extra})


def _set_thread_sleep_prevention(prevent_sleep: bool) -> None:
    if sys.platform == "win32":
        with suppress(Exception):
            if (k32 := getattr(getattr(ctypes, "windll", None), "kernel32", None)) is not None:
                k32.SetThreadExecutionState.argtypes = [ctypes.c_uint32]
                k32.SetThreadExecutionState.restype = ctypes.c_uint32
                k32.SetThreadExecutionState(0x80000001 if prevent_sleep else 0x80000000)


class JobCancelledException(Exception):
    """Raised when a running job is cancelled."""


class CancellableCursor:
    def __init__(self, raw_cursor: Any, ctx: Any) -> None:
        self._raw = raw_cursor
        self._ctx = ctx
        self._closed = threading.Event()
        self._lock = threading.Lock()
        self._pulsing = False

    def _ram_summary(self) -> dict[str, Any]:
        if (gov := getattr(getattr(self._ctx, "store", None), "governor", None)) is not None:
            with suppress(Exception):
                m = gov.get_memory_info()
                rss = gov.get_process_rss_bytes() if hasattr(gov, "get_process_rss_bytes") else None
                av = getattr(m, "available_bytes", None)
                tot = getattr(m, "total_bytes", None)
                return {"available_bytes": av, "total_bytes": tot, "process_rss_bytes": rss}
        return {}

    def _on_exec_error(self, exc: Exception, raw_sql: str, job_id: Any, ms: float) -> None:
        if self._ctx.is_cancelled() or isinstance(exc, duckdb.InterruptException):
            if raw_sql:
                _record_trace(job_id, ms, "cancelled", raw_sql=raw_sql, masked_sql="")
            raise JobCancelledException(f"Job {job_id} was cancelled") from exc
        masked = redact_sql_literals(raw_sql) if raw_sql else ""
        safe_err = redact_sql_literals(str(exc))
        ram = self._ram_summary()
        if masked:
            _record_trace(job_id, ms, "error", masked_sql=masked, error=safe_err, resources=ram)
        logger.error("DuckDB query failed after %.1f ms [sql=%s] [resources=%s]: %s", ms, masked, ram, safe_err)

    def _run_tracked(self, method_name: str, *args: Any, **kwargs: Any) -> CancellableCursor:
        self._ctx.check_cancelled()
        raw_sql = str(args[0]) if args else ""
        job_id = getattr(self._ctx, "job_id", None)
        t0 = time.perf_counter()
        try:
            getattr(self._raw, method_name)(*args, **kwargs)
            if self._ctx.is_cancelled():
                raise JobCancelledException(f"Job {job_id} was cancelled")
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if raw_sql:
                slow = ms >= SLOW_QUERY_THRESHOLD_MS
                masked = redact_sql_literals(raw_sql) if slow else ""
                _record_trace(job_id, ms, "ok", raw_sql="" if slow else raw_sql, masked_sql=masked)
                if slow:
                    logger.warning("Slow DuckDB query (%.1f ms): %s", ms, masked)
            return self
        except Exception as exc:
            self._on_exec_error(exc, raw_sql, job_id, round((time.perf_counter() - t0) * 1000.0, 2))
            raise

    def execute(self, *args: Any, **kwargs: Any) -> CancellableCursor:
        return self._run_tracked("execute", *args, **kwargs)

    def executemany(self, *args: Any, **kwargs: Any) -> CancellableCursor:
        return self._run_tracked("executemany", *args, **kwargs)

    def fetchall(self) -> Any:
        self._ctx.check_cancelled()
        return self._raw.fetchall()

    def fetchone(self) -> Any:
        self._ctx.check_cancelled()
        return self._raw.fetchone()

    def fetchmany(self, *args: Any, **kwargs: Any) -> Any:
        self._ctx.check_cancelled()
        return self._raw.fetchmany(*args, **kwargs)

    def interrupt(self) -> None:
        with self._lock:
            if self._closed.is_set():
                return
            with suppress(Exception):
                self._raw.interrupt()
            if self._pulsing:
                return
            self._pulsing = True

        def _pulse() -> None:
            try:
                for _ in range(1200):
                    if self._closed.wait(timeout=0.05):
                        break
                    with self._lock:
                        if self._closed.is_set():
                            break
                        with suppress(Exception):
                            self._raw.interrupt()
            finally:
                with self._lock:
                    self._pulsing = False

        threading.Thread(target=_pulse, daemon=True).start()

    def close(self) -> None:
        with self._lock:
            if not self._closed.is_set():
                self._closed.set()
                with suppress(Exception):
                    self._raw.close()
        if self._ctx is not None:
            with suppress(Exception), getattr(self._ctx, "_cursor_lock", None) or nullcontext():
                if (act := getattr(self._ctx, "_active_cursors", None)) is not None and self in act:
                    act.remove(self)

    def __enter__(self) -> CancellableCursor:
        self._ctx.check_cancelled()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._raw, name)


@dataclass
class JobContext:
    job_id: str
    kind: str
    params: dict[str, Any]
    store: ProjectStore
    cancel_flag: threading.Event
    _active_cursors: list[Any] = field(default_factory=list, repr=False)
    _temp_files: list[Path] = field(default_factory=list)
    _last_low_memory_time: float = float("-inf")
    _last_progress: float = 0.0
    _last_eta_s: int | None = None
    _last_sse_emit_time: float = 0.0
    _cursor_lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    @property
    def active_cursor_count(self) -> int:
        with self._cursor_lock:
            return len(self._active_cursors)

    def is_cancelled(self) -> bool:
        return self.cancel_flag.is_set()

    def check_cancelled(self) -> None:
        if self.is_cancelled():
            raise JobCancelledException(f"Job {self.job_id} was cancelled")

    def cancel(self) -> None:
        self.cancel_flag.set()
        with self._cursor_lock:
            for cur in list(self._active_cursors):
                with suppress(Exception):
                    cur.interrupt()

    def get_duckdb_cursor(self) -> Any:
        self.check_cancelled()
        wrapped = CancellableCursor(self.store.get_duckdb_cursor(), self)
        with self._cursor_lock:
            if wrapped not in self._active_cursors:
                self._active_cursors.append(wrapped)
            if self.is_cancelled():
                wrapped.close()
                raise JobCancelledException(f"Job {self.job_id} was cancelled")
        return wrapped

    def close_cursors(self) -> None:
        with self._cursor_lock:
            for cur in list(self._active_cursors):
                with suppress(Exception):
                    cur.close()
            self._active_cursors.clear()

    def register_temp_file(self, file_path: str | Path) -> None:
        if (p := Path(file_path)) not in self._temp_files:
            self._temp_files.append(p)

    def cleanup(self) -> None:
        self.close_cursors()
        for tf in self._temp_files:
            for t in (tf, tf.with_suffix(tf.suffix + ".part")):
                with suppress(Exception):
                    if t.exists():
                        try:
                            t.unlink(missing_ok=True)
                        except PermissionError:
                            t.chmod(stat.S_IWRITE)
                            t.unlink(missing_ok=True)

    def report_progress(
        self,
        units_done: int,
        units_total: int,
        eta_s: int | None = None,
        rows_out: int | None = None,
        *,
        commit_db: bool = False,
    ) -> None:
        self.check_cancelled()
        eff = max(self._last_progress, min(1.0, max(0.0, float(units_done) / max(units_total, 1))))
        self._last_progress = eff
        self._last_eta_s = eta_s
        now = time.monotonic()
        done = eff >= 1.0 or (units_total > 0 and units_done >= units_total)
        if commit_db or done:

            @retriable_uow()
            def _upd() -> None:
                with self.store.get_sqlite_session() as s:
                    if job := s.get(Job, self.job_id):
                        job.progress = eff
                        job.eta_s = eta_s
                        s.add(job)

            _upd()
        due = self._last_sse_emit_time == 0.0 or (now - self._last_sse_emit_time) >= SSE_PROGRESS_MIN_INTERVAL_S
        pid = str(self.store.project_dir) if getattr(self.store, "project_dir", None) is not None else None
        if commit_db or done or due:
            self._last_sse_emit_time = now
            event_bus.publish_job_event(
                "job.progress",
                self.job_id,
                self.kind,
                eff,
                f"Step progress: {units_done}/{units_total}",
                project_id=pid,
                units_done=units_done,
                units_total=units_total,
                eta_s=eta_s,
                rows_out=rows_out,
            )
        if (now - self._last_low_memory_time) >= 5.0 and self.store.governor.is_low_memory():
            self._last_low_memory_time = now
            event_bus.publish_job_event(
                "governor.low_memory",
                self.job_id,
                self.kind,
                eff,
                "Available system memory below threshold",
                project_id=pid,
                available_bytes=self.store.governor.get_memory_info().available_bytes,
                threshold_bytes=LOW_MEMORY_THRESHOLD_BYTES,
            )

    def _validate_checkpoint_artifact(self, out_s: str, row_count: int) -> bool:
        virt = out_s == ":memory:" or ("/" not in out_s and "\\" not in out_s and not Path(out_s).suffix)
        if self.store.in_memory or not out_s or virt:
            return True
        out = Path(out_s) if Path(out_s).is_absolute() else self.store.project_dir / out_s
        if not out.exists():
            return False
        suffix = out.suffix.lower()
        if suffix == ".parquet" and row_count >= 0:
            try:
                import pyarrow.parquet as pq

                return int(pq.read_metadata(out).num_rows) == row_count
            except Exception:
                return False
        if suffix == ".json":
            try:
                json.loads(out.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return False
        return True

    def is_checkpoint_done(self, step: str, chunk_key: str) -> bool:
        with self.store.get_sqlite_session() as s:
            q = select(JobCheckpoint).where(
                JobCheckpoint.job_id == self.job_id,
                JobCheckpoint.step == step,
                JobCheckpoint.chunk_key == chunk_key,
                JobCheckpoint.status == "done",
            )
            if (cp := s.execute(q).scalar_one_or_none()) is None:
                return False
            return self._validate_checkpoint_artifact((cp.output_path or "").strip(), cp.row_count)

    def _relativize_output_path(self, output_path: str) -> str:
        raw = (output_path or "").strip()
        virt = not raw or raw == ":memory:" or ("/" not in raw and "\\" not in raw and not Path(raw).suffix)
        if self.store.in_memory or virt:
            return output_path
        cand = Path(raw)
        if not cand.is_absolute():
            return raw.replace("\\", "/")
        try:
            return cand.resolve().relative_to(self.store.project_dir.resolve()).as_posix()
        except ValueError:
            return output_path

    def record_checkpoint(
        self, step: str, chunk_key: str, output_path: str, row_count: int, duration_ms: int, status: str = "done"
    ) -> None:
        self.check_cancelled()
        stored_path = self._relativize_output_path(output_path)

        @retriable_uow()
        def _save() -> None:
            with self.store.get_sqlite_session() as s:
                q = select(JobCheckpoint).where(
                    JobCheckpoint.job_id == self.job_id,
                    JobCheckpoint.step == step,
                    JobCheckpoint.chunk_key == chunk_key,
                )
                if (cp := s.execute(q).scalar_one_or_none()) is not None:
                    cp.status = status
                    cp.output_path = stored_path
                    cp.row_count = row_count
                    cp.duration_ms = duration_ms
                    cp.finished_at = _utc_now()
                    s.add(cp)
                else:
                    s.add(
                        JobCheckpoint(
                            job_id=self.job_id,
                            step=step,
                            chunk_key=chunk_key,
                            status=status,
                            output_path=stored_path,
                            row_count=row_count,
                            duration_ms=duration_ms,
                            finished_at=_utc_now(),
                        )
                    )
                if job := s.get(Job, self.job_id):
                    job.progress = self._last_progress
                    job.eta_s = self._last_eta_s if self._last_eta_s is not None else job.eta_s
                    s.add(job)

        _save()
        pid = str(self.store.project_dir) if getattr(self.store, "project_dir", None) is not None else None
        event_bus.publish_job_event(
            "job.step",
            self.job_id,
            self.kind,
            self._last_progress,
            f"Checkpoint {step}:{chunk_key} ({status})",
            step=step,
            error=None if status == "done" else f"Checkpoint error: {status}",
            project_id=pid,
            chunk_key=chunk_key,
            status=status,
            row_count=row_count,
            duration_ms=duration_ms,
        )


__all__ = [
    "SLOW_QUERY_THRESHOLD_MS",
    "SSE_PROGRESS_MIN_INTERVAL_S",
    "CancellableCursor",
    "JobCancelledException",
    "JobContext",
    "_set_thread_sleep_prevention",
    "_utc_now",
    "get_recent_sql_traces",
]
