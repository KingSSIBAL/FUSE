"""Structural typing protocols shared across Layer 4 feature modules and Layer 5 storage."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    import threading
    from pathlib import Path

    import duckdb

    from fused_engine.storage.store import ProjectStore


class JobContext(Protocol):
    """Structural contract for ``fused_engine.jobs.context.JobContext``."""

    job_id: str
    kind: str
    params: dict[str, Any]
    store: ProjectStore
    cancel_flag: threading.Event
    _active_cursors: list[Any]
    _cursor_lock: threading.RLock
    _last_progress: float

    def __init__(
        self,
        job_id: str,
        kind: str,
        params: dict[str, Any],
        store: ProjectStore,
        cancel_flag: threading.Event,
        _active_cursors: list[Any] = ...,
        _temp_files: list[Path] = ...,
        _last_low_memory_time: float = ...,
        _last_progress: float = ...,
        _last_eta_s: int | None = ...,
        _last_sse_emit_time: float = ...,
        _cursor_lock: threading.RLock = ...,
    ) -> None: ...

    @property
    def active_cursor_count(self) -> int: ...

    def is_cancelled(self) -> bool: ...

    def check_cancelled(self) -> None: ...

    def cancel(self) -> None: ...

    def get_duckdb_cursor(self) -> duckdb.DuckDBPyConnection: ...

    def close_cursors(self) -> None: ...

    def register_temp_file(self, file_path: str | Path) -> None: ...

    def cleanup(self) -> None: ...

    def report_progress(
        self, units_done: int, units_total: int, eta_s: int | None = None, rows_out: int | None = None
    ) -> None: ...

    def is_checkpoint_done(self, step: str, chunk_key: str) -> bool: ...

    def record_checkpoint(
        self, step: str, chunk_key: str, output_path: str, row_count: int, duration_ms: int, status: str = "done"
    ) -> None: ...
