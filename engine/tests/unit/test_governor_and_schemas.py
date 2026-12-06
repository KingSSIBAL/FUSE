"""Unit tests for F-024 JobContext Protocol, F-028 governor types, F-047 logging handler, and schema split parity."""

from __future__ import annotations

import dataclasses
import io
import logging
import threading

import pytest

from fused_engine.governor import CalibrationResult, MemoryGovernor, MemoryInfo, SystemResources
from fused_engine.jobs.context import JobContext as ConcreteJobContext
from fused_engine.logging import configure_logging
from fused_engine.schemas import JobContext as SchemaJobContext
from fused_engine.schemas import clusters_outputs, evaluation, review_outputs, review_workflow
from fused_engine.storage.store import ProjectStore


def test_f028_governor_typed_records_and_immutability() -> None:
    """Verify MemoryInfo, SystemResources defaults, and frozen slotted CalibrationResult."""
    mi = MemoryInfo(total_bytes=8_000_000_000, available_bytes=4_000_000_000)
    assert (mi.total_bytes, mi.available_bytes) == (8_000_000_000, 4_000_000_000)

    sr = SystemResources(12.5, 100, 40, 60, 10, 50)
    assert sr.process_rss_bytes == 0
    assert sr.cpu_percent == 12.5

    cal = CalibrationResult(
        pairs_per_sec=100_000.0, bytes_per_pair=48.0, duration_ms=10.5, calibrated_at="2026-01-01T00:00:00Z"
    )
    assert dataclasses.asdict(cal)["pairs_per_sec"] == 100_000.0
    assert hasattr(CalibrationResult, "__slots__")
    with pytest.raises(dataclasses.FrozenInstanceError):
        cal.pairs_per_sec = 1.0  # type: ignore[misc]

    gov = MemoryGovernor(override_mem_limit=512 << 20, override_threads=2)
    res = gov.get_system_resources()
    assert isinstance(res, SystemResources)
    assert res.duckdb_memory_limit_bytes == 512 << 20


def test_f024_job_context_protocol_matches_concrete_job_context() -> None:
    """Verify concrete jobs.context.JobContext structurally satisfies schemas.JobContext Protocol."""

    def _accept_protocol(ctx: SchemaJobContext) -> str:
        return ctx.job_id

    with ProjectStore(":memory:", in_memory=True) as st:
        st.initialize_layout("ProtoTest")
        real_ctx = ConcreteJobContext(
            job_id="job-proto-1", kind="test", params={"k": "v"}, store=st, cancel_flag=threading.Event()
        )
        assert _accept_protocol(real_ctx) == "job-proto-1"
        assert real_ctx.active_cursor_count == 0
        assert "job_id" in getattr(SchemaJobContext, "__annotations__", {})


def test_f047_and_schema_split_barrel_exports(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify StreamHandler[TextIO] stderr logging works at runtime and review_outputs re-exports all split DTOs."""
    buf = io.StringIO()
    monkeypatch.setattr("sys.stderr", buf)
    configure_logging(log_path=None, log_level="info")
    logging.getLogger("fused_engine.test_f047").info("typed-stderr-ok")
    assert "typed-stderr-ok" in buf.getvalue()

    for mod in (review_workflow, evaluation, clusters_outputs):
        for name, obj in vars(mod).items():
            if not name.startswith("_") and getattr(obj, "__module__", "") == mod.__name__:
                assert getattr(review_outputs, name) is obj
