"""Unit and property tests for jobs: SSE 256-event ring buffer, 4Hz progress/low-memory hysteresis, FIFO queue, and checkpoints."""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import json
import logging
import stat
import sys
import threading
import time
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

import fused_engine.jobs.manager as manager_mod
from fused_engine.errors import FuseProblemError
from fused_engine.governor import LOW_MEMORY_THRESHOLD_BYTES, MemoryInfo
from fused_engine.jobs.context import (
    SSE_PROGRESS_MIN_INTERVAL_S,
    CancellableCursor,
    JobCancelledException,
    JobContext,
    _set_thread_sleep_prevention,
    get_recent_sql_traces,
)
from fused_engine.jobs.events import EngineEvent, EventBus, event_bus
from fused_engine.jobs.manager import JobManager, boot_recover
from fused_engine.storage.models import Job, JobCheckpoint
from tests.conftest import capped_examples

if TYPE_CHECKING:
    from httpx import AsyncClient

    from fused_engine.storage.store import ProjectStore

_PROP_SETTINGS = settings(max_examples=capped_examples(50), deadline=None)


@given(
    total_events=st.integers(min_value=0, max_value=600),
    last_event_id=st.integers(min_value=0, max_value=650),
    filter_job=st.sampled_from([None, "job_a", "job_b"]),
)
@example(total_events=300, last_event_id=43, filter_job=None)
@example(total_events=300, last_event_id=44, filter_job="job_a")
@example(total_events=256, last_event_id=0, filter_job=None)
@_PROP_SETTINGS
def test_event_bus_256_ring_buffer_wraparound_resume_and_stale_gap_properties(
    total_events: int, last_event_id: int, filter_job: str | None
) -> None:
    """Property test: 256-event SSE ring buffer enforces cap, exact Last-Event-ID resume, and stale-ID gap detection."""
    bus = EventBus(replay_buffer_size=256)
    assert bus._ring_buffer.maxlen == 256

    for seq_idx in range(1, total_events + 1):
        jid = None if seq_idx % 5 == 0 else ("job_a" if seq_idx % 2 == 0 else "job_b")
        bus.publish_sync("job.progress", {"job_id": jid, "step": seq_idx})

    assert len(bus._ring_buffer) == min(total_events, 256)
    replayed, gap_flag = bus.get_replay_window(last_event_id, job_id=filter_job)
    assert [ev.seq for ev in bus.get_replay_events(last_event_id, job_id=filter_job)] == [ev.seq for ev in replayed]

    oldest_retained = max(1, total_events - 255) if total_events > 0 else 1
    expected_gap = total_events > last_event_id and oldest_retained > last_event_id + 1
    assert gap_flag is expected_gap

    start_seq = max(oldest_retained, last_event_id + 1)
    expected_seqs = [
        seq_idx
        for seq_idx in range(start_seq, total_events + 1)
        if filter_job is None or seq_idx % 5 == 0 or (("job_a" if seq_idx % 2 == 0 else "job_b") == filter_job)
    ]
    assert [ev.seq for ev in replayed] == expected_seqs


@given(
    deltas=st.lists(
        st.floats(min_value=0.01, max_value=3.0, allow_nan=False, allow_infinity=False), min_size=1, max_size=25
    ),
    avail_mibs=st.lists(st.integers(min_value=128, max_value=2048), min_size=1, max_size=25),
)
@example(deltas=[0.05, 0.10, 0.15, 2.5, 2.6], avail_mibs=[400, 400, 400, 400, 400])
@_PROP_SETTINGS
def test_job_context_low_memory_cooldown_hysteresis_and_4hz_throttling_properties(
    deltas: list[float], avail_mibs: list[int]
) -> None:
    """Property test: JobContext coalesces SSE progress to <= 4 Hz and rate-limits governor.low_memory with 5s hysteresis."""
    clock = 100.0
    avail_bytes = 2048 * 1024**2
    fake_gov = SimpleNamespace(
        is_low_memory=lambda: avail_bytes < LOW_MEMORY_THRESHOLD_BYTES,
        get_memory_info=lambda: MemoryInfo(16 * 1024**3, avail_bytes),
    )
    fake_store: Any = SimpleNamespace(governor=fake_gov)
    prog_times: list[float] = []
    low_mem_times: list[float] = []

    def _spy_pub(etype: str, *_a: Any, **_kw: Any) -> Any:
        if etype == "job.progress":
            prog_times.append(clock)
        elif etype == "governor.low_memory":
            low_mem_times.append(clock)
        return None

    steps = min(len(deltas), len(avail_mibs))
    total_units = steps + 10
    with (
        patch("fused_engine.jobs.context.time.monotonic", side_effect=lambda: clock),
        patch.object(event_bus, "publish_job_event", side_effect=_spy_pub),
    ):
        ctx = JobContext("j_prop", "predict", {}, fake_store, threading.Event())
        for idx in range(steps):
            clock += deltas[idx]
            avail_bytes = avail_mibs[idx] * 1024**2
            ctx.report_progress(idx + 1, total_units)

    for prev_t, next_t in pairwise(prog_times):
        assert (next_t - prev_t) >= SSE_PROGRESS_MIN_INTERVAL_S - 1e-9
    for prev_lm, next_lm in pairwise(low_mem_times):
        assert (next_lm - prev_lm) >= 5.0 - 1e-9


def test_p18_4hz_progress_throttling_and_f02_sleep_prevention(
    temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify P-18 4 Hz (250 ms) SSE progress coalescing and F-02 SetThreadExecutionState sleep prevention."""
    assert pytest.approx(0.25) == SSE_PROGRESS_MIN_INTERVAL_S

    with temp_project_store.get_sqlite_session() as s:
        s.add(Job(id="j_thr", kind="predict", status="running"))
        s.commit()

    clock = 10.0
    monkeypatch.setattr("fused_engine.jobs.context.time.monotonic", lambda: clock)
    emitted: list[float] = []
    orig_pub = event_bus.publish_job_event

    def _spy_pub(etype: str, jid: str, kind: str, prog: float, msg: str = "", **kw: Any) -> Any:
        if etype == "job.progress" and jid == "j_thr":
            emitted.append(prog)
        return orig_pub(etype, jid, kind, prog, msg, **kw)

    ctx = JobContext("j_thr", "predict", {}, temp_project_store, threading.Event())
    with patch.object(event_bus, "publish_job_event", side_effect=_spy_pub):
        ctx.report_progress(10, 100)
        clock = 10.05
        ctx.report_progress(20, 100)
        clock = 10.15
        ctx.report_progress(30, 100)
        clock = 10.30
        ctx.report_progress(40, 100)
        clock = 10.35
        ctx.report_progress(100, 100)

    assert emitted == [pytest.approx(0.1), pytest.approx(0.4), pytest.approx(1.0)]

    calls: list[int] = []

    def _fake_set_state(flags: Any) -> int:
        calls.append(int(flags))
        return 1

    fake_k32 = SimpleNamespace(SetThreadExecutionState=MagicMock(side_effect=_fake_set_state))
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32=fake_k32), raising=False)
    _set_thread_sleep_prevention(True)
    _set_thread_sleep_prevention(False)
    assert calls == [0x80000001, 0x80000000]


def test_fifo_queue_serial_execution_and_low_memory_progress(temp_project_store: ProjectStore) -> None:
    """Verify serial FIFO job execution without overlap and low-memory event emission during progress."""
    mock_raw: Any = MagicMock()
    with pytest.raises(RuntimeError, match="cursor_boom"), CancellableCursor(mock_raw, MagicMock()):
        raise RuntimeError("cursor_boom")
    assert mock_raw.close.call_count == 1

    st = temp_project_store
    jm = JobManager()
    orig_pub = event_bus.publish_sync
    order: list[str] = []
    low_mem: list[dict[str, Any]] = []
    done_ev = threading.Event()
    state = {"active": False, "overlap": False}
    lk = threading.Lock()

    def _mk_runner(name: str) -> Any:
        def _run(ctx: JobContext) -> None:
            with lk:
                state["overlap"] = state["overlap"] or state["active"]
                state["active"] = True
            order.extend([f"{name}_s", f"{name}_e"])
            if name == "j3":
                with patch.object(st.governor, "is_low_memory", return_value=True):
                    ctx.report_progress(10, 10)
            with lk:
                state["active"] = False

        return _run

    def _spy(et: str, d: dict[str, Any]) -> Any:
        if et == "governor.low_memory":
            low_mem.append(d)
        elif et == "job.done" and d.get("job_id") == "fifo_3":
            done_ev.set()
        return orig_pub(et, d)

    try:
        with (
            patch.object(st.governor, "is_low_memory", return_value=False),
            patch.object(event_bus, "publish_sync", side_effect=_spy),
        ):
            j1 = jm.submit_job(st, "t", {}, _mk_runner("j1"), job_id="fifo_1")
            j2 = jm.submit_job(st, "t", {}, _mk_runner("j2"), job_id="fifo_2")
            j3 = jm.submit_job(st, "t", {}, _mk_runner("j3"), job_id="fifo_3")
            assert done_ev.wait(timeout=5.0)
        assert not state["overlap"]
        assert order == ["j1_s", "j1_e", "j2_s", "j2_e", "j3_s", "j3_e"]
        assert len(low_mem) == 1
        assert (j1, j2, j3) == ("fifo_1", "fifo_2", "fifo_3")
    finally:
        jm.shutdown()


def test_cancellable_cursor_duckdb_interrupt_and_temp_cleanup(temp_project_store: ProjectStore) -> None:
    """Verify CancellableCursor interrupts in-flight DuckDB queries (<1.5s) and cleans registered temp files."""
    st = temp_project_store
    jm = JobManager()
    orig_pub = event_bus.publish_sync
    started_ev = threading.Event()
    cancelled_ev = threading.Event()
    tmp_f = st.temp_dir / "canc.tmp"

    def _spy_canc(et: str, d: dict[str, Any]) -> Any:
        if et == "job.cancelled" and d.get("job_id") == "j_long":
            cancelled_ev.set()
        return orig_pub(et, d)

    def _long_duckdb(ctx: JobContext) -> None:
        import pyarrow as pa

        tmp_f.write_text("x", encoding="utf-8")
        ctx.register_temp_file(tmp_f)
        cur = ctx.get_duckdb_cursor()

        def _gate_batches() -> Any:
            started_ev.set()
            yield pa.record_batch([[0]], names=["g"])

        cur.register("test_gate", pa.RecordBatchReader.from_batches(pa.schema([("g", pa.int64())]), _gate_batches()))
        cur.execute(
            "WITH gate AS MATERIALIZED (SELECT g FROM test_gate) SELECT count(*) FROM gate, range(500000000) a, range(100) b WHERE a.range >= gate.g"
        )

    try:
        with patch.object(event_bus, "publish_sync", side_effect=_spy_canc):
            jm.submit_job(st, "q", {}, _long_duckdb, job_id="j_long")
            jq = jm.submit_job(st, "q", {}, lambda _c: pytest.fail("queued job must not run"))
            assert started_ev.wait(timeout=5.0)
            assert jm.cancel_job(jq)
            t0 = time.perf_counter()
            assert jm.cancel_job("j_long")
            assert cancelled_ev.wait(timeout=2.0)
            assert (time.perf_counter() - t0) < 1.5
            assert not tmp_f.exists()
            assert any(
                tr.get("job_id") == "j_long" and tr.get("status") == "cancelled" for tr in get_recent_sql_traces()
            )
    finally:
        jm.shutdown()


@pytest.mark.asyncio
async def test_s11_live_sse_replay_dedup_and_backpressure_eviction() -> None:
    """Verify S-11 live SSE streaming, replay deduplication, shutdown termination, and progress backpressure eviction."""
    b_live = EventBus()
    ev1 = b_live.publish_sync("job.started", {"job_id": "jL"})
    replayed_ev = asyncio.Event()
    live_ev = asyncio.Event()
    received: list[int] = []

    async def _consume() -> None:
        async for ev in b_live.subscribe_events(job_id="jL", last_event_id=0):
            received.append(ev.seq)
            (replayed_ev if ev.seq == ev1.seq else live_ev).set()

    consumer = asyncio.create_task(_consume())
    await asyncio.wait_for(replayed_ev.wait(), timeout=2.0)
    ev2 = b_live.publish_sync("job.done", {"job_id": "jL"})
    await asyncio.wait_for(live_ev.wait(), timeout=2.0)
    b_live.shutdown()
    await asyncio.wait_for(consumer, timeout=2.0)
    assert received == [ev1.seq, ev2.seq]
    assert len(b_live._subscribers) == 0
    for dead_helper in (
        "replay_buffer_size",
        "buffered_event_count",
        "subscriber_count",
        "has_replay_gap",
        "register_subscriber_queue",
        "_safe_put_nowait",
    ):
        assert not hasattr(b_live, dead_helper)

    b2 = EventBus(queue_maxsize=2)
    ready_ev = asyncio.Event()
    drain_ev = asyncio.Event()
    kept_types: list[str] = []

    async def _slow_sub() -> None:
        agen = b2.subscribe_events()
        first_task = asyncio.create_task(agen.__anext__())
        await asyncio.sleep(0)
        ready_ev.set()
        await drain_ev.wait()
        kept_types.append((await first_task).event_type)
        async for item in agen:
            kept_types.append(item.event_type)

    sub_task = asyncio.create_task(_slow_sub())
    await asyncio.wait_for(ready_ev.wait(), timeout=2.0)
    for et, payload in (
        ("job.progress", {"s": 1}),
        ("job.progress", {"s": 2}),
        ("job.done", {"job_id": "jt"}),
        ("job.failed", {"job_id": "jt"}),
    ):
        b2.publish_sync(et, payload)
        await asyncio.sleep(0)
    drain_ev.set()
    await asyncio.sleep(0.01)
    b2.shutdown()
    await asyncio.wait_for(sub_task, timeout=2.0)
    assert kept_types[-2:] == ["job.done", "job.failed"]


@pytest.mark.asyncio
async def test_boot_recover_checkpoints_and_409_unsupported_resume(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify boot_recover orphan cleanup, checkpoint deduplication, and HTTP resume status codes (200/400/409)."""
    st = temp_project_store
    orphan = st.temp_dir / "orphan.tmp"
    orphan.write_text("s", encoding="utf-8")
    with st.get_sqlite_session() as s:
        s.add_all(
            [
                Job(id="jr", kind="predict", params_json={}, status="running", eta_s=42),
                Job(id="jq", kind="predict", params_json={}, status="queued", eta_s=18),
                Job(id="jp", kind="predict", params_json={}, status="pending", eta_s=9),
                Job(id="jd", kind="predict", params_json={}, status="done"),
            ]
        )
        s.commit()

    jm = JobManager()
    try:
        boot_recover(st)
        assert not orphan.exists()
        with st.get_sqlite_session() as s:
            boot_jobs = [s.get(Job, jid) for jid in ("jr", "jq", "jp", "jd")]
            assert [(r.status, r.eta_s) for r in boot_jobs if r is not None] == [
                ("interrupted", None),
                ("failed", None),
                ("failed", None),
                ("done", None),
            ]

        pq_out = st.project_dir / "s1.parquet"
        pq.write_table(pa.table({"id": [1, 2, 3]}), pq_out)
        ctx = JobContext("jr", "predict", {}, st, threading.Event())
        ctx.record_checkpoint("s1", "c1", str(pq_out), 2, 10)
        ctx.record_checkpoint("s1", "c1", str(pq_out), 3, 20)
        assert ctx.is_checkpoint_done("s1", "c1")
        with st.get_sqlite_session() as s:
            cps = s.query(JobCheckpoint).filter_by(job_id="jr", step="s1", chunk_key="c1").all()
            assert len(cps) == 1
            assert cps[0].row_count == 3
    finally:
        jm.shutdown()

    monkeypatch.setattr("fused_engine.ingest.run_ingest_job", lambda _c: None)
    with st.get_sqlite_session() as s:
        s.add_all(
            [
                Job(id="i_imp", kind="import", params_json={}, status="interrupted"),
                Job(id="d_imp", kind="import", params_json={}, status="done"),
                Job(id="u_xyz", kind="unknown_xyz", params_json={}, status="interrupted"),
                Job(id="u_inc", kind="incremental_match", params_json={}, status="interrupted"),
                Job(id="u_bmk", kind="benchmark", params_json={}, status="failed"),
            ]
        )
        s.commit()

    assert (await client.post("/api/v1/jobs/i_imp/resume")).status_code == 200
    assert await asyncio.to_thread(manager_mod.job_manager.wait_for_job_idle, "i_imp", 5.0)
    assert (await client.post("/api/v1/jobs/d_imp/resume")).status_code == 400
    assert (await client.post("/api/v1/jobs/u_xyz/resume")).status_code == 400

    for unsup_id in ("u_inc", "u_bmk"):
        r409 = await client.post(f"/api/v1/jobs/{unsup_id}/resume")
        assert r409.status_code == 409
        assert r409.json()["code"] == "JOB_RESUME_UNSUPPORTED"


def test_job_already_active_timeout_raises_409(temp_project_store: ProjectStore) -> None:
    """Verify FuseProblemError(409, JOB_ALREADY_ACTIVE) when active_wait_timeout_s expires on duplicate job_id."""
    jm = JobManager(active_wait_timeout_s=0.05)
    st = temp_project_store
    started = threading.Event()
    release = threading.Event()

    def _hold(_ctx: JobContext) -> None:
        started.set()
        release.wait(timeout=5.0)

    try:
        jm.submit_job(st, "predict", {}, _hold, job_id="active_job_1")
        assert started.wait(timeout=5.0)
        with pytest.raises(FuseProblemError) as exc_info:
            jm.submit_job(st, "predict", {}, lambda _c: None, job_id="active_job_1")
        assert exc_info.value.status_code == 409
        assert exc_info.value.code == "JOB_ALREADY_ACTIVE"
        assert "Wait for the previous job to finish" in exc_info.value.remediation
    finally:
        release.set()
        jm.shutdown()


def test_temp_file_cleanup_on_job_success(temp_project_store: ProjectStore) -> None:
    """Verify ctx.cleanup() closes cursors and unlinks registered temp files before _mark_done and job.done."""
    st = temp_project_store
    jm = JobManager()
    done_ev = threading.Event()
    tmp_file = st.temp_dir / "success_temp.parquet"
    part_file = st.temp_dir / "success_temp.parquet.part"
    orig_pub = event_bus.publish_sync
    orig_mark_done = manager_mod._mark_done
    contexts: list[JobContext] = []
    cleanup_states: list[tuple[str, bool, bool, int]] = []

    def _success_runner(ctx: JobContext) -> None:
        tmp_file.write_text("temp_data", encoding="utf-8")
        part_file.write_text("part_data", encoding="utf-8")
        ctx.register_temp_file(tmp_file)
        ctx.get_duckdb_cursor().execute("SELECT 1")
        contexts.append(ctx)
        assert tmp_file.exists()
        assert part_file.exists()
        assert ctx.active_cursor_count == 1

    def _spy_mark_done(store: ProjectStore, jid: str, cancel_ev: threading.Event) -> bool:
        if jid == "j_succ":
            cleanup_states.append(("mark_done", tmp_file.exists(), part_file.exists(), contexts[0].active_cursor_count))
        return orig_mark_done(store, jid, cancel_ev)

    def _spy(et: str, d: dict[str, Any]) -> Any:
        if et == "job.done" and d.get("job_id") == "j_succ":
            cleanup_states.append(("job.done", tmp_file.exists(), part_file.exists(), contexts[0].active_cursor_count))
            done_ev.set()
        return orig_pub(et, d)

    try:
        with (
            patch.object(manager_mod, "_mark_done", side_effect=_spy_mark_done),
            patch.object(event_bus, "publish_sync", side_effect=_spy),
        ):
            jm.submit_job(st, "predict", {}, _success_runner, job_id="j_succ")
            assert done_ev.wait(timeout=5.0)
            assert jm.wait_for_job_idle("j_succ", timeout=5.0)
        assert cleanup_states == [("mark_done", False, False, 0), ("job.done", False, False, 0)]
        assert not tmp_file.exists()
        assert not part_file.exists()
    finally:
        jm.shutdown()


def test_job_manager_shutdown_drains_work_queue(temp_project_store: ProjectStore) -> None:
    """Verify JobManager.shutdown drains lingering queued items via public queue inspection."""
    jm = JobManager()
    st = temp_project_store
    gate_started = threading.Event()
    gate_release = threading.Event()
    executed: list[str] = []

    def _gate(_ctx: JobContext) -> None:
        gate_started.set()
        gate_release.wait(timeout=0.05)

    try:
        jm.submit_job(st, "predict", {}, _gate, job_id="j_drain_gate")
        assert gate_started.wait(timeout=5.0)
        jm.submit_job(st, "predict", {}, lambda _c: executed.append("l1"), job_id="lingering_1")
        jm.submit_job(st, "predict", {}, lambda _c: executed.append("l2"), job_id="lingering_2")
        assert jm.pending_queue_size() == 2
    finally:
        jm.shutdown()
        gate_release.set()

    assert jm.pending_queue_size() == 0
    assert executed == []


def test_zero_row_parquet_validation_in_checkpoint(temp_project_store: ProjectStore) -> None:
    """Verify is_checkpoint_done validates Parquet metadata for row_count >= 0."""
    st = temp_project_store
    with st.get_sqlite_session() as s:
        s.add(Job(id="j_zero", kind="predict", params_json={}, status="running"))
        s.commit()

    ctx = JobContext("j_zero", "predict", {}, st, threading.Event())
    corrupt_out = st.project_dir / "corrupt_zero.parquet"
    corrupt_out.write_bytes(b"")
    ctx.record_checkpoint("step_corrupt", "c_corrupt", str(corrupt_out), row_count=0, duration_ms=5)
    assert not ctx.is_checkpoint_done("step_corrupt", "c_corrupt")

    valid_zero_out = st.project_dir / "valid_zero.parquet"
    pq.write_table(pa.table({"col1": pa.array([], type=pa.string())}), valid_zero_out)
    ctx.record_checkpoint("step_valid", "c_valid", str(valid_zero_out), row_count=0, duration_ms=5)
    assert ctx.is_checkpoint_done("step_valid", "c_valid")

    ctx.record_checkpoint("step_mismatch", "c_mismatch", str(valid_zero_out), row_count=10, duration_ms=5)
    assert not ctx.is_checkpoint_done("step_mismatch", "c_mismatch")


def test_checkpoint_norm_prefix_parquet_and_cursor_cancel_close(
    temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify norm_people.parquet checks disk/row count and get_duckdb_cursor closes without _pulse on cancel race."""
    st = temp_project_store
    with st.get_sqlite_session() as s:
        s.add(Job(id="j_norm_cp", kind="normalize", params_json={}, status="running"))
        s.commit()

    ctx = JobContext("j_norm_cp", "normalize", {}, st, threading.Event())
    norm_pq = st.project_dir / "norm_people.parquet"
    ctx.record_checkpoint("materialize", "people", "norm_people.parquet", row_count=2, duration_ms=5)
    assert not ctx.is_checkpoint_done("materialize", "people")
    norm_pq.write_bytes(b"not_parquet")
    assert not ctx.is_checkpoint_done("materialize", "people")
    pq.write_table(pa.table({"id": [1, 2]}), norm_pq)
    assert ctx.is_checkpoint_done("materialize", "people")
    ctx.record_checkpoint("materialize", "virt", "norm_people", row_count=2, duration_ms=5)
    assert ctx.is_checkpoint_done("materialize", "virt")

    raw_cur: Any = MagicMock()

    def _racy_cursor() -> Any:
        ctx.cancel_flag.set()
        return raw_cur

    monkeypatch.setattr(st, "get_duckdb_cursor", _racy_cursor)
    with pytest.raises(JobCancelledException):
        ctx.get_duckdb_cursor()
    raw_cur.close.assert_called_once()
    raw_cur.interrupt.assert_not_called()
    assert ctx.active_cursor_count == 0


@pytest.mark.asyncio
async def test_list_jobs_filtering_pagination_and_job_progress(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify GET /api/v1/jobs status/kind filtering + pagination and GET /api/v1/jobs/{job_id}/progress 200/404."""
    with temp_project_store.get_sqlite_session() as s:
        s.add_all(
            [
                Job(
                    id="j1",
                    kind="predict",
                    status="done",
                    progress=1.0,
                    created_at=datetime(2026, 1, 1, 0, 0, 1, tzinfo=UTC),
                ),
                Job(
                    id="j2",
                    kind="predict",
                    status="running",
                    progress=0.4,
                    eta_s=12,
                    created_at=datetime(2026, 1, 1, 0, 0, 2, tzinfo=UTC),
                ),
                Job(
                    id="j3",
                    kind="import",
                    status="done",
                    progress=1.0,
                    created_at=datetime(2026, 1, 1, 0, 0, 3, tzinfo=UTC),
                ),
                Job(
                    id="j4",
                    kind="predict",
                    status="done",
                    progress=1.0,
                    error="warn",
                    created_at=datetime(2026, 1, 1, 0, 0, 4, tzinfo=UTC),
                ),
            ]
        )
        s.commit()

    p1 = (await client.get("/api/v1/jobs?status=done&offset=0&limit=2")).json()
    p2 = (await client.get("/api/v1/jobs?status=done&offset=2&limit=2")).json()
    assert [r["id"] for r in p1["rows"]] == ["j4", "j3"]
    assert p1["total"] == 3
    assert p1["next_offset"] == 2
    assert [r["id"] for r in p2["rows"]] == ["j1"]
    assert p2["total"] == 3
    assert p2["next_offset"] is None

    by_kind = (await client.get("/api/v1/jobs?kind=predict&status=done")).json()
    assert [r["id"] for r in by_kind["rows"]] == ["j4", "j1"]
    assert by_kind["total"] == 2

    j2_detail = await client.get("/api/v1/jobs/j2")
    assert j2_detail.status_code == 200
    assert j2_detail.json()["progress"] == 0.4
    assert j2_detail.json()["eta_s"] == 12
    assert (await client.get("/api/v1/jobs/j2/progress")).status_code == 404


@pytest.mark.asyncio
async def test_event_bus_live_seq_dedup() -> None:
    """Verify subscribe_events updates max_seq across replay/live boundaries, drops duplicates, and guards full terminal queues."""
    bus = EventBus()
    assert bus._seq_counter == 0
    assert bus._shutting_down is False
    bus.publish_sync("job.started", {"job_id": "jx"})
    bus.publish_sync("job.progress", {"job_id": "jx"})
    sub_ready = asyncio.Event()
    live_seen: list[int] = []

    async def _reader() -> None:
        gen = bus.subscribe_events(last_event_id=1)
        nxt = asyncio.create_task(gen.__anext__())
        await asyncio.sleep(0)
        sub_ready.set()
        live_seen.append((await nxt).seq)
        async for item in gen:
            live_seen.append(item.seq)

    task = asyncio.create_task(_reader())
    await asyncio.wait_for(sub_ready.wait(), timeout=2.0)
    sub_obj = next(iter(bus._subscribers))
    for seq, et in (
        (2, "job.progress"),
        (5, "job.progress"),
        (4, "job.progress"),
        (5, "job.progress"),
        (6, "job.done"),
    ):
        EventBus.put_subscriber_event(sub_obj.queue, EngineEvent(et, {"job_id": "jx"}, seq=seq))
    await asyncio.sleep(0.01)
    bus.shutdown()
    assert bus._shutting_down is True
    await asyncio.wait_for(task, timeout=2.0)
    assert live_seen == [2, 5, 6]
    bus.reset()
    assert bus._shutting_down is False

    term_q: asyncio.Queue[EngineEvent | None] = asyncio.Queue(maxsize=2)
    EventBus.put_subscriber_event(term_q, EngineEvent("job.done", {}, seq=1))
    EventBus.put_subscriber_event(term_q, EngineEvent("job.failed", {}, seq=2))
    EventBus.put_subscriber_event(term_q, EngineEvent("job.started", {}, seq=3))
    assert [e.event_type if e else None for e in term_q._queue] == ["job.done", "job.failed"]
    EventBus.put_subscriber_event(term_q, None)
    assert [e.event_type if e else None for e in term_q._queue] == ["job.failed", None]


@pytest.mark.asyncio
async def test_event_bus_concurrent_publish_sync_preserves_seq_order() -> None:
    """Verify concurrent publish_sync threads dispatch strictly monotonic seqs to live subscribers."""
    bus_mt = EventBus(queue_maxsize=256)
    mt_ready = asyncio.Event()
    mt_seqs: list[int] = []

    async def _mt_reader() -> None:
        gen = bus_mt.subscribe_events()
        nxt = asyncio.create_task(gen.__anext__())
        await asyncio.sleep(0)
        mt_ready.set()
        mt_seqs.append((await nxt).seq)
        async for ev in gen:
            mt_seqs.append(ev.seq)

    mt_task = asyncio.create_task(_mt_reader())
    await asyncio.wait_for(mt_ready.wait(), timeout=2.0)
    barrier = threading.Barrier(4)

    def _pub_worker(tid: int) -> None:
        barrier.wait(timeout=5.0)
        for i in range(15):
            bus_mt.publish_sync("job.progress", {"job_id": f"t_{tid}", "i": i})

    threads = [threading.Thread(target=_pub_worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    await asyncio.sleep(0.02)
    bus_mt.shutdown()
    await asyncio.wait_for(mt_task, timeout=2.0)
    assert mt_seqs == list(range(1, 61))


def test_report_progress_5s_cooldown_skips_low_memory_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 5s timestamp guard short-circuits at t=0.0, respects exact >=5.0 boundary, and only starts cooldown on low memory."""
    now_t = 0.0
    is_low = True
    monkeypatch.setattr("fused_engine.jobs.context.time.monotonic", lambda: now_t)
    low_calls = 0
    emitted_low: list[dict[str, object]] = []
    orig_pub = event_bus.publish_job_event

    def _spy_pub(event_type: str, *args: object, **kw: object) -> EngineEvent:
        if event_type == "governor.low_memory":
            emitted_low.append(dict(kw))
        return orig_pub(event_type, *args, **kw)  # type: ignore[arg-type]

    def _count_low() -> bool:
        nonlocal low_calls
        low_calls += 1
        return is_low

    monkeypatch.setattr(event_bus, "publish_job_event", _spy_pub)
    gov = SimpleNamespace(is_low_memory=_count_low, get_memory_info=lambda: MemoryInfo(8 << 30, 100 << 20))
    ctx = JobContext("j_cd", "predict", {}, SimpleNamespace(governor=gov), threading.Event())  # type: ignore[arg-type]
    assert ctx._last_low_memory_time == float("-inf")
    ctx.report_progress(1, 10)
    assert low_calls == 1
    assert ctx._last_low_memory_time == 0.0
    assert len(emitted_low) == 1
    assert emitted_low[0]["available_bytes"] == (100 << 20)
    for step_t in (0.0, 1.0, 4.99):
        now_t = step_t
        ctx.report_progress(2, 10)
    assert low_calls == 1
    is_low = False
    now_t = 5.0
    ctx.report_progress(3, 10)
    assert low_calls == 2
    assert ctx._last_low_memory_time == 0.0
    assert len(emitted_low) == 1
    is_low = True
    now_t = 6.0
    ctx.report_progress(4, 10)
    assert low_calls == 3
    assert ctx._last_low_memory_time == 6.0
    assert len(emitted_low) == 2


@pytest.mark.asyncio
async def test_f061_event_bus_scopes_project_events_and_clears_buffer_on_switch() -> None:
    """Verify F-061: switching active project clears Project A replay buffer and drops late Project A events."""
    bus = EventBus()
    bus.set_active_project("C:/work/proj_a")
    ev_a = bus.publish_job_event("job.done", "j_proj_a", "predict", 1.0, "A done", project_id="C:/work/proj_a")
    assert ev_a.project_id == "C:/work/proj_a"
    assert ev_a.data["project_id"] == "C:/work/proj_a"

    bus.set_active_project("C:/work/proj_b")
    replayed_b, _gap = bus.get_replay_window(0)
    assert replayed_b == []

    received: list[EngineEvent] = []
    ready = asyncio.Event()

    async def _collect() -> None:
        gen = bus.subscribe_events()
        ready.set()
        async for ev in gen:
            received.append(ev)
            if ev.data.get("job_id") == "j_proj_b":
                break
        await gen.aclose()

    task = asyncio.create_task(_collect())
    await asyncio.wait_for(ready.wait(), timeout=2.0)
    await asyncio.sleep(0)

    bus.publish_job_event("job.done", "j_proj_a_late", "train", 1.0, "Late A", project_id="C:\\work\\proj_a")
    ev_b = bus.publish_job_event("job.done", "j_proj_b", "profile", 1.0, "B done", project_id="C:/work/proj_b")
    await asyncio.wait_for(task, timeout=2.0)

    assert ev_b.seq > ev_a.seq
    assert [e.data.get("job_id") for e in received] == ["j_proj_b"]
    assert bus.get_replay_events(0) == [ev_b]


@pytest.mark.asyncio
async def test_f064_subscribe_events_emits_engine_resync_on_replay_gap() -> None:
    """Verify F-064: subscribe_events emits synthetic engine.resync before replayed events when ring buffer evicted events."""
    bus = EventBus(replay_buffer_size=4)
    for i in range(1, 8):
        bus.publish_sync("job.progress", {"job_id": "j_gap", "step_n": i})

    gen_gap = bus.subscribe_events(last_event_id=1)
    first = await anext(gen_gap)
    second = await anext(gen_gap)
    await gen_gap.aclose()

    assert first.event_type == "engine.resync"
    assert first.seq == 0
    assert first.data["reason"] == "replay_gap"
    assert first.data["oldest_available_seq"] == 4
    assert second.seq == 4

    gen_ok = bus.subscribe_events(last_event_id=5)
    no_gap_first = await anext(gen_ok)
    await gen_ok.aclose()
    assert no_gap_first.event_type == "job.progress"
    assert no_gap_first.seq == 6


def test_cancellable_cursor_methods_slow_query_and_interrupt_pulse(
    temp_project_store: ProjectStore, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover CancellableCursor executemany/fetchmany, post-exec cancel, slow-query logging, _ram_summary, and _pulse."""
    st = temp_project_store
    ctx_no_gov = JobContext("j_cur_nogov", "predict", {}, SimpleNamespace(governor=None), threading.Event())  # type: ignore[arg-type]
    raw_err: Any = MagicMock()
    raw_err.executemany.side_effect = RuntimeError("exec_boom")
    cur_no_gov = CancellableCursor(raw_err, ctx_no_gov)
    with pytest.raises(RuntimeError, match="exec_boom"):
        cur_no_gov.executemany()
    cur_no_gov.close()

    ctx = JobContext("j_cur_ops", "predict", {}, st, threading.Event())
    cur = ctx.get_duckdb_cursor()
    cur.execute("CREATE TEMP TABLE t_cur (id INT)")
    cur.executemany("INSERT INTO t_cur VALUES (?)", [[1], [2], [3]])
    cur.execute("SELECT id FROM t_cur ORDER BY id")
    assert cur.fetchmany(2) == [(1,), (2,)]
    assert cur.fetchmany(2) == [(3,)]

    ticks = iter([0.0, 3.0])
    monkeypatch.setattr("fused_engine.jobs.context.time.perf_counter", lambda: next(ticks, 3.0))
    with caplog.at_level(logging.WARNING, logger="fused_engine.jobs.context"):
        cur.execute("SELECT 'secret_lit'")
    assert "Slow DuckDB query" in caplog.text
    assert any(
        tr.get("job_id") == "j_cur_ops" and "SELECT '?'" in str(tr.get("masked_sql")) for tr in get_recent_sql_traces()
    )

    raw_post: Any = MagicMock()
    raw_post.execute.side_effect = lambda *_a: ctx.cancel_flag.set()
    with pytest.raises(JobCancelledException):
        CancellableCursor(raw_post, ctx).execute("SELECT 1")

    raw_pulse: Any = MagicMock()
    pulsed_twice = threading.Event()
    raw_pulse.interrupt.side_effect = lambda: pulsed_twice.set() if raw_pulse.interrupt.call_count >= 2 else None
    pulse_cur = CancellableCursor(raw_pulse, None)
    waits = iter([False, True])
    monkeypatch.setattr(pulse_cur._closed, "wait", lambda timeout=0.05: next(waits, True))
    pulse_cur.interrupt()
    pulse_cur.interrupt()
    assert pulsed_twice.wait(timeout=2.0)
    pulse_cur.close()
    pulse_cur.close()
    pulse_cur.interrupt()
    cur.close()


def test_job_context_cleanup_permission_error_and_checkpoint_artifact_paths(
    temp_project_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover PermissionError chmod cleanup, missing/JSON/non-Parquet checkpoints, external paths, and missing Job rows."""
    st = temp_project_store
    ctx = JobContext("j_cp_missing_row", "predict", {}, st, threading.Event())

    ro_file = st.temp_dir / "readonly.tmp"
    ro_file.write_text("ro", encoding="utf-8")
    ctx.register_temp_file(ro_file)
    orig_unlink = type(ro_file).unlink
    chmod_calls: list[int] = []
    orig_chmod = type(ro_file).chmod
    perm_once = [True]

    def _flaky_unlink(self_p: Path, *, missing_ok: bool = False) -> None:
        if self_p == ro_file and perm_once[0]:
            perm_once[0] = False
            raise PermissionError("read only")
        orig_unlink(self_p, missing_ok=missing_ok)

    def _spy_chmod(self_p: Path, mode: int) -> None:
        chmod_calls.append(mode)
        orig_chmod(self_p, mode)

    monkeypatch.setattr(type(ro_file), "unlink", _flaky_unlink)
    monkeypatch.setattr(type(ro_file), "chmod", _spy_chmod)
    ctx.cleanup()
    assert not ro_file.exists()
    assert stat.S_IWRITE in chmod_calls

    assert ctx.is_checkpoint_done("s_none", "c_none") is False
    ctx.report_progress(1, 2, commit_db=True)

    with st.get_sqlite_session() as s:
        s.add(Job(id="j_cp_json", kind="predict", params_json={}, status="running"))
        s.commit()
    ctx_cp = JobContext("j_cp_json", "predict", {}, st, threading.Event())

    json_ok = st.project_dir / "ok.json"
    json_ok.write_text(json.dumps({"ok": True}), encoding="utf-8")
    ctx_cp.record_checkpoint("s_json", "ok", str(json_ok), 1, 5)
    assert ctx_cp.is_checkpoint_done("s_json", "ok") is True

    json_bad = st.project_dir / "bad.json"
    json_bad.write_text("{not_json", encoding="utf-8")
    ctx_cp.record_checkpoint("s_json", "bad", str(json_bad), 1, 5)
    assert ctx_cp.is_checkpoint_done("s_json", "bad") is False

    ext_txt = tmp_path / "external_out.txt"
    ext_txt.write_text("ext", encoding="utf-8")
    ctx_cp.record_checkpoint("s_ext", "txt", str(ext_txt), 1, 5)
    assert ctx_cp.is_checkpoint_done("s_ext", "txt") is True


@pytest.mark.asyncio
async def test_event_bus_project_filter_invalid_replay_and_shutdown_subscribe() -> None:
    """Cover EngineEvent project_id injection, active_project_id, invalid replay IDs, shutdown subscribe, and _should_deliver."""
    ev = EngineEvent("job.step", {"step": "x"}, project_id="proj_one")
    sse = ev.to_sse_event()
    assert sse.id is None
    assert sse.data is not None
    assert json.loads(sse.data)["project_id"] == "proj_one"

    bus = EventBus()
    bus.set_active_project("proj_one")
    assert bus.active_project_id == "proj_one"
    assert bus.get_replay_window("not_an_int") == ([], False)
    assert bus.get_replay_window(-1) == ([], False)

    ready = asyncio.Event()
    received: list[str] = []

    async def _sub() -> None:
        gen = bus.subscribe_events(job_id="j_keep", project_id="proj_one")
        ready.set()
        async for item in gen:
            received.append(str(item.data.get("job_id")))
            if len(received) == 1:
                break
        await gen.aclose()

    task = asyncio.create_task(_sub())
    await asyncio.wait_for(ready.wait(), timeout=2.0)
    await asyncio.sleep(0)

    closed_loop = asyncio.new_event_loop()
    closed_loop.close()

    class _ClosedSub:
        def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
            self.queue: asyncio.Queue[EngineEvent | None] = asyncio.Queue()
            self.loop = loop
            self.job_id: str | None = None
            self.project_id: str | None = None

    bus._subscribers.add(_ClosedSub(closed_loop))  # type: ignore[arg-type]

    bus.publish_sync("job.progress", {"job_id": "j_other"}, project_id="proj_one")
    bus.publish_sync("job.progress", {"job_id": "j_keep"}, project_id="proj_two")
    bus.publish_sync("job.done", {"job_id": "j_keep"}, project_id="proj_one")
    await asyncio.wait_for(task, timeout=2.0)
    assert received == ["j_keep"]

    bus.shutdown()
    items = [item async for item in bus.subscribe_events()]
    assert items == []


def test_context_sql_trace_buffer_slow_threshold_and_exec_error_kills(
    temp_project_store: ProjectStore, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill SQL trace buffer, threshold boundary, and perf_counter duration_ms mutants in jobs/context.py."""
    import fused_engine.jobs.context as ctx_mod

    assert ctx_mod.SLOW_QUERY_THRESHOLD_MS == 2000.0
    assert ctx_mod._SQL_TRACE_BUFFER.maxlen == 25
    ctx_mod._SQL_TRACE_BUFFER.clear()
    ctx_mod._record_trace("j_empty", 1.0, "ok", raw_sql="")
    assert "masked_sql" not in get_recent_sql_traces()[-1]
    for idx in range(26):
        ctx_mod._record_trace(f"j_cap_{idx}", 1.0, "ok", raw_sql="SELECT 1")
    assert len(get_recent_sql_traces()) == 25

    ctx = JobContext("j_trace_ms", "predict", {}, temp_project_store, threading.Event())
    cur = ctx.get_duckdb_cursor()
    ticks = iter([0.1, 0.223456, 0.1, 0.223456])
    monkeypatch.setattr("fused_engine.jobs.context.time.perf_counter", lambda: next(ticks, 0.223456))
    cur.execute("SELECT 'fast_secret'")
    cur.execute("SELECT ? AS val", ["p1"])
    raw_snap = ctx_mod._SQL_TRACE_BUFFER[-1]
    assert raw_snap["duration_ms"] == 123.46
    assert str(raw_snap["duration_ms"]) == "123.46"
    assert raw_snap["raw_sql"] == "SELECT ? AS val"
    assert raw_snap["masked_sql"] == ""
    traces = get_recent_sql_traces()
    assert traces[-2]["masked_sql"] == "SELECT '?'"
    assert traces[-1]["masked_sql"] == "SELECT ? AS val"

    for dt_s, exp_slow in ((1.99999, False), (2.0, True), (2.00001, True)):
        caplog.clear()
        seq = iter([0.0, dt_s])
        monkeypatch.setattr("fused_engine.jobs.context.time.perf_counter", lambda s=seq, d=dt_s: next(s, d))
        with caplog.at_level(logging.WARNING, logger="fused_engine.jobs.context"):
            cur.execute("SELECT 'bnd'")
        buf_top = ctx_mod._SQL_TRACE_BUFFER[-1]
        assert (buf_top["raw_sql"] == "") is exp_slow
        assert (buf_top["masked_sql"] == "SELECT '?'") is exp_slow
        assert ("Slow DuckDB query" in caplog.text) is exp_slow

    raw_no_args: Any = MagicMock()
    ctx_mod._SQL_TRACE_BUFFER.clear()
    CancellableCursor(raw_no_args, ctx).execute()
    assert list(ctx_mod._SQL_TRACE_BUFFER) == []
    cur.close()


def test_context_sleep_platform_and_exec_error_ram_kills(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill _set_thread_sleep_prevention platform guards, _ram_summary, and error duration_ms mutants."""
    import fused_engine.jobs.context as ctx_mod

    fake_k32 = SimpleNamespace(SetThreadExecutionState=MagicMock(return_value=1))
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32=fake_k32), raising=False)
    for non_win in ("linux", "zos"):
        monkeypatch.setattr(sys, "platform", non_win)
        _set_thread_sleep_prevention(True)
    fake_k32.SetThreadExecutionState.assert_not_called()

    monkeypatch.setattr(sys, "platform", "".join(["win", "32"]))
    monkeypatch.setattr(ctypes, "windll", None, raising=False)
    _set_thread_sleep_prevention(True)
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32=fake_k32), raising=False)
    _set_thread_sleep_prevention(True)
    fake_k32.SetThreadExecutionState.assert_called_once_with(0x80000001)

    gov_rss = SimpleNamespace(get_memory_info=lambda: MemoryInfo(1000, 500), get_process_rss_bytes=lambda: 250)
    ctx_rss = JobContext("j_err_rss", "predict", {}, SimpleNamespace(governor=gov_rss), threading.Event())  # type: ignore[arg-type]
    raw_err: Any = MagicMock()
    raw_err.execute.side_effect = RuntimeError("fail_sql")
    ticks = iter([0.1, 0.223456])
    monkeypatch.setattr("fused_engine.jobs.context.time.perf_counter", lambda: next(ticks, 0.223456))
    ctx_mod._SQL_TRACE_BUFFER.clear()
    with pytest.raises(RuntimeError, match="fail_sql"):
        CancellableCursor(raw_err, ctx_rss).execute("SELECT 'pii'")
    err_tr = get_recent_sql_traces()[-1]
    assert err_tr["status"] == "error"
    assert err_tr["duration_ms"] == 123.46
    assert str(err_tr["duration_ms"]) == "123.46"
    assert err_tr["masked_sql"] == "SELECT '?'"
    assert err_tr["resources"] == {"available_bytes": 500, "total_bytes": 1000, "process_rss_bytes": 250}

    gov_norss = SimpleNamespace(get_memory_info=lambda: MemoryInfo(2000, 800))
    ctx_norss = JobContext("j_err_norss", "predict", {}, SimpleNamespace(governor=gov_norss), threading.Event())  # type: ignore[arg-type]
    with pytest.raises(RuntimeError):
        CancellableCursor(raw_err, ctx_norss).execute("SELECT 1")
    assert get_recent_sql_traces()[-1]["resources"] == {
        "available_bytes": 800,
        "total_bytes": 2000,
        "process_rss_bytes": None,
    }


def test_context_exec_error_cancel_and_interrupt_kills(temp_project_store: ProjectStore) -> None:
    """Kill _on_exec_error empty-SQL, nogov, InterruptException, and cancelled-flag mutants."""
    import duckdb

    import fused_engine.jobs.context as ctx_mod

    raw_err: Any = MagicMock()
    raw_err.execute.side_effect = RuntimeError("fail_sql")
    ctx_nogov = JobContext("j_err_nogov", "predict", {}, SimpleNamespace(governor=None), threading.Event())  # type: ignore[arg-type]
    with pytest.raises(RuntimeError):
        CancellableCursor(raw_err, ctx_nogov).execute("SELECT 1")
    assert get_recent_sql_traces()[-1]["resources"] == {}

    ctx_mod._SQL_TRACE_BUFFER.clear()
    with pytest.raises(RuntimeError):
        CancellableCursor(raw_err, ctx_nogov).execute()
    assert list(ctx_mod._SQL_TRACE_BUFFER) == []

    raw_intr: Any = MagicMock()
    raw_intr.execute.side_effect = duckdb.InterruptException("int")
    with pytest.raises(JobCancelledException):
        CancellableCursor(raw_intr, ctx_nogov).execute("SELECT 1")

    ctx_canc = JobContext("j_err_canc", "predict", {}, temp_project_store, threading.Event())
    raw_post_canc: Any = MagicMock()

    def _post_canc(*_a: Any) -> None:
        ctx_canc.cancel_flag.set()
        raise RuntimeError("x")

    raw_post_canc.execute.side_effect = _post_canc
    with pytest.raises(JobCancelledException):
        CancellableCursor(raw_post_canc, ctx_canc).execute()


def test_context_cursor_pulse_loop_kills(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill CancellableCursor interrupt/_pulse thread, daemon, timeout, 1200-cap, and pulsing-guard mutants."""
    threads_created: list[dict[str, Any]] = []
    orig_thread = threading.Thread

    def _spy_thread(*args: Any, **kwargs: Any) -> threading.Thread:
        t = orig_thread(*args, **kwargs)
        threads_created.append({"daemon": kwargs.get("daemon"), "thread": t})
        return t

    monkeypatch.setattr(threading, "Thread", _spy_thread)

    raw_fast: Any = MagicMock()
    cur_fast = CancellableCursor(raw_fast, None)
    assert cur_fast._pulsing is False
    wait_args_fast: list[float] = []

    def _wait_fast(timeout: float = 0.05) -> bool:
        wait_args_fast.append(timeout)
        return True

    monkeypatch.setattr(cur_fast._closed, "wait", _wait_fast)
    cur_fast.interrupt()
    threads_created[-1]["thread"].join(timeout=2.0)
    assert threads_created[-1]["daemon"] is True
    assert wait_args_fast == [0.05]
    assert raw_fast.interrupt.call_count == 1
    assert cur_fast._pulsing is False

    raw_mid: Any = MagicMock()
    cur_mid = CancellableCursor(raw_mid, None)
    wait_mid = [0]

    def _wait_then_close(timeout: float = 0.05) -> bool:
        wait_mid[0] += 1
        cur_mid._closed.set()
        return False

    monkeypatch.setattr(cur_mid._closed, "wait", _wait_then_close)
    cur_mid.interrupt()
    threads_created[-1]["thread"].join(timeout=2.0)
    assert wait_mid == [1]
    assert raw_mid.interrupt.call_count == 1

    raw_1200: Any = MagicMock()
    cur_1200 = CancellableCursor(raw_1200, None)
    wait_1200 = [0]

    def _wait_1200(timeout: float = 0.05) -> bool:
        wait_1200[0] += 1
        return False

    monkeypatch.setattr(cur_1200._closed, "wait", _wait_1200)
    cur_1200.interrupt()
    threads_created[-1]["thread"].join(timeout=5.0)
    assert wait_1200 == [1200]
    assert raw_1200.interrupt.call_count == 1201
    assert cur_1200._pulsing is False


def test_context_cursor_dedup_and_close_kills(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill CancellableCursor _pulsing dedup and close lock/active-list mutants."""
    threads_created: list[threading.Thread] = []
    orig_thread = threading.Thread

    def _spy_t(*args: Any, **kwargs: Any) -> threading.Thread:
        t = orig_thread(*args, **kwargs)
        threads_created.append(t)
        return t

    monkeypatch.setattr(threading, "Thread", _spy_t)
    gate_in = threading.Event()
    gate_go = threading.Event()
    cur_dup = CancellableCursor(MagicMock(), None)

    def _wait_gate(timeout: float = 0.05) -> bool:
        gate_in.set()
        gate_go.wait(timeout=2.0)
        return True

    monkeypatch.setattr(cur_dup._closed, "wait", _wait_gate)
    cur_dup.interrupt()
    assert gate_in.wait(timeout=2.0)
    cur_dup.interrupt()
    assert len(threads_created) == 1
    gate_go.set()
    threads_created[-1].join(timeout=2.0)
    cur_dup.interrupt()
    threads_created[-1].join(timeout=2.0)
    assert len(threads_created) == 2

    ctx_nolock: Any = SimpleNamespace(_cursor_lock=None, _active_cursors=[])
    cur_nl = CancellableCursor(MagicMock(), ctx_nolock)
    ctx_nolock._active_cursors.append(cur_nl)
    cur_nl.close()
    assert ctx_nolock._active_cursors == []
    CancellableCursor(MagicMock(), SimpleNamespace(_cursor_lock=None, _active_cursors=None)).close()


def test_context_cleanup_missing_ok_and_repr_kills(
    temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill JobContext repr=False, _last_sse_emit_time default, close_cursors, and cleanup missing_ok=True mutants."""
    ctx = JobContext("j_ctx_clean", "predict", {}, temp_project_store, threading.Event())
    assert "_active_cursors" not in repr(ctx)
    assert "_cursor_lock" not in repr(ctx)
    assert ctx._last_sse_emit_time == 0.0
    raw_d = MagicMock()
    monkeypatch.setattr(temp_project_store, "get_duckdb_cursor", lambda: raw_d)
    c_held = ctx.get_duckdb_cursor()
    ctx.close_cursors()
    raw_d.close.assert_called_once()
    assert ctx.active_cursor_count == 0
    assert c_held._closed.is_set()

    f_norm = temp_project_store.temp_dir / "clean_ok.tmp"
    f_perm = temp_project_store.temp_dir / "clean_perm.tmp"
    f_norm.write_text("1", encoding="utf-8")
    f_perm.write_text("2", encoding="utf-8")
    ctx.register_temp_file(f_norm)
    ctx.register_temp_file(f_norm)
    ctx.register_temp_file(f_perm)
    assert len(ctx._temp_files) == 2

    unlink_flags: list[bool] = []
    orig_unlink = Path.unlink
    perm_once = [True]

    def _spy_unlink(self_p: Path, missing_ok: bool = False) -> None:
        unlink_flags.append(missing_ok)
        if self_p == f_perm and perm_once[0]:
            perm_once[0] = False
            raise PermissionError("ro")
        orig_unlink(self_p, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", _spy_unlink)
    ctx.cleanup()
    assert unlink_flags == [True, True, True]


def test_context_report_progress_clamping_and_retry_kills(
    temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill report_progress clamping, done boundary, and @retriable_uow mutants."""
    from sqlalchemy.exc import OperationalError

    st = temp_project_store
    with st.get_sqlite_session() as s:
        s.add(Job(id="j_prog_b", kind="predict", params_json={}, status="running"))
        s.commit()

    monkeypatch.setattr(st.governor, "is_low_memory", lambda: False)
    ctx = JobContext("j_prog_b", "predict", {}, st, threading.Event())
    ctx.report_progress(0, 0)
    ctx.report_progress(-1, -1)
    ctx.report_progress(-5, 10)
    assert ctx._last_progress == 0.0
    with st.get_sqlite_session() as s:
        j_row = s.get(Job, "j_prog_b")
        assert j_row is not None
        assert j_row.progress == 0.0

    orig_sess = st.get_sqlite_session
    fail_once = [True]

    def _flaky_sess() -> Any:
        if fail_once[0]:
            fail_once[0] = False
            raise OperationalError("UPDATE", {}, Exception("database is locked"))
        return orig_sess()

    with (
        patch.object(st, "get_sqlite_session", side_effect=_flaky_sess),
        patch("fused_engine.storage.database.time.sleep"),
    ):
        ctx.report_progress(4, 10, commit_db=True)
    with st.get_sqlite_session() as s:
        j_row = s.get(Job, "j_prog_b")
        assert j_row is not None
        assert j_row.progress == pytest.approx(0.4)

    ctx.report_progress(15, 10)
    assert ctx._last_progress == 1.0
    with st.get_sqlite_session() as s:
        j_row = s.get(Job, "j_prog_b")
        assert j_row is not None
        assert j_row.progress == 1.0
        j_row.progress = 0.25
        s.commit()

    ctx.report_progress(1, 10)
    with st.get_sqlite_session() as s:
        j_row = s.get(Job, "j_prog_b")
        assert j_row is not None
        assert j_row.progress == 1.0

    ctx_zero_tot = JobContext("j_prog_b", "predict", {}, st, threading.Event())
    ctx_zero_tot.report_progress(1, 0)
    assert ctx_zero_tot._last_progress == 1.0


def test_context_report_progress_4hz_sse_interval_kills(
    temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill report_progress 4Hz SSE due-interval boundary and modulo mutants."""
    st = temp_project_store
    now_val = 0.0
    sse_emits: list[float] = []
    monkeypatch.setattr("fused_engine.jobs.context.time.monotonic", lambda: now_val)
    monkeypatch.setattr(
        event_bus,
        "publish_job_event",
        lambda et, _jid, _k, eff, *_a, **_kw: sse_emits.append(eff) if et == "job.progress" else None,
    )
    monkeypatch.setattr(st.governor, "is_low_memory", lambda: False)

    ctx = JobContext("j_prog_sse", "predict", {}, st, threading.Event())
    ctx.report_progress(0, 10)
    assert len(sse_emits) == 1

    ctx._last_sse_emit_time = -0.1
    now_val = -0.05
    ctx.report_progress(1, 10)
    assert len(sse_emits) == 1

    ctx._last_sse_emit_time = 0.5
    now_val = 0.75
    ctx.report_progress(2, 10)
    assert len(sse_emits) == 2

    ctx._last_sse_emit_time = 0.5
    now_val = 1.1
    ctx.report_progress(3, 10)
    assert len(sse_emits) == 3


def test_context_checkpoint_validation_and_relativize_kills(temp_project_store: ProjectStore, tmp_path: Path) -> None:
    """Kill checkpoint SQL filters, artifact validation, and _relativize_output_path mutants."""
    st = temp_project_store
    with st.get_sqlite_session() as s:
        s.add_all(
            [
                Job(id="j_a", kind="predict", params_json={}, status="running"),
                Job(id="j_m", kind="predict", params_json={}, status="running", eta_s=99),
                Job(id="j_z", kind="predict", params_json={}, status="running"),
            ]
        )
        s.flush()
        s.add_all(
            [
                JobCheckpoint(
                    job_id="j_a",
                    step="s_m",
                    chunk_key="c_m",
                    status="done",
                    output_path="x",
                    row_count=1,
                    duration_ms=1,
                ),
                JobCheckpoint(
                    job_id="j_z",
                    step="s_m",
                    chunk_key="c_m",
                    status="done",
                    output_path="x",
                    row_count=1,
                    duration_ms=1,
                ),
                JobCheckpoint(
                    job_id="j_m",
                    step="s_a",
                    chunk_key="c_m",
                    status="done",
                    output_path="x",
                    row_count=1,
                    duration_ms=1,
                ),
                JobCheckpoint(
                    job_id="j_m",
                    step="s_z",
                    chunk_key="c_m",
                    status="done",
                    output_path="x",
                    row_count=1,
                    duration_ms=1,
                ),
                JobCheckpoint(
                    job_id="j_m",
                    step="s_m",
                    chunk_key="c_z",
                    status="done",
                    output_path="x",
                    row_count=1,
                    duration_ms=1,
                ),
                JobCheckpoint(
                    job_id="j_m",
                    step="s_m",
                    chunk_key="c_canc",
                    status="cancelled",
                    output_path="x",
                    row_count=1,
                    duration_ms=1,
                ),
                JobCheckpoint(
                    job_id="j_m",
                    step="s_m",
                    chunk_key="c_fail",
                    status="failed",
                    output_path="x",
                    row_count=1,
                    duration_ms=1,
                ),
            ]
        )
        s.commit()

    ctx = JobContext("j_m", "predict", {}, st, threading.Event())
    assert ctx.is_checkpoint_done("s_m", "c_canc") is False
    assert ctx.is_checkpoint_done("s_m", "c_fail") is False

    big_pq = st.project_dir / "big_1000.parquet"
    pq.write_table(pa.table({"id": list(range(1000))}), big_pq)
    ctx.record_checkpoint("s_m", "c_m", str(big_pq), row_count=1000, duration_ms=5)
    assert ctx.is_checkpoint_done("s_m", "c_m") is True
    ctx.record_checkpoint("s_m", "c_m", str(big_pq), row_count=999, duration_ms=5)
    assert ctx.is_checkpoint_done("s_m", "c_m") is False
    ctx.record_checkpoint("s_m", "c_m", str(big_pq), row_count=-1, duration_ms=5)
    assert ctx.is_checkpoint_done("s_m", "c_m") is True

    csv_f = st.project_dir / "plain.csv"
    csv_f.write_text("a,b\n1,2\n", encoding="utf-8")
    ctx.record_checkpoint("s_m", "c_csv", str(csv_f), row_count=1, duration_ms=5)
    assert ctx.is_checkpoint_done("s_m", "c_csv") is True

    ctx.record_checkpoint("s_m", "c_lt_colon", "/nonexistent_lt_colon/out.parquet", row_count=1, duration_ms=5)
    assert ctx.is_checkpoint_done("s_m", "c_lt_colon") is False
    ctx.record_checkpoint("s_m", "c_mem_str", "".join([":", "memory", ":"]), row_count=1, duration_ms=5)
    assert ctx.is_checkpoint_done("s_m", "c_mem_str") is True

    assert ctx._relativize_output_path(None) is None  # type: ignore[arg-type]
    assert ctx._relativize_output_path("") == ""
    assert ctx._relativize_output_path("".join([":", "memory", ":"])) == ":memory:"
    assert ctx._relativize_output_path("virt_tbl") == "virt_tbl"
    assert ctx._relativize_output_path("dir\\file.parquet") == "dir/file.parquet"
    assert ctx._relativize_output_path("dir/no_suffix") == "dir/no_suffix"
    assert ctx._relativize_output_path("/abs_lt_colon/file.parquet") == "/abs_lt_colon/file.parquet"
    in_proj = str(st.project_dir / "sub" / "rel.parquet")
    assert ctx._relativize_output_path(in_proj) == "sub/rel.parquet"

    mem_store: Any = SimpleNamespace(in_memory=True, project_dir=tmp_path)
    mem_ctx = JobContext("j_mem", "predict", {}, mem_store, threading.Event())
    assert mem_ctx._validate_checkpoint_artifact("/nonexistent_lt_colon/out.parquet", 1) is True
    assert mem_ctx._relativize_output_path(in_proj) == in_proj


def test_context_record_checkpoint_eta_retry_and_status_kills(temp_project_store: ProjectStore) -> None:
    """Kill record_checkpoint @retriable_uow, eta_s preservation, project_id, and status error mutants."""
    from sqlalchemy.exc import OperationalError

    st = temp_project_store
    with st.get_sqlite_session() as s:
        s.add(Job(id="j_rec_k", kind="predict", params_json={}, status="running", eta_s=99))
        s.commit()

    ctx = JobContext("j_rec_k", "predict", {}, st, threading.Event())
    ctx.record_checkpoint("s_eta", "c_none", "virt", 1, 5)
    with st.get_sqlite_session() as s:
        j_row = s.get(Job, "j_rec_k")
        assert j_row is not None
        assert j_row.eta_s == 99

    ctx._last_eta_s = 0
    orig_sess = st.get_sqlite_session
    fail_once = [True]

    def _flaky_cp_sess() -> Any:
        if fail_once[0]:
            fail_once[0] = False
            raise OperationalError("INSERT", {}, Exception("database is locked"))
        return orig_sess()

    ev_calls: list[dict[str, Any]] = []
    with (
        patch.object(st, "get_sqlite_session", side_effect=_flaky_cp_sess),
        patch("fused_engine.storage.database.time.sleep"),
        patch.object(event_bus, "publish_job_event", side_effect=lambda *a, **kw: ev_calls.append(kw)),
    ):
        ctx.record_checkpoint("s_eta", "c_done_ni", "virt", 1, 5, status="".join(["do", "ne"]))
        ctx.record_checkpoint("s_eta", "c_stat_c", "virt", 1, 5, status="cancelled")
        ctx.record_checkpoint("s_eta", "c_stat_f", "virt", 1, 5, status="failed")

    with st.get_sqlite_session() as s:
        j_row = s.get(Job, "j_rec_k")
        assert j_row is not None
        assert j_row.eta_s == 0
    assert ev_calls[0]["error"] is None
    assert ev_calls[0]["project_id"] == str(st.project_dir)
    assert ev_calls[1]["error"] == "Checkpoint error: cancelled"
    assert ev_calls[2]["error"] == "Checkpoint error: failed"

    @contextlib.contextmanager
    def _no_job_sess() -> Any:
        yield SimpleNamespace(
            execute=lambda *_a: SimpleNamespace(scalar_one_or_none=lambda: None),
            add=lambda *_a: None,
            get=lambda *_a: None,
        )

    no_dir_store: Any = SimpleNamespace(in_memory=True, project_dir=None, get_sqlite_session=_no_job_sess)
    no_dir_ctx = JobContext("j_missing_row", "predict", {}, no_dir_store, threading.Event())
    ev_nodir: list[dict[str, Any]] = []
    with patch.object(event_bus, "publish_job_event", side_effect=lambda *a, **kw: ev_nodir.append(kw)):
        no_dir_ctx.record_checkpoint("s_nd", "c_nd", "virt", 1, 5)
    assert ev_nodir[0]["project_id"] is None
