"""Unit tests for System router guards and endpoints (/health, /api/v1/system/*, /jobs/*)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from httpx import AsyncClient

    from fused_engine.jobs.context import JobContext
    from fused_engine.storage.store import ProjectStore


@pytest.mark.asyncio
async def test_health_check_returns_ok(client: AsyncClient) -> None:
    """Verify GET /health returns 200 with status ok."""
    resp = await client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"


@pytest.mark.asyncio
async def test_system_info_returns_telemetry(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify GET /api/v1/system/info returns accurate hardware, governor and version details."""
    resp = await client.get("/api/v1/system/info")
    assert resp.status_code == 200
    data = resp.json()
    assert "version" in data
    assert "duckdb_memory_limit_bytes" in data
    assert "ram_total_bytes" in data
    assert "threads" in data
    assert isinstance(data["is_low_memory"], bool)


@pytest.mark.asyncio
async def test_system_diagnostics_snapshot(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify GET /api/v1/system/diagnostics-snapshot returns system and project state."""
    resp = await client.get("/api/v1/system/diagnostics-snapshot")
    assert resp.status_code == 200
    data = resp.json()
    assert "system" in data or "project" in data or "status" in data or "timestamp" in data


@pytest.mark.asyncio
async def test_jobs_endpoints_unknown_job_404(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify job lookup and cancellation return 404 for missing jobs."""
    r_get = await client.get("/api/v1/jobs/missing_job_999")
    assert r_get.status_code == 404

    r_prog = await client.get("/api/v1/jobs/missing_job_999/progress")
    assert r_prog.status_code == 404
    assert (await client.get("/api/v1/jobs/missing_job_999/checkpoints")).status_code == 404
    assert (await client.get("/api/v1/events?limit=0")).status_code == 404

    r_cancel = await client.post("/api/v1/jobs/missing_job_999/cancel")
    assert r_cancel.status_code == 404


@pytest.mark.asyncio
async def test_diagnostics_snapshot_small_job_log_and_cached_system_info(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify T1-01 (<=32 KiB job logs returned), PA4-A1-02 (cached read_config on /system/info), and PA1-A1-06 scrubbing."""
    from fused_engine.storage.models import Job

    temp_project_store.update_config(
        lambda c: c.update({"link_mode": "link", "calibration": {"recommended_threads": 4}})
    )
    r_info = await client.get("/api/v1/system/info")
    assert r_info.status_code == 200
    assert r_info.json()["calibration"]["recommended_threads"] == 4

    monkeypatch.setattr(
        temp_project_store,
        "get_sqlite_session",
        lambda: (_ for _ in ()).throw(AssertionError("should use cached read_config")),
    )
    assert (await client.get("/api/v1/system/info")).status_code == 200
    monkeypatch.undo()

    logs_dir = temp_project_store.logs_dir
    logs_dir.mkdir(parents=True, exist_ok=True)
    (logs_dir / "job-small-t1.log").write_text("line one\nline two\n", encoding="utf-8")
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(Job(id="job_small_t1", kind="profile", status="failed", error="Bearer secret-token-123"))
        sess.commit()

    snap = (await client.get("/api/v1/system/diagnostics-snapshot")).json()
    assert snap["project"]["link_type"] == "link_only"
    assert snap["recent_job_logs"]["job-small-t1.log"] == ["line one", "line two"]
    err_msg = snap["recent_jobs"][0]["error"]
    assert "secret-token-123" not in err_msg


@pytest.mark.asyncio
async def test_f064_sse_endpoint_emits_engine_resync_on_ring_buffer_overflow(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify F-064: GET /api/v1/jobs/events emits event: engine.resync when Last-Event-ID predates evicted ring buffer entries."""
    from fused_engine.api.routers import system as sys_router
    from fused_engine.jobs.events import EventBus

    small_bus = EventBus(replay_buffer_size=3)
    for i in range(1, 7):
        small_bus.publish_sync("job.progress", {"job_id": "j_ovf", "idx": i})
    monkeypatch.setattr(sys_router, "event_bus", small_bus)

    resp = await client.get("/api/v1/jobs/events", params={"last_event_id": 1, "limit": 2})
    assert resp.status_code == 200
    assert "event: engine.resync" in resp.text
    assert '"reason": "replay_gap"' in resp.text
    assert '"oldest_available_seq": 4' in resp.text


@pytest.mark.asyncio
async def test_f108_cancel_job_endpoint_reports_cancelled_true_under_worker_race(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify F-108: POST /api/v1/jobs/{id}/cancel returns cancelled=True when worker commits cancel before _cancel_in_db runs."""
    import threading

    from fused_engine.jobs import manager as manager_mod
    from fused_engine.jobs.manager import job_manager

    started = threading.Event()
    worker_done = threading.Event()
    orig_cancel_in_db = manager_mod._cancel_in_db

    def _runner(ctx: JobContext) -> None:
        started.set()
        assert ctx.cancel_flag.wait(timeout=5.0)
        ctx.check_cancelled()

    def _raced_cancel_in_db(store: ProjectStore, jid: str) -> tuple[bool, str, float, bool]:
        if jid == "j_http_f108":
            assert job_manager.wait_for_job_idle(jid, timeout=5.0)
            worker_done.set()
        return orig_cancel_in_db(store, jid)

    job_manager.submit_job(temp_project_store, "predict", {}, _runner, job_id="j_http_f108")
    assert started.wait(timeout=5.0)
    monkeypatch.setattr(manager_mod, "_cancel_in_db", _raced_cancel_in_db)

    resp = await client.post("/api/v1/jobs/j_http_f108/cancel")
    assert resp.status_code == 200
    body = resp.json()
    assert worker_done.is_set()
    assert body["cancelled"] is True
    assert body["status"] == "cancelled"
