"""Unit tests for System router guards and endpoints (/health, /api/v1/system/*, /jobs/*)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from fastapi import FastAPI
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


@pytest.mark.asyncio
async def test_system_info_no_store_and_in_memory_fallbacks(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify /system/info without store and with in-memory store disk fallback."""
    import shutil

    from fused_engine.api.deps import set_active_store
    from fused_engine.storage.store import ProjectStore as RuntimeProjectStore

    set_active_store(None)
    try:
        r_none = await client.get("/api/v1/system/info")
        assert r_none.status_code == 200
        info_none = r_none.json()
        assert info_none["ram_total_bytes"] > 0
        assert info_none["threads"] >= 1
        assert info_none["calibration"] is None
    finally:
        set_active_store(temp_project_store)

    mem_store = RuntimeProjectStore(":memory:", in_memory=True)
    mem_store.initialize_layout("MemSys")
    seen_targets: list[Path] = []
    real_disk_usage = shutil.disk_usage

    def _spy_disk_usage(p: Any) -> Any:
        seen_targets.append(Path(p))
        return real_disk_usage(p)

    monkeypatch.setattr(shutil, "disk_usage", _spy_disk_usage)
    data_dir = tmp_path / "fused_data"
    data_dir.mkdir()
    monkeypatch.setenv("FUSED_DATA_DIR", str(data_dir))
    set_active_store(mem_store)
    try:
        assert (await client.get("/api/v1/system/info")).status_code == 200
        assert seen_targets[-1] == data_dir
        monkeypatch.delenv("FUSED_DATA_DIR", raising=False)
        assert (await client.get("/api/v1/system/info")).status_code == 200
        assert seen_targets[-1] == Path.cwd()
    finally:
        set_active_store(temp_project_store)
        mem_store.close()


@pytest.mark.asyncio
async def test_system_shutdown_sets_events_and_server_exit(client: AsyncClient, app: FastAPI) -> None:
    """Verify POST /api/v1/system/shutdown sets shutdown_event and server.should_exit."""
    from types import SimpleNamespace

    srv = SimpleNamespace(should_exit=False)
    app.state.server = srv
    try:
        r_shut = await client.post("/api/v1/system/shutdown")
        assert r_shut.status_code == 200
        assert r_shut.json() == {"status": "shutting_down"}
        assert app.state.shutdown_event.is_set()
        assert srv.should_exit is True
    finally:
        app.state.server = None
        app.state.shutdown_event.clear()


@pytest.mark.asyncio
async def test_diagnostics_snapshot_log_tail_limits_and_token_scrub(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify diagnostics-snapshot tail truncation (>32KiB & >40 lines), 5-file cap, and token scrubbing."""
    import os

    logs_dir = temp_project_store.logs_dir
    logs_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(4):
        p = logs_dir / f"job-old-{idx}.log"
        p.write_text(f"old-{idx}\n", encoding="utf-8")
        os.utime(p, (1_700_000_000 + idx, 1_700_000_000 + idx))

    exact_32k = logs_dir / "job-exact-32k.log"
    exact_32k.write_bytes((("a" * 32762 + "\n") + "tail\n").encode("utf-8"))
    assert exact_32k.stat().st_size == 32768
    os.utime(exact_32k, (1_700_000_010, 1_700_000_010))

    over_32k = logs_dir / "job-over-32k.log"
    over_32k.write_bytes((("b" * 32763 + "\n") + "kept\n").encode("utf-8"))
    assert over_32k.stat().st_size == 32769
    os.utime(over_32k, (1_700_000_020, 1_700_000_020))

    lines_45 = logs_dir / "job-45-lines.log"
    monkeypatch.setenv("FUSED_TOKEN", "diag-secret-tok")
    lines_45.write_text("\n".join(f"line-{i:02d} diag-secret-tok" for i in range(45)) + "\n", encoding="utf-8")
    os.utime(lines_45, (1_700_000_030, 1_700_000_030))

    r_snap = await client.get(
        "/api/v1/system/diagnostics-snapshot", headers={"Authorization": "Bearer diag-secret-tok"}
    )
    assert r_snap.status_code == 200
    snap = r_snap.json()
    logs = snap["recent_job_logs"]
    assert len(logs) == 5
    assert "job-old-0.log" not in logs
    assert len(logs["job-exact-32k.log"]) == 2
    assert logs["job-over-32k.log"] == ["kept"]
    assert len(logs["job-45-lines.log"]) == 40
    assert logs["job-45-lines.log"][0].startswith("line-05")
    assert "diag-secret-tok" not in "\n".join(logs["job-45-lines.log"])


@pytest.mark.asyncio
async def test_diagnostics_snapshot_jobs_cap_config_counts_and_in_memory(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify diagnostics-snapshot 20-job cap, macros/stages summary, checkpoints, and in-memory store."""
    from datetime import UTC, datetime, timedelta

    from fused_engine.api.deps import set_active_store
    from fused_engine.storage.models import Job, JobCheckpoint
    from fused_engine.storage.store import ProjectStore as RuntimeProjectStore

    temp_project_store.update_config(
        lambda c: c.update(
            {
                "sources": [{"name": "a"}, {"name": "b"}],
                "blocking": ["l.id = r.id"],
                "comparisons": [{"output_column_name": "name"}, {"output_column_name": "dob"}],
                "macros": [{"steps": [{"type": "trim"}, {"no_type": True}]}],
            }
        )
    )
    temp_project_store.mark_stage_done("ingest")

    base_ts = datetime(2026, 1, 1, tzinfo=UTC)
    with temp_project_store.get_sqlite_session() as sess:
        for i in range(21):
            ts = base_ts + timedelta(minutes=i)
            sess.add(
                Job(
                    id=f"j_diag_{i:02d}",
                    kind="profile",
                    status="done",
                    params_json={"z_key": i, "a_key": "v"},
                    created_at=ts,
                    started_at=ts,
                    finished_at=ts,
                )
            )
        sess.flush()
        sess.add(
            JobCheckpoint(
                job_id="j_diag_20",
                step="profile",
                chunk_key="c0",
                status="done",
                output_path=r"C:\work\cache\profile_a.parquet",
                row_count=10,
                duration_ms=12,
            )
        )
        sess.commit()

    snap = (await client.get("/api/v1/system/diagnostics-snapshot")).json()
    proj = snap["project"]
    assert (proj["is_open"], proj["in_memory"]) == (True, False)
    assert (proj["source_count"], proj["blocking_rule_count"], proj["comparison_count"]) == (2, 1, 2)
    assert proj["macro_step_types"] == ["trim"]
    assert proj["stage_states"]["ingest"] == "done"
    assert len(snap["recent_jobs"]) == 20
    assert snap["recent_jobs"][0]["id"] == "j_diag_20"
    assert snap["recent_jobs"][0]["param_keys"] == ["a_key", "z_key"]
    assert snap["recent_jobs"][0]["checkpoints"][0]["artifact_name"] == "profile_a.parquet"

    mem_store = RuntimeProjectStore(":memory:", in_memory=True)
    mem_store.initialize_layout("MemDiag")
    set_active_store(mem_store)
    try:
        mem_snap = (await client.get("/api/v1/system/diagnostics-snapshot")).json()
        assert mem_snap["project"]["in_memory"] is True
        assert mem_snap["recent_job_logs"] == {}
    finally:
        set_active_store(temp_project_store)
        mem_store.close()


@pytest.mark.asyncio
async def test_jobs_list_get_cancel_and_resume_routes(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify /jobs listing, filtering, pagination bounds, /jobs/{id}, /cancel edge cases, and /resume."""
    from datetime import UTC, datetime, timedelta

    from fused_engine.jobs import manager as manager_mod
    from fused_engine.storage.models import Job

    t0 = datetime(2026, 2, 1, tzinfo=UTC)
    with temp_project_store.get_sqlite_session() as sess:
        sess.add_all(
            [
                Job(
                    id="j_list_1",
                    kind="profile",
                    status="done",
                    params_json={"a": 1},
                    created_at=t0,
                    started_at=t0,
                    finished_at=t0 + timedelta(seconds=1),
                ),
                Job(
                    id="j_list_2",
                    kind="predict",
                    status="running",
                    params_json={"b": 2},
                    created_at=t0 + timedelta(seconds=5),
                ),
                Job(
                    id="j_list_3",
                    kind="predict",
                    status="failed",
                    params_json={},
                    created_at=t0 + timedelta(seconds=10),
                ),
            ]
        )
        sess.commit()

    assert (await client.get("/api/v1/jobs")).json()["total"] == 3
    r_status = await client.get("/api/v1/jobs", params={"status": "done"})
    assert [it["id"] for it in r_status.json()["rows"]] == ["j_list_1"]
    r_kind = await client.get("/api/v1/jobs", params={"kind": "predict", "offset": 1, "limit": 1})
    assert r_kind.json()["total"] == 2
    assert [it["id"] for it in r_kind.json()["rows"]] == ["j_list_2"]

    for bad in ({"offset": -1}, {"limit": 0}, {"limit": 1001}):
        assert (await client.get("/api/v1/jobs", params=bad)).status_code == 422

    one = (await client.get("/api/v1/jobs/j_list_1")).json()
    assert one["started_at"] is not None
    assert one["finished_at"] is not None
    assert one["params"] == {"a": 1}

    r_done_cancel = await client.post("/api/v1/jobs/j_list_1/cancel")
    assert r_done_cancel.json()["cancelled"] is False
    assert r_done_cancel.json()["message"] == "Job has already finished"

    monkeypatch.setattr(manager_mod.job_manager, "cancel_job", lambda _jid: False)
    r_fail_cancel = await client.post("/api/v1/jobs/j_list_2/cancel")
    assert r_fail_cancel.json()["cancelled"] is False
    assert r_fail_cancel.json()["message"] == "Failed to cancel job"

    assert (await client.post("/api/v1/jobs/missing_resume_id/resume")).status_code == 404
    assert (await client.post("/api/v1/jobs/j_list_1/resume")).status_code == 400
    monkeypatch.setattr(manager_mod.job_manager, "resume_job", lambda **_kw: "j_resumed_ok")
    r_res = await client.post("/api/v1/jobs/j_list_3/resume")
    assert r_res.status_code == 200
    assert r_res.json() == {"job_id": "j_resumed_ok", "message": "Job resumed and queued"}


@pytest.mark.asyncio
async def test_jobs_sse_events_limits_headers_and_shutdown_break(
    client: AsyncClient, app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify /jobs/events limit<=0, Last-Event-ID header parsing, count>=limit break, and shutdown break."""
    from fused_engine.api.routers import system as sys_router
    from fused_engine.jobs.events import EventBus

    assert sys_router.resolve_last_event_id("not-an-int", None) is None
    assert sys_router.resolve_last_event_id(" 7 ", None) == 7
    assert sys_router.resolve_last_event_id("7", 3) == 3

    bus = EventBus(replay_buffer_size=16)
    bus.publish_sync("job.progress", {"job_id": "j1", "idx": 1})
    bus.publish_sync("job.progress", {"job_id": "j2", "idx": 2})
    bus.publish_sync("job.progress", {"job_id": "j1", "idx": 3})
    monkeypatch.setattr(sys_router, "event_bus", bus)

    r_zero = await client.get("/api/v1/jobs/events", params={"limit": 0})
    assert ": connected" in r_zero.text
    assert "event:" not in r_zero.text

    r_neg = await client.get("/api/v1/jobs/events", params={"limit": -1})
    assert "event:" not in r_neg.text

    r_hdr = await client.get("/api/v1/jobs/events", params={"limit": 1, "job_id": "j1"}, headers={"Last-Event-ID": "1"})
    assert r_hdr.text.count("event: job.progress") == 1
    assert '"idx": 3' in r_hdr.text

    r_two = await client.get("/api/v1/jobs/events", params={"limit": 2, "last_event_id": 0})
    assert r_two.text.count("event: job.progress") == 2

    app.state.shutdown_event.set()
    try:
        r_sd = await client.get("/api/v1/jobs/events", params={"limit": 3, "last_event_id": 0})
        assert "event: job.progress" not in r_sd.text
    finally:
        app.state.shutdown_event.clear()
