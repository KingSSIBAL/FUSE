"""Unit tests for System router guards and endpoints (/health, /api/v1/system/*, /jobs/*)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from httpx import AsyncClient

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
