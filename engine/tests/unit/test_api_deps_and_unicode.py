"""Regression tests for non-ASCII Unicode digits (e.g. '¹', '²', '٣') in API deps, routers, and app."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fused_engine.api.deps import find_pool_parquets, find_scored_parquets, find_scored_source, lookup_model_version
from fused_engine.api.routers.review import split_pair_id
from fused_engine.app import create_app

if TYPE_CHECKING:
    from httpx import AsyncClient

    from fused_engine.storage.store import ProjectStore

_UNICODE_DIGITS: tuple[str, ...] = ("¹", "²", "³", "٣", "v¹", "v²", "v٣")


def _write_dummy_scored_parquet(temp_project_store: ProjectStore) -> None:
    scored_dir = temp_project_store.project_dir / "pairs" / "scored" / "v0001"
    scored_dir.mkdir(parents=True, exist_ok=True)
    table = pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [2.5]})
    pq.write_table(table, scored_dir / "part_0.parquet")

    pool_dir = temp_project_store.project_dir / "pairs" / "pool"
    pool_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, pool_dir / "review_pool_v0001.parquet")


@pytest.mark.parametrize("bad_ver", _UNICODE_DIGITS)
def test_deps_unicode_digits_do_not_crash(temp_project_store: ProjectStore, bad_ver: str) -> None:
    # Arrange
    _write_dummy_scored_parquet(temp_project_store)

    # Act
    scored_files = find_scored_parquets(temp_project_store, bad_ver, fallback_any=False)
    pool_files = find_pool_parquets(temp_project_store, bad_ver, fallback_any=False)
    scored_src = find_scored_source(temp_project_store, bad_ver, fallback_any=False, include_pool=True)
    with temp_project_store.get_sqlite_session() as sess:
        mv = lookup_model_version(sess, bad_ver)

    # Assert
    assert scored_files == []
    assert pool_files == []
    assert scored_src is None
    assert mv is None
    assert len(find_scored_parquets(temp_project_store, "1", fallback_any=False)) == 1
    assert len(find_pool_parquets(temp_project_store, "v1", fallback_any=False)) == 1


@pytest.mark.parametrize("bad_id", ["¹:a:b", "a:¹:²", "¹:²:³"])
def test_split_pair_id_unicode_digits_do_not_crash(bad_id: str) -> None:
    # Act
    result = split_pair_id(bad_id, single_source=True)

    # Assert
    assert result is not None
    assert len(result) == 4


@pytest.mark.parametrize("bad_port", ["¹", "²", "٣", "8000¹"])
def test_create_app_ignores_non_ascii_frontend_port(monkeypatch: pytest.MonkeyPatch, bad_port: str) -> None:
    # Arrange
    monkeypatch.setenv("FUSED_FRONTEND_PORT", bad_port)

    # Act
    app = create_app(defer_warmup=False)

    # Assert
    assert app is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_ver", _UNICODE_DIGITS)
async def test_get_cluster_detail_unicode_version_returns_non_5xx(client: AsyncClient, temp_project_store: ProjectStore, bad_ver: str) -> None:
    # Arrange
    _write_dummy_scored_parquet(temp_project_store)

    # Act
    resp = await client.get("/api/v1/outputs/clusters/0", params={"model_version": bad_ver})

    # Assert
    assert resp.status_code < 500
    assert resp.status_code == 404


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_ver", _UNICODE_DIGITS)
async def test_get_cluster_detail_unicode_cluster_id_and_version_returns_non_5xx(client: AsyncClient, temp_project_store: ProjectStore, bad_ver: str) -> None:
    # Arrange
    _write_dummy_scored_parquet(temp_project_store)

    # Act
    resp = await client.get(f"/api/v1/outputs/clusters/{bad_ver}", params={"model_version": bad_ver})

    # Assert
    assert resp.status_code < 500
    assert resp.status_code == 404
