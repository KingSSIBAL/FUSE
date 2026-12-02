"""Regression tests for non-ASCII Unicode digits (e.g. '¹', '²', '٣') in API deps, routers, and app."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import fused_engine.predict as pred_mod
import fused_engine.storage.database as db_mod
import fused_engine.storage.models as models_mod
import fused_engine.storage.store as store_mod
import fused_engine.training as train_mod
from fused_engine.api.deps import find_pool_parquets, find_scored_parquets, find_scored_source, lookup_model_version
from fused_engine.api.routers.review import split_pair_id
from fused_engine.app import create_app
from fused_engine.jobs.context import JobContext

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


@pytest.mark.parametrize("bad_ver", _UNICODE_DIGITS)
def test_storage_training_and_predict_unicode_digits_do_not_crash(temp_project_store: ProjectStore, bad_ver: str) -> None:
    """Verify ASCII-digit guards in models, database, store, training, and predict never raise ValueError on Unicode digits."""
    # Arrange
    scored_dir = temp_project_store.project_dir / "pairs" / "deadbeef" / "scored" / bad_ver
    scored_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [1.0]}), scored_dir / "part_0.parquet")
    by_ver: dict[str, str] = {}

    # Act
    canon = models_mod.canonical_model_version_id(bad_ver)
    vt = db_mod._vtuple(f"1.{bad_ver}.0")
    vk = store_mod._ver_key(Path(bad_ver))
    store_mod._bind_ver(by_ver, "", bad_ver, "SELECT 1")
    vn = train_mod._ver_num(bad_ver)
    cands = train_mod._version_dir_candidates(bad_ver)
    with temp_project_store.get_sqlite_session() as s:
        s.add(models_mod.ModelVersion(version=bad_ver, kind="em", settings_json={}))
        s.flush()
        mv_new = train_mod._insert_model_version(s, {}, {"kind": "em"})
        new_ver = mv_new.version
    train_mod._sync_activated_store(temp_project_store, models_mod.ModelVersion(version=bad_ver, kind="em", settings_json={}))
    ctx = JobContext("j_u", "score_full", {}, temp_project_store, threading.Event())
    pred_mod._restore_scored_pairs_count(ctx, temp_project_store.project_dir, "deadbeef", {"active_model_version": bad_ver})

    # Assert
    assert canon == bad_ver
    assert vt == (1, 0, 0)
    assert vk == (0, 0, bad_ver)
    assert by_ver == {}
    assert vn == 0
    assert cands == [bad_ver]
    assert new_ver == "v1"
    assert temp_project_store.get_table_count("scored_pairs") == 1
