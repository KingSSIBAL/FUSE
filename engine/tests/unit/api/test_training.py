"""Unit tests for Training router endpoints and model management (/api/v1/training/*)."""

from __future__ import annotations

import contextlib
import shutil
import threading
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session

from fused_engine.cache import cache, invalidate_cache_sync
from fused_engine.jobs.manager import job_manager
from fused_engine.sqlutil import sql_str, table_exists
from fused_engine.storage.models import Job, Label, LabelSet, ModelVersion, ReviewRound
from fused_engine.training import ModelVersionRollbackError, run_retrain_round_job, run_training_job

if TYPE_CHECKING:
    from pathlib import Path

    from httpx import AsyncClient

    from fused_engine.storage.store import ProjectStore


@pytest.mark.asyncio
async def test_delete_model_purges_version_artifacts_hydrates_views_and_guards_outside_paths(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify delete_model removes cache/clusters_<v>, scored/<v>, and pool/*<v>* inside project_dir and refreshes DuckDB views."""
    bhash = "abcd1234abcd1234"
    pdir = temp_project_store.project_dir
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "active_model_version": "v1", "active_blocking_hash": bhash}
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(version="v1", kind="em", blocking_hash=bhash, applied=True),
                ModelVersion(version="v2", kind="em", blocking_hash=bhash, applied=False),
                ModelVersion(version="v20", kind="em", blocking_hash=bhash, applied=False),
            ]
        )
        s.commit()

    (pdir / "cache").mkdir(parents=True, exist_ok=True)
    (pdir / "pairs" / bhash / "scored" / "v2").mkdir(parents=True, exist_ok=True)
    (pdir / "pairs" / bhash / "pool").mkdir(parents=True, exist_ok=True)
    (pdir / "models" / "v2").mkdir(parents=True, exist_ok=True)

    con = temp_project_store.get_duckdb_connection()
    for pq_path in (
        pdir / "cache" / "clusters_v2.parquet",
        pdir / "cache" / "clusters_v0002.parquet",
        pdir / "cache" / f"edges_{bhash}_v2_above_min.parquet",
        pdir / "pairs" / bhash / "scored" / "v2" / "part_0.parquet",
        pdir / "pairs" / bhash / "scored" / "v0002" / "part_0.parquet",
        pdir / "pairs" / bhash / "pool" / "review_pool_v2.parquet",
        pdir / "pairs" / bhash / "pool" / "v0002.parquet",
    ):
        pq_path.parent.mkdir(parents=True, exist_ok=True)
        con.execute(
            f"COPY (SELECT 'c1' AS cluster_id, '1' AS unique_id, '1' AS unique_id_l, '2' AS unique_id_r, 3.0 AS match_weight) TO {sql_str(pq_path)} (FORMAT PARQUET)"
        )
    (pdir / "pairs" / bhash / "pool" / "review_pool_v2.link_type").write_text("dedupe_only", encoding="utf-8")
    for mv_dir in (pdir / "models" / "v1", pdir / "models" / "v2", pdir / "models" / "v0002"):
        mv_dir.mkdir(parents=True, exist_ok=True)
        (mv_dir / "settings.json").write_text("{}", encoding="utf-8")

    outside = tmp_path / "outside_guard.parquet"
    outside.write_text("keep", encoding="utf-8")

    temp_project_store.hydrate_views()
    assert table_exists(con, "clusters_v2")
    assert table_exists(con, "scored_v2")

    r_bad_v1 = await client.delete("/api/v1/training/models/v1")
    assert r_bad_v1.status_code == 400

    r_bad_v999 = await client.delete("/api/v1/training/models/v999")
    assert r_bad_v999.status_code == 404

    orig_commit = Session.commit
    del_commits = 0

    def _flaky_del_commit(session_self: Session) -> None:
        nonlocal del_commits
        if any(isinstance(obj, ModelVersion) for obj in session_self.deleted):
            del_commits += 1
            if del_commits == 1:
                raise OperationalError("DELETE model_versions", {}, Exception("database is locked"))
        orig_commit(session_self)

    with (
        patch.object(Session, "commit", _flaky_del_commit),
        patch("fused_engine.storage.database.time.sleep", lambda _s: None),
    ):
        r_del = await client.delete("/api/v1/training/models/v2")
    assert r_del.status_code == 200
    assert r_del.json() == {"status": "deleted", "version": "v2"}
    assert del_commits == 2
    assert outside.is_file()

    removed = [
        pdir / "models" / "v2",
        pdir / "models" / "v0002",
        pdir / "cache" / "clusters_v2.parquet",
        pdir / "cache" / "clusters_v0002.parquet",
        pdir / "cache" / f"edges_{bhash}_v2_above_min.parquet",
        pdir / "pairs" / bhash / "scored" / "v2",
        pdir / "pairs" / bhash / "scored" / "v0002",
        pdir / "pairs" / bhash / "pool" / "review_pool_v2.parquet",
        pdir / "pairs" / bhash / "pool" / "review_pool_v2.link_type",
        pdir / "pairs" / bhash / "pool" / "v0002.parquet",
    ]
    for p in removed:
        assert not p.exists()

    with temp_project_store.get_sqlite_session() as s:
        assert [v.version for v in s.query(ModelVersion).order_by(ModelVersion.version).all()] == ["v1", "v20"]

    assert not table_exists(con, "clusters_v2")
    assert not table_exists(con, "clusters_v0002")
    assert not table_exists(con, "scored_v2")
    assert not table_exists(con, "scored_v0002")


@pytest.mark.asyncio
async def test_holdout_blind_lock_ignores_unsure_and_excludes_holdout_from_training_charts(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify unsure labels keep holdout blind-locked, excluding holdout from training charts."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE scored_v1 (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); INSERT INTO scored_v1 VALUES ('1', '2', 2.0, 0.8)"
    )
    comp = {
        "output_column_name": "name",
        "comparison_levels": [
            {"sql_condition": '"name_l" = "name_r"', "m_probability": 0.9, "u_probability": 0.1},
            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
        ],
    }
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            ModelVersion(
                version="v1",
                kind="em",
                blocking_hash="0" * 16,
                settings_json={"link_type": "dedupe_only", "unique_id_column_name": "unique_id", "comparisons": [comp]},
                applied=True,
            )
        )
        sess.add(LabelSet(id="ls_ho_blind", name="Holdout", kind="holdout"))
        sess.flush()
        rr = ReviewRound(
            id="rr_ho_blind",
            label_set_id="ls_ho_blind",
            model_in_version="v1",
            status="in_progress",
            record_ids_json=["default:::1:::default:::2", "default:::3:::default:::4"],
        )
        sess.add(rr)
        sess.flush()
        sess.add(
            Label(
                label_set_id="ls_ho_blind",
                round_id="rr_ho_blind",
                uid_l="1",
                src_l="default",
                uid_r="2",
                src_r="default",
                clerical_match_score=1.0,
                reviewer="u",
                queue_source="holdout",
            )
        )
        sess.add(
            Label(
                label_set_id="ls_ho_blind",
                round_id="rr_ho_blind",
                uid_l="3",
                src_l="default",
                uid_r="4",
                src_r="default",
                clerical_match_score=None,
                reviewer="u",
                queue_source="holdout",
            )
        )
        sess.commit()

    assert (await client.get("/api/v1/charts/precision_recall", params={"model_version": "v1"})).status_code == 404
    assert (
        await client.get("/api/v1/charts/waterfall", params={"record_l": "1", "record_r": "2", "model_version": "v1"})
    ).status_code == 404

    r_sp = await client.post("/api/v1/charts/score-pair", json={"uid_l": "1", "uid_r": "2", "model_version": "v1"})
    assert r_sp.status_code == 409
    assert r_sp.json()["code"] == "HOLDOUT_BLIND_LOCKED"

    r_err = await client.get("/api/v1/dashboard/errors", params={"model_version": "v1"})
    assert r_err.status_code == 409
    assert r_err.json()["code"] == "HOLDOUT_BLIND_LOCKED"

    for mode in ("auto", "holdout", "training"):
        r_curves = await client.get("/api/v1/dashboard/curves", params={"model_version": "v1", "evaluation_mode": mode})
        assert r_curves.status_code == 200
        assert r_curves.json() == {"precision_recall": [], "roc": [], "threshold_selection": []}


@pytest.mark.asyncio
async def test_submit_training_seed_persists_marks_downstream_stale_and_invalidates_caches(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify POST /api/v1/training/run with a changed seed persists seed, marks training..export stale, and invalidates charts+profile caches."""
    from fused_engine.cache import cache, invalidate_cache_sync

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_tr_seed (unique_id VARCHAR, name VARCHAR); INSERT INTO src_tr_seed VALUES ('1', 'Alice'), ('2', 'Bob')"
    )
    comp = {
        "output_column_name": "name",
        "comparison_levels": [
            {"sql_condition": '"name_l" = "name_r"', "m_probability": 0.9, "u_probability": 0.1},
            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
        ],
    }
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "tr_seed"}],
            "blocking": ['l."name" = r."name"'],
            "comparisons": [comp],
        }
    )

    all_stages = (
        "ingest",
        "normalize",
        "blocking",
        "comparisons",
        "training",
        "predict",
        "review",
        "dashboard",
        "outputs",
        "export",
    )
    for stage in all_stages:
        temp_project_store.mark_stage_done(stage)  # type: ignore[arg-type]

    counts = {"charts": 0, "profile": 0}

    @cache(namespace="charts")
    def _c_chart() -> int:
        counts["charts"] += 1
        return counts["charts"]

    @cache(namespace="profile")
    def _c_prof() -> int:
        counts["profile"] += 1
        return counts["profile"]

    invalidate_cache_sync()
    assert _c_chart() == 1
    assert _c_prof() == 1

    with patch("fused_engine.api.routers.training.job_manager.submit_job", return_value="j_tr_seed"):
        r_same = await client.post("/api/v1/training/run", json={"kind": "em", "seed": 42})
        assert r_same.status_code == 202
        assert temp_project_store.read_config()["seed"] == 42
        assert _c_chart() == 1
        assert _c_prof() == 1
        assert all(temp_project_store.get_stage_state()[s]["status"] == "done" for s in all_stages)

        r_new = await client.post("/api/v1/training/run", json={"kind": "em", "seed": 314})
        assert r_new.status_code == 202
        assert temp_project_store.read_config()["seed"] == 314
        assert _c_chart() == 2
        assert _c_prof() == 2

    st_after = temp_project_store.get_stage_state()
    for upstream in ("ingest", "normalize", "blocking", "comparisons"):
        assert st_after[upstream]["status"] == "done"
    for downstream in ("training", "predict", "review", "dashboard", "outputs", "export"):
        assert st_after[downstream]["status"] == "stale"
        assert st_after[downstream]["stale_reason"] == "Random seed changed to 314"


def _seed_training_project(store: ProjectStore, *, seed: int = 111) -> None:
    con = store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_tr_api (unique_id VARCHAR, name VARCHAR); INSERT INTO src_tr_api VALUES ('1', 'Alice')"
    )
    comp = {
        "output_column_name": "name",
        "comparison_levels": [
            {"sql_condition": '"name_l" = "name_r"', "m_probability": 0.9, "u_probability": 0.1},
            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
        ],
    }
    store.write_config(
        {
            **store.read_config(),
            "seed": seed,
            "sources": [{"name": "tr_api"}],
            "blocking": ['l."name" = r."name"'],
            "comparisons": [comp],
        }
    )


@pytest.mark.asyncio
async def test_submit_training_retrain_validation_and_runner_routing(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify submit_training enforces label_set_id, maps ValueError to 400 without seed write, and routes runners/params."""
    _seed_training_project(temp_project_store, seed=111)
    with temp_project_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_tr_ok", name="Train", kind="training"))
        s.commit()

    for kind in ("labels", "retrain_round"):
        r_missing = await client.post("/api/v1/training/run", json={"kind": kind})
        assert r_missing.status_code == 400
        assert "label_set_id is required" in r_missing.json()["detail"]

    r_bad_ls = await client.post(
        "/api/v1/training/run", json={"kind": "retrain_round", "label_set_id": "missing_ls", "seed": 999}
    )
    assert r_bad_ls.status_code == 400
    assert temp_project_store.read_config()["seed"] == 111

    with patch("fused_engine.api.routers.training.job_manager.submit_job", return_value="j_tr_route") as mock_sub:
        r_em = await client.post("/api/v1/training/run", json={"kind": "em"})
        assert r_em.status_code == 202
        assert r_em.json() == {"job_id": "j_tr_route", "message": "Training job (em) queued"}
        kw_em = mock_sub.call_args.kwargs
        assert kw_em["kind"] == "train_em"
        assert kw_em["runner"] is run_training_job
        assert kw_em["params"]["kind"] == "em"
        assert kw_em["params"]["applied"] is True
        assert temp_project_store.read_config()["seed"] == 111

        for rkind in ("retrain_round", "labels"):
            r_rt = await client.post("/api/v1/training/run", json={"kind": rkind, "label_set_id": "ls_tr_ok"})
            assert r_rt.status_code == 202
            assert r_rt.json() == {"job_id": "j_tr_route", "message": f"Training job ({rkind}) queued"}
            kw_rt = mock_sub.call_args.kwargs
            assert kw_rt["kind"] == "train_retrain_round"
            assert kw_rt["runner"] is run_retrain_round_job
            assert kw_rt["params"]["kind"] == "retrain_round"
            assert kw_rt["params"]["label_set_id"] == "ls_tr_ok"


@pytest.mark.asyncio
async def test_list_models_pagination_bounds_and_summary_fields(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify GET /training/models pagination bounds, default offset/limit=50, ordering, and ModelVersionSummary fields."""
    base_ts = datetime(2025, 1, 1, tzinfo=UTC)
    with temp_project_store.get_sqlite_session() as s:
        models = [
            ModelVersion(
                version=f"v{i}",
                kind="labels" if i == 50 else "em",
                parent_version=f"v{i - 1}" if i > 1 else None,
                applied=(i == 50),
                label_count=12 if i == 50 else 0,
                threshold_weight=2.5 if i == 50 else 1.0,
                metrics_json={"f1": 0.91} if i == 50 else None,
                created_at=base_ts + timedelta(minutes=i),
            )
            for i in range(1, 52)
        ]
        s.add_all(models)
        s.commit()

    r_def = await client.get("/api/v1/training/models")
    assert r_def.status_code == 200
    body = r_def.json()
    assert body["total"] == 51
    assert body["next_offset"] == 50
    rows = body["rows"]
    assert len(rows) == 50
    assert rows[0]["version"] == "v51"
    assert rows[1]["version"] == "v50"
    assert rows[1]["parent_version"] == "v49"
    assert rows[1]["label_count"] == 12
    assert rows[1]["threshold_weight"] == 2.5
    assert rows[1]["metrics"] == {"f1": 0.91}
    assert rows[1]["applied"] is True
    assert rows[0]["metrics"] == {}
    assert rows[0]["applied"] is False

    r_min = await client.get("/api/v1/training/models", params={"offset": 0, "limit": 1})
    assert r_min.status_code == 200
    assert [r["version"] for r in r_min.json()["rows"]] == ["v51"]
    assert r_min.json()["next_offset"] == 1

    r_max = await client.get("/api/v1/training/models", params={"offset": 2_147_483_647, "limit": 1000})
    assert r_max.status_code == 200
    assert r_max.json()["rows"] == []
    assert r_max.json()["next_offset"] is None

    for bad_params in ({"offset": -1}, {"offset": 2_147_483_648}, {"limit": 0}, {"limit": 1001}):
        assert (await client.get("/api/v1/training/models", params=bad_params)).status_code == 422


@pytest.mark.asyncio
async def test_activate_and_rollback_model_responses_canonical_lookup_and_errors(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify /apply and /rollback canonical resolution, downstream staleness, cache invalidation, and 400/404 handling."""
    with temp_project_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(
                    version="v1", kind="em", applied=False, metrics_json={"auc": 0.8}, settings_json={"comparisons": []}
                ),
                ModelVersion(
                    version="v2",
                    parent_version="v1",
                    kind="labels",
                    applied=True,
                    metrics_json={"auc": 0.9},
                    settings_json={"comparisons": []},
                ),
            ]
        )
        s.commit()

    cache_hits = {"charts": 0, "tables": 0}

    @cache(namespace="charts")
    def _c() -> int:
        cache_hits["charts"] += 1
        return cache_hits["charts"]

    @cache(namespace="tables")
    def _t() -> int:
        cache_hits["tables"] += 1
        return cache_hits["tables"]

    invalidate_cache_sync()
    assert _c() == 1
    assert _t() == 1
    temp_project_store.mark_stage_done("predict")

    r_apply = await client.post("/api/v1/training/models/v0001/apply")
    assert r_apply.status_code == 200
    assert r_apply.json()["version"] == "v1"
    assert r_apply.json()["applied"] is True
    assert r_apply.json()["metrics"] == {"auc": 0.8}
    assert _c() == 2
    assert _t() == 2
    assert temp_project_store.get_stage_state()["predict"]["status"] == "stale"
    assert "activated" in temp_project_store.get_stage_state()["predict"]["stale_reason"]

    temp_project_store.mark_stage_done("predict")
    r_rb = await client.post("/api/v1/training/models/v2/rollback")
    assert r_rb.status_code == 200
    assert r_rb.json()["version"] == "v2"
    assert r_rb.json()["applied"] is True
    assert r_rb.json()["metrics"] == {"auc": 0.9}
    assert "rolled back" in temp_project_store.get_stage_state()["predict"]["stale_reason"]

    r_404_apply = await client.post("/api/v1/training/models/v999/apply")
    assert r_404_apply.status_code == 404
    assert r_404_apply.json()["detail"].startswith("Model version 'v999' not found: ")

    r_404_rb = await client.post("/api/v1/training/models/v999/rollback")
    assert r_404_rb.status_code == 404
    assert r_404_rb.json()["detail"] == "Model version 'v999' not found."

    for exc, url in (
        (ModelVersionRollbackError("root blocked"), "/api/v1/training/models/v1/rollback"),
        (ValueError("bad settings"), "/api/v1/training/models/v1/apply"),
    ):
        with patch("fused_engine.api.routers.training.rollback_model_version", side_effect=exc):
            r_err = await client.post(url)
        assert r_err.status_code == 400
        assert str(exc) in r_err.json()["detail"]
    del monkeypatch


@pytest.mark.asyncio
async def test_model_mutations_block_active_sqlite_jobs_and_serialize_manager_state(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify active SQLite jobs, has_store_jobs(True vs int), and _condition/_pending_ids block or serialize mutations."""
    with temp_project_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(version="v1", kind="em", applied=True, settings_json={"comparisons": []}),
                ModelVersion(version="v2", kind="em", applied=False, settings_json={"comparisons": []}),
                Job(id="j_act", kind="em", status="running"),
            ]
        )
        s.commit()

    for status_val in ("running", "queued", "pending"):
        with temp_project_store.get_sqlite_session() as s:
            j = s.get(Job, "j_act")
            assert j is not None
            j.status = status_val
            s.commit()
        for method, url in (
            ("POST", "/api/v1/training/models/v2/apply"),
            ("POST", "/api/v1/training/models/v2/rollback"),
            ("DELETE", "/api/v1/training/models/v2"),
        ):
            r_blk = await client.request(method, url)
            assert r_blk.status_code == 409
            assert "background jobs" in r_blk.json()["detail"]

    with temp_project_store.get_sqlite_session() as s:
        j = s.get(Job, "j_act")
        assert j is not None
        j.status = "completed"
        s.commit()

    monkeypatch.setattr(job_manager, "has_store_jobs", lambda _st: True)
    assert (await client.post("/api/v1/training/models/v2/apply")).status_code == 409
    assert (await client.delete("/api/v1/training/models/v2")).status_code == 409

    for non_bool in (1, 2):
        monkeypatch.setattr(job_manager, "has_store_jobs", lambda _st, val=non_bool: val)
        assert (await client.post("/api/v1/training/models/v1/apply")).status_code == 200
    monkeypatch.undo()

    fake_cond = threading.Condition()
    timeouts: list[float | None] = []
    monkeypatch.setattr(job_manager, "_condition", fake_cond)
    monkeypatch.setattr(job_manager, "_pending_ids", {"pending_1"})

    def _record_timeout(_pred: Any, timeout: float | None = None) -> bool:
        timeouts.append(timeout)
        return False

    monkeypatch.setattr(fake_cond, "wait_for", _record_timeout)
    r_pend_timeout = await client.delete("/api/v1/training/models/v2")
    assert r_pend_timeout.status_code == 409
    assert timeouts == [2.0]

    pending_set = {"pending_2"}
    monkeypatch.setattr(job_manager, "_pending_ids", pending_set)
    pred_results: list[bool] = []

    def _clear_and_check(pred: Any, timeout: float | None = None) -> bool:
        assert timeout == 2.0
        pred_results.append(bool(pred()))
        pending_set.clear()
        pred_results.append(bool(pred()))
        return True

    monkeypatch.setattr(fake_cond, "wait_for", _clear_and_check)
    assert (await client.post("/api/v1/training/models/v2/apply")).status_code == 200
    assert pred_results == [False, True]
    monkeypatch.undo()

    class _ExplodingLock:
        def __enter__(self) -> None:
            raise AssertionError("non-Condition lock must not be entered")

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr(job_manager, "has_store_jobs", lambda _st: False)
    monkeypatch.setattr(job_manager, "_condition", _ExplodingLock())
    assert (await client.post("/api/v1/training/models/v1/apply")).status_code == 200


@pytest.mark.asyncio
async def test_delete_model_integrity_error_pool_edge_guards_and_blank_version(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify delete_model handles IntegrityError 409, pool/edge suffix/version guards, and blank/slash versions."""
    bhash = "abcd1234abcd1234"
    pdir = temp_project_store.project_dir
    with temp_project_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(version="v1", kind="em", applied=True),
                ModelVersion(version="v2", kind="em", applied=False),
                ModelVersion(version="v20", kind="em", applied=False),
                ModelVersion(version="a\\b", kind="em", applied=False),
            ]
        )
        s.commit()

    orig_commit = Session.commit

    def _raise_integrity(session_self: Session) -> None:
        if any(isinstance(obj, ModelVersion) for obj in session_self.deleted):
            raise IntegrityError("DELETE model_versions", {}, Exception("fk constraint"))
        orig_commit(session_self)

    with patch.object(Session, "commit", _raise_integrity):
        r_409 = await client.delete("/api/v1/training/models/v2")
    assert r_409.status_code == 409
    assert "still referenced" in r_409.json()["detail"]

    pool_dir = pdir / "pairs" / bhash / "pool"
    cache_dir = pdir / "cache"
    models_v1 = pdir / "models" / "v1"
    models_v2 = pdir / "models" / "v2"
    pool_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    models_v1.mkdir(parents=True, exist_ok=True)
    models_v2.mkdir(parents=True, exist_ok=True)
    (models_v1 / "settings.json").write_text("{}", encoding="utf-8")
    (models_v2 / "settings.json").write_text("{}", encoding="utf-8")

    keep_files = [
        pool_dir / "review_pool_v1.parquet",
        pool_dir / "review_pool_v20.parquet",
        pool_dir / "v2.txt",
        pool_dir / "unrelated.txt",
        cache_dir / f"edges_{bhash}_v1_above_min.parquet",
        cache_dir / f"edges_{bhash}_v20_above_min.parquet",
    ]
    drop_files = [
        pool_dir / "v2.tmp.parquet",
        pool_dir / "v0002.part.parquet",
        cache_dir / f"edges_{bhash}_v2_above_min.parquet",
    ]
    for f in keep_files + drop_files:
        f.write_bytes(b"x")

    rmtree_flags: list[bool] = []
    orig_rmtree = shutil.rmtree

    def _spy_rmtree(path: Any, ignore_errors: bool = False, **kw: Any) -> None:
        rmtree_flags.append(ignore_errors)
        orig_rmtree(path, ignore_errors=ignore_errors, **kw)

    with patch("fused_engine.api.routers.training.shutil.rmtree", side_effect=_spy_rmtree):
        assert (await client.delete("/api/v1/training/models/v2")).status_code == 200
    assert rmtree_flags == [True]
    assert all(f.is_file() for f in keep_files)
    assert all(not f.exists() for f in drop_files)

    temp_project_store.get_duckdb_connection()
    with patch.object(
        temp_project_store, "get_duckdb_cursor", side_effect=AssertionError("must not open cursor for empty rels")
    ):
        assert (await client.delete("/api/v1/training/models/a%5Cb")).status_code == 200
    assert (models_v1 / "settings.json").is_file()


@pytest.mark.asyncio
async def test_delete_model_in_memory_and_missing_project_dir_cleanup(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify delete_model skips disk purge and hydrate_views for in_memory or missing project_dir while updating _hydrated_views."""
    pdir = temp_project_store.project_dir
    with temp_project_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(version="v9", kind="em", applied=False),
                ModelVersion(version="v20", kind="em", applied=False),
            ]
        )
        s.commit()

    monkeypatch.setattr(temp_project_store, "project_dir", tmp_path / "nonexistent_proj")
    with (
        patch.object(temp_project_store, "get_duckdb_cursor", side_effect=AssertionError("must not open DuckDB")),
        patch.object(temp_project_store, "hydrate_views", side_effect=AssertionError("must not hydrate missing dir")),
    ):
        r_del = await client.delete("/api/v1/training/models/v9")
    assert r_del.status_code == 200
    assert r_del.json() == {"status": "deleted", "version": "v9"}
    monkeypatch.undo()

    (pdir / "models" / "v20").mkdir(parents=True, exist_ok=True)
    keep_v20 = pdir / "models" / "v20" / "keep.txt"
    keep_v20.write_text("keep", encoding="utf-8")
    monkeypatch.setattr(temp_project_store, "in_memory", True)
    with contextlib.closing(temp_project_store.get_duckdb_cursor()) as cur:
        cur.execute("CREATE TABLE clusters_v20 (id VARCHAR)")
    temp_project_store._hydrated_views.add("clusters_v20")
    with patch.object(temp_project_store, "hydrate_views", side_effect=AssertionError("must not hydrate in_memory")):
        assert (await client.delete("/api/v1/training/models/v20")).status_code == 200
    assert "clusters_v20" not in temp_project_store.hydrated_views
    assert keep_v20.is_file()
