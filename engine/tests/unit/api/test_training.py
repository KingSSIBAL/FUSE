"""Unit tests for Training router endpoints and model management (/api/v1/training/*)."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from fused_engine.sqlutil import sql_str, table_exists
from fused_engine.storage.models import Label, LabelSet, ModelVersion, ReviewRound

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
