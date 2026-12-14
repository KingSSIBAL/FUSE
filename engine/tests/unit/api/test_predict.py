"""Unit tests for Predict router endpoints and guards (/api/v1/predict/*, scored pairs, preflight)."""

from __future__ import annotations

import shutil
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import fused_engine.predict as pred_mod
from fused_engine.api.deps import find_scored_source
from fused_engine.api.routers.predict import (
    get_predict_status,
    predict_preflight,
    preview_scored_pairs,
    score_pair_preview,
    submit_clustering,
    submit_predict,
)
from fused_engine.api.routers.predict.pair_scoring import compute_preview_calibrated_probs, score_single_pair_preview
from fused_engine.errors import FuseProblemError
from fused_engine.review import apply_beta_calibration
from fused_engine.schemas import ClusterRequest, PredictRequest, PreflightRequest, ScorePairRequest
from fused_engine.storage.models import Job, JobCheckpoint, LabelSet, ModelVersion, ReviewRound
from fused_engine.storage.store import ProjectStore, find_pool_parquets, find_scored_parquets

if TYPE_CHECKING:
    from httpx import AsyncClient


def test_predict_preflight_canonical_scored_table_lookup(temp_project_store: ProjectStore) -> None:
    """Verify predict_preflight finds zero-padded canonical scored tables like scored_v0001."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_test (unique_id INT, name VARCHAR); INSERT INTO src_test VALUES (1, 'A'), (2, 'B')")
    con.execute(
        "CREATE TABLE scored_v0001 (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); INSERT INTO scored_v0001 VALUES (1, 2, 5.0)"
    )

    cfg = temp_project_store.read_config()
    cfg["sources"] = [{"name": "test"}]
    cfg["blocking"] = ["l.name = r.name"]
    temp_project_store.write_config(cfg)

    # With model_version="1", should resolve to scored_v0001
    req1 = PreflightRequest(model_version="1", threshold_match_weight=2.0)
    res1 = predict_preflight(req1, store=temp_project_store)
    assert res1.pairs_above_threshold == 1

    # With model_version="v1", should resolve to scored_v0001
    req2 = PreflightRequest(model_version="v1", threshold_match_weight=2.0)
    res2 = predict_preflight(req2, store=temp_project_store)
    assert res2.pairs_above_threshold == 1

    # With model_version="v0001", should resolve to scored_v0001
    req3 = PreflightRequest(model_version="v0001", threshold_match_weight=2.0)
    res3 = predict_preflight(req3, store=temp_project_store)
    assert res3.pairs_above_threshold == 1


def test_find_scored_zero_pad_mismatch(temp_project_store: ProjectStore) -> None:
    """Verify find_scored_source and find_scored_parquets match zero-padded and unpadded versions."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE scored_v0001 (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); INSERT INTO scored_v0001 VALUES (1, 2, 5.0)"
    )

    # When only DuckDB table scored_v0001 exists and fallback_any=False
    assert find_scored_source(temp_project_store, "1", fallback_any=False) == '"scored_v0001"'
    assert find_scored_source(temp_project_store, "v1", fallback_any=False) == '"scored_v0001"'
    assert find_scored_source(temp_project_store, "v0001", fallback_any=False) == '"scored_v0001"'

    # When unpadded DuckDB table exists and query uses zero-padded
    con.execute(
        "CREATE TABLE scored_v2 (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); INSERT INTO scored_v2 VALUES (3, 4, 8.0)"
    )
    assert find_scored_source(temp_project_store, "2", fallback_any=False) == '"scored_v2"'
    assert find_scored_source(temp_project_store, "v2", fallback_any=False) == '"scored_v2"'
    assert find_scored_source(temp_project_store, "v0002", fallback_any=False) == '"scored_v2"'

    # When zero-padded Parquet file exists
    pq_dir = temp_project_store.project_dir / "pairs" / "scored" / "v0001"
    pq_dir.mkdir(parents=True, exist_ok=True)
    pq_file = pq_dir / "part-0.parquet"
    con.execute(
        f"COPY (SELECT 1 AS unique_id_l, 2 AS unique_id_r, 5.0 AS match_weight) TO '{pq_file.as_posix()}' (FORMAT PARQUET)"
    )

    matched_1 = find_scored_parquets(temp_project_store, "1", fallback_any=False)
    assert len(matched_1) == 1
    assert matched_1[0].resolve() == pq_file.resolve()

    matched_v1 = find_scored_parquets(temp_project_store, "v1", fallback_any=False)
    assert len(matched_v1) == 1
    assert matched_v1[0].resolve() == pq_file.resolve()

    matched_v0001 = find_scored_parquets(temp_project_store, "v0001", fallback_any=False)
    assert len(matched_v0001) == 1
    assert matched_v0001[0].resolve() == pq_file.resolve()

    # Source should now prefer parquet files
    src_1 = find_scored_source(temp_project_store, "1", fallback_any=False)
    assert src_1 is not None
    assert "read_parquet" in src_1


def test_find_scored_parquets_scopes_active_hash_and_latest_version(temp_project_store: ProjectStore) -> None:
    """Verify find_scored_parquets scopes to active_blocking_hash and picks only highest version dir on fallback."""
    con = temp_project_store.get_duckdb_connection()
    for bhash, ver, val in [("hash_old", "v0001", 1), ("hash_new", "v0001", 2), ("hash_new", "v0002", 3)]:
        d = temp_project_store.project_dir / "pairs" / bhash / "scored" / ver
        d.mkdir(parents=True, exist_ok=True)
        pq_f = d / "part-0.parquet"
        con.execute(
            f"COPY (SELECT {val} AS unique_id_l, {val + 10} AS unique_id_r, 5.0 AS match_weight) TO '{pq_f.as_posix()}' (FORMAT PARQUET)"
        )

    cfg = temp_project_store.read_config()
    cfg["active_blocking_hash"] = "hash_new"
    temp_project_store.write_config(cfg)

    latest = find_scored_parquets(temp_project_store, None)
    assert len(latest) == 1
    assert "hash_new" in latest[0].parts
    assert "v0002" in latest[0].parts

    fallback = find_scored_parquets(temp_project_store, "v0099", fallback_any=True)
    assert len(fallback) == 1
    assert "hash_new" in fallback[0].parts
    assert "v0002" in fallback[0].parts

    exact = find_scored_parquets(temp_project_store, "v0001", fallback_any=False)
    assert len(exact) == 1
    assert "hash_new" in exact[0].parts
    assert "v0001" in exact[0].parts


def test_find_scored_parquets_ancestor_v1_and_flat_versioned_files(tmp_path: Path) -> None:
    """Verify find_scored_parquets ignores ancestor v1 paths and picks highest flat versioned scored file."""
    proj_dir = tmp_path / "v1" / "proj"
    proj_dir.mkdir(parents=True, exist_ok=True)
    store = ProjectStore(proj_dir)
    store.initialize_layout("Ancestor V1 Test")
    try:
        con = store.get_duckdb_connection()
        v2_dir = proj_dir / "pairs" / "scored" / "v0002"
        v2_dir.mkdir(parents=True, exist_ok=True)
        v2_file = v2_dir / "part-0.parquet"
        con.execute(
            f"COPY (SELECT 1 AS unique_id_l, 2 AS unique_id_r, 5.0 AS match_weight) TO '{v2_file.as_posix()}' (FORMAT PARQUET)"
        )

        assert find_scored_parquets(store, "v0001", fallback_any=False) == []

        flat_dir = proj_dir / "pairs" / "flat_hash" / "scored"
        flat_dir.mkdir(parents=True, exist_ok=True)
        for ver in ("v0001", "v0002"):
            con.execute(
                f"COPY (SELECT 1 AS unique_id_l, 2 AS unique_id_r, 5.0 AS match_weight) TO '{(flat_dir / f'scored_{ver}.parquet').as_posix()}' (FORMAT PARQUET)"
            )
        cfg = store.read_config()
        cfg["active_blocking_hash"] = "flat_hash"
        store.write_config(cfg)

        flat_latest = find_scored_parquets(store, None)
        assert [p.name for p in flat_latest] == ["scored_v0002.parquet"]
    finally:
        store.close()


def test_predict_pool_ready_multiversion_in_memory_and_preflight_fallback(temp_project_store: ProjectStore) -> None:
    """Verify _is_pool_ready handles review_pool_<ver> and :memory: stores, and preflight skips stale scored_pairs fallback."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    pool_dir = temp_project_store.project_dir / "pairs" / "h1" / "pool"
    pool_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [1.0]}),
        pool_dir / "review_pool_v0001.parquet",
    )

    assert bool(find_pool_parquets(temp_project_store, "v0001", fallback_any=False)) is True
    assert bool(find_pool_parquets(temp_project_store, "v0002", fallback_any=False)) is False

    mem_store = ProjectStore(":memory:", in_memory=True)
    mem_store.initialize_layout("In-Memory Pool")
    try:
        assert get_predict_status(store=mem_store).pool_ready is False
        mem_store.get_duckdb_connection().execute(
            "CREATE TABLE review_pool (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE)"
        )
        assert get_predict_status(store=mem_store).pool_ready is True
    finally:
        mem_store.close()

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_test (unique_id INT, name VARCHAR); INSERT INTO src_test VALUES (1, 'A'), (2, 'B')")
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); INSERT INTO scored_pairs VALUES (1, 2, 5.0)"
    )
    cfg = temp_project_store.read_config()
    cfg["sources"] = [{"name": "test"}]
    cfg["blocking"] = ["l.name = r.name"]
    temp_project_store.write_config(cfg)
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v0001", kind="em", applied=True))
        s.commit()

    # Matching active version or None uses scored_pairs
    assert (
        predict_preflight(
            PreflightRequest(model_version=None, threshold_match_weight=2.0), store=temp_project_store
        ).pairs_above_threshold
        == 1
    )
    assert (
        predict_preflight(
            PreflightRequest(model_version="v0001", threshold_match_weight=2.0), store=temp_project_store
        ).pairs_above_threshold
        == 1
    )
    # Unscored non-active version must NOT fall back to v0001's scored_pairs
    res_v2 = predict_preflight(
        PreflightRequest(model_version="v0002", threshold_match_weight=2.0), store=temp_project_store
    )
    assert res_v2.pairs_above_threshold is None
    assert res_v2.estimated_clusters is None


def test_predict_custom_uid_threshold_and_pairs_preview(temp_project_store: ProjectStore) -> None:
    """Verify predict_preflight and preview_scored_pairs resolve sources-only non-*id custom UIDs ahead of attribute *_id cols."""

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_cust (cust_code VARCHAR, attr_id INT, name VARCHAR); INSERT INTO src_cust VALUES ('c1', 900, 'Ann'), ('c2', 901, 'Ann')"
    )
    con.execute(
        "CREATE TABLE scored_pairs (match_weight DOUBLE, attr_id_l INT, attr_id_r INT, cust_code_l VARCHAR, cust_code_r VARCHAR, match_probability DOUBLE); INSERT INTO scored_pairs VALUES (5.0, 900, 901, 'c1', 'c2', 0.97)"
    )
    cfg = temp_project_store.read_config()
    cfg["sources"] = [{"name": "cust", "unique_id_col": "cust_code"}]
    cfg["blocking"] = ["l.name = r.name"]
    temp_project_store.write_config(cfg)

    pre = predict_preflight(PreflightRequest(threshold_match_weight=1.0), store=temp_project_store)
    assert pre.pairs_above_threshold == 1
    assert pre.estimated_clusters == 1
    prev = preview_scored_pairs(store=temp_project_store)
    assert prev.total == 1
    assert prev.rows[0].join_key_l == "c1"
    assert prev.rows[0].join_key_r == "c2"


def test_discover_pair_parquets_exact_version_stem_and_dir_match(temp_project_store: ProjectStore) -> None:
    """Verify _discover_pair_parquets matches padded/unpadded version variants without substring collisions (v1 vs v10)."""

    def discover_pairs(store: ProjectStore, ver: str) -> tuple[list[str], list[str]]:
        if store.in_memory or not store.pairs_dir.exists():
            return [], []
        pool_paths = find_pool_parquets(store, ver, fallback_any=False)
        scored_paths = find_scored_parquets(store, ver, fallback_any=False)
        if scored_paths:
            v_digits = "".join(c for c in ver if c.isdigit())
            variants = {ver, ver.removeprefix("v"), f"v{int(v_digits) if v_digits else 0:04d}"}
            stems = {f"scored_{v}" for v in variants} | {v for v in variants if v and not v.isdigit()}
            bases = {p.parent for p in scored_paths} | {
                p.parent.parent for p in scored_paths if p.parent.name in variants
            }
            scored_paths = [*scored_paths, *(c for b in bases for st in stems if (c := b / f"{st}.parquet").is_file())]
        return sorted({str(p) for p in pool_paths}), sorted({str(p) for p in scored_paths})

    import pyarrow as pa
    import pyarrow.parquet as pq

    base = temp_project_store.project_dir / "pairs" / "hash_ver"
    pool_dir, scored_dir, scored_v10, scored_v0001 = (
        base / "pool",
        base / "scored",
        base / "scored" / "v10",
        base / "scored" / "v0001",
    )
    for d in (pool_dir, scored_v10):
        d.mkdir(parents=True, exist_ok=True)
    tbl = pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [1.0]})
    pq.write_table(tbl, pool_dir / "review_pool_v10.parquet")
    pq.write_table(tbl, pool_dir / "v10.parquet")
    pq.write_table(tbl, scored_dir / "scored_v10.parquet")
    pq.write_table(tbl, scored_v10 / "part-0.parquet")
    temp_project_store.write_config({**temp_project_store.read_config(), "active_blocking_hash": "hash_ver"})

    assert discover_pairs(temp_project_store, "v1") == ([], [])

    scored_v0001.mkdir(parents=True, exist_ok=True)
    pq.write_table(tbl, pool_dir / "review_pool_v0001.parquet")
    pq.write_table(tbl, pool_dir / "pool_v0001.parquet")
    pq.write_table(tbl, scored_v0001 / "part-0.parquet")

    pools_v1, scored_v1 = discover_pairs(temp_project_store, "v1")
    assert pools_v1 == sorted([str(pool_dir / "pool_v0001.parquet"), str(pool_dir / "review_pool_v0001.parquet")])
    assert scored_v1 == [str(scored_v0001 / "part-0.parquet")]

    pools_v10, scored_10 = discover_pairs(temp_project_store, "v10")
    assert pools_v10 == sorted([str(pool_dir / "review_pool_v10.parquet"), str(pool_dir / "v10.parquet")])
    assert scored_10 == sorted([str(scored_dir / "scored_v10.parquet"), str(scored_v10 / "part-0.parquet")])

    # Unset active_blocking_hash: all-digit 16-char hash dir ('0' * 16) must still be scanned as a hash dir
    cfg_no_ah = temp_project_store.read_config()
    cfg_no_ah.pop("active_blocking_hash", None)
    temp_project_store.write_config(cfg_no_ah)
    digit_hash = temp_project_store.project_dir / "pairs" / ("0" * 16)
    (digit_hash / "pool").mkdir(parents=True, exist_ok=True)
    (digit_hash / "scored").mkdir(parents=True, exist_ok=True)
    pq.write_table(tbl, digit_hash / "pool" / "pool_v0002.parquet")
    pq.write_table(tbl, digit_hash / "pool" / "v20.parquet")
    pq.write_table(tbl, digit_hash / "scored" / "scored_v0002.parquet")
    pq.write_table(tbl, digit_hash / "scored" / "scored_v20.parquet")

    pools_v2, scored_v2 = discover_pairs(temp_project_store, "v2")
    assert pools_v2 == [str(digit_hash / "pool" / "pool_v0002.parquet")]
    assert scored_v2 == [str(digit_hash / "scored" / "scored_v0002.parquet")]


@pytest.mark.asyncio
async def test_submit_predict_and_cluster_threshold_conversion_and_validation_guards(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify POST /predict and POST /predict/cluster probability conversion, explicit weight precedence, clamping, and error guards."""
    import math

    ok_cases: list[tuple[str, dict[str, Any], str, float | None]] = [
        ("/api/v1/predict", {"model_version": "v1", "mode": "pool", "threshold": 0.8}, "score_pool", 2.0),
        (
            "/api/v1/predict",
            {"model_version": "v1", "mode": "full", "threshold": 0.0},
            "score_full",
            math.log2(1e-6 / (1.0 - 1e-6)),
        ),
        ("/api/v1/predict", {"model_version": "v1", "threshold": 1.0}, "score_pool", math.log2((1.0 - 1e-6) / 1e-6)),
        (
            "/api/v1/predict",
            {"model_version": "v1", "threshold": 0.8, "threshold_match_weight": -1.25},
            "score_pool",
            -1.25,
        ),
        ("/api/v1/predict/cluster", {"model_version": "v1", "threshold": 0.5}, "cluster", 0.0),
        (
            "/api/v1/predict/cluster",
            {"threshold": 0.9, "threshold_match_weight": 4.5, "hairball_node_cutoff": 250},
            "cluster",
            4.5,
        ),
    ]
    with patch("fused_engine.api.routers.predict.job_manager.submit_job", return_value="job_pred_1") as mock_job:
        for path, payload, exp_kind, exp_weight in ok_cases:
            resp = await client.post(path, json=payload)
            assert resp.status_code == 202
            assert resp.json()["job_id"] == "job_pred_1"
            kw = mock_job.call_args.kwargs
            assert kw["kind"] == exp_kind
            assert kw["params"]["threshold"] is None
            assert kw["params"]["threshold_match_weight"] == pytest.approx(exp_weight)

    bad_http_cases: list[tuple[str, dict[str, Any], int, str | None]] = [
        ("/api/v1/predict", {"model_version": "   "}, 400, "INVALID_MODEL_VERSION"),
        ("/api/v1/predict", {"model_version": "v1", "threshold": -0.01}, 400, "INVALID_THRESHOLD"),
        ("/api/v1/predict", {"model_version": "v1", "threshold": 1.01}, 400, "INVALID_THRESHOLD"),
        ("/api/v1/predict", {"model_version": "v1", "chunk_size": 0}, 400, "INVALID_CHUNK_SIZE"),
        ("/api/v1/predict", {"model_version": "v1", "chunk_size": 10_000_001}, 400, "INVALID_CHUNK_SIZE"),
        ("/api/v1/predict", {"model_version": "v1", "num_chunks": 0}, 400, "INVALID_NUM_CHUNKS"),
        ("/api/v1/predict", {"model_version": "v1", "num_chunks": 10_001}, 400, "INVALID_NUM_CHUNKS"),
        ("/api/v1/predict", {"model_version": "v1", "sample_fraction": 0.0}, 422, None),
        ("/api/v1/predict", {"model_version": "v1", "pool_size": 0}, 422, None),
        ("/api/v1/predict/cluster", {"threshold": 1.5}, 400, "INVALID_THRESHOLD"),
        ("/api/v1/predict/cluster", {"hairball_node_cutoff": 0}, 422, None),
    ]
    for path, payload, exp_status, exp_code in bad_http_cases:
        resp = await client.post(path, json=payload)
        assert resp.status_code == exp_status
        if exp_code is not None:
            assert resp.json()["code"] == exp_code

    for dead_method, dead_path, dead_body in (
        ("POST", "/api/v1/predict/run", {"model_version": "v1", "mode": "pool"}),
        ("POST", "/api/v1/cluster", {"threshold": 0.5}),
        ("GET", "/api/v1/predict/pairs/preview", None),
    ):
        dead_resp = (
            await client.post(dead_path, json=dead_body) if dead_method == "POST" else await client.get(dead_path)
        )
        assert dead_resp.status_code in (404, 405)

    for bad_pred, code in (
        (
            PredictRequest.model_construct(model_version="v1", mode="pool", threshold_match_weight=float("nan")),
            "INVALID_THRESHOLD_WEIGHT",
        ),
        (
            PredictRequest.model_construct(model_version="v1", mode="pool", threshold_match_weight=float("inf")),
            "INVALID_THRESHOLD_WEIGHT",
        ),
        (
            PredictRequest.model_construct(model_version="v1", mode="pool", sample_fraction=float("inf")),
            "INVALID_SAMPLE_FRACTION",
        ),
        (
            PredictRequest.model_construct(model_version="v1", mode="pool", sample_fraction=float("nan")),
            "INVALID_SAMPLE_FRACTION",
        ),
        (
            PredictRequest.model_construct(model_version="v1", mode="pool", sample_fraction=0.0),
            "INVALID_SAMPLE_FRACTION",
        ),
        (
            PredictRequest.model_construct(model_version="v1", mode="pool", sample_fraction=-0.5),
            "INVALID_SAMPLE_FRACTION",
        ),
        (
            PredictRequest.model_construct(model_version="v1", mode="pool", sample_fraction=1.01),
            "INVALID_SAMPLE_FRACTION",
        ),
        (PredictRequest.model_construct(model_version="v1", mode="pool", pool_size=0), "INVALID_POOL_SIZE"),
    ):
        with pytest.raises(FuseProblemError) as exc_info:
            submit_predict(bad_pred, store=temp_project_store)
        assert exc_info.value.code == code
    with pytest.raises(FuseProblemError) as cluster_exc:
        submit_clustering(ClusterRequest.model_construct(hairball_node_cutoff=0), store=temp_project_store)
    assert cluster_exc.value.code == "INVALID_HAIRBALL_CUTOFF"


@pytest.mark.asyncio
async def test_get_predict_status_clusters_version_view_and_direct_table(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify GET /api/v1/predict/status resolves clusters_model_version and clusters_count from view SQL and direct clusters_v* table."""
    from fused_engine.sqlutil import sql_str

    con = temp_project_store.get_duckdb_connection()
    pq_v1 = temp_project_store.cache_dir / "clusters_v0001.parquet"
    pq_v1.parent.mkdir(parents=True, exist_ok=True)
    con.execute(
        f"COPY (SELECT 'c1' AS cluster_id, 1 AS unique_id UNION ALL SELECT 'c1', 2 UNION ALL SELECT 'c2', 3) TO {sql_str(pq_v1.as_posix())} (FORMAT PARQUET)"
    )
    con.execute(
        f"CREATE OR REPLACE VIEW clusters AS SELECT cluster_id, unique_id FROM read_parquet({sql_str(pq_v1.as_posix())})"
    )

    r_view = await client.get("/api/v1/predict/status")
    assert r_view.status_code == 200
    assert r_view.json()["clusters_model_version"] == "v0001"
    assert r_view.json()["clusters_count"] == 2

    con.execute("DROP VIEW clusters")
    con.execute(
        "CREATE TABLE clusters_v0002 (cluster_id VARCHAR, unique_id INT); INSERT INTO clusters_v0002 VALUES ('a', 1), ('b', 2), ('b', 3), ('c', 4)"
    )

    r_tbl = await client.get("/api/v1/predict/status")
    assert r_tbl.status_code == 200
    assert r_tbl.json()["clusters_model_version"] == "v0002"
    assert r_tbl.json()["clusters_count"] == 3

    con.execute("CREATE OR REPLACE VIEW plain_clusters_view AS SELECT 'x' AS cluster_id")


def test_predict_preflight_cycle_clusters_not_underestimated(temp_project_store: ProjectStore) -> None:
    """Verify _estimate_scored_threshold computes transitive connected components across multi-hop chains and cycles."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_cyc (unique_id INT, name VARCHAR); INSERT INTO src_cyc VALUES (1, 'A'), (2, 'A'), (3, 'A'), (4, 'A'), (5, 'B'), (6, 'B'), (7, 'B'), (8, 'B'), (9, 'C')"
    )
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); INSERT INTO scored_pairs VALUES (1, 2, 5.0), (2, 3, 5.0), (3, 4, 5.0), (5, 6, 5.0), (6, 7, 5.0), (7, 8, 5.0), (8, 5, 5.0), (8, 9, 0.5)"
    )
    cfg = temp_project_store.read_config()
    cfg["sources"] = [{"name": "cyc"}]
    cfg["blocking"] = ["l.name = r.name"]
    temp_project_store.write_config(cfg)

    res = predict_preflight(PreflightRequest(threshold_match_weight=2.0), store=temp_project_store)
    assert (res.pairs_above_threshold, res.estimated_clusters, res.estimated_singletons) == (7, 2, 1)

    res_empty = predict_preflight(PreflightRequest(threshold_match_weight=10.0), store=temp_project_store)
    assert (res_empty.pairs_above_threshold, res_empty.estimated_clusters, res_empty.estimated_singletons) == (0, 0, 9)


def test_scan_scored_parquet_rows_ignores_v_prefixed_ancestor_dir(tmp_path: Path) -> None:
    """Verify _scan_scored_parquet_rows ignores ancestor directories like 'victor' and only matches relative ^v\\d+$ parts."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from fused_engine.api.routers.predict import get_predict_status

    proj_dir = tmp_path / "victor" / "proj"
    with ProjectStore(proj_dir) as store:
        store.initialize_layout("Victor Ancestor")
        scored_base = store.project_dir / "pairs" / "0123456789abcdef" / "scored"
        scored_base.mkdir(parents=True, exist_ok=True)
        pq_tbl = pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [3.0]})

        unver_pq = scored_base / "part_0.parquet"
        pq.write_table(pq_tbl, unver_pq)
        status_unver = get_predict_status(store=store)
        assert (status_unver.scored_pairs_count, status_unver.model_version, status_unver.full_ready) == (1, None, True)

        unver_pq.unlink()
        ver_pq = scored_base / "v0001" / "part_0.parquet"
        ver_pq.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pq_tbl, ver_pq)
        status_ver = get_predict_status(store=store)
        assert (status_ver.scored_pairs_count, status_ver.model_version) == (1, "v0001")


def test_predict_offset_cap_preflight_threshold_failure_and_load_dataset_job_guard(
    temp_project_store: ProjectStore,
) -> None:
    """Verify preview_scored_pairs offset cap (400), preflight threshold failure (422), and load_project_dataset active job guard (409)."""
    from fused_engine.api.routers.projects import load_project_dataset

    with pytest.raises(FuseProblemError) as exc_off:
        preview_scored_pairs(offset=10_001, store=temp_project_store)
    assert (exc_off.value.status_code, exc_off.value.code) == (400, "SORTED_OFFSET_CAP_EXCEEDED")

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_broken (unique_id INT, name VARCHAR); INSERT INTO src_broken VALUES (1, 'A')")
    con.execute("CREATE TABLE scored_pairs (unique_id_l INT, unique_id_r INT)")
    cfg = temp_project_store.read_config()
    cfg["sources"] = [{"name": "broken"}]
    for blk in ([], ["l.name = r.name"]):
        cfg["blocking"] = blk
        temp_project_store.write_config(cfg)
        with pytest.raises(FuseProblemError) as exc_pf:
            predict_preflight(PreflightRequest(threshold_match_weight=1.0), store=temp_project_store)
        assert (exc_pf.value.status_code, exc_pf.value.code) == (422, "THRESHOLD_EVALUATION_FAILED")

    with temp_project_store.get_sqlite_session() as sess:
        sess.add(Job(id="j_load_guard", kind="score_full", status="running"))
        sess.commit()

    with pytest.raises(FuseProblemError) as exc_job:
        load_project_dataset("fake_1000", create_or_switch=False, store=temp_project_store)
    assert (exc_job.value.status_code, exc_job.value.code) == (409, "ACTIVE_JOB_RUNNING")
    assert temp_project_store.read_config()["sources"] == [{"name": "broken"}]


def test_preview_scored_pairs_coalesces_null_weight_and_probability(temp_project_store: ProjectStore) -> None:
    """Verify preview_scored_pairs coalesces SQL NULL match_weight and match_probability instead of raising 500."""

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l INT, unique_id_r INT, match_weight DOUBLE, match_probability DOUBLE)"
    )
    con.execute("INSERT INTO scored_pairs VALUES (1, 2, NULL, NULL), (3, 4, 4.5, 0.98)")

    res = preview_scored_pairs(store=temp_project_store)
    assert res.total == 2
    assert [(r.join_key_l, r.join_key_r, r.match_weight, r.match_probability) for r in res.rows] == [
        (3, 4, 4.5, 0.98),
        (1, 2, 0.0, 0.5),
    ]


def test_get_predict_status_single_disk_scan_and_fallback_when_older_version_on_disk(tmp_path: Path) -> None:
    """Verify get_predict_status scans disk Parquets once and falls through to DuckDB/JobCheckpoint when active_ver lacks disk Parquets."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    import fused_engine.api.routers.predict as predict_router

    with ProjectStore(tmp_path / "proj_fallback") as store:
        store.initialize_layout("Fallback Order")
        old_pq = store.project_dir / "pairs" / "0123456789abcdef" / "scored" / "v0001" / "part_0.parquet"
        old_pq.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table({"unique_id_l": ["1", "2"], "unique_id_r": ["3", "4"], "match_weight": [1.0, 2.0]}), old_pq
        )

        with store.get_sqlite_session() as sess:
            sess.add_all(
                [
                    ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, settings_json={}, applied=False),
                    ModelVersion(version="v0002", kind="em", blocking_hash="0" * 16, settings_json={}, applied=True),
                    Job(id="j_score_v2", kind="score_full", params_json={"model_version": "v0002"}, status="done"),
                    JobCheckpoint(
                        job_id="j_score_v2",
                        step="score_chunk",
                        chunk_key="c0",
                        status="done",
                        output_path="pairs/v0002/c0.parquet",
                        row_count=5,
                        duration_ms=10,
                    ),
                ]
            )
            sess.commit()

        con = store.get_duckdb_connection()
        con.execute("CREATE TABLE scored_v0002 (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE)")
        con.execute("INSERT INTO scored_v0002 VALUES ('1', '2', 3.0), ('3', '4', 4.0), ('5', '6', 5.0)")

        with patch("fused_engine.api.routers.predict.find_scored_parquets", wraps=find_scored_parquets) as spy_find:
            st_duck = predict_router.get_predict_status(store=store)
            assert spy_find.call_count == 1
        assert (st_duck.scored_pairs_count, st_duck.model_version, st_duck.full_ready) == (3, "v0002", True)

        con.execute("DROP TABLE scored_v0002")
        with patch("fused_engine.api.routers.predict.find_scored_parquets", wraps=find_scored_parquets) as spy_find:
            st_ckpt = predict_router.get_predict_status(store=store)
            assert spy_find.call_count == 1
        assert (st_ckpt.scored_pairs_count, st_ckpt.model_version, st_ckpt.full_ready) == (5, "v0002", True)


def test_get_predict_status_checkpoint_fallback_avoids_double_count(tmp_path: Path) -> None:
    """Verify get_predict_status prefers score_chunk checkpoints without double-counting and falls back to legacy score-only rows."""
    import fused_engine.api.routers.predict as predict_router

    with ProjectStore(tmp_path / "proj_both") as store:
        store.initialize_layout("Both Checkpoints")
        with store.get_sqlite_session() as sess:
            sess.add_all(
                [
                    ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, settings_json={}, applied=True),
                    Job(id="j_both", kind="score_full", params_json={"model_version": "v0001"}, status="done"),
                    JobCheckpoint(
                        job_id="j_both",
                        step="score_chunk",
                        chunk_key="scored_c0.parquet",
                        status="done",
                        output_path="pairs/v0001/scored_c0.parquet",
                        row_count=5,
                        duration_ms=10,
                    ),
                    JobCheckpoint(
                        job_id="j_both",
                        step="score",
                        chunk_key="c0",
                        status="done",
                        output_path="pairs/v0001/scored_c0.parquet",
                        row_count=5,
                        duration_ms=10,
                    ),
                    JobCheckpoint(
                        job_id="j_both",
                        step="score_chunk",
                        chunk_key="scored_c1.parquet",
                        status="done",
                        output_path="pairs/v0001/scored_c1.parquet",
                        row_count=7,
                        duration_ms=12,
                    ),
                    JobCheckpoint(
                        job_id="j_both",
                        step="score",
                        chunk_key="c1",
                        status="done",
                        output_path="pairs/v0001/scored_c1.parquet",
                        row_count=7,
                        duration_ms=12,
                    ),
                ]
            )
            sess.commit()

        st_both = predict_router.get_predict_status(store=store)
        assert (st_both.scored_pairs_count, st_both.model_version, st_both.full_ready) == (12, "v0001", True)

    with ProjectStore(tmp_path / "proj_legacy") as store:
        store.initialize_layout("Legacy Checkpoints")
        with store.get_sqlite_session() as sess:
            sess.add_all(
                [
                    ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, settings_json={}, applied=True),
                    Job(id="j_legacy", kind="score_full", params_json={"model_version": "v0001"}, status="done"),
                    JobCheckpoint(
                        job_id="j_legacy",
                        step="score",
                        chunk_key="c0",
                        status="done",
                        output_path="pairs/v0001/scored_c0.parquet",
                        row_count=4,
                        duration_ms=8,
                    ),
                    JobCheckpoint(
                        job_id="j_legacy",
                        step="score",
                        chunk_key="c1",
                        status="done",
                        output_path="pairs/v0001/scored_c1.parquet",
                        row_count=6,
                        duration_ms=9,
                    ),
                ]
            )
            sess.commit()

        st_legacy = predict_router.get_predict_status(store=store)
        assert (st_legacy.scored_pairs_count, st_legacy.model_version, st_legacy.full_ready) == (10, "v0001", True)


def test_get_predict_status_uses_cached_cluster_metrics_and_invalidates_on_change(
    temp_project_store: ProjectStore,
) -> None:
    """Verify get_predict_status serves cached cluster_metrics without scanning clusters and invalidates on Parquet or version changes."""
    con = temp_project_store.get_duckdb_connection()
    pq_v1 = temp_project_store.cache_dir / "clusters_v0001.parquet"
    temp_project_store.write_parquet_atomic(
        "SELECT 'c1' AS cluster_id, 1 AS unique_id UNION ALL SELECT 'c1', 2 UNION ALL SELECT 'c2', 3",
        pq_v1,
        con=con,
        mount_view_as="clusters_v0001",
    )
    con.execute('CREATE OR REPLACE VIEW clusters AS SELECT cluster_id, unique_id FROM "clusters_v0001"')
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, threshold_weight=0.5, applied=True))
        sess.commit()

    # 1. Cold call computes & persists cached cluster_metrics.
    st1 = get_predict_status(store=temp_project_store)
    assert (st1.clusters_model_version, st1.clusters_count) == ("v0001", 2)

    # 2. Warm call must not execute COUNT(DISTINCT cluster_id) or GROUP BY cluster_id.
    executed_sql: list[str] = []
    real_get_cursor = temp_project_store.get_duckdb_cursor

    class _SpyCursor:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
            executed_sql.append(sql)
            return self._inner.execute(sql, *args, **kwargs)

        def close(self) -> None:
            self._inner.close()

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    with patch.object(temp_project_store, "get_duckdb_cursor", side_effect=lambda: _SpyCursor(real_get_cursor())):
        st2 = get_predict_status(store=temp_project_store)
    assert (st2.clusters_model_version, st2.clusters_count) == ("v0001", 2)
    assert not any("COUNT(DISTINCT cluster_id)" in q or "GROUP BY cluster_id" in q for q in executed_sql)

    # 3. Overwriting clusters_v0001.parquet invalidates cache immediately.
    temp_project_store.write_parquet_atomic(
        "SELECT 'c1' AS cluster_id, 1 AS unique_id UNION ALL SELECT 'c1', 2 UNION ALL SELECT 'c1', 3",
        pq_v1,
        con=con,
        mount_view_as="clusters_v0001",
    )
    st3 = get_predict_status(store=temp_project_store)
    assert (st3.clusters_model_version, st3.clusters_count) == ("v0001", 1)

    # 4. Active clusters_v0002 must not reuse v0001's cached clusters_count.
    pq_v2 = temp_project_store.cache_dir / "clusters_v0002.parquet"
    temp_project_store.write_parquet_atomic(
        "SELECT 'a' AS cluster_id, 1 AS unique_id UNION ALL SELECT 'b', 2 UNION ALL SELECT 'c', 3 UNION ALL SELECT 'd', 4",
        pq_v2,
        con=con,
        mount_view_as="clusters_v0002",
    )
    con.execute('CREATE OR REPLACE VIEW clusters AS SELECT cluster_id, unique_id FROM "clusters_v0002"')
    st4 = get_predict_status(store=temp_project_store)
    assert (st4.clusters_model_version, st4.clusters_count) == ("v0002", 4)


def test_predict_preflight_guards_fast_mode_source_datasets_and_superseded_cursor(
    temp_project_store: ProjectStore,
) -> None:
    """Verify preflight 409/422 guards, disk_usage fallbacks, multi-source endpoints, fast approx path, -4.0 warning boundary, and cursor interruption."""
    with pytest.raises(FuseProblemError) as exc_no_in:
        predict_preflight(PreflightRequest(), store=temp_project_store)
    assert (exc_no_in.value.status_code, exc_no_in.value.code) == (409, "NO_INPUT_TABLES")

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_a (unique_id INT, fn VARCHAR); CREATE TABLE src_b (unique_id INT, fn VARCHAR)")
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "a"}, {"name": "b"}],
            "link_mode": "link_and_dedupe",
            "blocking": [],
        }
    )

    with pytest.raises(FuseProblemError) as exc_no_blk:
        predict_preflight(PreflightRequest(), store=temp_project_store)
    assert (exc_no_blk.value.status_code, exc_no_blk.value.code) == (422, "NO_BLOCKING_RULES")

    con.execute(
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l INT, source_dataset_r VARCHAR, unique_id_r INT, match_weight DOUBLE);"
        "INSERT INTO scored_pairs VALUES ('a', 1, 'b', 1, 3.0), ('a', 2, 'b', 2, 3.0), (NULL, 3, 'b', 3, 2.5), ('a', 4, 'b', 4, -4.5)"
    )
    res_at_floor = predict_preflight(PreflightRequest(threshold_match_weight=-4.0), store=temp_project_store)
    assert res_at_floor.warning is None
    assert (res_at_floor.pairs_above_threshold, res_at_floor.estimated_clusters) == (3, 3)

    res_below_floor = predict_preflight(PreflightRequest(threshold_match_weight=-4.01), store=temp_project_store)
    assert res_below_floor.warning is not None
    assert "-4.0" in res_below_floor.warning

    with (
        patch("fused_engine.api.routers.predict._PREFLIGHT_EXACT_EDGE_LIMIT", 1),
        patch("fused_engine.api.routers.predict.shutil.disk_usage", side_effect=OSError("no-stat")),
    ):
        res_fast_empty = predict_preflight(PreflightRequest(threshold_match_weight=0.0), store=temp_project_store)
        assert res_fast_empty.disk_available_bytes == 10 * 1024 * 1024 * 1024
        assert res_fast_empty.estimated_pairs == 3
        assert res_fast_empty.estimated_clusters == 3
        assert res_fast_empty.is_feasible is True

        con.execute("INSERT INTO src_a VALUES (1, 'A'); INSERT INTO src_b VALUES (1, 'A')")
        temp_project_store.clear_table_counts("src_a", "src_b")
        res_fast_capped = predict_preflight(PreflightRequest(threshold_match_weight=0.0), store=temp_project_store)
        assert (res_fast_capped.estimated_clusters, res_fast_capped.estimated_singletons) == (1, 0)

        con.execute(
            "INSERT INTO src_a VALUES (2, 'B'), (3, 'C'), (4, 'D'); INSERT INTO src_b VALUES (2, 'B'), (3, 'C'), (4, 'D')"
        )
        temp_project_store.clear_table_counts("src_a", "src_b")
        res_more_nodes = predict_preflight(PreflightRequest(threshold_match_weight=0.0), store=temp_project_store)
        assert res_more_nodes.estimated_singletons == 2

    with patch("fused_engine.api.routers.predict.shutil.disk_usage", return_value=(100, 200)) as mock_du:
        res_2tup = predict_preflight(PreflightRequest(threshold_match_weight=0.0), store=temp_project_store)
        assert res_2tup.disk_available_bytes == 10 * 1024 * 1024 * 1024
        assert mock_du.call_args.args[0] == temp_project_store.project_dir

    temp_project_store.write_config({**temp_project_store.read_config(), "blocking": ["l.fn = r.fn"]})
    with (
        patch("fused_engine.api.routers.predict.shutil.disk_usage", return_value=(20 << 30, 10 << 30, 10 << 30, 99)),
        patch(
            "fused_engine.api.routers.predict.estimate_predict_resources", wraps=pred_mod.estimate_predict_resources
        ) as spy_est,
    ):
        res_blk = predict_preflight(PreflightRequest(), store=temp_project_store)
        assert res_blk.disk_available_bytes == (10 << 30)
        assert res_blk.is_feasible is True
        assert spy_est.call_args.kwargs["project_dir"] == temp_project_store.project_dir


class _SlowPreflightCursor:
    def __init__(self, inner: Any, entered: threading.Event, interrupted: threading.Event, *, slow: bool) -> None:
        self._inner, self._entered, self._interrupted, self._slow = inner, entered, interrupted, slow

    def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
        if self._slow and "scored_pairs" in sql:
            self._entered.set()
            self._interrupted.wait(timeout=2.0)
            raise duckdb.InterruptException("superseded")
        return self._inner.execute(sql, *args, **kwargs)

    def interrupt(self) -> None:
        self._interrupted.set()

    def close(self) -> None:
        self._inner.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def test_predict_preflight_superseded_cursor_interrupts_prior_request(temp_project_store: ProjectStore) -> None:
    """Verify concurrent predict_preflight supersedes prior cursor via interrupt() and raises 409 PREFLIGHT_SUPERSEDED."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_a (unique_id INT, fn VARCHAR); INSERT INTO src_a VALUES (1, 'A'), (2, 'B')")
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); INSERT INTO scored_pairs VALUES (1, 2, 3.0)"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "a"}], "blocking": ["l.fn = r.fn"]}
    )

    entered, interrupted, calls = threading.Event(), threading.Event(), 0
    real_cursor = temp_project_store.get_duckdb_cursor

    def _next_cursor() -> Any:
        nonlocal calls
        calls += 1
        return _SlowPreflightCursor(real_cursor(), entered, interrupted, slow=(calls == 1))

    def _run_superseded() -> None:
        with pytest.raises(FuseProblemError) as exc_sup:
            predict_preflight(PreflightRequest(threshold_match_weight=1.0), store=temp_project_store)
        assert exc_sup.value.code == "PREFLIGHT_SUPERSEDED"

    with patch.object(temp_project_store, "get_duckdb_cursor", side_effect=_next_cursor):
        t = threading.Thread(target=_run_superseded)
        t.start()
        assert entered.wait(timeout=2.0)
        res_win = predict_preflight(PreflightRequest(threshold_match_weight=1.0), store=temp_project_store)
        t.join(timeout=2.0)
    assert interrupted.is_set()
    assert res_win.pairs_above_threshold == 1


@pytest.mark.asyncio
async def test_submit_predict_boundary_values_and_pairs_preview_edge_cases(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify submit_predict/cluster inclusive bounds, no-threshold passthrough, and preview_scored_pairs Parquet/fallback/error paths."""
    with patch("fused_engine.api.routers.predict.job_manager.submit_job", return_value="job_bnd") as mock_job:
        for url, payload in (
            (
                "/api/v1/predict",
                {"model_version": "v1", "chunk_size": 1, "num_chunks": 1, "sample_fraction": 1.0, "pool_size": 1},
            ),
            ("/api/v1/predict", {"model_version": "v1", "chunk_size": 10_000_000, "num_chunks": 10_000}),
            ("/api/v1/predict/cluster", {"hairball_node_cutoff": 1}),
        ):
            r_ok = await client.post(url, json=payload)
            assert r_ok.status_code == 202
        assert mock_job.call_args.kwargs["params"]["threshold"] is None

    empty_res = preview_scored_pairs(store=temp_project_store)
    assert (empty_res.total, empty_res.rows) == (0, [])

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE scored_pairs (foo VARCHAR, bar VARCHAR); INSERT INTO scored_pairs VALUES ('x', 'y')")
    no_id_res = preview_scored_pairs(store=temp_project_store)
    assert (no_id_res.total, no_id_res.rows) == (0, [])

    con.execute(
        "DROP TABLE scored_pairs; CREATE TABLE scored_pairs (unique_id_l INT, unique_id_r INT, probability DOUBLE); INSERT INTO scored_pairs VALUES (10, 20, 0.75)"
    )
    prob_res = preview_scored_pairs(offset=10_000, store=temp_project_store)
    assert prob_res.total == 1
    assert prob_res.offset == 10_000

    prob_p0 = preview_scored_pairs(store=temp_project_store)
    assert len(prob_p0.rows) == 1
    assert (prob_p0.rows[0].match_weight, prob_p0.rows[0].match_probability) == (0.0, 0.75)

    pq_dir = temp_project_store.project_dir / "pairs" / "0123456789abcdef" / "scored" / "v0001"
    pq_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "unique_id_l": ["1"],
                "unique_id_r": ["2"],
                "source_dataset_l": ["s1"],
                "source_dataset_r": ["s2"],
                "match_weight": [4.2],
                "match_probability": [0.95],
            }
        ),
        pq_dir / "part_0.parquet",
    )
    pq_res = preview_scored_pairs(model_version="v0001", store=temp_project_store)
    assert pq_res.total == 1
    assert (pq_res.rows[0].source_dataset_l, pq_res.rows[0].source_dataset_r) == ("s1", "s2")

    (pq_dir / "part_0.parquet").write_bytes(b"corrupt")
    with pytest.raises(FuseProblemError) as exc_pq:
        preview_scored_pairs(model_version="v0001", store=temp_project_store)
    assert (exc_pq.value.status_code, exc_pq.value.code) == (500, "SCORED_PAIRS_QUERY_FAILED")


def test_predict_status_pool_gating_empty_scored_and_cluster_snapshot_fallback(tmp_path: Path) -> None:
    """Verify get_predict_status handles pool version gating, missing project_dir, failing in-memory cursor, 0-row scored parquet, and unmatched clusters version."""
    with ProjectStore(":memory:", in_memory=True) as mem_err:
        mem_err.initialize_layout("Mem Err")
        with patch("fused_engine.api.routers.predict.table_exists", side_effect=RuntimeError("table-check-down")):
            st_err = get_predict_status(store=mem_err)
            assert (st_err.pool_ready, st_err.clusters_count) == (False, 0)

    with ProjectStore(tmp_path / "proj_status") as store:
        store.initialize_layout("Status Edge")
        with store.get_sqlite_session() as sess:
            sess.add(ModelVersion(version="v0001", kind="em", blocking_hash="a" * 16, settings_json={}, applied=True))
            sess.commit()
        store.write_config({**store.read_config(), "active_blocking_hash": "a" * 16})

        pool_dir = store.project_dir / "pairs" / ("a" * 16) / "pool"
        pool_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [1.0]}),
            pool_dir / "review_pool_v0002.parquet",
        )
        assert get_predict_status(store=store).pool_ready is False

        pq.write_table(
            pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [1.0]}),
            pool_dir / "review_pool_v0001.parquet",
        )
        scored_dir = store.project_dir / "pairs" / ("a" * 16) / "scored" / "v0001"
        scored_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table(
                {
                    "unique_id_l": pa.array([], type=pa.string()),
                    "unique_id_r": pa.array([], type=pa.string()),
                    "match_weight": pa.array([], type=pa.float64()),
                }
            ),
            scored_dir / "empty.parquet",
        )
        con = store.get_duckdb_connection()
        con.execute("CREATE TABLE clusters (cluster_id VARCHAR, unique_id INT); INSERT INTO clusters VALUES ('c1', 1)")
        st1 = get_predict_status(store=store)
        assert (
            st1.pool_ready,
            st1.full_ready,
            st1.scored_pairs_count,
            st1.clusters_model_version,
            st1.clusters_count,
        ) == (True, False, 0, None, 1)

        con.execute(
            "DROP TABLE clusters; CREATE TABLE clusters_v0099 (cluster_id VARCHAR, unique_id INT); INSERT INTO clusters_v0099 VALUES ('c1', 1), ('c2', 2)"
        )
        st2 = get_predict_status(store=store)
        assert (st2.clusters_model_version, st2.clusters_count) == ("v0099", 2)

        shutil.rmtree(store.project_dir, ignore_errors=True)
        assert get_predict_status(store=store).pool_ready is False


def test_predict_multi_parquet_status_unversioned_pool_and_in_memory_preflight(tmp_path: Path) -> None:
    """Verify multi-file scored row summing, unversioned pool globbing, cached table_counts fallback, and in-memory preflight."""
    with ProjectStore(":memory:", in_memory=True) as mem_store:
        mem_store.initialize_layout("Mem Preflight")
        con = mem_store.get_duckdb_connection()
        con.execute("CREATE TABLE src_m (unique_id INT, fn VARCHAR); INSERT INTO src_m VALUES (1, 'A')")
        con.execute(
            "CREATE TABLE scored_pairs (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); INSERT INTO scored_pairs VALUES (1, 1, 2.0)"
        )
        mem_store.write_config({**mem_store.read_config(), "sources": [{"name": "m"}], "blocking": ["l.fn = r.fn"]})
        with patch("fused_engine.api.routers.predict._PREFLIGHT_EXACT_EDGE_LIMIT", 0):
            res_loop = predict_preflight(PreflightRequest(threshold_match_weight=1.0), store=mem_store)
            assert (res_loop.estimated_pairs, res_loop.estimated_clusters) == (1, 0)

    with ProjectStore(tmp_path / "proj_multi") as store:
        store.initialize_layout("Multi Parquet")
        scored_dir = store.project_dir / "pairs" / ("b" * 16) / "scored" / "v0001"
        pool_dir = store.project_dir / "pairs" / ("b" * 16) / "pool"
        scored_dir.mkdir(parents=True, exist_ok=True)
        pool_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [3.0]}), scored_dir / "p0.parquet"
        )
        pq.write_table(
            pa.table({"unique_id_l": ["3", "5"], "unique_id_r": ["4", "6"], "match_weight": [4.0, 5.0]}),
            scored_dir / "p1.parquet",
        )
        pq.write_table(
            pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [1.0]}), pool_dir / "pool.parquet"
        )
        with store.get_sqlite_session() as sess:
            sess.add(ModelVersion(version="v0001", kind="em", blocking_hash="b" * 16, settings_json={}, applied=True))
            sess.commit()
        store.get_duckdb_connection()
        st = get_predict_status(store=store)
        assert (st.scored_pairs_count, st.pool_ready, st.full_ready) == (3, True, True)
        assert store.get_table_counts().get("scored_pairs") == 3

        prev = preview_scored_pairs(limit=1, offset=1, store=store)
        assert (prev.total, len(prev.rows), prev.rows[0].match_weight) == (3, 1, 4.0)

        with ProjectStore(tmp_path / "proj_cached") as c_store:
            c_store.initialize_layout("Cached Count")
            c_store.update_table_count("scored_pairs", 42)
            assert get_predict_status(store=c_store).scored_pairs_count == 42


@pytest.mark.asyncio
async def test_predict_http_routes_checkpoint_filters_and_cluster_empty_guards(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify HTTP /predict/preflight & /predict/pairs routes, checkpoint status/version filters, active_blocking_hash gating, and empty clusters."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_x (unique_id INT, fn VARCHAR); INSERT INTO src_x VALUES (1, 'A'), (2, 'A'), (3, 'B'), (4, 'C'), (5, 'D')"
    )
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); INSERT INTO scored_pairs VALUES (1, 2, 5.0), (1, 1, 5.0)"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "x"}], "blocking": ["l.fn = r.fn"]}
    )

    r_pf = await client.post("/api/v1/predict/preflight", json={"threshold_match_weight": 1.0})
    assert r_pf.status_code == 200
    assert (r_pf.json()["estimated_pairs"], r_pf.json()["estimated_clusters"], r_pf.json()["estimated_singletons"]) == (
        2,
        1,
        3,
    )

    r_pairs = await client.get("/api/v1/predict/pairs")
    assert r_pairs.status_code == 200
    assert r_pairs.json()["limit"] == 50

    pq_dir = temp_project_store.project_dir / "pairs" / ("c" * 16) / "scored" / "v0001"
    pq_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [3.0]}), pq_dir / "p0.parquet")
    pq.write_table(
        pa.table({"unique_id_l": ["3"], "unique_id_r": ["4"], "source_dataset_l": ["x"], "match_weight": [4.0]}),
        pq_dir / "p1.parquet",
    )
    assert preview_scored_pairs(model_version="v0099", store=temp_project_store).total == 0
    assert preview_scored_pairs(model_version="v0001", store=temp_project_store).total == 2

    with ProjectStore(tmp_path / "proj_ckpt_edge") as st_ck:
        st_ck.initialize_layout("Ckpt Edge")
        other_pool = st_ck.project_dir / "pairs" / ("d" * 16) / "pool"
        other_pool.mkdir(parents=True, exist_ok=True)
        (st_ck.project_dir / "pairs" / ("e" * 16)).mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [1.0]}), other_pool / "pool.parquet"
        )
        st_ck.write_config({**st_ck.read_config(), "active_blocking_hash": "e" * 16})
        assert get_predict_status(store=st_ck).pool_ready is False

        with st_ck.get_sqlite_session() as sess:
            sess.add_all(
                [
                    Job(id="j_done", kind="score_pool", params_json={"model_version": "v0001"}, status="done"),
                    Job(id="j_fail", kind="score_full", params_json={"model_version": "v0001"}, status="failed"),
                    JobCheckpoint(
                        job_id="j_done",
                        step="score",
                        chunk_key="c0",
                        status="done",
                        output_path="p0",
                        row_count=9,
                        duration_ms=1,
                    ),
                    JobCheckpoint(
                        job_id="j_done",
                        step="validate",
                        chunk_key="v0",
                        status="done",
                        output_path="v0",
                        row_count=99,
                        duration_ms=1,
                    ),
                    JobCheckpoint(
                        job_id="j_done",
                        step="score",
                        chunk_key="c1",
                        status="failed",
                        output_path="p1",
                        row_count=77,
                        duration_ms=1,
                    ),
                ]
            )
            sess.commit()
        assert get_predict_status(store=st_ck).scored_pairs_count == 9

        with st_ck.get_sqlite_session() as sess:
            sess.add(ModelVersion(version="v0002", kind="em", blocking_hash="e" * 16, settings_json={}, applied=True))
            sess.commit()
        assert get_predict_status(store=st_ck).scored_pairs_count == 0

        st_ck.get_duckdb_connection().execute("CREATE TABLE clusters_v0001 (cluster_id VARCHAR, unique_id INT)")
        st_cl = get_predict_status(store=st_ck)
        assert (st_cl.clusters_model_version, st_cl.clusters_count) == ("v0001", 0)

    with ProjectStore(tmp_path / "proj_gone_dir") as st_gone:
        st_gone.initialize_layout("Gone")
        with patch.object(Path, "exists", return_value=False):
            assert get_predict_status(store=st_gone).pool_ready is False


def test_predict_status_checkpoint_order_scored_one_row_and_cluster_version_match(tmp_path: Path) -> None:
    """Verify get_predict_status checkpoint status/version filters, 0/1-row scored_pairs fallback, and cluster snapshot matching."""
    from datetime import UTC, datetime, timedelta

    t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    with ProjectStore(tmp_path / "proj_ckpt_exact") as st:
        st.initialize_layout("Ckpt Exact")
        con = st.get_duckdb_connection()
        con.execute("CREATE TABLE scored_pairs (unique_id_l INT, unique_id_r INT, match_weight DOUBLE)")
        assert get_predict_status(store=st).scored_pairs_count == 0
        con.execute("INSERT INTO scored_pairs VALUES (1, 2, 3.0)")
        st1 = get_predict_status(store=st)
        assert (st1.scored_pairs_count, st1.full_ready) == (1, True)
        st.update_table_count("scored_pairs", 5)
        assert get_predict_status(store=st).scored_pairs_count == 5
        st.clear_table_counts("scored_pairs")
        con.execute("DROP TABLE scored_pairs")

        with st.get_sqlite_session() as sess:
            sess.add_all(
                [
                    Job(
                        id="j_zother",
                        kind="score_full",
                        params_json={"model_version": "v0001"},
                        status="done",
                        created_at=t0 - timedelta(seconds=1),
                    ),
                    Job(
                        id="j_done",
                        kind="score_pool",
                        params_json={"model_version": "v0001"},
                        status="done",
                        created_at=t0,
                    ),
                    Job(
                        id="j_abort",
                        kind="score_full",
                        params_json={"model_version": "v0001"},
                        status="aborted",
                        created_at=t0 + timedelta(seconds=5),
                    ),
                    Job(
                        id="j_fail",
                        kind="score_full",
                        params_json={"model_version": "v0001"},
                        status="failed",
                        created_at=t0 + timedelta(seconds=6),
                    ),
                    JobCheckpoint(
                        job_id="j_zother",
                        step="score",
                        chunk_key="c0",
                        status="done",
                        output_path="p0",
                        row_count=66,
                        duration_ms=1,
                    ),
                    JobCheckpoint(
                        job_id="j_done",
                        step="score",
                        chunk_key="c0",
                        status="done",
                        output_path="p0",
                        row_count=9,
                        duration_ms=1,
                    ),
                    JobCheckpoint(
                        job_id="j_done",
                        step="block_slice",
                        chunk_key="b0",
                        status="done",
                        output_path="b0",
                        row_count=88,
                        duration_ms=1,
                    ),
                    JobCheckpoint(
                        job_id="j_done",
                        step="score",
                        chunk_key="c1",
                        status="aborted",
                        output_path="p1",
                        row_count=77,
                        duration_ms=1,
                    ),
                    JobCheckpoint(
                        job_id="j_abort",
                        step="score",
                        chunk_key="c2",
                        status="done",
                        output_path="p2",
                        row_count=55,
                        duration_ms=1,
                    ),
                    JobCheckpoint(
                        job_id="j_fail",
                        step="score",
                        chunk_key="c3",
                        status="done",
                        output_path="p3",
                        row_count=44,
                        duration_ms=1,
                    ),
                ]
            )
            sess.commit()
        st_j = get_predict_status(store=st)
        assert (st_j.scored_pairs_count, st_j.model_version) == (9, "v0001")

        with st.get_sqlite_session() as sess:
            sess.add(
                Job(id="j_nv", kind="score_full", params_json={}, status="done", created_at=t0 + timedelta(seconds=10))
            )
            sess.add(
                JobCheckpoint(
                    job_id="j_nv",
                    step="score",
                    chunk_key="c0",
                    status="done",
                    output_path="p0",
                    row_count=0,
                    duration_ms=1,
                )
            )
            sess.commit()
        st_nv = get_predict_status(store=st)
        assert (st_nv.scored_pairs_count, st_nv.model_version) == (0, None)

        with st.get_sqlite_session() as sess:
            sess.add(ModelVersion(version="v0001", kind="em", blocking_hash="f" * 16, settings_json={}, applied=True))
            sess.add(
                Job(
                    id="j_v2",
                    kind="score_full",
                    params_json={"model_version": "v0002"},
                    status="done",
                    created_at=t0 + timedelta(seconds=20),
                )
            )
            sess.add(
                JobCheckpoint(
                    job_id="j_v2",
                    step="score",
                    chunk_key="c0",
                    status="done",
                    output_path="p0",
                    row_count=33,
                    duration_ms=1,
                )
            )
            sess.commit()
        assert get_predict_status(store=st).scored_pairs_count == 0


def _bump_cached_cluster_total(store: ProjectStore, version: str, total: int, *, applied: bool | None = None) -> None:
    with store.get_sqlite_session() as sess:
        mv = sess.get(ModelVersion, version)
        assert mv is not None
        cm = dict((mv.metrics_json or {}).get("cluster_metrics") or {})
        cm["total_clusters"] = total
        mv.metrics_json = {**(mv.metrics_json or {}), "cluster_metrics": cm}
        if applied is not None:
            mv.applied = applied
        sess.add(mv)
        sess.commit()


def test_predict_status_cluster_snapshot_version_matching(tmp_path: Path) -> None:
    """Verify _match_clusters_model_snapshot looks up non-matching versions in SQLite and matches canonical padded/unpadded versions."""
    with ProjectStore(tmp_path / "proj_snap_match") as st_cm:
        st_cm.initialize_layout("Snap Match")
        con = st_cm.get_duckdb_connection()
        con.execute(
            "CREATE TABLE clusters_v0002 (cluster_id VARCHAR, unique_id INT); INSERT INTO clusters_v0002 VALUES ('c1', 1)"
        )
        with st_cm.get_sqlite_session() as sess:
            sess.add(
                ModelVersion(
                    version="v0002",
                    kind="em",
                    blocking_hash="f" * 16,
                    settings_json={},
                    threshold_weight=0.0,
                    applied=True,
                )
            )
            sess.commit()
        assert get_predict_status(store=st_cm).clusters_count == 1
        _bump_cached_cluster_total(st_cm, "v0002", 99, applied=False)
        with st_cm.get_sqlite_session() as sess:
            sess.add(
                ModelVersion(
                    version="v0001",
                    kind="em",
                    blocking_hash="f" * 16,
                    settings_json={},
                    threshold_weight=0.0,
                    applied=True,
                )
            )
            sess.commit()
        st_mismatch = get_predict_status(store=st_cm)
        assert (st_mismatch.clusters_model_version, st_mismatch.clusters_count) == ("v0002", 99)

        con.execute(
            "DROP TABLE clusters_v0002; CREATE TABLE clusters_v0001 (cluster_id VARCHAR, unique_id INT); INSERT INTO clusters_v0001 VALUES ('c1', 1)"
        )
        with st_cm.get_sqlite_session() as sess:
            mv1, mv2 = sess.get(ModelVersion, "v0001"), sess.get(ModelVersion, "v0002")
            assert mv1 is not None
            assert mv2 is not None
            mv1.applied, mv2.applied = False, True
            sess.add_all([mv1, mv2])
            sess.commit()
        assert get_predict_status(store=st_cm).clusters_count == 1
        _bump_cached_cluster_total(st_cm, "v0001", 88)
        assert get_predict_status(store=st_cm).clusters_count == 88

    with ProjectStore(tmp_path / "proj_snap_pad") as st_pad:
        st_pad.initialize_layout("Snap Pad")
        st_pad.get_duckdb_connection().execute(
            "CREATE TABLE clusters_v0001 (cluster_id VARCHAR, unique_id INT); INSERT INTO clusters_v0001 VALUES ('c1', 1)"
        )
        with st_pad.get_sqlite_session() as sess:
            sess.add(
                ModelVersion(
                    version="v1",
                    kind="em",
                    blocking_hash="f" * 16,
                    settings_json={},
                    threshold_weight=0.0,
                    applied=True,
                )
            )
            sess.commit()
        assert get_predict_status(store=st_pad).clusters_count == 1
        _bump_cached_cluster_total(st_pad, "v1", 77)
        assert get_predict_status(store=st_pad).clusters_count == 77


def test_predict_status_empty_scored_parquet_fallback_and_cluster_metrics_default_zero(tmp_path: Path) -> None:
    """Verify 0-row scored parquet fallback and truthy cluster_metrics missing total_clusters both return 0."""
    bh = "a1b2c3d4e5f60708"
    with ProjectStore(tmp_path / "proj_zero_fallbacks") as st:
        st.initialize_layout("Zero Fallbacks")
        st.write_config({**st.read_config(), "blocking": {"rules": []}})
        scored_dir = st.project_dir / "pairs" / bh / "scored" / "v0001"
        scored_dir.mkdir(parents=True, exist_ok=True)
        con = st.get_duckdb_connection()
        con.execute(
            f"COPY (SELECT '1' AS unique_id_l, '2' AS unique_id_r, 0.0::DOUBLE AS match_weight WHERE FALSE) TO '{(scored_dir / 'part_0.parquet').as_posix()}' (FORMAT PARQUET)"
        )
        con.execute("CREATE TABLE clusters_v0001 (cluster_id VARCHAR, unique_id INT)")
        with st.get_sqlite_session() as sess:
            sess.add(
                ModelVersion(
                    version="v0001",
                    kind="em",
                    blocking_hash=bh,
                    settings_json={},
                    threshold_weight=0.0,
                    metrics_json={},
                    applied=True,
                )
            )
            sess.commit()
        status = get_predict_status(store=st)
        assert (status.scored_pairs_count, status.clusters_count) == (0, 0)

    with ProjectStore(tmp_path / "proj_canonical_id_eq") as st_id:
        st_id.initialize_layout("Canonical Eq")
        st_id.get_duckdb_connection().execute(
            "CREATE TABLE clusters_v0001 (cluster_id VARCHAR, unique_id INT); INSERT INTO clusters_v0001 VALUES ('c1', 1)"
        )
        with st_id.get_sqlite_session() as sess:
            sess.add_all(
                [
                    ModelVersion(
                        version="0001",
                        kind="em",
                        blocking_hash="f" * 16,
                        settings_json={},
                        threshold_weight=0.0,
                        applied=True,
                    ),
                    ModelVersion(
                        version="v0001",
                        kind="em",
                        blocking_hash="f" * 16,
                        settings_json={},
                        threshold_weight=0.0,
                        applied=False,
                    ),
                ]
            )
            sess.commit()
        assert get_predict_status(store=st_id).clusters_count == 1
        _bump_cached_cluster_total(st_id, "0001", 77)
        assert get_predict_status(store=st_id).clusters_count == 77


def test_preview_scored_pairs_single_duckdb_parquet_pass_and_pool_dir_guard(tmp_path: Path) -> None:
    """Verify PA3-A6-04 & PA4-A6-02: preview_scored_pairs reads count/schema from pyarrow footers and _is_pool_ready ignores .parquet directories."""
    with ProjectStore(tmp_path / "proj_single_pass") as st:
        st.initialize_layout("SinglePass")
        bh = "c" * 16
        pool_dir = st.project_dir / "pairs" / bh / "pool"
        scored_dir = st.project_dir / "pairs" / bh / "scored" / "v0001"
        (pool_dir / "partitioned_dir.parquet").mkdir(parents=True, exist_ok=True)
        (scored_dir / "bogus_dir.parquet").mkdir(parents=True, exist_ok=True)
        with st.get_sqlite_session() as s:
            s.add(ModelVersion(version="v0001", kind="em", blocking_hash=bh, settings_json={}, applied=True))
            s.commit()

        # Directory ending in .parquet must NOT set pool_ready=True
        assert get_predict_status(store=st).pool_ready is False

        pq.write_table(
            pa.table({"unique_id_l": ["1", "3"], "unique_id_r": ["2", "4"], "match_weight": [2.0, 5.0]}),
            scored_dir / "part_0.parquet",
        )
        real_con = st.get_duckdb_cursor()
        executed_sql: list[str] = []

        class _SpyCon:
            def execute(self, sql: str, params: Any = None) -> Any:
                executed_sql.append(sql)
                return real_con.execute(sql, params) if params is not None else real_con.execute(sql)

            def close(self) -> None:
                real_con.close()

        with patch.object(st, "get_duckdb_cursor", return_value=_SpyCon()):
            res = preview_scored_pairs(limit=10, offset=0, model_version="v0001", store=st)
        assert res.total == 2
        assert len(res.rows) == 2
        read_pq_queries = [q for q in executed_sql if "read_parquet" in q.lower()]
        assert len(read_pq_queries) == 1


def test_f083_predict_status_and_pairs_ignore_older_blocking_hash_artifacts(tmp_path: Path) -> None:
    """Verify F-083: switching active_blocking_hash to a new hash reports empty predict status and pairs instead of serving stale hash artifacts."""
    with ProjectStore.open_project(tmp_path / "f083_predict_api") as st:
        old_bh = "1" * 16
        new_bh = "2" * 16
        scored_dir = st.project_dir / "pairs" / old_bh / "scored" / "v0001"
        pool_dir = st.project_dir / "pairs" / old_bh / "pool"
        scored_dir.mkdir(parents=True)
        pool_dir.mkdir(parents=True)
        pq.write_table(
            pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [4.5], "match_probability": [0.95]}),
            scored_dir / "part_0.parquet",
        )
        pq.write_table(
            pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [4.5], "match_probability": [0.95]}),
            pool_dir / "review_pool_v0001.parquet",
        )
        with st.uow() as s:
            s.add(ModelVersion(version="v0001", kind="em", blocking_hash=old_bh, settings_json={}, applied=True))

        st.write_config({**st.read_config(), "active_blocking_hash": old_bh, "active_model_version": "v0001"})
        st_old = get_predict_status(store=st)
        assert (st_old.pool_ready, st_old.full_ready, st_old.scored_pairs_count) == (True, True, 1)
        assert preview_scored_pairs(limit=10, offset=0, model_version="v0001", store=st).total == 1

        st.write_config({**st.read_config(), "active_blocking_hash": new_bh, "active_model_version": "v0001"})
        st_new = get_predict_status(store=st)
        assert (st_new.pool_ready, st_new.full_ready, st_new.scored_pairs_count) == (False, False, 0)
        res_new = preview_scored_pairs(limit=10, offset=0, model_version="v0001", store=st)
        assert (res_new.total, res_new.rows) == (0, [])


def test_submit_clustering_ltt_threshold_preset_overrides_auto_threshold(temp_project_store: ProjectStore) -> None:
    """Verify submit_clustering resolves certified LTT presets and disables auto_threshold."""
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "ltt": {"certified": True, "enabled": True, "tau_hi": 0.8, "tau_lo": 0.2}}
    )
    req = ClusterRequest(threshold=0.5, auto_threshold=True, threshold_preset="ltt_auto_accept")
    with patch("fused_engine.api.routers.predict.job_manager.submit_job", return_value="job_ltt") as mock_job:
        res = submit_clustering(req, store=temp_project_store)
    assert res.job_id == "job_ltt"
    params = mock_job.call_args.kwargs["params"]
    assert params["threshold_match_weight"] == pytest.approx(2.0)
    assert params["threshold"] is None
    assert params["auto_threshold"] is False


@pytest.mark.asyncio
async def test_preview_scored_pairs_beta_calibration_and_finite_opt_fallbacks(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify preview_scored_pairs default use_beta_calibration=False, live model calibration, and _finite_opt fallbacks."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l INT, unique_id_r INT, match_weight DOUBLE, match_probability DOUBLE, calibrated_probability DOUBLE)"
    )
    con.execute("INSERT INTO scored_pairs VALUES (1, 2, 3.0, 0.88, 0.55), (3, 4, 1.0, 0.65, 0.44)")
    p_v1, p_v2 = (1.4, 0.7, 0.25), (0.8, 1.3, -0.2)
    with temp_project_store.get_sqlite_session() as sess:
        sess.add_all(
            [
                ModelVersion(
                    version="v0001",
                    kind="em",
                    applied=False,
                    metrics_json={"beta_calibration": {"a": p_v1[0], "b": p_v1[1], "c": p_v1[2]}},
                ),
                ModelVersion(
                    version="v0002",
                    kind="em",
                    applied=True,
                    metrics_json={"beta_calibration": {"a": p_v2[0], "b": p_v2[1], "c": p_v2[2]}},
                ),
                ModelVersion(version="v0003", kind="em", applied=False, metrics_json={}),
            ]
        )
        sess.commit()

    # Default use_beta_calibration=False returns None even when active model has beta_calibration
    res_default = preview_scored_pairs(store=temp_project_store)
    assert [r.calibrated_probability for r in res_default.rows] == [None, None]
    r_http_def = await client.get("/api/v1/predict/pairs")
    assert r_http_def.status_code == 200
    assert [r["calibrated_probability"] for r in r_http_def.json()["rows"]] == [None, None]

    # Active model calibration via HTTP query param
    r_http_cal = await client.get("/api/v1/predict/pairs?use_beta_calibration=true")
    assert r_http_cal.status_code == 200
    exp_v2 = list(apply_beta_calibration([0.88, 0.65], *p_v2))
    assert [r["calibrated_probability"] for r in r_http_cal.json()["rows"]] == pytest.approx(exp_v2)

    # Explicit non-active model_version selects v0001 params; v0003 without params returns [None, None]
    res_v1 = preview_scored_pairs(model_version="v0001", use_beta_calibration=True, store=temp_project_store)
    assert [r.calibrated_probability for r in res_v1.rows] == pytest.approx(
        list(apply_beta_calibration([0.88, 0.65], *p_v1))
    )
    res_v3 = preview_scored_pairs(model_version="v0003", use_beta_calibration=True, store=temp_project_store)
    assert [r.calibrated_probability for r in res_v3.rows] == [None, None]

    # Empty rows short-circuits without touching SQLite
    with patch.object(temp_project_store, "get_sqlite_session", side_effect=AssertionError("must not query")):
        assert compute_preview_calibrated_probs(temp_project_store, "v0002", [], use_beta_calibration=True) == []

    # Missing model falls back to row calibrated_probability sanitized via _finite_opt
    mixed_rows = [
        {"match_probability": 0.5, "calibrated_probability": v}
        for v in (0.75, 1, True, False, "0.5", None, float("nan"), float("inf"), float("-inf"))
    ]
    cal_fb = compute_preview_calibrated_probs(temp_project_store, "v9999", mixed_rows, use_beta_calibration=True)
    assert cal_fb == [0.75, 1.0, None, None, None, None, None, None, None]


def _seed_pair_scoring_project(store: ProjectStore) -> None:
    con = store.get_duckdb_connection()
    con.execute("CREATE TABLE norm_alpha (unique_id VARCHAR, surname VARCHAR)")
    con.execute("INSERT INTO norm_alpha VALUES ('1', 'Smith'), ('2', 'Jones')")
    con.execute("CREATE TABLE norm_beta (unique_id VARCHAR, surname VARCHAR)")
    con.execute("INSERT INTO norm_beta VALUES ('1', 'Smith'), ('2', 'Brown')")
    cmp = {
        "output_column_name": "surname",
        "comparison_levels": [
            {"sql_condition": '"surname_l" IS NULL OR "surname_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"surname_l" = "surname_r"', "m_probability": 0.9, "u_probability": 0.1},
            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
        ],
    }
    settings = {
        "__fuse_splink_version": "5.0.0",
        "link_type": "link_and_dedupe",
        "probability_two_random_records_match": 0.5,
        "blocking_rules_to_generate_predictions": ["l.surname = r.surname"],
        "comparisons": [cmp],
    }
    store.write_config(
        {
            **store.read_config(),
            "link_mode": "link_and_dedupe",
            "sources": [{"name": "alpha"}, {"name": "beta"}],
            "blocking": ["l.surname = r.surname"],
            "comparisons": [cmp],
        }
    )
    with store.get_sqlite_session() as sess:
        sess.add_all(
            [
                ModelVersion(
                    version="v0001",
                    kind="em",
                    applied=False,
                    settings_json=settings,
                    metrics_json={"beta_calibration": {"a": 1.2, "b": 0.9, "c": 0.1}},
                ),
                ModelVersion(version="v0002", kind="em", applied=True, settings_json=settings, metrics_json={}),
                ModelVersion(version="v0003", kind="em", applied=False, settings_json={}),
            ]
        )
        sess.commit()


def test_score_single_pair_preview_guards_and_record_lookup(temp_project_store: ProjectStore) -> None:
    """Verify holdout lock, missing/empty model, missing tables, and left/right/source lookup 404 guards."""
    req = ScorePairRequest(uid_l="1", src_l="alpha", uid_r="1", src_r="beta")

    # 1. Missing model -> 409 NO_TRAINED_MODEL
    with pytest.raises(FuseProblemError) as exc_no_mv:
        score_single_pair_preview(req, temp_project_store)
    assert (exc_no_mv.value.status_code, exc_no_mv.value.code) == (409, "NO_TRAINED_MODEL")

    # 2. Empty settings_json -> 409 NO_TRAINED_MODEL; active blind-locked holdout round -> 409 HOLDOUT_BLIND_LOCKED
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(ModelVersion(version="v_empty", kind="em", applied=True, settings_json={}))
        sess.commit()
    with pytest.raises(FuseProblemError) as exc_empty_s:
        score_single_pair_preview(req, temp_project_store)
    assert (exc_empty_s.value.status_code, exc_empty_s.value.code) == (409, "NO_TRAINED_MODEL")

    with temp_project_store.get_sqlite_session() as sess:
        sess.add(LabelSet(id="ls_ho", name="holdout", kind="holdout"))
        sess.add(
            ReviewRound(
                id="rr_ho",
                label_set_id="ls_ho",
                model_in_version="v_empty",
                status="in_progress",
                record_ids_json=["1", "2"],
            )
        )
        sess.commit()
    with pytest.raises(FuseProblemError) as exc_ho:
        score_single_pair_preview(req, temp_project_store)
    assert (exc_ho.value.status_code, exc_ho.value.code) == (409, "HOLDOUT_BLIND_LOCKED")

    with temp_project_store.get_sqlite_session() as sess:
        rr = sess.get(ReviewRound, "rr_ho")
        mv = sess.get(ModelVersion, "v_empty")
        assert rr is not None
        assert mv is not None
        rr.status = "aborted"
        mv.settings_json = {"link_type": "dedupe_only"}
        sess.add_all([rr, mv])
        sess.commit()

    # 3. Valid settings but no tables -> 409 NO_INPUT_TABLES
    with pytest.raises(FuseProblemError) as exc_no_tbl:
        score_single_pair_preview(req, temp_project_store)
    assert (exc_no_tbl.value.status_code, exc_no_tbl.value.code) == (409, "NO_INPUT_TABLES")

    # 4. Left/right/both/source missing -> 404 RECORD_NOT_FOUND with exact side detail
    _seed_pair_scoring_project(temp_project_store)
    for bad_req, must_have, must_not in (
        (ScorePairRequest(uid_l="999", src_l="alpha", uid_r="1", src_r="beta"), ("left record",), ("right record",)),
        (ScorePairRequest(uid_l="1", src_l="alpha", uid_r="999", src_r="beta"), ("right record",), ("left record",)),
        (ScorePairRequest(uid_l="998", src_l="alpha", uid_r="999", src_r="beta"), ("left record", "right record"), ()),
        (
            ScorePairRequest(uid_l="1", src_l="unknown_src", uid_r="1", src_r="beta"),
            ("left record",),
            ("right record",),
        ),
    ):
        with pytest.raises(FuseProblemError) as exc_nf:
            score_single_pair_preview(bad_req, temp_project_store)
        assert (exc_nf.value.status_code, exc_nf.value.code) == (404, "RECORD_NOT_FOUND")
        for tok in must_have:
            assert tok in exc_nf.value.detail
        for tok in must_not:
            assert tok not in exc_nf.value.detail


@pytest.mark.asyncio
async def test_score_pair_preview_scoring_calibration_sources_and_fallbacks(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify POST /predict/score-pair, source canonicalization, settings sanitization, calibration, and fallback math."""
    import tempfile

    _seed_pair_scoring_project(temp_project_store)

    # HTTP route with canonicalized mixed-case/prefixed sources and explicit calibrated model v0001
    r_cal = await client.post(
        "/api/v1/predict/score-pair",
        json={
            "uid_l": "1",
            "src_l": "  ALPHA  ",
            "uid_r": "1",
            "src_r": "norm_beta",
            "model_version": "v0001",
            "use_beta_calibration": True,
        },
    )
    assert r_cal.status_code == 200
    body = r_cal.json()
    assert (body["join_key_l"], body["join_key_r"], body["source_dataset_l"], body["source_dataset_r"]) == (
        "1",
        "1",
        "  ALPHA  ",
        "norm_beta",
    )
    assert body["match_weight"] > 0.0
    assert body["match_probability"] == pytest.approx(0.9)
    assert body["calibrated_probability"] == pytest.approx(apply_beta_calibration([0.9], 1.2, 0.9, 0.1)[0])

    # Default model v0002 (no beta_calibration) + default/whitespace source fallback + non-matching surnames (alpha:2='Jones' vs beta:2='Brown')
    res_def = score_pair_preview(
        ScorePairRequest(uid_l="2", src_l="DEFAULT", uid_r="2", src_r="beta", use_beta_calibration=True),
        store=temp_project_store,
    )
    assert res_def.match_weight < 0.0
    assert res_def.calibrated_probability is None

    # use_beta_calibration=False on v0001 suppresses calibration; verify __fuse_* stripped & on-disk temp_dir passed
    seen_calls: list[tuple[dict[str, Any], Path, list[tuple[dict[str, Any], dict[str, Any]]]]] = []

    def _spy_score(
        _con: Any, sdict: dict[str, Any], tdir: Path, pairs: list[tuple[dict[str, Any], dict[str, Any]]], **_kw: Any
    ) -> list[dict[str, Any]]:
        seen_calls.append((sdict, tdir, pairs))
        return [{"match_weight": 2.0}]

    with patch("fused_engine.api.routers.predict.pair_scoring.score_pairs_wide", side_effect=_spy_score):
        res_nocal = score_single_pair_preview(
            ScorePairRequest(uid_l="1", src_l=" ", uid_r="2", src_r="beta", model_version="v0001"), temp_project_store
        )
    assert res_nocal.match_weight == pytest.approx(2.0)
    assert res_nocal.match_probability == pytest.approx(0.8)
    assert res_nocal.calibrated_probability is None
    assert "__fuse_splink_version" not in seen_calls[0][0]
    assert seen_calls[0][1] == temp_project_store.project_dir / "temp"
    assert seen_calls[0][2][0][1]["surname"] == "Brown"

    # Error path (422 PAIR_SCORING_FAILED) and empty/non-finite scored_list fallbacks
    with (
        patch("fused_engine.api.routers.predict.pair_scoring.score_pairs_wide", side_effect=RuntimeError("boom")),
        pytest.raises(FuseProblemError) as exc_fail,
    ):
        score_single_pair_preview(
            ScorePairRequest(uid_l="1", src_l="alpha", uid_r="1", src_r="beta"), temp_project_store
        )
    assert (exc_fail.value.status_code, exc_fail.value.code) == (422, "PAIR_SCORING_FAILED")

    for fake_out, exp_mw, exp_mp in (
        ([], 0.0, 0.5),
        ([{"match_weight": -2.0, "match_probability": float("nan")}], -2.0, 0.2),
        ([{"match_weight": True, "match_probability": "bad"}], 0.0, 0.5),
    ):
        with patch("fused_engine.api.routers.predict.pair_scoring.score_pairs_wide", return_value=fake_out):
            out = score_single_pair_preview(
                ScorePairRequest(uid_l="1", src_l="alpha", uid_r="1", src_r="beta"), temp_project_store
            )
            assert out.match_weight == pytest.approx(exp_mw)
            assert out.match_probability == pytest.approx(exp_mp)

    # In-memory ProjectStore routes temp_dir to tempfile.gettempdir()
    with ProjectStore(":memory:", in_memory=True) as mem_store:
        mem_store.initialize_layout("MemPairScore")
        _seed_pair_scoring_project(mem_store)
        mem_tdirs: list[Path] = []

        def _spy_mem_score(_con: Any, _sd: Any, tdir: Path, _p: Any, **_kw: Any) -> list[dict[str, Any]]:
            mem_tdirs.append(tdir)
            return [{"match_weight": 0.0, "match_probability": 0.5}]

        with patch("fused_engine.api.routers.predict.pair_scoring.score_pairs_wide", side_effect=_spy_mem_score):
            mem_res = score_single_pair_preview(
                ScorePairRequest(uid_l="1", src_l="alpha", uid_r="1", src_r="beta"), mem_store
            )
        assert mem_tdirs == [Path(tempfile.gettempdir())]
        assert (mem_res.match_weight, mem_res.match_probability) == (0.0, 0.5)


@pytest.mark.asyncio
async def test_f033_and_f034_predict_pairs_and_preflight_guard_nan_and_inf_weights(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify F-033 (GET /predict/pairs survives NaN/+Inf) and F-034 (POST /predict/preflight excludes NaN from >= threshold)."""
    import math

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_n (unique_id INT, fn VARCHAR); "
        "INSERT INTO src_n VALUES (1, 'A'), (2, 'A'), (3, 'B'), (4, 'C'), (5, 'D');"
    )
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l INT, unique_id_r INT, match_weight DOUBLE, match_probability DOUBLE, calibrated_probability DOUBLE); "
        "INSERT INTO scored_pairs VALUES "
        "(1, 2, 5.0, 0.97, 0.95), "
        "(2, 3, 'NaN'::DOUBLE, 'NaN'::DOUBLE, 'NaN'::DOUBLE), "
        "(3, 4, 'Infinity'::DOUBLE, 'Infinity'::DOUBLE, 'Infinity'::DOUBLE), "
        "(4, 5, '-Infinity'::DOUBLE, '-Infinity'::DOUBLE, '-Infinity'::DOUBLE);"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "n"}], "blocking": ["l.fn = r.fn"]}
    )

    # F-033: GET /predict/pairs must return 200 with finite weights/probabilities and finite top-ranked pair first
    r_pairs = await client.get("/api/v1/predict/pairs")
    assert r_pairs.status_code == 200
    body = r_pairs.json()
    assert body["total"] == 4
    assert len(body["rows"]) == 4
    assert body["rows"][0]["join_key_l"] == 1
    assert body["rows"][0]["join_key_r"] == 2
    assert body["rows"][0]["match_weight"] == pytest.approx(5.0)
    for row in body["rows"]:
        assert math.isfinite(row["match_weight"])
        assert math.isfinite(row["match_probability"])
        assert 0.0 <= row["match_probability"] <= 1.0
        if row["calibrated_probability"] is not None:
            assert math.isfinite(row["calibrated_probability"])

    # F-034: POST /predict/preflight must NOT count NaN/+Inf as >= threshold or merge clusters
    r_pf = await client.post("/api/v1/predict/preflight", json={"threshold_match_weight": 1.0})
    assert r_pf.status_code == 200
    pf = r_pf.json()
    assert pf["estimated_pairs"] == 1
    assert pf["estimated_clusters"] == 1
    assert pf["estimated_singletons"] == 3


def test_predict_status_clusters_snapshot_lookup_exception_falls_back_to_count(
    temp_project_store: ProjectStore,
) -> None:
    """Cover _match_clusters_model_snapshot exception fallback to DuckDB COUNT(DISTINCT cluster_id)."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE clusters_v0002 (cluster_id VARCHAR, unique_id INT); INSERT INTO clusters_v0002 VALUES ('c1', 1), ('c2', 2)"
    )
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, settings_json={}, applied=True))
        sess.commit()

    with patch("fused_engine.api.routers.predict.lookup_model_version", side_effect=RuntimeError("db lookup failed")):
        st = get_predict_status(store=temp_project_store)
    assert (st.clusters_model_version, st.clusters_count) == ("v0002", 2)


def test_predict_preflight_disk_usage_shapes_and_partial_source_cols(tmp_path: Path) -> None:
    """Verify _disk_free_bytes tuple/attr/fallback path shapes, single-sided source_dataset_l, and preflight metadata fields."""
    from types import SimpleNamespace

    with ProjectStore(tmp_path / "proj_du") as store:
        store.initialize_layout("DiskUsage")
        con = store.get_duckdb_connection()
        con.execute("CREATE TABLE src_s (unique_id INT, fn VARCHAR); INSERT INTO src_s VALUES (1, 'A')")
        con.execute(
            "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l INT, unique_id_r INT, match_weight DOUBLE);"
            "INSERT INTO scored_pairs VALUES ('s', 1, 2, 5.0)"
        )
        store.write_config({**store.read_config(), "sources": [{"name": "s"}], "blocking": ["l.fn = r.fn"]})

        seen_paths: list[Path] = []

        def _fake_du_obj(p: Path) -> object:
            seen_paths.append(p)
            if not p.exists():
                raise FileNotFoundError(p)
            return SimpleNamespace(free=123_456)

        def _path_exists(self: Path) -> bool:
            return self != store.project_dir

        with (
            patch("fused_engine.api.routers.predict.shutil.disk_usage", side_effect=_fake_du_obj),
            patch.object(Path, "exists", autospec=True, side_effect=_path_exists),
        ):
            r_missing_dir = predict_preflight(PreflightRequest(threshold_match_weight=1.0), store=store)
        assert seen_paths == [Path.cwd()]
        assert r_missing_dir.disk_available_bytes == 123_456
        assert (
            r_missing_dir.estimated_pairs,
            r_missing_dir.estimated_disk_bytes,
            r_missing_dir.estimated_duration_s,
        ) == (1, 0, 0.0)
        assert r_missing_dir.warning is None

        for du_ret, expected in (
            ((1000, 400, 333_333), 333_333),
            ([1000, 400, 444_444, 99], 444_444),
            ((111, 222), 10 * 1024 * 1024 * 1024),
            (777_777, 777_777),
        ):
            with patch("fused_engine.api.routers.predict.shutil.disk_usage", return_value=du_ret):
                res = predict_preflight(PreflightRequest(threshold_match_weight=1.0), store=store)
            assert res.disk_available_bytes == expected


def test_predict_preflight_blocking_filter_exact_empty_and_self_loop(temp_project_store: ProjectStore) -> None:
    """Verify disabled/blank blocking rules guard, est_pairs==0 CTE skip, _total_input_nodes boundaries, and exact self-loops."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_e (unique_id INT, fn VARCHAR)")
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "e"}],
            "blocking": [
                {"id": "r_off", "rule_sql": "l.fn = r.fn", "enabled": False},
                {"id": "r_blank", "rule_sql": "   ", "enabled": True},
            ],
        }
    )
    with pytest.raises(FuseProblemError) as exc_blk:
        predict_preflight(PreflightRequest(), store=temp_project_store)
    assert exc_blk.value.code == "NO_BLOCKING_RULES"

    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l INT, unique_id_r INT, match_weight DOUBLE);"
        "INSERT INTO scored_pairs VALUES (1, 2, 0.5), (3, 4, 0.5)"
    )
    real_cursor = temp_project_store.get_duckdb_cursor
    executed_sql: list[str] = []

    class _SqlSpy:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
            executed_sql.append(sql)
            return self._inner.execute(sql, *args, **kwargs)

        def close(self) -> None:
            self._inner.close()

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    with patch.object(temp_project_store, "get_duckdb_cursor", side_effect=lambda: _SqlSpy(real_cursor())):
        res_zero_in = predict_preflight(PreflightRequest(threshold_match_weight=2.0), store=temp_project_store)
    assert (res_zero_in.pairs_above_threshold, res_zero_in.estimated_singletons) == (0, 4)
    assert not any("WITH RECURSIVE" in s for s in executed_sql)

    con.execute("INSERT INTO src_e VALUES (1, 'A')")
    temp_project_store.clear_table_counts("src_e")
    res_one_in = predict_preflight(PreflightRequest(threshold_match_weight=2.0), store=temp_project_store)
    assert (res_one_in.pairs_above_threshold, res_one_in.estimated_singletons) == (0, 1)

    con.execute("DELETE FROM scored_pairs; INSERT INTO scored_pairs VALUES (1, 1, 5.0)")
    res_self = predict_preflight(PreflightRequest(threshold_match_weight=1.0), store=temp_project_store)
    assert (res_self.estimated_pairs, res_self.estimated_clusters, res_self.estimated_singletons) == (1, 0, 1)


def test_predict_preflight_500k_edge_limit_and_fast_rounding(temp_project_store: ProjectStore) -> None:
    """Verify default 500,000 exact-edge limit boundary and fast-mode rounding/capping/null-endpoint branches."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_lim (unique_id INT, fn VARCHAR); INSERT INTO src_lim VALUES (1, 'A')")
    con.execute(
        "CREATE TABLE scored_pairs AS SELECT ((i % 3) + 1)::INT AS unique_id_l, ((i % 3) + 2)::INT AS unique_id_r, 5.0::DOUBLE AS match_weight FROM range(500000) t(i)"
    )
    temp_project_store.write_config({**temp_project_store.read_config(), "sources": [{"name": "lim"}]})
    real_cursor = temp_project_store.get_duckdb_cursor
    sqls: list[str] = []

    class _LimitSpy:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
            sqls.append(sql)
            return self._inner.execute(sql, *args, **kwargs)

        def close(self) -> None:
            self._inner.close()

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    with patch.object(temp_project_store, "get_duckdb_cursor", side_effect=lambda: _LimitSpy(real_cursor())):
        r_500k = predict_preflight(PreflightRequest(threshold_match_weight=1.0), store=temp_project_store)
    assert (r_500k.estimated_pairs, r_500k.estimated_clusters) == (500_000, 1)
    assert any("WITH RECURSIVE" in s for s in sqls)

    sqls.clear()
    con.execute("INSERT INTO scored_pairs VALUES (1, 2, 5.0)")
    with patch.object(temp_project_store, "get_duckdb_cursor", side_effect=lambda: _LimitSpy(real_cursor())):
        r_500k1 = predict_preflight(PreflightRequest(threshold_match_weight=1.0), store=temp_project_store)
    assert (r_500k1.estimated_pairs, r_500k1.estimated_clusters) == (500_001, 1)
    assert any("approx_count_distinct" in s for s in sqls)

    con.execute("DELETE FROM scored_pairs; INSERT INTO scored_pairs VALUES (1, 2, 5.0), (2, 3, 5.0)")
    with patch("fused_engine.api.routers.predict._PREFLIGHT_EXACT_EDGE_LIMIT", 1):
        r_cap1 = predict_preflight(PreflightRequest(threshold_match_weight=1.0), store=temp_project_store)
        assert (r_cap1.estimated_clusters, r_cap1.estimated_singletons) == (1, 0)

        con.execute("INSERT INTO src_lim VALUES (2, 'A'), (3, 'A')")
        temp_project_store.clear_table_counts("src_lim")
        r_odd3 = predict_preflight(PreflightRequest(threshold_match_weight=1.0), store=temp_project_store)
        assert (r_odd3.estimated_clusters, r_odd3.estimated_singletons) == (2, 0)

        con.execute(
            "DELETE FROM src_lim; DELETE FROM scored_pairs; INSERT INTO scored_pairs VALUES (NULL, NULL, 5.0), (NULL, NULL, 5.0)"
        )
        temp_project_store.clear_table_counts("src_lim")
        r_nulls = predict_preflight(PreflightRequest(threshold_match_weight=1.0), store=temp_project_store)
        assert (r_nulls.estimated_pairs, r_nulls.estimated_clusters, r_nulls.estimated_singletons) == (2, 0, 0)


class _EqPreflightCursor:
    def __init__(
        self,
        inner: Any,
        *,
        entered: threading.Event | None = None,
        proceed: threading.Event | None = None,
        interrupted_flag: list[bool] | None = None,
    ) -> None:
        self._inner = inner
        self._entered = entered
        self._proceed = proceed
        self._interrupted_flag = interrupted_flag

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _EqPreflightCursor)

    def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
        if "scored_pairs" in sql and self._entered is not None and self._proceed is not None:
            self._entered.set()
            self._proceed.wait(timeout=2.0)
        return self._inner.execute(sql, *args, **kwargs)

    def interrupt(self) -> None:
        if self._interrupted_flag is not None:
            self._interrupted_flag.append(True)
        if self._proceed is not None:
            self._proceed.set()

    def close(self) -> None:
        self._inner.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def test_predict_preflight_cursor_identity_vs_equality(temp_project_store: ProjectStore) -> None:
    """Verify _swap_preflight_cursor and _release_preflight_cursor use object identity (`is`) rather than equality (`==`)."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_id (unique_id INT, fn VARCHAR); INSERT INTO src_id VALUES (1, 'A')")
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); INSERT INTO scored_pairs VALUES (1, 2, 5.0)"
    )
    temp_project_store.write_config({**temp_project_store.read_config(), "sources": [{"name": "id"}]})

    e1, p1, e2, p2 = threading.Event(), threading.Event(), threading.Event(), threading.Event()
    int1, int2, int3 = list[bool](), list[bool](), list[bool]()
    real_cur = temp_project_store.get_duckdb_cursor
    cursors = iter(
        [
            _EqPreflightCursor(real_cur(), entered=e1, proceed=p1, interrupted_flag=int1),
            _EqPreflightCursor(real_cur(), entered=e2, proceed=p2, interrupted_flag=int2),
            _EqPreflightCursor(real_cur(), interrupted_flag=int3),
            _EqPreflightCursor(real_cur()),
        ]
    )

    with patch.object(temp_project_store, "get_duckdb_cursor", side_effect=lambda: next(cursors)):
        t1 = threading.Thread(
            target=lambda: predict_preflight(PreflightRequest(threshold_match_weight=1.0), store=temp_project_store)
        )
        t1.start()
        assert e1.wait(timeout=2.0)

        t2 = threading.Thread(
            target=lambda: predict_preflight(PreflightRequest(threshold_match_weight=1.0), store=temp_project_store)
        )
        t2.start()
        assert e2.wait(timeout=2.0)
        t1.join(timeout=2.0)

        # c2 must still be registered after c1 finished (release checks `is con`, not `== con`), so c3 interrupts c2
        predict_preflight(PreflightRequest(threshold_match_weight=1.0), store=temp_project_store)
        t2.join(timeout=2.0)
        # c3 released itself on exit, so c4 must not interrupt c3
        predict_preflight(PreflightRequest(threshold_match_weight=1.0), store=temp_project_store)

    assert int1 == [True]
    assert int2 == [True]
    assert int3 == []


@pytest.mark.asyncio
async def test_predict_param_bounds_pairs_null_cols_pool_dir_and_pair_lookup(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify submit_predict/pairs bounds, single-sided scored cols, 0-row parquet skip, pool subdir version gating, and source lookup."""
    with patch("fused_engine.api.routers.predict.job_manager.submit_job", return_value="j_bnd"):
        for payload in ({"model_version": "v1", "sample_fraction": 0.5}, {"model_version": "v1", "pool_size": 10}):
            assert (await client.post("/api/v1/predict", json=payload)).status_code == 202

    for query, exp_status in (
        ("limit=1", 200),
        ("limit=0", 422),
        ("limit=1000", 200),
        ("limit=1001", 422),
        ("offset=0", 200),
        ("offset=-1", 422),
        ("offset=2147483647", 400),
        ("offset=2147483648", 422),
    ):
        assert (await client.get(f"/api/v1/predict/pairs?{query}")).status_code == exp_status

    con = temp_project_store.get_duckdb_connection()
    for cols_sql, vals_sql in (
        ("unique_id_l INT, bar VARCHAR", "(1, 'x')"),
        ("foo VARCHAR, unique_id_r INT", "('x', 1)"),
    ):
        con.execute(
            f"DROP TABLE IF EXISTS scored_pairs; CREATE TABLE scored_pairs ({cols_sql}); INSERT INTO scored_pairs VALUES {vals_sql}"
        )
        res_miss = preview_scored_pairs(store=temp_project_store)
        assert (res_miss.total, res_miss.rows) == (0, [])

    with ProjectStore(tmp_path / "proj_pool_subdir") as st:
        st.initialize_layout("PoolSubdir")
        with st.get_sqlite_session() as sess:
            sess.add(ModelVersion(version="v0001", kind="em", blocking_hash="a" * 16, settings_json={}, applied=True))
            sess.commit()
        bh_dir = st.project_dir / "pairs" / ("a" * 16)
        (bh_dir / "v0002" / "pool").mkdir(parents=True, exist_ok=True)
        (bh_dir / "scored" / "v0001").mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [1.0]}),
            bh_dir / "v0002" / "pool" / "part_0.parquet",
        )
        pq.write_table(
            pa.table(
                {
                    "unique_id_l": pa.array([], type=pa.string()),
                    "unique_id_r": pa.array([], type=pa.string()),
                    "match_weight": pa.array([], type=pa.float64()),
                }
            ),
            bh_dir / "scored" / "v0001" / "empty.parquet",
        )
        with patch.object(st, "update_table_count", wraps=st.update_table_count) as spy_upd:
            st0 = get_predict_status(store=st)
            assert (st0.pool_ready, st0.scored_pairs_count) == (False, 0)
            spy_upd.assert_not_called()

        with patch.object(st, "get_duckdb_cursor", wraps=st.get_duckdb_cursor) as spy_cur:
            assert (preview_scored_pairs(model_version="v0001", store=st).total) == 0
            assert spy_cur.call_count == 1

        (bh_dir / "v0001" / "pool").mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [1.0]}),
            bh_dir / "v0001" / "pool" / "part_0.parquet",
        )
        pq.write_table(
            pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [3.0]}),
            bh_dir / "scored" / "v0001" / "one.parquet",
        )
        st1 = get_predict_status(store=st)
        assert (st1.pool_ready, st1.scored_pairs_count) == (True, 1)
        assert st.get_table_counts().get("scored_pairs") == 1


def test_score_single_pair_preview_case_and_ordering_lookup(temp_project_store: ProjectStore) -> None:
    """Verify _lookup_pair_record distinguishes exact uid/source equality from >= ordering and case mismatch."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE norm_Zeta (unique_id VARCHAR, surname VARCHAR); INSERT INTO norm_Zeta VALUES ('2', 'Zeta2'), ('1', 'Zeta1')"
    )
    con.execute(
        "CREATE TABLE norm_Alpha (unique_id VARCHAR, surname VARCHAR); INSERT INTO norm_Alpha VALUES ('2', 'Alpha2'), ('1', 'Alpha1')"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "link_and_dedupe",
            "sources": [{"name": "Zeta"}, {"name": "Alpha"}],
        }
    )
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(ModelVersion(version="v0001", kind="em", applied=True, settings_json={"link_type": "link_and_dedupe"}))
        sess.commit()

    captured_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []

    def _spy_pair(
        _con: Any, _sd: Any, _td: Any, pairs: list[tuple[dict[str, Any], dict[str, Any]]], **_kw: Any
    ) -> list[dict[str, Any]]:
        captured_pairs.extend(pairs)
        return [{"match_weight": 1.0, "match_probability": 0.6}]

    with patch("fused_engine.api.routers.predict.pair_scoring.score_pairs_wide", side_effect=_spy_pair):
        score_single_pair_preview(
            ScorePairRequest(uid_l="1", src_l="Alpha", uid_r="2", src_r="Zeta"), temp_project_store
        )

    assert len(captured_pairs) == 1
    assert captured_pairs[0][0]["surname"] == "Alpha1"
    assert captured_pairs[0][1]["surname"] == "Zeta2"
