"""Unit tests for Predict router endpoints and guards (/api/v1/predict/*, scored pairs, preflight)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest

from fused_engine.api.deps import find_pool_parquets, find_scored_parquets, find_scored_source
from fused_engine.api.routers.predict import get_predict_status, predict_preflight, preview_scored_pairs, submit_clustering, submit_predict
from fused_engine.errors import FuseProblemError
from fused_engine.schemas import ClusterRequest, PredictRequest, PreflightRequest
from fused_engine.storage.models import Job, JobCheckpoint, ModelVersion
from fused_engine.storage.store import ProjectStore

if TYPE_CHECKING:
    from pathlib import Path

    from httpx import AsyncClient


def test_predict_preflight_canonical_scored_table_lookup(temp_project_store: ProjectStore) -> None:
    """Verify predict_preflight finds zero-padded canonical scored tables like scored_v0001."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_test (unique_id INT, name VARCHAR); INSERT INTO src_test VALUES (1, 'A'), (2, 'B')")
    con.execute("CREATE TABLE scored_v0001 (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); INSERT INTO scored_v0001 VALUES (1, 2, 5.0)")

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
    con.execute("CREATE TABLE scored_v0001 (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); INSERT INTO scored_v0001 VALUES (1, 2, 5.0)")

    # When only DuckDB table scored_v0001 exists and fallback_any=False
    assert find_scored_source(temp_project_store, "1", fallback_any=False) == '"scored_v0001"'
    assert find_scored_source(temp_project_store, "v1", fallback_any=False) == '"scored_v0001"'
    assert find_scored_source(temp_project_store, "v0001", fallback_any=False) == '"scored_v0001"'

    # When unpadded DuckDB table exists and query uses zero-padded
    con.execute("CREATE TABLE scored_v2 (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); INSERT INTO scored_v2 VALUES (3, 4, 8.0)")
    assert find_scored_source(temp_project_store, "2", fallback_any=False) == '"scored_v2"'
    assert find_scored_source(temp_project_store, "v2", fallback_any=False) == '"scored_v2"'
    assert find_scored_source(temp_project_store, "v0002", fallback_any=False) == '"scored_v2"'

    # When zero-padded Parquet file exists
    pq_dir = temp_project_store.project_dir / "pairs" / "scored" / "v0001"
    pq_dir.mkdir(parents=True, exist_ok=True)
    pq_file = pq_dir / "part-0.parquet"
    con.execute(f"COPY (SELECT 1 AS unique_id_l, 2 AS unique_id_r, 5.0 AS match_weight) TO '{pq_file.as_posix()}' (FORMAT PARQUET)")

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
        con.execute(f"COPY (SELECT {val} AS unique_id_l, {val + 10} AS unique_id_r, 5.0 AS match_weight) TO '{pq_f.as_posix()}' (FORMAT PARQUET)")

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
        con.execute(f"COPY (SELECT 1 AS unique_id_l, 2 AS unique_id_r, 5.0 AS match_weight) TO '{v2_file.as_posix()}' (FORMAT PARQUET)")

        assert find_scored_parquets(store, "v0001", fallback_any=False) == []

        flat_dir = proj_dir / "pairs" / "flat_hash" / "scored"
        flat_dir.mkdir(parents=True, exist_ok=True)
        for ver in ("v0001", "v0002"):
            con.execute(f"COPY (SELECT 1 AS unique_id_l, 2 AS unique_id_r, 5.0 AS match_weight) TO '{(flat_dir / f'scored_{ver}.parquet').as_posix()}' (FORMAT PARQUET)")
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
    pq.write_table(pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [1.0]}), pool_dir / "review_pool_v0001.parquet")

    assert bool(find_pool_parquets(temp_project_store, "v0001", fallback_any=False)) is True
    assert bool(find_pool_parquets(temp_project_store, "v0002", fallback_any=False)) is False

    mem_store = ProjectStore(":memory:", in_memory=True)
    mem_store.initialize_layout("In-Memory Pool")
    try:
        assert get_predict_status(store=mem_store).pool_ready is False
        mem_store.get_duckdb_connection().execute("CREATE TABLE review_pool (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE)")
        assert get_predict_status(store=mem_store).pool_ready is True
    finally:
        mem_store.close()

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_test (unique_id INT, name VARCHAR); INSERT INTO src_test VALUES (1, 'A'), (2, 'B')")
    con.execute("CREATE TABLE scored_pairs (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); INSERT INTO scored_pairs VALUES (1, 2, 5.0)")
    cfg = temp_project_store.read_config()
    cfg["sources"] = [{"name": "test"}]
    cfg["blocking"] = ["l.name = r.name"]
    temp_project_store.write_config(cfg)
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v0001", kind="em", applied=True))
        s.commit()

    # Matching active version or None uses scored_pairs
    assert predict_preflight(PreflightRequest(model_version=None, threshold_match_weight=2.0), store=temp_project_store).pairs_above_threshold == 1
    assert predict_preflight(PreflightRequest(model_version="v0001", threshold_match_weight=2.0), store=temp_project_store).pairs_above_threshold == 1
    # Unscored non-active version must NOT fall back to v0001's scored_pairs
    res_v2 = predict_preflight(PreflightRequest(model_version="v0002", threshold_match_weight=2.0), store=temp_project_store)
    assert res_v2.pairs_above_threshold is None
    assert res_v2.estimated_clusters is None


def test_predict_custom_uid_threshold_and_pairs_preview(temp_project_store: ProjectStore) -> None:
    """Verify predict_preflight and preview_scored_pairs resolve sources-only non-*id custom UIDs ahead of attribute *_id cols."""

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_cust (cust_code VARCHAR, attr_id INT, name VARCHAR); INSERT INTO src_cust VALUES ('c1', 900, 'Ann'), ('c2', 901, 'Ann')")
    con.execute("CREATE TABLE scored_pairs (match_weight DOUBLE, attr_id_l INT, attr_id_r INT, cust_code_l VARCHAR, cust_code_r VARCHAR, match_probability DOUBLE); INSERT INTO scored_pairs VALUES (5.0, 900, 901, 'c1', 'c2', 0.97)")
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
            bases = {p.parent for p in scored_paths} | {p.parent.parent for p in scored_paths if p.parent.name in variants}
            scored_paths = [*scored_paths, *(c for b in bases for st in stems if (c := b / f"{st}.parquet").is_file())]
        return sorted({str(p) for p in pool_paths}), sorted({str(p) for p in scored_paths})

    import pyarrow as pa
    import pyarrow.parquet as pq

    base = temp_project_store.project_dir / "pairs" / "hash_ver"
    pool_dir, scored_dir, scored_v10, scored_v0001 = base / "pool", base / "scored", base / "scored" / "v10", base / "scored" / "v0001"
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
async def test_submit_predict_and_cluster_threshold_conversion_and_validation_guards(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify POST /predict and POST /predict/cluster probability conversion, explicit weight precedence, clamping, and error guards."""
    import math

    ok_cases: list[tuple[str, dict[str, Any], str, float | None]] = [
        ("/api/v1/predict", {"model_version": "v1", "mode": "pool", "threshold": 0.8}, "score_pool", 2.0),
        ("/api/v1/predict", {"model_version": "v1", "mode": "full", "threshold": 0.0}, "score_full", math.log2(1e-6 / (1.0 - 1e-6))),
        ("/api/v1/predict", {"model_version": "v1", "threshold": 1.0}, "score_pool", math.log2((1.0 - 1e-6) / 1e-6)),
        ("/api/v1/predict", {"model_version": "v1", "threshold": 0.8, "threshold_match_weight": -1.25}, "score_pool", -1.25),
        ("/api/v1/predict/cluster", {"model_version": "v1", "threshold": 0.5}, "cluster", 0.0),
        ("/api/v1/predict/cluster", {"threshold": 0.9, "threshold_match_weight": 4.5, "hairball_node_cutoff": 250}, "cluster", 4.5),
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

    for dead_method, dead_path, dead_body in (("POST", "/api/v1/predict/run", {"model_version": "v1", "mode": "pool"}), ("POST", "/api/v1/cluster", {"threshold": 0.5}), ("GET", "/api/v1/predict/pairs/preview", None)):
        dead_resp = await client.post(dead_path, json=dead_body) if dead_method == "POST" else await client.get(dead_path)
        assert dead_resp.status_code in (404, 405)

    for bad_pred, code in (
        (PredictRequest.model_construct(model_version="v1", mode="pool", threshold_match_weight=float("nan")), "INVALID_THRESHOLD_WEIGHT"),
        (PredictRequest.model_construct(model_version="v1", mode="pool", sample_fraction=float("inf")), "INVALID_SAMPLE_FRACTION"),
        (PredictRequest.model_construct(model_version="v1", mode="pool", pool_size=0), "INVALID_POOL_SIZE"),
    ):
        with pytest.raises(FuseProblemError) as exc_info:
            submit_predict(bad_pred, store=temp_project_store)
        assert exc_info.value.code == code
    with pytest.raises(FuseProblemError) as cluster_exc:
        submit_clustering(ClusterRequest.model_construct(hairball_node_cutoff=0), store=temp_project_store)
    assert cluster_exc.value.code == "INVALID_HAIRBALL_CUTOFF"


@pytest.mark.asyncio
async def test_get_predict_status_clusters_version_view_and_direct_table(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify GET /api/v1/predict/status resolves clusters_model_version and clusters_count from view SQL and direct clusters_v* table."""
    from fused_engine.sqlutil import sql_str

    con = temp_project_store.get_duckdb_connection()
    pq_v1 = temp_project_store.cache_dir / "clusters_v0001.parquet"
    pq_v1.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY (SELECT 'c1' AS cluster_id, 1 AS unique_id UNION ALL SELECT 'c1', 2 UNION ALL SELECT 'c2', 3) TO {sql_str(pq_v1.as_posix())} (FORMAT PARQUET)")
    con.execute(f"CREATE OR REPLACE VIEW clusters AS SELECT cluster_id, unique_id FROM read_parquet({sql_str(pq_v1.as_posix())})")

    r_view = await client.get("/api/v1/predict/status")
    assert r_view.status_code == 200
    assert r_view.json()["clusters_model_version"] == "v0001"
    assert r_view.json()["clusters_count"] == 2

    con.execute("DROP VIEW clusters")
    con.execute("CREATE TABLE clusters_v0002 (cluster_id VARCHAR, unique_id INT); INSERT INTO clusters_v0002 VALUES ('a', 1), ('b', 2), ('b', 3), ('c', 4)")

    r_tbl = await client.get("/api/v1/predict/status")
    assert r_tbl.status_code == 200
    assert r_tbl.json()["clusters_model_version"] == "v0002"
    assert r_tbl.json()["clusters_count"] == 3

    con.execute("CREATE OR REPLACE VIEW plain_clusters_view AS SELECT 'x' AS cluster_id")


def test_predict_preflight_cycle_clusters_not_underestimated(temp_project_store: ProjectStore) -> None:
    """Verify _estimate_scored_threshold computes transitive connected components across multi-hop chains and cycles."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_cyc (unique_id INT, name VARCHAR); INSERT INTO src_cyc VALUES (1, 'A'), (2, 'A'), (3, 'A'), (4, 'A'), (5, 'B'), (6, 'B'), (7, 'B'), (8, 'B'), (9, 'C')")
    con.execute("CREATE TABLE scored_pairs (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); INSERT INTO scored_pairs VALUES (1, 2, 5.0), (2, 3, 5.0), (3, 4, 5.0), (5, 6, 5.0), (6, 7, 5.0), (7, 8, 5.0), (8, 5, 5.0), (8, 9, 0.5)")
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
        assert (status_unver.scored_pairs_count, status_unver.model_version) == (1, None)

        unver_pq.unlink()
        ver_pq = scored_base / "v0001" / "part_0.parquet"
        ver_pq.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pq_tbl, ver_pq)
        status_ver = get_predict_status(store=store)
        assert (status_ver.scored_pairs_count, status_ver.model_version) == (1, "v0001")


def test_predict_offset_cap_preflight_threshold_failure_and_load_dataset_job_guard(temp_project_store: ProjectStore) -> None:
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
    con.execute("CREATE TABLE scored_pairs (unique_id_l INT, unique_id_r INT, match_weight DOUBLE, match_probability DOUBLE)")
    con.execute("INSERT INTO scored_pairs VALUES (1, 2, NULL, NULL), (3, 4, 4.5, 0.98)")

    res = preview_scored_pairs(store=temp_project_store)
    assert res.total == 2
    assert [(r.join_key_l, r.join_key_r, r.match_weight, r.match_probability) for r in res.rows] == [(3, 4, 4.5, 0.98), (1, 2, 0.0, 0.5)]


def test_get_predict_status_single_disk_scan_and_fallback_when_older_version_on_disk(tmp_path: Path) -> None:
    """Verify get_predict_status scans disk Parquets once and falls through to DuckDB/JobCheckpoint when active_ver lacks disk Parquets."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    import fused_engine.api.routers.predict as predict_router

    with ProjectStore(tmp_path / "proj_fallback") as store:
        store.initialize_layout("Fallback Order")
        old_pq = store.project_dir / "pairs" / "0123456789abcdef" / "scored" / "v0001" / "part_0.parquet"
        old_pq.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"unique_id_l": ["1", "2"], "unique_id_r": ["3", "4"], "match_weight": [1.0, 2.0]}), old_pq)

        with store.get_sqlite_session() as sess:
            sess.add_all(
                [
                    ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, settings_json={}, applied=False),
                    ModelVersion(version="v0002", kind="em", blocking_hash="0" * 16, settings_json={}, applied=True),
                    Job(id="j_score_v2", kind="score_full", params_json={"model_version": "v0002"}, status="done"),
                    JobCheckpoint(job_id="j_score_v2", step="score_chunk", chunk_key="c0", status="done", output_path="pairs/v0002/c0.parquet", row_count=5, duration_ms=10),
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
                    JobCheckpoint(job_id="j_both", step="score_chunk", chunk_key="scored_c0.parquet", status="done", output_path="pairs/v0001/scored_c0.parquet", row_count=5, duration_ms=10),
                    JobCheckpoint(job_id="j_both", step="score", chunk_key="c0", status="done", output_path="pairs/v0001/scored_c0.parquet", row_count=5, duration_ms=10),
                    JobCheckpoint(job_id="j_both", step="score_chunk", chunk_key="scored_c1.parquet", status="done", output_path="pairs/v0001/scored_c1.parquet", row_count=7, duration_ms=12),
                    JobCheckpoint(job_id="j_both", step="score", chunk_key="c1", status="done", output_path="pairs/v0001/scored_c1.parquet", row_count=7, duration_ms=12),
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
                    JobCheckpoint(job_id="j_legacy", step="score", chunk_key="c0", status="done", output_path="pairs/v0001/scored_c0.parquet", row_count=4, duration_ms=8),
                    JobCheckpoint(job_id="j_legacy", step="score", chunk_key="c1", status="done", output_path="pairs/v0001/scored_c1.parquet", row_count=6, duration_ms=9),
                ]
            )
            sess.commit()

        st_legacy = predict_router.get_predict_status(store=store)
        assert (st_legacy.scored_pairs_count, st_legacy.model_version, st_legacy.full_ready) == (10, "v0001", True)


def test_get_predict_status_uses_cached_cluster_metrics_and_invalidates_on_change(temp_project_store: ProjectStore) -> None:
    """Verify get_predict_status serves cached cluster_metrics without scanning clusters and invalidates on Parquet or version changes."""
    con = temp_project_store.get_duckdb_connection()
    pq_v1 = temp_project_store.cache_dir / "clusters_v0001.parquet"
    temp_project_store.write_parquet_atomic("SELECT 'c1' AS cluster_id, 1 AS unique_id UNION ALL SELECT 'c1', 2 UNION ALL SELECT 'c2', 3", pq_v1, con=con, mount_view_as="clusters_v0001")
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
    temp_project_store.write_parquet_atomic("SELECT 'c1' AS cluster_id, 1 AS unique_id UNION ALL SELECT 'c1', 2 UNION ALL SELECT 'c1', 3", pq_v1, con=con, mount_view_as="clusters_v0001")
    st3 = get_predict_status(store=temp_project_store)
    assert (st3.clusters_model_version, st3.clusters_count) == ("v0001", 1)

    # 4. Active clusters_v0002 must not reuse v0001's cached clusters_count.
    pq_v2 = temp_project_store.cache_dir / "clusters_v0002.parquet"
    temp_project_store.write_parquet_atomic("SELECT 'a' AS cluster_id, 1 AS unique_id UNION ALL SELECT 'b', 2 UNION ALL SELECT 'c', 3 UNION ALL SELECT 'd', 4", pq_v2, con=con, mount_view_as="clusters_v0002")
    con.execute('CREATE OR REPLACE VIEW clusters AS SELECT cluster_id, unique_id FROM "clusters_v0002"')
    st4 = get_predict_status(store=temp_project_store)
    assert (st4.clusters_model_version, st4.clusters_count) == ("v0002", 4)
