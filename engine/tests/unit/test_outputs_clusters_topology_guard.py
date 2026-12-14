"""Unit tests for bounded cluster-page edge queries in outputs_clusters."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import pytest
from fastapi import HTTPException

from fused_engine.api.routers import outputs_clusters as clusters_router
from fused_engine.api.routers.outputs_clusters import enrich as enrich_mod
from fused_engine.api.routers.outputs_clusters import get_cluster_detail, list_clusters
from fused_engine.api.routers.outputs_clusters import queries as queries_mod
from fused_engine.storage.models import ClusterTombstone, ModelVersion
from fused_engine.storage.store import ProjectStore

if TYPE_CHECKING:
    from httpx import AsyncClient


class _RecordingCursor:
    def __init__(self, inner: Any, calls: list[tuple[str, Any]]) -> None:
        self._inner = inner
        self._calls = calls

    def execute(self, sql: str, params: Any = None) -> Any:
        self._calls.append((sql, params))
        return self._inner.execute(sql) if params is None else self._inner.execute(sql, params)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _seed_clusters_and_pairs(store: ProjectStore) -> None:
    con = store.get_duckdb_connection()
    store.write_config({**store.read_config(), "hairball_cutoff": 500, "match_weight_threshold": 0.0})
    con.execute("CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR)")
    con.execute(
        "CREATE TABLE scored_pairs "
        "(unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE)"
    )


def test_list_clusters_bypasses_edge_fetchall_when_all_page_clusters_exceed_ktruss_edge_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Oversized clusters (edges > MAX_KTRUSS_EDGES) bypass edge fetchall() and report bounded hairball diagnostics."""
    with ProjectStore.open_project(":memory:", project_name="TopoBoundOnly", hydrate=False) as store:
        _seed_clusters_and_pairs(store)
        con = store.get_duckdb_connection()
        con.executemany("INSERT INTO clusters VALUES (?, ?)", [("c_big", f"b{i}") for i in range(4)])
        big_pairs = [(f"b{i}", f"b{j}", 5.0, 0.96) for i in range(4) for j in range(i + 1, 4)]  # 6 edges
        con.executemany("INSERT INTO scored_pairs VALUES (?, ?, ?, ?)", big_pairs)

        recorded: list[tuple[str, Any]] = []
        orig_cursor = store.get_duckdb_cursor
        monkeypatch.setattr(store, "get_duckdb_cursor", lambda: _RecordingCursor(orig_cursor(), recorded))
        monkeypatch.setattr(queries_mod, "MAX_KTRUSS_EDGES", 3)

        items = list_clusters(limit=50, store=store)
        assert len(items) == 1
        row = items[0]
        assert row.cluster_id == "c_big"
        assert row.is_oversized_hairball is False
        assert row.is_ktruss_hairball is True
        assert row.maxst_bottleneck_confidence == pytest.approx(0.0)

        count_queries = [q for q, _ in recorded if "COUNT(*)::BIGINT" in q and "GROUP BY m1.cid" in q]
        edge_fetch_queries = [q for q, _ in recorded if "WITH page_members AS" in q and "GROUP BY m1.cid" not in q]
        assert len(count_queries) == 1
        assert edge_fetch_queries == []


def test_list_clusters_fetches_only_bounded_clusters_and_skips_oversized_and_zero_edge_clusters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mixed page fetches edges exclusively for bounded non-empty clusters while excluding oversized and zero-edge ones."""
    with ProjectStore.open_project(":memory:", project_name="TopoBoundMixed", hydrate=False) as store:
        _seed_clusters_and_pairs(store)
        con = store.get_duckdb_connection()
        con.executemany(
            "INSERT INTO clusters VALUES (?, ?)",
            [
                *[("c_big", f"b{i}") for i in range(4)],
                *[("c_small", f"s{i}") for i in range(3)],
                ("c_zero", "z0"),
                ("c_zero", "z1"),
            ],
        )
        big_pairs = [(f"b{i}", f"b{j}", 5.0, 0.96) for i in range(4) for j in range(i + 1, 4)]  # 6 edges (> 3)
        small_pairs = [("s0", "s1", 4.0, 0.95), ("s1", "s2", 4.0, 0.95), ("s0", "s2", 4.0, 0.95)]  # 3 edges (<= 3)
        below_thresh = [("z0", "z1", -5.0, 0.03)]  # filtered out by threshold=0.0
        con.executemany("INSERT INTO scored_pairs VALUES (?, ?, ?, ?)", [*big_pairs, *small_pairs, *below_thresh])

        recorded: list[tuple[str, Any]] = []
        orig_cursor = store.get_duckdb_cursor
        monkeypatch.setattr(store, "get_duckdb_cursor", lambda: _RecordingCursor(orig_cursor(), recorded))
        monkeypatch.setattr(queries_mod, "MAX_KTRUSS_EDGES", 3)

        by_id = {c.cluster_id: c for c in list_clusters(limit=50, store=store)}
        assert set(by_id) == {"c_big", "c_small", "c_zero"}

        assert by_id["c_big"].is_ktruss_hairball is True
        assert by_id["c_big"].maxst_bottleneck_confidence == pytest.approx(0.0)
        assert by_id["c_small"].is_ktruss_hairball is False
        assert by_id["c_small"].maxst_bottleneck_confidence == pytest.approx(0.95)
        assert by_id["c_zero"].is_ktruss_hairball is False

        edge_fetches = [(q, p) for q, p in recorded if "WITH page_members AS" in q and "GROUP BY m1.cid" not in q]
        assert len(edge_fetches) == 1
        assert edge_fetches[0][1][0] == ["c_small"]


def test_list_clusters_edge_bound_exact_boundary_and_single_edge(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify exact MAX_KTRUSS_EDGES boundary (== fetched, +1 oversized), 1-edge fetch, and NULL match_probability fallback."""
    with ProjectStore.open_project(":memory:", project_name="TopoBoundExact", hydrate=False) as store:
        _seed_clusters_and_pairs(store)
        con = store.get_duckdb_connection()
        con.executemany(
            "INSERT INTO clusters VALUES (?, ?)",
            [
                *[("c_over", f"o{i}") for i in range(4)],
                *[("c_exact", f"e{i}") for i in range(3)],
                ("c_one", "n0"),
                ("c_one", "n1"),
                ("c_zero", "z0"),
                ("c_zero", "z1"),
            ],
        )
        # c_over: 4 edges (> 3), c_exact: 3 edges (== 3), c_one: 1 edge (NULL match_probability -> weight 0.0 -> 0.5), c_zero: 0 edges
        con.executemany(
            "INSERT INTO scored_pairs VALUES (?, ?, ?, ?)",
            [
                ("o0", "o1", 4.0, 0.9),
                ("o1", "o2", 4.0, 0.9),
                ("o2", "o3", 4.0, 0.9),
                ("o0", "o3", 4.0, 0.9),
                ("e0", "e1", 3.0, 0.8),
                ("e1", "e2", 3.0, 0.8),
                ("e0", "e2", 3.0, 0.8),
                ("n0", "n1", 0.0, None),
            ],
        )

        recorded: list[tuple[str, Any]] = []
        orig_cursor = store.get_duckdb_cursor
        monkeypatch.setattr(store, "get_duckdb_cursor", lambda: _RecordingCursor(orig_cursor(), recorded))
        monkeypatch.setattr(queries_mod, "MAX_KTRUSS_EDGES", 3)

        by_id = {c.cluster_id: c for c in list_clusters(limit=50, store=store)}
        assert set(by_id) == {"c_over", "c_exact", "c_one", "c_zero"}
        assert by_id["c_over"].is_ktruss_hairball is True
        assert by_id["c_over"].maxst_bottleneck_confidence == pytest.approx(0.0)
        assert by_id["c_exact"].is_ktruss_hairball is False
        assert by_id["c_exact"].maxst_bottleneck_confidence == pytest.approx(0.8)
        assert by_id["c_one"].is_ktruss_hairball is False
        assert by_id["c_one"].maxst_bottleneck_confidence == pytest.approx(0.5)
        assert by_id["c_zero"].is_ktruss_hairball is False
        assert by_id["c_zero"].maxst_bottleneck_confidence == pytest.approx(0.0)

        edge_fetches = [(q, p) for q, p in recorded if "WITH page_members AS" in q and "GROUP BY m1.cid" not in q]
        assert len(edge_fetches) == 1
        assert edge_fetches[0][1][0] == ["c_exact", "c_one"]


@pytest.mark.asyncio
async def test_list_clusters_min_density_mw_only_and_version_isolation(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover limit=5000, min_density 0.0 vs 0.5, mw-only edge prob, zero-before-small continue, and strict model version."""
    con = temp_project_store.get_duckdb_connection()
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "hairball_cutoff": 500, "match_weight_threshold": -1.0}
    )
    con.execute(
        "CREATE TABLE clusters_v0001 (cluster_id VARCHAR, unique_id VARCHAR); "
        "INSERT INTO clusters_v0001 VALUES "
        "('c_sparse', 'z0'), ('c_sparse', 'z1'), ('c_sparse', 'z2'), "
        "('c_dense', 'd0'), ('c_dense', 'd1'), ('c_single', 's0'); "
        "CREATE TABLE scored_v0001 (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_v0001 VALUES ('d0', 'd1', 0.0); "
        "CREATE TABLE clusters_v0002 (cluster_id VARCHAR, unique_id VARCHAR); "
        "INSERT INTO clusters_v0002 VALUES ('c_v2', 'v0'), ('c_v2', 'v1');"
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, threshold_weight=-1.0, applied=True))
        s.commit()

    assert (await client.get("/api/v1/outputs/clusters", params={"limit": 5000})).status_code == 200
    assert (await client.get("/api/v1/outputs/clusters", params={"limit": 5001})).status_code == 422

    recorded: list[tuple[str, Any]] = []
    orig_cursor = temp_project_store.get_duckdb_cursor
    monkeypatch.setattr(temp_project_store, "get_duckdb_cursor", lambda: _RecordingCursor(orig_cursor(), recorded))

    all_rows = {
        c.cluster_id: c
        for c in list_clusters(limit=500, model_version="v0001", min_density=0.0, store=temp_project_store)
    }
    assert set(all_rows) == {"c_sparse", "c_dense", "c_single"}
    assert all("WHERE density >= ?" not in q for q, _ in recorded)
    assert all_rows["c_dense"].maxst_bottleneck_confidence == pytest.approx(0.5)
    assert all_rows["c_single"].is_ktruss_hairball is False
    assert all_rows["c_single"].maxst_bottleneck_confidence == pytest.approx(1.0)

    filtered = {
        c.cluster_id: c
        for c in list_clusters(limit=500, model_version="v0001", min_density=0.5, store=temp_project_store)
    }
    assert set(filtered) == {"c_dense", "c_single"}
    assert any("WHERE density >= ?" in q for q, _ in recorded)

    v2_rows = list_clusters(limit=50, model_version="v0002", store=temp_project_store)
    assert len(v2_rows) == 1
    assert v2_rows[0].min_weight is None
    assert v2_rows[0].density == pytest.approx(1.0)


def test_list_and_detail_multisource_canon_custom_uid_and_hairball_bounds(
    temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover src_canon_map, lower_pfx, preferred_uid fallback, MAX_KTRUSS_NODES, and hb_cutoff truncation."""
    con = temp_project_store.get_duckdb_connection()
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "link_mode": "link_only",
            "hairball_node_cutoff": 3,
            "sources": [{"name": "Alpha", "alias": "a"}, {"name": "Beta"}],
        }
    )
    con.execute(
        "CREATE TABLE clusters (cluster_id VARCHAR, source_dataset VARCHAR, entity_id VARCHAR); "
        "INSERT INTO clusters VALUES "
        "('c_ms', 'A', '1'), ('c_ms', 'Beta', '2'), "
        "('c_exact', 'A', '10'), ('c_exact', 'Beta', '11'), ('c_exact', 'Beta', '12'), "
        "('c_over', 'A', '20'), ('c_over', 'A', '21'), ('c_over', 'Beta', '22'), ('c_over', 'Beta', '23'); "
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, entity_id_l VARCHAR, source_dataset_r VARCHAR, entity_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
        "INSERT INTO scored_pairs VALUES "
        "('alpha', '1', 'beta', '2', 4.0, 0.9), "
        "('alpha', '10', 'beta', '11', 4.0, 0.8), ('alpha', '10', 'beta', '12', 4.0, 0.85);"
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash="0" * 16,
                threshold_weight=0.0,
                applied=True,
                metrics_json={"hairball_node_cutoff": 3},
            )
        )
        s.commit()

    with monkeypatch.context() as mp:
        mp.setattr(queries_mod, "MAX_KTRUSS_NODES", 3)
        by_id = {c.cluster_id: c for c in list_clusters(limit=50, store=temp_project_store)}
    assert by_id["c_ms"].density == pytest.approx(1.0)
    assert by_id["c_ms"].maxst_bottleneck_confidence == pytest.approx(0.9)
    assert by_id["c_exact"].is_ktruss_hairball is False
    assert by_id["c_exact"].maxst_bottleneck_confidence == pytest.approx(0.8)
    assert by_id["c_over"].is_ktruss_hairball is True
    assert by_id["c_over"].maxst_bottleneck_confidence == pytest.approx(0.0)

    # Size=3 <= MAX_KTRUSS_NODES=10 but is_oversized_hairball=True (cutoff=2) -> hairball=True
    temp_project_store.write_config({**temp_project_store.read_config(), "hairball_node_cutoff": 2})
    with temp_project_store.get_sqlite_session() as s:
        mv = s.get(ModelVersion, "v0001")
        assert mv is not None
        mv.metrics_json = {"hairball_node_cutoff": 2}
        s.commit()

    page_hb = {c.cluster_id: c for c in list_clusters(limit=50, store=temp_project_store)}
    assert page_hb["c_exact"].is_ktruss_hairball is True

    det_ms = get_cluster_detail("c_ms", store=temp_project_store)
    assert det_ms.records_truncated is False
    assert det_ms.maxst_bottleneck_confidence == pytest.approx(0.9)

    det_exact = get_cluster_detail("c_exact", store=temp_project_store)
    assert det_exact.records_truncated is True
    assert len(det_exact.records) == 2

    with pytest.raises(HTTPException) as not_found:
        get_cluster_detail("missing_cid", store=temp_project_store)
    assert not_found.value.status_code == 404


def test_cluster_detail_truncation_edge_bounds_and_topo_helpers(
    temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover 1000/1001 edge truncation boundary, MAX_KTRUSS bounds on detail, and _detail_edge_prob/_qualify_detail_endpoint."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
        "INSERT INTO clusters SELECT 'c1000', CAST(i AS VARCHAR) FROM range(1, 47) t(i) "
        "UNION ALL SELECT 'c1001', CAST(100 + i AS VARCHAR) FROM range(1, 47) t(i) "
        "UNION ALL SELECT 'c_one', 'solo'; "
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
        "INSERT INTO scored_pairs "
        "SELECT CAST(a.i AS VARCHAR), CAST(b.i AS VARCHAR), 4.0, 0.9 FROM range(1, 47) a(i) JOIN range(1, 47) b(i) ON a.i < b.i QUALIFY ROW_NUMBER() OVER (ORDER BY a.i, b.i) <= 1000; "
        "INSERT INTO scored_pairs "
        "SELECT CAST(100 + a.i AS VARCHAR), CAST(100 + b.i AS VARCHAR), 5.0, 0.95 FROM range(1, 47) a(i) JOIN range(1, 47) b(i) ON a.i < b.i QUALIFY ROW_NUMBER() OVER (ORDER BY a.i, b.i) <= 1001; "
        "INSERT INTO scored_pairs VALUES ('101', '102', 1.0, 0.2);"
    )
    det_1000 = get_cluster_detail("c1000", store=temp_project_store)
    assert det_1000.total_edges == 1000
    assert det_1000.edges_truncated is False
    assert len(det_1000.edges) == 1000

    with monkeypatch.context() as mp:
        mp.setattr(clusters_router, "MAX_KTRUSS_NODES", 46)
        mp.setattr(clusters_router, "MAX_KTRUSS_EDGES", 1001)
        mp.setattr(queries_mod, "MAX_KTRUSS_NODES", 46)
        mp.setattr(queries_mod, "MAX_KTRUSS_EDGES", 1001)
        det_ok = get_cluster_detail("c1001", store=temp_project_store)
    assert det_ok.total_edges == 1001
    assert det_ok.edges_truncated is True
    assert det_ok.is_ktruss_hairball is False
    assert det_ok.maxst_bottleneck_confidence == pytest.approx(0.95)

    with monkeypatch.context() as mp:
        mp.setattr(clusters_router, "MAX_KTRUSS_NODES", 45)
        mp.setattr(queries_mod, "MAX_KTRUSS_NODES", 45)
        assert get_cluster_detail("c1001", store=temp_project_store).is_ktruss_hairball is True

    with monkeypatch.context() as mp:
        mp.setattr(clusters_router, "MAX_KTRUSS_EDGES", 1000)
        mp.setattr(queries_mod, "MAX_KTRUSS_EDGES", 1000)
        assert get_cluster_detail("c1001", store=temp_project_store).is_ktruss_hairball is True

    det_solo = get_cluster_detail("c_one", store=temp_project_store)
    assert (det_solo.is_ktruss_hairball, det_solo.maxst_bottleneck_confidence) == (False, 1.0)

    # Weightless scored_pairs truncated topology path + no-scored_pairs path
    con.execute("CREATE TABLE sp_nomw AS SELECT unique_id_l, unique_id_r FROM scored_pairs")
    con.execute("DROP TABLE scored_pairs; ALTER TABLE sp_nomw RENAME TO scored_pairs")
    with monkeypatch.context() as mp:
        mp.setattr(clusters_router, "MAX_KTRUSS_NODES", 46)
        mp.setattr(clusters_router, "MAX_KTRUSS_EDGES", 1001)
        mp.setattr(queries_mod, "MAX_KTRUSS_NODES", 46)
        mp.setattr(queries_mod, "MAX_KTRUSS_EDGES", 1001)
        assert get_cluster_detail("c1001", store=temp_project_store).maxst_bottleneck_confidence == pytest.approx(1.0)
    con.execute("DROP TABLE scored_pairs")
    assert get_cluster_detail("c1000", store=temp_project_store).edges == []


def test_cluster_detail_prob_and_endpoint_helpers() -> None:
    """Cover _detail_edge_prob clamping, _qualify_detail_endpoint, and _compute_detail_topology edge guards."""
    assert queries_mod._detail_edge_prob({"match_probability": 1.5}) == pytest.approx(1.0)
    assert queries_mod._detail_edge_prob({"match_probability": -0.5}) == pytest.approx(0.0)
    assert queries_mod._detail_edge_prob({"match_probability": 0.2}) == pytest.approx(0.2)
    assert queries_mod._detail_edge_prob({"match_weight": -100.0}) == pytest.approx(2.0**-60.0, rel=1e-9)
    assert queries_mod._detail_edge_prob({}) == pytest.approx(0.0)

    cmap = {"srca": "Alpha"}
    assert (
        queries_mod._qualify_detail_endpoint(
            {"uid_l": "", "join_key_l": "SrcA:urn:1"}, "l", uid_col="uid_l", src_canon_map=cmap
        )
        == "alpha:urn:1"
    )
    assert queries_mod._qualify_detail_endpoint({"join_key_r": "2"}, "r", src_canon_map=cmap) == "2"
    assert queries_mod._qualify_detail_endpoint({}, "l") == ""

    assert queries_mod._compute_detail_topology(0, 0, []) == (False, 1.0)
    assert queries_mod._compute_detail_topology(1, 0, []) == (False, 1.0)
    assert queries_mod._compute_detail_topology(2, 1, [], topo_edges=[]) == (False, None)
    assert queries_mod._compute_detail_topology(2, 1, [{"unique_id_l": "1", "unique_id_r": ""}]) == (False, 0.0)


@pytest.mark.asyncio
async def test_tombstones_filters_bounds_and_drift_telemetry(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Cover GET /outputs/tombstones filters, pagination bounds, NULL new_cluster_id, and drift telemetry filtering."""
    empty_resp = await client.get("/api/v1/outputs/tombstones")
    assert empty_resp.status_code == 200
    assert empty_resp.json() == {"items": [], "total": 0, "drift_telemetry": None}

    fixed_ts = datetime(2025, 2, 3, 4, 5, 6, tzinfo=UTC)
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash="0" * 16,
                applied=True,
                metrics_json={"drift_telemetry": {"steps": 4, "e_value": 2.5, "alarmed": True, "theta": [1.0, 2.0]}},
            )
        )
        s.add_all(
            [
                ClusterTombstone(
                    old_cluster_id="c1", new_cluster_id="c2", event_type="merge", batch_id="b1", created_at=fixed_ts
                ),
                ClusterTombstone(
                    old_cluster_id="c2", new_cluster_id="c3", event_type="split", batch_id="b2", created_at=fixed_ts
                ),
                ClusterTombstone(
                    old_cluster_id="c4", new_cluster_id=None, event_type="retire", batch_id="b1", created_at=fixed_ts
                ),
            ]
        )
        s.commit()

    r_all = await client.get("/api/v1/outputs/tombstones")
    assert r_all.status_code == 200
    body = r_all.json()
    assert body["total"] == 3
    assert [it["old_cluster_id"] for it in body["items"]] == ["c4", "c2", "c1"]
    assert body["items"][0]["new_cluster_id"] is None
    assert body["items"][2]["new_cluster_id"] == "c2"
    assert body["items"][0]["created_at"] == fixed_ts.isoformat()
    assert body["drift_telemetry"]["steps"] == 4
    assert body["drift_telemetry"]["alarmed"] is True

    r_filt = await client.get(
        "/api/v1/outputs/tombstones", params={"batch_id": "b1", "event_type": "retire", "old_cluster_id": "c4"}
    )
    assert r_filt.status_code == 200
    assert r_filt.json()["total"] == 1
    assert r_filt.json()["items"][0]["event_type"] == "retire"

    assert (await client.get("/api/v1/outputs/tombstones", params={"limit": 1, "offset": 0})).status_code == 200
    assert (
        await client.get("/api/v1/outputs/tombstones", params={"limit": 2000, "offset": 1_000_000})
    ).status_code == 200
    assert (await client.get("/api/v1/outputs/tombstones", params={"limit": 0})).status_code == 422
    assert (await client.get("/api/v1/outputs/tombstones", params={"limit": 2001})).status_code == 422
    assert (await client.get("/api/v1/outputs/tombstones", params={"offset": -1})).status_code == 422
    assert (await client.get("/api/v1/outputs/tombstones", params={"offset": 1_000_001})).status_code == 422


def test_enrich_cluster_records_branches_and_shadowed_norm(temp_project_store: ProjectStore) -> None:
    """Cover enrich.py UID splitting, table resolution, norm_/src_ shadowing, skip_internal_cols, and source resolution."""
    assert enrich_mod._split_cluster_rec_uid("src_a:1", "a", is_multisource=True, src_canon_map={"a": "Alpha"}) == (
        "Alpha",
        "1",
    )
    assert enrich_mod._split_cluster_rec_uid("urn:1", "a", is_multisource=True, src_canon_map={"a": "Alpha"}) == (
        "Alpha",
        "urn:1",
    )
    assert enrich_mod._split_cluster_rec_uid("Alpha:9", None, is_multisource=True, src_canon_map={"a": "Alpha"}) == (
        "alpha",
        "9",
    )
    assert enrich_mod._split_cluster_rec_uid("urn:9", None, is_multisource=True, src_canon_map={"a": "Alpha"}) == (
        "",
        "urn:9",
    )
    assert enrich_mod._split_cluster_rec_uid("x:9", None, is_multisource=True, src_canon_map={}) == ("x", "9")

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE custom_tbl (unique_id VARCHAR, raw_city VARCHAR, __row BIGINT); "
        "INSERT INTO custom_tbl VALUES ('1', 'Boston', 99); "
        "CREATE TABLE src_alpha (unique_id VARCHAR, raw_note VARCHAR, __row BIGINT); "
        "INSERT INTO src_alpha VALUES ('1', 'raw1', 10), ('2', 'only_raw', 11); "
        "CREATE TABLE norm_alpha (unique_id VARCHAR, clean_name VARCHAR); "
        "INSERT INTO norm_alpha VALUES ('1', 'Ada');"
    )
    cfg: dict[str, Any] = {
        "link_mode": "link_only",
        "sources": ["ignore_me", {"name": "alpha"}, {"name": "custom_src", "table": "custom_tbl"}],
    }
    temp_project_store.write_config(cfg)

    tbls = enrich_mod._resolve_enrich_tables(con, cfg, cfg["sources"])
    assert tbls["alpha"] == "norm_alpha"
    assert tbls["custom_src"] == "custom_tbl"
    assert "custom_tbl" not in tbls

    assert enrich_mod._enrich_cluster_records(con, temp_project_store, []) == []
    wide = [{"cluster_id": "c1", "unique_id": "1", "a": 1, "b": 2}]
    assert enrich_mod._enrich_cluster_records(con, temp_project_store, wide) == wide
    nulls = [{"cluster_id": "c1", "unique_id": None}]
    assert enrich_mod._enrich_cluster_records(con, temp_project_store, nulls) == nulls
    unmatched = [{"cluster_id": "c1", "unique_id": "missing_99"}]
    assert enrich_mod._enrich_cluster_records(con, temp_project_store, unmatched) == unmatched

    enriched = enrich_mod._enrich_cluster_records(
        con,
        temp_project_store,
        [
            {"cluster_id": "c1", "unique_id": "alpha:1", "source_dataset": "ALPHA"},
            {"cluster_id": "c1", "unique_id": "alpha:2"},
            {"cluster_id": "c1", "unique_id": "custom_src:1"},
        ],
    )
    assert enriched[0]["clean_name"] == "Ada"
    assert "__row" not in enriched[0]
    assert enriched[1]["raw_note"] == "only_raw"
    assert enriched[1]["source_dataset"] == "alpha"
    assert enriched[2]["raw_city"] == "Boston"
    assert "__row" not in enriched[2]

    # Single-table fallback in _resolve_enriched_source
    assert enrich_mod._resolve_enriched_source("", {"name": "Solo"}, "1", "1", {"only": "norm_only"}, {}, {}) == "only"
    assert (
        enrich_mod._resolve_enriched_source(
            "", {"name": "Amb", "source_dataset": "Beta"}, "1", "1", {"a": "src_a", "b": "src_b"}, {}, {"beta": "Beta"}
        )
        == "Beta"
    )
    assert enrich_mod._resolve_enriched_source("", None, "1", "1", {"only": "norm_only"}, {}, {}) == ""


@pytest.mark.asyncio
async def test_outputs_clusters_remaining_guards(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover get_cluster_detail tbl=None/500, mp-only page confidence, non-mapping drift_telemetry, and raw_t pop."""
    with pytest.raises(HTTPException) as no_tbl_exc:
        get_cluster_detail("c1", store=temp_project_store)
    assert no_tbl_exc.value.status_code == 404

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
        "INSERT INTO clusters VALUES ('c_mp', '1'), ('c_mp', '2'); "
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_probability DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('1', '2', 0.88);"
    )
    page_rows = [{"cluster_id": "c_mp", "size": 2, "is_oversized_hairball": False}]
    queries_mod._enrich_page_cluster_topology(
        con,
        page_rows,
        '"clusters"',
        "CAST(c.unique_id AS VARCHAR)",
        (
            ["unique_id_l", "unique_id_r", "match_probability"],
            '"scored_pairs"',
            'CAST(s."unique_id_l" AS VARCHAR)',
            'CAST(s."unique_id_r" AS VARCHAR)',
        ),
        0.0,
    )
    assert page_rows[0]["maxst_bottleneck_confidence"] == pytest.approx(0.88)

    with monkeypatch.context() as mp:
        mp.setattr(
            clusters_router,
            "resolve_clusters_uid_col",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("uid_boom")),
        )
        with pytest.raises(HTTPException) as err_exc:
            get_cluster_detail("c_mp", store=temp_project_store)
        assert err_exc.value.status_code == 500

    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash="0" * 16,
                applied=True,
                metrics_json={"drift_telemetry": "not_a_mapping"},
            )
        )
        s.commit()
    resp_ts = await client.get("/api/v1/outputs/tombstones")
    assert resp_ts.status_code == 200
    assert resp_ts.json()["drift_telemetry"] is None

    con.execute("CREATE TABLE custom_raw (unique_id VARCHAR);")
    with monkeypatch.context() as mp:
        mp.setattr(enrich_mod, "resolve_input_tables", lambda *_a, **_kw: {"custom_raw": "custom_raw"})
        tbls = enrich_mod._resolve_enrich_tables(con, {}, [{"name": "aliased", "table": "custom_raw"}])
    assert tbls == {"aliased": "custom_raw"}
