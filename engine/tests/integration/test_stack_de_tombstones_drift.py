"""Integration tests for Stack D (k-Truss/Fiedler/MaxST) & Stack E (Hungarian IDs, Tombstones & Drift)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from fastapi.testclient import TestClient

from fused_engine.api.deps import set_active_store
from fused_engine.app import create_app
from fused_engine.cluster.correlation import cluster_correlation_leiden
from fused_engine.cluster.incremental import match_incremental_subgraph
from fused_engine.cluster.metrics import compute_cluster_graph_metrics
from fused_engine.cluster.persist import persist_clusters
from fused_engine.storage.models import ModelVersion
from fused_engine.storage.store import ProjectStore

if TYPE_CHECKING:
    from pathlib import Path


_TOKEN = "pytest-stack-de-token"


def _auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {_TOKEN}"}


def _seed_base_project(tmp_path: Path) -> ProjectStore:
    store = ProjectStore(tmp_path / "stack_de_proj")
    store.initialize_layout("StackDEProj")
    with store.uow() as sess:
        sess.add(ModelVersion(version="v0001", kind="em", applied=True, threshold_weight=0.0, metrics_json={}))
    con = store.get_duckdb_cursor()
    try:
        # c_big (5 records), c_small (2 records), c_hb (bowtie K4+K4 with weak bridge), c_clean (K4 clique)
        rows = [
            *[(f"r{i}", "c_big") for i in range(1, 6)],
            ("r6", "c_small"),
            ("r7", "c_small"),
            *[(f"h{i}", "c_hb") for i in range(8)],
            *[(f"k{i}", "c_clean") for i in range(4)],
        ]
        con.execute("CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR)")
        con.executemany("INSERT INTO clusters (unique_id, cluster_id) VALUES (?, ?)", rows)
        con.execute("CREATE TABLE src_main (unique_id VARCHAR, name VARCHAR)")
        con.executemany("INSERT INTO src_main VALUES (?, ?)", [(u, f"Entity {u}") for u, _ in rows])

        edges: list[tuple[str, str, float, float]] = []
        # c_big internal edges (r1..r4 form K4; r5 connected only to r4)
        for i in range(1, 5):
            for j in range(i + 1, 5):
                edges.append((f"r{i}", f"r{j}", 6.0, 0.98))
        edges.append(("r4", "r5", 4.0, 0.94))
        edges.append(("r6", "r7", 5.0, 0.97))
        # c_hb bowtie: K4(h0..h3) + K4(h4..h7) + weak bridge (h0, h4)
        for base in (0, 4):
            for i in range(base, base + 4):
                for j in range(i + 1, base + 4):
                    edges.append((f"h{i}", f"h{j}", 5.0, 0.95))
        edges.append(("h0", "h4", 0.1, 0.42))
        # c_clean: K4(k0..k3)
        for i in range(4):
            for j in range(i + 1, 4):
                edges.append((f"k{i}", f"k{j}", 5.0, 0.95))

        con.execute(
            "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE)"
        )
        con.executemany("INSERT INTO scored_pairs VALUES (?, ?, ?, ?)", edges)
        metrics = compute_cluster_graph_metrics(
            con, "clusters", scored_table="scored_pairs", threshold_match_weight=0.0
        )
        persist_clusters(store, "v0001", clusters_table="clusters", metrics=metrics, con=con, threshold_weight=0.0)
    finally:
        con.close()
    return store


def test_stack_d_cluster_endpoints_and_metrics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FUSED_TOKEN", _TOKEN)
    store = _seed_base_project(tmp_path)
    set_active_store(store)
    try:
        client = TestClient(create_app(), base_url="http://127.0.0.1")
        r_list = client.get("/api/v1/outputs/clusters", headers=_auth_headers())
        assert r_list.status_code == 200
        by_id = {item["cluster_id"]: item for item in r_list.json()}
        assert by_id["c_hb"]["is_ktruss_hairball"] is True
        assert by_id["c_hb"]["maxst_bottleneck_confidence"] == pytest.approx(0.42, abs=1e-3)
        assert by_id["c_clean"]["is_ktruss_hairball"] is False
        assert by_id["c_clean"]["maxst_bottleneck_confidence"] == pytest.approx(0.95, abs=1e-3)

        r_detail = client.get("/api/v1/outputs/clusters/c_hb", headers=_auth_headers())
        assert r_detail.status_code == 200
        detail = r_detail.json()
        assert detail["is_ktruss_hairball"] is True
        assert detail["maxst_bottleneck_confidence"] == pytest.approx(0.42, abs=1e-3)

        r_cm = client.get("/api/v1/dashboard/cluster-metrics", headers=_auth_headers())
        assert r_cm.status_code == 200
        cm = r_cm.json()
        assert cm["ktruss_hairball_count"] >= 1
        assert cm["min_maxst_confidence"] == pytest.approx(0.42, abs=1e-3)
        susp_by_id = {s["cluster_id"]: s for s in cm["suspicious_clusters"]}
        assert susp_by_id["c_hb"]["is_ktruss_hairball"] is True
        assert susp_by_id["c_hb"]["maxst_bottleneck_confidence"] == pytest.approx(0.42, abs=1e-3)
    finally:
        set_active_store(None)
        store.close()


def test_stack_e_multibatch_hungarian_tombstones_and_drift_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FUSED_TOKEN", _TOKEN)
    store = _seed_base_project(tmp_path)
    set_active_store(store)
    try:
        client = TestClient(create_app(), base_url="http://127.0.0.1")
        con = store.get_duckdb_cursor()
        try:
            # Batch 1: force_rescore r5 with no qualifying link -> detaches from c_big (split tombstone).
            # r1..r4 must retain cluster_id "c_big" (Hungarian max-overlap stability).
            res1 = match_incremental_subgraph(
                con,
                store,
                [{"unique_id": "r5", "candidate_links": []}],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=0.0,
                model_version="v0001",
                persist=True,
                job_id="batch_split_01",
                force_rescore=True,
            )
            cmap1 = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
            assert cmap1["r1"] == cmap1["r2"] == cmap1["r3"] == cmap1["r4"] == "c_big"
            assert cmap1["r5"] != "c_big"
            assert any(
                t["event_type"] == "split" and t["old_cluster_id"] == "c_big" for t in res1.get("tombstones", [])
            )

            # Batch 2: bridge record links c_big and c_small + scored overlay edges -> drift telemetry + merge tombstone!
            con.execute(
                "CREATE TABLE _fused_inc_edges_overlay AS "
                "SELECT 'delta' AS source_dataset_l, 'r_bridge' AS unique_id_l, 'r_bridge' AS qual_uid_l, 'main' AS source_dataset_r, 'r1' AS unique_id_r, 'r1' AS qual_uid_r, 5.5::DOUBLE AS match_weight, 0.97::DOUBLE AS match_probability "
                "UNION ALL SELECT 'delta', 'r_bridge', 'r_bridge', 'main', 'r6', 'r6', 4.5::DOUBLE, 0.95::DOUBLE "
                "UNION ALL SELECT 'delta', 'r_bridge', 'r_bridge', 'main', 'r2', 'r2', 2.0::DOUBLE, 0.80::DOUBLE "
                "UNION ALL SELECT 'delta', 'r_bridge', 'r_bridge', 'main', 'r7', 'r7', 1.5::DOUBLE, 0.74::DOUBLE"
            )
            res2 = match_incremental_subgraph(
                con,
                store,
                [
                    {
                        "unique_id": "r_bridge",
                        "candidate_links": [
                            {"target_uid": "r1", "match_weight": 5.5},
                            {"target_uid": "r6", "match_weight": 4.5},
                        ],
                    }
                ],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=0.0,
                model_version="v0001",
                persist=True,
                job_id=None,
            )
            assert len(res2["bridges_queued"]) == 1
        finally:
            con.close()

        r_br = client.get("/api/v1/outputs/bridges", headers=_auth_headers())
        assert r_br.status_code == 200
        bridges = r_br.json()
        assert len(bridges) == 1
        br_id = bridges[0]["id"]

        r_res = client.post(
            f"/api/v1/outputs/bridges/{br_id}/resolve",
            json={"action": "merge", "target_cluster_id": "c_big"},
            headers=_auth_headers(),
        )
        assert r_res.status_code == 200

        r_tomb = client.get("/api/v1/outputs/tombstones", headers=_auth_headers())
        assert r_tomb.status_code == 200
        payload = r_tomb.json()
        assert payload["total"] >= 2
        events = {(it["old_cluster_id"], it["new_cluster_id"], it["event_type"]) for it in payload["items"]}
        assert ("c_small", "c_big", "merge") in events
        assert any(old == "c_big" and evt == "split" for old, _, evt in events)

        r_splits = client.get(
            "/api/v1/outputs/tombstones",
            params={"event_type": "split", "old_cluster_id": "c_big"},
            headers=_auth_headers(),
        )
        assert r_splits.status_code == 200
        assert r_splits.json()["total"] >= 1
        assert all(it["event_type"] == "split" for it in r_splits.json()["items"])

        drift = payload["drift_telemetry"]
        assert drift is not None
        assert drift["steps"] >= 1
        assert drift["wealth"] > 0.0
        assert isinstance(drift["online_em_accepted"], bool)
    finally:
        set_active_store(None)
        store.close()


def test_incremental_correlation_clustering_parity(tmp_path: Path) -> None:
    """Verify incremental _recluster_induced_subgraph runs Leiden CPM correlation clustering when configured."""
    with ProjectStore(tmp_path / "corr_inc") as store:
        store.initialize_layout("CorrInc")
        store.write_config(
            {"name": "CorrInc", "link_mode": "dedupe", "clustering_method": "correlation_clustering", "seed": 42}
        )
        con = store.get_duckdb_cursor()
        try:
            # Clique A: a1, a2, a3, a4 (strong +5.0 edges). Clique B: b1, b2, b3, b4 (strong +5.0 edges).
            # Strong negative cross-edges (-4.0) between A and B, plus one weak positive bridge (a1, b1, +0.2).
            base_nodes = ["a1", "a2", "a3", "a4", "b1", "b2", "b3"]
            con.execute("CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR)")
            con.executemany(
                "INSERT INTO clusters VALUES (?, ?)",
                [("cA", n) for n in base_nodes[:4]] + [("cB", n) for n in base_nodes[4:]],
            )
            scored_edges: list[tuple[str, str, float, float]] = []
            for i in range(4):
                for j in range(i + 1, 4):
                    scored_edges.append((f"a{i + 1}", f"a{j + 1}", 5.0, 0.97))
            for i in range(3):
                for j in range(i + 1, 3):
                    scored_edges.append((f"b{i + 1}", f"b{j + 1}", 5.0, 0.97))
            # Negative repulsion edges between A and B
            for a in ("a1", "a2", "a3", "a4"):
                for b in ("b1", "b2", "b3"):
                    if (a, b) != ("a1", "b1"):
                        scored_edges.append((a, b, -4.0, 0.05))
            con.execute(
                "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE)"
            )
            con.executemany("INSERT INTO scored_pairs VALUES (?, ?, ?, ?)", scored_edges)

            # Incoming b4 connects strongly to b1,b2,b3 (+5.0) and also has a weak bridge edge to a1 (+0.2)
            # Wait: a single record linking cA and cB directly would be queued as a bridge unless b4 links to b1..b3 and b1 has a weak edge to a1!
            # Instead, attach b4 to cB while cA and cB have a weak positive edge in scored_pairs (single touched cluster test):
            # Add a new record a5 connecting strongly to a1..a4 (+5.0) and a weak spurious link (+0.1) to a6 while negative edges repel a6.
            con.execute(
                "INSERT INTO scored_pairs VALUES ('a1', 'a6', 0.1, 0.52), ('a2', 'a6', -4.0, 0.05), ('a3', 'a6', -4.0, 0.05), ('a4', 'a6', -4.0, 0.05)"
            )
            new_batch: list[dict[str, Any]] = [
                {
                    "unique_id": "a5",
                    "candidate_links": [
                        {"target_uid": "a1", "match_weight": 5.0},
                        {"target_uid": "a2", "match_weight": 5.0},
                        {"target_uid": "a3", "match_weight": 5.0},
                        {"target_uid": "a4", "match_weight": 5.0},
                    ],
                },
                {
                    "unique_id": "a6",
                    "candidate_links": [
                        {"target_uid": "a1", "match_weight": 0.1},
                        {"target_uid": "a2", "match_weight": -4.0},
                        {"target_uid": "a3", "match_weight": -4.0},
                        {"target_uid": "a4", "match_weight": -4.0},
                    ],
                },
            ]
            match_incremental_subgraph(
                con,
                store,
                new_batch,
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=0.0,
                model_version="v0001",
                persist=True,
                job_id="batch_corr_01",
            )
            inc_map = dict(
                con.execute("SELECT unique_id, cluster_id FROM clusters WHERE unique_id LIKE 'a%'").fetchall()
            )

            # Compare against batch cluster_correlation_leiden on the exact same A-subgraph
            con.execute("CREATE TEMP TABLE _all_a_nodes AS SELECT UNNEST(['a1','a2','a3','a4','a5','a6']) AS unique_id")
            con.execute(
                "CREATE TEMP TABLE _all_a_edges AS SELECT unique_id_l, unique_id_r, match_weight FROM scored_pairs WHERE unique_id_l LIKE 'a%' AND unique_id_r LIKE 'a%' "
                "UNION ALL VALUES ('a5','a1',5.0),('a5','a2',5.0),('a5','a3',5.0),('a5','a4',5.0)"
            )
            cluster_correlation_leiden(
                con, "_all_a_nodes", "_all_a_edges", output_table="_batch_a_out", threshold_match_weight=0.0, seed=42
            )
            batch_map = dict(con.execute("SELECT unique_id, cluster_id FROM _batch_a_out").fetchall())

            # Both incremental and batch Leiden CPM keep a1..a5 together and separate repelled a6!
            assert inc_map["a5"] == inc_map["a1"] == inc_map["a2"] == inc_map["a3"] == inc_map["a4"] == "cA"
            assert inc_map["a6"] != inc_map["a1"]
            assert batch_map["a5"] == batch_map["a1"]
            assert batch_map["a6"] != batch_map["a1"]
        finally:
            con.close()


def test_multisource_detail_topology_same_id_and_nan_edge_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Multi-source pairs sharing numeric IDs must not collapse to self-loops, and NaN weights must return 0.0 confidence."""
    monkeypatch.setenv("FUSED_TOKEN", _TOKEN)
    with ProjectStore(tmp_path / "ms_detail_proj") as store:
        store.initialize_layout("MsDetailProj")
        store.write_config({"name": "MsDetailProj", "link_mode": "link_and_dedupe"})
        with store.uow() as sess:
            sess.add(ModelVersion(version="v0001", kind="em", applied=True, threshold_weight=-10.0, metrics_json={}))
        con = store.get_duckdb_cursor()
        try:
            con.execute("CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR, source_dataset VARCHAR)")
            con.executemany(
                "INSERT INTO clusters VALUES (?, ?, ?)",
                [
                    ("c_ms", "1", "Sales"),
                    ("c_ms", "1", "CRM"),
                    ("c_nan", "2", "Sales"),
                    ("c_nan", "3", "CRM"),
                    ("c_single", "9", "Sales"),
                ],
            )
            con.execute(
                "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE)"
            )
            con.execute(
                "INSERT INTO scored_pairs VALUES ('Sales', '1', 'CRM', '1', 3.4, 0.91), ('Sales', '2', 'CRM', '3', NULL, NULL)"
            )
        finally:
            con.close()

        with TestClient(create_app(), base_url="http://127.0.0.1") as client:
            set_active_store(store)
            try:
                r_ms = client.get("/api/v1/outputs/clusters/c_ms", headers=_auth_headers())
                assert r_ms.status_code == 200
                assert r_ms.json()["is_ktruss_hairball"] is False
                assert r_ms.json()["maxst_bottleneck_confidence"] == pytest.approx(0.91, abs=1e-3)

                r_nan = client.get("/api/v1/outputs/clusters/c_nan", headers=_auth_headers())
                assert r_nan.status_code == 200
                assert r_nan.json()["maxst_bottleneck_confidence"] == pytest.approx(0.0, abs=1e-6)

                r_single = client.get("/api/v1/outputs/clusters/c_single", headers=_auth_headers())
                assert r_single.status_code == 200
                assert r_single.json()["maxst_bottleneck_confidence"] == pytest.approx(1.0, abs=1e-6)

                r_tomb = client.get(
                    "/api/v1/outputs/tombstones", params={"batch_id": "nonexistent"}, headers=_auth_headers()
                )
                assert r_tomb.status_code == 200
                assert r_tomb.json() == {"total": 0, "items": [], "drift_telemetry": None}
            finally:
                set_active_store(None)


def test_incremental_correlation_cannot_link_preserves_capitalized_source_casing(tmp_path: Path) -> None:
    """Cannot-Link constraints between capitalized multi-source IDs (Sales:1 vs CRM:1) must split them in correlation mode."""
    from fused_engine.storage.models import Label, LabelSet

    with ProjectStore(tmp_path / "cl_case_proj") as store:
        store.initialize_layout("ClCaseProj")
        store.write_config(
            {
                "name": "ClCaseProj",
                "link_mode": "link_and_dedupe",
                "clustering_method": "correlation_clustering",
                "seed": 42,
            }
        )
        with store.uow() as sess:
            sess.add(ModelVersion(version="v0001", kind="em", applied=True, threshold_weight=0.0, metrics_json={}))
            sess.add(LabelSet(id="ls_cl", name="cl_constraints", kind="clerical"))
            sess.flush()
            sess.add(
                Label(
                    label_set_id="ls_cl",
                    uid_l="1",
                    src_l="Sales",
                    uid_r="1",
                    src_r="CRM",
                    clerical_match_score=0.0,
                    reviewer="tester",
                    model_version="v0001",
                    queue_source="manual",
                )
            )
        con = store.get_duckdb_cursor()
        try:
            con.execute("CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR)")
            con.executemany("INSERT INTO clusters VALUES (?, ?)", [("c_sales", "Sales:1"), ("c_sales", "Sales:2")])
            con.execute(
                "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE)"
            )
            con.execute("INSERT INTO scored_pairs VALUES ('Sales', '1', 'Sales', '2', 6.0, 0.98)")
            match_incremental_subgraph(
                con,
                store,
                [{"unique_id": "CRM:1", "candidate_links": [{"target_uid": "Sales:1", "match_weight": 5.0}]}],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=0.0,
                model_version="v0001",
                persist=True,
                job_id="batch_cl_case",
            )
            cmap = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
            assert cmap["Sales:1"] == cmap["Sales:2"]
            assert cmap["CRM:1"] != cmap["Sales:1"]
        finally:
            con.close()


def test_cluster_detail_topology_custom_uid_and_mixed_case_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cluster detail topology must resolve custom ID columns (record_id_l/r) and normalize mixed-case source names."""
    monkeypatch.setenv("FUSED_TOKEN", _TOKEN)
    with ProjectStore(tmp_path / "custom_uid_proj") as store:
        store.initialize_layout("CustomUidProj")
        store.write_config({"name": "CustomUidProj", "link_mode": "link_and_dedupe", "unique_id_column": "record_id"})
        with store.uow() as sess:
            sess.add(ModelVersion(version="v0001", kind="em", applied=True, threshold_weight=0.0, metrics_json={}))
        con = store.get_duckdb_cursor()
        try:
            con.execute("CREATE TABLE clusters (cluster_id VARCHAR, record_id VARCHAR, source_dataset VARCHAR)")
            con.executemany(
                "INSERT INTO clusters VALUES (?, ?, ?)",
                [("c_custom", "10", "Sales_Alpha"), ("c_custom", "10", "CRM_Beta"), ("c_custom", "11", "crm_beta")],
            )
            con.execute(
                "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, record_id_l VARCHAR, source_dataset_r VARCHAR, record_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE)"
            )
            con.execute(
                "INSERT INTO scored_pairs VALUES ('SALES_ALPHA', '10', 'CRM_Beta', '10', 4.0, 0.94), ('crm_beta', '10', 'CRM_BETA', '11', 2.5, 0.85)"
            )
        finally:
            con.close()

        with TestClient(create_app(), base_url="http://127.0.0.1") as client:
            set_active_store(store)
            try:
                r_list = client.get("/api/v1/outputs/clusters", headers=_auth_headers())
                assert r_list.status_code == 200
                list_item = next(item for item in r_list.json() if item["cluster_id"] == "c_custom")

                r_det = client.get("/api/v1/outputs/clusters/c_custom", headers=_auth_headers())
                assert r_det.status_code == 200
                det = r_det.json()
                assert det["is_ktruss_hairball"] is False
                assert det["maxst_bottleneck_confidence"] == pytest.approx(0.85, abs=1e-3)
                assert det["maxst_bottleneck_confidence"] == pytest.approx(
                    list_item["maxst_bottleneck_confidence"], abs=1e-3
                )
            finally:
                set_active_store(None)
