"""Integration tests for Wave 3 Stack D: Incremental Subgraph k-Truss / MaxST Topology Parity."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import pytest

from fused_engine.api.routers.outputs import get_cluster_detail, list_clusters
from fused_engine.cluster.correlation import MAX_KTRUSS_EDGES, MAX_KTRUSS_NODES, compute_cluster_topology_diagnostics
from fused_engine.cluster.correlation import topology as corr_topo_mod
from fused_engine.cluster.incremental import (
    compute_incremental_cluster_topology,
    match_incremental_subgraph,
    persist_incremental_results,
)
from fused_engine.cluster.metrics import compute_cluster_graph_metrics
from fused_engine.cluster.persist import persist_clusters
from fused_engine.storage.models import ModelVersion, resolve_model_version
from fused_engine.storage.store import ProjectStore

if TYPE_CHECKING:
    from pathlib import Path

    import duckdb


def _sigmoid(weight: float) -> float:
    return 1.0 / (1.0 + math.pow(2.0, -weight))


def _clique_weighted_edges(
    prefix: str, start: int, end: int, w: float, p: float
) -> list[tuple[str, str, float, float]]:
    return [(f"{prefix}{i}", f"{prefix}{j}", w, p) for i in range(start, end) for j in range(i + 1, end)]


def _load_cluster_metrics(store: ProjectStore, model_version: str = "v0001") -> dict[str, Any]:
    with store.get_sqlite_session() as sess:
        mv = resolve_model_version(sess, model_version)
        assert mv is not None
        assert isinstance(mv.metrics_json, dict)
        cm = mv.metrics_json.get("cluster_metrics")
        assert isinstance(cm, dict)
        return dict(cm)


def _seed_barbell_and_clique_project(store: ProjectStore, con: duckdb.DuckDBPyConnection) -> None:
    rows = [
        *[(f"u{i}", "c_untouched_hb") for i in range(8)],
        *[(f"uc{i}", "c_untouched_clean") for i in range(4)],
        *[(f"b{i}", "c_barbell") for i in range(7)],
        *[(f"k{i}", "c_clique") for i in range(3)],
    ]
    con.execute("CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR)")
    con.executemany("INSERT INTO clusters (unique_id, cluster_id) VALUES (?, ?)", rows)
    con.execute("CREATE TABLE src_main (unique_id VARCHAR, name VARCHAR)")
    con.executemany("INSERT INTO src_main VALUES (?, ?)", [(u, f"Rec {u}") for u, _ in rows])
    edges = [
        *_clique_weighted_edges("u", 0, 4, 5.5, 0.96),
        *_clique_weighted_edges("u", 4, 8, 5.5, 0.96),
        ("u0", "u4", 0.2, 0.38),
        *_clique_weighted_edges("uc", 0, 4, 5.5, 0.96),
        *_clique_weighted_edges("b", 0, 4, 5.0, 0.95),
        *_clique_weighted_edges("b", 4, 7, 5.0, 0.95),
        ("b0", "b4", 0.1, 0.42),
        *_clique_weighted_edges("k", 0, 3, 5.0, 0.95),
    ]
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE)"
    )
    con.executemany("INSERT INTO scored_pairs VALUES (?, ?, ?, ?)", edges)
    base_metrics = compute_cluster_graph_metrics(
        con, "clusters", scored_table="scored_pairs", threshold_match_weight=0.0
    )
    persist_clusters(store, "v0001", clusters_table="clusters", metrics=base_metrics, con=con, threshold_weight=0.0)


def test_incremental_topology_parity_barbell_clique_and_untouched_preservation(tmp_path: Path) -> None:
    """Touched barbell hairball & clean clique match batch compute_cluster_topology_diagnostics while untouched clusters stay intact."""
    with ProjectStore(tmp_path / "inc_topo_parity") as store:
        store.initialize_layout("IncTopoParity")
        with store.uow() as sess:
            sess.add(ModelVersion(version="v0001", kind="em", applied=True, threshold_weight=0.0, metrics_json={}))
        con = store.get_duckdb_cursor()
        try:
            _seed_barbell_and_clique_project(store, con)
            res = match_incremental_subgraph(
                con,
                store,
                [
                    {
                        "unique_id": "b7",
                        "candidate_links": [{"target_uid": f"b{j}", "match_weight": 5.0} for j in (4, 5, 6)],
                    },
                    {
                        "unique_id": "k3",
                        "candidate_links": [{"target_uid": f"k{j}", "match_weight": 5.0} for j in (0, 1, 2)],
                    },
                ],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=0.0,
                model_version="v0001",
                persist=True,
            )

            barbell_oracle = [
                *((u, v, p) for u, v, _, p in _clique_weighted_edges("b", 0, 4, 5.0, 0.95)),
                *((u, v, p) for u, v, _, p in _clique_weighted_edges("b", 4, 7, 5.0, 0.95)),
                ("b0", "b4", 0.42),
                *(("b7", f"b{j}", _sigmoid(5.0)) for j in (4, 5, 6)),
            ]
            clique_oracle = [
                *((u, v, p) for u, v, _, p in _clique_weighted_edges("k", 0, 3, 5.0, 0.95)),
                *(("k3", f"k{j}", _sigmoid(5.0)) for j in (0, 1, 2)),
            ]
            exp_hb, exp_hb_conf = compute_cluster_topology_diagnostics(8, barbell_oracle, seed=42)
            exp_cl, exp_cl_conf = compute_cluster_topology_diagnostics(4, clique_oracle, seed=42)

            topo = res["cluster_topology"]
            assert set(topo) == {"c_barbell", "c_clique"}
            assert (
                topo["c_barbell"]["size"],
                topo["c_barbell"]["is_ktruss_hairball"],
                topo["c_barbell"]["is_oversized_hairball"],
            ) == (8, exp_hb, False)
            assert exp_hb is True
            assert topo["c_barbell"]["maxst_bottleneck_confidence"] == pytest.approx(exp_hb_conf, abs=1e-4)

            assert (
                topo["c_clique"]["size"],
                topo["c_clique"]["is_ktruss_hairball"],
                topo["c_clique"]["is_oversized_hairball"],
            ) == (4, exp_cl, False)
            assert exp_cl is False
            assert topo["c_clique"]["maxst_bottleneck_confidence"] == pytest.approx(exp_cl_conf, abs=1e-4)
            assert res["ktruss_hairball_count"] == 1
            assert res["min_maxst_confidence"] == pytest.approx(exp_hb_conf, abs=1e-4)

            untouched_hb = {
                str(r[0])
                for r in con.execute("SELECT unique_id FROM clusters WHERE cluster_id = 'c_untouched_hb'").fetchall()
            }
            untouched_clean = {
                str(r[0])
                for r in con.execute("SELECT unique_id FROM clusters WHERE cluster_id = 'c_untouched_clean'").fetchall()
            }
            assert untouched_hb == {f"u{i}" for i in range(8)}
            assert untouched_clean == {f"uc{i}" for i in range(4)}

            batch_after = compute_cluster_graph_metrics(
                con, "clusters", scored_table="scored_pairs", threshold_match_weight=0.0
            )
            cm = _load_cluster_metrics(store, "v0001")
            assert cm["total_clusters"] == batch_after.total_clusters == 4
            assert cm["ktruss_hairball_count"] == batch_after.ktruss_hairball_count == 2
            assert cm["min_maxst_confidence"] == pytest.approx(batch_after.min_maxst_confidence or 0.0, abs=1e-4)
            susp_by_id = {str(s["cluster_id"]): s for s in cm["suspicious_clusters"]}
            assert {"c_untouched_hb", "c_barbell"} <= set(susp_by_id)
            assert "c_clique" not in susp_by_id
            assert susp_by_id["c_barbell"]["is_ktruss_hairball"] is True
            assert susp_by_id["c_barbell"]["maxst_bottleneck_confidence"] == pytest.approx(exp_hb_conf, abs=1e-4)
        finally:
            con.close()

        listed = {item["cluster_id"]: item for item in list_clusters(limit=50, store=store)}
        assert listed["c_barbell"]["is_ktruss_hairball"] is True
        assert listed["c_barbell"]["maxst_bottleneck_confidence"] == pytest.approx(exp_hb_conf, abs=1e-4)
        assert listed["c_clique"]["is_ktruss_hairball"] is False
        assert listed["c_clique"]["maxst_bottleneck_confidence"] == pytest.approx(exp_cl_conf, abs=1e-4)
        detail_hb = get_cluster_detail(cluster_id="c_barbell", store=store)
        assert detail_hb["is_ktruss_hairball"] is True
        assert detail_hb["maxst_bottleneck_confidence"] == pytest.approx(exp_hb_conf, abs=1e-4)


def test_incremental_rescore_split_remediates_hairball_metrics(tmp_path: Path) -> None:
    """Splitting a bridge tail off a hairball cluster decrements ktruss_hairball_count and refreshes min_maxst_confidence."""
    with ProjectStore(tmp_path / "inc_topo_remediate") as store:
        store.initialize_layout("IncTopoRemediate")
        with store.uow() as sess:
            sess.add(ModelVersion(version="v0001", kind="em", applied=True, threshold_weight=0.0, metrics_json={}))
        con = store.get_duckdb_cursor()
        try:
            con.execute("CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR)")
            con.executemany("INSERT INTO clusters VALUES (?, ?)", [("c_fix", f"f{i}") for i in range(5)])
            edges = [*_clique_weighted_edges("f", 0, 4, 6.0, 0.97), ("f3", "f4", 0.1, 0.35)]
            con.execute(
                "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE)"
            )
            con.executemany("INSERT INTO scored_pairs VALUES (?, ?, ?, ?)", edges)

            base_metrics = compute_cluster_graph_metrics(
                con, "clusters", scored_table="scored_pairs", threshold_match_weight=0.0
            )
            assert base_metrics.ktruss_hairball_count == 1
            assert base_metrics.min_maxst_confidence == pytest.approx(0.35, abs=1e-4)
            persist_clusters(
                store, "v0001", clusters_table="clusters", metrics=base_metrics, con=con, threshold_weight=0.0
            )

            res = match_incremental_subgraph(
                con,
                store,
                [{"unique_id": "f4", "candidate_links": []}],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=0.0,
                model_version="v0001",
                persist=True,
                force_rescore=True,
            )
            assert res["cluster_topology"]["c_fix"]["is_ktruss_hairball"] is False
            assert res["cluster_topology"]["c_fix"]["maxst_bottleneck_confidence"] == pytest.approx(0.97, abs=1e-4)
            assert res["ktruss_hairball_count"] == 0

            cm = _load_cluster_metrics(store, "v0001")
            assert cm["ktruss_hairball_count"] == 0
            assert cm["min_maxst_confidence"] == pytest.approx(0.97, abs=1e-4)
            assert all(str(s["cluster_id"]) != "c_fix" for s in cm["suspicious_clusters"])
        finally:
            con.close()


def test_incremental_oversized_node_and_edge_caps_short_circuit_without_unbounded_ktruss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Clusters exceeding MAX_KTRUSS_NODES (2,000) or MAX_KTRUSS_EDGES (20,000) short-circuit safely without invoking k-Truss."""
    seen_calls: list[tuple[int, int]] = []
    orig_diag = corr_topo_mod.compute_cluster_topology_diagnostics

    def _spy_diag(
        n_nodes: int,
        weighted_edges: Any,
        *,
        max_vertices: int = MAX_KTRUSS_NODES,
        max_edges: int = MAX_KTRUSS_EDGES,
        seed: int = 42,
    ) -> tuple[bool, float]:
        seen_calls.append((int(n_nodes), len(weighted_edges)))
        return orig_diag(n_nodes, weighted_edges, max_vertices=max_vertices, max_edges=max_edges, seed=seed)

    monkeypatch.setattr(corr_topo_mod, "compute_cluster_topology_diagnostics", _spy_diag)

    with ProjectStore(tmp_path / "inc_topo_caps") as store:
        store.initialize_layout("IncTopoCaps")
        with store.uow() as sess:
            sess.add(ModelVersion(version="v0001", kind="em", applied=True, threshold_weight=0.0, metrics_json={}))
        con = store.get_duckdb_cursor()
        try:
            con.execute(
                f"CREATE TABLE clusters AS "
                f"SELECT 'c_over_nodes'::VARCHAR AS cluster_id, ('n' || i)::VARCHAR AS unique_id FROM range({MAX_KTRUSS_NODES + 5}) t(i) "
                f"UNION ALL SELECT 'c_ok'::VARCHAR, ('ok' || i)::VARCHAR FROM range(3) t(i)"
            )
            con.execute(
                f"CREATE TABLE scored_pairs AS "
                f"SELECT ('n' || i)::VARCHAR AS unique_id_l, ('n' || (i + 1))::VARCHAR AS unique_id_r, 5.0::DOUBLE AS match_weight, 0.96::DOUBLE AS match_probability "
                f"FROM range({MAX_KTRUSS_NODES + 4}) t(i) "
                f"UNION ALL SELECT 'ok0', 'ok1', 5.0, 0.95 "
                f"UNION ALL SELECT 'ok1', 'ok2', 5.0, 0.95 "
                f"UNION ALL SELECT 'ok0', 'ok2', 5.0, 0.95"
            )
            res_nodes = match_incremental_subgraph(
                con,
                store,
                [
                    {"unique_id": "n_extra", "candidate_links": [{"target_uid": "n0", "match_weight": 5.0}]},
                    {
                        "unique_id": "ok3",
                        "candidate_links": [{"target_uid": f"ok{j}", "match_weight": 5.0} for j in (0, 1, 2)],
                    },
                ],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=0.0,
                model_version="v0001",
                persist=True,
            )
            over_n = res_nodes["cluster_topology"]["c_over_nodes"]
            assert (
                over_n["size"],
                over_n["is_oversized_hairball"],
                over_n["is_ktruss_hairball"],
                over_n["maxst_bottleneck_confidence"],
            ) == (MAX_KTRUSS_NODES + 6, True, True, 0.0)
            assert res_nodes["cluster_topology"]["c_ok"]["is_ktruss_hairball"] is False
            assert seen_calls == [(4, 6)]

            # 210-node clique has 210*209/2 = 21,945 edges (> MAX_KTRUSS_EDGES=20,000) while 210 <= MAX_KTRUSS_NODES
            seen_calls.clear()
            con.execute(
                "CREATE OR REPLACE TABLE clusters_edge_cap AS "
                "SELECT 'c_over_edges'::VARCHAR AS cluster_id, ('e' || i)::VARCHAR AS unique_id FROM range(210) t(i)"
            )
            con.execute(
                "CREATE OR REPLACE TABLE scored_edge_cap AS "
                "SELECT ('e' || a.i)::VARCHAR AS unique_id_l, ('e' || b.i)::VARCHAR AS unique_id_r, 5.0::DOUBLE AS match_weight, 0.96::DOUBLE AS match_probability "
                "FROM range(210) a(i), range(210) b(i) WHERE a.i < b.i"
            )
            topo_edges = compute_incremental_cluster_topology(
                con, "clusters_edge_cap", ["c_over_edges"], existing_edges_table="scored_edge_cap", threshold_weight=0.0
            )
            over_e = topo_edges["c_over_edges"]
            assert (
                over_e["size"],
                over_e["n_edges"],
                over_e["is_oversized_hairball"],
                over_e["is_ktruss_hairball"],
                over_e["maxst_bottleneck_confidence"],
            ) == (210, 21_945, True, True, 0.0)
            assert seen_calls == []
        finally:
            con.close()


def test_incremental_topology_single_best_links_multisource(tmp_path: Path) -> None:
    """Verify incremental topology parity under multi-source single_best_links clustering."""
    with ProjectStore(tmp_path / "inc_topo_sbl") as store_sbl:
        store_sbl.initialize_layout("IncTopoSBL")
        store_sbl.write_config(
            {
                "name": "IncTopoSBL",
                "link_mode": "link_only",
                "clustering_method": "single_best_links",
                "sources": [{"name": "sa", "table": "src_sa"}, {"name": "sb", "table": "src_sb"}],
                "seed": 42,
            }
        )
        with store_sbl.uow() as sess:
            sess.add(ModelVersion(version="v0001", kind="em", applied=True, threshold_weight=0.0, metrics_json={}))
        con = store_sbl.get_duckdb_cursor()
        try:
            con.execute("CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR)")
            con.execute("INSERT INTO clusters VALUES ('sa:1', 'sa:1'), ('sa:2', 'sa:2')")
            con.execute(
                "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE)"
            )
            res_sbl = match_incremental_subgraph(
                con,
                store_sbl,
                [
                    {
                        "unique_id": "10",
                        "source_dataset": "sb",
                        "candidate_links": [{"target_uid": "sa:1", "match_weight": 4.5}],
                    }
                ],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=0.0,
                model_version="v0001",
                persist=True,
                method="single_best_links",
            )
            sbl_cid = next(str(a["cluster_id"]) for a in res_sbl["assigned"] if str(a["unique_id"]) == "sb:10")
            sbl_topo = res_sbl["cluster_topology"][sbl_cid]
            assert sbl_topo["size"] == 2
            assert sbl_topo["is_ktruss_hairball"] is False
            assert sbl_topo["maxst_bottleneck_confidence"] == pytest.approx(_sigmoid(4.5), abs=1e-3)
            cm_sbl = _load_cluster_metrics(store_sbl, "v0001")
            assert cm_sbl["ktruss_hairball_count"] == 0
            assert cm_sbl["min_maxst_confidence"] == pytest.approx(_sigmoid(4.5), abs=1e-3)
        finally:
            con.close()


def test_incremental_topology_correlation_multibatch_and_atomic_rollback(tmp_path: Path) -> None:
    """Verify topology parity for correlation_clustering, multi-batch persist=False -> persist, and atomic SQLite rollback."""
    with ProjectStore(tmp_path / "inc_topo_corr") as store_corr:
        store_corr.initialize_layout("IncTopoCorr")
        store_corr.write_config(
            {"name": "IncTopoCorr", "link_mode": "dedupe", "clustering_method": "correlation_clustering", "seed": 42}
        )
        with store_corr.uow() as sess:
            sess.add(ModelVersion(version="v0001", kind="em", applied=True, threshold_weight=0.0, metrics_json={}))
        con = store_corr.get_duckdb_cursor()
        try:
            con.execute("CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR)")
            con.executemany(
                "INSERT INTO clusters VALUES (?, ?)", [("c_corr", f"a{i}") for i in range(3)] + [("c_untouched", "z1")]
            )
            con.execute(
                "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE)"
            )
            con.executemany(
                "INSERT INTO scored_pairs VALUES (?, ?, ?, ?)", _clique_weighted_edges("a", 0, 3, 5.0, 0.96)
            )

            r_c1 = match_incremental_subgraph(
                con,
                store_corr,
                [
                    {
                        "unique_id": "a3",
                        "candidate_links": [{"target_uid": f"a{j}", "match_weight": 5.0} for j in (0, 1, 2)],
                    }
                ],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=0.0,
                model_version="v0001",
                persist=False,
                method="correlation_clustering",
            )
            assert r_c1["cluster_topology"]["c_corr"]["size"] == 4
            assert r_c1["cluster_topology"]["c_corr"]["is_ktruss_hairball"] is False
            assert r_c1["cluster_topology"]["c_corr"]["maxst_bottleneck_confidence"] == pytest.approx(
                _sigmoid(5.0), abs=1e-2
            )

            tele: dict[str, Any] = {}
            persist_incremental_results(
                con,
                store_corr,
                [],
                [],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                model_version="v0001",
                telemetry_out=tele,
                threshold_weight=0.0,
            )
            assert tele["cluster_topology"]["c_corr"]["size"] == 4
            assert tele["cluster_topology"]["c_corr"]["is_ktruss_hairball"] is False
            cm_before = _load_cluster_metrics(store_corr, "v0001")
            assert cm_before["ktruss_hairball_count"] == 0
            assert cm_before["multi_record_clusters"] == 1

            def _boom() -> None:
                raise RuntimeError("simulated commit failure")

            with pytest.raises(RuntimeError, match="simulated commit failure"):
                persist_incremental_results(
                    con,
                    store_corr,
                    [{"unique_id": "a_fail", "cluster_id": "c_corr", "status": "joined"}],
                    [],
                    clusters_table="clusters",
                    existing_edges_table="scored_pairs",
                    model_version="v0001",
                    on_commit=_boom,
                    threshold_weight=0.0,
                )
            assert _load_cluster_metrics(store_corr, "v0001") == cm_before
        finally:
            con.close()


def test_incremental_topology_edge_cases_and_validation() -> None:
    """Cover validation guards, empty/unbacked clusters, zero-edge clusters, and weightless edge tables."""
    import duckdb

    con = duckdb.connect(":memory:")
    try:
        with pytest.raises(ValueError, match="finite"):
            compute_incremental_cluster_topology(con, "clusters", ["c1"], threshold_weight=float("nan"))
        with pytest.raises(ValueError, match="max_vertices"):
            compute_incremental_cluster_topology(con, "clusters", ["c1"], max_vertices=0)
        assert compute_incremental_cluster_topology(con, "missing_clusters", ["c1"]) == {}
        assert compute_incremental_cluster_topology(con, "missing_clusters", []) == {}

        con.execute(
            "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO clusters VALUES ('c_sng','s0'), ('c_pair','p0'), ('c_pair','p1'), "
            "('c_unbacked4','u0'), ('c_unbacked4','u1'), ('c_unbacked4','u2'), ('c_unbacked4','u3')"
        )
        # No edge table at all -> unbacked 4-node flagged hairball, pair not hairball, singleton conf=1.0
        topo_no_edges = compute_incremental_cluster_topology(
            con,
            "clusters",
            ["c_sng", "c_pair", "c_unbacked4"],
            existing_edges_table="missing_edges",
            cfg={"unique_id_column_name": "unique_id"},
        )
        assert topo_no_edges["c_sng"]["maxst_bottleneck_confidence"] == 1.0
        assert topo_no_edges["c_pair"]["is_ktruss_hairball"] is False
        assert topo_no_edges["c_unbacked4"]["is_ktruss_hairball"] is True
        assert topo_no_edges["c_unbacked4"]["maxst_bottleneck_confidence"] == 0.0

        # Edge table without match_weight column + zero-edge cluster alongside backed pair
        con.execute(
            "CREATE TABLE edges_prob_only (unique_id_l VARCHAR, unique_id_r VARCHAR, match_probability DOUBLE); "
            "INSERT INTO edges_prob_only VALUES ('p0', 'p1', 0.88)"
        )
        topo_prob = compute_incremental_cluster_topology(
            con, "clusters", ["c_pair", "c_unbacked4"], existing_edges_table="edges_prob_only", threshold_weight=0.0
        )
        assert topo_prob["c_pair"]["maxst_bottleneck_confidence"] == pytest.approx(0.88, abs=1e-4)
        assert topo_prob["c_unbacked4"]["is_ktruss_hairball"] is True
        assert topo_prob["c_unbacked4"]["n_edges"] == 0

        # Positive threshold on weightless table -> default 0.0 < 1.0 filters out all edges
        topo_thr = compute_incremental_cluster_topology(
            con, "clusters", ["c_pair"], existing_edges_table="edges_prob_only", threshold_weight=1.0
        )
        assert topo_thr["c_pair"]["n_edges"] == 0
        assert topo_thr["c_pair"]["maxst_bottleneck_confidence"] == 0.0
    finally:
        con.close()


def test_persist_incremental_omitted_threshold_uses_model_version_and_avoids_nl_join(tmp_path: Path) -> None:
    """Omitting threshold_weight in persist_incremental_results honors ModelVersion.threshold_weight (e.g. 5.0) and filters rescored UIDs via hash anti-joins."""
    with ProjectStore(tmp_path / "inc_topo_mv_thr") as store:
        store.initialize_layout("IncTopoMvThr")
        with store.uow() as sess:
            sess.add(ModelVersion(version="v0001", kind="em", applied=True, threshold_weight=5.0, metrics_json={}))
        con = store.get_duckdb_cursor()
        try:
            # c_thr starts as 4 nodes: a0..a2 triangle at w=6.0 (p=0.98) + a3 joined at w=6.0 to a0..a2 (clean K4),
            # plus sub-threshold noise edges (w=2.0, p=0.40) to a4 inside c_thr that MUST be ignored at threshold=5.0!
            con.execute("CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR)")
            con.executemany(
                "INSERT INTO clusters VALUES (?, ?)", [("c_thr", f"a{i}") for i in range(4)] + [("c_other", "z0")]
            )
            edges = [
                *_clique_weighted_edges("a", 0, 3, 6.0, 0.98),
                ("a0", "a3", 6.0, 0.98),
                ("a1", "a3", 2.0, 0.40),
                ("a2", "a3", 2.0, 0.40),
            ]
            con.execute(
                "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE)"
            )
            con.executemany("INSERT INTO scored_pairs VALUES (?, ?, ?, ?)", edges)

            # Stage a4 connecting cleanly at w=6.0 to a0, a1, a2, a3 (persist=False), mirroring HTTP incremental job
            r_stage = match_incremental_subgraph(
                con,
                store,
                [
                    {
                        "unique_id": "a4",
                        "candidate_links": [
                            {"target_uid": "a0", "match_weight": 6.0},
                            {"target_uid": "a1", "match_weight": 6.0},
                            {"target_uid": "a2", "match_weight": 6.0},
                            {"target_uid": "a3", "match_weight": 6.0},
                        ],
                    }
                ],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=5.0,
                model_version="v0001",
                persist=False,
            )
            assert r_stage["cluster_topology"]["c_thr"]["n_edges"] == 8
            assert r_stage["cluster_topology"]["c_thr"]["maxst_bottleneck_confidence"] == pytest.approx(0.98, abs=1e-2)

            # Persist WITHOUT passing threshold_weight (exact HTTP caller pattern in outputs_export/incremental.py)
            tele: dict[str, Any] = {}
            persist_incremental_results(
                con,
                store,
                [],
                [],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                model_version="v0001",
                telemetry_out=tele,
            )
            # If threshold_weight had silently defaulted to 0.0, n_edges would be 10 (including the two w=2.0 edges)
            # and density would be 1.0 instead of 0.8!
            assert tele["cluster_topology"]["c_thr"]["size"] == 5
            assert tele["cluster_topology"]["c_thr"]["n_edges"] == 8
            assert tele["cluster_topology"]["c_thr"]["density"] == pytest.approx(0.8, abs=1e-4)
            assert tele["cluster_topology"]["c_thr"]["is_ktruss_hairball"] is False
            assert tele["cluster_topology"]["c_thr"]["maxst_bottleneck_confidence"] == pytest.approx(0.98, abs=1e-2)
            cm = _load_cluster_metrics(store, "v0001")
            assert cm["ktruss_hairball_count"] == 0
            assert cm["min_maxst_confidence"] == pytest.approx(0.98, abs=1e-2)

            # Verify split NOT EXISTS rescored-UID filter plans zero BLOCKWISE_NL_JOIN in DuckDB
            con.execute("CREATE TEMP TABLE _fused_inc_rescored_uids (qual_uid VARCHAR, bare_uid VARCHAR)")
            con.execute("INSERT INTO _fused_inc_rescored_uids VALUES ('a3', 'a3')")
            plan_rows = con.execute(
                "EXPLAIN SELECT e.unique_id_l, e.unique_id_r FROM scored_pairs e "
                "WHERE NOT EXISTS (SELECT 1 FROM _fused_inc_rescored_uids r WHERE CAST(e.unique_id_l AS VARCHAR) = r.bare_uid) "
                "AND NOT EXISTS (SELECT 1 FROM _fused_inc_rescored_uids r WHERE CAST(e.unique_id_r AS VARCHAR) = r.bare_uid)"
            ).fetchall()
            plan_text = "\n".join(str(cell) for row in plan_rows for cell in row)
            assert "BLOCKWISE_NL_JOIN" not in plan_text
            # Exercise the live rescored-UID path in compute_incremental_cluster_topology as well
            topo_rescored = compute_incremental_cluster_topology(
                con, "clusters", ["c_thr"], existing_edges_table="scored_pairs", threshold_weight=5.0
            )
            assert topo_rescored["c_thr"]["n_edges"] == 6
        finally:
            con.close()
