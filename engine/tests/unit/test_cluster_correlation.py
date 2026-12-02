"""Unit, Hypothesis property, and fake_1000 benchmark tests for correlation clustering."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import duckdb
import pyarrow as pa
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from fused_engine.api.routers.projects import load_project_dataset
from fused_engine.cluster.correlation import cluster_correlation_leiden
from fused_engine.cluster.runner import cluster_predictions, compute_bcubed_metrics
from fused_engine.predict import run_predict_job
from fused_engine.schemas import ClusterRequest
from fused_engine.sqlutil import resolve_input_tables, sql_str
from fused_engine.storage.store import ProjectStore
from fused_engine.training import run_training_job

if TYPE_CHECKING:
    from pathlib import Path


def _register_graph(con: duckdb.DuckDBPyConnection, nodes: list[str], edges: list[tuple[str, str, float]]) -> None:
    con.register("t_nodes", pa.table({"unique_id": pa.array(nodes, type=pa.string())}))
    con.register("t_edges", pa.table({"unique_id_l": pa.array([e[0] for e in edges], type=pa.string()), "unique_id_r": pa.array([e[1] for e in edges], type=pa.string()), "match_weight": pa.array([e[2] for e in edges], type=pa.float64())}))


def _cluster_map(con: duckdb.DuckDBPyConnection, table: str = "t_out") -> dict[str, str]:
    rows = con.execute(f"SELECT CAST(unique_id AS VARCHAR), CAST(cluster_id AS VARCHAR) FROM {table}").fetchall()
    return {str(u): str(c) for u, c in rows}


@st.composite
def _random_graph(draw: st.DrawFn) -> tuple[list[str], list[tuple[str, str, float]]]:
    n = draw(st.integers(min_value=2, max_value=14))
    nodes = [f"n{i:02d}" for i in range(n)]
    all_pairs = [(nodes[i], nodes[j]) for i in range(n) for j in range(i + 1, n)]
    chosen = draw(st.lists(st.sampled_from(all_pairs), max_size=min(24, len(all_pairs)), unique=True))
    edges = [(u, v, draw(st.floats(min_value=-6.0, max_value=10.0, allow_nan=False, allow_infinity=False))) for u, v in chosen]
    return nodes, edges


@given(graph=_random_graph(), tau=st.floats(min_value=-3.0, max_value=3.0, allow_nan=False, allow_infinity=False))
@settings(max_examples=25, deadline=None)
def test_exact_node_partition_and_determinism(graph: tuple[list[str], list[tuple[str, str, float]]], tau: float) -> None:
    nodes, edges = graph
    con = duckdb.connect(":memory:")
    try:
        _register_graph(con, nodes, edges)
        cluster_correlation_leiden(con, "t_nodes", "t_edges", output_table="out1", threshold_match_weight=tau, seed=42)
        cluster_correlation_leiden(con, "t_nodes", "t_edges", output_table="out2", threshold_match_weight=tau, seed=42)
        rows1 = con.execute("SELECT unique_id, cluster_id FROM out1").fetchall()
        rows2 = con.execute("SELECT unique_id, cluster_id FROM out2").fetchall()
        assert len(rows1) == len(nodes)
        assert {str(u) for u, _ in rows1} == set(nodes)
        assert all(c is not None and str(c) != "" for _, c in rows1)
        assert sorted(rows1) == sorted(rows2)
    finally:
        con.close()


@given(clique_size=st.integers(min_value=3, max_value=7), weight=st.floats(min_value=4.0, max_value=12.0, allow_nan=False, allow_infinity=False))
@settings(max_examples=20, deadline=None)
def test_positive_clique_stays_intact(clique_size: int, weight: float) -> None:
    nodes = [f"c{i}" for i in range(clique_size)] + ["singleton_x"]
    edges = [(nodes[i], nodes[j], weight) for i in range(clique_size) for j in range(i + 1, clique_size)]
    con = duckdb.connect(":memory:")
    try:
        _register_graph(con, nodes, edges)
        cluster_correlation_leiden(con, "t_nodes", "t_edges", output_table="t_out", threshold_match_weight=0.0, seed=42)
        cmap = _cluster_map(con)
        clique_cids = {cmap[f"c{i}"] for i in range(clique_size)}
        assert len(clique_cids) == 1
        assert cmap["singleton_x"] not in clique_cids
    finally:
        con.close()


@given(k1=st.integers(min_value=3, max_value=6), k2=st.integers(min_value=3, max_value=6), bridge_w=st.floats(min_value=-2.0, max_value=0.4, allow_nan=False, allow_infinity=False))
@settings(max_examples=20, deadline=None)
def test_bridge_cut_splits_two_cliques_joined_by_weak_bridge(k1: int, k2: int, bridge_w: float) -> None:
    left = [f"a{i}" for i in range(k1)]
    right = [f"b{i}" for i in range(k2)]
    nodes = left + right
    edges: list[tuple[str, str, float]] = []
    edges.extend((left[i], left[j], 8.0) for i in range(k1) for j in range(i + 1, k1))
    edges.extend((right[i], right[j], 8.0) for i in range(k2) for j in range(i + 1, k2))
    edges.append((left[-1], right[0], bridge_w))
    edges.append((left[0], right[-1], -3.0))

    con = duckdb.connect(":memory:")
    try:
        _register_graph(con, nodes, edges)
        cluster_correlation_leiden(con, "t_nodes", "t_edges", output_table="t_out", threshold_match_weight=-2.0, seed=42)
        cmap = _cluster_map(con)
        left_cids = {cmap[u] for u in left}
        right_cids = {cmap[u] for u in right}
        assert len(left_cids) == 1
        assert len(right_cids) == 1
        assert left_cids != right_cids
    finally:
        con.close()


@given(graph=_random_graph(), data=st.data())
@settings(max_examples=25, deadline=None)
def test_cannot_link_pairs_always_separated(graph: tuple[list[str], list[tuple[str, str, float]]], data: st.DataObject) -> None:
    nodes, edges = graph
    all_pairs = [(nodes[i], nodes[j]) for i in range(len(nodes)) for j in range(i + 1, len(nodes))]
    cl_pairs = data.draw(st.lists(st.sampled_from(all_pairs), min_size=1, max_size=min(5, len(all_pairs)), unique=True))
    con = duckdb.connect(":memory:")
    try:
        _register_graph(con, nodes, edges)
        cluster_correlation_leiden(con, "t_nodes", "t_edges", output_table="t_out", threshold_match_weight=-2.0, cannot_link_pairs=cl_pairs, seed=42)
        cmap = _cluster_map(con)
        for u, v in cl_pairs:
            assert cmap[u] != cmap[v]
    finally:
        con.close()


@given(graph=_random_graph(), data=st.data())
@settings(max_examples=25, deadline=None)
def test_must_link_cohesion_without_cl_conflict(graph: tuple[list[str], list[tuple[str, str, float]]], data: st.DataObject) -> None:
    nodes, edges = graph
    all_pairs = [(nodes[i], nodes[j]) for i in range(len(nodes)) for j in range(i + 1, len(nodes))]
    ml_pairs = data.draw(st.lists(st.sampled_from(all_pairs), min_size=1, max_size=min(3, len(all_pairs)), unique=True))
    con = duckdb.connect(":memory:")
    try:
        _register_graph(con, nodes, edges)
        cluster_correlation_leiden(con, "t_nodes", "t_edges", output_table="t_out", threshold_match_weight=2.0, must_link_pairs=ml_pairs, seed=42)
        cmap = _cluster_map(con)
        for u, v in ml_pairs:
            assert cmap[u] == cmap[v]
    finally:
        con.close()


def test_cannot_link_takes_precedence_over_must_link() -> None:
    nodes = ["a", "b", "c", "d"]
    edges = [("a", "b", 10.0), ("b", "c", 10.0), ("c", "d", 10.0), ("a", "c", 10.0), ("a", "d", 10.0), ("b", "d", 10.0)]
    con = duckdb.connect(":memory:")
    try:
        _register_graph(con, nodes, edges)
        cluster_correlation_leiden(con, "t_nodes", "t_edges", output_table="t_out", threshold_match_weight=0.0, must_link_pairs=[("a", "b"), ("b", "c")], cannot_link_pairs=[("a", "b")], seed=42)
        cmap = _cluster_map(con)
        assert cmap["a"] != cmap["b"]
        assert cmap["b"] == cmap["c"]
    finally:
        con.close()


def test_oom_fallback_to_connected_components_and_cl_guard() -> None:
    left = [f"a{i}" for i in range(4)]
    right = [f"b{i}" for i in range(4)]
    nodes = left + right
    edges = [(left[i], left[j], 8.0) for i in range(4) for j in range(i + 1, 4)]
    edges += [(right[i], right[j], 8.0) for i in range(4) for j in range(i + 1, 4)]
    edges.append((left[-1], right[0], 0.1))

    con = duckdb.connect(":memory:")
    try:
        _register_graph(con, nodes, edges)
        # Node cap fallback -> stays single CC
        cluster_correlation_leiden(con, "t_nodes", "t_edges", output_table="out_node_cap", threshold_match_weight=0.0, max_component_nodes=5, seed=42)
        assert len(set(_cluster_map(con, "out_node_cap").values())) == 1

        # Edge cap fallback -> stays single CC
        cluster_correlation_leiden(con, "t_nodes", "t_edges", output_table="out_edge_cap", threshold_match_weight=0.0, max_component_edges=5, seed=42)
        assert len(set(_cluster_map(con, "out_edge_cap").values())) == 1

        # Node cap fallback STILL honors Cannot-Link separation AND non-conflicting Must-Link cohesion
        cluster_correlation_leiden(con, "t_nodes", "t_edges", output_table="out_node_cap_cl", threshold_match_weight=0.0, max_component_nodes=5, cannot_link_pairs=[("a0", "b1")], must_link_pairs=[("b0", "b1")], seed=42)
        cmap_cl = _cluster_map(con, "out_node_cap_cl")
        assert cmap_cl["a0"] != cmap_cl["b1"]
        assert cmap_cl["b0"] == cmap_cl["b1"]
    finally:
        con.close()


def test_negative_weight_pair_at_negative_threshold_splits_unless_must_link() -> None:
    con = duckdb.connect(":memory:")
    try:
        _register_graph(con, ["a", "b"], [("a", "b", -1.5)])
        cluster_correlation_leiden(con, "t_nodes", "t_edges", output_table="out_split", threshold_match_weight=-2.0, seed=42)
        cmap_split = _cluster_map(con, "out_split")
        assert cmap_split["a"] != cmap_split["b"]

        cluster_correlation_leiden(con, "t_nodes", "t_edges", output_table="out_ml", threshold_match_weight=-2.0, must_link_pairs=[("a", "b")], seed=42)
        cmap_ml = _cluster_map(con, "out_ml")
        assert cmap_ml["a"] == cmap_ml["b"]
    finally:
        con.close()


def test_materialize_output_replaces_existing_view() -> None:
    con = duckdb.connect(":memory:")
    try:
        _register_graph(con, ["n1", "n2", "n3"], [("n1", "n2", 6.0)])
        con.execute("CREATE OR REPLACE VIEW hydrated_clusters AS SELECT 'old' AS cluster_id, 'n1' AS unique_id")
        cluster_correlation_leiden(con, "t_nodes", "t_edges", output_table="hydrated_clusters", threshold_match_weight=0.0, seed=42)
        cmap = _cluster_map(con, "hydrated_clusters")
        assert cmap["n1"] == cmap["n2"]
        assert cmap["n3"] != cmap["n1"]
    finally:
        con.close()


def test_multisource_schema_empty_edges_and_validation() -> None:
    con = duckdb.connect(":memory:")
    try:
        con.register("ms_nodes", pa.table({"unique_id": pa.array([1, 2, 1, 2], type=pa.int64()), "source_dataset": pa.array(["src_a", "src_a", "src_b", "src_b"], type=pa.string())}))
        con.register(
            "ms_edges",
            pa.table(
                {
                    "unique_id_l": pa.array([1, 1], type=pa.int64()),
                    "source_dataset_l": pa.array(["src_a", "src_a"], type=pa.string()),
                    "unique_id_r": pa.array([1, 2], type=pa.int64()),
                    "source_dataset_r": pa.array(["src_b", "src_b"], type=pa.string()),
                    "match_weight": pa.array([6.0, -3.0], type=pa.float64()),
                }
            ),
        )
        cluster_correlation_leiden(con, "ms_nodes", "ms_edges", output_table="ms_out", threshold_match_weight=0.0, seed=42)
        cols = [str(r[0]) for r in con.execute("DESCRIBE ms_out").fetchall()]
        assert cols == ["cluster_id", "unique_id", "source_dataset"]
        rows = con.execute("SELECT source_dataset, unique_id, cluster_id FROM ms_out ORDER BY 1, 2").fetchall()
        by_key = {(str(s), int(u)): str(c) for s, u, c in rows}
        assert by_key[("src_a", 1)] == by_key[("src_b", 1)]
        assert by_key[("src_a", 2)] != by_key[("src_a", 1)]
        assert by_key[("src_b", 2)] != by_key[("src_a", 1)]

        # High threshold yields zero positive edges -> all singletons
        cluster_correlation_leiden(con, "ms_nodes", "ms_edges", output_table="ms_empty", threshold_match_weight=50.0, seed=42)
        assert len({str(r[0]) for r in con.execute("SELECT cluster_id FROM ms_empty").fetchall()}) == 4

        with pytest.raises(ValueError, match="threshold_match_weight"):
            cluster_correlation_leiden(con, "ms_nodes", "ms_edges", output_table="ms_bad", threshold_match_weight=float("nan"))
        with pytest.raises(ValueError, match="resolution"):
            cluster_correlation_leiden(con, "ms_nodes", "ms_edges", output_table="ms_bad", resolution=-0.1)
        with pytest.raises(ValueError, match="n_iterations"):
            cluster_correlation_leiden(con, "ms_nodes", "ms_edges", output_table="ms_bad", n_iterations=0)
        with pytest.raises(ValueError, match="max_component_nodes"):
            cluster_correlation_leiden(con, "ms_nodes", "ms_edges", output_table="ms_bad", max_component_nodes=0)
    finally:
        con.close()


def test_cluster_request_schema_accepts_correlation_clustering() -> None:
    req = ClusterRequest(method="correlation_clustering", threshold_match_weight=-2.0)
    assert req.method == "correlation_clustering"
    assert ClusterRequest().method is None
    with pytest.raises(ValidationError, match="correlation_clustering"):
        ClusterRequest(method="invalid_method")  # type: ignore[arg-type]


def _make_job_ctx(store: ProjectStore, job_id: str, params: dict[str, Any]) -> Any:
    ctx = MagicMock(store=store, job_id=job_id, params=params)
    ctx.is_checkpoint_done.return_value = False
    ctx.is_cancelled.return_value = False
    ctx.get_duckdb_cursor.side_effect = store.get_duckdb_cursor
    return ctx


def test_fake_1000_low_threshold_improves_bcubed_f1_over_cc(tmp_path: Path) -> None:
    proj_dir = tmp_path / "corr_fake_1000"
    with ProjectStore.open_project(proj_dir) as store:
        load_res = load_project_dataset("fake_1000", store=store)
        run_training_job(_make_job_ctx(store, "em_f1k", {"kind": "em", "seed": 42}))
        run_predict_job(_make_job_ctx(store, "pred_f1k", {"mode": "full", "score_floor": -4.0, "seed": 42}))
        con = store.get_duckdb_cursor()
        cfg = store.read_config()
        input_tables = resolve_input_tables(con, cfg)
        src_name = load_res.sources[0]
        src_tbl = f'"src_{src_name}"'
        scored_files = sorted(proj_dir.glob("pairs/*/scored/v1/*.parquet"))
        pq_sql = ", ".join(sql_str(p) for p in scored_files)
        con.execute(f"CREATE OR REPLACE VIEW scored_f1k AS SELECT * FROM read_parquet([{pq_sql}])")
        con.execute(f"CREATE OR REPLACE TEMP TABLE nodes_f1k AS SELECT DISTINCT unique_id FROM {src_tbl}")

        cluster_predictions(con, scored_table="scored_f1k", threshold_match_weight=-2.0, output_table="cl_cc", single_best_links=False, input_tables=list(input_tables.values()), cfg=cfg)
        cluster_correlation_leiden(con, "nodes_f1k", "scored_f1k", output_table="cl_corr", threshold_match_weight=-2.0, seed=42)

        b3_cc = compute_bcubed_metrics(con, clustered_table="cl_cc", truth_table=f"src_{src_name}", truth_col="cluster", cfg=cfg)
        b3_corr = compute_bcubed_metrics(con, clustered_table="cl_corr", truth_table=f"src_{src_name}", truth_col="cluster", cfg=cfg)
        assert b3_corr["b3_f1"] > b3_cc["b3_f1"] + 0.01
