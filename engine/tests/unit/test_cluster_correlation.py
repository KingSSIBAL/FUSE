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
from tests.conftest import capped_examples

if TYPE_CHECKING:
    from pathlib import Path


def _register_graph(con: duckdb.DuckDBPyConnection, nodes: list[str], edges: list[tuple[str, str, float]]) -> None:
    con.register("t_nodes", pa.table({"unique_id": pa.array(nodes, type=pa.string())}))
    con.register(
        "t_edges",
        pa.table(
            {
                "unique_id_l": pa.array([e[0] for e in edges], type=pa.string()),
                "unique_id_r": pa.array([e[1] for e in edges], type=pa.string()),
                "match_weight": pa.array([e[2] for e in edges], type=pa.float64()),
            }
        ),
    )


def _cluster_map(con: duckdb.DuckDBPyConnection, table: str = "t_out") -> dict[str, str]:
    rows = con.execute(f"SELECT CAST(unique_id AS VARCHAR), CAST(cluster_id AS VARCHAR) FROM {table}").fetchall()
    return {str(u): str(c) for u, c in rows}


def test_constraints_consistent_ml_gather_and_atomic_block_splits() -> None:
    """Cover _consistent_ml_components, _gather_consistent_ml_components, and atomic block splits in _split_conflicting_cluster."""
    from fused_engine.cluster.correlation import constraints as cc_constraints

    # 1) _consistent_ml_components: skip internally-CL-violating ML comp, keep later valid ML comp (even if 1 endpoint has external CL)
    ok_comp, ok_groups = cc_constraints._consistent_ml_components(
        {("a1", "a2"), ("m1", "m2")}, {("a1", "a2"), ("m1", "z_out")}
    )
    assert set(ok_comp) == {"m1", "m2"}
    assert len(ok_groups) == 1
    assert next(iter(ok_groups.values())) == {"m1", "m2"}

    # 2) _gather_consistent_ml_components: empty ok_groups, single-present skip BEFORE split, len(present)==0, majority overlap, tie-break, empty drop
    orig = [["a", "b"], ["c"]]
    assert cc_constraints._gather_consistent_ml_components(orig, {}) is orig
    assert cc_constraints._gather_consistent_ml_components([["a", "b"], ["c"]], {0: {"a", "b"}}) == [["a", "b"], ["c"]]
    assert cc_constraints._gather_consistent_ml_components([["a", "b"]], {0: {"missing"}}) == [["a", "b"]]
    gathered_maj = cc_constraints._gather_consistent_ml_components(
        [["a_small", "m1"], ["z_big", "m2", "m3"], ["solo"]], {0: {"solo"}, 1: {"m1", "m2", "m3"}}
    )
    assert gathered_maj == [["a_small"], ["m1", "m2", "m3", "z_big"], ["solo"]]
    gathered_tie = cc_constraints._gather_consistent_ml_components(
        [["b_tie", "m1"], ["a_tie", "m2"], ["m3"]], {0: {"m1", "m2", "m3"}}
    )
    assert gathered_tie == [["b_tie"], ["a_tie", "m1", "m2", "m3"]]

    # 3) _split_conflicting_cluster: non-interned cu/cv (kills == -> is/<=), missing w_adj defaults (kills 0.0 -> 1.0), block[0] vs block[-1]
    cu_val = int("1000")
    cv_val = int("2000")
    w_adj: dict[str, dict[str, float]] = {
        "free_to_v": {"a": 1.0, "b": 5.0},
        "free_to_u": {"a": 5.0, "b": 1.0},
        "u_sib": {"b": 99.0},
        "v_sib": {"a": 99.0},
        "m1": {"b": 0.5},
        "m2": {"a": 0.5},
        "a0": {"a": 1.0, "b": 1.0},
        "z9": {"a": 0.0, "b": 0.0},
        "z0": {"a": 1.0, "b": 1.0},
        "z1": {"a": 0.0, "b": 0.0},
    }
    side_u, side_v = cc_constraints._split_conflicting_cluster(
        ["a", "b", "free_to_v", "free_to_u", "u_sib", "v_sib", "m1", "m2", "a0", "z9", "z0", "z1"],
        "a",
        "b",
        w_adj,
        {
            "a": cu_val,
            "b": cv_val,
            "u_sib": int("1000"),
            "v_sib": int("2000"),
            "m1": 0,
            "m2": 1,
            "a0": 2,
            "z9": 2,
            "z0": 3,
            "z1": 3,
        },
    )
    assert side_u == ["a", "a0", "free_to_u", "m2", "u_sib", "z9"]
    assert side_v == ["b", "free_to_v", "m1", "v_sib", "z0", "z1"]
    assert cc_constraints._split_conflicting_cluster(["a", "b", "free_to_v", "free_to_u"], "a", "b", w_adj, {}) == (
        ["a", "free_to_u"],
        ["b", "free_to_v"],
    )
    assert cc_constraints._split_conflicting_cluster(
        ["a", "b", "x1", "x2"], "a", "b", {"x1": {"a": 2.0, "b": 0.0}, "x2": {"a": 0.0, "b": 3.0}}, {"x1": 0, "x2": 0}
    ) == (["a"], ["b", "x1", "x2"])

    # 4) End-to-end _apply_constraints gathers split consistent ML before CL repair, and handles cu==None/cv==None free nodes
    repaired = cc_constraints._apply_constraints(
        [["a", "m1", "b"], ["m2"]], {("m1", "m2")}, {("a", "b")}, [("m1", "a", 1.0), ("m2", "b", 4.0), ("a", "b", 9.0)]
    )
    assert sorted(repaired) == [["a"], ["b", "m1", "m2"]]


def test_validation_boundaries_and_schema_edge_cases() -> None:
    con = duckdb.connect(":memory:")
    try:
        # Null unique_ids, self-loops, NaN/Inf/NULL weights, duplicate & reversed edges (MAX wins), and partial multisource columns
        con.register(
            "e_nodes",
            pa.table(
                {
                    "unique_id": pa.array(["a", "b", "c", None], type=pa.string()),
                    "source_dataset": pa.array(["S1", "S1", "S1", "S1"], type=pa.string()),
                }
            ),
        )
        con.register(
            "e_edges",
            pa.table(
                {
                    "unique_id_l": pa.array(["a", "b", "a", "b", "c", None], type=pa.string()),
                    "unique_id_r": pa.array(["b", "a", "a", "c", "a", "a"], type=pa.string()),
                    "match_weight": pa.array([-5.0, 4.0, 99.0, float("nan"), float("inf"), 10.0], type=pa.float64()),
                }
            ),
        )
        # PR43-71: resolution=0.0 removes unobserved-pair repulsion and is rejected
        with pytest.raises(ValueError, match="resolution"):
            cluster_correlation_leiden(
                con, "e_nodes", "e_edges", output_table="t_out_bad", threshold_match_weight=0.0, resolution=0.0, seed=42
            )
        # Positive resolution, n_iterations=1, max_component_nodes=1, max_component_edges=1 are valid boundaries;
        # PR43-49: NaN/Inf weights are excluded rather than coerced to 0.0, so 'c' does not merge into {a, b}.
        cluster_correlation_leiden(
            con,
            "e_nodes",
            "e_edges",
            output_table="t_out",
            threshold_match_weight=0.0,
            resolution=0.25,
            n_iterations=1,
            max_component_nodes=1,
            max_component_edges=1,
            seed=42,
        )
        non_null_rows = con.execute("SELECT unique_id, cluster_id FROM t_out WHERE unique_id IS NOT NULL").fetchall()
        cmap = {str(u): str(c) for u, c in non_null_rows}
        assert set(cmap) == {"a", "b", "c"}
        assert cmap["a"] == cmap["b"]
        assert cmap["c"] != cmap["a"]
        assert con.execute("SELECT cluster_id FROM t_out WHERE unique_id IS NULL").fetchone() == (None,)

        # Non-finite NaN/Inf weights remain excluded at positive threshold 0.1 as well
        cluster_correlation_leiden(
            con, "e_nodes", "e_edges", output_table="t_pos", threshold_match_weight=0.1, resolution=0.25, seed=42
        )
        cmap_pos = {
            str(u): str(c)
            for u, c in con.execute("SELECT unique_id, cluster_id FROM t_pos WHERE unique_id IS NOT NULL").fetchall()
        }
        assert cmap_pos["a"] == cmap_pos["b"]
        assert cmap_pos["c"] != cmap_pos["a"]

        for pattern, bad_kw in (
            ("threshold_match_weight", {"threshold_match_weight": float("inf")}),
            ("threshold_match_weight", {"threshold_match_weight": float("-inf")}),
            ("resolution", {"resolution": float("nan")}),
            ("resolution", {"resolution": float("inf")}),
            ("resolution", {"resolution": -0.01}),
            ("n_iterations", {"n_iterations": 0}),
            ("max_component_nodes", {"max_component_nodes": 0}),
            ("max_component_edges", {"max_component_edges": 0}),
        ):
            with pytest.raises(ValueError, match=pattern):
                cluster_correlation_leiden(con, "e_nodes", "e_edges", output_table="t_bad", **bad_kw)
    finally:
        con.close()


def test_cpm_resolution_and_constraint_override_weights() -> None:
    con = duckdb.connect(":memory:")
    try:
        # 2 nodes with small positive weight (0.3) at negative threshold (-0.1) and resolution=0.25:
        # CPM weight must be w + resolution (net +0.3 > 0 => merged), NOT w - resolution (net -0.2 < 0 => split).
        _register_graph(con, ["a", "b"], [("a", "b", 0.3)])
        cluster_correlation_leiden(
            con, "t_nodes", "t_edges", output_table="t_cpm2", threshold_match_weight=-0.1, resolution=0.25, seed=42
        )
        c2 = _cluster_map(con, "t_cpm2")
        assert c2["a"] == c2["b"]

        # 3-node triangle with weak 0.3 edges at resolution=0.25 stays merged; default resolution=0.25 splits sparse 4-path with w=0.05
        _register_graph(con, ["p0", "p1", "p2", "p3"], [("p0", "p1", 0.05), ("p1", "p2", 0.05), ("p2", "p3", 0.05)])
        cluster_correlation_leiden(
            con, "t_nodes", "t_edges", output_table="t_sparse", threshold_match_weight=0.0, seed=42
        )
        cs = _cluster_map(con, "t_sparse")
        assert len(set(cs.values())) >= 2

        # ML overrides strong negative edge regardless of node ordering; CL overrides strong positive edge
        _register_graph(
            con, ["n0", "n1", "n2"], [("n0", "n1", -12_000.0), ("n1", "n2", 12_000.0), ("n0", "n2", 12_000.0)]
        )
        cluster_correlation_leiden(
            con,
            "t_nodes",
            "t_edges",
            output_table="t_ov",
            threshold_match_weight=-20_000.0,
            must_link_pairs=[("n1", "n0"), ("n0", "n0"), ("n0", "missing")],
            cannot_link_pairs=[("n2", "n1")],
            seed=42,
        )
        cov = _cluster_map(con, "t_ov")
        assert cov["n0"] == cov["n1"]
        assert cov["n1"] != cov["n2"]
    finally:
        con.close()


def test_cannot_link_split_tiebreak_ml_priority_and_cluster_conflict() -> None:
    con = duckdb.connect(":memory:")
    try:
        # Trigger edge-cap fallback so cc_edges are passed to _apply_constraints -> _enforce_cannot_links -> _prefer_side_u
        # CL between ("b", "y"):
        # - "z" has higher weight to "b" (5.0 vs 1.0) -> joins "b" despite "z" > "y"
        # - "a" has higher weight to "y" (5.0 vs 1.0) -> joins "y" despite "a" < "y"
        # - "m" has equal weight (2.0 == 2.0) and "m" < "y" -> joins "b"
        # - "z2" has equal weight (2.0 == 2.0) and "z2" > "y" -> joins "y"
        nodes = ["a", "b", "m", "y", "z", "z2"]
        edges = [
            ("b", "y", 9.0),
            ("z", "b", 5.0),
            ("z", "y", 1.0),
            ("a", "b", 1.0),
            ("a", "y", 5.0),
            ("m", "b", 2.0),
            ("m", "y", 2.0),
            ("z2", "b", 2.0),
            ("z2", "y", 2.0),
        ]
        _register_graph(con, nodes, edges)
        cluster_correlation_leiden(
            con,
            "t_nodes",
            "t_edges",
            output_table="t_tie",
            threshold_match_weight=0.0,
            cannot_link_pairs=[("b", "y")],
            max_component_edges=3,
            seed=42,
        )
        ctie = _cluster_map(con, "t_tie")
        assert ctie["b"] != ctie["y"]
        assert ctie["z"] == ctie["b"]
        assert ctie["m"] == ctie["b"]
        assert ctie["a"] == ctie["y"]
        assert ctie["z2"] == ctie["y"]

        # ML component priority during CL split: ML(a, c) pulls "c" to "a" even though w(c, b) > w(c, a);
        # ML(b, d) pulls "d" to "b" even though w(d, a) > w(d, b).
        _register_graph(
            con,
            ["a", "b", "c", "d"],
            [("a", "b", 9.0), ("c", "b", 8.0), ("c", "a", 1.0), ("d", "a", 8.0), ("d", "b", 1.0)],
        )
        cluster_correlation_leiden(
            con,
            "t_nodes",
            "t_edges",
            output_table="t_ml_prio",
            threshold_match_weight=0.0,
            cannot_link_pairs=[("a", "b")],
            must_link_pairs=[("a", "c"), ("b", "d")],
            max_component_edges=2,
            seed=42,
        )
        cprio = _cluster_map(con, "t_ml_prio")
        assert cprio["a"] == cprio["c"]
        assert cprio["b"] == cprio["d"]
        assert cprio["a"] != cprio["b"]

        # 1) Consistent ML(b, d) + CL(a, c) IS satisfiable: atomic ML repair preserves ML(b, d) while separating CL(a, c)
        _register_graph(
            con,
            ["a", "b", "c", "d"],
            [("a", "c", 9.0), ("b", "a", 8.0), ("b", "c", 1.0), ("d", "c", 8.0), ("d", "a", 1.0)],
        )
        cluster_correlation_leiden(
            con,
            "t_nodes",
            "t_edges",
            output_table="t_conflict",
            threshold_match_weight=0.0,
            cannot_link_pairs=[("a", "c")],
            must_link_pairs=[("b", "d")],
            max_component_edges=2,
            seed=42,
        )
        cconf = _cluster_map(con, "t_conflict")
        assert cconf["a"] != cconf["c"]
        assert cconf["b"] == cconf["d"]

        # 1b) Truly contradictory ML component: ML(a, b), ML(b, c) with CL(a, c) -> CL strictly wins!
        cluster_correlation_leiden(
            con,
            "t_nodes",
            "t_edges",
            output_table="t_contra",
            threshold_match_weight=0.0,
            cannot_link_pairs=[("a", "c")],
            must_link_pairs=[("a", "b"), ("b", "c")],
            max_component_edges=2,
            seed=42,
        )
        ccontra = _cluster_map(con, "t_contra")
        assert ccontra["a"] != ccontra["c"]

        # 2) Non-conflicting ML recovery: CL(a, b) & CL(b, c) split [a, b, c] into [a], [b], [c]; ML(a, c) has no conflict so [a] and [c] merge
        _register_graph(con, ["a", "b", "c"], [("a", "b", 9.0), ("b", "c", 9.0), ("a", "c", 1.0)])
        cluster_correlation_leiden(
            con,
            "t_nodes",
            "t_edges",
            output_table="t_recover",
            threshold_match_weight=0.0,
            cannot_link_pairs=[("a", "b"), ("b", "c")],
            must_link_pairs=[("a", "c")],
            max_component_edges=2,
            seed=42,
        )
        crec = _cluster_map(con, "t_recover")
        assert crec["a"] == crec["c"]
        assert crec["b"] != crec["a"]
    finally:
        con.close()


def test_multisource_whitespace_case_and_all_singletons() -> None:
    con = duckdb.connect(":memory:")
    try:
        con.register(
            "ms_n",
            pa.table(
                {
                    "unique_id": pa.array([1, 2], type=pa.int64()),
                    "source_dataset": pa.array(["  SRC_A ", "src_b"], type=pa.string()),
                }
            ),
        )
        con.register(
            "ms_e",
            pa.table(
                {
                    "unique_id_l": pa.array([1], type=pa.int64()),
                    "source_dataset_l": pa.array(["src_a"], type=pa.string()),
                    "unique_id_r": pa.array([2], type=pa.int64()),
                    "source_dataset_r": pa.array(["SRC_B  "], type=pa.string()),
                    "match_weight": pa.array([5.0], type=pa.float64()),
                }
            ),
        )
        cluster_correlation_leiden(con, "ms_n", "ms_e", output_table="ms_norm", threshold_match_weight=0.0, seed=42)
        rows = con.execute("SELECT unique_id, cluster_id FROM ms_norm ORDER BY unique_id").fetchall()
        assert rows[0][1] == rows[1][1]

        # Negative threshold: above-threshold edge (-0.5 >= -1.0) merges (excess +0.5 > 0); sub-threshold (-1.5 < -1.0) stays split
        _register_graph(
            con, ["u1", "u2", "u3", "u4", "u5", "u6"], [("u1", "u2", -0.5), ("u3", "u4", 5.0), ("u5", "u6", -1.5)]
        )
        cluster_correlation_leiden(
            con, "t_nodes", "t_edges", output_table="t_neg2", threshold_match_weight=-1.0, seed=42
        )
        cneg = _cluster_map(con, "t_neg2")
        assert cneg["u1"] == cneg["u2"]
        assert cneg["u3"] == cneg["u4"]
        assert cneg["u5"] != cneg["u6"]
    finally:
        con.close()


def test_leiden_directed_resolution_cweight_boundaries_and_fallback_exact_limits() -> None:
    con = duckdb.connect(":memory:")
    try:
        # 1) Undirected CPM vs directed=True mutant: 2 nodes with w=0.2, resolution=0.5 => net +0.2 > 0 (merged), directed would be -0.3 (split)
        _register_graph(con, ["a", "b"], [("a", "b", 0.2)])
        cluster_correlation_leiden(
            con, "t_nodes", "t_edges", output_table="t_dir", threshold_match_weight=-0.1, resolution=0.5, seed=42
        )
        cdir = _cluster_map(con, "t_dir")
        assert cdir["a"] == cdir["b"]

        # 2) Default resolution (0.25 vs 1.25 mutant): 3-path w=0.5 stays merged at 0.25 (+0.75) vs splits at 1.25 (-0.25)
        _register_graph(con, ["p0", "p1", "p2"], [("p0", "p1", 0.5), ("p1", "p2", 0.5)])
        cluster_correlation_leiden(
            con, "t_nodes", "t_edges", output_table="t_def_res", threshold_match_weight=0.0, seed=42
        )
        cdres = _cluster_map(con, "t_def_res")
        assert cdres["p0"] == cdres["p1"] == cdres["p2"]

        # 3) ML overwrite & c_weight scaling above _MIN_CONSTRAINT_WEIGHT (kills iu<iv->iu>iv and abs_sum mutants via 3rd node d)
        _register_graph(
            con,
            ["a", "b", "c", "d"],
            [
                ("a", "b", -100_000.0),
                ("a", "c", 12_000.0),
                ("b", "c", -11_000.0),
                ("c", "d", 500.0),
                ("b", "d", -600.0),
            ],
        )
        cluster_correlation_leiden(
            con,
            "t_nodes",
            "t_edges",
            output_table="t_cw",
            threshold_match_weight=0.0,
            resolution=1.0,
            must_link_pairs=[("a", "b")],
            seed=42,
        )
        ccw = _cluster_map(con, "t_cw")
        assert ccw["a"] == ccw["b"] == ccw["c"]
        assert ccw["d"] != ccw["a"]

        # 4) _enforce_must_links merge (iu != iv, lo < hi, conflict check) + _prefer_side_u cu==cv fallback
        _register_graph(
            con,
            ["a", "b", "c", "x"],
            [("a", "b", 9.0), ("b", "c", 8.0), ("a", "c", 1.0), ("a", "x", 9.0), ("b", "x", 1.0)],
        )
        cluster_correlation_leiden(
            con,
            "t_nodes",
            "t_edges",
            output_table="t_ml_merge",
            threshold_match_weight=0.0,
            cannot_link_pairs=[("a", "b"), ("b", "c")],
            must_link_pairs=[("a", "x"), ("b", "x"), ("a", "c")],
            max_component_edges=2,
            seed=42,
        )
        cmlm = _cluster_map(con, "t_ml_merge")
        assert cmlm["a"] == cmlm["c"] == cmlm["x"]
        assert cmlm["b"] != cmlm["a"]

        # 5) _prefer_side_u cn==cv vs cn>=cv when cn=1 > cv=0 and cu=None
        _register_graph(
            con,
            ["a", "b", "d", "z", "z2"],
            [
                ("a", "b", 9.0),
                ("b", "d", 1.0),
                ("a", "d", 1.0),
                ("z", "a", 8.0),
                ("z", "b", 1.0),
                ("z2", "a", 8.0),
                ("z2", "b", 1.0),
            ],
        )
        cluster_correlation_leiden(
            con,
            "t_nodes",
            "t_edges",
            output_table="t_cncv",
            threshold_match_weight=0.0,
            cannot_link_pairs=[("a", "b")],
            must_link_pairs=[("b", "d"), ("z", "z2")],
            max_component_edges=2,
            seed=42,
        )
        ccncv = _cluster_map(con, "t_cncv")
        assert ccncv["z"] == ccncv["z2"] == ccncv["a"]
        assert ccncv["b"] == ccncv["d"]
        assert ccncv["a"] != ccncv["b"]

        # 6) Exact boundary == max_component_nodes and == max_component_edges run Leiden (not CC fallback), and > fallback uses grp[0]
        left, right = ["a0", "a1", "a2"], ["b0", "b1", "b2"]
        b_edges = [(left[i], left[j], 8.0) for i in range(3) for j in range(i + 1, 3)]
        b_edges += [(right[i], right[j], 8.0) for i in range(3) for j in range(i + 1, 3)]
        b_edges.append(("a2", "b0", 0.1))
        _register_graph(con, left + right, b_edges)

        cluster_correlation_leiden(
            con,
            "t_nodes",
            "t_edges",
            output_table="t_exact_lim",
            threshold_match_weight=0.0,
            max_component_nodes=6,
            max_component_edges=7,
            seed=42,
        )
        cex = _cluster_map(con, "t_exact_lim")
        assert cex["a0"] == cex["a1"] == cex["a2"] == "a0"
        assert cex["b0"] == cex["b1"] == cex["b2"] == "b0"
        assert cex["a0"] != cex["b0"]

        cluster_correlation_leiden(
            con,
            "t_nodes",
            "t_edges",
            output_table="t_over_nodes",
            threshold_match_weight=0.0,
            max_component_nodes=5,
            seed=42,
        )
        covn = _cluster_map(con, "t_over_nodes")
        assert set(covn.values()) == {"a0"}
    finally:
        con.close()


def test_leiden_cl_objective_reverse_ml_merge_and_fastpath_guard() -> None:
    con = duckdb.connect(":memory:")
    try:
        # 7) cl_in inside Leiden vs greedy _enforce_cannot_links: Leiden keeps strong (c, d) intact as {c, d, x} + {a}
        _register_graph(
            con,
            ["a", "c", "d", "x"],
            [("a", "x", 10.0), ("c", "a", 2.1), ("c", "x", 2.0), ("d", "x", 3.0), ("d", "a", 0.5), ("c", "d", 10.0)],
        )
        cluster_correlation_leiden(
            con,
            "t_nodes",
            "t_edges",
            output_table="t_cl_leiden",
            threshold_match_weight=0.0,
            cannot_link_pairs=[("a", "x")],
            seed=42,
        )
        ccll = _cluster_map(con, "t_cl_leiden")
        assert ccll["c"] == ccll["d"] == ccll["x"]
        assert ccll["a"] != ccll["c"]

        # 8) _enforce_must_links reverse cluster order (iu > iv)
        _register_graph(
            con,
            ["0", "1", "a", "c", "z"],
            [
                ("0", "1", 9.0),
                ("0", "a", 8.0),
                ("1", "a", 1.0),
                ("1", "c", 8.0),
                ("0", "c", 1.0),
                ("z", "0", 9.0),
                ("z", "1", 1.0),
            ],
        )
        cluster_correlation_leiden(
            con,
            "t_nodes",
            "t_edges",
            output_table="t_ml_rev",
            threshold_match_weight=0.0,
            cannot_link_pairs=[("0", "1"), ("0", "a")],
            must_link_pairs=[("a", "c"), ("0", "z"), ("1", "z")],
            max_component_edges=2,
            seed=42,
        )
        crev = _cluster_map(con, "t_ml_rev")
        assert crev["1"] == crev["a"] == crev["c"]
        assert crev["0"] == crev["z"]
        assert crev["0"] != crev["1"]

        # 9) Missing-edge default excess 0.0 (vs +/-1.0 mutant) in _prefer_side_u; x keeps component connected after CL subtraction
        _register_graph(
            con,
            ["a", "b", "n1", "n2", "p", "q", "x"],
            [
                ("a", "x", 9.0),
                ("x", "b", 9.0),
                ("q", "a", 0.5),
                ("p", "b", 0.5),
                ("n1", "x", 1.0),
                ("n2", "x", 1.0),
                ("n1", "a", -1.5),
                ("n2", "b", -1.5),
            ],
        )
        cluster_correlation_leiden(
            con,
            "t_nodes",
            "t_edges",
            output_table="t_def0",
            threshold_match_weight=-1.0,
            cannot_link_pairs=[("a", "b")],
            max_component_edges=2,
            seed=42,
        )
        cdef0 = _cluster_map(con, "t_def0")
        assert cdef0["q"] == cdef0["n2"] == cdef0["a"]
        assert cdef0["p"] == cdef0["n1"] == cdef0["b"]
        assert cdef0["a"] != cdef0["b"]

        # 10) _prefer_side_u cn < cv (kills cn == cv -> cn <= cv)
        _register_graph(
            con,
            ["a0", "a1", "c", "d", "e"],
            [
                ("c", "d", 9.0),
                ("d", "e", 9.0),
                ("c", "e", 1.0),
                ("a0", "c", 8.0),
                ("a0", "d", 1.0),
                ("a1", "c", 8.0),
                ("a1", "d", 1.0),
            ],
        )
        cluster_correlation_leiden(
            con,
            "t_nodes",
            "t_edges",
            output_table="t_cn_lt_cv",
            threshold_match_weight=0.0,
            cannot_link_pairs=[("c", "d")],
            must_link_pairs=[("a0", "a1"), ("d", "e")],
            max_component_edges=2,
            seed=42,
        )
        clt = _cluster_map(con, "t_cn_lt_cv")
        assert clt["a0"] == clt["a1"] == clt["c"]
        assert clt["d"] == clt["e"]
        assert clt["c"] != clt["d"]

        # 11) 3-node weak component must NOT hit len<=2 fast-path
        _register_graph(con, ["s0", "s1", "s2"], [("s0", "s1", 0.1), ("s1", "s2", 0.1)])
        cluster_correlation_leiden(
            con, "t_nodes", "t_edges", output_table="t_3weak", threshold_match_weight=0.0, resolution=1.0, seed=42
        )
        c3w = _cluster_map(con, "t_3weak")
        assert len(set(c3w.values())) >= 2
    finally:
        con.close()


def test_cannot_link_takes_precedence_over_must_link() -> None:
    nodes = ["a", "b", "c", "d"]
    edges = [("a", "b", 10.0), ("b", "c", 10.0), ("c", "d", 10.0), ("a", "c", 10.0), ("a", "d", 10.0), ("b", "d", 10.0)]
    con = duckdb.connect(":memory:")
    try:
        _register_graph(con, nodes, edges)
        cluster_correlation_leiden(
            con,
            "t_nodes",
            "t_edges",
            output_table="t_out",
            threshold_match_weight=0.0,
            must_link_pairs=[("a", "b"), ("b", "c")],
            cannot_link_pairs=[("a", "b")],
            seed=42,
        )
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
        cluster_correlation_leiden(
            con,
            "t_nodes",
            "t_edges",
            output_table="out_node_cap",
            threshold_match_weight=0.0,
            max_component_nodes=5,
            seed=42,
        )
        assert len(set(_cluster_map(con, "out_node_cap").values())) == 1

        # Edge cap fallback -> stays single CC
        cluster_correlation_leiden(
            con,
            "t_nodes",
            "t_edges",
            output_table="out_edge_cap",
            threshold_match_weight=0.0,
            max_component_edges=5,
            seed=42,
        )
        assert len(set(_cluster_map(con, "out_edge_cap").values())) == 1

        # Node cap fallback STILL honors Cannot-Link separation AND non-conflicting Must-Link cohesion
        cluster_correlation_leiden(
            con,
            "t_nodes",
            "t_edges",
            output_table="out_node_cap_cl",
            threshold_match_weight=0.0,
            max_component_nodes=5,
            cannot_link_pairs=[("a0", "b1")],
            must_link_pairs=[("b0", "b1")],
            seed=42,
        )
        cmap_cl = _cluster_map(con, "out_node_cap_cl")
        assert cmap_cl["a0"] != cmap_cl["b1"]
        assert cmap_cl["b0"] == cmap_cl["b1"]
    finally:
        con.close()


def test_negative_weight_pair_at_negative_threshold_splits_unless_must_link() -> None:
    con = duckdb.connect(":memory:")
    try:
        # Above-threshold negative weight (-1.5 >= -2.0 -> excess +0.5 > 0) merges
        _register_graph(con, ["a", "b"], [("a", "b", -1.5)])
        cluster_correlation_leiden(
            con, "t_nodes", "t_edges", output_table="out_merge", threshold_match_weight=-2.0, seed=42
        )
        cmap_merge = _cluster_map(con, "out_merge")
        assert cmap_merge["a"] == cmap_merge["b"]

        # Sub-threshold negative weight (-2.5 < -2.0 -> excess -0.5 < 0) splits unless must-link
        _register_graph(con, ["a", "b"], [("a", "b", -2.5)])
        cluster_correlation_leiden(
            con, "t_nodes", "t_edges", output_table="out_split", threshold_match_weight=-2.0, seed=42
        )
        cmap_split = _cluster_map(con, "out_split")
        assert cmap_split["a"] != cmap_split["b"]

        cluster_correlation_leiden(
            con,
            "t_nodes",
            "t_edges",
            output_table="out_ml",
            threshold_match_weight=-2.0,
            must_link_pairs=[("a", "b")],
            seed=42,
        )
        cmap_ml = _cluster_map(con, "out_ml")
        assert cmap_ml["a"] == cmap_ml["b"]
    finally:
        con.close()


def test_correlation_clustering_optimizes_threshold_shifted_excess() -> None:
    """Verify F-070: Leiden CPM optimizes shifted excess (w - tau) for both tau > 0 and tau < 0."""
    con = duckdb.connect(":memory:")
    try:
        # 1) tau = 4.0 > 0: sub-threshold positive edges (w = 1.0 < 4.0 -> excess -3.0) repel and split two cliques bridged by one edge at 4.1
        left = ["a0", "a1", "a2"]
        right = ["b0", "b1", "b2"]
        edges = [(left[i], left[j], 8.0) for i in range(3) for j in range(i + 1, 3)]
        edges += [(right[i], right[j], 8.0) for i in range(3) for j in range(i + 1, 3)]
        edges += [("a0", "b0", 4.1), ("a1", "b1", 1.0), ("a2", "b2", 1.0), ("a1", "b2", 1.0), ("a2", "b1", 1.0)]
        _register_graph(con, left + right, edges)
        cluster_correlation_leiden(
            con, "t_nodes", "t_edges", output_table="t_pos_tau", threshold_match_weight=4.0, resolution=0.25, seed=42
        )
        cpos = _cluster_map(con, "t_pos_tau")
        assert cpos["a0"] == cpos["a1"] == cpos["a2"]
        assert cpos["b0"] == cpos["b1"] == cpos["b2"]
        assert cpos["a0"] != cpos["b0"]

        # 2) tau = -3.0 < 0: above-threshold negative clique (w = -1.0 >= -3.0 -> excess +2.0 > 0) stays merged
        _register_graph(con, ["x0", "x1", "x2"], [("x0", "x1", -1.0), ("x1", "x2", -1.0), ("x0", "x2", -1.0)])
        cluster_correlation_leiden(
            con, "t_nodes", "t_edges", output_table="t_neg_tau", threshold_match_weight=-3.0, resolution=0.25, seed=42
        )
        cneg = _cluster_map(con, "t_neg_tau")
        assert cneg["x0"] == cneg["x1"] == cneg["x2"]
    finally:
        con.close()


def test_materialize_output_replaces_existing_view() -> None:
    con = duckdb.connect(":memory:")
    try:
        _register_graph(con, ["n1", "n2", "n3"], [("n1", "n2", 6.0)])
        con.execute("CREATE OR REPLACE VIEW hydrated_clusters AS SELECT 'old' AS cluster_id, 'n1' AS unique_id")
        cluster_correlation_leiden(
            con, "t_nodes", "t_edges", output_table="hydrated_clusters", threshold_match_weight=0.0, seed=42
        )
        cmap = _cluster_map(con, "hydrated_clusters")
        assert cmap["n1"] == cmap["n2"]
        assert cmap["n3"] != cmap["n1"]
    finally:
        con.close()


def test_multisource_schema_empty_edges_and_validation() -> None:
    con = duckdb.connect(":memory:")
    try:
        con.register(
            "ms_nodes",
            pa.table(
                {
                    "unique_id": pa.array([1, 2, 1, 2], type=pa.int64()),
                    "source_dataset": pa.array(["src_a", "src_a", "src_b", "src_b"], type=pa.string()),
                }
            ),
        )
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
        cluster_correlation_leiden(
            con, "ms_nodes", "ms_edges", output_table="ms_out", threshold_match_weight=0.0, seed=42
        )
        cols = [str(r[0]) for r in con.execute("DESCRIBE ms_out").fetchall()]
        assert cols == ["cluster_id", "unique_id", "source_dataset"]
        rows = con.execute("SELECT source_dataset, unique_id, cluster_id FROM ms_out ORDER BY 1, 2").fetchall()
        by_key = {(str(s), int(u)): str(c) for s, u, c in rows}
        assert by_key[("src_a", 1)] == by_key[("src_b", 1)]
        assert by_key[("src_a", 2)] != by_key[("src_a", 1)]
        assert by_key[("src_b", 2)] != by_key[("src_a", 1)]

        # High threshold yields zero positive edges -> all singletons
        cluster_correlation_leiden(
            con, "ms_nodes", "ms_edges", output_table="ms_empty", threshold_match_weight=50.0, seed=42
        )
        assert len({str(r[0]) for r in con.execute("SELECT cluster_id FROM ms_empty").fetchall()}) == 4

        with pytest.raises(ValueError, match="threshold_match_weight"):
            cluster_correlation_leiden(
                con, "ms_nodes", "ms_edges", output_table="ms_bad", threshold_match_weight=float("nan")
            )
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


def test_default_threshold_partial_multisource_dangling_edges_and_2node_cid() -> None:
    con = duckdb.connect(":memory:")
    try:
        # 1) Default threshold_match_weight=0.0, 2-node fast-path cid == members[0], and dangling ghost node excluded
        _register_graph(
            con,
            ["u1", "u2", "u3", "u4"],
            [("u1", "u2", 0.5), ("u3", "u4", -0.5), ("u1", "ghost", 9.0), ("ghost", "u3", 9.0)],
        )
        cluster_correlation_leiden(con, "t_nodes", "t_edges", output_table="t_def_thr", seed=42)
        cdef = _cluster_map(con, "t_def_thr")
        assert cdef["u1"] == cdef["u2"] == "u1"
        assert cdef["u3"] != cdef["u4"]
        assert cdef["u1"] != cdef["u3"]

        # 2) Partial multisource schema (source_dataset + source_dataset_l without source_dataset_r) falls back to single-source
        con.register(
            "pm_nodes",
            pa.table(
                {
                    "unique_id": pa.array(["x1", "x2"], type=pa.string()),
                    "source_dataset": pa.array(["s1", "s2"], type=pa.string()),
                }
            ),
        )
        con.register(
            "pm_edges",
            pa.table(
                {
                    "unique_id_l": pa.array(["x1"], type=pa.string()),
                    "source_dataset_l": pa.array(["s1"], type=pa.string()),
                    "unique_id_r": pa.array(["x2"], type=pa.string()),
                    "match_weight": pa.array([5.0], type=pa.float64()),
                }
            ),
        )
        cluster_correlation_leiden(
            con, "pm_nodes", "pm_edges", output_table="pm_out", threshold_match_weight=0.0, seed=42
        )
        assert _cluster_map(con, "pm_out") == {"x1": "x1", "x2": "x1"}

        # 3) Default threshold_match_weight=0.0 excludes -0.5 bridge (vs -1.0 mutant merging > max_component_nodes=4)
        l3, r3 = ["a0", "a1", "a2"], ["b0", "b1", "b2"]
        e3 = (
            [(l3[i], l3[j], 8.0) for i in range(3) for j in range(i + 1, 3)]
            + [(r3[i], r3[j], 8.0) for i in range(3) for j in range(i + 1, 3)]
            + [("a2", "b0", -0.5)]
        )
        _register_graph(con, l3 + r3, e3)
        cluster_correlation_leiden(
            con, "t_nodes", "t_edges", output_table="t_def_neg_bridge", max_component_nodes=4, seed=42
        )
        cnb = _cluster_map(con, "t_def_neg_bridge")
        assert cnb["a0"] != cnb["b0"]

        # 4) 2-node fast-path at exact threshold=0.0 and w=0.0 stays merged even when resolution=1.0 (Leiden alone would split)
        _register_graph(con, ["z0", "z1"], [("z0", "z1", 0.0)])
        cluster_correlation_leiden(
            con, "t_nodes", "t_edges", output_table="t_2fp", threshold_match_weight=0.0, resolution=1.0, seed=42
        )
        c2fp = _cluster_map(con, "t_2fp")
        assert c2fp["z0"] == c2fp["z1"]

        # 5) _prefer_side_u cn is None with cu != cv (cv is None) falls through to w_adj rather than returning False
        _register_graph(
            con,
            ["a", "b", "c", "x"],
            [("a", "b", 9.0), ("a", "c", 1.0), ("b", "c", 1.0), ("x", "a", 8.0), ("x", "b", 1.0)],
        )
        cluster_correlation_leiden(
            con,
            "t_nodes",
            "t_edges",
            output_table="t_cn_none",
            threshold_match_weight=0.0,
            cannot_link_pairs=[("a", "b")],
            must_link_pairs=[("a", "c")],
            max_component_edges=2,
            seed=42,
        )
        ccn = _cluster_map(con, "t_cn_none")
        assert ccn["x"] == ccn["a"] == ccn["c"]
        assert ccn["b"] != ccn["a"]
    finally:
        con.close()


@st.composite
def _random_graph(draw: st.DrawFn) -> tuple[list[str], list[tuple[str, str, float]]]:
    n = draw(st.integers(min_value=2, max_value=14))
    nodes = [f"n{i:02d}" for i in range(n)]
    all_pairs = [(nodes[i], nodes[j]) for i in range(n) for j in range(i + 1, n)]
    chosen = draw(st.lists(st.sampled_from(all_pairs), max_size=min(24, len(all_pairs)), unique=True))
    edges = [
        (u, v, draw(st.floats(min_value=-6.0, max_value=10.0, allow_nan=False, allow_infinity=False)))
        for u, v in chosen
    ]
    return nodes, edges


@given(graph=_random_graph(), tau=st.floats(min_value=-3.0, max_value=3.0, allow_nan=False, allow_infinity=False))
@settings(max_examples=capped_examples(25), deadline=None)
def test_exact_node_partition_and_determinism(
    graph: tuple[list[str], list[tuple[str, str, float]]], tau: float
) -> None:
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


@given(
    clique_size=st.integers(min_value=3, max_value=7),
    weight=st.floats(min_value=4.0, max_value=12.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=capped_examples(20), deadline=None)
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


@given(
    k1=st.integers(min_value=3, max_value=6),
    k2=st.integers(min_value=3, max_value=6),
    bridge_w=st.floats(min_value=-2.0, max_value=0.4, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=capped_examples(20), deadline=None)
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
        cluster_correlation_leiden(
            con, "t_nodes", "t_edges", output_table="t_out", threshold_match_weight=-2.0, seed=42
        )
        cmap = _cluster_map(con)
        left_cids = {cmap[u] for u in left}
        right_cids = {cmap[u] for u in right}
        assert len(left_cids) == 1
        assert len(right_cids) == 1
        assert left_cids != right_cids
    finally:
        con.close()


@given(graph=_random_graph(), data=st.data())
@settings(max_examples=capped_examples(25), deadline=None)
def test_cannot_link_pairs_always_separated(
    graph: tuple[list[str], list[tuple[str, str, float]]], data: st.DataObject
) -> None:
    nodes, edges = graph
    all_pairs = [(nodes[i], nodes[j]) for i in range(len(nodes)) for j in range(i + 1, len(nodes))]
    cl_pairs = data.draw(st.lists(st.sampled_from(all_pairs), min_size=1, max_size=min(5, len(all_pairs)), unique=True))
    con = duckdb.connect(":memory:")
    try:
        _register_graph(con, nodes, edges)
        cluster_correlation_leiden(
            con,
            "t_nodes",
            "t_edges",
            output_table="t_out",
            threshold_match_weight=-2.0,
            cannot_link_pairs=cl_pairs,
            seed=42,
        )
        cmap = _cluster_map(con)
        for u, v in cl_pairs:
            assert cmap[u] != cmap[v]
    finally:
        con.close()


@given(graph=_random_graph(), data=st.data())
@settings(max_examples=capped_examples(25), deadline=None)
def test_must_link_cohesion_without_cl_conflict(
    graph: tuple[list[str], list[tuple[str, str, float]]], data: st.DataObject
) -> None:
    nodes, edges = graph
    all_pairs = [(nodes[i], nodes[j]) for i in range(len(nodes)) for j in range(i + 1, len(nodes))]
    ml_pairs = data.draw(st.lists(st.sampled_from(all_pairs), min_size=1, max_size=min(3, len(all_pairs)), unique=True))
    con = duckdb.connect(":memory:")
    try:
        _register_graph(con, nodes, edges)
        cluster_correlation_leiden(
            con,
            "t_nodes",
            "t_edges",
            output_table="t_out",
            threshold_match_weight=2.0,
            must_link_pairs=ml_pairs,
            seed=42,
        )
        cmap = _cluster_map(con)
        for u, v in ml_pairs:
            assert cmap[u] == cmap[v]
    finally:
        con.close()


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

        cluster_predictions(
            con,
            scored_table="scored_f1k",
            threshold_match_weight=-2.0,
            output_table="cl_cc",
            single_best_links=False,
            input_tables=list(input_tables.values()),
            cfg=cfg,
        )
        cluster_correlation_leiden(
            con, "nodes_f1k", "scored_f1k", output_table="cl_corr", threshold_match_weight=-2.0, seed=42
        )

        b3_cc = compute_bcubed_metrics(
            con, clustered_table="cl_cc", truth_table=f"src_{src_name}", truth_col="cluster", cfg=cfg
        )
        b3_corr = compute_bcubed_metrics(
            con, clustered_table="cl_corr", truth_table=f"src_{src_name}", truth_col="cluster", cfg=cfg
        )
        assert b3_corr["b3_f1"] > b3_cc["b3_f1"] + 0.01


def test_correlation_duckdb_node_filtering_constraint_bucketing_and_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify PA1-A6-04, PA1-A6-05, PA2-A6-05, and PA4-A6-03 in cluster/correlation.py."""
    import fused_engine.cluster.correlation as corr_mod

    con = duckdb.connect(":memory:")
    try:
        # 500 singletons + 2 multi-node components + dangling ML/CL endpoints + chained CL splits
        nodes = [*(f"s{i}" for i in range(500)), "c1", "c2", "c3", "c4", "d1", "d2", "d3"]
        edges = [
            ("c1", "c2", 8.0),
            ("c2", "c3", 8.0),
            ("c3", "c4", 8.0),
            ("c1", "c4", 8.0),
            ("d1", "d2", 7.0),
            ("d2", "d3", 7.0),
            ("c1", "missing_node", 9.0),
        ]
        _register_graph(con, nodes, edges)
        cluster_correlation_leiden(
            con,
            "t_nodes",
            "t_edges",
            output_table="t_scale_corr",
            threshold_match_weight=0.0,
            must_link_pairs=[("d1", "d3"), ("c1", "ghost_ml")],
            cannot_link_pairs=[("c1", "c2"), ("c2", "c3"), ("c3", "c4"), ("d1", "ghost_cl")],
            seed=42,
        )
        cmap = _cluster_map(con, "t_scale_corr")
        assert len(cmap) == len(nodes)
        assert cmap["d1"] == cmap["d2"] == cmap["d3"]
        assert cmap["c1"] != cmap["c2"]
        assert cmap["c2"] != cmap["c3"]
        assert cmap["c3"] != cmap["c4"]

        # PA4-A6-03: cancellation check inside _partition_all_components stops promptly
        calls = 0

        def _abort_on_second_component(_con: Any) -> None:
            nonlocal calls
            calls += 1
            if calls >= 2:
                raise duckdb.InterruptException("Correlation clustering cancelled")

        monkeypatch.setattr(corr_mod, "_check_con_cancelled", _abort_on_second_component)
        with pytest.raises(duckdb.InterruptException, match="cancelled"):
            cluster_correlation_leiden(
                con, "t_nodes", "t_edges", output_table="t_cancel_corr", threshold_match_weight=0.0, seed=42
            )
    finally:
        con.close()


def test_m02_streaming_window_batching_fallback_counts_and_bool_guards(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify M-02 bounded batch windows, chunked flushing, returned fallback counts, warning summary, and bool guards."""
    import logging

    import fused_engine.cluster.correlation as corr_mod

    con = duckdb.connect(":memory:")
    try:
        bad_cases: tuple[tuple[dict[str, Any], str], ...] = (
            ({"threshold_match_weight": True}, "threshold_match_weight"),
            ({"resolution": False}, "resolution"),
            ({"n_iterations": True}, "n_iterations"),
            ({"max_component_nodes": True}, "max_component_nodes"),
        )
        for kw, match in bad_cases:
            with pytest.raises(ValueError, match=match):
                cluster_correlation_leiden(con, "t_nodes", "t_edges", output_table="bad_b", **kw)

        # Force multiple streaming windows (_CORR_BATCH_BUDGET=4) and multiple PyArrow flushes (_CORR_FLUSH_SIZE=3)
        monkeypatch.setattr(corr_mod, "_CORR_BATCH_BUDGET", 4)
        monkeypatch.setattr(corr_mod, "_CORR_FLUSH_SIZE", 3)
        nodes = ["a0", "a1", "a2", "b0", "b1", "b2", "c0", "c1", "c2", "s0"]
        edges = [
            ("a0", "a1", 8.0),
            ("a1", "a2", 8.0),
            ("a0", "a2", 8.0),
            ("b0", "b1", 8.0),
            ("b1", "b2", 8.0),
            ("c0", "c1", 8.0),
            ("c1", "c2", 8.0),
        ]
        _register_graph(con, nodes, edges)

        fb0 = cluster_correlation_leiden(
            con, "t_nodes", "t_edges", output_table="t_win", threshold_match_weight=0.0, seed=42
        )
        assert fb0 == 0
        cmap = _cluster_map(con, "t_win")
        assert cmap["a0"] == cmap["a1"] == cmap["a2"]
        assert cmap["b0"] == cmap["b1"] == cmap["b2"]
        assert cmap["c0"] == cmap["c1"] == cmap["c2"]

        # Trigger both SQL-only unconstrained node-cap fallback and constrained edge-cap fallback
        with caplog.at_level(logging.WARNING, logger="fused_engine.cluster.correlation"):
            fb_cnt = cluster_correlation_leiden(
                con,
                "t_nodes",
                "t_edges",
                output_table="t_fb",
                threshold_match_weight=0.0,
                cannot_link_pairs=[("a0", "a2")],
                max_component_nodes=2,
                max_component_edges=1,
                seed=42,
            )
        assert fb_cnt == 3
        assert "completed with 3 oversized CC fallback" in caplog.text
    finally:
        con.close()


@given(graph=_random_graph())
@settings(max_examples=capped_examples(40), deadline=None)
def test_property_correlation_fallback_count_and_singleton_completeness(
    graph: tuple[list[str], list[tuple[str, str, float]]],
) -> None:
    """Property (W3-S3-06): cluster_correlation_leiden returns 0 fallbacks under default caps and covers all nodes bijectively."""
    nodes, edges = graph
    con = duckdb.connect(":memory:")
    try:
        _register_graph(con, nodes, edges)
        fb = cluster_correlation_leiden(
            con, "t_nodes", "t_edges", output_table="p_out", threshold_match_weight=0.0, seed=42
        )
        assert fb == 0
        cmap = _cluster_map(con, "p_out")
        assert set(cmap) == set(nodes)
    finally:
        con.close()


@st.composite
def _graph_with_ml_cl(
    draw: st.DrawFn,
) -> tuple[list[str], list[tuple[str, str, float]], list[tuple[str, str]], list[tuple[str, str]]]:
    n = draw(st.integers(min_value=4, max_value=10))
    nodes = [f"n{i}" for i in range(n)]
    all_pairs = [(nodes[i], nodes[j]) for i in range(n) for j in range(i + 1, n)]
    chosen_e = draw(st.lists(st.sampled_from(all_pairs), min_size=1, max_size=min(len(all_pairs), 18), unique=True))
    edges = [
        (u, v, draw(st.floats(min_value=-5.0, max_value=10.0, allow_nan=False, allow_infinity=False)))
        for u, v in chosen_e
    ]
    ml_pairs = draw(st.lists(st.sampled_from(all_pairs), min_size=0, max_size=4, unique=True))
    cl_pairs = draw(st.lists(st.sampled_from(all_pairs), min_size=0, max_size=4, unique=True))
    return nodes, edges, ml_pairs, cl_pairs


@given(data=_graph_with_ml_cl(), max_nodes=st.sampled_from([2, 100]))
@settings(max_examples=capped_examples(40), deadline=None)
def test_prop_joint_consistent_ml_cl_invariants_under_leiden_and_cc_fallback(
    data: tuple[list[str], list[tuple[str, str, float]], list[tuple[str, str]], list[tuple[str, str]]], max_nodes: int
) -> None:
    """Property: EVERY CL pair is separated AND every internally-CL-free ML pair is co-clustered (even under max_component_nodes=2)."""
    import igraph as ig  # type: ignore[import-untyped]

    nodes, edges, ml_pairs, cl_pairs = data
    con = duckdb.connect(":memory:")
    try:
        _register_graph(con, nodes, edges)
        cluster_correlation_leiden(
            con,
            "t_nodes",
            "t_edges",
            output_table="p_mlcl",
            threshold_match_weight=0.0,
            must_link_pairs=ml_pairs,
            cannot_link_pairs=cl_pairs,
            max_component_nodes=max_nodes,
            seed=42,
        )
        cmap = _cluster_map(con, "p_mlcl")
        assert set(cmap) == set(nodes)
        for u, v in cl_pairs:
            assert cmap[u] != cmap[v]
        # Identify internally-CL-free ML components
        if ml_pairs:
            idx = {u: i for i, u in enumerate(nodes)}
            ml_g = ig.Graph(n=len(nodes), edges=[(idx[u], idx[v]) for u, v in ml_pairs], directed=False)
            ok_nodes: set[str] = set()
            for comp in ml_g.connected_components():
                mset = {nodes[i] for i in comp}
                if not any(u in mset and v in mset for u, v in cl_pairs):
                    ok_nodes.update(mset)
            for u, v in ml_pairs:
                if u in ok_nodes and v in ok_nodes:
                    assert cmap[u] == cmap[v]
    finally:
        con.close()


def test_leiden_partition_restores_global_igraph_rng() -> None:
    """Verify cluster_correlation_leiden restores igraph's process-global RNG to stdlib random in finally."""
    import random

    import igraph as ig

    con = duckdb.connect(":memory:")
    try:
        _register_graph(con, ["a", "b", "c"], [("a", "b", 5.0), ("b", "c", 5.0)])
        cluster_correlation_leiden(con, "t_nodes", "t_edges", output_table="t_rng", seed=7)
    finally:
        con.close()
    # After Leiden returns, seeding global random must control igraph's random generator (proving restoration)
    random.seed(12345)
    g1 = ig.Graph.Erdos_Renyi(n=20, p=0.3).get_edgelist()
    random.seed(12345)
    g2 = ig.Graph.Erdos_Renyi(n=20, p=0.3).get_edgelist()
    assert g1 == g2


def test_signed_cpm_objective_canon_normalize_and_split_disconnected() -> None:
    from fused_engine.cluster.correlation import constraints as cc_constraints

    u_dup = "".join(["x"] * 12)
    v_dup = "".join(["x"] * 12)
    assert cc_constraints._canon_pair(u_dup, v_dup)[0] is u_dup
    assert (
        cc_constraints._normalize_constraints([(u_dup, v_dup), ("a", "missing"), ("missing", "a")], {"a", "b"}) == set()
    )
    assert cc_constraints._normalize_constraints([("b", "a")], {"a", "b"}) == {("a", "b")}

    # Size-4 + size-2 + size-1 clusters, symmetric adj edges, cross edges (< and >), and non-interned cids
    c0, c1, c2 = int("1000"), int("2000"), int("3000")
    membership = [c0, c0, c0, c0, c1, c1, c2]
    adj: list[list[tuple[int, float]]] = [[] for _ in range(7)]
    for a, b, w in [(0, 1, 2.5), (1, 2, 2.5), (2, 3, 2.5), (4, 5, 3.0), (0, 4, 10.0), (4, 6, 10.0)]:
        adj[a].append((b, w))
        adj[b].append((a, w))
    # in_sum = 10.5, pair_pen = 6 + 1 + 0 = 7, resolution = 0.4 => 10.5 - 2.8 = 7.7
    assert cc_constraints._signed_cpm_objective(membership, adj, 0.4) == pytest.approx(7.7)
    assert cc_constraints._signed_cpm_objective([0, 0], [[], []], 0.5) == pytest.approx(-0.5)

    # _split_positive_disconnected: [0, 1] and [2, 3] disconnected; node 1 visited before 2 tests continue vs break
    pos_adj = [[1], [0], [3], [2]]
    assert cc_constraints._split_positive_disconnected([0, 0, 0, 0], pos_adj) == [[0, 1], [2, 3]]


def test_best_node_move_and_refine_signed_moves_unit(monkeypatch: pytest.MonkeyPatch) -> None:
    from fused_engine.cluster.correlation import constraints as cc_constraints

    # sizes[cu]=4, resolution=0.5, neighbor clusters c < cu and c > cu, tie delta=0.0, and positive delta=0.5
    adj_move: list[list[tuple[int, float]]] = [
        [
            (1, 0.5),
            (2, 0.5),
            (3, 0.5),
            (4, 1.5),
            (5, 1.5),
        ],  # u=0 in c=1 (size=4): cur_gain=1.5-1.5=0.0; c=0(sz2): 3.0-1.0=2.0
        [],
        [],
        [],
        [],
        [],
    ]
    sizes_move = {0: 2, 1: 4, 2: 2}
    mem_move = [1, 1, 1, 1, 0, 0]
    assert cc_constraints._best_node_move(0, mem_move, sizes_move, adj_move, 0.5, 9) == (0, 9)
    # Exact tie delta=0.0 (w_sum=1.0, sizes[0]=2, res=0.5 -> 0.0 == cur_gain=0.0) stays at cu=1
    adj_tie: list[list[tuple[int, float]]] = [[(1, 1.5), (2, 0.0), (3, 0.0), (4, 1.0)], [], [], [], []]
    assert cc_constraints._best_node_move(0, [1, 1, 1, 1, 0], {0: 2, 1: 4}, adj_tie, 0.5, 9) == (1, 9)
    # c > cu winning with delta=0.5 (< 1.0)
    adj_gt: list[list[tuple[int, float]]] = [[(1, 1.5)], []]
    assert cc_constraints._best_node_move(0, [0, 1], {0: 1, 1: 1}, adj_gt, 0.5, 9) == (1, 9)
    # Singleton with no self-neighbor uses w_by_c.get(cu, 0.0) == 0.0 (not 1.0/-1.0), and negative self-loop stays because sizes[cu]==1
    assert cc_constraints._best_node_move(0, [0, 1], {0: 1, 1: 1}, [[(1, 0.4)], []], 0.5, 9) == (0, 9)
    assert cc_constraints._best_node_move(0, [0], {0: 1}, [[(0, -1.0)]], 0.5, 9) == (0, 9)
    # Split out of sizes[cu]==2 when -cur_gain > 0 vs stay when -cur_gain == 0
    assert cc_constraints._best_node_move(0, [0, 0], {0: 2}, [[(1, -0.5)], [(0, -0.5)]], 0.5, 7) == (7, 8)
    assert cc_constraints._best_node_move(0, [0, 0], {0: 2}, [[(1, 0.5)], [(0, 0.5)]], 0.5, 7) == (0, 7)

    # _refine_signed_moves: max_passes=0 returns unchanged; next_cid = max([3, 3]) + 1 == 4; 3-node cluster keeps sizes
    assert cc_constraints._refine_signed_moves([0, 0], [[(1, -1.0)], [(0, -1.0)]], 0.5, 0) == [0, 0]
    split_mem = cc_constraints._refine_signed_moves([3, 3], [[(1, -1.0)], [(0, -1.0)]], 0.5, 2)
    assert split_mem == [4, 3]
    adj_3 = [[(1, -1.0), (2, -1.0)], [(0, -1.0), (2, 2.0)], [(0, -1.0), (1, 2.0)]]
    assert cc_constraints._refine_signed_moves([0, 0, 0], adj_3, 0.5, 3) == [1, 0, 0]

    # Non-zero best_delta=0.5 checks all +1e-12 and -cur_gain arithmetic/comparison boundaries (lines 66 & 68)
    adj_nz_eq: list[list[tuple[int, float]]] = [[(1, 1.0), (2, 1.0)], [], []]
    assert cc_constraints._best_node_move(0, [0, 1, 2], {0: 1, 1: 1, 2: 1}, adj_nz_eq, 0.5, 9) == (1, 9)
    adj_nz_gt: list[list[tuple[int, float]]] = [[(1, 1.0), (2, 1.3)], [], []]
    assert cc_constraints._best_node_move(0, [0, 1, 2], {0: 1, 1: 1, 2: 1}, adj_nz_gt, 0.5, 9) == (2, 9)
    adj_split_eq: list[list[tuple[int, float]]] = [[(1, 0.0), (2, 0.5)], [], []]
    assert cc_constraints._best_node_move(0, [0, 0, 1], {0: 2, 1: 1}, adj_split_eq, 0.5, 9) == (1, 9)
    adj_split_gt: list[list[tuple[int, float]]] = [[(1, -0.3), (2, 0.2)], [], []]
    assert cc_constraints._best_node_move(0, [0, 0, 1], {0: 2, 1: 1}, adj_split_gt, 0.5, 9) == (9, 10)

    # 2-pass convergence breaking early on pass 3 (spy counts _best_node_move calls)
    adj_2pass: list[list[tuple[int, float]]] = [
        [(1, 1.0), (2, 0.65), (3, 0.65)],
        [(0, 1.0), (2, -10.0), (3, -10.0)],
        [(0, 0.65), (1, -10.0), (3, 5.0)],
        [(0, 0.65), (1, -10.0), (2, 5.0)],
    ]
    orig_bnm = cc_constraints._best_node_move
    bnm_calls = 0

    def _spy_bnm(*args: Any, **kwargs: Any) -> tuple[int, int]:
        nonlocal bnm_calls
        bnm_calls += 1
        return orig_bnm(*args, **kwargs)

    monkeypatch.setattr(cc_constraints, "_best_node_move", _spy_bnm)
    res_2pass = cc_constraints._refine_signed_moves([0, 1, 2, 3], adj_2pass, 0.25, 5)
    assert res_2pass[0] == res_2pass[2] == res_2pass[3] != res_2pass[1]
    assert bnm_calls == 12  # 3 passes * 4 nodes (pass 1 moves, pass 2 moves node 0, pass 3 breaks)


def test_best_cluster_merge_unit() -> None:
    from fused_engine.cluster.correlation import constraints as cc_constraints

    assert cc_constraints._MIN_CONSTRAINT_WEIGHT == 10_000.0
    # _best_cluster_merge: len1=2, len2=3, res=0.5 => penalty=3.0 (vs +:2.5, **:4.0, <<:8.0)
    adj_m: list[list[tuple[int, float]]] = [[] for _ in range(5)]
    for u in (0, 1):
        for v in (2, 3, 4):
            adj_m[u].append((v, 2.8 / 6.0))
            adj_m[v].append((u, 2.8 / 6.0))
    mem_m = [0, 0, 1, 1, 1]
    groups_m = {0: [0, 1], 1: [2, 3, 4]}
    assert cc_constraints._best_cluster_merge(mem_m, groups_m, adj_m, 0.5) is None
    # Exact tie at 1e-12 does not merge; 1.0 (delta=+0.5) merges into smaller cid 0
    adj_tie_m: list[list[tuple[int, float]]] = [[(1, 0.5 + 1e-12)], [(0, 0.5 + 1e-12)]]
    assert cc_constraints._best_cluster_merge([0, 1], {0: [0], 1: [1]}, adj_tie_m, 0.5) is None
    adj_ok_m: list[list[tuple[int, float]]] = [[(1, 1.0)], [(0, 1.0)]]
    assert cc_constraints._best_cluster_merge([0, 1], {0: [0], 1: [1]}, adj_ok_m, 0.5) == (0, 1)
    assert cc_constraints._refine_signed_merges([0, 1], adj_ok_m, 0.5) == [0, 0]


def test_leiden_partition_boundaries_unit(monkeypatch: pytest.MonkeyPatch) -> None:
    from fused_engine.cluster.correlation import constraints as cc_constraints

    # _leiden_partition edge cases: empty edges, all-negative edges, c_weight (+ vs *), cl_in near 10_000, pos_keys threshold
    assert cc_constraints._leiden_partition(["a", "b"], [], set(), set(), resolution=0.25, n_iterations=5, seed=42) == [
        ["a"],
        ["b"],
    ]
    assert cc_constraints._leiden_partition(
        ["a", "b"], [("a", "b", -5.0)], set(), set(), resolution=0.25, n_iterations=5, seed=42
    ) == [["a"], ["b"]]
    assert cc_constraints._leiden_partition(
        ["a", "b"], [], {("a", "b")}, set(), resolution=0.25, n_iterations=5, seed=42
    ) == [["a", "b"]]
    assert cc_constraints._leiden_partition(
        ["a", "b"], [("a", "b", -0.75)], set(), set(), resolution=0.25, n_iterations=5, seed=42
    ) == [["a"], ["b"]]
    assert cc_constraints._leiden_partition(
        ["a", "b"], [("a", "b", -0.25)], set(), set(), resolution=0.25, n_iterations=5, seed=42
    ) == [["a"], ["b"]]
    assert cc_constraints._leiden_partition(
        ["a", "b"], [("a", "b", 0.0)], set(), set(), resolution=0.25, n_iterations=5, seed=42
    ) == [["a"], ["b"]]
    assert cc_constraints._leiden_partition(
        ["a", "b"], [("a", "b", 0.1)], set(), set(), resolution=0.5, n_iterations=5, seed=42
    ) == [["a", "b"]]

    # All-positive >=257-edge graph hits fast return at len(pos_keys)==len(sorted_keys) without calling _signed_cpm_objective
    obj_calls = 0
    orig_obj = cc_constraints._signed_cpm_objective

    def _spy_obj(*args: Any, **kwargs: Any) -> float:
        nonlocal obj_calls
        obj_calls += 1
        return orig_obj(*args, **kwargs)

    monkeypatch.setattr(cc_constraints, "_signed_cpm_objective", _spy_obj)
    nodes_260 = [f"n{i:03d}" for i in range(260)]
    edges_260 = [(nodes_260[i], nodes_260[i + 1], 1.0) for i in range(259)]
    cc_constraints._leiden_partition(nodes_260, edges_260, set(), set(), resolution=0.25, n_iterations=5, seed=42)
    assert obj_calls == 0

    # Verify _MIN_CONSTRAINT_WEIGHT == 10_000.0 boundary via igraph call spy on cl_in with empty edges
    import igraph as ig

    ig_calls = 0
    orig_set_rng = ig.set_random_number_generator

    def _spy_rng(rng: Any) -> Any:
        nonlocal ig_calls
        ig_calls += 1
        return orig_set_rng(rng)

    monkeypatch.setattr(ig, "set_random_number_generator", _spy_rng)
    cc_constraints._leiden_partition(["a", "b"], [], set(), {("a", "b")}, resolution=9999.5, n_iterations=5, seed=42)
    assert ig_calls == 0
    cc_constraints._leiden_partition(["a", "b"], [], set(), {("a", "b")}, resolution=10000.5, n_iterations=5, seed=42)
    assert ig_calls == 2

    # Negative edge present (len(pos_keys) < len(sorted_keys)) with 0.5 clique (kills > 1.0) and cand2 beating cand1
    cl_tri = cc_constraints._leiden_partition(
        ["a", "b", "c", "d"],
        [("a", "b", 0.5), ("b", "c", 0.5), ("a", "c", 0.5), ("a", "d", -5.0)],
        set(),
        set(),
        resolution=0.25,
        n_iterations=1,
        seed=42,
    )
    assert sorted(cl_tri) == [["a", "b", "c"], ["d"]]

    # Equal objective tie between cand1 and cand2: cand1 wins (>= vs >); verify passes = max(2, n_iterations)
    seen_passes: list[int] = []

    def _spy_moves(mem: list[int], _adj: Any, _res: float, passes: int) -> list[int]:
        seen_passes.append(passes)
        return mem

    monkeypatch.setattr(cc_constraints, "_refine_signed_merges", lambda mem, _adj, _res: mem)
    monkeypatch.setattr(cc_constraints, "_refine_signed_moves", _spy_moves)
    cl_tie = cc_constraints._leiden_partition(
        ["a", "b", "c"], [("a", "b", 1.0), ("b", "c", -5.0)], set(), set(), resolution=0.25, n_iterations=1, seed=42
    )
    assert sorted(cl_tie) == [["a", "b"], ["c"]]
    cc_constraints._leiden_partition(
        ["a", "b", "c"], [("a", "b", 1.0), ("b", "c", -5.0)], set(), set(), resolution=0.25, n_iterations=2, seed=42
    )
    assert seen_passes == [2, 2, 2, 2]


def test_constraints_reverse_ml_gather_empty_and_257_nodes() -> None:
    from fused_engine.cluster.correlation import constraints as cc_constraints

    # _enforce_must_links reverse group order (iu > iv) and >= 258 groups (kills != -> is not)
    assert cc_constraints._enforce_must_links([["c"], ["b"], ["a"]], {("a", "c")}, {}) == [["b"], ["a", "c"]]
    groups_260 = [[f"n{i:03d}"] for i in range(260)]
    merged_260 = cc_constraints._enforce_must_links(groups_260, {("n258", "n259")}, {})
    assert len(merged_260) == 259
    assert ["n258", "n259"] in merged_260

    # _gather_consistent_ml_components: missing comp (kills g|comp) and len(present)==1 with extra node (kills <=1 -> <1/<=0)
    assert cc_constraints._gather_consistent_ml_components([["a"], ["b"]], {0: {"x", "y"}}) == [["a"], ["b"]]
    assert cc_constraints._gather_consistent_ml_components([["a"], ["b"]], {0: {"a", "missing"}}) == [["a"], ["b"]]

    # Reversed (v, u) and non-interned (x, x) in _enforce_cannot_links / _apply_constraints
    x1, x2 = "".join(["z"] * 12), "".join(["z"] * 12)
    assert cc_constraints._enforce_cannot_links([[x1, "b"]], {(x1, x2), ("b", x1)}, [(x1, "b", 5.0)], {}) == [
        ["b"],
        [x1],
    ]
    assert sorted(cc_constraints._apply_constraints([["a", "b"]], {("b", "a"), (x1, x2)}, {(x1, x2)}, [])) == [
        ["a", "b"]
    ]


def test_leiden_driver_defaults_colon_ids_and_cleanup(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    from fused_engine.cluster.correlation import constraints as cc_constraints
    from fused_engine.cluster.correlation import leiden as corr_leiden

    assert corr_leiden._DEFAULT_ITERATIONS == 5
    assert corr_leiden._DEFAULT_MAX_NODES == 50_000
    assert corr_leiden._DEFAULT_MAX_EDGES == 500_000
    assert corr_leiden._CORR_FETCH_CHUNK == 10_000
    assert corr_leiden._CORR_BATCH_BUDGET == 250_000
    assert corr_leiden._CORR_FLUSH_SIZE == 50_000

    con = duckdb.connect(":memory:")
    try:
        seen_seeds: list[int] = []
        orig_lp = cc_constraints._leiden_partition

        def _spy_lp(*args: Any, **kwargs: Any) -> list[list[str]]:
            seen_seeds.append(int(kwargs["seed"]))
            return orig_lp(*args, **kwargs)

        monkeypatch.setattr(cc_constraints, "_leiden_partition", _spy_lp)
        _register_graph(con, ["SRC:1", "SRC:2", "SRC:3"], [("SRC:1", "SRC:2", 5.0), ("SRC:2", "SRC:3", 5.0)])
        with caplog.at_level(logging.WARNING, logger="fused_engine.cluster.correlation.leiden"):
            fb_zero = cluster_correlation_leiden(
                con, "t_nodes", "t_edges", output_table="t_col_ss", cannot_link_pairs=[("SRC:1", "SRC:2")]
            )
        assert fb_zero == 0
        assert seen_seeds == [42]
        assert "oversized CC fallback" not in caplog.text
        cm_ss = _cluster_map(con, "t_col_ss")
        assert cm_ss["SRC:1"] != cm_ss["SRC:2"]
        temp_names = {r[2] for r in con.execute("SHOW ALL TABLES").fetchall()}
        assert "_fused_corr_cl" not in temp_names
        assert "_fused_corr_cl_nodes" not in temp_names

        con.register(
            "ms_c_n",
            pa.table(
                {
                    "unique_id": pa.array(["id:1:a", "id:2:b"], type=pa.string()),
                    "source_dataset": pa.array(["SRC_A", "SRC_B"], type=pa.string()),
                }
            ),
        )
        con.register(
            "ms_c_e",
            pa.table(
                {
                    "unique_id_l": pa.array(["id:1:a"], type=pa.string()),
                    "source_dataset_l": pa.array(["SRC_A"], type=pa.string()),
                    "unique_id_r": pa.array(["id:2:b"], type=pa.string()),
                    "source_dataset_r": pa.array(["SRC_B"], type=pa.string()),
                    "match_weight": pa.array([8.0], type=pa.float64()),
                }
            ),
        )
        cluster_correlation_leiden(
            con,
            "ms_c_n",
            "ms_c_e",
            output_table="ms_c_out",
            cannot_link_pairs=[("src_a:id:1:a", "src_b:id:2:b"), ("no_colon_a", "no_colon_b")],
            seed=42,
        )
        assert len({r[0] for r in con.execute("SELECT cluster_id FROM ms_c_out").fetchall()}) == 2
    finally:
        con.close()


def test_leiden_driver_windows_flush_and_edge_cap(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    import fused_engine.cluster.correlation as corr_mod
    from fused_engine.cluster.correlation import leiden as corr_leiden

    con = duckdb.connect(":memory:")
    try:
        # cl_pairs subtraction prevents false component merge; 6-node path needs >1 CC propagation iteration
        _register_graph(con, ["a", "b"], [("a", "b", 10.0)])
        assert (
            cluster_correlation_leiden(
                con,
                "t_nodes",
                "t_edges",
                output_table="t_cl_sub",
                cannot_link_pairs=[("a", "b")],
                max_component_nodes=1,
            )
            == 0
        )
        _register_graph(con, [f"p{i}" for i in range(6)], [(f"p{i}", f"p{i + 1}", 5.0) for i in range(5)])
        cluster_correlation_leiden(con, "t_nodes", "t_edges", output_table="t_p6", resolution=0.01, seed=42)
        assert len(set(_cluster_map(con, "t_p6").values())) == 1

        # Edge-cap fallback with len(members) <= max_component_nodes returns 1 and logs 1 fallback
        _register_graph(con, ["t0", "t1", "t2"], [("t0", "t1", 5.0), ("t1", "t2", 5.0), ("t0", "t2", 5.0)])
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="fused_engine.cluster.correlation.leiden"):
            fb_one = cluster_correlation_leiden(
                con, "t_nodes", "t_edges", output_table="t_fb1", max_component_nodes=10, max_component_edges=1, seed=42
            )
        assert fb_one == 1
        assert "completed with 1 oversized CC fallback" in caplog.text

        # Direct _plan_component_windows (empty + exact budget=5) and _flush_active_buffer exact flush boundaries
        con.execute("CREATE OR REPLACE TEMP TABLE _fused_corr_elig_nodes (cc_rn BIGINT, n_nodes BIGINT)")
        con.execute("CREATE OR REPLACE TEMP TABLE _fused_corr_elig_edges (cc_rn BIGINT)")
        assert corr_leiden._plan_component_windows(con) == []
        con.execute("INSERT INTO _fused_corr_elig_nodes VALUES (1, 2), (2, 1), (3, 3), (4, 3)")
        con.execute("INSERT INTO _fused_corr_elig_edges VALUES (1), (2), (3), (3), (4), (4)")
        monkeypatch.setattr(corr_mod, "_CORR_BATCH_BUDGET", 5)
        assert corr_leiden._plan_component_windows(con) == [(1, 2), (3, 3), (4, 4)]

        flush_sizes: list[int] = []
        orig_flush = corr_leiden._flush_active_buffer

        def _spy_flush(c: Any, uids: list[str], cids: list[str]) -> None:
            if uids:
                flush_sizes.append(len(uids))
            orig_flush(c, uids, cids)

        monkeypatch.setattr(corr_leiden, "_flush_active_buffer", _spy_flush)
        monkeypatch.setattr(corr_mod, "_CORR_BATCH_BUDGET", 100)
        monkeypatch.setattr(corr_mod, "_CORR_FLUSH_SIZE", 3)
        _register_graph(
            con,
            ["a0", "a1", "a2", "b0", "b1", "b2", "b3", "c0", "c1", "s_other"],
            [
                ("a0", "a1", 8.0),
                ("a1", "a2", 8.0),
                ("b0", "b1", 8.0),
                ("b1", "b2", 8.0),
                ("b2", "b3", 8.0),
                ("c0", "c1", 8.0),
            ],
        )
        cluster_correlation_leiden(
            con, "t_nodes", "t_edges", output_table="t_fl_exact", cannot_link_pairs=[("c0", "s_other")], seed=42
        )
        assert flush_sizes == [3, 4, 2]
    finally:
        con.close()
