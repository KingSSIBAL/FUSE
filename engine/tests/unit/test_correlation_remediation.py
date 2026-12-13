"""Regression and property tests for correlation clustering, constraints, and topology PR #43 fixes."""

from __future__ import annotations

import math

import duckdb
import igraph as ig  # type: ignore[import-untyped]
import pyarrow as pa
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fused_engine.cluster.correlation import (
    cluster_correlation_leiden,
    compute_cluster_topology_diagnostics,
    detect_hairball_ktruss_cascade,
)
from fused_engine.cluster.correlation import constraints as corr_constraints
from fused_engine.cluster.correlation import topology as corr_topology
from tests.conftest import capped_examples


def _cmap(con: duckdb.DuckDBPyConnection, tbl: str) -> dict[str, str]:
    return {str(u): str(c) for u, c in con.execute(f"SELECT unique_id, cluster_id FROM {tbl}").fetchall()}


def test_pr43_12_oversized_component_with_cl_uses_real_edges() -> None:
    """PR43-12: Oversized component with CL passes real cc_edges instead of [] so w(d,e)=10.0 is respected."""
    con = duckdb.connect(":memory:")
    try:
        con.register("n", pa.table({"unique_id": pa.array(["a", "b", "c", "d", "e"], type=pa.string())}))
        con.register(
            "e",
            pa.table(
                {
                    "unique_id_l": pa.array(["a", "b", "c", "d"], type=pa.string()),
                    "unique_id_r": pa.array(["b", "c", "d", "e"], type=pa.string()),
                    "match_weight": pa.array([2.0, 2.0, 2.0, 10.0], type=pa.float64()),
                }
            ),
        )
        fb = cluster_correlation_leiden(
            con,
            "n",
            "e",
            output_table="out",
            threshold_match_weight=0.0,
            cannot_link_pairs=[("a", "e")],
            max_component_nodes=4,
            seed=42,
        )
        assert fb == 1
        cm = _cmap(con, "out")
        assert cm["a"] != cm["e"]
        assert cm["d"] == cm["e"]
    finally:
        con.close()


def test_pr43_44_split_conflicting_cluster_uses_all_ml_side_members() -> None:
    """PR43-44: CL conflict split sums affinity to all members of side_u/side_v ML components, not just endpoints u/v."""
    members = ["a", "a2", "b", "m"]
    edges = [("a", "a2", 5.0), ("m", "a2", 100.0), ("m", "b", 1.0)]
    out = corr_constraints._apply_constraints([members], {("a", "a2")}, {("a", "b")}, edges)
    by_node = {x: idx for idx, grp in enumerate(out) for x in grp}
    assert by_node["a"] == by_node["a2"] == by_node["m"]
    assert by_node["b"] != by_node["a"]


def test_pr43_45_46_72_topology_disconnected_bipartite_and_barbell_restart(monkeypatch: pytest.MonkeyPatch) -> None:
    """PR43-45, PR43-46, PR43-72: 0-edge >=4-node hairball, (5,5) bipartite Fiedler path, and Lanczos restart."""
    # PR43-45: 10-node 0-edge cluster is disconnected -> hairball True
    g_empty10 = ig.Graph(n=10, edges=[], directed=False)
    assert detect_hairball_ktruss_cascade(g_empty10) is True
    assert compute_cluster_topology_diagnostics(10, []) == (True, 0.0)

    # PR43-46: (5, 5) bipartite with 18/25 = 0.72 density, zero bridges, high Fiedler >> 0.25 -> NOT a hairball
    bip_55 = [
        (i, 5 + j)
        for i in range(5)
        for j in range(5)
        if (i, j) not in {(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (0, 1), (1, 2)}
    ]
    g_bip55 = ig.Graph(n=10, edges=bip_55, directed=False)
    assert g_bip55.is_bipartite()
    assert len(g_bip55.bridges()) == 0
    assert corr_topology._normalized_laplacian_fiedler(g_bip55, seed=42) > 0.5
    assert detect_hairball_ktruss_cascade(g_bip55, seed=42) is False

    # PR43-72: K3+K3 barbell with symmetric starting vector (invariant-subspace breakdown) recovers exact lambda_2 ~ 0.2047 (vs ~1.167 without restart)
    k3_a = [(0, 1), (1, 2), (0, 2)]
    k3_b = [(3, 4), (4, 5), (3, 5)]
    g_barbell = ig.Graph(n=6, edges=k3_a + k3_b + [(0, 3)], directed=False)
    exact_l2 = corr_topology._normalized_laplacian_fiedler(g_barbell, seed=42)
    assert exact_l2 == pytest.approx(0.204666, abs=1e-3)

    # Force a perfectly symmetric q0 in the even subspace orthogonal to v1 (triggers breakdown at step 1)
    def _sym_init(n: int, v1: list[float], seed: int) -> list[float]:
        del seed
        raw = [0.0, 1.0, -1.0, 0.0, 1.0, -1.0] if n == 6 else [1.0] * n
        orth = corr_topology._project_out_basis(raw, v1, ())
        norm = math.sqrt(sum(x * x for x in orth))
        return [x / norm for x in orth]

    monkeypatch.setattr(corr_topology, "_initial_lanczos_vec", _sym_init)
    restarted_l2 = corr_topology._normalized_laplacian_fiedler(g_barbell, seed=42)
    assert restarted_l2 == pytest.approx(exact_l2, abs=1e-4)


def test_pr43_49_50_71_leiden_nonfinite_neg_tau_case_cl_and_resolution_zero() -> None:
    """PR43-49, PR43-50, PR43-71: Exclude -inf/nan at tau<0, case-insensitive multi-source CL, reject resolution=0.0."""
    con = duckdb.connect(":memory:")
    try:
        # PR43-49: -inf / nan must NOT coerce to 0.0 and merge at tau=-1.0
        con.register("n49", pa.table({"unique_id": pa.array(["a", "b", "c"], type=pa.string())}))
        con.register(
            "e49",
            pa.table(
                {
                    "unique_id_l": pa.array(["a", "b"], type=pa.string()),
                    "unique_id_r": pa.array(["b", "c"], type=pa.string()),
                    "match_weight": pa.array([float("-inf"), float("nan")], type=pa.float64()),
                }
            ),
        )
        cluster_correlation_leiden(con, "n49", "e49", output_table="o49", threshold_match_weight=-1.0, seed=42)
        cm49 = _cmap(con, "o49")
        assert len(set(cm49.values())) == 3

        # PR43-50: Mixed-case multi-source CL=('SourceA:1', 'SourceB:2') is enforced
        con.register(
            "n50",
            pa.table(
                {
                    "unique_id": pa.array(["1", "2"], type=pa.string()),
                    "source_dataset": pa.array(["SourceA", "SourceB"], type=pa.string()),
                }
            ),
        )
        con.register(
            "e50",
            pa.table(
                {
                    "unique_id_l": pa.array(["1"], type=pa.string()),
                    "source_dataset_l": pa.array(["SourceA"], type=pa.string()),
                    "unique_id_r": pa.array(["2"], type=pa.string()),
                    "source_dataset_r": pa.array(["SourceB"], type=pa.string()),
                    "match_weight": pa.array([10.0], type=pa.float64()),
                }
            ),
        )
        cluster_correlation_leiden(
            con,
            "n50",
            "e50",
            output_table="o50",
            threshold_match_weight=0.0,
            cannot_link_pairs=[("SourceA:1", "SourceB:2")],
            seed=42,
        )
        rows50 = con.execute("SELECT source_dataset, unique_id, cluster_id FROM o50").fetchall()
        assert len({str(r[2]) for r in rows50}) == 2

        # PR43-71: resolution=0.0 rejected; positive resolution splits two 4-cliques linked by 0.01 edge
        with pytest.raises(ValueError, match="resolution"):
            cluster_correlation_leiden(con, "n49", "e49", output_table="o71_bad", resolution=0.0)
        nodes71 = [f"a{i}" for i in range(4)] + [f"b{i}" for i in range(4)]
        edges71 = [(f"a{i}", f"a{j}", 5.0) for i in range(4) for j in range(i + 1, 4)]
        edges71 += [(f"b{i}", f"b{j}", 5.0) for i in range(4) for j in range(i + 1, 4)]
        edges71.append(("a0", "b0", 0.01))
        con.register("n71", pa.table({"unique_id": pa.array(nodes71, type=pa.string())}))
        con.register(
            "e71",
            pa.table(
                {
                    "unique_id_l": pa.array([u for u, _, _ in edges71], type=pa.string()),
                    "unique_id_r": pa.array([v for _, v, _ in edges71], type=pa.string()),
                    "match_weight": pa.array([w for _, _, w in edges71], type=pa.float64()),
                }
            ),
        )
        cluster_correlation_leiden(con, "n71", "e71", output_table="o71", threshold_match_weight=0.0, resolution=0.25)
        cm71 = _cmap(con, "o71")
        assert cm71["a0"] == cm71["a1"] == cm71["a2"] == cm71["a3"]
        assert cm71["b0"] == cm71["b1"] == cm71["b2"] == cm71["b3"]
        assert cm71["a0"] != cm71["b0"]
    finally:
        con.close()


@settings(max_examples=capped_examples(40), deadline=None)
@given(
    weights=st.lists(
        st.floats(min_value=-8.0, max_value=8.0, allow_nan=False, allow_infinity=False), min_size=10, max_size=10
    )
)
def test_pr43_70_signed_leiden_positive_connected_and_strictly_positive_igraph_weights(weights: list[float]) -> None:
    """PR43-70: Signed Leiden passes only strictly positive weights to igraph and outputs positive-connected clusters."""
    nodes = [f"n{i}" for i in range(5)]
    pairs = [(nodes[i], nodes[j]) for i in range(5) for j in range(i + 1, 5)]
    edges = [(u, v, w) for (u, v), w in zip(pairs, weights, strict=True)]
    clusters = corr_constraints._leiden_partition(nodes, edges, set(), set(), resolution=0.25, n_iterations=5, seed=42)
    assert sorted(x for g in clusters for x in g) == nodes
    pos_edges = {(u, v) for u, v, w in edges if w > 0.0} | {(v, u) for u, v, w in edges if w > 0.0}
    for grp in clusters:
        if len(grp) <= 1:
            continue
        idx = {u: i for i, u in enumerate(grp)}
        sub_e = [(idx[u], idx[v]) for u in grp for v in grp if u < v and (u, v) in pos_edges]
        assert ig.Graph(n=len(grp), edges=sub_e, directed=False).is_connected()


def test_pr43_112_self_loop_cl_terminates_cleanly() -> None:
    """PR43-112: Direct calls to _apply_constraints / _enforce_cannot_links with self-loop CL (u, u) do not loop."""
    res1 = corr_constraints._enforce_cannot_links([["a", "b"]], {("a", "a")}, [("a", "b", 5.0)], {})
    res2 = corr_constraints._apply_constraints([["a", "b"]], {("a", "a")}, {("a", "a")}, [("a", "b", 5.0)])
    assert res1 == [["a", "b"]]
    assert res2 == [["a", "b"]]
