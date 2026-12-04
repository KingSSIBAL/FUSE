"""Unit tests for gated k-truss hairball cascade and MaxST bottleneck confidence."""

from __future__ import annotations

import igraph as ig  # type: ignore[import-untyped]
import pytest

from fused_engine.cluster import correlation as corr_mod
from fused_engine.cluster.correlation import compute_edge_trussness, compute_maxst_bottleneck_confidence, detect_hairball_ktruss_cascade


def _clique_edges(start: int, size: int) -> list[tuple[int, int]]:
    return [(i, j) for i in range(start, start + size) for j in range(i + 1, start + size)]


def _complete_bipartite(left: int, right: int) -> ig.Graph:
    edges = [(i, left + j) for i in range(left) for j in range(right)]
    return ig.Graph(n=left + right, edges=edges, directed=False)


def test_edge_trussness_handles_empty_invalid_and_duplicate_edges() -> None:
    # Arrange / Act / Assert
    assert compute_edge_trussness([], 0) == {}
    assert compute_edge_trussness([], 5) == {}
    assert compute_edge_trussness([(0, 0), (-1, 2), (1, 9)], 3) == {}

    # Reversed and duplicate edges of a triangle collapse to canonical (u < v)
    truss = compute_edge_trussness([(2, 0), (0, 1), (1, 2), (1, 0), (0, 0)], 3)
    assert truss == {(0, 1): 3, (0, 2): 3, (1, 2): 3}


def test_edge_trussness_exact_on_pair_diamond_cliques_and_bipartite() -> None:
    # Arrange
    k2_edges = [(0, 1)]
    diamond_edges = [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3)]
    k4_edges = _clique_edges(0, 4)
    k5_edges = _clique_edges(0, 5)
    k33_edges = [(i, 3 + j) for i in range(3) for j in range(3)]

    # Act
    truss_k2 = compute_edge_trussness(k2_edges, 2)
    truss_diamond = compute_edge_trussness(diamond_edges, 4)
    truss_k4 = compute_edge_trussness(k4_edges, 4)
    truss_k5 = compute_edge_trussness(k5_edges, 5)
    truss_k33 = compute_edge_trussness(k33_edges, 6)

    # Assert
    assert truss_k2 == {(0, 1): 2}
    # Shared diagonal (0, 1) has initial support 2, but peels to 3-truss once outer edges peel
    assert all(k == 3 for k in truss_diamond.values())
    assert len(truss_diamond) == 5
    assert all(k == 4 for k in truss_k4.values())
    assert all(k == 5 for k in truss_k5.values())
    assert all(k == 2 for k in truss_k33.values())


def test_edge_trussness_distinguishes_bridges_from_cliques() -> None:
    # Arrange: two K4 cliques linked by 2 parallel bridges (0, 4) and (1, 5)
    edges = _clique_edges(0, 4) + _clique_edges(4, 4) + [(0, 4), (1, 5)]

    # Act
    truss = compute_edge_trussness(edges, 8)

    # Assert
    assert truss[(0, 4)] == 2
    assert truss[(1, 5)] == 2
    for e in _clique_edges(0, 4) + _clique_edges(4, 4):
        assert truss[e] == 4


def test_hairball_cascade_preserves_pairs_small_graphs_and_clean_cliques() -> None:
    # Arrange
    empty_4 = ig.Graph(n=4, edges=[], directed=False)
    pair = ig.Graph(n=2, edges=[(0, 1)], directed=False)
    triangle = ig.Graph.Full(3)
    path3 = ig.Graph(n=3, edges=[(0, 1), (1, 2)], directed=False)
    k4 = ig.Graph.Full(4)
    k6 = ig.Graph.Full(6)

    # Act / Assert
    assert detect_hairball_ktruss_cascade(empty_4) is False
    assert detect_hairball_ktruss_cascade(pair) is False
    assert detect_hairball_ktruss_cascade(triangle) is False
    assert detect_hairball_ktruss_cascade(path3) is False
    assert detect_hairball_ktruss_cascade(k4) is False
    assert detect_hairball_ktruss_cascade(k6) is False


def test_hairball_cascade_preserves_clean_bipartite_blocks() -> None:
    # Arrange: bridge-free complete bipartite blocks with density >= 0.45
    k22 = _complete_bipartite(2, 2)
    k23 = _complete_bipartite(2, 3)
    k33 = _complete_bipartite(3, 3)
    k44 = _complete_bipartite(4, 4)

    # Act / Assert
    assert detect_hairball_ktruss_cascade(k22) is False
    assert detect_hairball_ktruss_cascade(k23) is False
    assert detect_hairball_ktruss_cascade(k33) is False
    assert detect_hairball_ktruss_cascade(k44) is False


def test_hairball_cascade_detects_bowties_parallel_bridges_and_chains() -> None:
    # Arrange
    bowtie_k3 = ig.Graph(n=6, edges=_clique_edges(0, 3) + _clique_edges(3, 3) + [(0, 3)], directed=False)
    bowtie_k4 = ig.Graph(n=8, edges=_clique_edges(0, 4) + _clique_edges(4, 4) + [(0, 4)], directed=False)
    parallel_bridge = ig.Graph(n=8, edges=_clique_edges(0, 4) + _clique_edges(4, 4) + [(0, 4), (1, 5)], directed=False)
    chain_3_single = ig.Graph(n=12, edges=_clique_edges(0, 4) + _clique_edges(4, 4) + _clique_edges(8, 4) + [(0, 4), (5, 8)], directed=False)
    chain_3_parallel = ig.Graph(n=12, edges=_clique_edges(0, 4) + _clique_edges(4, 4) + _clique_edges(8, 4) + [(0, 4), (1, 5), (6, 8), (7, 9)], directed=False)
    sparse_ring = ig.Graph.Ring(6)

    # Act / Assert
    assert detect_hairball_ktruss_cascade(bowtie_k3) is True
    assert detect_hairball_ktruss_cascade(bowtie_k4) is True
    assert len(parallel_bridge.bridges()) == 0
    assert detect_hairball_ktruss_cascade(parallel_bridge) is True
    assert detect_hairball_ktruss_cascade(chain_3_single) is True
    assert len(chain_3_parallel.bridges()) == 0
    assert detect_hairball_ktruss_cascade(chain_3_parallel) is True
    assert detect_hairball_ktruss_cascade(sparse_ring) is True


def test_hairball_cascade_fiedler_fallback_detects_triangle_supported_bridge() -> None:
    # Arrange: two K4 cliques joined by triangle-supported bridge (0, 4), (0, 5)
    # Neither g.bridges() nor trussness <= 2 peeling disconnects this graph.
    edges = _clique_edges(0, 4) + _clique_edges(4, 4) + [(0, 4), (0, 5)]
    g = ig.Graph(n=8, edges=edges, directed=False)
    truss = compute_edge_trussness(edges, 8)

    # Act
    is_hairball = detect_hairball_ktruss_cascade(g)

    # Assert
    assert len(g.bridges()) == 0
    assert min(truss.values()) >= 3
    assert is_hairball is True


def test_maxst_bottleneck_edge_cases_and_validation() -> None:
    # Arrange
    empty = ig.Graph(n=0, edges=[], directed=False)
    singleton = ig.Graph(n=1, edges=[], directed=False)
    two_isolated = ig.Graph(n=2, edges=[], directed=False)
    disjoint_pairs = ig.Graph(n=4, edges=[(0, 1), (2, 3)], directed=False)
    pair = ig.Graph(n=2, edges=[(0, 1)], directed=False)

    # Act / Assert
    assert compute_maxst_bottleneck_confidence(empty, []) == pytest.approx(1.0)
    assert compute_maxst_bottleneck_confidence(singleton, []) == pytest.approx(1.0)
    assert compute_maxst_bottleneck_confidence(two_isolated, []) == pytest.approx(0.0)
    assert compute_maxst_bottleneck_confidence(disjoint_pairs, [0.95, 0.95]) == pytest.approx(0.0)
    assert compute_maxst_bottleneck_confidence(pair, [0.87]) == pytest.approx(0.87)

    with pytest.raises(ValueError, match="edge_probs length"):
        compute_maxst_bottleneck_confidence(pair, [0.8, 0.9])
    with pytest.raises(ValueError, match="finite"):
        compute_maxst_bottleneck_confidence(pair, [float("nan")])
    with pytest.raises(ValueError, match="finite"):
        compute_maxst_bottleneck_confidence(pair, [float("inf")])


def test_maxst_bottleneck_separates_clean_cliques_from_bridged_barbells() -> None:
    # Arrange: clean K4 clique with one weak noisy edge vs bridged barbells and 3-clique chain
    k4_edges = _clique_edges(0, 4)
    g_clean = ig.Graph(n=4, edges=k4_edges, directed=False)
    clean_probs = [0.95] * len(k4_edges)
    noisy_clique_probs = [0.15] + [0.95] * (len(k4_edges) - 1)

    barbell_edges = _clique_edges(0, 4) + _clique_edges(4, 4) + [(0, 4)]
    g_barbell = ig.Graph(n=8, edges=barbell_edges, directed=False)
    barbell_probs = [0.95] * 12 + [0.42]

    parallel_edges = _clique_edges(0, 4) + _clique_edges(4, 4) + [(0, 4), (1, 5)]
    g_parallel = ig.Graph(n=8, edges=parallel_edges, directed=False)
    parallel_probs = [0.95] * 12 + [0.40, 0.58]

    chain_edges = _clique_edges(0, 4) + _clique_edges(4, 4) + _clique_edges(8, 4) + [(0, 4), (5, 8)]
    g_chain = ig.Graph(n=12, edges=chain_edges, directed=False)
    chain_probs = [0.95] * 18 + [0.70, 0.35]

    # Act
    conf_clean = compute_maxst_bottleneck_confidence(g_clean, clean_probs)
    conf_noisy_clique = compute_maxst_bottleneck_confidence(g_clean, noisy_clique_probs)
    conf_barbell = compute_maxst_bottleneck_confidence(g_barbell, barbell_probs)
    conf_parallel = compute_maxst_bottleneck_confidence(g_parallel, parallel_probs)
    conf_chain = compute_maxst_bottleneck_confidence(g_chain, chain_probs)

    # Assert
    assert conf_clean == pytest.approx(0.95)
    assert conf_noisy_clique == pytest.approx(0.95)
    assert conf_barbell == pytest.approx(0.42)
    assert conf_parallel == pytest.approx(0.58)
    assert conf_chain == pytest.approx(0.35)
    assert conf_clean > conf_parallel > conf_barbell > conf_chain


def test_ktruss_gating_n4_boundary_two_k3_bridge_and_sparse_bipartite() -> None:
    """Verify exact n==4 gate, two K3 triangles joined by 2-truss bridge, and sparse bipartite (<0.45) hairball detection."""
    # n=4 path (0-1-2-3): must be flagged (kills n < 4 -> n < 5)
    g_p4 = ig.Graph(n=4, edges=[(0, 1), (1, 2), (2, 3)])
    assert detect_hairball_ktruss_cascade(g_p4) is True

    # Two K3 triangles joined by 2 parallel edges (no 1-edge bridges, trussness of bridge edges == 2, triangles == 3)
    g_2k3 = ig.Graph(n=6, edges=[(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (0, 3), (1, 4)])
    tr = compute_edge_trussness(g_2k3.get_edgelist(), g_2k3.vcount())
    assert tr[(0, 3)] == 2
    assert tr[(0, 1)] == 3
    assert detect_hairball_ktruss_cascade(g_2k3) is True

    # Sparse bipartite cycle C8 (density = 8/28 = 0.286 < 0.45, no bridges): must be flagged as hairball
    g_c8 = ig.Graph.Ring(8, circular=True)
    assert g_c8.is_bipartite()
    assert detect_hairball_ktruss_cascade(g_c8) is True


def test_normalized_laplacian_fiedler_exact_spectra_and_edge_cases() -> None:
    """Verify exact Fiedler values on non-regular graphs, disconnected graphs, K2, and K1."""
    g_star = ig.Graph.Star(5, mode="undirected")
    g_path4 = ig.Graph(n=4, edges=[(0, 1), (1, 2), (2, 3)], directed=False)
    g_disconn = ig.Graph(n=4, edges=[(0, 1), (2, 3)], directed=False)
    g_isolated = ig.Graph(n=3, edges=[(0, 1)], directed=False)
    g_k2 = ig.Graph(n=2, edges=[(0, 1)], directed=False)
    g_k1 = ig.Graph(n=1, edges=[], directed=False)

    assert corr_mod._normalized_laplacian_fiedler(g_star) == pytest.approx(1.0, abs=1e-4)
    assert corr_mod._normalized_laplacian_fiedler(g_path4) == pytest.approx(0.5, abs=1e-4)
    assert corr_mod._normalized_laplacian_fiedler(g_disconn) == pytest.approx(0.0, abs=1e-4)
    assert corr_mod._normalized_laplacian_fiedler(g_isolated) == pytest.approx(0.0)
    assert corr_mod._normalized_laplacian_fiedler(g_k2) == pytest.approx(2.0, abs=1e-4)
    assert corr_mod._normalized_laplacian_fiedler(g_k1) == pytest.approx(0.0)
    g_p40 = ig.Graph(n=40, edges=[(i, i + 1) for i in range(39)], directed=False)
    assert 0.0 < corr_mod._normalized_laplacian_fiedler(g_p40) < 0.05


def test_truss_cascading_peel_oob_boundaries_and_non_disconnecting_two_truss() -> None:
    """Verify multi-decrement cascading peeling, exact OOB bounds, 3-truss + 2-truss chord, and exact 0.45 bipartite."""
    # Exact u == n_vertices and v == n_vertices out-of-bounds edges must be ignored
    assert compute_edge_trussness([(3, 1), (1, 3), (-1, 0), (0, -1)], 3) == {}
    assert compute_edge_trussness([(0, 1), (3, 0), (1, 3)], 3) == {(0, 1): 2}

    # Overlapping 4-truss (K4 on 0..3) + two 3-truss triangles sharing (0, 1):
    # (0, 1) starts with support 4 and cascades down twice to trussness 4 as outer 3-truss edges peel.
    cascade_edges = [*_clique_edges(0, 4), (0, 4), (1, 4), (0, 5), (1, 5)]
    tr_cascade = compute_edge_trussness(cascade_edges, 6)
    for e in _clique_edges(0, 4):
        assert tr_cascade[e] == 4
    for e in [(0, 4), (1, 4), (0, 5), (1, 5)]:
        assert tr_cascade[e] == 3

    # Clean connected 3-truss strip with one non-disconnecting 2-truss chord (0, 5)
    edges_3t = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (2, 4), (3, 4), (3, 5), (4, 5), (0, 5)]
    g_3t = ig.Graph(n=6, edges=edges_3t, directed=False)
    tr_3t = compute_edge_trussness(edges_3t, 6)
    assert tr_3t[(0, 5)] == 2
    assert all(k == 3 for e, k in tr_3t.items() if e != (0, 5))
    assert len(g_3t.bridges()) == 0
    assert detect_hairball_ktruss_cascade(g_3t) is False

    # Exact density == 0.45 bridge-free bipartite (n=16, m=54 => 54/120 == 0.45)
    bip_edges = [(i, 8 + j) for i in range(8) for j in range(8) if not (i == j or (i == 0 and j == 1) or (i == 1 and j == 2))]
    g_bip45 = ig.Graph(n=16, edges=bip_edges, directed=False)
    assert g_bip45.ecount() == 54
    assert g_bip45.density() == pytest.approx(0.45)
    assert g_bip45.is_bipartite()
    assert len(g_bip45.bridges()) == 0
    assert detect_hairball_ktruss_cascade(g_bip45) is False
