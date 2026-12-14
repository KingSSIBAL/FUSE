"""Unit and Hypothesis property tests for gated k-truss hairball cascade and MaxST bottleneck confidence."""

from __future__ import annotations

import igraph as ig  # type: ignore[import-untyped]
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fused_engine.cluster import correlation as corr_mod
from fused_engine.cluster.correlation import (
    compute_edge_trussness,
    compute_maxst_bottleneck_confidence,
    detect_hairball_ktruss_cascade,
)
from tests.conftest import capped_examples


def _clique_edges(start: int, size: int) -> list[tuple[int, int]]:
    return [(i, j) for i in range(start, start + size) for j in range(i + 1, start + size)]


def _complete_bipartite(left: int, right: int) -> ig.Graph:
    edges = [(i, left + j) for i in range(left) for j in range(right)]
    return ig.Graph(n=left + right, edges=edges, directed=False)


def test_lanczos_sturm_orthogonalize_and_initial_vec_unit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover _sturm_count_gt (exact zero pivot), _tridiagonal_max_eig bounds, _orthogonalize_twice, and _initial_lanczos_vec fallbacks."""
    import math
    import random

    from fused_engine.cluster.correlation import topology as topo_mod

    # 1) _sturm_count_gt: exact zero pivot d=0 -> -1e-300, non-uniform betas[i-1], and shift comparisons
    assert topo_mod._sturm_count_gt([1.0, 1.0], [1.0], 1.0) == 1
    assert topo_mod._sturm_count_gt([1.0, -1.0], [1.0], 1.0) == 1
    assert topo_mod._sturm_count_gt([0.5, 0.5], [0.5], -1.0) == 2
    assert topo_mod._sturm_count_gt([0.5, 0.5], [0.5], 0.0) == 1
    assert topo_mod._sturm_count_gt([0.5, 0.5], [0.5], 1.0) == 0
    assert topo_mod._sturm_count_gt([0.5, 1.0, 1.5], [0.2, 0.8], 1.2) == 1

    # 2) _tridiagonal_max_eig: exact bounds at -5e-10, 0.0, 2.0, and 60-iter bisection precision
    assert topo_mod._tridiagonal_max_eig([-5e-10], []) == pytest.approx(-5e-10, abs=1e-12)
    assert topo_mod._tridiagonal_max_eig([0.0], []) == pytest.approx(0.0, abs=1e-12)
    assert topo_mod._tridiagonal_max_eig([2.0], []) == pytest.approx(2.0, abs=1e-12)
    assert topo_mod._tridiagonal_max_eig([0.4, 0.6, 0.8], [0.2, 0.3]) == pytest.approx(1.0390624159197626, abs=1e-12)

    # 2b) 60-step Lanczos cap precision on P_65 (distinguishes 59 vs 60 vs 61 steps and step+1 >= max_steps)
    g_p65 = ig.Graph(n=65, edges=[(i, i + 1) for i in range(64)], directed=False)
    assert topo_mod._normalized_laplacian_fiedler(g_p65, seed=42) == pytest.approx(0.001204593378864, abs=1e-9)

    # 3) _orthogonalize_twice: projects against v1 and multi-vector q_basis (2 passes beat 1 on near-collinear inputs)
    v1 = [1.0, 0.0, 0.0]
    q0 = [0.0, 1.0, 0.0]
    q1 = [0.0, 1e-9, 1.0]
    w_orth = topo_mod._orthogonalize_twice([1e8, 1e8, 1.0], v1, [q0, q1])
    assert abs(sum(a * b for a, b in zip(w_orth, v1, strict=True))) < 1e-12
    assert abs(sum(a * b for a, b in zip(w_orth, q0, strict=True))) < 1e-12
    assert abs(sum(a * b for a, b in zip(w_orth, q1, strict=True))) < 1e-12

    # 4) _initial_lanczos_vec: zero random draw triggers deterministic basis fallback; aligned v1=[1,0] triggers None
    monkeypatch.setattr(random.Random, "gauss", lambda _self, _mu, _sigma: 0.0)
    v1_uni = [1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)]
    q_fb = topo_mod._initial_lanczos_vec(2, v1_uni, seed=42)
    assert q_fb is not None
    assert sum(x * x for x in q_fb) == pytest.approx(1.0)
    assert abs(sum(a * b for a, b in zip(q_fb, v1_uni, strict=True))) < 1e-12
    assert topo_mod._initial_lanczos_vec(2, [1.0, 0.0], seed=42) is None

    # 5) _normalized_laplacian_fiedler when q0 is None returns 2.0; disconnected bridge-free K3+K3 returns True
    monkeypatch.setattr(topo_mod, "_initial_lanczos_vec", lambda _n, _v1, _seed: None)
    g_k2 = ig.Graph(n=2, edges=[(0, 1)], directed=False)
    assert topo_mod._normalized_laplacian_fiedler(g_k2, seed=7) == 2.0
    g_two_k3 = ig.Graph(n=6, edges=[(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)], directed=False)
    assert len(g_two_k3.bridges()) == 0
    assert detect_hairball_ktruss_cascade(g_two_k3, seed=7) is True


def test_topology_seed_defaults_and_fiedler_clamp_threshold_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover seed=42 defaults across topology API, [0.0, 2.0] Fiedler clamps, and exact < 0.25 hairball boundary."""
    from fused_engine.cluster.correlation import topology as topo_mod

    g_k4 = ig.Graph.Full(4)
    seen_init_seeds: list[int] = []
    orig_init = topo_mod._initial_lanczos_vec

    def _spy_init(n: int, v1: list[float], seed: int) -> list[float] | None:
        seen_init_seeds.append(seed)
        return orig_init(n, v1, seed)

    monkeypatch.setattr(topo_mod, "_initial_lanczos_vec", _spy_init)
    topo_mod._normalized_laplacian_fiedler(g_k4)
    detect_hairball_ktruss_cascade(g_k4)
    corr_mod.compute_cluster_topology_diagnostics(
        4, [("a", "b", 0.9), ("b", "c", 0.9), ("c", "d", 0.9), ("d", "a", 0.9), ("a", "c", 0.9), ("b", "d", 0.9)]
    )
    assert seen_init_seeds == [42, 42, 42]

    monkeypatch.setattr(topo_mod, "_tridiagonal_max_eig", lambda _a, _b: 2.5)
    assert topo_mod._normalized_laplacian_fiedler(g_k4, seed=7) == 0.0
    monkeypatch.setattr(topo_mod, "_tridiagonal_max_eig", lambda _a, _b: -0.5)
    assert topo_mod._normalized_laplacian_fiedler(g_k4, seed=7) == 2.0

    monkeypatch.setattr(topo_mod, "_normalized_laplacian_fiedler", lambda _g, *, seed=42: 0.25)
    assert detect_hairball_ktruss_cascade(g_k4) is False


def test_lanczos_orth_reorthogonalization_and_tridiag_shapes_unit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Lanczos step-wise w orthogonality, early K4 breakdown, P5 step-cap shapes, self-loop guard, and strict qj length."""
    from fused_engine.cluster.correlation import topology as topo_mod

    with pytest.raises(ValueError, match="zip"):
        topo_mod._orthogonalize_twice([1.0, 2.0], [1.0, 0.0], [[1.0]])

    g_loop = ig.Graph(n=1, edges=[(0, 0)], directed=False)
    assert topo_mod._normalized_laplacian_fiedler(g_loop, seed=42) == 0.0

    orth_dots: list[float] = []
    orig_orth = topo_mod._orthogonalize_twice

    def _spy_orth(w: list[float], v1: list[float], q_basis: list[list[float]]) -> list[float]:
        if q_basis:
            orth_dots.append(max(abs(sum(a * b for a, b in zip(w, qj, strict=True))) for qj in q_basis))
        return orig_orth(w, v1, q_basis)

    tridiag_shapes: list[tuple[int, int]] = []
    orig_tri = topo_mod._tridiagonal_max_eig

    def _spy_tri(alphas: list[float], betas: list[float]) -> float:
        tridiag_shapes.append((len(alphas), len(betas)))
        return orig_tri(alphas, betas)

    monkeypatch.setattr(topo_mod, "_orthogonalize_twice", _spy_orth)
    monkeypatch.setattr(topo_mod, "_tridiagonal_max_eig", _spy_tri)

    g_p5 = ig.Graph(n=5, edges=[(0, 1), (1, 2), (2, 3), (3, 4)], directed=False)
    assert topo_mod._normalized_laplacian_fiedler(g_p5, seed=42) == pytest.approx(0.29289321881345254, abs=1e-9)
    assert topo_mod._normalized_laplacian_fiedler(ig.Graph.Full(4), seed=42) == pytest.approx(4.0 / 3.0, abs=1e-9)
    assert len(orth_dots) >= 4
    assert max(orth_dots) < 1e-10
    assert tridiag_shapes == [(4, 3), (3, 2)]


def test_edge_trussness_handles_empty_invalid_and_duplicate_edges() -> None:
    assert compute_edge_trussness([], 0) == {}
    assert compute_edge_trussness([], 5) == {}
    assert compute_edge_trussness([(0, 0), (-1, 2), (1, 9)], 3) == {}

    truss = compute_edge_trussness([(2, 0), (0, 1), (1, 2), (1, 0), (0, 0)], 3)
    assert truss == {(0, 1): 3, (0, 2): 3, (1, 2): 3}


def test_edge_trussness_exact_on_pair_diamond_cliques_and_bipartite() -> None:
    k2_edges = [(0, 1)]
    diamond_edges = [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3)]
    k4_edges = _clique_edges(0, 4)
    k5_edges = _clique_edges(0, 5)
    k33_edges = [(i, 3 + j) for i in range(3) for j in range(3)]

    truss_k2 = compute_edge_trussness(k2_edges, 2)
    truss_diamond = compute_edge_trussness(diamond_edges, 4)
    truss_k4 = compute_edge_trussness(k4_edges, 4)
    truss_k5 = compute_edge_trussness(k5_edges, 5)
    truss_k33 = compute_edge_trussness(k33_edges, 6)

    assert truss_k2 == {(0, 1): 2}
    assert all(k == 3 for k in truss_diamond.values())
    assert len(truss_diamond) == 5
    assert all(k == 4 for k in truss_k4.values())
    assert all(k == 5 for k in truss_k5.values())
    assert all(k == 2 for k in truss_k33.values())


def test_edge_trussness_distinguishes_bridges_from_cliques() -> None:
    edges = _clique_edges(0, 4) + _clique_edges(4, 4) + [(0, 4), (1, 5)]
    truss = compute_edge_trussness(edges, 8)
    assert truss[(0, 4)] == 2
    assert truss[(1, 5)] == 2
    for e in _clique_edges(0, 4) + _clique_edges(4, 4):
        assert truss[e] == 4


def test_hairball_cascade_preserves_pairs_small_graphs_and_clean_cliques() -> None:
    empty_4 = ig.Graph(n=4, edges=[], directed=False)
    pair = ig.Graph(n=2, edges=[(0, 1)], directed=False)
    triangle = ig.Graph.Full(3)
    path3 = ig.Graph(n=3, edges=[(0, 1), (1, 2)], directed=False)
    k4 = ig.Graph.Full(4)
    k6 = ig.Graph.Full(6)

    assert detect_hairball_ktruss_cascade(empty_4) is True
    assert detect_hairball_ktruss_cascade(pair) is False
    assert detect_hairball_ktruss_cascade(triangle) is False
    assert detect_hairball_ktruss_cascade(path3) is False
    assert detect_hairball_ktruss_cascade(k4) is False
    assert detect_hairball_ktruss_cascade(k6) is False


def test_hairball_cascade_preserves_clean_bipartite_blocks_including_asymmetric_k26() -> None:
    """Verify W3-S3-02: bipartite density |E| / (n0 * n1) >= 0.75 preserves K_{2,6} (overall simple density 12/28 < 0.45)."""
    k22 = _complete_bipartite(2, 2)
    k23 = _complete_bipartite(2, 3)
    k33 = _complete_bipartite(3, 3)
    k44 = _complete_bipartite(4, 4)
    k26 = _complete_bipartite(2, 6)

    assert detect_hairball_ktruss_cascade(k22) is False
    assert detect_hairball_ktruss_cascade(k23) is False
    assert detect_hairball_ktruss_cascade(k33) is False
    assert detect_hairball_ktruss_cascade(k44) is False
    assert k26.density() < 0.45
    assert detect_hairball_ktruss_cascade(k26) is False


def test_hairball_cascade_detects_bowties_parallel_bridges_and_chains() -> None:
    bowtie_k3 = ig.Graph(n=6, edges=_clique_edges(0, 3) + _clique_edges(3, 3) + [(0, 3)], directed=False)
    bowtie_k4 = ig.Graph(n=8, edges=_clique_edges(0, 4) + _clique_edges(4, 4) + [(0, 4)], directed=False)
    parallel_bridge = ig.Graph(n=8, edges=_clique_edges(0, 4) + _clique_edges(4, 4) + [(0, 4), (1, 5)], directed=False)
    chain_3_single = ig.Graph(
        n=12, edges=_clique_edges(0, 4) + _clique_edges(4, 4) + _clique_edges(8, 4) + [(0, 4), (5, 8)], directed=False
    )
    chain_3_parallel = ig.Graph(
        n=12,
        edges=_clique_edges(0, 4) + _clique_edges(4, 4) + _clique_edges(8, 4) + [(0, 4), (1, 5), (6, 8), (7, 9)],
        directed=False,
    )
    sparse_ring = ig.Graph.Ring(6)

    assert detect_hairball_ktruss_cascade(bowtie_k3) is True
    assert detect_hairball_ktruss_cascade(bowtie_k4) is True
    assert len(parallel_bridge.bridges()) == 0
    assert detect_hairball_ktruss_cascade(parallel_bridge) is True
    assert detect_hairball_ktruss_cascade(chain_3_single) is True
    assert len(chain_3_parallel.bridges()) == 0
    assert detect_hairball_ktruss_cascade(chain_3_parallel) is True
    assert detect_hairball_ktruss_cascade(sparse_ring) is True


def test_hairball_cascade_fiedler_fallback_detects_triangle_supported_bridge() -> None:
    edges = _clique_edges(0, 4) + _clique_edges(4, 4) + [(0, 4), (0, 5)]
    g = ig.Graph(n=8, edges=edges, directed=False)
    truss = compute_edge_trussness(edges, 8)

    is_hairball = detect_hairball_ktruss_cascade(g)

    assert len(g.bridges()) == 0
    assert min(truss.values()) >= 3
    assert is_hairball is True


def test_maxst_bottleneck_edge_cases_and_validation() -> None:
    empty = ig.Graph(n=0, edges=[], directed=False)
    singleton = ig.Graph(n=1, edges=[], directed=False)
    two_isolated = ig.Graph(n=2, edges=[], directed=False)
    disjoint_pairs = ig.Graph(n=4, edges=[(0, 1), (2, 3)], directed=False)
    pair = ig.Graph(n=2, edges=[(0, 1)], directed=False)

    assert compute_maxst_bottleneck_confidence(empty, []) == pytest.approx(1.0)
    assert compute_maxst_bottleneck_confidence(singleton, []) == pytest.approx(1.0)
    assert compute_maxst_bottleneck_confidence(two_isolated, []) == pytest.approx(0.0)
    assert compute_maxst_bottleneck_confidence(disjoint_pairs, [0.95, 0.95]) == pytest.approx(0.0)
    assert compute_maxst_bottleneck_confidence(pair, [0.87]) == pytest.approx(0.87)
    assert compute_maxst_bottleneck_confidence(pair, [0.0]) == 0.0
    assert compute_maxst_bottleneck_confidence(pair, [1.0]) == 1.0

    with pytest.raises(ValueError, match="edge_probs length"):
        compute_maxst_bottleneck_confidence(pair, [0.8, 0.9])
    for bad_p in (float("nan"), float("inf"), -0.01, 1.01, True):
        with pytest.raises(ValueError, match="finite"):
            compute_maxst_bottleneck_confidence(pair, [bad_p])


def test_simple_undirected_graph_validation_and_size_caps() -> None:
    """Verify W3-S3-01 vertex/edge caps + active vertex compression and W3-S3-02 simple undirected graph guards."""
    g_dir = ig.Graph(n=4, edges=[(0, 1), (1, 2)], directed=True)
    g_loop = ig.Graph(n=4, edges=[(0, 0), (0, 1)], directed=False)
    g_multi = ig.Graph(n=4, edges=[(0, 1), (0, 1)], directed=False)
    for bad_g, match in ((g_dir, "undirected"), (g_loop, "self-loops"), (g_multi, "multiple")):
        with pytest.raises(ValueError, match=match):
            detect_hairball_ktruss_cascade(bad_g)
        with pytest.raises(ValueError, match=match):
            compute_maxst_bottleneck_confidence(bad_g, [0.5, 0.5])

    # Active vertex compression: sparse triangle inside n_vertices = 49_999 runs without allocating 50k sets
    sparse_tri = compute_edge_trussness([(0, 25_000), (25_000, 49_998), (0, 49_998)], 49_999)
    assert sparse_tri == {(0, 25_000): 3, (0, 49_998): 3, (25_000, 49_998): 3}

    with pytest.raises(ValueError, match="exceeds trussness cap"):
        compute_edge_trussness([(0, 1)], 10, max_vertices=5)
    with pytest.raises(ValueError, match="exceeds trussness cap"):
        compute_edge_trussness([(0, 1), (1, 2), (0, 2)], 4, max_edges=2)
    with pytest.raises(ValueError, match="max_vertices"):
        compute_edge_trussness([(0, 1)], 2, max_vertices=0)
    with pytest.raises(ValueError, match="n_vertices"):
        compute_edge_trussness([(0, 1)], True)
    with pytest.raises(ValueError, match="Edge endpoints"):
        compute_edge_trussness([(True, 1)], 3)

    g_k4 = ig.Graph.Full(4)
    assert detect_hairball_ktruss_cascade(g_k4, max_vertices=3) is True
    assert detect_hairball_ktruss_cascade(g_k4, max_edges=5) is True
    with pytest.raises(ValueError, match="max_vertices"):
        detect_hairball_ktruss_cascade(g_k4, max_vertices=True)


def test_maxst_bottleneck_separates_clean_cliques_from_bridged_barbells() -> None:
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

    conf_clean = compute_maxst_bottleneck_confidence(g_clean, clean_probs)
    conf_noisy_clique = compute_maxst_bottleneck_confidence(g_clean, noisy_clique_probs)
    conf_barbell = compute_maxst_bottleneck_confidence(g_barbell, barbell_probs)
    conf_parallel = compute_maxst_bottleneck_confidence(g_parallel, parallel_probs)
    conf_chain = compute_maxst_bottleneck_confidence(g_chain, chain_probs)

    assert conf_clean == pytest.approx(0.95)
    assert conf_noisy_clique == pytest.approx(0.95)
    assert conf_barbell == pytest.approx(0.42)
    assert conf_parallel == pytest.approx(0.58)
    assert conf_chain == pytest.approx(0.35)
    assert conf_clean > conf_parallel > conf_barbell > conf_chain


def test_ktruss_gating_n4_boundary_two_k3_bridge_and_sparse_bipartite() -> None:
    g_p4 = ig.Graph(n=4, edges=[(0, 1), (1, 2), (2, 3)])
    assert detect_hairball_ktruss_cascade(g_p4) is True

    g_2k3 = ig.Graph(n=6, edges=[(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (0, 3), (1, 4)])
    tr = compute_edge_trussness(g_2k3.get_edgelist(), g_2k3.vcount())
    assert tr[(0, 3)] == 2
    assert tr[(0, 1)] == 3
    assert detect_hairball_ktruss_cascade(g_2k3) is True

    g_c8 = ig.Graph.Ring(8, circular=True)
    assert g_c8.is_bipartite()
    assert detect_hairball_ktruss_cascade(g_c8) is True


def test_normalized_laplacian_fiedler_exact_spectra_and_edge_cases() -> None:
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


def test_truss_cascading_peel_oob_boundaries_and_bipartite_075_boundary() -> None:
    """Verify cascading peel, OOB bounds, 3-truss + 2-truss chord, exact 0.75 bipartite density gate, and disconnected bipartite."""
    assert compute_edge_trussness([(3, 1), (1, 3), (-1, 0), (0, -1)], 3) == {}
    assert compute_edge_trussness([(0, 1), (3, 0), (1, 3)], 3) == {(0, 1): 2}

    cascade_edges = [*_clique_edges(0, 4), (0, 4), (1, 4), (0, 5), (1, 5)]
    tr_cascade = compute_edge_trussness(cascade_edges, 6)
    for e in _clique_edges(0, 4):
        assert tr_cascade[e] == 4
    for e in [(0, 4), (1, 4), (0, 5), (1, 5)]:
        assert tr_cascade[e] == 3

    edges_3t = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (2, 4), (3, 4), (3, 5), (4, 5), (0, 5)]
    g_3t = ig.Graph(n=6, edges=edges_3t, directed=False)
    tr_3t = compute_edge_trussness(edges_3t, 6)
    assert tr_3t[(0, 5)] == 2
    assert all(k == 3 for e, k in tr_3t.items() if e != (0, 5))
    assert detect_hairball_ktruss_cascade(g_3t) is False

    # Exact bipartite density == 48 / 64 == 0.75 (6-regular 8x8 bridge-free bipartite) -> False, vs 47 / 64 < 0.75 -> True
    bip_48 = [(i, 8 + j) for i in range(8) for j in range(8) if (j - i) % 8 not in (0, 1)]
    g_bip75 = ig.Graph(n=16, edges=bip_48, directed=False)
    assert g_bip75.ecount() == 48
    assert detect_hairball_ktruss_cascade(g_bip75) is False

    g_bip_below = ig.Graph(n=16, edges=bip_48[:-1], directed=False)
    assert g_bip_below.ecount() == 47
    # PR43-46: 47/64 bipartite has dense C4 butterfly support and high Fiedler >> 0.25 -> not a hairball
    assert detect_hairball_ktruss_cascade(g_bip_below) is False

    # Disconnected K_{10,10} + K_{2,2} has bipartite density 104 / 144 < 0.75, and K_{20,20} + K_{2,2} has 404 / 484 > 0.75 -> still hairball!
    disconn_edges = [(i, 20 + j) for i in range(20) for j in range(20)] + [
        (40 + i, 42 + j) for i in range(2) for j in range(2)
    ]
    g_disconn_bip = ig.Graph(n=44, edges=disconn_edges, directed=False)
    assert detect_hairball_ktruss_cascade(g_disconn_bip) is True


@st.composite
def _simple_graph_and_probs(draw: st.DrawFn) -> tuple[int, list[tuple[int, int]], list[float], int, int]:
    n = draw(st.integers(min_value=2, max_value=9))
    all_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    chosen = draw(st.lists(st.sampled_from(all_pairs), min_size=1, max_size=len(all_pairs), unique=True))
    probs = [draw(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)) for _ in chosen]
    a = draw(st.integers(min_value=2, max_value=6))
    b = draw(st.integers(min_value=2, max_value=6))
    return n, chosen, probs, a, b


@given(data=_simple_graph_and_probs())
@settings(max_examples=capped_examples(40), deadline=None)
def test_property_trussness_maxst_and_complete_bipartite_invariants(
    data: tuple[int, list[tuple[int, int]], list[float], int, int],
) -> None:
    """Property (W3-S3-06): trussness >= 2 & reversal-invariant, MaxST bottleneck in [min(p), max(p)], and K_{a,b} never flagged hairball."""
    n, edges, probs, a, b = data
    tr = compute_edge_trussness(edges, n)
    tr_rev = compute_edge_trussness([(v, u) for u, v in reversed(edges)], n)
    assert tr == tr_rev
    assert len(tr) == len(edges)
    assert all(2 <= k <= n for k in tr.values())

    g = ig.Graph(n=n, edges=edges, directed=False)
    conf = compute_maxst_bottleneck_confidence(g, probs)
    if bool(g.is_connected()):
        assert min(probs) - 1e-12 <= conf <= max(probs) + 1e-12
        boosted = [min(1.0, p + 0.05) for p in probs]
        assert compute_maxst_bottleneck_confidence(g, boosted) >= conf - 1e-12
    else:
        assert conf == 0.0

    assert detect_hairball_ktruss_cascade(_complete_bipartite(a, b)) is False


def test_default_ktruss_caps_and_cluster_topology_diagnostics() -> None:
    assert corr_mod._MAX_KTRUSS_NODES == 2_000
    assert corr_mod._MAX_KTRUSS_EDGES == 20_000

    # Oversized vertex graph degrades safely to True without running O(|E|^1.5) truss peeling
    g_over_nodes = ig.Graph(n=corr_mod._MAX_KTRUSS_NODES + 1, edges=[(0, 1)], directed=False)
    assert detect_hairball_ktruss_cascade(g_over_nodes) is True

    # compute_cluster_topology_diagnostics edge cases & cap degradation
    assert corr_mod.compute_cluster_topology_diagnostics(1, []) == (False, 1.0)
    assert corr_mod.compute_cluster_topology_diagnostics(0, []) == (False, 1.0)
    assert corr_mod.compute_cluster_topology_diagnostics(corr_mod._MAX_KTRUSS_NODES + 1, [("a", "b", 0.9)]) == (
        True,
        0.0,
    )
    assert corr_mod.compute_cluster_topology_diagnostics(4, [("a", "a", 0.9)]) == (True, 0.0)
    assert corr_mod.compute_cluster_topology_diagnostics(
        2, [("a", "b", 0.9), ("b", "a", 0.7), ("a", "b", float("nan"))]
    ) == (False, 0.9)
    assert corr_mod.compute_cluster_topology_diagnostics(
        2, [("a", "b", 0.9), ("c", "d", 0.9), ("e", "f", 0.9)], max_vertices=4
    ) == (True, 0.0)
    assert corr_mod.compute_cluster_topology_diagnostics(
        4, [("a", "b", 0.9), ("b", "c", 0.9), ("c", "d", 0.9)], max_edges=2
    ) == (True, 0.0)


def _jacobi_rotate(a: list[list[float]], p: int, q: int) -> None:
    import math

    apq = a[p][q]
    app, aqq = a[p][p], a[q][q]
    tau = (aqq - app) / (2.0 * apq)
    t = (1.0 / (tau + math.hypot(1.0, tau))) if tau >= 0.0 else (-1.0 / (-tau + math.hypot(1.0, tau)))
    c = 1.0 / math.hypot(1.0, t)
    s = t * c
    a[p][p], a[q][q] = app - t * apq, aqq + t * apq
    a[p][q] = a[q][p] = 0.0
    for k in range(len(a)):
        if k not in (p, q):
            akp, akq = a[k][p], a[k][q]
            a[k][p] = a[p][k] = c * akp - s * akq
            a[k][q] = a[q][k] = s * akp + c * akq


def _exact_jacobi_symmetric_eigenvalues(mat: list[list[float]], max_sweeps: int = 100) -> list[float]:
    """Pure-Python cyclic Jacobi eigensolver for small real symmetric matrices (oracle for Lanczos)."""
    n = len(mat)
    a = [list(row) for row in mat]
    for _ in range(max_sweeps):
        max_off = 0.0
        for p in range(n):
            for q in range(p + 1, n):
                apq = abs(a[p][q])
                max_off = max(max_off, apq)
                if apq >= 1e-15:
                    _jacobi_rotate(a, p, q)
        if max_off < 1e-13:
            break
    return sorted(a[i][i] for i in range(n))


@st.composite
def _random_small_graph(draw: st.DrawFn) -> tuple[int, list[tuple[int, int]]]:
    n = draw(st.integers(min_value=3, max_value=14))
    all_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    chosen = draw(st.lists(st.sampled_from(all_pairs), min_size=0, max_size=min(len(all_pairs), 40), unique=True))
    return n, chosen


@given(data=_random_small_graph())
@settings(max_examples=capped_examples(40), deadline=None)
def test_prop_lanczos_fiedler_matches_exact_jacobi_eigensolver(data: tuple[int, list[tuple[int, int]]]) -> None:
    """Property: Lanczos _normalized_laplacian_fiedler matches exact Jacobi within 1e-5, in [0, n/(n-1)], and ==0 iff disconnected."""
    import math

    n, edges = data
    g = ig.Graph(n=n, edges=edges, directed=False)
    est = corr_mod._normalized_laplacian_fiedler(g, seed=42)
    if not bool(g.is_connected()):
        assert est == 0.0
        return
    deg = list(g.degree())
    inv_sd = [1.0 / math.sqrt(d) for d in deg]
    lsym = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for u, v in edges:
        w = -inv_sd[u] * inv_sd[v]
        lsym[u][v] = w
        lsym[v][u] = w
    eigs = _exact_jacobi_symmetric_eigenvalues(lsym)
    exact_lambda2 = eigs[1]
    assert abs(est - exact_lambda2) < 1e-5
    assert 0.0 < est <= (n / (n - 1)) + 1e-9


def test_fiedler_lanczos_detects_alon_boppana_tight_gap_hairball_and_respects_seed() -> None:
    """Verify 60-step Lanczos catches tight-gap triangle-supported hairballs that 120-iter power iteration missed."""
    # Two dense rings of triangles (min truss = 3, bridge-free) joined by a thin triangle-supported waist
    n_side = 150
    edges: set[tuple[int, int]] = set()
    for base in (0, n_side):
        for i in range(n_side):
            for step in (1, 2, 3):
                u, v = base + i, base + (i + step) % n_side
                edges.add((min(u, v), max(u, v)))
    # Triangle-supported bridge waist between side A and side B (min truss >= 3, zero graph bridges)
    for u, v in ((0, n_side), (0, n_side + 1), (1, n_side), (1, n_side + 1)):
        edges.add((u, v))
    g = ig.Graph(n=2 * n_side, edges=sorted(edges), directed=False)
    assert len(g.bridges()) == 0
    lam2_a = corr_mod._normalized_laplacian_fiedler(g, seed=7)
    lam2_b = corr_mod._normalized_laplacian_fiedler(g, seed=99)
    assert 0.0 < lam2_a < 0.05
    assert abs(lam2_a - lam2_b) < 1e-5
    assert detect_hairball_ktruss_cascade(g, seed=7) is True


def test_topology_caps_and_trussness_boundaries() -> None:
    # _validate_graph_caps valid=1 boundary and negative/bool/zero failures
    assert compute_edge_trussness([], 1, max_vertices=1, max_edges=1) == {}
    assert compute_edge_trussness([(0, 0)], 1) == {}
    assert detect_hairball_ktruss_cascade(ig.Graph(n=1, edges=[], directed=False), max_vertices=1, max_edges=1) is False
    for bad_kw in ({"max_edges": 0}, {"max_edges": -1}, {"max_edges": True}, {"max_vertices": -1}):
        with pytest.raises(ValueError, match="max_vertices and max_edges"):
            compute_edge_trussness([], 1, **bad_kw)

    # _build_truss_state: u > n_vertices, non-interned equal ints, and exact trussness caps
    u_big, v_big = int("1000"), int("1000")
    assert compute_edge_trussness([(u_big, v_big)], 1001) == {}
    assert compute_edge_trussness([(4, 1), (0, 1)], 3) == {(0, 1): 2}
    assert compute_edge_trussness([(0, 1), (1, 2), (0, 2)], 3, max_vertices=3, max_edges=3) == {
        (0, 1): 3,
        (0, 2): 3,
        (1, 2): 3,
    }
    assert detect_hairball_ktruss_cascade(ig.Graph.Full(4), max_vertices=4, max_edges=6) is False

    # _peel_edge_triangles continue vs break: (20, 21) peels at b=1 with non-common neighbors before common 22
    peel_edges = (
        [(20, 0), (20, 1), (20, 30), (0, 1), (0, 30), (1, 30)]
        + [(i, j) for i in (21, 2, 3, 4, 5, 6, 7) for j in (21, 2, 3, 4, 5, 6, 7) if i < j]
        + [(20, 21), (20, 22), (21, 22)]
        + [(20, 23), (20, 24), (22, 23), (22, 24), (23, 24)]
        + [(21, 25), (21, 26), (22, 25), (22, 26), (25, 26)]
    )
    tr_peel = compute_edge_trussness(peel_edges, 31)
    assert tr_peel[(20, 21)] == 3
    assert tr_peel[(20, 22)] == 4
    assert tr_peel[(21, 22)] == 4


def test_topology_lanczos_sturm_restart_and_projection_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    import math
    import random

    from fused_engine.cluster.correlation import topology as topo_mod

    # 1) _tridiagonal_max_eig: 60 Sturm iterations and initial mid=1.0 (kills lo/hi initial bounds & 59/61)
    sturm_mids: list[float] = []
    orig_sturm = topo_mod._sturm_count_gt

    def _spy_sturm(alphas: list[float], betas: list[float], shift: float) -> int:
        sturm_mids.append(shift)
        return orig_sturm(alphas, betas, shift)

    monkeypatch.setattr(topo_mod, "_sturm_count_gt", _spy_sturm)
    topo_mod._tridiagonal_max_eig([1.0], [])
    assert len(sturm_mids) == 60
    assert sturm_mids[0] == pytest.approx(1.0)
    monkeypatch.undo()

    # 2) _project_out_basis 2-pass re-orthogonalization + _initial_lanczos_vec exact norm & 1e-12 boundary
    v1 = [1.0, 0.0, 0.0, 0.0]
    w_proj = topo_mod._project_out_basis([1e8, 1e8, 1e8, 1.0], v1, [[0.0, 1.0, 0.0, 0.0], [0.0, 1e-9, 1.0, 0.0]])
    assert abs(w_proj[0]) < 1e-12
    assert abs(w_proj[1]) < 1e-12
    assert abs(w_proj[2]) < 1e-12
    assert abs(w_proj[3] - 1.0) < 1e-12

    rng42 = random.Random(42)
    exp_x = topo_mod._orthogonalize_twice([rng42.gauss(0.0, 1.0) for _ in range(4)], [0.5, 0.5, 0.5, 0.5], ())
    exp_n = math.sqrt(sum(xi * xi for xi in exp_x))
    assert topo_mod._initial_lanczos_vec(4, [0.5, 0.5, 0.5, 0.5], 42) == pytest.approx([xi / exp_n for xi in exp_x])

    monkeypatch.setattr(random.Random, "gauss", lambda _s, _m, _sd: 0.0)
    assert topo_mod._initial_lanczos_vec(2, [math.sqrt(1.0 - 1e-24), 1e-12], 42) is None
    monkeypatch.undo()


def test_topology_lanczos_restart_and_p60_step_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    import math
    import random

    from fused_engine.cluster.correlation import topology as topo_mod

    # 3) _restart_lanczos_vec: q_basis >= n-1 cap, deterministic gauss, and basis fallback loop
    assert (
        topo_mod._restart_lanczos_vec(3, [1.0, 0.0, 0.0], [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], random.Random(42)) is None
    )
    assert (
        topo_mod._restart_lanczos_vec(
            3, [1.0, 0.0, 0.0], [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]], random.Random(42)
        )
        is None
    )

    r_ref = random.Random(7)
    rx = topo_mod._project_out_basis([r_ref.gauss(0.0, 1.0) for _ in range(4)], [0.5] * 4, [[0.5, -0.5, 0.5, -0.5]])
    rn = math.sqrt(sum(xi * xi for xi in rx))
    assert topo_mod._restart_lanczos_vec(4, [0.5] * 4, [[0.5, -0.5, 0.5, -0.5]], random.Random(7)) == pytest.approx(
        [xi / rn for xi in rx]
    )

    monkeypatch.setattr(random.Random, "gauss", lambda _s, _m, _sd: 0.0)
    inv_rt2 = 1.0 / math.sqrt(2.0)
    fb_vec = topo_mod._restart_lanczos_vec(
        4, [0.0, 0.0, inv_rt2, inv_rt2], [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], random.Random(7)
    )
    assert fb_vec == pytest.approx([0.0, 0.0, inv_rt2, -inv_rt2])
    assert topo_mod._restart_lanczos_vec(3, [1.0, 0.0, 0.0], [[0.0, 1.0, 0.0]], random.Random(7)) == pytest.approx(
        [0.0, 0.0, 1.0]
    )
    monkeypatch.undo()

    # 4) P_60 max_steps == 59 (n-1 vs n), Random(seed+1) seed spy, and q_next is None break (vs continue IndexError)
    tri_shapes: list[tuple[int, int]] = []
    orig_tri = topo_mod._tridiagonal_max_eig

    def _spy_tri(a: list[float], b: list[float]) -> float:
        tri_shapes.append((len(a), len(b)))
        return orig_tri(a, b)

    monkeypatch.setattr(topo_mod, "_tridiagonal_max_eig", _spy_tri)
    rand_seeds: list[int] = []
    orig_rand = random.Random

    def _spy_rand(s: int = 0) -> random.Random:
        rand_seeds.append(s)
        return orig_rand(s)

    monkeypatch.setattr(random, "Random", _spy_rand)
    g_p60 = ig.Graph(n=60, edges=[(i, i + 1) for i in range(59)], directed=False)
    topo_mod._normalized_laplacian_fiedler(g_p60, seed=10)
    assert tri_shapes == [(59, 58)]
    assert rand_seeds == [10, 11]
    monkeypatch.undo()

    # Antisymmetric init on P_5 hits beta_1 == 0.0 at step=1 -> tests betas[-0] vs betas[-1] and q_next is None break
    g_p5 = ig.Graph(n=5, edges=[(0, 1), (1, 2), (2, 3), (3, 4)], directed=False)
    monkeypatch.setattr(topo_mod, "_initial_lanczos_vec", lambda _n, _v1, _s: [inv_rt2, 0.0, 0.0, 0.0, -inv_rt2])
    monkeypatch.setattr(topo_mod, "_restart_lanczos_vec", lambda *_a, **_kw: None)
    assert topo_mod._normalized_laplacian_fiedler(g_p5, seed=42) == pytest.approx(0.29289321881345254, abs=1e-6)


def test_topology_bipartite_thresholds_c4_and_diagnostics_boundaries() -> None:
    from fused_engine.cluster.correlation import topology as topo_mod

    # _bipartite_density direct unit checks (1xn, nx1, fractional, isolated bipartite, non-bipartite)
    assert topo_mod._bipartite_density(_complete_bipartite(1, 3)) == pytest.approx(1.0)
    assert topo_mod._bipartite_density(_complete_bipartite(3, 1)) == pytest.approx(1.0)
    g_23_4 = ig.Graph(n=5, edges=[(0, 2), (0, 3), (1, 2), (1, 4)], directed=False)
    assert topo_mod._bipartite_density(g_23_4) == pytest.approx(4.0 / 6.0)
    assert topo_mod._bipartite_density(ig.Graph(n=2, edges=[], directed=False)) == 0.0
    assert topo_mod._bipartite_density(ig.Graph.Full(3)) is None

    # Bipartite graphs with disconnected C4 + Fiedler < 0.25 at EXACT 0.75 and 0.7596 > 0.75
    e_75 = (
        [(i, 20 + j) for i in range(17) for j in range(17)]
        + [(17 + i, 37 + j) for i in range(3) for j in range(3)]
        + [(0, 37), (1, 38)]
    )
    e_76 = (
        [(i, 21 + j) for i in range(18) for j in range(18)]
        + [(18 + i, 39 + j) for i in range(3) for j in range(3)]
        + [(0, 39), (1, 40)]
    )
    assert detect_hairball_ktruss_cascade(ig.Graph(n=40, edges=e_75, directed=False), seed=42) is False
    assert detect_hairball_ktruss_cascade(ig.Graph(n=42, edges=e_76, directed=False), seed=42) is False

    # Bipartite < 0.75, bridge-free, len(c4) < m, c4 connected, Fiedler >= 0.25 (kills and -> or on line 265)
    e_c4_conn = [
        (0, 1),
        (0, 3),
        (2, 1),
        (2, 3),
        (2, 5),
        (4, 3),
        (4, 5),
        (4, 7),
        (6, 5),
        (6, 7),
        (6, 9),
        (8, 7),
        (8, 9),
        (0, 9),
    ]
    assert detect_hairball_ktruss_cascade(ig.Graph(n=10, edges=e_c4_conn, directed=False), seed=42) is False

    # 260-node bipartite C4 (kills w != u -> w is not u in _bipartite_c4_surviving_edges)
    g_260 = ig.Graph(n=260, edges=[(256, 257), (257, 258), (258, 259), (259, 256)], directed=False)
    assert len(topo_mod._bipartite_c4_surviving_edges(g_260)) == 4

    with pytest.raises(ValueError, match="edge_probs length"):
        compute_maxst_bottleneck_confidence(ig.Graph(n=2, edges=[(0, 1)], directed=False), [])

    # compute_cluster_topology_diagnostics boundaries (u > v, self-loop first, clamp [0,1], NaN->0.0, exact caps, round 4)
    assert corr_mod.compute_cluster_topology_diagnostics(2, [("b", "a", 0.8)]) == (False, 0.8)
    assert corr_mod.compute_cluster_topology_diagnostics(2, [("a", "a", 0.9), ("a", "b", 0.8)]) == (False, 0.8)
    assert corr_mod.compute_cluster_topology_diagnostics(2, [("a", "b", 1.5)]) == (False, 1.0)
    assert corr_mod.compute_cluster_topology_diagnostics(2, [("a", "b", -0.5)]) == (False, 0.0)
    assert corr_mod.compute_cluster_topology_diagnostics(2, [("a", "b", float("nan"))]) == (False, 0.0)
    assert corr_mod.compute_cluster_topology_diagnostics(2, [("a", "b", 0.3), ("a", "b", 0.8)]) == (False, 0.8)
    assert corr_mod.compute_cluster_topology_diagnostics(3, []) == (False, 0.0)
    k4_str = [(f"n{i}", f"n{j}", 0.9) for i in range(4) for j in range(i + 1, 4)]
    assert corr_mod.compute_cluster_topology_diagnostics(4, k4_str, max_vertices=4, max_edges=6) == (False, 0.9)
    assert corr_mod.compute_cluster_topology_diagnostics(2, k4_str, max_vertices=4, max_edges=6) == (False, 0.9)
    assert corr_mod.compute_cluster_topology_diagnostics(2, [("a", "b", 0.123456)]) == (False, 0.1235)
