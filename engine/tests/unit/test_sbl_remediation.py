"""Regression and property tests for SBL, active_nodes, and Splink graph metrics PR #43 fixes."""

from __future__ import annotations

import math

import duckdb
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fused_engine.splink_layer.cluster import (
    cluster_active_nodes_standalone,
    cluster_single_best_links_standalone,
    compute_splink_graph_metrics,
)
from fused_engine.sqlutil.identifiers import injective_pair_key_sql, injective_uid_sql
from tests.conftest import capped_examples

_DELIM_ALPHABET = st.text(alphabet="ab01:|_- ", min_size=0, max_size=6)


@settings(max_examples=capped_examples(80), deadline=None)
@given(
    pairs=st.lists(
        st.tuples(_DELIM_ALPHABET, _DELIM_ALPHABET),
        min_size=2,
        max_size=12,
        unique_by=lambda p: (p[0].strip().lower(), p[1]),
    )
)
def test_pr43_01_injective_uid_sql_collision_free_property(pairs: list[tuple[str, str]]) -> None:
    """PR43-01: injective_uid_sql maps distinct (normalized_src, uid) pairs to distinct keys across delimiters."""
    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE t (src VARCHAR, uid VARCHAR)")
        con.executemany("INSERT INTO t VALUES (?, ?)", pairs)
        expr = injective_uid_sql("uid", "src")
        keys = [r[0] for r in con.execute(f"SELECT {expr} FROM t").fetchall()]
        assert len(set(keys)) == len(pairs)
    finally:
        con.close()


def test_pr43_01_sbl_no_delimiter_collision_2src_and_3src() -> None:
    """PR43-01: Eliminate delimiter collisions on 2-source bipartite exact and 3-source Splink SBL paths."""
    con = duckdb.connect(":memory:")
    try:
        # 2-source exact path: ('a', 'b:1') vs ('a:b', '1') and ('a', 'a:1') vs ('a', '1')
        con.execute(
            "CREATE TABLE n2 (source_dataset VARCHAR, unique_id VARCHAR); "
            "INSERT INTO n2 VALUES ('a', 'b:1'), ('a:b', '1'), ('a', 'a:1'), ('a', '1'); "
            "CREATE TABLE e2 (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO e2 VALUES ('a', 'b:1', 'a:b', '1', 10.0);"
        )
        cluster_single_best_links_standalone(con, "n2", "e2", "out2")
        m2 = {
            (str(s), str(u)): str(c)
            for c, s, u in con.execute("SELECT cluster_id, source_dataset, unique_id FROM out2").fetchall()
        }
        assert len(m2) == 4
        assert m2[("a", "b:1")] == m2[("a:b", "1")]
        assert m2[("a", "a:1")] != m2[("a", "1")]
        assert m2[("a", "a:1")] != m2[("a", "b:1")]
        assert len(set(m2.values())) == 3

        # 3-source Splink path: ('a', 'b:c'), ('a:b', 'c'), ('src_a', 'b:c'), ('c', '1')
        con.execute(
            "CREATE TABLE n3 (source_dataset VARCHAR, unique_id VARCHAR); "
            "INSERT INTO n3 VALUES ('a', 'b:c'), ('a:b', 'c'), ('c', '1'); "
            "CREATE TABLE e3 (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO e3 VALUES ('a', 'b:c', 'c', '1', 8.0);"
        )
        cluster_single_best_links_standalone(con, "n3", "e3", "out3")
        m3 = {
            (str(s), str(u)): str(c)
            for c, s, u in con.execute("SELECT cluster_id, source_dataset, unique_id FROM out3").fetchall()
        }
        assert m3[("a", "b:c")] == m3[("c", "1")]
        assert m3[("a:b", "c")] != m3[("a", "b:c")]
        assert len(set(m3.values())) == 2
    finally:
        con.close()


def test_pr43_79_sbl_nonfinite_weights_guarded_all_paths() -> None:
    """PR43-79: NaN/+inf/-inf match_weight never hangs igraph, causes false merges, or hijacks finite edges."""
    con = duckdb.connect(":memory:")
    try:
        # 2-source bipartite exact with +inf, -inf, NaN, and NaN competing with finite 50.0
        con.execute(
            "CREATE TABLE n2 (source_dataset VARCHAR, unique_id VARCHAR); "
            "INSERT INTO n2 VALUES ('s1', '1'), ('s1', '2'), ('s2', '1'), ('s2', '2'); "
            "CREATE TABLE e2 (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO e2 VALUES "
            "('s1', '1', 's2', '1', 'inf'::DOUBLE), "
            "('s1', '2', 's2', '2', 'nan'::DOUBLE), "
            "('s1', '1', 's2', '2', 50.0), "
            "('s1', '1', 's2', '2', 'nan'::DOUBLE);"
        )
        cluster_single_best_links_standalone(con, "n2", "e2", "o2", threshold_match_weight=10.0)
        m2 = {
            (str(s), str(u)): str(c)
            for c, s, u in con.execute("SELECT cluster_id, source_dataset, unique_id FROM o2").fetchall()
        }
        assert m2[("s1", "1")] == m2[("s2", "2")]
        assert m2[("s1", "2")] != m2[("s2", "2")]
        assert m2[("s2", "1")] != m2[("s1", "1")]

        # Single-source at tau=100 must NOT merge NaN/+inf edges
        con.execute(
            "CREATE TABLE n1 (unique_id VARCHAR); INSERT INTO n1 VALUES ('a'), ('b'), ('c'); "
            "CREATE TABLE e1 (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO e1 VALUES ('a', 'b', 'nan'::DOUBLE), ('b', 'c', 'inf'::DOUBLE);"
        )
        cluster_single_best_links_standalone(con, "n1", "e1", "o1", threshold_match_weight=100.0)
        m1 = dict(con.execute("SELECT unique_id, cluster_id FROM o1").fetchall())
        assert len(set(m1.values())) == 3

        with pytest.raises(ValueError, match="threshold_match_weight"):
            cluster_single_best_links_standalone(con, "n1", "e1", "o_bad", threshold_match_weight=math.nan)
    finally:
        con.close()


def test_pr43_81_sbl_threshold_applied_on_1src_and_3src() -> None:
    """PR43-81: cluster_single_best_links_standalone enforces threshold_match_weight on 1-source and 3+-source paths."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE n1 (unique_id VARCHAR); INSERT INTO n1 VALUES ('a'), ('b'), ('c'), ('d'); "
            "CREATE TABLE e1 (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO e1 VALUES ('a', 'b', -5.0), ('c', 'd', 6.0);"
        )
        cluster_single_best_links_standalone(con, "n1", "e1", "o1", threshold_match_weight=5.0)
        m1 = dict(con.execute("SELECT unique_id, cluster_id FROM o1").fetchall())
        assert m1["a"] != m1["b"]
        assert m1["c"] == m1["d"]

        con.execute(
            "CREATE TABLE n3 (source_dataset VARCHAR, unique_id VARCHAR); "
            "INSERT INTO n3 VALUES ('s1', '1'), ('s2', '1'), ('s3', '1'); "
            "CREATE TABLE e3 (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO e3 VALUES ('s1', '1', 's2', '1', -5.0), ('s2', '1', 's3', '1', 6.0);"
        )
        cluster_single_best_links_standalone(con, "n3", "e3", "o3", threshold_match_weight=5.0)
        m3 = {
            (str(s), str(u)): str(c)
            for c, s, u in con.execute("SELECT cluster_id, source_dataset, unique_id FROM o3").fetchall()
        }
        assert m3[("s2", "1")] == m3[("s3", "1")]
        assert m3[("s1", "1")] != m3[("s2", "1")]
    finally:
        con.close()


def test_pr43_133_sbl_single_source_filters_ghost_endpoints() -> None:
    """PR43-133: Single-source SBL filters out-of-scope ghost endpoints before matching and tie-dropping."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE ng (unique_id VARCHAR); INSERT INTO ng VALUES ('a'), ('b'); "
            "CREATE TABLE eg (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO eg VALUES ('0_ghost', 'a', 100.0), ('a', 'b', 5.0);"
        )
        cluster_single_best_links_standalone(con, "ng", "eg", "og_low", ties_method="lowest_id")
        m_low = dict(con.execute("SELECT unique_id, cluster_id FROM og_low").fetchall())
        assert m_low["a"] == m_low["b"] == "a"
        assert "0_ghost" not in set(m_low.values())

        # Ghost tie must not drop valid edge in drop mode
        con.execute("DELETE FROM eg; INSERT INTO eg VALUES ('0_ghost', 'a', 5.0), ('a', 'b', 5.0);")
        cluster_single_best_links_standalone(con, "ng", "eg", "og_drop", ties_method="drop")
        m_drop = dict(con.execute("SELECT unique_id, cluster_id FROM og_drop").fetchall())
        assert m_drop["a"] == m_drop["b"]
    finally:
        con.close()


def test_pr43_74_sbl_bipartite_drop_ties_drops_global_sum_ties() -> None:
    """PR43-74: ties_method='drop' drops ambiguous global matching-sum ties (4+6 == 7+3) while keeping unique optimal pairs."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE nt (source_dataset VARCHAR, unique_id VARCHAR); "
            "INSERT INTO nt VALUES ('a','l0'),('a','l1'),('a','l2'),('b','r0'),('b','r1'),('b','r2'); "
            "CREATE TABLE et (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO et VALUES "
            "('a','l0','b','r0',4.0),('a','l1','b','r1',6.0),"
            "('a','l0','b','r1',7.0),('a','l1','b','r0',3.0),"
            "('a','l2','b','r2',9.0);"
        )
        cluster_single_best_links_standalone(con, "nt", "et", "ot", ties_method="drop", threshold_match_weight=0.0)
        m = {
            (str(s), str(u)): str(c)
            for c, s, u in con.execute("SELECT cluster_id, source_dataset, unique_id FROM ot").fetchall()
        }
        # l2-r2 is uniquely optimal -> kept; l0,l1,r0,r1 have global sum tie 4+6==7+3 -> all dropped
        assert m[("a", "l2")] == m[("b", "r2")]
        assert len({m[("a", "l0")], m[("a", "l1")], m[("b", "r0")], m[("b", "r1")]}) == 4

        # Local tie at l1 (l1-r1:5.0, l1-r2:5.0) disambiguated globally by l2-r2:10.0 -> unique optimum {(l1,r1), (l2,r2)} kept
        con.execute(
            "CREATE TABLE nt2 (source_dataset VARCHAR, unique_id VARCHAR); "
            "INSERT INTO nt2 VALUES ('a','l1'),('a','l2'),('b','r1'),('b','r2'); "
            "CREATE TABLE et2 (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO et2 VALUES ('a','l1','b','r1',5.0),('a','l1','b','r2',5.0),('a','l2','b','r2',10.0);"
        )
        cluster_single_best_links_standalone(con, "nt2", "et2", "ot2", ties_method="drop", threshold_match_weight=0.0)
        m2 = {
            (str(s), str(u)): str(c)
            for c, s, u in con.execute("SELECT cluster_id, source_dataset, unique_id FROM ot2").fetchall()
        }
        assert m2[("a", "l1")] == m2[("b", "r1")]
        assert m2[("a", "l2")] == m2[("b", "r2")]
        assert m2[("a", "l1")] != m2[("a", "l2")]
    finally:
        con.close()


def test_pr43_91_active_nodes_filters_out_of_scope_edges() -> None:
    """PR43-91: cluster_active_nodes_standalone drops edges outside active_nodes_table and emits no (None, None) rows."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE an (unique_id VARCHAR); INSERT INTO an VALUES ('a'), ('b'); "
            "CREATE TABLE ae (unique_id_l VARCHAR, unique_id_r VARCHAR); "
            "INSERT INTO ae VALUES ('a', 'ghost'), ('ghost', 'b');"
        )
        cluster_active_nodes_standalone(con, "an", "ae", "out_an", all_nodes_table="an")
        rows = con.execute("SELECT node_id, cluster_id FROM out_an ORDER BY 1").fetchall()
        assert rows == [("a", "a"), ("b", "b")]
    finally:
        con.close()


def test_pr43_102_116_138_splink_graph_metrics_edgeless_dedup_and_pipe_keys() -> None:
    """PR43-102, PR43-116, PR43-138: Edgeless cluster density, self-loop/duplicate dedup, and pipe-safe pair keys."""
    con = duckdb.connect(":memory:")
    try:
        # PR43-102: edgeless multi-node cluster returns {'c1': 0.0} instead of {}
        con.execute(
            "CREATE TABLE cl0 (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO cl0 VALUES ('c1', 'u1'), ('c1', 'u2'); "
            "CREATE TABLE ed0 (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE);"
        )
        _, bridges0, dens0 = compute_splink_graph_metrics(con, "cl0", "ed0")
        assert dens0 == {"c1": 0.0}
        assert bridges0 == []

        # PR43-116: self-loops & reversed/exact duplicates do not inflate density or hide bridges
        con.execute(
            "CREATE TABLE cl1 (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO cl1 VALUES ('c1', 'a'), ('c1', 'b'), ('c1', 'c'); "
            "CREATE TABLE ed1 (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO ed1 VALUES ('a','b',5.0),('b','a',5.0),('a','b',5.0),('b','c',5.0),('a','a',9.0);"
        )
        _, bridges1, dens1 = compute_splink_graph_metrics(con, "cl1", "ed1")
        assert dens1["c1"] == pytest.approx(2.0 / 3.0, abs=1e-4)
        assert bridges1 == [("a", "b"), ("b", "c")]

        # PR43-138: '|' in UIDs ('a', 'b|c') vs ('a|b', 'c') do not collide in pair-key DISTINCT count
        pk_sql = injective_pair_key_sql("u", "v")
        pkeys = [
            r[0]
            for r in con.execute(
                f"SELECT {pk_sql} FROM (VALUES ('a','b|c'),('a|b','c'),('b|c','a')) AS t(u,v)"
            ).fetchall()
        ]
        assert pkeys[0] == pkeys[2]
        assert pkeys[0] != pkeys[1]

        con.execute(
            "CREATE TABLE cl2 (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO cl2 VALUES ('c1','a'),('c1','b|c'),('c1','a|b'),('c1','c'); "
            "CREATE TABLE ed2 (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO ed2 VALUES ('a','b|c',5.0),('a|b','c',5.0),('a','a|b',5.0),('a','c',5.0),('b|c','a|b',5.0),('b|c','c',5.0);"
        )
        _, _, dens2 = compute_splink_graph_metrics(con, "cl2", "ed2")
        assert dens2["c1"] == pytest.approx(1.0, abs=1e-6)

        # Hairball-only cluster: cstats is present while non-hairball subgraph cs has 0 rows
        con.execute(
            "CREATE TABLE cl_hb (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO cl_hb SELECT 'hb', 'u' || range::VARCHAR FROM range(1, 7) t(range); "
            "CREATE TABLE ed_hb (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO ed_hb VALUES ('u1', 'u2', 5.0);"
        )
        cent_hb, bridges_hb, dens_hb = compute_splink_graph_metrics(con, "cl_hb", "ed_hb", hairball_node_cutoff=4)
        assert cent_hb == {}
        assert bridges_hb == []
        assert "hb" in dens_hb
    finally:
        con.close()


def test_sbl_match_probability_only_no_score_cols_and_extreme_weights() -> None:
    """Verify SBL handles match_probability-only thresholds, scoreless edge tables, and float-overflow bounds."""
    con = duckdb.connect(":memory:")
    try:
        # match_probability-only edges with threshold_match_weight (tw=1.0 -> p_thr=2/3, tw=-1000 -> 0.0, tw=1025 -> 1.0)
        con.execute(
            "CREATE TABLE mp_n (unique_id VARCHAR); INSERT INTO mp_n VALUES ('a'), ('b'), ('c'), ('d'), ('e'), ('f'); "
            "CREATE TABLE mp_e (unique_id_l VARCHAR, unique_id_r VARCHAR, match_probability DOUBLE); "
            "INSERT INTO mp_e VALUES ('a', 'b', 0.7), ('c', 'd', 0.6), ('e', 'f', 0.0), ('a', 'c', 'nan'::DOUBLE);"
        )
        cluster_single_best_links_standalone(con, "mp_n", "mp_e", "mp_o1", threshold_match_weight=1.0)
        m_o1 = dict(con.execute("SELECT unique_id, cluster_id FROM mp_o1").fetchall())
        assert m_o1["a"] == m_o1["b"]
        assert m_o1["c"] != m_o1["d"]
        assert m_o1["e"] != m_o1["f"]

        cluster_single_best_links_standalone(con, "mp_n", "mp_e", "mp_o_neg1000", threshold_match_weight=-1000.0)
        m_neg1000 = dict(con.execute("SELECT unique_id, cluster_id FROM mp_o_neg1000").fetchall())
        assert m_neg1000["e"] == m_neg1000["f"]

        cluster_single_best_links_standalone(con, "mp_n", "mp_e", "mp_o_neg1025", threshold_match_weight=-1025.0)
        m_neg1025 = dict(con.execute("SELECT unique_id, cluster_id FROM mp_o_neg1025").fetchall())
        assert m_neg1025["e"] == m_neg1025["f"]

        con.execute("INSERT INTO mp_e VALUES ('c', 'd', 1.0);")
        cluster_single_best_links_standalone(con, "mp_n", "mp_e", "mp_o_pos1025", threshold_match_weight=1025.0)
        m_pos1025 = dict(con.execute("SELECT unique_id, cluster_id FROM mp_o_pos1025").fetchall())
        assert m_pos1025["c"] == m_pos1025["d"]
        assert m_pos1025["a"] != m_pos1025["b"]

        # Scoreless edge table: threshold_match_weight <= 0 merges, > 0 rejects
        con.execute(
            "CREATE TABLE ns_n (unique_id VARCHAR); INSERT INTO ns_n VALUES ('a'), ('b'); "
            "CREATE TABLE ns_e (unique_id_l VARCHAR, unique_id_r VARCHAR); INSERT INTO ns_e VALUES ('a', 'b');"
        )
        cluster_single_best_links_standalone(con, "ns_n", "ns_e", "ns_zero", threshold_match_weight=0.0)
        m_z = dict(con.execute("SELECT unique_id, cluster_id FROM ns_zero").fetchall())
        assert m_z["a"] == m_z["b"]

        cluster_single_best_links_standalone(con, "ns_n", "ns_e", "ns_pos", threshold_match_weight=0.1)
        m_p = dict(con.execute("SELECT unique_id, cluster_id FROM ns_pos").fetchall())
        assert m_p["a"] != m_p["b"]

        # Bipartite extreme finite weight where w - tau overflows to +inf in a multi-edge component
        con.execute(
            "CREATE TABLE ov_n (source_dataset VARCHAR, unique_id VARCHAR); "
            "INSERT INTO ov_n VALUES ('a', '1'), ('b', '1'), ('b', '2'); "
            "CREATE TABLE ov_e (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO ov_e VALUES ('a', '1', 'b', '1', 1e308), ('a', '1', 'b', '2', 5.0);"
        )
        cluster_single_best_links_standalone(con, "ov_n", "ov_e", "ov_out", threshold_match_weight=-1e308)
        m_ov = {
            (str(s), str(u)): str(c)
            for c, s, u in con.execute("SELECT cluster_id, source_dataset, unique_id FROM ov_out").fetchall()
        }
        assert m_ov[("a", "1")] != m_ov[("b", "1")]
        assert m_ov[("a", "1")] == m_ov[("b", "2")]
    finally:
        con.close()


def test_f013_two_source_sbl_match_probability_only_preserves_matches() -> None:
    """F-013: 2-source SBL must compare match_probability-only edges against sigmoid(threshold_match_weight)."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE mp2_n (source_dataset VARCHAR, unique_id VARCHAR); "
            "INSERT INTO mp2_n VALUES ('a','1'),('a','2'),('a','3'),('b','1'),('b','2'),('b','3'); "
            "CREATE TABLE mp2_e (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_probability DOUBLE); "
            "INSERT INTO mp2_e VALUES ('a','1','b','1',0.95),('a','1','b','2',0.85),('a','2','b','2',0.90),('a','3','b','3',0.70);"
        )
        # threshold_match_weight=2.0 -> p_thr = 1 / (1 + 2^-2) = 0.8
        cluster_single_best_links_standalone(con, "mp2_n", "mp2_e", "mp2_out", threshold_match_weight=2.0)
        m = {
            (str(s), str(u)): str(c)
            for c, s, u in con.execute("SELECT cluster_id, source_dataset, unique_id FROM mp2_out").fetchall()
        }
        assert m[("a", "1")] == m[("b", "1")]
        assert m[("a", "2")] == m[("b", "2")]
        assert m[("a", "1")] != m[("a", "2")]
        assert m[("a", "3")] != m[("b", "3")]
    finally:
        con.close()


def test_cluster_edge_branches_sbl_and_graph_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover remaining cluster/sbl and cluster/gm_subtables branches via public APIs."""
    from types import SimpleNamespace

    from fused_engine.splink_layer import cluster as splink_cluster

    con = duckdb.connect(":memory:")
    try:
        # 1) sbl_prep:114 — single colon prefix across all UIDs falls back to single-source SBL
        con.execute(
            "CREATE TABLE sc_n (unique_id VARCHAR); INSERT INTO sc_n VALUES ('a:1'), ('a:2'); "
            "CREATE TABLE sc_e (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO sc_e VALUES ('a:1', 'a:2', 5.0);"
        )
        cluster_single_best_links_standalone(con, "sc_n", "sc_e", "sc_out")
        sc_m = dict(con.execute("SELECT unique_id, cluster_id FROM sc_out").fetchall())
        assert sc_m["a:1"] == sc_m["a:2"]

        # 2) sbl:297-300 — 3-source SBL where all edges are intra-source (0 cross-source edges)
        con.execute(
            "CREATE TABLE s3i_n (source_dataset VARCHAR, unique_id VARCHAR); "
            "INSERT INTO s3i_n VALUES ('a','1'),('a','2'),('b','1'),('c','1'); "
            "CREATE TABLE s3i_e (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO s3i_e VALUES ('a','1','a','2',6.0);"
        )
        cluster_single_best_links_standalone(con, "s3i_n", "s3i_e", "s3i_out")
        assert len({r[0] for r in con.execute("SELECT cluster_id FROM s3i_out").fetchall()}) == 4

        # 3) sbl:67 — multi-edge bipartite component where all edges overflow (w - tau) -> cedges == []
        con.execute(
            "CREATE TABLE ov1_n (source_dataset VARCHAR, unique_id VARCHAR); "
            "INSERT INTO ov1_n VALUES ('a','1'),('b','1'),('b','2'); "
            "CREATE TABLE ov1_e (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO ov1_e VALUES ('a','1','b','1',1e308),('a','1','b','2',1e308);"
        )
        cluster_single_best_links_standalone(con, "ov1_n", "ov1_e", "ov1_out", threshold_match_weight=-1e308)
        ov1_m = {
            (str(s), str(u)): str(c)
            for c, s, u in con.execute("SELECT cluster_id, source_dataset, unique_id FROM ov1_out").fetchall()
        }
        assert ov1_m[("a", "1")] != ov1_m[("b", "1")]

        # 4) gm_subtables:47 — empty clusters_table (has_sng=False)
        con.execute(
            "CREATE TABLE gm_empty_cl (cluster_id VARCHAR, unique_id VARCHAR); "
            "CREATE TABLE gm_empty_ed (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE);"
        )
        assert compute_splink_graph_metrics(con, "gm_empty_cl", "gm_empty_ed") == ({}, [], {})

        # 5) gm_subtables:155->149 — hairball with include_cluster_density=False
        con.execute(
            "CREATE TABLE gm_hb_cl AS SELECT 'hb' AS cluster_id, i::VARCHAR AS unique_id FROM range(1, 6) t(i); "
            "CREATE TABLE gm_hb_ed AS SELECT '1' AS unique_id_l, '2' AS unique_id_r, 5.0 AS match_weight;"
        )
        c_hb, b_hb, d_hb = compute_splink_graph_metrics(
            con, "gm_hb_cl", "gm_hb_ed", include_cluster_density=False, hairball_node_cutoff=3
        )
        assert (c_hb, b_hb, d_hb) == ({}, [], {})

        # 6) gm_subtables:212->220 — multisource edges already having match_probability
        con.execute(
            "CREATE TABLE gm_mp_cl (cluster_id VARCHAR, unique_id VARCHAR, source_dataset VARCHAR); "
            "INSERT INTO gm_mp_cl VALUES ('c1','1','s1'),('c1','2','s2'),('c1','3','s1'); "
            "CREATE TABLE gm_mp_ed (unique_id_l VARCHAR, unique_id_r VARCHAR, source_dataset_l VARCHAR, source_dataset_r VARCHAR, match_probability DOUBLE); "
            "INSERT INTO gm_mp_ed VALUES ('1','2','s1','s2',0.9),('2','3','s2','s1',0.9);"
        )
        c_mp, b_mp, d_mp = compute_splink_graph_metrics(con, "gm_mp_cl", "gm_mp_ed")
        assert d_mp["c1"] == pytest.approx(2.0 / 3.0, abs=1e-4)
        assert ("s1:1", "s2:2") in b_mp
        assert "s2:2" in c_mp

        # 7) graph_metrics:90->92 — exception in compute_graph_metrics cleans up with gm=None
        fake_lnk = SimpleNamespace(
            _db_api=SimpleNamespace(),
            _table_to_splink_dataframe=lambda name, alias: SimpleNamespace(physical_name=name),
            clustering=SimpleNamespace(
                compute_graph_metrics=lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("gm boom"))
            ),
        )
        with monkeypatch.context() as mp:
            mp.setattr(splink_cluster, "create_splink_linker", lambda *_a, **_kw: fake_lnk)
            with pytest.raises(RuntimeError, match="gm boom"):
                compute_splink_graph_metrics(con, "gm_mp_cl", "gm_mp_ed")
    finally:
        con.close()
