"""Unit tests for cluster metrics: P-12 50M truth cap, P-06/A-06 Hairball Gate, S-02 Extended B-Cubed, and graph metrics."""

from __future__ import annotations

import contextlib
import threading
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import duckdb
import pytest
from hypothesis import given
from hypothesis import settings as hyp_settings
from hypothesis import strategies as st

from fused_engine import sqlutil
from fused_engine.api.routers import dashboard
from fused_engine.api.routers.outputs import execute_clusters_export_job, get_cluster_detail, list_clusters
from fused_engine.cluster import runner
from fused_engine.jobs.context import JobContext
from fused_engine.splink_layer import _compat as _c
from fused_engine.splink_layer import cluster as splink_cluster
from fused_engine.splink_layer.training import compute_splink_pairwise_truth_space
from fused_engine.storage.models import Job, ModelVersion
from fused_engine.storage.store import ProjectStore
from tests.conftest import capped_examples

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


def test_splink_cluster_sbl_variants_and_sources() -> None:
    """Verify SBL score modes, source-dataset resolution/sanitization, zero-edge fallback, and multi-iter tie breaking."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE s_n (unique_id INT, label VARCHAR); INSERT INTO s_n VALUES (1,'a'),(2,'b'),(3,'c'),(4,'d'); "
            "CREATE TABLE s_emp (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); "
            "CREATE TABLE s_self (unique_id_l INT, unique_id_r INT); INSERT INTO s_self VALUES (1,1); "
            "CREATE TABLE s_mp (unique_id_l INT, unique_id_r INT, match_probability DOUBLE); INSERT INTO s_mp VALUES (1,2,0.9),(1,3,0.7); "
            "CREATE TABLE s_unw (unique_id_l INT, unique_id_r INT); INSERT INTO s_unw VALUES (1,2); "
            "CREATE TABLE s_hw_p (unique_id_l INT, unique_id_r INT, match_weight DOUBLE, match_probability DOUBLE); "
            "INSERT INTO s_hw_p VALUES (1,2,5.0,0.8),(1,3,5.0,0.95); "
            "CREATE TABLE s_ch (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); "
            "INSERT INTO s_ch VALUES (1,2,10.0),(2,3,8.0),(3,4,6.0);"
        )
        splink_cluster.cluster_single_best_links_standalone(con, "s_n", "s_emp", "o_emp")
        assert dict(con.execute("SELECT unique_id, (cluster_id, label) FROM o_emp").fetchall()) == {
            1: ("1", "a"),
            2: ("2", "b"),
            3: ("3", "c"),
            4: ("4", "d"),
        }

        splink_cluster.cluster_single_best_links_standalone(con, "s_n", "s_self", "o_self")
        assert len({r[0] for r in con.execute("SELECT cluster_id FROM o_self").fetchall()}) == 4

        splink_cluster.cluster_single_best_links_standalone(con, "s_n", "s_mp", "o_mp")
        mp_m = dict(con.execute("SELECT unique_id, cluster_id FROM o_mp").fetchall())
        assert mp_m[1] == mp_m[2] != mp_m[3]

        splink_cluster.cluster_single_best_links_standalone(con, "s_n", "s_unw", "o_unw")
        unw_m = dict(con.execute("SELECT unique_id, cluster_id FROM o_unw").fetchall())
        assert unw_m[1] == unw_m[2] != unw_m[3]

        splink_cluster.cluster_single_best_links_standalone(con, "s_n", "s_hw_p", "o_hwp", ties_method="highest_weight")
        hwp_m = dict(con.execute("SELECT unique_id, cluster_id FROM o_hwp").fetchall())
        assert hwp_m[1] == hwp_m[3] != hwp_m[2]

        splink_cluster.cluster_single_best_links_standalone(con, "s_n", "s_ch", "o_ch")
        ch_m = dict(con.execute("SELECT unique_id, cluster_id FROM o_ch").fetchall())
        assert ch_m[1] == ch_m[2] != ch_m[3]
        assert ch_m[3] == ch_m[4]

        con.execute(
            "CREATE TABLE s_star_n (unique_id INT); INSERT INTO s_star_n SELECT range FROM range(1, 11); CREATE TABLE s_star_e (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); INSERT INTO s_star_e SELECT 1, range, 5.0 FROM range(2, 11);"
        )
        splink_cluster.cluster_single_best_links_standalone(con, "s_star_n", "s_star_e", "o_rdef", ties_method="random")
        splink_cluster.cluster_single_best_links_standalone(
            con, "s_star_n", "s_star_e", "o_r42", ties_method="random", seed=42
        )
        assert (
            con.execute("SELECT unique_id, cluster_id FROM o_rdef ORDER BY 1").fetchall()
            == con.execute("SELECT unique_id, cluster_id FROM o_r42 ORDER BY 1").fetchall()
        )

        splink_cluster.cluster_single_best_links_standalone(
            con, "s_n", "s_mp", "o_drp", ties_method="".join(["dr", "op"])
        )
        assert len({r[0] for r in con.execute("SELECT cluster_id FROM o_drp").fetchall()}) == 3
    finally:
        con.close()


def test_splink_cluster_sbl_multisource_edge_cases() -> None:
    """Verify SBL 1-source/2-source/special-char source resolution and colon-UID fallback guards."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE n_hs (source_dataset VARCHAR, unique_id INT); "
            "INSERT INTO n_hs VALUES ('crm-prod',1),('crm-prod',2),('erp prod',1); "
            "CREATE TABLE e_intra (source_dataset_l VARCHAR, unique_id_l INT, source_dataset_r VARCHAR, unique_id_r INT, match_weight DOUBLE); "
            "INSERT INTO e_intra VALUES ('crm-prod',1,'crm-prod',2,9.0); "
            "CREATE TABLE e_both (source_dataset_l VARCHAR, unique_id_l INT, source_dataset_r VARCHAR, unique_id_r INT, match_weight DOUBLE); "
            "INSERT INTO e_both VALUES ('crm-prod',1,'crm-prod',2,9.0),('crm-prod',1,'erp prod',1,5.0); "
            "CREATE TABLE n_1s (source_dataset VARCHAR, unique_id INT); INSERT INTO n_1s VALUES ('only',1),('only',2); "
            "CREATE TABLE e_1s (source_dataset_l VARCHAR, unique_id_l INT, source_dataset_r VARCHAR, unique_id_r INT, match_weight DOUBLE); "
            "INSERT INTO e_1s VALUES ('only',1,'only',2,5.0);"
        )
        splink_cluster.cluster_single_best_links_standalone(con, "n_hs", "e_intra", "o_intra")
        assert len({r[0] for r in con.execute("SELECT cluster_id FROM o_intra").fetchall()}) == 3

        splink_cluster.cluster_single_best_links_standalone(con, "n_hs", "e_both", "o_both")
        bm = {
            f"{s}:{u}": c
            for s, u, c in con.execute("SELECT source_dataset, unique_id, cluster_id FROM o_both").fetchall()
        }
        assert bm["crm-prod:1"] == bm["erp prod:1"] != bm["crm-prod:2"]

        splink_cluster.cluster_single_best_links_standalone(con, "n_1s", "e_1s", "o_1s")
        m1s = dict(con.execute("SELECT unique_id, cluster_id FROM o_1s").fetchall())
        assert m1s[1] == m1s[2]

        con.execute(
            "CREATE TABLE np2 (unique_id VARCHAR); INSERT INTO np2 VALUES ('a:1'),('a:2'),('b:1'); "
            "CREATE TABLE ep2 (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO ep2 VALUES ('a:1','a:2',9.0),('a:1','b:1',5.0); "
            "CREATE TABLE nb (unique_id VARCHAR); INSERT INTO nb VALUES ('a:1'),('plain'); "
            "CREATE TABLE eb (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO eb VALUES ('a:1','plain',5.0);"
        )
        splink_cluster.cluster_single_best_links_standalone(con, "np2", "ep2", "o_p2")
        p2 = dict(con.execute("SELECT unique_id, cluster_id FROM o_p2").fetchall())
        assert p2["a:1"] == p2["b:1"] != p2["a:2"]

        splink_cluster.cluster_single_best_links_standalone(con, "nb", "eb", "o_nb")
        nb = dict(con.execute("SELECT unique_id, cluster_id FROM o_nb").fetchall())
        assert nb["a:1"] == nb["plain"]

        con.execute(
            "CREATE TABLE n_hs_r (source_dataset VARCHAR, unique_id INT); INSERT INTO n_hs_r VALUES ('a',1),('b',1),('b',2),('b',3),('b',4); "
            "CREATE TABLE e_hs_r (source_dataset_l VARCHAR, unique_id_l INT, source_dataset_r VARCHAR, unique_id_r INT, match_weight DOUBLE); "
            "INSERT INTO e_hs_r VALUES ('a',1,'b',1,5.0),('a',1,'b',2,5.0),('a',1,'b',3,5.0),('a',1,'b',4,5.0); "
            "CREATE TABLE e_hs_nosrc (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); INSERT INTO e_hs_nosrc VALUES (1,2,5.0);"
        )
        rand_outcomes: set[tuple[tuple[int, str], ...]] = set()
        for sd in range(1, 10):
            splink_cluster.cluster_single_best_links_standalone(
                con, "n_hs_r", "e_hs_r", f"o_hs_r{sd}", ties_method="random", seed=sd
            )
            rand_outcomes.add(
                tuple(
                    (int(u), str(c))
                    for u, c in con.execute(f"SELECT unique_id, cluster_id FROM o_hs_r{sd} ORDER BY 1, 2").fetchall()
                )
            )
        assert len(rand_outcomes) > 1
        splink_cluster.cluster_single_best_links_standalone(con, "n_hs_r", "e_hs_r", "o_hs_drp", ties_method="drop")
        assert len({r[0] for r in con.execute("SELECT cluster_id FROM o_hs_drp").fetchall()}) == 5
        splink_cluster.cluster_single_best_links_standalone(con, "n_1s", "e_hs_nosrc", "o_asym")
        assert len({r[0] for r in con.execute("SELECT cluster_id FROM o_asym").fetchall()}) == 1
    finally:
        con.close()


def test_splink_cluster_active_nodes_and_graph_metrics_edges(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify cluster_active_nodes_standalone fallbacks, GM_* constants, hairball density, centrality rounding, and bridge sort."""
    assert (
        splink_cluster.GM_MAX_NON_CLIQUE_EDGES,
        splink_cluster.GM_TOP_CANDIDATE_CLUSTERS,
        splink_cluster.GM_BATCH_EDGE_LIMIT,
    ) == (200_000, 2_000, 50_000)
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE an_all (rec_id VARCHAR); INSERT INTO an_all VALUES ('x'),('y'),('z'); "
            "CREATE TABLE an_self (left_id VARCHAR, right_id VARCHAR); INSERT INTO an_self VALUES ('x','x'); "
            "CREATE TABLE an_ed (left_id VARCHAR, right_id VARCHAR); INSERT INTO an_ed VALUES ('x','y');"
        )
        splink_cluster.cluster_active_nodes_standalone(con, None, "", "an_e0", node_id_column_name="rec_id")
        assert con.execute("SELECT COUNT(*) FROM an_e0").fetchone() == (0,)
        splink_cluster.cluster_active_nodes_standalone(
            con, None, "", "an_e1", all_nodes_table="an_all", node_id_column_name="rec_id"
        )
        assert len(con.execute("SELECT DISTINCT cluster_id FROM an_e1").fetchall()) == 3
        splink_cluster.cluster_active_nodes_standalone(
            con,
            "an_all",
            "an_self",
            "an_e2",
            all_nodes_table="an_all",
            node_id_column_name="rec_id",
            edge_id_column_name_left="left_id",
            edge_id_column_name_right="right_id",
        )
        assert len(con.execute("SELECT DISTINCT cluster_id FROM an_e2").fetchall()) == 3
        splink_cluster.cluster_active_nodes_standalone(
            con,
            None,
            "an_ed",
            "an_e3",
            node_id_column_name="rec_id",
            edge_id_column_name_left="left_id",
            edge_id_column_name_right="right_id",
        )
        m3 = dict(con.execute("SELECT node_id, cluster_id FROM an_e3").fetchall())
        assert m3 == {"x": m3["x"], "y": m3["x"]}

        con.execute(
            "CREATE TABLE gm_cl (cluster_id VARCHAR, node_id VARCHAR, source_dataset VARCHAR); "
            "INSERT INTO gm_cl VALUES ('hb4','1','a'),('hb4','2','a'),('hb4','3','a'),('hb4','4','a'),"
            "('p7','10','a'),('p7','11','a'),('p7','12','a'),('p7','13','a'),('p7','14','a'),('p7','15','a'),('p7','16','a'); "
            "CREATE TABLE gm_ed (node_id_l VARCHAR, node_id_r VARCHAR); "
            "INSERT INTO gm_ed VALUES ('1','2'),('2','3'),('3','4'),('10','11'),('11','12'),('12','13'),('13','14'),('14','15'),('15','16');"
        )
        _chb, _bhb, d_hb = splink_cluster.compute_splink_graph_metrics(con, "gm_cl", "gm_ed", hairball_node_cutoff=3)
        assert d_hb["hb4"] == pytest.approx(0.5, abs=1e-4)
        assert "1" not in _chb

        cent, bridges, dens = splink_cluster.compute_splink_graph_metrics(con, "gm_cl", "gm_ed", hairball_node_cutoff=7)
        assert dens["p7"] == pytest.approx(2.0 / 7.0, abs=1e-4)
        assert (cent["10"], cent["11"]) == (0.1667, 0.3333)
        assert bridges[0] == ("1", "2")
        assert ("10", "11") in bridges

        cent_off, _br_off, _d_off = splink_cluster.compute_splink_graph_metrics(
            con, "gm_cl", "gm_ed", include_node_centrality=False, hairball_node_cutoff=10
        )
        assert cent_off == {}

        con.execute(
            "CREATE TABLE gm_int_c (cluster_id VARCHAR, unique_id INT); INSERT INTO gm_int_c VALUES ('b',1),('b',2),('b',10),('k3',20),('k3',21),('k3',22),('z0',30),('z0',31); "
            "CREATE TABLE gm_int_e (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); INSERT INTO gm_int_e VALUES (1,2,5.0),(1,10,5.0),(20,21,5.0),(21,22,5.0),(20,22,5.0);"
        )
        _ci, br_i, di = splink_cluster.compute_splink_graph_metrics(con, "gm_int_c", "gm_int_e")
        assert br_i == [(1, 10), (1, 2)]
        assert di["z0"] == 0.0

        monkeypatch.setattr(splink_cluster, "GM_MAX_NON_CLIQUE_EDGES", 1)
        monkeypatch.setattr(splink_cluster, "GM_TOP_CANDIDATE_CLUSTERS", 1)
        _cc, _bc, d_nodens = splink_cluster.compute_splink_graph_metrics(
            con, "gm_int_c", "gm_int_e", include_cluster_density=False
        )
        assert d_nodens == {}
    finally:
        con.close()


def test_splink_cluster_hairball_limits_and_bridge_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify hairball edge-limit scaling, singleton+hairball filtering, bridge ordering, and capping equality boundaries."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE c_edge (cluster_id VARCHAR, unique_id INT); "
            "INSERT INTO c_edge SELECT 'c108', i::INT FROM range(1, 109) t(i); "
            "CREATE TABLE e_edge AS SELECT a.i::INT AS unique_id_l, b.i::INT AS unique_id_r, 5.0::DOUBLE AS match_weight "
            "FROM range(1, 109) a(i) JOIN range(1, 109) b(i) ON a.i < b.i;"
        )
        _ce, br_edge, d_edge = splink_cluster.compute_splink_graph_metrics(
            con, "c_edge", "e_edge", hairball_node_cutoff=600
        )
        assert d_edge["c108"] == 1.0
        assert br_edge == []

        con.execute(
            "CREATE TABLE c_edge_hi AS SELECT 'c111' AS cluster_id, i::INT AS unique_id FROM range(1, 112) t(i); "
            "CREATE TABLE e_edge_hi AS SELECT a.i::INT AS unique_id_l, b.i::INT AS unique_id_r, 5.0::DOUBLE AS match_weight "
            "FROM range(1, 112) a(i) JOIN range(1, 112) b(i) ON a.i < b.i;"
        )
        c_hi, _b_hi, d_hi = splink_cluster.compute_splink_graph_metrics(
            con, "c_edge_hi", "e_edge_hi", hairball_node_cutoff=600
        )
        assert c_hi == {}
        assert d_hi["c111"] == 1.0

        con.execute(
            "CREATE TABLE c_mix_hb (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO c_mix_hb SELECT 'hb7', 'h' || i::VARCHAR FROM range(1, 8) t(i) "
            "UNION ALL VALUES ('norm', 'b'), ('norm', 'a'), ('sng', 'z'); "
            "CREATE TABLE e_mix_hb (source_dataset_l VARCHAR, source_dataset_r VARCHAR, unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO e_mix_hb SELECT 's1', 's1', 'h' || i::VARCHAR, 'h' || (i + 1)::VARCHAR, 5.0 FROM range(1, 7) t(i) "
            "UNION ALL VALUES ('s1', 's1', 'b', 'a', 5.0);"
        )
        cmh, bmh, dmh = splink_cluster.compute_splink_graph_metrics(con, "c_mix_hb", "e_mix_hb", hairball_node_cutoff=6)
        assert dmh["hb7"] == 0.2857
        assert dmh["norm"] == 1.0
        assert "sng" not in dmh
        assert bmh == [("a", "b")]
        assert "h1" not in cmh

        con.execute(
            "CREATE TABLE c_eq_cap (cluster_id VARCHAR, unique_id INT); "
            "INSERT INTO c_eq_cap VALUES ('a1',1),('a1',2),('a1',3),('b1',10),('b1',11),('b1',12); "
            "CREATE TABLE e_eq_cap (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); "
            "INSERT INTO e_eq_cap VALUES (1,2,5.0),(2,3,5.0),(10,11,5.0),(11,12,5.0);"
        )
        monkeypatch.setattr(splink_cluster, "GM_MAX_NON_CLIQUE_EDGES", 4)
        monkeypatch.setattr(splink_cluster, "GM_TOP_CANDIDATE_CLUSTERS", 1)
        _ceq, beq, _deq = splink_cluster.compute_splink_graph_metrics(con, "c_eq_cap", "e_eq_cap")
        assert len(beq) == 4
    finally:
        con.close()


def test_splink_cluster_ranking_cutoff_and_asymmetric_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify hairball cutoff=0/500/501 boundaries, right-only node_id_r adaptation, and sparse candidate ranking."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE c_z (cluster_id VARCHAR, unique_id INT); INSERT INTO c_z VALUES ('c2',1),('c2',2),('s1',3); CREATE TABLE e_z (unique_id_l INT, node_id_r INT); INSERT INTO e_z VALUES (1,2);"
        )
        cz, _bz, dz = splink_cluster.compute_splink_graph_metrics(con, "c_z", "e_z", hairball_node_cutoff=0)
        assert cz == {}
        assert dz == {"c2": 1.0}
        cz2, bz2, _dz2 = splink_cluster.compute_splink_graph_metrics(con, "c_z", "e_z", hairball_node_cutoff=5)
        assert bz2 == [(1, 2)]
        assert cz2 == {1: 1.0, 2: 1.0}

        con.execute(
            "CREATE TABLE c_500 AS SELECT 'n500' AS cluster_id, i::INT AS unique_id FROM range(1, 501) t(i); "
            "CREATE TABLE e_500 AS SELECT 1::INT AS unique_id_l, i::INT AS unique_id_r, 5.0::DOUBLE AS match_weight FROM range(2, 501) t(i); "
            "CREATE TABLE c_501 AS SELECT 'n501' AS cluster_id, i::INT AS unique_id FROM range(1, 502) t(i); "
            "CREATE TABLE e_501 AS SELECT 1::INT AS unique_id_l, i::INT AS unique_id_r, 5.0::DOUBLE AS match_weight FROM range(2, 502) t(i);"
        )
        c500, _b500, d500 = splink_cluster.compute_splink_graph_metrics(con, "c_500", "e_500")
        c501, _b501, d501 = splink_cluster.compute_splink_graph_metrics(con, "c_501", "e_501")
        assert 1 in c500
        assert d500["n500"] > 0.0
        assert c501 == {}
        assert "n501" in d501

        con.execute(
            "CREATE TABLE c_rk (cluster_id VARCHAR, unique_id INT); "
            "INSERT INTO c_rk SELECT 'sp5', i::INT FROM range(1, 6) t(i) UNION ALL SELECT 'dn6', (10 + i)::INT FROM range(1, 7) t(i); "
            "CREATE TABLE e_rk (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); "
            "INSERT INTO e_rk SELECT i::INT, (i + 1)::INT, 5.0::DOUBLE FROM range(1, 5) t(i) "
            "UNION ALL SELECT (10 + a.i)::INT, (10 + b.i)::INT, 5.0::DOUBLE FROM range(1, 7) a(i) JOIN range(1, 7) b(i) ON a.i < b.i AND NOT (a.i = 1 AND b.i = 2);"
        )
        monkeypatch.setattr(splink_cluster, "GM_MAX_NON_CLIQUE_EDGES", 1)
        monkeypatch.setattr(splink_cluster, "GM_TOP_CANDIDATE_CLUSTERS", 1)
        crk, brk, _drk = splink_cluster.compute_splink_graph_metrics(con, "c_rk", "e_rk")
        assert set(crk) == {1, 2, 3, 4, 5}
        assert len(brk) == 4
    finally:
        con.close()


def test_p12_50m_truth_explosion_guard_and_null_truth_regressions() -> None:
    """Verify P-12 50M-pair truth placeholder explosion guard and NULL/placeholder truth exclusion in benchmark errors."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            'CREATE TABLE "gt" (source_dataset VARCHAR, unique_id VARCHAR, cluster VARCHAR); '
            "INSERT INTO \"gt\" VALUES ('a','1','c1'),('b','1','c2'),('a','2','c1'),('b','2','c2'),('a','3','UNKNOWN'),('b','4',NULL); "
            "CREATE TABLE big_gt AS SELECT 'a' AS source_dataset, i::VARCHAR AS unique_id, 'same_cluster' AS cluster FROM range(100) t(i); "
            "CREATE TABLE src_rec (id VARCHAR, truth VARCHAR); "
            "INSERT INTO src_rec VALUES ('1','c1'),('2','c1'),('3',NULL),('4','c2'); "
            "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, source_dataset_l VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO scored_pairs VALUES ('1','3','default','default',5.0),('1','4','default','default',5.0),('1','2','default','default',-2.0);"
        )
        assert runner.verify_truth_cluster_cardinality(con, '"gt"', truth_col="__fuse_truth_cluster") == 2
        with pytest.raises(ValueError, match="not found"):
            runner.verify_truth_cluster_cardinality(con, '"gt"', truth_col="missing_col")
        with pytest.raises(ValueError, match="TRUTH_CLUSTER_EXPLOSION"):
            runner.verify_truth_cluster_cardinality(con, "big_gt", truth_col="cluster", max_pairs=1000)

        errs, total = dashboard.query_benchmark_errors(con, [("src_rec", "id", "truth")], threshold_w=0.0)
        assert total == 3
        err_map = {(e.left_id, e.right_id): e.error_type for e in errs}
        assert err_map == {("1", "3"): "false_positive", ("1", "4"): "false_positive", ("1", "2"): "false_negative"}
    finally:
        con.close()


def test_p06_a06_hairball_gate_and_graph_metrics() -> None:
    """Verify P-06/A-06 >500-node igraph Hairball Gate (is_oversized_hairball=True), bridge detection, and density."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE hb_cl AS SELECT 'c_hb' AS cluster_id, i::BIGINT AS unique_id FROM range(1,505) t(i); "
            "CREATE TABLE hb_sc AS SELECT i::BIGINT AS unique_id_l, (i+1)::BIGINT AS unique_id_r, 5.0 AS match_weight FROM range(1,504) t(i); "
            "CREATE TABLE bb (cluster_id VARCHAR, unique_id BIGINT); INSERT INTO bb VALUES ('cb',1),('cb',2),('cb',3),('cb',4),('cb',5),('cb',6); "
            "CREATE TABLE bb_s (unique_id_l BIGINT, unique_id_r BIGINT, match_weight DOUBLE); INSERT INTO bb_s VALUES (1,2,5),(2,3,5),(3,1,5),(3,4,5),(4,5,5),(5,6,5),(6,4,5);"
        )
        cent_hb, br_hb, hbd = splink_cluster.compute_splink_graph_metrics(con, "hb_cl", "hb_sc")
        assert "c_hb" in hbd
        assert cent_hb == {}
        assert br_hb == []

        m_hb = runner.compute_cluster_graph_metrics(con, "hb_cl", "hb_sc", threshold_match_weight=0.0)
        assert m_hb.total_clusters == 1
        assert m_hb.max_cluster_size == 504
        assert m_hb.bridge_edges == []
        assert any(c.get("is_oversized_hairball") is True for c in m_hb.suspicious_clusters)

        m_bb = runner.compute_cluster_graph_metrics(con, "bb", "bb_s", threshold_match_weight=0.0)
        assert (3, 4) in m_bb.bridge_edges
        assert any("Critical bridge edge detected" in c["reason"] for c in m_bb.suspicious_clusters)
    finally:
        con.close()


def test_hairball_edge_limit_flags_dense_cluster() -> None:
    """Verify hairball edge limit (>5000 edges) triggers is_oversized_hairball even when nodes <= 500."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE dense_cl AS SELECT 'c_dense' AS cluster_id, i::BIGINT AS unique_id FROM range(1, 106) t(i); "
            "CREATE TABLE dense_sc AS SELECT a.i::BIGINT AS unique_id_l, b.i::BIGINT AS unique_id_r, 5.0::DOUBLE AS match_weight "
            "FROM range(1, 106) a(i) JOIN range(1, 106) b(i) ON a.i < b.i;"
        )
        metrics = runner.compute_cluster_graph_metrics(con, "dense_cl", "dense_sc", threshold_match_weight=0.0)
        assert metrics.total_clusters == 1
        assert any(c.get("is_oversized_hairball") is True for c in metrics.suspicious_clusters)
    finally:
        con.close()


def test_splink_leak_graph_metrics_and_sdfs_cleanup() -> None:
    """Verify SPLINK-LEAK-GRAPH-METRICS: compute_splink_graph_metrics drops dp, dc, and splink temp tables in finally."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE cl (cluster_id VARCHAR, unique_id BIGINT); "
            "INSERT INTO cl VALUES ('c1', 1), ('c1', 2), ('c2', 3), ('c2', 4); "
            "CREATE TABLE ed (unique_id_l BIGINT, unique_id_r BIGINT, match_weight DOUBLE, match_probability DOUBLE); "
            "INSERT INTO ed VALUES (1, 2, 5.0, 0.99), (3, 4, 5.0, 0.99);"
        )
        drop_calls: list[Any] = []
        orig_drop = _c.drop_sdfs

        def tracking_drop(*sdfs: Any, **kw: Any) -> None:
            drop_calls.append(sdfs)
            orig_drop(*sdfs, **kw)

        with patch.object(_c, "drop_sdfs", side_effect=tracking_drop):
            _cent, _bridges, _dens = splink_cluster.compute_splink_graph_metrics(con, "cl", "ed")
        assert len(drop_calls) >= 2
        tbls = [r[0] for r in con.execute("SHOW TABLES").fetchall()]
        assert not any(t.startswith(("__splink__", "_fused_gm_")) for t in tbls)
    finally:
        con.close()


def test_hairball_silent_suppress_logs_warning(caplog: pytest.LogCaptureFixture) -> None:
    """Verify HAIRBALL-SILENT-SUPPRESS: compute_splink_graph_metrics logs warning, cleans temp tables, and raises on invalid schema."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE bad_cl (invalid_col VARCHAR); CREATE TABLE bad_ed (unique_id_l INT, unique_id_r INT);"
        )
        with (
            caplog.at_level("WARNING", logger="fused_engine.splink_layer.cluster"),
            pytest.raises(duckdb.BinderException),
        ):
            splink_cluster.compute_splink_graph_metrics(con, "bad_cl", "bad_ed")
        assert any("Failed filtering hairball subtables" in rec.message for rec in caplog.records)
        assert [r[0] for r in con.execute("SHOW TABLES").fetchall() if str(r[0]).startswith("_fused_gm_")] == []
    finally:
        con.close()


def test_runner_root_truth_col_and_metrics_forwarding(tmp_path: Path) -> None:
    """Verify RUNNER-ROOT-TRUTH-COL-IGNORED: custom root truth_column is resolved and forwarded into graph metrics summary."""
    with ProjectStore(tmp_path / "truth_col_proj") as st:
        st.initialize_layout("TruthColProj")
        con = st.get_duckdb_cursor()
        con.execute(
            "CREATE TABLE norm_entities (unique_id VARCHAR, my_ground_truth VARCHAR, cluster VARCHAR); INSERT INTO norm_entities VALUES ('1', 'gt_A', 'c1'), ('2', 'gt_A', 'c2');"
        )
        st.write_config({**st.read_config(), "sources": [{"name": "entities"}], "truth_column": "my_ground_truth"})

        truth_res = runner.resolve_truth_table_and_col(con, st)
        assert truth_res is not None
        _tbl, _uid, t_col = truth_res
        assert t_col == "my_ground_truth"

        con.execute(
            "CREATE TABLE clusters (unique_id VARCHAR, cluster_id VARCHAR); INSERT INTO clusters VALUES ('1', 'c1'), ('2', 'c1');"
        )
        gm = runner.compute_cluster_graph_metrics(con, "clusters", truth_col="my_ground_truth")
        assert gm.truth_col == "my_ground_truth"
        assert gm.to_dict()["truth_col"] == "my_ground_truth"
        con.close()


def test_bcubed_null_truth_and_summary_contracts() -> None:
    """Verify B-Cubed NULL-truth source qualification and ClusterSummary/GraphMetricsSummary contracts."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE cl_null (source_dataset VARCHAR, unique_id BIGINT, cluster_id VARCHAR); "
            "INSERT INTO cl_null VALUES ('src_a', 1, 'c1'), ('src_b', 1, 'c2'); "
            "CREATE TABLE tr_null (source_dataset VARCHAR, unique_id BIGINT, cluster VARCHAR); "
            "INSERT INTO tr_null VALUES ('src_a', 1, NULL), ('src_b', 1, NULL);"
        )
        bm = runner.compute_bcubed_metrics(con, "cl_null", "tr_null", "cluster")
        assert (bm["b3_precision"], bm["b3_recall"], bm["b3_f1"]) == (1.0, 1.0, 1.0)
    finally:
        con.close()

    assert not hasattr(runner.ClusterSummary, "to_dict")
    assert not hasattr(runner.ClusterSummary, "__getitem__")
    assert not hasattr(runner.GraphMetricsSummary, "__getitem__")


def test_filter_hairball_subtables_with_node_id_column() -> None:
    """Verify GRAPH-METRICS-HAIRBALL-NODE-ID-COLUMN: compute_splink_graph_metrics gates hairballs when clusters table uses node_id column."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE clusters_node (node_id VARCHAR, cluster_id VARCHAR); "
            "INSERT INTO clusters_node SELECT 'n_' || i::VARCHAR AS node_id, 'hb_cluster' AS cluster_id FROM range(501) t(i); "
            "CREATE TABLE edges_node (unique_id_l VARCHAR, unique_id_r VARCHAR); "
            "INSERT INTO edges_node VALUES ('n_0', 'n_1'), ('n_1', 'n_2');"
        )
        cent, bridges, hb_dens = splink_cluster.compute_splink_graph_metrics(con, "clusters_node", "edges_node")
        assert "hb_cluster" in hb_dens
        assert cent == {}
        assert bridges == []
        assert [r[0] for r in con.execute("SHOW TABLES").fetchall() if str(r[0]).startswith("_fused_gm_")] == []
    finally:
        con.close()


def test_bcubed_colon_uids_multisource_and_single_source() -> None:
    """Verify compute_bcubed_metrics prefixes colon UIDs in multisource truth/uid_expr while keeping unprefixed single-source colon UIDs joinable."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE cl_ms (unique_id VARCHAR, cluster_id VARCHAR); "
            "INSERT INTO cl_ms VALUES ('a:ns:1','p1'),('a:ns:2','p1'),('b:ns:1','p2'),('b:ns:2','p3'); "
            "CREATE TABLE tr_ms (source_dataset VARCHAR, unique_id VARCHAR, cluster VARCHAR); "
            "INSERT INTO tr_ms VALUES ('src_a','ns:1','e1'),('src_a','ns:2','e1'),('src_b','ns:1',NULL),('src_b','ns:2',NULL); "
            "CREATE TABLE cl_ms_src (source_dataset VARCHAR, unique_id VARCHAR, cluster_id VARCHAR); "
            "INSERT INTO cl_ms_src VALUES ('src_a','ns:1','p1'),('src_b','ns:1','p2'); "
            "CREATE TABLE tr_ms_src (source_dataset VARCHAR, unique_id VARCHAR, cluster VARCHAR); "
            "INSERT INTO tr_ms_src VALUES ('src_a','ns:1',NULL),('src_b','ns:1',NULL); "
            "CREATE TABLE cl_ss (unique_id VARCHAR, cluster_id VARCHAR); "
            "INSERT INTO cl_ss VALUES ('urn:1','c1'),('urn:2','c1'),('urn:3','c2'); "
            "CREATE TABLE tr_ss (source_dataset VARCHAR, unique_id VARCHAR, cluster VARCHAR); "
            "INSERT INTO tr_ss VALUES ('people','urn:1','t1'),('people','urn:2','t1'),('people','urn:3','t2');"
        )
        bm_ms = runner.compute_bcubed_metrics(con, "cl_ms", "tr_ms", "cluster")
        assert (bm_ms["b3_precision"], bm_ms["b3_recall"], bm_ms["b3_f1"]) == (1.0, 1.0, 1.0)
        bm_src = runner.compute_bcubed_metrics(con, "cl_ms_src", "tr_ms_src", "cluster")
        assert (bm_src["b3_precision"], bm_src["b3_recall"], bm_src["b3_f1"]) == (1.0, 1.0, 1.0)
        bm_ss = runner.compute_bcubed_metrics(con, "cl_ss", "tr_ss", "cluster")
        assert (bm_ss["b3_precision"], bm_ss["b3_recall"], bm_ss["b3_f1"]) == (1.0, 1.0, 1.0)

        con.execute(
            "CREATE TABLE cl_both_pfx (source_dataset VARCHAR, unique_id VARCHAR, cluster_id VARCHAR); "
            "INSERT INTO cl_both_pfx VALUES ('a','a:ns:1','p1'),('src_a','src_a:ns:2','p1'); "
            "CREATE TABLE tr_both_pfx (source_dataset VARCHAR, unique_id VARCHAR, cluster VARCHAR); "
            "INSERT INTO tr_both_pfx VALUES ('src_a','ns:1','e1'),('src_a','ns:2','e1');"
        )
        bm_both = runner.compute_bcubed_metrics(con, "cl_both_pfx", "tr_both_pfx", "cluster")
        assert (bm_both["b3_precision"], bm_both["b3_recall"], bm_both["b3_f1"]) == (1.0, 1.0, 1.0)

        con.execute(
            "CREATE TABLE cl_unpfx_ms (unique_id VARCHAR, cluster_id VARCHAR); "
            "INSERT INTO cl_unpfx_ms VALUES ('1','p1'),('2','p2'); "
            "CREATE TABLE tr_unpfx_ms (source_dataset VARCHAR, unique_id VARCHAR, cluster VARCHAR); "
            "INSERT INTO tr_unpfx_ms VALUES ('src_a','1','e1'),('src_b','2','e2');"
        )
        bm_unpfx = runner.compute_bcubed_metrics(con, "cl_unpfx_ms", "tr_unpfx_ms", "cluster")
        assert (bm_unpfx["b3_precision"], bm_unpfx["b3_recall"], bm_unpfx["b3_f1"]) == (1.0, 1.0, 1.0)
    finally:
        con.close()


def test_graph_metrics_unprefixed_clusters_and_source_dataset_clusters_colon_uids() -> None:
    """Verify compute_cluster_graph_metrics joins unprefixed single-source clusters and source_dataset-bearing clusters against source_dataset_l/r edges."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE cl_unpfx (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO cl_unpfx VALUES ('c1', 'urn:1'), ('c1', 'urn:2'), ('c1', 'urn:3'); "
            "CREATE TABLE ed_ms (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO ed_ms VALUES ('src_a', 'urn:1', 'src_a', 'urn:2', 6.0), ('src_a', 'urn:2', 'src_a', 'urn:3', 6.0);"
        )
        gm_unpfx = runner.compute_cluster_graph_metrics(
            con, "cl_unpfx", scored_table="ed_ms", threshold_match_weight=0.0
        )
        assert gm_unpfx.total_clusters == 1
        assert gm_unpfx.multi_record_clusters == 1
        assert gm_unpfx.density_summary["min_density"] == pytest.approx(round(2.0 * 2.0 / (3.0 * 2.0), 4))
        assert set(gm_unpfx.bridge_edges) == {("urn:1", "urn:2"), ("urn:2", "urn:3")}

        con.execute(
            "CREATE TABLE cl_sd (cluster_id VARCHAR, unique_id VARCHAR, source_dataset VARCHAR); "
            "INSERT INTO cl_sd VALUES ('c1', 'ns:1', 'src_a'), ('c1', 'a:ns:1', 'a'), ('c1', 'src_a:ns:2', 'src_a'), ('c1', 'norm_b:urn:3', 'norm_b'), ('c2', 'solo_null', NULL); "
            "CREATE TABLE ed_sd (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO ed_sd VALUES ('a', 'ns:1', 'src_a', 'src_a:ns:2', 6.0), ('src_a', 'ns:2', 'norm_b', 'norm_b:urn:3', 6.0);"
        )
        gm_sd = runner.compute_cluster_graph_metrics(con, "cl_sd", scored_table="ed_sd", threshold_match_weight=0.0)
        assert gm_sd.total_clusters == 2
        assert gm_sd.multi_record_clusters == 1
        assert gm_sd.max_cluster_size == 3
        assert gm_sd.density_summary["min_density"] == pytest.approx(round(2.0 * 2.0 / (3.0 * 2.0), 4))
        assert set(gm_sd.bridge_edges) == {("a:ns:1", "a:ns:2"), ("a:ns:2", "b:urn:3")}

        gm_no_edge = runner.compute_cluster_graph_metrics(
            con, "cl_sd", scored_table="missing_edges_tbl", threshold_match_weight=0.0
        )
        assert gm_no_edge.node_centrality == {"a:ns:1": 1.0, "a:ns:2": 1.0, "b:urn:3": 1.0, "solo_null": 1.0}

        con.execute(
            "CREATE TABLE cl_nosd_pfx (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO cl_nosd_pfx VALUES ('c1', 'src_a:ns:1'), ('c1', 'norm_b:urn:2'); "
            "CREATE TABLE ed_nosd_pfx (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO ed_nosd_pfx VALUES ('src_a', 'src_a:ns:1', 'norm_b', 'urn:2', 6.0);"
        )
        gm_nosd = runner.compute_cluster_graph_metrics(
            con, "cl_nosd_pfx", scored_table="ed_nosd_pfx", threshold_match_weight=0.0
        )
        assert gm_nosd.total_clusters == 1
        assert gm_nosd.multi_record_clusters == 1
        assert gm_nosd.density_summary["min_density"] == 1.0
    finally:
        con.close()


def test_partial_prefix_guard_in_bcubed_and_graph_metrics() -> None:
    """Verify partial source-prefix guard in B-Cubed and graph metrics across single-source and multi-source configs."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE cl_mix (unique_id VARCHAR, cluster_id VARCHAR); "
            "INSERT INTO cl_mix VALUES ('1', 'c1'), ('a:2', 'c1'), ('3', 'c2'); "
            "CREATE TABLE tr_mix (source_dataset VARCHAR, unique_id VARCHAR, cluster VARCHAR); "
            "INSERT INTO tr_mix VALUES ('src_a', '1', 't1'), ('src_a', 'a:2', 't1'), ('src_a', '3', 't2'); "
            "CREATE TABLE ed_mix (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO ed_mix VALUES ('src_a', '1', 'src_a', 'a:2', 5.0);"
        )
        bm_mix = runner.compute_bcubed_metrics(con, "cl_mix", "tr_mix", "cluster")
        assert (bm_mix["b3_precision"], bm_mix["b3_recall"], bm_mix["b3_f1"]) == (1.0, 1.0, 1.0)
        gm_mix = runner.compute_cluster_graph_metrics(con, "cl_mix", scored_table="ed_mix", threshold_match_weight=0.0)
        assert gm_mix.total_clusters == 2
        assert gm_mix.multi_record_clusters == 1
        assert gm_mix.density_summary["min_density"] == 1.0

        con.execute(
            "CREATE TABLE cl_ss_a (unique_id VARCHAR, cluster_id VARCHAR); "
            "INSERT INTO cl_ss_a VALUES ('a:1', 'c1'), ('a:2', 'c1'); "
            "CREATE TABLE tr_ss_a (source_dataset VARCHAR, unique_id VARCHAR, cluster VARCHAR); "
            "INSERT INTO tr_ss_a VALUES ('src_a', 'a:1', 't1'), ('src_a', 'a:2', 't1'); "
            "CREATE TABLE ed_ss_a (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO ed_ss_a VALUES ('src_a', 'a:1', 'src_a', 'a:2', 5.0);"
        )
        ss_cfg = {"link_mode": "dedupe_only", "sources": [{"name": "a"}]}
        bm_ss_a = runner.compute_bcubed_metrics(con, "cl_ss_a", "tr_ss_a", "cluster", cfg=ss_cfg)
        assert (bm_ss_a["b3_precision"], bm_ss_a["b3_recall"], bm_ss_a["b3_f1"]) == (1.0, 1.0, 1.0)
        gm_ss_a = runner.compute_cluster_graph_metrics(
            con, "cl_ss_a", scored_table="ed_ss_a", threshold_match_weight=0.0, cfg=ss_cfg
        )
        assert gm_ss_a.total_clusters == 1
        assert gm_ss_a.density_summary["min_density"] == 1.0

        con.execute(
            "CREATE TABLE cl_null_mix (unique_id VARCHAR, cluster_id VARCHAR); "
            "INSERT INTO cl_null_mix VALUES ('1', 'c1'), ('a:1', 'c2'); "
            "CREATE TABLE tr_null_mix (source_dataset VARCHAR, unique_id VARCHAR, cluster VARCHAR); "
            "INSERT INTO tr_null_mix VALUES ('src_a', '1', NULL), ('src_a', 'a:1', NULL);"
        )
        bm_null_mix = runner.compute_bcubed_metrics(con, "cl_null_mix", "tr_null_mix", "cluster")
        assert (bm_null_mix["b3_precision"], bm_null_mix["b3_recall"], bm_null_mix["b3_f1"]) == (1.0, 1.0, 1.0)

        con.execute(
            "CREATE TABLE cl_ms_delta (unique_id VARCHAR, cluster_id VARCHAR); "
            "INSERT INTO cl_ms_delta VALUES ('a:1', 'c1'), ('a:2', 'c1'), ('b:99', 'b:99'), ('delta:10', 'delta:10'); "
            "CREATE TABLE tr_only_a (source_dataset VARCHAR, unique_id VARCHAR, cluster VARCHAR); "
            "INSERT INTO tr_only_a VALUES ('src_a', '1', 't1'), ('src_a', '2', 't1'); "
            "CREATE TABLE ed_only_a (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO ed_only_a VALUES ('src_a', '1', 'src_a', '2', 6.0);"
        )
        ms_cfg = {"link_mode": "link_and_dedupe", "sources": [{"name": "a"}, {"name": "b"}]}
        bm_ms_delta = runner.compute_bcubed_metrics(con, "cl_ms_delta", "tr_only_a", "cluster", cfg=ms_cfg)
        assert (bm_ms_delta["b3_precision"], bm_ms_delta["b3_recall"], bm_ms_delta["b3_f1"]) == (1.0, 1.0, 1.0)
        gm_ms_delta = runner.compute_cluster_graph_metrics(
            con, "cl_ms_delta", scored_table="ed_only_a", threshold_match_weight=0.0, cfg=ms_cfg
        )
        assert gm_ms_delta.total_clusters == 3
        assert gm_ms_delta.multi_record_clusters == 1
        assert gm_ms_delta.density_summary["min_density"] == 1.0
    finally:
        con.close()


def test_custom_incremental_source_prefix_and_empty_sources_cfg() -> None:
    """Verify custom incremental <source_name>:<uid> (e.g. batch_2:99), non-empty cfg with sources=[], and colon UID guards."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE cl_inc (unique_id VARCHAR, cluster_id VARCHAR); "
            "INSERT INTO cl_inc VALUES ('a:1', 'c1'), ('a:2', 'c1'), ('b:3', 'c2'), ('batch_2:99', 'c1'); "
            "CREATE TABLE tr_a (source_dataset VARCHAR, unique_id VARCHAR, cluster VARCHAR); "
            "INSERT INTO tr_a VALUES ('src_a', '1', 't1'), ('src_a', '2', 't1'); "
            "CREATE TABLE ed_a (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO ed_a VALUES ('src_a', '1', 'src_a', '2', 6.0); "
            "CREATE TABLE tr_ab (source_dataset VARCHAR, unique_id VARCHAR, cluster VARCHAR); "
            "INSERT INTO tr_ab VALUES ('src_a', '1', 't1'), ('src_a', '2', 't1'), ('src_b', '3', 't2'); "
            "CREATE TABLE ed_ab (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO ed_ab VALUES ('src_a', '1', 'src_a', '2', 6.0), ('src_a', '2', 'src_b', '3', -1.0);"
        )
        ms_cfg = {"link_mode": "link_and_dedupe", "sources": [{"name": "a"}, {"name": "b"}]}
        bm_inc = runner.compute_bcubed_metrics(con, "cl_inc", "tr_a", "cluster", cfg=ms_cfg)
        assert (bm_inc["b3_precision"], bm_inc["b3_recall"], bm_inc["b3_f1"]) == (1.0, 1.0, 1.0)
        gm_inc = runner.compute_cluster_graph_metrics(
            con, "cl_inc", scored_table="ed_a", threshold_match_weight=0.0, cfg=ms_cfg
        )
        assert gm_inc.total_clusters == 2
        assert gm_inc.multi_record_clusters == 1
        assert gm_inc.density_summary["min_density"] == pytest.approx(round(2.0 / 6.0, 4))

        empty_srcs_cfg: dict[str, Any] = {"truth_column": "cluster", "sources": []}
        assert runner._is_explicit_single_dedupe(empty_srcs_cfg) is False
        bm_emp = runner.compute_bcubed_metrics(con, "cl_inc", "tr_ab", "cluster", cfg=empty_srcs_cfg)
        assert (bm_emp["b3_precision"], bm_emp["b3_recall"], bm_emp["b3_f1"]) == (1.0, 1.0, 1.0)
        gm_emp = runner.compute_cluster_graph_metrics(
            con, "cl_inc", scored_table="ed_ab", threshold_match_weight=0.0, cfg=empty_srcs_cfg
        )
        assert gm_emp.total_clusters == 2
        assert gm_emp.multi_record_clusters == 1

        con.execute(
            "CREATE TABLE cl_mixed_colon (unique_id VARCHAR, cluster_id VARCHAR); "
            "INSERT INTO cl_mixed_colon VALUES ('a:1', 'c1'), ('urn:2', 'c1'); "
            "CREATE TABLE tr_mixed_colon (source_dataset VARCHAR, unique_id VARCHAR, cluster VARCHAR); "
            "INSERT INTO tr_mixed_colon VALUES ('src_a', 'a:1', 't1'), ('src_a', 'urn:2', 't2'); "
            "CREATE TABLE ed_mixed_colon (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO ed_mixed_colon VALUES ('src_a', 'a:1', 'src_a', 'urn:2', 6.0); "
            "CREATE TABLE cl_empty_pfx (unique_id VARCHAR, cluster_id VARCHAR); "
            "INSERT INTO cl_empty_pfx VALUES ('a:1', 'c1'), (':99', 'c2');"
        )
        t_a_srcs = "SELECT DISTINCT regexp_replace(CAST(source_dataset AS VARCHAR), '^(norm_|src_)', '') AS s FROM tr_a"
        assert (
            runner._clusters_fully_source_prefixed(con, "cl_mixed_colon", "unique_id", t_a_srcs, cfg=empty_srcs_cfg)
            is False
        )
        assert runner._clusters_fully_source_prefixed(con, "cl_empty_pfx", "unique_id", t_a_srcs, cfg=ms_cfg) is False

        for ss_case_cfg in (
            None,
            {"link_mode": "link_and_dedupe", "sources": [{"name": "a", "alias": "a_alias"}]},
            {"link_mode": "dedupe", "sources": [{"name": "a"}, {"name": "b"}]},
        ):
            bm_mc = runner.compute_bcubed_metrics(con, "cl_mixed_colon", "tr_mixed_colon", "cluster", cfg=ss_case_cfg)
            assert (bm_mc["b3_precision"], bm_mc["b3_recall"]) == (0.5, 1.0)
            gm_mc = runner.compute_cluster_graph_metrics(
                con, "cl_mixed_colon", scored_table="ed_mixed_colon", threshold_match_weight=0.0, cfg=ss_case_cfg
            )
            assert gm_mc.total_clusters == 1
            assert gm_mc.density_summary["min_density"] == 1.0
    finally:
        con.close()


def test_compute_cluster_graph_metrics_sql_density_and_suspicious_cap() -> None:
    """Verify compute_cluster_graph_metrics aggregates density_summary and caps suspicious_clusters at 100 in DuckDB SQL."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE cl_scale AS "
            "SELECT 'sng_1' AS cluster_id, 0::BIGINT AS unique_id "
            "UNION ALL SELECT 'zero_ed', 1 UNION ALL SELECT 'zero_ed', 2 "
            "UNION ALL SELECT 'pair_ok', 3 UNION ALL SELECT 'pair_ok', 4 "
            "UNION ALL SELECT 'hb_top', 10000 + i FROM range(1, 27) t(i) "
            "UNION ALL SELECT 'lg_' || g::VARCHAR, g * 100 + k FROM range(1, 106) g(g), range(1, 22) k(k); "
            "CREATE TABLE ed_scale AS "
            "SELECT 3::BIGINT AS unique_id_l, 4::BIGINT AS unique_id_r, 5.0::DOUBLE AS match_weight "
            "UNION ALL SELECT 10000 + i, 10001 + i, 5.0 FROM range(1, 26) t(i) "
            "UNION ALL SELECT g * 100 + k, g * 100 + k + 1, 5.0 FROM range(1, 106) g(g), range(1, 21) k(k);"
        )
        gm = runner.compute_cluster_graph_metrics(
            con, "cl_scale", scored_table="ed_scale", threshold_match_weight=0.0, hairball_node_cutoff=25
        )
        assert gm.total_clusters == 109
        assert gm.singletons == 1
        assert gm.multi_record_clusters == 108
        assert len(gm.suspicious_clusters) == 100
        assert gm.suspicious_clusters[0]["cluster_id"] == "hb_top"
        assert gm.suspicious_clusters[0]["is_oversized_hairball"] is True
        assert gm.density_summary["min_density"] == 0.0
        assert gm.density_summary["max_density"] == 1.0
        assert not sqlutil.table_exists(con, "_fused_multi_stats")

        gm_no_edges = runner.compute_cluster_graph_metrics(
            con, "cl_scale", scored_table="missing_ed", threshold_match_weight=0.0, hairball_node_cutoff=25
        )
        assert len(gm_no_edges.suspicious_clusters) == 100
        assert gm_no_edges.suspicious_clusters[0]["cluster_id"] == "hb_top"
    finally:
        con.close()


def test_hairball_node_cutoff_threading_and_metrics_json_persistence(tmp_path: Path) -> None:
    """Verify custom hairball_node_cutoff threads through splink_layer/runner, scales edge cap, and persists in ModelVersion.metrics_json."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE hb4_cl AS SELECT 'c4' AS cluster_id, i::BIGINT AS unique_id FROM range(1, 5) t(i); "
            "CREATE TABLE hb4_ed AS SELECT i::BIGINT AS unique_id_l, (i + 1)::BIGINT AS unique_id_r, 5.0::DOUBLE AS match_weight FROM range(1, 4) t(i);"
        )
        cent3, _br3, dens3 = splink_cluster.compute_splink_graph_metrics(
            con, "hb4_cl", "hb4_ed", hairball_node_cutoff=3
        )
        assert "c4" in dens3
        assert cent3 == {}

        cent5, _br5, dens5 = splink_cluster.compute_splink_graph_metrics(
            con, "hb4_cl", "hb4_ed", hairball_node_cutoff=5
        )
        assert "c4" in dens5
        assert len(cent5) == 4

        con.execute(
            "CREATE TABLE hb_edge_cl AS SELECT 'ce' AS cluster_id, i::BIGINT AS unique_id FROM range(1, 111) t(i); "
            "CREATE TABLE hb_edge_ed AS SELECT a.i::BIGINT AS unique_id_l, b.i::BIGINT AS unique_id_r, 5.0::DOUBLE AS match_weight "
            "FROM range(1, 111) a(i) JOIN range(1, 111) b(i) ON a.i < b.i;"
        )
        cent_def, _br_def, dens_def = splink_cluster.compute_splink_graph_metrics(
            con, "hb_edge_cl", "hb_edge_ed", hairball_node_cutoff=500
        )
        cent_600, _br_600, dens_600 = splink_cluster.compute_splink_graph_metrics(
            con, "hb_edge_cl", "hb_edge_ed", hairball_node_cutoff=600
        )
        assert "ce" in dens_def
        assert cent_def == {}
        assert "ce" in dens_600
        assert len(cent_600) == 110
    finally:
        con.close()

    with ProjectStore(tmp_path / "hb_persist") as st:
        st.initialize_layout("HbPersist")
        with st.uow() as s:
            s.add(Job(id="j_hb_p", kind="cluster", status="running"))
            s.add(
                ModelVersion(
                    version="v1",
                    kind="em",
                    blocking_hash="bh",
                    settings_json={"link_type": "dedupe_only", "comparisons": []},
                    applied=True,
                )
            )
        with contextlib.closing(st.get_duckdb_cursor()) as cur:
            cur.execute("CREATE TABLE src_a (unique_id VARCHAR); INSERT INTO src_a VALUES ('1'),('2'),('3'),('4');")
            spq = (st.project_dir / "sc.parquet").as_posix()
            cur.execute(
                f"COPY (SELECT '1' AS unique_id_l, '2' AS unique_id_r, 5.0::DOUBLE AS match_weight UNION ALL SELECT '2','3',5.0 UNION ALL SELECT '3','4',5.0) TO '{spq}'"
            )
        st.write_config({**st.read_config(), "sources": [{"name": "a"}]})
        runner.run_cluster_job(
            JobContext(
                "j_hb_p",
                "cluster",
                {
                    "scored_dir": str(st.project_dir / "sc.parquet"),
                    "threshold_match_weight": 0.0,
                    "hairball_node_cutoff": 3,
                    "model_version": "v1",
                },
                st,
                threading.Event(),
            )
        )
        with st.get_sqlite_session() as s:
            mv = s.get(ModelVersion, "v1")
            assert mv is not None
            assert (mv.metrics_json or {}).get("hairball_node_cutoff") == 3


def test_truth_space_single_dedupe_delta_union_and_shared_multisource_truth_col(tmp_path: Path) -> None:
    """Verify single_dedupe forwarding, dedupe_only incremental_delta union in truth KPIs, and shared custom truth_col on _fuse_multi_truth."""
    with ProjectStore(tmp_path / "ded_delta_truth") as st:
        st.initialize_layout("DedDeltaTruth")
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE norm_main (unique_id VARCHAR, cluster VARCHAR); INSERT INTO norm_main VALUES ('m1', 'ent1'); "
                "CREATE TABLE src_incoming_delta (unique_id VARCHAR, cluster VARCHAR); INSERT INTO src_incoming_delta VALUES ('d1', 'ent1'); "
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c1', 'm1'), ('c1', 'd1'); "
                "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('m1', 'd1', 6.0);"
            )
            ded_cfg = {
                "link_mode": "dedupe_only",
                "sources": [
                    {"name": "main", "truth_col": "cluster"},
                    {"name": "incoming_delta", "incremental_delta": True},
                ],
            }
            st.write_config({**st.read_config(), **ded_cfg})
            resolved = runner.resolve_truth_table_and_col(con, st, cfg=ded_cfg)
            assert resolved == ("_fuse_dedupe_all", "unique_id", "cluster")
            assert con.execute("SELECT COUNT(*) FROM _fuse_dedupe_all").fetchone() == (2,)
            assert (
                runner.compute_bcubed_metrics(con, "clusters", "_fuse_dedupe_all", "cluster", cfg=ded_cfg)["b3_f1"]
                == 1.0
            )
            with patch(
                "fused_engine.cluster.runner.compute_splink_pairwise_truth_space",
                wraps=compute_splink_pairwise_truth_space,
            ) as spy_ts:
                pw = runner.compute_pairwise_truth_metrics(
                    con, "scored_pairs", "_fuse_dedupe_all", "cluster", threshold_weight=0.0, cfg=ded_cfg
                )
            assert spy_ts.call_args.kwargs.get("single_dedupe") is True
            assert pw["f1"] == 1.0
        finally:
            con.close()

    with ProjectStore(tmp_path / "ms_shared_tc") as st_ms:
        st_ms.initialize_layout("MsSharedTc")
        con_ms = st_ms.get_duckdb_cursor()
        try:
            con_ms.execute(
                "CREATE TABLE src_a (rec_pk VARCHAR, entity_gid VARCHAR); INSERT INTO src_a VALUES ('1', 'g1'), ('2', 'g2'); "
                "CREATE TABLE src_b (rec_pk VARCHAR, entity_gid VARCHAR); INSERT INTO src_b VALUES ('10', 'g1'), ('20', 'g3'); "
                "CREATE TABLE cl_ms (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO cl_ms VALUES ('c1', 'a:1'), ('c1', 'b:10'), ('c2', 'a:2'), ('c3', 'b:20'); "
                "CREATE TABLE sc_ms (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
                "INSERT INTO sc_ms VALUES ('a', '1', 'b', '10', 6.0);"
            )
            ms_cfg = {
                "link_mode": "link_and_dedupe",
                "truth_col": "entity_gid",
                "sources": [{"name": "a", "unique_id_col": "rec_pk"}, {"name": "b", "unique_id_col": "rec_pk"}],
            }
            st_ms.write_config({**st_ms.read_config(), **ms_cfg})
            ms_res = runner.resolve_truth_table_and_col(con_ms, st_ms, cfg=ms_cfg)
            assert ms_res == ("_fuse_multi_truth", "unique_id", "entity_gid")
            assert (
                runner.compute_bcubed_metrics(con_ms, "cl_ms", "_fuse_multi_truth", "entity_gid", cfg=ms_cfg)["b3_f1"]
                == 1.0
            )
            with patch(
                "fused_engine.cluster.runner.compute_splink_pairwise_truth_space",
                wraps=compute_splink_pairwise_truth_space,
            ) as spy_ms_ts:
                pw_ms = runner.compute_pairwise_truth_metrics(
                    con_ms, "sc_ms", "_fuse_multi_truth", "entity_gid", threshold_weight=0.0, cfg=ms_cfg
                )
            assert spy_ms_ts.call_args.kwargs.get("single_dedupe") is False
            assert pw_ms["f1"] == 1.0
        finally:
            con_ms.close()


def test_cluster_zero_truth_not_placeholder_and_link_only_cardinality() -> None:
    """Verify cluster=0 is preserved as a valid entity ID and link_only truth cardinality counts cross-source pairs only."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE gt_zero (unique_id INT, cluster INT); "
            "INSERT INTO gt_zero VALUES (0, 0), (1, 0), (2, 0), (3, 0), (4, 1), (5, 1); "
            "CREATE TABLE cl_zero AS SELECT CAST(cluster AS VARCHAR) AS cluster_id, unique_id FROM gt_zero; "
            "CREATE TABLE sc_zero AS SELECT a.unique_id AS unique_id_l, b.unique_id AS unique_id_r, 10.0::DOUBLE AS match_weight "
            "FROM gt_zero a JOIN gt_zero b ON a.unique_id < b.unique_id AND a.cluster = b.cluster;"
        )
        assert runner.verify_truth_cluster_cardinality(con, "gt_zero", "cluster") == 7
        b3 = runner.compute_bcubed_metrics(con, "cl_zero", "gt_zero", "cluster")
        pw = runner.compute_pairwise_truth_metrics(con, "sc_zero", "gt_zero", "cluster", threshold_weight=0.0)
        assert (b3["b3_precision"], b3["b3_recall"], b3["b3_f1"]) == (1.0, 1.0, 1.0)
        assert (pw["precision"], pw["recall"], pw["f1"], pw["pr_auc"]) == (1.0, 1.0, 1.0, 1.0)

        con.execute(
            "CREATE TABLE lo_truth AS "
            "SELECT 'src_A' AS source_dataset, (c * 1000 + i)::VARCHAR AS unique_id, c AS cluster FROM range(100) t1(c), range(350) t2(i) "
            "UNION ALL SELECT 'norm_B', ('b_' || c::VARCHAR), c FROM range(100) t3(c); "
            "CREATE TABLE lo_single AS SELECT i::VARCHAR AS unique_id, 0 AS cluster FROM range(500) t(i); "
            "CREATE TABLE lo_sc (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO lo_sc VALUES ('A', '0', 'B', 'b_0', 8.0);"
        )
        with pytest.raises(ValueError, match="TRUTH_CLUSTER_EXPLOSION"):
            runner.verify_truth_cluster_cardinality(con, "lo_truth", "cluster", max_pairs=1_000_000)
        assert (
            runner.verify_truth_cluster_cardinality(
                con, "lo_truth", "cluster", max_pairs=1_000_000, link_type="link_only"
            )
            == 35_000
        )
        assert (
            runner.verify_truth_cluster_cardinality(con, "lo_single", "cluster", max_pairs=10, link_type="link_only")
            == 0
        )
        recs = runner.compute_pairwise_truth_space(con, "lo_sc", "lo_truth", "cluster", link_type="link_only")
        assert recs[0]["p"] == 35_000
    finally:
        con.close()


def test_bcubed_left_join_omitted_singletons_dedupe_scoping_and_native_colon_pks() -> None:
    """Verify compute_bcubed_metrics handles omitted truth singletons, multi-source dedupe_only truth scoping, and native <src>: PKs."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE tr_omit (unique_id INT, cluster VARCHAR); "
            "INSERT INTO tr_omit VALUES (1, 'e1'), (2, 'e1'), (3, 'e2'), (4, 'e2'); "
            "CREATE TABLE cl_omit (unique_id INT, cluster_id VARCHAR); "
            "INSERT INTO cl_omit VALUES (1, 'c1'), (2, 'c1'); "
            "CREATE TABLE tr_ms_ded (source_dataset VARCHAR, unique_id VARCHAR, cluster VARCHAR); "
            "INSERT INTO tr_ms_ded VALUES ('src_a', '1', 'e1'), ('src_b', '10', 'e1'); "
            "CREATE TABLE cl_ms_ded (unique_id VARCHAR, cluster_id VARCHAR); "
            "INSERT INTO cl_ms_ded VALUES ('a:1', 'c1'), ('b:10', 'c2'); "
            "CREATE TABLE tr_nat (source_dataset VARCHAR, unique_id VARCHAR, cluster VARCHAR); "
            "INSERT INTO tr_nat VALUES ('acct', 'acct:10', 'e1'), ('acct', '10', 'e2'), ('other', '1', 'e1'); "
            "CREATE TABLE cl_nat_pfx (unique_id VARCHAR, cluster_id VARCHAR); "
            "INSERT INTO cl_nat_pfx VALUES ('acct:acct:10', 'c1'), ('other:1', 'c1'), ('acct:10', 'c2'); "
            "CREATE TABLE cl_nat_sd (source_dataset VARCHAR, unique_id VARCHAR, cluster_id VARCHAR); "
            "INSERT INTO cl_nat_sd VALUES ('acct', 'acct:10', 'c1'), ('other', '1', 'c1'), ('acct', '10', 'c2'); "
            "CREATE TABLE cl_nat_sd_omit (source_dataset VARCHAR, unique_id VARCHAR, cluster_id VARCHAR); "
            "INSERT INTO cl_nat_sd_omit VALUES ('acct', 'acct:10', 'c1'), ('other', '1', 'c1'); "
            "CREATE TABLE sc_nat (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO sc_nat VALUES ('acct', 'acct:10', 'other', '1', 8.0);"
        )
        bm_omit = runner.compute_bcubed_metrics(con, "cl_omit", "tr_omit", "cluster")
        assert bm_omit["b3_precision"] == 1.0
        assert bm_omit["b3_recall"] == pytest.approx(0.75)
        assert bm_omit["b3_f1"] == pytest.approx(6.0 / 7.0, abs=1e-5)

        ded_ms_cfg = {"link_mode": "dedupe_only", "sources": [{"name": "a"}, {"name": "b"}]}
        bm_ded = runner.compute_bcubed_metrics(con, "cl_ms_ded", "tr_ms_ded", "cluster", cfg=ded_ms_cfg)
        assert (bm_ded["b3_precision"], bm_ded["b3_recall"], bm_ded["b3_f1"]) == (1.0, 1.0, 1.0)

        for cl_tbl in ("cl_nat_pfx", "cl_nat_sd", "cl_nat_sd_omit"):
            bm_nat = runner.compute_bcubed_metrics(con, cl_tbl, "tr_nat", "cluster")
            assert (bm_nat["b3_precision"], bm_nat["b3_recall"], bm_nat["b3_f1"]) == (1.0, 1.0, 1.0)
        pw_nat = runner.compute_pairwise_truth_metrics(
            con, "sc_nat", "tr_nat", "cluster", threshold_weight=0.0, link_type="link_and_dedupe"
        )
        assert (pw_nat["precision"], pw_nat["recall"], pw_nat["f1"]) == (1.0, 1.0, 1.0)
    finally:
        con.close()


def test_bcubed_struct_keys_null_cluster_namespace_and_invalid_uids() -> None:
    """Verify collision-safe struct_pack keys, NULL cluster_id singletons, truth-side UID namespace, and BCUBED_INVALID_UIDS errors."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE c_tsent (unique_id VARCHAR, cluster_id VARCHAR); INSERT INTO c_tsent VALUES ('1','pred'),('2','pred'); "
            "CREATE TABLE t_tsent (unique_id VARCHAR, cluster VARCHAR); INSERT INTO t_tsent VALUES ('1','__singleton_truth__2'),('2',NULL); "
            "CREATE TABLE c_psent (unique_id VARCHAR, cluster_id VARCHAR); INSERT INTO c_psent VALUES ('1','__singleton_pred__2'); "
            "CREATE TABLE t_psent (unique_id VARCHAR, cluster VARCHAR); INSERT INTO t_psent VALUES ('1','e1'),('2','e1'); "
            "CREATE TABLE c_nullc (unique_id VARCHAR, cluster_id VARCHAR); INSERT INTO c_nullc VALUES ('1',NULL),('2',NULL); "
            "CREATE TABLE c_ns (source_dataset VARCHAR, unique_id VARCHAR, cluster_id VARCHAR); INSERT INTO c_ns VALUES ('a','1','pred'); "
            "CREATE TABLE t_ns (unique_id VARCHAR, cluster VARCHAR); INSERT INTO t_ns VALUES ('1',NULL),('a:1',NULL);"
        )
        assert runner.compute_bcubed_metrics(con, "c_tsent", "t_tsent") == {
            "b3_precision": 0.5,
            "b3_recall": 1.0,
            "b3_f1": 0.666667,
        }
        assert runner.compute_bcubed_metrics(con, "c_psent", "t_psent") == {
            "b3_precision": 1.0,
            "b3_recall": 0.5,
            "b3_f1": 0.666667,
        }
        assert runner.compute_bcubed_metrics(con, "c_nullc", "t_psent") == {
            "b3_precision": 1.0,
            "b3_recall": 0.5,
            "b3_f1": 0.666667,
        }
        assert runner.compute_bcubed_metrics(con, "c_ns", "t_ns") == {
            "b3_precision": 1.0,
            "b3_recall": 1.0,
            "b3_f1": 1.0,
        }

        con.execute(
            "CREATE TABLE c_dup (unique_id VARCHAR, cluster_id VARCHAR); INSERT INTO c_dup VALUES ('1','p1'),('1','p2');"
        )
        with pytest.raises(ValueError, match="BCUBED_INVALID_UIDS"):
            runner.compute_bcubed_metrics(con, "c_dup", "t_psent")

        con.execute(
            "CREATE TABLE t_dup (unique_id VARCHAR, cluster VARCHAR); INSERT INTO t_dup VALUES ('1','e1'),('1','e1'),('2','e1');"
        )
        with pytest.raises(ValueError, match="BCUBED_INVALID_UIDS"):
            runner.compute_bcubed_metrics(con, "c_psent", "t_dup")

        con.execute(
            "CREATE TABLE t_nullu (unique_id VARCHAR, cluster VARCHAR); INSERT INTO t_nullu VALUES ('1','e1'),(NULL,'e2');"
        )
        with pytest.raises(ValueError, match="BCUBED_INVALID_UIDS"):
            runner.compute_bcubed_metrics(con, "c_psent", "t_nullu")

        con.execute(
            "CREATE TABLE c_unmatched_bad (unique_id VARCHAR, cluster_id VARCHAR); INSERT INTO c_unmatched_bad VALUES ('1','p1'),(NULL,'p2');"
        )
        with pytest.raises(ValueError, match="BCUBED_INVALID_UIDS"):
            runner.compute_bcubed_metrics(con, "c_unmatched_bad", "t_psent")

        con.execute(
            "CREATE TABLE c_unmatched_dup (unique_id VARCHAR, cluster_id VARCHAR); INSERT INTO c_unmatched_dup VALUES ('1','p1'),('999','p2'),('999','p3');"
        )
        with pytest.raises(ValueError, match="BCUBED_INVALID_UIDS"):
            runner.compute_bcubed_metrics(con, "c_unmatched_dup", "t_psent")
    finally:
        con.close()


def test_negative_weight_graph_metrics_outputs_hairball_density_and_detail_dedup(tmp_path: Path) -> None:
    """Verify negative-weight compute_splink_graph_metrics, hairball SQL density/weights in list_clusters/export, and get_cluster_detail edge dedup."""
    import pyarrow.parquet as pq

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE neg_cl (cluster_id VARCHAR, unique_id INT); INSERT INTO neg_cl VALUES ('c1', 1), ('c1', 2), ('c1', 3); "
            "CREATE TABLE neg_ed (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); INSERT INTO neg_ed VALUES (1, 2, -1.5), (2, 3, -1.5);"
        )
        _cent, bridges, dens = splink_cluster.compute_splink_graph_metrics(con, "neg_cl", "neg_ed")
        assert set(bridges) == {(1, 2), (2, 3)}
        assert dens["c1"] == pytest.approx(2.0 / 3.0, abs=1e-4)
    finally:
        con.close()

    with ProjectStore(tmp_path / "out_hb_dedup") as st:
        st.initialize_layout("OutHbDedup")
        with st.uow() as s:
            s.add(
                ModelVersion(
                    version="v1",
                    kind="em",
                    applied=True,
                    threshold_weight=0.0,
                    settings_json={"link_type": "dedupe_only"},
                )
            )
        pcon = st.get_duckdb_connection()
        pcon.execute(
            "CREATE TABLE clusters_v1 AS "
            "SELECT 'hb_star' AS cluster_id, i::INT AS unique_id FROM range(1, 502) t(i) "
            "UNION ALL SELECT 'hb_dense', (1000 + i)::INT FROM range(1, 106) d(i) "
            "UNION ALL SELECT 'c_dup', (2000 + i)::INT FROM range(1, 4) u(i); "
            "CREATE VIEW clusters AS SELECT * FROM clusters_v1; "
            "CREATE TABLE scored_v1 AS "
            "SELECT 1::INT AS unique_id_l, i::INT AS unique_id_r, '0' AS match_key, 7.5::DOUBLE AS match_weight FROM range(2, 502) t(i) "
            "UNION ALL SELECT (1000 + a.i)::INT, (1000 + b.i)::INT, '0', 5.0::DOUBLE FROM range(1, 106) a(i) JOIN range(1, 106) b(i) ON a.i < b.i "
            "UNION ALL SELECT * FROM (VALUES (2001, 2002, '0', 4.0::DOUBLE), (2001, 2002, '1', 8.0::DOUBLE), (2002, 2001, '2', 8.0::DOUBLE), (2002, 2003, '0', 6.0::DOUBLE));"
        )
        by_cid = {c.cluster_id: c for c in list_clusters(limit=100, model_version="v1", store=st)}
        assert by_cid["hb_star"].is_oversized_hairball is True
        assert by_cid["hb_star"].density == pytest.approx(2.0 / 501.0, abs=1e-6)
        assert (by_cid["hb_star"].min_weight, by_cid["hb_star"].max_weight, by_cid["hb_star"].mean_weight) == (
            7.5,
            7.5,
            7.5,
        )
        assert by_cid["hb_dense"].is_oversized_hairball is True
        assert by_cid["hb_dense"].density == pytest.approx(1.0)
        assert (by_cid["c_dup"].min_weight, by_cid["c_dup"].max_weight, by_cid["c_dup"].mean_weight) == (6.0, 8.0, 7.0)

        det = get_cluster_detail(cluster_id="c_dup", model_version="v1", store=st)
        assert det.total_edges == 2
        assert len(det.edges) == 2
        assert (det.min_weight, det.max_weight, det.mean_weight) == (6.0, 8.0, 7.0)

        with st.uow() as s:
            s.add(Job(id="j_hb_exp", kind="export", status="running"))
        exp_ctx = JobContext(
            "j_hb_exp",
            "export",
            {
                "export_type": "clusters",
                "format": "parquet",
                "model_version": "v1",
                "destination_path": str(tmp_path / "hb_export.parquet"),
            },
            st,
            threading.Event(),
        )
        exp_pq = execute_clusters_export_job(exp_ctx)
        exp_rows = [r for r in pq.read_table(exp_pq).to_pylist() if r["cluster_id"] == "hb_star"]
        assert len(exp_rows) == 501
        assert exp_rows[0]["mean_weight"] == 7.5


def test_splink_graph_metrics_chunked_fetchmany_and_singleton_exclusion(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify compute_splink_graph_metrics streams via fetchmany without fetchall and excludes n_nodes<=1 singletons."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE cl_chunk AS "
            "SELECT 'c_' || g::VARCHAR AS cluster_id, (g * 10 + k)::BIGINT AS unique_id FROM range(1, 6) g(g), range(1, 4) k(k) "
            "UNION ALL SELECT 's_' || s::VARCHAR, (1000 + s)::BIGINT FROM range(1, 51) s(s); "
            "CREATE TABLE ed_chunk AS "
            "SELECT (g * 10 + 1)::BIGINT AS unique_id_l, (g * 10 + 2)::BIGINT AS unique_id_r, 5.0::DOUBLE AS match_weight FROM range(1, 6) g(g) "
            "UNION ALL SELECT (g * 10 + 2)::BIGINT, (g * 10 + 3)::BIGINT, 5.0::DOUBLE FROM range(1, 6) g(g) "
            "UNION ALL SELECT 11::BIGINT, 1001::BIGINT, 5.0::DOUBLE;"
        )
        fetchmany_calls = 0

        class _NoFetchallCursor:
            def __init__(self, inner: Any) -> None:
                self._inner = inner

            def fetchmany(self, size: int = 1) -> list[tuple[Any, ...]]:
                nonlocal fetchmany_calls
                fetchmany_calls += 1
                return list(self._inner.fetchmany(size))

            def fetchall(self) -> list[tuple[Any, ...]]:
                raise AssertionError("_read_splink_gm_outputs must not call fetchall()")

        class _GuardedCon:
            def __init__(self, inner: duckdb.DuckDBPyConnection) -> None:
                self._raw = inner

            def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
                res = self._raw.execute(sql, *args, **kwargs)
                return _NoFetchallCursor(res) if "__splink__" in sql else res

            def __getattr__(self, name: str) -> Any:
                return getattr(self._raw, name)

        monkeypatch.setattr(splink_cluster, "_GM_FETCH_CHUNK_SIZE", 2)
        guarded: Any = _GuardedCon(con)
        cent, bridges, dens = splink_cluster.compute_splink_graph_metrics(guarded, "cl_chunk", "ed_chunk")

        assert fetchmany_calls >= 15
        assert set(dens) == {f"c_{g}" for g in range(1, 6)}
        assert all(dens[f"c_{g}"] == pytest.approx(2.0 / 3.0, abs=1e-4) for g in range(1, 6))
        assert len(cent) == 15
        assert all(1000 + s not in cent for s in range(1, 51))
        assert len(bridges) == 10

        cent_nodens, bridges_nodens, dens_empty = splink_cluster.compute_splink_graph_metrics(
            guarded, "cl_chunk", "ed_chunk", include_cluster_density=False
        )
        assert dens_empty == {}
        assert len(cent_nodens) == 15
        assert bridges_nodens == bridges

        con.execute(
            "CREATE TABLE cl_sng_only AS SELECT 's_' || s::VARCHAR AS cluster_id, s::BIGINT AS unique_id FROM range(1, 11) s(s);"
        )
        assert splink_cluster.compute_splink_graph_metrics(con, "cl_sng_only", "ed_chunk") == ({}, [], {})
        assert [
            r[0] for r in con.execute("SHOW TABLES").fetchall() if str(r[0]).startswith(("_fused_gm_", "__splink__"))
        ] == []

        assert not hasattr(splink_cluster, "_filter_singleton_clusters")
        assert not hasattr(splink_cluster, "_filter_hairball_subtables")
    finally:
        con.close()


def _spy_igraph_batches(monkeypatch: pytest.MonkeyPatch, con: duckdb.DuckDBPyConnection) -> list[tuple[set[str], int]]:
    from fused_engine.splink_layer.predict import create_splink_linker as orig_create

    batches: list[tuple[set[str], int]] = []

    def _wrapped_create(*args: Any, **kwargs: Any) -> Any:
        lnk: Any = orig_create(*args, **kwargs)
        orig_gm = lnk.clustering.compute_graph_metrics

        def _wrapped_gm(dp: Any, dc: Any, **gkw: Any) -> Any:
            cids = {str(r[0]) for r in con.execute(f'SELECT DISTINCT cluster_id FROM "{dc.physical_name}"').fetchall()}
            ec_row = con.execute(f'SELECT COUNT(*) FROM "{dp.physical_name}"').fetchone()
            batches.append((cids, int(ec_row[0]) if ec_row else 0))
            return orig_gm(dp, dc, **gkw)

        monkeypatch.setattr(lnk.clustering, "compute_graph_metrics", _wrapped_gm)
        return lnk

    monkeypatch.setattr(splink_cluster, "create_splink_linker", _wrapped_create)
    return batches


def test_graph_metrics_skips_complete_cliques_and_preserves_exact_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify complete cliques (N >= 3, E == N*(N-1)/2) bypass igraph while preserving exact density, centrality, and bridges."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE cl_mix AS "
            "SELECT 'k3' AS cluster_id, i::BIGINT AS unique_id FROM range(1, 4) t(i) "
            "UNION ALL SELECT 'k5', (10 + i)::BIGINT FROM range(1, 6) t(i) "
            "UNION ALL SELECT 'chain4', (100 + i)::BIGINT FROM range(1, 5) t(i) "
            "UNION ALL SELECT 'pair2', (200 + i)::BIGINT FROM range(1, 3) t(i); "
            "CREATE TABLE ed_mix AS "
            "SELECT a.i::BIGINT AS unique_id_l, b.i::BIGINT AS unique_id_r, 5.0::DOUBLE AS match_weight FROM range(1, 4) a(i) JOIN range(1, 4) b(i) ON a.i < b.i "
            "UNION ALL SELECT (10 + a.i)::BIGINT, (10 + b.i)::BIGINT, 5.0::DOUBLE FROM range(1, 6) a(i) JOIN range(1, 6) b(i) ON a.i < b.i "
            "UNION ALL SELECT (100 + i)::BIGINT, (101 + i)::BIGINT, 5.0::DOUBLE FROM range(1, 4) t(i) "
            "UNION ALL SELECT 201::BIGINT, 202::BIGINT, 5.0::DOUBLE; "
            "CREATE TABLE cl_only_cq AS SELECT cluster_id, unique_id FROM cl_mix WHERE cluster_id IN ('k3', 'k5'); "
            "CREATE TABLE ed_only_cq AS SELECT unique_id_l, unique_id_r, match_weight FROM ed_mix WHERE unique_id_l < 100;"
        )
        batches = _spy_igraph_batches(monkeypatch, con)
        cent, bridges, dens = splink_cluster.compute_splink_graph_metrics(con, "cl_mix", "ed_mix")
        seen_cids = {cid for cset, _ in batches for cid in cset}
        assert seen_cids == {"chain4", "pair2"}
        assert dens["k3"] == 1.0
        assert dens["k5"] == 1.0
        assert dens["pair2"] == 1.0
        assert dens["chain4"] == pytest.approx(0.5, abs=1e-4)
        assert all(cent[uid] == 1.0 for uid in (1, 2, 3, 11, 12, 13, 14, 15, 201, 202))
        assert set(bridges) == {(101, 102), (102, 103), (103, 104), (201, 202)}

        batches.clear()
        cq_cent, cq_br, cq_dens = splink_cluster.compute_splink_graph_metrics(con, "cl_only_cq", "ed_only_cq")
        assert batches == []
        assert cq_br == []
        assert cq_dens == {"k3": 1.0, "k5": 1.0}
        assert all(cq_cent[uid] == 1.0 for uid in (1, 2, 3, 11, 12, 13, 14, 15))

        batches.clear()
        gm = runner.compute_cluster_graph_metrics(con, "cl_mix", scored_table="ed_mix", threshold_match_weight=0.0)
        assert {cid for cset, _ in batches for cid in cset} == {"chain4", "pair2"}
        assert all(gm.node_centrality[uid] == 1.0 for uid in (1, 2, 3, 11, 12, 13, 14, 15, 201, 202))
        assert set(gm.bridge_edges) == {(101, 102), (102, 103), (103, 104), (201, 202)}
        assert gm.density_summary["min_density"] == pytest.approx(0.5, abs=1e-4)
        assert gm.density_summary["max_density"] == 1.0
    finally:
        con.close()


def test_graph_metrics_caps_non_clique_candidates_and_batches_igraph(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify non-clique >cap ranking to top-K and <=batch_limit igraph batching while keeping hairball gate intact."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE cl_cap AS "
            "SELECT 'hb' AS cluster_id, i::BIGINT AS unique_id FROM range(1, 506) t(i) "
            "UNION ALL SELECT 'cq_' || g::VARCHAR, (10000 + g * 10 + k)::BIGINT FROM range(1, 4) g(g), range(1, 5) k(k) "
            "UNION ALL SELECT 'hi_' || g::VARCHAR, (20000 + g * 100 + k)::BIGINT FROM range(1, 4) g(g), range(1, 23) k(k) "
            "UNION ALL SELECT 'lo_' || g::VARCHAR, (30000 + g * 10 + k)::BIGINT FROM range(1, 11) g(g), range(1, 5) k(k); "
            "CREATE TABLE ed_cap AS "
            "SELECT i::BIGINT AS unique_id_l, (i + 1)::BIGINT AS unique_id_r, 5.0::DOUBLE AS match_weight FROM range(1, 505) t(i) "
            "UNION ALL SELECT (10000 + g * 10 + a.k)::BIGINT, (10000 + g * 10 + b.k)::BIGINT, 5.0::DOUBLE FROM range(1, 4) g(g), range(1, 5) a(k) JOIN range(1, 5) b(k) ON a.k < b.k "
            "UNION ALL SELECT (20000 + g * 100 + k)::BIGINT, (20000 + g * 100 + k + 1)::BIGINT, 5.0::DOUBLE FROM range(1, 4) g(g), range(1, 22) k(k) "
            "UNION ALL SELECT (30000 + g * 10 + k)::BIGINT, (30000 + g * 10 + k + 1)::BIGINT, 5.0::DOUBLE FROM range(1, 11) g(g), range(1, 4) k(k); "
            "CREATE TABLE cl_batch AS SELECT 'ch_' || g::VARCHAR AS cluster_id, (g * 10 + k)::BIGINT AS unique_id FROM range(1, 7) g(g), range(1, 6) k(k); "
            "CREATE TABLE ed_batch AS SELECT (g * 10 + k)::BIGINT AS unique_id_l, (g * 10 + k + 1)::BIGINT AS unique_id_r, 5.0::DOUBLE AS match_weight FROM range(1, 7) g(g), range(1, 5) k(k);"
        )
        monkeypatch.setattr(splink_cluster, "GM_MAX_NON_CLIQUE_EDGES", 30)
        monkeypatch.setattr(splink_cluster, "GM_TOP_CANDIDATE_CLUSTERS", 5)
        monkeypatch.setattr(splink_cluster, "GM_BATCH_EDGE_LIMIT", 10)

        batches = _spy_igraph_batches(monkeypatch, con)
        _cent, bridges, dens = splink_cluster.compute_splink_graph_metrics(
            con, "cl_cap", "ed_cap", hairball_node_cutoff=500
        )
        seen = {cid for cset, _ in batches for cid in cset}
        assert len(seen) == 5
        assert {"hi_1", "hi_2", "hi_3"} <= seen
        assert "hb" not in seen
        assert seen.isdisjoint({"cq_1", "cq_2", "cq_3"})
        assert "hb" in dens
        assert all(f"cq_{g}" in dens and dens[f"cq_{g}"] == 1.0 for g in range(1, 4))
        assert all(f"lo_{g}" in dens for g in range(1, 11))
        assert len(bridges) >= 63

        batches.clear()
        gm = runner.compute_cluster_graph_metrics(
            con, "cl_cap", scored_table="ed_cap", threshold_match_weight=0.0, hairball_node_cutoff=500
        )
        seen_gm = {cid for cset, _ in batches for cid in cset}
        assert len(seen_gm) == 5
        assert {"hi_1", "hi_2", "hi_3"} <= seen_gm
        assert "hb" not in seen_gm
        hb_items = [c for c in gm.suspicious_clusters if c["cluster_id"] == "hb"]
        assert len(hb_items) == 1
        assert hb_items[0]["is_oversized_hairball"] is True
        assert all(not c["is_oversized_hairball"] for c in gm.suspicious_clusters if c["cluster_id"] != "hb")

        batches.clear()
        monkeypatch.setattr(splink_cluster, "_GM_FETCH_CHUNK_SIZE", 2)
        _bc, b_bridges, b_dens = splink_cluster.compute_splink_graph_metrics(con, "cl_batch", "ed_batch")
        assert len(batches) == 3
        assert all(ec <= 10 for _, ec in batches)
        assert len(b_bridges) == 24
        assert len(b_dens) == 6
        assert [
            r[0] for r in con.execute("SHOW TABLES").fetchall() if str(r[0]).startswith(("_fused_gm_", "__splink__"))
        ] == []
    finally:
        con.close()


def test_sbl_mixed_case_prefixes_and_single_source_dedupe_colon_guard() -> None:
    """Verify I5b: SBL lowercases source prefixes consistently and skips colon splitting in single-source dedupe_only mode."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE n_case (unique_id VARCHAR); INSERT INTO n_case VALUES ('A:1'), ('a:2'), ('B:1'); "
            "CREATE TABLE e_case (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO e_case VALUES ('A:1', 'a:2', 9.0), ('A:1', 'B:1', 5.0);"
        )
        splink_cluster.cluster_single_best_links_standalone(con, "n_case", "e_case", "o_case")
        cm = dict(con.execute("SELECT unique_id, cluster_id FROM o_case").fetchall())
        assert cm["A:1"] == cm["B:1"]
        assert cm["a:2"] != cm["A:1"]

        con.execute(
            "CREATE TABLE n_ded (unique_id VARCHAR); INSERT INTO n_ded VALUES ('ns1:1'), ('ns1:2'), ('ns2:1'); "
            "CREATE TABLE e_ded (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO e_ded VALUES ('ns1:1', 'ns1:2', 9.0), ('ns1:1', 'ns2:1', 5.0);"
        )
        splink_cluster.cluster_single_best_links_standalone(con, "n_ded", "e_ded", "o_ded", link_type="dedupe_only")
        dm = dict(con.execute("SELECT unique_id, cluster_id FROM o_ded").fetchall())
        assert dm["ns1:1"] == dm["ns1:2"]
        assert dm["ns2:1"] != dm["ns1:1"]
    finally:
        con.close()


def _naive_bcubed(truth: Sequence[str | None], pred: Sequence[str | None]) -> dict[str, float]:
    n = len(truth)
    if n == 0:
        return {"b3_precision": 0.0, "b3_recall": 0.0, "b3_f1": 0.0}
    t_eff = [f"t:{v}" if v is not None else f"t_s:{i}" for i, v in enumerate(truth)]
    p_eff = [f"p:{v}" if v is not None else f"p_s:{i}" for i, v in enumerate(pred)]
    prec = (
        sum(
            sum(1 for j in range(n) if p_eff[j] == p_eff[i] and t_eff[j] == t_eff[i])
            / sum(1 for j in range(n) if p_eff[j] == p_eff[i])
            for i in range(n)
        )
        / n
    )
    rec = (
        sum(
            sum(1 for j in range(n) if t_eff[j] == t_eff[i] and p_eff[j] == p_eff[i])
            / sum(1 for j in range(n) if t_eff[j] == t_eff[i])
            for i in range(n)
        )
        / n
    )
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return {"b3_precision": round(prec, 6), "b3_recall": round(rec, 6), "b3_f1": round(f1, 6)}


def _run_bcubed_lists(
    con: duckdb.DuckDBPyConnection, truth: Sequence[str | None], pred: Sequence[str | None]
) -> dict[str, float]:
    con.execute(
        "CREATE OR REPLACE TABLE _b3_t (unique_id VARCHAR, cluster VARCHAR); CREATE OR REPLACE TABLE _b3_p (unique_id VARCHAR, cluster_id VARCHAR);"
    )
    if truth:
        con.executemany("INSERT INTO _b3_t VALUES (?, ?)", [(f"u{i}", v) for i, v in enumerate(truth)])
    pred_rows = [(f"u{i}", v) for i, v in enumerate(pred) if v is not None]
    if pred_rows:
        con.executemany("INSERT INTO _b3_p VALUES (?, ?)", pred_rows)
    return runner.compute_bcubed_metrics(con, "_b3_p", "_b3_t", "cluster")


@hyp_settings(max_examples=capped_examples(50), deadline=None)
@given(
    pairs=st.lists(
        st.tuples(
            st.one_of(st.none(), st.sampled_from(["t0", "t1", "t2", "t3", "t4"])),
            st.one_of(st.none(), st.sampled_from(["p0", "p1", "p2", "p3", "p4"])),
        ),
        min_size=1,
        max_size=18,
    )
)
def test_hypothesis_bcubed_matches_naive_o_n2_reference(pairs: list[tuple[str | None, str | None]]) -> None:
    """Phase 2 Oracle: compute_bcubed_metrics matches the O(N^2) Python reference identically across arbitrary partitions and NULL singletons."""
    truth = [t for t, _ in pairs]
    pred = [p for _, p in pairs]
    con = duckdb.connect(":memory:")
    try:
        got = _run_bcubed_lists(con, truth, pred)
        exp = _naive_bcubed(truth, pred)
        assert got == exp
        assert 0.0 <= got["b3_precision"] <= 1.0
        assert 0.0 <= got["b3_recall"] <= 1.0
        assert 0.0 <= got["b3_f1"] <= 1.0
        assert _run_bcubed_lists(con, truth, truth) == {"b3_precision": 1.0, "b3_recall": 1.0, "b3_f1": 1.0}
    finally:
        con.close()


@hyp_settings(max_examples=capped_examples(30), deadline=None)
@given(k_big=st.integers(min_value=4, max_value=8), k_other=st.integers(min_value=2, max_value=5))
def test_hypothesis_bcubed_amigo_2009_axioms(k_big: int, k_other: int) -> None:
    """Phase 2 Oracle: compute_bcubed_metrics satisfies Amigo et al. (2009) Homogeneity, Completeness, Rag Bag, and Size-vs-Quantity axioms."""
    con = duckdb.connect(":memory:")
    try:
        # 1. Homogeneity: mixing another truth class into a pure cluster strictly lowers precision (and F1)
        truth_hom = ["A"] * k_big + ["B"] * k_other
        pure = ["c1"] * k_big + ["c2"] * k_other
        impure = ["c1"] * (k_big + 1) + ["c2"] * (k_other - 1)
        m_pure, m_impure = _run_bcubed_lists(con, truth_hom, pure), _run_bcubed_lists(con, truth_hom, impure)
        assert m_impure["b3_precision"] < m_pure["b3_precision"]
        assert m_impure["b3_f1"] < m_pure["b3_f1"]

        # 2. Completeness: splitting a truth class across two predicted clusters strictly lowers recall (and F1)
        split = ["c1a"] * (k_big // 2) + ["c1b"] * (k_big - k_big // 2) + ["c2"] * k_other
        m_split = _run_bcubed_lists(con, truth_hom, split)
        assert m_split["b3_precision"] == pytest.approx(1.0)
        assert m_split["b3_recall"] < m_pure["b3_recall"]
        assert m_split["b3_f1"] < m_pure["b3_f1"]

        # 3. Rag Bag: placing 1 noise item into a diverse rag-bag cluster beats placing it into a pure cluster
        truth_rb = ["A"] * k_big + [f"N{i}" for i in range(k_other)] + ["X"]
        into_rag = ["pure"] * k_big + ["rag"] * (k_other + 1)
        into_pure = ["pure"] * k_big + ["rag"] * k_other + ["pure"]
        assert (
            _run_bcubed_lists(con, truth_rb, into_rag)["b3_f1"] > _run_bcubed_lists(con, truth_rb, into_pure)["b3_f1"]
        )

        # 4. Size vs Quantity: one split on a big cluster hurts strictly less than splitting two small pairs
        truth_svq = ["BIG"] * k_big + ["S1", "S1", "S2", "S2"]
        split_big = ["b1"] * (k_big - 1) + ["b2", "s1", "s1", "s2", "s2"]
        split_smalls = ["b1"] * k_big + ["s1a", "s1b", "s2a", "s2b"]
        assert (
            _run_bcubed_lists(con, truth_svq, split_big)["b3_f1"]
            > _run_bcubed_lists(con, truth_svq, split_smalls)["b3_f1"]
        )
    finally:
        con.close()


def test_metrics_graph_ktruss_seed_default_kwonly_and_cfg_forwarding(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _compute_ktruss_and_maxst_by_cluster enforces default seed=42, keyword-only seed, and cfg forwarding."""
    from fused_engine.cluster.metrics import graph as metrics_graph

    seen_seeds: list[int] = []

    def _spy_topo(n_nodes: int, edges: Any, *, seed: int = 42) -> tuple[bool, float]:
        seen_seeds.append(seed)
        return (False, 1.0)

    monkeypatch.setattr(metrics_graph, "compute_cluster_topology_diagnostics", _spy_topo)
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE cl_seed (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO cl_seed VALUES ('c1', 'u1'), ('c1', 'u2'); "
            "CREATE TABLE ed_seed (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
            "INSERT INTO ed_seed VALUES ('u1', 'u2', 5.0, 0.95); "
            "CREATE TEMP TABLE _fused_multi_stats (cluster_id VARCHAR, cluster_size BIGINT, n_edges BIGINT, density DOUBLE); "
            "INSERT INTO _fused_multi_stats VALUES ('c1', 2, 1, 1.0); "
            "CREATE TEMP TABLE _fused_active_edges AS SELECT 'c1' AS cluster_id, unique_id_l, unique_id_r, match_probability FROM ed_seed;"
        )
        metrics_graph._compute_ktruss_and_maxst_by_cluster(con)
        metrics_graph._compute_ktruss_and_maxst_by_cluster(con, seed=17)
        runner.compute_cluster_graph_metrics(
            con, "cl_seed", scored_table="ed_seed", threshold_match_weight=0.0, cfg={"seed": 99}
        )
        assert seen_seeds == [42, 17, 99]
    finally:
        con.close()


def test_graph_metrics_kwonly_and_resolve_edge_source_is_table(monkeypatch: pytest.MonkeyPatch) -> None:
    """Enforce kwonly guards on graph metrics helpers and is_table=True for scored_pairs fallback."""
    from fused_engine.cluster.metrics import graph as metrics_graph

    con = duckdb.connect(":memory:")
    try:
        with pytest.raises(TypeError):
            metrics_graph._format_suspicious_item("c", 3, 0.5, False, [], 500, None, True)  # type: ignore[call-arg]
        with pytest.raises(TypeError):
            metrics_graph._compute_ktruss_and_maxst_by_cluster(con, 42)  # type: ignore[call-arg]
        with pytest.raises(TypeError):
            metrics_graph._prepare_gm_candidates(con, "c", "unique_id", 2, 500, True)  # type: ignore[call-arg]

        con.execute("CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE)")
        seen_flags: list[bool] = []
        orig_proj = sqlutil.project_select_sql

        def _spy_proj(c: Any, table: str, *, is_table: bool = True, alias: str = "") -> str:
            seen_flags.append(is_table)
            return orig_proj(c, table, is_table=is_table, alias=alias)

        monkeypatch.setattr(sqlutil, "project_select_sql", _spy_proj)
        sql, paths = metrics_graph._resolve_edge_source(con)
        assert sql is not None
        assert paths == []
        assert seen_flags == [True]
    finally:
        con.close()


def test_graph_metrics_ktruss_edge_cap_and_zero_edge_cluster(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _MAX_KTRUSS_EDGES strict >, ec > 0 guard, and sz >= 4 zero-edge k-truss flag."""
    from fused_engine.cluster.metrics import graph as metrics_graph

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TEMP TABLE _fused_multi_stats (cluster_id VARCHAR, cluster_size BIGINT, n_edges BIGINT, density DOUBLE); "
            "INSERT INTO _fused_multi_stats VALUES ('c_eq', 3, 3, 1.0), ('c_gt', 4, 4, 0.6667), ('c_neg', 3, -1, 0.0); "
            "CREATE TEMP TABLE _fused_active_edges (cluster_id VARCHAR, unique_id_l VARCHAR, unique_id_r VARCHAR, match_probability DOUBLE); "
            "INSERT INTO _fused_active_edges VALUES ('c_eq','1','2',0.9),('c_eq','2','3',0.9),('c_eq','1','3',0.9);"
        )
        seen_sizes: list[int] = []

        def _spy_topo(n_nodes: int, _edges: Any, *, seed: int = 42) -> tuple[bool, float]:
            seen_sizes.append(n_nodes)
            return (False, 0.9)

        monkeypatch.setattr(metrics_graph, "_MAX_KTRUSS_EDGES", 3)
        monkeypatch.setattr(metrics_graph, "compute_cluster_topology_diagnostics", _spy_topo)
        topo = metrics_graph._compute_ktruss_and_maxst_by_cluster(con)
        assert seen_sizes == [3]
        assert topo == {"c_eq": (False, 0.9), "c_gt": (True, 0.0), "c_neg": (False, 0.0)}

        con.execute(
            "CREATE TABLE cl_5z (cluster_id VARCHAR, unique_id INT); "
            "INSERT INTO cl_5z SELECT 'c5', i::INT FROM range(1, 6) t(i); "
            "CREATE TABLE ed_5z (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); "
            "INSERT INTO ed_5z VALUES (1, 2, -5.0);"
        )
        gm = runner.compute_cluster_graph_metrics(con, "cl_5z", scored_table="ed_5z", threshold_match_weight=0.0)
        assert gm.ktruss_hairball_count == 1
        assert gm.suspicious_clusters[0]["is_ktruss_hairball"] is True
    finally:
        con.close()


def test_graph_metrics_gm_candidate_edge_caps_and_hb_edge_scaling(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _prepare_gm_candidates strict > cap, max(1, top_k), and hb_limit * 10 edge scaling."""
    from fused_engine.cluster.metrics import graph as metrics_graph

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE cl_c (cluster_id VARCHAR, unique_id INT); "
            "INSERT INTO cl_c VALUES ('a',1),('a',2),('a',3),('b',4),('b',5),('b',6); "
            "CREATE TABLE _fused_active_edges (unique_id_l INT, unique_id_r INT, match_weight DOUBLE, match_probability DOUBLE, cluster_id VARCHAR); "
            "INSERT INTO _fused_active_edges VALUES (1,2,5.0,0.9,'a'),(4,5,5.0,0.9,'b'); "
            "CREATE TEMP TABLE _fused_multi_stats (cluster_id VARCHAR, cluster_size BIGINT, n_edges BIGINT, density DOUBLE); "
            "INSERT INTO _fused_multi_stats VALUES ('a', 3, 1, 0.33), ('b', 3, 1, 0.33);"
        )
        monkeypatch.setattr(splink_cluster, "GM_MAX_NON_CLIQUE_EDGES", 2)
        monkeypatch.setattr(splink_cluster, "GM_TOP_CANDIDATE_CLUSTERS", 1)
        metrics_graph._prepare_gm_candidates(con, "cl_c", "unique_id", 2, 500, inc_cent=False)
        assert con.execute("SELECT COUNT(*) FROM _fused_gm_cands").fetchone() == (2,)

        con.execute(
            "INSERT INTO _fused_active_edges VALUES (2,3,5.0,0.9,'a'); UPDATE _fused_multi_stats SET n_edges = 2 WHERE cluster_id = 'a';"
        )
        metrics_graph._prepare_gm_candidates(con, "cl_c", "unique_id", 2, 500, inc_cent=False)
        assert con.execute("SELECT COUNT(*) FROM _fused_gm_cands").fetchone() == (1,)

        monkeypatch.setattr(splink_cluster, "GM_TOP_CANDIDATE_CLUSTERS", 0)
        metrics_graph._prepare_gm_candidates(con, "cl_c", "unique_id", 2, 500, inc_cent=False)
        assert con.execute("SELECT COUNT(*) FROM _fused_gm_cands").fetchone() == (1,)

        con.execute(
            "CREATE TABLE cl_108 AS SELECT 'c108' AS cluster_id, i::INT AS unique_id FROM range(1, 109) t(i); "
            "CREATE TABLE ed_5500 AS SELECT a.i::INT AS unique_id_l, b.i::INT AS unique_id_r, 5.0::DOUBLE AS match_weight "
            "FROM range(1, 109) a(i) JOIN range(1, 109) b(i) ON a.i < b.i LIMIT 5500;"
        )
        gm_600 = runner.compute_cluster_graph_metrics(
            con, "cl_108", scored_table="ed_5500", threshold_match_weight=0.0, hairball_node_cutoff=600
        )
        assert gm_600.node_centrality[1] > 0.0
        assert not any(c.get("is_oversized_hairball") for c in gm_600.suspicious_clusters)
    finally:
        con.close()


def test_graph_metrics_density_bounds_extra_hb_and_bridge_cleanup() -> None:
    """Verify density clamp bounds, extra k-truss append at len=99, int cid bridges, and bridge table cleanup."""
    from fused_engine.cluster.metrics import graph as metrics_graph

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TEMP TABLE _fused_multi_stats (cluster_id VARCHAR, cluster_size BIGINT, n_edges BIGINT, density DOUBLE);"
        )
        _, d_emp = metrics_graph._query_suspicious_and_density(con, [], 1, 1)
        assert d_emp == {"mean_density": 1.0, "min_density": 1.0, "max_density": 1.0}

        con.execute("INSERT INTO _fused_multi_stats VALUES ('c1', 2, 1, 1.5)")
        _, d_hi_s1 = metrics_graph._query_suspicious_and_density(con, [], 1, 2)
        _, d_hi_s0 = metrics_graph._query_suspicious_and_density(con, [], 0, 1)
        assert d_hi_s1["min_density"] == 1.0
        assert d_hi_s0["min_density"] == 1.5

        con.execute("DELETE FROM _fused_multi_stats; INSERT INTO _fused_multi_stats VALUES ('c1', 2, 1, 0.5)")
        _, d_neg_s = metrics_graph._query_suspicious_and_density(con, [], -1, 1)
        assert d_neg_s["max_density"] == 0.5

        con.execute(
            "DELETE FROM _fused_multi_stats; "
            "INSERT INTO _fused_multi_stats SELECT 'lg_' || i::VARCHAR, 21, 10, 1.0 FROM range(1, 100) t(i) "
            "UNION ALL VALUES ('ex_hb', 4, 0, 0.5);"
        )
        susp99, _ = metrics_graph._query_suspicious_and_density(con, [], 0, 100, topo_by_cid={"ex_hb": (True, 0.2)})
        assert len(susp99) == 100
        assert susp99[-1]["cluster_id"] == "ex_hb"

        con.execute(
            "CREATE TABLE cl_int_cid (cluster_id INT, source_dataset VARCHAR, unique_id INT); "
            "INSERT INTO cl_int_cid VALUES (1, 'a', 10), (1, 'a', 11), (1, 'a', 12); "
            "CREATE TABLE ed_no_src (unique_id_l INT, unique_id_r INT, match_weight DOUBLE, match_probability DOUBLE); "
            "INSERT INTO ed_no_src VALUES (10, 11, 5.0, 0.8), (11, 12, 5.0, 0.8);"
        )
        gm = runner.compute_cluster_graph_metrics(
            con, "cl_int_cid", scored_table="ed_no_src", threshold_match_weight=0.0
        )
        assert len(gm.suspicious_clusters[0]["bridge_edges"]) == 2
        assert gm.suspicious_clusters[0]["is_ktruss_hairball"] is False
        with pytest.raises(duckdb.CatalogException):
            con.execute("SELECT * FROM _fused_bridge_eps")
    finally:
        con.close()


def test_graph_metrics_defaults_validation_and_empty_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify default threshold=0.0, finite/bool guard, cutoff floor=1, empty/1-row tables, and include_cluster_density=False."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE cl_def (cluster_id VARCHAR, unique_id INT); INSERT INTO cl_def VALUES ('c1', 1), ('c1', 2), ('c1', 3); "
            "CREATE TABLE ed_def (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); "
            "INSERT INTO ed_def VALUES (1, 2, 0.5), (2, 3, -0.5); "
            "CREATE TABLE cl_empty (cluster_id VARCHAR, unique_id INT); "
            "CREATE TABLE cl_one (cluster_id VARCHAR, unique_id INT); INSERT INTO cl_one VALUES ('s1', 1);"
        )
        with pytest.raises(ValueError, match="finite"):
            runner.compute_cluster_graph_metrics(con, "cl_def", threshold_match_weight=True)
        with pytest.raises(ValueError, match="finite"):
            runner.compute_cluster_graph_metrics(con, "cl_def", threshold_match_weight=float("nan"))

        assert runner.compute_cluster_graph_metrics(con, "cl_empty").total_clusters == 0
        assert runner.compute_cluster_graph_metrics(con, "cl_one").total_clusters == 1
        assert runner.compute_cluster_graph_metrics(con, "cl_def", hairball_node_cutoff=0).hairball_node_cutoff == 1
        assert runner.compute_cluster_graph_metrics(con, "cl_def", hairball_node_cutoff=1).hairball_node_cutoff == 1

        density_flags: list[bool] = []
        orig_gm = splink_cluster.compute_splink_graph_metrics

        def _spy_gm(*args: Any, **kwargs: Any) -> Any:
            density_flags.append(bool(kwargs.get("include_cluster_density")))
            return orig_gm(*args, **kwargs)

        monkeypatch.setattr(splink_cluster, "compute_splink_graph_metrics", _spy_gm)
        gm_def = runner.compute_cluster_graph_metrics(con, "cl_def", scored_table="ed_def")
        assert gm_def.bridge_edges == [(1, 2)]
        assert density_flags == [False]
    finally:
        con.close()


def test_graph_metrics_case_source_null_uid_and_no_edge_suspicious() -> None:
    """Verify lower_pfx=True on cluster sizes, NULL-UID exclusion from singletons, multi_cl=0, and no-edge susp fields."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE cl_case (cluster_id VARCHAR, source_dataset VARCHAR, unique_id VARCHAR); "
            "INSERT INTO cl_case VALUES ('c1', 'SrcA', '1'), ('c1', 'srca', '1'); "
            "CREATE TABLE cl_null_u (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO cl_null_u VALUES ('cn', NULL); "
            "CREATE TABLE cl_sng (cluster_id VARCHAR, unique_id INT); INSERT INTO cl_sng VALUES ('s1', 1), ('s2', 2); "
            "CREATE TABLE ed_sng (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); INSERT INTO ed_sng VALUES (1, 2, -5.0); "
            "CREATE TABLE cl_22 AS SELECT 'big' AS cluster_id, i::INT AS unique_id FROM range(1, 23) t(i);"
        )
        gm_case = runner.compute_cluster_graph_metrics(con, "cl_case")
        assert (gm_case.singletons, gm_case.max_cluster_size) == (1, 1)

        gm_null = runner.compute_cluster_graph_metrics(con, "cl_null_u")
        assert (gm_null.total_clusters, gm_null.singletons) == (1, 0)

        gm_sng = runner.compute_cluster_graph_metrics(con, "cl_sng", scored_table="ed_sng", threshold_match_weight=0.0)
        assert gm_sng.node_centrality == {1: 1.0, 2: 1.0}

        gm_22 = runner.compute_cluster_graph_metrics(con, "cl_22", hairball_node_cutoff=25)
        assert len(gm_22.suspicious_clusters) == 1
        assert gm_22.suspicious_clusters[0]["density"] == 1.0
        assert gm_22.suspicious_clusters[0]["is_oversized_hairball"] is False
    finally:
        con.close()
