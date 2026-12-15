"""Unit tests for active-node clustering, single-pass singletons, 1:1 ties, UID/PK resolution, and edge caching."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import duckdb
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fused_engine import sqlutil
from fused_engine.cluster import incremental, runner
from fused_engine.jobs.context import JobCancelledException, JobContext
from fused_engine.splink_layer import cluster as splink_cluster
from fused_engine.splink_layer.predict import create_splink_linker
from fused_engine.storage.models import Job, ModelVersion
from fused_engine.storage.store import ProjectStore
from tests.conftest import capped_examples


def test_sbl_single_source_colon_uid_and_batched_gm_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fast unit tests for single-source colon UID SBL guard and batched/capped graph metrics."""
    con = duckdb.connect(":memory:")
    try:
        # 1) node_has_src=True with 1 distinct source_dataset and same-prefix colon UIDs must NOT split on ':'
        con.execute(
            "CREATE TABLE n_1s_col (source_dataset VARCHAR, unique_id VARCHAR); "
            "INSERT INTO n_1s_col VALUES ('only_src', 'a:1'), ('only_src', 'b:2'), ('only_src', 'b:3'); "
            "CREATE TABLE e_1s_col (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO e_1s_col VALUES ('b:2', 'b:3', 6.0);"
        )
        splink_cluster.cluster_single_best_links_standalone(con, "n_1s_col", "e_1s_col", "o_1s_col")
        m_1s = dict(con.execute("SELECT unique_id, cluster_id FROM o_1s_col").fetchall())
        assert m_1s["b:2"] == m_1s["b:3"]
        assert m_1s["a:1"] != m_1s["b:2"]

        # 2) Batched & capped compute_splink_graph_metrics: 1 clique (3 nodes, 3 edges), 3 non-cliques (edges: 4, 3, 2), 1 singleton
        con.execute(
            "CREATE TABLE gm_cl (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO gm_cl VALUES "
            "('cq','q1'),('cq','q2'),('cq','q3'),"
            "('nc1','n1'),('nc1','n2'),('nc1','n3'),('nc1','n4'),"
            "('nc2','m1'),('nc2','m2'),('nc2','m3'),('nc2','m4'),('nc2','m5'),"
            "('nc3','k1'),('nc3','k2'),('nc3','k3'),"
            "('sg','s1'); "
            "CREATE TABLE gm_ed (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO gm_ed VALUES "
            "('q1','q2',5.0),('q2','q3',5.0),('q1','q3',5.0),"
            "('n1','n2',5.0),('n2','n3',5.0),('n3','n4',5.0),"
            "('m1','m2',5.0),('m2','m3',5.0),('m3','m4',5.0),('m4','m5',5.0),"
            "('k1','k2',5.0),('k2','k3',5.0);"
        )
        seen_batches: list[set[str]] = []

        def _spy_linker(c: duckdb.DuckDBPyConnection, tbl: str, *args: object, **kwargs: object) -> object:
            seen_batches.append({str(r[0]) for r in c.execute(f'SELECT DISTINCT cluster_id FROM "{tbl}"').fetchall()})
            return create_splink_linker(c, tbl, *args, **kwargs)  # type: ignore[arg-type]

        # Batch limit=4 splits [4, 3, 2] into [nc2] (4 edges) and [nc1, nc3] (3+2>4? no, nc1=3 -> [nc1], [nc3] wait: limit=5 packs [nc2] and [nc1, nc3] = 2 batches)
        with monkeypatch.context() as mp:
            mp.setattr(splink_cluster, "create_splink_linker", _spy_linker)
            mp.setattr(splink_cluster, "GM_BATCH_EDGE_LIMIT", 5)
            cent, bridges, dens = splink_cluster.compute_splink_graph_metrics(con, "gm_cl", "gm_ed")
        assert seen_batches == [{"nc2"}, {"nc1", "nc3"}]
        assert dens["cq"] == 1.0
        assert dens["nc1"] == pytest.approx(0.5, abs=1e-4)
        assert dens["nc2"] == pytest.approx(0.4, abs=1e-4)
        assert cent["q1"] == 1.0
        assert ("n2", "n3") in bridges
        assert ("m2", "m3") in bridges

        # GM_TOP_CANDIDATE_CLUSTERS=0 clamps to 1, GM_BATCH_EDGE_LIMIT=0 clamps to 1
        seen_batches.clear()
        with monkeypatch.context() as mp:
            mp.setattr(splink_cluster, "create_splink_linker", _spy_linker)
            mp.setattr(splink_cluster, "GM_MAX_NON_CLIQUE_EDGES", 5)
            mp.setattr(splink_cluster, "GM_TOP_CANDIDATE_CLUSTERS", 0)
            mp.setattr(splink_cluster, "GM_BATCH_EDGE_LIMIT", 0)
            cent2, bridges2, dens2 = splink_cluster.compute_splink_graph_metrics(con, "gm_cl", "gm_ed")
        assert seen_batches == [{"nc2"}]
        assert dens2["nc1"] == pytest.approx(0.5, abs=1e-4)
        assert ("m2", "m3") in bridges2
        assert ("n2", "n3") not in bridges2
        assert "q1" in cent2

        # Exact equality boundary: cand_edges == GM_MAX_NON_CLIQUE_EDGES (9 == 9) and exact cur_edges + ec_i == batch_limit (4+3+2 == 9)
        seen_batches.clear()
        with monkeypatch.context() as mp:
            mp.setattr(splink_cluster, "create_splink_linker", _spy_linker)
            mp.setattr(splink_cluster, "GM_MAX_NON_CLIQUE_EDGES", 9)
            mp.setattr(splink_cluster, "GM_TOP_CANDIDATE_CLUSTERS", 1)
            mp.setattr(splink_cluster, "GM_BATCH_EDGE_LIMIT", 9)
            splink_cluster.compute_splink_graph_metrics(con, "gm_cl", "gm_ed")
        assert seen_batches == [{"nc2", "nc1", "nc3"}]
    finally:
        con.close()


def test_sbl_2src_colon_single_source_hs_and_gm_zero_edge_density_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fast unit tests for 2-source colon fallback, 1-source hs=True dedupe, 0-edge cluster density, and n_cliques==1 batch skip."""
    con = duckdb.connect(":memory:")
    try:
        # 1) node_has_src=True with 2 distinct (or 0 non-empty) source_dataset values and no edge source cols MUST split on ':'
        con.execute(
            "CREATE TABLE n_2s_col (source_dataset VARCHAR, unique_id VARCHAR); "
            "INSERT INTO n_2s_col VALUES ('s1', 'a:1'), ('s1', 'a:2'), ('s2', 'b:2'); "
            "CREATE TABLE e_2s_col (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO e_2s_col VALUES ('a:1', 'a:2', 9.0), ('a:2', 'b:2', 6.0); "
            "CREATE TABLE n_col_null (source_dataset VARCHAR, unique_id VARCHAR); "
            "INSERT INTO n_col_null VALUES (NULL, 'a:1'), ('', 'a:2'), (NULL, 'b:2');"
        )
        splink_cluster.cluster_single_best_links_standalone(con, "n_2s_col", "e_2s_col", "o_2s_col")
        m_2s = dict(con.execute("SELECT unique_id, cluster_id FROM o_2s_col").fetchall())
        assert m_2s["a:2"] == m_2s["b:2"] != m_2s["a:1"]
        splink_cluster.cluster_single_best_links_standalone(con, "n_col_null", "e_2s_col", "o_col_null")
        m_cn = dict(con.execute("SELECT unique_id, cluster_id FROM o_col_null").fetchall())
        assert m_cn["a:2"] == m_cn["b:2"] != m_cn["a:1"]

        # 2) hs=True with 1 distinct source_dataset ('only') falls back to single-source dedupe (not >=1 multisource)
        con.execute(
            "CREATE TABLE n_hs1 (source_dataset VARCHAR, unique_id INT); INSERT INTO n_hs1 VALUES ('only', 1), ('only', 2); "
            "CREATE TABLE e_hs1 (source_dataset_l VARCHAR, unique_id_l INT, source_dataset_r VARCHAR, unique_id_r INT, match_weight DOUBLE); "
            "INSERT INTO e_hs1 VALUES ('only', 1, 'only', 2, 5.0);"
        )
        splink_cluster.cluster_single_best_links_standalone(con, "n_hs1", "e_hs1", "o_hs1")
        m_hs1 = dict(con.execute("SELECT unique_id, cluster_id FROM o_hs1").fetchall())
        assert m_hs1[1] == m_hs1[2]

        # 3) n_cand=0 with uncovered 2-node cluster (0 intra-edges) still fills density=0.0 when include_cluster_density=True
        con.execute(
            "CREATE TABLE z_cl (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO z_cl VALUES ('cq','q1'),('cq','q2'),('cq','q3'),('nc0','x1'),('nc0','x2'); "
            "CREATE TABLE z_ed (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO z_ed VALUES ('q1','q2',5.0),('q2','q3',5.0),('q1','q3',5.0);"
        )
        _, _, z_dens = splink_cluster.compute_splink_graph_metrics(con, "z_cl", "z_ed", include_cluster_density=True)
        assert z_dens == {"cq": 1.0, "nc0": 0.0}
        _, _, z_nodens = splink_cluster.compute_splink_graph_metrics(con, "z_cl", "z_ed", include_cluster_density=False)
        assert z_nodens == {}

        # 4) n_cliques==1 with cand_edges <= GM_BATCH_EDGE_LIMIT must skip clique in Splink linker call
        con.execute(
            "INSERT INTO z_cl VALUES ('nc3','k1'),('nc3','k2'),('nc3','k3'); INSERT INTO z_ed VALUES ('k1','k2',5.0),('k2','k3',5.0);"
        )
        seen: list[set[str]] = []

        def _spy(c: duckdb.DuckDBPyConnection, tbl: str, *args: object, **kwargs: object) -> object:
            seen.append({str(r[0]) for r in c.execute(f'SELECT DISTINCT cluster_id FROM "{tbl}"').fetchall()})
            return create_splink_linker(c, tbl, *args, **kwargs)  # type: ignore[arg-type]

        with monkeypatch.context() as mp:
            mp.setattr(splink_cluster, "create_splink_linker", _spy)
            splink_cluster.compute_splink_graph_metrics(con, "z_cl", "z_ed")
        assert seen == [{"nc3"}]
    finally:
        con.close()


def test_bipartite_sbl_ties_threshold_none_and_fallback_keys_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fast unit tests for 2-source SBL tie-breaking, negative None threshold, w==tau excess, and fallback sort keys."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE t2_n (source_dataset VARCHAR, unique_id VARCHAR); "
            "INSERT INTO t2_n VALUES ('a','1'),('a','2'),('b','1'),('b','2'),('b','3'),('b','4'); "
            "CREATE TABLE t2_tie (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO t2_tie VALUES ('a','1','b','1',5.0),('a','1','b','2',5.0); "
            "CREATE TABLE t2_sq (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO t2_sq VALUES ('a','1','b','1',5.0),('a','1','b','2',5.0),('a','2','b','1',5.0),('a','2','b','2',5.0); "
            "CREATE TABLE t2_neg (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO t2_neg VALUES ('a','1','b','1',-1.0),('b','1','a','2',-0.5),('a','2','b','2',-1.0); "
            "CREATE TABLE t2_eps (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO t2_eps VALUES ('a','1','b','1',2.0000004),('b','1','a','2',2.0000006),('a','2','b','2',2.0); "
            "CREATE TABLE t2_pos_none (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO t2_pos_none VALUES ('a','1','b','1',1.5),('b','1','a','2',1.8),('a','2','b','2',0.4); "
            "CREATE TABLE t2_rev (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO t2_rev VALUES ('a','1','b','3',5.0),('a','1','b','2',5.0); "
            "CREATE TABLE t2_star (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO t2_star VALUES ('a','1','b','1',5.0),('a','1','b','2',5.0),('a','1','b','3',5.0),('a','1','b','4',5.0);"
        )
        splink_cluster.cluster_single_best_links_standalone(con, "t2_n", "t2_tie", "o_low", ties_method="lowest_id")
        m_low = {
            (s, u): c for c, s, u in con.execute("SELECT cluster_id, source_dataset, unique_id FROM o_low").fetchall()
        }
        assert m_low[("a", "1")] == m_low[("b", "1")] == "S1:a:1"
        assert m_low[("b", "2")] == "S1:b:2"

        splink_cluster.cluster_single_best_links_standalone(
            con, "t2_n", "t2_tie", "o_hw", ties_method="".join(["highest_", "weight"])
        )
        m_hw = {
            (s, u): c for c, s, u in con.execute("SELECT cluster_id, source_dataset, unique_id FROM o_hw").fetchall()
        }
        assert m_hw[("a", "1")] == m_hw[("b", "2")] == "S1:a:1"

        splink_cluster.cluster_single_best_links_standalone(
            con, "t2_n", "t2_tie", "o_drp", ties_method="".join(["dr", "op"])
        )
        assert len({r[0] for r in con.execute("SELECT cluster_id FROM o_drp").fetchall()}) == 6

        # threshold_match_weight=None on all-negative weights must use min(0, -1.0) so -0.5 middle edge beats -1.0 + -1.0
        splink_cluster.cluster_single_best_links_standalone(con, "t2_n", "t2_neg", "o_neg_none")
        m_nn = {
            (s, u): c
            for c, s, u in con.execute("SELECT cluster_id, source_dataset, unique_id FROM o_neg_none").fetchall()
        }
        assert m_nn[("a", "2")] == m_nn[("b", "1")]
        assert m_nn[("a", "1")] != m_nn[("b", "1")]

        # w == tau gets +1e-6 excess so (2.0000004 + 2.0) beats 2.0000006
        splink_cluster.cluster_single_best_links_standalone(con, "t2_n", "t2_eps", "o_eps", threshold_match_weight=2.0)
        m_eps = {
            (s, u): c for c, s, u in con.execute("SELECT cluster_id, source_dataset, unique_id FROM o_eps").fetchall()
        }
        assert m_eps[("a", "1")] == m_eps[("b", "1")]
        assert m_eps[("a", "2")] == m_eps[("b", "2")]

        # threshold_match_weight=None on small positive weights must use tau=min(0.0, 0.4)=0.0 (not 1.0)
        splink_cluster.cluster_single_best_links_standalone(con, "t2_n", "t2_pos_none", "o_pn")
        m_pn = {
            (s, u): c for c, s, u in con.execute("SELECT cluster_id, source_dataset, unique_id FROM o_pn").fetchall()
        }
        assert m_pn[("a", "1")] == m_pn[("b", "1")]
        assert m_pn[("a", "2")] == m_pn[("b", "2")]

        with monkeypatch.context() as mp:
            mp.setattr(splink_cluster, "_SBL_BIPARTITE_MAX_COMP_EDGES", 1)
            splink_cluster.cluster_single_best_links_standalone(
                con, "t2_n", "t2_rev", "o_fb_rev", ties_method="lowest_id"
            )
            m_fr = {
                (s, u): c
                for c, s, u in con.execute("SELECT cluster_id, source_dataset, unique_id FROM o_fb_rev").fetchall()
            }
            assert m_fr[("a", "1")] == m_fr[("b", "2")] != m_fr[("b", "3")]

            splink_cluster.cluster_single_best_links_standalone(
                con, "t2_n", "t2_sq", "o_fb_low", ties_method="lowest_id"
            )
            m_fl = {
                (s, u): c
                for c, s, u in con.execute("SELECT cluster_id, source_dataset, unique_id FROM o_fb_low").fetchall()
            }
            assert m_fl[("a", "1")] == m_fl[("b", "1")] == "S1:a:1"
            assert m_fl[("a", "2")] == m_fl[("b", "2")] == "S1:a:2"

            picks: set[str] = set()
            for sd in (1, 2, 3, 4, 5, 6, 7):
                out_t = f"o_fb_r{sd}"
                splink_cluster.cluster_single_best_links_standalone(
                    con, "t2_n", "t2_star", out_t, ties_method="".join(["ran", "dom"]), seed=sd
                )
                picks.update(
                    str(u)
                    for _, s, u in con.execute(
                        f"SELECT cluster_id, source_dataset, unique_id FROM {out_t} WHERE cluster_id = 'S1:a:1'"
                    ).fetchall()
                    if s == "b"
                )
            assert len(picks) >= 2
    finally:
        con.close()


def test_bipartite_fdiv_excess_and_unequal_fallback_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill Add->FloorDiv on excess weight (+1e-6 vs //1e-6) and unequal-weight fallback sort order."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE bf_n (source_dataset VARCHAR, unique_id VARCHAR); "
            "INSERT INTO bf_n VALUES ('a','1'),('a','2'),('b','1'),('b','2'),('b','3'); "
            "CREATE TABLE bf_fdiv (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO bf_fdiv VALUES ('a','1','b','1',2.0000005),('b','1','a','2',2.0000012),('a','2','b','2',2.0000005); "
            "CREATE TABLE bf_uneq (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO bf_uneq VALUES ('a','1','b','1',3.0),('a','1','b','2',7.0);"
        )
        # +1e-6: (0.5e-6+1e-6)*2 = 3.0e-6 > 2.2e-6 => pairs a1-b1 & a2-b2; //1e-6 gives 0+0 < 1 => pairs b1-a2 instead.
        splink_cluster.cluster_single_best_links_standalone(
            con, "bf_n", "bf_fdiv", "o_fdiv", threshold_match_weight=2.0
        )
        mf = {
            (s, u): c for c, s, u in con.execute("SELECT cluster_id, source_dataset, unique_id FROM o_fdiv").fetchall()
        }
        assert mf[("a", "1")] == mf[("b", "1")] != mf[("a", "2")] == mf[("b", "2")]

        with monkeypatch.context() as mp:
            mp.setattr(splink_cluster, "_SBL_BIPARTITE_MAX_COMP_EDGES", 1)
            splink_cluster.cluster_single_best_links_standalone(
                con, "bf_n", "bf_uneq", "o_uneq", ties_method="lowest_id"
            )
            mu = {
                (s, u): c
                for c, s, u in con.execute("SELECT cluster_id, source_dataset, unique_id FROM o_uneq").fetchall()
            }
            assert mu[("a", "1")] == mu[("b", "2")] != mu[("b", "1")]
    finally:
        con.close()


def test_p12_a05_active_node_clustering_singletons_1to1_and_s02_metrics() -> None:
    """Verify P-12/A-05 active-node degree >= 1 clustering + single-pass degree-0 singletons, 1:1 ties, and S-02 B-Cubed/pairwise metrics."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE people (unique_id BIGINT); INSERT INTO people VALUES (1),(2),(3),(10),(11),(100),(101),(999); "
            "CREATE TABLE scored (unique_id_l BIGINT, unique_id_r BIGINT, match_weight DOUBLE); "
            "INSERT INTO scored VALUES (1,2,5.0),(2,3,4.0),(10,11,6.0),(100,101,-2.0); "
            "CREATE TABLE emp_sc (unique_id_l BIGINT, unique_id_r BIGINT, match_weight DOUBLE); "
            "CREATE TABLE p3 (unique_id BIGINT); INSERT INTO p3 VALUES (1),(2),(3); "
            "CREATE TABLE s3 (unique_id_l BIGINT, unique_id_r BIGINT, match_weight DOUBLE); INSERT INTO s3 VALUES (1,2,10.0),(2,3,8.0),(1,3,4.0); "
            "CREATE TABLE tn (unique_id VARCHAR); INSERT INTO tn VALUES ('n1'),('n2'),('n3'); "
            "CREATE TABLE te (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO te VALUES ('n1','n2',5.0),('n1','n3',5.0);"
        )
        sm = runner.cluster_predictions(
            con, "scored", threshold_match_weight=0.0, output_table="c_cc", input_tables=["people"]
        )
        assert (sm.total_clusters, sm.singletons, sm.multi_record_clusters, sm.max_cluster_size, sm.total_records) == (
            5,
            3,
            2,
            3,
            8,
        )
        rows = con.execute("SELECT unique_id, cluster_id FROM c_cc").fetchall()
        assert len(rows) == 8
        assert len({r[0] for r in rows}) == 8
        cmap = dict(rows)
        assert cmap[1] == cmap[2] == cmap[3]
        assert cmap[10] == cmap[11]
        assert cmap[1] != cmap[10]
        assert cmap[100] == 100
        assert cmap[999] == 999

        sm_emp = runner.cluster_predictions(con, "emp_sc", output_table="c_emp", input_tables=["people"])
        assert (sm_emp.total_clusters, sm_emp.singletons) == (8, 8)

        s11 = runner.cluster_predictions(
            con, "s3", threshold_match_weight=0.0, single_best_links=True, output_table="c11", input_tables=["p3"]
        )
        m11 = dict(con.execute("SELECT unique_id, cluster_id FROM c11").fetchall())
        assert s11.total_clusters == 2
        assert m11[1] == m11[2]
        assert m11[3] == "3"

        splink_cluster.cluster_single_best_links_standalone(con, "tn", "te", "sbl_drop", ties_method="drop")
        assert len({r[1] for r in con.execute("SELECT unique_id, cluster_id FROM sbl_drop").fetchall()}) == 3

        # S-02 Extended B-Cubed + Pairwise truth metrics
        con.execute(
            "CREATE TABLE cl_b (unique_id VARCHAR, cluster_id VARCHAR); INSERT INTO cl_b VALUES ('src_a:1','c1'),('src_a:2','c1'); "
            "CREATE TABLE tr_b (source_dataset VARCHAR, unique_id VARCHAR, cluster VARCHAR); INSERT INTO tr_b VALUES ('src_a','src_a:1','tc1'),('src_a','src_a:2','tc1'); "
            "CREATE TABLE tm (source_dataset VARCHAR, unique_id INT, cluster VARCHAR); INSERT INTO tm VALUES ('a',1,'e1'),('a',2,'e1'),('b',1,'e1'),('b',2,'e2'); "
            "CREATE TABLE sm_p (source_dataset_l VARCHAR, unique_id_l INT, source_dataset_r VARCHAR, unique_id_r INT, match_weight DOUBLE); "
            "INSERT INTO sm_p VALUES ('a',1,'a',2,5.0),('a',1,'b',1,5.0),('a',2,'b',1,5.0);"
        )
        bm = runner.compute_bcubed_metrics(con, "cl_b", "tr_b", "cluster")
        assert (bm["b3_precision"], bm["b3_recall"], bm["b3_f1"]) == (1.0, 1.0, 1.0)
        pm = runner.compute_pairwise_truth_metrics(
            con, "sm_p", "tm", "cluster", threshold_weight=0.0, link_type="link_and_dedupe"
        )
        assert (pm["precision"], pm["recall"]) == (1.0, 1.0)
    finally:
        con.close()


def test_run_cluster_job_apostrophe_project_directory_safety(tmp_path: Path) -> None:
    """Verify apostrophe project directory safety during run_cluster_job."""
    with ProjectStore(tmp_path / "O'Connor_proj") as st:
        st.initialize_layout("O'Connor")
        with st.get_sqlite_session() as s:
            s.add(Job(id="ja", kind="cluster", status="running"))
            s.commit()
        ac = st.get_duckdb_cursor()
        ac.execute(
            "CREATE TABLE src_a (unique_id VARCHAR, cluster VARCHAR); INSERT INTO src_a VALUES ('1','t1'),('2','t1'),('3','t2')"
        )
        sd = st.project_dir / "scored_O'Connor"
        sd.mkdir()
        spq = (sd / "p.parquet").as_posix().replace("'", "''")
        ac.execute(
            f"COPY (SELECT '1' AS unique_id_l,'2' AS unique_id_r,6.0::DOUBLE AS match_weight,0.98::DOUBLE AS match_probability) TO '{spq}'"
        )
        st.write_config({**st.read_config(), "sources": [{"name": "a"}], "truth_column": "cluster"})
        runner.run_cluster_job(
            JobContext(
                "ja",
                "cluster",
                {"scored_dir": str(sd), "auto_threshold": True, "model_version": "v0001"},
                st,
                threading.Event(),
            )
        )
        assert ac.execute("SELECT COUNT(*) FROM clusters").fetchone() == (3,)


def test_sbl_cluster_id_type_safety_numeric_ids() -> None:
    """Verify SBL-CLUSTER-ID-TYPE-SAFETY: cluster_id is cast to VARCHAR and numeric IDs avoid COALESCE binder error."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE num_nodes (unique_id BIGINT); INSERT INTO num_nodes VALUES (10), (20), (30); CREATE TABLE num_edges (unique_id_l BIGINT, unique_id_r BIGINT, match_weight DOUBLE); INSERT INTO num_edges VALUES (10, 20, 8.0);"
        )
        splink_cluster.cluster_single_best_links_standalone(con, "num_nodes", "num_edges", "out_sbl")
        rows = con.execute("SELECT unique_id, cluster_id FROM out_sbl").fetchall()
        assert len(rows) == 3
        col_types = {r[0]: r[1] for r in con.execute("DESCRIBE out_sbl").fetchall()}
        assert col_types["cluster_id"].upper() == "VARCHAR"
        r_map = dict(rows)
        assert r_map[10] == r_map[20]
        assert str(r_map[30]) == "30"
    finally:
        con.close()


def test_clustering_and_truth_metrics_with_id_l_r_scored_inputs(tmp_path: Path) -> None:
    """Verify cluster_predictions, _build_all_nodes_sql, compute_cluster_graph_metrics, and compute_pairwise_truth_metrics support id_l/id_r."""
    with ProjectStore(tmp_path / "id_lr_proj") as st:
        st.initialize_layout("IdLRProj")
        con = st.get_duckdb_cursor()
        con.execute(
            "CREATE TABLE src_a (id BIGINT, cluster VARCHAR); INSERT INTO src_a VALUES (1,'e1'),(2,'e1'),(3,'e2'); "
            "CREATE TABLE src_b (id BIGINT, cluster VARCHAR); INSERT INTO src_b VALUES (1,'e1'),(4,'e3'); "
            "CREATE TABLE sc_single (id_l BIGINT, id_r BIGINT, match_weight DOUBLE); "
            "INSERT INTO sc_single VALUES (1,2,6.0),(2,3,-1.0); "
            "CREATE TABLE sc_multi (source_dataset_l VARCHAR, id_l BIGINT, source_dataset_r VARCHAR, id_r BIGINT, join_key_l VARCHAR, join_key_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO sc_multi VALUES ('a',1,'a',2,'a-__-1','a-__-2',6.0),('a',1,'b',1,'a-__-1','b-__-1',6.0),('a',2,'b',1,'a-__-2','b-__-1',6.0);"
        )
        st.write_config(
            {
                **st.read_config(),
                "link_mode": "link_and_dedupe",
                "sources": [{"name": "a", "truth_col": "cluster"}, {"name": "b", "truth_col": "cluster"}],
            }
        )

        sm1 = runner.cluster_predictions(
            con, scored_table="sc_single", threshold_match_weight=0.0, output_table="cl_single", input_tables=["src_a"]
        )
        assert (sm1.total_clusters, sm1.singletons) == (2, 1)
        sm2 = runner.cluster_predictions(
            con, scored_table="sc_single", threshold_match_weight=0.0, output_table="cl_edge_only", input_tables=[]
        )
        assert sm2.total_records == 3
        assert sm2.total_clusters == 2

        gm_s = runner.compute_cluster_graph_metrics(
            con, "cl_single", scored_table="sc_single", threshold_match_weight=0.0
        )
        assert gm_s.total_clusters == 2
        assert gm_s.density_summary["min_density"] == 1.0

        t_tbl, _, t_col = runner.resolve_truth_table_and_col(con, st) or ("", "", "")
        assert t_tbl == "_fuse_multi_truth"
        pm = runner.compute_pairwise_truth_metrics(
            con, "sc_multi", t_tbl, t_col, threshold_weight=0.0, link_type="link_and_dedupe"
        )
        assert (pm["precision"], pm["recall"]) == (1.0, 1.0)

        sm_ms = runner.cluster_predictions(
            con,
            scored_table="sc_multi",
            threshold_match_weight=0.0,
            output_table="cl_multi",
            input_tables=["src_a", "src_b"],
        )
        assert (sm_ms.total_clusters, sm_ms.total_records) == (3, 5)
        gm_ms = runner.compute_cluster_graph_metrics(
            con, "cl_multi", scored_table="sc_multi", threshold_match_weight=0.0
        )
        assert gm_ms.total_clusters == 3
        assert gm_ms.multi_record_clusters == 1


def test_pk_non_id_key_with_join_key_decoy_across_cluster_and_truth(tmp_path: Path) -> None:
    """Verify non-'id'-suffixed pk/pk_l/pk_r beats join_key_l/join_key_r in cluster_predictions, pairwise truth, and B-Cubed."""
    with ProjectStore(tmp_path / "pk_lr_proj") as st:
        st.initialize_layout("PkLRProj")
        con = st.get_duckdb_cursor()
        con.execute(
            "CREATE TABLE src_pa (pk BIGINT, cluster VARCHAR); INSERT INTO src_pa VALUES (1,'e1'),(2,'e1'),(3,'e2'); "
            "CREATE TABLE src_pb (pk BIGINT, cluster VARCHAR); INSERT INTO src_pb VALUES (1,'e1'),(4,'e3'); "
            "CREATE TABLE sc_pk_single (join_key_l VARCHAR, join_key_r VARCHAR, pk_l BIGINT, pk_r BIGINT, match_weight DOUBLE); "
            "INSERT INTO sc_pk_single VALUES ('pa-__-1','pa-__-2',1,2,6.0),('pa-__-2','pa-__-3',2,3,-1.0); "
            "CREATE TABLE sc_pk_multi (source_dataset_l VARCHAR, join_key_l VARCHAR, pk_l BIGINT, source_dataset_r VARCHAR, join_key_r VARCHAR, pk_r BIGINT, match_weight DOUBLE); "
            "INSERT INTO sc_pk_multi VALUES ('pa','pa-__-1',1,'pa','pa-__-2',2,6.0),('pa','pa-__-1',1,'pb','pb-__-1',1,6.0),('pa','pa-__-2',2,'pb','pb-__-1',1,6.0);"
        )
        st.write_config(
            {
                **st.read_config(),
                "link_mode": "link_and_dedupe",
                "sources": [{"name": "pa", "truth_col": "cluster"}, {"name": "pb", "truth_col": "cluster"}],
            }
        )

        sm_s = runner.cluster_predictions(
            con,
            scored_table="sc_pk_single",
            threshold_match_weight=0.0,
            output_table="cl_pk_single",
            input_tables=["src_pa"],
        )
        assert (sm_s.total_clusters, sm_s.singletons, sm_s.total_records) == (2, 1, 3)
        pm_s = runner.compute_pairwise_truth_metrics(con, "sc_pk_single", "src_pa", "cluster", threshold_weight=0.0)
        assert (pm_s["precision"], pm_s["recall"]) == (1.0, 1.0)
        bm_s = runner.compute_bcubed_metrics(con, "cl_pk_single", "src_pa", "cluster")
        assert (bm_s["b3_precision"], bm_s["b3_recall"], bm_s["b3_f1"]) == (1.0, 1.0, 1.0)

        t_tbl, _, t_col = runner.resolve_truth_table_and_col(con, st) or ("", "", "")
        assert t_tbl == "_fuse_multi_truth"
        sm_m = runner.cluster_predictions(
            con,
            scored_table="sc_pk_multi",
            threshold_match_weight=0.0,
            output_table="cl_pk_multi",
            input_tables=["src_pa", "src_pb"],
        )
        assert (sm_m.total_clusters, sm_m.total_records) == (3, 5)
        pm_m = runner.compute_pairwise_truth_metrics(
            con, "sc_pk_multi", t_tbl, t_col, threshold_weight=0.0, link_type="link_and_dedupe"
        )
        assert (pm_m["precision"], pm_m["recall"]) == (1.0, 1.0)
        bm_m = runner.compute_bcubed_metrics(con, "cl_pk_multi", t_tbl, t_col)
        assert (bm_m["b3_precision"], bm_m["b3_recall"], bm_m["b3_f1"]) == (1.0, 1.0, 1.0)


def test_custom_uid_cfg_threading_and_join_key_beats_attr_pairs(tmp_path: Path) -> None:
    """Verify cfg['sources'][*]['unique_id_col'] threading in runner and join_key beating attribute pairs."""
    with ProjectStore(tmp_path / "custom_uid_proj") as st:
        st.initialize_layout("CustomUIDProj")
        con = st.get_duckdb_cursor()
        con.execute(
            "CREATE TABLE src_cust (__row BIGINT, id BIGINT, cust_key VARCHAR, cluster VARCHAR); "
            "INSERT INTO src_cust VALUES (1, 901, 'ck_1', 'e1'), (2, 902, 'ck_2', 'e1'), (3, 903, 'ck_3', 'e2'); "
            "CREATE TABLE sc_uid (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO sc_uid VALUES ('ck_1', 'ck_2', 6.0), ('ck_2', 'ck_3', -1.0); "
            "CREATE TABLE sc_attr (first_name_l VARCHAR, first_name_r VARCHAR, join_key_l VARCHAR, join_key_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO sc_attr VALUES ('Alice', 'Alice', 'jk_1', 'jk_2', 6.0), ('Bob', 'Bob', 'jk_2', 'jk_3', -1.0); "
            "CREATE TABLE tr_jk (join_key VARCHAR, cluster VARCHAR); INSERT INTO tr_jk VALUES ('jk_1','e1'),('jk_2','e1'),('jk_3','e2');"
        )
        cfg = {**st.read_config(), "sources": [{"name": "cust", "unique_id_col": "cust_key", "truth_col": "cluster"}]}
        st.write_config(cfg)
        ctx = JobContext("j_cust", "cluster", {}, st, threading.Event())

        assert runner.resolve_all_truth_tables(con, st) == [("src_cust", "cust_key", "cluster")]
        sm = runner.cluster_predictions(
            con,
            scored_table="sc_uid",
            threshold_match_weight=0.0,
            output_table="cl_cust",
            input_tables=["src_cust"],
            ctx=ctx,
        )
        assert (sm.total_clusters, sm.singletons, sm.total_records) == (2, 1, 3)
        cl_uids = {r[0] for r in con.execute("SELECT unique_id FROM cl_cust").fetchall()}
        assert cl_uids == {"ck_1", "ck_2", "ck_3"}

        pm = runner.compute_pairwise_truth_metrics(con, "sc_uid", "src_cust", "cluster", threshold_weight=0.0, cfg=cfg)
        assert (pm["precision"], pm["recall"]) == (1.0, 1.0)
        bm = runner.compute_bcubed_metrics(con, "cl_cust", "src_cust", "cluster", cfg=cfg)
        assert (bm["b3_precision"], bm["b3_recall"], bm["b3_f1"]) == (1.0, 1.0, 1.0)

        sm_jk = runner.cluster_predictions(
            con, scored_table="sc_attr", threshold_match_weight=0.0, output_table="cl_jk", input_tables=[]
        )
        assert (sm_jk.total_clusters, sm_jk.total_records) == (2, 3)
        assert {r[0] for r in con.execute("SELECT unique_id FROM cl_jk").fetchall()} == {"jk_1", "jk_2", "jk_3"}
        gm_jk = runner.compute_cluster_graph_metrics(con, "cl_jk", scored_table="sc_attr", threshold_match_weight=0.0)
        assert gm_jk.total_clusters == 2
        assert gm_jk.multi_record_clusters == 1
        pm_jk = runner.compute_pairwise_truth_metrics(con, "sc_attr", "tr_jk", "cluster", threshold_weight=0.0)
        assert (pm_jk["precision"], pm_jk["recall"]) == (1.0, 1.0)

        con.execute(
            "CREATE TABLE src_ref (__row BIGINT, cust_ref VARCHAR, cluster VARCHAR); "
            "INSERT INTO src_ref VALUES (1, 'cr_1', 'e1'), (2, 'cr_2', 'e1'), (3, 'cr_3', 'e2'); "
            "CREATE TABLE sc_ref (join_key_l VARCHAR, join_key_r VARCHAR, dept_id_l VARCHAR, dept_id_r VARCHAR, cust_ref_l VARCHAR, cust_ref_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO sc_ref VALUES ('ref-__-1', 'ref-__-2', 'd1', 'd2', 'cr_1', 'cr_2', 6.0);"
        )
        cfg_ref = {
            "link_mode": "dedupe_only",
            "sources": [{"name": "ref", "unique_id_col": "cust_ref", "truth_col": "cluster"}],
        }
        sm_ref = runner.cluster_predictions(
            con, scored_table="sc_ref", threshold_match_weight=0.0, output_table="cl_ref", cfg=cfg_ref
        )
        assert (sm_ref.total_clusters, sm_ref.multi_record_clusters, sm_ref.total_records) == (2, 1, 3)
        assert {r[0] for r in con.execute("SELECT unique_id FROM cl_ref").fetchall()} == {"cr_1", "cr_2", "cr_3"}
        gm_ref = runner.compute_cluster_graph_metrics(
            con, "cl_ref", scored_table="sc_ref", threshold_match_weight=0.0, cfg=cfg_ref
        )
        assert gm_ref.multi_record_clusters == 1
        assert gm_ref.density_summary["min_density"] == 1.0


def test_multisource_colon_uid_prefix_in_clustering_and_graph_metrics() -> None:
    """Verify colon-containing UIDs get canonical source prefix in multi-source clustering, edge-only nodes, and graph metrics unless already prefixed."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE src_a (unique_id VARCHAR); INSERT INTO src_a VALUES ('ns:1'), ('ns:2'); "
            "CREATE TABLE src_b (unique_id VARCHAR); INSERT INTO src_b VALUES ('urn:10'); "
            "CREATE TABLE sc_colon (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO sc_colon VALUES ('src_a', 'ns:1', 'a', 'ns:2', 6.0), ('a', 'a:ns:2', 'src_b', 'urn:10', 6.0);"
        )
        sm = runner.cluster_predictions(
            con,
            scored_table="sc_colon",
            threshold_match_weight=0.0,
            output_table="cl_colon",
            input_tables=["src_a", "src_b"],
        )
        assert (sm.total_records, sm.total_clusters, sm.multi_record_clusters) == (3, 1, 1)
        uids = {r[0] for r in con.execute("SELECT unique_id FROM cl_colon").fetchall()}
        assert uids == {"a:ns:1", "a:ns:2", "b:urn:10"}

        nodes_sql, has_ms, edge_has_src = runner._build_all_nodes_sql(con, [], "SELECT * FROM sc_colon")
        assert has_ms is False or edge_has_src is True
        edge_nodes = (
            {r[0] for r in con.execute(f"SELECT unique_id FROM ({nodes_sql})").fetchall()} if nodes_sql else set()
        )
        assert {"ns:1", "a:ns:2", "urn:10"} <= edge_nodes

        nodes_ms_sql, ms_flag, _ = runner._build_all_nodes_sql(con, ["", ""], "SELECT * FROM sc_colon")
        assert ms_flag is True
        assert nodes_ms_sql is not None
        assert {r[0] for r in con.execute(nodes_ms_sql).fetchall()} == {"a:ns:1", "a:ns:2", "b:urn:10"}

        gm = runner.compute_cluster_graph_metrics(con, "cl_colon", scored_table="sc_colon", threshold_match_weight=0.0)
        assert gm.total_clusters == 1
        assert gm.multi_record_clusters == 1
        assert gm.density_summary["min_density"] == pytest.approx(round(2.0 * 2.0 / (3.0 * 2.0), 4))
    finally:
        con.close()


def test_build_all_nodes_sql_and_cluster_predictions_no_double_prefix() -> None:
    """Verify _build_all_nodes_sql and cluster_predictions do not double-prefix 'a:ns:2' or 'src_a:ns:3'."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE src_a (unique_id VARCHAR); INSERT INTO src_a VALUES ('ns:1'), ('a:ns:2'), ('src_a:ns:3'); "
            "CREATE TABLE src_b (unique_id VARCHAR); INSERT INTO src_b VALUES ('urn:4'); "
            "CREATE TABLE ed_ms_pfx (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO ed_ms_pfx VALUES ('src_a', 'a:ns:2', 'src_b', 'urn:4', 6.0), ('src_a', 'src_a:ns:3', 'src_b', 'urn:4', 6.0);"
        )
        nodes_sql, has_ms, _ = runner._build_all_nodes_sql(con, ["src_a", "src_b"], "SELECT * FROM ed_ms_pfx")
        assert has_ms is True
        assert nodes_sql is not None
        assert {r[0] for r in con.execute(nodes_sql).fetchall()} == {"a:ns:1", "a:ns:2", "a:ns:3", "b:urn:4"}
        sm_pfx = runner.cluster_predictions(
            con,
            scored_table="ed_ms_pfx",
            threshold_match_weight=0.0,
            output_table="cl_ms_nopfx",
            input_tables=["src_a", "src_b"],
        )
        assert (sm_pfx.total_records, sm_pfx.total_clusters, sm_pfx.singletons) == (4, 2, 1)
    finally:
        con.close()


def test_normalized_link_mode_helpers_and_detect_multisource(tmp_path: Path) -> None:
    """Verify _is_explicit_single_dedupe, _extra_known_sources, and incremental._detect_multisource normalize link_mode."""
    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE src_a (unique_id VARCHAR); CREATE TABLE src_b (unique_id VARCHAR);")
        for mode in ("DEDUPE", " dedupe_only ", None):
            assert runner._is_explicit_single_dedupe({"link_mode": mode, "sources": [{"name": "a"}]}) is True
        assert runner._is_explicit_single_dedupe({"link_mode": "LINK", "sources": [{"name": "a"}]}) is False

        assert runner._extra_known_sources(con, {"link_mode": "DEDUPE", "sources": [{"name": "a"}, {"name": "b"}]}) == (
            ["a"],
            False,
        )
        assert runner._extra_known_sources(
            con, {"link_mode": " dedupe_only ", "sources": [{"name": "a"}, {"name": "b"}]}
        ) == (["a"], False)
        assert runner._extra_known_sources(con, {"sources": [{"name": "a"}, {"name": "b"}]}) == (
            ["a", "b", "delta"],
            True,
        )
        assert runner._extra_known_sources(con, {"link_mode": None, "sources": [{"name": "a"}, {"name": "b"}]}) == (
            ["a", "b", "delta"],
            True,
        )
        assert runner._extra_known_sources(con, {"link_mode": "LINK", "sources": [{"name": "a"}, {"name": "b"}]}) == (
            ["a", "b", "delta"],
            True,
        )
    finally:
        con.close()

    with ProjectStore(tmp_path / "norm_lm_inc") as st:
        st.initialize_layout("NormLmInc")
        ic = st.get_duckdb_cursor()
        try:
            ic.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c1', 'ns:1'); "
                "CREATE TABLE clusters_plain (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters_plain VALUES ('c1', '1'); "
                "CREATE TABLE edges_same_row (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR); "
                "INSERT INTO edges_same_row VALUES ('src_a', '1', 'src_a', '2'), ('src_b', '3', 'src_b', '4');"
            )
            st.write_config({**st.read_config(), "link_mode": "DEDUPE", "sources": [{"name": "a"}, {"name": "b"}]})
            assert incremental._detect_multisource(ic, st, "clusters_plain", "missing_edges") is False

            for ss_mode in ("DEDUPE", " dedupe_only ", None):
                st.write_config({**st.read_config(), "link_mode": ss_mode, "sources": [{"name": "a"}]})
                assert incremental._detect_multisource(ic, st, "clusters", "edges_same_row") is False

            st.write_config({**st.read_config(), "link_mode": "LINK", "sources": [{"name": "a"}, {"name": "b"}]})
            assert incremental._detect_multisource(ic, st, "clusters_plain", "missing_edges") is True
        finally:
            ic.close()


def test_run_cluster_job_normalizes_link_mode_to_single_best_links(tmp_path: Path) -> None:
    """Verify run_cluster_job selects single_best_links when cfg['link_mode'] is unnormalized 'LINK'."""
    with ProjectStore(tmp_path / "link_norm_proj") as st:
        st.initialize_layout("LinkNormProj")
        with st.uow() as s:
            s.add(Job(id="j_link_norm", kind="cluster", status="running"))
        st.write_config({**st.read_config(), "link_mode": "LINK", "sources": [{"name": "a"}, {"name": "b"}]})
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE src_a (unique_id VARCHAR); INSERT INTO src_a VALUES ('a1'), ('a2'); "
                "CREATE TABLE src_b (unique_id VARCHAR); INSERT INTO src_b VALUES ('b1'); "
                "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
                "INSERT INTO scored_pairs VALUES ('src_a', 'a1', 'src_b', 'b1', 10.0), ('src_a', 'a2', 'src_b', 'b1', 5.0);"
            )
        finally:
            con.close()

        runner.run_cluster_job(
            JobContext(
                "j_link_norm", "cluster", {"threshold_match_weight": 0.0, "model_version": "v1"}, st, threading.Event()
            )
        )

        chk = st.get_duckdb_cursor()
        try:
            cmap = dict(chk.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
            assert cmap["a:a1"] == cmap["b:b1"]
            assert cmap["a:a2"] != cmap["a:a1"]
        finally:
            chk.close()


def test_maybe_cache_edges_above_min_cancellation_and_v_tag_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _maybe_cache_edges_above_min re-raises cancellation/interrupts and isolates custom scored_dir keys from ancestor v* dirs."""
    with ProjectStore(tmp_path / "cache_iso") as st:
        st.initialize_layout("CacheIso")
        con = st.get_duckdb_cursor()
        try:
            run_a = tmp_path / "v99" / "run_a" / "scored.parquet"
            run_b = tmp_path / "v99" / "run_b" / "scored.parquet"
            run_a.parent.mkdir(parents=True)
            run_b.parent.mkdir(parents=True)
            con.execute(
                f"COPY (SELECT '1' AS unique_id_l, '2' AS unique_id_r, 3.0 AS match_weight) TO '{run_a.as_posix()}'"
            )
            con.execute(
                f"COPY (SELECT '1' AS unique_id_l, '3' AS unique_id_r, 4.0 AS match_weight) TO '{run_b.as_posix()}'"
            )
            ctx = JobContext("j_iso", "cluster", {"blocking_hash": "bh1", "model_version": "v1"}, st, threading.Event())
            sql_a = runner._maybe_cache_edges_above_min(
                con, f"SELECT * FROM read_parquet('{run_a.as_posix()}')", [run_a], 0.0, ctx
            )
            sql_b = runner._maybe_cache_edges_above_min(
                con, f"SELECT * FROM read_parquet('{run_b.as_posix()}')", [run_b], 0.0, ctx
            )
            assert con.execute(f"SELECT unique_id_r FROM ({sql_a})").fetchall() == [("2",)]
            assert con.execute(f"SELECT unique_id_r FROM ({sql_b})").fetchall() == [("3",)]
            assert not any("v99" in p.name for p in st.cache_dir.glob("edges_*_above_min.parquet"))
            assert len(list(st.cache_dir.glob("edges_*_v1_above_min.parquet"))) == 2

            std_pq = tmp_path / "v99" / "proj" / "pairs" / "bh_std" / "scored" / "v2" / "part.parquet"
            std_pq.parent.mkdir(parents=True)
            con.execute(
                f"COPY (SELECT '1' AS unique_id_l, '4' AS unique_id_r, 5.0 AS match_weight) TO '{std_pq.as_posix()}'"
            )
            sql_std = runner._maybe_cache_edges_above_min(
                con, f"SELECT * FROM read_parquet('{std_pq.as_posix()}')", [std_pq], 0.0, None
            )
            assert "edges_bh_std_v2_above_min.parquet" in sql_std

            uncached_pq = tmp_path / "v99" / "uncached" / "part.parquet"
            uncached_pq.parent.mkdir(parents=True)
            con.execute(
                f"COPY (SELECT '1' AS unique_id_l, '5' AS unique_id_r, 5.0 AS match_weight) TO '{uncached_pq.as_posix()}'"
            )
            for exc_cls, msg in ((JobCancelledException, "cancelled"), (duckdb.InterruptException, "interrupted")):
                with monkeypatch.context() as mp:
                    mp.setattr(
                        sqlutil,
                        "copy_parquet_atomic",
                        lambda *_a, _c=exc_cls, _m=msg, **_kw: (_ for _ in ()).throw(_c(_m)),
                    )
                    with pytest.raises(exc_cls, match=msg):
                        runner._maybe_cache_edges_above_min(
                            con, f"SELECT * FROM read_parquet('{uncached_pq.as_posix()}')", [uncached_pq], 0.0, ctx
                        )
        finally:
            con.close()


def test_one_to_one_clustering_all_ties_methods() -> None:
    """Verify cluster_single_best_links_standalone handles drop, lowest_id, highest_weight (even >54), random, and rejects invalid ties_method."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE sbl_n (unique_id INT); INSERT INTO sbl_n VALUES (1), (2), (3), (4); "
            "CREATE TABLE sbl_eq (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); "
            "INSERT INTO sbl_eq VALUES (1, 2, 5.0), (1, 3, 5.0); "
            "CREATE TABLE sbl_sat (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); "
            "INSERT INTO sbl_sat VALUES (1, 2, 60.0), (1, 3, 70.0), (2, 4, 60.0);"
        )
        splink_cluster.cluster_single_best_links_standalone(con, "sbl_n", "sbl_eq", "out_drop", ties_method="drop")
        assert len({r[1] for r in con.execute("SELECT unique_id, cluster_id FROM out_drop").fetchall()}) == 4

        splink_cluster.cluster_single_best_links_standalone(con, "sbl_n", "sbl_eq", "out_low", ties_method="lowest_id")
        low = dict(con.execute("SELECT unique_id, cluster_id FROM out_low").fetchall())
        assert low[1] == low[2]
        assert low[3] != low[1]

        splink_cluster.cluster_single_best_links_standalone(
            con, "sbl_n", "sbl_sat", "out_hw", ties_method="highest_weight"
        )
        hw = dict(con.execute("SELECT unique_id, cluster_id FROM out_hw").fetchall())
        assert hw[1] == hw[3]
        assert hw[2] == hw[4]
        assert hw[1] != hw[2]

        splink_cluster.cluster_single_best_links_standalone(con, "sbl_n", "sbl_sat", "out_drop_sat", ties_method="drop")
        ds = dict(con.execute("SELECT unique_id, cluster_id FROM out_drop_sat").fetchall())
        assert ds[1] == ds[3]
        assert ds[2] != ds[4]

        con.execute(
            "CREATE TABLE sbl_nodrop (unique_id INT); INSERT INTO sbl_nodrop VALUES (1), (2), (3); CREATE TABLE sbl_nd_e (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); INSERT INTO sbl_nd_e VALUES (1, 2, 60.0), (1, 3, 70.0);"
        )
        splink_cluster.cluster_single_best_links_standalone(con, "sbl_nodrop", "sbl_nd_e", "out_nd", ties_method="drop")
        nd = dict(con.execute("SELECT unique_id, cluster_id FROM out_nd").fetchall())
        assert nd[1] == nd[3]
        assert nd[2] != nd[1]

        splink_cluster.cluster_single_best_links_standalone(con, "sbl_n", "sbl_eq", "out_rnd", ties_method="random")
        rnd = dict(con.execute("SELECT unique_id, cluster_id FROM out_rnd").fetchall())
        assert len(set(rnd.values())) == 3

        with pytest.raises(ValueError, match="Unsupported ties_method"):
            splink_cluster.cluster_single_best_links_standalone(
                con, "sbl_n", "sbl_eq", "out_bad", ties_method="unknown_mode"
            )
    finally:
        con.close()


def test_sbl_seed_sensitive_random_and_highest_weight_vs_lowest_id() -> None:
    """Verify seed-sensitive random SBL tie-breaking, highest_weight b DESC vs lowest_id b ASC, and runner seed forwarding."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE sbl_tie_n (unique_id INT); INSERT INTO sbl_tie_n SELECT range FROM range(1, 11); "
            "CREATE TABLE sbl_tie_e (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); "
            "INSERT INTO sbl_tie_e SELECT 1, range, 5.0 FROM range(2, 11);"
        )
        splink_cluster.cluster_single_best_links_standalone(
            con, "sbl_tie_n", "sbl_tie_e", "out_low", ties_method="lowest_id"
        )
        splink_cluster.cluster_single_best_links_standalone(
            con, "sbl_tie_n", "sbl_tie_e", "out_hw", ties_method="highest_weight"
        )
        low_map = dict(con.execute("SELECT unique_id, cluster_id FROM out_low").fetchall())
        hw_map = dict(con.execute("SELECT unique_id, cluster_id FROM out_hw").fetchall())
        assert [u for u, c in low_map.items() if c == low_map[1] and u != 1] == [2]
        assert [u for u, c in hw_map.items() if c == hw_map[1] and u != 1] == [10]

        partners_by_seed: dict[int, int] = {}
        for s in (1, 2, 7, 42):
            splink_cluster.cluster_single_best_links_standalone(
                con, "sbl_tie_n", "sbl_tie_e", f"out_r_{s}", ties_method="random", seed=s
            )
            rmap = dict(con.execute(f"SELECT unique_id, cluster_id FROM out_r_{s}").fetchall())
            partners_by_seed[s] = next(u for u, c in rmap.items() if c == rmap[1] and u != 1)
        assert len(set(partners_by_seed.values())) >= 2

        splink_cluster.cluster_single_best_links_standalone(
            con, "sbl_tie_n", "sbl_tie_e", "out_r_42_b", ties_method="random", seed=42
        )
        rmap_b = dict(con.execute("SELECT unique_id, cluster_id FROM out_r_42_b").fetchall())
        assert next(u for u, c in rmap_b.items() if c == rmap_b[1] and u != 1) == partners_by_seed[42]

        runner.cluster_predictions(
            con,
            scored_table="sbl_tie_e",
            threshold_match_weight=0.0,
            output_table="out_run_s",
            single_best_links=True,
            input_tables=["sbl_tie_n"],
            ties_method="random",
            cfg={"seed": 7},
        )
        run_map = dict(con.execute("SELECT unique_id, cluster_id FROM out_run_s").fetchall())
        assert next(u for u, c in run_map.items() if c == run_map[1] and u != 1) == partners_by_seed[7]
    finally:
        con.close()


def test_multisource_sbl_ignores_within_source_edges_and_preserves_3source_links() -> None:
    """Verify multi-source 1:1 single_best_links ignores intra-source edges instead of falling back to 2-source mode."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE src_a (unique_id VARCHAR); INSERT INTO src_a VALUES ('1'), ('2'); "
            "CREATE TABLE src_b (unique_id VARCHAR); INSERT INTO src_b VALUES ('1'); "
            "CREATE TABLE src_c (unique_id VARCHAR); INSERT INTO src_c VALUES ('1'); "
            "CREATE TABLE sc_lad (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO sc_lad VALUES ('a', '1', 'a', '2', 9.0), ('a', '1', 'b', '1', 8.0), ('b', '1', 'c', '1', 8.0);"
        )
        sm = runner.cluster_predictions(
            con,
            scored_table="sc_lad",
            threshold_match_weight=0.0,
            output_table="cl_lad_sbl",
            single_best_links=True,
            input_tables=["src_a", "src_b", "src_c"],
        )
        cmap = dict(con.execute("SELECT unique_id, cluster_id FROM cl_lad_sbl").fetchall())
        assert sm.total_records == 4
        assert cmap["a:1"] == cmap["b:1"] == cmap["c:1"]
        assert cmap["a:2"] != cmap["a:1"]

        con.execute(
            "CREATE TABLE pfx_nodes (unique_id VARCHAR); INSERT INTO pfx_nodes VALUES ('a:1'), ('a:2'), ('b:1'), ('c:1'); "
            "CREATE TABLE pfx_edges (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO pfx_edges VALUES ('a:1', 'a:2', 9.0), ('a:1', 'b:1', 8.0), ('b:1', 'c:1', 8.0);"
        )
        splink_cluster.cluster_single_best_links_standalone(con, "pfx_nodes", "pfx_edges", "cl_pfx_sbl")
        pmap = dict(con.execute("SELECT unique_id, cluster_id FROM cl_pfx_sbl").fetchall())
        assert pmap["a:1"] == pmap["b:1"] == pmap["c:1"]
        assert pmap["a:2"] != pmap["a:1"]
    finally:
        con.close()


def _bruteforce_bipartite_max_excess(
    n_left: int, adj: dict[int, list[tuple[int, float]]], idx: int, used_mask: int, memo: dict[tuple[int, int], float]
) -> float:
    if idx >= n_left:
        return 0.0
    key = (idx, used_mask)
    if key in memo:
        return memo[key]
    best = _bruteforce_bipartite_max_excess(n_left, adj, idx + 1, used_mask, memo)
    for r_i, w in adj.get(idx, ()):
        bit = 1 << r_i
        if not (used_mask & bit):
            cand = w + _bruteforce_bipartite_max_excess(n_left, adj, idx + 1, used_mask | bit, memo)
            if cand > best:
                best = cand
    memo[key] = best
    return best


@st.composite
def _bipartite_graph_case(draw: st.DrawFn) -> tuple[int, int, float, list[tuple[int, int, float]]]:
    n_l = draw(st.integers(min_value=1, max_value=6))
    n_r = draw(st.integers(min_value=1, max_value=6))
    tau = draw(st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False, width=32))
    pairs = [(i, j) for i in range(n_l) for j in range(n_r)]
    chosen = draw(st.lists(st.sampled_from(pairs), min_size=1, max_size=min(len(pairs), 12), unique=True))
    edges = [
        (i, j, tau + draw(st.floats(min_value=0.0, max_value=15.0, allow_nan=False, allow_infinity=False, width=32)))
        for i, j in chosen
    ]
    return n_l, n_r, tau, edges


def test_bipartite_sbl_augmenting_path_counterexamples_and_hairball_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 2-source exact matching beats greedy on 6-10-6, keeps 10 over 1+1 on 1-10-1, handles negative tau, and honors hairball fallback."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE bp_n (source_dataset VARCHAR, unique_id VARCHAR); INSERT INTO bp_n VALUES ('a','1'),('a','2'),('b','1'),('b','2'); "
            "CREATE TABLE bp_aug (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO bp_aug VALUES ('a','1','b','1',6.0),('b','1','a','2',10.0),('a','2','b','2',6.0); "
            "CREATE TABLE bp_strong (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO bp_strong VALUES ('a','1','b','1',1.0),('b','1','a','2',10.0),('a','2','b','2',1.0); "
            "CREATE TABLE bp_neg (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO bp_neg VALUES ('a','1','b','1',-1.0),('b','1','a','2',-0.5),('a','2','b','2',-1.0);"
        )
        splink_cluster.cluster_single_best_links_standalone(con, "bp_n", "bp_aug", "o_aug", threshold_match_weight=0.0)
        m_aug = {
            (s, u): c for c, s, u in con.execute("SELECT cluster_id, source_dataset, unique_id FROM o_aug").fetchall()
        }
        assert m_aug[("a", "1")] == m_aug[("b", "1")]
        assert m_aug[("a", "2")] == m_aug[("b", "2")]
        assert m_aug[("a", "1")] != m_aug[("a", "2")]

        splink_cluster.cluster_single_best_links_standalone(
            con, "bp_n", "bp_strong", "o_strong", threshold_match_weight=0.0
        )
        m_str = {
            (s, u): c
            for c, s, u in con.execute("SELECT cluster_id, source_dataset, unique_id FROM o_strong").fetchall()
        }
        assert m_str[("a", "2")] == m_str[("b", "1")]
        assert m_str[("a", "1")] != m_str[("b", "1")]
        assert m_str[("b", "2")] != m_str[("a", "2")]

        splink_cluster.cluster_single_best_links_standalone(con, "bp_n", "bp_neg", "o_neg", threshold_match_weight=-2.0)
        m_neg = {
            (s, u): c for c, s, u in con.execute("SELECT cluster_id, source_dataset, unique_id FROM o_neg").fetchall()
        }
        assert m_neg[("a", "1")] == m_neg[("b", "1")]
        assert m_neg[("a", "2")] == m_neg[("b", "2")]
        assert m_neg[("a", "1")] != m_neg[("a", "2")]

        monkeypatch.setattr(splink_cluster, "_SBL_BIPARTITE_MAX_COMP_EDGES", 2)
        splink_cluster.cluster_single_best_links_standalone(con, "bp_n", "bp_aug", "o_fb", threshold_match_weight=0.0)
        m_fb = {
            (s, u): c for c, s, u in con.execute("SELECT cluster_id, source_dataset, unique_id FROM o_fb").fetchall()
        }
        assert m_fb[("a", "2")] == m_fb[("b", "1")]
        assert m_fb[("a", "1")] != m_fb[("b", "1")]
    finally:
        con.close()


@given(case=_bipartite_graph_case())
@settings(max_examples=capped_examples(40), deadline=None)
def test_bipartite_sbl_exact_matches_bruteforce_property(
    case: tuple[int, int, float, list[tuple[int, int, float]]],
) -> None:
    """Verify exact 2-source igraph bipartite matching matches brute-force optimal total excess weight on random 6x6 graphs."""
    n_l, n_r, tau, edges = case
    adj: dict[int, list[tuple[int, float]]] = {}
    edge_w: dict[tuple[str, str], float] = {}
    for i, j, w in edges:
        ex = max(w - tau, 0.0) + 1e-6
        adj.setdefault(i, []).append((j, ex))
        edge_w[(f"a:{i}", f"b:{j}")] = ex
    expected_opt = _bruteforce_bipartite_max_excess(n_l, adj, 0, 0, {})

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE bn (source_dataset VARCHAR, unique_id VARCHAR); CREATE TABLE be (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE);"
        )
        con.executemany(
            "INSERT INTO bn VALUES (?, ?)", [("a", str(i)) for i in range(n_l)] + [("b", str(j)) for j in range(n_r)]
        )
        con.executemany("INSERT INTO be VALUES (?, ?, ?, ?, ?)", [("a", str(i), "b", str(j), w) for i, j, w in edges])
        splink_cluster.cluster_single_best_links_standalone(
            con, "bn", "be", "b_out", ties_method="lowest_id", threshold_match_weight=tau
        )
        groups: dict[str, list[tuple[str, str]]] = {}
        for cid, src, uid in con.execute("SELECT cluster_id, source_dataset, unique_id FROM b_out").fetchall():
            groups.setdefault(str(cid), []).append((str(src), str(uid)))
    finally:
        con.close()

    achieved = 0.0
    for members in groups.values():
        assert len(members) <= 2
        if len(members) == 2:
            m_sorted = sorted(members)
            assert m_sorted[0][0] == "a"
            assert m_sorted[1][0] == "b"
            key = (f"a:{m_sorted[0][1]}", f"b:{m_sorted[1][1]}")
            assert key in edge_w
            achieved += edge_w[key]
    assert achieved == pytest.approx(expected_opt, rel=1e-5, abs=1e-5)


def test_discovery_cluster_summary_defaults_and_entity_tables(tmp_path: Path) -> None:
    """Verify ClusterSummary defaults and _discover_entity_input_tables filtering."""
    from fused_engine.cluster.runner import discovery

    cs = discovery.ClusterSummary(output_table="out_t")
    assert (cs.total_clusters, cs.singletons, cs.multi_record_clusters, cs.max_cluster_size, cs.total_records) == (
        0,
        0,
        0,
        0,
        0,
    )

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE e_ok (unique_id VARCHAR, name VARCHAR); "
            "CREATE TABLE e_other (unique_id VARCHAR, name VARCHAR); "
            "CREATE TABLE p_exact (unique_id_l VARCHAR, unique_id_r VARCHAR); "
            "CREATE TABLE p_extra (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "CREATE TABLE g_exact (src VARCHAR, dst VARCHAR); "
            "CREATE TABLE g_extra (src VARCHAR, dst VARCHAR, w DOUBLE);"
        )
        with ProjectStore(tmp_path / "disc_ent") as st:
            st.initialize_layout("DiscEnt")
            st.write_config({**st.read_config(), "sources": [{"name": "ok", "table": "e_ok"}]})
            ctx = JobContext("j_de", "cluster", {}, st, threading.Event())
            got = discovery._discover_entity_input_tables(
                con, ["e_ok", "p_exact", "p_extra", "g_exact", "g_extra", "missing_tbl"], ctx=ctx, cfg={}
            )
            assert got == ["e_ok"]
            assert discovery._discover_entity_input_tables(con, None, ctx=ctx, cfg=None) == ["e_ok"]
            assert discovery._discover_entity_input_tables(
                con,
                None,
                ctx=ctx,
                cfg={"link_mode": "link_and_dedupe", "sources": [{"name": "other", "table": "e_other"}]},
            ) == ["e_other"]
    finally:
        con.close()


def test_discovery_resolve_edges_cache_key_variants(tmp_path: Path) -> None:
    """Cover _resolve_edges_cache_key across idx==0/1, version dir positions, invalid v-tags, and sha256 hash."""
    import hashlib

    from fused_engine.cluster.runner import discovery

    with ProjectStore(tmp_path / "ck_proj") as st:
        st.initialize_layout("CkProj")
        ctx_v = JobContext("j_ck", "cluster", {"model_version": "2", "blocking_hash": "ovr_bh"}, st, threading.Event())
        ctx_no_bh = JobContext("j_ck2", "cluster", {"model_version": "v3"}, st, threading.Event())
        st_mem = ProjectStore(":memory:", in_memory=True)
        ctx_mem: Any = JobContext("j_mem", "cluster", {}, st_mem, threading.Event())
        ctx_mem.params = None

        p_idx0 = Path("pairs/bh0/scored/v12/part.parquet")
        assert discovery._resolve_edges_cache_key([p_idx0], None) == (None, "bh0", "v12")

        p_idx1 = Path("proj/pairs/bh1/scored/v12/part.parquet")
        assert discovery._resolve_edges_cache_key([p_idx1], None) == (Path("proj/cache"), "bh1", "v12")
        p_v2 = Path("proj/pairs/bh1/scored/v2/part.parquet")
        assert discovery._resolve_edges_cache_key([p_v2], None) == (Path("proj/cache"), "bh1", "v2")
        assert discovery._resolve_edges_cache_key([p_idx1], ctx_mem) == (Path("proj/cache"), "bh1", "v12")
        assert discovery._resolve_edges_cache_key([p_idx1], ctx_v) == (st.cache_dir, "ovr_bh", "v12")

        p_deep = Path("proj/pairs/bh_d/scored/sub/v15/part.parquet")
        assert discovery._resolve_edges_cache_key([p_deep], None) == (Path("proj/cache"), "bh_d", "v15")

        p_last_v = Path("proj/pairs/bh_l/scored/v99")
        assert discovery._resolve_edges_cache_key([p_last_v], ctx_no_bh) == (st.cache_dir, "bh_l", "v3")

        p_bad_tags = Path("proj/pairs/v77/scored/v/v1a/v\u0661/part.parquet")
        assert discovery._resolve_edges_cache_key([p_bad_tags], ctx_v) == (st.cache_dir, "ovr_bh", "v2")

        p_len3 = Path("pairs/bh3/scored")
        assert discovery._resolve_edges_cache_key([p_len3], None) == (None, "bh3", "v0001")
        assert discovery._resolve_edges_cache_key([p_idx0], ctx_v) == (st.cache_dir, "ovr_bh", "v12")
        assert discovery._resolve_edges_cache_key([Path("a/b/pairs/bh5/scored/v1/p.parquet")], None) == (
            Path("a/b/cache"),
            "bh5",
            "v1",
        )
        p_short = Path("a/pairs")
        exp_short = hashlib.sha256(p_short.as_posix().encode()).hexdigest()[:16]
        assert discovery._resolve_edges_cache_key([p_short], None) == (None, exp_short, "v0001")
        p_zeta = Path("a/pairs/bh/zeta/scored")
        exp_zeta = hashlib.sha256(p_zeta.as_posix().encode()).hexdigest()[:16]
        assert discovery._resolve_edges_cache_key([p_zeta], None) == (None, exp_zeta, "v0001")
        assert discovery._resolve_edges_cache_key(
            [Path("proj/pairs/bh1/scored/99/v\u06612/v2/part.parquet")], None
        ) == (Path("proj/cache"), "bh1", "v2")

        class _NoInMem:
            project_dir = tmp_path

        assert discovery._resolve_edges_cache_key(
            [p_idx0],
            JobContext("j_nim", "cluster", {}, _NoInMem(), threading.Event()),  # type: ignore[arg-type]
        ) == (None, "bh0", "v12")

        non_p = tmp_path / "other" / "file.parquet"
        exp_hash = hashlib.sha256(f"{non_p.as_posix()},{p_idx1.as_posix()}".encode()).hexdigest()[:16]
        assert discovery._resolve_edges_cache_key([non_p, p_idx1], ctx_no_bh) == (st.cache_dir, exp_hash, "v3")


def test_discovery_maybe_cache_edges_above_min_boundaries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover _maybe_cache_edges_above_min -2.0 boundary, cache hit/stale mtime, in-memory skip, and error/cancel handling."""
    import os

    from fused_engine.cluster.runner import discovery

    with ProjectStore(tmp_path / "cache_bnd") as st:
        st.initialize_layout("CacheBnd")
        con = st.get_duckdb_cursor()
        try:
            pq = st.pairs_dir / "bh1" / "scored" / "v1" / "part.parquet"
            pq.parent.mkdir(parents=True, exist_ok=True)
            con.execute(
                f"COPY (SELECT '1' AS unique_id_l, '2' AS unique_id_r, -2.0::DOUBLE AS match_weight UNION ALL SELECT '2','3',-2.1) TO '{pq.as_posix()}' (FORMAT PARQUET)"
            )
            base_sql = f"SELECT unique_id_l, unique_id_r, match_weight FROM read_parquet('{pq.as_posix()}')"
            ctx = JobContext("j_cb", "cluster", {"model_version": "v1"}, st, threading.Event())

            assert discovery._maybe_cache_edges_above_min(con, base_sql, [], 0.0, ctx) == base_sql
            assert discovery._maybe_cache_edges_above_min(con, base_sql, [pq], -2.1, ctx) == base_sql
            missing = st.pairs_dir / "bh1" / "scored" / "v1" / "missing.parquet"
            assert discovery._maybe_cache_edges_above_min(con, base_sql, [missing], 0.0, ctx) == base_sql

            st_mem = ProjectStore(":memory:", in_memory=True)
            ctx_mem: Any = JobContext("j_cm", "cluster", {}, st_mem, threading.Event())
            ctx_mem.params = None
            non_pairs_pq = tmp_path / "mem_plain.parquet"
            con.execute(
                f"COPY (SELECT '1' AS unique_id_l, '2' AS unique_id_r, 5.0::DOUBLE AS match_weight) TO '{non_pairs_pq.as_posix()}' (FORMAT PARQUET)"
            )
            assert discovery._maybe_cache_edges_above_min(con, base_sql, [non_pairs_pq], 0.0, ctx_mem) == base_sql

            res1 = discovery._maybe_cache_edges_above_min(con, base_sql, [pq], -2.0, ctx)
            assert res1 != base_sql
            assert con.execute(f"SELECT COUNT(*) FROM ({res1})").fetchone() == (1,)

            ec = st.cache_dir / "edges_bh1_v1_above_min.parquet"
            os.utime(pq, (1000.0, 1000.0))
            os.utime(ec, (2000.0, 2000.0))
            writes: list[Path] = []
            orig_cpa = sqlutil.copy_parquet_atomic

            def _spy_cpa(c: Any, sql: str, tgt: Path) -> None:
                writes.append(tgt)
                orig_cpa(c, sql, tgt)

            with monkeypatch.context() as mp:
                mp.setattr(sqlutil, "copy_parquet_atomic", _spy_cpa)
                discovery._maybe_cache_edges_above_min(con, base_sql, [pq], 0.0, ctx)
                assert writes == []
                os.utime(pq, (2000.0, 2000.0))
                discovery._maybe_cache_edges_above_min(con, base_sql, [pq], 0.0, ctx)
                assert writes == []
                os.utime(pq, (3000.0, 3000.0))
                discovery._maybe_cache_edges_above_min(con, base_sql, [pq], 0.0, ctx)
                assert writes == [ec]
                ec.unlink()
                os.utime(pq, (0.5, 0.5))
                discovery._maybe_cache_edges_above_min(con, base_sql, [pq], 0.0, ctx)
                assert writes == [ec, ec]
        finally:
            con.close()


def test_discovery_maybe_cache_edges_error_and_cancel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover _maybe_cache_edges_above_min error suppression vs cancellation re-raise."""
    from fused_engine.cluster.runner import discovery

    with ProjectStore(tmp_path / "cache_err") as st:
        st.initialize_layout("CacheErr")
        con = st.get_duckdb_cursor()
        try:
            pq = st.pairs_dir / "bh1" / "scored" / "v1" / "part.parquet"
            pq.parent.mkdir(parents=True, exist_ok=True)
            con.execute(
                f"COPY (SELECT '1' AS unique_id_l, '2' AS unique_id_r, 5.0::DOUBLE AS match_weight) TO '{pq.as_posix()}' (FORMAT PARQUET)"
            )
            base_sql = f"SELECT unique_id_l, unique_id_r, match_weight FROM read_parquet('{pq.as_posix()}')"
            ctx = JobContext("j_cb", "cluster", {"model_version": "v1"}, st, threading.Event())
            with monkeypatch.context() as mp:
                mp.setattr(sqlutil, "copy_parquet_atomic", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("io")))
                assert discovery._maybe_cache_edges_above_min(con, base_sql, [pq], 0.0, ctx) == base_sql
                ev = threading.Event()
                ev.set()
                ctx_c: Any = JobContext("j_cc", "cluster", {}, st, ev)
                ctx_c.params = None
                with pytest.raises(OSError, match="io"):
                    discovery._maybe_cache_edges_above_min(con, base_sql, [pq], 0.0, ctx_c)
        finally:
            con.close()


def test_discovery_build_nodes_materialize_and_stale_view(tmp_path: Path) -> None:
    """Cover _clustering_source_canon_map, _build_all_nodes_sql, _materialize_cluster_output, and _is_stale_scored_pairs_view."""
    from fused_engine.cluster.runner import discovery

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE src_a (unique_id VARCHAR); INSERT INTO src_a VALUES ('1'); "
            "CREATE TABLE src_b (unique_id VARCHAR); INSERT INTO src_b VALUES ('2'); "
            "CREATE TABLE ed_empty (id_l VARCHAR, id_r VARCHAR); "
            "CREATE TABLE ed_one (id_l VARCHAR, id_r VARCHAR); INSERT INTO ed_one VALUES ('1','2');"
        )
        _, eff_c = discovery._clustering_source_canon_map(con, ["", "src_a"], None)
        assert eff_c["a"] == "a"

        assert discovery._build_all_nodes_sql(con, [], None) == (None, False, False)
        _, ms_emp, _ = discovery._build_all_nodes_sql(con, ["src_a", "src_b"], "SELECT * FROM ed_empty")
        assert ms_emp is True
        _, ms_one, _ = discovery._build_all_nodes_sql(con, ["src_a", "src_b"], "SELECT * FROM ed_one")
        assert ms_one is False
        n_id_sql, _, _ = discovery._build_all_nodes_sql(con, [], "SELECT * FROM ed_one")
        assert n_id_sql is not None
        assert {r[0] for r in con.execute(n_id_sql).fetchall()} == {"1", "2"}

        assert discovery._is_stale_scored_pairs_view(con, "") is False
        assert discovery._is_stale_scored_pairs_view(con, "bh1") is False
        con.execute("CREATE VIEW scored_pairs AS SELECT * FROM ed_one")
        assert discovery._is_stale_scored_pairs_view(con, "bh1") is False
    finally:
        con.close()

    with ProjectStore(tmp_path / "mat_out") as st:
        st.initialize_layout("MatOut")
        ctx = JobContext("j_mo", "cluster", {}, st, threading.Event())
        mcon = st.get_duckdb_cursor()
        try:
            discovery._materialize_cluster_output(
                mcon, "_fused_job_clusters_v", "SELECT 'c1' AS cluster_id, '1' AS unique_id", ctx
            )
            assert mcon.execute("SELECT COUNT(*) FROM _fused_job_clusters_v").fetchone() == (1,)
            discovery._materialize_cluster_output(mcon, "clusters", "SELECT 'c1' AS cluster_id, '1' AS unique_id", ctx)
            for p in st.temp_dir.glob("_fused_clusters_*.parquet"):
                p.unlink()
            discovery._materialize_cluster_output(mcon, "clusters", "SELECT 'c2' AS cluster_id, '2' AS unique_id", ctx)
            assert mcon.execute("SELECT cluster_id FROM clusters").fetchone() == ("c2",)
            discovery._materialize_cluster_output(
                mcon, "_fused_job_clusters_inmem", "SELECT 'c3' AS cluster_id, '3' AS unique_id", None
            )
            loc_t = mcon.execute(
                "SELECT table_type FROM information_schema.tables WHERE table_name = '_fused_job_clusters_inmem'"
            ).fetchone()
            assert loc_t == ("LOCAL TEMPORARY",)
        finally:
            mcon.close()


def test_discovery_store_version_and_scored_input_edge_cases(tmp_path: Path) -> None:
    """Cover _resolve_store_model_version, _discover_custom_scored_dir files, _discover_pairs_root_scored v10>v2, and cfg scored_dir."""
    from fused_engine.cluster.runner import discovery

    class _MockStore:
        def __init__(self, mv: Any) -> None:
            self._mv = mv

        def get_active_or_latest_model(self) -> Any:
            return self._mv

    class _MV:
        def __init__(self, version: str) -> None:
            self.version = version

    assert discovery._resolve_store_model_version(_MockStore(_MV("v7")), None) == "v7"
    assert discovery._resolve_store_model_version(_MockStore(_MV("")), {"active_model_version": "4"}) == "v4"
    assert discovery._resolve_store_model_version(_MockStore(None), None) is None

    with ProjectStore(tmp_path / "disc_edge") as st:
        st.initialize_layout("DiscEdge")
        bad_file = tmp_path / "bad.txt"
        bad_file.write_text("not parquet", encoding="utf-8")
        assert discovery._discover_custom_scored_dir(bad_file, set(), None, "v1") == (None, "v1")
        empty_dir = tmp_path / "empty_sc"
        empty_dir.mkdir()
        assert discovery._discover_custom_scored_dir(empty_dir, set(), None, "v1") == (None, "v1")

        con = duckdb.connect(":memory:")
        try:
            single_pq = tmp_path / "single.parquet"
            con.execute(
                f"COPY (SELECT '1' AS unique_id_l, '2' AS unique_id_r, 5.0 AS match_weight) TO '{single_pq.as_posix()}'"
            )
            assert discovery._discover_custom_scored_dir(single_pq, set(), None, "v1") == ([single_pq], "v1")

            for vd in ("v2", "v10"):
                d = st.pairs_dir / "bh1" / "scored" / vd
                d.mkdir(parents=True, exist_ok=True)
                con.execute(
                    f"COPY (SELECT '1' AS unique_id_l, '2' AS unique_id_r, 5.0 AS match_weight) TO '{(d / 'p.parquet').as_posix()}'"
                )
        finally:
            con.close()

        assert discovery._discover_pairs_root_scored(
            st.pairs_dir, {"active_blocking_hash": "missing_bh"}, set(), {}, "v1"
        ) == (None, "v1")
        p_latest, mv_latest = discovery._discover_pairs_root_scored(
            st.pairs_dir, {"active_blocking_hash": "bh1"}, set(), {}, "v1"
        )
        assert mv_latest == "v10"
        assert p_latest is not None
        assert "v10" in p_latest[0].parts

        ctx = JobContext("j_cfg", "cluster", {}, st, threading.Event())
        p_v2_fb, mv_v2_fb = discovery._discover_job_scored_input(ctx, {"active_blocking_hash": "bh1"}, {}, "v2")
        assert mv_v2_fb == "v2"
        assert p_v2_fb is not None
        assert "v2" in p_v2_fb[0].parts

        with st.uow() as s:
            s.add(ModelVersion(version="v1", kind="em", applied=False, threshold_weight=0.0, settings_json={}))
        assert discovery._resolve_store_model_version(st, None) == "v1"

        p_cfg, _ = discovery._discover_job_scored_input(ctx, {"scored_dir": str(single_pq)}, {}, "")
        assert p_cfg == [single_pq]


def test_mlcl_parse_token_quarantine_and_load_rows_unit(tmp_path: Path) -> None:
    """Cover _parse_holdout_pair_token, _collect_holdout_round_quarantine, and _load_mlcl_label_rows edge cases."""
    from fused_engine.cluster.runner import mlcl
    from fused_engine.storage.models import Label, LabelSet, ReviewRound

    ks = {"a", "default"}
    assert mlcl._parse_holdout_pair_token("a:::1:::b:::2:::extra", ks) == ("a", "1", "b", "2:::extra")
    assert mlcl._parse_holdout_pair_token(":::1::::::2", ks) == ("default", "1", "default", "2")
    assert mlcl._parse_holdout_pair_token("1:2:3", ks) is None
    assert mlcl._parse_holdout_pair_token("single", ks) is None

    assert mlcl._load_mlcl_label_rows(None, ks) == []
    assert mlcl._load_mlcl_label_rows(object(), ks) == []

    with ProjectStore(tmp_path / "mlcl_unit") as st:
        st.initialize_layout("MlclUnit")
        with st.uow() as s:
            s.add_all(
                [
                    ModelVersion(version="v1", kind="em", applied=True, threshold_weight=0.0, settings_json={}),
                    LabelSet(id="ls_h", name="h", kind="human"),
                    LabelSet(id="ls_ho", name="ho", kind="holdout"),
                ]
            )
            s.flush()
            s.add_all(
                [
                    ReviewRound(
                        id="rr_z",
                        label_set_id="ls_h",
                        model_in_version="v1",
                        status="completed",
                        record_ids_json=["1:2"],
                        metrics_delta_json={"kind": "z_other"},
                    ),
                    ReviewRound(
                        id="rr_ho_act",
                        label_set_id="ls_ho",
                        model_in_version="v1",
                        status="active",
                        record_ids_json=["3:4"],
                        metrics_delta_json={"kind": "holdout_4band"},
                    ),
                ]
            )
            s.flush()
            s.add(
                Label(
                    id="l_norm",
                    label_set_id="ls_h",
                    round_id="rr_z",
                    uid_l="1",
                    uid_r="2",
                    src_l="a",
                    src_r="a",
                    clerical_match_score=0.0,
                    reviewer="r",
                    queue_source="al",
                )
            )
            s.add(
                Label(
                    id="l_ho_zero",
                    label_set_id="ls_ho",
                    uid_l="5",
                    uid_r="6",
                    src_l="a",
                    src_r="a",
                    clerical_match_score=0.0,
                    reviewer="r",
                    queue_source="al",
                )
            )
        rows = mlcl._load_mlcl_label_rows(st, ks)
        assert ("a", "1", "a", "2", 0.0, False) in rows
        assert ("a", "5", "a", "6", -1.0, True) in rows
        assert ("default", "3", "default", "4", -1.0, True) in rows
        assert ("default", "1", "default", "2", 0.0, False) not in rows


def test_mlcl_canon_endpoint_split_and_resolve_store(tmp_path: Path) -> None:
    """Cover _canon_label_endpoint, _split_mlcl_pairs, and resolve_store_mlcl_pairs branches."""
    from fused_engine.cluster.runner import mlcl
    from fused_engine.storage.models import Label, LabelSet

    eff = {"alias_a": "a", "a": "a", "b": "b"}
    assert mlcl._canon_label_endpoint("a:b:c", "z_src", eff, has_ms=True) == ("z_src:a:b:c", "z_src")
    assert mlcl._canon_label_endpoint("alias_a:9", "", eff, has_ms=True) == ("a:9", "a")
    assert mlcl._canon_label_endpoint("x:9", "a", eff, has_ms=True) == ("a:x:9", "a")

    cl_p, ml_p = mlcl._split_mlcl_pairs(
        [
            ("a", "1", "a", "1", 1.0, False),
            ("a", "2", "a", "3", -1.0, False),
            ("a", "4", "a", "5", 2.0, False),
            ("a", "6", "a", "7", 0.5, False),
            ("a", "8", "a", "9", 1.0, False),
        ],
        eff,
        has_ms=True,
        require_cross_src=False,
    )
    assert cl_p == []
    assert ml_p == [("a:8", "a:9")]

    with ProjectStore(tmp_path / "mlcl_res") as st:
        st.initialize_layout("MlclRes")
        with st.uow() as s:
            s.add(LabelSet(id="ls_r", name="h", kind="human"))
            s.flush()
            s.add(
                Label(
                    id="lr1",
                    label_set_id="ls_r",
                    uid_l="1",
                    uid_r="2",
                    src_l="alias_a",
                    src_r="alias_a",
                    clerical_match_score=1.0,
                    reviewer="r",
                    queue_source="al",
                )
            )
        cl_r, ml_r = mlcl.resolve_store_mlcl_pairs(
            st, {"alias_a": "a"}, has_ms=False, use_sbl=True, eff_cfg={"link_mode": "link_only"}
        )
        assert cl_r == []
        assert ml_r == [("1", "2")]


def test_mlcl_apply_constraints_weight_formula_and_repair_cc(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify exact ML boosted weight formula and _repair_cc_cannot_links edge weights and filtering."""
    from fused_engine.cluster.runner import mlcl

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TEMP TABLE _fused_clustering_edges (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
            "CREATE TEMP TABLE src_n (unique_id VARCHAR); INSERT INTO src_n VALUES ('1'),('2'),('3');"
        )
        all_sql = "SELECT unique_id FROM src_n"
        with monkeypatch.context() as mp:
            mp.setattr(mlcl, "_resolve_human_mlcl_pairs", lambda *_a, **_kw: ([], [("1", "2")]))
            mlcl._apply_human_mlcl_constraints(con, None, None, {}, 5.0, has_ms=False, use_sbl=False, eff_cfg=None)
            assert con.execute("SELECT COUNT(*) FROM _fused_clustering_edges").fetchone() == (0,)

            mlcl._apply_human_mlcl_constraints(
                con, None, all_sql, {}, float("nan"), has_ms=False, use_sbl=False, eff_cfg=None
            )
            row0 = con.execute("SELECT match_weight FROM _fused_clustering_edges").fetchone()
            assert row0 is not None
            assert row0[0] == pytest.approx(100000.0)

            con.execute(
                "DELETE FROM _fused_clustering_edges; INSERT INTO _fused_clustering_edges VALUES ('2','3',-1.0,0.4);"
            )
            mlcl._apply_human_mlcl_constraints(con, None, all_sql, {}, -1.0, has_ms=False, use_sbl=False, eff_cfg=None)
            neg_row = con.execute(
                "SELECT match_weight FROM _fused_clustering_edges WHERE unique_id_l = '1' AND unique_id_r = '2'"
            ).fetchone()
            assert neg_row is not None
            assert neg_row[0] == pytest.approx(100000.0)

            con.execute(
                "DELETE FROM _fused_clustering_edges; INSERT INTO _fused_clustering_edges VALUES ('2','3',10.0,0.99);"
            )
            mlcl._apply_human_mlcl_constraints(con, None, all_sql, {}, 5.0, has_ms=False, use_sbl=False, eff_cfg=None)
            ml_row = con.execute(
                "SELECT match_weight FROM _fused_clustering_edges WHERE unique_id_l = '1' AND unique_id_r = '2'"
            ).fetchone()
            assert ml_row is not None
            assert ml_row[0] == pytest.approx(100015.0)

        con.execute(
            "CREATE OR REPLACE TEMP TABLE _fused_cc_nodes AS SELECT 'c1' AS cluster_id, u AS node_id FROM (VALUES ('1'),('2'),('3')) t(u); "
            "CREATE OR REPLACE TEMP TABLE _fused_clustering_edges AS "
            "SELECT '1' AS unique_id_l, '2' AS unique_id_r, 6.0::DOUBLE AS match_weight, 0.99::DOUBLE AS match_probability "
            "UNION ALL SELECT '2', '3', 4.0::DOUBLE, 0.95::DOUBLE;"
        )
        seen_calls: list[tuple[set[tuple[str, str]], set[tuple[str, str]], list[tuple[str, str, float]]]] = []

        def _spy_apply(
            groups: list[list[str]],
            ml_in: set[tuple[str, str]],
            cl_in: set[tuple[str, str]],
            edges: list[tuple[str, str, float]],
        ) -> list[list[str]]:
            seen_calls.append((set(ml_in), set(cl_in), list(edges)))
            return [["1", "2"], ["3"]]

        with monkeypatch.context() as mp:
            mp.setattr(mlcl, "_apply_constraints", _spy_apply)
            mlcl._repair_cc_cannot_links(
                con, [("1", "3"), ("1", "1"), ("1", "99")], [("1", "2"), ("1", "3")], threshold_match_weight=5.0
            )
            assert seen_calls == [({("1", "2")}, {("1", "3")}, [("1", "2", 2.0), ("2", "3", 1.0)])]
            seen_calls.clear()
            con.execute(
                "CREATE OR REPLACE TEMP TABLE _fused_cc_nodes AS SELECT 'c1' AS cluster_id, u AS node_id FROM (VALUES ('1'),('2'),('3')) t(u);"
            )
            mlcl._repair_cc_cannot_links(con, [("1", "3")], [], threshold_match_weight=None)
            assert seen_calls == [(set(), {("1", "3")}, [("1", "2", 7.0), ("2", "3", 5.0)])]
    finally:
        con.close()


def test_discovery_remaining_branches_and_version_edge_cases(tmp_path: Path) -> None:
    """Cover _replace_view_atomic table drop, stage unlink, sqlite session fallback, nested v-tags, and _NoInMem store."""
    from fused_engine.cluster.runner import discovery

    with ProjectStore(tmp_path / "disc_rem") as st:
        st.initialize_layout("DiscRem")
        con = st.get_duckdb_cursor()
        try:
            con.execute("CREATE TABLE rep_tbl AS SELECT 'old' AS cluster_id, '0' AS unique_id")

            class _MinCtx:
                store = st

            discovery._materialize_cluster_output(
                con,
                "rep_tbl",
                "SELECT 'c1' AS cluster_id, '1' AS unique_id",
                _MinCtx(),  # type: ignore[arg-type]
            )
            assert con.execute("SELECT cluster_id FROM rep_tbl").fetchone() == ("c1",)
            pqs1 = list(st.temp_dir.glob("_fused_clusters_rep_tbl_*.parquet"))
            assert len(pqs1) == 1
            discovery._materialize_cluster_output(
                con,
                "rep_tbl",
                "SELECT 'c2' AS cluster_id, '2' AS unique_id",
                _MinCtx(),  # type: ignore[arg-type]
            )
            assert not pqs1[0].exists()

            class _SqliteOnlyStore:
                in_memory = False
                project_dir = st.project_dir

                def get_sqlite_session(self) -> Any:
                    return st.get_sqlite_session()

            with st.uow() as s:
                s.add(ModelVersion(version="v4", kind="em", applied=True, threshold_weight=0.0, settings_json={}))
            assert discovery._resolve_store_model_version(_SqliteOnlyStore(), None) == "v4"

            for rel in ("sub/v10/p.parquet", "sub/v1/p.parquet", "v_custom/p.parquet"):
                p = st.pairs_dir / "bh_n" / "scored" / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                con.execute(
                    f"COPY (SELECT '1' AS unique_id_l, '2' AS unique_id_r, 5.0 AS match_weight) TO '{p.as_posix()}'"
                )
        finally:
            con.close()

        sc_root = st.pairs_dir / "bh_n" / "scored"
        sub_v10 = sc_root / "sub" / "v10" / "p.parquet"
        v_cust = sc_root / "v_custom" / "p.parquet"
        assert discovery._scope_versioned_parquets([sub_v10], sc_root, {"v10"}, None, "v1") == ([sub_v10], "v10")
        assert discovery._scope_versioned_parquets([v_cust], sc_root, {"v_custom"}, None, "v1") == ([v_cust], "v1")
        assert discovery._latest_scored_version_files([sub_v10], sc_root, {"v10"}, {}, "v1") == ([sub_v10], "v10")
        assert discovery._latest_scored_version_files([v_cust], sc_root, set(), {}, "v1") == ([v_cust], "v1")

        class _PlainProjStore:
            project_dir = st.project_dir

        ctx_plain = JobContext("j_pl", "cluster", {}, _PlainProjStore(), threading.Event())  # type: ignore[arg-type]
        sc_0001, mv_0001 = discovery._discover_job_scored_input(
            ctx_plain, {"active_blocking_hash": "bh_n"}, {}, "v0001"
        )
        assert mv_0001 == "v10"
        assert sc_0001 is not None
        assert "v10" in sc_0001[0].parts

        with duckdb.connect(":memory:") as wcon:
            p0 = sc_root / "v0000" / "p.parquet"
            p0.parent.mkdir(parents=True, exist_ok=True)
            wcon.execute(
                f"COPY (SELECT '1' AS unique_id_l, '2' AS unique_id_r, 5.0 AS match_weight) TO '{p0.as_posix()}'"
            )
        sc_0000, mv_0000 = discovery._discover_job_scored_input(
            ctx_plain, {"active_blocking_hash": "bh_n"}, {}, "v0000"
        )
        assert mv_0000 == "v0000"
        assert sc_0000 == [p0]


def test_mlcl_remaining_tokens_constraints_and_bigint_repair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover remaining mlcl.py branches: 2/4-part tokens, clerical/pre-aborted rounds, known_srcs union, BIGINT schemas, 1e308 inf."""
    from fused_engine.cluster.runner import mlcl
    from fused_engine.storage.models import Label, LabelSet, ReviewRound

    ks = {"a", "default"}
    assert mlcl._parse_holdout_pair_token("1:2", ks) == ("default", "1", "default", "2")
    assert mlcl._parse_holdout_pair_token("a:2", ks) is None
    assert mlcl._parse_holdout_pair_token("a:1:b:2", ks) == ("a", "1", "b", "2")
    assert mlcl._parse_holdout_pair_token("a:1:b:2:c", ks) is None
    assert mlcl._parse_holdout_pair_token("a::::b:::2", ks) is None
    assert mlcl._parse_holdout_pair_token("a:::1::::::2", ks) == ("a", "1", "default", "2")
    assert mlcl._parse_holdout_pair_token(":::1:::b:::2", ks) == ("default", "1", "b", "2")

    eff = {"alias_a": "a", "a": "a", "default": "default"}
    assert mlcl._canon_label_endpoint("ALIAS_A:9", "SRC_A", eff, has_ms=True) == ("a:9", "a")
    cl_rev, _ = mlcl._split_mlcl_pairs(
        [("a", "2", "a", "1", -1.0, True), ("a", "1", "a", "2", 0.0, False)], eff, has_ms=True, require_cross_src=False
    )
    assert cl_rev == []

    with ProjectStore(tmp_path / "mlcl_rem") as st:
        st.initialize_layout("MlclRem")
        with st.uow() as s:
            s.add_all(
                [
                    ModelVersion(version="v1", kind="em", applied=True, threshold_weight=0.0, settings_json={}),
                    LabelSet(id="ls_cl", name="cl", kind="clerical"),
                    LabelSet(id="ls_ho", name="ho", kind="holdout"),
                ]
            )
            s.flush()
            s.add(
                ReviewRound(
                    id="rr_pre",
                    label_set_id="ls_ho",
                    model_in_version="v1",
                    status="a_pre",
                    record_ids_json=["alias_a:1", "default:2", "13:14"],
                    metrics_delta_json={"kind": "holdout_4band"},
                )
            )
            s.flush()
            s.add_all(
                [
                    Label(
                        id="l_c",
                        label_set_id="ls_cl",
                        uid_l="11",
                        uid_r="12",
                        src_l="a",
                        src_r="a",
                        clerical_match_score=0.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                    Label(
                        id="l_k1",
                        label_set_id="ls_cl",
                        uid_l="alias_a",
                        uid_r="1",
                        src_l="",
                        src_r="",
                        clerical_match_score=1.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                    Label(
                        id="l_k2",
                        label_set_id="ls_cl",
                        uid_l="default",
                        uid_r="2",
                        src_l="",
                        src_r="",
                        clerical_match_score=1.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                ]
            )
        rows = mlcl._load_mlcl_label_rows(st, ks)
        assert ("a", "11", "a", "12", 0.0, False) in rows
        assert ("default", "13", "default", "14", -1.0, True) in rows
        _cl_k, ml_k = mlcl.resolve_store_mlcl_pairs(st, eff, has_ms=False, use_sbl=False, eff_cfg=None)
        assert ("1", "alias_a") in ml_k
        assert ("2", "default") in ml_k

    with duckdb.connect(":memory:") as con:
        con.execute(
            "CREATE TEMP TABLE _fused_clustering_edges (unique_id_l BIGINT, unique_id_r BIGINT, match_weight DOUBLE, match_probability DOUBLE); "
            "CREATE TEMP TABLE src_b (unique_id BIGINT); INSERT INTO src_b VALUES (1),(2),(3);"
        )
        with monkeypatch.context() as mp:
            mp.setattr(mlcl, "_resolve_human_mlcl_pairs", lambda *_a, **_kw: ([], [("1", "2")]))
            mlcl._apply_human_mlcl_constraints(
                con, None, "SELECT unique_id FROM src_b", {}, -5.0, has_ms=False, use_sbl=False, eff_cfg=None
            )
            assert con.execute("SELECT match_weight FROM _fused_clustering_edges").fetchone() == (
                pytest.approx(100005.0),
            )
            con.execute(
                "DELETE FROM _fused_clustering_edges; INSERT INTO _fused_clustering_edges VALUES (2, 3, 1e308, 1.0);"
            )
            mlcl._apply_human_mlcl_constraints(
                con, None, "SELECT unique_id FROM src_b", {}, 0.0, has_ms=False, use_sbl=False, eff_cfg=None
            )
            inf_w = con.execute("SELECT match_weight FROM _fused_clustering_edges WHERE unique_id_l = 1").fetchone()
            assert inf_w == (pytest.approx(100000.0),)

        con.execute(
            "CREATE OR REPLACE TEMP TABLE _fused_cc_nodes AS SELECT 10::BIGINT AS cluster_id, u::BIGINT AS node_id FROM (VALUES (1),(2),(3)) t(u); "
            "CREATE OR REPLACE TEMP TABLE _fused_clustering_edges AS SELECT 1::BIGINT AS unique_id_l, 2::BIGINT AS unique_id_r, 6.0::DOUBLE AS match_weight UNION ALL SELECT 2, 3, 4.0;"
        )
        with monkeypatch.context() as mp:
            mp.setattr(mlcl, "_apply_constraints", lambda *_a, **_kw: [["1", "2"], ["3"]])
            mlcl._repair_cc_cannot_links(
                con,
                [("3", "1"), ("1", "1"), ("1", "99")],
                [("1", "1"), ("1", "2"), ("1", "3")],
                threshold_match_weight=5.0,
            )
        assert set(con.execute("SELECT node_id, cluster_id FROM _fused_cc_nodes").fetchall()) == {
            (1, 1),
            (2, 1),
            (3, 3),
        }


def test_subgraph_topology_unit_boundaries() -> None:
    """Cover incremental_subgraph.topology SQL helpers, formatting, and bounds."""
    from fused_engine.cluster.incremental_subgraph import topology as topo_mod

    con = duckdb.connect(":memory:")
    try:
        uid_l_sql, uid_r_sql = topo_mod._existing_edge_uid_sql(
            {"source_dataset_l", "source_dataset_r"}, '"unique_id_l"', '"unique_id_r"', None, is_ms=True
        )
        con.execute(
            "CREATE TABLE e_t (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR)"
        )
        con.execute("INSERT INTO e_t VALUES (NULL, 'FOO:1', NULL, 'BAR:2')")
        assert con.execute(f"SELECT {uid_l_sql}, {uid_r_sql} FROM e_t e").fetchone() == ("foo:1", "bar:2")

        ov_sql = topo_mod._overlay_edges_select_sql(source_canon_map=None, is_ms=False, threshold_weight=0.0)
        assert "CAST(o.unique_id_l AS VARCHAR)" in ov_sql

        assert (
            topo_mod._format_topology_entry("c1", 2, 1, is_oversized=False, is_ktruss=False, conf=1.0)["density"] == 1.0
        )
        susp_none = topo_mod._format_suspicious_topology_item(
            {"cluster_id": "c1", "size": 25, "density": None}, hb_limit=500, hb_edge_limit=5000
        )
        assert susp_none is not None
        assert susp_none["density"] == 1.0
        susp_dens = topo_mod._format_suspicious_topology_item(
            {"cluster_id": "c1", "size": 4, "density": 0.3}, hb_limit=500, hb_edge_limit=5000
        )
        assert susp_dens is not None
        assert "Low internal density" in str(susp_dens["reason"])

        con.execute(
            "CREATE TABLE cl_top (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO cl_top VALUES ('c_sg', 's1'), ('c_pair', 'p1'), ('c_pair', 'p2'), ('c_big', 'b1'), ('c_big', 'b2'), ('c_big', 'b3');"
        )
        res = topo_mod.compute_incremental_cluster_topology(
            con,
            "cl_top",
            ["c_sg", "c_pair", "c_big"],
            existing_edges_table="missing_edges",
            hairball_node_cutoff=5,
            max_vertices=2,
        )
        assert res["c_sg"]["is_oversized_hairball"] is False
        assert res["c_pair"]["is_oversized_hairball"] is False
        assert res["c_big"]["n_edges"] == 0
        assert res["c_big"]["is_oversized_hairball"] is True
    finally:
        con.close()


def test_subgraph_cid_mapping_claiming_and_singletons() -> None:
    """Cover incremental_subgraph.cid_mapping claiming and singleton ID selection boundaries."""
    from fused_engine.cluster.incremental_subgraph import cid_mapping as cid_mod

    assert cid_mod._next_available_cid(["c1"], "c1", forbidden={"c1", "c1__s1"}) == "c1__s2"

    # _claim_multi_cids: skips 1-node, claims 2- and 3-node, prioritizes any(m == orig), then min(members), then comp
    comp_map = {
        "c_single": ["s1"],
        "c_z_self": ["b1", "b2"],
        "c_a_steal": ["a1", "a2", "a3"],
        "c_tie1": ["d1", "d2"],
        "c_tie2": ["e1", "e2"],
    }
    orig_map = {"b1": "b1", "a1": "b1", "d1": "shared_c", "e1": "shared_c"}
    claimed_multi, used_cids = cid_mod._claim_multi_cids(comp_map, orig_map, {"s1"}, reserved_cids=set())
    assert "c_single" not in claimed_multi
    assert claimed_multi["c_z_self"] == "b1"
    assert claimed_multi["c_a_steal"] == "a1"
    assert claimed_multi["c_tie1"] == "shared_c"
    assert claimed_multi["c_tie2"] == "e1"
    assert "shared_c" in used_cids

    # _claim_singleton_cid boundaries
    assert cid_mod._claim_singleton_cid("cx", [], {}, set(), set()) == "cx"
    assert cid_mod._claim_singleton_cid("cx", ["a", "b"], {}, set(), set()) == "cx"
    c_set = {"taken"}
    assert cid_mod._claim_singleton_cid("cs", ["u1"], {"u1": "u1"}, claimed=c_set, singleton_ids={"u1"}) == "u1"
    orig_hi = "".join(["z", "9"])
    orig_eq = "".join(["u", "2"])
    assert cid_mod._claim_singleton_cid("c2", ["u2"], {"u2": orig_eq}, claimed=c_set, singleton_ids={"u2"}) == "u2"
    assert cid_mod._claim_singleton_cid("c3", ["a1"], {"a1": orig_hi}, claimed=c_set, singleton_ids=set()) == orig_hi
    assert cid_mod._claim_singleton_cid("c4", ["z1"], {"z1": "a0"}, claimed=c_set, singleton_ids=set()) == "a0"
    assert cid_mod._claim_singleton_cid("c5", ["u3"], {"u3": "other"}, claimed=c_set, singleton_ids={"other"}) == "u3"


def test_subgraph_cid_mapping_hungarian_finalize_and_sql() -> None:
    """Cover incremental_subgraph.cid_mapping Hungarian pass, _finalize_subgraph_assignments, and SQL checks."""
    from fused_engine.cluster.incremental_subgraph import cid_mapping as cid_mod

    # _apply_hungarian_pass empty guards
    c2cid: dict[str, str] = {}
    cl_set: set[str] = set()
    cid_mod._apply_hungarian_pass([], {"c1": {"a"}}, c2cid, cl_set)
    cid_mod._apply_hungarian_pass([("cp", ["a"])], {}, c2cid, cl_set)
    assert c2cid == {}

    # _map_components_to_cids: in_job_new_cids + competing singletons
    mapped = cid_mod._map_components_to_cids(
        {"k_new": ["n1"], "k_ex_other": ["b1"], "k_ex_self": ["a1"], "k_pair": ["p1", "p2"]},
        node_to_orig_cid={"n1": "c_shared", "b1": "c_shared", "a1": "a1", "p1": "c_injob"},
        new_node_ids={"n1"},
        in_job_new_cids={"c_injob"},
    )
    assert mapped["k_ex_self"] == "a1"
    assert mapped["k_ex_other"] == "c_shared"
    assert mapped["k_new"] == "n1"
    assert mapped["k_pair"] == "c_injob"

    # _finalize_subgraph_assignments: missing cc_rows node, singleton, joined, merged vs unchanged
    fin = cid_mod._finalize_subgraph_assignments(
        [("u1", "k1"), ("u2", "k2"), ("u3", "k2")],
        [("u0", []), ("u1", []), ("u2", [])],
        {"u1": "u1", "u2": "old_c2", "u3": "old_c3"},
        new_node_ids={"u0", "u2"},
    )
    assert next(r for r in fin if r["unique_id"] == "u0")["status"] == "singleton"
    assert next(r for r in fin if r["unique_id"] == "u1")["status"] == "singleton"
    assert next(r for r in fin if r["unique_id"] == "u2")["status"] == "joined"
    assert any(r["unique_id"] == "u3" and r["status"] == "merged" for r in fin)
    assert not any(r["unique_id"] == "u1" and r["status"] == "merged" for r in fin)

    con = duckdb.connect(":memory:")
    try:
        assert cid_mod._fetch_untouched_colliding_cids(con, "missing_cl", {"c1"}, set()) == set()
        assert cid_mod._make_cid_exists_checker(con, "missing_cl") is None
        con.execute(
            "CREATE TABLE cl_chk (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO cl_chk VALUES ('c1','1'),('c2','2')"
        )
        assert cid_mod._fetch_untouched_colliding_cids(con, "cl_chk", set(), set()) == set()
        assert cid_mod._fetch_untouched_colliding_cids(con, "cl_chk", {"c1", "c2"}, set()) == {"c1", "c2"}
        assert cid_mod._fetch_untouched_colliding_cids(con, "cl_chk", {"c1", "c2"}, {"c1"}) == {"c2"}
        chk = cid_mod._make_cid_exists_checker(con, "cl_chk")
        assert chk is not None
        assert chk("c1") is True
        assert chk("c99") is False
        con.execute("INSERT INTO cl_chk VALUES ('c1__s1','3'),('c1__s2','4')")
        assert chk("c1__s1") is True
        assert chk("c1__s2") is True
        assert chk("c1__s3") is False
        # Cached after first __s scan: subsequent __s checks do not re-scan the table.
        con.execute("INSERT INTO cl_chk VALUES ('c1__s3','5')")
        assert chk("c1__s3") is False
    finally:
        con.close()


def test_subgraph_edges_unbacked_and_collect_real() -> None:
    """Cover _unbacked_cluster_edges and _collect_real_intra_cluster_edges boundaries."""
    from fused_engine.cluster.incremental_subgraph import edges as edges_mod

    assert edges_mod._unbacked_cluster_edges([]) == []
    assert edges_mod._unbacked_cluster_edges(["a"]) == []
    assert len(edges_mod._unbacked_cluster_edges([f"n{i}" for i in range(32)])) == 496
    assert len(edges_mod._unbacked_cluster_edges([f"n{i}" for i in range(33)])) == 33
    assert edges_mod._unbacked_cluster_edges(["a", "b", "c", "d"], max_clique=4) == [
        ("a", "b"),
        ("a", "c"),
        ("a", "d"),
        ("b", "c"),
        ("b", "d"),
        ("c", "d"),
    ]
    assert edges_mod._unbacked_cluster_edges(["a", "b", "c", "d"], max_clique=3) == [
        ("a", "b"),
        ("b", "c"),
        ("c", "d"),
        ("d", "a"),
    ]

    u1_copy = "".join(["A", ":1"])
    ex_by_uid: dict[str, list[dict[str, Any]]] = {
        "missing:9": [{"target_uid": "A:1", "match_weight": 5.0}],
        "A:1": [
            {"target_uid": u1_copy, "match_weight": 9.0},
            {"target_uid": "a:2"},
            {"target_uid": "a:2", "match_weight": 1.0000005},
            {"target_uid": "a:3", "match_weight": 1.0},
            {"target_uid": "a:4", "match_weight": 0.99},
            {"target_uid": "b:1", "match_weight": 5.0},
        ],
        "a:2": [{"target_uid": "a:1", "match_weight": 1.000002}],
        "b:1": [{"target_uid": "A:1", "match_weight": 5.0}],
    }
    cmp_to_node = {"a:1": "A:1", "a:2": "a:2", "a:3": "a:3", "a:4": "a:4", "b:1": "b:1"}
    orig_cid = {"A:1": "c1", "a:2": "c1", "a:3": "c1", "a:4": "c1", "b:1": "c2"}
    res_same = edges_mod._collect_real_intra_cluster_edges(
        ex_by_uid,
        cmp_to_node,
        node_to_orig_cid=orig_cid,
        src_canon_map={"a": "a", "b": "b"},
        is_ms=False,
        threshold_weight=1.0,
        same_cluster_only=True,
    )
    assert sorted(res_same) == [("A:1", "a:2", 1.000002), ("A:1", "a:3", 1.0)]
    res_def = edges_mod._collect_real_intra_cluster_edges(
        {"A:1": [{"target_uid": "a:2"}, {"target_uid": "b:1", "match_weight": 1.5}]},
        cmp_to_node,
        node_to_orig_cid=orig_cid,
        src_canon_map={"a": "a", "b": "b"},
        is_ms=False,
        threshold_weight=1.0,
    )
    assert sorted(res_def) == [("A:1", "a:2", 1.0 + 1e-6), ("A:1", "b:1", 1.5)]


def test_subgraph_edges_rebuild_non_rescored_and_lookup() -> None:
    """Cover _rebuild_rescored_cluster_edges, _load_non_rescored_cluster_edges, _fetch_touched_cluster_nodes_and_edges, and _lookup_intra_edge_weights."""
    from fused_engine.cluster.incremental_subgraph import edges as edges_mod

    con = duckdb.connect(":memory:")
    try:
        assert edges_mod._fetch_touched_cluster_nodes_and_edges(con, "missing_cl", {"c1"}) == ({}, [])
        con.execute("CREATE TABLE cl_e (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO cl_e VALUES ('c1','u1')")
        assert edges_mod._fetch_touched_cluster_nodes_and_edges(con, "cl_e", set()) == ({}, [])

        con.execute(
            "CREATE TABLE _fused_inc_edges_overlay (source_dataset_l VARCHAR, unique_id_l VARCHAR, qual_uid_l VARCHAR, "
            "source_dataset_r VARCHAR, unique_id_r VARCHAR, qual_uid_r VARCHAR, match_weight DOUBLE);"
        )
        # 10 backed nodes (b0..b9) + 1 cross-cluster node (x1 in c2) + 2 unbacked nodes (ub1, ub2) + 1 singleton cluster c_sg
        backed_ids = [f"b{i}" for i in range(10)]
        for i in range(9):
            con.execute(
                "INSERT INTO _fused_inc_edges_overlay VALUES ('d', ?, ?, 'd', ?, ?, ?)",
                [backed_ids[i], backed_ids[i], backed_ids[i + 1], backed_ids[i + 1], 0.0 if i == 0 else 2.0],
            )
        con.execute("INSERT INTO _fused_inc_edges_overlay VALUES ('d', 'b0', 'b0', 'd', 'x1', 'x1', 5.0)")
        con.execute("INSERT INTO _fused_inc_edges_overlay VALUES ('d', 'lo1', 'lo1', 'd', 'lo2', 'lo2', -5.0)")
        node_to_cid = {
            **dict.fromkeys(backed_ids, "c1"),
            "ub1": "c1",
            "ub2": "c1",
            "x1": "c2",
            "sg": "c_sg",
            "nb1": "c_nb",
            "nb2": "c_nb",
            "lo1": "c_lo",
            "lo2": "c_lo",
            "lo_ub": "c_lo",
        }
        non_res = edges_mod._load_non_rescored_cluster_edges(
            con,
            {
                "c1": [*backed_ids, "ub1", "ub2"],
                "c_sg": ["sg"],
                "c_nb": ["nb1", "nb2"],
                "c_lo": ["lo1", "lo2", "lo_ub"],
            },
            node_to_cid=node_to_cid,
            existing_edges_table="missing_scored",
            eff_uid_cols=(),
            src_canon_map={},
            is_ms=False,
            threshold_weight=0.0,
        )
        assert ("b0", "x1") not in non_res
        assert ("x1", "b0") not in non_res
        assert ("b0", "b1") in non_res
        assert ("nb1", "nb2") in non_res
        assert ("lo_ub", "lo1") in non_res
        ub1_anchors = {v if u == "ub1" else u for u, v in non_res if "ub1" in (u, v) and "ub2" not in (u, v)}
        assert len(ub1_anchors) == 8

        assert (
            edges_mod._rebuild_rescored_cluster_edges(
                con,
                {"c1": ["b0", "b1"]},
                node_to_cid=node_to_cid,
                rescored_cmp_uids={"b1"},
                existing_edges_table="missing_scored",
                eff_uid_cols=(),
                src_canon_map={},
                is_ms=False,
                threshold_weight=0.0,
            )
            == []
        )
        assert edges_mod._rebuild_rescored_cluster_edges(
            con,
            {"c1": ["b0", "b1", "b2"]},
            node_to_cid=node_to_cid,
            rescored_cmp_uids={"b2"},
            existing_edges_table="missing_scored",
            eff_uid_cols=(),
            src_canon_map={},
            is_ms=False,
            threshold_weight=0.0,
        ) == [("b0", "b1")]

        # _collect_subgraph_pending with is_ms=False + src_canon_map and NaN/missing match_weight
        tc, ni, pend = edges_mod._collect_subgraph_pending(
            [("n1", [{"target_uid": "a:1", "match_weight": float("nan")}, {"target_uid": "a:1"}])],
            {"A:1": "c1"},
            is_ms=False,
            source_canon_map={"a": "CanonA"},
        )
        assert tc == {"c1"}
        assert ni == {"n1"}
        assert pend == [("n1", "CanonA:1", "c1", 0.0)]

        # _append_missing_fallback_edges + _lookup_intra_edge_weights
        fb_out = edges_mod._append_missing_fallback_edges(
            [("b", "a", 3.0)],
            [("a", "b"), ("a", "c"), ("c", "d")],
            {"a", "b", "c", "d"},
            1.5,
            backed_nodes={"a", "b", "c"},
        )
        assert fb_out == [("b", "a", 3.0), ("c", "d", 1.5)]

        assert (
            edges_mod._lookup_intra_edge_weights(
                con, "missing_scored", [], {"b0": "c1"}, (), {}, is_ms=False, threshold_weight=0.0
            )
            == []
        )
        lw = edges_mod._lookup_intra_edge_weights(
            con,
            "missing_scored",
            [("b0", "b1")],
            {"b0": "c1", "b1": "c1"},
            (),
            {"d": "d"},
            is_ms=False,
            threshold_weight=0.0,
        )
        assert lw == [("b0", "b1", 0.0)]
    finally:
        con.close()


def test_subgraph_edges_mlcl_incoming_and_negative(tmp_path: Path) -> None:
    """Cover _norm_pair_key, _load_subgraph_mlcl_constraints, _apply_mlcl_*, _build_incoming_*, and _collect_subgraph_negative_edges."""
    from fused_engine.cluster.incremental_subgraph import edges as edges_mod
    from fused_engine.storage.models import Label, LabelSet

    assert edges_mod._norm_pair_key("A:2", "a:1", is_ms=False, src_canon_map={"a": "a"}) == ("a:1", "a:2")
    assert edges_mod._load_subgraph_mlcl_constraints(
        None, ["a:1"], is_ms=False, source_canon_map=None, is_link_only=False, cfg=None
    ) == (set(), [], [])
    cl_k, act_cl, act_ml = edges_mod._load_subgraph_mlcl_constraints(
        None,
        ["A:1", "A:2"],
        is_ms=False,
        source_canon_map={"a": "a"},
        is_link_only=False,
        cfg=None,
        preloaded_mlcl=([("a:2", "a:1"), ("a:1", "a:1")], [("a:1", "a:2"), ("a:2", "a:2")]),
    )
    assert cl_k == {("a:1", "a:1"), ("a:1", "a:2")}
    assert act_cl == [("A:1", "A:2")]
    assert act_ml == [("A:1", "A:2")]

    with ProjectStore(tmp_path / "sg_mlcl") as st:
        st.initialize_layout("SgMlcl")
        with st.uow() as s:
            s.add(LabelSet(id="ls1", name="h", kind="human"))
            s.flush()
            s.add(
                Label(
                    id="lbl1",
                    label_set_id="ls1",
                    uid_l="1",
                    uid_r="2",
                    src_l="a",
                    src_r="a",
                    clerical_match_score=1.0,
                    reviewer="r",
                    queue_source="al",
                )
            )
        _, _, ml_sbl = edges_mod._load_subgraph_mlcl_constraints(
            st, ["a:1", "a:2"], is_ms=True, source_canon_map={"a": "a"}, is_link_only=True, cfg=None
        )
        assert ml_sbl == []

    # _apply_mlcl_to_weighted_edges & _apply_mlcl_to_unweighted_edges
    assert edges_mod._apply_mlcl_to_weighted_edges(
        [("a", "b", 5.0), ("c", "d", 4.0)], {("a", "b")}, [], is_ms=False, source_canon_map=None, threshold_weight=0.0
    ) == [("c", "d", 4.0)]
    assert edges_mod._apply_mlcl_to_weighted_edges(
        [("a", "b", 10.0)], set(), [("c", "d")], is_ms=False, source_canon_map=None, threshold_weight=2.0
    ) == [("a", "b", 10.0), ("c", "d", 100018.0)]
    assert edges_mod._apply_mlcl_to_weighted_edges(
        [], set(), [("c", "d")], is_ms=False, source_canon_map=None, threshold_weight=-5.0
    ) == [("c", "d", 100005.0)]
    assert edges_mod._apply_mlcl_to_weighted_edges(
        [], set(), [("c", "d")], is_ms=False, source_canon_map=None, threshold_weight=10.0
    ) == [("c", "d", 100010.0)]
    assert edges_mod._apply_mlcl_to_unweighted_edges(
        [("a", "b"), ("c", "d")], {("a", "b")}, [], is_ms=False, source_canon_map=None
    ) == [("c", "d")]

    ex_n, inc_e, inc_w = edges_mod._build_incoming_subgraph_edges(
        [("n1", "a:1", "c1", 3.0), ("n2", "x:9", None, 2.0)], {"A:1": "c1"}, is_ms=False, source_canon_map={"a": "a"}
    )
    assert ex_n == {"A:1", "x:9"}
    assert inc_e == [("n1", "A:1"), ("n2", "x:9")]
    assert inc_w == [("n1", "A:1", 3.0), ("n2", "x:9", 2.0)]

    neg = edges_mod._collect_subgraph_negative_edges(
        {
            "unknown": [{"target_uid": "b", "match_weight": -3.0}],
            "a": [{}, {"target_uid": "a", "match_weight": -2.0}, {"target_uid": "b", "match_weight": -4.0}],
        },
        ["a", "b"],
        is_ms=False,
        source_canon_map=None,
    )
    assert neg == [("a", "b", -4.0)]


def test_subgraph_recluster_ml_blocks_and_cc_cl_splits() -> None:
    """Cover _build_consistent_ml_blocks, _split_cc_cluster_for_cl, and _enforce_cc_cl_splits."""
    from fused_engine.cluster.incremental_subgraph import recluster as rec_mod

    blocks = rec_mod._build_consistent_ml_blocks(
        [("a", "a"), ("d", "a"), ("a", "c"), ("a", "x"), ("y", "x"), ("z1", "z2")], [("z", "z"), ("x", "c")]
    )
    assert blocks["a"] == blocks["c"] == blocks["d"]
    assert blocks["x"] == blocks["y"] != blocks["a"]
    assert blocks["z1"] == blocks["z2"] != blocks["x"]

    blocks_chain = rec_mod._build_consistent_ml_blocks([("a", "b"), ("a", "c"), ("b", "c"), ("b", "d"), ("e", "f")], [])
    assert blocks_chain["a"] == blocks_chain["d"]
    assert blocks_chain["e"] == blocks_chain["f"] != blocks_chain["a"]

    # _split_cc_cluster_for_cl: same ML block for u & v, cn is None, distinct block, weight diffs & tie breaks
    w_adj: dict[str, dict[str, float]] = {
        "b1": {"u": 5.0, "v": 2.0},
        "b2": {"u": 2.0, "v": 1.0},
        "b4": {"u": 2.0},
        "b5": {"v": 2.0},
    }
    n2b = {"u": 0, "v": 0, "x_same": 0, "b1": 1, "b2": 2, "b4": 4}
    su, sv = rec_mod._split_cc_cluster_for_cl(
        ["u", "v", "x_same", "b1", "b2", "b4", "b5", "free_a", "z_free"], "u", "v", w_adj, n2b
    )
    assert "x_same" in su
    assert "u" in su
    assert "v" in sv
    assert "b1" in su
    assert "b2" in su
    assert "b4" in su
    assert "b5" in sv
    assert "free_a" in su
    assert "z_free" in sv

    # Tie-breaker when block[0] > v and su_w > sv_w (must still go to su), and su_w < sv_w with block[0] < v (goes to sv)
    su2, sv2 = rec_mod._split_cc_cluster_for_cl(
        ["m", "m2", "a_low", "z_high"], "m", "m2", {"z_high": {"m": 4.0}, "a_low": {"m2": 4.0}}, {}
    )
    assert "z_high" in su2
    assert "a_low" in sv2

    # Multi-node block tie-breaker: block[0]='a_b2' < v='m' < block[1]='z_b2' with distinct float sum 1.5+1.5 == 3.0
    su3, sv3 = rec_mod._split_cc_cluster_for_cl(
        ["a_u", "m", "a_b2", "z_b2"],
        "a_u",
        "m",
        {"a_b2": {"a_u": 1.5, "m": 3.0}, "z_b2": {"a_u": 1.5}},
        {"a_b2": 9, "z_b2": 9},
    )
    assert "a_b2" in su3
    assert "z_b2" in su3
    assert "m" in sv3

    split_rows = rec_mod._enforce_cc_cl_splits(
        [("a", "c0"), ("b", "c0"), ("c", "c0")],
        [("a", "a"), ("c", "a")],
        [],
        [("a", "a", 10.0), ("a", "b", float("nan")), ("a", "b", 1.0), ("a", "b", 5.0), ("b", "c", 1.0)],
        threshold_weight=2.0,
    )
    smap = dict(split_rows)
    assert smap["a"] == smap["b"] != smap["c"]
    assert rec_mod._enforce_cc_cl_splits([("a", "c0")], [], [], []) == [("a", "c0")]

    # Kill pos_w = max(fw - tau, 0.0) + 1.0 arithmetic mutants by pitting 2 sub-threshold edges vs 1 above-threshold edge
    pos_rows = dict(
        rec_mod._enforce_cc_cl_splits(
            [(n, "c0") for n in ("u", "u2", "v", "x", "y")],
            [("u", "v")],
            [("u", "u2")],
            [("x", "u", 1.0), ("x", "u2", 1.0), ("x", "v", 2.5), ("y", "u", 1.5), ("y", "u2", 1.5), ("y", "v", 3.5)],
            threshold_weight=2.0,
        )
    )
    assert pos_rows["x"] == pos_rows["u"]
    assert pos_rows["y"] == pos_rows["v"]


def test_subgraph_recluster_sbl_defaults_and_corr_fallback_margin(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover _assign_subgraph_sbl default is_ms/seed/empty-edges and correlation fallback_margin/use_sbl dispatch."""
    from fused_engine.cluster.incremental_subgraph import edges as edges_mod
    from fused_engine.cluster.incremental_subgraph import recluster as rec_mod

    con = duckdb.connect(":memory:")
    try:
        # Empty eff_edges (intra-source filtered out by default is_ms=True)
        ass_empty = rec_mod._assign_subgraph_sbl(
            con, ["a:1", "a:2"], [("a:1", "a:2", 9.0)], [("a:1", []), ("a:2", [])], {}, {"a:1", "a:2"}
        )
        assert [r["status"] for r in ass_empty] == ["singleton", "singleton"]

        # Default seed=42 matches explicit seed=42 on 8-way random tie (checking which b:* joined)
        tie_edges = [("a:1", f"b:{i}", 5.0) for i in range(1, 9)]
        tie_nodes = ["a:1", *(f"b:{i}" for i in range(1, 9))]
        tie_recs: list[tuple[str, list[dict[str, Any]]]] = [(n, []) for n in tie_nodes]
        ass_def = rec_mod._assign_subgraph_sbl(
            con, tie_nodes, tie_edges, tie_recs, {}, set(tie_nodes), ties_method="random"
        )
        ass_42 = rec_mod._assign_subgraph_sbl(
            con, tie_nodes, tie_edges, tie_recs, {}, set(tie_nodes), ties_method="random", seed=42
        )
        assert ass_def == ass_42
        assert sum(1 for r in ass_def if r["status"] == "joined") == 2

        # _recluster_induced_subgraph: verify use_sbl bool and correlation fallback_margin = max(1.0, 2.0 * eff_res)
        con.execute(
            "CREATE TABLE cl_fm (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO cl_fm VALUES ('c1', 'u1'), ('c1', 'u2')"
        )
        seen_use_sbl: list[bool | None] = []
        seen_margins: list[float] = []
        orig_mlcl = edges_mod._load_subgraph_mlcl_constraints
        orig_lookup = edges_mod._lookup_intra_edge_weights

        def _spy_mlcl(*args: Any, **kwargs: Any) -> Any:
            seen_use_sbl.append(kwargs.get("use_sbl"))
            return orig_mlcl(*args, **kwargs)

        def _spy_lookup(*args: Any, **kwargs: Any) -> Any:
            seen_margins.append(float(kwargs.get("fallback_margin", 1e-6)))
            return orig_lookup(*args, **kwargs)

        monkeypatch.setattr(rec_mod, "_load_subgraph_mlcl_constraints", _spy_mlcl)
        monkeypatch.setattr(rec_mod, "_lookup_intra_edge_weights", _spy_lookup)
        for meth, cfg_in in (
            ("connected_components", {}),
            ("single_best_links", {}),
            ("correlation_clustering", {}),
            ("correlation_clustering", {"resolution": 0.6}),
            ("correlation_clustering", {"resolution": 2.0}),
        ):
            rec_mod._recluster_induced_subgraph(
                con,
                [("n1", [{"target_uid": "u1", "match_weight": 5.0}])],
                {"u1": "c1"},
                "cl_fm",
                method=meth,
                cfg=cfg_in,
                preloaded_mlcl=((), ()),
            )
        assert seen_use_sbl == [False, True, False, False, False]
        assert seen_margins[1:] == pytest.approx([1.0, 1.2, 4.0])
    finally:
        con.close()


def test_subgraph_recluster_dispatch_and_method_resolution(tmp_path: Path) -> None:
    """Cover _assign_subgraph_*, method resolution, and _recluster_induced_subgraph paths."""
    from fused_engine.cluster.incremental_subgraph import recluster as rec_mod
    from fused_engine.storage.store import ProjectStore

    with ProjectStore(tmp_path / "rec_disp") as st:
        st.initialize_layout("RecDisp")
        with st.uow() as s:
            s.add(
                ModelVersion(
                    version="v1",
                    kind="em",
                    applied=True,
                    threshold_weight=0.0,
                    metrics_json={"cluster_metrics": {"method": "correlation_clustering"}},
                )
            )
        assert rec_mod._resolve_model_cluster_method(st, None) == "correlation_clustering"
        assert rec_mod._resolve_model_cluster_method(st, "v1") == "correlation_clustering"
        assert (
            rec_mod._resolve_incremental_clustering_method(
                {"cluster_method": "single_best_links"}, st, None, is_link_only=False
            )
            == "single_best_links"
        )
        assert rec_mod._should_use_correlation_clustering(None, None, None) is False
        assert rec_mod._should_use_correlation_clustering(None, None, "correlation_clustering") is True

        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE cl_rec (cluster_id VARCHAR, unique_id VARCHAR); "
                "INSERT INTO cl_rec VALUES ('n_inc', 'u_untouched'), ('c1', 'a:1'), ('c1', 'a:2'), ('c1', 'a:ex');"
            )
            ass_cc = rec_mod._assign_subgraph_components(
                con=con,
                all_nodes=["u1", "u2"],
                all_edges=[("u1", "u2")],
                subgraph_records=[("u1", [])],
                node_to_orig_cid={},
                new_node_ids={"u1"},
                active_cl=[("u1", "u2")],
            )
            assert ass_cc == [{"unique_id": "u1", "cluster_id": "u1", "status": "singleton"}]

            ass_sbl = rec_mod._assign_subgraph_sbl(
                con=con,
                all_nodes=["a:1", "b:1"],
                weighted_edges=[("a:1", "b:1", 2.0)],
                subgraph_records=[("a:1", [])],
                node_to_orig_cid={},
                new_node_ids={"a:1"},
                active_cl=[("a:1", "b:1")],
                threshold_weight=None,
            )
            assert ass_sbl[0]["status"] == "singleton"

            ass_corr = rec_mod._assign_subgraph_correlation(
                con=con,
                all_nodes=["u1", "u2"],
                weighted_edges=[("u1", "u2", 5.0)],
                subgraph_records=[("u1", [])],
                node_to_orig_cid={},
                new_node_ids={"u1"},
                cl_pairs=(),
                ml_pairs=(),
            )
            assert ass_corr[0]["status"] == "joined"

            # _recluster_induced_subgraph: exclude_nodes + untouched CID collision + CC with active_cl
            ass_excl, _ = rec_mod._recluster_induced_subgraph(
                con=con,
                subgraph_records=[("n_inc", [{"target_uid": "a:1", "match_weight": 5.0}])],
                existing_clusters={"a:1": "c1"},
                clusters_table="cl_rec",
                exclude_nodes={"a:ex"},
                preloaded_mlcl=([("a:1", "a:2")], []),
            )
            assert all(r["unique_id"] != "a:ex" for r in ass_excl)
            assert next(r for r in ass_excl if r["unique_id"] == "n_inc")["cluster_id"] != "n_inc"

            # SBL dispatch with is_link_only=False & source_canon_map=None
            ass_sbl2, _ = rec_mod._recluster_induced_subgraph(
                con,
                [("n2", [{"target_uid": "a:1", "match_weight": 5.0}])],
                {"a:1": "c1"},
                "cl_rec",
                is_link_only=False,
                method="single_best_links",
                preloaded_mlcl=((), ()),
            )
            assert len(ass_sbl2) >= 1

            # Correlation dispatch with raw_res=None and raw_res=2.0
            for raw_res in (None, 2.0):
                ass_c, _ = rec_mod._recluster_induced_subgraph(
                    con,
                    [("n3", [{"target_uid": "a:1", "match_weight": 5.0}])],
                    {"a:1": "c1"},
                    "cl_rec",
                    method="correlation_clustering",
                    cfg={"resolution": raw_res} if raw_res is not None else {},
                    preloaded_mlcl=((), ()),
                )
                assert any(r["unique_id"] == "n3" for r in ass_c)
        finally:
            con.close()


def test_subgraph_recluster_ml_blocks_cl_splits_and_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill surviving mutants in recluster.py ML blocks, CL splits, SBL/CC/corr defaults, and cleanup."""
    from fused_engine.cluster.incremental_subgraph import recluster as rec_mod

    # 1) _build_consistent_ml_blocks: cl_pairs u!=v, active_ml ordering, ru==rv non-interned, x>y in cl_set, keep/drop flip
    assert rec_mod._build_consistent_ml_blocks([("a", "b")], [("a", "b")]) == {"a": 0, "b": 1}
    assert rec_mod._build_consistent_ml_blocks([("a", "d"), ("b", "c"), ("a", "b")], [("c", "d")]) == {
        "a": 0,
        "d": 0,
        "b": 1,
        "c": 2,
    }
    a1, a2, b1 = "".join(["x_", "10"]), "".join(["x_", "10"]), "".join(["x_", "20"])
    assert rec_mod._build_consistent_ml_blocks([(a1, b1), (a2, b1)], []) == {a1: 0, b1: 0}
    assert rec_mod._build_consistent_ml_blocks([("a", "c"), ("b", "d"), ("a", "d")], [("b", "c")]) == {
        "a": 0,
        "c": 0,
        "b": 1,
        "d": 2,
    }
    assert rec_mod._build_consistent_ml_blocks([("a", "d"), ("b", "c")], []) == {"a": 0, "d": 0, "b": 1, "c": 1}

    # 2) _split_cc_cluster_for_cl: non-interned v check & 2-block cascade (i==0, >, >=)
    v_copy = "".join(["v_", "1"])
    su_v, sv_v = rec_mod._split_cc_cluster_for_cl(["u", "v_1"], "u", v_copy, {}, {"u": 0, "v_1": 0})
    assert (su_v, sv_v) == (["u"], ["v_1"])
    su_c, sv_c = rec_mod._split_cc_cluster_for_cl(
        ["u", "v", "b0", "b1"], "u", "v", {"b0": {"u": 5.0, "b1": 10.0}, "b1": {"v": 1.0, "b0": 10.0}}, {}
    )
    assert su_c == ["b0", "b1", "u"]
    assert sv_c == ["v"]
    su_tie, sv_tie = rec_mod._split_cc_cluster_for_cl(
        ["u", "v", "b0", "b1"], "u", "v", {"b0": {"u": 2.0, "b1": 10.0}, "b1": {"v": 2.0, "b0": 10.0}}, {}
    )
    assert su_tie == ["b0", "b1", "u"]
    assert sv_tie == ["v"]

    # 3) _enforce_cc_cl_splits: default threshold_weight=0.0 and cl_norm normalization order
    def_tau = dict(
        rec_mod._enforce_cc_cl_splits(
            [(n, "c0") for n in ("u", "u2", "v", "x")],
            [("u", "v")],
            [("u", "u2")],
            [("x", "u", 0.0), ("x", "u2", 0.0), ("x", "v", 1.5)],
        )
    )
    assert def_tau["x"] == def_tau["v"] != def_tau["u"]
    cl_ord = dict(
        rec_mod._enforce_cc_cl_splits([("a", "c0"), ("b", "c0"), ("c", "c0")], [("b", "a"), ("a", "c")], [], [])
    )
    assert cl_ord["b"] == cl_ord["c"] != cl_ord["a"]

    # 4) _should_use_correlation_clustering + _assign_subgraph_{components,sbl,correlation} + _recluster_induced_subgraph
    assert rec_mod._should_use_correlation_clustering(None, None, "single_best_links") is False
    con = duckdb.connect(":memory:")
    try:
        cc_def = {
            r["unique_id"]: r["cluster_id"]
            for r in rec_mod._assign_subgraph_components(
                con,
                ["u", "u2", "v", "x"],
                [("u", "v"), ("u", "u2"), ("x", "u"), ("x", "v")],
                [(n, []) for n in ("u", "u2", "v", "x")],
                {},
                {"u", "u2", "v", "x"},
                active_cl=[("u", "v")],
                active_ml=[("u", "u2")],
                weighted_edges=[("x", "u", 1.0), ("x", "u2", 1.0), ("x", "v", 2.5)],
            )
        }
        assert cc_def["x"] == cc_def["u"] != cc_def["v"]

        sbl_def = {
            r["unique_id"]: r["cluster_id"]
            for r in rec_mod._assign_subgraph_sbl(
                con,
                ["a:x", "b:v", "c:u", "d:u2"],
                [("a:x", "b:v", 1.5), ("a:x", "c:u", 0.0), ("a:x", "d:u2", 0.0)],
                [(n, []) for n in ("a:x", "b:v", "c:u", "d:u2")],
                {},
                {"a:x", "b:v", "c:u", "d:u2"},
                active_cl=[("b:v", "c:u")],
                active_ml=[("c:u", "d:u2")],
                threshold_weight=None,
            )
        }
        assert sbl_def["a:x"] == sbl_def["b:v"] != sbl_def["c:u"]

        seen_seeds: list[int] = []
        import fused_engine.cluster.correlation as corr_mod

        orig_leiden = corr_mod.cluster_correlation_leiden

        def _spy_leiden(*args: Any, **kwargs: Any) -> Any:
            seen_seeds.append(int(kwargs["seed"]))
            return orig_leiden(*args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(corr_mod, "cluster_correlation_leiden", _spy_leiden)
            rec_mod._assign_subgraph_correlation(
                con, ["u1", "u2"], [("u1", "u2", 5.0)], [("u1", [])], {}, {"u1"}, cl_pairs=(), ml_pairs=()
            )
        assert seen_seeds == [42]
        assert (
            con.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '_fused_inc%'"
            ).fetchall()
            == []
        )

        ass_ms, _ = rec_mod._recluster_induced_subgraph(
            con,
            [("s1:1", [{"target_uid": "s1:2", "match_weight": 5.0}])],
            {},
            "no_cl_tbl",
            method="single_best_links",
            preloaded_mlcl=((), ()),
        )
        assert ass_ms[0]["status"] == "joined"
    finally:
        con.close()


def test_subgraph_edges_fallback_mlcl_and_store_lookup(tmp_path: Path) -> None:
    """Kill surviving mutants in edges.py fallback deduplication, lookup filters, ML/CL, and store resolution."""
    from sqlalchemy import select

    from fused_engine.cluster.incremental_subgraph import edges as edges_mod
    from fused_engine.storage.models import Label, LabelSet
    from fused_engine.storage.store import ProjectStore

    assert edges_mod._norm_pair_key("b", "a", is_ms=False, src_canon_map=None) == ("a", "b")
    assert edges_mod._append_missing_fallback_edges([("a", "b", 5.0)], [("a", "b")], {"a", "b"}, 1.0) == [
        ("a", "b", 5.0)
    ]
    assert edges_mod._append_missing_fallback_edges([("b", "a", 5.0)], [("a", "b")], {"a", "b"}, 1.0) == [
        ("b", "a", 5.0)
    ]

    w_ml = edges_mod._apply_mlcl_to_weighted_edges(
        [("x", "y", -5.0)], set(), [("a", "b")], is_ms=False, source_canon_map=None, threshold_weight=-2.0
    )
    assert {(u, v): w for u, v, w in w_ml}[("a", "b")] == 100000.0
    assert edges_mod._apply_mlcl_to_unweighted_edges(
        [("x", "y")], set(), [("a", "b")], is_ms=False, source_canon_map=None
    ) == [("x", "y"), ("a", "b")]
    assert edges_mod._load_subgraph_mlcl_constraints(
        None, ["a", "b"], is_ms=False, source_canon_map=None, is_link_only=False, cfg=None
    ) == (set(), [], [])

    with ProjectStore(tmp_path / "edges_mlcl") as st:
        st.initialize_layout("EdgesMlCl")
        with st.uow() as s:
            ls = s.scalars(select(LabelSet)).first()
            if ls is None:
                ls = LabelSet(name="default", kind="manual")
                s.add(ls)
                s.flush()
            s.add(
                Label(
                    label_set_id=ls.id,
                    src_l="src",
                    uid_l="1",
                    src_r="src",
                    uid_r="2",
                    clerical_match_score=0.0,
                    reviewer="test",
                    queue_source="manual",
                )
            )
        cl_keys, active_cl, _ = edges_mod._load_subgraph_mlcl_constraints(
            st, ["1", "2"], is_ms=False, source_canon_map=None, is_link_only=False, cfg=None
        )
        assert cl_keys == {("1", "2")}
        assert active_cl == [("1", "2")]

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE cl_e (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO cl_e VALUES ('c1', 'SRC:1'), ('c1', 'SRC:2'), ('c_neg', 'NEG:1'), ('c_neg', 'NEG:2'); "
            "CREATE TABLE sp_e (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO sp_e VALUES ('src:1', 'src:2', 5.0), ('neg:1', 'neg:2', -5.0), ('u1', 'u2', -5.0);"
        )
        _, intra_def = edges_mod._fetch_touched_cluster_nodes_and_edges(
            con, "cl_e", {"c_neg"}, existing_edges_table="sp_e", eff_uid_cols=("unique_id_l", "unique_id_r")
        )
        assert intra_def == [("NEG:1", "NEG:2")]

        w_ms = edges_mod._lookup_intra_edge_weights(
            con,
            "sp_e",
            [("SRC:1", "SRC:2")],
            {"SRC:1": "c1", "SRC:2": "c1"},
            ("unique_id_l", "unique_id_r"),
            {},
            is_ms=True,
            threshold_weight=0.0,
        )
        assert w_ms == [("SRC:1", "SRC:2", 5.0)]

        w_neg = edges_mod._lookup_intra_edge_weights(
            con,
            "sp_e",
            [("u1", "u2")],
            {"u1": "c2", "u2": "c2"},
            ("unique_id_l", "unique_id_r"),
            {},
            is_ms=False,
            threshold_weight=0.0,
        )
        assert w_neg == []
    finally:
        con.close()


def test_subgraph_cid_mapping_tiebreakers_and_singletons() -> None:
    """Kill surviving mutants in cid_mapping.py sort keys and singleton_ids."""
    from fused_engine.cluster.incremental_subgraph import cid_mapping as cid_mod

    # 1) _claim_multi_cids: non-interned m == orig_cid and min(kv[1]) vs min(kv[0])
    b1_copy = "".join(["b", "1"])
    cids_eq, _ = cid_mod._claim_multi_cids(
        {"c1": ["b1", "b2"], "c2": ["a1", "a2"]},
        {"b1": b1_copy, "b2": "a_shared", "a1": "a_shared", "a2": "other"},
        set(),
    )
    assert cids_eq == {"c1": "a_shared", "c2": "other"}

    cids_min, _ = cid_mod._claim_multi_cids(
        {"zzz": ["a1", "a2"], "bbb": ["c1", "c2"]},
        {"a1": "shared_cid", "a2": "x1", "c1": "shared_cid", "c2": "x2"},
        set(),
    )
    assert cids_min == {"zzz": "shared_cid", "bbb": "x2"}

    # 2) _claim_singleton_cid: orig > m with orig in singleton_ids must NOT claim orig
    claimed_s: set[str] = set()
    assert cid_mod._claim_singleton_cid("c_s", ["a1"], {"a1": "z1"}, claimed_s, {"a1", "z1"}) == "a1"

    # 3) _map_components_to_cids: singleton_ids exclusion + remaining singleton sort keys
    mapped_s = cid_mod._map_components_to_cids(
        {"c_m": ["a", "b"], "c_s": ["s1"]}, {"a": "s1", "b": "c_other", "s1": "s1"}
    )
    assert mapped_s == {"c_m": "c_other", "c_s": "s1"}

    mapped_new = cid_mod._map_components_to_cids(
        {"n_comp": ["m1"], "o_comp": ["m2"]}, {"m1": "shared", "m2": "shared"}, new_node_ids={"n", "m2"}
    )
    assert mapped_new == {"n_comp": "shared", "o_comp": "m2"}


def test_subgraph_cid_mapping_hungarian_and_empty_components() -> None:
    """Kill surviving mutants in cid_mapping.py Hungarian pass, member sort, and in_job_new_cids."""
    from fused_engine.cluster.incremental_subgraph import cid_mapping as cid_mod

    tied = cid_mod._map_components_to_cids({"c_2": ["a"], "c_1": ["b"]}, {"a": "shared_old", "b": "shared_old"})
    assert tied == {"c_2": "shared_old", "c_1": "b"}

    in_job = cid_mod._map_components_to_cids(
        {"c1": ["job_cid", "z"], "c2": ["b", "c"]},
        {"job_cid": "job_cid", "b": "job_cid", "c": "job_cid"},
        in_job_new_cids={"job_cid"},
    )
    assert in_job == {"c2": "job_cid", "c1": "z"}


def test_subgraph_edges_kw_only_and_intra_thresholds() -> None:
    """Kill surviving mutants in edges.py kw-only params, weights, fallbacks, and loop continue."""
    from fused_engine.cluster.incremental_subgraph import edges as edges_mod

    real = edges_mod._collect_real_intra_cluster_edges(
        {"a": [{"target_uid": "b", "match_weight": 5.0}], "b": [{"target_uid": "a", "match_weight": 2.0}]},
        {"a": "a", "b": "b"},
        {"a": "c1", "b": "c1"},
        {},
        is_ms=False,
        threshold_weight=0.0,
    )
    assert real == [("a", "b", 5.0)]
    assert edges_mod._append_missing_fallback_edges([("b", "a", 5.0)], [("b", "a")], {"a", "b"}, 1.0) == [
        ("b", "a", 5.0)
    ]
    assert edges_mod._collect_subgraph_pending(
        subgraph_records=[("n1", [])], existing_clusters={}, is_ms=False, source_canon_map=None
    ) == (set(), {"n1"}, [])
    assert edges_mod._apply_mlcl_to_weighted_edges(
        edges=[("a", "b", 1.0)], cl_keys=set(), active_ml=(), is_ms=False, source_canon_map=None, threshold_weight=0.0
    ) == [("a", "b", 1.0)]
    assert edges_mod._build_incoming_subgraph_edges(
        pending=[], node_to_orig_cid={}, is_ms=False, source_canon_map=None
    ) == (set(), [], [])

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE cl_e (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO cl_e VALUES "
            "('c_backed', 'b1'), ('c_backed', 'b2'), ('c_mid', 'm1'), ('c_mid', 'm2'), "
            "('c_unbacked', 'u1'), ('c_unbacked', 'u2'); "
            "CREATE TABLE sp_e (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO sp_e VALUES ('b1', 'b2', 5.0), ('m1', 'm2', 0.5);"
        )
        _, intra = edges_mod._fetch_touched_cluster_nodes_and_edges(
            con=con,
            clusters_table="cl_e",
            touched_cids={"c_backed", "c_mid", "c_unbacked"},
            existing_edges_table="sp_e",
            eff_uid_cols=("unique_id_l", "unique_id_r"),
        )
        assert ("u1", "u2") in intra
        assert ("m1", "m2") in intra
    finally:
        con.close()


def test_subgraph_recluster_ml_blocks_and_cl_splits() -> None:
    """Kill surviving mutants in recluster.py ML block union-find and CL splitting."""
    from fused_engine.cluster.incremental_subgraph import recluster as recluster_mod

    blocks1 = recluster_mod._build_consistent_ml_blocks([("b", "a"), ("a", "c")], [("b", "c")])
    assert blocks1["a"] == blocks1["b"]
    assert blocks1["c"] != blocks1["a"]

    blocks2 = recluster_mod._build_consistent_ml_blocks([("b", "c"), ("a", "c"), ("a2", "d")], [])
    assert blocks2["a"] == 0
    assert blocks2["b"] == 0
    assert blocks2["a2"] == 1
    assert blocks2["d"] == 1

    w_adj = {
        "b0": {"u": 2.0, "v": 2.0, "b1": 10.0},
        "b1": {"v": 3.0, "b0": 10.0},
        "u": {"b0": 2.0},
        "v": {"b0": 2.0, "b1": 3.0},
    }
    su, sv = recluster_mod._split_cc_cluster_for_cl(["u", "v", "b0", "b1"], "u", "v", w_adj, {})
    assert su == ["u"]
    assert sv == ["b0", "b1", "v"]

    w_adj2 = {"b0": {"b1": 1.0}, "b1": {"b0": 1.0, "v": 5.0}, "v": {"b1": 5.0}}
    _, sv2 = recluster_mod._split_cc_cluster_for_cl(["u", "v", "b0", "b1"], "u", "v", w_adj2, {})
    assert sv2 == ["b0", "b1", "v"]

    cc_split = recluster_mod._enforce_cc_cl_splits(
        [("a", "g"), ("b", "g"), ("c", "g")], [("b", "a"), ("a", "c")], [], []
    )
    groups = {frozenset(n for n, c in cc_split if c == cid) for _, cid in cc_split}
    assert groups == {frozenset({"a"}), frozenset({"b", "c"})}


def test_subgraph_recluster_dispatch_thresholds_and_exclusions() -> None:
    """Kill surviving mutants in recluster.py thresholds, temp-table cleanup, exclusions, and reserved CIDs."""
    from fused_engine.cluster.incremental_subgraph import recluster as recluster_mod

    con = duckdb.connect(":memory:")
    try:
        res_cc = recluster_mod._assign_subgraph_components(
            con,
            ["u", "v", "m"],
            [("u", "v"), ("u", "m"), ("v", "m")],
            [("u", []), ("v", []), ("m", [])],
            {},
            {"u", "v", "m"},
            active_cl=[("u", "v")],
            weighted_edges=[("u", "m", -0.5), ("v", "m", -0.2)],
        )
        by_uid_cc = {r["unique_id"]: r["cluster_id"] for r in res_cc}
        assert by_uid_cc["m"] == by_uid_cc["u"]

        recluster_mod._assign_subgraph_sbl(
            con, ["a", "b"], [("a", "b", 5.0)], [("a", []), ("b", [])], {}, {"a", "b"}, is_ms=False
        )
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        assert not ({"_fused_inc_sg_nodes", "_fused_inc_sg_edges", "_fused_inc_cc_out"} & tables)

        res_corr = recluster_mod._assign_subgraph_correlation(
            con, ["a", "b"], [("a", "b", 0.5)], [("a", []), ("b", [])], {}, {"a", "b"}, cl_pairs=(), ml_pairs=()
        )
        by_uid_corr = {r["unique_id"]: r["cluster_id"] for r in res_corr}
        assert by_uid_corr["a"] == by_uid_corr["b"]

        con.execute(
            "CREATE TABLE cl_rc (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO cl_rc VALUES ('c1', 'SRC:1'), ('c1', 'SRC:2'), ('new_1', 'OTHER:9');"
        )
        res_rc, _ = recluster_mod._recluster_induced_subgraph(
            con,
            [("new_1", [{"target_uid": "SRC:2", "match_weight": 5.0}])],
            {"SRC:2": "c1", "OTHER:9": "new_1"},
            "cl_rc",
            is_ms=True,
            exclude_nodes={"src:1"},
            preloaded_mlcl=([("SRC:1", "new_1")], ()),
        )
        by_uid_rc = {r["unique_id"]: r for r in res_rc}
        assert "SRC:1" not in by_uid_rc

        res_col, _ = recluster_mod._recluster_induced_subgraph(
            con, [("new_1", [])], {"OTHER:9": "new_1"}, "cl_rc", is_ms=True
        )
        assert {r["unique_id"]: r["cluster_id"] for r in res_col}["new_1"] == "new_1__s1"
    finally:
        con.close()
