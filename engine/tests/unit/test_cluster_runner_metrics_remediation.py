"""Regression and property tests for cluster runner and cluster metrics PR #43 fixes."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

import duckdb
import pytest

from fused_engine.cluster import runner
from fused_engine.cluster.metrics import compute_bcubed_metrics, compute_cluster_graph_metrics, summarize_cluster_sizes
from fused_engine.cluster.runner import cluster_predictions
from fused_engine.jobs.context import JobContext
from fused_engine.storage.models import Label, LabelSet
from fused_engine.storage.store import ProjectStore

if TYPE_CHECKING:
    from pathlib import Path


def test_pr43_20_bcubed_multisource_colon_uids_no_false_collision() -> None:
    """PR43-20: compute_bcubed_metrics succeeds on valid unique multi-source colon UIDs with and without pred source_dataset."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE truth_c (source_dataset VARCHAR, unique_id VARCHAR, cluster VARCHAR); "
            "INSERT INTO truth_c VALUES ('a', 'b:1', 'e1'), ('a:b', '1', 'e2'); "
            "CREATE TABLE pred_with_src (cluster_id VARCHAR, source_dataset VARCHAR, unique_id VARCHAR); "
            "INSERT INTO pred_with_src VALUES ('c1', 'a', 'b:1'), ('c2', 'a:b', '1'); "
            "CREATE TABLE pred_no_src (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO pred_no_src VALUES ('c1', 'b:1'), ('c2', '1');"
        )
        m1 = compute_bcubed_metrics(con, "pred_with_src", "truth_c", "cluster")
        m2 = compute_bcubed_metrics(con, "pred_no_src", "truth_c", "cluster")
        assert m1 == {"b3_precision": 1.0, "b3_recall": 1.0, "b3_f1": 1.0}
        assert m2 == {"b3_precision": 1.0, "b3_recall": 1.0, "b3_f1": 1.0}
    finally:
        con.close()


def test_pr43_47_autotune_probes_downward_and_runs_for_link_only_sbl(tmp_path: Path) -> None:
    """PR43-47: _auto_tune_cluster_threshold probes downward around opt_tw and runs B-Cubed probing for link_only SBL."""
    with ProjectStore(tmp_path / "proj_pr43_47") as st:
        st.initialize_layout("AutoTuneSBL")
        cfg = {
            "link_mode": "link_only",
            "sources": [{"name": "a", "unique_id_col": "unique_id"}, {"name": "b", "unique_id_col": "unique_id"}],
        }
        st.write_config(cfg)
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE norm_a (unique_id VARCHAR, cluster VARCHAR); "
            "INSERT INTO norm_a VALUES ('a1','e1'),('a2','e2'),('a3','e3'); "
            "CREATE TABLE norm_b (unique_id VARCHAR, cluster VARCHAR); "
            "INSERT INTO norm_b VALUES ('b1','e1'),('b2','e2'),('b3','e3'); "
            "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            # True links: (a1,b1)=3.0, (a2,b2)=3.0, (a3,b3)=1.0.
            # False cross links at 2.0 compete with 3.0 true links: pairwise F1 picks opt_tw=3.0 (B3-F1=0.888889),
            # whereas 1:1 SBL at tau=1.0 suppresses false cross links and achieves B3-F1=1.0!
            "INSERT INTO scored_pairs VALUES "
            "('a','a1','b','b1',3.0),('a','a2','b','b2',3.0),('a','a3','b','b3',1.0),"
            "('a','a1','b','b2',2.0),('a','a2','b','b1',2.0);"
        )
        ctx = JobContext("j_at47", "cluster", {}, st, threading.Event())
        tuned_tw, summary = runner._auto_tune_cluster_threshold(
            con, ctx, None, 0.0, "single_best_links", "lowest_id", ["norm_a", "norm_b"], True, output_table="cl_at47"
        )
        assert summary is not None
        assert tuned_tw <= 1.0
        b3 = compute_bcubed_metrics(con, "cl_at47", "_fuse_multi_truth", "cluster", cfg=cfg)
        assert b3["b3_f1"] == 1.0


def test_pr43_51_batch_cc_enforces_two_hop_cannot_link(tmp_path: Path) -> None:
    """PR43-51: Batch Connected Components enforces 2-hop CL(a, c) across path a-b-c respecting edge weights."""
    with ProjectStore(tmp_path / "proj_pr43_51") as st:
        st.initialize_layout("BatchCC2Hop")
        cfg = {"link_mode": "dedupe_only", "sources": [{"name": "people", "unique_id_col": "unique_id"}]}
        st.write_config(cfg)
        with st.get_sqlite_session() as sess:
            ls = LabelSet(name="train", kind="training")
            sess.add(ls)
            sess.flush()
            sess.add(
                Label(
                    label_set_id=ls.id,
                    src_l="default",
                    uid_l="a",
                    src_r="default",
                    uid_r="c",
                    clerical_match_score=0.0,
                    reviewer="tester",
                    queue_source="manual",
                )
            )
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE norm_people (unique_id VARCHAR); INSERT INTO norm_people VALUES ('a'), ('b'), ('c'); "
            "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO scored_pairs VALUES ('a', 'b', 10.0), ('b', 'c', 2.0);"
        )
        ctx = JobContext("j_cl51", "cluster", {}, st, threading.Event())
        cluster_predictions(
            con,
            scored_table="scored_pairs",
            threshold_match_weight=0.0,
            output_table="cl_cc51",
            method="connected_components",
            input_tables=["norm_people"],
            ctx=ctx,
            cfg=cfg,
        )
        cm = {str(u): str(c) for u, c in con.execute("SELECT unique_id, cluster_id FROM cl_cc51").fetchall()}
        assert cm["a"] != cm["c"]
        assert cm["b"] == cm["a"]

        # Negative-threshold chain a--(-1.0)--b--(-0.5)--d--(-0.5)--c with tau=-4.0 and CL(a,c) must stay connected: {a,b} and {c,d}
        con.execute(
            "CREATE TABLE norm_neg (unique_id VARCHAR); INSERT INTO norm_neg VALUES ('a'), ('b'), ('c'), ('d'); "
            "CREATE TABLE sp_neg (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO sp_neg VALUES ('a', 'b', -1.0), ('b', 'd', -0.5), ('d', 'c', -0.5);"
        )
        cluster_predictions(
            con,
            scored_table="sp_neg",
            threshold_match_weight=-4.0,
            output_table="cl_cc51_neg",
            method="connected_components",
            input_tables=["norm_neg"],
            ctx=ctx,
            cfg=cfg,
        )
        cm_neg = {str(u): str(c) for u, c in con.execute("SELECT unique_id, cluster_id FROM cl_cc51_neg").fetchall()}
        assert cm_neg["a"] != cm_neg["c"]
        assert cm_neg["a"] == cm_neg["b"]
        assert cm_neg["c"] == cm_neg["d"]


def test_pr43_73_graph_metrics_surfaces_smaller_hairball_behind_200_cliques() -> None:
    """PR43-73: compute_cluster_graph_metrics inspects smaller non-clique hairball ahead of 200 larger cliques."""
    con = duckdb.connect(":memory:")
    try:
        cl_rows: list[tuple[str, str]] = []
        ed_rows: list[tuple[str, str, float, float]] = []
        # 200 cliques of size 8 with high confidence 0.99
        for k in range(200):
            cid = f"cq_{k:03d}"
            nodes = [f"{cid}_{i}" for i in range(8)]
            cl_rows.extend((cid, u) for u in nodes)
            for i in range(8):
                for j in range(i + 1, 8):
                    ed_rows.append((nodes[i], nodes[j], 6.0, 0.99))
        # 1 smaller hairball (size 6 barbell: two triangles linked by a weak 0.51 bridge)
        hb_nodes = [f"hb_{i}" for i in range(6)]
        cl_rows.extend(("hb_small", u) for u in hb_nodes)
        for u, v, p in [
            ("hb_0", "hb_1", 0.95),
            ("hb_1", "hb_2", 0.95),
            ("hb_0", "hb_2", 0.95),
            ("hb_3", "hb_4", 0.95),
            ("hb_4", "hb_5", 0.95),
            ("hb_3", "hb_5", 0.95),
            ("hb_2", "hb_3", 0.51),
        ]:
            ed_rows.append((u, v, 2.0, p))
        con.execute("CREATE TABLE cl73 (cluster_id VARCHAR, unique_id VARCHAR)")
        con.executemany("INSERT INTO cl73 VALUES (?, ?)", cl_rows)
        con.execute(
            "CREATE TABLE ed73 (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE)"
        )
        con.executemany("INSERT INTO ed73 VALUES (?, ?, ?, ?)", ed_rows)
        gm = compute_cluster_graph_metrics(con, "cl73", scored_table="ed73", threshold_match_weight=0.0)
        assert gm.ktruss_hairball_count >= 1
        assert gm.min_maxst_confidence == pytest.approx(0.51, abs=1e-4)
    finally:
        con.close()


def test_pr43_79_runner_and_graph_metrics_guard_nonfinite_weights(tmp_path: Path) -> None:
    """PR43-79: NaN/+inf/-inf match_weight never causes false merges, ML/CL BinderException, or NaN hijacking."""
    with ProjectStore(tmp_path / "proj_pr43_79") as st:
        st.initialize_layout("NonFiniteRunner")
        cfg = {"link_mode": "dedupe_only", "sources": [{"name": "people", "unique_id_col": "unique_id"}]}
        st.write_config(cfg)
        with st.get_sqlite_session() as sess:
            ls = LabelSet(name="train", kind="training")
            sess.add(ls)
            sess.flush()
            sess.add(
                Label(
                    label_set_id=ls.id,
                    src_l="default",
                    uid_l="c",
                    src_r="default",
                    uid_r="d",
                    clerical_match_score=1.0,
                    reviewer="tester",
                    queue_source="manual",
                )
            )
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE norm_people (unique_id VARCHAR); INSERT INTO norm_people VALUES ('a'), ('b'), ('c'), ('d'); "
            "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
            "INSERT INTO scored_pairs VALUES "
            "('a', 'b', 'nan'::DOUBLE, 'nan'::DOUBLE), "
            "('a', 'c', 'inf'::DOUBLE, 'inf'::DOUBLE), "
            "('b', 'd', '-inf'::DOUBLE, '-inf'::DOUBLE);"
        )
        ctx = JobContext("j_nf79", "cluster", {}, st, threading.Event())
        cluster_predictions(
            con,
            scored_table="scored_pairs",
            threshold_match_weight=100.0,
            output_table="cl_nf79",
            method="connected_components",
            input_tables=["norm_people"],
            ctx=ctx,
            cfg=cfg,
        )
        cm = {str(u): str(c) for u, c in con.execute("SELECT unique_id, cluster_id FROM cl_nf79").fetchall()}
        assert cm["a"] != cm["b"]
        assert cm["a"] != cm["c"]
        assert cm["c"] == cm["d"]

        gm = compute_cluster_graph_metrics(con, "cl_nf79", scored_table="scored_pairs", threshold_match_weight=100.0)
        assert gm.total_clusters == 3
        assert gm.density_summary["min_density"] == 0.0


def test_pr43_92_summarize_cluster_sizes_multisource_same_uid() -> None:
    """PR43-92: summarize_cluster_sizes counts distinct (source_dataset, unique_id) pairs."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE cl92 (cluster_id VARCHAR, source_dataset VARCHAR, unique_id VARCHAR); "
            "INSERT INTO cl92 VALUES ('c1', 'src_a', '1'), ('c1', 'src_b', '1'), ('c2', 'src_a', '2');"
        )
        s = summarize_cluster_sizes(con, "cl92")
        assert s["total_clusters"] == 2
        assert s["singletons"] == 1
        assert s["multi_record_clusters"] == 1
        assert s["max_cluster_size"] == 2
        assert s["total_records"] == 3
    finally:
        con.close()


def test_pr43_135_batch_cc_intersects_active_nodes_with_all_nodes_sql() -> None:
    """PR43-135: Batch CC drops out-of-scope ghost nodes and prevents ghost-bridge false merges."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE norm_people (unique_id VARCHAR); INSERT INTO norm_people VALUES ('a'), ('b'); "
            "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO scored_pairs VALUES ('a', 'ghost', 10.0), ('ghost', 'b', 10.0);"
        )
        cluster_predictions(
            con,
            scored_table="scored_pairs",
            threshold_match_weight=0.0,
            output_table="cl_135",
            method="connected_components",
            input_tables=["norm_people"],
        )
        rows = con.execute("SELECT unique_id, cluster_id FROM cl_135 ORDER BY 1").fetchall()
        assert rows == [("a", "a"), ("b", "b")]
    finally:
        con.close()
