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


def test_accuracy_pairwise_norm_override_and_truth_space_edge_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover _pairwise_norm_scored_sql defaults, _call_splink_pairwise_truth_space None override, and compute_pairwise_truth_space branches."""
    from fused_engine.cluster.metrics import accuracy

    norm_sql = accuracy._pairwise_norm_scored_sql(
        "sc_t",
        ["source_dataset_l", "source_dataset_r", "unique_id_l", "unique_id_r"],
        "unique_id_l",
        "unique_id_r",
        "source_dataset_l",
        "source_dataset_r",
        "'a'",
        None,
    )
    assert "split_part" in norm_sql

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE tr_e (pk_id VARCHAR, cluster VARCHAR); INSERT INTO tr_e VALUES ('1','c1'),('2','c1'); "
            "CREATE TABLE sc_e (pk_id_l VARCHAR, pk_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO sc_e VALUES ('1','2',0.5);"
        )
        with monkeypatch.context() as mp:
            mp.setattr(runner, "compute_splink_pairwise_truth_space", None)
            recs_none = accuracy._call_splink_pairwise_truth_space(
                con, "sc_e", "tr_e", "pk_id", "cluster", "dedupe_only", True
            )
            assert len(recs_none) >= 1

        pm_def = accuracy.compute_pairwise_truth_metrics(con, "sc_e", "tr_e", "cluster")
        assert (pm_def["precision"], pm_def["recall"]) == (1.0, 1.0)

        con.execute(
            "CREATE TABLE tr_ms (source_dataset VARCHAR, unique_id VARCHAR, cluster VARCHAR); "
            "INSERT INTO tr_ms VALUES ('a','1','c1'),('a','2','c1'); "
            "CREATE TABLE sc_nosrc (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO sc_nosrc VALUES ('1','2',5.0); "
            "CREATE TABLE tr_nat (source_dataset VARCHAR, unique_id VARCHAR, cluster VARCHAR); "
            "INSERT INTO tr_nat VALUES ('a','a:1','c1'),('a','1','c2'),('b','2','c1'); "
            "CREATE TABLE sc_nat (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO sc_nat VALUES ('a','a:1','b','2',5.0);"
        )
        recs_nosrc = accuracy.compute_pairwise_truth_space(
            con, "sc_nosrc", "tr_ms", "cluster", cfg={"link_mode": "dedupe_only", "sources": []}
        )
        assert len(recs_nosrc) >= 1
        recs_nat = accuracy.compute_pairwise_truth_space(
            con, "sc_nat", "tr_nat", "cluster", link_type="link_and_dedupe"
        )
        assert len(recs_nat) >= 1

        con.execute(
            "CREATE TABLE tr_remap (my_id VARCHAR, cluster VARCHAR); INSERT INTO tr_remap VALUES ('1','c1'),('2','c1'); "
            "CREATE TABLE sc_alt (alt_l VARCHAR, alt_r VARCHAR, match_weight DOUBLE); INSERT INTO sc_alt VALUES ('1','2',5.0);"
        )
        recs_alt = accuracy.compute_pairwise_truth_space(con, "sc_alt", "tr_remap", "cluster")
        assert len(recs_alt) >= 1
        views = [
            r[0]
            for r in con.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_type = 'LOCAL TEMPORARY'"
            ).fetchall()
        ]
        assert not any(str(v).startswith("_fused_truth_") for v in views)
    finally:
        con.close()


def test_accuracy_bcubed_empty_tables_peer_native_colon_and_case() -> None:
    """Cover _bcubed_src_key_sql defaults/lower, empty B-Cubed 0.0 F1 guard, and pred-only native colon PKs."""
    from fused_engine.cluster.metrics import accuracy

    con = duckdb.connect(":memory:")
    try:
        k_def = accuracy._bcubed_src_key_sql("u", "s", None)
        assert "split_part" not in k_def
        k_low = accuracy._bcubed_src_key_sql("u", "s", None, strip_same_src_pfx=True)
        assert con.execute(f"SELECT {k_low} FROM (VALUES ('A:1', 'a')) t(u, s)").fetchone() == ("S1:a:1",)

        con.execute(
            "CREATE TABLE tr_emp (unique_id VARCHAR, cluster VARCHAR); "
            "CREATE TABLE cl_emp (cluster_id VARCHAR, unique_id VARCHAR);"
        )
        assert accuracy.compute_bcubed_metrics(con, "cl_emp", "tr_emp") == {
            "b3_precision": 0.0,
            "b3_recall": 0.0,
            "b3_f1": 0.0,
        }

        con.execute(
            "CREATE TABLE tr_q (unique_id VARCHAR, cluster VARCHAR); "
            "INSERT INTO tr_q VALUES ('1','e1'),('2','e2'),('3','e3'),('4','e4'); "
            "CREATE TABLE cl_q (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO cl_q VALUES ('c1','1'),('c1','2'),('c1','3'),('c1','4');"
        )
        bm_q = accuracy.compute_bcubed_metrics(con, "cl_q", "tr_q")
        assert bm_q == {"b3_precision": 0.25, "b3_recall": 1.0, "b3_f1": 0.4}

        con.execute(
            "CREATE TABLE tr_plain (source_dataset VARCHAR, unique_id VARCHAR, cluster VARCHAR); "
            "INSERT INTO tr_plain VALUES ('a','1','e1'),('a','2','e2'); "
            "CREATE TABLE cl_nat_only (source_dataset VARCHAR, unique_id VARCHAR, cluster_id VARCHAR); "
            "INSERT INTO cl_nat_only VALUES ('a','a:1','c1'),('a','1','c2');"
        )
        assert accuracy.compute_bcubed_metrics(con, "cl_nat_only", "tr_plain") == {
            "b3_precision": 1.0,
            "b3_recall": 1.0,
            "b3_f1": 1.0,
        }
    finally:
        con.close()


def test_graph_filter_parquet_and_format_suspicious_item_boundaries(tmp_path: Path) -> None:
    """Cover _filter_valid_parquet_iter, _resolve_edge_source quoted table, and _format_suspicious_item thresholds."""
    from fused_engine.cluster.metrics import graph

    sub_dir = tmp_path / "dir_item"
    sub_dir.mkdir()
    bad_file = tmp_path / "bad.tmp.parquet"
    bad_file.write_text("bad", encoding="utf-8")
    good_pq = tmp_path / "good.parquet"
    con = duckdb.connect(":memory:")
    try:
        con.execute(f"COPY (SELECT 1 AS a) TO '{good_pq.as_posix()}' (FORMAT PARQUET)")
        assert graph._filter_valid_parquet_iter([sub_dir, bad_file, good_pq]) == [good_pq]

        con.execute('CREATE TABLE "my-edges" (unique_id_l INT, unique_id_r INT);')
        esql, _ = graph._resolve_edge_source(con, scored_table="my-edges")
        assert esql is not None
        assert '"my-edges"' in esql
    finally:
        con.close()

    hb = graph._format_suspicious_item("hb", 601, 0.123456, True, [("1", "2")], 600, is_ktruss_hb=True)
    assert hb["density"] == 0.1235
    assert "Oversized hairball (> 600 nodes or > 6000 edges)" in hb["reason"]
    assert "k-Truss/Fiedler" not in hb["reason"]

    s2 = graph._format_suspicious_item("s2", 2, 0.4, False, [("1", "2")], 500)
    assert s2["reason"] == ""
    assert s2["is_ktruss_hairball"] is False

    s3_eq = graph._format_suspicious_item("s3e", 3, 0.5, False, [], 500)
    assert s3_eq["reason"] == ""
    s3_lo = graph._format_suspicious_item("s3l", 3, 0.4, False, [], 500)
    assert s3_lo["reason"] == "Low internal density"
    s4_lo = graph._format_suspicious_item("s4l", 4, 0.0, False, [], 500)
    assert s4_lo["reason"] == "Low internal density"

    assert graph._format_suspicious_item("n20", 20, 0.9, False, [], 500)["reason"] == ""
    assert graph._format_suspicious_item("n21", 21, 0.9, False, [], 500)["reason"] == "Large cluster size"


def test_graph_ktruss_maxst_boundaries_and_gm_candidates(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover _compute_ktruss_and_maxst_by_cluster and _prepare_gm_candidates exact boundaries."""
    from fused_engine.cluster import correlation
    from fused_engine.cluster.metrics import graph
    from fused_engine.splink_layer import cluster as sc

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TEMP TABLE _fused_multi_stats (cluster_id VARCHAR, cluster_size BIGINT, n_edges BIGINT, min_prob DOUBLE, density DOUBLE); "
            f"INSERT INTO _fused_multi_stats VALUES ('c_lim', {correlation._MAX_KTRUSS_NODES}, 1, 0.9, 0.1), "
            f"('c_over', {correlation._MAX_KTRUSS_NODES + 1}, 1, 0.9, 0.1), "
            "('c_e0_3', 3, 0, 0.0, 0.0), ('c_e0_4', 4, 0, 0.0, 0.0); "
            "CREATE TEMP TABLE _fused_active_edges (cluster_id VARCHAR, unique_id_l VARCHAR, unique_id_r VARCHAR, match_probability DOUBLE); "
            "INSERT INTO _fused_active_edges VALUES ('c_lim', '1', '2', NULL);"
        )
        seen_probs: list[float] = []

        def _spy_topo(_sz: int, edges: list[tuple[str, str, float]], *, seed: int = 42) -> tuple[bool, float]:
            seen_probs.extend(p for _, _, p in edges)
            return (False, 0.8)

        with monkeypatch.context() as mp:
            mp.setattr(graph, "compute_cluster_topology_diagnostics", _spy_topo)
            topo = graph._compute_ktruss_and_maxst_by_cluster(con, seed=7)
        assert topo["c_over"] == (True, 0.0)
        assert topo["c_e0_3"] == (False, 0.0)
        assert topo["c_e0_4"] == (True, 0.0)
        assert topo["c_lim"] == (False, 0.8)
        assert seen_probs == [0.0]

        con.execute(
            "CREATE TABLE cl_gm (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO cl_gm VALUES ('c1', 'u1'), ('c1', 'u2'), ('c1', 'u3'); "
            "CREATE OR REPLACE TEMP TABLE _fused_multi_stats AS "
            "SELECT 'c1' AS cluster_id, 3::BIGINT AS cluster_size, 2::BIGINT AS n_edges, 0.9::DOUBLE AS min_prob, 0.66::DOUBLE AS density; "
            "CREATE OR REPLACE TEMP TABLE _fused_active_edges AS "
            "SELECT 'u1' AS unique_id_l, 'u2' AS unique_id_r, 5.0::DOUBLE AS match_weight, 0.9::DOUBLE AS match_probability, 'c1' AS cluster_id "
            "UNION ALL SELECT 'u2', 'u3', 5.0, 0.9, 'c1';"
        )
        with monkeypatch.context() as mp:
            mp.setattr(sc, "GM_MAX_NON_CLIQUE_EDGES", 2)
            mp.setattr(sc, "GM_TOP_CANDIDATE_CLUSTERS", 1)
            has_c, _ = graph._prepare_gm_candidates(con, "cl_gm", "unique_id", 2, 500, inc_cent=True)
            assert has_c is True

        con.execute("UPDATE _fused_multi_stats SET n_edges = 6001, cluster_size = 120")
        assert graph._prepare_gm_candidates(con, "cl_gm", "unique_id", 2, 600, inc_cent=False) == (False, {})
    finally:
        con.close()


def test_graph_query_suspicious_density_100_cap_and_metrics_boundaries() -> None:
    """Cover _query_suspicious_and_density empty/0-singleton/100-cap and compute_cluster_graph_metrics empty/weightless/10k/ktruss."""
    from fused_engine.cluster.metrics import graph

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TEMP TABLE _fused_multi_stats (cluster_id VARCHAR, cluster_size BIGINT, n_edges BIGINT, density DOUBLE); "
            "CREATE TEMP TABLE _fused_multi_clusters (unique_id VARCHAR, cluster_id VARCHAR);"
        )
        susp0, d0 = graph._query_suspicious_and_density(con, [], 0, 0)
        assert susp0 == []
        assert d0 == {"mean_density": 0.0, "min_density": 1.0, "max_density": 1.0}

        con.execute("INSERT INTO _fused_multi_stats VALUES ('m1', 3, 1, 0.333333)")
        susp_m, d_m = graph._query_suspicious_and_density(con, [], 0, 1, topo_by_cid={"m1": (True, 0.42)})
        assert d_m == {"mean_density": 0.3333, "min_density": 0.3333, "max_density": 0.3333}
        assert susp_m[0]["maxst_bottleneck_confidence"] == pytest.approx(0.42)

        _susp_1, d_1 = graph._query_suspicious_and_density(con, [], 1, 2)
        assert d_1 == {"mean_density": 0.6667, "min_density": 0.3333, "max_density": 1.0}

        con.execute("INSERT INTO _fused_multi_stats SELECT 'ex_' || i::VARCHAR, 4, 3, 0.6 FROM range(1, 110) t(i)")
        extra_topo = {f"ex_{i}": (True, 0.5) for i in range(1, 110)}
        susp_cap, _ = graph._query_suspicious_and_density(con, [], 0, 110, topo_by_cid=extra_topo)
        assert len(susp_cap) == 100
        assert susp_cap[-1]["is_ktruss_hairball"] is True
        assert susp_cap[-1]["maxst_bottleneck_confidence"] == 0.5

        con.execute(
            "CREATE TABLE cl_noedge_lg AS "
            "SELECT 'sz21' AS cluster_id, i::INT AS unique_id FROM range(1, 22) t(i) "
            "UNION ALL SELECT 'sz22', (100 + i)::INT FROM range(1, 23) t(i) "
            "UNION ALL SELECT 'sz23', (200 + i)::INT FROM range(1, 24) t(i);"
        )
        gm_noedge_lg = graph.compute_cluster_graph_metrics(
            con, "cl_noedge_lg", scored_table="no_such_edges", hairball_node_cutoff=22
        )
        assert gm_noedge_lg.density_summary == {"mean_density": 1.0, "min_density": 1.0, "max_density": 1.0}
        hb_by_cid = {c["cluster_id"]: c for c in gm_noedge_lg.suspicious_clusters}
        assert set(hb_by_cid) == {"sz21", "sz22", "sz23"}
        assert hb_by_cid["sz22"]["is_oversized_hairball"] is False
        assert hb_by_cid["sz23"]["is_oversized_hairball"] is True

        assert graph.compute_cluster_graph_metrics(con, "missing_cl").total_clusters == 0
        con.execute("CREATE TABLE empty_cl (cluster_id VARCHAR, id VARCHAR);")
        assert graph.compute_cluster_graph_metrics(con, "empty_cl").total_clusters == 0

        con.execute(
            "CREATE TABLE cl_wtless (cluster_id VARCHAR, id VARCHAR); INSERT INTO cl_wtless VALUES ('c1','1'),('c1','2'),('c1','3'); "
            "CREATE TABLE ed_wtless (unique_id_l VARCHAR, unique_id_r VARCHAR); INSERT INTO ed_wtless VALUES ('1','2'),('2','3');"
        )
        gm_wl = graph.compute_cluster_graph_metrics(
            con, "cl_wtless", scored_table="ed_wtless", threshold_match_weight=0.0
        )
        assert (gm_wl.total_clusters, gm_wl.multi_record_clusters) == (1, 1)
        assert len(gm_wl.bridge_edges) == 2

        con.execute(
            "CREATE TABLE cl_10k AS SELECT 'c_' || (i // 2)::VARCHAR AS cluster_id, i::INT AS unique_id FROM range(0, 10000) t(i); "
            "CREATE TABLE ed_10k AS SELECT (2*i)::INT AS unique_id_l, (2*i+1)::INT AS unique_id_r, 5.0::DOUBLE AS match_weight FROM range(0, 5000) t(i);"
        )
        gm_10k = graph.compute_cluster_graph_metrics(con, "cl_10k", scored_table="ed_10k", threshold_match_weight=0.0)
        assert len(gm_10k.node_centrality) == 10_000

        con.execute("INSERT INTO cl_10k VALUES ('c_last', 10000)")
        gm_10k1 = graph.compute_cluster_graph_metrics(con, "cl_10k", scored_table="ed_10k", threshold_match_weight=0.0)
        assert gm_10k1.node_centrality == {}

        con.execute(
            "CREATE TABLE cl_barbell (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO cl_barbell VALUES ('bb','1'),('bb','2'),('bb','3'),('bb','4'),('bb','5'),('bb','6'); "
            "CREATE TABLE ed_barbell (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
            "INSERT INTO ed_barbell VALUES ('1','2',5,0.95),('2','3',5,0.95),('1','3',5,0.95),('4','5',5,0.95),('5','6',5,0.95),('4','6',5,0.95),('3','4',2,0.51);"
        )
        gm_bb = graph.compute_cluster_graph_metrics(
            con, "cl_barbell", scored_table="ed_barbell", threshold_match_weight=0.0
        )
        assert gm_bb.ktruss_hairball_count == 1
    finally:
        con.close()
