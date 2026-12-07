"""Unit tests for cluster hairball subtable filtering, multi-source ID overlap, and truth resolution."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

import duckdb
import pytest

from fused_engine.cluster import runner
from fused_engine.jobs.context import JobContext
from fused_engine.splink_layer import cluster as splink_cluster
from fused_engine.splink_layer.training import extract_truth_space_metrics_at_threshold
from fused_engine.storage.models import Job, ModelVersion
from fused_engine.storage.store import ProjectStore

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

_DENSE = "SELECT a.i AS i, b.i AS j FROM range(1,111) a(i), range(1,111) b(i) WHERE a.i < b.i"


@pytest.fixture
def con() -> Generator[duckdb.DuckDBPyConnection, None, None]:
    c = duckdb.connect(":memory:")
    yield c
    c.close()


def test_hairball_filter_multi_source_ids_overlapping(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        "CREATE TABLE cl AS SELECT 'c1' AS cluster_id, s AS source_dataset, i::BIGINT AS unique_id "
        "FROM range(1,81) t(i), (VALUES ('a'),('b')) u(s); "
        "CREATE TABLE ed AS SELECT a.i::BIGINT AS unique_id_l, 'a' AS source_dataset_l, "
        "b.i::BIGINT AS unique_id_r, 'b' AS source_dataset_r, 5.0 AS match_weight "
        "FROM range(1,81) a(i), range(1,81) b(i)"
    )
    cent, bridges, dens = splink_cluster.compute_splink_graph_metrics(con, "cl", "ed")
    assert "c1" in dens
    assert cent == {}
    assert bridges == []
    assert [r[0] for r in con.execute("SHOW TABLES").fetchall() if str(r[0]).startswith("_fused_gm_")] == []


@pytest.mark.parametrize("cluster_has_src", [True, False])
def test_hairball_filter_source_dataset_only_on_one_side(con: duckdb.DuckDBPyConnection, cluster_has_src: bool) -> None:
    if cluster_has_src:
        con.execute(
            "CREATE TABLE cl AS SELECT 'c1' AS cluster_id, 'a' AS source_dataset, i::BIGINT AS unique_id FROM range(1,111) t(i)"
        )
        con.execute(
            f"CREATE TABLE ed AS SELECT i::BIGINT AS unique_id_l, j::BIGINT AS unique_id_r, 5.0 AS match_weight FROM ({_DENSE})"
        )
    else:
        con.execute("CREATE TABLE cl AS SELECT 'c1' AS cluster_id, i::BIGINT AS unique_id FROM range(1,111) t(i)")
        con.execute(
            f"CREATE TABLE ed AS SELECT i::BIGINT AS unique_id_l, 'a' AS source_dataset_l, j::BIGINT AS unique_id_r, 'a' AS source_dataset_r, 5.0 AS match_weight FROM ({_DENSE})"
        )
    cent, bridges, dens = splink_cluster.compute_splink_graph_metrics(con, "cl", "ed")
    assert "c1" in dens
    assert cent == {}
    assert bridges == []


def test_cluster_active_nodes_bigint_nodes_vs_varchar_edges(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        "CREATE TABLE nodes AS SELECT i::BIGINT AS unique_id FROM range(1,5) t(i); CREATE TABLE edges (unique_id_l VARCHAR, unique_id_r VARCHAR); INSERT INTO edges VALUES ('1','2'),('2','3');"
    )
    splink_cluster.cluster_active_nodes_standalone(con, "nodes", "edges", "out")
    rows = {str(r[0]): str(r[1]) for r in con.execute("SELECT node_id, cluster_id FROM out").fetchall()}
    assert {rows["1"], rows["2"], rows["3"]} == {rows["1"]}


def test_truth_space_zero_p_row_keeps_auc_and_optimal_threshold() -> None:
    recs = [
        {"truth_threshold": 0.0, "p": 0.0, "tp": 0.0, "fp": 0.0, "recall": 0.0, "precision": 0.0, "f1": 0.0},
        {"truth_threshold": 5.0, "p": 1.0, "tp": 1.0, "fp": 0.0, "recall": 0.5, "precision": 1.0, "f1": 0.66},
    ]
    out = extract_truth_space_metrics_at_threshold(recs, 0.0)
    assert out["max_f1"] == 0.66
    assert out["optimal_threshold_weight"] == 5.0
    assert out["pr_auc"] > 0.0

    out2 = extract_truth_space_metrics_at_threshold([{**recs[0]}, {**recs[1], "truth_threshold": 5.0, "p": 0.0}], 5.0)
    assert out2["precision"] == 0.0
    assert out2["max_f1"] == 0.66
    assert out2["optimal_threshold_weight"] == 5.0


def test_compute_cluster_graph_metrics_custom_hairball_cutoff_and_null_truth(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        "CREATE TABLE cl4 AS SELECT 'c4' AS cluster_id, i::BIGINT AS unique_id FROM range(1,5) t(i); "
        "CREATE TABLE ed4 AS SELECT i::BIGINT AS unique_id_l, (i+1)::BIGINT AS unique_id_r, 5.0 AS match_weight FROM range(1,4) t(i); "
        "CREATE TABLE cl_ms (unique_id VARCHAR, cluster_id VARCHAR); INSERT INTO cl_ms VALUES ('a:1','c1'),('b:1','c2'); "
        "CREATE TABLE tr_ms (source_dataset VARCHAR, unique_id BIGINT, cluster VARCHAR); INSERT INTO tr_ms VALUES ('src_a',1,NULL),('src_b',1,NULL);"
    )
    gm_tight = runner.compute_cluster_graph_metrics(con, "cl4", "ed4", hairball_node_cutoff=3)
    gm_loose = runner.compute_cluster_graph_metrics(con, "cl4", "ed4", hairball_node_cutoff=10)
    bm = runner.compute_bcubed_metrics(con, "cl_ms", "tr_ms", "cluster")
    assert any(c.get("is_oversized_hairball") is True for c in gm_tight.suspicious_clusters)
    assert not any(c.get("is_oversized_hairball") is True for c in gm_loose.suspicious_clusters)
    assert (bm["b3_precision"], bm["b3_recall"], bm["b3_f1"]) == (1.0, 1.0, 1.0)


def test_run_cluster_job_single_source_link_only_uses_connected_components(tmp_path: Path) -> None:
    """Verify run_cluster_job uses connected_components rather than single_best_links when only 1 active source exists."""
    with ProjectStore(tmp_path / "ss_lo_proj") as st:
        st.initialize_layout("SingleLinkOnly")
        st.write_config({**st.read_config(), "link_mode": "link_only", "sources": [{"name": "a"}]})
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE norm_a (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_a VALUES (1,'S'),(2,'S'),(3,'S'),(4,'J'); "
            "CREATE TABLE scored_pairs (unique_id_l BIGINT, unique_id_r BIGINT, match_weight DOUBLE, match_probability DOUBLE); "
            "INSERT INTO scored_pairs VALUES (1,2,5.0,0.95),(2,3,5.0,0.95)"
        )
        with st.uow() as s:
            s.add_all(
                [
                    Job(id="j_ss_lo", kind="cluster", status="running"),
                    ModelVersion(
                        version="v1",
                        kind="em",
                        applied=True,
                        threshold_weight=0.0,
                        settings_json={"link_type": "dedupe_only"},
                    ),
                ]
            )

        runner.run_cluster_job(
            JobContext(
                "j_ss_lo", "cluster", {"threshold_match_weight": 0.0, "model_version": "v1"}, st, threading.Event()
            )
        )
        cmap = dict(
            con.execute("SELECT CAST(unique_id AS BIGINT), CAST(cluster_id AS VARCHAR) FROM clusters_v1").fetchall()
        )
        assert len({cmap[1], cmap[2], cmap[3]}) == 1
        assert cmap[4] != cmap[1]


def test_multisource_single_truth_col_bcubed_and_auto_tune(tmp_path: Path) -> None:
    """Verify multisource project with truth_col on 1 of 2 sources wraps _fuse_multi_truth so B-Cubed and auto-tuning succeed."""
    with ProjectStore(tmp_path / "ms_single_truth") as st:
        st.initialize_layout("MsSingleTruth")
        cfg = {
            **st.read_config(),
            "link_mode": "link_and_dedupe",
            "sources": [{"name": "a", "truth_col": "truth_a"}, {"name": "b"}],
        }
        st.write_config(cfg)
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE norm_a (unique_id BIGINT, surname VARCHAR, truth_a VARCHAR); INSERT INTO norm_a VALUES (1,'Smith','e1'),(2,'Smith','e1'),(3,'Jones','e2'),(4,'White','e3'); "
            "CREATE TABLE norm_b (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_b VALUES (10,'Smith'),(11,'Brown'); "
            "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l BIGINT, source_dataset_r VARCHAR, unique_id_r BIGINT, match_weight DOUBLE); "
            "INSERT INTO scored_pairs VALUES ('a',1,'a',2,5.0),('a',1,'b',10,5.0),('a',2,'b',10,5.0),('a',3,'a',4,-2.0)"
        )
        ctx = JobContext("j_tune_ms", "cluster", {}, st, threading.Event())

        truth_res = runner.resolve_truth_table_and_col(con, st, cfg=cfg)
        summ_direct = runner.cluster_predictions(
            con, scored_table="scored_pairs", threshold_match_weight=0.0, output_table="cl_ms", cfg=cfg
        )
        bm = runner.compute_bcubed_metrics(con, "cl_ms", truth_res[0], truth_res[2], cfg=cfg) if truth_res else {}
        tuned_tw, tuned_summ = runner._auto_tune_cluster_threshold(
            con, ctx, None, 0.0, "connected_components", "lowest_id", ["norm_a", "norm_b"], False
        )

        assert truth_res == ("_fuse_multi_truth", "unique_id", "cluster")
        assert summ_direct.total_clusters == 4
        assert (bm["b3_precision"], bm["b3_recall"], bm["b3_f1"]) == (1.0, 1.0, 1.0)
        assert tuned_summ is not None
        assert tuned_tw >= 0.0
        assert tuned_summ.total_clusters == 4

        con.execute(
            "INSERT INTO norm_b VALUES (1,'Overlap1'),(2,'Overlap2'),(3,'Overlap3'),(4,'Overlap4'); "
            "CREATE TABLE sc_overlap (source_dataset_l VARCHAR, unique_id_l BIGINT, source_dataset_r VARCHAR, unique_id_r BIGINT, match_weight DOUBLE); "
            "INSERT INTO sc_overlap VALUES ('a',1,'a',2,6.0),('a',1,'a',3,-2.0),('b',3,'b',4,8.0),('a',1,'b',2,-4.0),('a',1,'b',10,5.0)"
        )
        pm = runner.compute_pairwise_truth_metrics(
            con, "sc_overlap", truth_res[0], truth_res[2], threshold_weight=0.0, cfg=cfg
        )
        assert (pm["precision"], pm["recall"], pm["f1"]) == (1.0, 1.0, 1.0)
        assert pm["optimal_threshold_weight"] > 0.0
        con.execute(
            "CREATE OR REPLACE TABLE scored_pairs AS SELECT 'a' AS source_dataset_l, 1::BIGINT AS unique_id_l, 'b' AS source_dataset_r, 10::BIGINT AS unique_id_r, 5.0 AS match_weight"
        )
        tw_lo, _ = runner._auto_tune_cluster_threshold(
            con, ctx, None, 2.5, "single_best_links", "lowest_id", ["norm_a", "norm_b"], True
        )
        assert tw_lo == 2.5


def test_pairwise_truth_metrics_honors_cfg_link_mode(tmp_path: Path) -> None:
    """Verify compute_pairwise_truth_metrics and _auto_tune_cluster_threshold honor cfg['link_mode'] when link_type is None."""
    with ProjectStore(tmp_path / "cfg_lt_proj") as st:
        st.initialize_layout("CfgLinkMode")
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE norm_a (unique_id BIGINT, cluster VARCHAR); INSERT INTO norm_a VALUES (1,'e1'),(2,'e1'); "
            "CREATE TABLE norm_b (unique_id BIGINT, cluster VARCHAR); INSERT INTO norm_b VALUES (10,'e1'); "
            "CREATE TABLE sc_cross (source_dataset_l VARCHAR, unique_id_l BIGINT, source_dataset_r VARCHAR, unique_id_r BIGINT, match_weight DOUBLE); "
            "INSERT INTO sc_cross VALUES ('a',1,'b',10,5.0),('a',2,'b',10,5.0); "
            "CREATE TABLE sc_stale (source_dataset_l VARCHAR, unique_id_l BIGINT, source_dataset_r VARCHAR, unique_id_r BIGINT, match_weight DOUBLE); "
            "INSERT INTO sc_stale VALUES ('a',1,'b',10,5.0),('a',2,'b',10,5.0),('a',1,'a',2,-3.0);"
        )
        cfg_ld = {
            **st.read_config(),
            "link_mode": "link_and_dedupe",
            "sources": [{"name": "a", "truth_col": "cluster"}, {"name": "b", "truth_col": "cluster"}],
        }
        cfg_lo = {**cfg_ld, "link_mode": "link_only"}
        st.write_config(cfg_ld)
        t_tbl, _, t_col = runner.resolve_truth_table_and_col(con, st, cfg=cfg_ld) or ("", "", "")

        m_ld = runner.compute_pairwise_truth_metrics(con, "sc_cross", t_tbl, t_col, threshold_weight=0.0, cfg=cfg_ld)
        m_lo = runner.compute_pairwise_truth_metrics(con, "sc_stale", t_tbl, t_col, threshold_weight=0.0, cfg=cfg_lo)

        assert m_ld["recall"] == pytest.approx(2.0 / 3.0, abs=1e-4)
        assert m_ld["f1"] == pytest.approx(0.8, abs=1e-4)
        assert (m_lo["precision"], m_lo["recall"], m_lo["f1"]) == (1.0, 1.0, 1.0)

        con.execute("CREATE OR REPLACE TABLE scored_pairs AS SELECT * FROM sc_cross")
        ctx = JobContext("j_cfg_lt", "cluster", {}, st, threading.Event())
        tuned_tw, tuned_summ = runner._auto_tune_cluster_threshold(
            con, ctx, None, 0.0, "connected_components", "lowest_id", ["norm_a", "norm_b"], False
        )
        assert tuned_summ is not None
        assert tuned_tw >= 0.0


def test_truth_resolution_maps_physical_tables_to_logical_sources(tmp_path: Path) -> None:
    """Verify resolve_truth_table_and_col emits logical source names when physical table names differ."""
    with ProjectStore(tmp_path / "truth_phys_proj") as st:
        st.initialize_layout("TruthPhys")
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE customers_v2 (cust_id BIGINT, GT_Cluster VARCHAR); "
            "INSERT INTO customers_v2 VALUES (1, 'e1'), (2, 'e2'); "
            "CREATE TABLE orders_v2 (ord_id BIGINT, gt_cluster VARCHAR); "
            "INSERT INTO orders_v2 VALUES (10, 'e1'), (20, 'e3'); "
            "CREATE TABLE sc_phys (source_dataset_l VARCHAR, unique_id_l BIGINT, source_dataset_r VARCHAR, unique_id_r BIGINT, match_weight DOUBLE); "
            "INSERT INTO sc_phys VALUES ('SRC_crm_alias', 1, 'NORM_erp', 10, 6.0);"
        )
        cfg = {
            **st.read_config(),
            "link_mode": "link_and_dedupe",
            "sources": [
                {
                    "name": "CRM",
                    "alias": "crm_alias",
                    "table": "customers_v2",
                    "unique_id_col": "cust_id",
                    "truth_col": "gt_cluster",
                },
                {"name": "ERP", "table": "orders_v2", "unique_id_col": "ord_id", "truth_col": "GT_CLUSTER"},
            ],
        }
        st.write_config(cfg)

        entries = runner.resolve_all_truth_tables(con, st, cfg=cfg)
        resolved = runner.resolve_truth_table_and_col(con, st, cfg=cfg)
        assert resolved is not None
        t_tbl, _, t_col = resolved
        srcs = {r[0] for r in con.execute(f"SELECT DISTINCT source_dataset FROM {t_tbl}").fetchall()}
        pw = runner.compute_pairwise_truth_metrics(con, "sc_phys", t_tbl, t_col, threshold_weight=0.0, cfg=cfg)

        assert entries == [("customers_v2", "cust_id", "GT_Cluster"), ("orders_v2", "ord_id", "gt_cluster")]
        assert srcs == {"CRM", "ERP"}
        assert (pw["precision"], pw["recall"], pw["f1"]) == (1.0, 1.0, 1.0)


def test_mixed_case_source_dataset_metrics_and_clustering(tmp_path: Path) -> None:
    """Verify mixed-case SRC_/NORM_ prefixes and aliases align across B-Cubed, pairwise truth, graph metrics, and clustering."""
    with ProjectStore(tmp_path / "mixed_src_proj") as st:
        st.initialize_layout("MixedSrc")
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE norm_Sales_A (unique_id BIGINT, cluster VARCHAR); "
            "INSERT INTO norm_Sales_A VALUES (1, 'e1'), (2, 'e1'), (3, 'e2'); "
            "CREATE TABLE norm_Sales_B (unique_id BIGINT, cluster VARCHAR); "
            "INSERT INTO norm_Sales_B VALUES (10, 'e1'), (20, 'e3'); "
            "CREATE TABLE truth_ms (unique_id BIGINT, source_dataset VARCHAR, cluster VARCHAR); "
            "INSERT INTO truth_ms VALUES (1, 'Sales_A', 'e1'), (2, 'Sales_A', 'e1'), (3, 'Sales_A', 'e2'), (10, 'Sales_B', 'e1'), (20, 'Sales_B', 'e3'); "
            "CREATE TABLE sc_mixed (source_dataset_l VARCHAR, unique_id_l BIGINT, source_dataset_r VARCHAR, unique_id_r BIGINT, match_weight DOUBLE); "
            "INSERT INTO sc_mixed VALUES ('SRC_Sales_A', 1, 'NORM_sales_b', 10, 6.0), ('sales_a', 2, 'SRC_sales_b', 10, 5.0), ('SRC_Sales_A', 1, 'sales_a', 2, 4.5); "
            "CREATE TABLE sc_line (source_dataset_l VARCHAR, unique_id_l BIGINT, source_dataset_r VARCHAR, unique_id_r BIGINT, match_weight DOUBLE); "
            "INSERT INTO sc_line VALUES ('SRC_Sales_A', 1, 'NORM_sales_b', 10, 6.0), ('sales_a', 2, 'SRC_sales_b', 10, 5.0); "
            "CREATE TABLE cl_colon (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO cl_colon VALUES ('c1', 'SRC_Sales_A:1'), ('c1', 'sales_a:2'), ('c1', 'NORM_sales_b:10'), ('c2', 'Sales_A:3'), ('c3', 'Sales_B:20'); "
            "CREATE TABLE cl_ms (cluster_id VARCHAR, unique_id BIGINT, source_dataset VARCHAR); "
            "INSERT INTO cl_ms VALUES ('c1', 1, 'SRC_Sales_A'), ('c1', 2, 'sales_a'), ('c1', 10, 'NORM_sales_b'), ('c2', 3, 'Sales_A'), ('c3', 20, 'Sales_B');"
        )
        cfg = {
            **st.read_config(),
            "link_mode": "link_and_dedupe",
            "sources": [
                {"name": "Sales_A", "alias": "sa", "truth_col": "cluster"},
                {"name": "Sales_B", "alias": "sb", "truth_col": "cluster"},
            ],
        }

        con.execute(
            "CREATE OR REPLACE TABLE sc_alias AS SELECT CASE WHEN source_dataset_l = 'sales_a' THEN 'sa' ELSE source_dataset_l END AS source_dataset_l, unique_id_l, CASE WHEN source_dataset_r = 'NORM_sales_b' THEN 'SRC_sb' ELSE source_dataset_r END AS source_dataset_r, unique_id_r, match_weight FROM sc_mixed"
        )
        pw_cfg = runner.compute_pairwise_truth_metrics(
            con, "sc_alias", "truth_ms", "cluster", threshold_weight=0.0, cfg=cfg
        )
        assert (pw_cfg["precision"], pw_cfg["recall"], pw_cfg["f1"]) == (1.0, 1.0, 1.0)

        for cl_tbl in ("cl_colon", "cl_ms"):
            for eff_cfg in (None, cfg):
                b3 = runner.compute_bcubed_metrics(con, cl_tbl, "truth_ms", "cluster", cfg=eff_cfg)
                assert (b3["b3_precision"], b3["b3_recall"], b3["b3_f1"]) == (1.0, 1.0, 1.0)
                gm = runner.compute_cluster_graph_metrics(
                    con, cl_tbl, scored_table="sc_line", threshold_match_weight=0.0, cfg=eff_cfg
                )
                assert (gm.total_clusters, gm.multi_record_clusters, gm.singletons) == (3, 1, 2)
                assert gm.density_summary["min_density"] == pytest.approx(2.0 / 3.0, abs=1e-4)
                assert gm.density_summary["mean_density"] == pytest.approx(8.0 / 9.0, abs=1e-4)

        summ = runner.cluster_predictions(
            con,
            scored_table="sc_line",
            threshold_match_weight=0.0,
            output_table="cl_out_mixed",
            input_tables=["norm_Sales_A", "norm_Sales_B"],
            cfg=None,
        )
        assert (summ.total_records, summ.total_clusters, summ.multi_record_clusters, summ.singletons) == (5, 3, 1, 2)


def test_mixed_norm_and_custom_table_resolution_ignores_unrelated_tables(tmp_path: Path) -> None:
    """Verify mixed norm_<name> + custom table config resolves all sources across truth metrics and clustering."""
    with ProjectStore(tmp_path / "mixed_tbl_proj") as st:
        st.initialize_layout("MixedTbl")
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE NORM_CRM (unique_id BIGINT, cluster VARCHAR); "
            "INSERT INTO NORM_CRM VALUES (1, 'e1'), (2, 'e2'); "
            "CREATE TABLE orders_v2 (ord_id BIGINT, gt_col VARCHAR); "
            "INSERT INTO orders_v2 VALUES (10, 'e1'), (20, 'e3'); "
            "CREATE TABLE unrelated_extra (unique_id BIGINT, cluster VARCHAR); "
            "INSERT INTO unrelated_extra VALUES (999, 'bad_entity'); "
            "CREATE TABLE sc_mixed_tbl (source_dataset_l VARCHAR, unique_id_l BIGINT, source_dataset_r VARCHAR, unique_id_r BIGINT, match_weight DOUBLE); "
            "INSERT INTO sc_mixed_tbl VALUES ('crm', 1, 'erp', 10, 6.0);"
        )
        cfg = {
            **st.read_config(),
            "link_mode": "link_and_dedupe",
            "sources": [
                {"name": "CRM"},
                {"name": "ERP", "table": "orders_v2", "unique_id_col": "ord_id", "truth_col": "gt_col"},
            ],
        }
        st.write_config(cfg)

        resolved_tbls = runner._resolve_cfg_input_tables(con, cfg)
        truth_res = runner.resolve_truth_table_and_col(con, st, cfg=cfg)
        assert truth_res is not None
        t_tbl, _, t_col = truth_res
        truth_srcs = {r[0] for r in con.execute(f"SELECT DISTINCT source_dataset FROM {t_tbl}").fetchall()}
        pw = runner.compute_pairwise_truth_metrics(con, "sc_mixed_tbl", t_tbl, t_col, threshold_weight=0.0, cfg=cfg)
        disc_tbls = runner._discover_entity_input_tables(con, None, cfg=cfg)
        cl_summ = runner.cluster_predictions(
            con,
            scored_table="sc_mixed_tbl",
            threshold_match_weight=0.0,
            output_table="cl_mixed_tbl",
            input_tables=None,
            cfg=cfg,
        )

        assert resolved_tbls == {"CRM": "NORM_CRM", "ERP": "orders_v2"}
        assert truth_srcs == {"CRM", "ERP"}
        assert (pw["precision"], pw["recall"], pw["f1"]) == (1.0, 1.0, 1.0)
        assert disc_tbls == ["NORM_CRM", "orders_v2"]
        assert (cl_summ.total_records, cl_summ.total_clusters, cl_summ.multi_record_clusters, cl_summ.singletons) == (
            4,
            3,
            1,
            2,
        )
