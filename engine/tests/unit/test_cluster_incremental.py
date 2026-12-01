"""Unit tests for P-14 touched-subgraph incremental matching, overlay staging, rollback, and bridge resolution."""

from __future__ import annotations

import contextlib
import sqlite3
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import duckdb
import pyarrow.parquet as pq
import pytest

from fused_engine import sqlutil
from fused_engine.api.routers import outputs
from fused_engine.cluster import incremental, runner
from fused_engine.jobs.context import CancellableCursor, JobCancelledException, JobContext
from fused_engine.schemas import BridgeResolveRequest, IncrementalMatchRequest
from fused_engine.storage.store import ProjectStore, write_parquet_atomic

if TYPE_CHECKING:
    from httpx import AsyncClient

_INC_STAGING_OBJS = ("_fused_inc_new_assigned", "_fused_inc_base", "_fused_inc_base_tbl", "_fused_inc_overlay")


def _lnk(uid: str, *ws: tuple[str, float]) -> dict[str, Any]:
    return {"unique_id": uid, "candidate_links": [{"target_uid": t, "match_weight": w} for t, w in ws]}


def test_p14_touched_subgraph_incremental_match_and_bridges(tmp_path: Path) -> None:
    """Verify P-14 induced touched-subgraph incremental re-clustering, equi-join candidate SQL, and bridge resolution."""
    with ProjectStore(tmp_path / "inc") as st:
        st.initialize_layout("Incremental")
        con = st.get_duckdb_cursor()
        p_v1 = st.cache_dir / "clusters_v1.parquet"
        write_parquet_atomic(st, "SELECT 'c1' AS cluster_id, 'n1' AS unique_id UNION ALL SELECT 'c2', 'n2'", p_v1, con=con, mount_view_as="clusters")

        res = incremental.match_incremental_subgraph(con, st, [_lnk("new1", ("n1", 5.0)), _lnk("new2")], clusters_table="clusters", threshold_weight=0.0, model_version="v1")
        am = {a["unique_id"]: a for a in res["assigned"]}
        assert am["new1"]["cluster_id"] == "c1"
        assert am["new2"]["status"] == "singleton"

        rb = incremental.match_incremental_subgraph(con, st, [_lnk("b1", ("n1", 8.0), ("n2", 7.0))], clusters_table="clusters", threshold_weight=0.0, model_version="v1")
        assert len(rb["bridges_queued"]) == 1
        assert rb["assigned"][0]["status"] == "bridge_pending"
        bid = outputs.list_bridge_items(store=st)[0].id
        outputs.resolve_bridge(bridge_id=bid, req=BridgeResolveRequest(action="merge", target_cluster_id="c1"), store=st)
        cmap = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
        assert cmap["n1"] == "c1"
        assert cmap["n2"] == "c1"
        assert cmap["b1"] == "c1"
        assert cmap["new2"] == "new2"

        con.execute("DROP VIEW IF EXISTS clusters")
        con.execute("CREATE OR REPLACE VIEW clusters_v2 AS SELECT 'c1' AS cluster_id, 'u1' AS unique_id")
        con.execute("CREATE OR REPLACE VIEW clusters_v10 AS SELECT 'c1' AS cluster_id, 'u1' AS unique_id")
        targets: list[str] = []

        def _mock_write(self_st: Any, q: Any, tp: Any, **kw: Any) -> Any:
            targets.append(Path(tp).name)
            return write_parquet_atomic(self_st, q, tp, **kw)

        with patch("fused_engine.api.routers.outputs.ProjectStore.write_parquet_atomic", side_effect=_mock_write, autospec=True):
            outputs._apply_bridge_resolution_to_clusters(st, "u1", ["c1"], "merge", "c1")
        assert targets == ["clusters_v10.parquet"]

        con.execute("CREATE TABLE src_p (unique_id VARCHAR, first_name VARCHAR, city VARCHAR); INSERT INTO src_p VALUES ('p1','Jonathan','London');")
        con.execute("DROP VIEW IF EXISTS clusters; CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c_p1', 'p1');")
        res_splink = incremental.match_incremental_subgraph(
            con, st, [{"unique_id": "d1", "first_name": "Jonathon", "city": "London"}, {"unique_id": "d2", "first_name": "Jonathon", "city": "London"}], clusters_table="clusters", threshold_weight=0.0, persist=False
        )
        by_splink = {a["unique_id"]: a for a in res_splink["assigned"]}
        assert by_splink["d1"]["cluster_id"] == "c_p1"
        assert by_splink["d2"]["cluster_id"] == "c_p1"


def test_inc_zero_uid_corruption(tmp_path: Path) -> None:
    """Verify INC-ZERO-UID-CORRUPTION: integer 0 uid and target_uid are preserved, not treated as falsy."""
    with ProjectStore(tmp_path / "inc_zero") as st:
        st.initialize_layout("IncZero")
        con = st.get_duckdb_cursor()
        p_v1 = st.cache_dir / "clusters_v1.parquet"
        write_parquet_atomic(st, "SELECT 'c0' AS cluster_id, 'node_zero' AS unique_id UNION ALL SELECT 'c1', '1'", p_v1, con=con, mount_view_as="clusters")

        rec_zero = {"unique_id": 0, "candidate_links": [{"target_uid": "node_zero", "match_weight": 5.0}]}
        res = incremental.match_incremental_subgraph(con, st, [rec_zero], clusters_table="clusters", threshold_weight=0.0, model_version="v1", persist=False)
        assigned = res["assigned"]
        assert len(assigned) >= 1
        assert assigned[0]["unique_id"] == "0"
        assert assigned[0]["cluster_id"] == "c0"

        con.execute("CREATE OR REPLACE VIEW clusters AS SELECT 'c0' AS cluster_id, '0' AS unique_id")
        rec_link_zero = {"unique_id": 2, "candidate_links": [{"target_uid": 0, "match_weight": 4.5}]}
        res2 = incremental.match_incremental_subgraph(con, st, [rec_link_zero], clusters_table="clusters", threshold_weight=0.0, model_version="v1", persist=False)
        by_uid = {a["unique_id"]: a for a in res2["assigned"]}
        assert "2" in by_uid
        assert by_uid["2"]["cluster_id"] == "c0"


def test_inc_view_ddl_multiline_collapse() -> None:
    """Verify INC-VIEW-DDL-MULTILINE-COLLAPSE: Multiline SQL in base view is cleanly parsed with whitespace separation."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            """CREATE OR REPLACE VIEW multiline_clusters AS
            SELECT
                'c1' AS cluster_id,
                'u1' AS unique_id
            UNION ALL
            SELECT
                'c2' AS cluster_id,
                'u2' AS unique_id"""
        )
        overlay_sql = incremental._stage_incremental_overlay(con, [{"unique_id": "u3", "cluster_id": "c1"}], "multiline_clusters")
        con.execute(f"CREATE OR REPLACE VIEW test_merged AS\n{overlay_sql}")
        rows = con.execute("SELECT cluster_id, unique_id FROM test_merged ORDER BY unique_id").fetchall()
        assert len(rows) == 3
        assert {r[1] for r in rows} == {"u1", "u2", "u3"}
    finally:
        con.close()


def test_multisource_incremental_collision_low_card_and_cancellation(tmp_path: Path) -> None:
    """Verify multisource UID qualification, low-cardinality exact-only SQL, and cancellation propagation."""
    with ProjectStore(tmp_path / "ms_inc") as st:
        st.initialize_layout("MultiInc")
        con = st.get_duckdb_cursor()
        con.execute(
            "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO clusters VALUES ('c_a', 'a:5'), ('c_b', 'b:5'), ('c_other', 'a:99'); "
            "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO scored_pairs VALUES ('delta','1','a','5',6.0), ('delta','1','b','5',7.0), ('other','1','a','99',5.0);"
        )
        res = incremental.match_incremental_subgraph(con, st, [{"unique_id": "1", "source_dataset": "delta"}], clusters_table="clusters", threshold_weight=0.0, persist=False)
        assert res["touched_clusters"] == ["c_a", "c_b"]
        assert len(res["bridges_queued"]) == 1
        assert (res["bridges_queued"][0]["uid"], res["bridges_queued"][0]["src"]) == ("1", "delta")

        res_pair = incremental.match_incremental_subgraph(
            con,
            st,
            [{"unique_id": "1", "source_dataset": "src_x", "candidate_links": [{"target_uid": "a:5", "match_weight": 5.0}]}, {"unique_id": "1", "source_dataset": "src_y"}],
            clusters_table="clusters",
            threshold_weight=0.0,
            persist=False,
        )
        by_u = {a["unique_id"]: a for a in res_pair["assigned"]}
        assert by_u["x:1"]["cluster_id"] == "c_a"
        assert by_u["y:1"]["cluster_id"] == "y:1"
        assert by_u["y:1"]["status"] == "singleton"

        con.execute("CREATE TABLE src_people (unique_id VARCHAR, first_name VARCHAR, gender VARCHAR)")
        con.executemany("INSERT INTO src_people VALUES (?, ?, ?)", [(f"p{i}", f"Name_{i:03d}_x", "Male" if i % 2 == 0 else "Female") for i in range(40)])
        res_within = incremental.match_incremental_subgraph(
            con,
            st,
            [{"unique_id": "dw1", "source_dataset": "people", "first_name": "UniqueNew", "gender": "Female"}, {"unique_id": "dw2", "source_dataset": "people", "first_name": "UniqueNew", "gender": "Female"}],
            clusters_table="clusters",
            threshold_weight=0.0,
            persist=False,
        )
        by_w = {a["unique_id"]: a["cluster_id"] for a in res_within["assigned"]}
        assert by_w["people:dw1"] == by_w["people:dw2"]

        ev = threading.Event()
        ev.set()
        cc: Any = CancellableCursor(con._raw if hasattr(con, "_raw") else con, JobContext("j_cancel", "incremental_match", {}, st, ev))
        with pytest.raises(JobCancelledException):
            incremental.match_incremental_subgraph(cc, st, [{"unique_id": "1", "source_dataset": "delta"}], clusters_table="clusters", persist=False)


def test_apply_bridge_resolution_replaces_physical_clusters_v_table(tmp_path: Path) -> None:
    """Verify apply_bridge_resolution_to_clusters drops a physical clusters_v* table before creating the view."""
    with ProjectStore(tmp_path / "bridge_tbl_proj") as st:
        st.initialize_layout("BridgeTblProj")
        con = st.get_duckdb_cursor()
        con.execute("CREATE TABLE clusters_v0001 AS SELECT 'c1' AS cluster_id, 'a' AS unique_id UNION ALL SELECT 'c2', 'b'")

        runner.apply_bridge_resolution_to_clusters(st, "br1", ["c1", "c2"], "merge", "c1")

        rows_v = dict(con.execute("SELECT unique_id, cluster_id FROM clusters_v0001").fetchall())
        rows_c = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
        assert rows_v == {"a": "c1", "b": "c1", "br1": "c1"}
        assert rows_c == rows_v


def test_detect_multisource_skips_colon_heuristic_for_explicit_single_dedupe(tmp_path: Path) -> None:
    """Verify _detect_multisource ignores ':' in unique_id when cfg explicitly sets single-source dedupe without source_dataset."""
    with ProjectStore(tmp_path / "ms_detect_proj") as st:
        st.initialize_layout("MsDetectProj")
        con = st.get_duckdb_cursor()
        con.execute("CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c1', 'ns:1'), ('c2', 'ns:2');")
        st.write_config({**st.read_config(), "link_mode": "dedupe_only", "sources": [{"name": "people"}]})

        assert incremental._detect_multisource(con, st, "clusters", "missing_edges") is False
        assert incremental._detect_multisource(con, None, "clusters", "missing_edges") is True

        con.execute("CREATE TABLE clusters_src (cluster_id VARCHAR, unique_id VARCHAR, source_dataset VARCHAR); INSERT INTO clusters_src VALUES ('c1', 'ns:1', 'a');")
        assert incremental._detect_multisource(con, st, "clusters_src", "missing_edges") is True


def test_detect_multisource_default_empty_sources_enables_colon_check_and_match(tmp_path: Path) -> None:
    """Verify default ProjectStore config (link_mode='dedupe', sources=[]) keeps colon multisource detection active."""
    with ProjectStore(tmp_path / "ms_default_proj") as st:
        st.initialize_layout("MsDefaultProj")
        con = st.get_duckdb_cursor()
        con.execute("CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c1', 'a:1'), ('c2', 'b:2');")
        con.execute("CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('src_a', '1', 'src_a', '99', 6.0);")

        assert incremental._detect_multisource(con, st, "clusters", "scored_pairs") is True
        res = incremental.match_incremental_subgraph(con, st, [{"unique_id": "99", "source_dataset": "a"}], clusters_table="clusters", existing_edges_table="scored_pairs", persist=False)
        assert res["assigned"] == [{"unique_id": "a:99", "cluster_id": "c1", "status": "joined"}]


def test_incremental_splink_scoring_avoids_double_prefixing(tmp_path: Path) -> None:
    """Verify incremental Splink scoring avoids double-prefixing already-prefixed colon UIDs."""
    with ProjectStore(tmp_path / "inc_nopfx") as st:
        st.initialize_layout("IncNoPfx")
        ic = st.get_duckdb_cursor()
        ic.execute(
            "CREATE TABLE src_a (unique_id VARCHAR, first_name VARCHAR); "
            "INSERT INTO src_a VALUES ('a:ns:2', 'Alice'), ('src_a:ns:3', 'Bob'); "
            "CREATE TABLE src_b (unique_id VARCHAR, first_name VARCHAR); "
            "INSERT INTO src_b VALUES ('urn:9', 'Zed'); "
            "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO clusters VALUES ('cl_2', 'a:ns:2'), ('cl_3', 'a:ns:3');"
        )
        edges_cl: dict[str, list[dict[str, Any]]] = {}
        incremental._score_unscored_with_splink(
            ic,
            [{"unique_id": "a:ns:2", "first_name": "Alice"}, {"unique_id": "a:ns:9", "first_name": "Bob"}],
            ["src_a"],
            edges_cl,
            store=st,
            cfg=None,
            threshold_weight=0.0,
            model_version="v0001",
            is_ms=True,
            uid_cols=(),
            src_uid_map={},
            src_canon_map={"a": "a"},
        )
        assert any(e["target_uid"] == "a:ns:3" for e in edges_cl["a:ns:9"])
        assert "a:ns:2" not in edges_cl


def test_inc_null_attr_not_stringified_and_falsy_fallback_preserved(tmp_path: Path) -> None:
    """Verify explicit None attrs stay NULL (not 'None') and 0/False lowercase fallbacks are kept in incremental matching."""
    assert incremental._ci_record_val({"MiddleName": None}, "MiddleName") is None
    assert incremental._ci_record_val({"agebucket": 0}, "AgeBucket") == 0
    assert incremental._ci_record_val({"active": False}, "Active") is False

    with ProjectStore(tmp_path / "inc_null_attr") as st:
        st.initialize_layout("IncNullAttr")
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                'CREATE TABLE src_people (unique_id VARCHAR, "FirstName" VARCHAR, "City" VARCHAR, "MiddleName" VARCHAR, "Notes" VARCHAR, "AgeBucket" INT); '
                "INSERT INTO src_people VALUES "
                "('p1', 'Alice', 'London', 'Mae', 'none', 1), "
                "('p2', 'Bob', 'Paris', 'Ray', 'ok', 0); "
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
                "INSERT INTO clusters VALUES ('c1', 'p1'), ('c2', 'p2');"
            )
            res = incremental.match_incremental_subgraph(
                con,
                st,
                [
                    {"unique_id": "d1", "FirstName": "Alice", "City": "London", "MiddleName": None, "Notes": None, "AgeBucket": None},
                    {"unique_id": "d2", "FirstName": "Bob", "City": None, "MiddleName": None, "Notes": None, "agebucket": 0},
                    {"unique_id": "d3", "FirstName": None, "City": None, "MiddleName": None, "Notes": None, "AgeBucket": None},
                ],
                clusters_table="clusters",
                threshold_weight=0.0,
                persist=False,
            )
            by_uid = {a["unique_id"]: a for a in res["assigned"]}
            assert by_uid["d1"]["cluster_id"] == "c1"
            assert by_uid["d1"]["status"] == "joined"
            assert by_uid["d2"]["cluster_id"] == "c2"
            assert by_uid["d2"]["status"] == "joined"
            assert by_uid["d3"]["cluster_id"] == "d3"
            assert by_uid["d3"]["status"] == "singleton"
        finally:
            con.close()


def test_execute_incremental_job_rollback_parquet_views_on_cancel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify multi-chunk _execute_incremental_job restores Parquet-backed clusters + clusters_v0001 views and drops staging on cancel."""
    with ProjectStore(tmp_path / "inc_rb_pq") as st:
        st.initialize_layout("IncRbPq")
        con = st.get_duckdb_cursor()
        write_parquet_atomic(st, "SELECT 'c1' AS cluster_id, 'p1' AS unique_id", st.cache_dir / "clusters_v0001.parquet", con=con, mount_view_as="clusters_v0001")
        st.hydrate_views(con=con)
        con.execute("CREATE TABLE src_delta AS SELECT ('d_' || i::VARCHAR) AS unique_id, md5(i::VARCHAR) AS name FROM range(10005) t(i)")
        ev = threading.Event()
        calls = 0
        orig_match = runner.match_incremental_subgraph

        def _match_then_cancel(*args: Any, **kwargs: Any) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            res = orig_match(*args, **kwargs)
            if calls == 1:
                ev.set()
            return res

        monkeypatch.setattr(outputs, "match_incremental_subgraph", _match_then_cancel)
        with pytest.raises(JobCancelledException):
            outputs._execute_incremental_job(JobContext("j_rb_cancel", "incremental_match", {}, st, ev), st, IncrementalMatchRequest(source_name="delta", model_version="v0001"))

        chk = st.get_duckdb_cursor()
        try:
            assert calls == 1
            assert chk.execute("SELECT cluster_id, unique_id FROM clusters").fetchall() == [("c1", "p1")]
            assert chk.execute("SELECT cluster_id, unique_id FROM clusters_v0001").fetchall() == [("c1", "p1")]
            assert all(not sqlutil.table_exists(chk, t) for t in _INC_STAGING_OBJS)
        finally:
            chk.close()


def test_execute_incremental_job_rollback_physical_table_on_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify multi-chunk _execute_incremental_job renames _fused_inc_base_tbl back to physical clusters table on chunk error."""
    with ProjectStore(tmp_path / "inc_rb_tbl") as st_tbl:
        st_tbl.initialize_layout("IncRbTbl")
        con_t = st_tbl.get_duckdb_cursor()
        con_t.execute("CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c1', 'p1'); CREATE TABLE src_delta AS SELECT ('d_' || i::VARCHAR) AS unique_id FROM range(10005) t(i)")
        calls_t = 0
        orig_match_t = runner.match_incremental_subgraph

        def _match_then_boom(*args: Any, **kwargs: Any) -> dict[str, Any]:
            nonlocal calls_t
            calls_t += 1
            if calls_t == 2:
                raise RuntimeError("chunk 2 boom")
            return orig_match_t(*args, **kwargs)

        monkeypatch.setattr(outputs, "match_incremental_subgraph", _match_then_boom)
        with pytest.raises(RuntimeError, match="chunk 2 boom"):
            outputs._execute_incremental_job(JobContext("j_rb_err", "incremental_match", {}, st_tbl, threading.Event()), st_tbl, IncrementalMatchRequest(source_name="delta"))

        chk_t = st_tbl.get_duckdb_cursor()
        try:
            assert calls_t == 2
            assert chk_t.execute("SELECT cluster_id, unique_id FROM clusters").fetchall() == [("c1", "p1")]
            assert all(not sqlutil.table_exists(chk_t, t) for t in _INC_STAGING_OBJS)
        finally:
            chk_t.close()


def test_attr_str_case_insensitive_fallback_and_precedence(tmp_path: Path) -> None:
    """Verify _ci_record_val preserves exact key precedence (incl. None) and falls back case-insensitively on uppercase delta keys."""
    assert incremental._ci_record_val({"FirstName": None, "FIRSTNAME": "Bob"}, "FirstName") is None
    assert incremental._ci_record_val({"FIRSTNAME": "Alice", "CITY": "London"}, "FirstName") == "Alice"

    with ProjectStore(tmp_path / "inc_upper_cols") as st:
        st.initialize_layout("IncUpperCols")
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                'CREATE TABLE norm_people (unique_id VARCHAR, "FirstName" VARCHAR, "City" VARCHAR); '
                "INSERT INTO norm_people VALUES ('p1', 'Alice', 'London'); "
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
                "INSERT INTO clusters VALUES ('c1', 'p1');"
            )
            res = incremental.match_incremental_subgraph(con, st, [{"unique_id": "d_uc", "FIRSTNAME": "Alice", "CITY": "London"}], clusters_table="clusters", threshold_weight=0.0, persist=False)
            assert res["assigned"] == [{"unique_id": "d_uc", "cluster_id": "c1", "status": "joined"}]
        finally:
            con.close()


def test_persist_incremental_cache_uses_existing_variant_and_clusters_table(tmp_path: Path) -> None:
    """Verify _persist_incremental_cluster_assignments updates existing clusters_v1.parquet when model_version='v0001'."""
    with ProjectStore(tmp_path / "inc_cache_var") as st:
        st.initialize_layout("IncCacheVar")
        con = st.get_duckdb_cursor()
        try:
            p_v1 = st.cache_dir / "clusters_v1.parquet"
            write_parquet_atomic(st, "SELECT 'c1' AS cluster_id, 'p1' AS unique_id", p_v1, con=con, mount_view_as="clusters_v1")
            con.execute('CREATE OR REPLACE VIEW "clusters" AS SELECT cluster_id, unique_id FROM clusters_v1')

            incremental._persist_incremental_cluster_assignments(con, st, [{"unique_id": "p2", "cluster_id": "c1"}], "clusters", "v0001")
            assert not (st.cache_dir / "clusters_v0001.parquet").exists()
            assert pq.read_metadata(p_v1).num_rows == 2
            assert dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall()) == {"p1": "c1", "p2": "c1"}
            assert dict(con.execute("SELECT unique_id, cluster_id FROM clusters_v1").fetchall()) == {"p1": "c1", "p2": "c1"}
        finally:
            con.close()


def test_recluster_induced_subgraph_merges_existing_clusters(tmp_path: Path) -> None:
    """Verify _assign_subgraph_components emits status='merged' when new records connect two existing clusters via _recluster_induced_subgraph."""
    with ProjectStore(tmp_path / "inc_merge") as st:
        st.initialize_layout("IncMerge")
        con = st.get_duckdb_cursor()
        try:
            con.execute("CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c_alpha','1'),('c_alpha','2'),('c_beta','10'),('c_beta','11'),('c_other','99')")
            sg_records = [("new_a", [{"target_uid": "1", "cluster_id": "c_alpha"}, {"target_uid": "new_b"}]), ("new_b", [{"target_uid": "10", "cluster_id": "c_beta"}])]
            assigned, touched = incremental._recluster_induced_subgraph(con, sg_records, {"1": "c_alpha", "10": "c_beta"}, "clusters")
            assert touched == {"c_alpha", "c_beta"}
            by_uid = {a["unique_id"]: a for a in assigned}
            assert by_uid["new_a"] == {"unique_id": "new_a", "cluster_id": "c_alpha", "status": "joined"}
            assert by_uid["new_b"] == {"unique_id": "new_b", "cluster_id": "c_alpha", "status": "joined"}
            assert by_uid["10"] == {"unique_id": "10", "cluster_id": "c_alpha", "status": "merged"}
            assert by_uid["11"] == {"unique_id": "11", "cluster_id": "c_alpha", "status": "merged"}

            incremental.persist_incremental_results(con, st, assigned, [], clusters_table="clusters", model_version="v1")
            rows = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
            assert rows == {"1": "c_alpha", "2": "c_alpha", "10": "c_alpha", "11": "c_alpha", "new_a": "c_alpha", "new_b": "c_alpha", "99": "c_other"}
        finally:
            con.close()


def test_apply_bridge_resolution_syncs_version_variants_and_inmem_table(tmp_path: Path) -> None:
    """Verify apply_bridge_resolution_to_clusters updates existing clusters_v0001.parquet and re-mounts clusters_<ver> when 'clusters' is active."""
    with ProjectStore(tmp_path / "br_sync") as st:
        st.initialize_layout("BrSync")
        st.write_config({**st.read_config(), "active_model_version": "v1"})
        con = st.get_duckdb_cursor()
        try:
            p_v0001 = st.cache_dir / "clusters_v0001.parquet"
            write_parquet_atomic(st, "SELECT 'c1' AS cluster_id, 'a' AS unique_id UNION ALL SELECT 'c2', 'b'", p_v0001, con=con, mount_view_as="clusters_v0001")
            con.execute('CREATE OR REPLACE VIEW "clusters" AS SELECT cluster_id, unique_id FROM clusters_v0001')

            runner.apply_bridge_resolution_to_clusters(st, "br1", ["c1", "c2"], "merge", "c1")

            expected = {"a": "c1", "b": "c1", "br1": "c1"}
            assert not (st.cache_dir / "clusters_v1.parquet").exists()
            assert dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall()) == expected
            assert dict(con.execute("SELECT unique_id, cluster_id FROM clusters_v0001").fetchall()) == expected
        finally:
            con.close()

    with ProjectStore(":memory:") as st_mem:
        st_mem.initialize_layout("BrMem")
        con_m = st_mem.get_duckdb_cursor()
        try:
            con_m.execute("CREATE TABLE clusters_v1 AS SELECT 'c1' AS cluster_id, 'a' AS unique_id UNION ALL SELECT 'c2', 'b'; CREATE VIEW \"clusters\" AS SELECT cluster_id, unique_id FROM clusters_v1;")
            runner.apply_bridge_resolution_to_clusters(st_mem, "br2", ["c1"], "attach", "c1")
            expected_mem = {"a": "c1", "b": "c2", "br2": "c1"}
            assert dict(con_m.execute("SELECT unique_id, cluster_id FROM clusters").fetchall()) == expected_mem
            assert dict(con_m.execute("SELECT unique_id, cluster_id FROM clusters_v1").fetchall()) == expected_mem
        finally:
            con_m.close()


def test_profile_cardinality_and_failed_persist_rollback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify rollback_incremental_staging on failed write_parquet_atomic."""
    with ProjectStore(tmp_path / "inc_fail_rb") as st:
        st.initialize_layout("IncFailRb")
        ic = st.get_duckdb_cursor()
        try:
            write_parquet_atomic(st, "SELECT 'old_c' AS cluster_id, 'old_u' AS unique_id", st.cache_dir / "clusters_v0001.parquet", con=ic, mount_view_as="clusters_v0001")
            ic.execute("CREATE TABLE clusters_v0002 (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters_v0002 VALUES ('c2', 'u2'); CREATE OR REPLACE VIEW \"clusters\" AS SELECT cluster_id, unique_id FROM clusters_v0002;")
            with monkeypatch.context() as mp:
                mp.setattr(st, "write_parquet_atomic", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("parquet write failed")))
                with pytest.raises(OSError, match="parquet write failed"):
                    incremental.persist_incremental_results(ic, st, [{"unique_id": "u3", "cluster_id": "c2"}], [], clusters_table="clusters_v0002", model_version="2")

            assert ic.execute("SELECT cluster_id, unique_id FROM clusters_v0002").fetchall() == [("c2", "u2")]
            assert ic.execute("SELECT cluster_id, unique_id FROM clusters").fetchall() == [("c2", "u2")]
            assert all(not sqlutil.table_exists(ic, t) for t in _INC_STAGING_OBJS)

            st.hydrate_views(con=ic)
            with monkeypatch.context() as mp:
                mp.setattr(st, "write_parquet_atomic", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("view write failed")))
                with pytest.raises(OSError, match="view write failed"):
                    incremental._persist_incremental_cluster_assignments(ic, st, [{"unique_id": "u4", "cluster_id": "old_c"}], "clusters", "v0001")

            assert ic.execute("SELECT cluster_id, unique_id FROM clusters").fetchall() == [("old_c", "old_u")]
            assert all(not sqlutil.table_exists(ic, t) for t in _INC_STAGING_OBJS)
        finally:
            ic.close()


def test_apply_bridge_resolution_targets_clusters_view_version_over_active_config(tmp_path: Path) -> None:
    """Verify apply_bridge_resolution_to_clusters resolves underlying clusters_v* from duckdb_views() before active_model_version."""
    proj = tmp_path / "br_non_active_ver"
    with ProjectStore(proj) as st:
        st.initialize_layout("BrNonActive")
        st.write_config({**st.read_config(), "active_model_version": "v1"})
        with contextlib.closing(st.get_duckdb_cursor()) as con:
            write_parquet_atomic(st, "SELECT 'c_v1' AS cluster_id, 'u_v1' AS unique_id", st.cache_dir / "clusters_v1.parquet", con=con, mount_view_as="clusters_v1")
            con.execute("CREATE TABLE stg_v2 AS SELECT 'c1' AS cluster_id, 'a' AS unique_id UNION ALL SELECT 'c2', 'b'")
            runner.persist_clusters(st, "v2", clusters_table="stg_v2", con=con)

        runner.apply_bridge_resolution_to_clusters(st, "br1", ["c1", "c2"], "merge", "c1")
        runner.apply_bridge_resolution_to_clusters(st, "br2", ["c1"], "attach", "c1")

        with contextlib.closing(st.get_duckdb_cursor()) as chk:
            v1_rows = chk.execute(f"SELECT unique_id, cluster_id FROM read_parquet('{(st.cache_dir / 'clusters_v1.parquet').as_posix()}')").fetchall()
            v2_rows = chk.execute(f"SELECT unique_id, cluster_id FROM read_parquet('{(st.cache_dir / 'clusters_v2.parquet').as_posix()}')").fetchall()
            assert dict(v1_rows) == {"u_v1": "c_v1"}
            assert dict(v2_rows) == {"a": "c1", "b": "c1", "br1": "c1", "br2": "c1"}

        st.write_config({**st.read_config(), "active_model_version": "v2"})

    with ProjectStore(proj) as reopened, contextlib.closing(reopened.get_duckdb_cursor()) as rcon:
        assert dict(rcon.execute("SELECT unique_id, cluster_id FROM clusters").fetchall()) == {"a": "c1", "b": "c1", "br1": "c1", "br2": "c1"}


@pytest.mark.asyncio
async def test_list_bridge_items_surfaces_sqlite_error_as_problem_500(client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify list_bridge_items does not swallow SQLite errors and surfaces HTTP 500 problem+json."""

    def _boom() -> Any:
        raise sqlite3.OperationalError("no such table: bridge_resolutions")

    monkeypatch.setattr(temp_project_store, "get_sqlite_session", _boom)
    with pytest.raises(sqlite3.OperationalError, match="bridge_resolutions"):
        outputs.list_bridge_items(store=temp_project_store)

    resp = await client.get("/api/v1/outputs/bridges")
    assert resp.status_code == 500
    assert resp.headers["content-type"].startswith("application/problem+json")
    assert resp.json()["status"] == 500


def test_multisource_bridge_stores_bare_uid_and_resolves_cleanly(tmp_path: Path) -> None:
    """Verify multi-source _build_bridge_item stores bare uid on BridgeResolution while preserving native colons and resolving cleanly."""
    with ProjectStore(tmp_path / "ms_bare_br") as st:
        st.initialize_layout("MsBareBr")
        cfg = {**st.read_config(), "link_mode": "link_and_dedupe", "sources": [{"name": "Sales_A", "unique_id_col": "a_id"}, {"name": "Sales_B", "unique_id_col": "b_id"}]}
        st.write_config(cfg)
        con = st.get_duckdb_cursor()
        try:
            write_parquet_atomic(st, "SELECT 'c_a1' AS cluster_id, 'Sales_A:1' AS unique_id UNION ALL SELECT 'c_a2', 'Sales_A:2'", st.cache_dir / "clusters_v1.parquet", con=con, mount_view_as="clusters")
            res = incremental.match_incremental_subgraph(
                con,
                st,
                [
                    {
                        "source_dataset": "sales_b",
                        "b_id": "11",
                        "candidate_links": [{"target_uid": "1", "target_source_dataset": "Sales_A", "match_weight": 5.0}, {"target_uid": "2", "target_source_dataset": "Sales_A", "match_weight": 4.0}],
                    },
                    {
                        "source_dataset": "Sales_B",
                        "b_id": "urn:12",
                        "candidate_links": [{"target_uid": "1", "target_source_dataset": "Sales_A", "match_weight": 5.0}, {"target_uid": "2", "target_source_dataset": "Sales_A", "match_weight": 4.0}],
                    },
                ],
                clusters_table="clusters",
                existing_edges_table="missing_scored",
                threshold_weight=0.0,
                model_version="v1",
                persist=True,
            )
            queued = {(b["uid"], b["src"]) for b in res["bridges_queued"]}
            assert queued == {("11", "Sales_B"), ("urn:12", "Sales_B")}
            listed = {b.record_id: b for b in outputs.list_bridge_items(store=st)}
            assert set(listed) == {"11", "urn:12"}
            assert listed["11"].source_dataset == "Sales_B"
            outputs.resolve_bridge(bridge_id=listed["11"].id, req=BridgeResolveRequest(action="attach", target_cluster_id="c_a1"), store=st)
            cmap = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
            assert cmap["Sales_B:11"] == "c_a1"
            assert cmap["Sales_B:urn:12"] == "Sales_B:urn:12"
        finally:
            con.close()


def test_link_only_incremental_drop_ties_splits_cluster_and_skips_bridges(tmp_path: Path) -> None:
    """Verify link_only ties_method='drop' splits invalidated 2-node clusters into singletons and routes multi-candidate links to SBL without bridges."""
    with ProjectStore(tmp_path / "sbl_drop_br") as st:
        st.initialize_layout("SblDropBr")
        st.write_config({**st.read_config(), "link_mode": "link_only", "ties_method": "drop", "sources": [{"name": "A"}, {"name": "B"}]})
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE src_A (unique_id VARCHAR, name VARCHAR); INSERT INTO src_A VALUES ('1', 'Tie'), ('10', 'Multi'), ('20', 'Multi'); "
                "CREATE TABLE src_B (unique_id VARCHAR, name VARCHAR); INSERT INTO src_B VALUES ('1', 'Tie'); "
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
                "INSERT INTO clusters VALUES ('A:1', 'A:1'), ('A:1', 'B:1'), ('c_a10', 'A:10'), ('c_a20', 'A:20'); "
                "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
                "INSERT INTO scored_pairs VALUES ('A', '1', 'B', '1', 5.0);"
            )
            res_tie = incremental.match_incremental_subgraph(
                con,
                st,
                [{"unique_id": "2", "source_dataset": "B", "candidate_links": [{"target_uid": "1", "target_source_dataset": "A", "match_weight": 5.0}]}],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=0.0,
                model_version="v1",
                persist=True,
            )
            assert res_tie["bridges_queued"] == []
            cmap_tie = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
            assert len({cmap_tie["A:1"], cmap_tie["B:1"], cmap_tie["B:2"]}) == 3

            res_multi = incremental.match_incremental_subgraph(
                con,
                st,
                [
                    {
                        "unique_id": "3",
                        "source_dataset": "B",
                        "candidate_links": [
                            {"target_uid": "10", "target_source_dataset": "A", "match_weight": 9.0},
                            {"target_uid": "20", "target_source_dataset": "A", "match_weight": 1.0},
                            {"target_uid": "1", "target_source_dataset": "B", "match_weight": 15.0},
                        ],
                    }
                ],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=0.0,
                model_version="v1",
                persist=True,
            )
            assert res_multi["bridges_queued"] == []
            cmap_multi = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
            assert cmap_multi["B:3"] == "c_a10"
            assert cmap_multi["A:20"] == "c_a20"
            assert cmap_multi["B:3"] != cmap_multi["B:1"]
        finally:
            con.close()


def test_unresolved_bridge_isolated_across_chunks_runs_and_stranded_attach(tmp_path: Path) -> None:
    """Verify pending bridges stay isolated across chunks and runs, and resolve_bridge moves any record carrying cluster_id == ins_uid."""
    with ProjectStore(tmp_path / "br_iso") as st:
        st.initialize_layout("BrIso")
        con = st.get_duckdb_cursor()
        try:
            write_parquet_atomic(st, "SELECT 'c1' AS cluster_id, 'm1' AS unique_id UNION ALL SELECT 'c2', 'm2'", st.cache_dir / "clusters_v0001.parquet", con=con, mount_view_as="clusters")
            c1_out = incremental.match_incremental_subgraph(con, st, [_lnk("b1", ("m1", 8.0), ("m2", 7.0))], clusters_table="clusters", threshold_weight=0.0, model_version="v0001", persist=False)
            c2_out = incremental.match_incremental_subgraph(con, st, [_lnk("n_chunk2", ("b1", 6.0)), _lnk("n_both", ("m1", 5.0), ("b1", 6.0))], clusters_table="clusters", threshold_weight=0.0, model_version="v0001", persist=False)
            by_c2 = {a["unique_id"]: a for a in c2_out["assigned"]}
            assert by_c2["n_chunk2"] == {"unique_id": "n_chunk2", "cluster_id": "n_chunk2", "status": "singleton"}
            assert by_c2["n_both"] == {"unique_id": "n_both", "cluster_id": "c1", "status": "joined"}
            assert c2_out["bridges_queued"] == []

            incremental.persist_incremental_results(con, st, [], c1_out["bridges_queued"], clusters_table="clusters", model_version="v0001", total_records=3)
            run2_out = incremental.match_incremental_subgraph(con, st, [_lnk("n_run2", ("b1", 6.5))], clusters_table="clusters", threshold_weight=0.0, model_version="v0001", persist=True)
            assert run2_out["assigned"] == [{"unique_id": "n_run2", "cluster_id": "n_run2", "status": "singleton"}]

            write_parquet_atomic(st, "SELECT cluster_id, unique_id FROM clusters UNION ALL SELECT 'b1', 'stranded_neighbor'", st.cache_dir / "clusters_v0001.parquet", con=con, mount_view_as="clusters")
            bid = outputs.list_bridge_items(store=st)[0].id
            outputs.resolve_bridge(bridge_id=bid, req=BridgeResolveRequest(action="attach", target_cluster_id="c1"), store=st)
            cmap = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
            assert cmap["b1"] == "c1"
            assert cmap["stranded_neighbor"] == "c1"
            assert cmap["n_chunk2"] == "n_chunk2"
            assert cmap["n_run2"] == "n_run2"
        finally:
            con.close()


def test_incremental_tf_table_reused_across_chunks_and_dropped_on_persist(tmp_path: Path) -> None:
    """Verify _fused_inc_tf_<col> is computed once across persist=False chunks and dropped when persist_incremental_results completes."""
    from fused_engine.storage.models import ModelVersion

    with ProjectStore(tmp_path / "tf_chunks") as st:
        st.initialize_layout("TfChunks")
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE src_people (unique_id VARCHAR, first_name VARCHAR); "
                "INSERT INTO src_people VALUES ('p1', 'Alice'), ('p2', 'Bob'), ('p3', 'Carol'); "
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
                "INSERT INTO clusters VALUES ('c1', 'p1'), ('c2', 'p2'), ('c3', 'p3');"
            )
            tf_settings = {
                "link_type": "dedupe_only",
                "unique_id_column_name": "unique_id",
                "probability_two_random_records_match": 0.05,
                "comparisons": [
                    {
                        "output_column_name": "first_name",
                        "comparison_levels": [
                            {"sql_condition": '"first_name_l" IS NULL OR "first_name_r" IS NULL', "label_for_charts": "Null", "is_null_level": True},
                            {"sql_condition": '"first_name_l" = "first_name_r"', "label_for_charts": "Exact", "m_probability": 0.95, "u_probability": 0.01, "tf_adjustment_column": "first_name", "tf_adjustment_weight": 1.0},
                            {"sql_condition": "ELSE", "label_for_charts": "Else", "m_probability": 0.05, "u_probability": 0.99},
                        ],
                    }
                ],
                "blocking_rules_to_generate_predictions": [{"blocking_rule": 'l."first_name" = r."first_name"'}],
            }
            with st.uow() as s:
                s.add(ModelVersion(version="v0001", kind="em", applied=True, threshold_weight=0.0, settings_json=tf_settings))

            with patch.object(incremental, "_create_inc_tf_temp_table", wraps=incremental._create_inc_tf_temp_table) as spy_create:
                incremental.match_incremental_subgraph(con, st, [{"unique_id": "d1", "first_name": "Alice"}], clusters_table="clusters", threshold_weight=0.0, model_version="v0001", persist=False)
                assert sqlutil.table_exists(con, "_fused_inc_tf_first_name")
                assert spy_create.call_count == 1
                con.execute("DELETE FROM src_people WHERE unique_id = 'p3'")
                incremental.match_incremental_subgraph(con, st, [{"unique_id": "d2", "first_name": "Bob"}], clusters_table="clusters", threshold_weight=0.0, model_version="v0001", persist=False)
                assert spy_create.call_count == 1
            assert con.execute("SELECT COUNT(*) FROM _fused_inc_tf_first_name").fetchone() == (3,)
            incremental.persist_incremental_results(con, st, [], [], clusters_table="clusters", model_version="v0001", total_records=2)
            assert not sqlutil.table_exists(con, "_fused_inc_tf_first_name")
        finally:
            con.close()


def test_persist_incremental_results_bak_parquet_rollback_on_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify persist_incremental_results stages .bak Parquet backups and restores clusters + scored Parquet on SQLite or on_commit failure."""
    with ProjectStore(tmp_path / "inc_bak_rb") as st:
        st.initialize_layout("IncBakRb")
        st.write_config({**st.read_config(), "active_blocking_hash": "h1", "active_model_version": "v0001", "sources": [{"name": "people"}]})
        con = st.get_duckdb_cursor()
        try:
            cl_pq = st.cache_dir / "clusters_v0001.parquet"
            write_parquet_atomic(st, "SELECT 'c1' AS cluster_id, 'p1' AS unique_id", cl_pq, con=con, mount_view_as="clusters_v0001")
            con.execute('CREATE OR REPLACE VIEW "clusters" AS SELECT cluster_id, unique_id FROM clusters_v0001')
            sdir = st.pairs_dir / "h1" / "scored" / "v0001"
            sdir.mkdir(parents=True, exist_ok=True)
            sib_pq = sdir / "scored_slice_0.parquet"
            con.execute(
                f"COPY (SELECT 'p1'::VARCHAR AS unique_id_l, 'p2'::VARCHAR AS unique_id_r, 'people'::VARCHAR AS source_dataset_l, 'people'::VARCHAR AS source_dataset_r, 5.0::DOUBLE AS match_weight) TO '{sib_pq.as_posix()}' (FORMAT PARQUET)"
            )
            st.hydrate_views(con=con)

            for fail_mode in ("bridge", "commit"):
                incremental._stage_incremental_overlay(con, [{"unique_id": "d_fail", "cluster_id": "d_fail"}], "clusters", update_active=True)
                incremental._stage_rescored_uids(con, [("p1", "p1")], {}, is_ms=False)
                incremental._stage_incremental_edges_overlay(con, [("people", "p1", "p1", "people", "d_fail", "d_fail", 6.0, 0.98)])
                br = [{"uid": "b_fail", "src": "people", "candidate_cluster_ids": ["c1", "c2"]}]
                with monkeypatch.context() as mp:
                    if fail_mode == "bridge":
                        mp.setattr(incremental, "_persist_bridge_resolutions", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("bridge boom")))
                        with pytest.raises(RuntimeError, match="bridge boom"):
                            incremental.persist_incremental_results(con, st, [], br, clusters_table="clusters", model_version="v0001", total_records=1)
                    else:
                        with pytest.raises(RuntimeError, match="commit boom"):
                            incremental.persist_incremental_results(con, st, [], br, clusters_table="clusters", model_version="v0001", total_records=1, on_commit=lambda: (_ for _ in ()).throw(RuntimeError("commit boom")))
                assert pq.read_table(cl_pq).to_pydict() == {"cluster_id": ["c1"], "unique_id": ["p1"]}
                assert pq.read_table(sib_pq).num_rows == 1
                assert not (sdir / "incremental_edges.parquet").exists()
                assert list(st.cache_dir.glob("*.bak")) == []
                assert list(sdir.glob("*.bak")) == []
                assert con.execute("SELECT cluster_id, unique_id FROM clusters").fetchall() == [("c1", "p1")]
                assert outputs.list_bridge_items(store=st) == []
        finally:
            con.close()


def test_link_only_incremental_eviction_3source_weights_and_split_cids(tmp_path: Path) -> None:
    """Verify link_only SBL avoids evicted singleton CID collisions, queries real 3-source intra-cluster weights, and splits 3+ clusters cleanly."""
    with ProjectStore(tmp_path / "sbl_evict_2src") as st2:
        st2.initialize_layout("SblEvict2")
        st2.write_config({**st2.read_config(), "link_mode": "link_only", "sources": [{"name": "A"}, {"name": "B"}]})
        c2 = st2.get_duckdb_cursor()
        try:
            c2.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
                "INSERT INTO clusters VALUES ('A:1', 'A:1'), ('A:1', 'B:2'); "
                "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
                "INSERT INTO scored_pairs VALUES ('A', '1', 'B', '2', 5.0);"
            )
            incremental.match_incremental_subgraph(
                c2,
                st2,
                [{"unique_id": "0", "source_dataset": "A", "candidate_links": [{"target_uid": "2", "target_source_dataset": "B", "match_weight": 9.0}]}],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=0.0,
                model_version="v1",
                persist=True,
            )
            m2 = dict(c2.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
            assert m2["A:0"] == m2["B:2"]
            assert m2["A:1"] != m2["A:0"]
        finally:
            c2.close()

    with ProjectStore(tmp_path / "sbl_3src_real") as st3:
        st3.initialize_layout("Sbl3Src")
        st3.write_config({**st3.read_config(), "link_mode": "link_only", "sources": [{"name": "A"}, {"name": "B"}, {"name": "C"}]})
        c3 = st3.get_duckdb_cursor()
        try:
            c3.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
                "INSERT INTO clusters VALUES ('A:1', 'A:1'), ('A:1', 'B:1'), ('A:1', 'C:1'); "
                "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
                "INSERT INTO scored_pairs VALUES ('A', '1', 'B', '1', 5.0), ('B', '1', 'C', '1', 8.0);"
            )
            incremental.match_incremental_subgraph(
                c3,
                st3,
                [{"unique_id": "2", "source_dataset": "B", "candidate_links": [{"target_uid": "1", "target_source_dataset": "C", "match_weight": 6.0}]}],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=0.0,
                model_version="v1",
                persist=True,
            )
            m3_weaker = dict(c3.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
            assert m3_weaker["A:1"] == m3_weaker["B:1"] == m3_weaker["C:1"]
            assert m3_weaker["B:2"] != m3_weaker["A:1"]

            incremental.match_incremental_subgraph(
                c3,
                st3,
                [{"unique_id": "3", "source_dataset": "B", "candidate_links": [{"target_uid": "1", "target_source_dataset": "C", "match_weight": 9.5}]}],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=0.0,
                model_version="v1",
                persist=True,
            )
            m3_split = dict(c3.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
            assert m3_split["A:1"] == m3_split["B:1"]
            assert m3_split["B:3"] == m3_split["C:1"]
            assert m3_split["A:1"] != m3_split["B:3"]
        finally:
            c3.close()


def test_two_hop_intra_batch_chain_quarantined_as_bridges(tmp_path: Path) -> None:
    """Verify a 2-hop new-record chain c1 -- d1 -- d2 -- c2 within one batch quarantines as bridges instead of merging c1 and c2."""
    with ProjectStore(tmp_path / "inc_2hop_br") as st:
        st.initialize_layout("Inc2Hop")
        con = st.get_duckdb_cursor()
        try:
            write_parquet_atomic(st, "SELECT 'c1' AS cluster_id, 'p1' AS unique_id UNION ALL SELECT 'c2', 'p2'", st.cache_dir / "clusters_v1.parquet", con=con, mount_view_as="clusters")
            batch = [_lnk("d1", ("p1", 8.0), ("d2", 8.0)), _lnk("d2", ("p2", 8.0), ("d1", 8.0))]
            res = incremental.match_incremental_subgraph(con, st, batch, clusters_table="clusters", threshold_weight=0.0, model_version="v1", persist=True)
            assert res["touched_clusters"] == ["c1", "c2"]
            assert len(res["bridges_queued"]) == 2
            cmap = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
            assert cmap["p1"] == "c1"
            assert cmap["p2"] == "c2"
        finally:
            con.close()


def test_incremental_match_executes_phone_e164_and_nfkc_macros_via_unified_materializer(tmp_path: Path) -> None:
    """Verify match_incremental_subgraph materializes phone_e164 and full UAX #15 nfkc macros without CatalogException or NFKC divergence."""
    with ProjectStore(tmp_path / "inc_macros") as st:
        st.initialize_layout("IncMacros")
        cfg = {
            **st.read_config(),
            "sources": [{"name": "contacts"}],
            "macros": [
                {"id": "m_ph", "name": "Phone", "input_column": "phone", "output_column": "phone_e164", "steps": [{"type": "phone_e164", "params": {"country": "GB"}}]},
                {"id": "m_nf", "name": "NFKC", "input_column": "label", "output_column": "label_nf", "steps": [{"type": "nfkc"}]},
            ],
            "blocking": ["l.phone_e164 = r.phone_e164"],
            "comparisons": [{"col_name": "phone_e164", "comparison_type": "ExactMatch"}, {"col_name": "label_nf", "comparison_type": "ExactMatch"}],
        }
        st.write_config(cfg)
        con = st.get_duckdb_cursor()
        try:
            con.execute("CREATE TABLE src_contacts (unique_id VARCHAR, phone VARCHAR, label VARCHAR); INSERT INTO src_contacts VALUES ('p1', '020 7946 0921 ext 42', 'file 21 TM No');")
            con.execute("CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c_p1', 'p1');")
            res = incremental.match_incremental_subgraph(con, st, [{"unique_id": "d1", "phone": "+44 20 7946 0921", "label": "file \u00b2\u2460 \u2122 \u2116"}], clusters_table="clusters", threshold_weight=0.0, persist=False)
            by_uid = {a["unique_id"]: a for a in res["assigned"]}
            assert by_uid["d1"]["cluster_id"] == "c_p1"
        finally:
            con.close()
