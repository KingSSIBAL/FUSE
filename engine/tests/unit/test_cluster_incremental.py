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
from hypothesis import given
from hypothesis import settings as hyp_settings
from hypothesis import strategies as st

from fused_engine import sqlutil
from fused_engine.api.routers import outputs, outputs_export
from fused_engine.api.routers.outputs_export import incremental as outputs_export_incremental
from fused_engine.cluster import incremental, runner
from fused_engine.jobs.context import CancellableCursor, JobCancelledException, JobContext
from fused_engine.schemas import BridgeResolveRequest, IncrementalMatchRequest
from fused_engine.splink_layer import cluster as splink_cluster
from fused_engine.storage.models import Label, LabelSet
from fused_engine.storage.store import ProjectStore, write_parquet_atomic
from tests.conftest import capped_examples

if TYPE_CHECKING:
    from httpx import AsyncClient

_INC_STAGING_OBJS = ("_fused_inc_new_assigned", "_fused_inc_base", "_fused_inc_base_tbl", "_fused_inc_overlay")


def _lnk(uid: str, *ws: tuple[str, float]) -> dict[str, Any]:
    return {"unique_id": uid, "candidate_links": [{"target_uid": t, "match_weight": w} for t, w in ws]}


def test_wave4_topology_uid_sql_case_and_suspicious_reasons() -> None:
    """Cover mixed-case prefix lowering, exact col_low set guards, 4-decimal rounding, and compound suspicious reasons."""
    from fused_engine.cluster.incremental_subgraph import topology as topo

    # Exact 2-column col_low + is_ms=False with source_dataset cols + mixed-case canonical prefix lowering
    cmap = {"srca": "SalesA", "srcb": "SalesB"}
    u_exact = topo._existing_edge_uid_sql(
        {"source_dataset_l", "source_dataset_r"}, '"unique_id_l"', '"unique_id_r"', cmap, is_ms=True
    )
    assert "LOWER(" in u_exact[0]
    assert "LOWER(" in u_exact[1]
    u_ss = topo._existing_edge_uid_sql(
        {"source_dataset_l", "source_dataset_r", "unique_id_l", "unique_id_r"},
        '"unique_id_l"',
        '"unique_id_r"',
        None,
        is_ms=False,
    )
    assert u_ss == ('CAST(e."unique_id_l" AS VARCHAR)', 'CAST(e."unique_id_r" AS VARCHAR)')

    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE sp_one_side (unique_id_l VARCHAR, match_weight DOUBLE)")
        assert (
            topo._existing_edges_select_sql(
                con, "sp_one_side", None, is_ms=False, threshold_weight=0.0, has_overlay=False, has_rescored=False
            )
            is None
        )
        # Mixed-case canon map with is_ms=True (source_dataset_l/r + without) and is_ms=False
        con.execute(
            "CREATE TABLE sp_mc (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
            "INSERT INTO sp_mc VALUES ('SrcA', '1', 'SrcB', '2', 4.0, 0.9), ('SrcA', '3', 'SrcB', '4', 4.0, 0.8), ('SrcA', '5', 'SrcB', '6', 4.0, 0.7);"
        )
        con.execute(
            "CREATE TEMP TABLE _fused_inc_rescored_uids (qual_uid VARCHAR, bare_uid VARCHAR); "
            "INSERT INTO _fused_inc_rescored_uids VALUES ('SRCA:1', '1');"
        )
        con.execute(
            "CREATE TEMP TABLE _fused_inc_edges_overlay (qual_uid_l VARCHAR, unique_id_l VARCHAR, qual_uid_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
            "INSERT INTO _fused_inc_edges_overlay VALUES ('SRCB:4', '4', 'SRCA:3', '3', 5.0, 0.99);"
        )
        sql_mc = topo._resolve_topology_edges_sql(con, "sp_mc", cmap, is_ms=True, threshold_weight=0.0)
        assert sql_mc is not None
        assert sorted(con.execute(sql_mc).fetchall()) == [
            ("salesa:5", "salesb:6", pytest.approx(0.7)),
            ("salesb:4", "salesa:3", pytest.approx(0.99)),
        ]
        # Same mixed-case canon map without source_dataset cols and is_ms=False (kills use_cmp Or->And and lower_pfx)
        con.execute(
            "CREATE TABLE sp_mc2 (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
            "INSERT INTO sp_mc2 VALUES ('SrcA:1', 'SrcB:2', 4.0, 0.9), ('SrcA:3', 'SrcB:4', 4.0, 0.8), ('SrcA:5', 'SrcB:6', 4.0, 0.7);"
        )
        sql_mc2 = topo._existing_edges_select_sql(
            con, "sp_mc2", cmap, is_ms=False, threshold_weight=0.0, has_overlay=True, has_rescored=True
        )
        assert sql_mc2 is not None
        assert con.execute(sql_mc2).fetchall() == [("salesa:5", "salesb:6", pytest.approx(0.7))]
        ov_sql = topo._overlay_edges_select_sql(cmap, is_ms=False, threshold_weight=0.0)
        assert con.execute(ov_sql).fetchall() == [("salesb:4", "salesa:3", pytest.approx(0.99))]
        # Clusters joined with is_ms=False + source_canon_map (kills L371 Or->And)
        con.execute(
            "CREATE TABLE cl_mc (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO cl_mc VALUES ('c_mc', 'SrcA:5'), ('c_mc', 'SrcB:6');"
        )
        res_mc = topo.compute_incremental_cluster_topology(
            con, "cl_mc", ["c_mc"], existing_edges_table="sp_mc2", is_ms=False, source_canon_map=cmap
        )
        assert res_mc["c_mc"]["n_edges"] == 1
    finally:
        con.close()

    # Exact 4-decimal rounding (8/42 = 0.190476... -> 0.1905 != 0.19 != 0.19048)
    assert topo._format_topology_entry("c74", 7, 4, is_oversized=False, is_ktruss=False, conf=0.5)["density"] == 0.1905
    # Compound suspicious reason checks when entry already passes via is_ktruss_hairball=True
    for sz, dens, expect_ld, expect_lg in (
        (2, 0.1, False, False),
        (3, 0.4, True, False),
        (3, 0.5, False, False),
        (20, 0.9, False, False),
        (21, 0.9, False, True),
    ):
        item = topo._format_suspicious_topology_item(
            {
                "cluster_id": "cx",
                "size": sz,
                "density": dens,
                "is_oversized_hairball": False,
                "is_ktruss_hairball": True,
            },
            hb_limit=500,
            hb_edge_limit=5000,
        )
        assert item is not None
        assert ("Low internal density" in item["reason"]) is expect_ld
        assert ("Large cluster size" in item["reason"]) is expect_lg


def test_wave4_topology_zero_edge_and_default_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover zero-edge size/hb boundaries, sz==0/1 n_edges, default threshold=0.0, seed=42, and hb_limit=max(1, ...)."""
    from fused_engine.cluster.incremental_subgraph import topology as topo

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE cl_z (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO cl_z VALUES ('c0', NULL), ('c1', 's0'), "
            "('c_p', 'p0'), ('c_p', 'p1'), ('c_p', 'p2'), "
            "('cz2', 'z2a'), ('cz2', 'z2b'), "
            "('cz3', 'z3a'), ('cz3', 'z3b'), ('cz3', 'z3c'), "
            "('cz4', 'z4a'), ('cz4', 'z4b'), ('cz4', 'z4c'), ('cz4', 'z4d'), "
            "('cz5', 'z5a'), ('cz5', 'z5b'), ('cz5', 'z5c'), ('cz5', 'z5d'), ('cz5', 'z5e');"
        )
        con.execute(
            "CREATE TABLE sp_z (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
            "INSERT INTO sp_z VALUES ('p0', 'p1', 0.5, 0.72), ('p0', 'p2', -0.5, 0.30);"
        )
        # Default threshold_weight=0.0 includes +0.5 and excludes -0.5; c0 (sz=0) & c1 (sz=1) assert n_edges==0
        res = topo.compute_incremental_cluster_topology(con, "cl_z", ["c0", "c1", "c_p"], existing_edges_table="sp_z")
        assert (res["c0"]["size"], res["c0"]["n_edges"], res["c0"]["maxst_bottleneck_confidence"]) == (0, 0, 1.0)
        assert (res["c1"]["size"], res["c1"]["n_edges"], res["c1"]["maxst_bottleneck_confidence"]) == (1, 0, 1.0)
        assert res["c_p"]["n_edges"] == 1

        # edges_sql=None and ec==0 paths across sizes 2, 3, 4, 5 with hb_limit=3
        ev_none = topo._evaluate_eligible_clusters(
            con,
            '"cl_z"',
            'CAST(c."unique_id" AS VARCHAR)',
            {"cz3": 3, "cz4": 4, "cz5": 5},
            None,
            hb_limit=3,
            hb_edge_limit=5,
            max_vertices=10,
            max_edges=10,
            seed=42,
        )
        assert (ev_none["cz3"]["is_oversized_hairball"], ev_none["cz3"]["is_ktruss_hairball"]) == (False, False)
        assert (ev_none["cz4"]["is_oversized_hairball"], ev_none["cz4"]["is_ktruss_hairball"]) == (True, True)
        assert (ev_none["cz5"]["is_oversized_hairball"], ev_none["cz5"]["is_ktruss_hairball"]) == (True, True)

        e_sql = topo._resolve_topology_edges_sql(con, "sp_z", None, is_ms=False, threshold_weight=0.0)
        assert e_sql is not None
        ev_z = topo._evaluate_eligible_clusters(
            con,
            '"cl_z"',
            'CAST(c."unique_id" AS VARCHAR)',
            {"cz2": 2, "cz3": 3, "cz4": 4, "cz5": 5},
            e_sql,
            hb_limit=3,
            hb_edge_limit=5,
            max_vertices=10,
            max_edges=10,
            seed=42,
        )
        assert (
            ev_z["cz2"]["n_edges"],
            ev_z["cz2"]["is_oversized_hairball"],
            ev_z["cz2"]["is_ktruss_hairball"],
            ev_z["cz2"]["maxst_bottleneck_confidence"],
        ) == (0, False, False, 0.0)
        assert (
            ev_z["cz3"]["n_edges"],
            ev_z["cz3"]["is_oversized_hairball"],
            ev_z["cz3"]["is_ktruss_hairball"],
            ev_z["cz3"]["maxst_bottleneck_confidence"],
        ) == (0, False, False, 0.0)
        assert (
            ev_z["cz4"]["n_edges"],
            ev_z["cz4"]["is_oversized_hairball"],
            ev_z["cz4"]["is_ktruss_hairball"],
            ev_z["cz4"]["maxst_bottleneck_confidence"],
        ) == (0, True, True, 0.0)
        assert (
            ev_z["cz5"]["n_edges"],
            ev_z["cz5"]["is_oversized_hairball"],
            ev_z["cz5"]["is_ktruss_hairball"],
            ev_z["cz5"]["maxst_bottleneck_confidence"],
        ) == (0, True, True, 0.0)

        # Spy default seed=42 and hb_limit=max(1, 0) == 1
        seen: list[tuple[int, int, int]] = []
        orig_eval = topo._evaluate_eligible_clusters

        def _spy_eval(*args: Any, **kwargs: Any) -> dict[str, dict[str, Any]]:
            seen.append((int(kwargs["hb_limit"]), int(kwargs["hb_edge_limit"]), int(kwargs["seed"])))
            return orig_eval(*args, **kwargs)

        monkeypatch.setattr(topo, "_evaluate_eligible_clusters", _spy_eval)
        topo.compute_incremental_cluster_topology(
            con, "cl_z", ["c_p"], existing_edges_table="sp_z", hairball_node_cutoff=0
        )
        assert seen == [(1, 5_000, 42)]
    finally:
        con.close()


def test_wave4_coordinator_unpersisted_topology_and_drift_min_weight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover coordinator unpersisted topology CID union, keyword-only seam, drift_min_w, and fallback defaults."""
    from fused_engine.cluster.incremental import coordinator

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO clusters VALUES ('c_sg_only', 's1'), ('c_shared', 'u1'), ('c_shared', 'u2'), "
            "('c_ass_only', 'a1'), ('c_ass_only', 'a2'); "
            "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
            "INSERT INTO scored_pairs VALUES ('u1', 'u2', 4.0, 0.94), ('a1', 'a2', 3.0, 0.88);"
        )
        res_unp = coordinator._compute_unpersisted_topology_telemetry(
            con=con,
            clusters_table="clusters",
            assigned=[
                {"unique_id": "u2", "cluster_id": "c_shared"},
                {"unique_id": "a2", "cluster_id": "c_ass_only"},
                {"unique_id": "b1", "cluster_id": None, "status": "bridge_pending"},
            ],
            sg_touched_cids={"c_sg_only", "c_shared"},
            existing_edges_table="scored_pairs",
            is_ms=False,
            src_canon_map={},
            threshold_weight=0.0,
            cfg=None,
        )
        assert set(res_unp["cluster_topology"]) == {"c_sg_only", "c_shared", "c_ass_only"}
        assert res_unp["ktruss_hairball_count"] == 0
        assert res_unp["min_maxst_confidence"] == pytest.approx(0.88, abs=1e-4)
    finally:
        con.close()

    seen_min_w: list[float | None] = []

    def _stub_persist(*_args: Any, **kwargs: Any) -> None:
        seen_min_w.append(kwargs.get("min_match_weight"))

    monkeypatch.setattr(incremental, "persist_incremental_results", _stub_persist)
    with ProjectStore(tmp_path / "inc_coord_minw") as st:
        st.initialize_layout("IncCoordMinW")
        con_p = st.get_duckdb_cursor()
        try:
            con_p.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
                "INSERT INTO clusters VALUES ('c1', 'u1'); "
                "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE);"
            )
            r_exp = incremental.match_incremental_subgraph(
                con_p,
                st,
                [_lnk("u2", ("u1", 4.0))],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=0.0,
                persist=True,
            )
            assert seen_min_w == [None]
            assert r_exp["cluster_topology"] == {}
            assert r_exp["ktruss_hairball_count"] == 0
            assert r_exp["min_maxst_confidence"] is None

            def _fake_find_missing(*_args: Any, **kwargs: Any) -> dict[str, list[dict[str, Any]]]:
                kwargs["scored_rows_out"].append(("d", "u3", "u3", "d", "u1", "u1", 4.0, 0.94))
                return {"u3": [{"target_uid": "u1", "match_weight": 4.0}]}

            monkeypatch.setattr(coordinator, "_find_missing_link_edges", _fake_find_missing)
            incremental.match_incremental_subgraph(
                con_p,
                st,
                [{"unique_id": "u3"}],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=0.0,
                persist=True,
            )
            assert seen_min_w == [None, -8.0]
        finally:
            con_p.close()


def test_wave4_persist_backup_restore_and_rollback_flags(tmp_path: Path) -> None:
    """Cover backup state defaults, selective restore of drift/cluster_metrics, and SQLite rollback flags."""
    from fused_engine.cluster.incremental_persist import backup
    from fused_engine.storage.models import ModelVersion, resolve_model_version

    empty_b = backup._PersistBackupState()
    assert empty_b.cluster_metrics_persisted is False
    assert backup._needs_persist_rollback(empty_b) is False
    assert backup._needs_persist_rollback(backup._PersistBackupState(cluster_metrics_persisted=True)) is True

    uow_calls = 0

    class _NoUowStore:
        pass

    backup._rollback_sqlite_bridges(_NoUowStore(), backup._PersistBackupState(cluster_metrics_persisted=True))  # type: ignore[arg-type]

    class _CountingStore:
        @contextlib.contextmanager
        def uow(self) -> Any:
            nonlocal uow_calls
            uow_calls += 1
            yield None

    backup._rollback_sqlite_bridges(_CountingStore(), empty_b)  # type: ignore[arg-type]
    assert uow_calls == 0

    with ProjectStore(tmp_path / "inc_backup_restore") as st:
        st.initialize_layout("IncBackupRestore")
        with st.uow() as sess:
            sess.add(
                ModelVersion(
                    version="v0001",
                    kind="em",
                    applied=True,
                    metrics_json={"drift_telemetry": {"steps": 9}, "cluster_metrics": {"total_clusters": 9}},
                )
            )

        def _mv_metrics() -> dict[str, Any]:
            with st.get_sqlite_session() as sess:
                mv = resolve_model_version(sess, "v0001")
                assert mv is not None
                return dict(mv.metrics_json or {})

        with st.uow() as sess:
            backup._restore_drift_telemetry_in_session(sess, backup._PersistBackupState(drift_model_version="v0001"))
            backup._restore_drift_telemetry_in_session(
                sess, backup._PersistBackupState(drift_telemetry_persisted=True, drift_model_version=None)
            )
        assert _mv_metrics() == {"drift_telemetry": {"steps": 9}, "cluster_metrics": {"total_clusters": 9}}

        # Drift-only restore with previous dict leaves cluster_metrics untouched
        backup._rollback_sqlite_bridges(
            st,
            backup._PersistBackupState(
                drift_model_version="v0001", drift_telemetry_persisted=True, prev_drift_telemetry={"steps": 1}
            ),
        )
        assert _mv_metrics() == {"drift_telemetry": {"steps": 1}, "cluster_metrics": {"total_clusters": 9}}

        # Drift-only restore with prev=None pops drift_telemetry only
        backup._rollback_sqlite_bridges(
            st,
            backup._PersistBackupState(
                drift_model_version="v0001", drift_telemetry_persisted=True, prev_drift_telemetry=None
            ),
        )
        assert _mv_metrics() == {"cluster_metrics": {"total_clusters": 9}}

        # Cluster-metrics-only restore with prev dict and then prev=None
        backup._rollback_sqlite_bridges(
            st,
            backup._PersistBackupState(
                drift_model_version="v0001", cluster_metrics_persisted=True, prev_cluster_metrics={"total_clusters": 2}
            ),
        )
        assert _mv_metrics() == {"cluster_metrics": {"total_clusters": 2}}

        backup._rollback_sqlite_bridges(
            st,
            backup._PersistBackupState(
                drift_model_version="v0001", cluster_metrics_persisted=True, prev_cluster_metrics=None
            ),
        )
        assert _mv_metrics() == {}


def test_wave4_persist_backup_topology_update_and_threshold_defaults(tmp_path: Path) -> None:
    """Cover _compute_persist_topology_update, _record_persist_tombstones_and_telemetry, and threshold_weight=None fallback."""
    from fused_engine.cluster.incremental_persist import backup
    from fused_engine.storage.models import ClusterTombstone, ModelVersion

    with ProjectStore(tmp_path / "inc_backup_thr") as st:
        st.initialize_layout("IncBackupThr")
        with st.uow() as sess:
            sess.add(ModelVersion(version="v0001", kind="em", applied=True, threshold_weight=1.0, metrics_json={}))
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
                "INSERT INTO clusters VALUES ('c1', 'u1'), ('c1', 'u2'); "
                "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
                "INSERT INTO scored_pairs VALUES ('u1', 'u2', 0.5, 0.7), ('u2', 'u3', -0.5, 0.3);"
            )
            assert backup._compute_persist_topology_update(
                con=con,
                clusters_table="clusters",
                touched_cids=set(),
                existing_edges_table="scored_pairs",
                cfg=None,
                source_canon_map={},
                is_ms=False,
                threshold_weight=0.0,
                seed=42,
                prev_cm=None,
                mv_hb=None,
            ) == ({}, None)

            topo_u, cm_u = backup._compute_persist_topology_update(
                con=con,
                clusters_table="clusters",
                touched_cids={"c1"},
                existing_edges_table="scored_pairs",
                cfg=None,
                source_canon_map={},
                is_ms=False,
                threshold_weight=0.0,
                seed=42,
                prev_cm=None,
                mv_hb=None,
            )
            assert topo_u["c1"]["n_edges"] == 1
            assert cm_u is not None
            assert cm_u["total_clusters"] == 1

            # touched_cids_out=None path in _persist_incremental_cluster_assignments
            backup._persist_incremental_cluster_assignments(
                con,
                st,
                [{"unique_id": "u3", "cluster_id": "c1", "status": "joined"}],
                "clusters",
                "v0001",
                touched_cids_out=None,
            )

            # _record_persist_tombstones_and_telemetry with job_id=None and cluster_topology=None
            b_rec = backup._PersistBackupState()
            tele_rec: dict[str, Any] = {}
            backup._record_persist_tombstones_and_telemetry(
                st,
                [("old_c", "c1", "merge")],
                None,
                None,
                b_rec,
                job_id=None,
                model_version="v0001",
                telemetry_out=tele_rec,
                cluster_topology=None,
            )
            assert tele_rec["cluster_topology"] == {}
            assert tele_rec["ktruss_hairball_count"] == 0
            with st.get_sqlite_session() as sess:
                tb = sess.query(ClusterTombstone).filter(ClusterTombstone.old_cluster_id == "old_c").one()
                assert tb.batch_id == f"inc_{b_rec.tok}"

            # threshold_weight=None + missing MV (mv_thr=None) defaults to 0.0 (includes +0.5, excludes -0.5)
            tele_def: dict[str, Any] = {}
            incremental.persist_incremental_results(
                con,
                st,
                [{"unique_id": "u3", "cluster_id": "c1", "status": "joined"}],
                [],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                model_version="v0099",
                telemetry_out=tele_def,
                threshold_weight=None,
            )
            assert tele_def["cluster_topology"]["c1"]["n_edges"] == 1
            # threshold_weight=None + mv.threshold_weight=1.0 excludes +0.5
            tele_mv: dict[str, Any] = {}
            incremental.persist_incremental_results(
                con,
                st,
                [{"unique_id": "u3", "cluster_id": "c1", "status": "joined"}],
                [],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                model_version="v0001",
                telemetry_out=tele_mv,
                threshold_weight=None,
            )
            assert tele_mv["cluster_topology"]["c1"]["n_edges"] == 0
            # explicit threshold_weight=0.0 overrides mv.threshold_weight=1.0 -> includes +0.5
            tele_exp: dict[str, Any] = {}
            incremental.persist_incremental_results(
                con,
                st,
                [{"unique_id": "u3", "cluster_id": "c1", "status": "joined"}],
                [],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                model_version="v0001",
                telemetry_out=tele_exp,
                threshold_weight=0.0,
            )
            assert tele_exp["cluster_topology"]["c1"]["n_edges"] == 1
        finally:
            con.close()


def test_wave4_telemetry_collect_overlay_and_load_prev(tmp_path: Path) -> None:
    """Cover _collect_overlay_touched_cids (single/multi/canon) and _load_prev_cluster_metrics."""
    from fused_engine.cluster.incremental_persist import telemetry
    from fused_engine.storage.models import ModelVersion

    con = duckdb.connect(":memory:")
    try:
        assert telemetry._collect_overlay_touched_cids(con=con, is_ms=False, source_canon_map=None) == set()
        con.execute("CREATE TEMP TABLE _fused_inc_overlay (unique_id VARCHAR, cluster_id VARCHAR)")
        assert telemetry._collect_overlay_touched_cids(con=con, is_ms=False, source_canon_map=None) == set()

        con.execute("INSERT INTO _fused_inc_overlay VALUES ('u1', 'c_new'), ('u2', NULL)")
        assert telemetry._collect_overlay_touched_cids(con=con, is_ms=False, source_canon_map=None) == {"c_new"}

        con.execute(
            "CREATE TEMP TABLE _fused_inc_base (unique_id VARCHAR, cluster_id VARCHAR); "
            "INSERT INTO _fused_inc_base VALUES ('u1', 'c_old'), ('u9', 'c_untouched');"
        )
        assert telemetry._collect_overlay_touched_cids(con=con, is_ms=False, source_canon_map=None) == {
            "c_new",
            "c_old",
        }

        # Case-insensitive canonical source map with is_ms=False
        con.execute("DELETE FROM _fused_inc_overlay; DELETE FROM _fused_inc_base;")
        con.execute("INSERT INTO _fused_inc_overlay VALUES ('SrcA:1', 'c_m1')")
        con.execute("INSERT INTO _fused_inc_base VALUES ('sa:1', 'c_m_old')")
        assert telemetry._collect_overlay_touched_cids(con=con, is_ms=False, source_canon_map={"srca": "sa"}) == {
            "c_m1",
            "c_m_old",
        }

        # Multi-source without canon map (mixed-case prefix)
        con.execute("DELETE FROM _fused_inc_overlay; DELETE FROM _fused_inc_base;")
        con.execute("INSERT INTO _fused_inc_overlay VALUES ('SA:7', 'c_ms1')")
        con.execute("INSERT INTO _fused_inc_base VALUES ('sa:7', 'c_ms_old')")
        assert telemetry._collect_overlay_touched_cids(con=con, is_ms=True, source_canon_map=None) == {
            "c_ms1",
            "c_ms_old",
        }
    finally:
        con.close()

    assert telemetry._load_prev_cluster_metrics(object(), "v0001") == (None, None, None)  # type: ignore[arg-type]
    with ProjectStore(tmp_path / "inc_tele_load") as st:
        st.initialize_layout("IncTeleLoad")
        assert telemetry._load_prev_cluster_metrics(st, "v9999") == (None, None, None)
        with st.uow() as sess:
            sess.add(ModelVersion(version="v0001", kind="em", applied=True, threshold_weight=2.5, metrics_json=None))
            sess.add(
                ModelVersion(
                    version="v0002",
                    kind="em",
                    applied=False,
                    threshold_weight=1.5,
                    metrics_json={"cluster_metrics": {"total_clusters": 3, "hairball_node_cutoff": 250}},
                )
            )
            sess.add(
                ModelVersion(
                    version="v0003",
                    kind="em",
                    applied=False,
                    threshold_weight=0.5,
                    metrics_json={"cluster_metrics": "not_a_dict"},
                )
            )
        assert telemetry._load_prev_cluster_metrics(st, "v0001") == (None, 500, 2.5)
        assert telemetry._load_prev_cluster_metrics(st, "v0002") == (
            {"total_clusters": 3, "hairball_node_cutoff": 250},
            250,
            1.5,
        )
        assert telemetry._load_prev_cluster_metrics(st, "v0003") == (None, 500, 0.5)


def test_wave4_telemetry_conf_sort_and_min_merge() -> None:
    """Cover _finite_conf, _suspicious_sort_key, and every branch/boundary of _merge_min_maxst_confidence."""
    from fused_engine.cluster.incremental_persist import telemetry

    for bad in (None, "1.0", True, False, float("nan"), float("inf"), float("-inf")):
        assert telemetry._finite_conf(bad) is None
    assert telemetry._finite_conf(0) == 0.0
    assert telemetry._finite_conf(-2.5) == -2.5

    items: list[dict[str, Any]] = [
        {
            "cluster_id": "c_norm_b",
            "size": 5,
            "density": 0.9,
            "is_oversized_hairball": False,
            "is_ktruss_hairball": False,
        },
        {
            "cluster_id": "c_norm_a",
            "size": 5,
            "density": 0.9,
            "is_oversized_hairball": False,
            "is_ktruss_hairball": False,
        },
        {
            "cluster_id": "c_dens_hi",
            "size": 5,
            "density": 1.2,
            "is_oversized_hairball": False,
            "is_ktruss_hairball": False,
        },
        {
            "cluster_id": "c_dens_none",
            "size": 5,
            "density": None,
            "is_oversized_hairball": False,
            "is_ktruss_hairball": False,
        },
        {
            "cluster_id": "c_z_big",
            "size": 8,
            "density": 0.9,
            "is_oversized_hairball": False,
            "is_ktruss_hairball": False,
        },
        {
            "cluster_id": "c_b_one",
            "size": 1,
            "density": 0.9,
            "is_oversized_hairball": False,
            "is_ktruss_hairball": False,
        },
        {
            "cluster_id": "c_a_none",
            "size": None,
            "density": 0.9,
            "is_oversized_hairball": False,
            "is_ktruss_hairball": False,
        },
        {
            "cluster_id": "c_z_zero",
            "size": 0,
            "density": 0.9,
            "is_oversized_hairball": False,
            "is_ktruss_hairball": False,
        },
        {"cluster_id": "c_kt", "size": 4, "density": 0.9, "is_oversized_hairball": False, "is_ktruss_hairball": True},
        {
            "cluster_id": "c_hb",
            "size": None,
            "density": 0.9,
            "is_oversized_hairball": True,
            "is_ktruss_hairball": False,
        },
    ]
    ordered = [i["cluster_id"] for i in sorted(items, key=telemetry._suspicious_sort_key)]
    assert ordered == [
        "c_hb",
        "c_kt",
        "c_z_big",
        "c_norm_a",
        "c_norm_b",
        "c_dens_none",
        "c_dens_hi",
        "c_b_one",
        "c_a_none",
        "c_z_zero",
    ]

    assert (
        telemetry._merge_min_maxst_confidence(
            prev_cm={"min_maxst_confidence": 0.3},
            kept_susp=[],
            removed_susp=[],
            touched_min=0.5,
            total_multi=0,
            touched_multi=0,
        )
        is None
    )
    assert (
        telemetry._merge_min_maxst_confidence(
            prev_cm={}, kept_susp=[], removed_susp=[], touched_min=0.5, total_multi=-1, touched_multi=0
        )
        is None
    )
    assert telemetry._merge_min_maxst_confidence(
        prev_cm={"min_maxst_confidence": 0.2},
        kept_susp=[{"maxst_bottleneck_confidence": None}, {"maxst_bottleneck_confidence": 0.75}],
        removed_susp=[],
        touched_min=0.71234,
        total_multi=1,
        touched_multi=1,
    ) == pytest.approx(0.7123, abs=1e-6)
    # total_multi < touched_multi must NOT include prev_f (kills > -> !=)
    assert telemetry._merge_min_maxst_confidence(
        prev_cm={"min_maxst_confidence": 0.2},
        kept_susp=[],
        removed_susp=[],
        touched_min=0.75,
        total_multi=1,
        touched_multi=2,
    ) == pytest.approx(0.75, abs=1e-6)
    # total_multi > touched_multi, removed cluster had higher conf -> prev_f retained
    assert telemetry._merge_min_maxst_confidence(
        prev_cm={"min_maxst_confidence": 0.3},
        kept_susp=[],
        removed_susp=[{"maxst_bottleneck_confidence": None}, {"maxst_bottleneck_confidence": 0.6}],
        touched_min=0.8,
        total_multi=3,
        touched_multi=1,
    ) == pytest.approx(0.3, abs=1e-6)
    # removed cluster had exact prev_f + 1e-9 boundary -> prev_f dropped when cands non-empty
    assert telemetry._merge_min_maxst_confidence(
        prev_cm={"min_maxst_confidence": 0.5},
        kept_susp=[],
        removed_susp=[{"maxst_bottleneck_confidence": 0.5 + 1e-9}],
        touched_min=0.82,
        total_multi=3,
        touched_multi=1,
    ) == pytest.approx(0.82, abs=1e-6)
    # removed cluster had min, but cands is empty -> fallback to prev_f
    assert telemetry._merge_min_maxst_confidence(
        prev_cm={"min_maxst_confidence": 0.3},
        kept_susp=[],
        removed_susp=[{"maxst_bottleneck_confidence": 0.3}],
        touched_min=None,
        total_multi=3,
        touched_multi=1,
    ) == pytest.approx(0.3, abs=1e-6)
    assert (
        telemetry._merge_min_maxst_confidence(
            prev_cm={}, kept_susp=[], removed_susp=[], touched_min=None, total_multi=2, touched_multi=1
        )
        is None
    )


def test_wave4_telemetry_merge_metrics() -> None:
    """Cover _merge_incremental_cluster_metrics arithmetic and suspicious-cluster caps."""
    from fused_engine.cluster.incremental_persist import telemetry

    con = duckdb.connect(":memory:")
    try:
        prev_cm = {
            "extra_key": "keep",
            "_cache": {"stale": True},
            "multi_record_clusters": 5,
            "ktruss_hairball_count": 3,
            "min_maxst_confidence": 0.4,
            "suspicious_clusters": [
                {
                    "cluster_id": "c_rem",
                    "size": 5,
                    "density": 0.2,
                    "is_ktruss_hairball": True,
                    "maxst_bottleneck_confidence": 0.4,
                },
                {
                    "cluster_id": "c_kept",
                    "size": 6,
                    "density": 0.3,
                    "is_ktruss_hairball": True,
                    "maxst_bottleneck_confidence": 0.5,
                },
                "not_a_mapping",
            ],
        }
        topo_by_cid = {
            "c_new1": {
                "cluster_id": "c_new1",
                "size": 601,
                "n_edges": 0,
                "density": 0.0,
                "is_oversized_hairball": True,
                "is_ktruss_hairball": True,
                "maxst_bottleneck_confidence": 0.6,
            },
            "c_new2": {
                "cluster_id": "c_new2",
                "size": 2,
                "n_edges": 1,
                "density": 1.0,
                "is_oversized_hairball": False,
                "is_ktruss_hairball": True,
                "maxst_bottleneck_confidence": 0.7,
            },
            "c_sng": {
                "cluster_id": "c_sng",
                "size": 1,
                "n_edges": 0,
                "density": 1.0,
                "is_oversized_hairball": False,
                "is_ktruss_hairball": False,
                "maxst_bottleneck_confidence": 0.1,
            },
        }
        # Missing clusters table -> sz is None, uses prev_cm multi_record_clusters, hb_limit=600 -> hb_edge_limit=6000
        merged_600 = telemetry._merge_incremental_cluster_metrics(
            con=con,
            clusters_table="missing_cl",
            prev_cm=prev_cm,
            topo_by_cid=topo_by_cid,
            touched_all_cids={"c_rem", "c_new1", "c_new2", "c_sng"},
            hb_limit=600,
        )
        assert "total_clusters" not in merged_600
        assert "_cache" not in merged_600
        assert merged_600["extra_key"] == "keep"
        assert merged_600["ktruss_hairball_count"] == 4
        assert any("> 6000 edges" in str(s.get("reason")) for s in merged_600["suspicious_clusters"])

        # Existing clusters table + hb_limit=100 (hb_edge_limit=5000) + >100 suspicious cap + floor at 0
        con.execute(
            "CREATE TABLE cl_m (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO cl_m VALUES ('c_new1','a'),('c_new1','b'),('c_sng','z');"
        )
        many_susp = [
            {"cluster_id": f"k{i}", "size": 25, "density": 0.8, "is_ktruss_hairball": False} for i in range(105)
        ]
        merged_100 = telemetry._merge_incremental_cluster_metrics(
            con=con,
            clusters_table="cl_m",
            prev_cm={
                "ktruss_hairball_count": 0,
                "suspicious_clusters": [*many_susp, {"cluster_id": "c_rem", "size": 5, "is_ktruss_hairball": True}],
            },
            topo_by_cid={"c_new1": topo_by_cid["c_new1"]},
            touched_all_cids={"c_rem", "c_new1"},
            hb_limit=100,
        )
        assert merged_100["total_clusters"] == 2
        assert merged_100["singletons"] == 1
        assert merged_100["multi_record_clusters"] == 1
        assert len(merged_100["suspicious_clusters"]) == 100
        assert any("> 5000 edges" in str(s.get("reason")) for s in merged_100["suspicious_clusters"])
        assert merged_100["ktruss_hairball_count"] == 1

        # Kept ktruss exceeds untouched+touched (=0) -> max picks sum(merged_susp)=1
        merged_floor = telemetry._merge_incremental_cluster_metrics(
            con=con,
            clusters_table="missing_cl",
            prev_cm={
                "ktruss_hairball_count": 0,
                "suspicious_clusters": [{"cluster_id": "c_kept", "size": 5, "is_ktruss_hairball": True}],
            },
            topo_by_cid={},
            touched_all_cids=set(),
            hb_limit=100,
        )
        assert merged_floor["ktruss_hairball_count"] == 1
    finally:
        con.close()


def test_wave4_telemetry_merge_boundaries() -> None:
    """Cover untouched_ktruss floor, missing multi_record_clusters fallback, and exact touched_multi boundaries."""
    from fused_engine.cluster.incremental_persist import telemetry

    con = duckdb.connect(":memory:")
    try:
        m_zero = telemetry._merge_incremental_cluster_metrics(
            con=con,
            clusters_table="missing_cl",
            prev_cm={
                "ktruss_hairball_count": 0,
                "suspicious_clusters": [{"cluster_id": "c_rem", "size": 5, "is_ktruss_hairball": True}],
            },
            topo_by_cid={},
            touched_all_cids={"c_rem"},
            hb_limit=100,
        )
        assert m_zero["ktruss_hairball_count"] == 0

        m_none_kt = telemetry._merge_incremental_cluster_metrics(
            con=con,
            clusters_table="missing_cl",
            prev_cm={"ktruss_hairball_count": None, "multi_record_clusters": None, "min_maxst_confidence": 0.4},
            topo_by_cid={"c2": {"cluster_id": "c2", "size": 2, "maxst_bottleneck_confidence": 0.5}},
            touched_all_cids={"c2"},
            hb_limit=100,
        )
        assert m_none_kt["ktruss_hairball_count"] == 0
        assert m_none_kt["min_maxst_confidence"] is None

        topo_mix = {
            "c2a": {"cluster_id": "c2a", "size": 2, "maxst_bottleneck_confidence": 0.8},
            "c2b": {"cluster_id": "c2b", "size": 2, "maxst_bottleneck_confidence": 0.9},
            "c1": {"cluster_id": "c1", "size": 1, "maxst_bottleneck_confidence": 0.1},
        }
        m_eq = telemetry._merge_incremental_cluster_metrics(
            con=con,
            clusters_table="missing_cl",
            prev_cm={"multi_record_clusters": 2, "min_maxst_confidence": 0.2},
            topo_by_cid=topo_mix,
            touched_all_cids=set(topo_mix),
            hb_limit=100,
        )
        assert m_eq["min_maxst_confidence"] == pytest.approx(0.8, abs=1e-6)
        m_gt = telemetry._merge_incremental_cluster_metrics(
            con=con,
            clusters_table="missing_cl",
            prev_cm={"multi_record_clusters": 3, "min_maxst_confidence": 0.2},
            topo_by_cid=topo_mix,
            touched_all_cids=set(topo_mix),
            hb_limit=100,
        )
        assert m_gt["min_maxst_confidence"] == pytest.approx(0.2, abs=1e-6)
    finally:
        con.close()


def test_wave4_telemetry_atomic_persist(tmp_path: Path) -> None:
    """Cover _persist_tombstones_and_drift_atomic branches."""
    from fused_engine.cluster.incremental_persist import telemetry
    from fused_engine.storage.models import ModelVersion, resolve_model_version

    assert telemetry._persist_tombstones_and_drift_atomic(
        object(),  # type: ignore[arg-type]
        [("a", "b", "merge")],
        None,
        batch_id="b",
        model_version="v0001",
    ) == ([], False, False)
    with ProjectStore(tmp_path / "inc_tele_atomic") as st:
        st.initialize_layout("IncTeleAtomic")
        with st.uow() as sess:
            sess.add(ModelVersion(version="v0001", kind="em", applied=True, metrics_json=None))
        assert telemetry._persist_tombstones_and_drift_atomic(
            st, [], None, batch_id="b0", model_version="v0001", cluster_metrics=None
        ) == ([], False, False)
        assert telemetry._persist_tombstones_and_drift_atomic(
            st, [], None, batch_id="b1", model_version="v0001", cluster_metrics={"total_clusters": 2}
        ) == ([], False, True)
        assert telemetry._persist_tombstones_and_drift_atomic(
            st, [], {"steps": 1}, batch_id="b2", model_version="v0001", cluster_metrics=None
        ) == ([], True, False)
        ids_t, dw_t, cmw_t = telemetry._persist_tombstones_and_drift_atomic(
            st, [("old1", "new1", "merge")], None, batch_id="b3", model_version="v0001", cluster_metrics=None
        )
        assert (len(ids_t), dw_t, cmw_t) == (1, False, False)
        assert telemetry._persist_tombstones_and_drift_atomic(
            st, [], {"steps": 2}, batch_id="b4", model_version="v9999", cluster_metrics={"total_clusters": 1}
        ) == ([], False, False)
        with st.get_sqlite_session() as sess:
            mv = resolve_model_version(sess, "v0001")
            assert mv is not None
            assert mv.metrics_json == {"cluster_metrics": {"total_clusters": 2}, "drift_telemetry": {"steps": 1}}


def test_wave4_topology_pure_helpers_and_formatting() -> None:
    """Cover constants, config/cutoff parsers, formatting, summarizing, and suspicious thresholds in topology.py."""
    from fused_engine.cluster.incremental_subgraph import topology as topo

    assert (topo.MAX_KTRUSS_NODES, topo.MAX_KTRUSS_EDGES) == (2_000, 20_000)
    assert (topo._DEFAULT_HAIRBALL_NODE_LIMIT, topo._DEFAULT_HAIRBALL_EDGE_LIMIT) == (500, 5_000)

    assert topo._preferred_uid_from_cfg(None) is None
    assert topo._preferred_uid_from_cfg("bad") is None  # type: ignore[arg-type]
    assert topo._preferred_uid_from_cfg({"sources": [{"unique_id_col": "  rec_id  "}]}) == "rec_id"
    assert (
        topo._preferred_uid_from_cfg(
            {"sources": [{"unique_id_col": "id_a"}, {"unique_id_col": "id_b"}], "unique_id_column_name": " top_id "}
        )
        == "top_id"
    )
    assert (
        topo._preferred_uid_from_cfg(
            {"sources": [{"unique_id_col": "  "}, "bad", {"unique_id_col": 99}], "unique_id_column_name": "  "}
        )
        is None
    )
    assert topo._preferred_uid_from_cfg({"sources": None, "unique_id_column_name": "uid"}) == "uid"

    assert (
        topo._resolve_hairball_cutoff(
            cfg={"hairball_node_cutoff": 330}, metrics_json={"hairball_node_cutoff": 120}, override=1
        )
        == 1
    )
    assert (
        topo._resolve_hairball_cutoff(
            cfg={"hairball_node_cutoff": 330}, metrics_json={"hairball_node_cutoff": 120}, override=0
        )
        == 120
    )
    assert (
        topo._resolve_hairball_cutoff(
            cfg={"hairball_node_cutoff": 330},
            metrics_json={"cluster_metrics": {"hairball_node_cutoff": 220}},
            override=True,
        )
        == 220
    )
    assert topo._resolve_hairball_cutoff(cfg={"hairball_node_cutoff": 330}, metrics_json={}, override=-5) == 330
    assert topo._resolve_hairball_cutoff(cfg="bad", metrics_json="bad", override=False) == 500  # type: ignore[arg-type]

    assert (
        topo._format_topology_entry(cid="c0", size=0, n_edges=0, is_oversized=False, is_ktruss=False, conf=1.0)[
            "density"
        ]
        == 1.0
    )
    assert (
        topo._format_topology_entry(cid="c1", size=1, n_edges=0, is_oversized=False, is_ktruss=False, conf=1.0)[
            "density"
        ]
        == 1.0
    )
    assert (
        topo._format_topology_entry(cid="c2", size=2, n_edges=0, is_oversized=False, is_ktruss=False, conf=0.0)[
            "density"
        ]
        == 0.0
    )
    assert (
        topo._format_topology_entry(cid="c7", size=7, n_edges=5, is_oversized=False, is_ktruss=False, conf=0.5)[
            "density"
        ]
        == 0.2381
    )
    assert (
        topo._format_topology_entry(cid="c3hi", size=3, n_edges=10, is_oversized=False, is_ktruss=False, conf=0.5)[
            "density"
        ]
        == 1.0
    )
    assert (
        topo._format_topology_entry(cid="c3lo", size=3, n_edges=-2, is_oversized=False, is_ktruss=False, conf=0.5)[
            "density"
        ]
        == 0.0
    )

    assert topo._summarize_topology_entries({}) == (0, None)
    assert topo._summarize_topology_entries(
        {
            "s1": {"size": 1, "is_ktruss_hairball": False, "maxst_bottleneck_confidence": 0.1},
            "s2": {"size": 2, "is_ktruss_hairball": True, "maxst_bottleneck_confidence": 0.4},
            "s3": {"size": 3, "is_ktruss_hairball": True, "maxst_bottleneck_confidence": None},
            "s4": {"size": 4, "is_ktruss_hairball": False, "maxst_bottleneck_confidence": 0.5},
        }
    ) == (2, 0.4)

    assert (
        topo._format_suspicious_topology_item(
            entry={
                "cluster_id": "ok",
                "size": 20,
                "density": 0.5,
                "is_oversized_hairball": False,
                "is_ktruss_hairball": False,
            },
            hb_limit=500,
            hb_edge_limit=5000,
        )
        is None
    )
    assert (
        topo._format_suspicious_topology_item(
            entry={
                "cluster_id": "ok2",
                "size": 2,
                "density": 0.1,
                "is_oversized_hairball": False,
                "is_ktruss_hairball": False,
            },
            hb_limit=500,
            hb_edge_limit=5000,
        )
        is None
    )
    assert (
        topo._format_suspicious_topology_item(
            entry={
                "cluster_id": "ok3",
                "size": 4,
                "density": True,
                "is_oversized_hairball": False,
                "is_ktruss_hairball": False,
            },
            hb_limit=500,
            hb_edge_limit=5000,
        )
        is None
    )
    low_d = topo._format_suspicious_topology_item(
        entry={
            "cluster_id": "ld",
            "size": 3,
            "density": 0.41234,
            "is_oversized_hairball": False,
            "is_ktruss_hairball": False,
        },
        hb_limit=500,
        hb_edge_limit=5000,
    )
    assert low_d is not None
    assert (low_d["density"], low_d["reason"]) == (0.4123, "Low internal density")
    big = topo._format_suspicious_topology_item(
        entry={
            "cluster_id": "bg",
            "size": 21,
            "density": 0.9,
            "is_oversized_hairball": False,
            "is_ktruss_hairball": False,
        },
        hb_limit=500,
        hb_edge_limit=5000,
    )
    assert big is not None
    assert big["reason"] == "Large cluster size"
    hb_both = topo._format_suspicious_topology_item(
        entry={"cluster_id": "hb", "density": 0.9, "is_oversized_hairball": True, "is_ktruss_hairball": True},
        hb_limit=100,
        hb_edge_limit=5000,
    )
    assert hb_both is not None
    assert (hb_both["size"], "Oversized hairball" in hb_both["reason"], "k-Truss" in hb_both["reason"]) == (
        0,
        True,
        False,
    )
    khb_only = topo._format_suspicious_topology_item(
        entry={
            "cluster_id": "kh",
            "size": 5,
            "density": 0.9,
            "is_oversized_hairball": False,
            "is_ktruss_hairball": True,
        },
        hb_limit=100,
        hb_edge_limit=5000,
    )
    assert khb_only is not None
    assert khb_only["reason"] == "k-Truss/Fiedler hairball structure detected"


def test_wave4_topology_sql_builders_and_multisource_antijoin() -> None:
    """Cover _nonempty_rel, _existing_edge_weight_sql, _existing_edge_uid_sql, overlay/rescored SQL anti-joins."""
    from fused_engine.cluster.incremental_subgraph import topology as topo

    con = duckdb.connect(":memory:")
    try:
        assert topo._nonempty_rel(con, "missing_tbl") is False
        con.execute("CREATE TABLE empty_tbl (x INT)")
        assert topo._nonempty_rel(con, "empty_tbl") is False
        con.execute("INSERT INTO empty_tbl VALUES (1)")
        assert topo._nonempty_rel(con, "empty_tbl") is True

        # _existing_edge_weight_sql combinations
        assert topo._existing_edge_weight_sql({"match_weight", "match_probability"}, 0.0) is not None
        mw_only = topo._existing_edge_weight_sql({"match_weight"}, 1.0)
        assert mw_only is not None
        assert "match_probability" not in mw_only[0]
        assert topo._existing_edge_weight_sql({"match_probability"}, 0.0) is not None
        assert topo._existing_edge_weight_sql({"match_probability"}, -1.0) is not None
        assert topo._existing_edge_weight_sql({"match_probability"}, 0.5) is None
        bare_w = topo._existing_edge_weight_sql(set(), 0.0)
        assert bare_w == ("0.5::DOUBLE", "TRUE")

        # Missing table, empty name, bad schema
        assert (
            topo._existing_edges_select_sql(
                con=con,
                existing_edges_table="",
                source_canon_map=None,
                is_ms=False,
                threshold_weight=0.0,
                has_overlay=False,
                has_rescored=False,
            )
            is None
        )
        assert (
            topo._existing_edges_select_sql(
                con=con,
                existing_edges_table="empty_tbl",
                source_canon_map=None,
                is_ms=False,
                threshold_weight=0.0,
                has_overlay=False,
                has_rescored=False,
            )
            is None
        )

        # Multi-source with source_dataset_l/r + canon map + rescored + overlay anti-joins
        con.execute(
            "CREATE TABLE sp_ms (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
            "INSERT INTO sp_ms VALUES ('SrcA', '1', 'SrcB', '2', 4.0, 0.9), ('SrcA', '3', 'SrcB', '4', 4.0, 0.8), ('SrcA', '5', 'SrcB', '6', 4.0, 0.7);"
        )
        con.execute(
            "CREATE TEMP TABLE _fused_inc_rescored_uids (qual_uid VARCHAR, bare_uid VARCHAR); "
            "INSERT INTO _fused_inc_rescored_uids VALUES ('SRCA:1', '1');"
        )
        con.execute(
            "CREATE TEMP TABLE _fused_inc_edges_overlay (qual_uid_l VARCHAR, unique_id_l VARCHAR, qual_uid_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
            "INSERT INTO _fused_inc_edges_overlay VALUES ('SRCB:4', '4', 'SRCA:3', '3', 5.0, 0.99);"
        )
        sql_ms = topo._resolve_topology_edges_sql(
            con=con,
            existing_edges_table="sp_ms",
            source_canon_map={"srca": "sa", "srcb": "sb"},
            is_ms=True,
            threshold_weight=0.0,
        )
        assert sql_ms is not None
        ms_rows = sorted(con.execute(sql_ms).fetchall())
        assert ms_rows == [("sa:5", "sb:6", pytest.approx(0.7)), ("sb:4", "sa:3", pytest.approx(0.99))]

        # Overlay-only (missing existing table) with is_ms=False + canon_map and is_ms=True + no canon_map
        ov_only = topo._resolve_topology_edges_sql(
            con=con,
            existing_edges_table="no_such_tbl",
            source_canon_map={"srca": "sa", "srcb": "sb"},
            is_ms=False,
            threshold_weight=0.0,
        )
        assert ov_only is not None
        assert con.execute(ov_only).fetchall() == [("sb:4", "sa:3", pytest.approx(0.99))]

        # is_ms=True without source_dataset_l/r and is_ms=False with canon_map on _existing_edge_uid_sql
        u_ms_nods = topo._existing_edge_uid_sql(
            col_low={"unique_id_l", "unique_id_r"},
            q_el='"unique_id_l"',
            q_er='"unique_id_r"',
            source_canon_map=None,
            is_ms=True,
        )
        assert "LOWER(" in u_ms_nods[0]
        u_ss_canon = topo._existing_edge_uid_sql(
            col_low={"unique_id_l", "unique_id_r"},
            q_el='"unique_id_l"',
            q_er='"unique_id_r"',
            source_canon_map={"srca": "sa"},
            is_ms=False,
        )
        assert "LOWER(" in u_ss_canon[0]
        # Single-source overlay + bare rescored anti-join
        con.execute("DELETE FROM _fused_inc_rescored_uids; INSERT INTO _fused_inc_rescored_uids VALUES ('u1', 'u1');")
        con.execute(
            "DELETE FROM _fused_inc_edges_overlay; INSERT INTO _fused_inc_edges_overlay VALUES ('u3', 'u3', 'u2', 'u2', 4.0, 0.95);"
        )
        con.execute(
            "CREATE TABLE sp_ss (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
            "INSERT INTO sp_ss VALUES ('u1', 'u2', 4.0, 0.8), ('u2', 'u3', 4.0, 0.5), ('u4', 'u5', 4.0, 0.7);"
        )
        sql_ss = topo._resolve_topology_edges_sql(
            con=con, existing_edges_table="sp_ss", source_canon_map=None, is_ms=False, threshold_weight=0.0
        )
        assert sql_ss is not None
        assert sorted(con.execute(sql_ss).fetchall()) == [
            ("u3", "u2", pytest.approx(0.95)),
            ("u4", "u5", pytest.approx(0.7)),
        ]
    finally:
        con.close()


def test_wave4_topology_evaluate_and_entrypoint_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover _fetch_bounded_touched_edges, _evaluate_eligible_clusters caps/hb limits, and compute_incremental_cluster_topology boundaries."""
    from fused_engine.cluster.incremental_subgraph import topology as topo

    con = duckdb.connect(":memory:")
    try:
        # Validation guards + exact >= 1 boundary
        with pytest.raises(ValueError, match="finite"):
            topo.compute_incremental_cluster_topology(
                con=con, clusters_table="cl", touched_cluster_ids=["c1"], threshold_weight=True
            )
        with pytest.raises(ValueError, match="max_vertices"):
            topo.compute_incremental_cluster_topology(
                con=con, clusters_table="cl", touched_cluster_ids=["c1"], max_vertices=True
            )
        with pytest.raises(ValueError, match="max_vertices"):
            topo.compute_incremental_cluster_topology(
                con=con, clusters_table="cl", touched_cluster_ids=["c1"], max_edges=True
            )
        with pytest.raises(ValueError, match="max_vertices"):
            topo.compute_incremental_cluster_topology(
                con=con, clusters_table="cl", touched_cluster_ids=["c1"], max_edges=0
            )
        assert (
            topo.compute_incremental_cluster_topology(
                con=con, clusters_table="missing", touched_cluster_ids=[""], max_vertices=1, max_edges=1
            )
            == {}
        )

        # _fetch_bounded_touched_edges parses edge weights
        fetched = topo._fetch_bounded_touched_edges(
            con,
            "WITH dedup_edges AS (SELECT 'c1' AS cid, 'a' AS u_l, 'b' AS u_r, 0.75::DOUBLE AS match_probability WHERE 'c1' IN (SELECT UNNEST(?::VARCHAR[]))) ",
            ["c1"],
        )
        assert fetched["c1"] == [("a", "b", 0.75)]

        # Cluster with id fallback column, source_dataset column under is_ms=False, and size boundaries 1..4
        con.execute(
            "CREATE TABLE cl_b (cluster_id VARCHAR, id VARCHAR, source_dataset VARCHAR); "
            "INSERT INTO cl_b VALUES "
            "('c1', 's0', 'src1'), "
            "('c2', 'p0', 'src1'), ('c2', 'p1', 'src1'), "
            "('c3', 't0', 'src1'), ('c3', 't1', 'src1'), ('c3', 't2', 'src1'), "
            "('c4', 'q0', 'src1'), ('c4', 'q1', 'src1'), ('c4', 'q2', 'src1'), ('c4', 'q3', 'src1');"
        )
        con.execute(
            "CREATE TABLE sp_b (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
            "INSERT INTO sp_b VALUES ('p0', 'p1', 0.5, 0.72), ('t0', 't1', -0.5, 0.3), "
            "('t0', 't2', 3.0, 0.9), ('t1', 't2', 3.0, 0.9), ('t0', 't1', 3.0, 0.9);"
        )
        res_def = topo.compute_incremental_cluster_topology(
            con=con,
            clusters_table="cl_b",
            touched_cluster_ids=["c1", "c2", "c3", "c4"],
            existing_edges_table="sp_b",
            max_vertices=3,
            max_edges=3,
        )
        assert res_def["c1"]["maxst_bottleneck_confidence"] == 1.0
        assert (res_def["c2"]["n_edges"], res_def["c2"]["maxst_bottleneck_confidence"]) == (
            1,
            pytest.approx(0.72, abs=1e-4),
        )
        assert (res_def["c3"]["n_edges"], res_def["c3"]["is_oversized_hairball"]) == (3, False)
        assert (res_def["c4"]["is_oversized_hairball"], res_def["c4"]["is_ktruss_hairball"]) == (True, True)

        # hairball_node_cutoff=0 clamps to 1 -> size-2 cluster is_oversized=True
        res_hb0 = topo.compute_incremental_cluster_topology(
            con=con,
            clusters_table="cl_b",
            touched_cluster_ids=["c2"],
            existing_edges_table="sp_b",
            hairball_node_cutoff=0,
        )
        assert res_hb0["c2"]["is_oversized_hairball"] is True

        # _evaluate_eligible_clusters exact boundaries: edges_sql=None, ec==0, ec==max_edges, ec>max_edges, hb_limit/hb_edge_limit
        ev_none = topo._evaluate_eligible_clusters(
            con=con,
            q_cl_tbl='"cl_b"',
            uid_cmp_sql='CAST(c."id" AS VARCHAR)',
            elig_sizes={"c3": 3, "c4": 4},
            edges_sql=None,
            hb_limit=3,
            hb_edge_limit=5,
            max_vertices=10,
            max_edges=10,
            seed=42,
        )
        assert (ev_none["c3"]["is_oversized_hairball"], ev_none["c3"]["is_ktruss_hairball"]) == (False, False)
        assert (ev_none["c4"]["is_oversized_hairball"], ev_none["c4"]["is_ktruss_hairball"]) == (True, True)

        e_sql = topo._resolve_topology_edges_sql(
            con=con, existing_edges_table="sp_b", source_canon_map=None, is_ms=False, threshold_weight=0.0
        )
        assert e_sql is not None
        ev_cap = topo._evaluate_eligible_clusters(
            con=con,
            q_cl_tbl='"cl_b"',
            uid_cmp_sql='CAST(c."id" AS VARCHAR)',
            elig_sizes={"c2": 2, "c3": 3, "c4": 4},
            edges_sql=e_sql,
            hb_limit=3,
            hb_edge_limit=2,
            max_vertices=10,
            max_edges=2,
            seed=42,
        )
        assert ev_cap["c2"]["is_oversized_hairball"] is False
        assert (ev_cap["c3"]["is_oversized_hairball"], ev_cap["c3"]["maxst_bottleneck_confidence"]) == (True, 0.0)
        assert (ev_cap["c4"]["n_edges"], ev_cap["c4"]["is_oversized_hairball"], ev_cap["c4"]["is_ktruss_hairball"]) == (
            0,
            True,
            True,
        )
        # c3 with ec=3 <= max_edges=3 and hb_edge_limit=2 -> normal path flags is_oversized via ec > hb_edge_limit!
        ev_hbe = topo._evaluate_eligible_clusters(
            con=con,
            q_cl_tbl='"cl_b"',
            uid_cmp_sql='CAST(c."id" AS VARCHAR)',
            elig_sizes={"c3": 3},
            edges_sql=e_sql,
            hb_limit=3,
            hb_edge_limit=2,
            max_vertices=10,
            max_edges=3,
            seed=42,
        )
        assert ev_hbe["c3"]["is_oversized_hairball"] is True
        assert ev_hbe["c3"]["maxst_bottleneck_confidence"] > 0.5
        ev_hbe_ok = topo._evaluate_eligible_clusters(
            con=con,
            q_cl_tbl='"cl_b"',
            uid_cmp_sql='CAST(c."id" AS VARCHAR)',
            elig_sizes={"c3": 3},
            edges_sql=e_sql,
            hb_limit=3,
            hb_edge_limit=3,
            max_vertices=10,
            max_edges=3,
            seed=42,
        )
        assert ev_hbe_ok["c3"]["is_oversized_hairball"] is False

        # Spy hb_edge_limit computation in compute_incremental_cluster_topology for cutoff=100 vs 600
        seen_hb: list[tuple[int, int]] = []
        orig_eval = topo._evaluate_eligible_clusters

        def _spy_eval(*args: Any, **kwargs: Any) -> dict[str, dict[str, Any]]:
            seen_hb.append((int(kwargs["hb_limit"]), int(kwargs["hb_edge_limit"])))
            return orig_eval(*args, **kwargs)

        monkeypatch.setattr(topo, "_evaluate_eligible_clusters", _spy_eval)
        topo.compute_incremental_cluster_topology(
            con=con,
            clusters_table="cl_b",
            touched_cluster_ids=["c2"],
            existing_edges_table="sp_b",
            hairball_node_cutoff=100,
        )
        topo.compute_incremental_cluster_topology(
            con=con,
            clusters_table="cl_b",
            touched_cluster_ids=["c2"],
            existing_edges_table="sp_b",
            hairball_node_cutoff=600,
        )
        assert seen_hb == [(100, 5_000), (600, 6_000)]
    finally:
        con.close()


def test_cid_mapping_hungarian_reserved_and_strict_length(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _apply_hungarian_pass skips None/claimed CIDs and enforces strict zip length."""
    from fused_engine.cluster.incremental_subgraph import cid_mapping

    comp_items = [("comp_a", ["u1", "u2"]), ("comp_b", ["u3"]), ("comp_new", ["u_new"])]
    old_clusters = {"c_old": {"u1", "u2"}, "c_other": {"z1"}}
    comp_to_cid: dict[str, str] = {}
    claimed = {"c_old"}
    cid_mapping._apply_hungarian_pass(comp_items, old_clusters, comp_to_cid, claimed)
    assert comp_to_cid == {}
    assert claimed == {"c_old"}

    mapped = incremental._map_components_to_cids(
        {"comp_a": ["u1", "u2"], "comp_b": ["u3"], "comp_new": ["u_new"]},
        {"u1": "c_old", "u2": "c_old", "u3": "c_other"},
        reserved_cids={"c_old"},
    )
    assert mapped["comp_a"] != "c_old"
    assert mapped["comp_b"] == "c_other"
    assert mapped["comp_new"] == "u_new"

    monkeypatch.setattr(cid_mapping, "match_cluster_ids_hungarian", lambda _old, _new: [])
    with pytest.raises(ValueError, match="zip"):
        cid_mapping._apply_hungarian_pass(comp_items, old_clusters, {}, set())


def test_recluster_correlation_cfg_fallback_and_none_handling(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _recluster_induced_subgraph handles cfg=None and forwards fallback resolution/n_iterations."""
    from fused_engine.cluster import correlation as corr_mod
    from fused_engine.cluster.incremental_subgraph import recluster

    orig_leiden = corr_mod.cluster_correlation_leiden
    seen_kwargs: list[dict[str, Any]] = []

    def _spy_leiden(*args: Any, **kwargs: Any) -> int:
        seen_kwargs.append(dict(kwargs))
        return orig_leiden(*args, **kwargs)

    monkeypatch.setattr(corr_mod, "cluster_correlation_leiden", _spy_leiden)
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE cl_rc (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO cl_rc VALUES ('c0', 'b0'), ('c0', 'b1'); "
            "CREATE TABLE sc_rc (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO sc_rc VALUES ('b0', 'b1', 5.0);"
        )
        recluster._recluster_induced_subgraph(
            con,
            [("x0", _lnk("x0", ("b0", 4.0))["candidate_links"])],
            {"b0": "c0", "b1": "c0"},
            "cl_rc",
            existing_edges_table="sc_rc",
            cfg=None,
            method="correlation_clustering",
        )
        recluster._recluster_induced_subgraph(
            con,
            [("x1", _lnk("x1", ("b0", 4.0))["candidate_links"])],
            {"b0": "c0", "b1": "c0"},
            "cl_rc",
            existing_edges_table="sc_rc",
            cfg={"resolution": 0.75, "n_iterations": 3},
            method="correlation_clustering",
        )
        recluster._recluster_induced_subgraph(
            con,
            [("x2", _lnk("x2", ("b0", 4.0))["candidate_links"])],
            {"b0": "c0", "b1": "c0"},
            "cl_rc",
            existing_edges_table="sc_rc",
            cfg={"correlation_resolution": 0.5, "correlation_n_iterations": 2},
            method="correlation_clustering",
        )
        assert len(seen_kwargs) == 3
        assert "resolution" not in seen_kwargs[0]
        assert "n_iterations" not in seen_kwargs[0]
        assert seen_kwargs[1]["resolution"] == pytest.approx(0.75)
        assert seen_kwargs[1]["n_iterations"] == 3
        assert seen_kwargs[2]["resolution"] == pytest.approx(0.5)
        assert seen_kwargs[2]["n_iterations"] == 2
    finally:
        con.close()


def test_rescore_match_prob_target_src_bridge_refresh_and_non_active_view_fast(tmp_path: Path) -> None:
    """Cover rescored match_probability, target_source_dataset fallback, bridge refresh weights, and non-active clusters_v1 persist=False."""
    import math

    with ProjectStore(tmp_path / "inc_mp_src") as st:
        st.initialize_layout("IncMpSrc")
        st.write_config(
            {
                **st.read_config(),
                "active_model_version": "v2",
                "link_mode": "link_and_dedupe",
                "sources": [{"name": "a"}, {"name": "b"}],
            }
        )
        with contextlib.closing(st.get_duckdb_cursor()) as con:
            write_parquet_atomic(
                st,
                "SELECT 'cv2' AS cluster_id, 'x1' AS unique_id",
                st.cache_dir / "clusters_v2.parquet",
                con=con,
                mount_view_as="clusters",
            )
            con.execute(
                "CREATE TABLE clusters_v1 (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters_v1 VALUES ('c1','a:1'),('c2','b:2'),('c2','b:3'); "
                "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
                "INSERT INTO scored_pairs VALUES ('b','2','b','3',6.0,0.98);"
            )
            # 1) persist=False on non-active clusters_v1 must NOT overwrite active 'clusters' view; persisting afterwards flushes rescored edges + match_probability to scored_pairs
            res1 = incremental.match_incremental_subgraph(
                con,
                st,
                [
                    {
                        "unique_id": "10",
                        "source_dataset": "a",
                        "candidate_links": [
                            {"target_uid": "a:1", "match_weight": 5.0},
                            {"target_uid": "2", "target_source_dataset": "b", "match_weight": 3.0},
                        ],
                    }
                ],
                clusters_table="clusters_v1",
                existing_edges_table="scored_pairs",
                threshold_weight=0.0,
                model_version="v1",
                persist=False,
                force_rescore=True,
            )
            assert len(res1["bridges_queued"]) == 1
            assert con.execute("SELECT cluster_id, unique_id FROM clusters").fetchall() == [("cv2", "x1")]
            st.write_config({**st.read_config(), "active_model_version": "v1"})
            incremental.persist_incremental_results(
                con,
                st,
                res1["assigned"],
                res1["bridges_queued"],
                clusters_table="clusters_v1",
                existing_edges_table="scored_pairs",
                model_version="v1",
            )
            sp_rows = {
                (sl, ul, sr, ur): (round(float(w), 6), float(p))
                for sl, ul, sr, ur, w, p in con.execute(
                    "SELECT source_dataset_l, unique_id_l, source_dataset_r, unique_id_r, match_weight, match_probability FROM scored_pairs"
                ).fetchall()
            }
            assert sp_rows[("a", "10", "a", "1")][1] == pytest.approx(1.0 / (1.0 + math.pow(2.0, -5.0)), rel=1e-6)
            assert sp_rows[("a", "10", "b", "2")][1] == pytest.approx(1.0 / (1.0 + math.pow(2.0, -3.0)), rel=1e-6)

    with ProjectStore(tmp_path / "inc_br_ref") as st2:
        st2.initialize_layout("IncBrRef")
        with contextlib.closing(st2.get_duckdb_cursor()) as con2:
            con2.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
                "INSERT INTO clusters VALUES ('d1','n1'),('c_aaa','n5'),('c_zzz','n3'),('c_zzz','n4'); "
                "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
                "INSERT INTO scored_pairs VALUES ('n3','n4',6.0);"
            )
            res2 = incremental.match_incremental_subgraph(
                con2,
                st2,
                [_lnk("br_x", ("n1", 8.0), ("n3", 9.0), ("n4", 7.0)), _lnk("n3", ("n5", 9.0))],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=0.0,
                persist=False,
                force_rescore=True,
            )
            b = {x["uid"]: x for x in res2["bridges_queued"]}["br_x"]
            assert set(b["candidate_cluster_ids"]) == {"c_aaa", "d1", "c_zzz"}
            assert b["match_weights"] == {"c_aaa": 9.0, "d1": 8.0, "c_zzz": 7.0}
            assert {b["cluster_id_a"], b["cluster_id_b"]} <= {"c_aaa", "d1", "c_zzz"}
            assert b["cluster_id_a"] != b["cluster_id_b"]
            assert b["cluster_id_a"] == b["candidate_cluster_ids"][0]
            assert b["cluster_id_b"] == b["candidate_cluster_ids"][1]


def test_split_singleton_cid_collision_and_br_exclude_ms_fast(tmp_path: Path) -> None:
    """Cover _claim_singleton_cid orig != m split, bridge_pending touched_cid collision, and ms+canon br_exclude."""
    with ProjectStore(tmp_path / "inc_split_col") as st:
        st.initialize_layout("IncSplitCol")
        with contextlib.closing(st.get_duckdb_cursor()) as con:
            con.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
                "INSERT INTO clusters VALUES ('c_big','a'),('c_big','b'),('c_big','c'),('c2','d'); "
                "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
                "INSERT INTO scored_pairs VALUES ('a','b',6.0),('b','c',6.0);"
            )
            # Rescore 'b' with no edges: splits c_big into {'a'} (orig='c_big', m='a'), {'b'}, {'c'} (both orig='c_big' != m, one claims 'c_big' and others take m!).
            res = incremental.match_incremental_subgraph(
                con,
                st,
                [_lnk("b")],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=0.0,
                persist=False,
                force_rescore=True,
            )
            cmap = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
            assert cmap["a"] != cmap["b"] != cmap["c"] != cmap["a"]
            assert res["assigned"]

    with ProjectStore(tmp_path / "inc_split_ms") as st2:
        st2.initialize_layout("IncSplitMs")
        st2.write_config(
            {**st2.read_config(), "link_mode": "link_and_dedupe", "sources": [{"name": "a"}, {"name": "b"}]}
        )
        with contextlib.closing(st2.get_duckdb_cursor()) as con2:
            # Multi-source alias where node 'src_a:1' was in 'a:1' (touched_cid!) and becomes bridge_pending -> must get collision-avoided cid AND stay excluded from subgraph!
            con2.execute(
                "CREATE OR REPLACE TABLE cl_ms (cluster_id VARCHAR, unique_id VARCHAR); "
                "INSERT INTO cl_ms VALUES ('a:1','a:1'),('a:1','a:2'),('b:1','b:1'); "
                "CREATE OR REPLACE TABLE sc_ms (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
                "INSERT INTO sc_ms VALUES ('src_a','1','src_a','2',6.0);"
            )
            res_ms = incremental.match_incremental_subgraph(
                con2,
                st2,
                [
                    {
                        "unique_id": "1",
                        "source_dataset": "Src_A",
                        "candidate_links": [
                            {"target_uid": "2", "target_source_dataset": "src_a", "match_weight": 8.0},
                            {"target_uid": "1", "target_source_dataset": "b", "match_weight": 7.0},
                        ],
                    }
                ],
                clusters_table="cl_ms",
                existing_edges_table="sc_ms",
                threshold_weight=0.0,
                persist=False,
                force_rescore=True,
            )
            assert len(res_ms["bridges_queued"]) == 1
            b_ass = [a for a in res_ms["assigned"] if a["status"] == "bridge_pending"]
            assert len(b_ass) == 1
            assert b_ass[0]["cluster_id"] != "a:1"
            ms_map = dict(con2.execute("SELECT unique_id, cluster_id FROM cl_ms").fetchall())
            assert ms_map["a:1"] != ms_map["a:2"]
            assert ms_map["a:1"] != ms_map["b:1"]


def test_p14_touched_subgraph_incremental_match_and_bridges(tmp_path: Path) -> None:
    """Verify P-14 induced touched-subgraph incremental re-clustering, equi-join candidate SQL, and bridge resolution."""
    with ProjectStore(tmp_path / "inc") as st:
        st.initialize_layout("Incremental")
        con = st.get_duckdb_cursor()
        p_v1 = st.cache_dir / "clusters_v1.parquet"
        write_parquet_atomic(
            st,
            "SELECT 'c1' AS cluster_id, 'n1' AS unique_id UNION ALL SELECT 'c2', 'n2'",
            p_v1,
            con=con,
            mount_view_as="clusters",
        )

        res = incremental.match_incremental_subgraph(
            con,
            st,
            [_lnk("new1", ("n1", 5.0)), _lnk("new2")],
            clusters_table="clusters",
            threshold_weight=0.0,
            model_version="v1",
        )
        am = {a["unique_id"]: a for a in res["assigned"]}
        assert am["new1"]["cluster_id"] == "c1"
        assert am["new2"]["status"] == "singleton"

        rb = incremental.match_incremental_subgraph(
            con,
            st,
            [_lnk("b1", ("n1", 8.0), ("n2", 7.0))],
            clusters_table="clusters",
            threshold_weight=0.0,
            model_version="v1",
        )
        assert len(rb["bridges_queued"]) == 1
        assert rb["assigned"][0]["status"] == "bridge_pending"
        bid = outputs.list_bridge_items(store=st)[0].id
        outputs.resolve_bridge(
            bridge_id=bid, req=BridgeResolveRequest(action="merge", target_cluster_id="c1"), store=st
        )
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

        with patch(
            "fused_engine.api.routers.outputs_export.ProjectStore.write_parquet_atomic",
            side_effect=_mock_write,
            autospec=True,
        ):
            outputs._apply_bridge_resolution_to_clusters(st, "u1", ["c1"], "merge", "c1")
        assert targets == ["clusters_v10.parquet"]

        con.execute(
            "CREATE TABLE src_p (unique_id VARCHAR, first_name VARCHAR, city VARCHAR); INSERT INTO src_p VALUES ('p1','Jonathan','London');"
        )
        con.execute(
            "DROP VIEW IF EXISTS clusters; CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c_p1', 'p1');"
        )
        res_splink = incremental.match_incremental_subgraph(
            con,
            st,
            [
                {"unique_id": "d1", "first_name": "Jonathon", "city": "London"},
                {"unique_id": "d2", "first_name": "Jonathon", "city": "London"},
            ],
            clusters_table="clusters",
            threshold_weight=0.0,
            persist=False,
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
        write_parquet_atomic(
            st,
            "SELECT 'c0' AS cluster_id, 'node_zero' AS unique_id UNION ALL SELECT 'c1', '1'",
            p_v1,
            con=con,
            mount_view_as="clusters",
        )

        rec_zero = {"unique_id": 0, "candidate_links": [{"target_uid": "node_zero", "match_weight": 5.0}]}
        res = incremental.match_incremental_subgraph(
            con, st, [rec_zero], clusters_table="clusters", threshold_weight=0.0, model_version="v1", persist=False
        )
        assigned = res["assigned"]
        assert len(assigned) >= 1
        assert assigned[0]["unique_id"] == "0"
        assert assigned[0]["cluster_id"] == "c0"

        con.execute("CREATE OR REPLACE VIEW clusters AS SELECT 'c0' AS cluster_id, '0' AS unique_id")
        rec_link_zero = {"unique_id": 2, "candidate_links": [{"target_uid": 0, "match_weight": 4.5}]}
        res2 = incremental.match_incremental_subgraph(
            con, st, [rec_link_zero], clusters_table="clusters", threshold_weight=0.0, model_version="v1", persist=False
        )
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
        overlay_sql = incremental._stage_incremental_overlay(
            con, [{"unique_id": "u3", "cluster_id": "c1"}], "multiline_clusters"
        )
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
        res = incremental.match_incremental_subgraph(
            con,
            st,
            [{"unique_id": "1", "source_dataset": "delta"}],
            clusters_table="clusters",
            threshold_weight=0.0,
            persist=False,
        )
        assert res["touched_clusters"] == ["c_a", "c_b"]
        assert len(res["bridges_queued"]) == 1
        assert (res["bridges_queued"][0]["uid"], res["bridges_queued"][0]["src"]) == ("1", "delta")

        res_pair = incremental.match_incremental_subgraph(
            con,
            st,
            [
                {
                    "unique_id": "1",
                    "source_dataset": "src_x",
                    "candidate_links": [{"target_uid": "a:5", "match_weight": 5.0}],
                },
                {"unique_id": "1", "source_dataset": "src_y"},
            ],
            clusters_table="clusters",
            threshold_weight=0.0,
            persist=False,
        )
        by_u = {a["unique_id"]: a for a in res_pair["assigned"]}
        assert by_u["x:1"]["cluster_id"] == "c_a"
        assert by_u["y:1"]["cluster_id"] == "y:1"
        assert by_u["y:1"]["status"] == "singleton"

        con.execute("CREATE TABLE src_people (unique_id VARCHAR, first_name VARCHAR, gender VARCHAR)")
        con.executemany(
            "INSERT INTO src_people VALUES (?, ?, ?)",
            [(f"p{i}", f"Name_{i:03d}_x", "Male" if i % 2 == 0 else "Female") for i in range(40)],
        )
        res_within = incremental.match_incremental_subgraph(
            con,
            st,
            [
                {"unique_id": "dw1", "source_dataset": "people", "first_name": "UniqueNew", "gender": "Female"},
                {"unique_id": "dw2", "source_dataset": "people", "first_name": "UniqueNew", "gender": "Female"},
            ],
            clusters_table="clusters",
            threshold_weight=0.0,
            persist=False,
        )
        by_w = {a["unique_id"]: a["cluster_id"] for a in res_within["assigned"]}
        assert by_w["people:dw1"] == by_w["people:dw2"]

        ev = threading.Event()
        ev.set()
        cc: Any = CancellableCursor(
            con._raw if hasattr(con, "_raw") else con, JobContext("j_cancel", "incremental_match", {}, st, ev)
        )
        with pytest.raises(JobCancelledException):
            incremental.match_incremental_subgraph(
                cc, st, [{"unique_id": "1", "source_dataset": "delta"}], clusters_table="clusters", persist=False
            )


def test_apply_bridge_resolution_replaces_physical_clusters_v_table(tmp_path: Path) -> None:
    """Verify apply_bridge_resolution_to_clusters drops a physical clusters_v* table before creating the view."""
    with ProjectStore(tmp_path / "bridge_tbl_proj") as st:
        st.initialize_layout("BridgeTblProj")
        con = st.get_duckdb_cursor()
        con.execute(
            "CREATE TABLE clusters_v0001 AS SELECT 'c1' AS cluster_id, 'a' AS unique_id UNION ALL SELECT 'c2', 'b'"
        )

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
        con.execute(
            "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c1', 'ns:1'), ('c2', 'ns:2');"
        )
        st.write_config({**st.read_config(), "link_mode": "dedupe_only", "sources": [{"name": "people"}]})

        assert incremental._detect_multisource(con, st, "clusters", "missing_edges") is False
        assert incremental._detect_multisource(con, None, "clusters", "missing_edges") is True

        con.execute(
            "CREATE TABLE clusters_src (cluster_id VARCHAR, unique_id VARCHAR, source_dataset VARCHAR); INSERT INTO clusters_src VALUES ('c1', 'ns:1', 'a');"
        )
        assert incremental._detect_multisource(con, st, "clusters_src", "missing_edges") is True


def test_detect_multisource_default_empty_sources_enables_colon_check_and_match(tmp_path: Path) -> None:
    """Verify default ProjectStore config (link_mode='dedupe', sources=[]) keeps colon multisource detection active."""
    with ProjectStore(tmp_path / "ms_default_proj") as st:
        st.initialize_layout("MsDefaultProj")
        con = st.get_duckdb_cursor()
        con.execute(
            "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c1', 'a:1'), ('c2', 'b:2');"
        )
        con.execute(
            "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('src_a', '1', 'src_a', '99', 6.0);"
        )

        assert incremental._detect_multisource(con, st, "clusters", "scored_pairs") is True
        res = incremental.match_incremental_subgraph(
            con,
            st,
            [{"unique_id": "99", "source_dataset": "a"}],
            clusters_table="clusters",
            existing_edges_table="scored_pairs",
            persist=False,
        )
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
                    {
                        "unique_id": "d1",
                        "FirstName": "Alice",
                        "City": "London",
                        "MiddleName": None,
                        "Notes": None,
                        "AgeBucket": None,
                    },
                    {
                        "unique_id": "d2",
                        "FirstName": "Bob",
                        "City": None,
                        "MiddleName": None,
                        "Notes": None,
                        "agebucket": 0,
                    },
                    {
                        "unique_id": "d3",
                        "FirstName": None,
                        "City": None,
                        "MiddleName": None,
                        "Notes": None,
                        "AgeBucket": None,
                    },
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
            res = incremental.match_incremental_subgraph(
                con,
                st,
                [{"unique_id": "d_uc", "FIRSTNAME": "Alice", "CITY": "London"}],
                clusters_table="clusters",
                threshold_weight=0.0,
                persist=False,
            )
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
            write_parquet_atomic(
                st, "SELECT 'c1' AS cluster_id, 'p1' AS unique_id", p_v1, con=con, mount_view_as="clusters_v1"
            )
            con.execute('CREATE OR REPLACE VIEW "clusters" AS SELECT cluster_id, unique_id FROM clusters_v1')

            incremental._persist_incremental_cluster_assignments(
                con, st, [{"unique_id": "p2", "cluster_id": "c1"}], "clusters", "v0001"
            )
            assert not (st.cache_dir / "clusters_v0001.parquet").exists()
            assert pq.read_metadata(p_v1).num_rows == 2
            assert dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall()) == {
                "p1": "c1",
                "p2": "c1",
            }
            assert dict(con.execute("SELECT unique_id, cluster_id FROM clusters_v1").fetchall()) == {
                "p1": "c1",
                "p2": "c1",
            }
        finally:
            con.close()


def test_recluster_induced_subgraph_merges_existing_clusters(tmp_path: Path) -> None:
    """Verify _assign_subgraph_components emits status='merged' when new records connect two existing clusters via _recluster_induced_subgraph."""
    with ProjectStore(tmp_path / "inc_merge") as st:
        st.initialize_layout("IncMerge")
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c_alpha','1'),('c_alpha','2'),('c_beta','10'),('c_beta','11'),('c_other','99')"
            )
            sg_records = [
                ("new_a", [{"target_uid": "1", "cluster_id": "c_alpha"}, {"target_uid": "new_b"}]),
                ("new_b", [{"target_uid": "10", "cluster_id": "c_beta"}]),
            ]
            assigned, touched = incremental._recluster_induced_subgraph(
                con, sg_records, {"1": "c_alpha", "10": "c_beta"}, "clusters"
            )
            assert touched == {"c_alpha", "c_beta"}
            by_uid = {a["unique_id"]: a for a in assigned}
            assert by_uid["new_a"] == {"unique_id": "new_a", "cluster_id": "c_alpha", "status": "joined"}
            assert by_uid["new_b"] == {"unique_id": "new_b", "cluster_id": "c_alpha", "status": "joined"}
            assert by_uid["10"] == {"unique_id": "10", "cluster_id": "c_alpha", "status": "merged"}
            assert by_uid["11"] == {"unique_id": "11", "cluster_id": "c_alpha", "status": "merged"}

            incremental.persist_incremental_results(
                con, st, assigned, [], clusters_table="clusters", model_version="v1"
            )
            rows = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
            assert rows == {
                "1": "c_alpha",
                "2": "c_alpha",
                "10": "c_alpha",
                "11": "c_alpha",
                "new_a": "c_alpha",
                "new_b": "c_alpha",
                "99": "c_other",
            }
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
            write_parquet_atomic(
                st,
                "SELECT 'c1' AS cluster_id, 'a' AS unique_id UNION ALL SELECT 'c2', 'b'",
                p_v0001,
                con=con,
                mount_view_as="clusters_v0001",
            )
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
            con_m.execute(
                "CREATE TABLE clusters_v1 AS SELECT 'c1' AS cluster_id, 'a' AS unique_id UNION ALL SELECT 'c2', 'b'; CREATE VIEW \"clusters\" AS SELECT cluster_id, unique_id FROM clusters_v1;"
            )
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
            write_parquet_atomic(
                st,
                "SELECT 'old_c' AS cluster_id, 'old_u' AS unique_id",
                st.cache_dir / "clusters_v0001.parquet",
                con=ic,
                mount_view_as="clusters_v0001",
            )
            ic.execute(
                "CREATE TABLE clusters_v0002 (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters_v0002 VALUES ('c2', 'u2'); CREATE OR REPLACE VIEW \"clusters\" AS SELECT cluster_id, unique_id FROM clusters_v0002;"
            )
            with monkeypatch.context() as mp:
                mp.setattr(
                    st,
                    "write_parquet_atomic",
                    lambda *_a, **_kw: (_ for _ in ()).throw(OSError("parquet write failed")),
                )
                with pytest.raises(OSError, match="parquet write failed"):
                    incremental.persist_incremental_results(
                        ic,
                        st,
                        [{"unique_id": "u3", "cluster_id": "c2"}],
                        [],
                        clusters_table="clusters_v0002",
                        model_version="2",
                    )

            assert ic.execute("SELECT cluster_id, unique_id FROM clusters_v0002").fetchall() == [("c2", "u2")]
            assert ic.execute("SELECT cluster_id, unique_id FROM clusters").fetchall() == [("c2", "u2")]
            assert all(not sqlutil.table_exists(ic, t) for t in _INC_STAGING_OBJS)

            st.hydrate_views(con=ic)
            with monkeypatch.context() as mp:
                mp.setattr(
                    st, "write_parquet_atomic", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("view write failed"))
                )
                with pytest.raises(OSError, match="view write failed"):
                    incremental._persist_incremental_cluster_assignments(
                        ic, st, [{"unique_id": "u4", "cluster_id": "old_c"}], "clusters", "v0001"
                    )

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
            write_parquet_atomic(
                st,
                "SELECT 'c_v1' AS cluster_id, 'u_v1' AS unique_id",
                st.cache_dir / "clusters_v1.parquet",
                con=con,
                mount_view_as="clusters_v1",
            )
            con.execute("CREATE TABLE stg_v2 AS SELECT 'c1' AS cluster_id, 'a' AS unique_id UNION ALL SELECT 'c2', 'b'")
            runner.persist_clusters(st, "v2", clusters_table="stg_v2", con=con)

        runner.apply_bridge_resolution_to_clusters(st, "br1", ["c1", "c2"], "merge", "c1")
        runner.apply_bridge_resolution_to_clusters(st, "br2", ["c1"], "attach", "c1")

        with contextlib.closing(st.get_duckdb_cursor()) as chk:
            v1_rows = chk.execute(
                f"SELECT unique_id, cluster_id FROM read_parquet('{(st.cache_dir / 'clusters_v1.parquet').as_posix()}')"
            ).fetchall()
            v2_rows = chk.execute(
                f"SELECT unique_id, cluster_id FROM read_parquet('{(st.cache_dir / 'clusters_v2.parquet').as_posix()}')"
            ).fetchall()
            assert dict(v1_rows) == {"u_v1": "c_v1"}
            assert dict(v2_rows) == {"a": "c1", "b": "c1", "br1": "c1", "br2": "c1"}

        st.write_config({**st.read_config(), "active_model_version": "v2"})

    with ProjectStore(proj) as reopened, contextlib.closing(reopened.get_duckdb_cursor()) as rcon:
        assert dict(rcon.execute("SELECT unique_id, cluster_id FROM clusters").fetchall()) == {
            "a": "c1",
            "b": "c1",
            "br1": "c1",
            "br2": "c1",
        }


@pytest.mark.asyncio
async def test_list_bridge_items_surfaces_sqlite_error_as_problem_500(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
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
        cfg = {
            **st.read_config(),
            "link_mode": "link_and_dedupe",
            "sources": [{"name": "Sales_A", "unique_id_col": "a_id"}, {"name": "Sales_B", "unique_id_col": "b_id"}],
        }
        st.write_config(cfg)
        con = st.get_duckdb_cursor()
        try:
            write_parquet_atomic(
                st,
                "SELECT 'c_a1' AS cluster_id, 'Sales_A:1' AS unique_id UNION ALL SELECT 'c_a2', 'Sales_A:2'",
                st.cache_dir / "clusters_v1.parquet",
                con=con,
                mount_view_as="clusters",
            )
            res = incremental.match_incremental_subgraph(
                con,
                st,
                [
                    {
                        "source_dataset": "sales_b",
                        "b_id": "11",
                        "candidate_links": [
                            {"target_uid": "1", "target_source_dataset": "Sales_A", "match_weight": 5.0},
                            {"target_uid": "2", "target_source_dataset": "Sales_A", "match_weight": 4.0},
                        ],
                    },
                    {
                        "source_dataset": "Sales_B",
                        "b_id": "urn:12",
                        "candidate_links": [
                            {"target_uid": "1", "target_source_dataset": "Sales_A", "match_weight": 5.0},
                            {"target_uid": "2", "target_source_dataset": "Sales_A", "match_weight": 4.0},
                        ],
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
            outputs.resolve_bridge(
                bridge_id=listed["11"].id, req=BridgeResolveRequest(action="attach", target_cluster_id="c_a1"), store=st
            )
            cmap = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
            assert cmap["Sales_B:11"] == "c_a1"
            assert cmap["Sales_B:urn:12"] == "Sales_B:urn:12"
        finally:
            con.close()


def test_link_only_incremental_drop_ties_splits_cluster_and_skips_bridges(tmp_path: Path) -> None:
    """Verify link_only ties_method='drop' splits invalidated 2-node clusters into singletons and routes multi-candidate links to SBL without bridges."""
    with ProjectStore(tmp_path / "sbl_drop_br") as st:
        st.initialize_layout("SblDropBr")
        st.write_config(
            {
                **st.read_config(),
                "link_mode": "link_only",
                "ties_method": "drop",
                "sources": [{"name": "A"}, {"name": "B"}],
            }
        )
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
                [
                    {
                        "unique_id": "2",
                        "source_dataset": "B",
                        "candidate_links": [{"target_uid": "1", "target_source_dataset": "A", "match_weight": 5.0}],
                    }
                ],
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
            write_parquet_atomic(
                st,
                "SELECT 'c1' AS cluster_id, 'm1' AS unique_id UNION ALL SELECT 'c2', 'm2'",
                st.cache_dir / "clusters_v0001.parquet",
                con=con,
                mount_view_as="clusters",
            )
            c1_out = incremental.match_incremental_subgraph(
                con,
                st,
                [_lnk("b1", ("m1", 8.0), ("m2", 7.0))],
                clusters_table="clusters",
                threshold_weight=0.0,
                model_version="v0001",
                persist=False,
            )
            c2_out = incremental.match_incremental_subgraph(
                con,
                st,
                [_lnk("n_chunk2", ("b1", 6.0)), _lnk("n_both", ("m1", 5.0), ("b1", 6.0))],
                clusters_table="clusters",
                threshold_weight=0.0,
                model_version="v0001",
                persist=False,
            )
            by_c2 = {a["unique_id"]: a for a in c2_out["assigned"]}
            assert by_c2["n_chunk2"] == {"unique_id": "n_chunk2", "cluster_id": "n_chunk2", "status": "singleton"}
            assert by_c2["n_both"] == {"unique_id": "n_both", "cluster_id": "c1", "status": "joined"}
            assert c2_out["bridges_queued"] == []

            incremental.persist_incremental_results(
                con, st, [], c1_out["bridges_queued"], clusters_table="clusters", model_version="v0001", total_records=3
            )
            run2_out = incremental.match_incremental_subgraph(
                con,
                st,
                [_lnk("n_run2", ("b1", 6.5))],
                clusters_table="clusters",
                threshold_weight=0.0,
                model_version="v0001",
                persist=True,
            )
            assert run2_out["assigned"] == [{"unique_id": "n_run2", "cluster_id": "n_run2", "status": "singleton"}]

            write_parquet_atomic(
                st,
                "SELECT cluster_id, unique_id FROM clusters UNION ALL SELECT 'b1', 'stranded_neighbor'",
                st.cache_dir / "clusters_v0001.parquet",
                con=con,
                mount_view_as="clusters",
            )
            bid = outputs.list_bridge_items(store=st)[0].id
            outputs.resolve_bridge(
                bridge_id=bid, req=BridgeResolveRequest(action="attach", target_cluster_id="c1"), store=st
            )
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
                            {
                                "sql_condition": '"first_name_l" IS NULL OR "first_name_r" IS NULL',
                                "label_for_charts": "Null",
                                "is_null_level": True,
                            },
                            {
                                "sql_condition": '"first_name_l" = "first_name_r"',
                                "label_for_charts": "Exact",
                                "m_probability": 0.95,
                                "u_probability": 0.01,
                                "tf_adjustment_column": "first_name",
                                "tf_adjustment_weight": 1.0,
                            },
                            {
                                "sql_condition": "ELSE",
                                "label_for_charts": "Else",
                                "m_probability": 0.05,
                                "u_probability": 0.99,
                            },
                        ],
                    }
                ],
                "blocking_rules_to_generate_predictions": [{"blocking_rule": 'l."first_name" = r."first_name"'}],
            }
            with st.uow() as s:
                s.add(
                    ModelVersion(
                        version="v0001", kind="em", applied=True, threshold_weight=0.0, settings_json=tf_settings
                    )
                )

            with patch.object(
                incremental, "_create_inc_tf_temp_table", wraps=incremental._create_inc_tf_temp_table
            ) as spy_create:
                incremental.match_incremental_subgraph(
                    con,
                    st,
                    [{"unique_id": "d1", "first_name": "Alice"}],
                    clusters_table="clusters",
                    threshold_weight=0.0,
                    model_version="v0001",
                    persist=False,
                )
                assert sqlutil.table_exists(con, "_fused_inc_tf_first_name")
                assert spy_create.call_count == 1
                con.execute("DELETE FROM src_people WHERE unique_id = 'p3'")
                incremental.match_incremental_subgraph(
                    con,
                    st,
                    [{"unique_id": "d2", "first_name": "Bob"}],
                    clusters_table="clusters",
                    threshold_weight=0.0,
                    model_version="v0001",
                    persist=False,
                )
                assert spy_create.call_count == 1
            assert con.execute("SELECT COUNT(*) FROM _fused_inc_tf_first_name").fetchone() == (3,)
            incremental.persist_incremental_results(
                con, st, [], [], clusters_table="clusters", model_version="v0001", total_records=2
            )
            assert not sqlutil.table_exists(con, "_fused_inc_tf_first_name")
        finally:
            con.close()


def test_persist_incremental_results_bak_parquet_rollback_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify persist_incremental_results stages .bak Parquet backups and restores clusters + scored Parquet on SQLite or on_commit failure."""
    with ProjectStore(tmp_path / "inc_bak_rb") as st:
        st.initialize_layout("IncBakRb")
        st.write_config(
            {
                **st.read_config(),
                "active_blocking_hash": "h1",
                "active_model_version": "v0001",
                "sources": [{"name": "people"}],
            }
        )
        con = st.get_duckdb_cursor()
        try:
            cl_pq = st.cache_dir / "clusters_v0001.parquet"
            write_parquet_atomic(
                st, "SELECT 'c1' AS cluster_id, 'p1' AS unique_id", cl_pq, con=con, mount_view_as="clusters_v0001"
            )
            con.execute('CREATE OR REPLACE VIEW "clusters" AS SELECT cluster_id, unique_id FROM clusters_v0001')
            sdir = st.pairs_dir / "h1" / "scored" / "v0001"
            sdir.mkdir(parents=True, exist_ok=True)
            sib_pq = sdir / "scored_slice_0.parquet"
            con.execute(
                f"COPY (SELECT 'p1'::VARCHAR AS unique_id_l, 'p2'::VARCHAR AS unique_id_r, 'people'::VARCHAR AS source_dataset_l, 'people'::VARCHAR AS source_dataset_r, 5.0::DOUBLE AS match_weight) TO '{sib_pq.as_posix()}' (FORMAT PARQUET)"
            )
            st.hydrate_views(con=con)

            for fail_mode in ("bridge", "commit"):
                incremental._stage_incremental_overlay(
                    con, [{"unique_id": "d_fail", "cluster_id": "d_fail"}], "clusters", update_active=True
                )
                incremental._stage_rescored_uids(con, [("p1", "p1")], {}, is_ms=False)
                incremental._stage_incremental_edges_overlay(
                    con, [("people", "p1", "p1", "people", "d_fail", "d_fail", 6.0, 0.98)]
                )
                br = [{"uid": "b_fail", "src": "people", "candidate_cluster_ids": ["c1", "c2"]}]
                with monkeypatch.context() as mp:
                    if fail_mode == "bridge":
                        mp.setattr(
                            incremental,
                            "_persist_bridge_resolutions",
                            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("bridge boom")),
                        )
                        with pytest.raises(RuntimeError, match="bridge boom"):
                            incremental.persist_incremental_results(
                                con, st, [], br, clusters_table="clusters", model_version="v0001", total_records=1
                            )
                    else:
                        with pytest.raises(RuntimeError, match="commit boom"):
                            incremental.persist_incremental_results(
                                con,
                                st,
                                [],
                                br,
                                clusters_table="clusters",
                                model_version="v0001",
                                total_records=1,
                                on_commit=lambda: (_ for _ in ()).throw(RuntimeError("commit boom")),
                            )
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
                [
                    {
                        "unique_id": "0",
                        "source_dataset": "A",
                        "candidate_links": [{"target_uid": "2", "target_source_dataset": "B", "match_weight": 9.0}],
                    }
                ],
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
        st3.write_config(
            {**st3.read_config(), "link_mode": "link_only", "sources": [{"name": "A"}, {"name": "B"}, {"name": "C"}]}
        )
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
                [
                    {
                        "unique_id": "2",
                        "source_dataset": "B",
                        "candidate_links": [{"target_uid": "1", "target_source_dataset": "C", "match_weight": 6.0}],
                    }
                ],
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
                [
                    {
                        "unique_id": "3",
                        "source_dataset": "B",
                        "candidate_links": [{"target_uid": "1", "target_source_dataset": "C", "match_weight": 9.5}],
                    }
                ],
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
            write_parquet_atomic(
                st,
                "SELECT 'c1' AS cluster_id, 'p1' AS unique_id UNION ALL SELECT 'c2', 'p2'",
                st.cache_dir / "clusters_v1.parquet",
                con=con,
                mount_view_as="clusters",
            )
            batch = [_lnk("d1", ("p1", 8.0), ("d2", 8.0)), _lnk("d2", ("p2", 8.0), ("d1", 8.0))]
            res = incremental.match_incremental_subgraph(
                con, st, batch, clusters_table="clusters", threshold_weight=0.0, model_version="v1", persist=True
            )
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
                {
                    "id": "m_ph",
                    "name": "Phone",
                    "input_column": "phone",
                    "output_column": "phone_e164",
                    "steps": [{"type": "phone_e164", "params": {"country": "GB"}}],
                },
                {
                    "id": "m_nf",
                    "name": "NFKC",
                    "input_column": "label",
                    "output_column": "label_nf",
                    "steps": [{"type": "nfkc"}],
                },
            ],
            "blocking": ["l.phone_e164 = r.phone_e164"],
            "comparisons": [
                {"col_name": "phone_e164", "comparison_type": "ExactMatch"},
                {"col_name": "label_nf", "comparison_type": "ExactMatch"},
            ],
        }
        st.write_config(cfg)
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE src_contacts (unique_id VARCHAR, phone VARCHAR, label VARCHAR); INSERT INTO src_contacts VALUES ('p1', '020 7946 0921 ext 42', 'file 21 TM No');"
            )
            con.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c_p1', 'p1');"
            )
            res = incremental.match_incremental_subgraph(
                con,
                st,
                [{"unique_id": "d1", "phone": "+44 20 7946 0921", "label": "file \u00b2\u2460 \u2122 \u2116"}],
                clusters_table="clusters",
                threshold_weight=0.0,
                persist=False,
            )
            by_uid = {a["unique_id"]: a for a in res["assigned"]}
            assert by_uid["d1"]["cluster_id"] == "c_p1"
        finally:
            con.close()


def _partition_sets(cmap: dict[str, str]) -> set[frozenset[str]]:
    groups: dict[str, set[str]] = {}
    for uid, cid in cmap.items():
        groups.setdefault(cid, set()).add(uid)
    return {frozenset(members) for members in groups.values()}


def _bfs_connected_components(nodes: set[str], edges: set[tuple[str, str]]) -> set[frozenset[str]]:
    adj: dict[str, set[str]] = {n: set() for n in nodes}
    for u, v in edges:
        if u in adj and v in adj and u != v:
            adj[u].add(v)
            adj[v].add(u)
    seen: set[str] = set()
    comps: set[frozenset[str]] = set()
    for start in nodes:
        if start in seen:
            continue
        comp: set[str] = set()
        stack = [start]
        seen.add(start)
        while stack:
            cur = stack.pop()
            comp.add(cur)
            for nbr in adj[cur]:
                if nbr not in seen:
                    seen.add(nbr)
                    stack.append(nbr)
        comps.add(frozenset(comp))
    return comps


def test_force_rescore_rebuilds_cut_vertex_triangle_and_star_fallback(tmp_path: Path) -> None:
    """Verify I1: force_rescore rebuilds rescored prior clusters from real remaining scored_pairs edges (or star minus rescored_uids)."""
    with ProjectStore(tmp_path / "i1_cut") as st:
        st.initialize_layout("I1Cut")
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
                "INSERT INTO clusters VALUES ('u1', 'u1'), ('u1', 'u2'), ('u1', 'u3'); "
                "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
                "INSERT INTO scored_pairs VALUES ('u1', 'u2', 5.0), ('u1', 'u3', 5.0);"
            )
            incremental.match_incremental_subgraph(
                con,
                st,
                [{"unique_id": "u1", "candidate_links": []}],
                clusters_table="clusters",
                threshold_weight=0.0,
                persist=True,
                force_rescore=True,
            )
            cut_map = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
            assert _partition_sets(cut_map) == {frozenset({"u1"}), frozenset({"u2"}), frozenset({"u3"})}

            sqlutil.drop_rel(con, "clusters")
            sqlutil.drop_rel(con, "scored_pairs")
            con.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
                "INSERT INTO clusters VALUES ('u1', 'u1'), ('u1', 'u2'), ('u1', 'u3'); "
                "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
                "INSERT INTO scored_pairs VALUES ('u1', 'u2', 5.0), ('u1', 'u3', 5.0), ('u2', 'u3', 5.0);"
            )
            incremental.match_incremental_subgraph(
                con,
                st,
                [{"unique_id": "u1", "candidate_links": []}],
                clusters_table="clusters",
                threshold_weight=0.0,
                persist=True,
                force_rescore=True,
            )
            tri_map = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
            assert _partition_sets(tri_map) == {frozenset({"u1"}), frozenset({"u2", "u3"})}

            sqlutil.drop_rel(con, "scored_pairs")
            sqlutil.drop_rel(con, "clusters")
            con.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('u1', 'u1'), ('u1', 'u2'), ('u1', 'u3');"
            )
            incremental.match_incremental_subgraph(
                con,
                st,
                [{"unique_id": "u1", "candidate_links": []}],
                clusters_table="clusters",
                threshold_weight=0.0,
                persist=True,
                force_rescore=True,
            )
            fb_map = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
            assert _partition_sets(fb_map) == {frozenset({"u1"}), frozenset({"u2", "u3"})}

            # Rescoring u1 -> [v1] (dropping u1-u2) and u3 -> [u1] must not use stale existing_cl[u1]=c1 to create false bridges merging u2
            sqlutil.drop_rel(con, "clusters")
            sqlutil.drop_rel(con, "scored_pairs")
            con.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
                "INSERT INTO clusters VALUES ('c1', 'u1'), ('c1', 'u2'), ('c2', 'v1'), ('c3', 'u3'); "
                "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
                "INSERT INTO scored_pairs VALUES ('u1', 'u2', 5.0);"
            )
            res_move = incremental.match_incremental_subgraph(
                con,
                st,
                [_lnk("u1", ("v1", 5.0)), _lnk("u3", ("u1", 5.0))],
                clusters_table="clusters",
                threshold_weight=0.0,
                persist=True,
                force_rescore=True,
            )
            assert res_move["bridges_queued"] == []
            move_map = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
            assert _partition_sets(move_map) == {frozenset({"u2"}), frozenset({"u1", "u3", "v1"})}
        finally:
            con.close()


def test_map_components_and_incremental_avoid_same_and_cross_batch_cid_collisions(tmp_path: Path) -> None:
    """Verify I2: _map_components_to_cids and incremental matching prevent same-batch and untouched cross-batch cluster_id collisions."""
    comp_to_nodes = {"m1": ["x", "z"], "m3": ["a", "g"], "m2": ["b", "e"]}
    node_to_orig = {"x": "x", "z": "x", "a": "b", "g": "b", "b": "x", "e": "x"}
    mapped = incremental._map_components_to_cids(comp_to_nodes, node_to_orig, reserved_cids={"e"})
    assert len(set(mapped.values())) == 3
    assert "e" not in set(mapped.values())

    with ProjectStore(tmp_path / "i2_cross") as st:
        st.initialize_layout("I2Cross")
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
                "INSERT INTO clusters VALUES ('u1', 'u1'), ('u1', 'u2'), ('u2', 'z1'), ('u2', 'z2'); "
                "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
                "INSERT INTO scored_pairs VALUES ('u1', 'u2', 5.0), ('z1', 'z2', 5.0);"
            )
            incremental.match_incremental_subgraph(
                con,
                st,
                [{"unique_id": "u1", "candidate_links": []}],
                clusters_table="clusters",
                threshold_weight=0.0,
                persist=True,
                force_rescore=True,
            )
            cmap = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
            assert _partition_sets(cmap) == {frozenset({"u1"}), frozenset({"u2"}), frozenset({"z1", "z2"})}
        finally:
            con.close()


def test_link_only_sbl_preserves_touched_inter_cluster_edges_even_when_singletons(tmp_path: Path) -> None:
    """Verify I4: incremental 1:1 SBL drops orig_cid equality filter and intra_edges short-circuit so touched inter-cluster edges re-pair evicted nodes."""
    with ProjectStore(tmp_path / "i4_sbl") as st:
        st.initialize_layout("I4Sbl")
        st.write_config({**st.read_config(), "link_mode": "link_only", "sources": [{"name": "A"}, {"name": "B"}]})
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
                "INSERT INTO clusters VALUES ('c_ab', 'A:1'), ('c_ab', 'B:1'), ('B:2', 'B:2'); "
                "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
                "INSERT INTO scored_pairs VALUES ('A', '1', 'B', '1', 8.0), ('A', '1', 'B', '2', 6.0);"
            )
            batch = [
                {
                    "unique_id": "2",
                    "source_dataset": "A",
                    "candidate_links": [{"target_uid": "1", "target_source_dataset": "B", "match_weight": 10.0}],
                },
                {
                    "unique_id": "3",
                    "source_dataset": "A",
                    "candidate_links": [{"target_uid": "2", "target_source_dataset": "B", "match_weight": 4.0}],
                },
            ]
            incremental.match_incremental_subgraph(
                con,
                st,
                batch,
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=0.0,
                model_version="v1",
                persist=True,
            )
            cmap = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
            assert cmap["A:2"] == cmap["B:1"]
            assert cmap["A:1"] == cmap["B:2"]
            assert cmap["A:3"] not in {cmap["A:2"], cmap["A:1"]}
        finally:
            con.close()


def test_multi_chunk_in_job_new_cids_do_not_trigger_false_bridges(tmp_path: Path) -> None:
    """Verify I5a: in-job newly created CIDs across persist=False chunks merge cleanly without false bridges, while pre-existing cluster pairs still bridge."""
    with ProjectStore(tmp_path / "i5_chunks") as st:
        st.initialize_layout("I5Chunks")
        con = st.get_duckdb_cursor()
        try:
            write_parquet_atomic(
                st,
                "SELECT 'c1' AS cluster_id, 'p1' AS unique_id UNION ALL SELECT 'c2', 'p2'",
                st.cache_dir / "clusters_v1.parquet",
                con=con,
                mount_view_as="clusters",
            )
            r1 = incremental.match_incremental_subgraph(
                con,
                st,
                [_lnk("d1"), _lnk("d2"), _lnk("d_mid")],
                clusters_table="clusters",
                threshold_weight=0.0,
                model_version="v1",
                persist=False,
            )
            assert r1["bridges_queued"] == []
            r2 = incremental.match_incremental_subgraph(
                con,
                st,
                [_lnk("d3", ("d1", 6.0), ("d2", 6.0))],
                clusters_table="clusters",
                threshold_weight=0.0,
                model_version="v1",
                persist=False,
            )
            assert r2["bridges_queued"] == []
            r3 = incremental.match_incremental_subgraph(
                con,
                st,
                [_lnk("d4", ("d3", 6.0), ("p1", 6.0))],
                clusters_table="clusters",
                threshold_weight=0.0,
                model_version="v1",
                persist=False,
            )
            assert r3["bridges_queued"] == []
            r4 = incremental.match_incremental_subgraph(
                con,
                st,
                [_lnk("d5", ("p1", 6.0), ("d_mid", 6.0)), _lnk("d6", ("p2", 6.0), ("d_mid", 6.0))],
                clusters_table="clusters",
                threshold_weight=0.0,
                model_version="v1",
                persist=False,
            )
            assert len(r4["bridges_queued"]) == 2
            incremental.persist_incremental_results(
                con, st, [], r4["bridges_queued"], clusters_table="clusters", model_version="v1", total_records=7
            )
            assert not sqlutil.table_exists(con, "_fused_inc_new_cids")
            cmap = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
            assert cmap["d1"] == cmap["d2"] == cmap["d3"] == cmap["d4"] == cmap["p1"] == "c1"
            assert cmap["p2"] == "c2"
        finally:
            con.close()


def test_force_rescore_bridge_collision_cid_does_not_sweep_detached_peer() -> None:
    """Regression: collision-avoided bridge_pending cluster_id (n0__s1) must not merge detached peer (n3 in cluster n0)."""
    with ProjectStore(":memory:") as st:
        st.initialize_layout("cc_bridge_cid")
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
                "INSERT INTO clusters VALUES ('n0','n0'),('n0','n3'),('n1','n1'),('n2','n2'); "
                "CREATE OR REPLACE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
                "INSERT INTO scored_pairs VALUES ('n0','n3',5.0);"
            )
            res = incremental.match_incremental_subgraph(
                con,
                st,
                [_lnk("n0", ("n1", 5.0), ("n2", 5.0))],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=0.0,
                model_version="v1",
                persist=True,
                force_rescore=True,
            )
            assert res["assigned"] == [{"unique_id": "n0", "cluster_id": "n0__s1", "status": "bridge_pending"}]
            for item in outputs.list_bridge_items(store=st):
                outputs.resolve_bridge(bridge_id=item.id, req=BridgeResolveRequest(action="merge"), store=st)
            post = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
            assert post["n0"] == post["n1"] == post["n2"]
            assert post["n3"] != post["n0"]
        finally:
            con.close()


def test_execute_incremental_job_rollback_parquet_views_on_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify multi-chunk _execute_incremental_job restores Parquet-backed clusters + clusters_v0001 views and drops staging on cancel."""
    assert outputs_export_incremental.INCREMENTAL_BATCH_SIZE == 10_000
    monkeypatch.setattr(outputs_export_incremental, "INCREMENTAL_BATCH_SIZE", 4)
    with ProjectStore(tmp_path / "inc_rb_pq") as st:
        st.initialize_layout("IncRbPq")
        con = st.get_duckdb_cursor()
        write_parquet_atomic(
            st,
            "SELECT 'c1' AS cluster_id, 'p1' AS unique_id",
            st.cache_dir / "clusters_v0001.parquet",
            con=con,
            mount_view_as="clusters_v0001",
        )
        st.hydrate_views(con=con)
        con.execute(
            "CREATE TABLE src_delta AS SELECT ('d_' || i::VARCHAR) AS unique_id, md5(i::VARCHAR) AS name FROM range(7) t(i)"
        )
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

        monkeypatch.setattr(outputs_export, "match_incremental_subgraph", _match_then_cancel)
        with pytest.raises(JobCancelledException):
            outputs._execute_incremental_job(
                JobContext("j_rb_cancel", "incremental_match", {}, st, ev),
                st,
                IncrementalMatchRequest(source_name="delta", model_version="v0001"),
            )

        chk = st.get_duckdb_cursor()
        try:
            assert calls == 1
            assert chk.execute("SELECT cluster_id, unique_id FROM clusters").fetchall() == [("c1", "p1")]
            assert chk.execute("SELECT cluster_id, unique_id FROM clusters_v0001").fetchall() == [("c1", "p1")]
            assert all(not sqlutil.table_exists(chk, t) for t in _INC_STAGING_OBJS)
        finally:
            chk.close()


def test_execute_incremental_job_rollback_physical_table_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify multi-chunk _execute_incremental_job renames _fused_inc_base_tbl back to physical clusters table on chunk error."""
    assert outputs_export_incremental.INCREMENTAL_BATCH_SIZE == 10_000
    monkeypatch.setattr(outputs_export_incremental, "INCREMENTAL_BATCH_SIZE", 4)
    with ProjectStore(tmp_path / "inc_rb_tbl") as st_tbl:
        st_tbl.initialize_layout("IncRbTbl")
        con_t = st_tbl.get_duckdb_cursor()
        con_t.execute(
            "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c1', 'p1'); CREATE TABLE src_delta AS SELECT ('d_' || i::VARCHAR) AS unique_id FROM range(7) t(i)"
        )
        calls_t = 0
        orig_match_t = runner.match_incremental_subgraph

        def _match_then_boom(*args: Any, **kwargs: Any) -> dict[str, Any]:
            nonlocal calls_t
            calls_t += 1
            if calls_t == 2:
                raise RuntimeError("chunk 2 boom")
            return orig_match_t(*args, **kwargs)

        monkeypatch.setattr(outputs_export, "match_incremental_subgraph", _match_then_boom)
        with pytest.raises(RuntimeError, match="chunk 2 boom"):
            outputs._execute_incremental_job(
                JobContext("j_rb_err", "incremental_match", {}, st_tbl, threading.Event()),
                st_tbl,
                IncrementalMatchRequest(source_name="delta"),
            )

        chk_t = st_tbl.get_duckdb_cursor()
        try:
            assert calls_t == 2
            assert chk_t.execute("SELECT cluster_id, unique_id FROM clusters").fetchall() == [("c1", "p1")]
            assert all(not sqlutil.table_exists(chk_t, t) for t in _INC_STAGING_OBJS)
        finally:
            chk_t.close()


@hyp_settings(max_examples=capped_examples(50), deadline=None)
@given(
    n_nodes=st.integers(min_value=1, max_value=14),
    comp_assign=st.lists(st.integers(min_value=0, max_value=7), min_size=1, max_size=14),
    orig_cids=st.lists(st.integers(min_value=0, max_value=9), min_size=1, max_size=14),
    reserved_idxs=st.sets(st.integers(min_value=0, max_value=15), max_size=8),
)
def test_hypothesis_map_components_to_cids_bijection_and_disjoint_from_reserved(
    n_nodes: int, comp_assign: list[int], orig_cids: list[int], reserved_idxs: set[int]
) -> None:
    """Phase 2 Oracle: _map_components_to_cids is always a strict bijection disjoint from untouched reserved_cids."""
    k = min(n_nodes, len(comp_assign), len(orig_cids))
    nodes = [f"n{i}" for i in range(k)]
    comp_to_nodes: dict[str, list[str]] = {}
    node_to_orig: dict[str, str] = {}
    for i, node in enumerate(nodes):
        comp_to_nodes.setdefault(f"comp_{comp_assign[i]}", []).append(node)
        node_to_orig[node] = f"n{orig_cids[i]}"
    reserved = {f"n{i}" for i in reserved_idxs} | {f"n{i}__s1" for i in reserved_idxs if i % 2 == 0}
    res = incremental._map_components_to_cids(comp_to_nodes, node_to_orig, reserved_cids=reserved)
    assert set(res) == set(comp_to_nodes)
    assert len(set(res.values())) == len(comp_to_nodes)
    assert set(res.values()).isdisjoint(reserved)


def _norm_edge(u: str, v: str) -> tuple[str, str]:
    return (u, v) if u < v else (v, u)


def _seed_oracle_graph(con: duckdb.DuckDBPyConnection, nodes: set[str], edges: set[tuple[str, str]]) -> None:
    con.execute(
        "CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); CREATE OR REPLACE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE);"
    )
    cl_rows = [(min(comp), u) for comp in _bfs_connected_components(nodes, edges) for u in comp]
    con.executemany("INSERT INTO clusters VALUES (?, ?)", cl_rows)
    if edges:
        con.executemany("INSERT INTO scored_pairs VALUES (?, ?, ?)", [(u, v, 5.0) for u, v in sorted(edges)])


def _build_rescore_batch(
    nodes: set[str], edges: set[tuple[str, str]], raw_ops: list[tuple[int, list[int]]]
) -> list[dict[str, Any]]:
    existing_sorted = sorted(nodes)
    targets = list(dict.fromkeys(existing_sorted[idx % len(existing_sorted)] for idx, _ in raw_ops))
    target_set = set(targets)
    edges.difference_update({e for e in edges if e[0] in target_set or e[1] in target_set})
    batch_recs: list[dict[str, Any]] = []
    for idx, nbr_idxs in raw_ops:
        u = existing_sorted[idx % len(existing_sorted)]
        if u not in target_set:
            continue
        target_set.remove(u)
        nbrs = sorted(
            {
                existing_sorted[j % len(existing_sorted)]
                for j in nbr_idxs
                if existing_sorted[j % len(existing_sorted)] != u
            }
        )
        for v in nbrs:
            edges.add(_norm_edge(u, v))
        batch_recs.append(_lnk(u, *((v, 5.0) for v in nbrs)))
    return batch_recs


def _build_append_batch(
    nodes: set[str], edges: set[tuple[str, str]], raw_ops: list[tuple[int, list[int]]], next_id: int
) -> tuple[list[dict[str, Any]], list[tuple[str, str]], int]:
    existing_sorted = sorted(nodes)
    batch_uids = [f"n{next_id + k}" for k in range(len(raw_ops))]
    pool = existing_sorted + batch_uids
    nodes.update(batch_uids)
    batch_recs: list[dict[str, Any]] = []
    new_edges: list[tuple[str, str]] = []
    for u, (_, nbr_idxs) in zip(batch_uids, raw_ops, strict=True):
        nbrs = sorted({pool[j % len(pool)] for j in nbr_idxs if pool[j % len(pool)] != u})
        for v in nbrs:
            edges.add(_norm_edge(u, v))
            new_edges.append(_norm_edge(u, v))
        batch_recs.append(_lnk(u, *((v, 5.0) for v in nbrs)))
    return batch_recs, new_edges, next_id + len(raw_ops)


def _apply_oracle_batch(
    con: duckdb.DuckDBPyConnection,
    st: ProjectStore,
    nodes: set[str],
    edges: set[tuple[str, str]],
    is_rescore: bool,
    raw_ops: list[tuple[int, list[int]]],
    next_id: int,
) -> int:
    pre_map = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
    new_append_edges: list[tuple[str, str]] = []
    if is_rescore and nodes:
        batch_recs = _build_rescore_batch(nodes, edges, raw_ops)
    else:
        batch_recs, new_append_edges, next_id = _build_append_batch(nodes, edges, raw_ops, next_id)
    res = incremental.match_incremental_subgraph(
        con,
        st,
        batch_recs,
        clusters_table="clusters",
        existing_edges_table="scored_pairs",
        threshold_weight=0.0,
        model_version="v1",
        persist=True,
        force_rescore=is_rescore,
    )
    if not is_rescore and new_append_edges:
        con.executemany("INSERT INTO scored_pairs VALUES (?, ?, ?)", [(u, v, 5.0) for u, v in set(new_append_edges)])
    pre_merge_map = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
    for br in res["bridges_queued"]:
        valid_reps = [
            u
            for cid in br["candidate_cluster_ids"]
            if (u := next((k for k, c in pre_map.items() if c == cid and pre_merge_map.get(k) == cid), None))
            is not None
        ]
        assert len({pre_merge_map[u] for u in valid_reps}) == len(valid_reps)
    for item in outputs.list_bridge_items(store=st):
        outputs.resolve_bridge(bridge_id=item.id, req=BridgeResolveRequest(action="merge"), store=st)
    post_map = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
    assert _partition_sets(post_map) == _bfs_connected_components(nodes, edges)
    return next_id


@hyp_settings(max_examples=capped_examples(25), deadline=None)
@given(
    n_init=st.integers(min_value=3, max_value=7),
    init_edges_idx=st.lists(st.tuples(st.integers(0, 6), st.integers(0, 6)), max_size=8),
    batches=st.lists(
        st.tuples(
            st.booleans(),
            st.lists(st.tuples(st.integers(0, 10), st.lists(st.integers(0, 12), max_size=3)), min_size=1, max_size=3),
        ),
        min_size=1,
        max_size=3,
    ),
)
def test_hypothesis_differential_cc_incremental_oracle(
    n_init: int, init_edges_idx: list[tuple[int, int]], batches: list[tuple[bool, list[tuple[int, list[int]]]]]
) -> None:
    """Phase 2 Oracle: random graphs + 1..3 append/force_rescore batches match batch CC exactly after bridge merges, with zero false merges before."""
    nodes = {f"n{i}" for i in range(n_init)}
    edges = {_norm_edge(f"n{a % n_init}", f"n{b % n_init}") for a, b in init_edges_idx if (a % n_init) != (b % n_init)}
    with ProjectStore(":memory:") as st:
        st.initialize_layout("cc_oracle")
        con = st.get_duckdb_cursor()
        try:
            _seed_oracle_graph(con, nodes, edges)
            next_id = n_init
            for is_rescore, raw_ops in batches:
                next_id = _apply_oracle_batch(con, st, nodes, edges, is_rescore, raw_ops, next_id)
        finally:
            con.close()


@pytest.mark.parametrize("is_rescore", [True, False])
def test_bridge_candidates_refresh_on_sibling_subgraph_reassign(is_rescore: bool) -> None:
    """Regression: queued bridges refresh candidate cluster IDs when another batch record reassigns a target cluster in sg_ass."""
    nodes = {f"n{i}" for i in range(5)}
    edges: set[tuple[str, str]] = set()
    with ProjectStore(":memory:") as st:
        st.initialize_layout("bridge_refresh_reg")
        con = st.get_duckdb_cursor()
        try:
            _seed_oracle_graph(con, nodes, edges)
            if is_rescore:
                batch = [_lnk("n0", ("n1", 5.0), ("n3", 5.0)), _lnk("n2", ("n3", 5.0))]
                expected_sets = {frozenset({"n0", "n1", "n2", "n3"}), frozenset({"n4"})}
            else:
                batch = [_lnk("a_joiner", ("n3", 5.0)), _lnk("z_bridge", ("n1", 5.0), ("n3", 5.0))]
                expected_sets = {
                    frozenset({"a_joiner", "z_bridge", "n1", "n3"}),
                    frozenset({"n0"}),
                    frozenset({"n2"}),
                    frozenset({"n4"}),
                }
            res = incremental.match_incremental_subgraph(
                con,
                st,
                batch,
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=0.0,
                model_version="v1",
                persist=True,
                force_rescore=is_rescore,
            )
            cands = res["bridges_queued"][0]["candidate_cluster_ids"]
            assert len(cands) == 2
            if is_rescore:
                assert "n3" not in cands
                assert set(cands) == {"n1", "n2"}
            for item in outputs.list_bridge_items(store=st):
                outputs.resolve_bridge(bridge_id=item.id, req=BridgeResolveRequest(action="merge"), store=st)
            post_map = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
            assert _partition_sets(post_map) == expected_sets
        finally:
            con.close()


def _naive_single_source_sbl(nodes: list[str], raw_edges: list[tuple[str, str, float]]) -> set[frozenset[str]]:
    best_e: dict[tuple[str, str], float] = {}
    for u, v, w in raw_edges:
        if u == v:
            continue
        k = (u, v) if u < v else (v, u)
        best_e[k] = max(best_e.get(k, float("-inf")), w)
    rem = dict(best_e)
    matched: list[frozenset[str]] = []
    used: set[str] = set()
    while rem:
        adj: dict[str, list[tuple[float, str]]] = {}
        for (u, v), w in rem.items():
            adj.setdefault(u, []).append((-w, v))
            adj.setdefault(v, []).append((-w, u))
        top = {a: min(nbrs)[1] for a, nbrs in adj.items()}
        pairs = [(u, top[u]) for u in sorted(top) if top.get(top[u]) == u and u < top[u]]
        if not pairs:
            break
        for u, v in pairs:
            matched.append(frozenset({u, v}))
            used.update((u, v))
        rem = {k: w for k, w in rem.items() if k[0] not in used and k[1] not in used}
    return set(matched) | {frozenset({n}) for n in nodes if n not in used}


@hyp_settings(max_examples=capped_examples(30), deadline=None)
@given(
    n_nodes=st.integers(min_value=2, max_value=8),
    raw_edges=st.lists(st.tuples(st.integers(0, 7), st.integers(0, 7), st.integers(1, 20)), max_size=14),
    use_colon_uids=st.booleans(),
)
def test_hypothesis_sbl_single_source_mutual_best_oracle(
    n_nodes: int, raw_edges: list[tuple[int, int, int]], use_colon_uids: bool
) -> None:
    """Phase 2 Oracle + I5b: single-source dedupe_only SBL (including colon UIDs) matches naive greedy mutual-best matching exactly."""
    nodes = [f"ns{i % 3}:u{i}" if use_colon_uids else f"u{i}" for i in range(n_nodes)]
    edges = [
        (nodes[a % n_nodes], nodes[b % n_nodes], float(w)) for a, b, w in raw_edges if (a % n_nodes) != (b % n_nodes)
    ]
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE sbl_n (unique_id VARCHAR); CREATE TABLE sbl_e (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE);"
        )
        con.executemany("INSERT INTO sbl_n VALUES (?)", [(n,) for n in nodes])
        if edges:
            con.executemany("INSERT INTO sbl_e VALUES (?, ?, ?)", edges)
        splink_cluster.cluster_single_best_links_standalone(
            con, "sbl_n", "sbl_e", "sbl_out", ties_method="lowest_id", link_type="dedupe_only"
        )
        got = dict(con.execute("SELECT unique_id, cluster_id FROM sbl_out").fetchall())
        assert _partition_sets(got) == _naive_single_source_sbl(nodes, edges)
    finally:
        con.close()


def _assert_sbl_multisource_invariants(
    rows: list[tuple[str, str, str]],
    edges: list[tuple[tuple[str, str], tuple[str, str], float]],
    *,
    n_nodes: int,
    n_sources: int,
    ties_method: str,
) -> None:
    assert len(rows) == n_nodes
    by_cid: dict[str, list[tuple[str, str]]] = {}
    for s, u, c in rows:
        by_cid.setdefault(c, []).append((s.lower(), u))
    for members in by_cid.values():
        assert len({s for s, _ in members}) == len(members)
    cross_edges = {((u[0].lower(), u[1]), (v[0].lower(), v[1])) for u, v, _ in edges if u[0].lower() != v[0].lower()}
    cross_undir = cross_edges | {(v, u) for u, v in cross_edges}
    for members in by_cid.values():
        if len(members) > 1:
            assert all(any((m, o) in cross_undir for o in members if o != m) for m in members)
    if n_sources == 2 and ties_method == "lowest_id":
        singletons = {members[0] for members in by_cid.values() if len(members) == 1}
        assert not any(u in singletons and v in singletons for u, v in cross_edges)


@hyp_settings(max_examples=capped_examples(30), deadline=None)
@given(
    n_sources=st.integers(min_value=2, max_value=3),
    per_src=st.integers(min_value=2, max_value=4),
    raw_edges=st.lists(st.tuples(st.integers(0, 11), st.integers(0, 11), st.integers(1, 30)), max_size=18),
    ties_method=st.sampled_from(["lowest_id", "drop"]),
)
def test_hypothesis_sbl_multisource_invariants(
    n_sources: int, per_src: int, raw_edges: list[tuple[int, int, int]], ties_method: str
) -> None:
    """Phase 2 Oracle + I5b: 2/3-source SBL enforces <=1 node per source (case-insensitive), edge-backed clusters, and 2-source maximality."""
    src_labels = ["SrcA", "srcb", "SrcC"][:n_sources]
    nodes = [(src_labels[s], f"r{i}") for s in range(n_sources) for i in range(per_src)]
    edges = [(nodes[a % len(nodes)], nodes[b % len(nodes)], float(w)) for a, b, w in raw_edges]
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE ms_n (source_dataset VARCHAR, unique_id VARCHAR); CREATE TABLE ms_e (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE);"
        )
        con.executemany("INSERT INTO ms_n VALUES (?, ?)", nodes)
        if edges:
            con.executemany(
                "INSERT INTO ms_e VALUES (?, ?, ?, ?, ?)", [(u[0], u[1], v[0], v[1], w) for u, v, w in edges]
            )
        splink_cluster.cluster_single_best_links_standalone(con, "ms_n", "ms_e", "ms_out", ties_method=ties_method)
        rows = [
            (str(s), str(u), str(c))
            for s, u, c in con.execute("SELECT source_dataset, unique_id, cluster_id FROM ms_out").fetchall()
        ]
        _assert_sbl_multisource_invariants(
            rows, edges, n_nodes=len(nodes), n_sources=n_sources, ties_method=ties_method
        )
    finally:
        con.close()


def test_link_only_incremental_2source_passes_positive_threshold_excess_objective(tmp_path: Path) -> None:
    """Verify 2-source incremental link_only matching maximizes sum(w - tau) at positive tau rather than defaulting to tau=0."""

    # Arrange: 4-node path A:1 --5.1-- B:1 --9.0-- A:2 --5.1-- B:2.
    # At tau=5.0: {(A:2, B:1)} has excess 4.0 > 0.2 for {(A:1, B:1), (A:2, B:2)}.
    # At tau=0.0: {(A:1, B:1), (A:2, B:2)} has excess 10.2 > 9.0 for {(A:2, B:1)}.
    def _run_case(name: str, tau: float) -> set[frozenset[str]]:
        with ProjectStore(tmp_path / name) as st:
            st.initialize_layout(name)
            st.write_config({**st.read_config(), "link_mode": "link_only", "sources": [{"name": "A"}, {"name": "B"}]})
            con = st.get_duckdb_cursor()
            try:
                con.execute(
                    "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
                    "INSERT INTO clusters VALUES ('A:1', 'A:1'), ('A:1', 'B:1'), ('B:2', 'B:2'); "
                    "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
                    "INSERT INTO scored_pairs VALUES ('A', '1', 'B', '1', 5.1);"
                )
                incremental.match_incremental_subgraph(
                    con,
                    st,
                    [
                        {
                            "unique_id": "2",
                            "source_dataset": "A",
                            "candidate_links": [
                                {"target_uid": "1", "target_source_dataset": "B", "match_weight": 9.0},
                                {"target_uid": "2", "target_source_dataset": "B", "match_weight": 5.1},
                            ],
                        }
                    ],
                    clusters_table="clusters",
                    existing_edges_table="scored_pairs",
                    threshold_weight=tau,
                    model_version="v1",
                    persist=True,
                )
                cmap = {str(u): str(c) for u, c in con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall()}
                return _partition_sets(cmap)
            finally:
                con.close()

    # Act
    parts_tau_5 = _run_case("sbl_tau5", 5.0)
    parts_tau_0 = _run_case("sbl_tau0", 0.0)

    # Assert
    assert parts_tau_5 == {frozenset({"A:2", "B:1"}), frozenset({"A:1"}), frozenset({"B:2"})}
    assert parts_tau_0 == {frozenset({"A:1", "B:1"}), frozenset({"A:2", "B:2"})}


def test_link_only_incremental_enforces_non_holdout_mlcl_and_quarantines_holdout(tmp_path: Path) -> None:
    """Verify incremental SBL enforces non-holdout Cannot-Link/Must-Link labels while quarantining holdout labels (X1)."""
    # Arrange: scored_pairs has (A:1, B:1, 9.0) and (A:1, B:2, 6.0), plus holdout CL on (A:2, B:1).
    # Non-holdout CL on (A:1, B:1) must block re-pairing it; holdout CL on (A:2, B:1) must NOT block (A:2, B:1).
    with ProjectStore(tmp_path / "inc_cl_ho") as st_cl:
        st_cl.initialize_layout("IncClHo")
        st_cl.write_config({**st_cl.read_config(), "link_mode": "link_only", "sources": [{"name": "A"}, {"name": "B"}]})
        with st_cl.get_sqlite_session() as s:
            ls_al = LabelSet(name="al", kind="active_learning")
            ls_ho = LabelSet(name="ho", kind="holdout")
            s.add_all([ls_al, ls_ho])
            s.flush()
            s.add_all(
                [
                    Label(
                        label_set_id=ls_al.id,
                        src_l="A",
                        uid_l="1",
                        src_r="B",
                        uid_r="1",
                        clerical_match_score=0.0,
                        reviewer="tester",
                        queue_source="active_learning",
                    ),
                    Label(
                        label_set_id=ls_ho.id,
                        src_l="A",
                        uid_l="2",
                        src_r="B",
                        uid_r="1",
                        clerical_match_score=0.0,
                        reviewer="tester",
                        queue_source="holdout",
                    ),
                ]
            )
            s.commit()
        con = st_cl.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
                "INSERT INTO clusters VALUES ('A:1', 'A:1'), ('A:1', 'B:2'), ('B:1', 'B:1'); "
                "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
                "INSERT INTO scored_pairs VALUES ('A', '1', 'B', '1', 9.0), ('A', '1', 'B', '2', 6.0);"
            )
            incremental.match_incremental_subgraph(
                con,
                st_cl,
                [
                    {
                        "unique_id": "2",
                        "source_dataset": "A",
                        "candidate_links": [
                            {"target_uid": "1", "target_source_dataset": "B", "match_weight": 5.5},
                            {"target_uid": "2", "target_source_dataset": "B", "match_weight": 5.5},
                        ],
                    }
                ],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=5.0,
                model_version="v1",
                persist=True,
            )
            parts_cl = _partition_sets(
                {str(u): str(c) for u, c in con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall()}
            )
        finally:
            con.close()

    # Non-holdout ML keeps unblocked {A:1, B:1} intact even when competing incoming A:2 scores 9.0 against B:1.
    with ProjectStore(tmp_path / "inc_ml") as st_ml:
        st_ml.initialize_layout("IncMl")
        st_ml.write_config({**st_ml.read_config(), "link_mode": "link_only", "sources": [{"name": "A"}, {"name": "B"}]})
        with st_ml.get_sqlite_session() as s:
            ls_al = LabelSet(name="al", kind="active_learning")
            s.add(ls_al)
            s.flush()
            s.add(
                Label(
                    label_set_id=ls_al.id,
                    src_l="A",
                    uid_l="1",
                    src_r="B",
                    uid_r="1",
                    clerical_match_score=1.0,
                    reviewer="tester",
                    queue_source="active_learning",
                )
            )
            s.commit()
        con = st_ml.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('A:1', 'A:1'), ('A:1', 'B:1'); CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE);"
            )
            incremental.match_incremental_subgraph(
                con,
                st_ml,
                [
                    {
                        "unique_id": "2",
                        "source_dataset": "A",
                        "candidate_links": [{"target_uid": "1", "target_source_dataset": "B", "match_weight": 9.0}],
                    }
                ],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=5.0,
                model_version="v1",
                persist=True,
            )
            parts_ml = _partition_sets(
                {str(u): str(c) for u, c in con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall()}
            )
        finally:
            con.close()

    # Assert
    assert parts_cl == {frozenset({"A:1", "B:2"}), frozenset({"A:2", "B:1"})}
    assert parts_ml == {frozenset({"A:1", "B:1"}), frozenset({"A:2"})}


def test_link_only_incremental_missing_scored_pairs_preserves_incumbent_when_overlay_exists(tmp_path: Path) -> None:
    """Verify missing scored_pairs still synthesizes fallback weights for untouched 1:1 clusters when _fused_inc_edges_overlay exists."""
    # Arrange: existing {A:1, B:1} and {A:2, B:2} without scored_pairs; pre-populated overlay simulates Splink scoring for A:3.
    with ProjectStore(tmp_path / "inc_overlay_fb") as st:
        st.initialize_layout("IncOverlayFb")
        st.write_config({**st.read_config(), "link_mode": "link_only", "sources": [{"name": "A"}, {"name": "B"}]})
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
                "INSERT INTO clusters VALUES ('A:1', 'A:1'), ('A:1', 'B:1'), ('A:2', 'A:2'), ('A:2', 'B:2'); "
                "CREATE TEMP TABLE _fused_inc_edges_overlay (source_dataset_l VARCHAR, unique_id_l VARCHAR, qual_uid_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, qual_uid_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
                "INSERT INTO _fused_inc_edges_overlay VALUES ('A', '3', 'A:3', 'B', '1', 'B:1', 9.0, 0.99), ('A', '3', 'A:3', 'B', '2', 'B:2', 5.1, 0.95);"
            )
            # Act: A:3 links to B:1 (9.0) and B:2 (5.1) at tau=5.0; {A:2, B:2} fallback (5.0 + 1e-6) must stay paired while A:3 wins B:1
            incremental.match_incremental_subgraph(
                con,
                st,
                [
                    {
                        "unique_id": "3",
                        "source_dataset": "A",
                        "candidate_links": [
                            {"target_uid": "1", "target_source_dataset": "B", "match_weight": 9.0},
                            {"target_uid": "2", "target_source_dataset": "B", "match_weight": 5.1},
                        ],
                    }
                ],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=5.0,
                model_version="v1",
                persist=True,
            )
            parts = _partition_sets(
                {str(u): str(c) for u, c in con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall()}
            )
        finally:
            con.close()

    # Assert: A:3 claims B:1, A:1 becomes singleton, and untouched incumbent {A:2, B:2} stays paired (not split into singletons)
    assert parts == {frozenset({"A:3", "B:1"}), frozenset({"A:1"}), frozenset({"A:2", "B:2"})}


def test_incremental_inmem_rollback_overlay_cols_case_uids_stale_batch_and_nonactive_mv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify P3-A6-01, P6-A6-01, P6-A6-02, P8-A6-01, P11-A6-01, PA2-A6-01, and PA4-A6-02 in cluster/incremental*.py."""
    # 1) P3-A6-01: in-memory persist_incremental_results rolls back clusters table via backup.inmem_cl_snap on error
    with ProjectStore(":memory:", in_memory=True) as st_mem:
        st_mem.initialize_layout("InMemRollback")
        con_m = st_mem.get_duckdb_cursor()
        try:
            con_m.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c1', 'u1');"
            )

            def _boom_bridges(*_a: Any, **_kw: Any) -> list[str]:
                raise RuntimeError("bridge_db_fail")

            with monkeypatch.context() as mp:
                mp.setattr(incremental, "_persist_bridge_resolutions", _boom_bridges)
                with pytest.raises(RuntimeError, match="bridge_db_fail"):
                    incremental.persist_incremental_results(
                        con_m,
                        st_mem,
                        [{"unique_id": "u2", "cluster_id": "c1", "source_dataset": "default"}],
                        [{"uid": "u3", "candidate_cluster_ids": ["c1", "c2"]}],
                        clusters_table="clusters",
                        job_id="j_mem_fail",
                    )
            assert con_m.execute("SELECT cluster_id, unique_id FROM clusters ORDER BY unique_id").fetchall() == [
                ("c1", "u1")
            ]
        finally:
            con_m.close()

    # 2) P6-A6-01 + P6-A6-02: _stage_incremental_edges_overlay preserves UID-body case and _edge_overlay_col_expr keeps non-ID *_l/*_r NULL
    with ProjectStore(tmp_path / "inc_cols_case") as st_cc:
        st_cc.initialize_layout("IncColsCase")
        st_cc.write_config({**st_cc.read_config(), "link_mode": "dedupe_only", "sources": [{"name": "a"}]})
        con_c = st_cc.get_duckdb_cursor()
        try:
            con_c.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
                "INSERT INTO clusters VALUES ('cA', 'A1'), ('ca', 'a1'), ('c2', 'B2'); "
                "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, first_name_l VARCHAR, first_name_r VARCHAR, tf_name_l DOUBLE, match_weight DOUBLE);"
            )
            recs_case = [
                {"unique_id": "A1", "candidate_links": [{"target_uid": "B2", "match_weight": 5.0}]},
                {"unique_id": "a1", "candidate_links": [{"target_uid": "B2", "match_weight": 6.0}]},
            ]
            res_cc = incremental.match_incremental_subgraph(
                con_c,
                st_cc,
                recs_case,
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=0.0,
                persist=False,
                force_rescore=True,
            )
            incremental.persist_incremental_results(
                con_c,
                st_cc,
                res_cc["assigned"],
                res_cc["bridges_queued"],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
            )
            rows_sp = con_c.execute(
                "SELECT unique_id_l, unique_id_r, first_name_l, first_name_r, tf_name_l, match_weight FROM scored_pairs ORDER BY match_weight"
            ).fetchall()
            assert len(rows_sp) == 2
            assert {frozenset((r[0], r[1])) for r in rows_sp} == {frozenset(("A1", "B2")), frozenset(("a1", "B2"))}
            assert all(r[2] is None and r[3] is None and r[4] is None for r in rows_sp)
        finally:
            con_c.close()


def test_incremental_stale_batch_skip_hub_upsert_and_nonactive_mv_parquet(tmp_path: Path) -> None:
    """Verify P8-A6-01, P11-A6-01, PA2-A6-01, and PA4-A6-02."""
    import pyarrow as pa

    from fused_engine.storage.models import ModelVersion

    # 3) P8-A6-01 + PA2-A6-01: rescored batch records do NOT match stale pre-update rows of other records in the same batch; hub _upsert_edge_link O(1) max-weight
    edges_hub: dict[str, list[dict[str, Any]]] = {}
    edge_idx: dict[str, dict[str, dict[str, Any]]] = {}
    for w in (1.5, 4.5, 2.5):
        incremental._upsert_edge_link(
            edges_hub, "CRM:1", "ERP:9", w, {"crm": "CRM", "erp": "ERP"}, is_ms=True, keep_max=True, edge_idx=edge_idx
        )
    assert len(edges_hub["CRM:1"]) == 1
    assert edges_hub["CRM:1"][0]["match_weight"] == 4.5

    class _FakeSDF:
        physical_name = "_fake_between_sdf"

    with duckdb.connect(":memory:") as con_b:
        con_b.execute(
            "CREATE TABLE _fake_between_sdf (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); INSERT INTO _fake_between_sdf VALUES ('1', '2', 9.5, 0.999), ('1', '3', 6.0, 0.98);"
        )
        eb: dict[str, list[dict[str, Any]]] = {}
        ov: list[tuple[str, str, str, str, str, str, float, float]] = []
        q_to_raw = {"1": "1", "2": "2"}
        incremental._record_scored_sdf_edges(
            con_b,
            _FakeSDF(),
            uid_col="unique_id",
            is_ms=False,
            src_canon_map={},
            q_to_raw=q_to_raw,
            edges_by_uid=eb,
            within=False,
            persisted_rows=ov,
            default_src="a",
        )
        assert "2" not in eb
        assert [e["target_uid"] for e in eb.get("1", [])] == ["3"]

    # 4) P11-A6-01 + PA4-A6-02: non-active model_version persists incremental_edges.parquet into scored/v1 without returning early or crashing on .parquet dir
    with ProjectStore(tmp_path / "inc_nonactive_mv") as st_mv:
        st_mv.initialize_layout("IncNonActiveMV")
        st_mv.write_config(
            {
                **st_mv.read_config(),
                "link_mode": "dedupe_only",
                "active_blocking_hash": "bh_mv",
                "active_model_version": "v2",
                "sources": [{"name": "a"}],
            }
        )
        with st_mv.get_sqlite_session() as s:
            s.add_all(
                [
                    ModelVersion(
                        version="v1",
                        kind="em",
                        blocking_hash="bh_mv",
                        applied=False,
                        threshold_weight=0.0,
                        settings_json={},
                    ),
                    ModelVersion(
                        version="v2",
                        kind="em",
                        blocking_hash="bh_mv",
                        applied=True,
                        threshold_weight=0.0,
                        settings_json={},
                    ),
                ]
            )
            s.commit()
        v1_dir = st_mv.pairs_dir / "bh_mv" / "scored" / "v1"
        v1_dir.mkdir(parents=True, exist_ok=True)
        (v1_dir / "folder_trap.parquet").mkdir()
        v1_pq = v1_dir / "part_0.parquet"
        pq.write_table(pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [5.0]}), v1_pq)
        con_mv = st_mv.get_duckdb_cursor()
        try:
            st_mv.write_parquet_atomic(
                "SELECT 'c1' AS cluster_id, '1' AS unique_id UNION ALL SELECT 'c1', '2'",
                st_mv.cache_dir / "clusters_v1.parquet",
                con=con_mv,
                mount_view_as="clusters_v1",
            )
            con_mv.execute(f"CREATE OR REPLACE VIEW scored_v1 AS SELECT * FROM read_parquet('{v1_pq.as_posix()}')")
            res_mv = incremental.match_incremental_subgraph(
                con_mv,
                st_mv,
                [{"unique_id": "3", "candidate_links": [{"target_uid": "1", "match_weight": 7.0}]}],
                clusters_table="clusters_v1",
                existing_edges_table="scored_v1",
                threshold_weight=0.0,
                model_version="v1",
                persist=False,
            )
            incremental.persist_incremental_results(
                con_mv,
                st_mv,
                res_mv["assigned"],
                res_mv["bridges_queued"],
                clusters_table="clusters_v1",
                existing_edges_table="scored_v1",
                model_version="v1",
            )
            incremental._stage_incremental_edges_overlay(
                con_mv, [("a", "3", "3", "a", "1", "1", 7.0, 0.99)], is_ms=False, src_canon_map={}
            )
            incremental.persist_incremental_results(
                con_mv,
                st_mv,
                [],
                [],
                clusters_table="clusters_v1",
                existing_edges_table="scored_v1",
                model_version="v1",
            )
            assert (v1_dir / "incremental_edges.parquet").is_file()
            assert not (st_mv.pairs_dir / "bh_mv" / "scored" / "v2" / "incremental_edges.parquet").exists()
        finally:
            con_mv.close()


def test_incremental_persist_inmem_edges_existing_inc_merge_and_bridge_weights(tmp_path: Path) -> None:
    """Cover _persist_inmem_scored_edges, had_inc merge in _write_merged_inc_edges_file, empty overlay cleanup, and bridge weight serialization."""
    import pyarrow.parquet as pq

    # 1) In-memory _persist_inmem_scored_edges creates scored_v0001 and VIEW scored_pairs + serializes bridge match_weights
    with ProjectStore(":memory:", in_memory=True) as st_m:
        st_m.initialize_layout("InMemEdges")
        con_m = st_m.get_duckdb_cursor()
        try:
            con_m.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c1', 'u1'), ('c2', 'u2');"
            )
            incremental._stage_incremental_edges_overlay(
                con_m, [("default", "u3", "u3", "default", "u1", "u1", 5.5, 0.97)], is_ms=False, src_canon_map={}
            )
            incremental.persist_incremental_results(
                con_m,
                st_m,
                [{"unique_id": "u3", "cluster_id": "c1", "source_dataset": "default"}],
                [
                    {
                        "uid": "u4",
                        "src": "default",
                        "candidate_cluster_ids": ["c1", "c2", {"id": "c3", "weight": 1.2}],
                        "match_weights": {"c1": 6.12345},
                    }
                ],
                clusters_table="clusters",
                model_version="v1",
            )
            assert con_m.execute("SELECT COUNT(*) FROM scored_v1").fetchone() == (1,)
            assert con_m.execute("SELECT COUNT(*) FROM scored_pairs").fetchone() == (1,)

            # Empty overlay table early cleanup path
            con_m.execute(
                "CREATE TEMP TABLE _fused_inc_edges_overlay (source_dataset_l VARCHAR, unique_id_l VARCHAR, qual_uid_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, qual_uid_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE)"
            )
            incremental.persist_incremental_results(con_m, st_m, [], [], clusters_table="clusters", model_version="v1")
        finally:
            con_m.close()

    # 2) Disk had_inc=True merge in _write_merged_inc_edges_file (with no sibling part_0.parquet + rescored + overlay)
    with ProjectStore(tmp_path / "inc_had_inc") as st_d:
        st_d.initialize_layout("HadInc")
        st_d.write_config(
            {
                **st_d.read_config(),
                "active_blocking_hash": "bh_hi",
                "active_model_version": "v1",
                "sources": [{"name": "a"}],
            }
        )
        con_d = st_d.get_duckdb_cursor()
        try:
            con_d.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c1', '1');"
            )
            incremental._stage_incremental_edges_overlay(
                con_d,
                [("a", "1", "1", "a", "2", "2", 4.0, 0.94), ("a", "2", "2", "a", "3", "3", 5.0, 0.96)],
                is_ms=False,
                src_canon_map={},
            )
            incremental.persist_incremental_results(con_d, st_d, [], [], clusters_table="clusters", model_version="v1")

            inc_pq = st_d.pairs_dir / "bh_hi" / "scored" / "v1" / "incremental_edges.parquet"
            assert inc_pq.is_file()
            incremental._stage_rescored_uids(con_d, [("1", "1")], {}, is_ms=False)
            incremental._stage_incremental_edges_overlay(
                con_d, [("a", "1", "1", "a", "4", "4", 8.0, 0.99)], is_ms=False, src_canon_map={}
            )
            incremental.persist_incremental_results(con_d, st_d, [], [], clusters_table="clusters", model_version="v1")
            assert pq.read_metadata(inc_pq).num_rows == 2
        finally:
            con_d.close()


def test_f123_incremental_cc_loads_real_intra_cluster_edges_for_cannot_link(tmp_path: Path) -> None:
    """Verify F-123: non-rescored touched CC clusters load real intra-cluster edges so cannot_link(B,C) splits chain A-B-C."""
    from fused_engine.storage.models import Label, LabelSet

    with ProjectStore(tmp_path / "inc_f123") as st:
        st.initialize_layout("IncF123")
        st.write_config({**st.read_config(), "link_mode": "dedupe_only", "sources": [{"name": "s"}]})
        with st.get_sqlite_session() as sess:
            ls = LabelSet(name="al", kind="active_learning")
            sess.add(ls)
            sess.flush()
            sess.add(
                Label(
                    label_set_id=ls.id,
                    src_l="s",
                    uid_l="B",
                    src_r="s",
                    uid_r="C",
                    clerical_match_score=0.0,
                    reviewer="tester",
                    queue_source="active_learning",
                )
            )
            sess.commit()
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
                "INSERT INTO clusters VALUES ('c1', 'A'), ('c1', 'B'), ('c1', 'C'); "
                "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
                "INSERT INTO scored_pairs VALUES ('A', 'B', 6.0), ('B', 'C', 6.0);"
            )
            incremental.match_incremental_subgraph(
                con,
                st,
                [_lnk("D", ("A", 7.0))],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=0.0,
                model_version="v1",
                persist=True,
            )
            parts = _partition_sets(
                {str(u): str(c) for u, c in con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall()}
            )
        finally:
            con.close()

    assert parts == {frozenset({"A", "B", "D"}), frozenset({"C"})}


def test_f121_incremental_correlation_retains_subthreshold_negative_edges(tmp_path: Path) -> None:
    """Verify F-121: incremental correlation clustering retains sub-threshold negative edges (explicit and Splink-scored)."""
    from fused_engine.storage.models import ModelVersion

    with ProjectStore(tmp_path / "inc_f121_explicit") as st:
        st.initialize_layout("IncF121Explicit")
        st.write_config(
            {
                **st.read_config(),
                "link_mode": "dedupe_only",
                "clustering_method": "correlation_clustering",
                "sources": [{"name": "s"}],
            }
        )
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
                "INSERT INTO clusters VALUES ('c1', 'A'), ('c1', 'B'); "
                "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
                "INSERT INTO scored_pairs VALUES ('A', 'B', 3.0);"
            )
            incremental.match_incremental_subgraph(
                con,
                st,
                [_lnk("X", ("A", 4.0), ("B", -12.0))],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=0.0,
                model_version="v1",
                persist=True,
                method="correlation_clustering",
            )
            cmap = {str(u): str(c) for u, c in con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall()}
        finally:
            con.close()
    assert cmap["X"] != cmap["B"]

    # Splink-scored path: predict_between must not drop sub-threshold negative edges when correlation_clustering is active
    with ProjectStore(tmp_path / "inc_f121_splink") as st_s:
        st_s.initialize_layout("IncF121Splink")
        st_s.write_config(
            {
                **st_s.read_config(),
                "link_mode": "dedupe_only",
                "clustering_method": "correlation_clustering",
                "sources": [{"name": "s", "unique_id_col": "unique_id"}],
            }
        )
        settings = {
            "link_type": "dedupe_only",
            "unique_id_column_name": "unique_id",
            "probability_two_random_records_match": 0.1,
            "blocking_rules_to_generate_predictions": ["l.grp = r.grp"],
            "comparisons": [
                {
                    "output_column_name": "name",
                    "comparison_levels": [
                        {
                            "sql_condition": '"name_l" IS NULL OR "name_r" IS NULL',
                            "label_for_charts": "Null",
                            "is_null_level": True,
                        },
                        {
                            "sql_condition": '"name_l" = "name_r"',
                            "label_for_charts": "Exact",
                            "m_probability": 0.95,
                            "u_probability": 0.05,
                        },
                        {
                            "sql_condition": "ELSE",
                            "label_for_charts": "Else",
                            "m_probability": 0.05,
                            "u_probability": 0.95,
                        },
                    ],
                }
            ],
        }
        with st_s.get_sqlite_session() as sess:
            sess.add(
                ModelVersion(
                    version="v0001",
                    kind="em",
                    blocking_hash="0" * 16,
                    applied=True,
                    threshold_weight=0.0,
                    settings_json=settings,
                    metrics_json={"cluster_metrics": {"method": "correlation_clustering"}},
                )
            )
            sess.commit()
        con_s = st_s.get_duckdb_cursor()
        try:
            con_s.execute(
                "CREATE TABLE src_s (unique_id VARCHAR, grp VARCHAR, name VARCHAR); "
                "INSERT INTO src_s VALUES ('1', 'g1', 'alice'), ('2', 'g1', 'bob'); "
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
                "INSERT INTO clusters VALUES ('c1', '1'), ('c1', '2'); "
                "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
                "INSERT INTO scored_pairs VALUES ('1', '2', 2.0, 0.8);"
            )
            incremental.match_incremental_subgraph(
                con_s,
                st_s,
                [{"unique_id": "3", "grp": "g1", "name": "alice"}],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=0.0,
                model_version="v0001",
                persist=True,
            )
            weights = {
                (str(u), str(v)): float(w)
                for u, v, w in con_s.execute(
                    "SELECT LEAST(unique_id_l, unique_id_r), GREATEST(unique_id_l, unique_id_r), match_weight FROM scored_pairs"
                ).fetchall()
            }
            cmap_s = {str(u): str(c) for u, c in con_s.execute("SELECT unique_id, cluster_id FROM clusters").fetchall()}
        finally:
            con_s.close()
    assert ("2", "3") in weights
    assert weights[("2", "3")] < 0.0
    assert cmap_s["3"] != cmap_s["2"]


def test_f122_incremental_method_dispatch_decoupled_from_link_only(tmp_path: Path) -> None:
    """Verify F-122: incremental clustering dispatches by resolved method (SBL/CC/Correlation) independently of link_type."""
    from fused_engine.storage.models import ModelVersion

    # 1) Single-source dedupe_only with colon UIDs + ModelVersion method=single_best_links (method=None): SBL must match org:1 <-> org:2
    with ProjectStore(tmp_path / "inc_f122_dedupe_sbl") as st_ds:
        st_ds.initialize_layout("IncF122DedupeSbl")
        st_ds.write_config({**st_ds.read_config(), "link_mode": "dedupe_only", "sources": [{"name": "org_src"}]})
        with st_ds.get_sqlite_session() as sess:
            sess.add(
                ModelVersion(
                    version="v0001",
                    kind="em",
                    blocking_hash="0" * 16,
                    applied=True,
                    threshold_weight=0.0,
                    settings_json={},
                    metrics_json={"cluster_metrics": {"method": "single_best_links"}},
                )
            )
            sess.commit()
        con = st_ds.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
                "INSERT INTO clusters VALUES ('org:1', 'org:1'), ('org:1', 'org:2'); "
                "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
                "INSERT INTO scored_pairs VALUES ('org:1', 'org:2', 5.0);"
            )
            incremental.match_incremental_subgraph(
                con,
                st_ds,
                [_lnk("org:3", ("org:2", 9.0))],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=0.0,
                model_version="v0001",
                persist=True,
            )
            parts_ds = _partition_sets(
                {str(u): str(c) for u, c in con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall()}
            )
        finally:
            con.close()
    assert parts_ds == {frozenset({"org:2", "org:3"}), frozenset({"org:1"})}

    # 2) Multi-source link_and_dedupe + method=single_best_links enforces cross-source 1:1 matching & exact bipartite MWBM (PR43-108)
    with ProjectStore(tmp_path / "inc_f122_lad_sbl") as st_ls:
        st_ls.initialize_layout("IncF122LadSbl")
        st_ls.write_config(
            {**st_ls.read_config(), "link_mode": "link_and_dedupe", "sources": [{"name": "A"}, {"name": "B"}]}
        )
        with st_ls.get_sqlite_session() as sess:
            sess.add(
                ModelVersion(
                    version="v0001",
                    kind="em",
                    blocking_hash="0" * 16,
                    applied=True,
                    threshold_weight=0.0,
                    settings_json={},
                    metrics_json={"cluster_metrics": {"method": "single_best_links"}},
                )
            )
            sess.commit()
        con = st_ls.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
                "INSERT INTO clusters VALUES ('A:1', 'A:1'), ('A:1', 'B:1'); "
                "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
                "INSERT INTO scored_pairs VALUES ('A', '1', 'B', '1', 5.0);"
            )
            incremental.match_incremental_subgraph(
                con,
                st_ls,
                [
                    {
                        "unique_id": "2",
                        "source_dataset": "A",
                        "candidate_links": [
                            {"target_uid": "1", "target_source_dataset": "A", "match_weight": 9.0},
                            {"target_uid": "1", "target_source_dataset": "B", "match_weight": 4.0},
                        ],
                    },
                    {
                        "unique_id": "2",
                        "source_dataset": "B",
                        "candidate_links": [{"target_uid": "1", "target_source_dataset": "A", "match_weight": 4.0}],
                    },
                ],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=0.0,
                model_version="v0001",
                persist=True,
            )
            parts_ls = _partition_sets(
                {str(u): str(c) for u, c in con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall()}
            )
        finally:
            con.close()
    # Cross-source exact 2-source MWBM picks {(A:1,B:2)=4.0, (A:2,B:1)=4.0} (sum=8.0 > greedy 5.0) and rejects same-source (A:1,A:2)=9.0.
    assert parts_ls == {frozenset({"A:1", "B:2"}), frozenset({"A:2", "B:1"})}

    # 3) link_only + ModelVersion method=connected_components (method=None): transitive A:1-B:1-A:2 must merge via CC instead of SBL
    with ProjectStore(tmp_path / "inc_f122_lo_cc") as st_lc:
        st_lc.initialize_layout("IncF122LoCc")
        st_lc.write_config({**st_lc.read_config(), "link_mode": "link_only", "sources": [{"name": "A"}, {"name": "B"}]})
        with st_lc.get_sqlite_session() as sess:
            sess.add(
                ModelVersion(
                    version="v0001",
                    kind="em",
                    blocking_hash="0" * 16,
                    applied=True,
                    threshold_weight=0.0,
                    settings_json={"link_type": "link_only"},
                    metrics_json={"cluster_metrics": {"method": "connected_components"}},
                )
            )
            sess.commit()
        con = st_lc.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
                "INSERT INTO clusters VALUES ('c1', 'A:1'), ('c1', 'B:1'); "
                "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
                "INSERT INTO scored_pairs VALUES ('A', '1', 'B', '1', 6.0);"
            )
            incremental.match_incremental_subgraph(
                con,
                st_lc,
                [
                    {
                        "unique_id": "2",
                        "source_dataset": "A",
                        "candidate_links": [{"target_uid": "1", "target_source_dataset": "B", "match_weight": 8.0}],
                    }
                ],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=0.0,
                model_version="v0001",
                persist=True,
            )
            parts_lc = _partition_sets(
                {str(u): str(c) for u, c in con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall()}
            )
        finally:
            con.close()
    assert parts_lc == {frozenset({"A:1", "B:1", "A:2"})}


def test_f005_f125_f083_incremental_model_version_bigint_widen_and_blocking_hash(tmp_path: Path) -> None:
    """Verify F-005 nonexistent model_version rejection, F-125 BIGINT physical edge widening, and F-083 blocking-hash isolation."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from fused_engine.storage.models import ModelVersion

    # F-005 + F-125: nonexistent explicit model_version never falls back; physical BIGINT scored_pairs widens cleanly to VARCHAR
    with ProjectStore(tmp_path / "inc_f005_f125") as st:
        st.initialize_layout("IncF005F125")
        st.write_config(
            {
                **st.read_config(),
                "link_mode": "dedupe_only",
                "active_blocking_hash": "bh_new",
                "sources": [{"name": "s"}],
            }
        )
        with st.get_sqlite_session() as sess:
            sess.add(
                ModelVersion(
                    version="v0001",
                    kind="em",
                    blocking_hash="bh_new",
                    applied=True,
                    threshold_weight=0.0,
                    settings_json={"comparisons": [{"output_column_name": "name"}]},
                )
            )
            sess.commit()
        assert incremental._load_incremental_model_settings(st, st.read_config(), "v9999") is None
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id BIGINT); INSERT INTO clusters VALUES ('c1', 1); "
                "CREATE TABLE scored_pairs (unique_id_l BIGINT, unique_id_r BIGINT, match_weight DOUBLE, match_probability DOUBLE); "
                "INSERT INTO scored_pairs VALUES (1, 2, 5.0, 0.96);"
            )
            with pytest.raises(ValueError, match="v9999"):
                incremental.match_incremental_subgraph(
                    con,
                    st,
                    [_lnk("inc_s_1", ("1", 6.0))],
                    clusters_table="clusters",
                    existing_edges_table="scored_pairs",
                    model_version="v9999",
                )

            # F-125: persist non-integer string ID 'inc_s_1' into physical BIGINT scored_pairs without ConversionException
            incremental._stage_incremental_edges_overlay(
                con, [("s", "inc_s_1", "inc_s_1", "s", "1", "1", 6.5, 0.98)], is_ms=False, src_canon_map={}
            )
            incremental.persist_incremental_results(
                con,
                st,
                [{"unique_id": "inc_s_1", "cluster_id": "c1"}],
                [],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                model_version="v0001",
            )
            edge_ids = {
                (str(a), str(b)) for a, b in con.execute("SELECT unique_id_l, unique_id_r FROM scored_pairs").fetchall()
            }
            assert ("inc_s_1", "1") in edge_ids
            assert ("1", "2") in edge_ids
        finally:
            con.close()

    # F-083: incremental edge persistence writes strictly under active_blocking_hash and never touches older blocking hashes
    with ProjectStore(tmp_path / "inc_f083") as st_h:
        st_h.initialize_layout("IncF083")
        old_dir = st_h.pairs_dir / "bh_old" / "scored" / "v0001"
        old_dir.mkdir(parents=True, exist_ok=True)
        old_pq = old_dir / "part_0.parquet"
        pq.write_table(pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [5.0]}), old_pq)
        st_h.write_config(
            {
                **st_h.read_config(),
                "active_blocking_hash": "bh_new",
                "active_model_version": "v0001",
                "sources": [{"name": "s"}],
            }
        )
        con_h = st_h.get_duckdb_cursor()
        try:
            con_h.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c1', '1');"
            )
            incremental._stage_incremental_edges_overlay(
                con_h, [("s", "3", "3", "s", "1", "1", 7.0, 0.99)], is_ms=False, src_canon_map={}
            )
            incremental.persist_incremental_results(
                con_h,
                st_h,
                [],
                [],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                model_version="v0001",
            )
        finally:
            con_h.close()
        assert not (old_dir / "incremental_edges.parquet").exists()
        assert (st_h.pairs_dir / "bh_new" / "scored" / "v0001" / "incremental_edges.parquet").is_file()


def test_incremental_unbacked_candidate_link_member_not_detached_on_second_touch(tmp_path: Path) -> None:
    """Members joined via explicit candidate_links (no scored_pairs row) must stay attached on subsequent touches."""
    with ProjectStore(tmp_path / "inc_unbacked_reattach") as st:
        st.initialize_layout("IncUnbacked")
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
                "INSERT INTO clusters VALUES ('1', '1'), ('1', '3'); "
                "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
                "INSERT INTO scored_pairs VALUES ('1', '3', -0.5, 0.41);"
            )
            r1 = incremental.match_incremental_subgraph(
                con,
                st,
                [_lnk("inc_j_1", ("1", 4.0))],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=-1.0,
            )
            assert r1["assigned"][0]["status"] == "joined"
            r2 = incremental.match_incremental_subgraph(
                con,
                st,
                [_lnk("inc_j_2", ("1", 4.0))],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=-1.0,
            )
            assert r2["assigned"][0]["status"] == "joined"
            by_uid = {str(u): str(c) for c, u in con.execute("SELECT cluster_id, unique_id FROM clusters").fetchall()}
            assert len({by_uid["1"], by_uid["3"], by_uid["inc_j_1"], by_uid["inc_j_2"]}) == 1
        finally:
            con.close()


def test_link_only_bridge_refresh_does_not_leak_same_source_clusters(tmp_path: Path) -> None:
    """Verify _refresh_bridges_after_rescore preserves is_link_only=True so same-source clusters never enter bridge candidates."""
    with ProjectStore(tmp_path / "inc_link_only_br") as st:
        st.initialize_layout("IncLinkOnlyBridge")
        st.write_config({**st.read_config(), "link_mode": "link_only"})
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, source_dataset VARCHAR, unique_id VARCHAR); "
                "INSERT INTO clusters VALUES "
                "('c0_same_src', 'crm', 'crm_0'), "
                "('c1', 'erp', 'erp_1'), "
                "('c2', 'erp', 'erp_2'), "
                "('c_sib', 'erp', 'erp_sib'); "
                "CREATE TABLE scored_pairs ("
                "source_dataset_l VARCHAR, unique_id_l VARCHAR, "
                "source_dataset_r VARCHAR, unique_id_r VARCHAR, "
                "match_weight DOUBLE, match_probability DOUBLE);"
            )
            res = incremental.match_incremental_subgraph(
                con,
                st,
                [
                    {
                        "unique_id": "crm_br",
                        "source_dataset": "crm",
                        "candidate_links": [
                            {"target_uid": "crm_0", "target_source_dataset": "crm", "match_weight": 9.0},
                            {"target_uid": "erp_1", "target_source_dataset": "erp", "match_weight": 5.0},
                            {"target_uid": "erp_2", "target_source_dataset": "erp", "match_weight": 5.0},
                        ],
                    },
                    {
                        "unique_id": "crm_sib",
                        "source_dataset": "crm",
                        "candidate_links": [
                            {"target_uid": "erp_sib", "target_source_dataset": "erp", "match_weight": 6.0}
                        ],
                    },
                ],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=1.0,
                method="connected_components",
            )
            assert len(res["bridges_queued"]) == 1
            br = res["bridges_queued"][0]
            assert "c0_same_src" not in br["candidate_cluster_ids"]
            assert set(br["candidate_cluster_ids"]) == {"c1", "c2"}
            assert br["cluster_id_a"] in {"c1", "c2"}
            assert br["cluster_id_b"] in {"c1", "c2"}
            assert br["cluster_id_a"] != br["cluster_id_b"]
        finally:
            con.close()


def test_prop_cid_mapping_zero_churn_on_root_node_split_out() -> None:
    """Property (Hypothesis): splitting out the eponymous root node retains old_cid on the large surviving cluster (zero churn)."""
    from hypothesis import given, settings
    from hypothesis import strategies as st

    @given(n_total=st.integers(min_value=3, max_value=50))
    @settings(max_examples=capped_examples(30), deadline=None)
    def _check(n_total: int) -> None:
        members = [f"r{i:03d}" for i in range(n_total)]
        root = members[0]
        rest = members[1:]
        node_to_orig = dict.fromkeys(members, root)
        mapped = incremental._map_components_to_cids({"comp_big": rest, "comp_solo": [root]}, node_to_orig)
        assert mapped["comp_big"] == root
        assert mapped["comp_solo"] != root
        assert len(set(mapped.values())) == 2

    _check()


def test_prop_incremental_correlation_clustering_differential_oracle_and_cfg_forwarding() -> None:
    """Property (Hypothesis): incremental correlation_clustering matches batch Leiden on touched subgraphs and forwards resolution/n_iterations."""
    from hypothesis import given, settings
    from hypothesis import strategies as st

    from fused_engine.cluster.correlation import cluster_correlation_leiden

    @st.composite
    def _inc_corr_case(draw: st.DrawFn) -> tuple[list[tuple[str, str, float]], list[tuple[str, float]], float]:
        # 4 base nodes b0..b3 + 1 incoming node x0; avoid bridge_pending by keeping base in 1 connected cluster
        base_edges = [
            ("b0", "b1", draw(st.floats(2.0, 8.0, allow_nan=False, allow_infinity=False))),
            ("b1", "b2", draw(st.floats(2.0, 8.0, allow_nan=False, allow_infinity=False))),
            ("b0", "b2", draw(st.floats(2.0, 8.0, allow_nan=False, allow_infinity=False))),
            ("b2", "b3", draw(st.floats(-4.0, 6.0, allow_nan=False, allow_infinity=False))),
        ]
        # Incoming node x0 connects to b0 (above threshold) plus optional edges to b1..b3 (including negative repulsion)
        inc_links = [
            ("b0", draw(st.floats(1.0, 8.0, allow_nan=False, allow_infinity=False))),
            ("b1", draw(st.floats(-6.0, 6.0, allow_nan=False, allow_infinity=False))),
            ("b2", draw(st.floats(-6.0, 6.0, allow_nan=False, allow_infinity=False))),
        ]
        res = draw(st.sampled_from([0.05, 0.25, 1.0]))
        return base_edges, inc_links, res

    @given(case=_inc_corr_case())
    @settings(max_examples=capped_examples(20), deadline=None)
    def _check(case: tuple[list[tuple[str, str, float]], list[tuple[str, float]], float]) -> None:
        base_edges, inc_links, resolution = case
        with ProjectStore(":memory:") as st_obj:
            st_obj.initialize_layout("IncCorrOracle")
            st_obj.write_config(
                {
                    **st_obj.read_config(),
                    "clustering_method": "correlation_clustering",
                    "correlation_resolution": resolution,
                    "correlation_n_iterations": 2,
                    "seed": 42,
                }
            )
            con = st_obj.get_duckdb_cursor()
            try:
                con.execute(
                    "CREATE TABLE base_n (unique_id VARCHAR); INSERT INTO base_n VALUES ('b0'),('b1'),('b2'),('b3')"
                )
                con.execute("CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE)")
                con.executemany("INSERT INTO scored_pairs VALUES (?, ?, ?)", base_edges)
                cluster_correlation_leiden(
                    con,
                    "base_n",
                    "scored_pairs",
                    output_table="clusters",
                    threshold_match_weight=0.0,
                    resolution=resolution,
                    n_iterations=2,
                    seed=42,
                )
                base_cid = {
                    str(u): str(c) for c, u in con.execute("SELECT cluster_id, unique_id FROM clusters").fetchall()
                }
                touched_cids = {base_cid[t] for t, w in inc_links if w >= 0.0}
                touched_base = {u for u, c in base_cid.items() if c in touched_cids}
                touched_set = touched_base | {"x0"}

                # Build batch oracle over the induced subgraph of touched clusters + x0
                con.execute("CREATE TABLE sub_n (unique_id VARCHAR)")
                con.executemany("INSERT INTO sub_n VALUES (?)", [(u,) for u in sorted(touched_set)])
                sub_edges = [(u, v, w) for u, v, w in base_edges if u in touched_base and v in touched_base] + [
                    ("x0", t, w) for t, w in inc_links if t in touched_base
                ]
                con.execute("CREATE TABLE sub_e (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE)")
                con.executemany("INSERT INTO sub_e VALUES (?, ?, ?)", sub_edges)
                cluster_correlation_leiden(
                    con,
                    "sub_n",
                    "sub_e",
                    output_table="batch_clusters",
                    threshold_match_weight=0.0,
                    resolution=resolution,
                    n_iterations=2,
                    seed=42,
                )
                batch_part = _partition_sets(
                    {
                        str(u): str(c)
                        for c, u in con.execute("SELECT cluster_id, unique_id FROM batch_clusters").fetchall()
                    }
                )

                # Run incremental on x0 (if x0 bridges >=2 existing clusters, it's queued as bridge_pending, which is valid)
                res_inc = incremental.match_incremental_subgraph(
                    con,
                    st_obj,
                    [
                        {
                            "unique_id": "x0",
                            "candidate_links": [{"target_uid": t, "match_weight": w} for t, w in inc_links],
                        }
                    ],
                    clusters_table="clusters",
                    existing_edges_table="scored_pairs",
                    threshold_weight=0.0,
                    method="correlation_clustering",
                )
                if not res_inc["bridges_queued"]:
                    inc_cid = {
                        str(u): str(c) for c, u in con.execute("SELECT cluster_id, unique_id FROM clusters").fetchall()
                    }
                    inc_part = _partition_sets({u: c for u, c in inc_cid.items() if u in touched_set})
                    assert inc_part == batch_part
                    untouched_base = set(base_cid) - touched_base
                    touched_new_cids = {inc_cid[u] for u in touched_set}
                    assert {u: inc_cid[u] for u in untouched_base} == {u: base_cid[u] for u in untouched_base}
                    assert all(inc_cid[u] not in touched_new_cids for u in untouched_base)
            finally:
                con.close()

    _check()


def test_pr43_76_incremental_tf_includes_novel_incoming_values(tmp_path: Path) -> None:
    """PR43-76: _create_inc_tf_temp_table includes novel incoming values from new_view in TF adjustment."""
    from fused_engine.storage.models import ModelVersion

    with ProjectStore(tmp_path / "inc_tf_novel") as st:
        st.initialize_layout("IncTfNovel")
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE src_people (unique_id VARCHAR, first_name VARCHAR); "
                "INSERT INTO src_people VALUES ('p1', 'Alice'), ('p2', 'Bob'); "
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
                "INSERT INTO clusters VALUES ('c1', 'p1'), ('c2', 'p2');"
            )
            tf_settings = {
                "link_type": "dedupe_only",
                "unique_id_column_name": "unique_id",
                "probability_two_random_records_match": 0.05,
                "comparisons": [
                    {
                        "output_column_name": "first_name",
                        "comparison_levels": [
                            {
                                "sql_condition": '"first_name_l" IS NULL OR "first_name_r" IS NULL',
                                "label_for_charts": "Null",
                                "is_null_level": True,
                            },
                            {
                                "sql_condition": '"first_name_l" = "first_name_r"',
                                "label_for_charts": "Exact",
                                "m_probability": 0.95,
                                "u_probability": 0.01,
                                "tf_adjustment_column": "first_name",
                                "tf_adjustment_weight": 1.0,
                            },
                            {
                                "sql_condition": "ELSE",
                                "label_for_charts": "Else",
                                "m_probability": 0.05,
                                "u_probability": 0.99,
                            },
                        ],
                    }
                ],
                "blocking_rules_to_generate_predictions": [{"blocking_rule": 'l."first_name" = r."first_name"'}],
            }
            with st.uow() as sess:
                sess.add(
                    ModelVersion(
                        version="v0001", kind="em", applied=True, threshold_weight=0.0, settings_json=tf_settings
                    )
                )
            incremental.match_incremental_subgraph(
                con,
                st,
                [{"unique_id": "d1", "first_name": "Zara"}, {"unique_id": "d2", "first_name": "Zara"}],
                clusters_table="clusters",
                threshold_weight=0.0,
                model_version="v0001",
                persist=False,
            )
            tf_vals = dict(con.execute("SELECT first_name, tf_first_name FROM _fused_inc_tf_first_name").fetchall())
            assert "Zara" in tf_vals
            assert tf_vals["Zara"] == pytest.approx(0.5)
        finally:
            con.close()


def test_pr43_89_extreme_negative_match_weight_no_overflow() -> None:
    """PR43-89: match_weight <= -1024.0 never raises OverflowError in edge_index scoring helpers."""
    from fused_engine.cluster.incremental_scoring import edge_index as ei_mod

    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TEMP TABLE _sdf_ext (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE)")
        con.execute("INSERT INTO _sdf_ext VALUES ('u1', 'u2', -2000.0), ('u3', 'u4', 2000.0)")
        fake_sdf = type("_Sdf", (), {"physical_name": "_sdf_ext"})()
        persisted: list[tuple[str, str, str, str, str, str, float, float]] = []
        edges_by_uid: dict[str, list[dict[str, Any]]] = {}
        ei_mod._record_scored_sdf_edges(
            con,
            fake_sdf,
            uid_col="unique_id",
            is_ms=False,
            src_canon_map={},
            q_to_raw={"u2": "u2", "u4": "u4"},
            edges_by_uid=edges_by_uid,
            within=False,
            persisted_rows=persisted,
        )
        probs = {r[1]: r[7] for r in persisted}
        assert probs["u1"] == 0.0
        assert probs["u3"] == 1.0

        explicit_rows: list[tuple[str, str, str, str, str, str, float, float]] = []
        ei_mod._collect_explicit_rescored_links(
            [{"unique_id": "u5", "candidate_links": [{"target_uid": "u6", "match_weight": -5000.0}]}],
            (),
            {},
            {},
            is_ms=False,
            scored_rows_out=explicit_rows,
            rescored_uids_out=[],
        )
        assert len(explicit_rows) == 1
        assert explicit_rows[0][7] == 0.0
    finally:
        con.close()


def test_pr43_140_prior_only_incremental_predict_colliding_bare_uids() -> None:
    """PR43-140: _run_prior_only_incremental_predict avoids ghost/Cartesian pairs on bare colliding UIDs across sources."""
    from fused_engine.cluster.incremental_scoring import prior_and_settings as ps_mod
    from fused_engine.splink_layer.predict import create_splink_linker

    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TEMP TABLE ex_a AS SELECT '1' AS unique_id, 'src_a' AS source_dataset, 'Alice' AS name")
        con.execute("CREATE TEMP TABLE ex_b AS SELECT '1' AS unique_id, 'src_b' AS source_dataset, 'Bob' AS name")
        con.execute("CREATE TEMP TABLE new_d AS SELECT '9' AS unique_id, 'delta' AS source_dataset, 'Alice' AS name")
        settings_d = {
            "link_type": "link_and_dedupe",
            "unique_id_column_name": "unique_id",
            "probability_two_random_records_match": 0.5,
            "comparisons": [],
            "blocking_rules_to_generate_predictions": [{"blocking_rule": 'l."name" = r."name"'}],
        }
        linker = create_splink_linker(con, {"ex_a": "ex_a", "ex_b": "ex_b"}, settings_d, validate_settings=False)
        ex_sdfs = list(linker._input_tables_dict.values())
        new_sdf = linker._db_api.register(
            con.table("new_d"), table_name="__splink__new_p140", dataset_display_name="delta"
        )
        _, between_sdf = ps_mod._run_prior_only_incremental_predict(linker, ex_sdfs, new_sdf, 1, None)
        assert between_sdf is not None
        rows = con.execute(
            f'SELECT unique_id_l, source_dataset_l, unique_id_r, source_dataset_r FROM "{between_sdf.physical_name}"'
        ).fetchall()
        assert rows == [("1", "src_a", "9", "delta")]
    finally:
        con.close()


def test_pr43_79_and_139_nonfinite_and_none_match_weights_guarded(tmp_path: Path) -> None:
    """PR43-79 & PR43-139: None/NaN/±inf/bool match_weight never raise TypeError, falsely merge, or hijack finite edges."""
    from fused_engine.cluster.incremental import partition as part_mod
    from fused_engine.cluster.incremental_subgraph import edges as sg_edges_mod

    bad_links: list[dict[str, Any]] = [
        {"target_uid": "u1", "match_weight": None},
        {"target_uid": "u2", "match_weight": float("nan")},
        {"target_uid": "u3", "match_weight": float("inf")},
        {"target_uid": "u4", "match_weight": float("-inf")},
        {"target_uid": "u5", "match_weight": True},
        {"target_uid": "u6", "match_weight": 50.0},
    ]
    qual = part_mod._qualifying_record_links(
        "u0", bad_links, {}, is_ms=False, is_link_only=False, threshold_weight=100.0
    )
    assert qual == []
    sub = part_mod._subthreshold_record_links(
        [{"unique_id": "u0", "candidate_links": bad_links}],
        {},
        (),
        {},
        {},
        is_ms=False,
        is_link_only=False,
        threshold_weight=100.0,
        bridge_uids=frozenset(),
    )
    assert [lnk["target_uid"] for lnk in sub["u0"]] == ["u6"]
    br = part_mod._build_bridge_item(
        "u0", {"unique_id": "u0"}, [{"target_uid": "u1", "match_weight": None}], ["c1", "c2"], {}, "v0001"
    )
    assert br["bridge_weight"] == 0.0

    # NaN first must NOT hijack finite 50.0 edge in _collect_real_intra_cluster_edges
    collected = sg_edges_mod._collect_real_intra_cluster_edges(
        {"a": [{"target_uid": "b", "match_weight": float("nan")}, {"target_uid": "b", "match_weight": 50.0}]},
        {"a": "a", "b": "b"},
        {"a": "c1", "b": "c1"},
        {},
        is_ms=False,
        threshold_weight=0.0,
    )
    assert collected == [("a", "b", 50.0)]

    # E2E incremental with NaN/+inf/None links at tau=100 must keep new record as singleton
    with ProjectStore(tmp_path / "inc_nan_guard") as st:
        st.initialize_layout("IncNanGuard")
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c1', 'u1');"
            )
            res = incremental.match_incremental_subgraph(
                con,
                st,
                [
                    {
                        "unique_id": "u_new",
                        "candidate_links": [
                            {"target_uid": "u1", "match_weight": float("nan")},
                            {"target_uid": "u1", "match_weight": float("inf")},
                            {"target_uid": "u1", "match_weight": None},
                        ],
                    }
                ],
                clusters_table="clusters",
                threshold_weight=100.0,
                persist=True,
            )
            assert res["assigned"] == [{"unique_id": "u_new", "cluster_id": "u_new", "status": "singleton"}]
        finally:
            con.close()


def test_pr43_90_hungarian_filters_claimed_reserved_cids() -> None:
    """PR43-90: _apply_hungarian_pass filters claimed/reserved CIDs before Hungarian so free CIDs are not orphaned."""
    from fused_engine.cluster.incremental_subgraph import cid_mapping as cm_mod

    comp_items = [("comp1", ["a", "b", "c"])]
    old_clusters = {"c_reserved": {"a", "b", "c"}, "c_free": {"a", "b"}}
    comp_to_cid: dict[str, str] = {}
    claimed = {"c_reserved"}
    cm_mod._apply_hungarian_pass(comp_items, old_clusters, comp_to_cid, claimed)
    assert comp_to_cid == {"comp1": "c_free"}
    assert "c_free" in claimed


def test_pr43_107_early_mlcl_prevents_false_bridges_and_preserves_untouched_ml(tmp_path: Path) -> None:
    """PR43-107: Early ML/CL loading drops CL edges before bridge detection and pulls untouched-cluster ML targets."""
    from fused_engine.storage.models import Label, LabelSet, ModelVersion

    with ProjectStore(tmp_path / "inc_early_mlcl") as st:
        st.initialize_layout("IncEarlyMlCl")
        with st.uow() as sess:
            sess.add(ModelVersion(version="v0001", kind="em", applied=True, threshold_weight=0.0, metrics_json={}))
            sess.add(LabelSet(id="ls1", name="clerical", kind="clerical"))
            sess.flush()
            # CL(r_cl, b1) should prevent false bridge between c1 and c2; ML(r_ml, u_untouched) should merge despite 0 links
            sess.add(
                Label(
                    label_set_id="ls1",
                    uid_l="r_cl",
                    src_l="default",
                    uid_r="b1",
                    src_r="default",
                    clerical_match_score=0.0,
                    reviewer="t",
                    model_version="v0001",
                    queue_source="manual",
                )
            )
            sess.add(
                Label(
                    label_set_id="ls1",
                    uid_l="r_ml",
                    src_l="default",
                    uid_r="u_untouched",
                    src_r="default",
                    clerical_match_score=1.0,
                    reviewer="t",
                    model_version="v0001",
                    queue_source="manual",
                )
            )
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
                "INSERT INTO clusters VALUES ('c1', 'a1'), ('c2', 'b1'), ('c3', 'u_untouched'); "
                "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE);"
            )
            res = incremental.match_incremental_subgraph(
                con,
                st,
                [
                    {
                        "unique_id": "r_cl",
                        "candidate_links": [
                            {"target_uid": "a1", "match_weight": 5.0},
                            {"target_uid": "b1", "match_weight": 5.0},
                        ],
                    },
                    {"unique_id": "r_ml", "candidate_links": [{"target_uid": "u_untouched", "match_weight": -5.0}]},
                ],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=0.0,
                model_version="v0001",
                persist=True,
            )
            assert res["bridges_queued"] == []
            cmap = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
            assert cmap["r_cl"] == cmap["a1"]
            assert cmap["r_cl"] != cmap["b1"]
            assert cmap["r_ml"] == cmap["u_untouched"]
        finally:
            con.close()


def test_pr43_51_incremental_cc_two_hop_cl_and_hub_free_unbacked(tmp_path: Path) -> None:
    """PR43-51: Incremental CC enforces 2-hop CL(a, c) splits and avoids synthetic star hub shattering on unbacked clusters."""
    from fused_engine.storage.models import Label, LabelSet, ModelVersion

    # (a) 2-hop path a - b (w=10) - c (w=2) with CL(a, c) must separate a and c, keeping stronger edge (a, b) together
    with ProjectStore(tmp_path / "inc_cc_2hop") as st:
        st.initialize_layout("IncCc2Hop")
        with st.uow() as sess:
            sess.add(ModelVersion(version="v0001", kind="em", applied=True, threshold_weight=0.0, metrics_json={}))
            sess.add(LabelSet(id="ls_cl", name="cl", kind="clerical"))
            sess.flush()
            sess.add(
                Label(
                    label_set_id="ls_cl",
                    uid_l="a",
                    src_l="default",
                    uid_r="c",
                    src_r="default",
                    clerical_match_score=0.0,
                    reviewer="t",
                    model_version="v0001",
                    queue_source="manual",
                )
            )
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
                "INSERT INTO clusters VALUES ('c1', 'a'), ('c1', 'b'); "
                "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
                "INSERT INTO scored_pairs VALUES ('a', 'b', 10.0);"
            )
            incremental.match_incremental_subgraph(
                con,
                st,
                [{"unique_id": "c", "candidate_links": [{"target_uid": "b", "match_weight": 2.0}]}],
                clusters_table="clusters",
                existing_edges_table="scored_pairs",
                threshold_weight=0.0,
                model_version="v0001",
                method="connected_components",
                persist=True,
            )
            cmap = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
            assert cmap["a"] != cmap["c"]
            assert cmap["a"] == cmap["b"]
        finally:
            con.close()

    # (b) Unbacked cluster {a, b, c} (no scored_pairs) with CL(a, b) and CL(a, c) must keep {b, c} together (not star-shatter)
    with ProjectStore(tmp_path / "inc_unbacked_cl") as st2:
        st2.initialize_layout("IncUnbackedCl")
        with st2.uow() as sess:
            sess.add(ModelVersion(version="v0001", kind="em", applied=True, threshold_weight=0.0, metrics_json={}))
            sess.add(LabelSet(id="ls_cl2", name="cl2", kind="clerical"))
            sess.flush()
            sess.add(
                Label(
                    label_set_id="ls_cl2",
                    uid_l="a",
                    src_l="default",
                    uid_r="b",
                    src_r="default",
                    clerical_match_score=0.0,
                    reviewer="t",
                    model_version="v0001",
                    queue_source="manual",
                )
            )
            sess.add(
                Label(
                    label_set_id="ls_cl2",
                    uid_l="a",
                    src_l="default",
                    uid_r="c",
                    src_r="default",
                    clerical_match_score=0.0,
                    reviewer="t",
                    model_version="v0001",
                    queue_source="manual",
                )
            )
        con2 = st2.get_duckdb_cursor()
        try:
            con2.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c1', 'a'), ('c1', 'b'), ('c1', 'c');"
            )
            incremental.match_incremental_subgraph(
                con2,
                st2,
                [{"unique_id": "d", "candidate_links": [{"target_uid": "b", "match_weight": 5.0}]}],
                clusters_table="clusters",
                existing_edges_table="missing_scored_pairs",
                threshold_weight=0.0,
                model_version="v0001",
                method="connected_components",
                persist=True,
            )
            cmap2 = dict(con2.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
            assert cmap2["a"] != cmap2["b"]
            assert cmap2["a"] != cmap2["c"]
            assert cmap2["b"] == cmap2["c"] == cmap2["d"]
        finally:
            con2.close()


def test_pr43_136_unbacked_cluster_members_retained_with_existing_scored_pairs(tmp_path: Path) -> None:
    """PR43-136: Unbacked cluster members are NOT detached into singletons when scored_pairs exists without rows for them."""
    for method in ("correlation_clustering", "single_best_links"):
        with ProjectStore(tmp_path / f"inc_unbacked_{method}") as st:
            st.initialize_layout(f"IncUnbacked_{method}")
            con = st.get_duckdb_cursor()
            try:
                con.execute(
                    "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
                    "INSERT INTO clusters VALUES ('c1', 'u1'), ('c1', 'u2'); "
                    "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE);"
                )
                incremental.match_incremental_subgraph(
                    con,
                    st,
                    [{"unique_id": "u3", "candidate_links": [{"target_uid": "u1", "match_weight": 5.0}]}],
                    clusters_table="clusters",
                    existing_edges_table="scored_pairs",
                    threshold_weight=0.0,
                    method=method,
                    persist=True,
                )
                cmap = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
                if method == "correlation_clustering":
                    assert cmap["u1"] == cmap["u2"] == cmap["u3"]
                else:
                    # SBL 1:1 pairs u1 with u3 (5.0 > fallback 1e-6), while a fresh untouched pair keeps u1-u2 intact when u3 has lower weight
                    assert len(set(cmap.values())) == 2
            finally:
                con.close()


def test_pr43_137_edge_persist_exact_int_type_roundtrip_and_leading_zeros(tmp_path: Path) -> None:
    """PR43-137: Edge persistence checks exact target SQL integer bounds (INT32/UINTEGER/SMALLINT) & leading-zero round-trip ('007')."""
    from fused_engine.cluster.incremental_persist import edges as pe_mod
    from fused_engine.cluster.incremental_persist import staging as st_mod

    # 1) Physical tables with INTEGER (>2^31-1), UINTEGER (-1), and BIGINT ('007') widen to VARCHAR cleanly (zero NULLs, exact strings)
    con = duckdb.connect(":memory:")
    try:
        for tbl, sql_t, bad_l, bad_r in (
            ("sp_int32", "INTEGER", "3000000000", "42"),
            ("sp_uint", "UINTEGER", "-1", "42"),
            ("sp_lead0", "BIGINT", "007", "42"),
        ):
            con.execute(
                f"CREATE TABLE {tbl} (unique_id_l {sql_t}, unique_id_r {sql_t}, match_weight DOUBLE, match_probability DOUBLE)"
            )
            con.execute(f"INSERT INTO {tbl} VALUES (1, 2, 5.0, 0.97)")
            st_mod._stage_incremental_edges_overlay(
                con, [("d", bad_l, bad_l, "d", bad_r, bad_r, 4.0, 0.94)], is_ms=False
            )
            pe_mod._append_edges_to_physical_table(con, tbl, {}, is_ms=False, has_overlay=True, has_rescored=False)
            rows = con.execute(f"SELECT unique_id_l, unique_id_r FROM {tbl} ORDER BY match_weight ASC").fetchall()
            assert rows[0] == (bad_l, bad_r)
            assert all(r[0] is not None and r[1] is not None for r in rows)
            sqlutil.drop_rel(con, "_fused_inc_edges_overlay")

        # 2) Valid BIGINT UIDs preserve BIGINT physical type (F-125 non-regression)
        con.execute(
            "CREATE TABLE sp_big_ok (unique_id_l BIGINT, unique_id_r BIGINT, match_weight DOUBLE, match_probability DOUBLE)"
        )
        st_mod._stage_incremental_edges_overlay(con, [("d", "100", "100", "d", "200", "200", 4.0, 0.94)], is_ms=False)
        pe_mod._append_edges_to_physical_table(con, "sp_big_ok", {}, is_ms=False, has_overlay=True, has_rescored=False)
        col_types = {str(r[0]): str(r[1]) for r in con.execute("DESCRIBE sp_big_ok").fetchall()}
        assert col_types["unique_id_l"] == "BIGINT"
        sqlutil.drop_rel(con, "_fused_inc_edges_overlay")
    finally:
        con.close()

    # 3) Parquet persistence with INTEGER sibling widens to VARCHAR on '3000000000' and '007' (zero NULLs)
    with ProjectStore(tmp_path / "inc_pq_int32") as st:
        st.initialize_layout("IncPqInt32")
        con_p = st.get_duckdb_cursor()
        try:
            sdir = st.pairs_dir / "0123456789abcdef" / "scored" / "v0001"
            sdir.mkdir(parents=True, exist_ok=True)
            sib = sdir / "part_0.parquet"
            con_p.execute(
                f"COPY (SELECT 1::INTEGER AS unique_id_l, 2::INTEGER AS unique_id_r, 5.0::DOUBLE AS match_weight, 0.97::DOUBLE AS match_probability) TO '{sib.as_posix()}' (FORMAT PARQUET)"
            )
            st_mod._stage_incremental_edges_overlay(
                con_p, [("d", "3000000000", "3000000000", "d", "007", "007", 4.0, 0.94)], is_ms=False
            )
            pe_mod._write_incremental_edges_parquet(
                con_p,
                st,
                "v0001",
                {"active_blocking_hash": "0123456789abcdef"},
                {},
                is_ms=False,
                update_active=True,
                has_overlay=True,
                has_rescored=False,
            )
            inc_rows = con_p.execute(
                f"SELECT unique_id_l, unique_id_r FROM read_parquet('{(sdir / 'incremental_edges.parquet').as_posix()}')"
            ).fetchall()
            assert inc_rows == [("3000000000", "007")]
        finally:
            con_p.close()


def test_f030_incremental_three_source_sbl_enforces_cannot_link(tmp_path: Path) -> None:
    """F-030: Incremental 3+-source single_best_links must enforce transitive human Cannot-Link constraints."""
    from fused_engine.storage.models import Label, LabelSet, ModelVersion

    with ProjectStore(tmp_path / "f030_inc_sbl") as st:
        st.initialize_layout("F030IncSBL")
        with st.uow() as s:
            s.add(
                ModelVersion(
                    version="v1",
                    kind="em",
                    applied=True,
                    threshold_weight=0.0,
                    settings_json={},
                    metrics_json={"cluster_metrics": {"method": "single_best_links"}},
                )
            )
            s.add(LabelSet(id="ls_f030_inc", name="human", kind="human"))
            s.flush()
            s.add(
                Label(
                    id="cl_inc_ac",
                    label_set_id="ls_f030_inc",
                    uid_l="1",
                    uid_r="1",
                    src_l="a",
                    src_r="c",
                    clerical_match_score=0.0,
                    reviewer="qa",
                    queue_source="al",
                )
            )
        st.write_config(
            {
                **st.read_config(),
                "link_mode": "link_only",
                "clustering_method": "single_best_links",
                "sources": [{"name": "a"}, {"name": "b"}, {"name": "c"}],
            }
        )
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
                "INSERT INTO clusters VALUES ('a:1', 'a:1'), ('a:1', 'b:1'); "
                "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
                "INSERT INTO scored_pairs VALUES ('a', '1', 'b', '1', 10.0, 0.999);"
            )
            res = incremental.match_incremental_subgraph(
                con,
                st,
                [{"source_dataset": "c", "unique_id": "1", "links": [{"target_id": "b:1", "match_weight": 5.0}]}],
                model_version="v1",
                threshold_weight=0.0,
                persist=True,
                method="single_best_links",
            )
            assert res["assigned"]
            m = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
            assert m["a:1"] != m["c:1"]
            assert m["a:1"] == m["b:1"]
        finally:
            con.close()


def test_inc_scoring_edge_index_bucket_and_upsert() -> None:
    """Cover _owner_edge_index cache hit/rebuild/use_cmp and _upsert_edge_link keep_max/canon variants."""
    from fused_engine.cluster.incremental_scoring import edge_index as ei_mod

    # 260 (>256 small-int cache) items verifies exact == vs `is` and stale cache rebuilds (<, >)
    bucket_260: list[dict[str, Any]] = [{"target_uid": f"t_{i}", "match_weight": 1.0} for i in range(260)]
    cached_260: dict[str, dict[str, Any]] = {str(item["target_uid"]): item for item in bucket_260}
    edges_by_uid: dict[str, list[dict[str, Any]]] = {"u1": bucket_260}
    edge_idx: dict[str, dict[str, dict[str, Any]]] = {"u1": cached_260}
    _, omap_hit = ei_mod._owner_edge_index(edges_by_uid, "u1", {}, use_cmp=False, is_ms=False, edge_idx=edge_idx)
    assert omap_hit is cached_260

    bucket_260.append({"target_uid": "t_extra", "match_weight": 2.0})
    _, omap_grow = ei_mod._owner_edge_index(edges_by_uid, "u1", {}, use_cmp=False, is_ms=False, edge_idx=edge_idx)
    assert "t_extra" in omap_grow

    edges_by_uid["u_shrink"] = [{"target_uid": "only_one", "match_weight": 1.0}]
    edge_idx["u_shrink"] = {"a": {"target_uid": "a"}, "b": {"target_uid": "b"}}
    _, omap_shrink = ei_mod._owner_edge_index(
        edges_by_uid, "u_shrink", {}, use_cmp=False, is_ms=False, edge_idx=edge_idx
    )
    assert list(omap_shrink) == ["only_one"]

    edges_by_uid["u_pfx"] = [{"target_uid": "src_a:u2", "match_weight": 1.0}, {"target_uid": None, "match_weight": 1.0}]
    _, omap_raw = ei_mod._owner_edge_index(edges_by_uid, "u_pfx", {}, use_cmp=False, is_ms=False, edge_idx=None)
    assert set(omap_raw) == {"src_a:u2", ""}

    # _upsert_edge_link: default keep_max=False overwrites; keep_max=True handles prev=None; use_cmp=is_ms|canon
    eb: dict[str, list[dict[str, Any]]] = {"o_none": [{"target_uid": "x", "match_weight": None}]}
    idx: dict[str, dict[str, dict[str, Any]]] = {}
    ei_mod._upsert_edge_link(eb, "o1", "u2", float("nan"), {}, is_ms=False, edge_idx=idx)
    assert "o1" not in eb
    ei_mod._upsert_edge_link(eb, "o1", "u2", 5.0, {}, is_ms=False, edge_idx=idx)
    ei_mod._upsert_edge_link(eb, "o1", "u2", 2.0, {}, is_ms=False, edge_idx=idx)
    assert eb["o1"][0]["match_weight"] == 2.0

    ei_mod._upsert_edge_link(eb, "o_none", "x", 2.5, {}, is_ms=False, keep_max=True, edge_idx=idx)
    assert eb["o_none"][0]["match_weight"] == 2.5

    ei_mod._upsert_edge_link(eb, "ms", "SrcA:1", 4.0, {}, is_ms=True, edge_idx=idx)
    ei_mod._upsert_edge_link(eb, "ms", "srca:1", 1.0, {}, is_ms=True, keep_max=True, edge_idx=idx)
    assert len(eb["ms"]) == 1
    assert eb["ms"][0]["match_weight"] == 4.0

    ei_mod._upsert_edge_link(eb, "cm", "SrcA:1", 3.0, {"srca": "SalesA"}, is_ms=False, edge_idx=idx)
    ei_mod._upsert_edge_link(eb, "cm", "salesa:1", 1.0, {"srca": "SalesA"}, is_ms=False, keep_max=True, edge_idx=idx)
    assert len(eb["cm"]) == 1

    ei_mod._upsert_edge_link(eb, "raw", "src_a:1", 3.0, {}, is_ms=False, edge_idx=idx)
    ei_mod._upsert_edge_link(eb, "raw", "a:1", 3.0, {}, is_ms=False, edge_idx=idx)
    assert len(eb["raw"]) == 2


def test_inc_scoring_record_pair_and_stale_cross() -> None:
    """Cover _record_pair_in_edges_by_uid (within/between/keep_max) and _is_stale_batch_self_cross_pair."""
    from fused_engine.cluster.incremental_scoring import edge_index as ei_mod

    eb: dict[str, list[dict[str, Any]]] = {}
    idx: dict[str, dict[str, dict[str, Any]]] = {}
    # within=True writes both owners and keeps max weight on repeat
    ei_mod._record_pair_in_edges_by_uid(
        eb,
        {"srca:1": "1", "srcb:2": "2"},
        "SrcA:1",
        "srca:1",
        "SrcB:2",
        "srcb:2",
        5.0,
        {},
        is_ms=True,
        within=True,
        edge_idx=idx,
    )
    ei_mod._record_pair_in_edges_by_uid(
        eb,
        {"srca:1": "1", "srcb:2": "2"},
        "SrcA:1",
        "srca:1",
        "SrcB:2",
        "srcb:2",
        2.0,
        {},
        is_ms=True,
        within=True,
        edge_idx=idx,
    )
    assert eb["1"] == [{"target_uid": "SrcB:2", "match_weight": 5.0}]
    assert eb["2"] == [{"target_uid": "SrcA:1", "match_weight": 5.0}]

    # within=False: r_new via cmp-only, both r_new & l_new, l_new-only via cmp-only, and neither
    eb2: dict[str, list[dict[str, Any]]] = {}
    ei_mod._record_pair_in_edges_by_uid(
        eb2, {"srca:1": "1", "srcb:2": "2"}, "SrcA:1", "srca:1", "SrcB:2", "srcb:2", 5.0, {}, is_ms=True, within=False
    )
    ei_mod._record_pair_in_edges_by_uid(
        eb2, {"srca:1": "1", "srcb:2": "2"}, "SrcA:1", "srca:1", "SrcB:2", "srcb:2", 2.0, {}, is_ms=True, within=False
    )
    assert list(eb2) == ["2"]
    assert eb2["2"][0]["match_weight"] == 5.0

    ei_mod._record_pair_in_edges_by_uid(
        eb2, {"srca:1": "1"}, "SrcA:1", "srca:1", "SrcC:3", "srcc:3", 6.0, {}, is_ms=True, within=False
    )
    ei_mod._record_pair_in_edges_by_uid(
        eb2, {"srca:1": "1"}, "SrcA:1", "srca:1", "SrcC:3", "srcc:3", 1.0, {}, is_ms=True, within=False
    )
    assert eb2["1"] == [{"target_uid": "SrcC:3", "match_weight": 6.0}]

    ei_mod._record_pair_in_edges_by_uid(
        eb2, {}, "SrcX:9", "srcx:9", "SrcY:8", "srcy:8", 4.0, {}, is_ms=True, within=False
    )
    assert "SrcY:8" in eb2

    assert (
        ei_mod._is_stale_batch_self_cross_pair(
            True, "SrcA:1", "srca:1", "SrcB:2", "srcb:2", {"srca:1": "1", "srcb:2": "2"}
        )
        is False
    )
    assert (
        ei_mod._is_stale_batch_self_cross_pair(
            False, "SrcA:1", "srca:1", "SrcB:2", "srcb:2", {"srca:1": "1", "srcb:2": "2"}
        )
        is True
    )
    assert (
        ei_mod._is_stale_batch_self_cross_pair(
            False, "SrcA:1", "srca:1", "SrcB:2", "srcb:2", {"SrcA:1": "1", "SrcB:2": "2"}
        )
        is True
    )
    assert (
        ei_mod._is_stale_batch_self_cross_pair(False, "SrcA:1", "srca:1", "SrcB:2", "srcb:2", {"srca:1": "1"}) is False
    )


def test_inc_scoring_fetch_and_record_scored_sdf_edges(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover _fetch_sdf_edge_rows column guards and _record_scored_sdf_edges filtering/clamping."""
    from fused_engine.cluster.incremental_scoring import edge_index as ei_mod

    con = duckdb.connect(":memory:")
    try:
        assert ei_mod._fetch_sdf_edge_rows(con, None, "unique_id") == []
        con.execute("CREATE TEMP TABLE _only_l (unique_id_l VARCHAR, match_weight DOUBLE)")
        con.execute("CREATE TEMP TABLE _only_r (unique_id_r VARCHAR, match_weight DOUBLE)")
        con.execute("CREATE TEMP TABLE _rec_cols (rec_id_l VARCHAR, rec_id_r VARCHAR, match_weight DOUBLE)")
        con.execute("INSERT INTO _rec_cols VALUES ('r1', 'r2', 3.0)")
        con.execute("CREATE TEMP TABLE _uid_fb (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE)")
        con.execute("INSERT INTO _uid_fb VALUES ('u1', 'u2', 4.0)")

        assert ei_mod._fetch_sdf_edge_rows(con, type("_S", (), {"physical_name": "_only_l"})(), "unique_id") == []
        assert ei_mod._fetch_sdf_edge_rows(con, type("_S", (), {"physical_name": "_only_r"})(), "unique_id") == []
        assert len(ei_mod._fetch_sdf_edge_rows(con, type("_S", (), {"physical_name": "_rec_cols"})(), "rec_id")) == 1
        assert len(ei_mod._fetch_sdf_edge_rows(con, type("_S", (), {"physical_name": "_uid_fb"})(), "rec_id")) == 1

        con.execute(
            "CREATE TEMP TABLE _ms_edges (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
            "INSERT INTO _ms_edges VALUES "
            "('SrcA', 'u' || '1', 'SrcA', 'u' || '1', 5.0, 0.99), "
            "('SrcA', '1', 'srca', '2', 5.0, 0.99), "
            "('SrcA', '1', 'SrcB', '2', 3.0, 1.5), "
            "('SrcB', '5', 'SrcA', '6', 3.0, 0.5), "
            "('SrcA', '3', 'SrcB', '4', 3.0, -0.5);"
        )
        ms_sdf = type("_S", (), {"physical_name": "_ms_edges"})()
        persisted_lo: list[tuple[str, str, str, str, str, str, float, float]] = []
        eb_lo: dict[str, list[dict[str, Any]]] = {}
        ei_mod._record_scored_sdf_edges(
            con,
            ms_sdf,
            uid_col="unique_id",
            is_ms=True,
            is_link_only=True,
            src_canon_map={"srca": "SalesA", "srcb": "SalesB"},
            q_to_raw={"salesa:1": "1", "salesa:3": "3", "salesb:5": "5"},
            edges_by_uid=eb_lo,
            within=False,
            persisted_rows=persisted_lo,
        )
        assert [(r[2], r[5], r[7]) for r in persisted_lo] == [
            ("SalesA:1", "SalesB:2", 1.0),
            ("SalesB:5", "SalesA:6", 0.5),
            ("SalesA:3", "SalesB:4", 0.0),
        ]

        # is_ms=False keeps bare UIDs and retains same-source pairs when is_link_only=False
        persisted_ss: list[tuple[str, str, str, str, str, str, float, float]] = []
        eb_ss: dict[str, list[dict[str, Any]]] = {}
        ei_mod._record_scored_sdf_edges(
            con,
            ms_sdf,
            uid_col="unique_id",
            is_ms=False,
            is_link_only=False,
            src_canon_map={"srca": "SalesA", "srcb": "SalesB"},
            q_to_raw={"1": "1", "3": "3"},
            edges_by_uid=eb_ss,
            within=False,
            persisted_rows=persisted_ss,
        )
        assert len(persisted_ss) == 4
        assert persisted_ss[0][2] == "1"

        # Non-finite weight row before valid row exercises `continue` (not `break`)
        monkeypatch.setattr(
            ei_mod,
            "_fetch_sdf_edge_rows",
            lambda *_a, **_kw: [("x1", "x2", None, None, float("nan"), 0.5), ("x3", "x4", None, None, 2.0, 0.8)],
        )
        persisted_nan: list[tuple[str, str, str, str, str, str, float, float]] = []
        ei_mod._record_scored_sdf_edges(
            con,
            ms_sdf,
            uid_col="unique_id",
            is_ms=False,
            src_canon_map={},
            q_to_raw={"x3": "x3"},
            edges_by_uid={},
            within=False,
            persisted_rows=persisted_nan,
        )
        assert [(r[1], r[4]) for r in persisted_nan] == [("x3", "x4")]
    finally:
        con.close()


def test_inc_scoring_overlay_and_rescored_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover _scored_edge_uid_exprs, _load_staged_rescored_cmp, and _lookup_staged_overlay_edges."""
    from fused_engine.cluster.incremental_scoring import edge_index as ei_mod

    cmap = {"srca": "SalesA", "srcb": "SalesB"}
    e_ms2 = ei_mod._scored_edge_uid_exprs({"source_dataset_l", "source_dataset_r"}, '"ul"', '"ur"', cmap, is_ms=True)
    assert "LOWER(" in e_ms2[2]
    assert "LOWER(" in e_ms2[3]
    e_ss_sup = ei_mod._scored_edge_uid_exprs(
        {"source_dataset_l", "source_dataset_r", "unique_id_l"}, '"ul"', '"ur"', {}, is_ms=False
    )
    assert e_ss_sup == (
        'CAST("ul" AS VARCHAR)',
        'CAST("ur" AS VARCHAR)',
        'CAST("ul" AS VARCHAR)',
        'CAST("ur" AS VARCHAR)',
    )
    e_cm = ei_mod._scored_edge_uid_exprs({"unique_id_l", "unique_id_r"}, '"ul"', '"ur"', cmap, is_ms=False)
    assert "LOWER(" in e_cm[2]
    assert "LOWER(" in e_cm[3]

    con = duckdb.connect(":memory:")
    try:
        assert ei_mod._load_staged_rescored_cmp(con, cmap, is_ms=True) == set()
        con.execute("CREATE TEMP TABLE _fused_inc_rescored_uids (qual_uid VARCHAR, bare_uid VARCHAR)")
        con.execute("INSERT INTO _fused_inc_rescored_uids VALUES (NULL, 'b_null'), ('SrcA:1', 'b1')")
        assert ei_mod._load_staged_rescored_cmp(con, cmap, is_ms=True) == {"salesa:1"}
        assert ei_mod._load_staged_rescored_cmp(con, cmap, is_ms=False) == {"salesa:1"}
        assert ei_mod._load_staged_rescored_cmp(con, {}, is_ms=False) == {"b_null", "b1"}

        eb_ov: dict[str, list[dict[str, Any]]] = {}
        ei_mod._lookup_staged_overlay_edges(con, ["salesa:1"], {}, cmap, is_ms=True, edges_by_uid=eb_ov)
        assert eb_ov == {}
        con.execute(
            "CREATE TEMP TABLE _fused_inc_edges_overlay ("
            "qual_uid_l VARCHAR, unique_id_l VARCHAR, qual_uid_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE)"
        )
        con.execute(
            "INSERT INTO _fused_inc_edges_overlay VALUES "
            "('SrcA:1', 'SrcA:1', 'SrcB:2', '2', 4.0), ('src_a:1', 'src_a:1', 'u3', 'u3', 3.5)"
        )
        ei_mod._lookup_staged_overlay_edges(con, [], {}, cmap, is_ms=True, edges_by_uid=eb_ov)
        assert eb_ov == {}

        ei_mod._lookup_staged_overlay_edges(
            con, ["salesa:1", "salesb:2"], {"salesa:1": "raw_1"}, cmap, is_ms=True, edges_by_uid=eb_ov, edge_idx=None
        )
        assert eb_ov["raw_1"] == [{"target_uid": "SrcB:2", "match_weight": 4.0}]
        assert eb_ov["SrcB:2"] == [{"target_uid": "SrcA:1", "match_weight": 4.0}]

        eb_cm: dict[str, list[dict[str, Any]]] = {}
        ei_mod._lookup_staged_overlay_edges(
            con, ["salesa:1"], {"salesa:1": "raw_cm"}, cmap, is_ms=False, edges_by_uid=eb_cm
        )
        assert eb_cm["raw_cm"] == [{"target_uid": "2", "match_weight": 4.0}]

        eb_raw: dict[str, list[dict[str, Any]]] = {}
        ei_mod._lookup_staged_overlay_edges(con, ["src_a:1"], {}, {}, is_ms=False, edges_by_uid=eb_raw)
        assert eb_raw["src_a:1"] == [{"target_uid": "u3", "match_weight": 3.5}]

        eb_right: dict[str, list[dict[str, Any]]] = {}
        ei_mod._lookup_staged_overlay_edges(
            con, ["salesb:2"], {"salesb:2": "raw_r"}, cmap, is_ms=True, edges_by_uid=eb_right
        )
        assert eb_right == {"raw_r": [{"target_uid": "SrcA:1", "match_weight": 4.0}]}

        monkeypatch.setattr(ei_mod, "_finite_match_weight", lambda v: None if v == 4.0 else float(v))
        eb_nf: dict[str, list[dict[str, Any]]] = {}
        ei_mod._lookup_staged_overlay_edges(con, ["salesa:1", "a:1"], {}, cmap, is_ms=True, edges_by_uid=eb_nf)
        assert "SrcA:1" not in eb_nf
        assert "src_a:1" in eb_nf
    finally:
        con.close()


def test_inc_scoring_existing_scored_edges_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover _lookup_existing_scored_edges column guards, no-mw tables, rescored exclusion, and keep_max."""
    from fused_engine.cluster.incremental_scoring import edge_index as ei_mod

    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TEMP TABLE _fused_inc_rescored_uids (qual_uid VARCHAR, bare_uid VARCHAR)")
        con.execute("INSERT INTO _fused_inc_rescored_uids VALUES ('SrcA:1', 'b1')")
        con.execute("CREATE TEMP TABLE _ex_only_l (unique_id_l VARCHAR)")
        ei_mod._lookup_existing_scored_edges(con, "_ex_only_l", ["u1"], {}, (), {}, is_ms=False, edges_by_uid={})

        con.execute("CREATE TEMP TABLE _ex_no_mw (custom_id_l VARCHAR, unique_id_l VARCHAR, unique_id_r VARCHAR)")
        con.execute("INSERT INTO _ex_no_mw VALUES ('c1', 'u1', 'u2')")
        eb_nomw: dict[str, list[dict[str, Any]]] = {}
        ei_mod._lookup_existing_scored_edges(
            con, "_ex_no_mw", ["u1"], {}, ("custom_id",), {}, is_ms=False, edges_by_uid=eb_nomw
        )
        assert eb_nomw["u1"] == [{"target_uid": "u2", "match_weight": 0.0}]

        con.execute(
            "CREATE TEMP TABLE _ex_full (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO _ex_full VALUES ('b1', 'other', 9.0), ('other2', 'b1', 9.0), "
            "('u10', 'u20', 5.0), ('u10', 'u20', 2.0), ('u30', 'u10', 6.0), ('u30', 'u10', 1.0);"
        )
        eb_ex: dict[str, list[dict[str, Any]]] = {}
        ei_mod._lookup_existing_scored_edges(
            con, "_ex_full", ["b1", "u10"], {}, (), {}, is_ms=False, edges_by_uid=eb_ex
        )
        assert "b1" not in eb_ex
        assert {it["target_uid"]: it["match_weight"] for it in eb_ex["u10"]} == {"u20": 5.0, "u30": 6.0}

        # Non-finite weight in existing_edges_table exercises `continue` (line 349)
        monkeypatch.setattr(ei_mod, "_finite_match_weight", lambda v: None if v == 5.0 else float(v))
        eb_ex_nf: dict[str, list[dict[str, Any]]] = {}
        ei_mod._lookup_existing_scored_edges(con, "_ex_full", ["u10"], {}, (), {}, is_ms=False, edges_by_uid=eb_ex_nf)
        assert {it["target_uid"]: it["match_weight"] for it in eb_ex_nf["u10"]} == {"u20": 2.0, "u30": 6.0}
    finally:
        con.close()


def test_inc_scoring_splink_score_edge_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover _ensure_incremental_tf_lookups unsafe/empty, _run_splink_predict_calls empty ex/comparisons, and _find_missing_link_edges empty keys."""
    from fused_engine.cluster.incremental_scoring import splink_score as ss_mod
    from fused_engine.splink_layer.predict import create_splink_linker

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TEMP TABLE nv_s (unique_id VARCHAR, name VARCHAR); INSERT INTO nv_s VALUES ('1', 'Al'), ('2', 'Al')"
        )
        lnk_empty = create_splink_linker(
            con,
            {"nv_s": "nv_s"},
            {
                "link_type": "dedupe_only",
                "unique_id_column_name": "unique_id",
                "comparisons": [],
                "blocking_rules_to_generate_predictions": [{"blocking_rule": 'l."name" = r."name"'}],
            },
            validate_settings=False,
        )
        n_sdf = lnk_empty._db_api.register(con.table("nv_s"), table_name="__splink__nvs")
        w_e, b_e = ss_mod._run_splink_predict_calls(lnk_empty, {}, n_sdf, 3, None)
        assert w_e is not None
        assert b_e is None

        lnk_cmp = create_splink_linker(
            con,
            {"nv_s": "nv_s"},
            {
                "link_type": "dedupe_only",
                "unique_id_column_name": "unique_id",
                "comparisons": [
                    {
                        "output_column_name": "name",
                        "comparison_levels": [
                            {"sql_condition": '"name_l" IS NULL OR "name_r" IS NULL', "is_null_level": True},
                            {"sql_condition": '"name_l" = "name_r"', "m_probability": 0.9, "u_probability": 0.1},
                            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
                        ],
                    }
                ],
                "blocking_rules_to_generate_predictions": [{"blocking_rule": 'l."name" = r."name"'}],
            },
            validate_settings=False,
        )
        w_c, b_c = ss_mod._run_splink_predict_calls(lnk_cmp, {}, n_sdf, 3, -8.0)
        assert w_c is not None
        assert b_c is None

        monkeypatch.setattr(
            "fused_engine.splink_layer._compat.linker_tf_column_names", lambda _lnk: ["bad col;--", "missing_col"]
        )
        tf_sdfs: list[Any] = []
        tmp_tbls: list[str] = []
        ss_mod._ensure_incremental_tf_lookups(con, lnk_cmp, {}, tf_sdfs, tmp_tbls, new_view=None)
        assert tf_sdfs == []
        assert tmp_tbls == []

        assert (
            ss_mod._score_unscored_with_splink(
                con,
                [{"unique_id": "1", "name": "  "}, {"unique_id": "2", "name": None}],
                ["nv_s"],
                {},
                store=None,
                cfg=None,
                threshold_weight=0.0,
                model_version="",
                is_ms=False,
                uid_cols=(),
                src_uid_map={},
                src_canon_map={},
            )
            == []
        )
        assert ss_mod._find_missing_link_edges(con, "missing_sp", [{"name": "no_uid"}]) == {}
    finally:
        con.close()


def test_inc_scoring_collect_explicit_and_needs_splink() -> None:
    """Cover _collect_explicit_rescored_links and _record_needs_splink_scoring branches."""
    from fused_engine.cluster.incremental_scoring import edge_index as ei_mod

    uids_only: list[tuple[str, str]] = []
    ei_mod._collect_explicit_rescored_links(
        [
            {"unique_id": "u1", "candidate_links": [{"target_uid": "u2", "match_weight": 1.0}]},
            {"unique_id": "u3", "candidate_links": [{"target_uid": "u4", "match_weight": 1.0}]},
        ],
        (),
        {},
        {},
        is_ms=False,
        scored_rows_out=None,
        rescored_uids_out=uids_only,
    )
    assert uids_only == [("u1", "u1"), ("u3", "u3")]

    rows_ms: list[tuple[str, str, str, str, str, str, float, float]] = []
    ei_mod._collect_explicit_rescored_links(
        [
            {"unique_id": "skip_no_links"},
            {"candidate_links": [{"target_uid": "SrcB:2", "match_weight": 2.0}]},
            {
                "unique_id": "1",
                "source_dataset": "SrcA",
                "candidate_links": [
                    {"target_uid": None, "match_weight": 2.0},
                    {"target_uid": "SrcA:1", "match_weight": 2.0},
                    {"target_uid": "SrcB:2", "match_weight": float("nan")},
                    {"target_uid": "SrcB:3", "match_weight": 4.0},
                ],
            },
        ],
        (),
        {},
        {"srca": "SalesA", "srcb": "SalesB"},
        is_ms=True,
        scored_rows_out=rows_ms,
        rescored_uids_out=None,
    )
    assert len(rows_ms) == 1
    assert rows_ms[0][:6] == ("SalesA", "1", "SalesA:1", "SalesB", "3", "SalesB:3")

    rows_ss: list[tuple[str, str, str, str, str, str, float, float]] = []
    ei_mod._collect_explicit_rescored_links(
        [{"unique_id": "1", "candidate_links": [{"target_uid": "other:2", "match_weight": 1.0}]}],
        (),
        {},
        {},
        is_ms=False,
        scored_rows_out=rows_ss,
        rescored_uids_out=None,
    )
    assert rows_ss[0][:6] == ("delta", "1", "1", "delta", "other:2", "other:2")


@pytest.mark.parametrize(
    ("rec", "edges_by_uid", "force_rescore", "expected"),
    [
        ({"unique_id": "u1", "name": "Al", "candidate_links": []}, {}, False, False),
        ({"name": "Al"}, {}, False, False),
        ({"unique_id": "u1", "name": "Al"}, {"u1": []}, False, False),
        ({"unique_id": "u1", "name": "Al"}, {"u1": []}, True, True),
        ({"unique_id": "u1", "source_dataset": "s1"}, {}, False, False),
        ({"unique_id": "u1", "name": None, "city": "   "}, {}, False, False),
        ({"unique_id": "u1", "age": 0}, {}, False, True),
    ],
)
def test_inc_scoring_record_needs_splink_scoring(
    rec: dict[str, Any], edges_by_uid: dict[str, Any], force_rescore: bool, expected: bool
) -> None:
    """Parametrized branch coverage for _record_needs_splink_scoring."""
    from fused_engine.cluster.incremental_scoring import edge_index as ei_mod

    assert (
        ei_mod._record_needs_splink_scoring(
            rec, ("unique_id",), {}, {}, edges_by_uid, {"unique_id", "source_dataset"}, force_rescore=force_rescore
        )
        is expected
    )


def test_inc_scoring_fallback_and_prepare_linker_settings() -> None:
    """Cover _build_fallback_splink_settings and _prepare_linker_settings blocking/cap/retain flags."""
    from fused_engine.cluster.incremental_scoring import prior_and_settings as ps_mod

    ucols = {
        "name": ("name", "VARCHAR"),
        "name__clean": ("name__clean", "VARCHAR"),
        "only__clean": ("only__clean", "VARCHAR"),
        "empty_c": ("empty_c", "VARCHAR"),
        "blank_c": ("blank_c", "VARCHAR"),
        "age": ("age", "BIGINT"),
        "c3": ("c3", "VARCHAR"),
        "c4": ("c4", "VARCHAR"),
    }
    unscored = [
        {
            "unique_id": "1",
            "name": "Alice",
            "only__clean": "a",
            "empty_c": None,
            "blank_c": "  ",
            "age": 30,
            "c3": "x",
            "c4": "y",
        }
    ]
    fb = ps_mod._build_fallback_splink_settings(ucols, unscored, link_type="dedupe_only", uid_col="unique_id")
    assert [c["output_column_name"] for c in fb["comparisons"]] == ["name", "only__clean", "age", "c3", "c4"]
    assert fb["retain_matching_columns"] is False
    assert fb["retain_intermediate_calculation_columns"] is False

    assert (
        ps_mod._prepare_linker_settings(
            None,
            {"empty_c": ("empty_c", "VARCHAR")},
            [{"unique_id": "1", "empty_c": "  "}],
            None,
            is_ms=False,
            n_ex=0,
            uid_col="unique_id",
        )
        is None
    )

    loaded_with_br = {
        "comparisons": [{"output_column_name": "name"}],
        "blocking_rules_to_generate_predictions": ["l.name = r.name"],
    }
    prep_loaded = ps_mod._prepare_linker_settings(
        loaded_with_br, ucols, unscored, {"blocking": ["l.age = r.age"]}, is_ms=False, n_ex=1, uid_col="uid"
    )
    assert prep_loaded is not None
    assert prep_loaded["blocking_rules_to_generate_predictions"] == ["l.name = r.name"]
    assert prep_loaded["retain_matching_columns"] is False
    assert prep_loaded["retain_intermediate_calculation_columns"] is False

    prep_cfg = ps_mod._prepare_linker_settings(
        {"comparisons": [{"output_column_name": "name"}]},
        ucols,
        unscored,
        {"blocking": ["l.age = r.age"]},
        is_ms=False,
        n_ex=1,
        uid_col="uid",
    )
    assert prep_cfg is not None
    assert prep_cfg["blocking_rules_to_generate_predictions"] == ["l.age = r.age"]

    prep_fb = ps_mod._prepare_linker_settings(
        {"comparisons": [{"output_column_name": "name"}]}, ucols, unscored, None, is_ms=False, n_ex=1, uid_col="uid"
    )
    assert prep_fb is not None
    assert len(prep_fb["blocking_rules_to_generate_predictions"]) == 5


def test_inc_scoring_prior_only_within_between_and_thresholds() -> None:
    """Cover _run_prior_only_incremental_predict and _block_and_score_prior_inc across thresholds, within/between, link_only, and cleanup."""
    from fused_engine.cluster.incremental_scoring import prior_and_settings as ps_mod
    from fused_engine.splink_layer.predict import create_splink_linker

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TEMP TABLE ex_tbl AS "
            "SELECT '1' AS rec_id, 'src_a' AS source_dataset, 'Alice' AS name UNION ALL "
            "SELECT '2' AS rec_id, 'src_b' AS source_dataset, 'Alice' AS name"
        )
        con.execute(
            "CREATE TEMP TABLE new_tbl AS "
            "SELECT '10' AS rec_id, 'src_a' AS source_dataset, 'Alice' AS name, 99 AS __fuse_prior_uid UNION ALL "
            "SELECT '11' AS rec_id, 'src_b' AS source_dataset, 'Alice' AS name, 100 AS __fuse_prior_uid"
        )
        con.execute("CREATE TEMP TABLE new_one AS SELECT '10' AS rec_id, 'src_a' AS source_dataset, 'Alice' AS name")
        base_settings = {
            "link_type": "link_only",
            "unique_id_column_name": "rec_id",
            "probability_two_random_records_match": 0.5,
            "comparisons": [],
            "blocking_rules_to_generate_predictions": [{"blocking_rule": 'l."name" = r."name"'}],
        }
        lnk = create_splink_linker(con, {"ex_tbl": "ex_tbl"}, base_settings, validate_settings=False)
        ex_sdfs = list(lnk._input_tables_dict.values())
        new_sdf = lnk._db_api.register(con.table("new_tbl"), table_name="__splink__new_pr_2")
        one_sdf = lnk._db_api.register(con.table("new_one"), table_name="__splink__new_pr_1")

        # mw == 0.0: threshold_weight=0.1 skips (<), threshold_weight=0.0 runs (not <)
        assert ps_mod._run_prior_only_incremental_predict(lnk, ex_sdfs, new_sdf, 2, 0.1) == (None, None)
        w0, b0 = ps_mod._run_prior_only_incremental_predict(lnk, ex_sdfs, new_sdf, 2, 0.0)
        assert w0 is not None
        assert b0 is not None
        assert w0.physical_name in lnk._db_api._created_tables
        assert b0.physical_name in lnk._db_api._created_tables

        # link_only filters same-source ('src_a' vs 'src_a') in both within & between
        w_rows = con.execute(
            f'SELECT rec_id_l, source_dataset_l, rec_id_r, source_dataset_r FROM "{w0.physical_name}"'
        ).fetchall()
        b_rows = con.execute(
            f'SELECT rec_id_l, source_dataset_l, rec_id_r, source_dataset_r FROM "{b0.physical_name}"'
        ).fetchall()
        assert w_rows == [("10", "src_a", "11", "src_b")]
        assert sorted(b_rows) == [("1", "src_a", "11", "src_b"), ("2", "src_b", "10", "src_a")]

        # n_unscored == 1 with no ex_sdfs -> (None, None)
        assert ps_mod._run_prior_only_incremental_predict(lnk, [], one_sdf, 1, None) == (None, None)

        # Missing unique_id_column_name defaults to "unique_id" and dedupe_only keeps same-source within
        con.execute(
            "CREATE TEMP TABLE new_def AS SELECT 'd1' AS unique_id, 'Alice' AS name UNION ALL SELECT 'd2', 'Alice'"
        )
        def_lnk = create_splink_linker(
            con,
            {"new_def": "new_def"},
            {
                "link_type": "dedupe_only",
                "probability_two_random_records_match": 0.5,
                "comparisons": [],
                "blocking_rules_to_generate_predictions": [{"blocking_rule": 'l."name" = r."name"'}],
            },
            validate_settings=False,
        )
        def_sdf = def_lnk._db_api.register(con.table("new_def"), table_name="__splink__new_def")
        w_def, b_def = ps_mod._run_prior_only_incremental_predict(def_lnk, [], def_sdf, 2, None)
        assert w_def is not None
        assert b_def is None
        assert con.execute(
            f'SELECT unique_id_l, unique_id_r, source_dataset_l FROM "{w_def.physical_name}"'
        ).fetchall() == [("d1", "d2", None)]

        # Temp tables/views cleaned up
        leftover = [
            r[0]
            for r in con.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '_fused_inc_pk_%' OR table_name LIKE '_fused_inc_expr_%'"
            ).fetchall()
        ]
        assert leftover == []
    finally:
        con.close()


def test_inc_scoring_tf_helpers_and_lookups() -> None:
    """Cover _create_inc_tf_temp_table, _view_has_novel_tf_values, and _ensure_incremental_tf_lookups."""
    from fused_engine.cluster.incremental_scoring import splink_score as ss_mod
    from fused_engine.splink_layer.predict import create_splink_linker

    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TEMP TABLE ex_v (unique_id VARCHAR, city VARCHAR); INSERT INTO ex_v VALUES ('1', 'NYC')")
        con.execute(
            "CREATE TEMP TABLE new_v (unique_id VARCHAR, first_name VARCHAR); "
            "INSERT INTO new_v VALUES ('2', 'Alice'), ('3', NULL)"
        )
        assert ss_mod._create_inc_tf_temp_table(con, {"e": "ex_v"}, "first_name", "tf_first_name", "tmp_tf") is False
        assert (
            ss_mod._create_inc_tf_temp_table(
                con, {}, "first_name", "tf_first_name", "tmp_tf_nv", extra_views=("new_v",)
            )
            is True
        )
        assert con.execute("SELECT first_name, tf_first_name FROM tmp_tf_nv").fetchall() == [("Alice", 1.0)]

        assert ss_mod._view_has_novel_tf_values(con, None, "tmp_tf_nv", "first_name") is False
        assert ss_mod._view_has_novel_tf_values(con, "missing_v", "tmp_tf_nv", "first_name") is False
        assert ss_mod._view_has_novel_tf_values(con, "new_v", "missing_tf", "first_name") is False
        assert ss_mod._view_has_novel_tf_values(con, "ex_v", "tmp_tf_nv", "first_name") is False
        assert ss_mod._view_has_novel_tf_values(con, "new_v", "tmp_tf_nv", "first_name") is False
        con.execute("INSERT INTO new_v VALUES ('4', 'Bob')")
        assert ss_mod._view_has_novel_tf_values(con, "new_v", "tmp_tf_nv", "first_name") is True

        # _ensure_incremental_tf_lookups: unsafe col skipped, existing tf_ reused, stale tf_ bypassed, existing tmp reused, extra-only
        con.execute("CREATE TEMP TABLE tf_city (city VARCHAR, tf_city DOUBLE); INSERT INTO tf_city VALUES ('NYC', 1.0)")
        con.execute(
            "CREATE TEMP TABLE _fused_inc_tf_city (city VARCHAR, tf_city DOUBLE); INSERT INTO _fused_inc_tf_city VALUES ('NYC', 1.0)"
        )
        con.execute(
            "CREATE TEMP TABLE tf_first_name (first_name VARCHAR, tf_first_name DOUBLE); INSERT INTO tf_first_name VALUES ('Alice', 1.0)"
        )
        lnk = create_splink_linker(
            con,
            {"ex_v": "ex_v"},
            {
                "link_type": "dedupe_only",
                "unique_id_column_name": "unique_id",
                "comparisons": [
                    {
                        "output_column_name": "city",
                        "comparison_levels": [
                            {"sql_condition": '"city_l" IS NULL OR "city_r" IS NULL', "is_null_level": True},
                            {
                                "sql_condition": '"city_l" = "city_r"',
                                "tf_adjustment_column": "city",
                                "tf_adjustment_weight": 1.0,
                                "m_probability": 0.9,
                                "u_probability": 0.1,
                            },
                            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
                        ],
                    },
                    {
                        "output_column_name": "first_name",
                        "comparison_levels": [
                            {
                                "sql_condition": '"first_name_l" IS NULL OR "first_name_r" IS NULL',
                                "is_null_level": True,
                            },
                            {
                                "sql_condition": '"first_name_l" = "first_name_r"',
                                "tf_adjustment_column": "first_name",
                                "tf_adjustment_weight": 1.0,
                                "m_probability": 0.9,
                                "u_probability": 0.1,
                            },
                            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
                        ],
                    },
                ],
                "blocking_rules_to_generate_predictions": [{"blocking_rule": 'l."city" = r."city"'}],
            },
            validate_settings=False,
        )
        tf_sdfs: list[Any] = []
        tmp_tbls: list[str] = []
        # Patch linker_tf_column_names? No, test unsafe col directly via _fused_inc_tf_city reuse + novel tf_first_name rebuild
        ss_mod._ensure_incremental_tf_lookups(con, lnk, {"e": "ex_v"}, tf_sdfs, tmp_tbls, new_view="new_v")
        assert "_fused_inc_tf_first_name" in tmp_tbls
        assert "_fused_inc_tf_city" not in tmp_tbls
        assert len(tf_sdfs) == 2

        # Reuse pre-existing _fused_inc_tf_first_name without appending to tmp_tbls_2
        tf_sdfs_2: list[Any] = []
        tmp_tbls_2: list[str] = []
        con.execute("DROP TABLE tf_first_name")
        ss_mod._ensure_incremental_tf_lookups(con, lnk, {}, tf_sdfs_2, tmp_tbls_2, new_view="new_v")
        assert tmp_tbls_2 == []
        assert len(tf_sdfs_2) == 2
    finally:
        con.close()


def test_inc_scoring_predict_calls_and_score_unscored(tmp_path: Path) -> None:
    """Cover _run_splink_predict_calls (1/2 ex_sdfs, n_unscored=1/2) and _score_unscored_with_splink flags/cleanup."""
    from fused_engine.cluster.incremental_scoring import splink_score as ss_mod
    from fused_engine.splink_layer.predict import create_splink_linker
    from fused_engine.storage.models import ModelVersion

    comp_cfg = [
        {
            "output_column_name": "name",
            "comparison_levels": [
                {"sql_condition": '"name_l" IS NULL OR "name_r" IS NULL', "is_null_level": True},
                {"sql_condition": '"name_l" = "name_r"', "m_probability": 0.95, "u_probability": 0.01},
                {"sql_condition": "ELSE", "m_probability": 0.05, "u_probability": 0.99},
            ],
        }
    ]
    br_cfg = [{"blocking_rule": 'l."name" = r."name"'}]

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TEMP TABLE ex_a (unique_id VARCHAR, source_dataset VARCHAR, name VARCHAR); INSERT INTO ex_a VALUES ('1', 'ex_a', 'Alice')"
        )
        con.execute(
            "CREATE TEMP TABLE ex_b (unique_id VARCHAR, source_dataset VARCHAR, name VARCHAR); INSERT INTO ex_b VALUES ('2', 'ex_b', 'Alice')"
        )
        con.execute(
            "CREATE TEMP TABLE nv (unique_id VARCHAR, source_dataset VARCHAR, name VARCHAR); INSERT INTO nv VALUES ('9', 'delta', 'Alice'), ('10', 'delta', 'Alice')"
        )

        s_ms = {
            "link_type": "link_and_dedupe",
            "unique_id_column_name": "unique_id",
            "comparisons": comp_cfg,
            "blocking_rules_to_generate_predictions": br_cfg,
        }
        lnk1 = create_splink_linker(con, {"ex_a": "ex_a"}, s_ms, validate_settings=False)
        n_sdf1 = lnk1._db_api.register(con.table("nv"), table_name="__splink__nv1")
        w1, b1 = ss_mod._run_splink_predict_calls(lnk1, {"ex_a": "ex_a"}, n_sdf1, 1, -8.0)
        assert w1 is None
        assert b1 is not None
        assert "name_l" not in {c.lower() for c in sqlutil.describe_cols(con, b1.physical_name)}

        lnk2 = create_splink_linker(con, {"ex_a": "ex_a", "ex_b": "ex_b"}, s_ms, validate_settings=False)
        n_sdf2 = lnk2._db_api.register(con.table("nv"), table_name="__splink__nv2")
        w2, b2 = ss_mod._run_splink_predict_calls(lnk2, {"ex_a": "ex_a", "ex_b": "ex_b"}, n_sdf2, 2, -8.0)
        assert w2 is not None
        assert b2 is not None

        # _score_unscored_with_splink early returns
        assert (
            ss_mod._score_unscored_with_splink(
                con,
                [],
                ["ex_a"],
                {},
                store=None,
                cfg=None,
                threshold_weight=0.0,
                model_version="",
                is_ms=False,
                uid_cols=(),
                src_uid_map={},
                src_canon_map={},
            )
            == []
        )
        assert (
            ss_mod._score_unscored_with_splink(
                con,
                [{"unique_id": "9", "name": "Alice"}],
                [],
                {},
                store=None,
                cfg=None,
                threshold_weight=0.0,
                model_version="",
                is_ms=False,
                uid_cols=(),
                src_uid_map={},
                src_canon_map={},
            )
            == []
        )
    finally:
        con.close()

    with ProjectStore(tmp_path / "ss_disk") as st:
        st.initialize_layout("SsDisk")
        with st.uow() as sess:
            sess.add(
                ModelVersion(
                    version="v0001",
                    kind="em",
                    applied=True,
                    threshold_weight=0.0,
                    settings_json={
                        "link_type": "link_only",
                        "unique_id_column_name": "rec_id",
                        "probability_two_random_records_match": 0.0001,
                        "comparisons": [
                            {
                                "output_column_name": "name",
                                "comparison_levels": [
                                    {"sql_condition": '"name_l" IS NULL OR "name_r" IS NULL', "is_null_level": True},
                                    {
                                        "sql_condition": '"name_l" = "name_r"',
                                        "m_probability": 0.999,
                                        "u_probability": 0.001,
                                        "tf_adjustment_column": "name",
                                        "tf_adjustment_weight": 1.0,
                                    },
                                    {"sql_condition": "ELSE", "m_probability": 0.001, "u_probability": 0.999},
                                ],
                            }
                        ],
                        "blocking_rules_to_generate_predictions": [{"blocking_rule": 'l."city" = r."city"'}],
                    },
                )
            )
        con_d = st.get_duckdb_cursor()
        try:
            con_d.execute(
                "CREATE TABLE src_a (rec_id VARCHAR, name VARCHAR, city VARCHAR); INSERT INTO src_a VALUES ('1', 'Zed', 'NYC')"
            )
            # keep_subthreshold=True preserves negative match_weight < -8.0, keep_tf_tables=True preserves _fused_inc_tf_name
            eb_sub: dict[str, list[dict[str, Any]]] = {}
            rows_sub = ss_mod._score_unscored_with_splink(
                con_d,
                [
                    {"rec_id": "2", "source_dataset": "src_b", "name": "Bob", "city": "NYC"},
                    {"rec_id": "3", "source_dataset": "src_b", "name": "Bob", "city": "NYC"},
                ],
                ["src_a"],
                eb_sub,
                store=st,
                cfg=None,
                threshold_weight=0.0,
                model_version="v0001",
                is_ms=True,
                uid_cols=("rec_id",),
                src_uid_map={},
                src_canon_map={"src_a": "a", "src_b": "b"},
                keep_tf_tables=True,
                keep_subthreshold=True,
            )
            assert any(r[6] < -8.0 for r in rows_sub)
            assert sqlutil.table_exists(con_d, "_fused_inc_tf_name")
            # link_only skipped same-source pair ('2','3') both in 'b'; between only keyed new records ('2','3'), not '1'
            assert "1" not in eb_sub
            assert "a:1" not in eb_sub

            # keep_tf_tables=False drops freshly created _fused_inc_tf_name and keep_subthreshold=False truncates < -8.0
            rows_trunc = ss_mod._score_unscored_with_splink(
                con_d,
                [{"rec_id": "4", "source_dataset": "src_b", "name": "Charlie", "city": "NYC"}],
                ["src_a"],
                {},
                store=st,
                cfg=None,
                threshold_weight=0.0,
                model_version="v0001",
                is_ms=True,
                uid_cols=("rec_id",),
                src_uid_map={},
                src_canon_map={"src_a": "a", "src_b": "b"},
                keep_tf_tables=False,
                keep_subthreshold=False,
            )
            assert rows_trunc == []
            assert not sqlutil.table_exists(con_d, "_fused_inc_tf_name")
        finally:
            con_d.close()


def test_inc_scoring_find_missing_link_edges_seams(tmp_path: Path) -> None:
    """Cover _find_missing_link_edges cfg/uid_cols resolution, skip_cols, force_rescore rescored_uids_out, and missing_cmp fallback."""
    from fused_engine.cluster.incremental_scoring import splink_score as ss_mod
    from fused_engine.storage.models import ModelVersion

    with ProjectStore(tmp_path / "fml_seams") as st:
        st.initialize_layout("FmlSeams")
        st.write_config(
            {
                **st.read_config(),
                "unique_id_column_name": "cust_pk",
                "sources": [{"name": "SalesA", "alias": "srca", "unique_id_col": "cust_pk"}],
                "comparisons": [
                    {
                        "output_column_name": "name",
                        "comparison_levels": [
                            {"sql_condition": '"name_l" IS NULL OR "name_r" IS NULL', "is_null_level": True},
                            {"sql_condition": '"name_l" = "name_r"', "m_probability": 0.95, "u_probability": 0.01},
                            {"sql_condition": "ELSE", "m_probability": 0.05, "u_probability": 0.99},
                        ],
                    }
                ],
                "blocking": [{"blocking_rule": 'l."name" = r."name"'}],
            }
        )
        with st.uow() as sess:
            sess.add(ModelVersion(version="v0001", kind="em", applied=True, threshold_weight=0.0, settings_json={}))
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE src_SalesA (cust_pk VARCHAR, name VARCHAR); INSERT INTO src_SalesA VALUES ('1', 'Alice')"
            )
            con.execute(
                "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('2', '9', 4.5)"
            )

            # Single-source force_rescore=True: '10' has name -> evaluated; '2' has only cust_pk -> missing_cmp fallback finds ('2', '9')
            rescored_ss: list[tuple[str, str]] = []
            scored_ss: list[tuple[str, str, str, str, str, str, float, float]] = []
            eb_ss = ss_mod._find_missing_link_edges(
                con,
                "scored_pairs",
                [{"cust_pk": "10", "name": "Alice"}, {"cust_pk": "2"}],
                store=st,
                is_ms=False,
                force_rescore=True,
                scored_rows_out=scored_ss,
                rescored_uids_out=rescored_ss,
            )
            assert rescored_ss == [("10", "10")]
            assert eb_ss["2"] == [{"target_uid": "9", "match_weight": 4.5}]
            assert any(r[4] == "10" for r in scored_ss)

            # Multi-source force_rescore=True emits qualified + bare in rescored_uids_out
            rescored_ms: list[tuple[str, str]] = []
            ss_mod._find_missing_link_edges(
                con,
                "scored_pairs",
                [{"cust_pk": "11", "source_dataset": "srca", "name": "Alice"}],
                store=st,
                is_ms=True,
                force_rescore=True,
                rescored_uids_out=rescored_ms,
            )
            assert rescored_ms == [("SalesA:11", "11")]

            # force_rescore=False with is_ms=False and canon map normalizes cmp_to_raw
            con.execute("INSERT INTO scored_pairs VALUES ('SalesA:7', '8', 3.5)")
            eb_cm = ss_mod._find_missing_link_edges(
                con, "scored_pairs", [{"cust_pk": "srca:7"}], store=st, is_ms=False, force_rescore=False
            )
            assert eb_cm["srca:7"] == [{"target_uid": "8", "match_weight": 3.5}]
        finally:
            con.close()


def test_inc_scoring_views_ci_coerce_and_sql_fallback() -> None:
    """Cover _ci_record_val, _coerce_pyarrow_col, _src_col_fallback_expr, and _raw_unscored_attr_names."""
    from fused_engine.cluster.incremental_scoring import views as vw_mod

    row = {"First_Name": "Al", "city__clean": "nyc", "city": "NYC"}
    assert vw_mod._ci_record_val(row, "First_Name") == "Al"
    assert vw_mod._ci_record_val(row, "first_name") == "Al"
    assert vw_mod._ci_record_val(row, "first_name__clean") == "Al"
    assert vw_mod._ci_record_val(row, "city__clean") == "nyc"
    assert vw_mod._ci_record_val(row, "missing") is None

    assert vw_mod._coerce_pyarrow_col([1, None, 2], "VARCHAR") == ["1", None, "2"]
    assert vw_mod._coerce_pyarrow_col([1, 2.5, None], "") == [1, 2.5, None]
    assert vw_mod._coerce_pyarrow_col([1, 2, None], "") == [1, 2, None]
    assert vw_mod._coerce_pyarrow_col([1, "two", None], "") == ["1", "two", None]

    s_lmap = {"name": ("Name", "VARCHAR"), "age": ("age", "BIGINT")}
    assert vw_mod._src_col_fallback_expr("name", "VARCHAR", s_lmap, "n") == 'n."Name" AS "name"'
    assert vw_mod._src_col_fallback_expr("age", "VARCHAR", s_lmap, "n") == 'TRY_CAST(n."age" AS VARCHAR) AS "age"'
    assert vw_mod._src_col_fallback_expr("name__clean", "VARCHAR", s_lmap, "n") == 'n."Name" AS "name__clean"'
    assert vw_mod._src_col_fallback_expr("zip", "VARCHAR", s_lmap, "n") == 'NULL::VARCHAR AS "zip"'

    assert vw_mod._raw_unscored_attr_names(
        [{"unique_id": "1", "source_dataset": "a", "Name": "Al"}, {"name": "Bob", "Age": 30}], "unique_id"
    ) == ["Name", "Age"]


@pytest.mark.parametrize(
    ("settings", "cfg", "is_ms", "n_tables", "expected"),
    [
        ({"link_type": "link_only"}, None, False, 1, "dedupe_only"),
        ({"link_type": "link"}, None, False, 2, "link_only"),
        ({"link_type": "dedupe_only"}, None, False, 2, "dedupe_only"),
        ({"link_type": "dedupe"}, None, True, 1, "link_and_dedupe"),
        ({"link_type": "link"}, None, True, 2, "link_only"),
        ({"link_type": "link_only"}, None, True, 2, "link_only"),
        ({"link_type": "link_and_dedupe"}, None, True, 2, "link_and_dedupe"),
        (None, {"link_mode": "link_only"}, True, 1, "link_only"),
        ({"link_type": 123}, {"link_mode": "link"}, True, 1, "link_only"),
        ({"link_type": 123}, {"link_mode": "link"}, False, 2, "dedupe_only"),
    ],
)
def test_inc_scoring_views_resolve_link_type(
    settings: dict[str, Any] | None, cfg: dict[str, Any] | None, is_ms: bool, n_tables: int, expected: str
) -> None:
    """Parametrized coverage for all _resolve_incremental_link_type branches."""
    from fused_engine.cluster.incremental_scoring import views as vw_mod

    assert vw_mod._resolve_incremental_link_type(settings, cfg, is_ms=is_ms, n_tables=n_tables) == expected


def test_inc_scoring_views_load_model_settings(tmp_path: Path) -> None:
    """Cover _load_incremental_model_settings SQLite hit/miss, __fuse_ stripping, and cfg fallback."""
    from fused_engine.cluster.incremental_scoring import views as vw_mod
    from fused_engine.storage.models import ModelVersion

    cfg_fb = {"comparisons": [{"output_column_name": "name"}], "blocking": ["l.name = r.name"]}
    assert vw_mod._load_incremental_model_settings(None, {"comparisons": [{"output_column_name": "name"}]}, "") == {
        "comparisons": [{"output_column_name": "name"}],
        "blocking_rules_to_generate_predictions": [],
    }
    assert vw_mod._load_incremental_model_settings(None, None, "") is None

    with ProjectStore(tmp_path / "vw_load") as st:
        st.initialize_layout("VwLoad")
        # Empty ModelVersion table falls back to cfg
        res_empty_db = vw_mod._load_incremental_model_settings(st, cfg_fb, "v0099")
        assert res_empty_db is not None
        assert res_empty_db["blocking_rules_to_generate_predictions"] == ["l.name = r.name"]

        with st.uow() as sess:
            sess.add(
                ModelVersion(
                    version="v0001",
                    kind="em",
                    applied=True,
                    threshold_weight=0.0,
                    settings_json={"__fuse_x": 1, "comparisons": [{"output_column_name": "c"}]},
                )
            )
            sess.add(
                ModelVersion(
                    version="v0002", kind="em", applied=False, threshold_weight=0.0, settings_json={"comparisons": []}
                )
            )

        res_act = vw_mod._load_incremental_model_settings(st, cfg_fb, "")
        assert res_act == {"comparisons": [{"output_column_name": "c"}]}
        assert vw_mod._load_incremental_model_settings(st, cfg_fb, "v9999") is None
        res_v2 = vw_mod._load_incremental_model_settings(st, cfg_fb, "v0002")
        assert res_v2 is not None
        assert res_v2["comparisons"] == [{"output_column_name": "name"}]


def test_inc_scoring_views_macros_and_existing_views(tmp_path: Path) -> None:
    """Cover _select_applicable_macros, _maybe_normalize_existing_src_tbl, _unshadowed_src_select_sql, and _build_existing_splink_views."""
    from fused_engine.cluster.incremental_scoring import views as vw_mod

    m_out = {
        "id": "m1",
        "name": "m1",
        "input_column": "name",
        "output_column": "name__clean",
        "steps": [{"type": "lower"}],
    }
    m_chain = {
        "id": "m2",
        "name": "m2",
        "input_column": "name__clean",
        "output_column": "name__up",
        "steps": [{"type": "upper"}],
    }
    m_inplace = {
        "id": "m3",
        "name": "m3",
        "input_column": "city",
        "output_column": "city",
        "steps": [{"type": "lower"}],
    }

    assert vw_mod._select_applicable_macros(None, ["name"], []) == []
    assert vw_mod._select_applicable_macros({"macros": [m_out]}, ["other"], [{"name__clean": "al"}]) == []
    assert [
        m.id
        for m in vw_mod._select_applicable_macros(
            {"macros": [m_out, m_chain, m_inplace]}, ["name", "city"], [{"city": "NYC"}]
        )
    ] == ["m1", "m3", "m2"]

    with ProjectStore(tmp_path / "vw_ex") as st:
        st.initialize_layout("VwEx")
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE src_a (unique_id VARCHAR, __row BIGINT, name VARCHAR); "
                "INSERT INTO src_a VALUES ('1', 0, 'Alice'), ('2', 1, 'Bob'); "
                "CREATE TABLE norm_a (unique_id VARCHAR, name VARCHAR, name__clean VARCHAR); "
                "INSERT INTO norm_a VALUES ('1', 'Alice', 'alice'); "
                "CREATE TABLE src_b (unique_id VARCHAR, source_dataset VARCHAR, name VARCHAR); "
                "INSERT INTO src_b VALUES ('3', 'src_b', 'Carol');"
            )
            cfg_m = {"macros": [m_out], "sources": [{"name": "a", "table": "src_a"}, {"name": "b", "table": "src_b"}]}
            created_tmp: list[str] = []
            assert vw_mod._maybe_normalize_existing_src_tbl(con, st, cfg_m, "norm_a", 0, "t1", created_tmp) == "norm_a"
            assert vw_mod._maybe_normalize_existing_src_tbl(con, st, None, "src_a", 0, "t1", created_tmp) == "src_a"
            norm_src_a = vw_mod._maybe_normalize_existing_src_tbl(con, st, cfg_m, "src_a", 1, "t1", created_tmp)
            assert norm_src_a == "_fused_inc_exn_1_t1"
            assert con.execute(f'SELECT name__clean FROM "{norm_src_a}" ORDER BY unique_id').fetchall() == [
                ("alice",),
                ("bob",),
            ]

            # Empty/missing tables return empty
            assert vw_mod._build_existing_splink_views(
                con, st, ["no_such"], cfg_m, {}, is_ms=False, uid_col="unique_id", tok="t0"
            ) == ({}, {}, [], [])

            # Single-source with 2 tables merges into {"existing": "_fused_inc_ex_all_*"} and includes unshadowed row ('2')
            views_ss, ucols_ss, cr_v_ss, cr_t_ss = vw_mod._build_existing_splink_views(
                con, st, ["norm_a", "src_b"], cfg_m, {"a": "a", "b": "b"}, is_ms=False, uid_col="unique_id", tok="tss"
            )
            assert list(views_ss) == ["existing"]
            rows_ss = sorted(con.execute(f'SELECT unique_id, name__clean FROM "{views_ss["existing"]}"').fetchall())
            assert rows_ss == [("1", "alice"), ("2", "bob"), ("3", "carol")]
            for t in cr_t_ss:
                sqlutil.drop_rel(con, t)
            for v in cr_v_ss:
                con.execute(f'DROP VIEW IF EXISTS "{v}"')

            # Single table (len==1) keeps source key instead of "existing"; duplicate source names get _{idx}
            views_1, _, cr_v_1, cr_t_1 = vw_mod._build_existing_splink_views(
                con, st, ["src_b"], None, {}, is_ms=False, uid_col="unique_id", tok="t1s"
            )
            assert list(views_1) == ["b"]
            views_ms, _, cr_v_ms, cr_t_ms = vw_mod._build_existing_splink_views(
                con, st, ["norm_a", "norm_a"], cfg_m, {"a": "SalesA"}, is_ms=True, uid_col="unique_id", tok="tms"
            )
            assert set(views_ms) == {"SalesA", "SalesA_1"}
            rows_ms = con.execute(
                f'SELECT unique_id, source_dataset FROM "{views_ms["SalesA"]}" ORDER BY unique_id'
            ).fetchall()
            assert rows_ms == [("SalesA:1", "SalesA"), ("SalesA:2", "SalesA")]
            assert (
                vw_mod._unshadowed_src_select_sql(
                    con,
                    st,
                    "src_b",
                    "unique_id",
                    "b",
                    ucols_ss,
                    cfg_m,
                    {},
                    is_ms=False,
                    uid_col="unique_id",
                    tok="tu",
                    idx=0,
                    created_tbls=[],
                )
                is None
            )
            con.execute("CREATE TABLE norm_b AS SELECT unique_id, name FROM src_b")
            assert (
                vw_mod._unshadowed_src_select_sql(
                    con,
                    st,
                    "norm_b",
                    "unique_id",
                    "b",
                    ucols_ss,
                    cfg_m,
                    {},
                    is_ms=False,
                    uid_col="unique_id",
                    tok="tu2",
                    idx=0,
                    created_tbls=[],
                )
                is None
            )
            unsh_no_macro = vw_mod._unshadowed_src_select_sql(
                con,
                st,
                "norm_a",
                "unique_id",
                "a",
                ucols_ss,
                None,
                {},
                is_ms=False,
                uid_col="unique_id",
                tok="tu3",
                idx=0,
                created_tbls=cr_t_ms,
            )
            assert unsh_no_macro is not None
            assert con.execute(unsh_no_macro).fetchall()[0][0] == "2"
            for t in [*cr_t_1, *cr_t_ms]:
                sqlutil.drop_rel(con, t)
            for v in [*cr_v_1, *cr_v_ms]:
                con.execute(f'DROP VIEW IF EXISTS "{v}"')
        finally:
            con.close()


def test_inc_scoring_views_build_new_splink_view() -> None:
    """Cover _build_new_splink_view (SQLNULL->VARCHAR, eff_uid_cols skip, missing uid, macro materialization)."""
    from fused_engine.cluster.incremental_scoring import views as vw_mod

    con = duckdb.connect(":memory:")
    try:
        unscored = [
            {"cust_id": "1", "source_dataset": "src_a", "name": "Alice", "only_null": None},
            {"cust_id": None, "source_dataset": None, "name": "NoUid", "only_null": None},
        ]
        cfg_m = {
            "macros": [
                {
                    "id": "m1",
                    "name": "m1",
                    "input_column": "name",
                    "output_column": "name__clean",
                    "steps": [{"type": "lower"}],
                }
            ]
        }
        vname, raw_name, q_to_raw, eff_union, cr_tbls = vw_mod._build_new_splink_view(
            con,
            unscored,
            {},
            cfg=cfg_m,
            uid_col="unique_id",
            eff_uid_cols=("cust_id",),
            src_uid_map={},
            src_canon_map={"a": "SalesA"},
            is_ms=True,
            tok="bn1",
        )
        assert "cust_id" not in eff_union
        assert eff_union["only_null"][1] == "INTEGER"
        assert q_to_raw == {"SalesA:1": "1", "salesa:1": "1"}
        assert any(t.startswith("norm_") for t in cr_tbls)
        rows = sorted(con.execute(f'SELECT unique_id, source_dataset, name__clean FROM "{vname}"').fetchall())
        assert rows == [("", "delta", "nouid"), ("SalesA:1", "SalesA", "alice")]
        con.execute(f'DROP VIEW IF EXISTS "{vname}"')
        con.unregister(raw_name)
        for t in cr_tbls:
            sqlutil.drop_rel(con, t)
    finally:
        con.close()


def test_wave5_staging_state_version_and_bridge_queries(tmp_path: Path) -> None:
    """Cover staging_state keyword-only seams, version matching, SQLite bridge status/join filters, and use_cmp."""
    from fused_engine.cluster.incremental import staging_state as ss_mod
    from fused_engine.storage.models import BridgeResolution, Job, ModelVersion

    assert (
        ss_mod._sqlite_bridge_matches_version(jparams={"model_version": "v2"}, canon_mv="v0001", is_active=True)
        is False
    )
    assert ss_mod._sqlite_bridge_matches_version({"model_version": "0001"}, "v0001", is_active=False) is True
    assert ss_mod._sqlite_bridge_matches_version({"model_version": "v2"}, "v0001", is_active=False) is False
    assert ss_mod._sqlite_bridge_matches_version({"model_version": "v1"}, "v0002", is_active=False) is False

    with ProjectStore(tmp_path / "wave5_ss") as st:
        st.initialize_layout("Wave5SS")
        with st.uow() as sess:
            sess.add_all(
                [
                    ModelVersion(version="v0001", kind="em", applied=False, threshold_weight=0.0, settings_json={}),
                    ModelVersion(version="v0002", kind="em", applied=False, threshold_weight=0.0, settings_json={}),
                    ModelVersion(version="v0003", kind="em", applied=True, threshold_weight=0.0, settings_json={}),
                    Job(id="j1", kind="incremental_match", status="done", params_json={"model_version": "v0001"}),
                    Job(id="j2", kind="incremental_match", status="done", params_json={"model_version": "v0002"}),
                ]
            )
            sess.flush()
            sess.add_all(
                [
                    BridgeResolution(uid="b_app", src="SrcA", status="approved", incremental_job_id="j1"),
                    BridgeResolution(uid="b_rej", src="SrcA", status="rejected", incremental_job_id="j1"),
                    BridgeResolution(uid="b1", src="SrcA", status="pending", incremental_job_id="j1"),
                    BridgeResolution(uid="b2", src="SrcA", status="pending", incremental_job_id="j2"),
                    BridgeResolution(uid="SrcA:b3", src="SrcA", status="pending", incremental_job_id="j1"),
                ]
            )
        con = st.get_duckdb_cursor()
        try:
            ss_mod._stage_pending_bridge_uids(
                con=con, bridges=[{"uid": "SrcA:9", "src": None}], src_canon_map={}, is_ms=True
            )
            assert ss_mod._load_pending_bridge_uids(
                con=con, store=None, clusters_table="clusters", model_version="v0001", src_canon_map={}, is_ms=True
            ) == {"SrcA:9", "srca:9"}
            assert ss_mod._load_pending_bridge_uids(
                con=con,
                store=None,
                clusters_table="clusters",
                model_version="v0001",
                src_canon_map={"srca": "SalesA"},
                is_ms=False,
            ) == {"SrcA:9", "salesa:9"}
            assert ss_mod._load_pending_bridge_uids(
                con=con, store=None, clusters_table="clusters", model_version="v0001", src_canon_map={}, is_ms=False
            ) == {"SrcA:9"}

            con.execute("DROP TABLE _fused_inc_bridge_uids")
            out_v1 = ss_mod._load_pending_bridge_uids(
                con=con, store=st, clusters_table="clusters", model_version="v0001", src_canon_map={}, is_ms=True
            )
            assert out_v1 == {"SrcA:b1", "srca:b1", "SrcA:b3", "srca:b3"}
            out_v2 = ss_mod._load_pending_bridge_uids(
                con=con, store=st, clusters_table="clusters", model_version="v0002", src_canon_map={}, is_ms=True
            )
            assert out_v2 == {"SrcA:b2", "srca:b2"}
            out_ss = ss_mod._load_pending_bridge_uids(
                con=con, store=st, clusters_table="clusters", model_version="v0001", src_canon_map={}, is_ms=False
            )
            assert "srca:b3" not in out_ss
            assert "SrcA:b3" in out_ss
        finally:
            con.close()


def test_wave5_staging_state_new_cids_and_targets() -> None:
    """Cover _stage_in_job_new_cids status filter and _stage_unpersisted_incremental active targets."""
    from fused_engine.cluster.incremental import staging_state as ss_mod

    con = duckdb.connect(":memory:")
    try:
        ss_mod._stage_in_job_new_cids(
            con,
            [
                {"unique_id": "b1", "cluster_id": "b1", "status": "bridge_pending"},
                {"unique_id": "s1", "cluster_id": "s1", "status": "singleton"},
            ],
        )
        assert ss_mod._load_in_job_new_cids(con) == {"s1"}

        for cl_tbl in ("clusters_v2", "cl_a"):
            con.execute("DROP VIEW IF EXISTS clusters; DROP TABLE IF EXISTS clusters")
            con.execute(f"DROP VIEW IF EXISTS {cl_tbl}; DROP TABLE IF EXISTS {cl_tbl}")
            con.execute(
                f"CREATE TABLE {cl_tbl} (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO {cl_tbl} VALUES ('c0', 'u0')"
            )
            ss_mod._stage_unpersisted_incremental(
                con=con,
                assigned=[{"unique_id": "u1", "cluster_id": "c1", "status": "singleton"}],
                bridges=[],
                clusters_table=cl_tbl,
                src_canon_map={},
                is_ms=False,
                update_active=True,
            )
            assert sorted(con.execute("SELECT unique_id FROM clusters").fetchall()) == [("u0",), ("u1",)]
    finally:
        con.close()


def test_wave5_partition_fetch_and_prepare_records() -> None:
    """Cover partition._fetch_existing_clusters_for_targets and partition._prepare_records edge cases."""
    from fused_engine.cluster.incremental import partition as pt_mod

    con = duckdb.connect(":memory:")
    try:
        assert (
            pt_mod._fetch_existing_clusters_for_targets(
                con=con,
                clusters_table="missing_cl",
                new_records=[{"unique_id": "u1", "candidate_links": [{"target_uid": "t1"}]}],
                edges_by_uid={},
            )
            == {}
        )
        con.execute(
            "CREATE TABLE cl_bare (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO cl_bare VALUES ('c1', '1'), ('c_t', 't1'), ('c_ex', 't_extra');"
        )
        # Default is_ms=False keeps bare '1' and excludes self-target; shared t1 across recs & edges; extra_targets kept
        res_def = pt_mod._fetch_existing_clusters_for_targets(
            con,
            "cl_bare",
            [
                {
                    "unique_id": "1",
                    "source_dataset": "src_a",
                    "candidate_links": [{"target_uid": "t1"}, {"target_uid": "t_extra"}],
                }
            ],
            {"1": [{"target_uid": "t1"}]},
            extra_targets={"t_extra"},
        )
        assert res_def == {"t1": "c_t", "t_extra": "c_ex"}
        res_ex = pt_mod._fetch_existing_clusters_for_targets(con, "cl_bare", [], {}, extra_targets={"t_extra"})
        assert res_ex == {"t_extra": "c_ex"}

        # Mixed-case canon map + pending_bridge_uids + is_ms=True vs is_ms=False
        con.execute(
            "CREATE TABLE cl_ms (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO cl_ms VALUES ('c_sa', 'SalesA:1'), ('c_b', 'SrcB:2'), ('c_p', 'SrcA:9');"
        )
        res_ms = pt_mod._fetch_existing_clusters_for_targets(
            con=con,
            clusters_table="cl_ms",
            new_records=[
                {
                    "unique_id": "1",
                    "source_dataset": "SrcA",
                    "candidate_links": [{"target_uid": "srca:1"}, {"target_uid": "srca:9"}, {"target_uid": "srcb:2"}],
                }
            ],
            edges_by_uid={},
            is_ms=True,
            pending_bridge_uids={"SrcA:9"},
        )
        assert res_ms == {"srcb:2": "c_b"}
        res_cm = pt_mod._fetch_existing_clusters_for_targets(
            con=con,
            clusters_table="cl_ms",
            new_records=[],
            edges_by_uid={"x": [{"target_uid": "salesa:1"}]},
            is_ms=False,
            source_canon_map={"a": "SalesA"},
        )
        assert res_cm == {"salesa:1": "c_sa"}
    finally:
        con.close()

    # _prepare_records source_uid_map, default_uid_lowers, uuid[:8], blank rec_src, qual_u < raw_u, and identity
    prep1 = pt_mod._prepare_records(
        [
            {"source_dataset": "c", "a_id": "keep_a", "ext_id": "10", "id": "orig_id"},
            {"source_dataset": "   ", "ext_id": None, "id": None},
        ],
        is_ms=True,
        uid_cols=("a_id", "ext_id", "id"),
        source_uid_map={"a": "a_id"},
    )
    assert (prep1[0]["a_id"], prep1[0]["ext_id"], prep1[0]["id"], prep1[0]["unique_id"]) == (
        "keep_a",
        "c:10",
        "c:10",
        "c:10",
    )
    assert prep1[1]["id"] is None
    assert len(prep1[1]["unique_id"]) == 8

    prep_blank_ss = pt_mod._prepare_records(
        [{"source_dataset": "   ", "ext_id": None, "id": None}],
        is_ms=False,
        uid_cols=("ext_id",),
        source_uid_map={"a": "a_id"},
    )
    assert prep_blank_ss[0]["id"] is None
    assert len(prep_blank_ss[0]["unique_id"]) == 8

    prep_lt = pt_mod._prepare_records(
        [{"source_dataset": "a", "ext_id": "z", "id": "orig_id"}], is_ms=True, uid_cols=("ext_id", "id")
    )
    assert (prep_lt[0]["ext_id"], prep_lt[0]["id"]) == ("a:z", "a:z")

    rec_id = {"unique_id": "a:1", "id": "keep"}
    prep_same = pt_mod._prepare_records([rec_id], is_ms=False, source_canon_map={"a": "a"})
    assert prep_same[0] is rec_id
    assert prep_same[0]["id"] == "keep"


def test_wave5_partition_links_and_adj_seams() -> None:
    """Cover _link_cluster_id, _matched_cluster_weights_for_links, bridge/cl helpers, _build_batch_adj, and _merge_ml_links_into_qual."""
    from fused_engine.cluster.incremental import partition as pt_mod

    assert pt_mod._link_cluster_id({"target_uid": "SrcA:1"}, {}, {"srca:1": "c1"}, {}, is_ms=True) == "c1"
    assert pt_mod._link_cluster_id({"target_uid": "SrcA:1"}, {}, {"srca:1": "c1"}, {}, is_ms=False) is None
    assert (
        pt_mod._link_cluster_id({"target_uid": "SalesA:1"}, {}, {"salesa:1": "c1"}, {"a": "SalesA"}, is_ms=False)
        == "c1"
    )

    w_map = pt_mod._matched_cluster_weights_for_links(
        [{"target_uid": "u1", "match_weight": None}, {"target_uid": "u2", "match_weight": 1.23456}],
        {"u1": "c1", "u2": "c2"},
        {},
        {},
        is_ms=False,
    )
    assert w_map == {"c1": 0.0, "c2": 1.2346}

    assert (
        pt_mod._is_bridge_target_link(lnk={"target_uid": None}, bridge_uids={"b1"}, src_canon_map={}, is_ms=True)
        is False
    )
    assert (
        pt_mod._is_bridge_target_link(
            lnk={"target_uid": "SrcA:1"}, bridge_uids={"srca:1"}, src_canon_map={}, is_ms=True
        )
        is True
    )
    assert (
        pt_mod._is_bridge_target_link(
            lnk={"target_uid": "SalesA:1"}, bridge_uids={"salesa:1"}, src_canon_map={"a": "SalesA"}, is_ms=False
        )
        is True
    )

    b_item = pt_mod._build_bridge_item(
        uid="a:1",
        rec={},
        qual=[{"target_uid": "t1", "match_weight": 1.23456}],
        matched=["c1", "c2", "c3"],
        src_canon_map={},
        model_version="v1",
        match_weights={"c1": 1.23456, "c2": 2.34567},
    )
    assert (b_item["src"], b_item["cluster_id_a"], b_item["cluster_id_b"]) == ("delta", "c1", "c2")
    assert b_item["match_weights"] == {"c1": 1.2346, "c2": 2.3457}

    assert pt_mod._pair_key_cmp(u="a", v="b", src_canon_map={}, is_ms=False) == ("a", "b")
    assert (
        pt_mod._is_cl_link(uid="a", lnk={"target_uid": None}, cl_keys={("a", "b")}, src_canon_map={}, is_ms=False)
        is False
    )

    q_links = pt_mod._qualifying_record_links(
        uid="u0",
        cand_links=[{"target_uid": "cl1", "match_weight": 2.0}, {"target_uid": "u2", "match_weight": 1.0}],
        src_canon_map={},
        is_ms=False,
        is_link_only=False,
        threshold_weight=1.0,
        cl_keys={("cl1", "u0")},
    )
    assert q_links == [{"target_uid": "u2", "match_weight": 1.0}]

    adj_nc: list[set[int]] = [set(), set(), set()]
    pt_mod._link_shared_new_cids(adj_nc, [{"c1"}, {"c1"}, {"c1"}])
    assert (0 not in adj_nc[0], 0 in adj_nc[1], 0 in adj_nc[2]) == (True, True, True)

    staged_ms: list[tuple[dict[str, Any], str, list[dict[str, Any]], dict[str, float]]] = [
        ({}, "SrcA:1", [{"target_uid": None}, {"target_uid": "srca:1"}, {"target_uid": "srca:2"}], {}),
        ({}, "SrcA:2", [{"target_uid": "srca:1"}], {}),
    ]
    adj_ms = pt_mod._build_batch_adj(staged=staged_ms, src_canon_map={}, is_ms=True)
    assert adj_ms == [{1}, {0}]
    assert pt_mod._build_batch_adj(staged=staged_ms, src_canon_map={}, is_ms=False) == [set(), set()]
    staged_260: list[tuple[dict[str, Any], str, list[dict[str, Any]], dict[str, float]]] = [
        ({}, f"u{i}", [], {}) for i in range(260)
    ]
    staged_260[257] = ({}, "u257", [{"target_uid": "u257"}, {"target_uid": "u258"}], {})
    adj_260 = pt_mod._build_batch_adj(staged=staged_260, src_canon_map={}, is_ms=False)
    assert (257 not in adj_260[257], 258 in adj_260[257]) == (True, True)

    comp_staged: list[tuple[dict[str, Any], str, list[dict[str, Any]], dict[str, float]]] = [
        ({}, "u0", [{"target_uid": "u1"}], {"c1": 2.0}),
        ({}, "u1", [{"target_uid": "u0"}], {}),
        ({}, "u2", [], {"c1": 2.0, "c2": 3.0}),
    ]
    b_comps = pt_mod._find_batch_bridge_components(staged=comp_staged, src_canon_map={}, is_ms=False)
    assert 2 in b_comps

    merged = pt_mod._merge_ml_links_into_qual(
        uid="u0",
        qual=[{"target_uid": None}, {"target_uid": "u1"}],
        ml_links=[
            {"target_uid": "b1"},
            {"target_uid": "cl1"},
            {"target_uid": None},
            {"target_uid": "u1"},
            {"target_uid": "u2"},
        ],
        src_canon_map={},
        is_ms=False,
        bridge_uids={"b1"},
        cl_keys={("cl1", "u0")},
    )
    assert [m["target_uid"] for m in merged] == [None, "u1", "u2"]
    assert [
        m["target_uid"]
        for m in pt_mod._merge_ml_links_into_qual(
            uid="u0",
            qual=[],
            ml_links=[{"target_uid": "u2"}],
            src_canon_map={},
            is_ms=False,
            bridge_uids={"b1"},
            cl_keys=set(),
        )
    ] == ["u2"]


def test_wave5_partition_stage_targets_subthreshold_and_full() -> None:
    """Cover _stage_partition_inputs, _collect_in_batch_targets, _subthreshold_record_links, and _partition_incremental_records."""
    from fused_engine.cluster.incremental import partition as pt_mod

    staged_ci, _ = pt_mod._stage_partition_inputs(
        recs=[
            {
                "unique_id": "1",
                "source_dataset": "SrcA",
                "candidate_links": [{"target_uid": "srca:9", "match_weight": 2.0}],
            }
        ],
        edges_by_uid={},
        existing_cl={"SrcA:9": "c1"},
        uid_cols=(),
        src_uid_map={},
        src_canon_map={},
        is_ms=True,
        is_link_only=False,
        threshold_weight=0.0,
        bridge_uids=set(),
        in_job_new_cids=set(),
        ml_links_by_uid=None,
    )
    assert staged_ci[0][3] == {"c1": 2.0}
    staged_no_ci, _ = pt_mod._stage_partition_inputs(
        recs=[{"unique_id": "u1", "candidate_links": [{"target_uid": "srca:9", "match_weight": 2.0}]}],
        edges_by_uid={},
        existing_cl={"SrcA:9": "c1"},
        uid_cols=(),
        src_uid_map={},
        src_canon_map={},
        is_ms=False,
        is_link_only=False,
        threshold_weight=0.0,
        bridge_uids=set(),
        in_job_new_cids=set(),
    )
    assert staged_no_ci[0][3] == {}

    tgt_staged: list[tuple[dict[str, Any], str, list[dict[str, Any]], dict[str, float]]] = [
        ({}, "u0", [{"target_uid": "b1"}, {"target_uid": "skip_t"}], {}),
        ({}, "u1", [{"target_uid": None}, {"target_uid": "b1"}, {"target_uid": "t1"}], {}),
    ]
    assert pt_mod._collect_in_batch_targets(
        staged=tgt_staged, bridge_comp_w={0: {"c1": 1.0}}, bridge_uids={"b1"}, src_canon_map={}, is_ms=False
    ) == {"t1"}

    sub = pt_mod._subthreshold_record_links(
        recs=[
            {"name": "no_uid"},
            {
                "unique_id": "a:1",
                "source_dataset": "a",
                "candidate_links": [
                    {"target_uid": None, "match_weight": -1.0},
                    {"target_uid": "a:2", "match_weight": -1.0},
                    {"target_uid": "b:1", "match_weight": -1.0},
                    {"target_uid": "b:2", "match_weight": 0.0},
                    {"target_uid": "b:3", "match_weight": 2.0},
                    {"target_uid": "b:br", "match_weight": -2.0},
                ],
            },
        ],
        edges_by_uid={},
        uid_cols=(),
        src_uid_map={},
        src_canon_map={},
        is_ms=True,
        is_link_only=True,
        threshold_weight=0.0,
        bridge_uids={"b:br"},
    )
    assert sub == {"a:1": [{"target_uid": "b:1", "match_weight": -1.0}]}
    sub_all = pt_mod._subthreshold_record_links(
        recs=[
            {
                "unique_id": "a:1",
                "source_dataset": "a",
                "candidate_links": [{"target_uid": "a:2", "match_weight": -1.0}],
            }
        ],
        edges_by_uid={},
        uid_cols=(),
        src_uid_map={},
        src_canon_map={},
        is_ms=True,
        is_link_only=False,
        threshold_weight=0.0,
        bridge_uids=set(),
    )
    assert sub_all == {"a:1": [{"target_uid": "a:2", "match_weight": -1.0}]}

    # Default is_link_only=False keeps same-source; bridge_comp_w adds bridge_uids; rescored_prior_uids keeps node in sg_records
    ass_p, br_p, _, sg_p = pt_mod._partition_incremental_records(
        [
            {
                "unique_id": "a:b0",
                "source_dataset": "a",
                "candidate_links": [
                    {"target_uid": "a:10", "match_weight": 2.0},
                    {"target_uid": "b:20", "match_weight": 2.0},
                ],
            },
            {
                "unique_id": "a:r1",
                "source_dataset": "a",
                "candidate_links": [{"target_uid": "a:b0", "match_weight": 2.0}],
            },
            {
                "unique_id": "a:r2",
                "source_dataset": "a",
                "candidate_links": [{"target_uid": "a:10", "match_weight": 2.0}],
            },
            {"unique_id": "a:r_res", "source_dataset": "a"},
            {"unique_id": "a:s_alone", "source_dataset": "a"},
        ],
        {},
        {"a:10": "c1", "b:20": "c2"},
        (),
        {},
        {},
        is_ms=True,
        threshold_weight=0.0,
        model_version="v1",
        rescored_prior_uids={"a:r_res"},
    )
    assert len(br_p) == 2
    assert [a["unique_id"] for a in ass_p if a["status"] == "singleton"] == ["a:s_alone"]
    assert {u for u, _ in sg_p} == {"a:r2", "a:r_res"}


def test_wave5_coordinator_helpers_and_collisions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover coordinator helper keyword-only seams, collision checks, early ML/CL, and bridge refresh."""
    from fused_engine.cluster.incremental import coordinator as co_mod
    from fused_engine.storage.models import ModelVersion

    assert co_mod._is_incremental_link_only(store=None, cfg=None, model_version="v1", is_ms=False) is False

    con = duckdb.connect(":memory:")
    try:
        assert (
            co_mod._fetch_prior_clusters_for_uids(
                con=con, clusters_table="missing_cl", rescored_pairs=[("u1", "u1")], is_ms=False, source_canon_map=None
            )
            == {}
        )
        con.execute(
            "CREATE TABLE cl_c (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO cl_c VALUES ('c1', 'SrcA:1'), ('c1__s2', 'other')"
        )
        assert co_mod._fetch_prior_clusters_for_uids(
            con=con, clusters_table="cl_c", rescored_pairs=[("srca:1", "1")], is_ms=True, source_canon_map=None
        ) == {"srca:1": "c1"}

        assert co_mod._resolve_non_subgraph_cid_collisions(
            con=con,
            clusters_table="missing_cl",
            assigned=[{"unique_id": "u1", "cluster_id": "c1", "status": "singleton"}],
            touched_cids=set(),
            is_ms=False,
            source_canon_map=None,
        ) == {"c1"}

        non_intern_bp = "".join(["bridge", "_pending"])
        items = [
            {"unique_id": "srca:1", "cluster_id": "c1", "status": "singleton"},
            {"unique_id": "u_s", "cluster_id": "c1", "status": "singleton"},
            {"unique_id": "u_a", "cluster_id": "c1", "status": "active"},
            {"unique_id": "u_o", "cluster_id": "c1", "status": "singleton"},
            {"unique_id": "u_bp", "cluster_id": "c1", "status": non_intern_bp},
        ]
        # Item 0 alone keeps c1 when matched via use_cmp=True; item 1/2 alone with touched_cids={"c1"} keep c1
        assert co_mod._resolve_non_subgraph_cid_collisions(
            con, "cl_c", [dict(items[0])], set(), is_ms=True, source_canon_map=None
        ) == {"c1"}
        assert co_mod._resolve_non_subgraph_cid_collisions(
            con, "missing_cl", [dict(items[1]), dict(items[2])], {"c1"}, is_ms=False, source_canon_map=None
        ) == {"c1", "c1__s1"}
        # Collide on c1 (used_cids), c1__s1 (touched_cids), c1__s2 (cid_owners), c1__s3 (all 3) -> c1__s4
        con.execute("INSERT INTO cl_c VALUES ('c1__s3', 'z')")
        ass_col = [
            {"unique_id": "u0", "cluster_id": "c1", "status": "singleton"},
            {"unique_id": "u1", "cluster_id": "c1", "status": non_intern_bp},
        ]
        used = co_mod._resolve_non_subgraph_cid_collisions(
            con, "cl_c", ass_col, {"c1__s1", "c1__s3"}, is_ms=False, source_canon_map=None
        )
        assert used == {"c1__s4", "c1__s5"}
    finally:
        con.close()

    with ProjectStore(tmp_path / "coord_mlcl") as st:
        st.initialize_layout("CoordMlcl")
        with st.uow() as sess:
            sess.add(ModelVersion(version="v0001", kind="em", applied=True, threshold_weight=0.0, settings_json={}))
        co_mod._validate_explicit_incremental_model_version(st, "")
        with st.uow() as sess:
            sess.add(LabelSet(id="ls1", name="default", kind="manual"))
            sess.flush()
            sess.add_all(
                [
                    Label(
                        label_set_id="ls1",
                        uid_l="b",
                        src_l="default",
                        uid_r="a",
                        src_r="default",
                        clerical_match_score=0.0,
                        reviewer="h",
                        queue_source="manual",
                    ),
                    Label(
                        label_set_id="ls1",
                        uid_l="a",
                        src_l="default",
                        uid_r="a",
                        src_r="default",
                        clerical_match_score=1.0,
                        reviewer="h",
                        queue_source="manual",
                    ),
                    Label(
                        label_set_id="ls1",
                        uid_l="u1",
                        src_l="default",
                        uid_r="".join(["u", "1"]),
                        src_r="default",
                        clerical_match_score=1.0,
                        reviewer="h",
                        queue_source="manual",
                    ),
                    Label(
                        label_set_id="ls1",
                        uid_l="c",
                        src_l="default",
                        uid_r="d",
                        src_r="default",
                        clerical_match_score=1.0,
                        reviewer="h",
                        queue_source="manual",
                    ),
                    Label(
                        label_set_id="ls1",
                        uid_l="u1",
                        src_l="default",
                        uid_r="u2",
                        src_r="default",
                        clerical_match_score=1.0,
                        reviewer="h",
                        queue_source="manual",
                    ),
                ]
            )
        recs_ml = [{"unique_id": "u1"}]
        _, cl_k, ml_by_u, _ = co_mod._load_early_mlcl_for_batch(
            store=st,
            recs=recs_ml,
            uid_cols=(),
            src_uid_map={},
            src_canon_map={},
            is_ms=False,
            use_sbl=False,
            threshold_weight=0.5,
            cfg=None,
        )
        assert cl_k == {("a", "b")}
        assert ml_by_u == {"u1": [{"target_uid": "u2", "match_weight": 100000.5}]}
        _, _, ml_neg, _ = co_mod._load_early_mlcl_for_batch(
            store=st,
            recs=recs_ml,
            uid_cols=(),
            src_uid_map={},
            src_canon_map={},
            is_ms=False,
            use_sbl=False,
            threshold_weight=-2.0,
            cfg=None,
        )
        assert ml_neg["u1"][0]["match_weight"] == 100000.0
        monkeypatch.setattr(
            "fused_engine.cluster.runner.resolve_store_mlcl_pairs",
            lambda *a, **kw: ([("b", "a")], [("a", "a"), ("b", "a"), ("u1", "u2")]),
        )
        _, _, ml_ba, _ = co_mod._load_early_mlcl_for_batch(
            store=st,
            recs=[{"unique_id": "b"}, {"unique_id": "u1"}],
            uid_cols=(),
            src_uid_map={},
            src_canon_map={},
            is_ms=False,
            use_sbl=False,
            threshold_weight=0.0,
            cfg=None,
        )
        assert ml_ba == {"u1": [{"target_uid": "u2", "match_weight": 100000.0}]}
        monkeypatch.setattr("fused_engine.cluster.runner.resolve_store_mlcl_pairs", lambda *a, **kw: ([], [("b", "a")]))
        _, _, ml_ba2, _ = co_mod._load_early_mlcl_for_batch(
            store=st,
            recs=[{"unique_id": "b"}],
            uid_cols=(),
            src_uid_map={},
            src_canon_map={},
            is_ms=False,
            use_sbl=False,
            threshold_weight=0.0,
            cfg=None,
        )
        assert ml_ba2 == {"b": [{"target_uid": "a", "match_weight": 100000.0}]}

    # _refresh_bridges_after_rescore: 3 clusters rounded to 4 decimals + collapsed non-bridge (mw is None) + len(mw)==1
    bridges_ref: list[dict[str, Any]] = [
        {
            "uid": "b1",
            "src": None,
            "candidate_cluster_ids": ["c1", "c2"],
            "match_weights": {},
            "cluster_id_a": "c1",
            "cluster_id_b": "c2",
        },
        {
            "uid": "b2",
            "src": None,
            "candidate_cluster_ids": ["c1", "c2"],
            "match_weights": {},
            "cluster_id_a": "c1",
            "cluster_id_b": "c2",
        },
    ]
    co_mod._refresh_bridges_after_rescore(
        bridges=bridges_ref,
        recs=[
            {
                "unique_id": "b1",
                "candidate_links": [
                    {"target_uid": "x1", "match_weight": 1.12345},
                    {"target_uid": "x2", "match_weight": 2.34567},
                    {"target_uid": "x3", "match_weight": 3.0},
                ],
            },
            {"unique_id": "b2", "candidate_links": [{"target_uid": "x1", "match_weight": 1.0}]},
        ],
        edges_by_uid={},
        existing_cl={"x1": "c1", "x2": "c2", "x3": "c3"},
        sg_ass=[],
        uid_cols=(),
        src_uid_map={},
        src_canon_map={},
        is_ms=False,
        is_link_only=False,
        threshold_weight=0.0,
        pending_bridge_uids=set(),
        in_job_new_cids=set(),
    )
    assert bridges_ref[0]["candidate_cluster_ids"] == ["c1", "c2", "c3"]
    assert bridges_ref[0]["match_weights"]["c1"] == 1.1235
    monkeypatch.setattr(co_mod, "_find_batch_bridge_components", lambda *a, **kw: {0: {"c1": 1.0}})
    b_one = [
        {
            "uid": "b1",
            "src": None,
            "candidate_cluster_ids": ["c1", "c2"],
            "match_weights": {"c1": 1.0, "c2": 2.0},
            "cluster_id_a": "c1",
            "cluster_id_b": "c2",
        }
    ]
    co_mod._refresh_bridges_after_rescore(
        bridges=b_one,
        recs=[{"unique_id": "b1"}],
        edges_by_uid={},
        existing_cl={},
        sg_ass=[],
        uid_cols=(),
        src_uid_map={},
        src_canon_map={},
        is_ms=False,
        is_link_only=False,
        threshold_weight=0.0,
        pending_bridge_uids=set(),
        in_job_new_cids=set(),
    )
    assert b_one[0]["candidate_cluster_ids"] == ["c1", "c2"]


def test_wave5_coordinator_match_subgraph_seams(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover match_incremental_subgraph defaults, method gates, rescored collisions, br_exclude, and empty persist."""
    from fused_engine.cluster.incremental import coordinator as co_mod

    with ProjectStore(tmp_path / "coord_sub") as st:
        st.initialize_layout("CoordSub")
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
                "INSERT INTO clusters VALUES ('c1', 'x1'), ('c2', 'x2'), ('c_prior', 'u_res'), ('c_both', 'u_both'), ('c_t', 'x_t'); "
                "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
                "INSERT INTO scored_pairs VALUES ('u_res', 'x1', 4.0, 0.94);"
            )
            # Default threshold_weight=0.0: 0.5 joins, -0.5 is singleton
            r_def = co_mod.match_incremental_subgraph(
                con=con, store=st, new_records=[_lnk("n_pos", ("x1", 0.5)), _lnk("n_neg", ("x1", -0.5))], persist=False
            )
            by_u = {a["unique_id"]: a for a in r_def["assigned"]}
            assert by_u["n_pos"]["status"] == "joined"
            assert by_u["n_neg"]["status"] == "singleton"

            # method="connected_components" queues bridge; non-interned "single_best_links" skips bridge; neither triggers correlation
            r_cc = co_mod.match_incremental_subgraph(
                con=con,
                store=st,
                new_records=[_lnk("br_m", ("x1", 2.0), ("x2", 2.0))],
                method="connected_components",
                persist=False,
            )
            assert len(r_cc["bridges_queued"]) == 1
            r_sbl = co_mod.match_incremental_subgraph(
                con=con,
                store=st,
                new_records=[_lnk("br_sbl", ("x1", 2.0), ("x2", 2.0))],
                method="".join(["single_best", "_links"]),
                persist=False,
            )
            assert r_sbl["bridges_queued"] == []

            # force_rescore rescored_prior_cids collision with touched_cids | rescored_prior_cids
            r_col = co_mod.match_incremental_subgraph(
                con=con,
                store=st,
                new_records=[
                    {"unique_id": "u_res", "candidate_links": []},
                    {"unique_id": "u_both", "candidate_links": []},
                    _lnk("b_touch", ("x_t", 2.0), ("u_both", 2.0)),
                    _lnk("c_prior", ("x1", 2.0), ("x2", 2.0)),
                    _lnk("c_both", ("x1", 2.0), ("x2", 2.0)),
                ],
                force_rescore=True,
                persist=False,
            )
            col_by_u = {a["unique_id"]: a["cluster_id"] for a in r_col["assigned"]}
            assert col_by_u["c_prior"] != "c_prior"
            assert col_by_u["c_both"] != "c_both"
        finally:
            con.close()

    with ProjectStore(tmp_path / "coord_excl") as st_e:
        st_e.initialize_layout("CoordExcl")
        st_e.write_config(
            {
                **st_e.read_config(),
                "link_mode": "link_and_dedupe",
                "sources": [{"name": "SalesA", "alias": "a"}, {"name": "SalesB", "alias": "b"}],
            }
        )
        con_e = st_e.get_duckdb_cursor()
        try:
            con_e.execute(
                "CREATE TABLE src_SalesA (unique_id VARCHAR, name VARCHAR); "
                "CREATE TABLE src_SalesB (unique_id VARCHAR, name VARCHAR); "
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
                "INSERT INTO clusters VALUES ('c1', 'SalesA:x1'), ('c2', 'SalesB:x2'); "
                "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE);"
            )
            from fused_engine.cluster.incremental_subgraph import recluster as _recl_mod

            seen_sg: list[tuple[set[str], dict[str, Any] | None]] = []
            orig_recl = _recl_mod._recluster_induced_subgraph

            def _spy_recl(*a: Any, **kw: Any) -> Any:
                seen_sg.append((set(kw["exclude_nodes"]), kw["neg_links_by_uid"]))
                return orig_recl(*a, **kw)

            monkeypatch.setattr(co_mod, "_recluster_induced_subgraph", _spy_recl)
            monkeypatch.setattr(co_mod, "_load_pending_bridge_uids", lambda *a, **kw: {"SalesA:pb1", "salesa:pb1"})
            co_mod.match_incremental_subgraph(
                con=con_e,
                store=st_e,
                new_records=[
                    {"unique_id": "s1", "source_dataset": "a", "candidate_links": []},
                    {
                        "unique_id": "b1",
                        "source_dataset": "a",
                        "candidate_links": [
                            {"target_uid": "SalesA:x1", "match_weight": 2.0},
                            {"target_uid": "SalesB:x2", "match_weight": 2.0},
                        ],
                    },
                    {
                        "unique_id": "x_new",
                        "source_dataset": "a",
                        "candidate_links": [
                            {"target_uid": "SalesA:x1", "match_weight": 2.0},
                            {"target_uid": "SalesA:s1", "match_weight": -2.0},
                            {"target_uid": "SalesA:b1", "match_weight": -2.0},
                            {"target_uid": "SalesA:pb1", "match_weight": -2.0},
                        ],
                    },
                ],
                method="correlation_clustering",
                persist=False,
            )
            excl, neg = seen_sg[0]
            assert "SalesA:b1" in excl
            assert "SalesA:s1" not in excl
            assert neg is not None
            neg_targets = {it["target_uid"] for it in neg["SalesA:x_new"]}
            assert neg_targets == {"SalesA:s1"}

            # Empty new_records with persist=True still persists clusters parquet (force_clusters_persist=True)
            co_mod.match_incremental_subgraph(con=con_e, store=st_e, new_records=[], persist=True)
            assert (st_e.project_dir / "cache" / "clusters_v0001.parquet").is_file()
        finally:
            con_e.close()


def test_wave5_scoring_splink_score_tf_seams(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover splink_score TF lookup creation and column filtering seams."""
    import importlib

    from fused_engine.cluster.incremental_scoring import splink_score as ss_mod

    _c = importlib.import_module("fused_engine.splink_layer._compat")

    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE src_a (unique_id VARCHAR, name VARCHAR); INSERT INTO src_a VALUES ('1', 'Alice')")
        con.execute("CREATE TABLE nv (unique_id VARCHAR, name VARCHAR); INSERT INTO nv VALUES ('2', 'Bob')")
        assert (
            ss_mod._create_inc_tf_temp_table(
                con=con, ex_views={}, col="name", tf_view="tf_name", tmp_tf="tmp_tf_name", extra_views=("nv",)
            )
            is True
        )

        class _FakeLinker:
            def __init__(self, cols: list[str]) -> None:
                self._cols = cols

        monkeypatch.setattr(_c, "linker_tf_column_names", lambda _lnk: ["bad col!", "name"])
        reg_cols: list[str] = []

        def _reg_tf(_l: Any, _c2: Any, tbl: str, col: str) -> str:
            reg_cols.append(col)
            return tbl

        monkeypatch.setattr(_c, "register_linker_tf_lookup", _reg_tf)
        con.execute("DROP TABLE tmp_tf_name")
        tmp_tf_list: list[str] = []
        ss_mod._ensure_incremental_tf_lookups(
            con=con, linker=_FakeLinker([]), ex_views={}, tf_sdfs=[], temp_tf_tbls=tmp_tf_list, new_view="nv"
        )
        assert reg_cols == ["name"]
        assert tmp_tf_list == ["_fused_inc_tf_name"]
        con.execute("DROP TABLE _fused_inc_tf_name")
        ss_mod._ensure_incremental_tf_lookups(
            con=con,
            linker=_FakeLinker([]),
            ex_views={"a": "src_a"},
            tf_sdfs=[],
            temp_tf_tbls=tmp_tf_list,
            new_view=None,
        )
        assert reg_cols == ["name", "name"]
    finally:
        con.close()


def test_wave5_scoring_predict_calls_seams(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover _run_splink_predict_calls retain_intermediate=False and ex_arg len==1 vs len==2."""
    import importlib

    import splink.comparison_library as cl

    from fused_engine.cluster.incremental_scoring import splink_score as ss_mod

    _c = importlib.import_module("fused_engine.splink_layer._compat")
    from fused_engine.splink_layer.predict import create_splink_linker

    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE ex_a AS SELECT '1' AS unique_id, 'Alice' AS name")
        con.execute("CREATE TABLE ex_b AS SELECT '2' AS unique_id, 'Alice' AS name")
        con.execute("CREATE TABLE nv_p AS SELECT '3' AS unique_id, 'Alice' AS name")
        cmp_obj: Any = cl.ExactMatch("name").get_comparison("duckdb")
        s_cmp = cmp_obj.as_dict()
        settings_p = {
            "link_type": "link_and_dedupe",
            "unique_id_column_name": "unique_id",
            "comparisons": [s_cmp],
            "blocking_rules_to_generate_predictions": ['l."name" = r."name"'],
            "retain_matching_columns": True,
            "retain_intermediate_calculation_columns": True,
        }
        lnk1 = create_splink_linker(con, {"a": "ex_a"}, settings_p, temp_dir=tmp_path, validate_settings=False)
        lnk2 = create_splink_linker(
            con, {"a": "ex_a", "b": "ex_b"}, settings_p, temp_dir=tmp_path, validate_settings=False
        )
        new_sdf1 = lnk1._db_api.register(con.table("nv_p"), table_name="__new_p1", dataset_display_name="delta")
        new_sdf2 = lnk2._db_api.register(con.table("nv_p"), table_name="__new_p2", dataset_display_name="delta")
        seen_ex_args: list[Any] = []
        orig_clone = _c.clone_linker_with_settings

        def _spy_clone(lnk: Any, **kw: Any) -> Any:
            cloned = orig_clone(lnk, **kw)
            orig_pb = cloned.inference.predict_between

            def _pb(ex_a: Any, *args: Any, **kwa: Any) -> Any:
                seen_ex_args.append(ex_a)
                return orig_pb(ex_a, *args, **kwa)

            monkeypatch.setattr(cloned.inference, "predict_between", _pb)
            return cloned

        monkeypatch.setattr(_c, "clone_linker_with_settings", _spy_clone)
        w1, b1 = ss_mod._run_splink_predict_calls(lnk1, {"a": "ex_a"}, new_sdf1, 1, None)
        assert w1 is None
        assert b1 is not None
        assert "gamma_name" not in sqlutil.describe_cols(con, b1.physical_name)
        assert not isinstance(seen_ex_args[0], list)
        _, b2 = ss_mod._run_splink_predict_calls(lnk2, {"a": "ex_a", "b": "ex_b"}, new_sdf2, 1, None)
        assert b2 is not None
        assert isinstance(seen_ex_args[1], list)
        assert len(seen_ex_args[1]) == 2
        _c.drop_sdfs(b1, b2, new_sdf1, new_sdf2, force=True)
    finally:
        con.close()


def test_wave5_scoring_splink_score_driver_and_find_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover _score_unscored_with_splink bounds/defaults/cleanup and _find_missing_link_edges seams."""
    import importlib

    from fused_engine.cluster.incremental_scoring import splink_score as ss_mod

    _c = importlib.import_module("fused_engine.splink_layer._compat")

    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE src_a (cust_pk VARCHAR, name VARCHAR); INSERT INTO src_a VALUES ('1', 'Alice')")
        cfg_c = {
            "unique_id_column_name": "cust_pk",
            "comparisons": [
                {
                    "output_column_name": "name",
                    "comparison_levels": [
                        {"sql_condition": '"name_l" IS NULL OR "name_r" IS NULL', "is_null_level": True},
                        {"sql_condition": '"name_l" = "name_r"', "m_probability": 0.99, "u_probability": 0.01},
                        {"sql_condition": "ELSE", "m_probability": 0.01, "u_probability": 0.99},
                    ],
                }
            ],
            "blocking": ['l."name" = r."name"'],
        }
        assert (
            ss_mod._score_unscored_with_splink(
                con=con,
                unscored=[],
                ent_tbls=["src_a"],
                edges_by_uid={},
                store=None,
                cfg=cfg_c,
                threshold_weight=0.0,
                model_version="v1",
                is_ms=False,
                uid_cols=("cust_pk",),
                src_uid_map={},
                src_canon_map={},
            )
            == []
        )
        assert (
            ss_mod._score_unscored_with_splink(
                con=con,
                unscored=[{"cust_pk": "2", "name": "Bob"}],
                ent_tbls=[],
                edges_by_uid={},
                store=None,
                cfg=cfg_c,
                threshold_weight=0.0,
                model_version="v1",
                is_ms=False,
                uid_cols=("cust_pk",),
                src_uid_map={},
                src_canon_map={},
            )
            == []
        )

        # len(unscored)==2, ent_tbls=[], keep_subthreshold=False drops <-8.0; edge_idx populated; raw_new unregistered
        my_idx: dict[str, dict[str, dict[str, Any]]] = {}
        eb_2: dict[str, list[dict[str, Any]]] = {}
        seen_linker_kw: list[tuple[bool, Path, str]] = []
        from fused_engine.splink_layer.predict import create_splink_linker as orig_create

        orig_drop = _c.drop_sdfs
        seen_force: list[bool] = []

        def _spy_create(c: Any, views: Any, settings: Any, *, temp_dir: Any, validate_settings: bool = True) -> Any:
            seen_linker_kw.append((validate_settings, Path(temp_dir), next(iter(views.values()))))
            return orig_create(c, views, settings, temp_dir=temp_dir, validate_settings=validate_settings)

        def _spy_drop(*sdfs: Any, **kw: Any) -> Any:
            seen_force.append(bool(kw.get("force")))
            return orig_drop(*sdfs, **kw)

        monkeypatch.setattr(ss_mod, "create_splink_linker", _spy_create)
        monkeypatch.setattr(_c, "drop_sdfs", _spy_drop)

        rows_2 = ss_mod._score_unscored_with_splink(
            con=con,
            unscored=[{"cust_pk": "2", "name": "Alice"}, {"cust_pk": "3", "name": "Bob"}],
            ent_tbls=[],
            edges_by_uid=eb_2,
            store=None,
            cfg=cfg_c,
            threshold_weight=0.0,
            model_version="v1",
            is_ms=False,
            uid_cols=("cust_pk",),
            src_uid_map={},
            src_canon_map={},
            edge_idx=my_idx,
        )
        assert rows_2 == []
        assert seen_linker_kw[0][0] is False
        assert len(seen_linker_kw[0][2].removeprefix("_fused_inc_new_")) == 8
        assert all(seen_force)
        tok = seen_linker_kw[0][2].removeprefix("_fused_inc_new_")
        with pytest.raises(duckdb.CatalogException):
            con.execute(f'SELECT 1 FROM "_fused_inc_new_raw_{tok}"')

        # Disk store temp_dir vs in-memory store temp_dir
        with ProjectStore(tmp_path / "ss_disk") as st_d, ProjectStore(":memory:") as st_m:
            st_d.initialize_layout("SsDisk")
            st_m.initialize_layout("SsMem")
            seen_linker_kw.clear()
            ss_mod._score_unscored_with_splink(
                con=con,
                unscored=[{"cust_pk": "4", "name": "Alice"}],
                ent_tbls=["src_a"],
                edges_by_uid={},
                store=st_d,
                cfg=cfg_c,
                threshold_weight=0.0,
                model_version="v1",
                is_ms=False,
                uid_cols=("cust_pk",),
                src_uid_map={},
                src_canon_map={},
                edge_idx=my_idx,
            )
            assert seen_linker_kw[-1][1] == st_d.temp_dir
            assert "4" in my_idx
            ss_mod._score_unscored_with_splink(
                con=con,
                unscored=[{"cust_pk": "5", "name": "Alice"}],
                ent_tbls=["src_a"],
                edges_by_uid={},
                store=st_m,
                cfg=cfg_c,
                threshold_weight=0.0,
                model_version="v1",
                is_ms=False,
                uid_cols=("cust_pk",),
                src_uid_map={},
                src_canon_map={},
            )
            assert seen_linker_kw[-1][1] != getattr(st_m, "temp_dir", None)
    finally:
        con.close()


def test_wave5_scoring_find_missing_link_edges_seams() -> None:
    """Cover _find_missing_link_edges defaults, object() store, rescored_uids_out rules, and missing_cmp."""
    from fused_engine.cluster.incremental_scoring import splink_score as ss_mod

    cfg_c = {
        "unique_id_column_name": "cust_pk",
        "comparisons": [
            {
                "output_column_name": "name",
                "comparison_levels": [
                    {"sql_condition": '"name_l" IS NULL OR "name_r" IS NULL', "is_null_level": True},
                    {"sql_condition": '"name_l" = "name_r"', "m_probability": 0.99, "u_probability": 0.01},
                    {"sql_condition": "ELSE", "m_probability": 0.01, "u_probability": 0.99},
                ],
            }
        ],
        "blocking": ['l."name" = r."name"'],
    }
    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE src_a (cust_pk VARCHAR, name VARCHAR); INSERT INTO src_a VALUES ('1', 'Alice')")
        con.execute(
            "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO scored_pairs VALUES ('u_ev', '99', 4.0)"
        )
        res_obj_store = ss_mod._find_missing_link_edges(
            con=con,
            existing_edges_table="scored_pairs",
            new_records=[{"unique_id": "u1"}],
            store=object(),  # type: ignore[arg-type]
            cfg=None,
            uid_cols=("unique_id",),
        )
        assert res_obj_store == {}
        ro_false: list[tuple[str, str]] = []
        ss_mod._find_missing_link_edges(
            con=con,
            existing_edges_table="scored_pairs",
            new_records=[{"cust_pk": "6", "name": "Alice"}],
            cfg=cfg_c,
            rescored_uids_out=ro_false,
        )
        assert ro_false == []
        ss_mod._find_missing_link_edges(
            con=con,
            existing_edges_table="scored_pairs",
            new_records=[{"cust_pk": "u_ev", "name": "Zed"}],
            cfg=cfg_c,
            force_rescore=True,
            rescored_uids_out=None,
        )
        ro_ss_colon: list[tuple[str, str]] = []
        eb_ev = ss_mod._find_missing_link_edges(
            con=con,
            existing_edges_table="scored_pairs",
            new_records=[{"cust_pk": "src:1", "name": "Alice"}, {"cust_pk": "u_ev", "name": "Zed"}],
            cfg=cfg_c,
            is_ms=False,
            force_rescore=True,
            rescored_uids_out=ro_ss_colon,
        )
        assert ("src:1", "src:1") in ro_ss_colon
        assert "u_ev" not in eb_ev

        ro_ms_colon: list[tuple[str, str]] = []
        ss_mod._find_missing_link_edges(
            con=con,
            existing_edges_table="scored_pairs",
            new_records=[
                {"cust_pk": "1:2", "source_dataset": "a", "name": "Alice"},
                {"cust_pk": "a:3", "source_dataset": "a", "name": "Alice"},
            ],
            cfg=cfg_c,
            is_ms=True,
            force_rescore=True,
            rescored_uids_out=ro_ms_colon,
        )
        assert ro_ms_colon == [("a:1:2", "1:2"), ("a:3", "3")]
    finally:
        con.close()


def test_wave5_scoring_views_seams(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover incremental_scoring.views CI/coerce/link_type/macro selection seams."""
    from fused_engine.cluster.incremental_scoring import views as vw_mod

    assert vw_mod._ci_record_val({"z_col": "wrong", "b_col": "right"}, "B_COL") == "right"
    assert vw_mod._coerce_pyarrow_col([True, False], "") == [True, False]
    assert vw_mod._coerce_pyarrow_col([1, 2.5, "x"], "") == ["1", "2.5", "x"]

    seen_nt: list[int] = []
    orig_rlt = sqlutil.resolve_link_type

    def _spy_rlt(c: Any, n: int) -> str:
        seen_nt.append(n)
        return orig_rlt(c, n)

    monkeypatch.setattr(sqlutil, "resolve_link_type", _spy_rlt)
    assert (
        vw_mod._resolve_incremental_link_type(settings=None, cfg={"link_mode": "link_only"}, is_ms=False, n_tables=0)
        == "dedupe_only"
    )
    assert vw_mod._resolve_incremental_link_type(settings=None, cfg=None, is_ms=True, n_tables=2) == "dedupe_only"
    assert seen_nt == [2]
    assert "TRY_CAST" in vw_mod._src_col_fallback_expr("city", "BIGINT", {"city": ("city", "VARCHAR")}, "n")

    m_miss = {
        "id": "m0",
        "name": "m0",
        "input_column": "missing",
        "output_column": "name__clean",
        "steps": [{"type": "lower"}],
    }
    m_hit = {
        "id": "m1",
        "name": "m1",
        "input_column": "city",
        "output_column": "city__clean",
        "steps": [{"type": "lower"}],
    }
    m_pop = {
        "id": "m2",
        "name": "m2",
        "input_column": "name",
        "output_column": "name__clean",
        "steps": [{"type": "lower"}],
    }
    assert vw_mod._select_applicable_macros({"macros": (m_hit,)}, ["city"], []) == []
    assert [
        m.id for m in vw_mod._select_applicable_macros({"macros": [m_miss, m_hit]}, ["city"], [{"name__clean": "a"}])
    ] == ["m1"]
    assert [m.id for m in vw_mod._select_applicable_macros({"macros": [m_pop]}, ["name"], [{"name__clean": "a"}])] == [
        "m2"
    ]

    con = duckdb.connect(":memory:")
    try:
        # Lookup macro with store=object() (no project_dir) keeps syn=None
        con.execute("CREATE TABLE src_lk (unique_id VARCHAR, name VARCHAR); INSERT INTO src_lk VALUES ('1', 'Bob')")
        m_lk = {
            "id": "ml",
            "name": "ml",
            "input_column": "name",
            "output_column": "name__lk",
            "steps": [{"type": "synonym_replace", "params": {"category": "person_names"}}],
        }
        bad_store: Any = object()
        assert (
            vw_mod._compile_src_stem_macros(con, bad_store, {"macros": [m_lk]}, "lk", ["unique_id", "name"], "norm_lk")
            is True
        )
    finally:
        con.close()


def test_wave5_scoring_views_build_and_unshadowed_seams(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover views existing/new view building, unshadowed SQL, uppercase cols, and TIMESTAMP types."""
    import datetime as dt

    from fused_engine.cluster.incremental_scoring import views as vw_mod

    m_pop = {
        "id": "m2",
        "name": "m2",
        "input_column": "NAME",
        "output_column": "NAME__clean",
        "steps": [{"type": "lower"}],
    }
    con = duckdb.connect(":memory:")
    try:
        # Uppercase column NAME (< '__row') + matching types -> no TRY_CAST in extra_sql; custom tbl_src_map; dynamic tbl_uid
        con.execute(
            'CREATE TABLE src_up (unique_id VARCHAR, __row BIGINT, "NAME" VARCHAR, age BIGINT); '
            "INSERT INTO src_up VALUES ('1', 0, 'Alice', 30), ('2', 1, 'Bob', 40); "
            'CREATE TABLE norm_up (unique_id VARCHAR, "NAME" VARCHAR, age BIGINT); '
            "INSERT INTO norm_up VALUES ('1', 'Alice', 30)"
        )
        m_row = {
            "id": "mr",
            "name": "mr",
            "input_column": "__row",
            "output_column": "__row__clean",
            "steps": [{"type": "lower"}],
        }
        cr_tmp: list[str] = []
        norm_up = vw_mod._maybe_normalize_existing_src_tbl(
            con, None, {"macros": [m_pop, m_row]}, "src_up", 0, "t", cr_tmp
        )
        assert norm_up == "_fused_inc_exn_0_t"
        assert "NAME__clean" in sqlutil.describe_cols(con, norm_up)
        assert "__row__clean" not in sqlutil.describe_cols(con, norm_up)

        monkeypatch.setattr(sqlutil, "resolve_input_tables", lambda c, cfg_in: {"SalesA": "norm_up"})
        views_ex, ucols_ex, cr_v, cr_t = vw_mod._build_existing_splink_views(
            con=con,
            store=None,
            ent_tbls=["norm_up"],
            cfg={"sources": [{"name": "SalesA", "table": "norm_up"}]},
            src_canon_map={},
            is_ms=False,
            uid_col="unique_id",
            tok="v5",
        )
        assert list(views_ex) == ["SalesA"]
        monkeypatch.undo()
        extra_sql = vw_mod._unshadowed_src_select_sql(
            con=con,
            store=None,
            norm_tbl="norm_up",
            norm_uid="unique_id",
            canon_src="SalesA",
            union_cols=ucols_ex,
            cfg=None,
            src_canon_map={},
            is_ms=False,
            uid_col="unique_id",
            tok="v5u",
            idx=0,
            created_tbls=cr_t,
        )
        assert extra_sql is not None
        assert "TRY_CAST" not in extra_sql

        # _materialize_new_base_table + _build_new_splink_view with TIMESTAMP (> 'SQLNULL') and eff_uid_cols=("unique_id",)
        base_t, raw_a, cr_n = vw_mod._materialize_new_base_table(
            con=con,
            store=None,
            cfg=None,
            unscored=[{"unique_id": "1", "ts": dt.datetime(2025, 1, 1, 12, 0, tzinfo=dt.UTC)}],
            uid_col="unique_id",
            qual_u_list=["1"],
            src_list=["delta"],
            tok="mn1",
        )
        assert base_t == "src__fused_inc_d_mn1"
        con.unregister(raw_a)
        for t in [*cr_tmp, *cr_t, *cr_n]:
            sqlutil.drop_rel(con, t)
        for v in cr_v:
            con.execute(f'DROP VIEW IF EXISTS "{v}"')

        vn_ts, raw_ts, _, eff_ts, cr_ts = vw_mod._build_new_splink_view(
            con,
            [{"unique_id": "1", "ts": dt.datetime(2025, 1, 1, 12, 0, tzinfo=dt.UTC)}],
            {},
            uid_col="unique_id",
            eff_uid_cols=("unique_id",),
            src_uid_map={},
            src_canon_map={},
            is_ms=False,
            tok="ts1",
        )
        assert "unique_id" not in eff_ts
        assert eff_ts["ts"][1] == "TIMESTAMP WITH TIME ZONE"
        con.execute(f'DROP VIEW IF EXISTS "{vn_ts}"')
        con.unregister(raw_ts)
        for t in cr_ts:
            sqlutil.drop_rel(con, t)
    finally:
        con.close()


def test_wave5_scoring_edge_index_seams() -> None:
    """Cover edge_index keyword-only seams, bounds, and SQL UID normalization."""
    from fused_engine.cluster.incremental_scoring import edge_index as ei_mod

    eb: dict[str, list[dict[str, Any]]] = {}
    idx_e: dict[str, dict[str, dict[str, Any]]] = {}
    ei_mod._owner_edge_index(
        edges_by_uid=eb, owner_uid="u1", src_canon_map={}, use_cmp=False, is_ms=False, edge_idx=idx_e
    )
    ei_mod._upsert_edge_link(
        edges_by_uid=eb, owner_uid="u1", target_uid="u2", mw_f=1.0, src_canon_map={}, is_ms=False, edge_idx=idx_e
    )
    ei_mod._record_pair_in_edges_by_uid(
        edges_by_uid=eb,
        q_to_raw={"u1": "u1"},
        ul="u1",
        ul_cmp="u1",
        ur="u3",
        ur_cmp="u3",
        mw_f=2.0,
        src_canon_map={},
        is_ms=False,
        within=False,
        edge_idx=idx_e,
    )
    assert len(eb["u1"]) == 2

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE _sdf_ei AS SELECT 'a:1' AS unique_id_l, 'salesa:1' AS unique_id_r, 'SrcA' AS source_dataset_l, 'srca' AS source_dataset_r, 3.0::DOUBLE AS match_weight, 0.9::DOUBLE AS match_probability"
        )
        fake_sdf = type("_Sdf", (), {"physical_name": "_sdf_ei"})()
        eb_ss: dict[str, list[dict[str, Any]]] = {}
        ei_mod._record_scored_sdf_edges(
            con,
            fake_sdf,
            uid_col="unique_id",
            is_ms=False,
            src_canon_map={"a": "SalesA"},
            q_to_raw={"a:1": "a:1"},
            edges_by_uid=eb_ss,
            within=False,
            persisted_rows=[],
        )
        assert "a:1" in eb_ss
        eb_ms: dict[str, list[dict[str, Any]]] = {}
        con.execute("UPDATE _sdf_ei SET unique_id_l = '1', unique_id_r = '1'")
        ei_mod._record_scored_sdf_edges(
            con,
            fake_sdf,
            uid_col="unique_id",
            is_ms=True,
            src_canon_map={},
            q_to_raw={"SrcA:1": "1"},
            edges_by_uid=eb_ms,
            within=False,
            persisted_rows=[],
        )
        assert eb_ms == {}

        con.execute(
            "CREATE TABLE _fused_inc_edges_overlay (qual_uid_l VARCHAR, unique_id_l VARCHAR, qual_uid_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO _fused_inc_edges_overlay VALUES ('a:1', '1', 'b:2', '2', 4.0)"
        )
        ov_ms: dict[str, list[dict[str, Any]]] = {}
        idx_ov: dict[str, dict[str, dict[str, Any]]] = {}
        ei_mod._lookup_staged_overlay_edges(
            con=con,
            query_cmp=["a:1"],
            cmp_to_raw={"a:1": "1"},
            src_canon_map={},
            is_ms=True,
            edges_by_uid=ov_ms,
            edge_idx=idx_ov,
        )
        assert ov_ms == {"1": [{"target_uid": "b:2", "match_weight": 4.0}]}
        assert "1" in idx_ov
        ov_ss: dict[str, list[dict[str, Any]]] = {}
        ei_mod._lookup_staged_overlay_edges(
            con=con, query_cmp=["1"], cmp_to_raw={"1": "1"}, src_canon_map={}, is_ms=False, edges_by_uid=ov_ss
        )
        assert ov_ss == {"1": [{"target_uid": "2", "match_weight": 4.0}]}

        con.execute(
            "CREATE TABLE _fused_inc_rescored_uids (qual_uid VARCHAR, bare_uid VARCHAR); INSERT INTO _fused_inc_rescored_uids VALUES ('a:9', '9')"
        )
        assert ei_mod._load_staged_rescored_cmp(con=con, src_canon_map={}, is_ms=False) == {"9"}
        u_ex = ei_mod._scored_edge_uid_exprs(
            edge_cols={"source_dataset_l", "source_dataset_r"},
            q_el='"unique_id_l"',
            q_er='"unique_id_r"',
            src_canon_map={"a": "SalesA", "b": "SalesB"},
            is_ms=True,
        )
        u_no_sd = ei_mod._scored_edge_uid_exprs(
            edge_cols={"unique_id_l", "unique_id_r"},
            q_el='"unique_id_l"',
            q_er='"unique_id_r"',
            src_canon_map={"a": "SalesA", "b": "SalesB"},
            is_ms=True,
        )
        assert con.execute(
            f"SELECT {u_ex[2]}, {u_ex[3]} FROM (SELECT '1' AS unique_id_l, '2' AS unique_id_r, 'a' AS source_dataset_l, 'b' AS source_dataset_r)"
        ).fetchone() == ("salesa:1", "salesb:2")
        assert con.execute(f"SELECT {u_no_sd[3]} FROM (SELECT 'b:2' AS unique_id_r)").fetchone() == ("salesb:2",)

        con.execute(
            "CREATE TABLE sp_ei (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO sp_ei VALUES ('1', '2', 3.0)"
        )
        ex_idx: dict[str, dict[str, dict[str, Any]]] = {}
        eb_ex: dict[str, list[dict[str, Any]]] = {}
        ei_mod._lookup_existing_scored_edges(
            con=con,
            existing_edges_table="sp_ei",
            query_cmp=["1"],
            cmp_to_raw={"1": "1"},
            eff_uid_cols=(),
            src_canon_map={},
            is_ms=False,
            edges_by_uid=eb_ex,
            edge_idx=ex_idx,
        )
        assert "1" in ex_idx
        ei_mod._collect_explicit_rescored_links(
            new_records=[{"unique_id": "1", "candidate_links": [{"target_uid": "2", "match_weight": 3.0}]}],
            eff_uid_cols=(),
            src_uid_map={},
            src_canon_map={},
            is_ms=False,
            scored_rows_out=[],
            rescored_uids_out=[],
        )
        assert (
            ei_mod._record_needs_splink_scoring(
                rec={"unique_id": "1", "name": "Alice"},
                eff_uid_cols=(),
                src_uid_map={},
                src_canon_map={},
                edges_by_uid={},
                skip_cols={"unique_id"},
                force_rescore=False,
            )
            is True
        )
    finally:
        con.close()


def test_wave5_scoring_prior_settings_and_keyed_seams() -> None:
    """Cover prior_and_settings fallback settings, prepare_linker_settings, and keyed prior table."""
    from fused_engine.cluster.incremental_scoring import prior_and_settings as ps_mod

    con = duckdb.connect(":memory:")
    try:
        fb = ps_mod._build_fallback_splink_settings(
            union_cols={"name": ("name", "VARCHAR")},
            unscored=[{"unique_id": "1", "name": "Alice"}],
            link_type="dedupe_only",
            uid_col="unique_id",
        )
        assert len(fb["comparisons"]) == 1
        assert (
            ps_mod._prepare_linker_settings(
                loaded=None,
                union_cols={"name": ("name", "VARCHAR")},
                unscored=[{"unique_id": "1", "name": "Alice"}],
                cfg=None,
                is_ms=False,
                n_ex=0,
                uid_col="unique_id",
            )
            is not None
        )

        con.execute(
            "CREATE TABLE pk_src (__fuse_prior_uid VARCHAR, \"NAME\" VARCHAR); INSERT INTO pk_src VALUES ('old', 'Alice')"
        )
        kt = ps_mod._materialize_keyed_prior_table(con, "pk_src", "t1", "x")
        assert "NAME" in sqlutil.describe_cols(con, kt)
        sqlutil.drop_rel(con, kt)
    finally:
        con.close()


def test_wave5_scoring_prior_only_predict_seams(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover _block_and_score_prior_inc and _run_prior_only_incremental_predict seams."""
    import importlib

    import splink.blocking_rule_library as brl

    from fused_engine.cluster.incremental_scoring import prior_and_settings as ps_mod
    from fused_engine.splink_layer.predict import create_splink_linker
    from fused_engine.splink_layer.slt_scoring import drop_temp_views as orig_drop_tv

    _c = importlib.import_module("fused_engine.splink_layer._compat")

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE pr_n (unique_id VARCHAR, source_dataset VARCHAR, name VARCHAR); INSERT INTO pr_n VALUES ('1', 'a', 'Alice'), ('2', 'a', 'Alice')"
        )
        con.execute(
            "CREATE TABLE pr_e (unique_id VARCHAR, source_dataset VARCHAR, name VARCHAR); INSERT INTO pr_e VALUES ('0', 'b', 'Alice')"
        )
        pr_settings = {
            "link_type": "link_and_dedupe",
            "unique_id_column_name": "unique_id",
            "probability_two_random_records_match": 0.5,
            "comparisons": [],
            "blocking_rules_to_generate_predictions": [brl.block_on("name")],
        }
        lnk_pr = create_splink_linker(con, {"b": "pr_e"}, pr_settings, temp_dir=tmp_path, validate_settings=False)
        new_pr_sdf = lnk_pr._db_api.register(con.table("pr_n"), table_name="__new_pr", dataset_display_name="delta")
        ex_pr_sdfs = list(lnk_pr._input_tables_dict.values())

        seen_ps: list[tuple[bool, bool]] = []
        orig_ps_cr = create_splink_linker
        orig_ps_ds = _c.drop_sdfs
        orig_drop_rel = sqlutil.drop_rel
        dropped_rels: list[str] = []
        dropped_tvs: list[str] = []

        def _spy_ps_cr(*a: Any, **kw: Any) -> Any:
            seen_ps.append((bool(kw.get("validate_settings")), False))
            return orig_ps_cr(*a, **kw)

        def _spy_ps_ds(*a: Any, **kw: Any) -> Any:
            seen_ps.append((False, bool(kw.get("force"))))
            return orig_ps_ds(*a, **kw)

        def _spy_drop_rel(c: Any, n: str) -> None:
            dropped_rels.append(n)
            orig_drop_rel(c, n)

        def _spy_drop_tv(c: Any, vs: list[str]) -> None:
            dropped_tvs.extend(vs)
            orig_drop_tv(c, vs)

        monkeypatch.setattr(ps_mod, "create_splink_linker", _spy_ps_cr)
        monkeypatch.setattr(_c, "drop_sdfs", _spy_ps_ds)
        monkeypatch.setattr(sqlutil, "drop_rel", _spy_drop_rel)
        monkeypatch.setattr(ps_mod, "drop_temp_views", _spy_drop_tv)

        w_sdf = ps_mod._block_and_score_prior_inc(
            con=con,
            eff_lnk=lnk_pr,
            inputs={"delta": "pr_n"},
            sdict=pr_settings,
            l_tbl="pr_n",
            r_tbl="pr_n",
            uc="unique_id",
            mw=0.0,
            mp=0.5,
            between=False,
            link_only=False,
        )
        assert len(w_sdf.physical_name.removeprefix("__splink__inc_pr_")) == 8
        row_cnt = con.execute(f'SELECT COUNT(*) FROM "{w_sdf.physical_name}"').fetchone()
        assert row_cnt is not None
        assert row_cnt[0] == 1
        assert seen_ps[0][0] is False
        assert seen_ps[1][1] is True
        assert len(dropped_rels) == 1
        _c.drop_sdfs(w_sdf, new_pr_sdf, *ex_pr_sdfs, force=True)
    finally:
        con.close()


def test_wave5_scoring_run_prior_only_predict_seams(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover _run_prior_only_incremental_predict mw > threshold, non-interned link_only, and ex_tmp len."""
    import importlib

    import splink.blocking_rule_library as brl

    from fused_engine.cluster.incremental_scoring import prior_and_settings as ps_mod
    from fused_engine.splink_layer.predict import create_splink_linker
    from fused_engine.splink_layer.slt_scoring import drop_temp_views as orig_drop_tv

    _c = importlib.import_module("fused_engine.splink_layer._compat")

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE pr_n (unique_id VARCHAR, source_dataset VARCHAR, name VARCHAR); INSERT INTO pr_n VALUES ('1', 'a', 'Alice'), ('2', 'a', 'Alice')"
        )
        con.execute(
            "CREATE TABLE pr_e (unique_id VARCHAR, source_dataset VARCHAR, name VARCHAR); INSERT INTO pr_e VALUES ('0', 'b', 'Alice')"
        )
        pr_settings = {
            "link_type": "".join(["link", "_only"]),
            "unique_id_column_name": "unique_id",
            "probability_two_random_records_match": 0.5,
            "comparisons": [],
            "blocking_rules_to_generate_predictions": [brl.block_on("name")],
        }
        dropped_tvs: list[str] = []

        def _spy_drop_tv(c: Any, vs: list[str]) -> None:
            dropped_tvs.extend(vs)
            orig_drop_tv(c, vs)

        monkeypatch.setattr(ps_mod, "drop_temp_views", _spy_drop_tv)
        lnk_lo = create_splink_linker(con, {"b": "pr_e"}, pr_settings, temp_dir=tmp_path, validate_settings=False)
        new_pr_sdf = lnk_lo._db_api.register(con.table("pr_n"), table_name="__new_pr", dataset_display_name="delta")
        ex_pr_sdfs = list(lnk_lo._input_tables_dict.values())

        w_lo, b_lo = ps_mod._run_prior_only_incremental_predict(lnk_lo, ex_pr_sdfs, new_pr_sdf, 2, -1.0)
        assert w_lo is not None
        assert b_lo is not None
        w_cnt = con.execute(f'SELECT COUNT(*) FROM "{w_lo.physical_name}"').fetchone()
        b_cnt = con.execute(f'SELECT COUNT(*) FROM "{b_lo.physical_name}"').fetchone()
        assert w_cnt is not None
        assert w_cnt[0] == 0
        assert b_cnt is not None
        assert b_cnt[0] == 2
        assert any(len(v.removeprefix("_fused_inc_expr_")) == 8 for v in dropped_tvs)
        _c.drop_sdfs(w_lo, b_lo, new_pr_sdf, *ex_pr_sdfs, force=True)
    finally:
        con.close()


def test_wave6_telemetry_tombstones_and_metrics_merge() -> None:
    """Kill surviving telemetry.py mutants in tombstones, overlay CIDs, and metrics merge."""
    from fused_engine.cluster.incremental_persist import telemetry

    con = duckdb.connect(":memory:")
    try:
        assert telemetry._compute_overlay_tombstones(con=con, is_ms=False, source_canon_map=None) == []
        con.execute("CREATE TEMP TABLE _fused_inc_base (cluster_id VARCHAR, unique_id VARCHAR)")
        assert telemetry._compute_overlay_tombstones(con=con, is_ms=False, source_canon_map=None) == []
        con.execute("DROP TABLE _fused_inc_base")
        con.execute(
            "CREATE TEMP TABLE _fused_inc_overlay (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO _fused_inc_overlay VALUES ('a_new', 'salesa:1'), ('c_same', 'srcb:2');"
        )
        assert telemetry._compute_overlay_tombstones(con=con, is_ms=False, source_canon_map=None) == []
        con.execute(
            "CREATE TEMP TABLE _fused_inc_base (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO _fused_inc_base VALUES (NULL, 'SRCA:0'), ('z_old', 'SRCA:1'), ('c_same', 'srcb:2');"
        )
        assert telemetry._compute_overlay_tombstones(con=con, is_ms=False, source_canon_map={"srca": "SalesA"}) == [
            ("z_old", "a_new", "merge")
        ]
        con.execute(
            "DELETE FROM _fused_inc_base; DELETE FROM _fused_inc_overlay; "
            "INSERT INTO _fused_inc_base VALUES ('z_old', 'salesa:1'); "
            "INSERT INTO _fused_inc_overlay VALUES ('a_new', 'SRCA:1');"
        )
        assert telemetry._compute_overlay_tombstones(con=con, is_ms=False, source_canon_map={"srca": "SalesA"}) == [
            ("z_old", "a_new", "merge")
        ]
        assert telemetry._collect_overlay_touched_cids(con=con, is_ms=False, source_canon_map={"srca": "SalesA"}) == {
            "a_new",
            "z_old",
        }
    finally:
        con.close()

    c_eq = "".join(["c", "_eq"])
    c_sp = "".join(["c", "_sp"])
    events = telemetry.classify_tombstone_events(
        {"c0": set(), "z_old": {"a_new"}, "c_split3": {"a", "b", "c"}, "c_eq": {c_eq}, "c_sp": {c_sp, "z_other"}}
    )
    assert events == [
        ("c0", None, "retire"),
        ("c_sp", "z_other", "split"),
        ("c_split3", "a", "split"),
        ("c_split3", "b", "split"),
        ("c_split3", "c", "split"),
        ("z_old", "a_new", "merge"),
    ]

    assert telemetry._merge_min_maxst_confidence(
        prev_cm={"min_maxst_confidence": 0.5},
        kept_susp=[],
        removed_susp=[{"maxst_bottleneck_confidence": 0.45}],
        touched_min=0.8,
        total_multi=3,
        touched_multi=1,
    ) == pytest.approx(0.8, abs=1e-6)
    s_items: list[dict[str, Any]] = [{"cluster_id": "z_none", "size": None}, {"cluster_id": "a_neg1", "size": -1}]
    s_none_order = [i["cluster_id"] for i in sorted(s_items, key=telemetry._suspicious_sort_key)]
    assert s_none_order == ["z_none", "a_neg1"]


def test_wave6_telemetry_merge_ktruss_and_size_boundaries() -> None:
    """Kill surviving telemetry.py mutants in _merge_incremental_cluster_metrics arithmetic."""
    from fused_engine.cluster.incremental_persist import telemetry

    con = duckdb.connect(":memory:")
    try:
        m_floor = telemetry._merge_incremental_cluster_metrics(
            con=con,
            clusters_table="missing_cl",
            prev_cm={
                "ktruss_hairball_count": 1,
                "suspicious_clusters": [
                    {"cluster_id": "r1", "is_ktruss_hairball": True},
                    {"cluster_id": "r2", "is_ktruss_hairball": True},
                ],
            },
            topo_by_cid={},
            touched_all_cids={"r1", "r2"},
            hb_limit=100,
        )
        assert m_floor["ktruss_hairball_count"] == 0

        m_add = telemetry._merge_incremental_cluster_metrics(
            con=con,
            clusters_table="missing_cl",
            prev_cm={"ktruss_hairball_count": 2, "suspicious_clusters": []},
            topo_by_cid={
                "c_new": {
                    "cluster_id": "c_new",
                    "size": 3,
                    "n_edges": 3,
                    "density": 1.0,
                    "is_oversized_hairball": False,
                    "is_ktruss_hairball": True,
                    "maxst_bottleneck_confidence": 0.9,
                }
            },
            touched_all_cids={"c_new"},
            hb_limit=100,
        )
        assert m_add["ktruss_hairball_count"] == 3

        m_sz3 = telemetry._merge_incremental_cluster_metrics(
            con=con,
            clusters_table="missing_cl",
            prev_cm={"multi_record_clusters": 1, "min_maxst_confidence": 0.1},
            topo_by_cid={"c3": {"cluster_id": "c3", "size": 3, "maxst_bottleneck_confidence": 0.8}},
            touched_all_cids={"c3"},
            hb_limit=100,
        )
        assert m_sz3["min_maxst_confidence"] == pytest.approx(0.8, abs=1e-6)
    finally:
        con.close()


def test_wave6_telemetry_atomic_retry_and_disjoint_vectors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill surviving telemetry.py mutants in atomic retry, row counting, and vertex-disjoint vectors."""
    import time

    from fused_engine.cluster.incremental_persist import telemetry
    from fused_engine.storage.models import ModelVersion

    with ProjectStore(tmp_path / "tele_retry") as st:
        st.initialize_layout("TeleRetry")
        with st.uow() as sess:
            sess.add(ModelVersion(version="v0001", kind="em", applied=True, metrics_json={}))
        orig_uow = st.uow
        attempts = 0

        @contextlib.contextmanager
        def _flaky_uow() -> Any:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise sqlite3.OperationalError("database is locked")
            with orig_uow() as s:
                yield s

        monkeypatch.setattr(time, "sleep", lambda _s: None)
        monkeypatch.setattr(st, "uow", _flaky_uow)
        ids, dw, cmw = telemetry._persist_tombstones_and_drift_atomic(
            store=st, tombstones=[("o1", "n1", "merge")], drift_telemetry=None, batch_id="b1", model_version="v0001"
        )
        assert (attempts, len(ids), dw, cmw) == (2, 1, False, False)

    con = duckdb.connect(":memory:")
    try:
        assert telemetry._count_relation_rows(con, "missing_tbl") == 0
        assert telemetry._count_valid_edge_drift_rows(con=con, table_name="missing_tbl", min_match_weight=0.0) == 0

        con.execute(
            "CREATE TABLE ed_vd (kl VARCHAR, kr VARCHAR, mw DOUBLE, mp DOUBLE); "
            "INSERT INTO ed_vd VALUES "
            "('u1', 'u2', NULL, 0.5), ('u1', 'u2', 1.0, NULL), "
            "('u1', 'u2', 'NaN'::DOUBLE, 0.5), ('u1', 'u2', 1.0, 'Inf'::DOUBLE), "
            "('u1', 'u2', 2.0, 1.5), ('u1', 'u3', 9.0, 0.9), "
            "('u4', 'u5', 3.0, -0.5), ('u6', 'u7', 4.0, 0.5);"
        )
        chunk_sizes: list[int] = []
        orig_iter = sqlutil.iter_rows

        def _spy_iter(c: Any, q: str, chunk_size: int = 2048) -> Any:
            chunk_sizes.append(chunk_size)
            return orig_iter(c, q, chunk_size=chunk_size)

        monkeypatch.setattr(sqlutil, "iter_rows", _spy_iter)
        vecs_vd = telemetry._collect_vertex_disjoint_vectors(
            con=con, sql="SELECT kl, kr, mw, mp FROM ed_vd", limit=2, offset=0
        )
        assert vecs_vd == [[2.0, 1.0], [3.0, 0.0]]
        assert chunk_sizes == [2048]

        con.execute(
            "CREATE TABLE ed_261 AS SELECT 'a' || i AS kl, 'b' || i AS kr, 1.0::DOUBLE AS mw, 0.5::DOUBLE AS mp "
            "FROM range(261) t(i)"
        )
        assert (
            len(
                telemetry._collect_vertex_disjoint_vectors(
                    con=con, sql="SELECT kl, kr, mw, mp FROM ed_261", limit=260, offset=0
                )
            )
            == 260
        )
    finally:
        con.close()


def test_wave6_telemetry_edge_drift_vectors() -> None:
    """Kill surviving telemetry.py mutants in _collect_edge_drift_vectors limits, offsets, and defaults."""
    from fused_engine.cluster.incremental_persist import telemetry

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE ed_many AS SELECT (i % 5)::DOUBLE AS match_weight, 0.4::DOUBLE AS match_probability "
            "FROM range(2005) t(i)"
        )
        def_vecs = telemetry._collect_edge_drift_vectors(con=con, table_name="ed_many")
        assert len(def_vecs) == 2000
        assert def_vecs == telemetry._collect_edge_drift_vectors(
            con=con, table_name="ed_many", limit=2000, offset=0, seed=42
        )
        assert def_vecs[:3] != telemetry._collect_edge_drift_vectors(
            con=con, table_name="ed_many", limit=2000, offset=0, seed=43
        )
        assert telemetry._collect_edge_drift_vectors(con=con, table_name="ed_many", limit=0) == []
        assert telemetry._collect_edge_drift_vectors(con=con, table_name="ed_many", limit=-1) == []
        assert telemetry._collect_edge_drift_vectors(con=con, table_name="ed_many", offset=-1) == []

        con.execute(
            "CREATE TABLE ed_sm (match_weight DOUBLE, match_probability DOUBLE); "
            "INSERT INTO ed_sm VALUES (2.0, 1.5), (3.0, -0.5), (4.0, 0.25);"
        )
        all_sm = telemetry._fetch_edge_drift_vectors(con=con, table_name="ed_sm", limit=3, offset=0, seed=42)
        assert sorted(all_sm) == [[2.0, 1.0], [3.0, 0.0], [4.0, 0.25]]
        assert telemetry._fetch_edge_drift_vectors(con=con, table_name="ed_sm", limit=1, offset=0, seed=42) == [
            all_sm[0]
        ]
        assert telemetry._fetch_edge_drift_vectors(con=con, table_name="ed_sm", limit=1, offset=1, seed=42) == [
            all_sm[1]
        ]
        assert telemetry._fetch_edge_drift_vectors(con=con, table_name="ed_sm", limit=1, offset=2, seed=42) == [
            all_sm[2]
        ]
    finally:
        con.close()


def test_wave6_telemetry_prior_and_ec2st(tmp_path: Path) -> None:
    """Kill surviving telemetry.py mutants in prior parsing and EC2ST step paths."""
    from fused_engine.cluster.incremental_persist import telemetry
    from fused_engine.storage.models import ModelVersion

    with ProjectStore(tmp_path / "tele_prior") as st:
        st.initialize_layout("TelePrior")
        for idx, raw_p in enumerate((0.0, 1.0, -0.5, 1.5, True, False, "bad", 0.25)):
            ver = f"v{idx + 1:04d}"
            with st.uow() as sess:
                sess.add(
                    ModelVersion(
                        version=ver,
                        kind="em",
                        applied=False,
                        settings_json={"probability_two_random_records_match": raw_p},
                        metrics_json={"drift_telemetry": {"steps": idx}},
                    )
                )
            dt_val, p_val = telemetry._load_prev_drift_and_prior(st, ver)
            assert dt_val == {"steps": idx}
            assert p_val == (0.25 if raw_p == 0.25 else None)
        with st.uow() as sess:
            sess.add(ModelVersion(version="v0099", kind="em", applied=False, settings_json=None, metrics_json=None))
        assert telemetry._load_prev_drift_and_prior(st, "v0099") == (None, None)
        assert telemetry._load_prev_drift_state(st, "v0001") == {"steps": 0}

    assert telemetry._posterior_weighted_match_prob(vecs=[[0.0, 0.8], [-0.5, 0.2]]) == pytest.approx(0.8)
    assert telemetry._posterior_weighted_match_prob(vecs=[[0.0, -0.5]]) is None
    assert telemetry._parse_finite_vec2(vals=[1.0, 2.0], positive=True) == [1.0, 2.0]

    mon0, step0 = telemetry._run_drift_ec2st(ref_vecs=[], batch_vecs=[[0.1, 0.5]])
    assert (step0.step, step0.e_value, step0.wealth, step0.accuracy, step0.alarmed) == (0, 1.0, 1.0, 0.5, False)
    assert mon0.steps == 0

    base_mon, _ = telemetry._run_drift_ec2st(
        ref_vecs=[[0.0, 0.1], [0.1, 0.2], [0.2, 0.2], [0.05, 0.15]],
        batch_vecs=[[2.0, 0.9], [2.5, 0.95]],
        eval_ref_vecs=[[0.0, 0.1], [0.1, 0.2]],
    )
    saved_st = {**base_mon.export_state(), "log_wealth": 5.0, "steps": 3}
    mon_empty_ref, step_er = telemetry._run_drift_ec2st(
        ref_vecs=[], batch_vecs=[[2.0, 0.9], [2.5, 0.95]], prev_state=saved_st, eval_ref_vecs=[[0.0, 0.1], [0.1, 0.2]]
    )
    assert step_er.step == 4
    assert mon_empty_ref.wealth == pytest.approx(step_er.e_value)
    mon_with_ref, step_wr = telemetry._run_drift_ec2st(
        ref_vecs=[[0.0, 0.1], [0.1, 0.2]],
        batch_vecs=[[2.0, 0.9], [2.5, 0.95]],
        prev_state=saved_st,
        eval_ref_vecs=[[0.0, 0.1], [0.1, 0.2]],
    )
    assert len(mon_with_ref._raw_ref_train) == 2
    assert mon_with_ref.wealth == pytest.approx(step_wr.e_value)
    mon_1_disj, step_1d = telemetry._run_drift_ec2st(
        ref_vecs=[[0.0, 0.1], [0.1, 0.2]], batch_vecs=[[1.0, 0.8]], eval_ref_vecs=[]
    )
    assert (mon_1_disj.steps, step_1d.step) == (1, 1)
    mon_1_upd, step_1u = telemetry._run_drift_ec2st(
        ref_vecs=[[0.0, 0.1], [0.1, 0.2]], batch_vecs=[[1.0, 0.8]], eval_ref_vecs=None
    )
    assert (mon_1_upd.steps, step_1u.step) == (1, 1)


def test_wave6_telemetry_ref_snapshots(tmp_path: Path) -> None:
    """Kill surviving telemetry.py mutants in baseline drift ref snapshot and slice helpers."""
    from types import SimpleNamespace

    from fused_engine.cluster.incremental_persist import telemetry

    con = duckdb.connect(":memory:")
    try:
        dummy_store: Any = SimpleNamespace(cache_dir=tmp_path / "unused_cache", project_dir=tmp_path)
        assert telemetry._count_drift_ref_snapshot(con, dummy_store, "v1") == 0
        assert telemetry._read_drift_ref_slice(con=con, store=dummy_store, model_version="v1", start=0, count=0) == []
        assert telemetry._read_drift_ref_slice(con=con, store=dummy_store, model_version="v1", start=0, count=-1) == []
        assert telemetry._read_drift_ref_slice(con=con, store=dummy_store, model_version="v1", start=-1, count=1) == []
        con.execute("CREATE TABLE ed_snap (match_weight DOUBLE, match_probability DOUBLE)")
        assert (
            telemetry._snapshot_baseline_drift_refs(
                con=con, store=dummy_store, existing_edges_table="ed_snap", model_version="v1", seed=42
            )
            == 0
        )
        assert telemetry._fetch_disjoint_drift_refs(
            con=con,
            store=dummy_store,
            existing_edges_table="ed_snap",
            model_version="v1",
            n_batch=3,
            seed=42,
            prev_state=None,
        ) == ([], [], 0, 0)
        con.execute("INSERT INTO ed_snap VALUES (1.0, 0.7)")
        r1, e1, nt1, no1 = telemetry._fetch_disjoint_drift_refs(
            con=con,
            store=dummy_store,
            existing_edges_table="ed_snap",
            model_version="v1",
            n_batch=3,
            seed=42,
            prev_state=None,
        )
        assert (len(r1), e1, nt1, no1) == (1, [], 1, 1)
        assert telemetry._count_drift_ref_snapshot(con, dummy_store, "v1") == 1
        con.execute("INSERT INTO ed_snap VALUES (2.0, 0.8), (3.0, 0.9), (4.0, 0.95)")
        r4, e4, nt4, no4 = telemetry._fetch_disjoint_drift_refs(
            con=con,
            store=dummy_store,
            existing_edges_table="ed_snap",
            model_version="v2",
            n_batch=3,
            seed=42,
            prev_state=None,
        )
        assert (len(r4), len(e4), nt4, no4) == (2, 2, 2, 4)
    finally:
        con.close()


def test_wave6_telemetry_online_em_gating() -> None:
    """Kill surviving telemetry.py mutants in online EM gating and min_match_weight resolution."""
    from fused_engine.cluster.incremental_persist import telemetry

    m_def, acc_def = telemetry._resolve_online_em_update(
        prev={"online_em_m_hat": 0.8}, batch_vecs=[[0.0, 0.8], [-0.5, 0.2]], ref_train=[], prev_steps=0
    )
    assert m_def == pytest.approx(0.8)
    assert acc_def is True
    _, acc_neg = telemetry._resolve_online_em_update(
        prev={"online_em_m_hat": 0.1, "online_em_shock_streak": -1}, batch_vecs=[[1.0, 0.9]], ref_train=[], prev_steps=0
    )
    assert acc_neg is False
    _, acc_bool = telemetry._resolve_online_em_update(
        prev={"online_em_m_hat": 0.1, "online_em_shock_streak": True},
        batch_vecs=[[1.0, 0.9]],
        ref_train=[],
        prev_steps=0,
    )
    assert acc_bool is False
    _, acc_two = telemetry._resolve_online_em_update(
        prev={"online_em_m_hat": 0.1, "online_em_shock_streak": 2}, batch_vecs=[[1.0, 0.9]], ref_train=[], prev_steps=0
    )
    assert acc_two is True

    assert telemetry._resolve_eff_min_match_weight({"min_match_weight": 5.0}, None, 1.0) == 1.0
    assert telemetry._resolve_eff_min_match_weight({"min_match_weight": True}, {"fitted": True}, 1.0) == 1.0
    assert telemetry._resolve_eff_min_match_weight({"min_match_weight": 2.5}, {"fitted": True}, 1.0) == 2.5


def test_wave6_telemetry_compute_drift_telemetry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill surviving telemetry.py mutants in _compute_drift_telemetry wealth, alarm, streak, and rounding."""
    import math

    from fused_engine.cluster import incremental_drift
    from fused_engine.cluster.incremental_persist import telemetry
    from fused_engine.storage.models import ModelVersion, resolve_model_version

    with ProjectStore(tmp_path / "tele_compute") as st:
        st.initialize_layout("TeleCompute")
        with st.uow() as sess:
            sess.add(ModelVersion(version="v0001", kind="em", applied=True, metrics_json={}))
        con = duckdb.connect(":memory:")
        try:
            con.execute(
                "CREATE TABLE sp_ref (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
                "INSERT INTO sp_ref VALUES ('r1','r2',0.1,0.52),('r3','r4',0.2,0.55),('r5','r6',0.3,0.57),('r7','r8',0.4,0.60); "
                "CREATE TEMP TABLE _fused_inc_edges_overlay "
                "(source_dataset_l VARCHAR, unique_id_l VARCHAR, qual_uid_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, qual_uid_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
                "INSERT INTO _fused_inc_edges_overlay VALUES ('d','a1','a1','d','a2','a2',4.0,0.95), ('d','a3','a3','d','a4','a4',4.2,0.96);"
            )
            t1, _ = telemetry._compute_drift_telemetry(
                con=con, store=st, existing_edges_table="sp_ref", model_version="v0001", n_base_other=4, n_curr_other=4
            )
            assert t1 is not None
            assert (t1["pool_exhausted"], t1["alarmed"], t1["fitted"], t1["n_base_other"]) == (False, False, True, 4)
            assert len(t1["top_drift_features"]) == 2

            with st.uow() as sess:
                mv = resolve_model_version(sess, "v0001")
                assert mv is not None
                mv.metrics_json = {
                    "drift_telemetry": {
                        **t1,
                        "log_wealth": 700.5,
                        "alarmed": True,
                        "n_base_other": 0,
                        "online_em_m_hat": 0.1,
                        "online_em_shock_streak": 2,
                        "ref_offset": 10,
                    }
                }
            monkeypatch.setattr(telemetry, "update_online_em_m_gated", lambda m, *_a, **_kw: (m, False))
            t2, _ = telemetry._compute_drift_telemetry(
                con=con, store=st, existing_edges_table="sp_ref", model_version="v0001", n_base_other=None
            )
            monkeypatch.setattr(telemetry, "update_online_em_m_gated", incremental_drift.update_online_em_m_gated)
            assert t2 is not None
            assert t2["wealth"] == round(math.exp(700.0), 6)
            assert (t2["alarmed"], t2["pool_exhausted"], t2["online_em_shock_streak"]) == (True, True, 3)
            assert "n_base_other" not in t2

            class _ZeroMon:
                alarm_threshold = 20.0
                log_wealth = 0.0

                def export_state(self) -> dict[str, Any]:
                    return {"theta": [0.1, 0.2], "bias": 0.0, "means": [0.0, 0.0], "scales": [1.0, 1.0], "fitted": True}

                def top_drift_features(self, k: int = 2) -> list[tuple[str, float]]:
                    return [("match_weight", 0.12345), ("match_probability", 0.05)] if k == 2 else [("a", 0.1)] * k

            monkeypatch.setattr(
                telemetry,
                "_run_drift_ec2st",
                lambda *_a, **_kw: (
                    _ZeroMon(),
                    incremental_drift.DriftMonitorStep(
                        step=1, e_value=1.2345678, wealth=1.0, accuracy=0.54321, alarmed=False
                    ),
                ),
            )
            with st.uow() as sess:
                mv = resolve_model_version(sess, "v0001")
                assert mv is not None
                mv.metrics_json = {
                    "drift_telemetry": {
                        "steps": 1,
                        "log_wealth": -math.log(0.05) - 5e-13,
                        "alarmed": False,
                        "n_base_other": 1,
                        "online_em_shock_streak": 2,
                    }
                }
            con.execute("UPDATE _fused_inc_edges_overlay SET match_probability = 0.0")
            t3, _ = telemetry._compute_drift_telemetry(
                con=con, store=st, existing_edges_table="empty_ref", model_version="v0001"
            )
            assert t3 is not None
            assert (t3["alarmed"], t3["online_em_shock_streak"], t3["fitted"], t3["n_base_other"]) == (
                True,
                2,
                False,
                1,
            )
            assert (t3["e_value"], t3["accuracy"], t3["top_drift_features"][0]["weight"]) == (1.234568, 0.5432, 0.1235)

            class _HalfLogMon(_ZeroMon):
                log_wealth = 0.5

            monkeypatch.setattr(
                telemetry,
                "_run_drift_ec2st",
                lambda *_a, **_kw: (
                    _HalfLogMon(),
                    incremental_drift.DriftMonitorStep(step=2, e_value=1.5, wealth=1.6, accuracy=0.6, alarmed=False),
                ),
            )
            with st.uow() as sess:
                mv = resolve_model_version(sess, "v0001")
                assert mv is not None
                mv.metrics_json = {"drift_telemetry": {"steps": 1, "log_wealth": 1.5, "alarmed": False}}
            t4, _ = telemetry._compute_drift_telemetry(
                con=con, store=st, existing_edges_table="empty_ref", model_version="v0001"
            )
            assert t4 is not None
            assert t4["log_wealth"] == 2.0
        finally:
            con.close()


def test_wave6_staging_bridges_overlay_and_rollback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill surviving staging.py mutants across bridge serialization and persistence."""
    import time

    from fused_engine.cluster.incremental_persist import staging
    from fused_engine.storage.models import BridgeResolution, Job

    cids, wts = staging._parse_bridge_candidates(
        [
            {"id": ""},
            {"id": "c1", "weight": True},
            {"id": "c2", "weight": float("nan")},
            {"id": "c3", "weight": 1.23456},
        ]
    )
    assert (cids, wts) == (["c1", "c2", "c3"], {"c3": 1.2346})
    assert staging._serialize_bridge_candidates({"candidate_cluster_ids": ["c1"], "match_weights": "bad"}) == ["c1"]
    assert staging._serialize_bridge_candidates({"candidate_cluster_ids": ["c1"], "match_weights": {}}) == ["c1"]
    assert staging._serialize_bridge_candidates(
        {"candidate_cluster_ids": ["c1", "c2"], "match_weights": {"c1": 1.23456}}
    ) == [{"id": "c1", "weight": 1.2346}, "c2"]

    assert staging._persist_bridge_resolutions(store=object(), bridges_created=[{"uid": "1"}], record_count=1) == (  # type: ignore[arg-type]
        [],
        None,
    )
    with ProjectStore(tmp_path / "stg_bridges") as st:
        st.initialize_layout("StgBridges")
        assert staging._persist_bridge_resolutions(store=st, bridges_created=[], record_count=1) == ([], None)
        with st.uow() as sess:
            sess.add(Job(id="j_ex", kind="match_incremental", params_json=None, status="done", progress=0.5))
        orig_uow = st.uow
        tries = 0

        @contextlib.contextmanager
        def _flaky_uow() -> Any:
            nonlocal tries
            tries += 1
            if tries == 1:
                raise sqlite3.OperationalError("database is locked")
            with orig_uow() as s:
                yield s

        monkeypatch.setattr(time, "sleep", lambda _s: None)
        monkeypatch.setattr(st, "uow", _flaky_uow)
        b_ids, j_id = staging._persist_bridge_resolutions(
            store=st,
            bridges_created=[{"uid": "u1", "src": "a", "candidate_cluster_ids": ["c1"]}],
            record_count=1,
            job_id=None,
            model_version="v0002",
        )
        assert tries == 2
        assert len(b_ids) == 1
        assert j_id is not None
        assert len(j_id) == 16
        monkeypatch.setattr(st, "uow", orig_uow)
        b_ex, j_ex = staging._persist_bridge_resolutions(
            store=st,
            bridges_created=[{"uid": "u2", "src": "a", "candidate_cluster_ids": ["c1"]}],
            record_count=1,
            job_id="j_ex",
            model_version="v0002",
        )
        assert len(b_ex) == 1
        assert j_ex is None
        with st.get_sqlite_session() as sess:
            created_j = sess.get(Job, j_id)
            ex_j = sess.get(Job, "j_ex")
            assert created_j is not None
            assert created_j.progress == 1.0
            assert ex_j is not None
            assert ex_j.params_json == {"model_version": "v0002"}
            assert sess.query(BridgeResolution).count() == 2


def test_wave6_staging_init_and_overlay_helpers() -> None:
    """Kill surviving staging.py mutants in _infer_overlay_multisource, _dedup_overlay_rows, and _init_inc_base."""
    from fused_engine.cluster.incremental_persist import staging

    assert staging._infer_overlay_multisource([], {"a": "b"}, False) is False
    assert staging._infer_overlay_multisource([], None, True) is True
    assert staging._infer_overlay_multisource([("a", "1", "1", "b", "2", "2", 1.0, 0.5)], {"a": "b"}, None) is True
    assert staging._infer_overlay_multisource([("a", "1", "x", "b", "2", "2", 1.0, 0.5)], None, None) is True
    assert staging._infer_overlay_multisource([("a", "1", "1", "b", "2", "y", 1.0, 0.5)], None, None) is True
    assert staging._infer_overlay_multisource([("a", "a:1", "a:1", "b", "2", "2", 1.0, 0.5)], None, None) is True
    assert staging._infer_overlay_multisource([("a", "1", "1", "b", "b:2", "b:2", 1.0, 0.5)], None, None) is True
    assert staging._infer_overlay_multisource([("a", "1", "1", "b", "2", "2", 1.0, 0.5)], None, None) is False

    deduped = staging._dedup_overlay_rows(
        rows=[
            ("a", "1", "1", "a", "2", "2", float("nan"), 0.5),
            ("b", "2", "2", "a", "1", "1", 3.0, 0.8),
            ("a", "1", "1", "b", "2", "2", 3.0, 0.9),
            ("a", "3", "3", "a", "3", "3", 2.0, 0.7),
        ],
        src_canon_map=None,
        eff_ms=False,
        use_cmp=False,
    )
    assert len(deduped) == 2
    assert any(r[7] == 0.9 for r in deduped)

    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE VIEW v_cl AS SELECT 'c1' AS cluster_id, 'SRCA:1' AS unique_id")
        assert staging._init_inc_base(
            con=con, clusters_table="v_cl", is_ms=True, source_canon_map={"srca": "sa"}, update_active=False
        )
        assert con.execute("SELECT unique_id FROM _fused_inc_base").fetchone() == ("sa:1",)
        sqlutil.drop_rel(con, "_fused_inc_base")

        con.execute("CREATE VIEW v_other AS SELECT 'c1' AS cluster_id, 'u1' AS rec_id")
        assert staging._init_inc_base(
            con=con, clusters_table="v_other", is_ms=False, source_canon_map=None, update_active=False
        )
        assert con.execute("SELECT rec_id FROM _fused_inc_base").fetchone() == ("u1",)
        sqlutil.drop_rel(con, "_fused_inc_base")

        assert (
            staging._init_inc_base(
                con=con, clusters_table="missing_cl", is_ms=False, source_canon_map=None, update_active=False
            )
            is False
        )
        for tbl in ("a_clusters", "z_clusters"):
            con.execute(
                f"CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); CREATE TABLE {tbl} AS SELECT 'c1' AS cluster_id, 'u1' AS unique_id"
            )
            assert staging._init_inc_base(
                con=con, clusters_table=tbl, is_ms=False, source_canon_map=None, update_active=True
            )
            assert not sqlutil.table_exists(con, "clusters")
            assert staging._restore_base_tbl(con=con, clusters_table=tbl)
            sqlutil.drop_rel(con, "_fused_inc_base")
            sqlutil.drop_rel(con, tbl)
        assert staging._restore_base_tbl(con=con, clusters_table="missing") is False
    finally:
        con.close()


def test_wave6_staging_edges_and_restore() -> None:
    """Kill surviving staging.py mutants in overlays, rescored UIDs, cleanup, and rollback."""
    from types import SimpleNamespace

    from fused_engine.cluster.incremental_persist import staging

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE cl_ov (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO cl_ov VALUES ('c_old', 'SRCA:1'); "
            "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR);"
        )
        q_sql = staging._stage_incremental_overlay(
            con=con,
            new_clusters_assigned=[{"unique_id": "SRCA:1", "cluster_id": "c_new"}],
            clusters_table="cl_ov",
            source_canon_map=None,
        )
        assert not sqlutil.table_exists(con, "clusters")
        assert con.execute(q_sql).fetchall() == [("c_new", "SRCA:1")]

        staging._stage_incremental_edges_overlay(
            con=con,
            rows=[("srca", "1", "SRCA:1", "srcb", "2", "SRCB:2", 2.0, 0.8)],
            src_canon_map={"srca": "sa"},
            is_ms=False,
        )
        staging._stage_incremental_edges_overlay(
            con=con,
            rows=[("srcb", "2", "SRCB:2", "srca", "1", "sa:1", 5.0, 0.99)],
            src_canon_map={"srca": "sa"},
            is_ms=False,
        )
        assert con.execute("SELECT match_weight FROM _fused_inc_edges_overlay").fetchall() == [(5.0,)]

        con.execute(
            "INSERT INTO _fused_inc_edges_overlay VALUES ('srcb', '9', 'SRCB:9', 'srca', '1', 'SRCA:1', 3.0, 0.85)"
        )
        staging._stage_rescored_uids(
            con=con, rescored_pairs=[("SRCA:1", "1"), ("sa:1", "1")], src_canon_map={"srca": "sa"}, is_ms=False
        )
        assert con.execute("SELECT COUNT(*) FROM _fused_inc_edges_overlay").fetchone() == (0,)
        assert con.execute("SELECT COUNT(*) FROM _fused_inc_rescored_uids").fetchone() == (1,)

        for nm in (
            "_fused_inc_edges_batch",
            "_fused_inc_bridge_uids",
            "_fused_inc_new_cids",
            "_fused_inc_rescored_batch",
        ):
            con.execute(f"CREATE TABLE {nm} (x INT)")
        staging._drop_incremental_staging_rels(con)
        for nm in (
            "_fused_inc_edges_batch",
            "_fused_inc_edges_overlay",
            "_fused_inc_rescored_batch",
            "_fused_inc_rescored_uids",
            "_fused_inc_bridge_uids",
            "_fused_inc_new_cids",
        ):
            assert not sqlutil.table_exists(con, nm)

        hydrated: list[bool] = []

        def _hyd(con: Any = None) -> None:
            hydrated.append(True)

        fake_st: Any = SimpleNamespace(hydrate_views=_hyd, read_config=lambda: {"active_model_version": "v0001"})
        con.execute(
            "CREATE TABLE _fused_inc_base (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO _fused_inc_base VALUES ('c1', 'u1')"
        )
        staging._restore_base_view(
            raw_con=con, store=fake_st, clusters_table="a_clusters", update_active=True, in_mem=False
        )
        assert hydrated == [True]
        assert sqlutil.table_exists(con, "clusters")
        sqlutil.drop_rel(con, "clusters")
        sqlutil.drop_rel(con, "a_clusters")
        sqlutil.drop_rel(con, "_fused_inc_base")

        con.execute(
            "CREATE TABLE _fused_inc_overlay (cluster_id VARCHAR, unique_id VARCHAR); "
            "CREATE TABLE clusters_v0001 (x INT); CREATE TABLE clusters (x INT)"
        )
        staging.rollback_incremental_staging(con=con, store=fake_st, clusters_table="clusters_v0001")
        assert not sqlutil.table_exists(con, "clusters_v0001")
        assert not sqlutil.table_exists(con, "clusters")
    finally:
        con.close()


def test_wave6_edges_types_sql_and_pruning(tmp_path: Path) -> None:
    """Kill surviving edges.py mutants in type checks, SQL builders, widening, and pruning."""
    from fused_engine.cluster.incremental_persist import edges

    assert edges._edge_id_sql_type(ctype="BIGINT", allow_int_uid=True) == "BIGINT"
    assert edges._edge_id_sql_type(ctype="BIGINT", allow_int_uid=False) == "VARCHAR"
    assert edges._edge_id_sql_type(ctype="VARCHAR", allow_int_uid=False) == "VARCHAR"

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TEMP TABLE _fused_inc_edges_overlay AS "
            "SELECT 'sa' AS source_dataset_l, '1' AS unique_id_l, 'sa:1' AS qual_uid_l, "
            "'sb' AS source_dataset_r, '2' AS unique_id_r, 'sb:2' AS qual_uid_r, "
            "4.0::DOUBLE AS match_weight, 0.9::DOUBLE AS match_probability"
        )
        assert edges._overlay_col_fits_sql_type(con, "o.qual_uid_l", "VARCHAR") is True
        assert edges._overlay_allows_bigint_uids(con=con) is True
        assert edges._overlay_allows_bigint_uids(con=con, is_ms=True, has_src=False) is False

        desc_ok = [("other_int", "BIGINT"), ("id_l", "BIGINT"), ("id_r", "BIGINT"), ("join_key_l", "BIGINT")]
        assert edges._overlay_fits_edge_id_types(con, desc_ok, "id_l", "id_r", is_ms=False, has_src=False) is True
        assert (
            edges._overlay_fits_edge_id_types(
                con, [("join_key_l", "BIGINT")], "id_l", "id_r", is_ms=True, has_src=False
            )
            is True
        )
        con.execute("UPDATE _fused_inc_edges_overlay SET unique_id_r = 'bad'")
        assert edges._overlay_allows_bigint_uids(con=con) is False
        assert edges._overlay_fits_edge_id_types(con, desc_ok, "id_l", "id_r", is_ms=True, has_src=True) is False
        con.execute("UPDATE _fused_inc_edges_overlay SET unique_id_l = 'bad', unique_id_r = '2'")
        assert edges._overlay_fits_edge_id_types(con, desc_ok, "id_l", "id_r", is_ms=True, has_src=True) is False
        con.execute("UPDATE _fused_inc_edges_overlay SET unique_id_l = '1', unique_id_r = '2'")

        # Execute generated _edge_overlay_col_expr SQL directly in DuckDB (kills all 44 BitOr || mutants!)
        sel_ms = ", ".join(
            edges._edge_overlay_col_expr(c, ct, is_ms=True, has_src_cols=False, allow_int_uid=True)
            for c, ct in [
                ("unique_id_l", "VARCHAR"),
                ("unique_id_r", "VARCHAR"),
                ("join_key_l", "BIGINT"),
                ("join_key_r", "BIGINT"),
            ]
        )
        assert con.execute(f"SELECT {sel_ms} FROM _fused_inc_edges_overlay o").fetchone() == (
            "sa:1",
            "sb:2",
            "sa-__-1",
            "sb-__-2",
        )

        # _widen_physical_edge_id_cols must NOT widen join_key_l when is_ms=False and allow_int=True
        con.execute("CREATE TABLE phys_jk (unique_id_l BIGINT, unique_id_r BIGINT, join_key_l BIGINT)")
        upd_jk = edges._widen_physical_edge_id_cols(
            con=con,
            q_tbl='"phys_jk"',
            desc=[("unique_id_l", "BIGINT"), ("unique_id_r", "BIGINT"), ("join_key_l", "BIGINT")],
            el="unique_id_l",
            er="unique_id_r",
            is_ms=False,
            allow_int=True,
        )
        assert dict(upd_jk)["join_key_l"] == "BIGINT"

        # Mixed-case endpoint SQL builders executed in DuckDB
        cmap = {"srca": "SalesA", "srcb": "SalesB"}
        con.execute(
            "CREATE TABLE t_edge (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR); "
            "INSERT INTO t_edge VALUES ('SrcA', '1', 'SrcB', '2'); "
            "CREATE TABLE t_bare (unique_id_l VARCHAR, unique_id_r VARCHAR); "
            "INSERT INTO t_bare VALUES ('SrcA:1', 'SrcB:2'); "
            "CREATE TEMP TABLE _fused_inc_rescored_uids (qual_uid VARCHAR, bare_uid VARCHAR); "
            "INSERT INTO _fused_inc_rescored_uids VALUES ('SRCA:1', '1');"
        )
        con.execute("UPDATE _fused_inc_edges_overlay SET qual_uid_l = 'SRCA:1', qual_uid_r = 'SRCB:2'")
        pm_ms = edges._edge_pair_match_cond(
            alias="t", q_el='"unique_id_l"', q_er='"unique_id_r"', src_canon_map=cmap, is_ms=True, has_src=True
        )
        pm_ss = edges._edge_pair_match_cond(
            alias="t", q_el='"unique_id_l"', q_er='"unique_id_r"', src_canon_map=cmap, is_ms=False, has_src=False
        )
        rm_ss = edges._edge_rescored_match_cond(
            alias="t", q_el='"unique_id_l"', q_er='"unique_id_r"', src_canon_map=cmap, is_ms=False, has_src=False
        )
        assert (
            edges._edge_table_endpoint_cmp_sql(
                alias="t", q_col='"unique_id_l"', side="l", src_canon_map={}, is_ms=False, has_src=False
            )
            == 'CAST(t."unique_id_l" AS VARCHAR)'
        )
        assert con.execute(f"SELECT 1 FROM t_edge t, _fused_inc_edges_overlay o WHERE {pm_ms}").fetchone() == (1,)
        assert con.execute(f"SELECT 1 FROM t_bare t, _fused_inc_edges_overlay o WHERE {pm_ss}").fetchone() == (1,)
        assert con.execute(f"SELECT 1 FROM t_bare t, _fused_inc_rescored_uids r WHERE {rm_ss}").fetchone() == (1,)

        # Early return when missing right pair id col
        con.execute("CREATE TABLE bad_edge (unique_id_l VARCHAR, match_weight DOUBLE)")
        edges._append_edges_to_physical_table(
            con=con, tbl="bad_edge", src_canon_map={}, is_ms=False, has_overlay=True, has_rescored=False
        )

        # Pruning + parquet helpers
        assert (
            edges._build_prune_existence_checks(
                q_el='"id_l"',
                q_er='"id_r"',
                src_canon_map={},
                is_ms=False,
                has_src=False,
                has_rescored=False,
                has_overlay=False,
            )
            == []
        )
        pq_p = tmp_path / "sib.parquet"
        sqlutil.copy_parquet_atomic(
            con,
            "SELECT 'u9' AS id_l, 'u8' AS id_r, 3.0::DOUBLE AS match_weight, 0.8::DOUBLE AS match_probability",
            pq_p,
        )
        assert (
            edges._prune_touched_scored_parquet(
                con=con, pq_path=pq_p, src_canon_map={}, is_ms=False, has_overlay=False, has_rescored=False
            )
            is False
        )
        assert (
            edges._prune_touched_scored_parquet(
                con=con, pq_path=pq_p, src_canon_map={}, is_ms=False, has_overlay=True, has_rescored=False
            )
            is False
        )
        con.execute(
            "DELETE FROM _fused_inc_edges_overlay; INSERT INTO _fused_inc_edges_overlay VALUES ('d','u9','u9','d','u8','u8',4.0,0.9)"
        )
        assert (
            edges._prune_touched_scored_parquet(
                con=con, pq_path=pq_p, src_canon_map={}, is_ms=False, has_overlay=True, has_rescored=False
            )
            is True
        )
    finally:
        con.close()


def test_wave6_edges_dir_mount_and_merge(tmp_path: Path) -> None:
    """Kill surviving edges.py mutants in scored dir lookup, view mounting, and merged edge writes."""
    from types import SimpleNamespace

    from fused_engine.cluster.incremental_persist import edges

    pdir = tmp_path / "pairs"
    fake_st: Any = SimpleNamespace(pairs_dir=pdir)
    assert edges._find_version_scored_dir(fake_st, "v1", None) == pdir / "incremental" / "scored" / "v1"
    scored_root = pdir / "incremental" / "scored"
    scored_root.mkdir(parents=True)
    (scored_root / "v0001").write_text("not_a_dir", encoding="utf-8")
    (scored_root / "v0002").mkdir()
    assert edges._find_version_scored_dir(fake_st, "v1", None) == scored_root / "v1"
    assert edges._sibling_scored_parquets(tmp_path / "missing_vd") == []

    vd = tmp_path / "vd_test"
    vd.mkdir()
    con = duckdb.connect(":memory:")
    try:
        edges._mount_version_scored_views(con=con, store=fake_st, vd=vd, update_active=True)
        assert not sqlutil.table_exists(con, "scored_vd_test")

        sib_a = vd / "a_part.parquet"
        sib_z = vd / "z_part.parquet"
        inc_pq = vd / "incremental_edges.parquet"
        sqlutil.copy_parquet_atomic(
            con,
            "SELECT 1::BIGINT AS id_l, 2::BIGINT AS id_r, 3.0::DOUBLE AS match_weight, 0.9::DOUBLE AS match_probability",
            sib_a,
        )
        sqlutil.copy_parquet_atomic(
            con, "SELECT 'u3' AS unique_id_l, 'u4' AS unique_id_r, 3.0::DOUBLE AS match_weight", sib_z
        )
        sqlutil.copy_parquet_atomic(
            con,
            "SELECT 20::BIGINT AS unique_id_l, 21::BIGINT AS unique_id_r, 100::BIGINT AS join_key_l, 101::BIGINT AS join_key_r, 99::BIGINT AS other_int, 'a' AS source_dataset_l, 'b' AS source_dataset_r, 2.0::DOUBLE AS match_weight, 0.7::DOUBLE AS match_probability",
            inc_pq,
        )
        assert edges._sibling_scored_parquets(vd) == [sib_a, sib_z]
        assert (
            edges._default_inc_edge_desc(con=con, siblings=[sib_a, sib_z], inc_pq=inc_pq, had_inc=True)[0][0] == "id_l"
        )

        edges._mount_version_scored_views(con=con, store=fake_st, vd=vd, update_active=False)
        assert sqlutil.table_exists(con, "scored_vd_test")
        assert not sqlutil.table_exists(con, "scored_pairs")

        con.execute(
            "CREATE TEMP TABLE _fused_inc_rescored_uids (qual_uid VARCHAR, bare_uid VARCHAR); INSERT INTO _fused_inc_rescored_uids VALUES ('a:10', '10')"
        )
        edges._write_merged_inc_edges_file(
            con=con,
            inc_pq=inc_pq,
            siblings=[],
            src_canon_map={},
            is_ms=False,
            has_overlay=False,
            has_rescored=True,
            had_inc=True,
        )
        assert pq.read_schema(inc_pq).field("unique_id_l").type == "int64"

        con.execute(
            "CREATE TEMP TABLE _fused_inc_edges_overlay AS "
            "SELECT 'a' AS source_dataset_l, '20' AS unique_id_l, 'a:20' AS qual_uid_l, "
            "'b' AS source_dataset_r, '21' AS unique_id_r, 'b:21' AS qual_uid_r, 4.0::DOUBLE AS match_weight, 0.9::DOUBLE AS match_probability"
        )
        edges._write_merged_inc_edges_file(
            con=con,
            inc_pq=inc_pq,
            siblings=[],
            src_canon_map={},
            is_ms=True,
            has_overlay=True,
            has_rescored=False,
            had_inc=True,
        )
        sc_after = pq.read_schema(inc_pq)
        assert (str(sc_after.field("join_key_l").type), str(sc_after.field("other_int").type)) == ("string", "int64")
        assert pq.read_metadata(inc_pq).num_rows == 1
    finally:
        con.close()


def test_wave6_edges_write_parquet_and_inmem(tmp_path: Path) -> None:
    """Kill remaining edges.py mutants in _write_incremental_edges_parquet and in-mem persistence."""
    from types import SimpleNamespace

    from fused_engine.cluster.incremental_persist import edges

    pdir = tmp_path / "pairs"
    scored_root = pdir / "incremental" / "scored"
    vd_sub = scored_root / "v0003"
    vd_sub.mkdir(parents=True)
    fake_st: Any = SimpleNamespace(pairs_dir=pdir)

    con = duckdb.connect(":memory:")
    try:
        sib_sub = vd_sub / "part_0.parquet"
        sqlutil.copy_parquet_atomic(
            con,
            "SELECT 'a' AS source_dataset_l, '10' AS unique_id_l, 'b' AS source_dataset_r, '11' AS unique_id_r, 3.0::DOUBLE AS match_weight",
            sib_sub,
        )
        con.execute(
            "CREATE TEMP TABLE _fused_inc_rescored_uids (qual_uid VARCHAR, bare_uid VARCHAR); INSERT INTO _fused_inc_rescored_uids VALUES ('a:10', '10')"
        )
        edges._write_incremental_edges_parquet(
            con=con,
            store=fake_st,
            model_version="v0003",
            cfg=None,
            src_canon_map={},
            is_ms=False,
            update_active=True,
            has_overlay=False,
            has_rescored=False,
        )
        assert not sqlutil.table_exists(con, "scored_v0003")
        edges._write_incremental_edges_parquet(
            con=con,
            store=fake_st,
            model_version="v0004",
            cfg=None,
            src_canon_map={},
            is_ms=False,
            update_active=True,
            has_overlay=False,
            has_rescored=True,
        )
        assert not (scored_root / "v0004").exists()
        edges._write_incremental_edges_parquet(
            con=con,
            store=fake_st,
            model_version="v0003",
            cfg=None,
            src_canon_map={},
            is_ms=True,
            update_active=False,
            has_overlay=False,
            has_rescored=True,
        )
        assert sqlutil.table_exists(con, "scored_v0003")

        edges._persist_incremental_scored_edges(
            con=con,
            store=fake_st,
            existing_edges_table="scored_pairs",
            model_version="v9",
            cfg=None,
            src_canon_map={},
            is_ms=False,
            update_active=False,
        )
        assert not sqlutil.table_exists(con, "scored_pairs")
        con.execute(
            "CREATE TEMP TABLE _fused_inc_edges_overlay AS "
            "SELECT 'a' AS source_dataset_l, '20' AS unique_id_l, 'a:20' AS qual_uid_l, "
            "'b' AS source_dataset_r, '21' AS unique_id_r, 'b:21' AS qual_uid_r, 4.0::DOUBLE AS match_weight, 0.9::DOUBLE AS match_probability"
        )
        edges._persist_inmem_scored_edges(
            con=con,
            model_version="v9",
            src_canon_map={},
            is_ms=False,
            update_active=False,
            has_overlay=True,
            has_rescored=False,
        )
        assert sqlutil.table_exists(con, "scored_v9")
        assert not sqlutil.table_exists(con, "scored_pairs")
    finally:
        con.close()


def test_wave6_backup_resolve_and_sqlite_rollback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill surviving backup.py mutants in path resolution, rollback flags, and SQLite selective rollback."""
    from types import SimpleNamespace

    from fused_engine.cluster.incremental_persist import backup
    from fused_engine.storage import models as storage_models
    from fused_engine.storage.models import BridgeResolution, ClusterTombstone, Job

    b0 = backup._PersistBackupState()
    assert isinstance(b0.parquet_backups, list)
    assert b0.parquet_backups == []
    assert backup._needs_persist_rollback(backup._PersistBackupState(created_bridge_ids=["b1"])) is True
    assert backup._needs_persist_rollback(backup._PersistBackupState(created_tombstone_ids=[1])) is True
    assert backup._needs_persist_rollback(backup._PersistBackupState(drift_telemetry_persisted=True)) is True

    cache_d = tmp_path / "cache_res"
    cache_d.mkdir()
    (cache_d / "clusters_v0002.parquet").write_bytes(b"x")
    (cache_d / "clusters_custom.parquet").write_bytes(b"y")
    st_res: Any = SimpleNamespace(cache_dir=cache_d, project_dir=tmp_path)
    assert backup._resolve_target_clusters_parquet(st_res, "clusters_v1", "v2") == cache_d / "clusters_v0002.parquet"
    assert (
        backup._resolve_target_clusters_parquet(st_res, "clusters_custom", "v2") == cache_d / "clusters_custom.parquet"
    )

    with ProjectStore(tmp_path / "bak_full") as st:
        st.initialize_layout("BakFull")
        with st.uow() as sess:
            sess.add(Job(id="j_a", kind="em", params_json={}, status="done", progress=1.0))
            sess.add(Job(id="j_inc", kind="match_incremental", params_json={}, status="done", progress=1.0))
            sess.add(Job(id="j_z", kind="em", params_json={}, status="done", progress=1.0))
            sess.flush()
            b_del = BridgeResolution(incremental_job_id="j_inc", uid="u1", src="a", candidate_cluster_ids_json=["c1"])
            b_keep = BridgeResolution(incremental_job_id="j_a", uid="u2", src="a", candidate_cluster_ids_json=["c1"])
            t_del = ClusterTombstone(old_cluster_id="o1", new_cluster_id="n1", event_type="merge", batch_id="b")
            t_keep = ClusterTombstone(old_cluster_id="o2", new_cluster_id="n2", event_type="merge", batch_id="b")
            sess.add_all([b_del, b_keep, t_del, t_keep])
            sess.flush()
            bd_id, bk_id, td_id, tk_id = b_del.id, b_keep.id, t_del.id, t_keep.id

            called_rmv: list[str] = []

            def _spy_rmv(s: Any, v: str) -> Any:
                called_rmv.append(v)
                return storage_models.resolve_model_version(s, v)

            monkeypatch.setattr(backup, "resolve_model_version", _spy_rmv)
            backup._restore_drift_telemetry_in_session(sess, backup._PersistBackupState(drift_model_version="v0001"))
            assert called_rmv == []
            monkeypatch.setattr(backup, "resolve_model_version", storage_models.resolve_model_version)

        backup._rollback_sqlite_bridges(
            st,
            backup._PersistBackupState(
                created_bridge_ids=[bd_id], created_tombstone_ids=[td_id], created_job_id="j_inc"
            ),
        )
        with st.get_sqlite_session() as sess:
            assert sess.get(Job, "j_inc") is None
            assert sess.get(Job, "j_a") is not None
            assert sess.get(Job, "j_z") is not None
            assert sess.get(BridgeResolution, bd_id) is None
            assert sess.get(BridgeResolution, bk_id) is not None
            assert sess.get(ClusterTombstone, td_id) is None
            assert sess.get(ClusterTombstone, tk_id) is not None


def test_wave6_backup_two_source_and_inmem_rollback(tmp_path: Path) -> None:
    """Kill surviving backup.py mutants in _count_two_source_sizes and in-memory snapshot rollback."""
    from types import SimpleNamespace

    from fused_engine.cluster.incremental_persist import backup

    con = duckdb.connect(":memory:")
    try:
        assert backup._count_two_source_sizes(con, "missing_tbl") is None
        con.execute("CREATE TABLE s1 (source_dataset VARCHAR); INSERT INTO s1 VALUES ('a'), ('a');")
        assert backup._count_two_source_sizes(con, "s1") is None
        con.execute("CREATE TABLE s3 (source_dataset VARCHAR); INSERT INTO s3 VALUES ('a'), ('b'), ('c');")
        assert backup._count_two_source_sizes(con, "s3") is None
        con.execute(
            "CREATE TABLE s2 (source_dataset VARCHAR); INSERT INTO s2 VALUES ('a'), ('a'), ('b'), ('b'), ('b'), ('b'), ('b');"
        )
        assert backup._count_two_source_sizes(con, "s2") == (2, 5)

        written: list[str] = []
        hyd_cnt = 0

        def _write_pq(sql: str, path: Path, con: Any = None, mount_view_as: str | None = None) -> None:
            written.append(str(mount_view_as))
            sqlutil.copy_parquet_atomic(con, sql, path)
            if mount_view_as and con is not None:
                con.execute(
                    f'CREATE OR REPLACE VIEW "{mount_view_as}" AS SELECT * FROM read_parquet({sqlutil.sql_str(path)})'
                )

        def _hyd(con: Any = None) -> None:
            nonlocal hyd_cnt
            hyd_cnt += 1

        d_cache = tmp_path / "d_cache"
        d_cache.mkdir()
        (d_cache / "clusters_v0001.parquet").write_bytes(b"stub")
        dummy_st: Any = SimpleNamespace(
            cache_dir=d_cache,
            project_dir=tmp_path,
            write_parquet_atomic=_write_pq,
            hydrate_views=_hyd,
            read_config=lambda: {"active_model_version": "v0001"},
        )
        for ctbl in ("a_clusters", "z_clusters"):
            con.execute(
                f"CREATE TABLE {ctbl} (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO {ctbl} VALUES ('c1', 'SrcA:1')"
            )
            snap_b = backup._PersistBackupState()
            backup._snapshot_inmem_clusters_before_persist(con, dummy_st, ctbl, "v0001", snap_b)
            assert snap_b.inmem_cl_snap is not None
            backup._persist_incremental_cluster_assignments(
                con=con,
                store=dummy_st,
                new_clusters_assigned=[{"unique_id": "SrcA:1", "cluster_id": "c2"}],
                clusters_table=ctbl,
                model_version="v0001",
                backup=snap_b,
            )
            assert snap_b.parquet_backups == []
            assert con.execute(f"SELECT cluster_id, unique_id FROM {ctbl}").fetchone() == ("c2", "SrcA:1")
            backup._rollback_persist_backup_state(
                con=con, store=dummy_st, clusters_table=ctbl, update_active=True, backup=snap_b
            )
            assert hyd_cnt == 0
            assert con.execute("SELECT cluster_id FROM clusters").fetchone() == ("c1",)
            backup._cleanup_persist_backup_state(con, snap_b)
            assert not sqlutil.table_exists(con, str(snap_b.inmem_cl_snap))
            sqlutil.drop_rel(con, ctbl)
            sqlutil.drop_rel(con, "clusters")
        backup._cleanup_persist_backup_state(con, backup._PersistBackupState(inmem_cl_snap=None))
    finally:
        con.close()


def test_wave6_backup_persist_coordinator_locks_and_link_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill remaining backup.py mutants in persist_incremental_results locks, defaults, and link_only sizes."""
    from types import SimpleNamespace

    from fused_engine.cluster.incremental_persist import backup

    locks_entered: list[str] = []

    class _RecLock:
        def __init__(self, name: str) -> None:
            self._name = name

        def __enter__(self) -> None:
            locks_entered.append(self._name)

        def __exit__(self, *_a: Any) -> None:
            return None

    seen_drifts: list[dict[str, Any]] = []
    seen_br: list[int] = []

    def _stub_drift(con: Any, store: Any, ex: str, mv: str, **kw: Any) -> tuple[dict[str, Any], None]:
        seen_drifts.append(dict(kw))
        return {"steps": 1}, None

    def _stub_br(_s: Any, _b: Any, n: int, **_kw: Any) -> tuple[list[str], str | None]:
        seen_br.append(n)
        return [], None

    monkeypatch.setattr(backup, "_compute_drift_telemetry", _stub_drift)
    monkeypatch.setattr(backup, "_persist_incremental_scored_edges", lambda *_a, **_kw: None)
    monkeypatch.setattr(incremental, "_persist_bridge_resolutions", _stub_br)

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO clusters VALUES ('c1', 'a:1'), ('c1', 'a:2'), ('c2', 'b:1'), ('c2', 'b:2'), ('c2', 'b:3'), ('c2', 'b:4'); "
            "CREATE TEMP TABLE _fused_inc_edges_overlay "
            "(source_dataset_l VARCHAR, unique_id_l VARCHAR, qual_uid_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, qual_uid_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
            "INSERT INTO _fused_inc_edges_overlay VALUES ('a','1','a:1','b','1','b:1',4.0,0.9);"
        )
        cfg_val: dict[str, Any] | None = {"link_mode": "link_only", "sources": [{"name": "a"}, {"name": "b"}]}
        st_lock: Any = SimpleNamespace(
            _sqlite_lock=_RecLock("sqlite"),
            _lock=_RecLock("main"),
            in_memory=True,
            project_dir=tmp_path,
            read_config=lambda: cfg_val,
            write_parquet_atomic=lambda sql, p, con=None, mount_view_as=None: None,
        )
        backup.persist_incremental_results(con=con, store=st_lock, assignments=[], bridges=[{"uid": "u1"}])
        assert locks_entered == ["sqlite", "main"]
        assert seen_br == [0]
        assert seen_drifts[-1]["link_only"] is True
        assert (seen_drifts[-1]["n_base_records"], seen_drifts[-1]["n_base_other"]) == (2, 4)

        con.execute("CREATE TABLE cl_ss (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO cl_ss VALUES ('c1', '1')")
        con.execute("CREATE TEMP TABLE _fused_inc_base AS SELECT cluster_id, unique_id FROM cl_ss")
        backup.persist_incremental_results(
            con=con,
            store=st_lock,
            assignments=[{"unique_id": "2", "cluster_id": "c1"}, {"unique_id": "3", "cluster_id": "c1"}],
            bridges=[{"uid": "u2"}],
            clusters_table="cl_ss",
        )
        assert seen_br[-1] == 2
        assert seen_drifts[-1]["link_only"] is False

        cfg_val = None
        con.execute(
            "CREATE TABLE cl_3s (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO cl_3s VALUES ('c1', 'a:1'), ('c2', 'b:1'), ('c3', 'c:1')"
        )
        backup.persist_incremental_results(con=con, store=st_lock, assignments=[], bridges=[], clusters_table="cl_3s")
        assert seen_drifts[-1]["link_only"] is False

        pq_calls: list[str] = []
        st_lock.write_parquet_atomic = lambda sql, p, con=None, mount_view_as=None: pq_calls.append(str(p))
        sqlutil.drop_rel(con, "_fused_inc_edges_overlay")
        sqlutil.drop_rel(con, "_fused_inc_base")
        backup.persist_incremental_results(con=con, store=st_lock, assignments=[], bridges=[], clusters_table="cl_3s")
        assert pq_calls == []
        backup._record_persist_tombstones_and_telemetry(
            store=st_lock,
            tombstones=[],
            drift_telemetry=None,
            prev_drift_telemetry=None,
            backup=backup._PersistBackupState(),
            job_id=None,
            model_version="v0001",
            telemetry_out=None,
        )
    finally:
        con.close()


def test_wave7_persist_telemetry_edges_and_ec2st(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill surviving telemetry.py mutants across edge fetching, vertex-disjoint slice, ec2st, and snapshot count."""
    from types import SimpleNamespace

    from fused_engine.cluster.incremental_persist import telemetry as telem_mod

    class _FakeRes:
        def __init__(self, one: Any = None, all_rows: list[Any] | None = None) -> None:
            self._one = one
            self._all = all_rows or []

        def fetchone(self) -> Any:
            return self._one

        def fetchall(self) -> list[Any]:
            return self._all

    class _StubEdgeCon:
        def __init__(self, *, count_row: Any = None, rows: list[Any] | None = None) -> None:
            self._count_row = count_row
            self._rows = rows or []
            self.exec_calls = 0

        def execute(self, _sql: str, _params: Any = None) -> _FakeRes:
            self.exec_calls += 1
            return _FakeRes(one=self._count_row, all_rows=self._rows)

    monkeypatch.setattr(telem_mod, "_table_exists", lambda _c, _t: True)
    monkeypatch.setattr(sqlutil, "describe_cols", lambda _c, _t: ["match_weight"])
    assert telem_mod._count_valid_edge_drift_rows(_StubEdgeCon(count_row=None), "t") == 0  # type: ignore[arg-type]

    nan_rows = [(None, 0.5), (float("nan"), 0.5), (0.5, float("nan")), (0.5, None), (1.0, 0.25)]
    assert telem_mod._collect_edge_drift_vectors(_StubEdgeCon(rows=nan_rows), "t") == [[1.0, 0.25]]  # type: ignore[arg-type]
    monkeypatch.undo()

    con = duckdb.connect(":memory:")
    try:
        consumed = 0

        def _yield_305(_c: Any, _sql: str, *, chunk_size: int = 2048) -> Any:
            nonlocal consumed
            for idx in range(305):
                consumed += 1
                yield (f"u{idx}", f"v{idx}", float(idx), 0.7)

        monkeypatch.setattr(sqlutil, "iter_rows", _yield_305)
        vec_300 = telem_mod._collect_vertex_disjoint_vectors(con, "SELECT 1", limit=300, offset=0)
        assert (len(vec_300), consumed) == (300, 300)

        valid_p = {
            "fitted": True,
            "theta": [0.1, 0.2],
            "means": [0.0, 0.5],
            "scales": [1.0, 2.0],
            "bias": 0.0,
            "ref_offset": 0,
            "ref_train_count": 1,
            "log_wealth": 2.0,
        }
        mon_empty, _ = telem_mod._run_drift_ec2st([], [[1.0, 0.9]], prev_state=valid_p, eval_ref_vecs=())
        assert mon_empty._raw_ref_train == [[0.0, 0.0]]
        mon_w1, st_w1 = telem_mod._run_drift_ec2st([[0.0, 0.5]], [[1.0, 0.8]], prev_state=valid_p, eval_ref_vecs=())
        assert (mon_w1.wealth, st_w1.wealth) == (1.0, 1.0)

        con.execute("CREATE TABLE _fused_drift_ref_v0001 (idx BIGINT, mw DOUBLE, mp DOUBLE)")
        spy_c = _StubEdgeCon()
        assert telem_mod._read_drift_ref_slice(spy_c, SimpleNamespace(in_memory=True), "v0001", start=0, count=0) == []  # type: ignore[arg-type]
        assert spy_c.exec_calls == 0
    finally:
        con.close()

    with ProjectStore(tmp_path / "tele_disk_cnt") as st_d:
        st_d.initialize_layout("TeleDiskCnt")
        con_d = st_d.get_duckdb_cursor()
        try:
            assert telem_mod._count_drift_ref_snapshot(con_d, st_d, "v0001") == 0
        finally:
            con_d.close()


def test_wave7_persist_telemetry_compute_and_em() -> None:
    """Kill surviving telemetry.py mutants in _compute_drift_telemetry pool_exhausted, link_only, and online EM."""
    from fused_engine.cluster.incremental_persist import telemetry as telem_mod
    from fused_engine.storage.models import ModelVersion

    def _mv_metrics(m_hat: float) -> dict[str, Any]:
        return {
            "drift_telemetry": {
                "fitted": True,
                "theta": [0.1, 0.2],
                "means": [0.0, 0.5],
                "scales": [1.0, 2.0],
                "bias": 0.0,
                "ref_offset": 1,
                "ref_train_count": 1,
                "steps": 1,
                "online_em_m_hat": m_hat,
                "online_em_shock_streak": 1,
            }
        }

    with ProjectStore(":memory:") as st_m:
        st_m.initialize_layout("TeleM")
        con_m = duckdb.connect(":memory:")
        try:
            con_m.execute(
                "CREATE TABLE _fused_drift_ref_v0001 AS SELECT i::BIGINT AS idx, i::DOUBLE AS mw, 0.5::DOUBLE AS mp FROM range(5) t(i); "
                "CREATE TABLE _fused_inc_edges_overlay AS SELECT 1.0::DOUBLE AS match_weight, 0.7::DOUBLE AS match_probability "
                "UNION ALL SELECT -1.0::DOUBLE AS match_weight, 0.3::DOUBLE AS match_probability;"
            )
            with st_m.uow() as sess:
                sess.add(
                    ModelVersion(
                        version="v0001", kind="em", applied=True, threshold_weight=0.0, metrics_json=_mv_metrics(0.5)
                    )
                )
            dt_ok, _ = telem_mod._compute_drift_telemetry(
                con_m,
                st_m,
                "missing_base",
                "v0001",
                n_base_records=10,
                n_curr_records=5,
                n_base_other=40,
                n_curr_other=5,
            )
            assert dt_ok is not None
            assert dt_ok["pool_exhausted"] is False
            assert dt_ok["prior_shift_bits"] == pytest.approx(1.0)
            assert dt_ok["online_em_shock_streak"] == 0
            assert dt_ok["online_em_m_hat"] == 0.603456

            con_m.execute(
                "DELETE FROM _fused_inc_edges_overlay; INSERT INTO _fused_inc_edges_overlay VALUES (1.0, 0.9);"
            )
            with st_m.uow() as sess:
                mv = sess.get(ModelVersion, "v0001")
                assert mv is not None
                mv.metrics_json = _mv_metrics(0.1)
            dt_rej, _ = telem_mod._compute_drift_telemetry(con_m, st_m, "missing_base", "v0001")
            assert dt_rej is not None
            assert dt_rej["online_em_shock_streak"] == 2
        finally:
            con_m.close()


def test_wave7_persist_staging_mutant_kills() -> None:
    """Kill surviving staging.py mutants across base init, rescoring case, overlay dedup, and rollback."""
    from types import SimpleNamespace

    from fused_engine.cluster.incremental_persist import staging

    con = duckdb.connect(":memory:")
    try:
        cl_name = "".join(["clus", "ters"])
        con.execute(
            f"CREATE TABLE {cl_name} (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO {cl_name} VALUES ('c1', 'u1')"
        )
        assert staging._init_inc_base(con, cl_name, is_ms=False, source_canon_map=None, update_active=True) is True
        assert staging._restore_base_tbl(con, cl_name, update_active=True) is True
        assert sqlutil.table_exists(con, "clusters")

        con.execute("CREATE VIEW clusters_v2 AS SELECT 'c1' AS cluster_id, 'u1' AS unique_id")
        con.execute("CREATE TABLE _fused_inc_base_tbl (cluster_id VARCHAR, unique_id VARCHAR)")
        assert staging._restore_base_tbl(con, "clusters_v2", update_active=True) is True
        assert not sqlutil.table_exists(con, "clusters")
        sqlutil.drop_rel(con, "clusters_v2")

        con.execute(
            "CREATE TABLE _fused_inc_rescored_uids (qual_uid VARCHAR, bare_uid VARCHAR); INSERT INTO _fused_inc_rescored_uids VALUES ('srca:1', '1')"
        )
        con.execute(
            "CREATE TABLE _fused_inc_edges_overlay "
            "(source_dataset_l VARCHAR, unique_id_l VARCHAR, qual_uid_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, qual_uid_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
            "INSERT INTO _fused_inc_edges_overlay VALUES ('srca', '9', 'srca:9', 'srcb', '2', 'srcb:2', 3.0, 0.9);"
        )
        staging._stage_rescored_uids(con, [("SRCA:1", "1"), ("SRCB:2", "2")], {}, is_ms=True)
        assert con.execute("SELECT COUNT(*) FROM _fused_inc_rescored_uids").fetchone() == (2,)
        assert con.execute("SELECT COUNT(*) FROM _fused_inc_edges_overlay").fetchone() == (0,)

        row_ss = ("", "1", "1", "", "2", "SRC_X:2", 2.0, 0.8)
        staging._stage_incremental_edges_overlay(con, [row_ss], None, is_ms=False)
        staging._stage_incremental_edges_overlay(con, [(*row_ss[:6], 4.0, 0.95)], None, is_ms=False)
        assert con.execute("SELECT COUNT(*), MAX(match_weight) FROM _fused_inc_edges_overlay").fetchone() == (1, 4.0)

        hyd_calls = 0

        def _hyd_spy(con: Any = None) -> None:
            nonlocal hyd_calls
            hyd_calls += 1

        no_inmem_store: Any = SimpleNamespace(hydrate_views=_hyd_spy, read_config=dict)
        for tbl_nm in ("a_clusters", "z_clusters"):
            con.execute("CREATE TEMP TABLE _fused_inc_base AS SELECT 'c1' AS cluster_id, 'u1' AS unique_id")
            con.execute(f"CREATE VIEW {tbl_nm} AS SELECT 'c1' AS cluster_id, 'u1' AS unique_id")
            staging.rollback_incremental_staging(con, no_inmem_store, clusters_table=tbl_nm)
            assert hyd_calls == 0
            assert sqlutil.table_exists(con, "clusters")
            sqlutil.drop_rel(con, tbl_nm)
            sqlutil.drop_rel(con, "clusters")

            con.execute(
                "CREATE TABLE _fused_inc_base_tbl (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO _fused_inc_base_tbl VALUES ('c1', 'u1')"
            )
            staging.rollback_incremental_staging(con, no_inmem_store, clusters_table=tbl_nm)
            assert sqlutil.table_exists(con, "clusters")
            sqlutil.drop_rel(con, tbl_nm)
            sqlutil.drop_rel(con, "clusters")
    finally:
        con.close()


def test_wave7_persist_edges_mutant_kills(tmp_path: Path) -> None:
    """Kill all 7 surviving edges.py mutants."""
    from types import SimpleNamespace

    from fused_engine.cluster.incremental_persist import edges

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE _fused_inc_edges_overlay "
            "(source_dataset_l VARCHAR, unique_id_l VARCHAR, qual_uid_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, qual_uid_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
            "INSERT INTO _fused_inc_edges_overlay VALUES ('a', '1', 'a:1', 'b', '2', 'b:2', 4.0, 0.9);"
        )
        assert edges._overlay_allows_bigint_uids(con, is_ms=True) is True
        con.execute(
            "DELETE FROM _fused_inc_edges_overlay; INSERT INTO _fused_inc_edges_overlay VALUES ('a', 'x1', 'a:x1', 'b', 'abc', 'b:abc', 4.0, 0.9);"
        )
        desc_jk = [("unique_id_l", "VARCHAR"), ("unique_id_r", "VARCHAR"), ("join_key_r", "BIGINT")]
        assert (
            edges._overlay_fits_edge_id_types(con, desc_jk, "unique_id_l", "unique_id_r", is_ms=False, has_src=True)
            is False
        )
        assert (
            edges._overlay_fits_edge_id_types(con, desc_jk, "unique_id_l", "unique_id_r", is_ms=True, has_src=True)
            is True
        )

        con.execute(
            "DELETE FROM _fused_inc_edges_overlay; "
            "INSERT INTO _fused_inc_edges_overlay VALUES ('a', '1', 'a:1', 'b', '2', 'b:2', 5.0, 0.99); "
            "CREATE TABLE phys_no_src (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
            "INSERT INTO phys_no_src VALUES ('a:1', 'b:2', 1.0, 0.6), ('a:3', 'b:4', 2.0, 0.7);"
        )
        edges._append_edges_to_physical_table(con, "phys_no_src", {}, is_ms=True, has_overlay=True, has_rescored=False)
        assert con.execute("SELECT COUNT(*), MAX(match_weight) FROM phys_no_src").fetchone() == (2, 5.0)

        vd = tmp_path / "pairs" / "incremental" / "scored" / "v0001"
        vd.mkdir(parents=True)
        sib_pq = vd / "chunk_000.parquet"
        con.execute(
            "CREATE TABLE sib_src AS SELECT 'a:9' AS id_l, 'b:9' AS id_r, 3.0::DOUBLE AS match_weight, 0.8::DOUBLE AS match_probability; "
            f"COPY sib_src TO {sqlutil.sql_str(sib_pq)} (FORMAT PARQUET);"
        )
        no_cnt_store: Any = SimpleNamespace(pairs_dir=tmp_path / "pairs")
        edges._mount_version_scored_views(con, no_cnt_store, vd, update_active=True)
        assert con.execute("SELECT COUNT(*) FROM scored_pairs").fetchone() == (1,)

        assert (
            edges._prune_touched_scored_parquet(con, sib_pq, {}, is_ms=True, has_overlay=True, has_rescored=False)
            is False
        )
        edges._write_incremental_edges_parquet(
            con, no_cnt_store, "v0001", None, {}, is_ms=True, update_active=True, has_overlay=True, has_rescored=False
        )
        assert con.execute("SELECT COUNT(*) FROM scored_pairs").fetchone() == (2,)
        con.execute("CREATE TEMP TABLE _fused_inc_rescored_uids AS SELECT 'a:9' AS qual_uid, '9' AS bare_uid")
        assert (
            edges._prune_touched_scored_parquet(con, sib_pq, {}, is_ms=True, has_overlay=False, has_rescored=True)
            is True
        )
    finally:
        con.close()


def test_wave7_persist_backup_mutant_kills(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill all 4 surviving backup.py mutants."""
    from types import SimpleNamespace

    from fused_engine.cluster.incremental_persist import backup

    mount_calls = 0

    def _spy_mount(*_a: Any, **_kw: Any) -> None:
        nonlocal mount_calls
        mount_calls += 1

    monkeypatch.setattr(backup, "_mount_version_scored_views", _spy_mount)
    hyd_b = 0

    def _hyd_b(con: Any = None) -> None:
        nonlocal hyd_b
        hyd_b += 1

    st_bak: Any = SimpleNamespace(hydrate_views=_hyd_b)
    b_disk = backup._PersistBackupState(scored_dir=None)
    orig_pq = tmp_path / "orig_cl.parquet"
    orig_pq.write_bytes(b"old")
    b_disk.stage_parquet(orig_pq)
    orig_pq.write_bytes(b"new")
    con_b = duckdb.connect(":memory:")
    try:
        backup._rollback_persist_backup_state(con_b, st_bak, "clusters", update_active=True, backup=b_disk)
        assert (mount_calls, hyd_b, orig_pq.read_bytes()) == (0, 0, b"old")

        two_src_calls = 0

        def _spy_two_src(*_a: Any, **_kw: Any) -> None:
            nonlocal two_src_calls
            two_src_calls += 1

        monkeypatch.setattr(backup, "_count_two_source_sizes", _spy_two_src)
        monkeypatch.setattr(backup, "_compute_drift_telemetry", lambda *_a, **_kw: ({"steps": 1}, None))
        monkeypatch.setattr(backup, "_persist_incremental_scored_edges", lambda *_a, **_kw: None)
        con_b.execute(
            "CREATE TABLE cl_ss (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO cl_ss VALUES ('c1', '1')"
        )
        con_b.execute(
            "CREATE TEMP TABLE _fused_inc_edges_overlay (match_weight DOUBLE); INSERT INTO _fused_inc_edges_overlay VALUES (1.0)"
        )
        st_lo: Any = SimpleNamespace(
            in_memory=True,
            project_dir=tmp_path,
            read_config=lambda: {"link_mode": "link_only"},
            write_parquet_atomic=lambda *_a, **_kw: None,
        )
        backup.persist_incremental_results(con_b, st_lo, [], [], clusters_table="cl_ss")
        assert two_src_calls == 0

        monkeypatch.setattr(backup, "_count_two_source_sizes", lambda *_a, **_kw: (2, 4))
        seen_nc: list[tuple[int, int | None]] = []

        def _cap_nc(*_a: Any, **kw: Any) -> tuple[dict[str, Any], None]:
            seen_nc.append((kw["n_curr_records"], kw["n_curr_other"]))
            return {"steps": 1}, None

        monkeypatch.setattr(backup, "_compute_drift_telemetry", _cap_nc)
        con_b.execute(
            "CREATE TABLE cl_2s (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO cl_2s VALUES ('c1', 'a:1'), ('c2', 'b:1')"
        )
        backup.persist_incremental_results(con_b, st_lo, [], [], clusters_table="cl_2s")
        assert seen_nc == [(2, 4)]
    finally:
        con_b.close()


def test_inc_subgraph_edges_kwonly_selfloop_cl_overlap_and_defaults() -> None:
    """Cover incremental_subgraph/edges.py kw-only seams, non-interned self-loops, same_cluster_only, CL/ML overlap, and defaults."""
    from fused_engine.cluster.incremental_subgraph import edges as e_mod

    # Keyword-only `*` seams: passing pre-* params by keyword & extra positional arg raising TypeError
    assert e_mod._unbacked_cluster_edges(members=["a", "b"], max_clique=4) == [("a", "b")]
    with pytest.raises(TypeError):
        e_mod._unbacked_cluster_edges(["a", "b"], 4)  # type: ignore[call-arg]
    assert e_mod._append_missing_fallback_edges(
        found=[], intra_edges=[("a", "b")], eligible={"a", "b"}, fallback_w=1.0, backed_nodes=frozenset()
    ) == [("a", "b", 1.0)]
    assert e_mod._resolve_raw_mlcl_pairs(
        store=None, eff_canon={}, is_ms=False, is_link_only=False, cfg=None, use_sbl=None, preloaded_mlcl=None
    ) == ((), ())
    assert e_mod._apply_mlcl_to_unweighted_edges(
        edges=[("a", "b")], cl_keys=set(), active_ml=[], is_ms=False, source_canon_map=None
    ) == [("a", "b")]
    assert (
        e_mod._collect_subgraph_negative_edges(neg_links_by_uid=None, all_nodes=[], is_ms=False, source_canon_map=None)
        == []
    )

    # Non-interned self-loop (u_node == v_node vs `is`)
    u_a = "".join(["node_", "self_999"])
    u_b = "".join(["node_", "self_999"])
    assert u_a == u_b
    assert u_a is not u_b
    assert (
        e_mod._collect_real_intra_cluster_edges(
            {u_a: [{"target_uid": u_b, "match_weight": 5.0}]},
            {u_a: u_a},
            {u_a: "c1"},
            {},
            is_ms=False,
            threshold_weight=0.0,
        )
        == []
    )

    # Overlapping CL + ML pair in _apply_mlcl_to_weighted_edges (`cl_keys | ml_keys` vs `^` or `-`)
    w_out = e_mod._apply_mlcl_to_weighted_edges(
        [("a", "b", 1.0)], {("a", "b")}, [("a", "b")], is_ms=False, source_canon_map=None, threshold_weight=2.0
    )
    assert len(w_out) == 1
    assert w_out[0][2] > 2.0

    # _load_subgraph_mlcl_constraints: nu > nv in ASCII ("a:1" > "Z:1") kills `nu != nv` -> `nu < nv`
    _, active_cl, _ = e_mod._load_subgraph_mlcl_constraints(
        None,
        ["a:1", "Z:1"],
        is_ms=True,
        source_canon_map=None,
        is_link_only=False,
        cfg=None,
        use_sbl=False,
        preloaded_mlcl=([("a:1", "Z:1")], []),
    )
    assert active_cl == [("a:1", "Z:1")]

    # same_cluster_only=True in rescored/non-rescored loaders + exact threshold boundary + defaults (0.0, 1e-6)
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO clusters VALUES ('c1', 'a'), ('c1', 'b'), ('c2', 'c'), ('c2', 'd'); "
            "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO scored_pairs VALUES ('a', 'b', 0.5), ('a', 'c', 9.0), ('c', 'd', -0.5);"
        )
        node_to_cid = {"a": "c1", "b": "c1", "c": "c2", "d": "c2"}
        resc = e_mod._rebuild_rescored_cluster_edges(
            con,
            {"c1": ["a", "b"], "c2": ["c", "d"]},
            node_to_cid,
            frozenset(),
            "scored_pairs",
            (),
            {},
            is_ms=False,
            threshold_weight=0.5,
        )
        assert resc == [("a", "b")]

        non_resc = e_mod._load_non_rescored_cluster_edges(
            con,
            {"c1": ["a", "b"], "c2": ["c", "d"]},
            node_to_cid,
            "scored_pairs",
            (),
            {},
            is_ms=False,
            threshold_weight=0.5,
        )
        assert ("a", "b") in non_resc
        assert ("a", "c") not in non_resc

        _, def_edges = e_mod._fetch_touched_cluster_nodes_and_edges(con, "clusters", {"c1", "c2"})
        assert ("a", "b") in def_edges
        assert ("c", "d") not in def_edges

        fb_w = e_mod._lookup_intra_edge_weights(
            con, "missing_scored", [("a", "b")], node_to_cid, (), {}, is_ms=False, threshold_weight=2.0
        )
        assert len(fb_w) == 1
        assert fb_w[0][:2] == ("a", "b")
        assert fb_w[0][2] == pytest.approx(2.0 + 1e-6, abs=1e-9)
    finally:
        con.close()


def test_inc_subgraph_cid_mapping_edge_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover cid_mapping empty-component skip, multi tie-break, Hungarian early-return guard, singleton_ids, and singleton sort."""
    from fused_engine.cluster.incremental_subgraph import cid_mapping as cm_mod

    # _claim_multi_cids ignores len==0 (kills >1 -> !=1) and breaks identical-member ties by comp key kv[0]
    c_map, _ = cm_mod._claim_multi_cids(
        {"empty": [], "c_b": ["a", "b"], "c_a": ["a", "b"]}, {"a": "a", "b": "b"}, singleton_ids=set()
    )
    assert "empty" not in c_map
    assert c_map["c_a"] == "a"
    assert c_map["c_b"] == "b"

    # _apply_hungarian_pass short-circuits when EITHER avail_old OR pending is empty (kills `or` -> `and`)
    def _never_called(*_a: Any, **_kw: Any) -> list[str | None]:
        raise AssertionError("match_cluster_ids_hungarian should not be called")

    monkeypatch.setattr(cm_mod, "match_cluster_ids_hungarian", _never_called)
    c_out: dict[str, str] = {}
    cm_mod._apply_hungarian_pass([("comp1", ["a"])], {}, c_out, set())
    cm_mod._apply_hungarian_pass([], {"c1": {"a"}}, c_out, set())
    assert c_out == {}
    monkeypatch.undo()

    # _map_components_to_cids: singleton_ids prevents multi component from stealing singleton's ID, and multiple singletons hit rem sort
    mapped = cm_mod._map_components_to_cids(
        {"comp_m": ["y1", "y2"], "comp_s1": ["z"], "comp_s2": ["w"]},
        {"y1": "z", "y2": "y2", "z": "cid_res", "w": "cid_res"},
        reserved_cids={"cid_res"},
        new_node_ids={"y1", "y2"},
    )
    assert mapped["comp_s1"] == "z"
    assert mapped["comp_s2"] == "w"
    assert mapped["comp_m"] != "z"


def test_inc_subgraph_recluster_cl_split_exclude_reserved_and_method_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover recluster.py _split_cc_cluster_for_cl, _enforce_cc_cl_splits continue/clamp, exclude_nodes, reserved overlap, and method dispatch."""
    from fused_engine.cluster.incremental_subgraph import recluster as rc_mod

    # _split_cc_cluster_for_cl: single remaining node with weak attraction to v (0.25 < 1.0) kills best_key=(-1,-1)->(+1,-1) and i==0->i==1
    part_a, part_b = rc_mod._split_cc_cluster_for_cl(
        ["u", "v", "m1"], "u", "v", {"m1": {"v": 0.25}, "v": {"m1": 0.25}}, {}
    )
    assert "m1" in part_b
    assert "u" in part_a

    # _enforce_cc_cl_splits: self-loop first exercises `continue` (not `break`), and sub-threshold edge exercises max(fw-tau, 0.0)
    cc_rows = [("a", "c1"), ("z_mid", "c1"), ("z", "c1")]
    split_rows = rc_mod._enforce_cc_cl_splits(
        cc_rows,
        active_cl=[("a", "z")],
        active_ml=[],
        weighted_edges=[("a", "a", 99.0), ("a", "z_mid", 10.0), ("z_mid", "z", 1.0)],
        threshold_weight=5.0,
    )
    by_n = dict(split_rows)
    assert by_n["a"] != by_n["z"]
    assert by_n["z_mid"] == by_n["a"]

    # _recluster_induced_subgraph: exclude_nodes drops half-excluded intra_edges, reserved_cids overlapping untouched CID stays reserved, and unknown method falls back to CC
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO clusters VALUES ('c1', 'u1'), ('c1', 'u2'), ('u3', 'untouched_x'); "
            "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO scored_pairs VALUES ('u1', 'u2', 6.0);"
        )
        # Overlap: 'u3' is in BOTH reserved_cids AND untouched clusters ('u3' -> 'untouched_x') -> kills `|` -> `^`
        ass_res, _ = rc_mod._recluster_induced_subgraph(
            con,
            [("u3", [])],
            {"u1": "c1", "u2": "c1"},
            "clusters",
            exclude_nodes={"u1"},
            extra_touched_cids={"c1"},
            reserved_cids={"u3"},
        )
        by_u = {a["unique_id"]: a["cluster_id"] for a in ass_res}
        assert "u1" not in by_u
        assert by_u["u3"] != "u3"

        # Method name lexicographically > "correlation_clustering" kills `==` -> `>=` at L516
        monkeypatch.setattr(rc_mod, "_resolve_incremental_clustering_method", lambda *_a, **_kw: "zzz_fallback")
        ass_m, _ = rc_mod._recluster_induced_subgraph(
            con, [("new1", [{"target_uid": "u2", "match_weight": 5.0}])], {"u1": "c1", "u2": "c1"}, "clusters"
        )
        by_m = {a["unique_id"]: a["cluster_id"] for a in ass_m}
        assert by_m["new1"] == "c1"
        # Ensure correlation_clustering was NOT invoked for "zzz_fallback"
        called_corr = False

        def _boom_corr(*_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            nonlocal called_corr
            called_corr = True
            return []

        monkeypatch.setattr(rc_mod, "_assign_subgraph_correlation", _boom_corr)
        rc_mod._recluster_induced_subgraph(
            con, [("new2", [{"target_uid": "u2", "match_weight": 5.0}])], {"u1": "c1", "u2": "c1"}, "clusters"
        )
        assert called_corr is False
    finally:
        con.close()
