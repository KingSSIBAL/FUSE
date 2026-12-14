"""Unit tests for cluster job runner: scored-input discovery, autotune, persistence, SQLite retries, and pipeline wiring."""

from __future__ import annotations

import contextlib
import inspect
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import duckdb
import pytest
from pydantic import ValidationError
from sqlalchemy import select

from fused_engine import predict as pred_mod
from fused_engine import sqlutil
from fused_engine import training as tr_mod
from fused_engine.api.routers import blocking as blk_router
from fused_engine.api.routers import projects as proj_router
from fused_engine.cluster import incremental, runner
from fused_engine.cluster.persist import bridges as bridges_mod
from fused_engine.cluster.persist import storage as persist_storage_mod
from fused_engine.jobs.context import CancellableCursor, JobCancelledException, JobContext
from fused_engine.schemas import ClusterRequest
from fused_engine.splink_layer import training as splink_training
from fused_engine.splink_layer.tf import materialize_tf_tables
from fused_engine.storage.models import BridgeResolution, Job, Label, LabelSet, Meta, ModelVersion, ReviewRound
from fused_engine.storage.store import ProjectStore


def _lnk(uid: str, *ws: tuple[str, float]) -> dict[str, Any]:
    return {"unique_id": uid, "candidate_links": [{"target_uid": t, "match_weight": w} for t, w in ws]}


def test_holdout_tokens_aborted_rounds_and_mlcl_canon_fast(tmp_path: Path) -> None:
    """Cover _parse_holdout_pair_token variants, aborted holdout skip, and _canon_label_endpoint / link_only ML filtering."""
    with ProjectStore(tmp_path / "tok_aborted") as st:
        st.initialize_layout("TokAborted")
        with st.uow() as s:
            s.add_all(
                [
                    Job(id="j_tok", kind="cluster", status="running"),
                    ModelVersion(version="v1", kind="em", applied=True, threshold_weight=0.0, settings_json={}),
                    LabelSet(id="ls_h", name="human", kind="human"),
                    LabelSet(id="ls_ho", name="holdout", kind="holdout"),
                ]
            )
            s.flush()
            s.add_all(
                [
                    ReviewRound(
                        id="rr_norm",
                        label_set_id="ls_h",
                        model_in_version="v1",
                        status="completed",
                        record_ids_json=["1:2"],
                        metrics_delta_json={"kind": "active"},
                    ),
                    ReviewRound(
                        id="rr_abt",
                        label_set_id="ls_ho",
                        model_in_version="v1",
                        status="aborted",
                        record_ids_json=["3:4"],
                        metrics_delta_json={"kind": "holdout_4band"},
                    ),
                    ReviewRound(
                        id="rr_act",
                        label_set_id="ls_ho",
                        model_in_version="v1",
                        status="completed",
                        record_ids_json=["a:5:a:6", "7:8", "a:9", ":::10:::a:", "a:::11:x:::a:::12:y"],
                        metrics_delta_json={
                            "kind": "holdout_4band",
                            "pair_band": {"a:13:a:14": 1, ":15:b:16": 2, "": 0},
                        },
                    ),
                ]
            )
            s.flush()
            s.add_all(
                [
                    Label(
                        id="l1",
                        label_set_id="ls_h",
                        uid_l="1",
                        uid_r="2",
                        src_l="a",
                        src_r="a",
                        clerical_match_score=0.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                    Label(
                        id="l2",
                        label_set_id="ls_h",
                        uid_l="3",
                        uid_r="4",
                        src_l="a",
                        src_r="a",
                        clerical_match_score=0.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                    Label(
                        id="l3",
                        label_set_id="ls_h",
                        uid_l="5",
                        uid_r="6",
                        src_l="a",
                        src_r="a",
                        clerical_match_score=0.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                    Label(
                        id="l4",
                        label_set_id="ls_h",
                        uid_l="7",
                        uid_r="8",
                        src_l="a",
                        src_r="a",
                        clerical_match_score=0.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                    Label(
                        id="l5",
                        label_set_id="ls_h",
                        uid_l="a",
                        uid_r="9",
                        src_l="a",
                        src_r="a",
                        clerical_match_score=0.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                    Label(
                        id="l6",
                        label_set_id="ls_h",
                        uid_l="10",
                        uid_r="99",
                        src_l="a",
                        src_r="a",
                        clerical_match_score=1.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                    Label(
                        id="l7",
                        label_set_id="ls_h",
                        uid_l="11:x",
                        uid_r="12:y",
                        src_l="a",
                        src_r="a",
                        clerical_match_score=0.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                    Label(
                        id="l8",
                        label_set_id="ls_h",
                        uid_l="13",
                        uid_r="14",
                        src_l="a",
                        src_r="a",
                        clerical_match_score=0.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                    Label(
                        id="l9",
                        label_set_id="ls_h",
                        uid_l="15",
                        uid_r="16",
                        src_l="",
                        src_r="b",
                        clerical_match_score=0.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                    Label(
                        id="l_uns",
                        label_set_id="ls_h",
                        uid_l="17",
                        uid_r="18",
                        src_l="a",
                        src_r="a",
                        clerical_match_score=0.5,
                        reviewer="r",
                        queue_source="al",
                    ),
                ]
            )
        st.write_config({**st.read_config(), "link_mode": "dedupe_only", "sources": [{"name": "a"}, {"name": "b"}]})
        with contextlib.closing(st.get_duckdb_cursor()) as con:
            con.execute(
                "CREATE TABLE src_a (unique_id VARCHAR); INSERT INTO src_a VALUES "
                "('1'),('2'),('3'),('4'),('5'),('6'),('7'),('8'),('a'),('9'),('10'),('99'),('11:x'),('12:y'),('13'),('14'),('15'),('16'),('17'),('18'); "
                "CREATE TABLE sc_tok (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
                "INSERT INTO sc_tok VALUES ('1','2',6.0),('3','4',6.0),('5','6',6.0),('7','8',6.0),('a','9',6.0),('11:x','12:y',6.0),('13','14',6.0),('15','16',6.0);"
            )
            runner.cluster_predictions(
                con,
                scored_table="sc_tok",
                threshold_match_weight=0.0,
                output_table="cl_tok",
                input_tables=["src_a"],
                ctx=JobContext("j_tok", "cluster", {}, st, threading.Event()),
            )
            m = dict(con.execute("SELECT unique_id, cluster_id FROM cl_tok").fetchall())
        assert [m["1"] != m["2"], m["3"] != m["4"], m["a"] != m["9"], m["17"] != m["18"]] == [True, True, True, True]
        assert [(m["5"], m["7"], m["10"], m["11:x"], m["13"], m["15"])] == [
            (m["6"], m["8"], m["99"], m["12:y"], m["14"], m["16"])
        ]


def test_mlcl_canon_inferred_src_and_link_only_fast(tmp_path: Path) -> None:
    """Cover _canon_label_endpoint inferred empty-src prefix and link_only intra-source ML rejection."""
    with ProjectStore(tmp_path / "canon_link") as st2:
        st2.initialize_layout("CanonLink")
        with st2.uow() as s:
            s.add_all(
                [Job(id="j_cl", kind="cluster", status="running"), LabelSet(id="ls_cl", name="human", kind="human")]
            )
            s.flush()
            s.add_all(
                [
                    Label(
                        id="c_inf",
                        label_set_id="ls_cl",
                        uid_l="src_a:1",
                        uid_r="1",
                        src_l="",
                        src_r="b",
                        clerical_match_score=1.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                    Label(
                        id="c_int",
                        label_set_id="ls_cl",
                        uid_l="1",
                        uid_r="2",
                        src_l="a",
                        src_r="a",
                        clerical_match_score=1.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                ]
            )
        st2.write_config({**st2.read_config(), "link_mode": "link_only", "sources": [{"name": "a"}, {"name": "b"}]})
        with contextlib.closing(st2.get_duckdb_cursor()) as con2:
            con2.execute(
                "CREATE TABLE src_a (unique_id VARCHAR); INSERT INTO src_a VALUES ('1'),('2'); CREATE TABLE src_b (unique_id VARCHAR); INSERT INTO src_b VALUES ('1'); CREATE TABLE sc_e (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE);"
            )
            runner.cluster_predictions(
                con2,
                scored_table="sc_e",
                threshold_match_weight=0.0,
                output_table="cl_l",
                single_best_links=False,
                input_tables=["src_a", "src_b"],
                ctx=JobContext("j_cl", "cluster", {}, st2, threading.Event()),
            )
            m2 = dict(con2.execute("SELECT unique_id, cluster_id FROM cl_l").fetchall())
        assert m2["a:1"] == m2["b:1"] != m2["a:2"]


def test_streaming_views_overwrite_and_gm_edge_limit_fast(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover persistent VIEW replacement + _fused_ TABLE bypass for corr/SBL, plus hairball edge multiplier and GM cap."""
    from fused_engine.splink_layer import cluster as sc

    def _rel(c: duckdb.DuckDBPyConnection, name: str) -> str | None:
        r = c.execute(
            "SELECT table_type FROM information_schema.tables WHERE table_schema = 'main' AND table_name = ?", [name]
        ).fetchone()
        return str(r[0]) if r else None

    with ProjectStore(tmp_path / "stream_modes") as st:
        st.initialize_layout("StreamModes")
        st.write_config({**st.read_config(), "link_mode": "dedupe_only", "sources": [{"name": "a"}]})
        with contextlib.closing(st.get_duckdb_cursor()) as con:
            con.execute(
                "CREATE TABLE src_a (unique_id VARCHAR); INSERT INTO src_a VALUES ('1'),('2'),('3'); CREATE TABLE sc_m (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO sc_m VALUES ('1','2',6.0);"
            )
            ctx = JobContext("j_sm", "cluster", {"seed": 7}, st, threading.Event())
            runner.cluster_predictions(
                con,
                scored_table="sc_m",
                threshold_match_weight=0.0,
                output_table="clusters",
                method="correlation_clustering",
                input_tables=["src_a"],
                ctx=ctx,
            )
            first_stage = list(st.temp_dir.glob("_fused_clusters_*.parquet"))
            assert len(first_stage) == 1
            assert _rel(con, "clusters") == "VIEW"

            runner.cluster_predictions(
                con,
                scored_table="sc_m",
                threshold_match_weight=0.0,
                output_table="clusters",
                single_best_links=True,
                input_tables=["src_a"],
                ctx=ctx,
            )
            second_stage = list(st.temp_dir.glob("_fused_clusters_*.parquet"))
            assert len(second_stage) == 1
            assert second_stage[0] != first_stage[0]
            assert not first_stage[0].exists()
            assert _rel(con, "clusters") == "VIEW"

            runner.cluster_predictions(
                con,
                scored_table="sc_m",
                threshold_match_weight=0.0,
                output_table="_fused_tmp_corr",
                method="correlation_clustering",
                input_tables=["src_a"],
                ctx=ctx,
            )
            runner.cluster_predictions(
                con,
                scored_table="sc_m",
                threshold_match_weight=0.0,
                output_table="_fused_tmp_sbl",
                single_best_links=True,
                input_tables=["src_a"],
                ctx=ctx,
            )
            assert _rel(con, "_fused_tmp_corr") == "BASE TABLE"
            assert _rel(con, "_fused_tmp_sbl") == "BASE TABLE"

    with contextlib.closing(duckdb.connect(":memory:")) as gm_con:
        gm_con.execute(
            "CREATE TABLE cl_hb AS SELECT 'hb' AS cluster_id, i::BIGINT AS unique_id FROM range(1, 106) t(i) "
            "UNION ALL SELECT 'c1', 201::BIGINT UNION ALL SELECT 'c1', 202 UNION ALL SELECT 'c1', 203 "
            "UNION ALL SELECT 'c2', 301 UNION ALL SELECT 'c2', 302 UNION ALL SELECT 'c2', 303 UNION ALL SELECT 'c2', 304; "
            "CREATE TABLE ed_hb AS SELECT a::BIGINT AS unique_id_l, b::BIGINT AS unique_id_r, 5.0::DOUBLE AS match_weight "
            "FROM range(1, 106) t(a) JOIN range(1, 106) u(b) ON a < b QUALIFY ROW_NUMBER() OVER (ORDER BY a, b) <= 5100 "
            "UNION ALL SELECT 201, 202, 5.0 UNION ALL SELECT 202, 203, 5.0 "
            "UNION ALL SELECT 301, 302, 5.0 UNION ALL SELECT 302, 303, 5.0 UNION ALL SELECT 303, 304, 5.0;"
        )
        gm_mul = runner.compute_cluster_graph_metrics(
            gm_con, "cl_hb", scored_table="ed_hb", threshold_match_weight=0.0, hairball_node_cutoff=600
        )
        assert len(gm_mul.node_centrality) == 112
        assert any(c["cluster_id"] == "hb" and not c["is_oversized_hairball"] for c in gm_mul.suspicious_clusters)

        with monkeypatch.context() as mp:
            mp.setattr(sc, "GM_MAX_NON_CLIQUE_EDGES", 3)
            mp.setattr(sc, "GM_TOP_CANDIDATE_CLUSTERS", 1)
            gm_cap = runner.compute_cluster_graph_metrics(
                gm_con, "cl_hb", scored_table="ed_hb", threshold_match_weight=0.0, hairball_node_cutoff=50
            )
        assert (201, 202) not in gm_cap.bridge_edges
        assert (301, 302) in gm_cap.bridge_edges


def test_bridge_sql_null_src_absent_uid_fast(tmp_path: Path) -> None:
    """Verify apply_bridge_resolution_to_clusters preserves NULL source_dataset and pseudo_cid when br_uid is absent."""
    with ProjectStore(tmp_path / "br_null_abs") as st:
        st.initialize_layout("BrNullAbs")
        with contextlib.closing(st.get_duckdb_cursor()) as con:
            st.write_parquet_atomic(
                "SELECT 'c1' AS cluster_id, 'u1' AS unique_id, 'a' AS source_dataset",
                st.cache_dir / "clusters_v1.parquet",
                con=con,
                mount_view_as="clusters_v1",
            )
            fin = runner.apply_bridge_resolution_to_clusters(
                st, "u_missing", ["c1"], "merge", "c1", br_src=None, model_version="v1"
            )
            fin(True)
            assert con.execute(
                "SELECT cluster_id, source_dataset FROM clusters_v1 WHERE unique_id = 'u_missing'"
            ).fetchone() == ("c1", None)


def test_auto_tune_cluster_schema_order(tmp_path: Path) -> None:
    """Verify _auto_tune_cluster_threshold emits canonical (cluster_id, unique_id) schema."""
    with ProjectStore(tmp_path / "tune_proj") as st:
        st.initialize_layout("TuneProj")
        con = st.get_duckdb_cursor()
        con.execute(
            "CREATE TABLE src_t (unique_id VARCHAR, cluster VARCHAR); "
            "INSERT INTO src_t VALUES ('1','c1'),('2','c1'),('3','c2'),('4','c2'); "
            "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
            "INSERT INTO scored_pairs VALUES ('1','2',5.0,0.99),('3','4',5.0,0.99);"
        )
        st.write_config({**st.read_config(), "sources": [{"name": "t", "truth_col": "cluster"}]})
        ctx = JobContext("j_tune", "cluster", {}, st, threading.Event())
        _th, summary = runner._auto_tune_cluster_threshold(
            con=con,
            ctx=ctx,
            scored_input=None,
            threshold=0.0,
            method="connected_components",
            ties_method="lowest_id",
            input_tables_list=["src_t"],
            is_link_only=False,
        )
        assert summary is not None
        col_names = [r[0] for r in con.execute("DESCRIBE clusters").fetchall()]
        assert col_names[:2] == ["cluster_id", "unique_id"]


def test_runner_scored_dir_prioritized_over_fallback(tmp_path: Path) -> None:
    """Verify RUNNER-SCORED-DIR-IGNORED: configured scored_pairs_dir is prioritized over fallback pairs root."""
    with ProjectStore(tmp_path / "scored_dir_proj") as st:
        st.initialize_layout("ScoredDirProj")
        fallback_dir = st.pairs_dir / "hash1" / "scored" / "v0001"
        fallback_dir.mkdir(parents=True, exist_ok=True)
        fb_pq = fallback_dir / "fallback.parquet"
        con = duckdb.connect(":memory:")
        con.execute(
            "CREATE TABLE fb (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO fb VALUES ('fb1', 'fb2', 1.0);"
        )
        con.execute(f"COPY fb TO '{fb_pq.as_posix()}' (FORMAT PARQUET);")

        custom_dir = tmp_path / "custom_scored"
        custom_dir.mkdir(parents=True, exist_ok=True)
        cust_pq = custom_dir / "custom.parquet"
        con.execute(
            "CREATE TABLE cs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO cs VALUES ('cs1', 'cs2', 9.0);"
        )
        con.execute(f"COPY cs TO '{cust_pq.as_posix()}' (FORMAT PARQUET);")
        con.close()

        ctx = JobContext(
            "j_scored",
            "cluster",
            {"scored_pairs_dir": str(custom_dir), "model_version": "v0001"},
            st,
            threading.Event(),
        )
        scored_input, _mv = runner._discover_job_scored_input(ctx, {}, ctx.params or {}, "v0001")
        assert scored_input is not None
        assert len(scored_input) == 1
        assert scored_input[0].resolve() == cust_pq.resolve()


def test_runner_cursor_leak_closed_on_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify RUNNER-CURSOR-LEAK: cursor is closed in finally block even when cluster execution aborts."""
    with ProjectStore(tmp_path / "cursor_leak_proj") as st:
        st.initialize_layout("CursorLeakProj")
        ctx = JobContext("j_leak", "cluster", {"model_version": "v0001"}, st, threading.Event())

        captured_cursor: list[Any] = []
        orig_get_cursor = ctx.get_duckdb_cursor

        def _track_cursor() -> Any:
            cur = orig_get_cursor()
            captured_cursor.append(cur)
            return cur

        monkeypatch.setattr(ctx, "get_duckdb_cursor", _track_cursor)

        def _raise_error(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("Simulated failure during clustering")

        monkeypatch.setattr(runner, "cluster_predictions", _raise_error)

        with pytest.raises(RuntimeError, match="Simulated failure"):
            runner.run_cluster_job(ctx)

        assert len(captured_cursor) == 1
        assert captured_cursor[0]._closed.is_set()
        with pytest.raises(duckdb.ConnectionException):
            captured_cursor[0].execute("SELECT 1")


def test_runner_hairball_cutoff_autotune_cancel_and_uow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify hairball_node_cutoff forwarding, autotune cancel propagation, and store.uow() persistence."""
    with ProjectStore(tmp_path / "hb_cut") as st:
        st.initialize_layout("HbCutoff")
        with st.uow() as s:
            s.add(Job(id="jh", kind="cluster", status="running"))
        ac = st.get_duckdb_cursor()
        ac.execute(
            "CREATE TABLE src_h (unique_id VARCHAR, cluster VARCHAR); "
            "INSERT INTO src_h VALUES ('1','t1'),('2','t1'),('3','t1'),('4','t1'),('5','t1'); "
            "CREATE TABLE clusters_h AS SELECT 'c1' AS cluster_id, unique_id FROM src_h; "
            "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
            "INSERT INTO scored_pairs VALUES ('1','2',5.0,0.99),('2','3',5.0,0.99),('3','4',5.0,0.99),('4','5',5.0,0.99);"
        )
        gm = runner.compute_cluster_graph_metrics(ac, "clusters_h", "scored_pairs", hairball_node_cutoff=4)
        assert len(gm.suspicious_clusters) >= 1
        assert gm.suspicious_clusters[0]["is_oversized_hairball"] is True
        assert "Oversized hairball (> 4 nodes or > 5000 edges)" in gm.suspicious_clusters[0]["reason"]

        ev = threading.Event()
        ctx_c = JobContext("j_tune_cancel", "cluster", {}, st, ev)
        with monkeypatch.context() as mp:
            mp.setattr(
                runner, "cluster_predictions", lambda **_kw: (_ for _ in ()).throw(JobCancelledException("cancelled"))
            )
            with pytest.raises(JobCancelledException):
                runner._auto_tune_cluster_threshold(
                    ac, ctx_c, None, 0.0, "connected_components", "lowest_id", ["src_h"], False
                )

        uow_calls = 0
        orig_uow = st.uow

        def _track_uow() -> Any:
            nonlocal uow_calls
            uow_calls += 1
            return orig_uow()

        monkeypatch.setattr(st, "uow", _track_uow)
        with orig_uow() as s:
            s.add(
                ModelVersion(
                    version="v1", kind="em", applied=True, threshold_weight=0.0, settings_json={}, metrics_json={}
                )
            )
        runner.run_cluster_job(
            JobContext(
                "jh",
                "cluster",
                {"threshold_match_weight": 0.0, "hairball_node_cutoff": 4, "model_version": "v1"},
                st,
                threading.Event(),
            )
        )
        assert uow_calls >= 1
        with orig_uow() as s:
            mv = s.get(ModelVersion, "v1")
            assert mv is not None
            susp = (mv.metrics_json or {}).get("cluster_metrics", {}).get("suspicious_clusters", [])
            assert any(c.get("is_oversized_hairball") is True for c in susp)


def test_discover_job_scored_input_in_memory_store(tmp_path: Path) -> None:
    """Verify CLUST-DISCOVER-INMEM-PAIRS: in-memory store resolves pairs_root from _in_memory_base_dir / pairs and discovers parquet files."""
    st: Any = ProjectStore(":memory:")
    st.initialize_layout("InMemProj")
    in_mem_base = tmp_path / "in_mem_base"
    st._in_memory_base_dir = in_mem_base
    pairs_dir = in_mem_base / "pairs" / "hash123" / "scored" / "v0001"
    pairs_dir.mkdir(parents=True)
    pq_file = pairs_dir / "part_0.parquet"

    con = duckdb.connect(":memory:")
    con.execute(
        "CREATE TABLE s (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO s VALUES ('1', '2', 5.0);"
    )
    con.execute(f"COPY s TO '{pq_file.as_posix()}' (FORMAT PARQUET);")
    con.close()

    ctx = JobContext("j_inmem", "cluster", {"model_version": "v0001"}, st, threading.Event())
    scored_input, _mv = runner._discover_job_scored_input(
        ctx, {"active_blocking_hash": "hash123"}, ctx.params or {}, "v0001"
    )
    assert scored_input is not None
    assert len(scored_input) == 1
    assert scored_input[0].resolve() == pq_file.resolve()


def test_recluster_autotune_replaces_existing_clusters_view(tmp_path: Path) -> None:
    """Verify auto-tune drops pre-existing 'clusters' view instead of failing silently and keeping stale clusters."""
    with ProjectStore(tmp_path / "recluster_view") as st:
        st.initialize_layout("ReclusterView")
        with st.uow() as s:
            s.add(Job(id="jr", kind="cluster", status="running"))
        con = st.get_duckdb_cursor()
        con.execute(
            "CREATE TABLE src_r (unique_id VARCHAR, cluster VARCHAR); "
            "INSERT INTO src_r VALUES ('1','c1'),('2','c1'),('3','c2'); "
            "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
            "INSERT INTO scored_pairs VALUES ('1','2',6.0,0.99); "
            "CREATE TABLE clusters_v0001 AS SELECT 'stale' AS cluster_id, 'stale_u' AS unique_id; "
            'CREATE VIEW "clusters" AS SELECT cluster_id, unique_id FROM clusters_v0001;'
        )
        st.write_config({**st.read_config(), "sources": [{"name": "r", "truth_col": "cluster"}]})
        runner.run_cluster_job(
            JobContext("jr", "cluster", {"auto_threshold": True, "model_version": "v0002"}, st, threading.Event())
        )
        rows = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
        assert "stale_u" not in rows
        assert len(rows) == 3
        assert rows["1"] == rows["2"]
        assert rows["3"] != rows["1"]


def test_discover_job_scored_input_version_padding(tmp_path: Path) -> None:
    """Verify _discover_job_scored_input matches zero-padded version variants in pairs_root and custom_dir without jumping to latest_v."""
    with ProjectStore(tmp_path / "disc_ver_pad") as st:
        st.initialize_layout("DiscVerPad")
        con = duckdb.connect(":memory:")
        try:
            for root in (st.pairs_dir / "h1" / "scored", tmp_path / "custom_scored"):
                for vdir, uid in (("v1", "1"), ("v2", "2")):
                    d = root / vdir
                    d.mkdir(parents=True, exist_ok=True)
                    con.execute(
                        f"COPY (SELECT '{uid}' AS unique_id_l, 'x' AS unique_id_r, 5.0::DOUBLE AS match_weight) TO '{(d / 'p.parquet').as_posix()}' (FORMAT PARQUET)"
                    )
        finally:
            con.close()

        p_v1, mv_v1 = runner._discover_job_scored_input(
            JobContext("j1", "cluster", {"model_version": "v0001"}, st, threading.Event()),
            {"active_blocking_hash": "h1"},
            {"model_version": "v0001"},
            "v0001",
        )
        assert p_v1 is not None
        assert len(p_v1) == 1
        assert "v1" in p_v1[0].parts
        assert mv_v1 == "v0001"

        c_dir = str(tmp_path / "custom_scored")
        c_p1, c_mv1 = runner._discover_job_scored_input(
            JobContext("j2", "cluster", {"scored_dir": c_dir, "model_version": "v0001"}, st, threading.Event()),
            {},
            {"scored_dir": c_dir, "model_version": "v0001"},
            "v0001",
        )
        assert c_p1 is not None
        assert len(c_p1) == 1
        assert "v1" in c_p1[0].parts
        assert c_mv1 == "v0001"

        for stale in (st.pairs_dir / "h1" / "scored" / "v1").glob("*"):
            stale.unlink()
        (st.pairs_dir / "h1" / "scored" / "v1").rmdir()
        p_no, mv_no = runner._discover_job_scored_input(
            JobContext("j3", "cluster", {}, st, threading.Event()), {"active_blocking_hash": "h1"}, {}, "v0001"
        )
        assert p_no is not None
        assert len(p_no) == 1
        assert "v2" in p_no[0].parts
        assert mv_no == "v2"
        p_exp, mv_exp = runner._discover_job_scored_input(
            JobContext("j4", "cluster", {"model_version": "v0003"}, st, threading.Event()),
            {"active_blocking_hash": "h1"},
            {"model_version": "v0003"},
            "v0003",
        )
        assert p_exp is not None
        assert "v2" in p_exp[0].parts
        assert mv_exp == "v0003"


def test_discover_job_scored_input_ignores_ancestor_version_dirs(tmp_path: Path) -> None:
    """Verify _discover_job_scored_input ignores ancestor '1'/'v1' dirs and bare-digit folder names."""
    anc = tmp_path / "1" / "v1"
    with ProjectStore(anc / "proj") as st:
        st.initialize_layout("AncVer")
        custom = anc / "custom_scored"
        con = duckdb.connect(":memory:")
        try:
            for d in (
                st.pairs_dir / "h1" / "scored" / "v2",
                st.pairs_dir / "h1" / "scored" / "v3",
                custom / "1",
                custom / "v2",
            ):
                d.mkdir(parents=True, exist_ok=True)
                con.execute(
                    f"COPY (SELECT '1' AS unique_id_l, '2' AS unique_id_r, 5.0::DOUBLE AS match_weight) TO '{(d / 'p.parquet').as_posix()}' (FORMAT PARQUET)"
                )
        finally:
            con.close()

        for cfg in ({"active_blocking_hash": "h1"}, {}):
            p_res, mv_res = runner._discover_job_scored_input(
                JobContext("j_anc", "cluster", {}, st, threading.Event()), cfg, {}, "v0001"
            )
            assert p_res == [st.pairs_dir / "h1" / "scored" / "v3" / "p.parquet"]
            assert mv_res == "v3"

        c_all, _ = runner._discover_job_scored_input(
            JobContext(
                "j_cd1", "cluster", {"scored_dir": str(custom), "model_version": "v0001"}, st, threading.Event()
            ),
            {},
            {"scored_dir": str(custom), "model_version": "v0001"},
            "v0001",
        )
        assert c_all is not None
        assert sorted(c_all) == sorted([custom / "1" / "p.parquet", custom / "v2" / "p.parquet"])
        c_v2, _ = runner._discover_job_scored_input(
            JobContext(
                "j_cd2", "cluster", {"scored_dir": str(custom), "model_version": "v0002"}, st, threading.Event()
            ),
            {},
            {"scored_dir": str(custom), "model_version": "v0002"},
            "v0002",
        )
        assert c_v2 == [custom / "v2" / "p.parquet"]


def test_persist_clusters_propagates_parquet_errors_and_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify persist_clusters & run_cluster_job propagate Parquet I/O errors and CancellableCursor cancellations, and re-export incremental APIs."""
    assert "overwrite" not in inspect.signature(runner.persist_clusters).parameters
    assert runner.match_incremental_subgraph is incremental.match_incremental_subgraph
    assert runner.persist_incremental_results is incremental.persist_incremental_results

    with ProjectStore(tmp_path / "persist_err") as st:
        st.initialize_layout("PersistErr")
        with st.uow() as s:
            s.add(Job(id="j_pe", kind="cluster", status="running"))
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE src_a (unique_id VARCHAR); INSERT INTO src_a VALUES ('1'), ('2'); "
                "CREATE TABLE cl_seed (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO cl_seed VALUES ('c1', '1'), ('c2', '2'); "
                "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('1', '2', 5.0);"
            )
            rb = incremental.match_incremental_subgraph(
                con,
                st,
                [_lnk("b1", ("1", 6.0), ("2", 6.0))],
                clusters_table="cl_seed",
                persist=False,
                model_version="1",
            )
            assert rb["bridges_queued"][0]["model_version"] == "v1"

            with monkeypatch.context() as mp:
                mp.setattr(st, "write_parquet_atomic", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("disk full")))
                with pytest.raises(OSError, match="disk full"):
                    runner.run_cluster_job(
                        JobContext(
                            "j_pe",
                            "cluster",
                            {"threshold_match_weight": 0.0, "model_version": "v1"},
                            st,
                            threading.Event(),
                        )
                    )

            ev = threading.Event()
            ctx_cancel = JobContext("j_pe", "cluster", {"threshold_match_weight": 0.0, "model_version": "v1"}, st, ev)
            orig_write = st.write_parquet_atomic

            def _cancel_on_persist(
                query_sql: str, target_path: Path | str, *, con: Any = None, mount_view_as: str | None = None
            ) -> int:
                ev.set()
                return orig_write(query_sql, target_path, con=con, mount_view_as=mount_view_as)

            with monkeypatch.context() as mp:
                mp.setattr(st, "write_parquet_atomic", _cancel_on_persist)
                with pytest.raises(JobCancelledException):
                    runner.run_cluster_job(ctx_cancel)

            cc_con: Any = CancellableCursor(st.get_duckdb_cursor(), ctx_cancel)
            try:
                with pytest.raises(JobCancelledException):
                    runner.persist_clusters(st, "v1", con=cc_con)
            finally:
                cc_con.close()
        finally:
            con.close()


def test_persist_clusters_and_bridge_resolutions_retry_on_sqlite_busy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify persist_clusters and _persist_bridge_resolutions retry transient SQLITE_BUSY via @retriable_uow()."""
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    with ProjectStore(tmp_path / "uow_retry") as st:
        st.initialize_layout("UowRetry")
        with st.uow() as s:
            s.add(Job(id="j_ret", kind="cluster", status="running"))
            s.add(
                ModelVersion(
                    version="v1",
                    kind="em",
                    applied=True,
                    threshold_weight=0.0,
                    settings_json={"link_type": "dedupe_only"},
                )
            )

        orig_uow = st.uow
        attempts = {"clusters": 0, "bridges": 0}

        def _flaky_uow(key: str) -> Any:
            attempts[key] += 1
            if (key == "clusters" and attempts[key] in {1, 3}) or (key != "clusters" and attempts[key] == 1):
                raise sqlite3.OperationalError("database is locked")
            return orig_uow()

        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c1', '1');"
            )
            with monkeypatch.context() as mp:
                mp.setattr(st, "uow", lambda: _flaky_uow("clusters"))
                runner.persist_clusters(
                    store=st, model_version="v1", clusters_table="clusters", con=con, threshold_weight=2.75
                )
            with monkeypatch.context() as mp:
                mp.setattr(st, "uow", lambda: _flaky_uow("bridges"))
                incremental._persist_bridge_resolutions(
                    st, [{"uid": "u9", "src": "delta", "candidate_cluster_ids": ["c1", "c2"]}], record_count=1
                )
        finally:
            con.close()

        assert attempts == {"clusters": 4, "bridges": 2}
        with st.get_sqlite_session() as s:
            mv = s.get(ModelVersion, "v1")
            assert mv is not None
            assert mv.threshold_weight == pytest.approx(2.75)
            assert mv.metrics_json["cluster_metrics"]["total_clusters"] == 1
            meta = s.get(Meta, 1)
            assert meta is not None
            assert meta.table_counts_json["clusters_v1"] == 1
            br_rows = s.scalars(select(BridgeResolution)).all()
            assert len(br_rows) == 1
            assert br_rows[0].uid == "u9"


def test_run_cluster_job_omitted_version_prefers_active_model_and_stages_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify omitted model_version resolves active ModelVersion v2 over v1 and persist_clusters writes directly from staging."""
    proj_v2 = tmp_path / "omitted_v2"
    with ProjectStore(proj_v2) as st:
        st.initialize_layout("OmittedV2")
        with st.uow() as s:
            s.add_all(
                [
                    Job(id="j_om_v2", kind="cluster", status="running"),
                    ModelVersion(version="v1", kind="em", applied=False, threshold_weight=0.0, settings_json={}),
                    ModelVersion(version="v2", kind="labels", applied=True, threshold_weight=0.0, settings_json={}),
                ]
            )
        st.write_config(
            {
                **st.read_config(),
                "active_blocking_hash": "bh1",
                "active_model_version": "v2",
                "sources": [{"name": "a"}],
            }
        )
        con = st.get_duckdb_cursor()
        try:
            con.execute("CREATE TABLE src_a (unique_id VARCHAR); INSERT INTO src_a VALUES ('1'), ('2'), ('3');")
            st.write_parquet_atomic(
                "SELECT unique_id FROM src_a", st.sources_dir / "src_a.parquet", con=con, mount_view_as="src_a"
            )
            for vdir, ur in (("v1", "2"), ("v2", "3")):
                d = st.pairs_dir / "bh1" / "scored" / vdir
                d.mkdir(parents=True, exist_ok=True)
                con.execute(
                    f"COPY (SELECT '1' AS unique_id_l, '{ur}' AS unique_id_r, 5.0::DOUBLE AS match_weight) TO '{(d / 'p.parquet').as_posix()}' (FORMAT PARQUET)"
                )
        finally:
            con.close()

        write_calls: list[tuple[str, Path, str | None]] = []
        orig_wpa = st.write_parquet_atomic

        def _spy_wpa(
            query_sql: str, target_path: Path | str, *, con: Any = None, mount_view_as: str | None = None
        ) -> int:
            write_calls.append((query_sql, Path(target_path), mount_view_as))
            return orig_wpa(query_sql, target_path, con=con, mount_view_as=mount_view_as)

        monkeypatch.setattr(st, "write_parquet_atomic", _spy_wpa)
        runner.run_cluster_job(JobContext("j_om_v2", "cluster", {"threshold_match_weight": 0.0}, st, threading.Event()))

        assert len(write_calls) == 1
        q_sql, out_pq, mounted_as = write_calls[0]
        assert "_fused_persist_clusters_tmp" not in q_sql
        assert "clusters_v2__staging" not in q_sql
        assert "QUALIFY ROW_NUMBER()" in q_sql
        assert out_pq.name == "clusters_v2.parquet"
        assert mounted_as == "clusters_v2"
        assert not (st.cache_dir / "clusters_v0001.parquet").exists()
        with contextlib.closing(st.get_duckdb_cursor()) as chk:
            assert not sqlutil.table_exists(chk, "clusters_v2__staging")

    with ProjectStore(proj_v2) as reopened, contextlib.closing(reopened.get_duckdb_cursor()) as rcon:
        cmap = dict(rcon.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
        assert cmap["1"] == cmap["3"]
        assert cmap["2"] != cmap["1"]


def test_run_cluster_job_omitted_version_propagates_disk_v1_without_sqlite_row(tmp_path: Path) -> None:
    """Verify omitted model_version with scored/v1 on disk and no SQLite ModelVersion propagates v1 instead of v0001."""
    proj_v1 = tmp_path / "omitted_v1"
    with ProjectStore(proj_v1) as st1:
        st1.initialize_layout("OmittedV1")
        with st1.uow() as s:
            s.add(Job(id="j_om_v1", kind="cluster", status="running"))
        st1.write_config(
            {
                **st1.read_config(),
                "active_blocking_hash": "bh1",
                "active_model_version": "v1",
                "sources": [{"name": "a"}],
            }
        )
        with contextlib.closing(st1.get_duckdb_cursor()) as con1:
            st1.write_parquet_atomic(
                "SELECT '1' AS unique_id UNION ALL SELECT '2'",
                st1.sources_dir / "src_a.parquet",
                con=con1,
                mount_view_as="src_a",
            )
            d1 = st1.pairs_dir / "bh1" / "scored" / "v1"
            d1.mkdir(parents=True, exist_ok=True)
            con1.execute(
                f"COPY (SELECT '1' AS unique_id_l, '2' AS unique_id_r, 5.0::DOUBLE AS match_weight) TO '{(d1 / 'p.parquet').as_posix()}' (FORMAT PARQUET)"
            )
        runner.run_cluster_job(
            JobContext("j_om_v1", "cluster", {"threshold_match_weight": 0.0}, st1, threading.Event())
        )
        assert (st1.cache_dir / "clusters_v1.parquet").is_file()
        assert not (st1.cache_dir / "clusters_v0001.parquet").exists()

    with ProjectStore(proj_v1) as reopened1, contextlib.closing(reopened1.get_duckdb_cursor()) as rcon1:
        cmap1 = dict(rcon1.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
        assert len(cmap1) == 2
        assert cmap1["1"] == cmap1["2"]


def test_persist_clusters_removes_stale_sibling_version_variant_files(tmp_path: Path) -> None:
    """Verify persist_clusters unlinks stale sibling clusters_<variant>.parquet files so reopen binds to the latest run."""
    proj = tmp_path / "stale_variant"
    with ProjectStore(proj) as st:
        st.initialize_layout("StaleVariant")
        st.write_config({**st.read_config(), "active_model_version": "v1"})
        with contextlib.closing(st.get_duckdb_cursor()) as con:
            con.execute("CREATE TABLE cl_old AS SELECT 'c_stale' AS cluster_id, 'u1' AS unique_id")
            runner.persist_clusters(st, "v0001", clusters_table="cl_old", con=con)
            assert (st.cache_dir / "clusters_v0001.parquet").is_file()

            con.execute("CREATE TABLE cl_new AS SELECT 'c_fresh' AS cluster_id, 'u1' AS unique_id")
            runner.persist_clusters(st, "v1", clusters_table="cl_new", con=con)
            assert (st.cache_dir / "clusters_v1.parquet").is_file()
            assert not (st.cache_dir / "clusters_v0001.parquet").exists()

    with ProjectStore(proj) as reopened, contextlib.closing(reopened.get_duckdb_cursor()) as rcon:
        assert dict(rcon.execute("SELECT unique_id, cluster_id FROM clusters").fetchall()) == {"u1": "c_fresh"}
        assert dict(rcon.execute("SELECT unique_id, cluster_id FROM clusters_v1").fetchall()) == {"u1": "c_fresh"}


def _write_slice5_config(st: ProjectStore) -> None:
    st.write_config(
        {
            **st.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "a"}],
            "deterministic_matching_rules": ["l.sn = r.sn AND l.fn = r.fn"],
            "blocking": ["l.sn = r.sn"],
            "comparisons": [
                {
                    "output_column_name": "sn",
                    "comparison_levels": [
                        {"sql_condition": '"sn_l" IS NULL OR "sn_r" IS NULL', "is_null_level": True},
                        {"sql_condition": '"sn_l" = "sn_r"', "tf_adjustment": True, "tf_adjustment_column": "sn"},
                        {"sql_condition": "ELSE"},
                    ],
                },
                {
                    "output_column_name": "fn",
                    "comparison_levels": [
                        {"sql_condition": '"fn_l" IS NULL OR "fn_r" IS NULL', "is_null_level": True},
                        {"sql_condition": '"fn_l" = "fn_r"'},
                        {"sql_condition": "ELSE"},
                    ],
                },
            ],
        }
    )


def test_slice5_projects_status_and_blocking_suggestion_pair_estimates(tmp_path: Path) -> None:
    """Verify projects config/status fields and blocking suggestion pair estimates for dedupe_only and link_only."""
    with ProjectStore(tmp_path / "slice5_proj_blk") as st:
        st.initialize_layout("Slice5Blk")
        _write_slice5_config(st)
        assert blk_router.get_blocking_suggestions(store=st) == []
        cfg_resp = proj_router.get_project_config(store=st)
        assert cfg_resp.deterministic_matching_rules == ["l.sn = r.sn AND l.fn = r.fn"]
        status_resp = proj_router.get_project_status(store=st)
        assert status_resp.disk_total_bytes >= status_resp.disk_free_bytes > 0

        with contextlib.closing(st.get_duckdb_cursor()) as cur:
            cur.execute(
                "CREATE TABLE src_a (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO src_a VALUES (1,'Alice','Smith'),(2,'Alice','Smith'),(3,'Bob','Smith'),(4,'Carl','Jones');"
            )
        sugs_ded = {s.rule_sql: s.estimated_pairs for s in blk_router.get_blocking_suggestions(store=st)}
        assert sugs_ded['l."fn" = r."fn" AND l."sn" = r."sn"'] == 1
        assert sugs_ded['l."sn" = r."sn"'] == 3

        with contextlib.closing(st.get_duckdb_cursor()) as cur:
            cur.execute(
                "CREATE TABLE src_b (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO src_b VALUES (10,'Alice','Smith'),(11,'Dan','Smith');"
            )
        st.write_config({**st.read_config(), "link_mode": "link_only", "sources": [{"name": "a"}, {"name": "b"}]})
        sugs_lnk = {s.rule_sql: s.estimated_pairs for s in blk_router.get_blocking_suggestions(store=st)}
        assert sugs_lnk['l."fn" = r."fn" AND l."sn" = r."sn"'] == 2
        assert sugs_lnk['l."sn" = r."sn"'] == 6


def test_slice5_training_prior_skip_tf_reuse_and_predict_chunk_size(tmp_path: Path) -> None:
    """Verify kind='u' prior skip vs explicit deterministic rules, TF reuse without force, and predict chunk_size."""
    with ProjectStore(tmp_path / "slice5_proj_trn") as st:
        st.initialize_layout("Slice5Trn")
        _write_slice5_config(st)
        with contextlib.closing(st.get_duckdb_cursor()) as cur:
            cur.execute(
                "CREATE TABLE src_a (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO src_a VALUES (1,'Alice','Smith'),(2,'Alice','Smith'),(3,'Bob','Smith'),(4,'Carl','Jones');"
            )

        with st.uow() as s:
            s.add_all(
                [
                    Job(id="j_u_skip", kind="train_u", status="running"),
                    Job(id="j_u_exp", kind="train_u", status="running"),
                    Job(id="j_rt_tf", kind="train_retrain_round", status="running"),
                    Job(id="j_pr_cs", kind="score_full", status="running"),
                ]
            )
        with patch.object(
            splink_training,
            "estimate_probability_two_random_records_match",
            side_effect=AssertionError("prior should not run on kind='u'"),
        ):
            tr_mod.run_training_job(JobContext("j_u_skip", "train_u", {"kind": "u"}, st, threading.Event()))

        with patch.object(
            splink_training,
            "estimate_probability_two_random_records_match",
            wraps=splink_training.estimate_probability_two_random_records_match,
        ) as spy_prior:
            tr_mod.run_training_job(
                JobContext(
                    "j_u_exp",
                    "train_u",
                    {"kind": "u", "deterministic_matching_rules": ["l.sn = r.sn"]},
                    st,
                    threading.Event(),
                )
            )
        assert spy_prior.call_count == 1

        with st.uow() as s:
            s.add(LabelSet(id="ls_tf", name="TF", kind="human"))
            s.flush()
            s.add(
                Label(
                    id="l_tf1",
                    label_set_id="ls_tf",
                    uid_l="1",
                    uid_r="2",
                    src_l="a",
                    src_r="a",
                    clerical_match_score=1.0,
                    reviewer="r",
                    queue_source="al",
                )
            )
            s.add(
                Label(
                    id="l_tf2",
                    label_set_id="ls_tf",
                    uid_l="1",
                    uid_r="4",
                    src_l="a",
                    src_r="a",
                    clerical_match_score=0.0,
                    reviewer="r",
                    queue_source="al",
                )
            )

        with patch("fused_engine.training.materialize_tf_tables", wraps=materialize_tf_tables) as spy_tr_tf:
            tr_mod.run_retrain_round_job(
                JobContext(
                    "j_rt_tf",
                    "train_retrain_round",
                    {"kind": "retrain_round", "label_set_id": "ls_tf"},
                    st,
                    threading.Event(),
                )
            )
        assert spy_tr_tf.call_count >= 1
        assert spy_tr_tf.call_args.kwargs.get("force") is False

        with st.get_sqlite_session() as s:
            mv = s.scalar(select(ModelVersion).where(ModelVersion.applied.is_(True)))
            assert mv is not None
            mv_ver = mv.version

        with patch("fused_engine.splink_layer.tf.materialize_tf_tables", wraps=materialize_tf_tables) as spy_pr_tf:
            pred_mod.run_predict_job(
                JobContext(
                    "j_pr_cs",
                    "score_full",
                    {
                        "mode": "full",
                        "model_version": mv_ver,
                        "num_chunks": 1,
                        "chunk_size": 1,
                        "threshold": -15.0,
                        "score_floor": -15.0,
                    },
                    st,
                    threading.Event(),
                )
            )
        assert spy_pr_tf.call_count >= 1
        assert spy_pr_tf.call_args.kwargs.get("force") is False
        with contextlib.closing(st.get_duckdb_cursor()) as cur:
            bhash = pred_mod.compute_blocking_hash(cur, {"a": "src_a"}, ["l.sn = r.sn"])
        bdir = pred_mod.get_blocking_cache_dir(st.project_dir, bhash)
        assert len(list(bdir.glob("blocked_slice_1_part_*.parquet"))) == 3


def test_compute_cluster_graph_metrics_excludes_2node_pairs_from_igraph_above_10k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify >10k-row clustering restricts _fused_multi_clusters to size >= 3 when not inc_cent while keeping 2-node SQL density and >=3 bridges."""
    from fused_engine.splink_layer import cluster as sc

    con = duckdb.connect(":memory:")
    seen_cluster_ids: list[str] = []
    orig_gm = sc.compute_splink_graph_metrics

    def _spy_gm(*args: Any, **kwargs: Any) -> tuple[dict[Any, float], list[tuple[Any, Any]], dict[Any, float]]:
        c_tbl = kwargs.get("clusters_table") or args[1]
        seen_cluster_ids.extend(str(r[0]) for r in con.execute(f'SELECT DISTINCT cluster_id FROM "{c_tbl}"').fetchall())
        return orig_gm(*args, **kwargs)

    try:
        con.execute(
            "CREATE TABLE cl_big AS "
            "SELECT 'p_' || g::VARCHAR AS cluster_id, (g * 2)::BIGINT AS unique_id FROM range(1, 5002) g(g) "
            "UNION ALL SELECT 'p_' || g::VARCHAR, (g * 2 + 1)::BIGINT FROM range(1, 5002) g(g) "
            "UNION ALL SELECT 'tri', 90001::BIGINT UNION ALL SELECT 'tri', 90002::BIGINT UNION ALL SELECT 'tri', 90003::BIGINT; "
            "CREATE TABLE ed_big AS "
            "SELECT (g * 2)::BIGINT AS unique_id_l, (g * 2 + 1)::BIGINT AS unique_id_r, 5.0::DOUBLE AS match_weight FROM range(1, 5002) g(g) "
            "UNION ALL SELECT 90001::BIGINT, 90002::BIGINT, 5.0::DOUBLE UNION ALL SELECT 90002::BIGINT, 90003::BIGINT, 5.0::DOUBLE;"
        )
        monkeypatch.setattr(sc, "compute_splink_graph_metrics", _spy_gm)
        gm = runner.compute_cluster_graph_metrics(con, "cl_big", scored_table="ed_big", threshold_match_weight=0.0)
        assert seen_cluster_ids == ["tri"]
        assert gm.node_centrality == {}
        assert gm.bridge_edges == [(90001, 90002), (90002, 90003)]
        assert gm.multi_record_clusters == 5002
        assert gm.density_summary["max_density"] == 1.0
        assert any(
            c["cluster_id"] == "tri" and "Critical bridge edge detected" in c["reason"] for c in gm.suspicious_clusters
        )
    finally:
        con.close()


def _rel_type(con: duckdb.DuckDBPyConnection, name: str) -> str | None:
    row = con.execute(
        "SELECT table_type FROM information_schema.tables WHERE table_schema = 'main' AND table_name = ?", [name]
    ).fetchone()
    return str(row[0]) if row else None


def test_cluster_pipeline_streams_parquet_views_without_base_table_materialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify cluster_predictions, persist_clusters, and apply_bridge_resolution_to_clusters stream directly via Parquet views."""
    with ProjectStore(tmp_path / "stream_clusters") as st:
        st.initialize_layout("StreamClusters")
        with st.uow() as s:
            s.add_all(
                [
                    Job(id="j_stream", kind="cluster", status="running"),
                    ModelVersion(
                        version="v1",
                        kind="em",
                        applied=True,
                        threshold_weight=0.0,
                        settings_json={"link_type": "dedupe_only"},
                    ),
                ]
            )
        st.write_config({**st.read_config(), "active_model_version": "v1", "sources": [{"name": "a"}]})
        con = st.get_duckdb_cursor()
        try:
            st.write_parquet_atomic(
                "SELECT i::VARCHAR AS unique_id FROM range(1, 7) t(i)",
                st.sources_dir / "src_a.parquet",
                con=con,
                mount_view_as="src_a",
            )
            spq = st.pairs_dir / "bh1" / "scored" / "v1" / "part_0.parquet"
            spq.parent.mkdir(parents=True, exist_ok=True)
            con.execute(
                f"COPY (SELECT '1' AS unique_id_l, '2' AS unique_id_r, 6.0::DOUBLE AS match_weight UNION ALL SELECT '3', '4', 6.0) TO '{spq.as_posix()}' (FORMAT PARQUET)"
            )

            ctx = JobContext(
                "j_stream", "cluster", {"threshold_match_weight": 0.0, "model_version": "v1"}, st, threading.Event()
            )
            summ = runner.cluster_predictions(
                con=con,
                scored_dir=[spq],
                threshold_match_weight=0.0,
                output_table="clusters",
                input_tables=["src_a"],
                ctx=ctx,
            )
            assert (summ.total_records, summ.total_clusters, summ.multi_record_clusters) == (6, 4, 2)
            assert _rel_type(con, "clusters") == "VIEW"
            assert [r[0] for r in con.execute("DESCRIBE clusters").fetchall()] == ["cluster_id", "unique_id"]

            write_sqls: list[str] = []
            orig_wpa = st.write_parquet_atomic

            def _spy_wpa(
                query_sql: str, target_path: Path | str, *, con: Any = None, mount_view_as: str | None = None
            ) -> int:
                write_sqls.append(query_sql)
                return orig_wpa(query_sql, target_path, con=con, mount_view_as=mount_view_as)

            monkeypatch.setattr(st, "write_parquet_atomic", _spy_wpa)
            runner.persist_clusters(
                store=st, model_version="v1", clusters_table="clusters", con=con, threshold_weight=0.0
            )
            assert len(write_sqls) == 1
            assert "clusters_v1__staging" not in write_sqls[0]
            assert "QUALIFY ROW_NUMBER()" in write_sqls[0]
            assert _rel_type(con, "clusters_v1") == "VIEW"
            assert _rel_type(con, "clusters") == "VIEW"
            assert (st.cache_dir / "clusters_v1.parquet").is_file()
            assert list(st.temp_dir.glob("_fused_clusters_*.parquet")) == []

            cmap_before = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
            c1, c2 = cmap_before["1"], cmap_before["3"]
            write_sqls.clear()
            finalize = runner.apply_bridge_resolution_to_clusters(
                st, "b_new", [c1, c2], "merge", c1, model_version="v1"
            )
            finalize(True)
            assert len(write_sqls) == 1
            assert "_fused_bridge_res" not in write_sqls[0]
            assert _rel_type(con, "clusters_v1") == "VIEW"
            assert _rel_type(con, "clusters") == "VIEW"
            cmap_after = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
            assert cmap_after["1"] == cmap_after["2"] == cmap_after["3"] == cmap_after["4"] == cmap_after["b_new"] == c1

            inc_res = incremental.match_incremental_subgraph(
                con,
                st,
                [_lnk("inc_1", ("1", 7.0))],
                clusters_table="clusters",
                threshold_weight=0.0,
                model_version="v1",
            )
            assert inc_res["assigned"] == [{"unique_id": "inc_1", "cluster_id": c1, "status": "joined"}]
        finally:
            con.close()


def test_apply_bridge_resolution_preserves_null_source_dataset(tmp_path: Path) -> None:
    """Verify streaming bridge resolution inserts SQL NULL (not empty string) when br_src is None."""
    with ProjectStore(tmp_path / "bridge_null_src") as st:
        st.initialize_layout("BridgeNullSrc")
        with contextlib.closing(st.get_duckdb_cursor()) as con:
            st.write_parquet_atomic(
                "SELECT 'c1' AS cluster_id, 'u1' AS unique_id, 'a' AS source_dataset",
                st.cache_dir / "clusters_v2.parquet",
                con=con,
                mount_view_as="clusters_v2",
            )
            fin_null = runner.apply_bridge_resolution_to_clusters(
                st, "u_new", ["c1"], "attach", "c1", br_src=None, model_version="v2"
            )
            fin_null(True)
            assert con.execute(
                "SELECT cluster_id, source_dataset FROM clusters_v2 WHERE unique_id = 'u_new'"
            ).fetchone() == ("c1", None)


def test_cluster_predictions_human_mlcl_constraints_and_holdout_quarantine(tmp_path: Path) -> None:
    """Verify non-holdout ML/CL constraints split/merge edges while holdout LabelSet and holdout_4band ReviewRound are strictly quarantined (X1)."""
    with ProjectStore(tmp_path / "mlcl_dedupe") as st:
        st.initialize_layout("MlclDedupe")
        with st.uow() as s:
            s.add_all(
                [
                    Job(id="j_mlcl", kind="cluster", status="running"),
                    ModelVersion(version="v1", kind="em", applied=True, threshold_weight=0.0, settings_json={}),
                    LabelSet(id="ls_h", name="human_main", kind="human"),
                    LabelSet(id="ls_ho", name="holdout_main", kind="holdout"),
                ]
            )
            s.flush()
            s.add(
                ReviewRound(
                    id="rr_ho",
                    label_set_id="ls_h",
                    model_in_version="v1",
                    status="completed",
                    metrics_delta_json={"kind": "holdout_4band"},
                )
            )
            s.flush()
            s.add_all(
                [
                    # Non-holdout CL splits above-threshold (1, 2); non-holdout ML merges below-threshold (2, 3) and unblocked (4, 5); phantom (5, 999) ignored.
                    Label(
                        id="l_cl12",
                        label_set_id="ls_h",
                        uid_l="1",
                        uid_r="2",
                        src_l="src_a",
                        src_r="src_a",
                        clerical_match_score=0.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                    Label(
                        id="l_ml23",
                        label_set_id="ls_h",
                        uid_l="2",
                        uid_r="3",
                        src_l="a",
                        src_r="a",
                        clerical_match_score=1.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                    Label(
                        id="l_ml45",
                        label_set_id="ls_h",
                        uid_l="a:4",
                        uid_r="5",
                        src_l="default",
                        src_r="a",
                        clerical_match_score=1.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                    Label(
                        id="l_ml_ph",
                        label_set_id="ls_h",
                        uid_l="5",
                        uid_r="999",
                        src_l="a",
                        src_r="a",
                        clerical_match_score=1.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                    # Holdout LabelSet (ls_ho) CL on (6, 7) and ML on (7, 8) MUST be ignored (even when (6, 7) is echoed in human set).
                    Label(
                        id="l_ho_cl67",
                        label_set_id="ls_ho",
                        uid_l="6",
                        uid_r="7",
                        src_l="a",
                        src_r="a",
                        clerical_match_score=0.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                    Label(
                        id="l_dup_cl67",
                        label_set_id="ls_h",
                        uid_l="6",
                        uid_r="7",
                        src_l="a",
                        src_r="a",
                        clerical_match_score=0.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                    Label(
                        id="l_ho_ml78",
                        label_set_id="ls_ho",
                        uid_l="7",
                        uid_r="8",
                        src_l="a",
                        src_r="a",
                        clerical_match_score=1.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                    # Holdout ReviewRound (rr_ho) inside human LabelSet MUST also be ignored.
                    Label(
                        id="l_rr_cl910",
                        label_set_id="ls_h",
                        round_id="rr_ho",
                        uid_l="9",
                        uid_r="10",
                        src_l="a",
                        src_r="a",
                        clerical_match_score=0.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                    Label(
                        id="l_rr_ml1011",
                        label_set_id="ls_h",
                        round_id="rr_ho",
                        uid_l="10",
                        uid_r="11",
                        src_l="a",
                        src_r="a",
                        clerical_match_score=1.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                ]
            )
        st.write_config({**st.read_config(), "link_mode": "dedupe_only", "sources": [{"name": "a"}]})
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE src_a (unique_id BIGINT); INSERT INTO src_a SELECT range FROM range(1, 12); "
                "CREATE TABLE scored_pairs (unique_id_l BIGINT, unique_id_r BIGINT, match_weight DOUBLE); "
                "INSERT INTO scored_pairs VALUES (1, 2, 6.0), (2, 3, -4.0), (6, 7, 6.0), (9, 10, 6.0);"
            )
            ctx = JobContext("j_mlcl", "cluster", {}, st, threading.Event())
            summ = runner.cluster_predictions(
                con,
                scored_table="scored_pairs",
                threshold_match_weight=0.0,
                output_table="cl_mlcl",
                input_tables=["src_a"],
                ctx=ctx,
            )
            cmap = dict(con.execute("SELECT unique_id, cluster_id FROM cl_mlcl").fetchall())
        finally:
            con.close()

        assert summ.total_records == 11
        assert 999 not in cmap
        assert cmap[1] != cmap[2]
        assert cmap[2] == cmap[3]
        assert cmap[4] == cmap[5]
        assert cmap[6] == cmap[7]
        assert cmap[7] != cmap[8]
        assert cmap[9] == cmap[10]
        assert cmap[10] != cmap[11]


def test_cluster_predictions_multisource_mlcl_and_3source_sbl_greedy(tmp_path: Path) -> None:
    """Verify multi-source 1:1 ML/CL (prefix normalization, cross-source ML guard, boosted weight) and 3-source greedy SBL."""
    with ProjectStore(tmp_path / "mlcl_ms") as st:
        st.initialize_layout("MlclMs")
        with st.uow() as s:
            s.add_all(
                [Job(id="j_ms", kind="cluster", status="running"), LabelSet(id="ls_ms", name="ms_human", kind="human")]
            )
            s.flush()
            s.add_all(
                [
                    # CL splits strong (a:1, b:1), freeing a:1 to match b:2.
                    Label(
                        id="lm_cl",
                        label_set_id="ls_ms",
                        uid_l="1",
                        uid_r="1",
                        src_l="src_a",
                        src_r="norm_b",
                        clerical_match_score=0.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                    # ML on unblocked cross-source (a:2, b:1) overrides competing edge (a:2, b:2) at w=8.0 via boosted weight.
                    Label(
                        id="lm_ml",
                        label_set_id="ls_ms",
                        uid_l="2",
                        uid_r="1",
                        src_l="a",
                        src_r="b",
                        clerical_match_score=1.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                    # Intra-source ML (a:1, a:2) MUST be ignored in link_only / 1:1 mode.
                    Label(
                        id="lm_intra",
                        label_set_id="ls_ms",
                        uid_l="1",
                        uid_r="2",
                        src_l="a",
                        src_r="a",
                        clerical_match_score=1.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                ]
            )
        st.write_config({**st.read_config(), "link_mode": "link_only", "sources": [{"name": "a"}, {"name": "b"}]})
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE src_a (unique_id VARCHAR); INSERT INTO src_a VALUES ('1'), ('2'); "
                "CREATE TABLE src_b (unique_id VARCHAR); INSERT INTO src_b VALUES ('1'), ('2'); "
                "CREATE TABLE sc_2 (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
                "INSERT INTO sc_2 VALUES ('src_a', '1', 'src_b', '1', 10.0), ('src_a', '1', 'src_b', '2', 5.0), ('src_a', '2', 'src_b', '2', 8.0);"
            )
            ctx = JobContext("j_ms", "cluster", {}, st, threading.Event())
            runner.cluster_predictions(
                con,
                scored_table="sc_2",
                threshold_match_weight=0.0,
                output_table="cl_2s",
                single_best_links=True,
                input_tables=["src_a", "src_b"],
                ctx=ctx,
            )
            m2 = dict(con.execute("SELECT unique_id, cluster_id FROM cl_2s").fetchall())

            # 3-source SBL uses greedy SBL cleanly to form 3-record cross-source 1:1 cluster.
            con.execute(
                "CREATE TABLE src_c (unique_id VARCHAR); INSERT INTO src_c VALUES ('1'), ('2'); "
                "CREATE TABLE sc_3 (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
                "INSERT INTO sc_3 VALUES ('a', '1', 'b', '1', 9.0), ('b', '1', 'c', '1', 8.0), ('a', '1', 'c', '1', 7.0), ('b', '1', 'c', '2', 4.0);"
            )
            runner.cluster_predictions(
                con,
                scored_table="sc_3",
                threshold_match_weight=0.0,
                output_table="cl_3s",
                single_best_links=True,
                input_tables=["src_a", "src_b", "src_c"],
            )
            m3 = dict(con.execute("SELECT unique_id, cluster_id FROM cl_3s").fetchall())
        finally:
            con.close()

        assert m2["a:1"] == m2["b:2"]
        assert m2["a:2"] == m2["b:1"]
        assert m2["a:1"] != m2["a:2"]
        assert m3["a:1"] == m3["b:1"] == m3["c:1"]
        assert m3["c:2"] != m3["a:1"]


def test_mlcl_quarantines_unsure_and_unannotated_holdout_and_dominates_high_weight_bipartite(tmp_path: Path) -> None:
    """Verify Unsure/unannotated holdout round pairs are quarantined (X1) and ML dominates high-weight competing 1:1 edges (60+60=120)."""
    with ProjectStore(tmp_path / "mlcl_x1_dom") as st:
        st.initialize_layout("MlclX1Dom")
        with st.uow() as s:
            s.add_all(
                [
                    Job(id="j_x1", kind="cluster", status="running"),
                    ModelVersion(version="v1", kind="em", applied=True, threshold_weight=0.0, settings_json={}),
                    LabelSet(id="ls_h", name="human", kind="human"),
                    LabelSet(id="ls_ho", name="holdout", kind="holdout"),
                ]
            )
            s.flush()
            s.add(
                ReviewRound(
                    id="rr_ho_unann",
                    label_set_id="ls_ho",
                    model_in_version="v1",
                    status="in_progress",
                    record_ids_json=["a:::1:::a:::2"],
                    metrics_delta_json={"kind": "holdout_4band", "pair_band": {"a:::3:::a:::4": 2}},
                )
            )
            s.flush()
            s.add_all(
                [
                    # Unsure (NULL) in holdout set + adjudicated CL in human set -> must stay quarantined (keep (5, 6) merged).
                    Label(
                        id="l_ho_unsure",
                        label_set_id="ls_ho",
                        uid_l="5",
                        uid_r="6",
                        src_l="a",
                        src_r="a",
                        clerical_match_score=None,
                        reviewer="r",
                        queue_source="al",
                    ),
                    Label(
                        id="l_h_cl56",
                        label_set_id="ls_h",
                        uid_l="5",
                        uid_r="6",
                        src_l="a",
                        src_r="a",
                        clerical_match_score=0.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                    # Unannotated holdout round tokens (1, 2) and (3, 4) echoed in human set -> must stay quarantined.
                    Label(
                        id="l_h_cl12",
                        label_set_id="ls_h",
                        uid_l="1",
                        uid_r="2",
                        src_l="a",
                        src_r="a",
                        clerical_match_score=0.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                    Label(
                        id="l_h_ml34",
                        label_set_id="ls_h",
                        uid_l="3",
                        uid_r="4",
                        src_l="a",
                        src_r="a",
                        clerical_match_score=1.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                ]
            )
        st.write_config({**st.read_config(), "link_mode": "dedupe_only", "sources": [{"name": "a"}]})
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE src_a (unique_id BIGINT); INSERT INTO src_a SELECT range FROM range(1, 7); CREATE TABLE sc_x1 (unique_id_l BIGINT, unique_id_r BIGINT, match_weight DOUBLE); INSERT INTO sc_x1 VALUES (1, 2, 6.0), (5, 6, 6.0);"
            )
            ctx = JobContext("j_x1", "cluster", {}, st, threading.Event())
            runner.cluster_predictions(
                con,
                scored_table="sc_x1",
                threshold_match_weight=0.0,
                output_table="cl_x1",
                input_tables=["src_a"],
                ctx=ctx,
            )
            mx1 = dict(con.execute("SELECT unique_id, cluster_id FROM cl_x1").fetchall())
        finally:
            con.close()
        assert mx1[1] == mx1[2]
        assert mx1[3] != mx1[4]
        assert mx1[5] == mx1[6]

    with ProjectStore(tmp_path / "mlcl_dom_2s") as st2:
        st2.initialize_layout("MlclDom2s")
        with st2.uow() as s:
            s.add_all(
                [Job(id="j_dom", kind="cluster", status="running"), LabelSet(id="ls_dom", name="human", kind="human")]
            )
            s.flush()
            s.add(
                Label(
                    id="l_dom_ml",
                    label_set_id="ls_dom",
                    uid_l="1",
                    uid_r="1",
                    src_l="a",
                    src_r="b",
                    clerical_match_score=1.0,
                    reviewer="r",
                    queue_source="al",
                )
            )
        st2.write_config({**st2.read_config(), "link_mode": "link_only", "sources": [{"name": "a"}, {"name": "b"}]})
        con2 = st2.get_duckdb_cursor()
        try:
            con2.execute(
                "CREATE TABLE src_a (unique_id VARCHAR); INSERT INTO src_a VALUES ('1'), ('2'); "
                "CREATE TABLE src_b (unique_id VARCHAR); INSERT INTO src_b VALUES ('1'), ('2'); "
                "CREATE TABLE sc_dom (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
                "INSERT INTO sc_dom VALUES ('a', '1', 'b', '2', 60.0), ('a', '2', 'b', '1', 60.0);"
            )
            ctx2 = JobContext("j_dom", "cluster", {}, st2, threading.Event())
            runner.cluster_predictions(
                con2,
                scored_table="sc_dom",
                threshold_match_weight=0.0,
                output_table="cl_dom",
                single_best_links=True,
                input_tables=["src_a", "src_b"],
                ctx=ctx2,
            )
            mdom = dict(con2.execute("SELECT unique_id, cluster_id FROM cl_dom").fetchall())
        finally:
            con2.close()
        assert mdom["a:1"] == mdom["b:1"]
        assert mdom["a:2"] != mdom["a:1"]
        assert mdom["b:2"] != mdom["a:1"]


def test_cluster_predictions_correlation_clustering_mlcl_negative_edges_and_x1(tmp_path: Path) -> None:
    """Verify correlation_clustering dispatch preserves negative edges (< -2.0), enforces non-holdout ML/CL, quarantines holdout (X1), and validates ClusterRequest."""
    assert ClusterRequest(method="correlation_clustering").method == "correlation_clustering"
    with pytest.raises(ValidationError):
        ClusterRequest.model_validate({"method": "invalid_method"})

    with ProjectStore(tmp_path / "corr_e2e") as st:
        st.initialize_layout("CorrE2E")
        with st.uow() as s:
            s.add_all(
                [
                    Job(id="j_corr", kind="cluster", status="running"),
                    ModelVersion(version="v1", kind="em", applied=True, threshold_weight=0.0, settings_json={}),
                    LabelSet(id="ls_h", name="human", kind="human"),
                    LabelSet(id="ls_ho", name="holdout", kind="holdout"),
                ]
            )
            s.flush()
            s.add(
                ReviewRound(
                    id="rr_ho",
                    label_set_id="ls_h",
                    model_in_version="v1",
                    status="completed",
                    metrics_delta_json={"kind": "holdout_4band"},
                )
            )
            s.flush()
            s.add_all(
                [
                    # Non-holdout CL splits (1, 2) inside clique A; non-holdout ML merges unblocked (7, 8).
                    Label(
                        id="lc_cl12",
                        label_set_id="ls_h",
                        uid_l="1",
                        uid_r="2",
                        src_l="a",
                        src_r="a",
                        clerical_match_score=0.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                    Label(
                        id="lc_ml78",
                        label_set_id="ls_h",
                        uid_l="7",
                        uid_r="8",
                        src_l="a",
                        src_r="a",
                        clerical_match_score=1.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                    # Holdout CL on (4, 5) (even echoed in human set) and holdout_4band ML on (8, 9) MUST be quarantined (X1).
                    Label(
                        id="lc_ho_cl45",
                        label_set_id="ls_ho",
                        uid_l="4",
                        uid_r="5",
                        src_l="a",
                        src_r="a",
                        clerical_match_score=0.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                    Label(
                        id="lc_dup_cl45",
                        label_set_id="ls_h",
                        uid_l="4",
                        uid_r="5",
                        src_l="a",
                        src_r="a",
                        clerical_match_score=0.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                    Label(
                        id="lc_rr_ml89",
                        label_set_id="ls_h",
                        round_id="rr_ho",
                        uid_l="8",
                        uid_r="9",
                        src_l="a",
                        src_r="a",
                        clerical_match_score=1.0,
                        reviewer="r",
                        queue_source="al",
                    ),
                ]
            )
        st.write_config(
            {
                **st.read_config(),
                "link_mode": "dedupe_only",
                "active_blocking_hash": "bh1",
                "active_model_version": "v1",
                "sources": [{"name": "a"}],
            }
        )
        spq = st.pairs_dir / "bh1" / "scored" / "v1" / "part_0.parquet"
        spq.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.closing(st.get_duckdb_cursor()) as con:
            st.write_parquet_atomic(
                "SELECT i::BIGINT AS unique_id FROM range(1, 11) t(i)",
                st.sources_dir / "src_a.parquet",
                con=con,
                mount_view_as="src_a",
            )
            con.execute(
                f"COPY (SELECT * FROM (VALUES "
                "(1::BIGINT, 2::BIGINT, 6.0::DOUBLE), (1, 3, 6.0), (2, 3, 6.0), "
                "(4, 5, 6.0), (4, 6, 6.0), (5, 6, 6.0), "
                "(3, 4, 1.0), (1, 4, -5.0), (1, 5, -5.0), (2, 4, -5.0), (2, 5, -5.0)"
                f") t(unique_id_l, unique_id_r, match_weight)) TO '{spq.as_posix()}' (FORMAT PARQUET)"
            )
            ctx = JobContext(
                "j_corr",
                "cluster",
                {"threshold_match_weight": 0.0, "method": "correlation_clustering", "model_version": "v1"},
                st,
                threading.Event(),
            )
            summ = runner.cluster_predictions(
                con=con,
                scored_dir=[spq],
                threshold_match_weight=0.0,
                output_table="clusters",
                method="correlation_clustering",
                input_tables=["src_a"],
                ctx=ctx,
            )
            cmap = dict(con.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
            assert summ.method == "correlation_clustering"
            assert summ.total_records == 10
            assert not list(st.cache_dir.glob("edges_*_above_min.parquet"))
            # Bridge (3, 4) cut by negative cross-edges (< -2.0); clique B {4,5,6} stays intact despite holdout CL (4,5).
            assert cmap[4] == cmap[5] == cmap[6]
            assert cmap[3] != cmap[4]
            # Non-holdout CL splits (1, 2); non-holdout ML merges (7, 8); holdout_4band ML (8, 9) ignored; 10 singleton.
            assert cmap[1] != cmap[2]
            assert cmap[7] == cmap[8]
            assert cmap[9] != cmap[8]
            assert cmap[10] not in {cmap[u] for u in range(1, 10)}

        runner.run_cluster_job(
            JobContext(
                "j_corr",
                "cluster",
                {"threshold_match_weight": 0.0, "method": "correlation_clustering", "model_version": "v1"},
                st,
                threading.Event(),
            )
        )
        assert (st.cache_dir / "clusters_v1.parquet").is_file()
        with st.get_sqlite_session() as s:
            mv = s.get(ModelVersion, "v1")
            assert mv is not None
            assert (mv.metrics_json or {}).get("cluster_metrics", {}).get("total_clusters", 0) >= 5


def test_bridge_resolution_rollback_on_io_failure_and_case_preserving_multisource_uids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify P5-A6-01, P10-A6-01, PA2-A6-04, and PA4-A6-02 in cluster/runner.py."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    with ProjectStore(tmp_path / "br_case_rollback") as st:
        st.initialize_layout("BrCaseRollback")
        st.write_config(
            {
                **st.read_config(),
                "link_mode": "link_and_dedupe",
                "active_model_version": "v1",
                "sources": [{"name": "CRM"}, {"name": "ERP"}],
            }
        )
        con = st.get_duckdb_cursor()
        try:
            st.write_parquet_atomic(
                "SELECT * FROM (VALUES ('c1', 'crm:aBc'), ('c2', 'erp:100'), ('c_other', 'crm:AbC')) t(cluster_id, unique_id)",
                st.cache_dir / "clusters_v1.parquet",
                con=con,
                mount_view_as="clusters_v1",
            )
            con.execute(
                f"CREATE OR REPLACE VIEW clusters AS SELECT * FROM read_parquet('{(st.cache_dir / 'clusters_v1.parquet').as_posix()}')"
            )
        finally:
            con.close()

        # P5-A6-01 + PA2-A6-04: post-snapshot write_parquet_atomic failure triggers finalize(False) (_rollback_bridge_clusters)
        orig_write = ProjectStore.write_parquet_atomic

        def _boom_write(*_a: Any, **_kw: Any) -> Path:
            raise OSError("simulated disk full during bridge merge")

        with monkeypatch.context() as mp:
            mp.setattr(ProjectStore, "write_parquet_atomic", _boom_write)
            with pytest.raises(OSError, match="simulated disk full"):
                runner.apply_bridge_resolution_to_clusters(
                    st, "aBc", ["c1", "c2"], "merge", "c1", br_src="CRM", model_version="v1"
                )

        assert list(st.cache_dir.glob("*.bak*")) == []
        with contextlib.closing(st.get_duckdb_cursor()) as con_chk:
            rolled_back = dict(con_chk.execute("SELECT unique_id, cluster_id FROM clusters_v1").fetchall())
            bak_tbls = con_chk.execute(
                "SELECT table_name FROM duckdb_tables() WHERE table_name LIKE '_fused_br_cl_bak_%'"
            ).fetchall()
        assert rolled_back == {"crm:aBc": "c1", "erp:100": "c2", "crm:AbC": "c_other"}
        assert bak_tbls == []

        # P10-A6-01: resolving bridge for crm:aBc merges c1 & c2 while preserving case-distinct crm:AbC in c_other
        assert orig_write is ProjectStore.write_parquet_atomic
        fin_rb = runner.apply_bridge_resolution_to_clusters(
            st, "aBc", ["c1", "c2"], "merge", "c1", br_src="CRM", model_version="v1"
        )
        fin_rb(False)
        fin_ok = runner.apply_bridge_resolution_to_clusters(
            st, "aBc", ["c1", "c2"], "merge", "c1", br_src="CRM", model_version="v1"
        )
        fin_ok(True)
        with contextlib.closing(st.get_duckdb_cursor()) as con_after:
            after_map = dict(con_after.execute("SELECT unique_id, cluster_id FROM clusters_v1").fetchall())
        assert after_map == {"crm:aBc": "c1", "erp:100": "c1", "crm:AbC": "c_other"}

        # PA4-A6-02: directory ending in .parquet inside scored/v1 is ignored during run_cluster_job discovery
        (st.pairs_dir / "bh_dir" / "scored" / "v1" / "partition_dir.parquet").mkdir(parents=True, exist_ok=True)
        real_spq = st.pairs_dir / "bh_dir" / "scored" / "v1" / "part_0.parquet"
        pq.write_table(
            pa.table(
                {
                    "source_dataset_l": ["CRM"],
                    "unique_id_l": ["aBc"],
                    "source_dataset_r": ["ERP"],
                    "unique_id_r": ["100"],
                    "match_weight": [5.0],
                }
            ),
            real_spq,
        )
        with st.uow() as s:
            s.add_all(
                [
                    Job(id="j_cl_dir", kind="cluster", status="running"),
                    ModelVersion(
                        version="v1",
                        kind="em",
                        blocking_hash="bh_dir",
                        applied=True,
                        threshold_weight=0.0,
                        settings_json={},
                    ),
                ]
            )
        with contextlib.closing(st.get_duckdb_cursor()) as con_src:
            con_src.execute(
                "CREATE TABLE src_crm (unique_id VARCHAR); INSERT INTO src_crm VALUES ('aBc'), ('AbC'); CREATE TABLE src_erp (unique_id VARCHAR); INSERT INTO src_erp VALUES ('100');"
            )
        runner.run_cluster_job(
            JobContext(
                "j_cl_dir", "cluster", {"threshold_match_weight": 0.0, "model_version": "v1"}, st, threading.Event()
            )
        )
        assert (st.cache_dir / "clusters_v1.parquet").is_file()


def test_h05_persist_clusters_rejects_duplicate_membership_rows(tmp_path: Path) -> None:
    """Verify H-05 _verify_no_cluster_row_drops rejects duplicate/NULL membership rows before overwriting disk or in-memory clusters."""
    with ProjectStore(tmp_path / "dup_cl_disk") as st:
        st.initialize_layout("DupClDisk")
        with contextlib.closing(st.get_duckdb_cursor()) as cur:
            cur.execute(
                "CREATE TABLE raw_dup (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO raw_dup VALUES ('c1', 'u1'), ('c2', 'u1'), ('c3', NULL)"
            )
            with pytest.raises(ValueError, match="duplicate or NULL unique_id"):
                runner.persist_clusters(st, "v1", clusters_table="raw_dup", con=cur)
            cur.execute(
                "CREATE TABLE raw_sd_dup (cluster_id VARCHAR, source_dataset VARCHAR, id VARCHAR); INSERT INTO raw_sd_dup VALUES ('c1', 'crm', '10'), ('c2', 'CRM', '10')"
            )
            with pytest.raises(ValueError, match="duplicate or NULL unique_id"):
                runner.persist_clusters(st, "v1", clusters_table="raw_sd_dup", con=cur)
            cur.execute(
                "CREATE TABLE raw_sd_ok (cluster_id VARCHAR, source_dataset VARCHAR, id VARCHAR); INSERT INTO raw_sd_ok VALUES ('c1', 'crm', '10'), ('c2', 'erp', '10')"
            )
            runner.persist_clusters(st, "v1", clusters_table="raw_sd_ok", con=cur)
            assert cur.execute("SELECT COUNT(*) FROM clusters_v1").fetchone() == (2,)

    with ProjectStore(":memory:", in_memory=True) as mem_st:
        mem_st.initialize_layout("DupClMem")
        mcur = mem_st.get_duckdb_connection()
        mcur.execute(
            "CREATE TABLE raw_mem_dup (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO raw_mem_dup VALUES ('c1', 'x'), ('c2', 'x')"
        )
        with pytest.raises(ValueError, match="duplicate or NULL unique_id"):
            runner.persist_clusters(mem_st, "v1", clusters_table="raw_mem_dup", con=mcur)
        mcur.execute(
            "CREATE TABLE raw_mem_ok (cluster_id VARCHAR, id VARCHAR); INSERT INTO raw_mem_ok VALUES ('c1', 'x'), ('c2', 'y')"
        )
        runner.persist_clusters(mem_st, "v1", clusters_table="raw_mem_ok", con=mcur)
        assert mcur.execute("SELECT COUNT(*) FROM clusters_v1").fetchone() == (2,)


def test_f119_runner_sbl_passes_is_multisource_false_for_single_source_colon_uids(tmp_path: Path) -> None:
    """Verify F-119: cluster_predictions(method='single_best_links') preserves same-prefix colon UIDs in single-source dedupe_only."""
    with ProjectStore(tmp_path / "f119_sbl") as st:
        st.initialize_layout("F119Sbl")
        st.write_config(
            {
                **st.read_config(),
                "link_mode": "dedupe_only",
                "sources": [{"name": "entities", "unique_id_col": "unique_id"}],
            }
        )
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE src_entities (unique_id VARCHAR); INSERT INTO src_entities VALUES ('org:1'), ('org:2'), ('org:3'); "
                "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
                "INSERT INTO scored_pairs VALUES ('org:1', 'org:2', 8.0), ('org:2', 'org:3', 4.0);"
            )
            runner.cluster_predictions(
                con,
                scored_table="scored_pairs",
                threshold_match_weight=0.0,
                output_table="clusters_out",
                method="single_best_links",
                input_tables=["src_entities"],
                cfg=st.read_config(),
            )
            cmap = {str(u): str(c) for c, u in con.execute("SELECT cluster_id, unique_id FROM clusters_out").fetchall()}
        finally:
            con.close()
    assert cmap["org:1"] == cmap["org:2"]
    assert cmap["org:3"] != cmap["org:1"]


def test_f126_bridge_resolution_widens_bigint_clusters_without_null_uids(tmp_path: Path) -> None:
    """Verify F-126: resolving a non-integer bridge UID widens BIGINT clusters (disk Parquet and in-memory) to VARCHAR without NULL unique_id."""
    # 1) Disk Parquet BIGINT clusters
    with ProjectStore(tmp_path / "f126_disk") as st:
        st.initialize_layout("F126Disk")
        st.write_config(
            {
                **st.read_config(),
                "link_mode": "dedupe_only",
                "active_model_version": "v0001",
                "sources": [{"name": "s"}],
            }
        )
        with contextlib.closing(st.get_duckdb_cursor()) as con:
            st.write_parquet_atomic(
                "SELECT 'c1'::VARCHAR AS cluster_id, 1::BIGINT AS unique_id UNION ALL SELECT 'c2'::VARCHAR, 2::BIGINT",
                st.cache_dir / "clusters_v0001.parquet",
                con=con,
                mount_view_as="clusters_v0001",
            )
            con.execute('CREATE OR REPLACE VIEW "clusters" AS SELECT cluster_id, unique_id FROM clusters_v0001')
        fin = runner.apply_bridge_resolution_to_clusters(
            st, "inc_s_1", ["c1", "c2"], "attach", "c1", model_version="v0001"
        )
        fin(True)
        with contextlib.closing(st.get_duckdb_cursor()) as con:
            rows = con.execute("SELECT cluster_id, unique_id FROM clusters_v0001").fetchall()
            nulls = con.execute("SELECT COUNT(*) FROM clusters_v0001 WHERE unique_id IS NULL").fetchone()
    assert nulls == (0,)
    assert ("c1", "inc_s_1") in rows
    assert ("c1", "1") in rows

    # 2) In-memory BIGINT clusters
    with ProjectStore(":memory:", in_memory=True) as mem:
        mem.initialize_layout("F126Mem")
        mem.write_config(
            {
                **mem.read_config(),
                "link_mode": "dedupe_only",
                "active_model_version": "v0001",
                "sources": [{"name": "s"}],
            }
        )
        mcon = mem.get_duckdb_connection()
        mcon.execute(
            "CREATE TABLE clusters (cluster_id VARCHAR, unique_id BIGINT); INSERT INTO clusters VALUES ('c1', 10), ('c2', 20);"
        )
        fin_m = runner.apply_bridge_resolution_to_clusters(
            mem, "inc_mem_9", ["c1", "c2"], "attach", "c2", model_version="v0001"
        )
        fin_m(True)
        mrows = mcon.execute("SELECT cluster_id, unique_id FROM clusters").fetchall()
        mnulls = mcon.execute("SELECT COUNT(*) FROM clusters WHERE unique_id IS NULL").fetchone()
    assert mnulls == (0,)
    assert ("c2", "inc_mem_9") in mrows


def test_f059_atomic_view_replace_zero_catalog_exception(tmp_path: Path) -> None:
    """Verify F-059: concurrent read_cursor reads hit zero CatalogExceptions while persist_clusters swaps the 'clusters' view."""
    with ProjectStore(tmp_path / "f059_atomic") as st:
        st.initialize_layout("F059Atomic")
        with contextlib.closing(st.get_duckdb_cursor()) as con:
            st.write_parquet_atomic(
                "SELECT 'orig'::VARCHAR AS cluster_id, '1'::VARCHAR AS unique_id UNION ALL SELECT 'orig', '2'",
                st.cache_dir / "clusters_v0001.parquet",
                con=con,
                mount_view_as="clusters_v0001",
            )
            con.execute('CREATE OR REPLACE VIEW "clusters" AS SELECT cluster_id, unique_id FROM clusters_v0001')

        stop_ev = threading.Event()
        read_errors: list[Exception] = []

        def _reader() -> None:
            while not stop_ev.is_set():
                try:
                    with contextlib.closing(st.get_duckdb_cursor()) as rcon:
                        rcon.execute('SELECT COUNT(*) FROM "clusters"').fetchone()
                except Exception as exc:
                    read_errors.append(exc)

        t_read = threading.Thread(target=_reader, daemon=True)
        t_read.start()
        try:
            with contextlib.closing(st.get_duckdb_cursor()) as wcon:
                wcon.execute(
                    "CREATE TEMP TABLE _tmp_sw (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO _tmp_sw VALUES ('c1', '1'), ('c1', '2');"
                )
                for _ in range(8):
                    runner.persist_clusters(st, "v0001", clusters_table="_tmp_sw", con=wcon)
        finally:
            stop_ev.set()
            t_read.join(timeout=5.0)
        assert read_errors == []


def test_f060_f083_cancel_cleanup_and_blocking_hash_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify F-060 cancel temp cleanup + no view hijack, and F-083 active_blocking_hash isolation."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from fused_engine.jobs.context import JobCancelledException, JobContext
    from fused_engine.storage.models import Job, ModelVersion

    with ProjectStore(tmp_path / "f060_f083") as st:
        st.initialize_layout("F060F083")
        with st.uow() as s:
            s.add_all(
                [
                    Job(id="j_cancel", kind="cluster", status="running"),
                    Job(id="j_bh", kind="cluster", status="running"),
                    ModelVersion(
                        version="v0001",
                        kind="em",
                        blocking_hash="bh_old",
                        applied=True,
                        threshold_weight=0.0,
                        settings_json={},
                    ),
                ]
            )
        st.write_config(
            {
                **st.read_config(),
                "active_blocking_hash": "bh_old",
                "active_model_version": "v0001",
                "sources": [{"name": "a"}],
            }
        )
        old_dir = st.pairs_dir / "bh_old" / "scored" / "v0001"
        old_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [8.0]}), old_dir / "part_0.parquet"
        )
        with contextlib.closing(st.get_duckdb_cursor()) as con:
            st.write_parquet_atomic(
                "SELECT '1'::VARCHAR AS unique_id UNION ALL SELECT '2'::VARCHAR",
                st.sources_dir / "src_a.parquet",
                con=con,
                mount_view_as="src_a",
            )
            st.write_parquet_atomic(
                "SELECT 'orig'::VARCHAR AS cluster_id, '1'::VARCHAR AS unique_id UNION ALL SELECT 'orig', '2'",
                st.cache_dir / "clusters_v0001.parquet",
                con=con,
                mount_view_as="clusters_v0001",
            )
            con.execute('CREATE OR REPLACE VIEW "clusters" AS SELECT cluster_id, unique_id FROM clusters_v0001')

        cancel_ev = threading.Event()
        ctx_cancel = JobContext(
            "j_cancel", "cluster", {"threshold_match_weight": 0.0, "model_version": "v0001"}, st, cancel_ev
        )

        def _cancel_in_metrics(*_a: Any, **_kw: Any) -> Any:
            cancel_ev.set()
            ctx_cancel.check_cancelled()

        monkeypatch.setattr(runner, "compute_cluster_graph_metrics", _cancel_in_metrics)
        with pytest.raises(JobCancelledException):
            runner.run_cluster_job(ctx_cancel)
        ctx_cancel.cleanup()
        assert list(st.temp_dir.glob("_fused_clusters_*.parquet")) == []
        with contextlib.closing(st.get_duckdb_cursor()) as chk:
            v_sql = str(
                (
                    chk.execute(
                        "SELECT sql FROM duckdb_views() WHERE schema_name = 'main' AND view_name = 'clusters'"
                    ).fetchone()
                    or ("",)
                )[0]
            )
            assert "_fused_clusters_" not in v_sql
            assert chk.execute('SELECT COUNT(*) FROM "clusters"').fetchone() == (2,)
        monkeypatch.undo()

        st.write_config({**st.read_config(), "active_blocking_hash": "bh_new"})
        ctx_bh = JobContext(
            "j_bh", "cluster", {"threshold_match_weight": 0.0, "model_version": "v0001"}, st, threading.Event()
        )
        runner.run_cluster_job(ctx_bh)
        ctx_bh.cleanup()
        with contextlib.closing(st.get_duckdb_cursor()) as chk:
            cmap = {str(u): str(c) for u, c in chk.execute('SELECT unique_id, cluster_id FROM "clusters"').fetchall()}
        assert cmap["1"] != cmap["2"]


def test_resolve_ltt_threshold_preset_boundaries_clamping_and_errors() -> None:
    """Verify resolve_ltt_threshold_preset exact [0, 1] clamping, non-interned string eq, enabled default, and error codes."""
    import math

    from fused_engine.errors import FuseProblemError

    assert runner.resolve_ltt_threshold_preset({}, None) is None
    assert runner.resolve_ltt_threshold_preset({}, "".join(["def", "ault"])) is None

    with pytest.raises(FuseProblemError) as bad_exc:
        runner.resolve_ltt_threshold_preset({}, "auto_bad")
    assert bad_exc.value.status_code == 400
    assert bad_exc.value.code == "INVALID_THRESHOLD_PRESET"

    # Missing both certified and enabled defaults to False (409).
    with pytest.raises(FuseProblemError) as uncert_exc:
        runner.resolve_ltt_threshold_preset({"ltt": {"tau_hi": 0.9}}, "ltt_auto_accept")
    assert uncert_exc.value.status_code == 409
    assert uncert_exc.value.code == "LTT_NOT_CERTIFIED"

    # Out-of-range and non-finite probabilities must raise 409.
    for bad_prob in (-0.5, 1.5, float("nan"), float("inf"), float("-inf"), True, "0.8"):
        with pytest.raises(FuseProblemError) as prob_exc:
            runner.resolve_ltt_threshold_preset({"ltt": {"certified": True, "tau_hi": bad_prob}}, "ltt_auto_accept")
        assert prob_exc.value.code == "LTT_NOT_CERTIFIED"

    # Boundary probabilities 0.0 and 1.0 clamp to [1e-6, 1 - 1e-6] without ZeroDivisionError/ValueError.
    hi_mw = runner.resolve_ltt_threshold_preset(
        {"ltt": {"certified": True, "tau_hi": 1.0}}, "".join(["ltt_", "auto_accept"])
    )
    lo_mw = runner.resolve_ltt_threshold_preset(
        {"ltt": {"certified": True, "tau_lo": 0.0}}, "".join(["ltt_", "auto_reject"])
    )
    assert hi_mw == pytest.approx(math.log2((1.0 - 1e-6) / 1e-6))
    assert lo_mw == pytest.approx(math.log2(1e-6 / (1.0 - 1e-6)))


def test_run_cluster_job_auto_threshold_selection_and_preset_metrics_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify run_cluster_job should_auto matrix, preset override, existing metrics preservation, and SQLite busy retry."""
    import fused_engine.cluster.runner.execute as exec_mod

    monkeypatch.setattr(time, "sleep", lambda _s: None)
    with ProjectStore(tmp_path / "preset_auto") as st:
        st.initialize_layout("PresetAuto")
        st.write_config(
            {
                **st.read_config(),
                "active_model_version": "v1",
                "sources": [{"name": "a"}],
                "ltt": {"certified": True, "enabled": True, "tau_hi": 0.9, "tau_lo": 0.1},
            }
        )
        with contextlib.closing(st.get_duckdb_cursor()) as con:
            con.execute(
                "CREATE TABLE src_a (unique_id VARCHAR); INSERT INTO src_a VALUES ('1'), ('2'); "
                "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
                "INSERT INTO scored_pairs VALUES ('1', '2', 5.0);"
            )
        with st.uow() as s:
            s.add(
                ModelVersion(
                    version="v1",
                    kind="em",
                    applied=True,
                    threshold_weight=0.0,
                    settings_json={"link_type": "dedupe_only"},
                    metrics_json={"keep_top": 7, "cluster_metrics": {"keep_cm": 9}},
                )
            )
            for jid in ("j_none", "j_thr", "j_tmw", "j_at_t", "j_at_f", "j_preset"):
                s.add(Job(id=jid, kind="cluster", status="running"))

        auto_calls: list[str] = []

        def _spy_auto(
            con: Any,
            ctx: Any,
            scored_input: Any,
            threshold: float,
            method: str,
            ties_method: str,
            in_list: Any,
            is_link_only: bool,
            *,
            output_table: str,
        ) -> tuple[float, Any]:
            auto_calls.append(ctx.job_id)
            return threshold, None

        monkeypatch.setattr(exec_mod, "_auto_tune_cluster_threshold", _spy_auto)
        cases: list[tuple[str, dict[str, Any], bool]] = [
            ("j_none", {"model_version": "v1"}, True),
            ("j_thr", {"model_version": "v1", "threshold": 1.0}, False),
            ("j_tmw", {"model_version": "v1", "threshold_match_weight": 1.0}, False),
            ("j_at_t", {"model_version": "v1", "threshold": 1.0, "auto_threshold": True}, True),
            ("j_at_f", {"model_version": "v1", "auto_threshold": False}, False),
        ]
        for jid, params, expect_auto in cases:
            auto_calls.clear()
            runner.run_cluster_job(JobContext(jid, "cluster", params, st, threading.Event()))
            assert (jid in auto_calls) is expect_auto

        # Preset disables auto_threshold, preserves existing metrics_json/cluster_metrics keys, and retries SQLite lock.
        orig_uow = st.uow
        uow_calls = 0

        def _busy_on_preset_uow() -> Any:
            nonlocal uow_calls
            uow_calls += 1
            if uow_calls == 2:
                raise sqlite3.OperationalError("database is locked")
            return orig_uow()

        auto_calls.clear()
        with monkeypatch.context() as mp:
            mp.setattr(st, "uow", _busy_on_preset_uow)
            runner.run_cluster_job(
                JobContext(
                    "j_preset",
                    "cluster",
                    {"model_version": "v1", "auto_threshold": True, "threshold_preset": "ltt_auto_accept"},
                    st,
                    threading.Event(),
                )
            )
        assert auto_calls == []
        assert uow_calls >= 3
        with st.get_sqlite_session() as s:
            mv = s.get(ModelVersion, "v1")
            assert mv is not None
            assert mv.metrics_json["keep_top"] == 7
            assert mv.metrics_json["threshold_preset"] == "ltt_auto_accept"
            assert mv.metrics_json["cluster_metrics"]["total_clusters"] == 1
            assert mv.metrics_json["cluster_metrics"]["threshold_preset"] == "ltt_auto_accept"


def test_f030_three_source_sbl_enforces_human_cannot_link_constraints(tmp_path: Path) -> None:
    """F-030: Batch 3+-source single_best_links must enforce transitive human Cannot-Link constraints."""
    with ProjectStore(tmp_path / "f030_batch_sbl") as st:
        st.initialize_layout("F030BatchSBL")
        with st.uow() as s:
            s.add_all(
                [Job(id="j_f030", kind="cluster", status="running"), LabelSet(id="ls_f030", name="human", kind="human")]
            )
            s.flush()
            s.add(
                Label(
                    id="cl_ac",
                    label_set_id="ls_f030",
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
            {**st.read_config(), "link_mode": "link_only", "sources": [{"name": "a"}, {"name": "b"}, {"name": "c"}]}
        )
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE src_a (unique_id VARCHAR); INSERT INTO src_a VALUES ('1'); "
                "CREATE TABLE src_b (unique_id VARCHAR); INSERT INTO src_b VALUES ('1'); "
                "CREATE TABLE src_c (unique_id VARCHAR); INSERT INTO src_c VALUES ('1'); "
                "CREATE TABLE sc_3 (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
                "INSERT INTO sc_3 VALUES ('a', '1', 'b', '1', 10.0), ('b', '1', 'c', '1', 5.0);"
            )
            ctx = JobContext("j_f030", "cluster", {}, st, threading.Event())
            runner.cluster_predictions(
                con,
                scored_table="sc_3",
                threshold_match_weight=0.0,
                output_table="cl_3s_cl",
                method="single_best_links",
                input_tables=["src_a", "src_b", "src_c"],
                ctx=ctx,
            )
            m = dict(con.execute("SELECT unique_id, cluster_id FROM cl_3s_cl").fetchall())
            assert m["a:1"] != m["c:1"]
            assert m["a:1"] == m["b:1"]
        finally:
            con.close()


def test_f031_batch_correlation_clustering_honors_resolution_and_n_iterations() -> None:
    """F-031: Batch correlation_clustering honors correlation_resolution and correlation_n_iterations like incremental."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE nodes_cc (unique_id VARCHAR); INSERT INTO nodes_cc VALUES ('1'), ('2'), ('3'), ('4'); "
            "CREATE TABLE edges_cc (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO edges_cc VALUES ('1', '2', 10.0), ('3', '4', 10.0), ('2', '3', 0.2);"
        )
        runner.cluster_predictions(
            con,
            scored_table="edges_cc",
            threshold_match_weight=0.0,
            output_table="out_lo_res",
            method="correlation_clustering",
            input_tables=["nodes_cc"],
            cfg={"correlation_resolution": 0.01, "correlation_n_iterations": 2},
        )
        runner.cluster_predictions(
            con,
            scored_table="edges_cc",
            threshold_match_weight=0.0,
            output_table="out_hi_res",
            method="correlation_clustering",
            input_tables=["nodes_cc"],
            cfg={"correlation_resolution": 1.5, "correlation_n_iterations": 2},
        )
        m_lo = dict(con.execute("SELECT unique_id, cluster_id FROM out_lo_res").fetchall())
        m_hi = dict(con.execute("SELECT unique_id, cluster_id FROM out_hi_res").fetchall())
        # Low resolution merges the weak bridge into 1 cluster; high resolution splits into {1,2} and {3,4}
        assert len(set(m_lo.values())) == 1
        assert m_hi["1"] == m_hi["2"]
        assert m_hi["3"] == m_hi["4"]
        assert m_hi["1"] != m_hi["3"]

        # Forwarding correlation_n_iterations is validated by cluster_correlation_leiden (0 is invalid)
        with pytest.raises(ValueError, match="n_iterations"):
            runner.cluster_predictions(
                con,
                scored_table="edges_cc",
                threshold_match_weight=0.0,
                output_table="out_bad_iter",
                method="correlation_clustering",
                input_tables=["nodes_cc"],
                cfg={"correlation_resolution": 0.5, "correlation_n_iterations": 0},
            )
    finally:
        con.close()


def test_autotune_prepare_eval_parquet_and_link_type_branches(tmp_path: Path) -> None:
    """Cover autotune._prepare_eval_scored_table with parquet paths and _resolve_auto_tune_link_type branches."""
    from fused_engine.cluster.runner import autotune

    con = duckdb.connect(":memory:")
    try:
        pq_path = tmp_path / "eval_sc.parquet"
        con.execute(
            f"COPY (SELECT '1' AS unique_id_l, '2' AS unique_id_r, 5.0::DOUBLE AS match_weight) TO '{pq_path.as_posix()}' (FORMAT PARQUET)"
        )
        assert autotune._prepare_eval_scored_table(con, [pq_path]) == "_fused_scored_eval"
        assert con.execute("SELECT COUNT(*) FROM _fused_scored_eval").fetchone() == (1,)
        assert autotune._prepare_eval_scored_table(con, None) is None

        assert autotune._resolve_auto_tune_link_type(con, None, None, is_link_only=True) == "link_only"
        assert autotune._resolve_auto_tune_link_type(con, None, None, is_link_only=False) is None
        assert autotune._resolve_auto_tune_link_type(con, {"link_mode": ""}, None, is_link_only=False) is None
        assert (
            autotune._resolve_auto_tune_link_type(con, {"link_mode": "link_and_dedupe"}, ["src_a"], is_link_only=False)
            == "dedupe_only"
        )
        assert (
            autotune._resolve_auto_tune_link_type(
                con, {"link_mode": "link_and_dedupe", "sources": [{"name": "a"}, {"name": "b"}]}, [], is_link_only=False
            )
            == "link_and_dedupe"
        )
        assert (
            autotune._resolve_auto_tune_link_type(con, {"link_mode": "link_and_dedupe"}, [], is_link_only=False)
            == "link_and_dedupe"
        )
        con.execute("CREATE TABLE src_only (unique_id VARCHAR)")
        assert (
            autotune._resolve_auto_tune_link_type(con, {"link_mode": "link_and_dedupe"}, [], is_link_only=False)
            == "dedupe_only"
        )
    finally:
        con.close()


def test_autotune_probe_bcubed_all_seven_offsets_and_tie_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _probe_bcubed_thresholds probes exact 7 offsets, handles 0.0 F1, keeps first tie, and _runner_cluster_fn falls back."""
    import sys

    from fused_engine.cluster.runner import autotune

    with monkeypatch.context() as mp:
        pkg = sys.modules["fused_engine.cluster.runner"]
        mp.delattr(pkg, "cluster_predictions")
        assert autotune._runner_cluster_fn() is runner.execute.cluster_predictions

    with ProjectStore(tmp_path / "probe_offsets") as st:
        st.initialize_layout("ProbeOffsets")
        ctx = JobContext("j_prb", "cluster", {}, st, threading.Event())
        con = st.get_duckdb_cursor()
        try:
            con.execute("CREATE TABLE src_p (unique_id VARCHAR, cluster VARCHAR); INSERT INTO src_p VALUES ('1','c1');")
            probed: list[float] = []

            def _fake_cluster(**kw: Any) -> runner.ClusterSummary:
                probed.append(float(kw["threshold_match_weight"]))
                con.execute(
                    "CREATE OR REPLACE TABLE \"_fused_cluster_probe\" AS SELECT 'c1' AS cluster_id, '1' AS unique_id"
                )
                return runner.ClusterSummary(str(kw["output_table"]), 1, 1, 0, 1, 1)

            monkeypatch.setattr(runner, "cluster_predictions", _fake_cluster)
            scores_by_call: list[float] = []

            def _fake_b3(*_a: Any, **_kw: Any) -> dict[str, float]:
                return {"b3_f1": scores_by_call[len(probed) - 1]}

            monkeypatch.setattr(autotune, "compute_bcubed_metrics", _fake_b3)

            scores_by_call[:] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            probed.clear()
            cut0, sum0 = autotune._probe_bcubed_thresholds(
                con,
                ctx,
                None,
                4.0,
                "connected_components",
                "lowest_id",
                ["src_p"],
                "src_p",
                "cluster",
                None,
                "clusters",
            )
            assert probed == [4.0, 1.0, 2.0, 3.0, 5.0, 6.0, 7.0]
            assert cut0 == 4.0
            assert sum0 is not None

            for win_idx, expected_cut in enumerate((4.0, 1.0, 2.0, 3.0, 5.0, 6.0, 7.0)):
                probed.clear()
                scores_by_call[:] = [0.5] * 7
                scores_by_call[win_idx] = 0.9
                if win_idx == 0:
                    scores_by_call[1] = 0.9
                cut_w, _ = autotune._probe_bcubed_thresholds(
                    con,
                    ctx,
                    None,
                    4.0,
                    "connected_components",
                    "lowest_id",
                    ["src_p"],
                    "src_p",
                    "cluster",
                    None,
                    "clusters",
                )
                assert cut_w == expected_cut
        finally:
            con.close()


def test_autotune_row_threshold_25000_boundary_params_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _auto_tune_cluster_threshold 25_000 vs 25_001 boundary, missing read_config, truth_column param, and cleanup."""
    from fused_engine.cluster.runner import autotune

    with ProjectStore(tmp_path / "at_25k") as st:
        st.initialize_layout("At25k")
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE src_k (unique_id VARCHAR, my_tc VARCHAR); "
                "INSERT INTO src_k SELECT i::VARCHAR, (i // 2)::VARCHAR FROM range(0, 4) t(i); "
                "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
                "INSERT INTO scored_pairs VALUES ('0','1',5.0), ('2','3',5.0);"
            )
            ctx_tc = JobContext("j_tc", "cluster", {"truth_col": "my_tc"}, st, threading.Event())
            with monkeypatch.context() as mp:
                mp.setattr(sqlutil, "count_table_rows", lambda *_a, **_kw: 25_000)
                _th_tc, sum_tc = autotune._auto_tune_cluster_threshold(
                    con, ctx_tc, None, 0.0, "connected_components", "lowest_id", ["src_k"], False
                )
                assert sum_tc is not None

            ctx_col = JobContext("j_col", "cluster", {"truth_column": "my_tc"}, st, threading.Event())
            with monkeypatch.context() as mp:
                mp.setattr(sqlutil, "count_table_rows", lambda *_a, **_kw: 25_000)
                _th_25k, sum_25k = autotune._auto_tune_cluster_threshold(
                    con, ctx_col, None, 0.0, "connected_components", "lowest_id", ["src_k"], False
                )
                assert sum_25k is not None

            with monkeypatch.context() as mp:
                mp.setattr(sqlutil, "count_table_rows", lambda *_a, **_kw: 25_001)
                th_25k1, sum_25k1 = autotune._auto_tune_cluster_threshold(
                    con, ctx_col, None, 0.0, "connected_components", "lowest_id", ["src_k"], False
                )
                assert sum_25k1 is None
                assert th_25k1 == pytest.approx(5.0)

            assert not sqlutil.table_exists(con, "_fused_cluster_probe")
            assert not sqlutil.table_exists(con, "_fused_scored_eval")

            class _BareStore:
                pass

            ctx_bare = JobContext("j_bare", "cluster", None, _BareStore(), threading.Event())  # type: ignore[arg-type]
            th_no_ev, sum_no_ev = autotune._auto_tune_cluster_threshold(
                con, ctx_bare, None, 1.25, "connected_components", "lowest_id", ["src_k"], False
            )
            assert (th_no_ev, sum_no_ev) == (1.25, None)
            warns: list[str] = []
            with monkeypatch.context() as mp:
                mp.setattr(autotune.logger, "warning", lambda msg, *_a: warns.append(str(msg)))
                th_no_tr, sum_no_tr = autotune._auto_tune_cluster_threshold(
                    con,
                    JobContext("j_nt", "cluster", {"truth_col": "missing_tc"}, st, threading.Event()),
                    None,
                    1.5,
                    "connected_components",
                    "lowest_id",
                    ["src_k"],
                    False,
                )
            assert (th_no_tr, sum_no_tr) == (1.5, None)
            assert warns == []
            con.execute("DROP TABLE scored_pairs")
            th_miss, sum_miss = autotune._auto_tune_cluster_threshold(
                con, ctx_col, None, 2.5, "connected_components", "lowest_id", ["src_k"], False
            )
            assert (th_miss, sum_miss) == (2.5, None)
        finally:
            con.close()


def test_execute_corr_params_streaming_and_sbl_no_all_nodes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover _resolve_correlation_params, _fused_job_clusters_ streaming TEMP VIEW, SBL all_nodes_sql=None, and SBL cancel."""
    from fused_engine.cluster.runner import execute

    assert execute._resolve_correlation_params(None, None) == {}
    assert execute._resolve_correlation_params(
        {"correlation_resolution": 0.3, "correlation_n_iterations": 4}, None
    ) == {"resolution": 0.3, "n_iterations": 4}
    ctx_bool = JobContext("j_b", "cluster", {"resolution": True, "n_iterations": False}, None, threading.Event())  # type: ignore[arg-type]
    bool_res = execute._resolve_correlation_params(None, ctx_bool)
    assert type(bool_res["resolution"]) is bool
    assert type(bool_res["n_iterations"]) is bool

    with ProjectStore(tmp_path / "exec_stream") as st:
        st.initialize_layout("ExecStream")
        ctx = JobContext("j_st", "cluster", {}, st, threading.Event())
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TEMP TABLE _fused_clustering_edges AS SELECT '1' AS unique_id_l, '2' AS unique_id_r, 5.0::DOUBLE AS match_weight, 0.99::DOUBLE AS match_probability"
            )
            execute._execute_correlation_clustering(
                con,
                "_fused_job_clusters_corr1",
                None,
                ctx,
                threshold_match_weight=0.0,
                cl_pairs=(),
                ml_pairs=(),
                seed=42,
            )
            assert _rel_type(con, "_fused_job_clusters_corr1") == "VIEW"
            assert con.execute("SELECT COUNT(*) FROM _fused_job_clusters_corr1").fetchone() == (2,)
            assert not sqlutil.table_exists(con, "_fused_corr_all_nodes")
            assert not sqlutil.table_exists(con, "_fused_corr_out")

            execute._execute_sbl_clustering(
                con,
                "_fused_job_clusters_sbl1",
                None,
                "lowest_id",
                ctx,
                seed=42,
                threshold_match_weight=0.0,
                has_ms=False,
                cl_pairs=(),
                ml_pairs=(),
            )
            assert _rel_type(con, "_fused_job_clusters_sbl1") == "VIEW"
            assert con.execute("SELECT COUNT(*) FROM _fused_job_clusters_sbl1").fetchone() == (2,)
            assert not sqlutil.table_exists(con, "_fused_sbl_all_nodes")
            assert not sqlutil.table_exists(con, "_fused_sbl_out")

            ev = threading.Event()
            ctx_c = JobContext("j_sc", "cluster", {}, st, ev)
            with monkeypatch.context() as mp:
                mp.setattr(execute, "_repair_cc_cannot_links", lambda *_a, **_kw: ev.set())
                with pytest.raises(JobCancelledException):
                    execute._execute_sbl_clustering(
                        con,
                        "out_sc",
                        None,
                        "lowest_id",
                        ctx_c,
                        seed=42,
                        threshold_match_weight=0.0,
                        has_ms=False,
                        cl_pairs=[("1", "2")],
                        ml_pairs=(),
                    )
        finally:
            con.close()


def test_execute_clustering_mode_zero_active_corr_intrasrc_and_weightless_edges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover 0 active nodes guard, correlation intra-source ML (use_sbl=False), and weightless edge select clauses."""
    from fused_engine.cluster.runner import execute

    with ProjectStore(tmp_path / "exec_mode") as st:
        st.initialize_layout("ExecMode")
        with st.uow() as s:
            s.add(LabelSet(id="ls_e", name="human", kind="human"))
            s.flush()
            s.add(
                Label(
                    id="l_intra",
                    label_set_id="ls_e",
                    uid_l="1",
                    uid_r="2",
                    src_l="a",
                    src_r="a",
                    clerical_match_score=1.0,
                    reviewer="r",
                    queue_source="al",
                )
            )
        cfg = {"link_mode": "link_and_dedupe", "sources": [{"name": "a"}, {"name": "b"}]}
        st.write_config({**st.read_config(), **cfg})
        ctx = JobContext("j_em", "cluster", {}, st, threading.Event())
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE src_a (unique_id VARCHAR); INSERT INTO src_a VALUES ('1'), ('2'); "
                "CREATE TABLE src_b (unique_id VARCHAR); INSERT INTO src_b VALUES ('10'); "
                "CREATE TABLE ed_wtless (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR); "
                "INSERT INTO ed_wtless VALUES ('a', '1', 'b', '10');"
            )
            runner.cluster_predictions(
                con,
                scored_table="ed_wtless",
                threshold_match_weight=0.0,
                output_table="cl_corr_intra",
                method="correlation_clustering",
                input_tables=["src_a", "src_b"],
                ctx=ctx,
                cfg=cfg,
            )
            cm = dict(con.execute("SELECT unique_id, cluster_id FROM cl_corr_intra").fetchall())
            assert cm["a:1"] == cm["a:2"]

            from fused_engine.cluster import correlation
            from fused_engine.splink_layer import cluster as sc

            seen_corr_edges: list[int] = []
            orig_leiden = correlation.cluster_correlation_leiden

            def _spy_leiden(*args: Any, **kwargs: Any) -> Any:
                e_tbl = kwargs["edges_table"]
                row = con.execute(f'SELECT COUNT(*) FROM "{e_tbl}"').fetchone()
                seen_corr_edges.append(int(row[0]) if row else 0)
                return orig_leiden(*args, **kwargs)

            with monkeypatch.context() as mp:
                mp.setattr(execute, "cluster_correlation_leiden", _spy_leiden)
                runner.cluster_predictions(
                    con,
                    scored_table="ed_wtless",
                    threshold_match_weight=1.0,
                    output_table="cl_corr_wtless_hi",
                    method="correlation_clustering",
                    input_tables=["src_a", "src_b"],
                    ctx=ctx,
                    cfg=cfg,
                )
            assert seen_corr_edges == [1]

            runner.cluster_predictions(
                con,
                scored_table="ed_wtless",
                threshold_match_weight=0.0,
                output_table="cl_z_meth",
                method="z_unknown",
                input_tables=["src_a", "src_b"],
                cfg=cfg,
            )
            assert con.execute("SELECT COUNT(*) FROM cl_z_meth").fetchone() == (3,)

            with monkeypatch.context() as mp:
                mp.setattr(
                    sc,
                    "cluster_active_nodes_standalone",
                    lambda **_kw: (_ for _ in ()).throw(AssertionError("should not run on 0 active nodes")),
                )
                sm_hi = runner.cluster_predictions(
                    con,
                    scored_table="ed_wtless",
                    threshold_match_weight=0.5,
                    output_table="cl_cc_hi",
                    method="connected_components",
                    input_tables=["src_a", "src_b"],
                    cfg=cfg,
                )
            assert (sm_hi.total_clusters, sm_hi.singletons) == (3, 3)

            con.execute(
                "CREATE TABLE ed_mp_only (unique_id_l VARCHAR, unique_id_r VARCHAR, match_probability DOUBLE); "
                "INSERT INTO ed_mp_only VALUES ('1', '2', 0.9);"
            )
            mw_s, mp_s, wh_s = execute._clustering_edge_select_clauses(
                ["unique_id_l", "unique_id_r", "match_probability"],
                threshold_match_weight=0.0,
                use_corr=False,
                sbl_cross="",
            )
            assert mw_s == "0.0::DOUBLE"
            assert "match_probability" in mp_s
            assert wh_s == " WHERE 0.0 >= 0.0"
        finally:
            con.close()


def test_execute_cluster_predictions_edge_cases() -> None:
    """Cover bool threshold rejection and empty nodes/edges ClusterSummary."""
    con_b = duckdb.connect(":memory:")
    try:
        with pytest.raises(ValueError, match="finite"):
            runner.cluster_predictions(con_b, threshold_match_weight=True)
        sm_empty = runner.cluster_predictions(con_b, output_table="cl_none")
        assert sm_empty == runner.ClusterSummary("cl_none", 0, 0, 0, 0, 0, "connected_components")

        con_b.execute("CREATE TABLE src_z (unique_id VARCHAR);")
        sm_zero_n = runner.cluster_predictions(con_b, output_table="cl_zn", input_tables=["src_z"])
        assert sm_zero_n == runner.ClusterSummary("cl_zn", 0, 0, 0, 0, 0, "connected_components")

        con_b.execute("INSERT INTO src_z VALUES ('1'), ('2')")
        sm_two_n = runner.cluster_predictions(con_b, output_table="cl_tn", input_tables=["src_z"])
        assert sm_two_n == runner.ClusterSummary("cl_tn", 2, 2, 0, 1, 2, "connected_components")
    finally:
        con_b.close()


def test_execute_stale_view_fallback(tmp_path: Path) -> None:
    """Cover stale scored_pairs view fallback to singletons when active_blocking_hash mismatches."""
    with ProjectStore(tmp_path / "exec_stale") as st:
        st.initialize_layout("ExecStale")
        st.write_config({**st.read_config(), "active_blocking_hash": "bh_new", "sources": [{"name": "a"}]})
        old_pq = st.pairs_dir / "bh_old" / "scored" / "v1" / "p.parquet"
        old_pq.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.closing(st.get_duckdb_cursor()) as con:
            con.execute("CREATE TABLE src_a (unique_id VARCHAR); INSERT INTO src_a VALUES ('1'),('2');")
            con.execute(
                f"COPY (SELECT '1' AS unique_id_l, '2' AS unique_id_r, 8.0::DOUBLE AS match_weight) TO '{old_pq.as_posix()}' (FORMAT PARQUET)"
            )
            con.execute(f"CREATE OR REPLACE VIEW scored_pairs AS SELECT * FROM read_parquet('{old_pq.as_posix()}')")
            ctx_stale = JobContext("j_stale", "cluster", {}, st, threading.Event())
            sm_stale = runner.cluster_predictions(con, output_table="cl_stale", input_tables=["src_a"], ctx=ctx_stale)
            assert (sm_stale.total_clusters, sm_stale.singletons) == (2, 2)


def test_execute_run_job_progress_and_autotune_skip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover run_cluster_job progress/checkpoints and autotune summary/work_tbl skip branches."""
    import fused_engine.cluster.runner.execute as exec_mod

    with ProjectStore(tmp_path / "exec_job") as st:
        st.initialize_layout("ExecJob")
        with st.uow() as s:
            s.add(Job(id="j_prog", kind="cluster", status="running"))
            s.add(ModelVersion(version="v1", kind="em", applied=True, threshold_weight=0.0, settings_json={}))
        st.write_config({**st.read_config(), "sources": [{"name": "a"}]})
        with contextlib.closing(st.get_duckdb_cursor()) as con:
            con.execute(
                "CREATE TABLE src_a (unique_id VARCHAR, gt_c VARCHAR); INSERT INTO src_a VALUES ('1','e1'),('2','e1'); "
                "CREATE TABLE scored_pairs AS SELECT '1' AS unique_id_l, '2' AS unique_id_r, 3.0::DOUBLE AS match_weight;"
            )

        ctx_p = JobContext(
            "j_prog",
            "cluster",
            {"threshold": 2.0, "model_version": "v1", "truth_column": "gt_c"},
            st,
            threading.Event(),
        )
        prog_calls: list[tuple[int, int, int | None]] = []
        ckpt_calls: list[tuple[str, str, str, int, int]] = []
        seen_thr: list[float] = []
        orig_rp, orig_rc = ctx_p.report_progress, ctx_p.record_checkpoint

        def _spy_rp(cur: int, tot: int, eta_s: int | None = None) -> None:
            prog_calls.append((cur, tot, eta_s))
            orig_rp(cur, tot, eta_s=eta_s)

        def _spy_rc(step: str, chunk: str, key: str, cnt: int, ms: int) -> None:
            ckpt_calls.append((step, chunk, key, cnt, ms))
            orig_rc(step, chunk, key, cnt, ms)

        orig_cp = runner.cluster_predictions
        seen_out: list[str] = []

        def _spy_cp(**kw: Any) -> runner.ClusterSummary:
            seen_thr.append(float(kw["threshold_match_weight"]))
            seen_out.append(str(kw["output_table"]))
            return orig_cp(**kw)

        from types import SimpleNamespace

        with monkeypatch.context() as mp:
            mp.setattr(exec_mod, "time", SimpleNamespace(perf_counter=iter([0.5, 2.0, 0.5, 2.5, 0.5, 3.0]).__next__))
            mp.setattr(ctx_p, "report_progress", _spy_rp)
            mp.setattr(ctx_p, "record_checkpoint", _spy_rc)
            mp.setattr(runner, "cluster_predictions", _spy_cp)
            runner.run_cluster_job(ctx_p)

        assert seen_thr == [2.0]
        assert len(seen_out[0].rsplit("_", 1)[-1]) == 8
        assert prog_calls == [(0, 100, 10), (50, 100, 5), (80, 100, 2), (100, 100, 0)]
        assert [(s, c, k, n) for s, c, k, n, _ in ckpt_calls] == [
            ("cluster", "0", "clusters", 1),
            ("graph_metrics", "0", "metrics", 1),
            ("persist", "0", "clusters_v1", 1),
        ]
        assert [ms for *_, ms in ckpt_calls] == [1500, 2000, 2500]


def test_execute_run_job_autotune_skip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover run_cluster_job autotune summary/work_tbl skip branches."""
    import fused_engine.cluster.runner.execute as exec_mod

    with ProjectStore(tmp_path / "exec_skip") as st:
        st.initialize_layout("ExecSkip")
        with st.uow() as s:
            s.add(Job(id="j_skip", kind="cluster", status="running"))
            s.add(ModelVersion(version="v1", kind="em", applied=True, threshold_weight=0.0, settings_json={}))
        st.write_config({**st.read_config(), "sources": [{"name": "a"}]})
        with contextlib.closing(st.get_duckdb_cursor()) as con:
            con.execute(
                "CREATE TABLE src_a (unique_id VARCHAR); INSERT INTO src_a VALUES ('1'),('2'); "
                "CREATE TABLE scored_pairs AS SELECT '1' AS unique_id_l, '2' AS unique_id_r, 3.0::DOUBLE AS match_weight;"
            )
        orig_cp = runner.cluster_predictions
        with monkeypatch.context() as mp:
            called_count = 0

            def _count_cp(**kw: Any) -> runner.ClusterSummary:
                nonlocal called_count
                called_count += 1
                return orig_cp(**kw)

            def _fake_auto(
                con: Any, _ctx: Any, _sc: Any, th: float, *_a: Any, output_table: str = "clusters", create_tbl: bool
            ) -> tuple[float, runner.ClusterSummary]:
                if create_tbl:
                    con.execute(
                        f"CREATE OR REPLACE TABLE \"{output_table}\" AS SELECT 'c1' AS cluster_id, '1' AS unique_id"
                    )
                return th, runner.ClusterSummary(output_table, 1, 0, 1, 2, 2)

            mp.setattr(runner, "cluster_predictions", _count_cp)
            mp.setattr(
                exec_mod, "_auto_tune_cluster_threshold", lambda *a, **kw: _fake_auto(*a, create_tbl=False, **kw)
            )
            runner.run_cluster_job(JobContext("j_skip", "cluster", {"model_version": "v1"}, st, threading.Event()))
            assert called_count == 1
            called_count = 0
            mp.setattr(exec_mod, "_auto_tune_cluster_threshold", lambda *a, **kw: _fake_auto(*a, create_tbl=True, **kw))
            runner.run_cluster_job(JobContext("j_skip", "cluster", {"model_version": "v1"}, st, threading.Event()))
            assert called_count == 0


def test_execute_store_no_in_memory_and_preset_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover _NoInMemStore defaults, non-streaming corr target, SBL ctx=None CL repair, no-nodes CC, and preset guards."""
    from fused_engine.cluster.runner import execute

    class _NoInMemStore:
        def read_config(self) -> dict[str, Any]:
            return {"active_blocking_hash": "bh_new"}

    execute._record_cluster_threshold_preset(object(), "v1", "ltt_auto_accept")
    with ProjectStore(tmp_path / "preset_miss") as st:
        st.initialize_layout("PresetMiss")
        execute._record_cluster_threshold_preset(st, "v_missing", "ltt_auto_accept")

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TEMP TABLE _fused_clustering_edges AS "
            "SELECT '1' AS unique_id_l, '2' AS unique_id_r, 5.0::DOUBLE AS match_weight, 0.99::DOUBLE AS match_probability; "
            "CREATE TABLE src_n (unique_id VARCHAR); INSERT INTO src_n VALUES ('1'),('2');"
        )
        ctx_no_mem = JobContext("j_nm", "cluster", {}, _NoInMemStore(), threading.Event())  # type: ignore[arg-type]
        from fused_engine.cluster.correlation import cluster_correlation_leiden

        seen_corr_out: list[str] = []
        orig_leiden = cluster_correlation_leiden

        def _spy_leiden(*args: Any, **kwargs: Any) -> Any:
            seen_corr_out.append(str(kwargs["output_table"]))
            return orig_leiden(*args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(execute, "cluster_correlation_leiden", _spy_leiden)
            execute._execute_correlation_clustering(
                con, "clusters", None, ctx_no_mem, threshold_match_weight=0.0, cl_pairs=(), ml_pairs=(), seed=42
            )
        assert seen_corr_out == ["clusters"]
        assert _rel_type(con, "clusters") == "BASE TABLE"

        execute._execute_sbl_clustering(
            con,
            "cl_sbl_nomem",
            None,
            "lowest_id",
            ctx_no_mem,
            seed=42,
            threshold_match_weight=0.0,
            has_ms=False,
            cl_pairs=(),
            ml_pairs=(),
        )
        assert _rel_type(con, "cl_sbl_nomem") == "BASE TABLE"

        execute._execute_sbl_clustering(
            con,
            "cl_sbl_ctx_none",
            None,
            "lowest_id",
            None,
            seed=42,
            threshold_match_weight=0.0,
            has_ms=False,
            cl_pairs=[("1", "2")],
            ml_pairs=(),
        )
        assert len({r[0] for r in con.execute("SELECT cluster_id FROM cl_sbl_ctx_none").fetchall()}) == 2

        execute._execute_clustering_mode(con, "cl_cc_nonodes", None, False, "lowest_id", None)
        assert len({r[0] for r in con.execute("SELECT cluster_id FROM cl_cc_nonodes").fetchall()}) == 1

        pq_old = tmp_path / "pairs" / "bh_old" / "scored" / "v1" / "p.parquet"
        pq_old.parent.mkdir(parents=True)
        con.execute(
            f"COPY (SELECT '1' AS unique_id_l, '2' AS unique_id_r, 6.0::DOUBLE AS match_weight) TO '{pq_old.as_posix()}'"
        )
        con.execute(f"CREATE OR REPLACE VIEW scored_pairs AS SELECT * FROM read_parquet('{pq_old.as_posix()}')")
        sm_nm = runner.cluster_predictions(con, output_table="cl_nm_stale", input_tables=["src_n"], ctx=ctx_no_mem)
        assert sm_nm.total_clusters == 1
    finally:
        con.close()


def test_execute_thresholds_cleanup_edges_cache_and_job_defaults(tmp_path: Path) -> None:
    """Kill remaining execute.py mutants: negative corr split, default 0.0, z_unknown V-graph, 1-node, temp cleanup, and edges cache."""
    with ProjectStore(tmp_path / "exec_rem") as st:
        st.initialize_layout("ExecRem")
        with st.uow() as s:
            s.add(Job(id="j_rem", kind="cluster", status="running"))
        st.write_config({**st.read_config(), "sources": [{"name": "a"}], "truth_col": "gt_c"})
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE src_a (unique_id VARCHAR, gt_c VARCHAR); "
                "INSERT INTO src_a VALUES ('1','e1'),('2','e1'),('3','e2'),('4','e2'); "
                "CREATE TABLE src_one (unique_id VARCHAR); INSERT INTO src_one VALUES ('1'); "
                "CREATE TABLE ed_corr_neg (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
                "INSERT INTO ed_corr_neg VALUES ('1','2',5.0),('2','3',1.0),('1','3',-10.0); "
                "CREATE TABLE ed_def (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
                "INSERT INTO ed_def VALUES ('1','2',0.5),('3','4',-0.5); "
                "CREATE TABLE ed_v (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
                "INSERT INTO ed_v VALUES ('1','2',5.0),('1','3',5.0); "
                "CREATE TABLE ed_ms_src (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
                "INSERT INTO ed_ms_src VALUES ('a','1','a','2',5.0);"
            )
            runner.cluster_predictions(
                con,
                scored_table="ed_corr_neg",
                threshold_match_weight=0.0,
                output_table="cl_cn",
                method="correlation_clustering",
                input_tables=["src_a"],
            )
            cm_cn = dict(con.execute("SELECT unique_id, cluster_id FROM cl_cn").fetchall())
            assert cm_cn["1"] == cm_cn["2"] != cm_cn["3"]

            runner.cluster_predictions(con, scored_table="ed_def", output_table="cl_def", input_tables=["src_a"])
            cm_def = dict(con.execute("SELECT unique_id, cluster_id FROM cl_def").fetchall())
            assert cm_def["1"] == cm_def["2"]
            assert cm_def["3"] != cm_def["4"]

            sm_zu = runner.cluster_predictions(
                con,
                scored_table="ed_v",
                threshold_match_weight=0.0,
                output_table="cl_zu",
                method="z_unknown",
                input_tables=["src_a"],
            )
            assert (sm_zu.method, sm_zu.total_clusters) == ("connected_components", 2)

            sm_one = runner.cluster_predictions(con, output_table="cl_one", input_tables=["src_one"])
            assert sm_one.max_cluster_size == 1

            sm_ms = runner.cluster_predictions(
                con,
                scored_table="ed_ms_src",
                threshold_match_weight=0.0,
                output_table="cl_single_src",
                input_tables=["src_a"],
            )
            cm_ms = dict(con.execute("SELECT unique_id, cluster_id FROM cl_single_src").fetchall())
            assert sm_ms.total_clusters == 3
            assert cm_ms["1"] == cm_ms["2"]

            for tbl in (
                "_fused_clustering_edges",
                "_fused_active_edges_noself",
                "_fused_active_nodes",
                "_fused_cc_nodes",
            ):
                assert not sqlutil.table_exists(con, tbl)

            pq_cc = st.pairs_dir / "bh_cc" / "scored" / "v1" / "part.parquet"
            pq_cc.parent.mkdir(parents=True)
            con.execute(
                f"COPY (SELECT '1' AS unique_id_l, '2' AS unique_id_r, 5.0::DOUBLE AS match_weight) TO '{pq_cc.as_posix()}'"
            )
            runner.cluster_predictions(
                con,
                scored_dir=[pq_cc],
                threshold_match_weight=0.0,
                output_table="cl_cc_pq",
                input_tables=["src_a"],
                ctx=JobContext("j_rem", "cluster", {"model_version": "v1"}, st, threading.Event()),
            )
            assert list(st.cache_dir.glob("edges_bh_cc_v1_above_min.parquet"))
        finally:
            con.close()


def test_execute_run_job_defaults_and_truth_col_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill run_cluster_job default threshold/model_version and truth_col resolution mutants."""
    with ProjectStore(tmp_path / "exec_job_def") as st:
        st.initialize_layout("ExecJobDef")
        with st.uow() as s:
            s.add(Job(id="j_def", kind="cluster", status="running"))
        st.write_config({**st.read_config(), "sources": [{"name": "a"}], "truth_col": "gt_c"})
        with contextlib.closing(st.get_duckdb_cursor()) as con:
            con.execute(
                "CREATE TABLE src_a (unique_id VARCHAR, gt_c VARCHAR); "
                "INSERT INTO src_a VALUES ('1','e1'),('2','e1'),('3','e2'),('4','e2'); "
                "CREATE TABLE scored_pairs AS SELECT '1' AS unique_id_l, '2' AS unique_id_r, -0.5::DOUBLE AS match_weight UNION ALL SELECT '3','4',0.5;"
            )

        runner.run_cluster_job(JobContext("j_def", "cluster", {"auto_threshold": False}, st, threading.Event()))
        assert (st.cache_dir / "clusters_v0001.parquet").is_file()
        with contextlib.closing(st.get_duckdb_cursor()) as chk:
            cm_job1 = dict(chk.execute("SELECT unique_id, cluster_id FROM clusters").fetchall())
            assert cm_job1["1"] != cm_job1["2"]
            assert cm_job1["3"] == cm_job1["4"]

        from fused_engine.cluster.metrics import compute_cluster_graph_metrics

        seen_truth_cols: list[str | None] = []
        orig_gm = compute_cluster_graph_metrics

        def _spy_gm(**kw: Any) -> Any:
            seen_truth_cols.append(kw.get("truth_col"))
            return orig_gm(**kw)

        with monkeypatch.context() as mp:
            mp.setattr(runner, "compute_cluster_graph_metrics", _spy_gm)
            for p_extra in (
                {"threshold": None, "threshold_match_weight": None, "auto_threshold": False},
                {"threshold": 0.0, "truth_col": "gt_c"},
            ):
                runner.run_cluster_job(JobContext("j_def", "cluster", p_extra, st, threading.Event()))
            st.write_config({**st.read_config(), "truth_col": None})
            runner.run_cluster_job(
                JobContext("j_def", "cluster", {"threshold": 0.0, "truth_column": "gt_c"}, st, threading.Event())
            )
        assert seen_truth_cols == ["gt_c", "gt_c", "gt_c"]


def test_persist_clusters_cutoffs_kpis_and_empty_inmem() -> None:
    """Cover persist/storage.py hairball cutoff=0->1, KPIs, and empty in-memory persistence."""
    assert persist_storage_mod._resolve_hairball_cutoff(None, 0) == 1
    assert persist_storage_mod._resolve_hairball_cutoff({"hairball_node_cutoff": 0}, None) == 1
    gm = runner.GraphMetricsSummary(
        density_summary={"mean_density": 0.75},
        suspicious_clusters=[],
        node_centrality={},
        bridge_edges=[],
        hairball_node_cutoff=0,
    )
    assert persist_storage_mod._resolve_hairball_cutoff(gm, None) == 1
    kpis_none = persist_storage_mod._build_cluster_kpis(
        {
            "total_clusters": 1,
            "singletons": 1,
            "multi_record_clusters": 0,
            "max_cluster_size": 1,
            "size_histogram": {"1": 1},
        },
        None,
    )
    assert kpis_none["density_summary"] == {"mean_density": 1.0}
    assert kpis_none["ktruss_hairball_count"] == 0
    assert "truth_col" not in kpis_none
    kpis_truth = persist_storage_mod._build_cluster_kpis(
        {
            "total_clusters": 1,
            "singletons": 1,
            "multi_record_clusters": 0,
            "max_cluster_size": 1,
            "size_histogram": {"1": 1},
        },
        {"truth_col": "gt_c", "ktruss_hairball_count": 2},
    )
    assert (kpis_truth["truth_col"], kpis_truth["ktruss_hairball_count"]) == ("gt_c", 2)

    with ProjectStore.open_project(":memory:", project_name="EmptyInMem", hydrate=False) as mem_st:
        with mem_st.uow() as s:
            s.add(ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, applied=True))
        con = mem_st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('x', '1');"
        )
        con.execute("CREATE VIEW clusters_v1 AS SELECT * FROM clusters;")
        runner.persist_clusters(mem_st, "v0001", clusters_table="missing_tbl", con=con, method=None)
        assert not sqlutil.table_exists(con, "clusters_v1")
        assert con.execute("SELECT COUNT(*) FROM clusters").fetchone() == (0,)
        with mem_st.uow() as s:
            mv = s.get(ModelVersion, "v0001")
            assert mv is not None
            assert mv.metrics_json is not None
            cm = mv.metrics_json["cluster_metrics"]
            assert cm["total_clusters"] == 0
            assert cm["density_summary"] == {"mean_density": 1.0, "min_density": 1.0, "max_density": 1.0}
            assert "method" not in cm


def test_persist_clusters_empty_disk_and_stale_cleanup(tmp_path: Path) -> None:
    """Cover persist/storage.py empty disk persistence, cache_dir mkdir, stale parquet cleanup, and method KPI."""
    import shutil as _sh

    with ProjectStore(tmp_path / "empty_disk") as st:
        st.initialize_layout("EmptyDisk")
        with st.uow() as s:
            s.add(ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, applied=True))
        stale_pq = st.cache_dir / "clusters_v1.parquet"
        _sh.rmtree(st.cache_dir)
        con = st.get_duckdb_connection()
        try:
            con.execute("CREATE TABLE clusters_v1 (cluster_id VARCHAR, unique_id VARCHAR);")
            st._hydrated_views.add("clusters_v1")
            runner.persist_clusters(st, "v0001", clusters_table="missing_tbl", con=con, method="leiden")
            assert (st.cache_dir / "clusters_v0001.parquet").is_file()
            stale_pq.write_bytes(b"stale")
            con.execute("CREATE VIEW clusters_v1 AS SELECT * FROM clusters;")
            st._hydrated_views.add("clusters_v1")
            runner.persist_clusters(st, "v0001", clusters_table="missing_tbl", con=con, method="leiden")
            assert not stale_pq.exists()
            assert "clusters_v1" not in st._hydrated_views
            assert not sqlutil.table_exists(con, "clusters_v1")
            with st.uow() as s:
                mv = s.get(ModelVersion, "v0001")
                assert mv is not None
                assert mv.metrics_json is not None
                assert mv.metrics_json["cluster_metrics"]["method"] == "leiden"
        finally:
            con.close()


def test_persist_clusters_populated_stage_cleanup_uid_and_mismatch_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover persist/storage.py _store_write_locks, z_id uid_col, 5->2 drop count, stage_pq unlink, and mismatch guards."""
    with persist_storage_mod._store_write_locks(object())[0], persist_storage_mod._store_write_locks(object())[1]:
        pass

    with ProjectStore.open_project(":memory:", project_name="PopInMem", hydrate=False) as mem_st:
        with mem_st.uow() as s:
            s.add(ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, applied=True))
        con = mem_st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE clusters (cluster_id VARCHAR, id VARCHAR); INSERT INTO clusters VALUES ('c1', 'z1'), ('c1', 'z2');"
        )
        con.execute("CREATE VIEW clusters_v1 AS SELECT * FROM clusters;")
        runner.persist_clusters(mem_st, "v0001", clusters_table="clusters", con=con)
        assert not sqlutil.table_exists(con, "clusters_v1")
        assert con.execute("SELECT unique_id FROM clusters ORDER BY unique_id").fetchall() == [("z1",), ("z2",)]

        # 5 rows, 2 distinct -> exact drop count = 3 (kills arithmetic/bitwise mutants on tot_in - dist_in)
        con.execute(
            "CREATE TABLE cl_dups (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO cl_dups VALUES ('c1', 'u1'), ('c1', 'u1'), ('c1', 'u1'), ('c2', 'u2'), ('c2', NULL);"
        )
        with pytest.raises(ValueError, match="3 duplicate or NULL"):
            runner.persist_clusters(mem_st, "v1", clusters_table="cl_dups", con=con)

        # Row mismatch on in-memory store (< and >)
        for bad_cnt in (1, 3):
            with monkeypatch.context() as mp:
                mp.setattr(
                    persist_storage_mod, "summarize_cluster_sizes", lambda *_a, _c=bad_cnt, **_kw: {"total_records": _c}
                )
                with pytest.raises(ValueError, match="mismatch"):
                    runner.persist_clusters(mem_st, "v1", clusters_table="clusters", con=con)

    with ProjectStore(tmp_path / "pop_disk") as st:
        st.initialize_layout("PopDisk")
        with st.uow() as s:
            s.add(ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, applied=True))
        con = st.get_duckdb_connection()
        try:
            stg_pq = st.temp_dir / "_fused_clusters_stg.parquet"
            other_pq = st.cache_dir / "_fused_clusters_other.parquet"
            con.execute(f"COPY (SELECT 'c1' AS cluster_id, 'u1' AS unique_id) TO '{stg_pq.as_posix()}'")
            con.execute(f"COPY (SELECT 'c1' AS cluster_id, 'u1' AS unique_id) TO '{other_pq.as_posix()}'")
            con.execute(f"CREATE VIEW cl_stg AS SELECT * FROM read_parquet('{stg_pq.as_posix()}')")
            con.execute(f"CREATE VIEW cl_other AS SELECT * FROM read_parquet('{other_pq.as_posix()}')")
            assert persist_storage_mod._stage_parquet_path(con, st, "cl_other") is None
            assert persist_storage_mod._stage_parquet_path(con, st, "cl_stg") == stg_pq.resolve()
            runner.persist_clusters(st, "v0001", clusters_table="cl_stg", con=con)
            assert not stg_pq.exists()
            assert other_pq.exists()

            for bad_cnt in (0, 2):
                with monkeypatch.context() as mp:
                    mp.setattr(
                        persist_storage_mod,
                        "summarize_cluster_sizes",
                        lambda *_a, _c=bad_cnt, **_kw: {"total_records": _c},
                    )
                    with pytest.raises(ValueError, match="mismatch"):
                        runner.persist_clusters(st, "v0001", clusters_table="clusters_v0001", con=con)
        finally:
            con.close()


def test_bridge_helpers_uid_resolution_and_widening(tmp_path: Path) -> None:
    """Cover persist/bridges.py view version, uid col resolution, src normalization, multisource detection, and BIGINT->VARCHAR widening."""
    with ProjectStore(tmp_path / "br_helpers") as st:
        st.initialize_layout("BrHelpers")
        con = st.get_duckdb_connection()
        try:
            pq_v2 = st.cache_dir / "clusters_v0002.parquet"
            con.execute(f"COPY (SELECT 'c1' AS cluster_id, 1::BIGINT AS id, 'extra' AS tag) TO '{pq_v2.as_posix()}'")
            con.execute(f"CREATE VIEW clusters AS SELECT * FROM read_parquet('{pq_v2.as_posix()}')")
            assert bridges_mod._resolve_clusters_view_version(con, "clusters") == "v0002"
            con.execute("CREATE VIEW clusters_v0003 AS SELECT * FROM clusters")
            con.execute("DROP VIEW clusters; CREATE TABLE clusters (cluster_id VARCHAR, id BIGINT, tag VARCHAR);")
            con.execute("INSERT INTO clusters VALUES ('c1', 1, 'keep'), ('c2', 2, 'other');")
            assert bridges_mod._resolve_clusters_view_version(con, "clusters") == "v0003"
            assert bridges_mod.resolve_clusters_uid_col(con, "clusters", None) == "id"
            con.execute("CREATE TABLE cl_custom (cluster_id VARCHAR, custom_pk VARCHAR);")
            assert bridges_mod.resolve_clusters_uid_col(con, "cl_custom", None) == "custom_pk"
            con.execute("CREATE TABLE cl_only_cid (cluster_id VARCHAR);")
            assert bridges_mod.resolve_clusters_uid_col(con, "cl_only_cid", None) == "unique_id"

            assert bridges_mod._normalize_bridge_src_and_uid("a:1", "default", {}) == ("default", "", "a:1")
            assert bridges_mod._normalize_bridge_src_and_uid("Alpha:123:456", "src_Alpha", {}) == (
                "Alpha",
                "alpha",
                "123:456",
            )
            assert bridges_mod._normalize_bridge_src_and_uid("b:123", "a", {}) == ("a", "a", "b:123")

            con.execute(
                "CREATE TABLE cl_ms_tbl (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO cl_ms_tbl VALUES ('c1', 'alpha:1');"
            )
            assert bridges_mod._is_multisource_bridge_table(con, "cl_ms_tbl", "unique_id", "alpha", "1", None) is True
            assert (
                bridges_mod._is_multisource_bridge_table(
                    con,
                    "cl_ms_tbl",
                    "unique_id",
                    "alpha",
                    "1",
                    {"link_mode": "dedupe_only", "sources": [{"name": "a"}]},
                )
                is False
            )
            assert (
                bridges_mod._is_multisource_bridge_table(
                    con,
                    "cl_ms_tbl",
                    "unique_id",
                    "alpha",
                    "1",
                    {"link_mode": "link_only", "sources": [{"name": "a"}, {"name": "b"}]},
                )
                is True
            )

            # BIGINT id column: numeric '3' stays BIGINT; non-numeric 'u_str' widens id to VARCHAR
            fin_num = runner.apply_bridge_resolution_to_clusters(st, "3", ["c1"], "attach", "c1")
            fin_num(True)
            desc_num = {r[0]: r[1] for r in con.execute("DESCRIBE clusters").fetchall()}
            assert desc_num["id"] == "BIGINT"

            fin_str = runner.apply_bridge_resolution_to_clusters(st, "u_str", ["c1"], "attach", "c1")
            fin_str(True)
            desc_str = {r[0]: r[1] for r in con.execute("DESCRIBE clusters").fetchall()}
            assert desc_str["id"] == "VARCHAR"
            assert con.execute("SELECT cluster_id, tag FROM clusters WHERE id = '1'").fetchone() == ("c1", "keep")
        finally:
            con.close()


def test_bridge_multisource_actions_nonactive_and_rollback_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover persist/bridges.py multisource predicates, merge/attach/new_cluster, non-active MV, and all rollback branches."""
    with ProjectStore(tmp_path / "br_ms") as st:
        st.initialize_layout("BrMs")
        st.write_config(
            {
                **st.read_config(),
                "link_mode": "link_only",
                "sources": [{"name": "Alpha", "alias": "a"}, {"name": "Beta"}],
            }
        )
        with st.uow() as s:
            s.add_all(
                [
                    ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, applied=False),
                    ModelVersion(version="v0002", kind="em", blocking_hash="0" * 16, applied=True),
                ]
            )
        con = st.get_duckdb_connection()
        try:
            # 1. Non-active v0001 with sibling clusters_v1 view, source_dataset present + NULL row
            st.write_parquet_atomic(
                "SELECT 'c1' AS cluster_id, '1' AS unique_id, 'Alpha' AS source_dataset "
                "UNION ALL SELECT 'c2', '2', 'Beta' UNION ALL SELECT 'c3', 'alpha:3', NULL",
                st.cache_dir / "clusters_v0001.parquet",
                con=con,
                mount_view_as="clusters_v0001",
            )
            con.execute("CREATE VIEW clusters_v1 AS SELECT * FROM clusters_v0001")
            fin_m = runner.apply_bridge_resolution_to_clusters(
                st, "3", ["c1", "c2"], "merge", "c1", br_src="a", model_version="v0001"
            )
            fin_m(True)
            rows_v1 = dict(con.execute("SELECT unique_id, cluster_id FROM clusters_v1").fetchall())
            assert rows_v1 == {"1": "c1", "2": "c1", "alpha:3": "c1"}

            # 2. Failure mid-write with had_pq=True rolls back to bak_pq
            with monkeypatch.context() as mp:
                mp.setattr(st, "write_parquet_atomic", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("pq_fail")))
                with pytest.raises(OSError, match="pq_fail"):
                    runner.apply_bridge_resolution_to_clusters(
                        st, "4", ["c1"], "attach", "c1", br_src="Beta", model_version="v0001"
                    )
            assert dict(con.execute("SELECT unique_id, cluster_id FROM clusters_v0001").fetchall()) == rows_v1

            # 3. Disk store with had_pq=False (no target parquet yet) + update_active=True rollback restores bak_tbl & sibling view
            sqlutil.drop_rel(con, "clusters")
            con.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c9', 'Alpha:9'), ('c8', 'Beta:8');"
            )
            con.execute("CREATE VIEW clusters_v2 AS SELECT * FROM clusters;")
            with monkeypatch.context() as mp:
                mp.setattr(st, "write_parquet_atomic", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("nopq_fail")))
                with pytest.raises(OSError, match="nopq_fail"):
                    runner.apply_bridge_resolution_to_clusters(
                        st, "9", [], "new_cluster", "c_new", br_src="Alpha", model_version="v0002"
                    )
            assert not (st.cache_dir / "clusters_v0002.parquet").exists()
            assert dict(con.execute("SELECT unique_id, cluster_id FROM clusters_v2").fetchall()) == {
                "Alpha:9": "c9",
                "Beta:8": "c8",
            }
        finally:
            con.close()

    # 4. In-memory store rollback with sibling view + dedupe_only with source_dataset
    with ProjectStore.open_project(":memory:", project_name="BrInMem", hydrate=False) as mem_st:
        mem_st.write_config({**mem_st.read_config(), "link_mode": "dedupe_only", "sources": [{"name": "a"}]})
        con_m = mem_st.get_duckdb_connection()
        con_m.execute(
            "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR, source_dataset VARCHAR); "
            "INSERT INTO clusters VALUES ('c1', 'u1', 'a'), ('c1', 'u2', 'a');"
        )
        con_m.execute("CREATE VIEW clusters_v1 AS SELECT * FROM clusters;")
        fin_ded = runner.apply_bridge_resolution_to_clusters(
            mem_st, "u_new", ["c1"], "new_cluster", "c_new", br_src="a"
        )
        fin_ded(True)
        assert con_m.execute(
            "SELECT cluster_id, source_dataset FROM clusters WHERE unique_id = 'u_new'"
        ).fetchone() == ("c_new", "a")
        with monkeypatch.context() as mp:
            mp.setattr(mem_st, "write_parquet_atomic", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("mem_fail")))
            with pytest.raises(OSError, match="mem_fail"):
                runner.apply_bridge_resolution_to_clusters(mem_st, "u1", ["c_new"], "attach", "c_new", br_src="a")
        assert dict(con_m.execute("SELECT unique_id, cluster_id FROM clusters_v1").fetchall())["u1"] == "c1"


def test_persist_and_bridge_remaining_edge_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover persist_clusters con=None, in-memory _stage_parquet_path, absent bridge table, and no-bak rollback."""
    with ProjectStore.open_project(":memory:", project_name="MemStageGuard", hydrate=False) as mem_st:
        assert persist_storage_mod._stage_parquet_path(mem_st.get_duckdb_connection(), mem_st, "clusters") is None

    with ProjectStore(tmp_path / "rem_guards") as st:
        st.initialize_layout("RemGuards")
        with st.uow() as s:
            s.add(ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, applied=True))

        # No clusters table -> returns no-op finalizer
        runner.apply_bridge_resolution_to_clusters(st, "u1", ["c1"], "attach", "c1")(True)

        # persist_clusters with con=None opens and closes its own cursor
        runner.persist_clusters(st, "v0001", clusters_table="missing_tbl", con=None)
        assert (st.cache_dir / "clusters_v0001.parquet").is_file()

        con = st.get_duckdb_connection()
        try:
            con.execute("CREATE VIEW clusters_v1 AS SELECT * FROM clusters;")
            hyd_calls: list[bool] = []
            with monkeypatch.context() as mp:
                mp.setattr(st, "hydrate_views", lambda **_kw: hyd_calls.append(True))
                bridges_mod._rollback_bridge_clusters(
                    st,
                    "clusters",
                    st.cache_dir / "clusters_v1.parquet",
                    None,
                    "missing_bak_tbl",
                    ["clusters_v1"],
                    in_mem=False,
                    had_pq=False,
                    update_active=True,
                )
            assert hyd_calls == [True]
            assert not sqlutil.table_exists(con, "clusters_v1")

            # Bare store without read_config attribute
            class _NoCfgStore:
                in_memory = True
                project_dir = st.project_dir

                def get_duckdb_cursor(self) -> Any:
                    return st.get_duckdb_cursor()

                def write_parquet_atomic(self, sql: str, pq_path: Path, *, con: Any, mount_view_as: str) -> int:
                    return st.write_parquet_atomic(sql, pq_path, con=con, mount_view_as=mount_view_as)

            st.write_parquet_atomic(
                "SELECT 'c1' AS cluster_id, 'u1' AS unique_id",
                st.cache_dir / "clusters_v0001.parquet",
                con=con,
                mount_view_as="clusters",
            )
            no_cfg: Any = _NoCfgStore()
            bridges_mod.apply_bridge_resolution_to_clusters(no_cfg, "u2", ["c1"], "attach", "c1")(True)
            assert con.execute("SELECT cluster_id FROM clusters WHERE unique_id = 'u2'").fetchone() == ("c1",)
        finally:
            con.close()


def test_persist_storage_mutants_and_branches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill remaining persist/storage.py mutants across staging, cleanup, mkdir, empty KPIs, and row verification."""
    with ProjectStore(tmp_path / "stor_m") as st:
        st.initialize_layout("StorM")
        with st.uow() as s:
            s.add(ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, applied=True))
        con = st.get_duckdb_connection()
        try:
            assert persist_storage_mod._stage_parquet_path(con, object(), "clusters") is None

            z_dir = st.project_dir / "z_other"
            z_dir.mkdir(parents=True)
            z_pq = z_dir / "_fused_clusters_z.parquet"
            con.execute(f"COPY (SELECT 'c1' AS cluster_id, 'u1' AS unique_id) TO '{z_pq.as_posix()}'")
            con.execute(f"CREATE VIEW cl_zdir AS SELECT * FROM read_parquet('{z_pq.as_posix()}')")
            assert persist_storage_mod._stage_parquet_path(con, st, "cl_zdir") is None

            con.execute("CREATE VIEW clusters_v0001 AS SELECT 'c1' AS cluster_id, 'u1' AS unique_id;")
            runner.persist_clusters(st, "v1", clusters_table="missing_tbl", con=con)
            assert not sqlutil.table_exists(con, "clusters_v0001")

            pq_v1 = st.cache_dir / "clusters_v1.parquet"
            pq_v1.write_bytes(b"keep")
            persist_storage_mod._cleanup_stale_cluster_variants(st, con, "v1", st.cache_dir, None)
            assert pq_v1.is_file()

            class _NoHydStore:
                in_memory = False
                project_dir = st.project_dir
                cache_dir = st.project_dir / "missing_parent" / "cache"

                def write_parquet_atomic(self, sql: str, pq_path: Path, *, con: Any, mount_view_as: str) -> int:
                    return st.write_parquet_atomic(sql, pq_path, con=con, mount_view_as=mount_view_as)

                def hydrate_views(self, *, con: Any) -> None:
                    st.hydrate_views(con=con)

            no_hyd: Any = _NoHydStore()
            persist_storage_mod._write_clusters_cache_parquet(
                no_hyd, con, "SELECT 'c1' AS cluster_id, 'u1' AS unique_id", "v0001", "clusters_v0001"
            )
            assert (no_hyd.cache_dir / "clusters_v0001.parquet").is_file()

            con.execute(
                "CREATE TABLE cl_zcol (cluster_id VARCHAR, id VARCHAR); INSERT INTO cl_zcol VALUES ('c1', '1');"
            )
            tot_z, sql_z = persist_storage_mod._verify_no_cluster_row_drops(con, "cl_zcol")
            assert tot_z == 1
            assert '"id" AS unique_id' in sql_z

            con.execute("CREATE TABLE cl_uidcol (cluster_id VARCHAR, unique_id VARCHAR);")
            tot_0, sql_u = persist_storage_mod._verify_no_cluster_row_drops(con, "cl_uidcol")
            assert tot_0 == 0
            assert "cluster_id, unique_id FROM" in sql_u

            # >256 rows (300) defeats `int is not int` CPython small-int cache mutants
            con.execute(
                "CREATE TABLE cl_300 AS SELECT CAST(i AS VARCHAR) AS cluster_id, CAST(i AS VARCHAR) AS unique_id FROM range(1, 301) t(i);"
            )
            runner.persist_clusters(st, "v0001", clusters_table="cl_300", con=con)
            assert con.execute("SELECT COUNT(*) FROM clusters").fetchone() == (300,)

            keep_pq = st.temp_dir / "_fused_clusters_keep.parquet"
            con.execute(f"COPY (SELECT 'c1' AS cluster_id, 'u1' AS unique_id) TO '{keep_pq.as_posix()}'")
            con.execute(f"CREATE OR REPLACE VIEW clusters_v0001 AS SELECT * FROM read_parquet('{keep_pq.as_posix()}')")
            persist_storage_mod._persist_populated_clusters_table(
                st, con, "v0001", "clusters_v0001", "".join(["clusters_", "v0001"]), None
            )
            assert keep_pq.is_file()

            stg_z = st.temp_dir / "_fused_clusters_zstg.parquet"
            con.execute(f"COPY (SELECT 'c1' AS cluster_id, 'u1' AS unique_id) TO '{stg_z.as_posix()}'")
            con.execute(f"CREATE OR REPLACE VIEW z_stg AS SELECT * FROM read_parquet('{stg_z.as_posix()}')")
            persist_storage_mod._persist_populated_clusters_table(st, con, "v0001", "clusters_v0001", "z_stg", None)
            assert not stg_z.exists()

            persist_storage_mod._persist_populated_clusters_table(
                st, con, "v0001", "".join(["cl", "usters"]), "clusters_v0001", None
            )
        finally:
            con.close()


def test_persist_storage_inmem_cluster_target_and_empty_kpis() -> None:
    """Kill storage.py in-memory target_table=='clusters', 300-row is-not, and empty KPI zero mutants."""
    with ProjectStore.open_project(":memory:", project_name="StorInMem", hydrate=False) as mem_st:
        with mem_st.uow() as s:
            s.add(ModelVersion(version="v0001", kind="em", blocking_hash="0" * 16, applied=True))
        con = mem_st.get_duckdb_connection()
        empty_kpis = persist_storage_mod._persist_empty_clusters_table(mem_st, con, "v0001", "".join(["cl", "usters"]))
        assert (empty_kpis["singletons"], empty_kpis["multi_record_clusters"], empty_kpis["max_cluster_size"]) == (
            0,
            0,
            0,
        )

        con.execute(
            "CREATE TABLE cl_300 (cluster_id VARCHAR, unique_id VARCHAR); "
            "INSERT INTO cl_300 SELECT CAST(i AS VARCHAR), CAST(i AS VARCHAR) FROM range(1, 301) t(i);"
        )
        runner.persist_clusters(mem_st, "v0001", clusters_table="cl_300", con=con)
        assert con.execute("SELECT COUNT(*) FROM clusters").fetchone() == (300,)
        sz = persist_storage_mod._persist_inmem_populated_clusters(
            mem_st, con, "v0001", "".join(["cl", "usters"]), "SELECT cluster_id, unique_id FROM cl_300", 300
        )
        assert sz["total_records"] == 300


def test_persist_bridges_helpers_and_rollback_mutants(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill persist/bridges.py view-version, uid_col, restore, rollback, snapshot, normalize, and predicate mutants."""
    with ProjectStore(tmp_path / "br_mut") as st:
        st.initialize_layout("BrMut")
        con = st.get_duckdb_connection()
        try:
            con.execute("CREATE TABLE clusters (cluster_id VARCHAR, extra VARCHAR, unique_id VARCHAR);")
            assert bridges_mod._resolve_clusters_view_version(con, "clusters") is None
            assert bridges_mod.resolve_clusters_uid_col(con, "clusters", None) == "unique_id"

            con.execute("CREATE TABLE cl_pks (cluster_id VARCHAR, pk1 VARCHAR, pk2 VARCHAR);")
            assert bridges_mod.resolve_clusters_uid_col(con, "cl_pks", None) == "pk1"

            con.execute("CREATE VIEW v_nonver AS SELECT 1 AS cluster_id;")
            assert bridges_mod._resolve_clusters_view_version(con, "v_nonver") is None

            con.execute(
                "CREATE TABLE bak_r (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO bak_r VALUES ('c1', '1');"
            )
            con.execute("CREATE TABLE clusters_v1 (cluster_id VARCHAR, unique_id VARCHAR);")
            con.execute("CREATE VIEW clusters_v0001 AS SELECT * FROM clusters_v1;")
            con.execute("CREATE VIEW clusters_v2 AS SELECT * FROM clusters_v1;")
            bridges_mod._restore_inmem_bridge_backup(
                con, "bak_r", "".join(["clusters_", "v1"]), ["clusters_v0001", "clusters_v1", "clusters_v2"]
            )
            assert [
                con.execute(f"SELECT cluster_id FROM {t}").fetchall()
                for t in ("clusters_v0001", "clusters_v1", "clusters_v2")
            ] == [[("c1",)], [("c1",)], [("c1",)]]

            # _rollback_bridge_clusters edge combinations
            pq_t = st.cache_dir / "clusters_v0001.parquet"
            pq_t.write_bytes(b"tmp")
            con.execute(
                "CREATE TABLE bak_rb (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO bak_rb VALUES ('c9', '9');"
            )
            bridges_mod._rollback_bridge_clusters(
                st, "clusters_v0001", pq_t, None, "bak_rb", [], in_mem=False, had_pq=False, update_active=False
            )
            assert not pq_t.exists()
            assert con.execute("SELECT cluster_id FROM clusters_v0001").fetchall() == [("c9",)]

            pq_t.write_bytes(b"keep")
            bridges_mod._rollback_bridge_clusters(
                st,
                "clusters_v0001",
                pq_t,
                None,
                "missing_bak",
                ["clusters_v1"],
                in_mem=True,
                had_pq=False,
                update_active=False,
            )
            assert pq_t.is_file()
            assert sqlutil.table_exists(con, "clusters_v1")

            bridges_mod._rollback_bridge_clusters(
                st,
                "clusters_v0001",
                pq_t,
                None,
                "missing_bak",
                ["clusters_v1"],
                in_mem=False,
                had_pq=True,
                update_active=False,
            )
            assert pq_t.is_file()

            pq_t.unlink(missing_ok=True)
            sqlutil.drop_rel(con, "clusters")
            con.execute("CREATE TABLE clusters AS SELECT 'c1' AS cluster_id, '1' AS unique_id;")
            with monkeypatch.context() as mp:
                mp.setattr(st, "hydrate_views", lambda **_kw: None)
                bridges_mod._rollback_bridge_clusters(
                    st,
                    "clusters_v0001",
                    st.cache_dir / "absent.parquet",
                    None,
                    "missing_bak",
                    ["clusters_v0001"],
                    in_mem=False,
                    had_pq=False,
                    update_active=False,
                )
            assert sqlutil.table_exists(con, "clusters")
        finally:
            con.close()


def test_persist_bridges_snapshot_mutants(tmp_path: Path) -> None:
    """Kill persist/bridges.py _snapshot_bridge_clusters_state in_memory default and had_pq mutants."""
    with ProjectStore(tmp_path / "br_snap") as st:
        st.initialize_layout("BrSnap")
        con = st.get_duckdb_connection()
        try:
            con.execute("CREATE TABLE clusters AS SELECT 'c1' AS cluster_id, '1' AS unique_id;")
            pq_t = st.cache_dir / "clusters_v0001.parquet"
            pq_t.write_bytes(b"keep")

            class _NoInMemAttrStore:
                project_dir = st.project_dir

                def get_duckdb_cursor(self) -> Any:
                    return st.get_duckdb_cursor()

            no_inmem_st: Any = _NoInMemAttrStore()
            fin_disk = bridges_mod._snapshot_bridge_clusters_state(
                con, no_inmem_st, "clusters", pq_t, [], update_active=True
            )
            assert list(pq_t.parent.glob(f".{pq_t.name}.*.bak"))
            fin_disk(True)

            class _InMemAttrStore:
                in_memory = True
                project_dir = st.project_dir

                def get_duckdb_cursor(self) -> Any:
                    return st.get_duckdb_cursor()

            inmem_st: Any = _InMemAttrStore()
            fin_mem = bridges_mod._snapshot_bridge_clusters_state(
                con, inmem_st, "clusters", pq_t, [], update_active=True
            )
            assert not list(pq_t.parent.glob(f".{pq_t.name}.*.bak"))
            fin_mem(True)
        finally:
            con.close()


def test_persist_bridges_predicates_widening_and_remount_mutants(tmp_path: Path) -> None:
    """Kill persist/bridges.py normalization, multisource, action, widening, target parquet, and remount mutants."""
    assert bridges_mod._normalize_bridge_src_and_uid("a:1", "b", {}) == ("b", "b", "a:1")

    with ProjectStore(tmp_path / "br_pred") as st:
        st.initialize_layout("BrPred")
        con = st.get_duckdb_connection()
        try:
            con.execute("CREATE TABLE cl_e (cluster_id VARCHAR, unique_id VARCHAR);")
            assert not bridges_mod._is_multisource_bridge_table(
                con,
                "cl_e",
                "unique_id",
                "a",
                "1",
                {"link_mode": "".join(["dedupe_", "only"]), "sources": [{"name": "a"}, {"name": "b"}]},
            )
            assert bridges_mod._is_multisource_bridge_table(
                con,
                "cl_e",
                "unique_id",
                "a",
                "1",
                {"link_mode": "link_only", "sources": [{"name": "a"}, {"name": "b"}]},
            )
            assert bridges_mod._is_multisource_bridge_table(
                con,
                "cl_e",
                "unique_id",
                "a",
                "1",
                {"link_mode": "link_only", "sources": [{"name": "a"}, {"name": "b"}, {"name": "c"}]},
            )
            con.execute("INSERT INTO cl_e VALUES ('c1', 'Alpha:1');")
            assert bridges_mod._is_multisource_bridge_table(con, "cl_e", "unique_id", "alpha", "1", None)

            pred1, ins_u1, ins_s1, _ = bridges_mod._build_bridge_uid_predicate(
                con,
                "cl_e",
                "unique_id",
                None,
                "1",
                "Alpha",
                {"link_mode": "link_only", "sources": [{"name": "Alpha"}, {"name": "Beta"}]},
            )
            assert con.execute(f"SELECT cluster_id FROM cl_e WHERE {pred1}").fetchall() == [("c1",)]
            assert ins_u1 == "Alpha:1"
            assert ins_s1 is None

            con.execute("DELETE FROM cl_e; INSERT INTO cl_e VALUES ('c2', 'alpha:1');")
            pred2, _, _, _ = bridges_mod._build_bridge_uid_predicate(
                con,
                "cl_e",
                "unique_id",
                None,
                "Alpha:1",
                "Beta",
                {"link_mode": "link_only", "sources": [{"name": "Alpha"}, {"name": "Beta"}]},
            )
            assert con.execute(f"SELECT cluster_id FROM cl_e WHERE {pred2}").fetchall() == [("c2",)]

            _, _, ins_ded, _ = bridges_mod._build_bridge_uid_predicate(
                con, "cl_e", "unique_id", None, "u1", "a", {"link_mode": "dedupe_only", "sources": [{"name": "a"}]}
            )
            assert ins_ded is None

            # attach vs merge action & widening only uid_col (extra_num stays BIGINT)
            con.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, id BIGINT, extra_num BIGINT); "
                "INSERT INTO clusters VALUES ('c1', 1, 10), ('c2', 2, 20);"
            )
            runner.apply_bridge_resolution_to_clusters(st, "1", ["c1", "c2"], "attach", "c1")(True)
            assert dict(con.execute("SELECT id, cluster_id FROM clusters").fetchall()) == {1: "c1", 2: "c2"}

            runner.apply_bridge_resolution_to_clusters(st, "u_str", ["c1", "c2"], "".join(["mer", "ge"]), "c1")(True)
            desc = {str(r[0]): str(r[1]) for r in con.execute("DESCRIBE clusters").fetchall()}
            assert desc["id"] == "VARCHAR"
            assert desc["extra_num"] == "BIGINT"
            assert dict(con.execute("SELECT id, cluster_id FROM clusters").fetchall()) == {
                "1": "c1",
                "2": "c1",
                "u_str": "c1",
            }

            # _resolve_bridge_target_parquet & _remount_sibling_cluster_views
            con.execute("DROP VIEW IF EXISTS clusters; CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR);")
            con.execute(
                "CREATE VIEW clusters_v0005 AS SELECT * FROM clusters; CREATE VIEW clusters_v5 AS SELECT * FROM clusters;"
            )
            pq_res, rels_res = bridges_mod._resolve_bridge_target_parquet(
                con, st, "".join(["cl", "usters"]), None, {"active_model_version": "v0005"}
            )
            assert pq_res == st.cache_dir / "clusters_v0005.parquet"
            assert rels_res == ["clusters_v0005", "clusters_v5"]

            pq_disk = st.cache_dir / "clusters_v0005.parquet"
            pq_disk.write_bytes(b"x")
            miss_attr_st: Any = type("_S", (), {"cache_dir": st.cache_dir, "project_dir": st.project_dir})()
            pq_miss_attr, _ = bridges_mod._resolve_bridge_target_parquet(
                con, miss_attr_st, "clusters", None, {"active_model_version": "v0005"}
            )
            assert pq_miss_attr == pq_disk

            con.execute(
                "CREATE OR REPLACE VIEW clusters_v0001 AS SELECT * FROM clusters; CREATE OR REPLACE VIEW clusters_v1 AS SELECT * FROM clusters;"
            )
            with ProjectStore.open_project(":memory:", project_name="RemMem", hydrate=False) as mem_st:
                mcon = mem_st.get_duckdb_connection()
                mcon.execute(
                    "CREATE TABLE clusters_v0001 (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters_v0001 VALUES ('c1', '1');"
                )
                mcon.execute(
                    "CREATE VIEW clusters AS SELECT * FROM clusters_v0001; CREATE VIEW clusters_v1 AS SELECT * FROM clusters_v0001;"
                )
                bridges_mod._remount_sibling_cluster_views(
                    mcon,
                    mem_st,
                    pq_disk,
                    "".join(["clusters_", "v0001"]),
                    ["clusters_v0001", "clusters", "clusters_v1"],
                )
                assert mcon.execute("SELECT cluster_id FROM clusters").fetchall() == [("c1",)]
                assert mcon.execute("SELECT cluster_id FROM clusters_v1").fetchall() == [("c1",)]
        finally:
            con.close()


def test_persist_storage_alt_target_and_z_uid_mutants(tmp_path: Path) -> None:
    """Kill storage.py target_table<'clusters' comparison mutants."""
    with ProjectStore(tmp_path / "stor_alt") as st:
        st.initialize_layout("StorAlt")
        con = st.get_duckdb_cursor()
        try:
            persist_storage_mod._persist_empty_clusters_table(st, con, "v1", "alt_clusters")
            assert con.execute("SELECT COUNT(*) FROM clusters").fetchone() == (0,)

            con.execute("CREATE TABLE cl_id (cluster_id VARCHAR, id VARCHAR); INSERT INTO cl_id VALUES ('c1', '9');")
            persist_storage_mod._persist_populated_clusters_table(st, con, "v1", "alt_clusters", "cl_id", None)
            assert con.execute("SELECT cluster_id, unique_id FROM clusters").fetchall() == [("c1", "9")]
        finally:
            con.close()

    with ProjectStore.open_project(":memory:", project_name="StorAltMem", hydrate=False) as mem_st:
        mcon = mem_st.get_duckdb_cursor()
        try:
            mcon.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('old', '0');"
            )
            mcon.execute(
                "CREATE TABLE cl_in (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO cl_in VALUES ('c2', '2');"
            )
            sz = persist_storage_mod._persist_inmem_populated_clusters(
                mem_st, mcon, "v1", "alt_clusters", "SELECT cluster_id, unique_id FROM cl_in", 1
            )
            assert sz["total_records"] == 1
            assert mcon.execute("SELECT cluster_id, unique_id FROM clusters").fetchall() == [("c2", "2")]
        finally:
            mcon.close()


def test_persist_bridges_restore_and_rollback_mutants(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill bridges.py _restore_inmem_bridge_backup loop/cmp mutants and post-write finalize(False) rollback."""
    with ProjectStore(tmp_path / "br_rb2") as st:
        st.initialize_layout("BrRb2")
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE bak_r (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO bak_r VALUES ('c1', '1');"
            )
            con.execute("CREATE TABLE clusters_v1 (cluster_id VARCHAR, unique_id VARCHAR);")
            con.execute("CREATE VIEW clusters AS SELECT 'stale' AS cluster_id, '0' AS unique_id;")
            con.execute("CREATE VIEW clusters_v2 AS SELECT 'stale' AS cluster_id, '0' AS unique_id;")
            mount = "".join(["clusters_", "v1"])
            bridges_mod._restore_inmem_bridge_backup(con, "bak_r", mount, [mount, "clusters", "clusters_v2"])
            assert [
                con.execute(f"SELECT cluster_id FROM {t}").fetchall() for t in ("clusters", mount, "clusters_v2")
            ] == [[("c1",)], [("c1",)], [("c1",)]]

            st.write_parquet_atomic(
                "SELECT * FROM (VALUES ('c1', '1'), ('c2', '2')) t(cluster_id, unique_id)",
                st.cache_dir / "clusters_v1.parquet",
                con=con,
                mount_view_as="clusters_v1",
            )
            con.execute(
                f"CREATE OR REPLACE VIEW clusters AS SELECT * FROM read_parquet('{(st.cache_dir / 'clusters_v1.parquet').as_posix()}')"
            )
        finally:
            con.close()

        with monkeypatch.context() as mp:
            mp.setattr(
                bridges_mod,
                "_remount_sibling_cluster_views",
                lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom after write")),
            )
            with pytest.raises(RuntimeError, match="boom after write"):
                runner.apply_bridge_resolution_to_clusters(st, "1", ["c1", "c2"], "merge", "c1", model_version="v1")

        assert list(st.cache_dir.glob("*.bak*")) == []
        with contextlib.closing(st.get_duckdb_cursor()) as chk:
            assert dict(chk.execute("SELECT unique_id, cluster_id FROM clusters_v1").fetchall()) == {
                "1": "c1",
                "2": "c2",
            }


def test_persist_bridges_uid_pred_widen_and_target_mutants(tmp_path: Path) -> None:
    """Kill bridges.py is_ms, _bridge_uid_fits_type, column widening/order, target parquet, and remount mutants."""
    with ProjectStore(tmp_path / "br_upw") as st:
        st.initialize_layout("BrUpw")
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE cl_nullsrc (cluster_id VARCHAR, unique_id VARCHAR, source_dataset VARCHAR); INSERT INTO cl_nullsrc VALUES ('c1', 'Alpha:1', NULL);"
            )
            pred_ns, _, _, _ = bridges_mod._build_bridge_uid_predicate(
                con, "cl_nullsrc", '"unique_id"', '"source_dataset"', "1", "Alpha", None
            )
            assert con.execute(f"SELECT cluster_id FROM cl_nullsrc WHERE {pred_ns}").fetchall() == [("c1",)]

            con.execute(
                "CREATE TABLE cl_ms (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO cl_ms VALUES ('c1', 'Alpha:Other:1'), ('c2', 'other:1');"
            )
            pred_lp, _, _, _ = bridges_mod._build_bridge_uid_predicate(
                con, "cl_ms", '"unique_id"', None, "Other:1", "Alpha", None
            )
            assert con.execute(f"SELECT cluster_id FROM cl_ms WHERE {pred_lp}").fetchall() == [("c1",), ("c2",)]
            assert bridges_mod._bridge_uid_fits_type(con, "abc", "VARCHAR") is True

            con.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, alt_id VARCHAR, id BIGINT, z_extra BIGINT); INSERT INTO clusters VALUES ('c1', 'a', 1, 9);"
            )
            bsql = bridges_mod._build_bridge_resolution_sql(con, "clusters", "u_str", None, ["c1"], "merge", "c1", None)
            assert '"alt_id"' in bsql
            assert 'CAST("id" AS VARCHAR) AS "id"' in bsql
            assert 'CAST("z_extra" AS VARCHAR)' not in bsql

            pq_cfg, _ = bridges_mod._resolve_bridge_target_parquet(
                con, st, "".join(["cl", "usters"]), None, {"active_model_version": "v0005"}
            )
            assert pq_cfg == st.cache_dir / "clusters_v0005.parquet"

            con.execute("CREATE TABLE alt_clusters (cluster_id VARCHAR, unique_id VARCHAR);")
            _, alt_rels = bridges_mod._resolve_bridge_target_parquet(con, st, "alt_clusters", "v0005", None)
            assert "alt_clusters" in alt_rels

            con.execute("CREATE VIEW clusters_v0005 AS SELECT * FROM clusters;")
            pq_v5 = st.cache_dir / "clusters_v5.parquet"
            pq_v5.write_bytes(b"v5")
            no_inmem: Any = type("_S", (), {"cache_dir": st.cache_dir, "project_dir": st.project_dir})()
            assert bridges_mod._resolve_bridge_target_parquet(con, st, "clusters", None, None)[0] == pq_v5
            assert bridges_mod._resolve_bridge_target_parquet(con, no_inmem, "clusters", None, None)[0] == pq_v5

            pq_disk = st.cache_dir / "clusters_v0001.parquet"
            con.execute(f"COPY (SELECT 'from_pq' AS cluster_id, '1' AS unique_id) TO '{pq_disk.as_posix()}'")
            con.execute(
                "CREATE TABLE clusters_v0001 (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters_v0001 VALUES ('from_tbl', '1');"
            )
            con.execute(
                "DROP TABLE IF EXISTS clusters; CREATE OR REPLACE VIEW clusters AS SELECT 'stale' AS cluster_id, '0' AS unique_id;"
            )
            con.execute("CREATE OR REPLACE VIEW clusters_v1 AS SELECT 'stale' AS cluster_id, '0' AS unique_id;")
            bridges_mod._remount_sibling_cluster_views(
                con, no_inmem, pq_disk, "".join(["clusters_", "v0001"]), ["clusters_v0001", "clusters", "clusters_v1"]
            )
            assert con.execute("SELECT cluster_id FROM clusters").fetchall() == [("from_pq",)]
            assert con.execute("SELECT cluster_id FROM clusters_v1").fetchall() == [("from_pq",)]
        finally:
            con.close()
