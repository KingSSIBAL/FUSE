"""Unit tests for predict runner: full/pool job execution, multi-source link modes, cleanup, cancellation, and guards."""

from __future__ import annotations

import shutil
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

import duckdb
import pyarrow.parquet as pq
import pytest
from sqlalchemy import select

import fused_engine.predict as pred_mod
import fused_engine.training as tr_mod
from fused_engine.api.routers.predict import get_predict_status, preview_scored_pairs
from fused_engine.jobs.context import JobCancelledException, JobContext
from fused_engine.splink_layer import predict as splink_predict_mod
from fused_engine.storage.models import Job, JobCheckpoint, ModelVersion
from fused_engine.storage.store import ProjectStore

if TYPE_CHECKING:
    from fused_engine.jobs.context import CancellableCursor


def _sn_cmp() -> dict[str, Any]:
    return {
        "output_column_name": "surname",
        "comparison_levels": [
            {"sql_condition": '"surname_l" IS NULL OR "surname_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"surname_l" = "surname_r"', "m_probability": 0.9, "u_probability": 0.1},
            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
        ],
    }


def test_run_predict_job_full_and_pool_modes(tmp_path: Path) -> None:
    """Verify full and pool predict job execution, cancellation guard, checkpoints, and status/preview endpoints."""
    # Arrange
    with ProjectStore(tmp_path / "proj") as st:
        st.initialize_layout("Pred")
        con = st.get_duckdb_connection()
        con.execute("CREATE TABLE norm_c (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_c VALUES (1,'S'),(2,'S'),(3,'J')")
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        st.write_config({"blocking": rl, "comparisons": [cmp]})
        mvc = {"link_type": "dedupe_only", "blocking_rules_to_generate_predictions": rl, "comparisons": [cmp]}
        with st.get_sqlite_session() as s:
            s.add_all([Job(id="jf", kind="score_full", status="running"), Job(id="jp", kind="score_pool", status="running"), ModelVersion(version="v1", kind="trained", applied=True, threshold_weight=-15.0, settings_json=mvc)])
            s.commit()

        cancel_flag = threading.Event()
        cancel_flag.set()
        with pytest.raises(JobCancelledException):
            pred_mod.run_predict_job(JobContext("jc", "score_full", {"mode": "full"}, st, cancel_flag))

        # Act
        pred_mod.run_predict_job(JobContext("jf", "score_full", {"mode": "full", "model_version": "v1", "num_chunks": 1, "threshold": -15.0}, st, threading.Event()))

        # Assert
        assert con.execute("SELECT COUNT(*) FROM scored_pairs").fetchone() == (1,)
        assert st.get_table_count("scored_pairs") == 1
        assert st.get_table_counts().get("scored_pairs") == 1
        with st.get_sqlite_session() as s:
            ckpts = s.scalars(select(JobCheckpoint).where(JobCheckpoint.job_id == "jf")).all()
            assert any(c.step == "score_chunk" for c in ckpts)

        pred_mod.run_predict_job(JobContext("jp", "score_pool", {"mode": "pool", "model_version": "v1", "pool_size": 100}, st, threading.Event()))
        assert list(st.project_dir.glob("pairs/**/pool/*.parquet"))
        status = get_predict_status(store=st)
        assert status.scored_pairs_count == 1
        assert status.model_version == "v1"
        assert status.full_ready is True
        assert preview_scored_pairs("v1", 10, 0, store=st).total == 1


def test_multi_source_link_only_predict_and_zero_row_slice_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify multi-source link_only prediction emits cross-source pairs only and resumes cleanly over 0-row slice checkpoints."""
    # Arrange
    with ProjectStore(tmp_path / "proj_lo") as st:
        st.initialize_layout("LinkOnly")
        con = st.get_duckdb_connection()
        con.execute("CREATE TABLE norm_a (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_a VALUES (1,'Smith'); CREATE TABLE norm_b (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_b VALUES (10,'Smith'),(11,'Smith')")
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        st.write_config({"link_mode": "link_only", "sources": [{"name": "a"}, {"name": "b"}], "blocking": rl, "comparisons": [cmp]})
        mvc = {"link_type": "link_only", "blocking_rules_to_generate_predictions": rl, "comparisons": [cmp]}
        with st.get_sqlite_session() as s:
            s.add_all([Job(id="j_lo", kind="score_full", status="running"), ModelVersion(version="v1", kind="trained", applied=True, threshold_weight=-15.0, settings_json=mvc)])
            s.commit()

        params = {"mode": "full", "model_version": "v1", "num_chunks": 2, "threshold": -15.0}

        # Act
        pred_mod.run_predict_job(JobContext("j_lo", "score_full", params, st, threading.Event()))

        # Assert
        assert con.execute("SELECT COUNT(*), COUNT(*) FILTER (WHERE source_dataset_l = source_dataset_r) FROM scored_pairs").fetchone() == (2, 0)
        with st.get_sqlite_session() as s:
            ckpts = s.scalars(select(JobCheckpoint).where(JobCheckpoint.job_id == "j_lo", JobCheckpoint.step == "block_slice")).all()
            assert len(ckpts) == 2
            assert sorted(c.row_count for c in ckpts) == [0, 2]

        calls: list[str] = []
        orig_block = splink_predict_mod.compute_blocked_pairs_for_chunk
        orig_score = splink_predict_mod.score_blocked_pairs_chunk

        def _spy_b(*a: Any, **kw: Any) -> Any:
            calls.append("b")
            return orig_block(*a, **kw)

        def _spy_s(*a: Any, **kw: Any) -> Any:
            calls.append("s")
            return orig_score(*a, **kw)

        monkeypatch.setattr(splink_predict_mod, "compute_blocked_pairs_for_chunk", _spy_b)
        monkeypatch.setattr(splink_predict_mod, "score_blocked_pairs_chunk", _spy_s)
        pred_mod.run_predict_job(JobContext("j_lo", "score_full", params, st, threading.Event()))
        assert calls == []


def test_run_predict_job_in_memory_store_uses_temp_dir_no_repo_root_pollution() -> None:
    """Verify run_predict_job uses dedicated temp dir and does not pollute repo root with pairs parquet when store is in_memory."""
    # Arrange
    st = ProjectStore(":memory:")
    st.initialize_layout("InMemoryPred")
    try:
        con = st.get_duckdb_connection()
        con.execute("CREATE TABLE norm_c (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_c VALUES (1, 'Smith'), (2, 'Smith'), (3, 'Jones');")
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        st.write_config({"blocking": rl, "comparisons": [cmp]})
        mvc = {"link_type": "dedupe_only", "blocking_rules_to_generate_predictions": rl, "comparisons": [cmp]}
        with st.get_sqlite_session() as s:
            s.add_all([Job(id="j_mem", kind="score_full", status="running"), ModelVersion(version="v1", kind="trained", applied=True, threshold_weight=-15.0, settings_json=mvc)])
            s.commit()

        repo_pairs = Path("pairs")
        repo_pairs_existed = repo_pairs.exists()
        ctx = JobContext("j_mem", "score_full", {"mode": "full", "model_version": "v1", "num_chunks": 1, "threshold": -15.0}, st, threading.Event())

        # Act
        pred_mod.run_predict_job(ctx)

        # Assert
        if not repo_pairs_existed:
            assert not repo_pairs.exists(), "Repo root polluted with pairs directory"
        assert hasattr(st, "_in_memory_base_dir")
        base_dir = st._in_memory_base_dir
        assert base_dir.is_dir()
        assert list(base_dir.glob("pairs/**/scored/**/*.parquet"))
        assert st.get_table_count("scored_pairs") is None
    finally:
        st.close()
        if hasattr(st, "_in_memory_base_dir") and st._in_memory_base_dir.exists():
            shutil.rmtree(st._in_memory_base_dir, ignore_errors=True)


def test_run_predict_job_in_memory_pool_mode_generates_review_pool() -> None:
    """Verify in-memory run_predict_job(mode='pool') without a prior pool generates a review pool in _in_memory_base_dir."""
    # Arrange
    st = ProjectStore(":memory:")
    st.initialize_layout("InMemoryPool")
    try:
        con = st.get_duckdb_connection()
        con.execute("CREATE TABLE norm_c (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_c VALUES (1, 'Smith'), (2, 'Smith'), (3, 'Jones');")
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        st.write_config({"blocking": rl, "comparisons": [cmp]})
        mvc = {"link_type": "dedupe_only", "probability_two_random_records_match": 0.5, "blocking_rules_to_generate_predictions": rl, "comparisons": [cmp]}
        with st.get_sqlite_session() as s:
            s.add_all([Job(id="j_mem_pool", kind="score_pool", status="running"), ModelVersion(version="v1", kind="trained", applied=True, threshold_weight=0.0, settings_json=mvc)])
            s.commit()

        # Act
        pred_mod.run_predict_job(JobContext("j_mem_pool", "score_pool", {"mode": "pool", "model_version": "v1", "num_chunks": 1, "pool_size": 10}, st, threading.Event()))

        # Assert
        base_dir: Path | None = getattr(st, "_in_memory_base_dir", None)
        assert base_dir is not None
        pools = list(base_dir.glob("pairs/**/pool/review_pool_v1.parquet"))
        assert len(pools) == 1
        assert pq.read_metadata(pools[0]).num_rows == 1
        assert st.get_table_count("scored_pairs") is None
        with st.get_sqlite_session() as s:
            ckpts = s.scalars(select(JobCheckpoint).where(JobCheckpoint.job_id == "j_mem_pool")).all()
            assert any(c.step == "pool" for c in ckpts)
    finally:
        st.close()
        if (base_dir := getattr(st, "_in_memory_base_dir", None)) is not None and base_dir.exists():
            shutil.rmtree(base_dir, ignore_errors=True)


def test_pool_link_type_sidecar_matching(tmp_path: Path) -> None:
    """Verify _pool_link_type_matches requires .link_type sidecar unless expected_link_type is None."""
    # Arrange
    orphan_pool = tmp_path / "review_pool_v1.parquet"
    orphan_pool.write_bytes(b"")

    # Act & Assert
    assert pred_mod._pool_link_type_matches(orphan_pool, "dedupe_only") is False
    assert pred_mod._pool_link_type_matches(orphan_pool, None) is True
    pred_mod._write_pool_link_type(orphan_pool, "link_dedupe")
    assert pred_mod._pool_link_type_matches(orphan_pool, "link_and_dedupe") is True
    assert pred_mod._pool_link_type_matches(orphan_pool, "link_only") is False


def test_run_predict_job_multi_source_stored_dedupe_mismatch(tmp_path: Path) -> None:
    """Verify 2-source link_only project with stored dedupe_only/dedupe model versions runs fresh pool, full, and rescore pool."""
    # Arrange
    with ProjectStore(tmp_path / "proj_lt_multi") as st:
        st.initialize_layout("MultiMismatch")
        con = st.get_duckdb_connection()
        con.execute("CREATE TABLE norm_a (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_a VALUES (1,'Smith'); CREATE TABLE norm_b (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_b VALUES (10,'Smith')")
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        st.write_config({"link_mode": "link_only", "sources": [{"name": "a"}, {"name": "b"}], "blocking": rl, "comparisons": [cmp]})
        mvc_v1 = {"link_type": "dedupe_only", "probability_two_random_records_match": 0.05, "blocking_rules_to_generate_predictions": rl, "comparisons": [cmp]}
        mvc_v2 = {"link_type": "dedupe", "probability_two_random_records_match": 0.05, "blocking_rules_to_generate_predictions": rl, "comparisons": [cmp]}
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="jf_m", kind="score_full", status="running"),
                    Job(id="jp_m1", kind="score_pool", status="running"),
                    Job(id="jp_m2", kind="score_pool", status="running"),
                    ModelVersion(version="v1", kind="em", applied=False, threshold_weight=-5.0, settings_json=mvc_v1),
                    ModelVersion(version="v2", parent_version="v1", kind="labels", applied=True, threshold_weight=-5.0, settings_json=mvc_v2),
                ]
            )
            s.commit()

        # Act
        pred_mod.run_predict_job(JobContext("jp_m1", "score_pool", {"mode": "pool", "model_version": "v1", "num_chunks": 1, "threshold": -5.0, "pool_size": 50}, st, threading.Event()))
        pred_mod.run_predict_job(JobContext("jf_m", "score_full", {"mode": "full", "model_version": "v1", "num_chunks": 1, "threshold": -5.0}, st, threading.Event()))
        pred_mod.run_predict_job(JobContext("jp_m2", "score_pool", {"mode": "pool", "model_version": "v2", "pool_size": 50}, st, threading.Event()))

        # Assert
        assert con.execute("SELECT COUNT(*), COUNT(*) FILTER (WHERE source_dataset_l != source_dataset_r) FROM scored_pairs").fetchone() == (1, 1)
        bhash_m = pred_mod.compute_blocking_hash(con, {"a": "norm_a", "b": "norm_b"}, rl)
        assert pq.read_metadata(st.project_dir / "pairs" / bhash_m / "pool" / "review_pool_v2.parquet").num_rows == 1


def test_run_predict_job_single_table_stored_link_only_clamps_to_dedupe(tmp_path: Path) -> None:
    """Verify dedupe_only project with 2 DB sources clamps stored link_only model versions to dedupe_only across pool and full jobs."""
    # Arrange
    with ProjectStore(tmp_path / "proj_lt_single") as st:
        st.initialize_layout("SingleMismatch")
        con = st.get_duckdb_connection()
        con.execute("CREATE TABLE norm_a (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_a VALUES (1,'Smith'),(2,'Smith'); CREATE TABLE norm_b (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_b VALUES (10,'Smith')")
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        st.write_config({"link_mode": "dedupe_only", "sources": [{"name": "a"}, {"name": "b"}], "blocking": rl, "comparisons": [cmp]})
        mvc_lo = {"link_type": "link_only", "probability_two_random_records_match": 0.05, "blocking_rules_to_generate_predictions": rl, "comparisons": [cmp]}
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="jf_s", kind="score_full", status="running"),
                    Job(id="jp_s1", kind="score_pool", status="running"),
                    Job(id="jp_s2", kind="score_pool", status="running"),
                    ModelVersion(version="v1", kind="em", applied=False, threshold_weight=-5.0, settings_json=mvc_lo),
                    ModelVersion(version="v2", parent_version="v1", kind="labels", applied=True, threshold_weight=-5.0, settings_json=mvc_lo),
                ]
            )
            s.commit()

        # Act
        pred_mod.run_predict_job(JobContext("jp_s1", "score_pool", {"mode": "pool", "model_version": "v1", "num_chunks": 1, "threshold": -5.0, "pool_size": 50}, st, threading.Event()))
        pred_mod.run_predict_job(JobContext("jf_s", "score_full", {"mode": "full", "model_version": "v1", "num_chunks": 1, "threshold": -5.0}, st, threading.Event()))
        pred_mod.run_predict_job(JobContext("jp_s2", "score_pool", {"mode": "pool", "model_version": "v2", "pool_size": 50}, st, threading.Event()))

        # Assert
        assert con.execute("SELECT COUNT(*) FROM scored_pairs").fetchone() == (1,)
        bhash_s = pred_mod.compute_blocking_hash(con, {"a": "norm_a"}, rl)
        assert pq.read_metadata(st.project_dir / "pairs" / bhash_s / "pool" / "review_pool_v2.parquet").num_rows == 1


def test_run_predict_job_distinct_uppercase_per_source_uid_cols(tmp_path: Path) -> None:
    """Verify full and pool predict jobs succeed when sources define distinct uppercase unique_id_col names."""
    # Arrange
    with ProjectStore(tmp_path / "proj_upper_uid") as st:
        st.initialize_layout("UpperUid")
        con = st.get_duckdb_connection()
        con.execute("CREATE TABLE norm_a (A_ID BIGINT, surname VARCHAR); INSERT INTO norm_a VALUES (1,'Smith'); CREATE TABLE norm_b (B_PK VARCHAR, surname VARCHAR); INSERT INTO norm_b VALUES ('b10','Smith'),('b11','Jones')")
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        st.write_config({"link_mode": "link_only", "sources": [{"name": "a", "unique_id_col": "A_ID"}, {"name": "b", "unique_id_col": "B_PK"}], "blocking": rl, "comparisons": [cmp]})
        mvc = {"link_type": "link_only", "probability_two_random_records_match": 0.05, "blocking_rules_to_generate_predictions": rl, "comparisons": [cmp]}
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="jf_u", kind="score_full", status="running"),
                    Job(id="jp_u", kind="score_pool", status="running"),
                    ModelVersion(version="v1", kind="em", applied=False, threshold_weight=-5.0, settings_json=mvc),
                    ModelVersion(version="v2", parent_version="v1", kind="labels", applied=True, threshold_weight=-5.0, settings_json=mvc),
                ]
            )
            s.commit()

        # Act
        pred_mod.run_predict_job(JobContext("jf_u", "score_full", {"mode": "full", "model_version": "v1", "num_chunks": 1, "threshold": -5.0}, st, threading.Event()))
        pred_mod.run_predict_job(JobContext("jp_u", "score_pool", {"mode": "pool", "model_version": "v2", "pool_size": 50}, st, threading.Event()))

        # Assert
        bhash = pred_mod.compute_blocking_hash(con, {"a": "norm_a", "b": "norm_b"}, rl)
        assert con.execute("SELECT COUNT(*), COUNT(*) FILTER (WHERE source_dataset_l != source_dataset_r) FROM scored_pairs").fetchone() == (1, 1)
        p1 = st.project_dir / "pairs" / bhash / "pool" / "review_pool_v1.parquet"
        p2 = st.project_dir / "pairs" / bhash / "pool" / "review_pool_v2.parquet"
        assert p1.is_file()
        assert pq.read_metadata(p1).num_rows == 1
        assert p2.is_file()
        assert pq.read_metadata(p2).num_rows == 1
        assert "pair_id" in pq.read_metadata(p2).schema.names


def test_run_predict_job_cleans_splink_tables_and_closes_cursor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify run_predict_job drops Splink created tables and closes cursor on success and failure."""
    # Arrange
    with ProjectStore(tmp_path / "proj_cln") as st:
        st.initialize_layout("CleanPred")
        con = st.get_duckdb_connection()
        con.execute("CREATE TABLE norm_c (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_c VALUES (1,'S'),(2,'S')")
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        st.write_config({"blocking": rl, "comparisons": [cmp]})
        mvc = {"link_type": "dedupe_only", "blocking_rules_to_generate_predictions": rl, "comparisons": [cmp]}
        with st.get_sqlite_session() as s:
            s.add_all([Job(id="jc1", kind="score_full", status="running"), Job(id="jc2", kind="score_full", status="running"), ModelVersion(version="v1", kind="em", applied=True, threshold_weight=-15.0, settings_json=mvc)])
            s.commit()

        cursors: list[Any] = []
        orig_get_cursor = st.get_duckdb_cursor

        def _track() -> Any:
            cur = orig_get_cursor()
            cursors.append(cur)
            return cur

        monkeypatch.setattr(st, "get_duckdb_cursor", _track)

        # Act
        pred_mod.run_predict_job(JobContext("jc1", "score_full", {"mode": "full", "model_version": "v1", "num_chunks": 1}, st, threading.Event()))

        # Assert
        assert len(cursors) > 0
        for cur in cursors:
            with pytest.raises(duckdb.ConnectionException):
                cur.execute("SELECT 1")
        assert con.execute("SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__%'").fetchall() == []

        prev_cnt = len(cursors)
        monkeypatch.setattr(pred_mod, "score_pairs_chunked", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("score fail")))
        with pytest.raises(RuntimeError, match="score fail"):
            pred_mod.run_predict_job(JobContext("jc2", "score_full", {"mode": "full", "model_version": "v1", "num_chunks": 1}, st, threading.Event()))
        assert len(cursors) > prev_cnt
        for cur in cursors[prev_cnt:]:
            with pytest.raises(duckdb.ConnectionException):
                cur.execute("SELECT 1")
        assert con.execute("SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__%'").fetchall() == []


def test_multi_source_predict_cancel_drops_temp_views(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify cancelling a multi-source run_predict_job drops widened _fuse_wide_v_* temp views via raw cursor."""
    # Arrange
    with ProjectStore(tmp_path / "proj_ms_can") as st:
        st.initialize_layout("MultiCancelClean")
        con = st.get_duckdb_connection()
        con.execute("CREATE TABLE norm_a (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_a VALUES (1, 'Smith'); CREATE TABLE norm_b (unique_id BIGINT, surname VARCHAR, extra VARCHAR); INSERT INTO norm_b VALUES (2, 'Smith', 'x')")
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        st.write_config({"link_mode": "link_only", "sources": [{"name": "a"}, {"name": "b"}], "blocking": rl, "comparisons": [cmp]})
        mvc = {"link_type": "link_only", "blocking_rules_to_generate_predictions": rl, "comparisons": [cmp]}
        with st.get_sqlite_session() as s:
            s.add_all([Job(id="j_ms_can", kind="score_full", status="running"), ModelVersion(version="v1", kind="em", applied=True, threshold_weight=-15.0, settings_json=mvc)])
            s.commit()

        cancel_flag = threading.Event()
        ctx = JobContext("j_ms_can", "score_full", {"mode": "full", "model_version": "v1", "num_chunks": 1}, st, cancel_flag)
        cursors: list[CancellableCursor] = []
        mid_views: list[str] = []
        leaked_views: list[str] = []
        orig_get_cursor = ctx.get_duckdb_cursor

        def _track_cursor() -> Any:
            cur = orig_get_cursor()
            orig_close = cur.close

            def _check_then_close() -> None:
                leaked_views.extend(r[0] for r in cur._raw.execute("SELECT table_name FROM information_schema.tables WHERE table_name LIKE '_fuse_wide_v_%'").fetchall())
                orig_close()

            monkeypatch.setattr(cur, "close", _check_then_close)
            cursors.append(cur)
            return cur

        def _cancel_in_block(*_a: Any, **_kw: Any) -> list[Path]:
            mid_views.extend(r[0] for r in cursors[0]._raw.execute("SELECT table_name FROM information_schema.tables WHERE table_name LIKE '_fuse_wide_v_%'").fetchall())
            cancel_flag.set()
            raise JobCancelledException("cancelled during multi-source block")

        monkeypatch.setattr(ctx, "get_duckdb_cursor", _track_cursor)
        monkeypatch.setattr(pred_mod, "block_pairs_chunked", _cancel_in_block)

        # Act & Assert
        with pytest.raises(JobCancelledException, match="cancelled during multi-source block"):
            pred_mod.run_predict_job(ctx)

        assert len(cursors) == 1
        assert len(mid_views) == 2
        assert leaked_views == []
        assert con.execute("SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__%' OR table_name LIKE '_fuse_wide_v_%'").fetchall() == []
        with pytest.raises(duckdb.ConnectionException):
            cursors[0]._raw.execute("SELECT 1")


def test_run_predict_job_propagates_pool_stage_cancellation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify mode='full' re-raises pool-stage JobCancelledException and InterruptException instead of completing at 100%."""
    # Arrange
    with ProjectStore(tmp_path / "proj_pool_cancel") as st:
        st.initialize_layout("PoolCancel")
        con = st.get_duckdb_connection()
        con.execute("CREATE TABLE norm_c (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_c VALUES (1,'Smith'),(2,'Smith')")
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        st.write_config({"blocking": rl, "comparisons": [cmp]})
        mvc = {"link_type": "dedupe_only", "blocking_rules_to_generate_predictions": rl, "comparisons": [cmp]}
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="j_can1", kind="score_full", status="running"),
                    Job(id="j_can2", kind="score_full", status="running"),
                    Job(id="j_nonfatal", kind="score_full", status="running"),
                    ModelVersion(version="v1", kind="em", applied=True, threshold_weight=-15.0, settings_json=mvc),
                ]
            )
            s.commit()

        ev1 = threading.Event()
        orig_score = pred_mod.score_pairs_chunked

        def _score_then_cancel(*args: Any, **kwargs: Any) -> list[Path]:
            res = orig_score(*args, **kwargs)
            ev1.set()
            return res

        monkeypatch.setattr(pred_mod, "score_pairs_chunked", _score_then_cancel)
        ctx1 = JobContext("j_can1", "score_full", {"mode": "full", "model_version": "v1", "num_chunks": 1, "threshold": -15.0}, st, ev1)

        # Act & Assert
        with pytest.raises(JobCancelledException):
            pred_mod.run_predict_job(ctx1)
        assert ctx1._last_progress < 1.0

        monkeypatch.setattr(pred_mod, "score_pairs_chunked", orig_score)
        monkeypatch.setattr(pred_mod, "generate_review_pool", lambda *_a, **_kw: (_ for _ in ()).throw(duckdb.InterruptException("interrupted")))
        with pytest.raises(duckdb.InterruptException, match="interrupted"):
            pred_mod.run_predict_job(JobContext("j_can2", "score_full", {"mode": "full", "model_version": "v1", "num_chunks": 1, "threshold": -15.0}, st, threading.Event()))

        monkeypatch.setattr(pred_mod, "generate_review_pool", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("non-fatal pool failure")))
        ctx_ok = JobContext("j_nonfatal", "score_full", {"mode": "full", "model_version": "v1", "num_chunks": 1, "threshold": -15.0}, st, threading.Event())
        pred_mod.run_predict_job(ctx_ok)
        assert ctx_ok._last_progress == 1.0


def test_run_predict_job_auto_chunks_and_stale_chunk_prune(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify stale blocked/scored chunk pruning on shrinkage and num_chunks=None governor/fallback auto-sizing."""
    # Arrange
    with ProjectStore(tmp_path / "proj_auto_prune") as st:
        st.initialize_layout("AutoPrune")
        con = st.get_duckdb_connection()
        con.execute("CREATE TABLE norm_c (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_c VALUES (1, 'Smith'), (2, 'Smith'), (3, 'Jones');")
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        st.write_config({"blocking": rl, "comparisons": [cmp]})
        mvc = {"link_type": "dedupe_only", "blocking_rules_to_generate_predictions": rl, "comparisons": [cmp]}
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="j_c2", kind="score_full", status="running"),
                    Job(id="j_c1", kind="score_full", status="running"),
                    Job(id="j_auto1", kind="score_full", status="running"),
                    Job(id="j_auto2", kind="score_full", status="running"),
                    ModelVersion(version="v1", kind="em", applied=True, threshold_weight=-15.0, settings_json=mvc),
                ]
            )
            s.commit()

        bhash = pred_mod.compute_blocking_hash(con, {"norm_c": "norm_c"}, rl)
        bdir = pred_mod.get_blocking_cache_dir(st.project_dir, bhash)
        sdir = pred_mod.get_scored_cache_dir(st.project_dir, bhash, "v1")

        # Act & Assert: shrink num_chunks=2 -> 1 prunes slice 2
        pred_mod.run_predict_job(JobContext("j_c2", "score_full", {"mode": "full", "model_version": "v1", "num_chunks": 2, "threshold": -15.0}, st, threading.Event()))
        assert (bdir / "blocked_slice_2_part_1.parquet").is_file()
        assert (sdir / "scored_slice_2_part_1.parquet").is_file()

        pred_mod.run_predict_job(JobContext("j_c1", "score_full", {"mode": "full", "model_version": "v1", "num_chunks": 1, "threshold": -15.0}, st, threading.Event()))
        assert sorted(p.name for p in bdir.glob("*.parquet")) == ["blocked_slice_1_part_1.parquet"]
        assert sorted(p.name for p in sdir.glob("*.parquet")) == ["scored_slice_1_part_1.parquet"]

        seen_chunks: list[int] = []
        orig_block = pred_mod.block_pairs_chunked

        def _spy_block(*args: Any, **kwargs: Any) -> list[Path]:
            seen_chunks.append(int(kwargs["num_chunks"]))
            kwargs["num_chunks"] = 1
            return orig_block(*args, **kwargs)

        monkeypatch.setattr(pred_mod, "block_pairs_chunked", _spy_block)
        monkeypatch.setattr(
            pred_mod, "estimate_predict_resources", lambda **_kw: pred_mod.PredictResourceEstimate(estimated_pairs=10_000_000, projected_disk_bytes=800_000_000, estimated_duration_s=1.0, disk_available_bytes=50 * 1024**3, allowed=True)
        )
        monkeypatch.setattr(st.governor, "calculate_duckdb_memory_limit", lambda: 512 * 1024**2)
        pred_mod.run_predict_job(JobContext("j_auto1", "score_full", {"mode": "full", "model_version": "v1", "num_chunks": None, "threshold": -15.0}, st, threading.Event()))
        assert seen_chunks == [3]

        monkeypatch.setattr(st.governor, "calculate_duckdb_memory_limit", lambda: (_ for _ in ()).throw(RuntimeError("probe fail")))
        monkeypatch.setattr(
            pred_mod, "estimate_predict_resources", lambda **_kw: pred_mod.PredictResourceEstimate(estimated_pairs=200_000_000, projected_disk_bytes=1_000_000, estimated_duration_s=1.0, disk_available_bytes=50 * 1024**3, allowed=True)
        )
        pred_mod.run_predict_job(JobContext("j_auto2", "score_full", {"mode": "full", "model_version": "v1", "threshold": -15.0}, st, threading.Event()))
        assert seen_chunks == [3, 48]

        monkeypatch.setattr(st.governor, "calculate_duckdb_memory_limit", lambda: 256 * 1024**2)
        monkeypatch.setattr(
            pred_mod, "estimate_predict_resources", lambda **_kw: pred_mod.PredictResourceEstimate(estimated_pairs=1_000_000_000, projected_disk_bytes=1_000_000, estimated_duration_s=1.0, disk_available_bytes=50 * 1024**3, allowed=True)
        )
        with st.get_sqlite_session() as s:
            s.add_all([Job(id="j_auto_cap", kind="score_full", status="running"), Job(id="j_explicit", kind="score_full", status="running")])
            s.commit()
        pred_mod.run_predict_job(JobContext("j_auto_cap", "score_full", {"mode": "full", "model_version": "v1", "threshold": -15.0}, st, threading.Event()))
        pred_mod.run_predict_job(JobContext("j_explicit", "score_full", {"mode": "full", "model_version": "v1", "num_chunks": 20, "threshold": -15.0}, st, threading.Event()))
        assert seen_chunks == [3, 48, pred_mod.MAX_AUTO_BLOCK_SLICES, 20]


def test_run_predict_job_progress_monotonic_across_slices_and_chunks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify run_predict_job reports smooth, monotonic progress in [0, 1] across multi-slice blocking, scoring, cached resume, and pool finalization."""
    with ProjectStore(tmp_path / "proj_prog") as st:
        st.initialize_layout("ProgPred")
        con = st.get_duckdb_connection()
        con.execute("CREATE TABLE norm_c AS SELECT i::BIGINT AS unique_id, 'S' || (i % 10)::VARCHAR AS surname FROM range(1, 61) t(i);")
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        st.write_config({"blocking": rl, "comparisons": [cmp]})
        mvc = {"link_type": "dedupe_only", "blocking_rules_to_generate_predictions": rl, "comparisons": [cmp]}
        with st.get_sqlite_session() as s:
            s.add_all([Job(id="j_prog", kind="score_full", status="running"), ModelVersion(version="v1", kind="em", applied=True, threshold_weight=-15.0, settings_json=mvc)])
            s.commit()

        events: list[tuple[int, int, float]] = []
        ctx = JobContext("j_prog", "score_full", {"mode": "full", "model_version": "v1", "num_chunks": 6, "threshold": -15.0}, st, threading.Event())
        orig_report = ctx.report_progress

        def _capture(units_done: int, units_total: int, eta_s: int | None = None, rows_out: int | None = None, *, commit_db: bool = False) -> None:
            events.append((units_done, units_total, units_done / max(units_total, 1)))
            orig_report(units_done, units_total, eta_s=eta_s, rows_out=rows_out, commit_db=commit_db)

        monkeypatch.setattr(ctx, "report_progress", _capture)
        pred_mod.run_predict_job(ctx)

        pcts = [p for _, _, p in events]
        assert pcts[0] == 0.0
        assert pcts[-1] == 1.0
        assert all(0.0 <= p <= 1.0 for p in pcts)
        assert all(pcts[i] <= pcts[i + 1] for i in range(len(pcts) - 1))
        blocking_pcts = [p for p in pcts if 0.1 < p <= 0.5]
        scoring_pcts = [p for p in pcts if 0.5 < p <= 0.9]
        assert len(set(blocking_pcts)) == 6
        assert len(set(scoring_pcts)) == 6
        assert any(0.9 < p < 1.0 for p in pcts)

        # Resume over cached slices/chunks also advances monotonically without stalling
        events.clear()
        ctx._last_progress = 0.0
        pred_mod.run_predict_job(ctx)
        cached_pcts = [p for _, _, p in events]
        assert cached_pcts[0] == 0.0
        assert cached_pcts[-1] == 1.0
        assert all(cached_pcts[i] <= cached_pcts[i + 1] for i in range(len(cached_pcts) - 1))
        assert len({p for p in cached_pcts if 0.1 < p <= 0.5}) == 6
        assert len({p for p in cached_pcts if 0.5 < p <= 0.9}) == 6


def test_training_job_em_decouples_u_max_pairs_while_u_uses_max_pairs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify kind='em' max_pairs does not throttle estimate_u_using_random_sampling (5M default), while kind='u' uses max_pairs."""
    # Arrange
    with ProjectStore(tmp_path / "proj_em_u") as st_tr:
        st_tr.initialize_layout("EmUDecouple")
        con_tr = st_tr.get_duckdb_connection()
        con_tr.execute("CREATE TABLE norm_c (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_c VALUES (1,'Smith'),(2,'Smith'),(3,'Jones'),(4,'Brown')")
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        st_tr.write_config({"blocking": rl, "comparisons": [cmp]})
        with st_tr.get_sqlite_session() as s:
            s.add_all([Job(id="j_em_mp", kind="train_em", status="running"), Job(id="j_u_mp", kind="train_u", status="running")])
            s.commit()

        u_calls: list[dict[str, Any]] = []
        em_calls: list[dict[str, Any]] = []
        orig_u = tr_mod.estimate_u_using_random_sampling
        orig_em = tr_mod.estimate_parameters_using_expectation_maximisation

        def _spy_u(*a: Any, **kw: Any) -> Any:
            u_calls.append(kw)
            return orig_u(*a, **kw)

        def _spy_em(*a: Any, **kw: Any) -> Any:
            em_calls.append(kw)
            return orig_em(*a, **kw)

        monkeypatch.setattr(tr_mod, "estimate_u_using_random_sampling", _spy_u)
        monkeypatch.setattr(tr_mod, "estimate_parameters_using_expectation_maximisation", _spy_em)

        # Act
        tr_mod.run_training_job(JobContext("j_em_mp", "train_em", {"kind": "em", "max_pairs": 12_345, "seed": 77}, st_tr, threading.Event()))
        tr_mod.run_training_job(JobContext("j_u_mp", "train_u", {"kind": "u", "max_pairs": 12_345, "seed": 77}, st_tr, threading.Event()))

        # Assert
        assert u_calls[0]["max_pairs"] == 5_000_000
        assert em_calls[0]["max_pairs"] == 12_345
        assert u_calls[1]["max_pairs"] == 12_345
