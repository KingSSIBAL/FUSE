"""Unit tests for predict runner: full/pool job execution, multi-source link modes, cleanup, cancellation, and guards."""

from __future__ import annotations

import shutil
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import duckdb
import pyarrow.parquet as pq
import pytest
from sqlalchemy import select

import fused_engine.predict as pred_mod
import fused_engine.training as tr_mod
from fused_engine import sqlutil as su
from fused_engine.api.routers.predict import get_predict_status, preview_scored_pairs
from fused_engine.jobs.context import JobCancelledException, JobContext
from fused_engine.splink_layer import predict as splink_predict_mod
from fused_engine.splink_layer import tf as splink_tf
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
        con.execute(
            "CREATE TABLE norm_c (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_c VALUES (1,'S'),(2,'S'),(3,'J')"
        )
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        st.write_config({"blocking": rl, "comparisons": [cmp]})
        mvc = {"link_type": "dedupe_only", "blocking_rules_to_generate_predictions": rl, "comparisons": [cmp]}
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="jf", kind="score_full", status="running"),
                    Job(id="jp", kind="score_pool", status="running"),
                    ModelVersion(version="v1", kind="trained", applied=True, threshold_weight=-15.0, settings_json=mvc),
                ]
            )
            s.commit()

        cancel_flag = threading.Event()
        cancel_flag.set()
        with pytest.raises(JobCancelledException):
            pred_mod.run_predict_job(JobContext("jc", "score_full", {"mode": "full"}, st, cancel_flag))

        # Act
        pred_mod.run_predict_job(
            JobContext(
                "jf",
                "score_full",
                {"mode": "full", "model_version": "v1", "num_chunks": 1, "threshold": -15.0},
                st,
                threading.Event(),
            )
        )

        # Assert
        assert con.execute("SELECT COUNT(*) FROM scored_pairs").fetchone() == (1,)
        assert st.get_table_count("scored_pairs") == 1
        assert st.get_table_counts().get("scored_pairs") == 1
        with st.get_sqlite_session() as s:
            ckpts = s.scalars(select(JobCheckpoint).where(JobCheckpoint.job_id == "jf")).all()
            assert any(c.step == "score_chunk" for c in ckpts)

        pred_mod.run_predict_job(
            JobContext(
                "jp", "score_pool", {"mode": "pool", "model_version": "v1", "pool_size": 100}, st, threading.Event()
            )
        )
        assert list(st.project_dir.glob("pairs/**/pool/*.parquet"))
        status = get_predict_status(store=st)
        assert status.scored_pairs_count == 1
        assert status.model_version == "v1"
        assert status.full_ready is True
        assert preview_scored_pairs("v1", 10, 0, store=st).total == 1


def test_multi_source_link_only_predict_and_zero_row_slice_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify multi-source link_only prediction emits cross-source pairs only and resumes cleanly over 0-row slice checkpoints."""
    # Arrange
    with ProjectStore(tmp_path / "proj_lo") as st:
        st.initialize_layout("LinkOnly")
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE norm_a (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_a VALUES (1,'Smith'); CREATE TABLE norm_b (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_b VALUES (10,'Smith'),(11,'Smith')"
        )
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        st.write_config(
            {"link_mode": "link_only", "sources": [{"name": "a"}, {"name": "b"}], "blocking": rl, "comparisons": [cmp]}
        )
        mvc = {"link_type": "link_only", "blocking_rules_to_generate_predictions": rl, "comparisons": [cmp]}
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="j_lo", kind="score_full", status="running"),
                    ModelVersion(version="v1", kind="trained", applied=True, threshold_weight=-15.0, settings_json=mvc),
                ]
            )
            s.commit()

        params = {"mode": "full", "model_version": "v1", "num_chunks": 2, "threshold": -15.0}

        # Act
        pred_mod.run_predict_job(JobContext("j_lo", "score_full", params, st, threading.Event()))

        # Assert
        assert con.execute(
            "SELECT COUNT(*), COUNT(*) FILTER (WHERE source_dataset_l = source_dataset_r) FROM scored_pairs"
        ).fetchone() == (2, 0)
        with st.get_sqlite_session() as s:
            ckpts = s.scalars(
                select(JobCheckpoint).where(JobCheckpoint.job_id == "j_lo", JobCheckpoint.step == "block_slice")
            ).all()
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
        con.execute(
            "CREATE TABLE norm_c (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_c VALUES (1, 'Smith'), (2, 'Smith'), (3, 'Jones');"
        )
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        st.write_config({"blocking": rl, "comparisons": [cmp]})
        mvc = {"link_type": "dedupe_only", "blocking_rules_to_generate_predictions": rl, "comparisons": [cmp]}
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="j_mem", kind="score_full", status="running"),
                    ModelVersion(version="v1", kind="trained", applied=True, threshold_weight=-15.0, settings_json=mvc),
                ]
            )
            s.commit()

        repo_pairs = Path("pairs")
        repo_pairs_existed = repo_pairs.exists()
        ctx = JobContext(
            "j_mem",
            "score_full",
            {"mode": "full", "model_version": "v1", "num_chunks": 1, "threshold": -15.0},
            st,
            threading.Event(),
        )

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
        con.execute(
            "CREATE TABLE norm_c (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_c VALUES (1, 'Smith'), (2, 'Smith'), (3, 'Jones');"
        )
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        st.write_config({"blocking": rl, "comparisons": [cmp]})
        mvc = {
            "link_type": "dedupe_only",
            "probability_two_random_records_match": 0.5,
            "blocking_rules_to_generate_predictions": rl,
            "comparisons": [cmp],
        }
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="j_mem_pool", kind="score_pool", status="running"),
                    ModelVersion(version="v1", kind="trained", applied=True, threshold_weight=0.0, settings_json=mvc),
                ]
            )
            s.commit()

        # Act
        pred_mod.run_predict_job(
            JobContext(
                "j_mem_pool",
                "score_pool",
                {"mode": "pool", "model_version": "v1", "num_chunks": 1, "pool_size": 10},
                st,
                threading.Event(),
            )
        )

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
    """Verify _pool_link_type_matches reads Parquet schema metadata (zero .link_type sidecars) unless expected_link_type is None."""
    import pyarrow as pa

    # Arrange
    orphan_pool = tmp_path / "review_pool_v1.parquet"
    pq.write_table(pa.table({"unique_id_l": [1], "unique_id_r": [2], "match_weight": [0.0]}), orphan_pool)

    # Act & Assert
    assert pred_mod._pool_link_type_matches(orphan_pool, "dedupe_only") is False
    assert pred_mod._pool_link_type_matches(orphan_pool, None) is True
    pred_mod._write_pool_link_type(orphan_pool, "link_dedupe")
    assert not orphan_pool.with_suffix(".link_type").exists()
    assert pred_mod._pool_link_type_matches(orphan_pool, "link_and_dedupe") is True
    assert pred_mod._pool_link_type_matches(orphan_pool, "link_only") is False


def test_run_predict_job_multi_source_stored_dedupe_mismatch(tmp_path: Path) -> None:
    """Verify 2-source link_only project with stored dedupe_only/dedupe model versions runs fresh pool, full, and rescore pool."""
    # Arrange
    with ProjectStore(tmp_path / "proj_lt_multi") as st:
        st.initialize_layout("MultiMismatch")
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE norm_a (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_a VALUES (1,'Smith'); CREATE TABLE norm_b (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_b VALUES (10,'Smith')"
        )
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        st.write_config(
            {"link_mode": "link_only", "sources": [{"name": "a"}, {"name": "b"}], "blocking": rl, "comparisons": [cmp]}
        )
        mvc_v1 = {
            "link_type": "dedupe_only",
            "probability_two_random_records_match": 0.05,
            "blocking_rules_to_generate_predictions": rl,
            "comparisons": [cmp],
        }
        mvc_v2 = {
            "link_type": "dedupe",
            "probability_two_random_records_match": 0.05,
            "blocking_rules_to_generate_predictions": rl,
            "comparisons": [cmp],
        }
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="jf_m", kind="score_full", status="running"),
                    Job(id="jp_m1", kind="score_pool", status="running"),
                    Job(id="jp_m2", kind="score_pool", status="running"),
                    ModelVersion(version="v1", kind="em", applied=False, threshold_weight=-5.0, settings_json=mvc_v1),
                    ModelVersion(
                        version="v2",
                        parent_version="v1",
                        kind="labels",
                        applied=True,
                        threshold_weight=-5.0,
                        settings_json=mvc_v2,
                    ),
                ]
            )
            s.commit()

        # Act
        pred_mod.run_predict_job(
            JobContext(
                "jp_m1",
                "score_pool",
                {"mode": "pool", "model_version": "v1", "num_chunks": 1, "threshold": -5.0, "pool_size": 50},
                st,
                threading.Event(),
            )
        )
        pred_mod.run_predict_job(
            JobContext(
                "jf_m",
                "score_full",
                {"mode": "full", "model_version": "v1", "num_chunks": 1, "threshold": -5.0},
                st,
                threading.Event(),
            )
        )
        pred_mod.run_predict_job(
            JobContext(
                "jp_m2", "score_pool", {"mode": "pool", "model_version": "v2", "pool_size": 50}, st, threading.Event()
            )
        )

        # Assert
        assert con.execute(
            "SELECT COUNT(*), COUNT(*) FILTER (WHERE source_dataset_l != source_dataset_r) FROM scored_pairs"
        ).fetchone() == (1, 1)
        bhash_m = pred_mod.compute_blocking_hash(con, {"a": "norm_a", "b": "norm_b"}, rl)
        assert pq.read_metadata(st.project_dir / "pairs" / bhash_m / "pool" / "review_pool_v2.parquet").num_rows == 1


def test_run_predict_job_single_table_stored_link_only_clamps_to_dedupe(tmp_path: Path) -> None:
    """Verify dedupe_only project with 2 DB sources clamps stored link_only model versions to dedupe_only across pool and full jobs."""
    # Arrange
    with ProjectStore(tmp_path / "proj_lt_single") as st:
        st.initialize_layout("SingleMismatch")
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE norm_a (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_a VALUES (1,'Smith'),(2,'Smith'); CREATE TABLE norm_b (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_b VALUES (10,'Smith')"
        )
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        st.write_config(
            {
                "link_mode": "dedupe_only",
                "sources": [{"name": "a"}, {"name": "b"}],
                "blocking": rl,
                "comparisons": [cmp],
            }
        )
        mvc_lo = {
            "link_type": "link_only",
            "probability_two_random_records_match": 0.05,
            "blocking_rules_to_generate_predictions": rl,
            "comparisons": [cmp],
        }
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="jf_s", kind="score_full", status="running"),
                    Job(id="jp_s1", kind="score_pool", status="running"),
                    Job(id="jp_s2", kind="score_pool", status="running"),
                    ModelVersion(version="v1", kind="em", applied=False, threshold_weight=-5.0, settings_json=mvc_lo),
                    ModelVersion(
                        version="v2",
                        parent_version="v1",
                        kind="labels",
                        applied=True,
                        threshold_weight=-5.0,
                        settings_json=mvc_lo,
                    ),
                ]
            )
            s.commit()

        # Act
        pred_mod.run_predict_job(
            JobContext(
                "jp_s1",
                "score_pool",
                {"mode": "pool", "model_version": "v1", "num_chunks": 1, "threshold": -5.0, "pool_size": 50},
                st,
                threading.Event(),
            )
        )
        pred_mod.run_predict_job(
            JobContext(
                "jf_s",
                "score_full",
                {"mode": "full", "model_version": "v1", "num_chunks": 1, "threshold": -5.0},
                st,
                threading.Event(),
            )
        )
        pred_mod.run_predict_job(
            JobContext(
                "jp_s2", "score_pool", {"mode": "pool", "model_version": "v2", "pool_size": 50}, st, threading.Event()
            )
        )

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
        con.execute(
            "CREATE TABLE norm_a (A_ID BIGINT, surname VARCHAR); INSERT INTO norm_a VALUES (1,'Smith'); CREATE TABLE norm_b (B_PK VARCHAR, surname VARCHAR); INSERT INTO norm_b VALUES ('b10','Smith'),('b11','Jones')"
        )
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        st.write_config(
            {
                "link_mode": "link_only",
                "sources": [{"name": "a", "unique_id_col": "A_ID"}, {"name": "b", "unique_id_col": "B_PK"}],
                "blocking": rl,
                "comparisons": [cmp],
            }
        )
        mvc = {
            "link_type": "link_only",
            "probability_two_random_records_match": 0.05,
            "blocking_rules_to_generate_predictions": rl,
            "comparisons": [cmp],
        }
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="jf_u", kind="score_full", status="running"),
                    Job(id="jp_u", kind="score_pool", status="running"),
                    ModelVersion(version="v1", kind="em", applied=False, threshold_weight=-5.0, settings_json=mvc),
                    ModelVersion(
                        version="v2",
                        parent_version="v1",
                        kind="labels",
                        applied=True,
                        threshold_weight=-5.0,
                        settings_json=mvc,
                    ),
                ]
            )
            s.commit()

        # Act
        pred_mod.run_predict_job(
            JobContext(
                "jf_u",
                "score_full",
                {"mode": "full", "model_version": "v1", "num_chunks": 1, "threshold": -5.0},
                st,
                threading.Event(),
            )
        )
        pred_mod.run_predict_job(
            JobContext(
                "jp_u", "score_pool", {"mode": "pool", "model_version": "v2", "pool_size": 50}, st, threading.Event()
            )
        )

        # Assert
        bhash = pred_mod.compute_blocking_hash(con, {"a": "norm_a", "b": "norm_b"}, rl)
        assert con.execute(
            "SELECT COUNT(*), COUNT(*) FILTER (WHERE source_dataset_l != source_dataset_r) FROM scored_pairs"
        ).fetchone() == (1, 1)
        p1 = st.project_dir / "pairs" / bhash / "pool" / "review_pool_v1.parquet"
        p2 = st.project_dir / "pairs" / bhash / "pool" / "review_pool_v2.parquet"
        assert p1.is_file()
        assert pq.read_metadata(p1).num_rows == 1
        assert p2.is_file()
        assert pq.read_metadata(p2).num_rows == 1
        assert "pair_id" in pq.read_metadata(p2).schema.names


def test_run_predict_job_cleans_splink_tables_and_closes_cursor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify run_predict_job drops Splink created tables and closes cursor on success and failure."""
    # Arrange
    with ProjectStore(tmp_path / "proj_cln") as st:
        st.initialize_layout("CleanPred")
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE norm_c (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_c VALUES (1,'S'),(2,'S')"
        )
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        st.write_config({"blocking": rl, "comparisons": [cmp]})
        mvc = {"link_type": "dedupe_only", "blocking_rules_to_generate_predictions": rl, "comparisons": [cmp]}
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="jc1", kind="score_full", status="running"),
                    Job(id="jc2", kind="score_full", status="running"),
                    ModelVersion(version="v1", kind="em", applied=True, threshold_weight=-15.0, settings_json=mvc),
                ]
            )
            s.commit()

        cursors: list[Any] = []
        orig_get_cursor = st.get_duckdb_cursor

        def _track() -> Any:
            cur = orig_get_cursor()
            cursors.append(cur)
            return cur

        monkeypatch.setattr(st, "get_duckdb_cursor", _track)

        # Act
        pred_mod.run_predict_job(
            JobContext(
                "jc1", "score_full", {"mode": "full", "model_version": "v1", "num_chunks": 1}, st, threading.Event()
            )
        )

        # Assert
        assert len(cursors) > 0
        for cur in cursors:
            with pytest.raises(duckdb.ConnectionException):
                cur.execute("SELECT 1")
        assert (
            con.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__%'"
            ).fetchall()
            == []
        )

        prev_cnt = len(cursors)
        monkeypatch.setattr(
            pred_mod, "score_pairs_chunked", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("score fail"))
        )
        with pytest.raises(RuntimeError, match="score fail"):
            pred_mod.run_predict_job(
                JobContext(
                    "jc2", "score_full", {"mode": "full", "model_version": "v1", "num_chunks": 1}, st, threading.Event()
                )
            )
        assert len(cursors) > prev_cnt
        for cur in cursors[prev_cnt:]:
            with pytest.raises(duckdb.ConnectionException):
                cur.execute("SELECT 1")
        assert (
            con.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__%'"
            ).fetchall()
            == []
        )


def test_multi_source_predict_cancel_drops_temp_views(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify cancelling a multi-source run_predict_job drops widened _fuse_wide_v_* temp views via raw cursor."""
    # Arrange
    with ProjectStore(tmp_path / "proj_ms_can") as st:
        st.initialize_layout("MultiCancelClean")
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE norm_a (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_a VALUES (1, 'Smith'); CREATE TABLE norm_b (unique_id BIGINT, surname VARCHAR, extra VARCHAR); INSERT INTO norm_b VALUES (2, 'Smith', 'x')"
        )
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        st.write_config(
            {"link_mode": "link_only", "sources": [{"name": "a"}, {"name": "b"}], "blocking": rl, "comparisons": [cmp]}
        )
        mvc = {"link_type": "link_only", "blocking_rules_to_generate_predictions": rl, "comparisons": [cmp]}
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="j_ms_can", kind="score_full", status="running"),
                    ModelVersion(version="v1", kind="em", applied=True, threshold_weight=-15.0, settings_json=mvc),
                ]
            )
            s.commit()

        cancel_flag = threading.Event()
        ctx = JobContext(
            "j_ms_can", "score_full", {"mode": "full", "model_version": "v1", "num_chunks": 1}, st, cancel_flag
        )
        cursors: list[CancellableCursor] = []
        mid_views: list[str] = []
        leaked_views: list[str] = []
        orig_get_cursor = ctx.get_duckdb_cursor

        def _track_cursor() -> Any:
            cur = orig_get_cursor()
            orig_close = cur.close

            def _check_then_close() -> None:
                leaked_views.extend(
                    r[0]
                    for r in cur._raw.execute(
                        "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '_fuse_wide_v_%'"
                    ).fetchall()
                )
                orig_close()

            monkeypatch.setattr(cur, "close", _check_then_close)
            cursors.append(cur)
            return cur

        def _cancel_in_block(*_a: Any, **_kw: Any) -> list[Path]:
            mid_views.extend(
                r[0]
                for r in cursors[0]
                ._raw.execute("SELECT table_name FROM information_schema.tables WHERE table_name LIKE '_fuse_wide_v_%'")
                .fetchall()
            )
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
        assert (
            con.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__%' OR table_name LIKE '_fuse_wide_v_%'"
            ).fetchall()
            == []
        )
        with pytest.raises(duckdb.ConnectionException):
            cursors[0]._raw.execute("SELECT 1")


def test_run_predict_job_propagates_pool_stage_cancellation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify mode='full' re-raises pool-stage JobCancelledException and InterruptException instead of completing at 100%."""
    # Arrange
    with ProjectStore(tmp_path / "proj_pool_cancel") as st:
        st.initialize_layout("PoolCancel")
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE norm_c (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_c VALUES (1,'Smith'),(2,'Smith')"
        )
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
        ctx1 = JobContext(
            "j_can1",
            "score_full",
            {"mode": "full", "model_version": "v1", "num_chunks": 1, "threshold": -15.0},
            st,
            ev1,
        )

        # Act & Assert
        with pytest.raises(JobCancelledException):
            pred_mod.run_predict_job(ctx1)
        assert ctx1._last_progress < 1.0

        monkeypatch.setattr(pred_mod, "score_pairs_chunked", orig_score)
        monkeypatch.setattr(
            pred_mod,
            "generate_review_pool",
            lambda *_a, **_kw: (_ for _ in ()).throw(duckdb.InterruptException("interrupted")),
        )
        with pytest.raises(duckdb.InterruptException, match="interrupted"):
            pred_mod.run_predict_job(
                JobContext(
                    "j_can2",
                    "score_full",
                    {"mode": "full", "model_version": "v1", "num_chunks": 1, "threshold": -15.0},
                    st,
                    threading.Event(),
                )
            )

        monkeypatch.setattr(
            pred_mod,
            "generate_review_pool",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("non-fatal pool failure")),
        )
        ctx_ok = JobContext(
            "j_nonfatal",
            "score_full",
            {"mode": "full", "model_version": "v1", "num_chunks": 1, "threshold": -15.0},
            st,
            threading.Event(),
        )
        pred_mod.run_predict_job(ctx_ok)
        assert ctx_ok._last_progress == 1.0


def test_run_predict_job_auto_chunks_and_stale_chunk_prune(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify stale blocked/scored chunk pruning on shrinkage and num_chunks=None governor/fallback auto-sizing."""
    # Arrange
    with ProjectStore(tmp_path / "proj_auto_prune") as st:
        st.initialize_layout("AutoPrune")
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE norm_c (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_c VALUES (1, 'Smith'), (2, 'Smith'), (3, 'Jones');"
        )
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
        pred_mod.run_predict_job(
            JobContext(
                "j_c2",
                "score_full",
                {"mode": "full", "model_version": "v1", "num_chunks": 2, "threshold": -15.0},
                st,
                threading.Event(),
            )
        )
        assert (bdir / "blocked_slice_2_part_1.parquet").is_file()
        assert (sdir / "scored_slice_2_part_1.parquet").is_file()

        pred_mod.run_predict_job(
            JobContext(
                "j_c1",
                "score_full",
                {"mode": "full", "model_version": "v1", "num_chunks": 1, "threshold": -15.0},
                st,
                threading.Event(),
            )
        )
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
            pred_mod,
            "estimate_predict_resources",
            lambda **_kw: pred_mod.PredictResourceEstimate(
                estimated_pairs=10_000_000,
                projected_disk_bytes=800_000_000,
                estimated_duration_s=1.0,
                disk_available_bytes=50 * 1024**3,
                allowed=True,
            ),
        )
        monkeypatch.setattr(st.governor, "calculate_duckdb_memory_limit", lambda: 512 * 1024**2)
        pred_mod.run_predict_job(
            JobContext(
                "j_auto1",
                "score_full",
                {"mode": "full", "model_version": "v1", "num_chunks": None, "threshold": -15.0},
                st,
                threading.Event(),
            )
        )
        assert seen_chunks == [3]

        monkeypatch.setattr(
            st.governor, "calculate_duckdb_memory_limit", lambda: (_ for _ in ()).throw(RuntimeError("probe fail"))
        )
        monkeypatch.setattr(
            pred_mod,
            "estimate_predict_resources",
            lambda **_kw: pred_mod.PredictResourceEstimate(
                estimated_pairs=200_000_000,
                projected_disk_bytes=1_000_000,
                estimated_duration_s=1.0,
                disk_available_bytes=50 * 1024**3,
                allowed=True,
            ),
        )
        pred_mod.run_predict_job(
            JobContext(
                "j_auto2",
                "score_full",
                {"mode": "full", "model_version": "v1", "threshold": -15.0},
                st,
                threading.Event(),
            )
        )
        assert seen_chunks == [3, 48]

        monkeypatch.setattr(st.governor, "calculate_duckdb_memory_limit", lambda: 256 * 1024**2)
        monkeypatch.setattr(
            pred_mod,
            "estimate_predict_resources",
            lambda **_kw: pred_mod.PredictResourceEstimate(
                estimated_pairs=1_000_000_000,
                projected_disk_bytes=1_000_000,
                estimated_duration_s=1.0,
                disk_available_bytes=50 * 1024**3,
                allowed=True,
            ),
        )
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="j_auto_cap", kind="score_full", status="running"),
                    Job(id="j_explicit", kind="score_full", status="running"),
                ]
            )
            s.commit()
        pred_mod.run_predict_job(
            JobContext(
                "j_auto_cap",
                "score_full",
                {"mode": "full", "model_version": "v1", "threshold": -15.0},
                st,
                threading.Event(),
            )
        )
        pred_mod.run_predict_job(
            JobContext(
                "j_explicit",
                "score_full",
                {"mode": "full", "model_version": "v1", "num_chunks": 20, "threshold": -15.0},
                st,
                threading.Event(),
            )
        )
        assert seen_chunks == [3, 48, pred_mod.MAX_AUTO_BLOCK_SLICES, 20]


def test_run_predict_job_progress_monotonic_across_slices_and_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify run_predict_job reports smooth, monotonic progress in [0, 1] across multi-slice blocking, scoring, cached resume, and pool finalization."""
    with ProjectStore(tmp_path / "proj_prog") as st:
        st.initialize_layout("ProgPred")
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE norm_c AS SELECT i::BIGINT AS unique_id, 'S' || (i % 10)::VARCHAR AS surname FROM range(1, 61) t(i);"
        )
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        st.write_config({"blocking": rl, "comparisons": [cmp]})
        mvc = {"link_type": "dedupe_only", "blocking_rules_to_generate_predictions": rl, "comparisons": [cmp]}
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="j_prog", kind="score_full", status="running"),
                    ModelVersion(version="v1", kind="em", applied=True, threshold_weight=-15.0, settings_json=mvc),
                ]
            )
            s.commit()

        events: list[tuple[int, int, float]] = []
        ctx = JobContext(
            "j_prog",
            "score_full",
            {"mode": "full", "model_version": "v1", "num_chunks": 6, "threshold": -15.0},
            st,
            threading.Event(),
        )
        orig_report = ctx.report_progress

        def _capture(
            units_done: int,
            units_total: int,
            eta_s: int | None = None,
            rows_out: int | None = None,
            *,
            commit_db: bool = False,
        ) -> None:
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


def test_training_job_em_decouples_u_max_pairs_while_u_uses_max_pairs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify kind='em' max_pairs does not throttle estimate_u_using_random_sampling (5M default), while kind='u' uses max_pairs."""
    # Arrange
    with ProjectStore(tmp_path / "proj_em_u") as st_tr:
        st_tr.initialize_layout("EmUDecouple")
        con_tr = st_tr.get_duckdb_connection()
        con_tr.execute(
            "CREATE TABLE norm_c (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_c VALUES (1,'Smith'),(2,'Smith'),(3,'Jones'),(4,'Brown')"
        )
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        st_tr.write_config({"blocking": rl, "comparisons": [cmp]})
        with st_tr.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="j_em_mp", kind="train_em", status="running"),
                    Job(id="j_u_mp", kind="train_u", status="running"),
                ]
            )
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
        tr_mod.run_training_job(
            JobContext("j_em_mp", "train_em", {"kind": "em", "max_pairs": 12_345, "seed": 77}, st_tr, threading.Event())
        )
        tr_mod.run_training_job(
            JobContext("j_u_mp", "train_u", {"kind": "u", "max_pairs": 12_345, "seed": 77}, st_tr, threading.Event())
        )

        # Assert
        assert u_calls[0]["max_pairs"] == 5_000_000
        assert em_calls[0]["max_pairs"] == 12_345
        assert u_calls[1]["max_pairs"] == 12_345


def test_run_predict_job_missing_tables_and_pool_empty_band_fallback(tmp_path: Path) -> None:
    """Verify run_predict_job requires input tables and widens boundary_width when initial pool band is empty."""
    # Arrange
    with ProjectStore(tmp_path / "proj_runner_fb") as st:
        st.initialize_layout("RunnerFb")
        con = st.get_duckdb_connection()
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        mvc = {"link_type": "dedupe_only", "blocking_rules_to_generate_predictions": rl, "comparisons": [cmp]}
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="j_no_tbl", kind="score_full", status="running"),
                    Job(id="j_wide", kind="score_full", status="running"),
                    ModelVersion(version="v1", kind="em", applied=True, threshold_weight=0.0, settings_json=mvc),
                ]
            )
            s.commit()

        # Act & Assert: missing input tables
        st.write_config({"blocking": rl, "comparisons": [cmp]})
        with pytest.raises(ValueError, match="Input tables are required"):
            pred_mod.run_predict_job(
                JobContext("j_no_tbl", "score_full", {"mode": "full", "model_version": "v1"}, st, threading.Event())
            )

        # Act & Assert: threshold=100.0 yields 0 rows in +-6 band -> boundary_width=1e9 fallback captures pair
        con.execute(
            "CREATE TABLE norm_c (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_c VALUES (1, 'Smith'), (2, 'Smith')"
        )
        pred_mod.run_predict_job(
            JobContext(
                "j_wide",
                "score_full",
                {"mode": "full", "model_version": "v1", "num_chunks": 1, "threshold": 100.0, "score_floor": -15.0},
                st,
                threading.Event(),
            )
        )
        bhash = pred_mod.compute_blocking_hash(con, {"norm_c": "norm_c"}, rl)
        pfile = st.project_dir / "pairs" / bhash / "pool" / "review_pool_v1.parquet"
        assert pq.read_metadata(pfile).num_rows == 1


def test_sync_model_blocking_hash_and_restore_count_edge_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _sync_model_blocking_hash persistence/skip and _restore_scored_pairs_count fallback paths."""
    # Arrange
    with ProjectStore(tmp_path / "proj_sync_mv") as st:
        st.initialize_layout("SyncMv")
        with st.get_sqlite_session() as s:
            s.add(ModelVersion(version="v1", kind="em", applied=True, blocking_hash="old_hash"))
            s.commit()
        ctx = JobContext("j_sync", "score_full", {}, st, threading.Event())

        # Act & Assert: no-op when mv is None, empty version, or matching bhash
        sess_calls = 0
        orig_sess = st.get_sqlite_session

        def _spy_sess() -> Any:
            nonlocal sess_calls
            sess_calls += 1
            return orig_sess()

        monkeypatch.setattr(st, "get_sqlite_session", _spy_sess)
        pred_mod._sync_model_blocking_hash(ctx, None, "abc")
        pred_mod._sync_model_blocking_hash(ctx, ModelVersion(version="", kind="em"), "abc")
        mv_same = ModelVersion(version="v1", kind="em", blocking_hash="abc")
        pred_mod._sync_model_blocking_hash(ctx, mv_same, "abc")
        assert sess_calls == 0

        # Different hash updates SQLite
        mv_diff = ModelVersion(version="v1", kind="em", blocking_hash="old_hash")
        pred_mod._sync_model_blocking_hash(ctx, mv_diff, "new_hash")
        assert mv_diff.blocking_hash == "new_hash"
        with orig_sess() as s:
            row = s.get(ModelVersion, "v1")
            assert row is not None
            assert row.blocking_hash == "new_hash"

        # _restore_scored_pairs_count falls back to non-numeric subdir when active_model_version has no match
        sdir = st.pairs_dir / "bh1" / "scored" / "custom_tag"
        sdir.mkdir(parents=True)
        import pyarrow as pa

        pq.write_table(
            pa.table({"unique_id_l": [1, 2, 3], "unique_id_r": [4, 5, 6], "match_weight": [1.0, 2.0, 3.0]}),
            sdir / "part.parquet",
        )
        pred_mod._restore_scored_pairs_count(ctx, st.project_dir, "bh1", {"active_model_version": "v99"})
        assert st.get_table_count("scored_pairs") == 3


def test_resolve_num_chunks_tiers_and_pool_fast_path_syncs_model_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _resolve_num_chunks sample_fraction tiers/clamps and pool fast path model hash + progress units."""
    # Arrange
    with ProjectStore(tmp_path / "proj_chunks_tiers") as st:
        st.initialize_layout("ChunkTiers")
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE norm_c (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_c VALUES (1, 'Smith'), (2, 'Smith')"
        )
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        mvc = {"link_type": "dedupe_only", "blocking_rules_to_generate_predictions": rl, "comparisons": [cmp]}
        st.write_config({"blocking": rl, "comparisons": [cmp], "seed": 42})
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="j_f1", kind="score_full", status="running"),
                    Job(id="j_p2", kind="score_pool", status="running"),
                    ModelVersion(version="v1", kind="em", applied=False, threshold_weight=0.0, settings_json=mvc),
                    ModelVersion(
                        version="v2",
                        parent_version="v1",
                        kind="labels",
                        applied=True,
                        threshold_weight=0.0,
                        settings_json=mvc,
                    ),
                ]
            )
            s.commit()
        ctx = JobContext("j_f1", "score_full", {}, st, threading.Event())

        # Act & Assert: sample_fraction tiers at 100_000, 100_001, 1_000_000, 1_000_001
        seen: list[float] = []

        def _spy_est(**kw: Any) -> pred_mod.PredictResourceEstimate:
            seen.append(float(kw["sample_fraction"]))
            return pred_mod.PredictResourceEstimate(0, 0, 0.1, 10**10, True)

        with monkeypatch.context() as mp:
            for fake_rows, expected_frac in ((100_000, 1.0), (100_001, 0.20), (1_000_000, 0.20), (1_000_001, 0.05)):
                mp.setattr(su, "count_table_rows", lambda *_a, r=fake_rows, **_kw: r)
                mp.setattr(pred_mod, "estimate_predict_resources", _spy_est)
                mp.setattr(st.governor, "calculate_duckdb_memory_limit", lambda: 128 * 1024**2)
                assert (
                    pred_mod._resolve_num_chunks(con, ctx, {}, {"c": "norm_c"}, rl, st.project_dir, "dedupe_only") == 1
                )
                assert seen[-1] == expected_frac

            # num_chunks <= 0 clamps to 1; mem=4GB clamps pairs_per_slice to 10M
            mp.setattr(st.governor, "calculate_duckdb_memory_limit", lambda: 4 * 1024**3)
            mp.setattr(
                pred_mod,
                "estimate_predict_resources",
                lambda **_kw: pred_mod.PredictResourceEstimate(15_000_000, 0, 0.1, 10**10, True),
            )
            assert pred_mod._resolve_num_chunks(con, ctx, {}, {"c": "norm_c"}, rl, st.project_dir, "dedupe_only") == 2
            assert (
                pred_mod._resolve_num_chunks(
                    con, ctx, {"num_chunks": 0}, {"c": "norm_c"}, rl, st.project_dir, "dedupe_only"
                )
                == 1
            )

        # Pool fast path updates v2.blocking_hash and emits exact 1000-scale progress units
        pred_mod.run_predict_job(
            JobContext(
                "j_f1",
                "score_full",
                {"mode": "full", "model_version": "v1", "num_chunks": 1, "threshold": -15.0},
                st,
                threading.Event(),
            )
        )
        ctx_p2 = JobContext(
            "j_p2", "score_pool", {"mode": "pool", "model_version": "v2", "pool_size": 50}, st, threading.Event()
        )
        prog_events: list[tuple[int, int, int | None]] = []
        orig_rep = ctx_p2.report_progress

        def _cap_prog(u: int, t: int, eta_s: int | None = None, **kw: Any) -> None:
            prog_events.append((u, t, eta_s))
            orig_rep(u, t, eta_s=eta_s, **kw)

        monkeypatch.setattr(ctx_p2, "report_progress", _cap_prog)
        pred_mod.run_predict_job(ctx_p2)
        bhash = pred_mod.compute_blocking_hash(con, {"norm_c": "norm_c"}, rl)
        with st.get_sqlite_session() as s:
            v2_row = s.get(ModelVersion, "v2")
            assert v2_row is not None
            assert v2_row.blocking_hash == bhash
        assert prog_events == [(0, 1000, 10), (500, 1000, 2), (1000, 1000, 0)]


def test_sync_uow_non_interned_hash_and_create_predict_linker_kwargs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _sync_model_blocking_hash uow/non-interned skip, _create_predict_linker kwargs, and _cleanup_predict_cursor."""
    # Arrange
    saved = 0

    class _FakeSess:
        def __init__(self, row: ModelVersion) -> None:
            self._row = row

        def __enter__(self) -> _FakeSess:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def get(self, _cls: Any, _pk: str) -> ModelVersion:
            return self._row

        def add(self, _row: Any) -> None:
            nonlocal saved
            saved += 1

    row = ModelVersion(version="v1", kind="em", blocking_hash="old")
    uow_store = type("_UowStore", (), {"uow": staticmethod(lambda: _FakeSess(row))})()
    ctx_uow: Any = type("_Ctx", (), {"store": uow_store})()
    non_interned = "hash_" + str(123)
    mv_eq = ModelVersion(version="v1", kind="em", blocking_hash="hash_123")

    # Act & Assert
    pred_mod._sync_model_blocking_hash(ctx_uow, mv_eq, non_interned)
    assert saved == 0
    pred_mod._sync_model_blocking_hash(ctx_uow, ModelVersion(version="v1", kind="em", blocking_hash="old"), "new_h")
    assert saved == 1
    assert row.blocking_hash == "new_h"

    # _create_predict_linker passes validate_settings=False, force=False, cache_dir=None for in_memory else store.cache_dir
    lnk_calls: list[dict[str, Any]] = []
    tf_calls: list[dict[str, Any]] = []
    fake_lnk = type("_L", (), {"_input_tables_dict": {"a": "sdf_a"}})()

    def _spy_lnk(**kw: Any) -> Any:
        lnk_calls.append(kw)
        return fake_lnk

    monkeypatch.setattr(pred_mod, "create_splink_linker", _spy_lnk)
    monkeypatch.setattr(splink_tf, "materialize_tf_tables", lambda *_a, **kw: tf_calls.append(kw))
    mem_store = type("_MemStore", (), {"in_memory": True, "cache_dir": tmp_path / "unused"})()
    disk_store = type("_DiskStore", (), {"cache_dir": tmp_path / "cache"})()

    with duckdb.connect(":memory:") as con:
        lnk = pred_mod._create_predict_linker(con, {"a": "t_a"}, {}, tmp_path, mem_store)
        pred_mod._create_predict_linker(con, {"a": "t_a"}, {}, tmp_path, disk_store)
        assert lnk_calls[0]["validate_settings"] is False
        assert tf_calls[0] == {"cache_dir": None, "force": False}
        assert tf_calls[1] == {"cache_dir": tmp_path / "cache", "force": False}

        drop_calls: list[bool] = []
        monkeypatch.setattr(pred_mod, "drop_sdfs", lambda *_a, **kw: drop_calls.append(bool(kw["force"])))
        pred_mod._cleanup_predict_cursor(con, lnk, temp_views=())
        assert drop_calls == [True]


def test_num_chunks_fallback_mem_clamps_and_predict_progress_etas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _resolve_num_chunks fallback mem math and run_predict_job exact progress/eta/pool_size/chunk_size forwarding."""
    # Arrange
    with ProjectStore(tmp_path / "proj_mem_clamp") as st:
        st.initialize_layout("MemClamp")
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE norm_c (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_c VALUES (1, 'Smith'), (2, 'Smith')"
        )
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        mvc = {"link_type": "dedupe_only", "blocking_rules_to_generate_predictions": rl, "comparisons": [cmp]}
        st.write_config({"blocking": rl, "comparisons": [cmp], "seed": 42})
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="j_mc", kind="score_full", status="running"),
                    ModelVersion(version="v1", kind="em", applied=True, threshold_weight=0.0, settings_json=mvc),
                ]
            )
            s.commit()

        ctx = JobContext("j_mc", "score_full", {}, st, threading.Event())
        seen_proj_dirs: list[Path | None] = []

        def _est_for_pairs(n: int) -> Any:
            def _fn(**kw: Any) -> pred_mod.PredictResourceEstimate:
                seen_proj_dirs.append(kw["project_dir"])
                return pred_mod.PredictResourceEstimate(n, 0, 0.1, 10**10, True)

            return _fn

        with monkeypatch.context() as mp:
            # Fallback mem=512MiB+64B -> pairs_per_slice=4_194_304 (//128 != /128); 8_388_609 pairs -> 3 chunks
            mp.setattr(st.governor, "calculate_duckdb_memory_limit", lambda: 512 * 1024**2 + 64)
            mp.setattr(pred_mod, "estimate_predict_resources", _est_for_pairs(8_388_609))
            assert (
                pred_mod._resolve_num_chunks(
                    con, ctx, {"sample_fraction": 0.5}, {"c": "norm_c"}, rl, st.project_dir, "dedupe_only"
                )
                == 3
            )
            assert seen_proj_dirs[-1] == st.project_dir

            # 4_194_304 pairs -> 1 chunk (512*1023**2//128=4_186_116 gives 2)
            mp.setattr(
                st.governor, "calculate_duckdb_memory_limit", lambda: (_ for _ in ()).throw(RuntimeError("no mem"))
            )
            mp.setattr(pred_mod, "estimate_predict_resources", _est_for_pairs(4_194_304))
            assert (
                pred_mod._resolve_num_chunks(
                    con, ctx, {"sample_fraction": 0.5}, {"c": "norm_c"}, rl, st.project_dir, "dedupe_only"
                )
                == 1
            )

            # 10M cap: mem=10_000_000*128+64 -> 10M; 10_000_001 pairs -> 2 chunks
            mp.setattr(st.governor, "calculate_duckdb_memory_limit", lambda: 10_000_000 * 128 + 64)
            mp.setattr(pred_mod, "estimate_predict_resources", _est_for_pairs(10_000_001))
            assert (
                pred_mod._resolve_num_chunks(
                    con, ctx, {"sample_fraction": 0.5}, {"c": "norm_c"}, rl, st.project_dir, "dedupe_only"
                )
                == 2
            )

        # run_predict_job checks default pool_size=200_000, chunk_size=1, stage progress (100..500 / 500..900), and exact ETA tuples
        prog: list[tuple[int, int, int | None]] = []
        orig_rep = ctx.report_progress

        def _cap_prog2(u: int, t: int, eta_s: int | None = None, **kw: Any) -> None:
            prog.append((u, t, eta_s))
            orig_rep(u, t, eta_s=eta_s, **kw)

        monkeypatch.setattr(ctx, "report_progress", _cap_prog2)
        seen_pool_sz: list[int] = []
        orig_gen = pred_mod.generate_review_pool

        def _spy_gen(*a: Any, **kw: Any) -> Path:
            seen_pool_sz.append(int(kw["pool_size"]))
            return orig_gen(*a, **kw)

        monkeypatch.setattr(pred_mod, "generate_review_pool", _spy_gen)
        ctx.params = {"mode": "full", "model_version": "v1", "num_chunks": 1, "chunk_size": 1, "threshold": -15.0}
        pred_mod.run_predict_job(ctx)
        assert seen_pool_sz == [200_000]
        assert prog == [
            (0, 1000, 10),
            (100, 1000, 8),
            (500, 1000, None),
            (500, 1000, 4),
            (900, 1000, None),
            (920, 1000, 2),
            (1000, 1000, 0),
        ]
        with st.get_sqlite_session() as s:
            pool_ckpt = s.scalar(
                select(JobCheckpoint).where(JobCheckpoint.job_id == "j_mc", JobCheckpoint.step == "pool")
            )
            assert pool_ckpt is not None
            assert pool_ckpt.duration_ms == 0


def test_pool_fast_path_hash_sync_and_three_source_predict_ranges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _run_pool_rescore_fast_path overwrite/hash sync, _finalize_review_pool zmode/pool, chunk_size=0, and 3-source run_predict_job."""
    # Arrange
    with ProjectStore(tmp_path / "proj_3src") as st:
        st.initialize_layout("ThreeSrc")
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE norm_a (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_a VALUES (1,'Smith'); "
            "CREATE TABLE norm_b (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_b VALUES (2,'Smith'); "
            "CREATE TABLE norm_c (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_c VALUES (3,'Smith');"
        )
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        mvc = {"link_type": "link_only", "blocking_rules_to_generate_predictions": rl, "comparisons": [cmp]}
        st.write_config(
            {
                "link_mode": "link_only",
                "sources": [{"name": "a"}, {"name": "b"}, {"name": "c"}],
                "blocking": rl,
                "comparisons": [cmp],
            }
        )
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="j_3s", kind="score_full", status="running"),
                    Job(id="j_fp", kind="score_pool", status="running"),
                    ModelVersion(version="v1", kind="em", applied=False, threshold_weight=-15.0, settings_json=mvc),
                    ModelVersion(
                        version="v2",
                        parent_version="v1",
                        kind="labels",
                        applied=True,
                        threshold_weight=-15.0,
                        settings_json=mvc,
                    ),
                ]
            )
            s.commit()

        # Spy chunk_size=0 clamp to 1 on 3-source run_predict_job
        calls_seen: list[Any] = []
        orig_blk = pred_mod.block_pairs_chunked
        orig_scr = pred_mod.score_pairs_chunked

        def _spy_blk(*a: Any, **kw: Any) -> list[Path]:
            calls_seen.append(("b", kw.get("chunk_size")))
            return orig_blk(*a, **kw)

        def _spy_scr(*a: Any, **kw: Any) -> list[Path]:
            calls_seen.append(("s", len(kw.get("blocked_files") or ())))
            return orig_scr(*a, **kw)

        with monkeypatch.context() as mp:
            mp.setattr(pred_mod, "block_pairs_chunked", _spy_blk)
            mp.setattr(pred_mod, "score_pairs_chunked", _spy_scr)
            pred_mod.run_predict_job(
                JobContext(
                    "j_3s",
                    "score_full",
                    {"mode": "full", "model_version": "v1", "num_chunks": 1, "chunk_size": 0, "threshold": -15.0},
                    st,
                    threading.Event(),
                )
            )
        assert calls_seen == [("b", 1), ("s", 3)]
        bhash = pred_mod.compute_blocking_hash(con, {"a": "norm_a", "b": "norm_b", "c": "norm_c"}, rl)
        assert len(list((st.project_dir / "pairs" / bhash / "blocked").glob("blocked_slice_1_part_*.parquet"))) == 3

        # _finalize_review_pool mode="zmode" swallows non-fatal error while non-interned "pool" re-raises
        ctx_fin = JobContext("j_fp", "score_pool", {}, st, threading.Event())
        p_dummy = tmp_path / "dummy_pool.parquet"
        with monkeypatch.context() as mp:
            mp.setattr(pred_mod, "generate_review_pool", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom")))
            pred_mod._finalize_review_pool(con, ctx_fin, {}, {}, [], p_dummy, 0.0, 10, "link_only", {}, "zmode")
            with pytest.raises(RuntimeError, match="boom"):
                pred_mod._finalize_review_pool(
                    con, ctx_fin, {}, {}, [], p_dummy, 0.0, 10, "link_only", {}, "".join(["po", "ol"])
                )

        # _run_pool_rescore_fast_path checks overwrite=True, skips sync on equal non-interned bhash, syncs on "zzz" != bhash
        seen_ow: list[bool] = []
        sync_calls: list[str] = []

        def _spy_sync(_c: Any, h: str) -> dict[str, Any]:
            sync_calls.append(h)
            return {"active_blocking_hash": h}

        def _spy_score_pool(_lnk: Any, src_p: Path, dst_p: Path, **kw: Any) -> None:
            seen_ow.append(bool(kw["overwrite"]))
            shutil.copy2(src_p, dst_p)

        monkeypatch.setattr(splink_predict_mod, "score_pool_pairs", _spy_score_pool)
        monkeypatch.setattr(pred_mod, "_sync_active_blocking_hash", _spy_sync)
        pfile = st.project_dir / "pairs" / bhash / "pool" / "review_pool_v2.parquet"
        prev = st.project_dir / "pairs" / bhash / "pool" / "review_pool_v1.parquet"
        pred_mod._run_pool_rescore_fast_path(
            con,
            ctx_fin,
            None,
            {"active_blocking_hash": "".join(list(bhash))},
            st.project_dir,
            bhash,
            prev,
            pfile,
            "link_only",
            MagicMock(),
        )
        assert sync_calls == []
        pred_mod._run_pool_rescore_fast_path(
            con,
            ctx_fin,
            None,
            {"active_blocking_hash": "zzz"},
            st.project_dir,
            bhash,
            prev,
            pfile,
            "link_only",
            MagicMock(),
        )
        assert sync_calls == [bhash]
        assert seen_ow == [True, True]


def test_resolve_num_chunks_wires_projected_disk_bytes_into_governor_spill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _resolve_num_chunks forwards est.projected_disk_bytes into store.apply_governor_limits(estimated_spill_bytes=...)."""
    with ProjectStore(tmp_path / "proj_spill_wire") as st:
        st.initialize_layout("SpillWire")
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE norm_c (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_c VALUES (1, 'Smith'), (2, 'Smith')"
        )
        ctx = JobContext("j_sw", "score_full", {}, st, threading.Event())
        seen_spills: list[int] = []
        orig_apply = st.apply_governor_limits

        def _spy_apply(c: Any = None, estimated_spill_bytes: int = 0) -> None:
            seen_spills.append(int(estimated_spill_bytes))
            orig_apply(c, estimated_spill_bytes=estimated_spill_bytes)

        proj_bytes = 5 * 1024**3
        monkeypatch.setattr(st, "apply_governor_limits", _spy_apply)
        monkeypatch.setattr(
            pred_mod,
            "estimate_predict_resources",
            lambda **_kw: pred_mod.PredictResourceEstimate(62_500_000, proj_bytes, 10.0, 20 * 1024**3, True),
        )
        alt_tmp = tmp_path / "alt_spill_drive"
        monkeypatch.setattr(
            st.governor,
            "resolve_temp_directory",
            lambda _pt, spill=0: (alt_tmp, 12 * 1024**3) if spill >= proj_bytes else (st.temp_dir, 4 * 1024**3),
        )

        nchunks = pred_mod._resolve_num_chunks(
            con,
            ctx,
            {"num_chunks": 2, "sample_fraction": 1.0},
            {"c": "norm_c"},
            ["l.surname = r.surname"],
            st.project_dir,
            "dedupe_only",
        )
        assert nchunks == 2
        assert seen_spills == [proj_bytes]
        cur_tmp = con.execute("SELECT current_setting('temp_directory')").fetchone()
        assert cur_tmp is not None
        assert alt_tmp.resolve() in Path(str(cur_tmp[0])).resolve().parents


def _seed_f002_mb_project(st: ProjectStore) -> None:
    st.initialize_layout("F002MB")
    con = st.get_duckdb_connection()
    con.execute("CREATE TABLE norm_mb (unique_id BIGINT, surname VARCHAR, city VARCHAR)")
    rows = [(i, "Smith", "NYC") for i in range(1, 9)] + [(100 + i, "Jones", "BOS") for i in range(1, 5)]
    con.executemany("INSERT INTO norm_mb VALUES (?, ?, ?)", rows)
    cmp = _sn_cmp()
    rules = ["l.surname = r.surname"]
    mb_cfg = {"enabled": True, "method": "arcs_rcnp", "k": 1, "max_block_size": 100}
    mvc = {"link_type": "dedupe_only", "blocking_rules_to_generate_predictions": rules, "comparisons": [cmp]}
    st.write_config({"blocking": rules, "comparisons": [cmp], "metablocking": mb_cfg, "seed": 42})
    with st.get_sqlite_session() as s:
        s.add_all(
            [
                Job(id="j_f002", kind="score_full", status="running"),
                ModelVersion(version="v1", kind="em", applied=True, threshold_weight=-15.0, settings_json=mvc),
            ]
        )
        s.commit()


def _count_calls(counts: dict[str, int], key: str, fn: Any) -> Any:
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        counts[key] += 1
        return fn(*args, **kwargs)

    return _wrapped


def test_f002_metablocking_preserves_block_slice_and_score_chunk_checkpoints_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify F-002: metablocking writes pruned Parquets separately so block_slice, metablock_chunk, and score_chunk checkpoints survive resume and cancellation."""
    from fused_engine import blocking as bc_mod

    params: dict[str, Any] = {
        "mode": "full",
        "model_version": "v1",
        "num_chunks": 2,
        "chunk_size": 2,
        "score_floor": -15.0,
    }
    with ProjectStore(tmp_path / "proj_f002_mb_resume") as st:
        _seed_f002_mb_project(st)
        cancel_ev = threading.Event()
        counts = {"score1": 0, "block2": 0, "mb2": 0, "score2": 0}
        orig_score = splink_predict_mod.score_blocked_pairs_chunk
        orig_block = splink_predict_mod.compute_blocked_pairs_for_chunk
        orig_prune = bc_mod.prune_candidate_pairs_metablocking

        def _score_then_cancel(*a: Any, **kw: Any) -> Path:
            counts["score1"] += 1
            out = orig_score(*a, **kw)
            if counts["score1"] == 1:
                cancel_ev.set()
            return out

        with monkeypatch.context() as mp:
            mp.setattr(splink_predict_mod, "score_blocked_pairs_chunk", _score_then_cancel)
            with pytest.raises(JobCancelledException):
                pred_mod.run_predict_job(JobContext("j_f002", "score_full", params, st, cancel_ev))

        with monkeypatch.context() as mp:
            mp.setattr(
                splink_predict_mod, "compute_blocked_pairs_for_chunk", _count_calls(counts, "block2", orig_block)
            )
            mp.setattr(bc_mod, "prune_candidate_pairs_metablocking", _count_calls(counts, "mb2", orig_prune))
            mp.setattr(splink_predict_mod, "score_blocked_pairs_chunk", _count_calls(counts, "score2", orig_score))
            pred_mod.run_predict_job(JobContext("j_f002", "score_full", params, st, threading.Event()))

        assert counts["block2"] == 0
        assert counts["mb2"] == 0
        assert counts["score2"] >= 1
        with st.get_sqlite_session() as s:
            mb_ckpts = list(
                s.scalars(
                    select(JobCheckpoint).where(
                        JobCheckpoint.job_id == "j_f002", JobCheckpoint.step == "metablock_chunk"
                    )
                )
            )
            assert len(mb_ckpts) >= 2


def test_f090_sync_active_blocking_hash_uses_update_config_and_preserves_concurrent_writes(tmp_path: Path) -> None:
    """Verify F-090: _sync_active_blocking_hash mutates config via store.update_config without clobbering concurrent updates."""
    import concurrent.futures

    with ProjectStore(tmp_path / "proj_f090_hash") as st:
        st.initialize_layout("F090Hash")
        ctx = JobContext("j_f090", "score_full", {}, st, threading.Event())
        barrier = threading.Barrier(3)

        def _sync_hash() -> dict[str, Any]:
            barrier.wait(timeout=5.0)
            return pred_mod._sync_active_blocking_hash(ctx, "a1b2c3d4e5f60718")

        def _set_seed() -> None:
            barrier.wait(timeout=5.0)
            st.update_config(lambda c: c.__setitem__("seed", 999))

        def _set_note() -> None:
            barrier.wait(timeout=5.0)
            st.update_config(lambda c: c.__setitem__("custom_note", "keep_me"))

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futs: list[concurrent.futures.Future[Any]] = [
                pool.submit(_sync_hash),
                pool.submit(_set_seed),
                pool.submit(_set_note),
            ]
            for fut in futs:
                fut.result(timeout=5.0)

        final_cfg = st.read_config()
        assert final_cfg["active_blocking_hash"] == "a1b2c3d4e5f60718"
        assert final_cfg["seed"] == 999
        assert final_cfg["custom_note"] == "keep_me"


def test_f083_and_f001_predict_job_blocking_hash_scoping_and_missing_model_no_fallback(tmp_path: Path) -> None:
    """Verify F-083 & F-001: predict fails cleanly on missing explicit model_version and scopes pool/counts to active_blocking_hash."""
    from fused_engine.errors import FuseProblemError

    with ProjectStore(tmp_path / "proj_f083_f001") as st:
        st.initialize_layout("F083F001")
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE norm_c (unique_id BIGINT, surname VARCHAR, city VARCHAR); INSERT INTO norm_c VALUES (1, 'Smith', 'NYC'), (2, 'Smith', 'LA'), (3, 'Jones', 'NYC')"
        )
        cmp = _sn_cmp()
        rl_old = ["l.surname = r.surname"]
        rl_new = ["l.city = r.city"]
        st.write_config({"blocking": rl_old, "comparisons": [cmp], "seed": 42})
        mvc = {
            "link_type": "dedupe_only",
            "probability_two_random_records_match": 0.5,
            "blocking_rules_to_generate_predictions": rl_old,
            "comparisons": [cmp],
        }
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="j_old", kind="score_full", status="running"),
                    Job(id="j_bad", kind="score_full", status="running"),
                    Job(id="j_new", kind="score_pool", status="running"),
                    ModelVersion(version="v1", kind="em", applied=True, threshold_weight=-15.0, settings_json=mvc),
                ]
            )
            s.commit()

        # Run initial full predict on old blocking rule
        pred_mod.run_predict_job(
            JobContext(
                "j_old",
                "score_full",
                {"mode": "full", "model_version": "v1", "num_chunks": 1, "threshold": -15.0},
                st,
                threading.Event(),
            )
        )
        old_bh = st.read_config()["active_blocking_hash"]
        assert st.get_table_count("scored_pairs") == 1

        # F-001: explicit nonexistent model_version fails cleanly without mutating state or falling back to v1
        with pytest.raises(FuseProblemError) as exc_bad:
            pred_mod.run_predict_job(
                JobContext("j_bad", "score_full", {"mode": "full", "model_version": "v999"}, st, threading.Event())
            )
        assert (exc_bad.value.status_code, exc_bad.value.code) == (404, "MODEL_NOT_FOUND")
        assert st.read_config()["active_blocking_hash"] == old_bh
        assert not list(st.project_dir.glob("pairs/**/v999*"))

        # F-083: _restore_scored_pairs_count clears stale count when switched to a blocking hash without scored artifacts
        ctx_rst = JobContext("j_rst", "score_pool", {}, st, threading.Event())
        pred_mod._restore_scored_pairs_count(ctx_rst, st.project_dir, "0" * 16, {"active_model_version": "v1"})
        assert st.get_table_count("scored_pairs") is None

        # Switch blocking rules -> new blocking hash must NOT reuse old_bh's review pool
        st.update_config(lambda c: c.__setitem__("blocking", rl_new))
        pred_mod.run_predict_job(
            JobContext(
                "j_new",
                "score_pool",
                {"mode": "pool", "model_version": "v1", "num_chunks": 1, "threshold": -15.0, "pool_size": 50},
                st,
                threading.Event(),
            )
        )
        new_bh = st.read_config()["active_blocking_hash"]
        assert new_bh != old_bh
        new_pool = st.project_dir / "pairs" / new_bh / "pool" / "review_pool_v1.parquet"
        assert new_pool.is_file()
        assert pq.read_metadata(new_pool).num_rows == 1
        pair_uids = con.execute(
            f"SELECT unique_id_l, unique_id_r FROM read_parquet('{new_pool.as_posix()}')"
        ).fetchall()
        assert pair_uids == [(1, 3)]


def test_predict_beta_calibration_parquet_column_preservation_and_default_disabled(tmp_path: Path) -> None:
    """Verify annotate_parquet_with_beta_calibration preserves alpha-prefixed cols, deduplicates existing calibrated_probability, and run_predict_job defaults use_beta_calibration=False."""
    import pyarrow as pa

    from fused_engine.review import apply_beta_calibration

    pq_file = tmp_path / "scored_cal.parquet"
    pq.write_table(
        pa.table(
            {
                "alpha_key": ["k1", "k2"],
                "unique_id_l": [1, 2],
                "unique_id_r": [3, 4],
                "match_probability": [0.8, 0.2],
                "Calibrated_Probability": [0.11, 0.22],
            }
        ),
        pq_file,
    )
    params = (1.3, 0.7, 0.25)
    with duckdb.connect(":memory:") as con:
        pred_mod.annotate_parquet_with_beta_calibration(con, pq_file, params)
    out = pq.read_table(pq_file)
    assert out.column_names == [
        "alpha_key",
        "unique_id_l",
        "unique_id_r",
        "match_probability",
        "calibrated_probability",
    ]
    assert out.column("alpha_key").to_pylist() == ["k1", "k2"]
    assert out.column("calibrated_probability").to_pylist() == pytest.approx(
        list(apply_beta_calibration([0.8, 0.2], *params))
    )

    with ProjectStore(tmp_path / "proj_cal_default") as st:
        st.initialize_layout("CalDefault")
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE norm_c (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_c VALUES (1,'S'),(2,'S')"
        )
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        st.write_config({"blocking": rl, "comparisons": [cmp], "seed": 42})
        mvc = {"link_type": "dedupe_only", "blocking_rules_to_generate_predictions": rl, "comparisons": [cmp]}
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="j_nocal", kind="score_full", status="running"),
                    ModelVersion(
                        version="v1",
                        kind="em",
                        applied=True,
                        threshold_weight=-15.0,
                        settings_json=mvc,
                        metrics_json={"beta_calibration": {"a": 1.3, "b": 0.7, "c": 0.25}},
                    ),
                ]
            )
            s.commit()

        pred_mod.run_predict_job(
            JobContext(
                "j_nocal",
                "score_full",
                {"mode": "full", "model_version": "v1", "num_chunks": 1, "threshold": -15.0},
                st,
                threading.Event(),
            )
        )
        scored_files = list(st.project_dir.glob("pairs/**/scored/**/*.parquet"))
        pool_files = list(st.project_dir.glob("pairs/**/pool/*.parquet"))
        assert scored_files
        assert pool_files
        assert "calibrated_probability" not in pq.read_schema(scored_files[0]).names
        assert "calibrated_probability" not in pq.read_schema(pool_files[0]).names


def test_runner_settings_and_sync_retry(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify _build_predict_settings nt<2 clamp and _sync_model_blocking_hash retry/skip."""
    import sqlite3

    import fused_engine.predict.runner as runner_mod

    con = ephemeral_duckdb_con
    con.execute("CREATE OR REPLACE TABLE t_r1 (unique_id BIGINT, surname VARCHAR); INSERT INTO t_r1 VALUES (1, 'S')")
    mv = ModelVersion(version="v1", kind="em", settings_json={"link_type": "link_only", "comparisons": [_sn_cmp()]})
    built = runner_mod._build_predict_settings(
        con,
        mv,
        {"link_mode": "link_only"},
        "t_r1",
        "link_only",
        ["l.surname = r.surname"],
        source_name="a",
        num_tables=1,
    )
    assert built["link_type"] == "dedupe_only"

    no_sess_ctx: Any = type("_CtxNo", (), {"store": type("_S", (), {})()})()
    runner_mod._sync_model_blocking_hash(no_sess_ctx, ModelVersion(version="v1", kind="em", blocking_hash="a"), "b")

    attempts = 0
    row = ModelVersion(version="v1", kind="em", blocking_hash="old")

    class _FlakySess:
        def __init__(self, target_row: ModelVersion | None) -> None:
            self._row = target_row

        def __enter__(self) -> _FlakySess:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise sqlite3.OperationalError("database is locked")
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def get(self, _cls: Any, _pk: str) -> ModelVersion | None:
            return self._row

        def add(self, _r: Any) -> None:
            return None

    flaky_ctx: Any = type(
        "_CtxFlaky", (), {"store": type("_S", (), {"get_sqlite_session": staticmethod(lambda: _FlakySess(row))})()}
    )()
    runner_mod._sync_model_blocking_hash(flaky_ctx, ModelVersion(version="v1", kind="em", blocking_hash="old"), "new_h")
    assert attempts == 2
    assert row.blocking_hash == "new_h"

    none_ctx: Any = type(
        "_CtxNone", (), {"store": type("_S", (), {"get_sqlite_session": staticmethod(lambda: _FlakySess(None))})()}
    )()
    runner_mod._sync_model_blocking_hash(none_ctx, ModelVersion(version="v1", kind="em", blocking_hash="old"), "new_h")


def test_runner_resolve_num_chunks_boundaries(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _resolve_num_chunks boundaries: tot_r < 100k, 10M cap, and estimated_pairs 0/1 with psize=1."""
    import fused_engine.predict.runner as runner_mod

    con = ephemeral_duckdb_con
    con.execute("CREATE OR REPLACE TABLE t_r2 (unique_id BIGINT, surname VARCHAR); INSERT INTO t_r2 VALUES (1, 'S')")
    with ProjectStore(tmp_path / "proj_nc_bounds") as st:
        st.initialize_layout("NcBounds")
        ctx = JobContext("j_nc", "score_full", {}, st, threading.Event())
        seen_sf: list[float] = []

        def _cap_est(pairs: int) -> Any:
            def _fn(**kw: Any) -> pred_mod.PredictResourceEstimate:
                seen_sf.append(float(kw["sample_fraction"]))
                return pred_mod.PredictResourceEstimate(pairs, 0, 0.1, 10**10, True)

            return _fn

        with monkeypatch.context() as mp:
            mp.setattr(su, "count_table_rows", lambda *_a, **_kw: 50_000)
            mp.setattr(st.governor, "calculate_duckdb_memory_limit", lambda: 10_000_000 * 128 + 1024)
            mp.setattr(pred_mod, "estimate_predict_resources", _cap_est(20_000_001))
            assert (
                runner_mod._resolve_num_chunks(
                    con, ctx, {}, {"a": "t_r2"}, ["l.surname = r.surname"], st.project_dir, "dedupe_only"
                )
                == 3
            )
            assert seen_sf[-1] == 1.0

            mp.setattr(pred_mod, "BLOCKING_PARTITION_SIZE", 1)
            mp.setattr(st.governor, "calculate_duckdb_memory_limit", lambda: 128)
            mp.setattr(pred_mod, "estimate_predict_resources", _cap_est(0))
            assert (
                runner_mod._resolve_num_chunks(
                    con,
                    ctx,
                    {"sample_fraction": 1.0},
                    {"a": "t_r2"},
                    ["l.surname = r.surname"],
                    st.project_dir,
                    "dedupe_only",
                )
                == 1
            )
            mp.setattr(pred_mod, "estimate_predict_resources", _cap_est(1))
            assert (
                runner_mod._resolve_num_chunks(
                    con,
                    ctx,
                    {"sample_fraction": 1.0},
                    {"a": "t_r2"},
                    ["l.surname = r.surname"],
                    st.project_dir,
                    "dedupe_only",
                )
                == 1
            )


def test_runner_prior_pool_floor_boundaries_fast_path_ckpt_and_beta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _resolve_reusable_prior_pool floor tolerances, fast-path duration_ms=0, and beta calibration paths."""
    import pyarrow as pa

    import fused_engine.predict.runner as runner_mod

    with ProjectStore(tmp_path / "proj_pf_beta") as st:
        st.initialize_layout("PfBeta")
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE norm_c (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_c VALUES (1, 'S'), (2, 'S')"
        )
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        st.write_config({"blocking": rl, "comparisons": [cmp], "seed": 42})
        mvc = {"link_type": "dedupe_only", "blocking_rules_to_generate_predictions": rl, "comparisons": [cmp]}
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="jf_b", kind="score_full", status="running"),
                    Job(id="jp_b", kind="score_pool", status="running"),
                    ModelVersion(
                        version="v1",
                        kind="em",
                        applied=False,
                        threshold_weight=0.0,
                        settings_json=mvc,
                        metrics_json={"beta_calibration": {"a": 1.2, "b": 0.8, "c": 0.1}},
                    ),
                    ModelVersion(
                        version="v2",
                        parent_version="v1",
                        kind="labels",
                        applied=True,
                        threshold_weight=0.0,
                        settings_json=mvc,
                        metrics_json={"beta_calibration": {"a": 1.2, "b": 0.8, "c": 0.1}},
                    ),
                ]
            )
            s.commit()

        bh = "0123456789abcdef"
        pdir = tmp_path / "floor_test" / "pairs" / bh / "pool"
        pdir.mkdir(parents=True)
        prev = pdir / "review_pool_v1.parquet"
        pfile = pdir / "review_pool_v2.parquet"
        pq.write_table(pa.table({"unique_id_l": [1], "unique_id_r": [2], "match_weight": [0.0]}), prev)
        pred_mod.write_pool_link_type(prev, "dedupe_only", seed=42)
        sdir_v2 = pred_mod.get_scored_cache_dir(tmp_path / "floor_test", bh, "v2")
        pred_mod.write_scored_floor(sdir_v2, -8.0)
        assert (
            runner_mod._resolve_reusable_prior_pool(
                tmp_path / "floor_test",
                bh,
                "v2",
                pfile,
                None,
                mode="pool",
                floor=-8.0,
                link_type="dedupe_only",
                seed=42,
            )
            == prev
        )
        assert (
            runner_mod._resolve_reusable_prior_pool(
                tmp_path / "floor_test",
                bh,
                "v2",
                pfile,
                None,
                mode="pool",
                floor=-8.5,
                link_type="dedupe_only",
                seed=42,
            )
            is None
        )
        assert (
            runner_mod._resolve_reusable_prior_pool(
                tmp_path / "floor_test",
                bh,
                "v2",
                pfile,
                None,
                mode="pool",
                floor=-7.0,
                link_type="dedupe_only",
                seed=42,
            )
            == prev
        )
        assert runner_mod._latest_scored_floor(tmp_path / "no_scored_base", bh) is None

        pred_mod.run_predict_job(
            JobContext(
                "jf_b",
                "score_full",
                {
                    "mode": "full",
                    "model_version": "v1",
                    "num_chunks": 1,
                    "threshold": -15.0,
                    "use_beta_calibration": True,
                },
                st,
                threading.Event(),
            )
        )
        bhash = pred_mod.compute_blocking_hash(con, {"norm_c": "norm_c"}, rl)
        sdir_v1 = pred_mod.get_scored_cache_dir(st.project_dir, bhash, "v1")
        assert "calibrated_probability" in pq.read_schema(next(sdir_v1.glob("*.parquet"))).names
        assert (
            "calibrated_probability"
            in pq.read_schema(st.project_dir / "pairs" / bhash / "pool" / "review_pool_v1.parquet").names
        )

        pred_mod.run_predict_job(
            JobContext(
                "jp_b",
                "score_pool",
                {"mode": "pool", "model_version": "v2", "pool_size": 10, "use_beta_calibration": True},
                st,
                threading.Event(),
            )
        )
        assert (
            "calibrated_probability"
            in pq.read_schema(st.project_dir / "pairs" / bhash / "pool" / "review_pool_v2.parquet").names
        )
        with st.get_sqlite_session() as s:
            ck = s.scalar(select(JobCheckpoint).where(JobCheckpoint.job_id == "jp_b", JobCheckpoint.step == "pool"))
            assert ck is not None
            assert ck.duration_ms == 0

        b_dir = tmp_path / "b_kw"
        s_dir = tmp_path / "s_kw"
        b_dir.mkdir()
        bf_kw = b_dir / "blocked_slice_1_part_1.parquet"
        pq.write_table(pa.table({"unique_id_l": [1], "unique_id_r": [2], "match_weight": [1.0]}), bf_kw)
        with monkeypatch.context() as mp:
            mp.setattr(runner_mod, "score_pairs_chunked", lambda *_a, **_kw: [s_dir / "scored_slice_1_part_1.parquet"])
            s_dir.mkdir()
            pq.write_table(
                pa.table({"unique_id_l": [1], "unique_id_r": [2], "match_probability": [0.7]}),
                s_dir / "scored_slice_1_part_1.parquet",
            )
            out_s = runner_mod._score_and_persist_chunks(
                con,
                b_dir,
                s_dir,
                [bf_kw],
                linker=MagicMock(),
                floor=-8.0,
                ctx=JobContext("jf_b", "score_full", {}, st, threading.Event()),
                beta_params=(1.2, 0.8, 0.1),
            )
            assert "calibrated_probability" in pq.read_schema(out_s[0]).names


def test_runner_link_type_precedence_aligned_clamp_and_metablock_k(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify eff_link_type precedence, aligned_tables<2 clamp, metablocking k forwarding, and cursor/count cleanups."""
    import fused_engine.predict.runner as runner_mod

    with ProjectStore(tmp_path / "proj_lt_mbk") as st:
        st.initialize_layout("LtMbk")
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE norm_a (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_a VALUES (1, 'S'); "
            "CREATE TABLE norm_b (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_b VALUES (2, 'S');"
        )
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        st.write_config(
            {
                "link_mode": "link_and_dedupe",
                "sources": [{"name": "a"}, {"name": "b"}],
                "blocking": rl,
                "comparisons": [cmp],
                "metablocking": {"enabled": True, "k": 5, "max_block_size": 100},
            }
        )
        mvc = {"link_type": "link_only", "blocking_rules_to_generate_predictions": rl, "comparisons": [cmp]}
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="j_mbk1", kind="score_full", status="running"),
                    Job(id="j_mbk2", kind="score_full", status="running"),
                    ModelVersion(version="v1", kind="em", applied=True, threshold_weight=-15.0, settings_json=mvc),
                ]
            )
            s.commit()

        seen_bh: list[dict[str, Any]] = []
        orig_bh = pred_mod.compute_blocking_hash

        def _spy_bh(*a: Any, **kw: Any) -> str:
            seen_bh.append(kw)
            return orig_bh(*a, **kw)

        with monkeypatch.context() as mp:
            mp.setattr(runner_mod, "compute_blocking_hash", _spy_bh)
            pred_mod.run_predict_job(
                JobContext(
                    "j_mbk1",
                    "score_full",
                    {"mode": "full", "model_version": "v1", "num_chunks": 1},
                    st,
                    threading.Event(),
                )
            )
        assert seen_bh[0]["link_type"] == "link_only"
        assert seen_bh[0]["metablocking"] == {"enabled": True, "method": "arcs_rcnp", "k": 5, "max_block_size": 100}

        # len(aligned_tables) < 2 clamps eff_link_type to dedupe_only
        seen_bh.clear()
        with monkeypatch.context() as mp:
            mp.setattr(runner_mod, "prepare_widened_multisource_views", lambda *_a, **_kw: {"a": "norm_a"})
            mp.setattr(runner_mod, "compute_blocking_hash", _spy_bh)
            pred_mod.run_predict_job(
                JobContext(
                    "j_mbk2",
                    "score_full",
                    {"mode": "full", "model_version": "v1", "num_chunks": 1},
                    st,
                    threading.Event(),
                )
            )
        assert seen_bh[0]["link_type"] == "dedupe_only"

        # Empty scored dir & cleanup non-dict _input_tables_dict & _resolve_predict_base_dir reuse
        ctx = JobContext("j_mbk1", "score_full", {}, st, threading.Event())
        (st.pairs_dir / "empty_bh" / "scored" / "v1").mkdir(parents=True)
        runner_mod._restore_scored_pairs_count(ctx, st.project_dir, "empty_bh", {"active_model_version": "v1"})
        assert st.get_table_count("scored_pairs") is None
        mem_st = type("_Mem", (), {"in_memory": True, "_in_memory_base_dir": tmp_path / "mem_reused"})()
        assert runner_mod._resolve_predict_base_dir(mem_st) == (
            tmp_path / "mem_reused",
            tmp_path / "mem_reused" / "temp",
        )
        runner_mod._cleanup_predict_cursor(
            duckdb.connect(":memory:"), MagicMock(_input_tables_dict=None), temp_views=()
        )


def test_calibration_extraction_and_parquet_edge_cases(tmp_path: Path) -> None:
    """Verify extract_beta_calibration_params and annotate_parquet_with_beta_calibration fallback paths."""
    import pyarrow as pa

    assert pred_mod.extract_beta_calibration_params(None) is None
    assert (
        pred_mod.extract_beta_calibration_params(
            ModelVersion(version="v1", kind="em", metrics_json={"beta_calibration": "bad"})
        )
        is None
    )
    assert (
        pred_mod.extract_beta_calibration_params(
            ModelVersion(version="v1", kind="em", metrics_json={"beta_calibration": {"a": True, "b": 1.0, "c": 0.0}})
        )
        is None
    )
    assert (
        pred_mod.extract_beta_calibration_params(
            ModelVersion(
                version="v1", kind="em", metrics_json={"beta_calibration": {"a": float("nan"), "b": 1.0, "c": 0.0}}
            )
        )
        is None
    )
    assert pred_mod.extract_beta_calibration_params(
        ModelVersion(version="v1", kind="em", metrics_json={"beta_calibration": {"a": 1.2, "b": 0.8, "c": 0.1}})
    ) == (1.2, 0.8, 0.1)

    with duckdb.connect(":memory:") as con:
        pred_mod.annotate_parquet_with_beta_calibration(con, tmp_path / "missing.parquet", (1.0, 1.0, 0.0))

        mw_pq = tmp_path / "mw_only.parquet"
        pq.write_table(pa.table({"unique_id_l": [1, 2], "match_weight": [2.0, None]}), mw_pq)
        pred_mod.annotate_parquet_with_beta_calibration(con, mw_pq, (1.0, 1.0, 0.0))
        assert "calibrated_probability" in pq.read_schema(mw_pq).names

        no_score_pq = tmp_path / "no_score.parquet"
        pq.write_table(pa.table({"unique_id_l": [1]}), no_score_pq)
        pred_mod.annotate_parquet_with_beta_calibration(con, no_score_pq, (1.0, 1.0, 0.0))
        assert pq.read_table(no_score_pq).column("calibrated_probability").to_pylist() == pytest.approx([0.5])
