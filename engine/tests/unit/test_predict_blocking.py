"""Unit tests for predict blocking: 1D slice blocking, uniform partitioning, fingerprints, hashes, and preflight."""

from __future__ import annotations

import threading
from types import MappingProxyType, SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import splink.comparison_library as cl
from splink import SettingsCreator, block_on
from sqlalchemy import select

import fused_engine.api.routers.predict as predict_router
import fused_engine.predict as pred_mod
from fused_engine import blocking as bc
from fused_engine import sqlutil as su
from fused_engine.errors import FuseProblemError
from fused_engine.jobs.context import CancellableCursor, JobCancelledException, JobContext
from fused_engine.schemas import PreflightRequest
from fused_engine.splink_layer import predict as splink_predict_mod
from fused_engine.splink_layer.predict import create_splink_linker
from fused_engine.storage.models import Job, JobCheckpoint, ModelVersion
from fused_engine.storage.store import ProjectStore

if TYPE_CHECKING:
    from pathlib import Path


def _sn_cmp() -> dict[str, Any]:
    return {
        "output_column_name": "surname",
        "comparison_levels": [
            {"sql_condition": '"surname_l" IS NULL OR "surname_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"surname_l" = "surname_r"', "m_probability": 0.9, "u_probability": 0.1},
            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
        ],
    }


def test_block_pairs_chunked_1d_slice_and_uniform_partitioning(ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 1D coarse slice blocking, 2M-pair partition constant, uniform partitioning, and block_slice checkpoints."""
    # Arrange
    assert pred_mod.BLOCKING_PARTITION_SIZE == 2_000_000
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE customers (unique_id BIGINT, first_name VARCHAR, surname VARCHAR, city VARCHAR); "
        "INSERT INTO customers VALUES (1,'Alice','Smith','London'),(2,'Bob','Smith','London'),(3,'Charlie','Smith','Bristol'),"
        "(4,'David','Jones','Manchester'),(5,'Eve','Jones','Manchester'),(6,'Heidi','Brown','Leeds');"
    )
    sc = SettingsCreator(
        link_type="dedupe_only", probability_two_random_records_match=0.01, comparisons=[cl.ExactMatch("first_name"), cl.ExactMatch("surname"), cl.ExactMatch("city")], blocking_rules_to_generate_predictions=[block_on("surname")]
    )
    lnk = create_splink_linker(con, {"customers": "customers"}, sc, tmp_path / "sc")
    bd = tmp_path / "b1d"

    # Act
    act = pred_mod.block_pairs_chunked(con, "customers", bd, num_chunks=1, linker=lnk)

    # Assert
    assert len(act) == 1
    assert act[0].name == "blocked_slice_1_part_1.parquet"
    assert not list(bd.glob("*.tmp*"))

    with ProjectStore(tmp_path / "pp") as st:
        st.initialize_layout("Partition")
        with st.get_sqlite_session() as s:
            s.add(Job(id="jp", kind="score_full", status="running"))
            s.commit()
        ctx = JobContext("jp", "score_full", {}, st, threading.Event())
        monkeypatch.setattr(pred_mod, "BLOCKING_PARTITION_SIZE", 3)
        t7 = pa.table({"unique_id_l": range(7), "unique_id_r": range(10, 17), "match_weight": [1.0] * 7})
        monkeypatch.setattr(splink_predict_mod, "compute_blocked_pairs_for_chunk", lambda *a, **kw: pq.write_table(t7, kw.get("output_path") or a[3]))
        parts = pred_mod.block_pairs_chunked(con, "d", tmp_path / "bp", num_chunks=1, left_chunk=(1, 1), right_chunk=(1, 1), linker=MagicMock(), ctx=ctx)
        assert [pq.read_metadata(p).num_rows for p in parts] == [3, 3, 1]
        assert ctx.is_checkpoint_done("block_slice", "slice_1_of_1")


def test_block_pairs_chunked_unlinks_stale_partitions_on_recompute_and_resumes(ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify slice recomputation unlinks stale partitions and resumes cleanly after cancellation."""
    # Arrange
    con = ephemeral_duckdb_con
    monkeypatch.setattr(pred_mod, "BLOCKING_PARTITION_SIZE", 2)
    with ProjectStore(tmp_path / "proj_stale_parts") as st:
        st.initialize_layout("StaleParts")
        with st.get_sqlite_session() as s:
            s.add_all([Job(id="jb1", kind="score_full", status="running"), Job(id="jb2", kind="score_full", status="running")])
            s.commit()

        bdir = tmp_path / "b_stale"
        t5 = pa.table({"unique_id_l": range(5), "unique_id_r": range(10, 15), "match_weight": [1.0] * 5})
        t1 = pa.table({"unique_id_l": [0], "unique_id_r": [10], "match_weight": [2.0]})

        monkeypatch.setattr(splink_predict_mod, "compute_blocked_pairs_for_chunk", lambda *_a, **kw: pq.write_table(t5, kw["output_path"]))
        p_initial = pred_mod.block_pairs_chunked(con, "d", bdir, num_chunks=1, linker=MagicMock(), ctx=JobContext("jb1", "score_full", {}, st, threading.Event()))
        assert [p.name for p in p_initial] == ["blocked_slice_1_part_1.parquet", "blocked_slice_1_part_2.parquet", "blocked_slice_1_part_3.parquet"]

        # Act
        can_ev = threading.Event()

        def _block_two_slices(*_a: Any, **kw: Any) -> None:
            pq.write_table(t1, kw["output_path"])
            if kw["left_chunk"] == (2, 2) and not can_ev.is_set():
                can_ev.set()

        monkeypatch.setattr(splink_predict_mod, "compute_blocked_pairs_for_chunk", _block_two_slices)
        ctx2 = JobContext("jb2", "score_full", {}, st, can_ev)
        with pytest.raises(JobCancelledException):
            pred_mod.block_pairs_chunked(con, "d", bdir, num_chunks=2, linker=MagicMock(), ctx=ctx2)

        # Assert
        assert [p.name for p in sorted(bdir.glob("blocked_slice_1_part_*.parquet"))] == ["blocked_slice_1_part_1.parquet"]

        can_ev.clear()
        monkeypatch.setattr(splink_predict_mod, "compute_blocked_pairs_for_chunk", lambda *_a, **kw: pq.write_table(t1, kw["output_path"]))
        resumed = pred_mod.block_pairs_chunked(con, "d", bdir, num_chunks=2, linker=MagicMock(), ctx=ctx2)
        assert [p.name for p in resumed] == ["blocked_slice_1_part_1.parquet", "blocked_slice_2_part_1.parquet"]


def test_block_pairs_chunked_mid_batch_error_unlinks_partial_and_tmp_files(ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify mid-batch error/cancellation unlinks .tmp_* and partial partition files."""
    # Arrange
    monkeypatch.setattr(pred_mod, "BLOCKING_PARTITION_SIZE", 2)
    with ProjectStore(tmp_path / "proj_batch_err") as st:
        st.initialize_layout("BatchErr")
        with st.get_sqlite_session() as s:
            s.add(Job(id="jb_can", kind="score_full", status="running"))
            s.commit()

        batch_ev = threading.Event()
        orig_replace = su.replace_atomic
        t5 = pa.table({"unique_id_l": range(5), "unique_id_r": range(10, 15), "match_weight": [1.0] * 5})

        def _fail_second_batch(src: Path, dst: Path) -> None:
            if dst.name.endswith("_part_2.parquet"):
                batch_ev.set()
                raise OSError("disk full mid-batch")
            orig_replace(src, dst)

        bdir_err = tmp_path / "b_batch_err"
        monkeypatch.setattr(splink_predict_mod, "compute_blocked_pairs_for_chunk", lambda *_a, **kw: pq.write_table(t5, kw["output_path"]))
        monkeypatch.setattr(su, "replace_atomic", _fail_second_batch)
        ctx = JobContext("jb_can", "score_full", {}, st, batch_ev)

        # Act & Assert
        with pytest.raises(OSError, match="disk full mid-batch"):
            pred_mod.block_pairs_chunked(ephemeral_duckdb_con, "d", bdir_err, num_chunks=1, linker=MagicMock(), ctx=ctx)
        assert list(bdir_err.glob("*.parquet")) == []
        assert list(bdir_err.glob("*.tmp*")) == []


def test_block_and_score_chunked_without_ctx_reexecute_existing_outputs(ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify direct calls with ctx=None do not skip execution when prior output files exist."""
    # Arrange
    bdir = tmp_path / "b_no_ctx"
    sdir = tmp_path / "s_no_ctx"
    t1 = pa.table({"unique_id_l": [0], "unique_id_r": [10], "match_weight": [2.0]})
    counts = {"b": 0, "s": 0}

    def _write_and_inc(kind: str, out: Path) -> None:
        pq.write_table(t1, out)
        counts[kind] += 1

    monkeypatch.setattr(splink_predict_mod, "compute_blocked_pairs_for_chunk", lambda *_a, **kw: _write_and_inc("b", kw["output_path"]))
    monkeypatch.setattr(splink_predict_mod, "score_blocked_pairs_chunk", lambda *_a, **kw: _write_and_inc("s", kw["output_path"]))

    # Act
    pred_mod.block_pairs_chunked(ephemeral_duckdb_con, "d", bdir, num_chunks=1, linker=MagicMock(), ctx=None)
    pred_mod.block_pairs_chunked(ephemeral_duckdb_con, "d", bdir, num_chunks=1, linker=MagicMock(), ctx=None)
    pred_mod.score_pairs_chunked(ephemeral_duckdb_con, bdir, sdir, linker=MagicMock(), ctx=None, blocked_files=[bdir / "blocked_slice_1_part_1.parquet"])
    pred_mod.score_pairs_chunked(ephemeral_duckdb_con, bdir, sdir, linker=MagicMock(), ctx=None, blocked_files=[bdir / "blocked_slice_1_part_1.parquet"])

    # Assert
    assert counts["b"] == 2
    assert counts["s"] == 2


def test_estimate_predict_resources_fingerprint_and_blocking_hash(ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path) -> None:
    """Verify preflight resource/disk guards, table fingerprint mutation sensitivity, and blocking hash invariance."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE people (unique_id INT, surname VARCHAR, city VARCHAR); INSERT INTO people VALUES (1,'Smith','L'),(2,'Smith','L'),(3,'Smith','B'),(4,'Jones','M'),(5,'Jones','M')")

    # Act
    est = pred_mod.estimate_predict_resources(con, {"people": "people"}, ["l.surname = r.surname"], sample_fraction=1.0, disk_free_bytes=50 * 1024**3)

    # Assert
    assert est.estimated_pairs == 4
    assert est.projected_disk_bytes == 320
    assert est.is_feasible is True

    with pytest.raises(pred_mod.InsufficientDiskError):
        pred_mod.estimate_predict_resources(con, "people", ["l.surname = r.surname"], disk_free_bytes=500 * 1024**2, raise_if_insufficient=True)
    with patch("shutil.disk_usage", return_value=(5 * 10**11, 10**11, 4 * 10**11)):
        disk_est = pred_mod.estimate_predict_resources(con, "people", ["l.surname = r.surname"], project_dir=tmp_path)
    assert disk_est.disk_available_bytes == 4 * 10**11

    fp1 = pred_mod.compute_table_fingerprint(con, "people")
    con.execute("INSERT INTO people VALUES (6,'Brown','L')")
    fp2 = pred_mod.compute_table_fingerprint(con, "people")
    assert fp1.startswith("people:5:")
    assert fp1 != fp2

    h_ab = pred_mod.compute_blocking_hash(con, "people", ["l.surname = r.surname", "l.city = r.city"])
    h_ba = pred_mod.compute_blocking_hash(con, "people", ["l.city = r.city", "l.surname = r.surname"])
    assert len(h_ab) == 16
    assert h_ab == h_ba


def test_compute_table_fingerprint_escapes_special_identifiers(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify compute_table_fingerprint safely escapes SQL identifiers containing dots and hyphens."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute('CREATE TABLE "my-table.test" (id INT, val VARCHAR); INSERT INTO "my-table.test" VALUES (1, \'a\')')

    # Act
    fp = pred_mod.compute_table_fingerprint(con, "my-table.test")

    # Assert
    assert "my-table.test:1:" in fp


def test_compute_table_fingerprint_propagates_cancellation(ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path) -> None:
    """Verify compute_table_fingerprint and compute_blocking_hash propagate cancellation instead of raising ValueError."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE fp_can (id INT); INSERT INTO fp_can VALUES (1)")
    with ProjectStore(tmp_path / "proj_fp_can") as st:
        st.initialize_layout("FpCancel")
        ev = threading.Event()
        ev.set()
        cur: Any = CancellableCursor(con, JobContext("j_fp_can", "score_full", {}, st, ev))

        # Act & Assert
        with pytest.raises(JobCancelledException):
            pred_mod.compute_blocking_hash(cur, "fp_can", ["l.id = r.id"])

    class _InterruptOnDescribe:
        def execute(self, sql: str) -> Any:
            if sql.startswith("DESCRIBE "):
                raise duckdb.InterruptException("interrupted on DESCRIBE")
            return con.execute(sql)

    irq_con: Any = _InterruptOnDescribe()
    with pytest.raises(duckdb.InterruptException, match="interrupted on DESCRIBE"):
        pred_mod.compute_table_fingerprint(irq_con, "fp_can")
    with pytest.raises(ValueError, match="missing_fp_tbl"):
        pred_mod.compute_table_fingerprint(con, "missing_fp_tbl")


def test_normalize_rule_and_blocking_hash_preserve_empty_arrays_to_explode(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify _normalize_rule and compute_blocking_hash preserve arrays_to_explode=[] distinct from None."""
    # Arrange
    sql = "ARRAY_HAS_ANY(l.tags, r.tags)"

    # Act
    n_none = pred_mod._normalize_rule({"rule_sql": sql, "arrays_to_explode": None}, 0)
    n_empty = pred_mod._normalize_rule({"rule_sql": sql, "arrays_to_explode": []}, 0)
    n_seq = pred_mod._normalize_rule(SimpleNamespace(id="r_obj", sql_condition=sql, arrays_to_explode=("tags",)), 1)

    # Assert
    assert "arrays_to_explode" not in n_none
    assert n_empty["arrays_to_explode"] == []
    assert n_seq == {"id": "r_obj", "rule_sql": sql, "arrays_to_explode": ["tags"]}

    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE arr_tbl (unique_id BIGINT, tags VARCHAR[])")
    h_none = pred_mod.compute_blocking_hash(con, "arr_tbl", [{"rule_sql": sql, "arrays_to_explode": None}])
    h_empty = pred_mod.compute_blocking_hash(con, "arr_tbl", [{"rule_sql": sql, "arrays_to_explode": []}])
    h_tags = pred_mod.compute_blocking_hash(con, "arr_tbl", [{"rule_sql": sql, "arrays_to_explode": ["tags"]}])
    assert len({h_none, h_empty, h_tags}) == 3


def test_compute_blocking_hash_null_sql_condition_and_mapping_proxy(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify compute_blocking_hash falls back when sql_condition is None and accepts non-dict Mapping."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE tbl_m (unique_id BIGINT, surname VARCHAR); INSERT INTO tbl_m VALUES (1, 'Smith')")
    sql = "l.surname = r.surname"

    # Act
    expected = pred_mod.compute_blocking_hash(con, {"tbl_m": "tbl_m"}, [sql])
    h_rule_sql = pred_mod.compute_blocking_hash(con, MappingProxyType({"tbl_m": "tbl_m"}), [SimpleNamespace(sql_condition=None, rule_sql=sql)])
    h_sql = pred_mod.compute_blocking_hash(con, MappingProxyType({"tbl_m": "tbl_m"}), [SimpleNamespace(_engine_sql=None, sql_condition=None, sql=sql)])

    # Assert
    assert h_rule_sql == expected
    assert h_sql == expected


def test_resolve_predict_rules_and_settings_reject_null_yaml_lists_with_value_error(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify null blocking/comparisons YAML config entries raise ValueError instead of TypeError."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE norm_null_pred (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_null_pred VALUES (1, 'Smith');")

    # Act & Assert
    with pytest.raises(ValueError, match="Blocking rules are required for prediction"):
        pred_mod._resolve_predict_rules(con, {"blocking": None}, ["norm_null_pred"])
    with pytest.raises(ValueError, match="Comparisons are required for prediction"):
        pred_mod._build_predict_settings(con, None, {"comparisons": None}, "norm_null_pred", "dedupe_only", ["l.surname = r.surname"])


def test_estimate_predict_resources_reraises_cancellation_and_interrupt(ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify estimate_predict_resources re-raises cancellation/interrupt without falling back to count_table_rows."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE people (unique_id INT, surname VARCHAR); INSERT INTO people VALUES (1,'Smith'),(2,'Smith'),(3,'Jones')")
    fallback_calls = 0
    orig_count_rows = su.count_table_rows

    def _spy_count_rows(*args: Any, **kwargs: Any) -> int:
        nonlocal fallback_calls
        fallback_calls += 1
        return orig_count_rows(*args, **kwargs)

    monkeypatch.setattr(su, "count_table_rows", _spy_count_rows)

    # Act & Assert
    for err_cls in (JobCancelledException, duckdb.InterruptException):
        monkeypatch.setattr(bc, "count_comparisons", lambda cls=err_cls, **_kw: (_ for _ in ()).throw(cls("stopped")))
        with pytest.raises(err_cls, match="stopped"):
            pred_mod.estimate_predict_resources(con, {"people": con.table("people")}, ["l.surname = r.surname"])
    assert fallback_calls == 0

    with ProjectStore(tmp_path / "proj_est_cancel") as st:
        st.initialize_layout("EstCancel")
        st.set_table_count("people", 3)
        ev = threading.Event()
        cur: Any = CancellableCursor(con, JobContext("j_est", "score_full", {}, st, ev))

        def _cancel_and_wrap(**_kw: Any) -> Any:
            ev.set()
            raise RuntimeError("wrapped interrupt")

        monkeypatch.setattr(bc, "count_comparisons", _cancel_and_wrap)
        with pytest.raises(JobCancelledException):
            pred_mod.estimate_predict_resources(cur, "people", ["l.surname = r.surname"], store=st)
        with pytest.raises(JobCancelledException):
            pred_mod.estimate_predict_resources(cur, "people", ["l.surname = r.surname"], store=st)
        assert fallback_calls == 0

    monkeypatch.setattr(bc, "count_comparisons", lambda **_kw: (_ for _ in ()).throw(RuntimeError("transient error")))
    est = pred_mod.estimate_predict_resources(con, "people", ["l.surname = r.surname"])
    assert fallback_calls == 1
    assert est.estimated_pairs == 3


def test_pool_fast_path_syncs_active_blocking_hash_on_rule_revert(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify A -> B -> A blocking rule switch with mode='pool' fast path restores active_blocking_hash to bhash_a."""
    # Arrange
    with ProjectStore(tmp_path / "proj_aba") as st:
        st.initialize_layout("PoolSyncABA")
        con = st.get_duckdb_connection()
        con.execute("CREATE TABLE norm_c (unique_id BIGINT, surname VARCHAR, city VARCHAR); INSERT INTO norm_c VALUES (1,'Smith','London'),(2,'Smith','London'),(3,'Smith','Bristol'),(4,'Jones','Paris'),(5,'Jones','Paris')")
        cmp = _sn_cmp()
        rule_a = ["l.surname = r.surname"]
        rule_b = ["l.city = r.city"]
        bhash_a = pred_mod.compute_blocking_hash(con, {"norm_c": "norm_c"}, rule_a)
        bhash_b = pred_mod.compute_blocking_hash(con, {"norm_c": "norm_c"}, rule_b)
        assert bhash_a != bhash_b
        mvc_a = {"link_type": "dedupe_only", "blocking_rules_to_generate_predictions": rule_a, "comparisons": [cmp]}
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="ja", kind="score_full", status="running"),
                    Job(id="jb", kind="score_full", status="running"),
                    Job(id="ja_pool", kind="score_pool", status="running"),
                    ModelVersion(version="v1", kind="em", applied=False, threshold_weight=-15.0, settings_json=mvc_a),
                    ModelVersion(version="v2", parent_version="v1", kind="labels", applied=True, threshold_weight=-15.0, settings_json=mvc_a),
                ]
            )
            s.commit()

        # Act
        st.write_config({"blocking": rule_a, "comparisons": [cmp]})
        pred_mod.run_predict_job(JobContext("ja", "score_full", {"mode": "full", "model_version": "v1", "num_chunks": 1, "threshold": -15.0}, st, threading.Event()))
        assert st.read_config()["active_blocking_hash"] == bhash_a
        assert con.execute("SELECT COUNT(*) FROM scored_pairs").fetchone() == (4,)

        st.write_config({**st.read_config(), "blocking": rule_b})
        pred_mod.run_predict_job(JobContext("jb", "score_full", {"mode": "full", "model_version": "v1", "num_chunks": 1, "threshold": -15.0}, st, threading.Event()))
        assert st.read_config()["active_blocking_hash"] == bhash_b
        assert con.execute("SELECT COUNT(*) FROM scored_pairs").fetchone() == (2,)

        st.write_config({**st.read_config(), "blocking": rule_a})
        monkeypatch.setattr(pred_mod, "block_pairs_chunked", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("block_pairs_chunked should not run")))
        monkeypatch.setattr(pred_mod, "score_pairs_chunked", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("score_pairs_chunked should not run")))
        pred_mod.run_predict_job(JobContext("ja_pool", "score_pool", {"mode": "pool", "model_version": "v2", "pool_size": 100}, st, threading.Event()))

        # Assert
        assert st.read_config()["active_blocking_hash"] == bhash_a
        assert (st.project_dir / "pairs" / bhash_a / "pool" / "review_pool_v2.parquet").is_file()
        assert con.execute("SELECT COUNT(*) FROM scored_pairs").fetchone() == (4,)
        assert st.get_table_count("scored_pairs") == 4


def test_pool_fast_path_rebuilds_when_link_type_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify mode='pool' ignores prior review_pool from a different link_type and falls back to full block+score."""
    # Arrange
    with ProjectStore(tmp_path / "proj_lt_switch") as st:
        st.initialize_layout("LinkTypeSwitch")
        con = st.get_duckdb_connection()
        con.execute("CREATE TABLE norm_a (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_a VALUES (1,'Smith'),(2,'Smith'); CREATE TABLE norm_b (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_b VALUES (10,'Smith')")
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        st.write_config({"link_mode": "link_only", "sources": [{"name": "a"}, {"name": "b"}], "blocking": rl, "comparisons": [cmp]})
        mvc_lo = {"link_type": "link_only", "probability_two_random_records_match": 0.05, "blocking_rules_to_generate_predictions": rl, "comparisons": [cmp]}
        mvc_ld = {"link_type": "link_and_dedupe", "probability_two_random_records_match": 0.05, "blocking_rules_to_generate_predictions": rl, "comparisons": [cmp]}
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="j1", kind="score_full", status="running"),
                    Job(id="j2", kind="score_pool", status="running"),
                    Job(id="j3", kind="score_pool", status="running"),
                    ModelVersion(version="v1", kind="em", applied=False, threshold_weight=-15.0, settings_json=mvc_lo),
                    ModelVersion(version="v2", parent_version="v1", kind="labels", applied=False, threshold_weight=-15.0, settings_json=mvc_ld),
                    ModelVersion(version="v3", parent_version="v2", kind="labels", applied=True, threshold_weight=-15.0, settings_json=mvc_ld),
                ]
            )
            s.commit()

        # Act & Assert
        pred_mod.run_predict_job(JobContext("j1", "score_full", {"mode": "full", "model_version": "v1", "num_chunks": 1, "threshold": -15.0}, st, threading.Event()))
        bhash = pred_mod.compute_blocking_hash(con, {"a": "norm_a", "b": "norm_b"}, rl)
        pdir = st.project_dir / "pairs" / bhash / "pool"
        assert pq.read_metadata(pdir / "review_pool_v1.parquet").num_rows == 2

        st.write_config({**st.read_config(), "link_mode": "link_and_dedupe"})
        pred_mod.run_predict_job(JobContext("j2", "score_pool", {"mode": "pool", "model_version": "v2", "num_chunks": 1, "threshold": -15.0, "pool_size": 50}, st, threading.Event()))
        assert pq.read_metadata(pdir / "review_pool_v2.parquet").num_rows == 3

        monkeypatch.setattr(pred_mod, "block_pairs_chunked", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("block_pairs_chunked should not run")))
        pred_mod.run_predict_job(JobContext("j3", "score_pool", {"mode": "pool", "model_version": "v3", "pool_size": 50}, st, threading.Event()))
        assert pq.read_metadata(pdir / "review_pool_v3.parquet").num_rows == 3


def test_predict_preflight_preserves_rule_dicts_and_passes_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify predict_preflight filters disabled/null rules, preserves arrays_to_explode, and passes store."""
    # Arrange
    sql = "ARRAY_HAS_ANY(l.tags, r.tags)"
    with ProjectStore(tmp_path / "proj_pf") as st:
        st.initialize_layout("PreflightRules")
        con = st.get_duckdb_connection()
        con.execute("CREATE TABLE norm_a (unique_id BIGINT, tags VARCHAR[]); INSERT INTO norm_a VALUES (1, ['a']), (2, ['a'])")
        r_tags = {"rule_sql": sql, "arrays_to_explode": ["tags"]}
        r_empty = {"rule_sql": sql, "arrays_to_explode": []}
        st.write_config({"sources": [{"name": "a"}], "blocking": [{"sql": sql, "enabled": False}, {"sql": None}, r_tags, r_empty]})

        captured: list[dict[str, Any]] = []
        orig_est = pred_mod.estimate_predict_resources

        def _spy_est(*args: Any, **kwargs: Any) -> pred_mod.PredictResourceEstimate:
            captured.append(kwargs)
            return orig_est(*args, **kwargs)

        monkeypatch.setattr(predict_router, "estimate_predict_resources", _spy_est)

        # Act
        res = predict_router.predict_preflight(PreflightRequest(), store=st)

        # Assert
        assert res.is_feasible is True
        assert len(captured) == 1
        assert captured[0]["store"] is st
        assert captured[0]["rules"] == [r_tags, r_empty]

        st.write_config({"sources": [{"name": "a"}], "blocking": [{"sql": sql, "enabled": False}, {"sql": None}]})
        with pytest.raises(FuseProblemError) as exc_info:
            predict_router.predict_preflight(PreflightRequest(), store=st)
        assert exc_info.value.status_code == 422
        assert exc_info.value.code == "NO_BLOCKING_RULES"


def test_predict_preflight_fast_degree_path_and_cursor_interrupt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify >500k fast preflight path skips WITH RECURSIVE and interrupts superseded cursor."""
    # Arrange
    with ProjectStore(tmp_path / "proj_fast_pf") as st:
        st.initialize_layout("FastPreflight")
        con = st.get_duckdb_connection()
        con.execute("CREATE TABLE src_fast (unique_id BIGINT, surname VARCHAR); INSERT INTO src_fast VALUES (1,'S'),(2,'S'),(3,'S'),(4,'S'),(5,'J'),(6,'J'),(7,'B'),(8,'B')")
        con.execute("CREATE TABLE scored_pairs (unique_id_l BIGINT, unique_id_r BIGINT, match_weight DOUBLE); INSERT INTO scored_pairs VALUES (1,2,3.0),(2,3,3.0),(3,4,3.0),(5,6,3.0),(7,8,3.0),(1,5,-4.5)")
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        st.write_config({"sources": [{"name": "fast"}], "blocking": rl, "comparisons": [cmp]})

        executed_sql: list[str] = []
        orig_get_cur = st.get_duckdb_cursor

        def _spy_cur() -> Any:
            raw_cur = orig_get_cur()

            class _CurWrap:
                def execute(self, sql: str, *a: Any, **kw: Any) -> Any:
                    executed_sql.append(sql)
                    return raw_cur.execute(sql, *a, **kw)

                def __getattr__(self, name: str) -> Any:
                    return getattr(raw_cur, name)

            return _CurWrap()

        monkeypatch.setattr(st, "get_duckdb_cursor", _spy_cur)
        monkeypatch.setattr(predict_router, "_PREFLIGHT_EXACT_EDGE_LIMIT", 4)
        interrupted = 0

        class _FakePrevCur:
            def interrupt(self) -> None:
                nonlocal interrupted
                interrupted += 1

        predict_router._ACTIVE_PREFLIGHT_CURSORS[id(st)] = _FakePrevCur()

        # Act
        res_fast = predict_router.predict_preflight(PreflightRequest(threshold_match_weight=2.0), store=st)

        # Assert
        assert interrupted == 1
        assert id(st) not in predict_router._ACTIVE_PREFLIGHT_CURSORS
        assert not any("WITH RECURSIVE" in s for s in executed_sql)
        assert res_fast.pairs_above_threshold == 5
        assert res_fast.estimated_clusters is not None
        assert res_fast.estimated_clusters >= 1
        assert res_fast.estimated_singletons is not None
        assert res_fast.estimated_singletons >= 0
        assert res_fast.warning is None


def test_predict_preflight_floor_warning_and_superseded_interrupt_409(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify <-4.0 floor warning on scored_pairs and 409 PREFLIGHT_SUPERSEDED mapping on InterruptException."""
    # Arrange
    with ProjectStore(tmp_path / "proj_pf_warn") as st:
        st.initialize_layout("PreflightWarn")
        con = st.get_duckdb_connection()
        con.execute("CREATE TABLE src_fast (unique_id BIGINT, surname VARCHAR); INSERT INTO src_fast VALUES (1,'S'),(2,'S')")
        con.execute("CREATE TABLE scored_pairs (unique_id_l BIGINT, unique_id_r BIGINT, match_weight DOUBLE); INSERT INTO scored_pairs VALUES (1,2,3.0),(1,2,-4.5)")
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        st.write_config({"sources": [{"name": "fast"}], "blocking": rl, "comparisons": [cmp]})

        # Act & Assert
        assert predict_router.predict_preflight(PreflightRequest(threshold_match_weight=-4.0), store=st).warning is None
        res_warn = predict_router.predict_preflight(PreflightRequest(threshold_match_weight=-4.1), store=st)
        assert res_warn.warning == "Bulk scoring prunes pairs below -4.0; re-run Predict & Cluster at this threshold for exact counts."

        monkeypatch.setattr(predict_router, "_estimate_scored_threshold", lambda *_a, **_kw: (_ for _ in ()).throw(duckdb.InterruptException("superseded")))
        with pytest.raises(FuseProblemError) as exc_irq_sc:
            predict_router.predict_preflight(PreflightRequest(threshold_match_weight=2.0), store=st)
        assert exc_irq_sc.value.status_code == 409
        assert exc_irq_sc.value.code == "PREFLIGHT_SUPERSEDED"

        monkeypatch.setattr(predict_router, "estimate_predict_resources", lambda **_kw: (_ for _ in ()).throw(duckdb.InterruptException("superseded")))
        with pytest.raises(FuseProblemError) as exc_irq_pre:
            predict_router.predict_preflight(PreflightRequest(), store=st)
        assert exc_irq_pre.value.status_code == 409
        assert exc_irq_pre.value.code == "PREFLIGHT_SUPERSEDED"


def test_block_slice_checkpoint_row_count_numeric_part_sort_and_link_only_fallback_clamp(ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify block_slice records full num_rows, _part_k sorts numerically across >=10 parts, and link_only fallback clamps to cartesian max."""
    con = ephemeral_duckdb_con
    with ProjectStore(tmp_path / "proj_part_order") as st:
        st.initialize_layout("PartOrder")
        with st.get_sqlite_session() as s:
            s.add(Job(id="j_p12", kind="score_full", status="running"))
            s.commit()
        ctx = JobContext("j_p12", "score_full", {}, st, threading.Event())
        t12 = pa.table({"unique_id_l": list(range(12)), "unique_id_r": list(range(100, 112)), "match_weight": [1.0] * 12})
        monkeypatch.setattr(splink_predict_mod, "compute_blocked_pairs_for_chunk", lambda *_a, **kw: pq.write_table(t12, kw["output_path"]))
        bdir = tmp_path / "b12"
        sdir = tmp_path / "s12"
        p_built = pred_mod.block_pairs_chunked(con, "d", bdir, num_chunks=1, linker=MagicMock(), ctx=ctx, chunk_size=1)
        assert len(p_built) == 12
        with st.get_sqlite_session() as s:
            ckpt = s.scalar(select(JobCheckpoint).where(JobCheckpoint.job_id == "j_p12", JobCheckpoint.step == "block_slice", JobCheckpoint.chunk_key == "slice_1_of_1"))
            assert ckpt is not None
            assert ckpt.row_count == 12

        p_resumed = pred_mod.block_pairs_chunked(con, "d", bdir, num_chunks=1, linker=MagicMock(), ctx=ctx, chunk_size=1)
        assert [p.name for p in p_resumed] == [f"blocked_slice_1_part_{k}.parquet" for k in range(1, 13)]

        seen_inputs: list[str] = []

        def _fake_score(**kw: Any) -> None:
            seen_inputs.append(kw["blocked_pairs_path"].name)
            pq.write_table(t12.slice(0, 1), kw["output_path"])

        monkeypatch.setattr(splink_predict_mod, "score_blocked_pairs_chunk", _fake_score)
        scored = pred_mod.score_pairs_chunked(con, bdir, sdir, linker=MagicMock())
        assert seen_inputs == [f"blocked_slice_1_part_{k}.parquet" for k in range(1, 13)]
        assert [p.name for p in scored] == [f"scored_slice_1_part_{k}.parquet" for k in range(1, 13)]

    con.execute("CREATE TABLE lo_big (unique_id INT, sn VARCHAR); INSERT INTO lo_big SELECT i, 'S' FROM range(1, 101) t(i); CREATE TABLE lo_one (unique_id INT, sn VARCHAR); INSERT INTO lo_one VALUES (999, 'S');")
    monkeypatch.setattr(bc, "count_comparisons", lambda **_kw: (_ for _ in ()).throw(RuntimeError("boom")))
    est_lo = pred_mod.estimate_predict_resources(con, {"a": "lo_big", "b": "lo_one"}, ["l.sn = r.sn"], link_type="link_only")
    assert est_lo.estimated_pairs == 100
