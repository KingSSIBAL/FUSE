"""Unit tests for predict blocking: 1D slice blocking, uniform partitioning, fingerprints, hashes, and preflight."""

from __future__ import annotations

import dataclasses
import shutil
import tempfile
import threading
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import splink.comparison_library as cl
from hypothesis import given, settings
from hypothesis import strategies as st
from splink import SettingsCreator, block_on
from sqlalchemy import select

import fused_engine.api.routers.predict as predict_router
import fused_engine.predict as pred_mod
from fused_engine import blocking as bc
from fused_engine import sqlutil as su
from fused_engine.errors import FuseProblemError
from fused_engine.jobs.context import CancellableCursor, JobCancelledException, JobContext
from fused_engine.predict.pool import read_pool_link_type
from fused_engine.schemas import PreflightRequest
from fused_engine.splink_layer import predict as splink_predict_mod
from fused_engine.splink_layer.predict import create_splink_linker
from fused_engine.storage.models import Job, JobCheckpoint, ModelVersion
from fused_engine.storage.store import ProjectStore


def _sn_cmp() -> dict[str, Any]:
    return {
        "output_column_name": "surname",
        "comparison_levels": [
            {"sql_condition": '"surname_l" IS NULL OR "surname_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"surname_l" = "surname_r"', "m_probability": 0.9, "u_probability": 0.1},
            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
        ],
    }


def test_normalize_rule_and_input_tables_variants(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify _rule_arrays, _normalize_rule id/sql precedence, and _normalize_input_tables sequence/error paths."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE t1 (unique_id INT, sn VARCHAR); INSERT INTO t1 VALUES (1, 'A'); CREATE TABLE t2 (unique_id INT, sn VARCHAR); INSERT INTO t2 VALUES (2, 'B');"
    )

    # Act & Assert: _rule_arrays and _normalize_rule
    assert pred_mod._rule_arrays({"arrays_to_explode": "tags"}) is None
    assert pred_mod._rule_arrays({"arrays_to_explode": b"tags"}) is None
    assert pred_mod._rule_arrays({"arrays_to_explode": ["tags", "", None, "city"]}) == ["tags", "city"]
    assert pred_mod._normalize_rule("l.sn = r.sn", 1) == {"id": "rule_2", "rule_sql": "l.sn = r.sn"}
    assert pred_mod._normalize_rule({"id": "r1", "sql": "l.a = r.a"}, 0) == {"id": "r1", "rule_sql": "l.a = r.a"}
    assert pred_mod._normalize_rule({"id": "r_rs", "rule_sql": "l.a = r.a"}, 0) == {
        "id": "r_rs",
        "rule_sql": "l.a = r.a",
    }
    assert pred_mod._normalize_rule(SimpleNamespace(id=None, _engine_sql="l.b = r.b"), 2) == {
        "id": "rule_3",
        "rule_sql": "l.b = r.b",
    }
    assert pred_mod._normalize_rule(SimpleNamespace(id="r_ns", sql_condition=None, rule_sql="l.c = r.c"), 0) == {
        "id": "r_ns",
        "rule_sql": "l.c = r.c",
    }

    # Act & Assert: _normalize_input_tables
    norm_seq, tvs_seq = pred_mod._normalize_input_tables(con, ["t1", "t2"])
    assert norm_seq == {"table_0": "t1", "table_1": "t2"}
    assert tvs_seq == []

    rel_items: list[Any] = [con.table("t1")]
    norm_rel, tvs_rel = pred_mod._normalize_input_tables(con, rel_items)
    assert list(norm_rel) == ["table_0"]
    assert len(tvs_rel) == 1
    con.unregister(tvs_rel[0])

    with pytest.raises(ValueError, match="missing_tbl"):
        pred_mod._normalize_input_tables(con, ["missing_tbl"])
    with pytest.raises(TypeError, match="Unsupported input_tables"):
        pred_mod._normalize_input_tables(con, 123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Unsupported table reference"):
        pred_mod._normalize_input_tables(con, {"a": 123})  # type: ignore[dict-item]


def test_estimate_predict_resources_empty_rules_disk_fallbacks_and_bounds(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify empty rules, disk_usage fallbacks, sample_fraction bounds, and non-raising disk warnings."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE p1 (unique_id INT, sn VARCHAR); INSERT INTO p1 VALUES (1,'S'),(2,'S'),(3,'S'); CREATE TABLE p2 (unique_id INT, sn VARCHAR); INSERT INTO p2 VALUES (4,'S');"
    )

    # Act & Assert: empty / disabled rules
    empty_est = pred_mod.estimate_predict_resources(
        con, "p1", [{"sql": "l.sn = r.sn", "enabled": False}], disk_free_bytes=5 * 1024**3
    )
    assert empty_est.estimated_pairs == 0
    assert empty_est.projected_disk_bytes == 0
    assert empty_est.estimated_disk_bytes == 0
    assert empty_est.estimated_duration_s == 0.1
    assert empty_est.is_feasible is True
    assert empty_est.warning is None

    # Act & Assert: _resolve_avail_disk paths
    seen_paths: list[Path] = []

    def _spy_du(p: Any) -> Any:
        seen_paths.append(Path(p))
        return SimpleNamespace(free=123_456)

    monkeypatch.setattr(shutil, "disk_usage", _spy_du)
    assert pred_mod._resolve_avail_disk(None, None) == 123_456
    assert seen_paths == [Path.cwd()]
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: (_ for _ in ()).throw(OSError("no stat")))
    assert pred_mod._resolve_avail_disk(None, None) == 10 * 1024**3

    # Act & Assert: sample_fraction bounds and empty count_comparisons result
    seen_sprop: list[float | None] = []

    def _spy_cc(**kw: Any) -> list[Any]:
        seen_sprop.append(kw["record_sample_proportion"])
        return []

    monkeypatch.setattr(bc, "count_comparisons", _spy_cc)
    est_neg = pred_mod.estimate_predict_resources(
        con, "p1", ["l.sn = r.sn"], sample_fraction=-0.5, disk_free_bytes=5 * 1024**3
    )
    assert est_neg.estimated_pairs == 0
    assert seen_sprop == [None]

    # Act & Assert: fallback dedupe uses only first table & warning/duration formatting
    monkeypatch.setattr(bc, "count_comparisons", lambda **_kw: (_ for _ in ()).throw(RuntimeError("err")))
    est_dedupe = pred_mod.estimate_predict_resources(
        con, {"a": "p1", "b": "p2"}, ["l.sn = r.sn"], link_type="dedupe_only", disk_free_bytes=5 * 1024**3
    )
    assert est_dedupe.estimated_pairs == 3

    monkeypatch.setattr(bc, "count_comparisons", lambda **_kw: [SimpleNamespace(cumulative_pair_count=1560)])
    exact_req = 1560 * 80 + 2 * 1024**3
    ok_boundary = pred_mod.estimate_predict_resources(con, "p1", ["l.sn = r.sn"], disk_free_bytes=exact_req)
    assert ok_boundary.is_feasible is True
    assert ok_boundary.estimated_duration_s == 0.16

    low_est = pred_mod.estimate_predict_resources(
        con, "p1", ["l.sn = r.sn"], disk_free_bytes=1024**3, buffer_bytes=2 * 1024**3, bytes_per_pair=1024**3 // 10
    )
    assert low_est.is_feasible is False
    assert low_est.warning is not None
    assert "available 1.00 GB" in low_est.warning
    assert "safety buffer" in low_est.warning
    assert "2.00 GB safety buffer" in low_est.warning


def test_blocking_hash_fingerprint_and_cache_dir_variants(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify logical_name fingerprint, sequence/relation/disabled-rule hashing, hash_len=0, and cache dirs."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE tbl_fp (unique_id INT, sn VARCHAR); INSERT INTO tbl_fp VALUES (1,'S')")

    # Act & Assert: fingerprint & blocking hash
    assert pred_mod.compute_table_fingerprint(con, '"tbl_fp"', logical_name='"logical_fp"').startswith("logical_fp:1:")
    h_full = pred_mod.compute_blocking_hash(
        con, ["tbl_fp"], ["l.sn = r.sn", {"sql": "l.unique_id = r.unique_id", "enabled": False}], hash_len=0
    )
    h_en = pred_mod.compute_blocking_hash(con, ["tbl_fp"], ["l.sn = r.sn"], hash_len=0)
    assert len(h_full) == 64
    assert h_full == h_en

    h_rel = pred_mod.compute_blocking_hash(con, {"a": con.table("tbl_fp")}, ["l.sn = r.sn"], hash_len=8)
    assert len(h_rel) == 8
    assert (
        con.execute("SELECT table_name FROM information_schema.tables WHERE table_name = '_input_view_a'").fetchall()
        == []
    )

    with pytest.raises(TypeError, match="Unsupported input_tables"):
        pred_mod.compute_blocking_hash(con, 123, ["l.sn = r.sn"])  # type: ignore[arg-type]

    # Act & Assert: cache dir helpers with pairs suffix and int/str versions
    pairs_root = tmp_path / "pairs"
    assert pred_mod.get_blocking_cache_dir(pairs_root, "abc") == pairs_root.resolve() / "abc" / "blocked"
    assert pred_mod.get_scored_cache_dir(tmp_path, "abc", 3) == tmp_path.resolve() / "pairs" / "abc" / "scored" / "v3"
    assert pred_mod.get_scored_cache_dir(pairs_root, "abc", "2") == pairs_root.resolve() / "abc" / "scored" / "v2"


def test_block_pairs_chunked_2d_grid_progress_and_error_guards(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify linker guard, 2D block grid/caching, chunk_size clamp, and _report_stage_progress bounds."""
    # Arrange & Assert: missing linker
    with pytest.raises(ValueError, match="Splink Linker is required"):
        pred_mod.block_pairs_chunked(ephemeral_duckdb_con, "d", tmp_path / "no_lnk", linker=None)

    # Arrange & Assert: _block_grid variants
    assert pred_mod._block_grid(0, None, None) == ([(1, 1, 1, 1)], True)
    assert pred_mod._block_grid(4, (2, 3), None) == ([(2, 3, 1, 1)], False)
    assert pred_mod._block_grid(4, (1, 2), (2, 2)) == ([(1, 2, 2, 2)], False)

    # Arrange: 2D chunk caching must NOT return leftover 1D parts or delete them
    with ProjectStore(tmp_path / "proj_2d") as st:
        st.initialize_layout("Block2D")
        with st.get_sqlite_session() as s:
            s.add(Job(id="j2d", kind="score_full", status="running"))
            s.commit()
        ctx = JobContext("j2d", "score_full", {}, st, threading.Event())
        bdir = tmp_path / "b2d"
        bdir.mkdir(parents=True)
        part1 = bdir / "blocked_slice_1_part_1.parquet"
        t2 = pa.table({"unique_id_l": [1, 2], "unique_id_r": [3, 4], "match_weight": [1.0, 2.0]})
        pq.write_table(t2, part1)

        calls = 0

        def _fake_2d(**kw: Any) -> None:
            nonlocal calls
            calls += 1
            pq.write_table(t2, kw["output_path"])

        monkeypatch.setattr(splink_predict_mod, "compute_blocked_pairs_for_chunk", _fake_2d)

        # Act
        out1 = pred_mod.block_pairs_chunked(
            ephemeral_duckdb_con, "d", bdir, left_chunk=(1, 2), right_chunk=(2, 2), linker=MagicMock(), ctx=ctx
        )
        out2 = pred_mod.block_pairs_chunked(
            ephemeral_duckdb_con, "d", bdir, left_chunk=(1, 2), right_chunk=(2, 2), linker=MagicMock(), ctx=ctx
        )

        # Assert
        assert calls == 1
        assert out1 == [bdir / "blocked_1_2.parquet"]
        assert out2 == out1
        assert part1.is_file()
        assert not ctx.is_checkpoint_done("block_slice", "slice_1_of_2")
        assert ctx.is_checkpoint_done("block", "1_2")

        reported: list[tuple[int, int]] = []
        monkeypatch.setattr(ctx, "report_progress", lambda u, t, **_kw: reported.append((u, t)))
        pred_mod._report_stage_progress(ctx, 1, 0, 100, 500)
        pred_mod._report_stage_progress(ctx, 5, 2, 100, 500)
        assert reported == [(500, 1000)]

        # chunk_size <= 0 clamps to 1 partition per row
        p_clamp = pred_mod.block_pairs_chunked(
            ephemeral_duckdb_con, "d", tmp_path / "b_clamp", num_chunks=1, linker=MagicMock(), chunk_size=0
        )
        assert len(p_clamp) == 2


def test_predict_resource_estimate_frozen_disk_tuples_and_frac_bounds(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify frozen PredictResourceEstimate, disk_usage tuple lengths, sample_fraction bounds, and GB warning math."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE p50 (unique_id INT, sn VARCHAR); INSERT INTO p50 SELECT i, 'S' FROM range(1, 51) t(i);")
    est0 = pred_mod.PredictResourceEstimate(1, 2, 0.3, 4, True)
    with pytest.raises(dataclasses.FrozenInstanceError):
        est0.estimated_pairs = 9  # type: ignore[misc]
    assert est0.estimated_disk_bytes == 2
    assert est0.is_feasible is True

    # Act & Assert: _resolve_avail_disk 4-tuple, 2-tuple fallback, and non-tuple int
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: (100, 20, 777, 999))
    assert pred_mod._resolve_avail_disk(None, None) == 777
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: (100, 20))
    assert pred_mod._resolve_avail_disk(None, None) == 10 * 1024**3
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: 555)
    assert pred_mod._resolve_avail_disk(None, None) == 555

    # Act & Assert: _fallback_est_pairs 50 * 20 = 1000 < 1225
    monkeypatch.setattr(bc, "count_comparisons", lambda **_kw: (_ for _ in ()).throw(RuntimeError("boom")))
    assert pred_mod._fallback_est_pairs(con, {"p50": "p50"}, None, "dedupe_only") == 1000

    # Act & Assert: sample_fraction 0.0, 1.0, 1.5, default 0.05, and multi-result cumulative [-1]
    seen_sprop: list[float | None] = []

    def _spy_cc(**kw: Any) -> list[Any]:
        seen_sprop.append(kw["record_sample_proportion"])
        return [SimpleNamespace(cumulative_pair_count=10), SimpleNamespace(cumulative_pair_count=50_005_000)]

    monkeypatch.setattr(bc, "count_comparisons", _spy_cc)
    for sf in (0.0, 1.0, 1.5):
        pred_mod.estimate_predict_resources(
            con, {"r": con.table("p50")}, ["l.sn = r.sn"], sample_fraction=sf, disk_free_bytes=10**12
        )
    est_def = pred_mod.estimate_predict_resources(con, "p50", ["l.sn = r.sn"], disk_free_bytes=10**12)
    assert seen_sprop == [None, None, None, 0.05]
    assert est_def.estimated_pairs == 50_005_000
    assert est_def.estimated_duration_s == 5000.5
    assert (
        con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '_fuse_preflight_rel_%'"
        ).fetchall()
        == []
    )

    # Fractional GB warning kills all / gb operator mutants and default buffer_bytes=2GiB
    monkeypatch.setattr(bc, "count_comparisons", lambda **_kw: [SimpleNamespace(cumulative_pair_count=3)])
    gib = 1024**3
    warn_est = pred_mod.estimate_predict_resources(
        con,
        "p50",
        ["l.sn = r.sn"],
        disk_free_bytes=int(1.5 * gib),
        buffer_bytes=int(1.2 * gib),
        bytes_per_pair=int(0.2 * gib),
    )
    assert warn_est.warning is not None
    assert "available 1.50 GB, required 1.80 GB (projected 0.60 GB + 1.20 GB safety buffer)." in warn_est.warning
    assert (
        pred_mod.estimate_predict_resources(
            con, "p50", ["l.sn = r.sn"], disk_free_bytes=2 * gib + 100, bytes_per_pair=100
        ).is_feasible
        is False
    )


def test_blocking_hash_fingerprint_exact_and_cache_dir_comparisons(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify full fingerprint string, _rsql fallbacks, hash_len=1, and non-interned pairs dir checks."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE tbl_ex (unique_id INTEGER, sn VARCHAR); INSERT INTO tbl_ex VALUES (1, 'S')")

    # Act & Assert
    assert (
        pred_mod.compute_table_fingerprint(con, '"tbl_ex"', logical_name='"log_ex"')
        == "log_ex:1:unique_id:INTEGER;sn:VARCHAR"
    )
    h_dict_rs = pred_mod.compute_blocking_hash(con, ["tbl_ex"], [{"rule_sql": "l.sn = r.sn"}], hash_len=1)
    h_obj_eng = pred_mod.compute_blocking_hash(
        con,
        ["tbl_ex"],
        [SimpleNamespace(_engine_sql="l.sn = r.sn", sql_condition="l.unique_id = r.unique_id")],
        hash_len=1,
    )
    assert len(h_dict_rs) == 1
    assert h_dict_rs == h_obj_eng

    non_interned_pairs = tmp_path / "".join(["pa", "irs"])
    assert pred_mod.get_blocking_cache_dir(non_interned_pairs, "h1") == non_interned_pairs.resolve() / "h1" / "blocked"
    assert (
        pred_mod.get_blocking_cache_dir(tmp_path / "aaa", "h1")
        == tmp_path.resolve() / "aaa" / "pairs" / "h1" / "blocked"
    )
    assert (
        pred_mod.get_blocking_cache_dir(tmp_path / "zzz", "h1")
        == tmp_path.resolve() / "zzz" / "pairs" / "h1" / "blocked"
    )
    assert (
        pred_mod.get_scored_cache_dir(non_interned_pairs, "h1", "v1")
        == non_interned_pairs.resolve() / "h1" / "scored" / "v1"
    )


def test_block_slice_caching_grid_and_progress_exact(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _cached_block_files edge cases, _block_grid 2D indexing, _report_stage_progress math, and exact slice counts."""
    # Arrange
    con = ephemeral_duckdb_con
    assert pred_mod._block_grid(2, (1, 2), (2, 3)) == ([(1, 2, 2, 3)], False)

    with ProjectStore(tmp_path / "proj_blk_ex") as st:
        st.initialize_layout("BlkEx")
        with st.get_sqlite_session() as s:
            s.add(Job(id="jb_ex", kind="score_full", status="running"))
            s.commit()
        ctx = JobContext("jb_ex", "score_full", {}, st, threading.Event())

        bdir = tmp_path / "b_ex"
        bdir.mkdir()
        target = bdir / "blocked_1_2.parquet"
        part = bdir / "blocked_slice_1_part_1.parquet"
        part.write_bytes(b"")
        ctx.record_checkpoint("block", "1_2", str(bdir), 1, 1)
        assert pred_mod._cached_block_files(ctx, False, 2, "slice_1_of_1", "1_2", target, [part]) is None
        part.write_bytes(b"x")
        assert pred_mod._cached_block_files(ctx, False, 2, "slice_1_of_1", "1_2", target, [part]) == [part]
        target.write_bytes(b"x")
        assert pred_mod._cached_block_files(ctx, False, 2, "slice_1_of_1", "1_2", target, [part]) == [target]

        # _report_stage_progress clamping and linear interpolation
        events: list[tuple[int, int]] = []
        monkeypatch.setattr(ctx, "report_progress", lambda u, t, **_kw: events.append((u, t)))
        pred_mod._report_stage_progress(ctx, -1, 10, 100, 500)
        pred_mod._report_stage_progress(ctx, 5, 10, 100, 500)
        assert events == [(100, 1000), (300, 1000)]

        # 2-slice fixed (100, 500) progress range, overwrite=True, and num_rows == chunk_size skips partitioning
        t2 = pa.table({"unique_id_l": [1, 2], "unique_id_r": [3, 4], "match_weight": [1.0, 2.0]})
        seen_ow: list[bool] = []

        def _fake_blk(**kw: Any) -> None:
            seen_ow.append(bool(kw["overwrite"]))
            pq.write_table(t2, kw["output_path"])

        monkeypatch.setattr(splink_predict_mod, "compute_blocked_pairs_for_chunk", _fake_blk)
        monkeypatch.setattr(
            pred_mod,
            "_write_slice_partitions",
            lambda *_a, **_kw: (_ for _ in ()).throw(
                AssertionError("should not partition when num_rows == chunk_size")
            ),
        )
        events.clear()
        out = pred_mod.block_pairs_chunked(
            con, "d", tmp_path / "b_exact_ps", num_chunks=2, linker=MagicMock(), ctx=ctx, chunk_size=2
        )
        assert [p.name for p in out] == ["blocked_slice_1_part_1.parquet", "blocked_slice_2_part_1.parquet"]
        assert seen_ow == [True, True]
        assert events == [(300, 1000), (500, 1000)]

        # Default num_chunks=1
        out_def = pred_mod.block_pairs_chunked(con, "d", tmp_path / "b_def_nc", linker=MagicMock())
        assert [p.name for p in out_def] == ["blocked_slice_1_part_1.parquet"]


def test_block_pairs_chunked_1d_slice_and_uniform_partitioning(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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
        link_type="dedupe_only",
        probability_two_random_records_match=0.01,
        comparisons=[cl.ExactMatch("first_name"), cl.ExactMatch("surname"), cl.ExactMatch("city")],
        blocking_rules_to_generate_predictions=[block_on("surname")],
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
        monkeypatch.setattr(
            splink_predict_mod,
            "compute_blocked_pairs_for_chunk",
            lambda *a, **kw: pq.write_table(t7, kw.get("output_path") or a[3]),
        )
        parts = pred_mod.block_pairs_chunked(
            con, "d", tmp_path / "bp", num_chunks=1, left_chunk=(1, 1), right_chunk=(1, 1), linker=MagicMock(), ctx=ctx
        )
        assert [pq.read_metadata(p).num_rows for p in parts] == [3, 3, 1]
        assert ctx.is_checkpoint_done("block_slice", "slice_1_of_1")


def test_block_pairs_chunked_unlinks_stale_partitions_on_recompute_and_resumes(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify slice recomputation unlinks stale partitions and resumes cleanly after cancellation."""
    # Arrange
    con = ephemeral_duckdb_con
    monkeypatch.setattr(pred_mod, "BLOCKING_PARTITION_SIZE", 2)
    with ProjectStore(tmp_path / "proj_stale_parts") as st:
        st.initialize_layout("StaleParts")
        with st.get_sqlite_session() as s:
            s.add_all(
                [Job(id="jb1", kind="score_full", status="running"), Job(id="jb2", kind="score_full", status="running")]
            )
            s.commit()

        bdir = tmp_path / "b_stale"
        t5 = pa.table({"unique_id_l": range(5), "unique_id_r": range(10, 15), "match_weight": [1.0] * 5})
        t1 = pa.table({"unique_id_l": [0], "unique_id_r": [10], "match_weight": [2.0]})

        monkeypatch.setattr(
            splink_predict_mod,
            "compute_blocked_pairs_for_chunk",
            lambda *_a, **kw: pq.write_table(t5, kw["output_path"]),
        )
        p_initial = pred_mod.block_pairs_chunked(
            con,
            "d",
            bdir,
            num_chunks=1,
            linker=MagicMock(),
            ctx=JobContext("jb1", "score_full", {}, st, threading.Event()),
        )
        assert [p.name for p in p_initial] == [
            "blocked_slice_1_part_1.parquet",
            "blocked_slice_1_part_2.parquet",
            "blocked_slice_1_part_3.parquet",
        ]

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
        assert [p.name for p in sorted(bdir.glob("blocked_slice_1_part_*.parquet"))] == [
            "blocked_slice_1_part_1.parquet"
        ]

        can_ev.clear()
        monkeypatch.setattr(
            splink_predict_mod,
            "compute_blocked_pairs_for_chunk",
            lambda *_a, **kw: pq.write_table(t1, kw["output_path"]),
        )
        resumed = pred_mod.block_pairs_chunked(con, "d", bdir, num_chunks=2, linker=MagicMock(), ctx=ctx2)
        assert [p.name for p in resumed] == ["blocked_slice_1_part_1.parquet", "blocked_slice_2_part_1.parquet"]


def test_block_pairs_chunked_mid_batch_error_unlinks_partial_and_tmp_files(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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
        monkeypatch.setattr(
            splink_predict_mod,
            "compute_blocked_pairs_for_chunk",
            lambda *_a, **kw: pq.write_table(t5, kw["output_path"]),
        )
        monkeypatch.setattr(su, "replace_atomic", _fail_second_batch)
        ctx = JobContext("jb_can", "score_full", {}, st, batch_ev)

        # Act & Assert
        with pytest.raises(OSError, match="disk full mid-batch"):
            pred_mod.block_pairs_chunked(ephemeral_duckdb_con, "d", bdir_err, num_chunks=1, linker=MagicMock(), ctx=ctx)
        assert list(bdir_err.glob("*.parquet")) == []
        assert list(bdir_err.glob("*.tmp*")) == []


def test_block_and_score_chunked_without_ctx_reexecute_existing_outputs(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify direct calls with ctx=None do not skip execution when prior output files exist."""
    # Arrange
    bdir = tmp_path / "b_no_ctx"
    sdir = tmp_path / "s_no_ctx"
    t1 = pa.table({"unique_id_l": [0], "unique_id_r": [10], "match_weight": [2.0]})
    counts = {"b": 0, "s": 0}

    def _write_and_inc(kind: str, out: Path) -> None:
        pq.write_table(t1, out)
        counts[kind] += 1

    monkeypatch.setattr(
        splink_predict_mod, "compute_blocked_pairs_for_chunk", lambda *_a, **kw: _write_and_inc("b", kw["output_path"])
    )
    monkeypatch.setattr(
        splink_predict_mod, "score_blocked_pairs_chunk", lambda *_a, **kw: _write_and_inc("s", kw["output_path"])
    )

    # Act
    pred_mod.block_pairs_chunked(ephemeral_duckdb_con, "d", bdir, num_chunks=1, linker=MagicMock(), ctx=None)
    pred_mod.block_pairs_chunked(ephemeral_duckdb_con, "d", bdir, num_chunks=1, linker=MagicMock(), ctx=None)
    pred_mod.score_pairs_chunked(
        ephemeral_duckdb_con,
        bdir,
        sdir,
        linker=MagicMock(),
        ctx=None,
        blocked_files=[bdir / "blocked_slice_1_part_1.parquet"],
    )
    pred_mod.score_pairs_chunked(
        ephemeral_duckdb_con,
        bdir,
        sdir,
        linker=MagicMock(),
        ctx=None,
        blocked_files=[bdir / "blocked_slice_1_part_1.parquet"],
    )

    # Assert
    assert counts["b"] == 2
    assert counts["s"] == 2


def test_estimate_predict_resources_fingerprint_and_blocking_hash(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify preflight resource/disk guards, table fingerprint mutation sensitivity, and blocking hash invariance."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE people (unique_id INT, surname VARCHAR, city VARCHAR); INSERT INTO people VALUES (1,'Smith','L'),(2,'Smith','L'),(3,'Smith','B'),(4,'Jones','M'),(5,'Jones','M')"
    )

    # Act
    est = pred_mod.estimate_predict_resources(
        con, {"people": "people"}, ["l.surname = r.surname"], sample_fraction=1.0, disk_free_bytes=50 * 1024**3
    )

    # Assert
    assert est.estimated_pairs == 4
    assert est.projected_disk_bytes == 320
    assert est.is_feasible is True

    with pytest.raises(pred_mod.InsufficientDiskError):
        pred_mod.estimate_predict_resources(
            con, "people", ["l.surname = r.surname"], disk_free_bytes=500 * 1024**2, raise_if_insufficient=True
        )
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


def test_compute_table_fingerprint_propagates_cancellation(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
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


def test_normalize_rule_and_blocking_hash_preserve_empty_arrays_to_explode(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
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


def test_compute_blocking_hash_null_sql_condition_and_mapping_proxy(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify compute_blocking_hash falls back when sql_condition is None and accepts non-dict Mapping."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE tbl_m (unique_id BIGINT, surname VARCHAR); INSERT INTO tbl_m VALUES (1, 'Smith')")
    sql = "l.surname = r.surname"

    # Act
    expected = pred_mod.compute_blocking_hash(con, {"tbl_m": "tbl_m"}, [sql])
    h_rule_sql = pred_mod.compute_blocking_hash(
        con, MappingProxyType({"tbl_m": "tbl_m"}), [SimpleNamespace(sql_condition=None, rule_sql=sql)]
    )
    h_sql = pred_mod.compute_blocking_hash(
        con, MappingProxyType({"tbl_m": "tbl_m"}), [SimpleNamespace(_engine_sql=None, sql_condition=None, sql=sql)]
    )

    # Assert
    assert h_rule_sql == expected
    assert h_sql == expected


def test_resolve_predict_rules_and_settings_reject_null_yaml_lists_with_value_error(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify null blocking/comparisons YAML config entries raise ValueError instead of TypeError."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE norm_null_pred (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_null_pred VALUES (1, 'Smith');"
    )

    # Act & Assert
    with pytest.raises(ValueError, match="Blocking rules are required for prediction"):
        pred_mod._resolve_predict_rules(con, {"blocking": None}, ["norm_null_pred"])
    with pytest.raises(ValueError, match="Comparisons are required for prediction"):
        pred_mod._build_predict_settings(
            con, None, {"comparisons": None}, "norm_null_pred", "dedupe_only", ["l.surname = r.surname"]
        )
    mv_ret = SimpleNamespace(
        settings_json={
            "comparisons": [_sn_cmp()],
            "retain_matching_columns": True,
            "retain_intermediate_calculation_columns": True,
        }
    )
    built = pred_mod._build_predict_settings(
        con,
        mv_ret,  # type: ignore[arg-type]
        {},
        "norm_null_pred",
        "dedupe_only",
        ["l.surname = r.surname"],
    )
    assert built["retain_matching_columns"] is False
    assert built["retain_intermediate_calculation_columns"] is False


def test_estimate_predict_resources_reraises_cancellation_and_interrupt(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify estimate_predict_resources re-raises cancellation/interrupt without falling back to count_table_rows."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE people (unique_id INT, surname VARCHAR); INSERT INTO people VALUES (1,'Smith'),(2,'Smith'),(3,'Jones')"
    )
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
        st.update_table_count("people", 3)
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


def test_pool_fast_path_syncs_active_blocking_hash_on_rule_revert(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify A -> B -> A blocking rule switch with mode='pool' fast path restores active_blocking_hash to bhash_a."""
    # Arrange
    with ProjectStore(tmp_path / "proj_aba") as st:
        st.initialize_layout("PoolSyncABA")
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE norm_c (unique_id BIGINT, surname VARCHAR, city VARCHAR); INSERT INTO norm_c VALUES (1,'Smith','London'),(2,'Smith','London'),(3,'Smith','Bristol'),(4,'Jones','Paris'),(5,'Jones','Paris')"
        )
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
                    ModelVersion(
                        version="v2",
                        parent_version="v1",
                        kind="labels",
                        applied=True,
                        threshold_weight=-15.0,
                        settings_json=mvc_a,
                    ),
                ]
            )
            s.commit()

        # Act
        st.write_config({"blocking": rule_a, "comparisons": [cmp]})
        pred_mod.run_predict_job(
            JobContext(
                "ja",
                "score_full",
                {"mode": "full", "model_version": "v1", "num_chunks": 1, "threshold": -15.0},
                st,
                threading.Event(),
            )
        )
        assert st.read_config()["active_blocking_hash"] == bhash_a
        assert con.execute("SELECT COUNT(*) FROM scored_pairs").fetchone() == (4,)
        assert {"surname_l", "surname_r", "gamma_surname", "bf_surname"}.isdisjoint(
            su.describe_cols(con, "scored_pairs")
        )

        st.write_config({**st.read_config(), "blocking": rule_b})
        pred_mod.run_predict_job(
            JobContext(
                "jb",
                "score_full",
                {"mode": "full", "model_version": "v1", "num_chunks": 1, "threshold": -15.0},
                st,
                threading.Event(),
            )
        )
        assert st.read_config()["active_blocking_hash"] == bhash_b
        assert con.execute("SELECT COUNT(*) FROM scored_pairs").fetchone() == (2,)

        st.write_config({**st.read_config(), "blocking": rule_a})
        monkeypatch.setattr(
            pred_mod,
            "block_pairs_chunked",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("block_pairs_chunked should not run")),
        )
        monkeypatch.setattr(
            pred_mod,
            "score_pairs_chunked",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("score_pairs_chunked should not run")),
        )
        pred_mod.run_predict_job(
            JobContext(
                "ja_pool",
                "score_pool",
                {"mode": "pool", "model_version": "v2", "pool_size": 100},
                st,
                threading.Event(),
            )
        )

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
        con.execute(
            "CREATE TABLE norm_a (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_a VALUES (1,'Smith'),(2,'Smith'); CREATE TABLE norm_b (unique_id BIGINT, surname VARCHAR); INSERT INTO norm_b VALUES (10,'Smith')"
        )
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        st.write_config(
            {"link_mode": "link_only", "sources": [{"name": "a"}, {"name": "b"}], "blocking": rl, "comparisons": [cmp]}
        )
        mvc_lo = {
            "link_type": "link_only",
            "probability_two_random_records_match": 0.05,
            "blocking_rules_to_generate_predictions": rl,
            "comparisons": [cmp],
        }
        mvc_ld = {
            "link_type": "link_and_dedupe",
            "probability_two_random_records_match": 0.05,
            "blocking_rules_to_generate_predictions": rl,
            "comparisons": [cmp],
        }
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="j1", kind="score_full", status="running"),
                    Job(id="j2", kind="score_pool", status="running"),
                    Job(id="j3", kind="score_pool", status="running"),
                    ModelVersion(version="v1", kind="em", applied=False, threshold_weight=-15.0, settings_json=mvc_lo),
                    ModelVersion(
                        version="v2",
                        parent_version="v1",
                        kind="labels",
                        applied=False,
                        threshold_weight=-15.0,
                        settings_json=mvc_ld,
                    ),
                    ModelVersion(
                        version="v3",
                        parent_version="v2",
                        kind="labels",
                        applied=True,
                        threshold_weight=-15.0,
                        settings_json=mvc_ld,
                    ),
                ]
            )
            s.commit()

        # Act & Assert
        pred_mod.run_predict_job(
            JobContext(
                "j1",
                "score_full",
                {"mode": "full", "model_version": "v1", "num_chunks": 1, "threshold": -15.0},
                st,
                threading.Event(),
            )
        )
        bhash = pred_mod.compute_blocking_hash(con, {"a": "norm_a", "b": "norm_b"}, rl)
        pdir = st.project_dir / "pairs" / bhash / "pool"
        assert pq.read_metadata(pdir / "review_pool_v1.parquet").num_rows == 2

        st.write_config({**st.read_config(), "link_mode": "link_and_dedupe"})
        bhash_ld = pred_mod.compute_blocking_hash(con, {"a": "norm_a", "b": "norm_b"}, rl, link_type="link_and_dedupe")
        assert bhash_ld != bhash
        pdir_ld = st.project_dir / "pairs" / bhash_ld / "pool"
        pred_mod.run_predict_job(
            JobContext(
                "j2",
                "score_pool",
                {"mode": "pool", "model_version": "v2", "num_chunks": 1, "threshold": -15.0, "pool_size": 50},
                st,
                threading.Event(),
            )
        )
        assert pq.read_metadata(pdir_ld / "review_pool_v2.parquet").num_rows == 3

        monkeypatch.setattr(
            pred_mod,
            "block_pairs_chunked",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("block_pairs_chunked should not run")),
        )
        pred_mod.run_predict_job(
            JobContext(
                "j3", "score_pool", {"mode": "pool", "model_version": "v3", "pool_size": 50}, st, threading.Event()
            )
        )
        assert pq.read_metadata(pdir_ld / "review_pool_v3.parquet").num_rows == 3


def test_predict_preflight_preserves_rule_dicts_and_passes_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify predict_preflight filters disabled/null rules, preserves arrays_to_explode, and passes store."""
    # Arrange
    sql = "ARRAY_HAS_ANY(l.tags, r.tags)"
    with ProjectStore(tmp_path / "proj_pf") as st:
        st.initialize_layout("PreflightRules")
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE norm_a (unique_id BIGINT, tags VARCHAR[]); INSERT INTO norm_a VALUES (1, ['a']), (2, ['a'])"
        )
        r_tags = {"rule_sql": sql, "arrays_to_explode": ["tags"]}
        r_empty = {"rule_sql": sql, "arrays_to_explode": []}
        st.write_config(
            {"sources": [{"name": "a"}], "blocking": [{"sql": sql, "enabled": False}, {"sql": None}, r_tags, r_empty]}
        )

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


def test_predict_preflight_fast_degree_path_and_cursor_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify >500k fast preflight path skips WITH RECURSIVE and interrupts superseded cursor."""
    # Arrange
    with ProjectStore(tmp_path / "proj_fast_pf") as st:
        st.initialize_layout("FastPreflight")
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE src_fast (unique_id BIGINT, surname VARCHAR); INSERT INTO src_fast VALUES (1,'S'),(2,'S'),(3,'S'),(4,'S'),(5,'J'),(6,'J'),(7,'B'),(8,'B')"
        )
        con.execute(
            "CREATE TABLE scored_pairs (unique_id_l BIGINT, unique_id_r BIGINT, match_weight DOUBLE); INSERT INTO scored_pairs VALUES (1,2,3.0),(2,3,3.0),(3,4,3.0),(5,6,3.0),(7,8,3.0),(1,5,-4.5)"
        )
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


def test_predict_preflight_floor_warning_and_superseded_interrupt_409(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify <-4.0 floor warning on scored_pairs and 409 PREFLIGHT_SUPERSEDED mapping on InterruptException."""
    # Arrange
    with ProjectStore(tmp_path / "proj_pf_warn") as st:
        st.initialize_layout("PreflightWarn")
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE src_fast (unique_id BIGINT, surname VARCHAR); INSERT INTO src_fast VALUES (1,'S'),(2,'S')"
        )
        con.execute(
            "CREATE TABLE scored_pairs (unique_id_l BIGINT, unique_id_r BIGINT, match_weight DOUBLE); INSERT INTO scored_pairs VALUES (1,2,3.0),(1,2,-4.5)"
        )
        cmp = _sn_cmp()
        rl = ["l.surname = r.surname"]
        st.write_config({"sources": [{"name": "fast"}], "blocking": rl, "comparisons": [cmp]})

        # Act & Assert
        assert predict_router.predict_preflight(PreflightRequest(threshold_match_weight=-4.0), store=st).warning is None
        res_warn = predict_router.predict_preflight(PreflightRequest(threshold_match_weight=-4.1), store=st)
        assert (
            res_warn.warning
            == "Bulk scoring prunes pairs below -4.0; re-run Predict & Cluster at this threshold for exact counts."
        )

        monkeypatch.setattr(
            predict_router,
            "_estimate_scored_threshold",
            lambda *_a, **_kw: (_ for _ in ()).throw(duckdb.InterruptException("superseded")),
        )
        with pytest.raises(FuseProblemError) as exc_irq_sc:
            predict_router.predict_preflight(PreflightRequest(threshold_match_weight=2.0), store=st)
        assert exc_irq_sc.value.status_code == 409
        assert exc_irq_sc.value.code == "PREFLIGHT_SUPERSEDED"

        monkeypatch.setattr(
            predict_router,
            "estimate_predict_resources",
            lambda **_kw: (_ for _ in ()).throw(duckdb.InterruptException("superseded")),
        )
        with pytest.raises(FuseProblemError) as exc_irq_pre:
            predict_router.predict_preflight(PreflightRequest(), store=st)
        assert exc_irq_pre.value.status_code == 409
        assert exc_irq_pre.value.code == "PREFLIGHT_SUPERSEDED"


def test_block_slice_checkpoint_row_count_numeric_part_sort_and_link_only_fallback_clamp(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify block_slice records full num_rows, _part_k sorts numerically across >=10 parts, and link_only fallback clamps to cartesian max."""
    con = ephemeral_duckdb_con
    with ProjectStore(tmp_path / "proj_part_order") as st:
        st.initialize_layout("PartOrder")
        with st.get_sqlite_session() as s:
            s.add(Job(id="j_p12", kind="score_full", status="running"))
            s.commit()
        ctx = JobContext("j_p12", "score_full", {}, st, threading.Event())
        t12 = pa.table(
            {"unique_id_l": list(range(12)), "unique_id_r": list(range(100, 112)), "match_weight": [1.0] * 12}
        )
        monkeypatch.setattr(
            splink_predict_mod,
            "compute_blocked_pairs_for_chunk",
            lambda *_a, **kw: pq.write_table(t12, kw["output_path"]),
        )
        bdir = tmp_path / "b12"
        sdir = tmp_path / "s12"
        p_built = pred_mod.block_pairs_chunked(con, "d", bdir, num_chunks=1, linker=MagicMock(), ctx=ctx, chunk_size=1)
        assert len(p_built) == 12
        with st.get_sqlite_session() as s:
            ckpt = s.scalar(
                select(JobCheckpoint).where(
                    JobCheckpoint.job_id == "j_p12",
                    JobCheckpoint.step == "block_slice",
                    JobCheckpoint.chunk_key == "slice_1_of_1",
                )
            )
            assert ckpt is not None
            assert ckpt.row_count == 12

        p_resumed = pred_mod.block_pairs_chunked(
            con, "d", bdir, num_chunks=1, linker=MagicMock(), ctx=ctx, chunk_size=1
        )
        assert [p.name for p in p_resumed] == [f"blocked_slice_1_part_{k}.parquet" for k in range(1, 13)]

        seen_inputs: list[str] = []

        def _fake_score(**kw: Any) -> None:
            seen_inputs.append(kw["blocked_pairs_path"].name)
            pq.write_table(t12.slice(0, 1), kw["output_path"])

        monkeypatch.setattr(splink_predict_mod, "score_blocked_pairs_chunk", _fake_score)
        scored = pred_mod.score_pairs_chunked(con, bdir, sdir, linker=MagicMock())
        assert seen_inputs == [f"blocked_slice_1_part_{k}.parquet" for k in range(1, 13)]
        assert [p.name for p in scored] == [f"scored_slice_1_part_{k}.parquet" for k in range(1, 13)]

    con.execute(
        "CREATE TABLE lo_big (unique_id INT, sn VARCHAR); INSERT INTO lo_big SELECT i, 'S' FROM range(1, 101) t(i); CREATE TABLE lo_one (unique_id INT, sn VARCHAR); INSERT INTO lo_one VALUES (999, 'S');"
    )
    monkeypatch.setattr(bc, "count_comparisons", lambda **_kw: (_ for _ in ()).throw(RuntimeError("boom")))
    est_lo = pred_mod.estimate_predict_resources(
        con, {"a": "lo_big", "b": "lo_one"}, ["l.sn = r.sn"], link_type="link_only"
    )
    assert est_lo.estimated_pairs == 100


def test_write_slice_partitions_bounds_arrow_batches_to_250k_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _write_slice_partitions caps iter_batches to 250_000 rows while preserving exact partition sizes and cleanup on error."""
    assert pred_mod.PARTITION_ARROW_BATCH_SIZE == 250_000
    seen_batch_sizes: list[int] = []
    orig_iter = pq.ParquetFile.iter_batches

    def _spy_iter(self: pq.ParquetFile, batch_size: int = 65536, **kwargs: Any) -> Any:
        seen_batch_sizes.append(int(batch_size))
        return orig_iter(self, batch_size=batch_size, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", _spy_iter)
    monkeypatch.setattr(pred_mod, "PARTITION_ARROW_BATCH_SIZE", 2)

    out_dir = tmp_path / "part_bound"
    out_dir.mkdir()
    src_pq = out_dir / "blocked_1_1.parquet"
    t11 = pa.table({"unique_id_l": list(range(11)), "unique_id_r": list(range(100, 111)), "match_weight": [1.5] * 11})
    pq.write_table(t11, src_pq)

    parts = pred_mod._write_slice_partitions(src_pq, out_dir, slice_idx=1, psize=5, ctx=None)
    assert seen_batch_sizes == [2]
    assert [p.name for p in parts] == [
        "blocked_slice_1_part_1.parquet",
        "blocked_slice_1_part_2.parquet",
        "blocked_slice_1_part_3.parquet",
    ]
    assert [pq.read_metadata(p).num_rows for p in parts] == [5, 5, 1]
    assert not src_pq.exists()
    assert list(out_dir.glob("*.tmp*")) == []
    combined = pa.concat_tables([pq.read_table(p) for p in parts])
    assert combined.column("unique_id_l").to_pylist() == list(range(11))
    assert pq.read_metadata(parts[0]).row_group(0).column(0).compression == "ZSTD"

    # Cancellation mid-partition closes the ParquetWriter and unlinks .tmp_* cleanly on Windows
    src_cancel = out_dir / "blocked_2_1.parquet"
    pq.write_table(t11, src_cancel)
    can_ev = threading.Event()
    with ProjectStore(tmp_path / "proj_part_can") as st:
        st.initialize_layout("PartCan")
        ctx = JobContext("j_pc", "score_full", {}, st, can_ev)
        checks = 0
        orig_check = ctx.check_cancelled

        def _cancel_on_second_batch() -> None:
            nonlocal checks
            checks += 1
            if checks == 2:
                can_ev.set()
            orig_check()

        monkeypatch.setattr(ctx, "check_cancelled", _cancel_on_second_batch)
        with pytest.raises(JobCancelledException):
            pred_mod._write_slice_partitions(src_cancel, out_dir, slice_idx=2, psize=5, ctx=ctx)
    assert not src_cancel.exists()
    assert list(out_dir.glob("blocked_slice_2_*")) == []


def test_write_slice_partitions_boundaries_and_missing_target_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify exact partition sizing across batch boundaries (>256 psize, partial batch accumulation, and missing-file abort cleanup)."""
    out_dir = tmp_path / "part_bounds"
    out_dir.mkdir()

    # psize=300 (>256 small-int cache) across 200-row batches checks written >= psize and non-empty batch Remainder
    monkeypatch.setattr(pred_mod, "PARTITION_ARROW_BATCH_SIZE", 200)
    pq_301 = out_dir / "b301.parquet"
    pq.write_table(
        pa.table({"unique_id_l": list(range(301)), "unique_id_r": list(range(301)), "match_weight": [1.0] * 301}),
        pq_301,
    )
    parts_301 = pred_mod._write_slice_partitions(pq_301, out_dir, slice_idx=3, psize=300, ctx=None)
    assert [pq.read_metadata(p).num_rows for p in parts_301] == [300, 1]

    # batch_cap=5 > psize=3 exercises offset>0 in-batch slicing (else 0 vs 1/-1 and >>)
    monkeypatch.setattr(pred_mod, "PARTITION_ARROW_BATCH_SIZE", 5)
    pq_7 = out_dir / "b7.parquet"
    pq.write_table(
        pa.table({"unique_id_l": list(range(7)), "unique_id_r": list(range(7)), "match_weight": [1.0] * 7}), pq_7
    )
    parts_7 = pred_mod._write_slice_partitions(pq_7, out_dir, slice_idx=4, psize=3, ctx=None)
    assert [pq.read_metadata(p).num_rows for p in parts_7] == [3, 3, 1]

    # batch_cap=3, psize=4, 5 rows exercises psize - state.written (4 - 3 = 1 vs 4 ^ 3 = 7)
    monkeypatch.setattr(pred_mod, "PARTITION_ARROW_BATCH_SIZE", 3)
    pq_5 = out_dir / "b5.parquet"
    pq.write_table(
        pa.table({"unique_id_l": list(range(5)), "unique_id_r": list(range(5)), "match_weight": [1.0] * 5}), pq_5
    )
    parts_5 = pred_mod._write_slice_partitions(pq_5, out_dir, slice_idx=5, psize=4, ctx=None)
    assert [pq.read_metadata(p).num_rows for p in parts_5] == [4, 1]

    # Missing part file during abort (after state init) and missing target during ParquetFile open (state is None) preserve original error
    monkeypatch.setattr(pred_mod, "PARTITION_ARROW_BATCH_SIZE", 1)
    pq_abort = out_dir / "b_abort.parquet"
    pq.write_table(pa.table({"unique_id_l": [1, 2], "unique_id_r": [1, 2], "match_weight": [1.0, 1.0]}), pq_abort)
    with ProjectStore(tmp_path / "proj_abort_missing") as st:
        st.initialize_layout("AbortMissing")
        ctx = JobContext("j_am", "score_full", {}, st, threading.Event())
        seen_checks = 0

        def _unlink_part_and_abort() -> None:
            nonlocal seen_checks
            seen_checks += 1
            if seen_checks == 2:
                (out_dir / "blocked_slice_6_part_1.parquet").unlink(missing_ok=True)
                raise RuntimeError("abort_after_unlink")

        monkeypatch.setattr(ctx, "check_cancelled", _unlink_part_and_abort)
        with pytest.raises(RuntimeError, match="abort_after_unlink"):
            pred_mod._write_slice_partitions(pq_abort, out_dir, slice_idx=6, psize=1, ctx=ctx)

    pq_open_fail = out_dir / "b_open_fail.parquet"
    pq_open_fail.write_bytes(b"bad")

    def _fail_open(path: Path) -> Any:
        path.unlink(missing_ok=True)
        raise RuntimeError("open_boom")

    monkeypatch.setattr(pq, "ParquetFile", _fail_open)
    with pytest.raises(RuntimeError, match="open_boom"):
        pred_mod._write_slice_partitions(pq_open_fail, out_dir, slice_idx=7, psize=1, ctx=None)


def test_partition_writer_state_flush_and_row_group_invariants(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _PartitionWriterState defaults, row_group_size=122880, >= psize flush, and flush None guards."""
    out_dir = tmp_path / "pws_unit"
    out_dir.mkdir()
    tbl = pa.table({"unique_id_l": [1, 2, 3, 4], "unique_id_r": [10, 20, 30, 40], "match_weight": [1.0] * 4})
    pfiles: list[Path] = []
    state = pred_mod._PartitionWriterState(out_dir, slice_idx=8, psize=2, schema=tbl.schema, pfiles=pfiles)
    assert state.written == 0

    rg_sizes: list[int | None] = []
    orig_write_batch = pq.ParquetWriter.write_batch

    def _spy_write_batch(self: pq.ParquetWriter, batch: Any, row_group_size: int | None = None) -> None:
        rg_sizes.append(row_group_size)
        orig_write_batch(self, batch, row_group_size=row_group_size)

    monkeypatch.setattr(pq.ParquetWriter, "write_batch", _spy_write_batch)
    state.write_slice(tbl.slice(0, 3).to_batches()[0])
    assert state.writer is None
    assert rg_sizes == [122880]
    assert len(pfiles) == 1

    state.write_slice(tbl.slice(3, 1).to_batches()[0])
    assert state.pt is not None
    assert len(state.pt.name.split(".tmp_")[1].split(".")[0]) == 8
    saved_pt, saved_pp = state.pt, state.pp
    state.pt = None
    state.flush()
    assert state.writer is not None
    state.pt, state.pp = saved_pt, None
    state.flush()
    assert state.writer is not None
    state.pp = saved_pp
    state.flush()
    assert len(pfiles) == 2


def test_write_slice_partitions_batch_cap_and_slice_lengths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify batch_cap=max(1, min(psize, ...)) for psize=1 and exact offset/length slicing."""
    out_dir = tmp_path / "pws_cap"
    out_dir.mkdir()
    tbl = pa.table({"unique_id_l": [1, 2, 3, 4, 5], "unique_id_r": [10, 20, 30, 40, 50], "match_weight": [1.0] * 5})
    monkeypatch.setattr(pred_mod, "PARTITION_ARROW_BATCH_SIZE", 10)
    seen_caps: list[int] = []
    orig_iter = pq.ParquetFile.iter_batches

    def _spy_iter_cap(self: pq.ParquetFile, batch_size: int = 65536, **kwargs: Any) -> Any:
        seen_caps.append(int(batch_size))
        return orig_iter(self, batch_size=batch_size, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", _spy_iter_cap)
    pq_one = out_dir / "one.parquet"
    pq.write_table(tbl.slice(0, 2), pq_one)
    pred_mod._write_slice_partitions(pq_one, out_dir, slice_idx=9, psize=1, ctx=None)
    assert seen_caps == [1]

    real_batch5 = tbl.to_batches()[0]
    slice_calls: list[tuple[int, int]] = []

    class _CheckedBatch:
        num_rows = 5

        def slice(self, offset: int, length: int) -> pa.RecordBatch:
            assert offset + length <= self.num_rows
            slice_calls.append((offset, length))
            return real_batch5.slice(offset, length)

    class _FakePF:
        def __init__(self, _path: Path) -> None:
            self.schema_arrow = tbl.schema

        def __enter__(self) -> _FakePF:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def iter_batches(self, batch_size: int = 65536) -> list[_CheckedBatch]:
            del batch_size
            return [_CheckedBatch()]

    monkeypatch.setattr(pq, "ParquetFile", _FakePF)
    pq_chk = out_dir / "chk.parquet"
    pq_chk.write_bytes(b"stub")
    parts_chk = pred_mod._write_slice_partitions(pq_chk, out_dir, slice_idx=10, psize=3, ctx=None)
    assert slice_calls == [(0, 3), (3, 2)]
    assert [pq.read_metadata(p).num_rows for p in parts_chk] == [3, 2]


def _read_pair_tuples(paths: list[Path]) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for p in paths:
        tbl = pq.read_table(p)
        pairs.extend(zip(tbl.column("join_key_l").to_pylist(), tbl.column("join_key_r").to_pylist(), strict=True))
    return pairs


@given(
    records=st.lists(
        st.tuples(st.integers(min_value=0, max_value=4), st.integers(min_value=0, max_value=3)), min_size=4, max_size=24
    ),
    num_chunks=st.integers(min_value=1, max_value=5),
    chunk_size=st.integers(min_value=2, max_value=12),
)
@settings(deadline=None)
def test_prop_1d_slice_partitioning_exact_disjoint_union(
    records: list[tuple[int, int]], num_chunks: int, chunk_size: int
) -> None:
    """Property: 1D slice blocking (B=1..5) partitions unpartitioned blocked pairs with exact union and zero duplicates."""
    with tempfile.TemporaryDirectory() as td, duckdb.connect(":memory:") as con:
        tmp_dir = Path(td)
        con.execute("CREATE TABLE prop_people (unique_id BIGINT, k1 VARCHAR, k2 VARCHAR)")
        con.executemany(
            "INSERT INTO prop_people VALUES (?, ?, ?)",
            [(idx, f"a_{k1}", f"b_{k2}") for idx, (k1, k2) in enumerate(records, start=1)],
        )
        sc = SettingsCreator(
            link_type="dedupe_only",
            probability_two_random_records_match=0.05,
            comparisons=[cl.ExactMatch("k1"), cl.ExactMatch("k2")],
            blocking_rules_to_generate_predictions=[block_on("k1"), block_on("k2")],
        )
        linker = create_splink_linker(con, {"prop_people": "prop_people"}, sc, tmp_dir / "splink")
        full_pq = tmp_dir / "unpartitioned.parquet"
        splink_predict_mod.compute_blocked_pairs_for_chunk(linker, (1, 1), (1, 1), full_pq)
        expected_list = _read_pair_tuples([full_pq])
        expected_set = set(expected_list)
        assert len(expected_list) == len(expected_set)

        slice_sets: list[set[tuple[int, int]]] = []
        total_slice_rows = 0
        for slice_idx in range(1, num_chunks + 1):
            sp = tmp_dir / f"raw_slice_{slice_idx}.parquet"
            splink_predict_mod.compute_blocked_pairs_for_chunk(linker, (slice_idx, num_chunks), (1, 1), sp)
            sp_list = _read_pair_tuples([sp])
            sp_set = set(sp_list)
            assert len(sp_list) == len(sp_set)
            total_slice_rows += len(sp_list)
            slice_sets.append(sp_set)

        for i, s_i in enumerate(slice_sets):
            for s_j in slice_sets[i + 1 :]:
                assert s_i.isdisjoint(s_j)
        assert total_slice_rows == len(expected_set)
        assert set().union(*slice_sets) == expected_set

        part_paths = pred_mod.block_pairs_chunked(
            con, "prop_people", tmp_dir / "chunked", num_chunks=num_chunks, linker=linker, chunk_size=chunk_size
        )
        part_list = _read_pair_tuples(part_paths)
        assert len(part_list) == len(expected_set)
        assert set(part_list) == expected_set


def test_blocking_hash_link_type_2d_slice_partitions_jk_precedence_and_prune(tmp_path: Path) -> None:
    """Verify P2-A6-01, P9-A6-01, PA1-A6-03, PA2-A6-04, and PA4-A6-02 in predict.py and review.py."""
    import fused_engine.review as rev_mod

    with duckdb.connect(":memory:") as con:
        con.execute("CREATE TABLE a (unique_id VARCHAR, surname VARCHAR); INSERT INTO a VALUES ('1', 'S'), ('2', 'S')")
        con.execute("CREATE TABLE b (unique_id VARCHAR, surname VARCHAR); INSERT INTO b VALUES ('1', 'S'), ('2', 'S')")
        tbls_2 = {"a": "a", "b": "b"}
        rules = ["l.surname = r.surname"]
        h_def = pred_mod.compute_blocking_hash(con, tbls_2, rules)
        h_lo = pred_mod.compute_blocking_hash(con, tbls_2, rules, link_type="link_only")
        h_ld = pred_mod.compute_blocking_hash(con, tbls_2, rules, link_type="link_and_dedupe")
        h_do = pred_mod.compute_blocking_hash(con, tbls_2, rules, link_type="dedupe_only")
        assert h_def == h_lo
        assert len({h_lo, h_ld, h_do}) == 3
        assert pred_mod.compute_blocking_hash(con, {"a": "a"}, rules) == pred_mod.compute_blocking_hash(
            con, {"a": "a"}, rules, link_type="dedupe_only"
        )
        assert pred_mod.compute_blocking_hash(
            con, {"a": "a"}, rules, link_type="link_and_dedupe"
        ) == pred_mod.compute_blocking_hash(con, {"a": "a"}, rules)

        # PA1-A6-03: multi_source _jk_expr prioritizes concat(source_dataset, ':', uid) even when join_key_l exists
        jk_sql = pred_mod._jk_expr(
            ["join_key_l", "source_dataset_l", "unique_id_l"],
            {"join_key_l": "join_key_l", "source_dataset_l": "source_dataset_l", "unique_id_l": "unique_id_l"},
            "l",
            multi_source=True,
        )
        assert jk_sql.startswith("concat(")

        # PA4-A6-02: review.py ignores .parquet directories cleanly
        fake_pq_dir = tmp_path / "dir_trap.parquet"
        fake_pq_dir.mkdir()
        real_pq = tmp_path / "real_pool.parquet"
        pq.write_table(pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [0.2]}), real_pq)
        sampled = rev_mod.sample_review_batch_cte(
            con, [str(fake_pq_dir), str(real_pq)], batch_size=2, threshold_weight=0.0, seed=42, dedup_pairs=True
        )
        assert len(sampled) == 1

    # PA2-A6-04 + PA4-A6-02: _prune_stale_pair_files deletes stale files, preserves active chunks, and ignores .parquet directories
    sdir = tmp_path / "scored_prune"
    sdir.mkdir()
    keep_f = sdir / "scored_0.parquet"
    stale_f = sdir / "scored_1.parquet"
    dir_f = sdir / "scored_2.parquet"
    pq.write_table(pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [1.0]}), keep_f)
    pq.write_table(pa.table({"unique_id_l": ["3"], "unique_id_r": ["4"], "match_weight": [1.0]}), stale_f)
    dir_f.mkdir()
    pred_mod._prune_stale_pair_files(tmp_path / "missing_bdir", [], sdir, [keep_f])
    assert keep_f.is_file()
    assert not stale_f.exists()
    assert dir_f.is_dir()


def test_2d_slice_partition_overflow_preserves_siblings_and_skips_1d_ckpt(tmp_path: Path) -> None:
    """Verify P9-A6-01: 2D chunk overflow writes blocked_slice_{i}_{j}_part_*.parquet without overwriting siblings."""
    with ProjectStore(tmp_path / "proj_2d_part") as st:
        st.initialize_layout("Part2D")
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE p2d (unique_id BIGINT, k VARCHAR); INSERT INTO p2d VALUES (1,'x'),(2,'x'),(3,'x'),(4,'x'),(5,'x'),(6,'x')"
        )
        sc = SettingsCreator(
            link_type="dedupe_only",
            probability_two_random_records_match=0.05,
            comparisons=[cl.ExactMatch("k")],
            blocking_rules_to_generate_predictions=[block_on("k")],
        )
        linker = create_splink_linker(con, {"p2d": "p2d"}, sc, tmp_path / "splink_2d")
        out_2d = tmp_path / "blocked_2d"
        out_2d.mkdir()
        sibling_1d = out_2d / "blocked_slice_1_part_1.parquet"
        pq.write_table(pa.table({"join_key_l": [99], "join_key_r": [100]}), sibling_1d)
        (out_2d / "blocked_slice_1_2_part_99.parquet").mkdir()
        ctx = JobContext("j_2d", "score_full", {}, st, threading.Event())
        with st.get_sqlite_session() as s:
            s.add(Job(id="j_2d", kind="score_full", status="running"))
            s.commit()

        parts_2d = pred_mod.block_pairs_chunked(
            con, "p2d", out_2d, left_chunk=(1, 1), right_chunk=(1, 2), chunk_size=2, linker=linker, ctx=ctx
        )
        assert all(p.name.startswith("blocked_slice_1_1_part_") for p in parts_2d)
        assert sibling_1d.is_file()
        assert pq.read_metadata(sibling_1d).num_rows == 1
        assert ctx.is_checkpoint_done("block", "1_1") is True
        assert ctx.is_checkpoint_done("block_slice", "slice_1_of_1") is False

        resumed_2d = pred_mod.block_pairs_chunked(
            con, "p2d", out_2d, left_chunk=(1, 1), right_chunk=(1, 2), chunk_size=2, linker=linker, ctx=ctx
        )
        assert [p.name for p in resumed_2d] == [p.name for p in parts_2d]


def test_m03_review_pool_pair_id_tiebreaker_and_l01_atomic_link_type(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify M-03 deterministic pair_id tie-breaker in generate_review_pool and L-01 atomic write_pool_link_type."""
    con = ephemeral_duckdb_con
    rows = [
        {
            "source_dataset_l": "a",
            "unique_id_l": "1",
            "source_dataset_r": "b",
            "unique_id_r": "1",
            "match_weight": 1.5,
            "match_probability": 0.74,
        },
        {
            "source_dataset_l": "a",
            "unique_id_l": "1",
            "source_dataset_r": "c",
            "unique_id_r": "1",
            "match_weight": 1.5,
            "match_probability": 0.74,
        },
    ]
    sc_fwd = tmp_path / "scored_fwd.parquet"
    sc_rev = tmp_path / "scored_rev.parquet"
    pq.write_table(pa.Table.from_pylist(rows), sc_fwd)
    pq.write_table(pa.Table.from_pylist(list(reversed(rows))), sc_rev)

    pool_fwd = pred_mod.generate_review_pool(con, [sc_fwd], tmp_path / "pool_fwd.parquet", pool_size=2, seed=42)
    pool_rev = pred_mod.generate_review_pool(con, [sc_rev], tmp_path / "pool_rev.parquet", pool_size=2, seed=42)
    got_fwd = con.execute(
        f"SELECT pair_id, source_dataset_l, source_dataset_r FROM read_parquet({su.sql_str(pool_fwd)})"
    ).fetchall()
    got_rev = con.execute(
        f"SELECT pair_id, source_dataset_l, source_dataset_r FROM read_parquet({su.sql_str(pool_rev)})"
    ).fetchall()
    assert len(got_fwd) == 2
    assert got_fwd == got_rev

    pool_file = tmp_path / "pool_atomic.parquet"
    con.execute(f"COPY (SELECT 1::BIGINT AS pair_id) TO {su.sql_str(pool_file)} (FORMAT PARQUET)")
    pred_mod.write_pool_link_type(pool_file, "link_only", seed=42)
    assert read_pool_link_type(pool_file) == ("link_only", 42)
    assert not pool_file.with_suffix(".link_type").exists()
    assert list(tmp_path.glob("*.tmp")) == []

    monkeypatch.setattr(su, "replace_atomic", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("disk full")))
    pred_mod.write_pool_link_type(pool_file, "link_and_dedupe", seed=99)
    assert read_pool_link_type(pool_file) == ("link_only", 42)
    assert not pool_file.with_suffix(".link_type").exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_f079_estimate_predict_resources_uses_calibration_and_honors_override(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify F-079: estimate_predict_resources reads cfg['calibration'] / governor.calibrate_hardware() while honoring explicit bytes_per_pair."""
    from fused_engine.governor import CalibrationResult, MemoryGovernor

    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE p_cal (unique_id INT, sn VARCHAR); INSERT INTO p_cal VALUES (1,'A'),(2,'A');")
    monkeypatch.setattr(bc, "count_comparisons", lambda **_kw: [SimpleNamespace(cumulative_pair_count=200_000)])

    gov = MemoryGovernor()
    monkeypatch.setattr(
        gov,
        "calibrate_hardware",
        lambda *_a, **_kw: CalibrationResult(
            pairs_per_sec=100_000.0, bytes_per_pair=48.0, duration_ms=1.0, calibrated_at="2026-12-07T00:00:00Z"
        ),
    )
    persisted_store = SimpleNamespace(
        governor=gov, read_config=lambda: {"calibration": {"bytes_per_pair": 64.0, "pairs_per_sec": 50_000.0}}
    )
    est_persisted = pred_mod.estimate_predict_resources(
        con, "p_cal", ["l.sn = r.sn"], disk_free_bytes=10**12, store=persisted_store
    )
    assert est_persisted.projected_disk_bytes == 200_000 * 64
    assert est_persisted.estimated_duration_s == pytest.approx(4.0)

    # Explicit bytes_per_pair override wins over calibration while duration still uses calibrated pairs_per_sec
    est_override = pred_mod.estimate_predict_resources(
        con, "p_cal", ["l.sn = r.sn"], disk_free_bytes=10**12, bytes_per_pair=120, store=persisted_store
    )
    assert est_override.projected_disk_bytes == 200_000 * 120
    assert est_override.estimated_duration_s == pytest.approx(4.0)

    # Missing or invalid persisted calibration falls back to store.governor.calibrate_hardware()
    live_cal_store = SimpleNamespace(
        governor=gov, read_config=lambda: {"calibration": {"bytes_per_pair": -5, "pairs_per_sec": True}}
    )
    est_live = pred_mod.estimate_predict_resources(
        con, "p_cal", ["l.sn = r.sn"], disk_free_bytes=10**12, store=live_cal_store
    )
    assert est_live.projected_disk_bytes == 200_000 * 48
    assert est_live.estimated_duration_s == pytest.approx(2.0)

    # Duck-typed store with calibrate_hardware only (no resolve_calibration_rates)
    duck_gov = SimpleNamespace(calibrate_hardware=lambda: SimpleNamespace(bytes_per_pair=32.0, pairs_per_sec=25_000.0))
    duck_store = SimpleNamespace(governor=duck_gov, read_config=dict)
    est_duck = pred_mod.estimate_predict_resources(
        con, "p_cal", ["l.sn = r.sn"], disk_free_bytes=10**12, store=duck_store
    )
    assert est_duck.projected_disk_bytes == 200_000 * 32
    assert est_duck.estimated_duration_s == pytest.approx(8.0)

    # Store with governor=None falls back cleanly to defaults without raising
    no_gov_store = SimpleNamespace(governor=None, read_config=dict)
    est_nogov = pred_mod.estimate_predict_resources(
        con, "p_cal", ["l.sn = r.sn"], disk_free_bytes=10**12, store=no_gov_store
    )
    assert est_nogov.projected_disk_bytes > 0
    assert est_nogov.estimated_duration_s > 0

    # Duck-typed governor with persisted calibration must NOT call calibrate_hardware(); partial persisted MUST call it
    cal_calls = 0

    def _track_cal() -> Any:
        nonlocal cal_calls
        cal_calls += 1
        return SimpleNamespace(bytes_per_pair=32.0, pairs_per_sec=25_000.0)

    no_cal_store = SimpleNamespace(
        governor=SimpleNamespace(calibrate_hardware=_track_cal),
        read_config=lambda: {"calibration": {"bytes_per_pair": 40.0, "pairs_per_sec": 100_000.0}},
    )
    est_nocal = pred_mod.estimate_predict_resources(
        con, "p_cal", ["l.sn = r.sn"], disk_free_bytes=10**12, store=no_cal_store
    )
    assert est_nocal.projected_disk_bytes == 200_000 * 40
    assert est_nocal.estimated_duration_s == pytest.approx(2.0)
    assert cal_calls == 0

    partial_store = SimpleNamespace(
        governor=SimpleNamespace(calibrate_hardware=_track_cal),
        read_config=lambda: {"calibration": {"bytes_per_pair": 40.0}},
    )
    est_partial = pred_mod.estimate_predict_resources(
        con, "p_cal", ["l.sn = r.sn"], disk_free_bytes=10**12, store=partial_store
    )
    assert est_partial.projected_disk_bytes == 200_000 * 40
    assert est_partial.estimated_duration_s == pytest.approx(8.0)
    assert cal_calls == 1

    # Custom resolve_calibration_rates-only governor takes the direct delegate branch
    custom_gov_store = SimpleNamespace(
        governor=SimpleNamespace(resolve_calibration_rates=lambda _p: (77.0, 200_000.0)), read_config=dict
    )
    est_custom = pred_mod.estimate_predict_resources(
        con, "p_cal", ["l.sn = r.sn"], disk_free_bytes=10**12, store=custom_gov_store
    )
    assert est_custom.projected_disk_bytes == 200_000 * 77
    assert est_custom.estimated_duration_s == pytest.approx(1.0)


def test_pool_link_type_matches_lexicographic_mismatch(tmp_path: Path) -> None:
    """Verify pool link_type comparison catches stored > expected mismatch."""
    assert read_pool_link_type(tmp_path / "missing_lt.parquet") is None
    pq_lt = tmp_path / "lt_cmp.parquet"
    pq.write_table(pa.Table.from_pylist([{"pair_id": 1}]), pq_lt)
    pred_mod.write_pool_link_type(pq_lt, "link_only", seed=42)
    assert pred_mod._pool_link_type_matches(pq_lt, "dedupe_only", seed=42) is False
    assert pred_mod._pool_link_type_matches(pq_lt, "link_only", seed=42) is True


def test_metablock_union_input_src_and_mode_resolution(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify metablock SQL union projection, input view creation, source col resolution, and filter modes."""
    import fused_engine.predict.metablock as mb_mod
    from fused_engine.splink_layer.slt_scoring import drop_temp_views

    con = ephemeral_duckdb_con
    con.execute(
        'CREATE TABLE tbl_mb_u (alpha INT, "SOURCE_DATASET" VARCHAR, zeta VARCHAR); '
        "CREATE TABLE tbl_only_sd (source_dataset VARCHAR);"
    )
    assert (
        mb_mod._mb_union_select(con, "src_a", "tbl_mb_u")
        == 'SELECT \'src_a\' AS source_dataset, "alpha", "zeta" FROM "tbl_mb_u"'
    )
    assert (
        mb_mod._mb_union_select(con, "src_b", "tbl_only_sd") == "SELECT 'src_b' AS source_dataset FROM \"tbl_only_sd\""
    )

    tvs1: list[str] = []
    assert mb_mod._prepare_metablocking_input(con, {"a": "tbl_mb_u"}, tvs1) == ("tbl_mb_u", None)
    assert tvs1 == []
    tvs2: list[str] = []
    vn2, sc2 = mb_mod._prepare_metablocking_input(con, {"a": "tbl_mb_u", "b": "tbl_mb_u"}, tvs2)
    assert sc2 == "source_dataset"
    assert len(tvs2) == 1
    drop_temp_views(con, tvs2)
    assert vn2.startswith("_fuse_mb_in_")

    assert mb_mod._resolve_mb_src_cols(["source_dataset_l", "source_dataset_r"], None) == (
        "source_dataset_l",
        "source_dataset_r",
    )
    assert mb_mod._resolve_mb_src_cols(["origin_l", "origin_r"], "  Origin  ") == ("origin_l", "origin_r")
    assert mb_mod._resolve_mb_src_cols(["origin_l"], "origin") is None
    assert mb_mod._resolve_mb_src_cols(["source_dataset_l", "source_dataset_r"], "   ") == (
        "source_dataset_l",
        "source_dataset_r",
    )

    assert mb_mod._mb_filter_mode(["source_dataset_l", "source_dataset_r"], has_src=False) == "uid"
    assert mb_mod._mb_filter_mode(["source_dataset_l", "source_dataset_r"], has_src=True) == "src_uid"
    assert mb_mod._mb_filter_mode(["join_key_l", "join_key_r"], has_src=True) == "join_key"
    assert mb_mod._mb_filter_mode(["join_key_l"], has_src=True) == "uid"
    assert mb_mod._mb_filter_mode(["unique_id_l", "unique_id_r"], has_src=True) == "uid"


def test_metablock_detect_custom_src_and_sql_builders(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify _detect_custom_src_col edge cases and symmetrized/semi-join SQL builders across modes."""
    import fused_engine.predict.metablock as mb_mod

    con = ephemeral_duckdb_con
    bf = tmp_path / "custom_src.parquet"
    pq.write_table(
        pa.table(
            {
                "other": ["x"],
                "_l": ["a"],
                "_r": ["b"],
                "a_bad_l": ["nope"],
                "a_bad_r": ["a"],
                "my_uid_l": ["a"],
                "my_uid_r": ["b"],
                "Origin_Col_l": ["a"],
                "Origin_Col_r": ["b"],
            }
        ),
        bf,
    )
    bf_rev = tmp_path / "custom_src_rev.parquet"
    pq.write_table(pa.table({"Origin_Col_l": ["a"], "Origin_Col_r": ["nope"]}), bf_rev)
    bf_null = tmp_path / "custom_src_null.parquet"
    pq.write_table(
        pa.table(
            {"Origin_Col_l": pa.array([None], type=pa.string()), "Origin_Col_r": pa.array([None], type=pa.string())}
        ),
        bf_null,
    )

    cols = list(pq.read_schema(bf).names)
    uid_pref = "my_" + "uid"
    assert mb_mod._detect_custom_src_col(con, bf, cols, preferred_uid=uid_pref, known_sources=set()) is None
    assert (
        mb_mod._detect_custom_src_col(con, bf, cols, preferred_uid=uid_pref, known_sources={"a", "b"}) == "Origin_Col"
    )
    assert (
        mb_mod._detect_custom_src_col(
            con, bf_rev, ["Origin_Col_l", "Origin_Col_r"], preferred_uid=None, known_sources={"a", "b"}
        )
        is None
    )
    assert (
        mb_mod._detect_custom_src_col(
            con, bf_null, ["Origin_Col_l", "Origin_Col_r"], preferred_uid=None, known_sources={"a", "b"}
        )
        is None
    )

    m_src = "".join(["src_", "uid"])
    m_jk = "".join(["join_", "key"])
    m_uid = "".join(["ui", "d"])
    assert "source_dataset_l AS VARCHAR" in mb_mod._symmetrized_mb_select_sql("mb_t", m_src)
    assert "-__-" in mb_mod._symmetrized_mb_select_sql("mb_t", m_jk)
    assert "source_dataset" not in mb_mod._symmetrized_mb_select_sql("mb_t", m_uid)

    pred_jk = mb_mod._mb_join_predicate(["join_key_l", "join_key_r"], preferred_uid=None, mode=m_jk)
    assert "m.jk_l" in pred_jk
    assert "m.jk_r" in pred_jk
    pred_src = mb_mod._mb_join_predicate(
        ["source_dataset_l", "source_dataset_r", "custom_id_l", "custom_id_r"], preferred_uid="custom_id", mode=m_src
    )
    assert 'CAST(b."custom_id_l" AS VARCHAR) = m.ul' in pred_src
    assert 'CAST(b."custom_id_r" AS VARCHAR) = m.ur' in pred_src
    assert 'CAST(b."source_dataset_l" AS VARCHAR) = m.sl' in pred_src
    assert 'CAST(b."source_dataset_r" AS VARCHAR) = m.sr' in pred_src
    pred_uid = mb_mod._mb_join_predicate(
        ["source_dataset_l", "source_dataset_r", "unique_id_l", "unique_id_r"], preferred_uid=None, mode=m_uid
    )
    assert "m.sl" not in pred_uid

    fsql = mb_mod.build_metablocking_filter_sql(
        bf, "mb_t", ["unique_id_l", "unique_id_r"], preferred_uid=None, has_src=False
    )
    assert "INNER JOIN _mb_pairs AS m" in fsql
    semi_nosrc = mb_mod._canonical_mb_semi_join_sql(
        bf,
        "mb_t",
        ["source_dataset_l", "source_dataset_r", "unique_id_l", "unique_id_r"],
        preferred_uid=None,
        has_src=False,
    )
    assert 'b."source_dataset_l"' not in semi_nosrc.split(" ON ", 1)[1]
    semi_src = mb_mod._canonical_mb_semi_join_sql(
        bf,
        "mb_t",
        ["source_dataset_l", "source_dataset_r", "unique_id_l", "unique_id_r"],
        preferred_uid=None,
        has_src=True,
    )
    assert 'b."source_dataset_l"' in semi_src.split(" ON ", 1)[1]
    assert 'b."source_dataset_r"' in semi_src.split(" ON ", 1)[1]
    semi_jk = mb_mod._canonical_mb_semi_join_sql(
        bf, "mb_t", ["join_key_l", "join_key_r"], preferred_uid=None, has_src=True
    )
    assert 'b."join_key_l"' in semi_jk


def test_metablock_chunk_cache_and_passthrough(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _is_metablock_chunk_cached and _copy_passthrough_blocked_files."""
    import os
    import time

    import fused_engine.predict.metablock as mb_mod

    raw_f = tmp_path / "raw_mb.parquet"
    pq.write_table(pa.table({"unique_id_l": [1], "unique_id_r": [2]}), raw_f)
    assert mb_mod._is_metablock_chunk_cached(None, raw_f, raw_f) is False

    with ProjectStore(tmp_path / "proj_mb_cache") as st:
        st.initialize_layout("MbCache")
        with st.get_sqlite_session() as s:
            s.add(Job(id="j_mb_c", kind="score_full", status="running"))
            s.commit()
        ctx = JobContext("j_mb_c", "score_full", {}, st, threading.Event())
        tgt_f = tmp_path / "tgt_mb.parquet"
        pq.write_table(pa.table({"unique_id_l": [1], "unique_id_r": [2]}), tgt_f)
        ctx.record_checkpoint("metablock_chunk", tgt_f.name, str(tgt_f), 1, 1)
        ns = raw_f.stat().st_mtime_ns
        os.utime(tgt_f, ns=(ns, ns))
        assert mb_mod._is_metablock_chunk_cached(ctx, tgt_f, raw_f) is True

        os.utime(tgt_f, ns=(ns - 10_000_000, ns - 10_000_000))
        assert mb_mod._is_metablock_chunk_cached(ctx, tgt_f, raw_f) is False

        fake_ctx: Any = type(
            "_FakeCtx", (), {"check_cancelled": lambda _s: None, "is_checkpoint_done": lambda _s, *_a: True}
        )()
        with monkeypatch.context() as mp:
            mp.setattr(su, "is_valid_parquet", lambda _p: True)
            tgt_f.write_bytes(b"")
            os.utime(tgt_f, ns=(ns, ns))
            assert mb_mod._is_metablock_chunk_cached(fake_ctx, tgt_f, raw_f) is False
            tgt_f.write_bytes(b"x")
            os.utime(tgt_f, ns=(ns, ns))
            assert mb_mod._is_metablock_chunk_cached(fake_ctx, tgt_f, raw_f) is True

        nest_out = tmp_path / "mb_n1" / "mb_n2" / "copied.parquet"
        out_noctx = mb_mod._copy_passthrough_blocked_files([(raw_f, raw_f), (raw_f, nest_out)], None)
        assert out_noctx == [raw_f, nest_out]
        assert nest_out.is_file()

        nest_out2 = tmp_path / "mb_n1" / "mb_n2" / "copied2.parquet"
        with monkeypatch.context() as mp:
            mp.setattr(time, "perf_counter", iter([10.0, 11.5]).__next__)
            mb_mod._copy_passthrough_blocked_files([(raw_f, nest_out2)], ctx)
        with st.get_sqlite_session() as s:
            ck = s.scalar(
                select(JobCheckpoint).where(
                    JobCheckpoint.job_id == "j_mb_c",
                    JobCheckpoint.step == "metablock_chunk",
                    JobCheckpoint.chunk_key == "copied2.parquet",
                )
            )
            assert ck is not None
            assert ck.duration_ms == 1500

        with pytest.raises(FileNotFoundError):
            mb_mod._copy_passthrough_blocked_files(
                [(tmp_path / "no_such_raw.parquet", tmp_path / "fail.parquet")], None
            )


def test_metablock_filter_pending_chunks_branches(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _filter_pending_mb_chunks custom source detection, checkpoint guard, and cancellation."""
    import time

    import fused_engine.predict.metablock as mb_mod

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE OR REPLACE TABLE mb_pairs_tbl AS SELECT 'a' AS source_dataset_l, 1::BIGINT AS unique_id_l, 'b' AS source_dataset_r, 2::BIGINT AS unique_id_r"
    )
    rf_src = tmp_path / "rf_src.parquet"
    rf_jk = tmp_path / "rf_jk.parquet"
    rf_cust = tmp_path / "rf_cust.parquet"
    pq.write_table(
        pa.table({"source_dataset_l": ["a"], "unique_id_l": [1], "source_dataset_r": ["b"], "unique_id_r": [2]}), rf_src
    )
    pq.write_table(pa.table({"join_key_l": ["a-__-1"], "join_key_r": ["b-__-2"]}), rf_jk)
    pq.write_table(pa.table({"origin_l": ["a"], "unique_id_l": [1], "origin_r": ["b"], "unique_id_r": [2]}), rf_cust)

    with ProjectStore(tmp_path / "proj_mb_filt") as st:
        st.initialize_layout("MbFilt")
        with st.get_sqlite_session() as s:
            s.add(Job(id="j_mb_f", kind="score_full", status="running"))
            s.commit()
        ctx = JobContext("j_mb_f", "score_full", {}, st, threading.Event())

        mb_mod._filter_pending_mb_chunks(
            con,
            [(rf_src, tmp_path / "o_noctx.parquet")],
            "mb_pairs_tbl",
            uid_col="unique_id",
            has_src=True,
            record_ckpt=True,
            ctx=None,
        )
        with monkeypatch.context() as mp:
            mp.setattr(
                mb_mod,
                "_detect_custom_src_col",
                lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not detect")),
            )
            mb_mod._filter_pending_mb_chunks(
                con,
                [(rf_src, tmp_path / "o_src.parquet")],
                "mb_pairs_tbl",
                uid_col="unique_id",
                has_src=True,
                record_ckpt=False,
                ctx=ctx,
                known_sources={"a", "b"},
            )
            mb_mod._filter_pending_mb_chunks(
                con,
                [(rf_jk, tmp_path / "o_jk.parquet")],
                "mb_pairs_tbl",
                uid_col="unique_id",
                has_src=True,
                record_ckpt=False,
                ctx=ctx,
                known_sources={"a", "b"},
            )
            mb_mod._filter_pending_mb_chunks(
                con,
                [(rf_cust, tmp_path / "o_nok.parquet")],
                "mb_pairs_tbl",
                uid_col="unique_id",
                has_src=True,
                record_ckpt=False,
                ctx=ctx,
                known_sources=None,
            )

        with monkeypatch.context() as mp:
            mp.setattr(time, "perf_counter", iter([10.0, 11.5]).__next__)
            mb_mod._filter_pending_mb_chunks(
                con,
                [(rf_cust, tmp_path / "o_cust.parquet")],
                "mb_pairs_tbl",
                uid_col="unique_id",
                has_src=True,
                record_ckpt=True,
                ctx=ctx,
                known_sources={"a", "b"},
            )
        with st.get_sqlite_session() as s:
            ck2 = s.scalar(
                select(JobCheckpoint).where(
                    JobCheckpoint.job_id == "j_mb_f", JobCheckpoint.chunk_key == "o_cust.parquet"
                )
            )
            assert ck2 is not None
            assert ck2.duration_ms == 1500

        can_ev = threading.Event()
        can_ctx = JobContext("j_mb_f", "score_full", {}, st, can_ev)
        can_ev.set()
        with pytest.raises(JobCancelledException):
            mb_mod._filter_pending_mb_chunks(
                con,
                [(rf_src, tmp_path / "o_can.parquet")],
                "mb_pairs_tbl",
                uid_col="unique_id",
                has_src=True,
                record_ckpt=False,
                ctx=can_ctx,
            )


def test_metablock_apply_branches(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _mb_link_type_for_predict and apply_metablocking_to_blocked_files branches."""
    import fused_engine.predict.metablock as mb_mod

    assert mb_mod._mb_link_type_for_predict(None, "link_only") == "dedupe_only"
    assert mb_mod._mb_link_type_for_predict("source_dataset", "".join(["link_", "only"])) == "link_only"
    assert mb_mod._mb_link_type_for_predict("source_dataset", "".join(["link_and_", "dedupe"])) == "link_and_dedupe"
    assert mb_mod._mb_link_type_for_predict("source_dataset", "".join(["dedupe_", "only"])) == "dedupe_only"

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE OR REPLACE TABLE t_mb_a (unique_id BIGINT, surname VARCHAR); INSERT INTO t_mb_a VALUES (1, 'Smith'), (2, 'Smith'), (3, 'Jones');"
    )
    bf1 = tmp_path / "b_in1.parquet"
    pq.write_table(pa.table({"unique_id_l": [1], "unique_id_r": [2], "join_key_l": [1], "join_key_r": [2]}), bf1)

    assert (
        mb_mod.apply_metablocking_to_blocked_files(
            con, {"a": "t_mb_a"}, ["l.surname = r.surname"], [], uid_col="unique_id", link_type="dedupe_only"
        )
        == []
    )
    out_empty_at = tmp_path / "empty_at_dir"
    assert mb_mod.apply_metablocking_to_blocked_files(
        con, {}, ["l.surname = r.surname"], [bf1], uid_col="unique_id", link_type="dedupe_only", output_dir=out_empty_at
    ) == [out_empty_at / bf1.name]

    with ProjectStore(tmp_path / "proj_mb_apply") as st:
        st.initialize_layout("MbApply")
        ev = threading.Event()
        ev.set()
        ctx_can = JobContext("j_mb_can", "score_full", {}, st, ev)
        with pytest.raises(JobCancelledException):
            mb_mod.apply_metablocking_to_blocked_files(
                con,
                {"a": "t_mb_a"},
                ["l.surname = r.surname"],
                [bf1],
                uid_col="unique_id",
                link_type="dedupe_only",
                ctx=ctx_can,
            )

    with monkeypatch.context() as mp:
        mp.setattr(bc, "split_metablocking_rule_keys", lambda *_a, **_kw: ([], []))
        assert mb_mod.apply_metablocking_to_blocked_files(
            con,
            {"a": "t_mb_a"},
            ["l.surname = r.surname"],
            [bf1],
            uid_col="unique_id",
            link_type="dedupe_only",
            output_dir=None,
        ) == [bf1]
        no_keys_dir = tmp_path / "no_keys_out"
        assert mb_mod.apply_metablocking_to_blocked_files(
            con,
            {"a": "t_mb_a"},
            ["l.surname = r.surname"],
            [bf1],
            uid_col="unique_id",
            link_type="dedupe_only",
            output_dir=no_keys_dir,
        ) == [no_keys_dir / bf1.name]


def test_metablock_exact_rules_inplace_and_dispatch(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify exact_key_rules forwarding, in-place table drop, and _block_and_metablock dispatch."""
    import fused_engine.predict.metablock as mb_mod

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE OR REPLACE TABLE t_mb_b (unique_id BIGINT, surname VARCHAR); INSERT INTO t_mb_b VALUES (1, 'Smith'), (2, 'Smith');"
    )
    bf1 = tmp_path / "b_in2.parquet"
    pq.write_table(pa.table({"unique_id_l": [1], "unique_id_r": [2], "join_key_l": [1], "join_key_r": [2]}), bf1)

    seen_prune: list[dict[str, Any]] = []
    orig_prune = bc.prune_candidate_pairs_metablocking

    def _spy_prune(*args: Any, **kwargs: Any) -> Any:
        seen_prune.append(kwargs)
        return orig_prune(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(bc, "split_metablocking_rule_keys", lambda *_a, **_kw: ([], ["l.surname = r.surname"]))
        mp.setattr(bc, "prune_candidate_pairs_metablocking", _spy_prune)
        nest_dir = tmp_path / "mb_out1" / "mb_out2"
        mb_mod.apply_metablocking_to_blocked_files(
            con,
            {"a": "t_mb_b"},
            ["l.surname = r.surname"],
            [bf1],
            uid_col="unique_id",
            link_type="dedupe_only",
            output_dir=nest_dir,
        )
        assert seen_prune[-1]["k"] == 15
        assert seen_prune[-1]["max_block_size"] == 400
        assert seen_prune[-1]["exact_key_rules"] == ["l.surname = r.surname"]
        assert not list(nest_dir.glob("._fuse_mb_*"))

    created_mb_tables: list[str] = []

    def _spy_prune_inplace(*args: Any, **kwargs: Any) -> Any:
        res = orig_prune(*args, **kwargs)
        created_mb_tables.append(res.output_table)
        return res

    with monkeypatch.context() as mp:
        mp.setattr(bc, "prune_candidate_pairs_metablocking", _spy_prune_inplace)
        mb_mod.apply_metablocking_to_blocked_files(
            con,
            {"a": "t_mb_b"},
            ["l.surname = r.surname"],
            [bf1],
            uid_col="unique_id",
            link_type="dedupe_only",
            output_dir=None,
        )
    assert len(created_mb_tables) == 1
    assert (
        con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name = ?", [created_mb_tables[0]]
        ).fetchall()
        == []
    )

    with monkeypatch.context() as mp:
        mp.setattr(pred_mod, "block_pairs_chunked", lambda *_a, **_kw: [bf1])
        mp.setattr(
            mb_mod,
            "apply_metablocking_to_blocked_files",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not metablock")),
        )
        res_nomb = mb_mod._block_and_metablock(
            con,
            {"a": "t_mb_b"},
            ["l.surname = r.surname"],
            tmp_path / "b_nomb",
            nchunks=1,
            linker=MagicMock(),
            ctx=MagicMock(),
            partition_size=10,
            uid_col="unique_id",
            eff_link_type="dedupe_only",
            mb_cfg=(False, "arcs_rcnp", 15, 400),
        )
        assert res_nomb == [bf1]

        seen_mb_kw: list[dict[str, Any]] = []

        def _spy_mb(*_a: Any, **kw: Any) -> list[Path]:
            seen_mb_kw.append(kw)
            return [bf1]

        mp.setattr(mb_mod, "apply_metablocking_to_blocked_files", _spy_mb)
        mb_mod._block_and_metablock(
            con,
            {"a": "t_mb_b"},
            ["l.surname = r.surname"],
            tmp_path / "b_yesmb",
            nchunks=1,
            linker=MagicMock(),
            ctx=MagicMock(),
            partition_size=10,
            uid_col="unique_id",
            eff_link_type="dedupe_only",
            mb_cfg=(True, "arcs_rcnp", 7, 250),
        )
        assert seen_mb_kw[0]["k"] == 7
        assert seen_mb_kw[0]["max_block_size"] == 250


def test_preflight_constants_2d_sort_floors_hashes_and_metablock_cfg(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify MAX_AUTO_BLOCK_SLICES, 2D _part_sort_key, _resolve_metablocking_cfg, 3-table hashes, and score floor sidecars."""
    import hashlib

    import fused_engine.predict.preflight as pf_mod

    assert pred_mod.MAX_AUTO_BLOCK_SLICES == 256
    assert pred_mod._part_sort_key(Path("blocked_slice_2_128_part_4.parquet")) == (
        2_000_128,
        4,
        "blocked_slice_2_128_part_4.parquet",
    )

    con = ephemeral_duckdb_con
    with pytest.raises(IndexError):
        pred_mod._fallback_est_pairs(con, {}, None, "link_only")

    assert pf_mod._resolve_metablocking_cfg(None, None) == (False, "arcs_rcnp", 15, 400)
    assert pf_mod._resolve_metablocking_cfg(None, {"metablocking": {"enabled": True}}) == (True, "arcs_rcnp", 15, 400)
    assert pf_mod._resolve_metablocking_cfg({"metablocking": {"k": 10}}, None) == (False, "arcs_rcnp", 10, 400)
    assert pf_mod._resolve_metablocking_cfg(
        {"metablocking": {"enabled": True, "weighting_scheme": "".join(["cb", "s"]), "top_k": 9}}, None
    ) == (True, "cbs_cnp", 9, 400)
    assert pf_mod._resolve_metablocking_cfg({"metablocking": {"enabled": True, "weighting_scheme": "tfidf"}}, None) == (
        True,
        "arcs_rcnp",
        15,
        400,
    )

    con.execute("CREATE OR REPLACE TABLE t_h1 (unique_id INT, sn VARCHAR); INSERT INTO t_h1 VALUES (1, 'S');")
    con.execute("CREATE OR REPLACE TABLE t_h2 (unique_id INT, sn VARCHAR); INSERT INTO t_h2 VALUES (2, 'S');")
    con.execute("CREATE OR REPLACE TABLE t_h3 (unique_id INT, sn VARCHAR); INSERT INTO t_h3 VALUES (3, 'S');")
    h3_lo = pred_mod.compute_blocking_hash(
        con, {"a": "t_h1", "b": "t_h2", "c": "t_h3"}, ["l.sn = r.sn"], link_type="link_only"
    )
    h3_ld = pred_mod.compute_blocking_hash(
        con, {"a": "t_h1", "b": "t_h2", "c": "t_h3"}, ["l.sn = r.sn"], link_type="link_and_dedupe"
    )
    assert h3_lo != h3_ld
    fp1 = pred_mod.compute_table_fingerprint(con, "t_h1")
    fp2 = pred_mod.compute_table_fingerprint(con, "t_h2")
    assert (
        pred_mod.compute_blocking_hash(con, "t_h1", ["l.sn = r.sn"])
        == hashlib.sha256(f"l.sn = r.sn||{fp1}".encode()).hexdigest()[:16]
    )
    assert (
        pred_mod.compute_blocking_hash(con, {"t_h1": "t_h1", "t_h2": "t_h2"}, ["l.sn = r.sn"], link_type="link_only")
        == hashlib.sha256(f"l.sn = r.sn||{fp1}|{fp2}".encode()).hexdigest()[:16]
    )

    sdir = tmp_path / "scored_floors"
    sdir.mkdir()
    p1 = sdir / "part1.parquet"
    assert pred_mod.scored_files_cover_cutpoint([], 0.0) is False
    assert pred_mod.scored_files_cover_cutpoint([p1], -4.0) is True
    assert pred_mod.scored_files_cover_cutpoint([p1], -4.1) is False
    assert pred_mod.scored_files_cover_cutpoint([p1], -5.0) is False

    pred_mod.write_scored_floor(sdir, -8.0)
    pf_mod._invalidate_stale_scored_floor(sdir, -8.0)
    assert pred_mod.read_scored_floor(sdir) == -8.0
    pf_mod._invalidate_stale_scored_floor(sdir, -10.0)
    assert pred_mod.read_scored_floor(sdir) == -8.0
    pf_mod._invalidate_stale_scored_floor(sdir, -4.0)
    assert pred_mod.read_scored_floor(sdir) is None

    pred_mod.write_scored_floor(sdir, -8.0)
    assert pred_mod.scored_files_cover_cutpoint([p1], -8.0) is True
    assert pred_mod.scored_files_cover_cutpoint([p1], -7.5) is True
    assert pred_mod.scored_files_cover_cutpoint([p1], -8.5) is False
    assert pred_mod.scored_files_cover_cutpoint([p1], -8.0 - 5e-13) is True
    assert pred_mod.scored_files_cover_cutpoint([p1], -8.0 - 1e-6) is False

    file_blocker = tmp_path / "not_a_dir"
    file_blocker.write_text("x", encoding="utf-8")
    pred_mod.write_scored_floor(file_blocker, -5.0)


def test_chunked_blocking_cache_and_abort(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _cached_block_files tot_r/0-byte, abort open writer, and batch_cap>=1."""
    with ProjectStore(tmp_path / "proj_ch_edge") as st:
        st.initialize_layout("ChEdge")
        with st.get_sqlite_session() as s:
            s.add(Job(id="j_ce", kind="score_full", status="running"))
            s.commit()
        ctx = JobContext("j_ce", "score_full", {}, st, threading.Event())
        target = tmp_path / "blocked_1_0.parquet"
        pq.write_table(pa.table({"unique_id_l": [1], "unique_id_r": [2]}), target)
        ctx.record_checkpoint("block", "1_0", str(target), 1, 1)
        assert pred_mod._cached_block_files(ctx, False, 0, "slice_1_of_1", "1_0", target, []) == [target]

        fake_ctx: Any = type(
            "_FakeCtx", (), {"check_cancelled": lambda _s: None, "is_checkpoint_done": lambda _s, *_a: True}
        )()
        target.write_bytes(b"")
        with monkeypatch.context() as mp:
            mp.setattr(su, "is_valid_parquet", lambda _p: True)
            assert pred_mod._cached_block_files(fake_ctx, False, 0, "slice_1_of_1", "1_0", target, []) is None

        out_ab = tmp_path / "ab_dir"
        out_ab.mkdir()
        tbl = pa.table({"unique_id_l": [1, 2], "unique_id_r": [3, 4]})
        state = pred_mod._PartitionWriterState(out_ab, slice_idx=1, psize=10, schema=tbl.schema, pfiles=[])
        state.write_slice(tbl.to_batches()[0])
        assert state.writer is not None
        assert state.pt is not None
        pt_path = state.pt
        state.abort(out_ab / "raw.parquet")
        assert state.writer is None
        assert not pt_path.exists()

        b_cap0 = out_ab / "b_cap0.parquet"
        pq.write_table(tbl, b_cap0)
        with monkeypatch.context() as mp:
            mp.setattr(pred_mod, "PARTITION_ARROW_BATCH_SIZE", 0)
            parts = pred_mod._write_slice_partitions(b_cap0, out_ab, slice_idx=2, psize=2, ctx=None)
        assert len(parts) == 1


def test_chunked_blocking_timing_and_progress(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _report_stage_progress rows_out, _block_single_slice defaults/timing, and 4-slice cache progress."""
    import time

    import fused_engine.predict.chunked as ch_mod

    with ProjectStore(tmp_path / "proj_ch_prog") as st:
        st.initialize_layout("ChProg")
        with st.get_sqlite_session() as s:
            s.add(Job(id="j_cp", kind="score_full", status="running"))
            s.commit()
        ctx = JobContext("j_cp", "score_full", {}, st, threading.Event())
        prog: list[tuple[int, int, int | None]] = []
        monkeypatch.setattr(ctx, "report_progress", lambda u, t, rows_out=None, **_kw: prog.append((u, t, rows_out)))
        ch_mod._report_stage_progress(ctx, 1, 2, 100, 500, rows_out=5)
        assert prog[-1] == (300, 1000, 5)

        b_def = tmp_path / "b_def_pos"
        b_def.mkdir()
        t3 = pa.table({"unique_id_l": [1, 2, 3], "unique_id_r": [4, 5, 6]})
        with monkeypatch.context() as mp:
            mp.setattr(
                splink_predict_mod,
                "compute_blocked_pairs_for_chunk",
                lambda *_a, **kw: pq.write_table(t3, kw["output_path"]),
            )
            mp.setattr(time, "perf_counter", iter([10.0, 11.5]).__next__)
            ch_mod._block_single_slice(b_def, (1, 1, 1, 1), True, 2, MagicMock(), ctx, total_slices=1)
        assert prog[-1] == (500, 1000, 3)
        with st.get_sqlite_session() as s:
            ck = s.scalar(
                select(JobCheckpoint).where(
                    JobCheckpoint.job_id == "j_cp",
                    JobCheckpoint.step == "block_slice",
                    JobCheckpoint.chunk_key == "slice_1_of_1",
                )
            )
            assert ck is not None
            assert ck.duration_ms == 1500

        b_4s = tmp_path / "b_4s"
        b_4s.mkdir()
        ctx_4s = JobContext("j_cp", "score_full", {}, st, threading.Event())
        monkeypatch.setattr(ctx_4s, "report_progress", lambda u, t, rows_out=None, **_kw: prog.append((u, t, rows_out)))
        p_hit = b_4s / "blocked_slice_1_part_1.parquet"
        pq.write_table(t3, p_hit)
        ctx_4s.record_checkpoint("block_slice", "slice_1_of_4", str(p_hit), 3, 1)
        prog.clear()
        ch_mod._block_single_slice(b_4s, (1, 4, 1, 1), True, 10, MagicMock(), ctx_4s, slice_pos=1, total_slices=4)
        assert prog == [(200, 1000, None)]
