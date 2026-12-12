"""Unit tests for P-08/A-09 fast column profiling, REPEATABLE(seed) sampling, junk detection, and profile cache."""

from __future__ import annotations

import math
import threading
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import duckdb
import pytest
from sqlalchemy import select

from fused_engine.jobs.context import JobContext
from fused_engine.normalize import MacroCompiler
from fused_engine.profile import (
    COMPILED_PATTERNS,
    ColumnMetricsResult,
    ColumnProfile,
    _batch_profile_metrics_and_junk,
    _build_junk_stats,
    _fetch_batched_profile_slices,
    _scale_junk_counts,
    _should_sample_junk,
    _try_rows,
    compute_histogram_buckets,
    compute_top_frequencies,
    ensure_profile_table,
    get_column_profile_cache,
    get_profile_cache,
    invalidate_profile_cache,
    is_float_type,
    is_numeric_type,
    is_temporal_type,
    profile_column_metrics_and_junk,
    run_profile_job,
    save_column_profile,
    suggest_semantic_type,
)
from fused_engine.schemas import JunkStats, MacroDefinition, MacroStep
from fused_engine.storage.models import Job, JobCheckpoint
from fused_engine.storage.store import ProjectStore

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path


@pytest.fixture
def mem_db() -> Generator[duckdb.DuckDBPyConnection, None, None]:
    con = duckdb.connect(":memory:")
    try:
        yield con
    finally:
        con.close()


def test_fast_profiling_repeatable_sampling_junk_and_semantic_suggestions(mem_db: duckdb.DuckDBPyConnection) -> None:
    """Verify P-08/A-09 fast profiling, REPEATABLE(seed) sampling determinism, junk detection, and semantic suggestions."""
    assert is_numeric_type("BIGINT")
    assert is_float_type("DOUBLE")
    assert is_temporal_type("TIMESTAMP")
    assert not is_numeric_type("VARCHAR")

    mem_db.execute(
        "CREATE TABLE td (c VARCHAR); INSERT INTO td VALUES ('London'),('London'),('London'),('Paris'),('Paris'),('Tokyo'); "
        "CREATE TABLE tnum (v DOUBLE); INSERT INTO tnum SELECT (i % 50)::DOUBLE FROM range(1000) t(i); "
        "CREATE TABLE tcomb (name VARCHAR); INSERT INTO tcomb VALUES (' Alice '),('Bob'),('n/a'),(chr(1)||'C'),(NULL);"
    )
    fr = compute_top_frequencies(mem_db, "td", "c", limit=2, total_rows=6, seed=42)
    assert [(f.value, f.count) for f in fr] == [("London", 3), ("Paris", 2)]

    b_s1 = compute_histogram_buckets(mem_db, "tnum", "v", dtype="DOUBLE", num_bins=5, total_rows=200_000, seed=123)
    b_s2 = compute_histogram_buckets(mem_db, "tnum", "v", dtype="DOUBLE", num_bins=5, total_rows=200_000, seed=123)
    assert [(b.bucket_index, b.count) for b in b_s1] == [(b.bucket_index, b.count) for b in b_s2]

    metrics, junk = profile_column_metrics_and_junk(mem_db, "tcomb", "name", dtype="VARCHAR", total_rows=5)
    assert (metrics.total_count, metrics.null_count, metrics.distinct_count) == (5, 1, 4)
    assert junk.total_junk_count >= 3
    assert junk.control_char_count >= 1

    u7 = "018f3a3e-48a1-7b00-84cf-61ad359b38a0"
    assert COMPILED_PATTERNS["uuid"].match(u7)
    sug = suggest_semantic_type("record_uuid", "VARCHAR", sample_values=[u7])
    assert sug.suggested_type == "uuid"
    assert sug.recommended_normalizations == ["trim", "lower"]
    hi_junk = JunkStats(total_junk_count=80, junk_percentage=80.0)
    assert (
        suggest_semantic_type("email", "VARCHAR", sample_values=["a@b.com"], junk_stats=hi_junk).confidence
        < suggest_semantic_type("email", "VARCHAR", sample_values=["a@b.com"]).confidence
    )


def test_profile_cache_date_iso_distinct_and_repeatable_job(mem_db: duckdb.DuckDBPyConnection) -> None:
    """Verify profile cache schema resilience, date_iso @distinct_values NULL preservation, and repeatable sample_size profile job."""
    ensure_profile_table(mem_db, "ts")
    cp = ColumnProfile("a", "VARCHAR", 10, 0, 0.0, 5, "a", "z", 2.0, [], [], JunkStats(), None, None, datetime.now(UTC))
    save_column_profile(mem_db, "ts", cp)
    mem_db.execute('ALTER TABLE "profile_ts" ADD COLUMN extra_col VARCHAR')
    assert get_column_profile_cache(mem_db, "ts", "a") is not None
    assert invalidate_profile_cache(mem_db, "ts")
    assert get_profile_cache(mem_db, "ts") is None

    assert mem_db.execute(f"SELECT {MacroCompiler._compile_step('date_iso', repr('03/15/2024'))[0]}").fetchone() == (
        "2024-03-15",
    )
    mem_db.execute("CREATE TABLE src_dv AS SELECT 1 AS __row, '03/15/2024' AS dt UNION ALL SELECT 2, NULL")
    m_dv = MacroDefinition(
        id="mdv", name="D", input_column="dt", output_column="dt_iso", steps=[MacroStep(type="date_iso")]
    )
    sql_dv = MacroCompiler.compile_table_materialization_sql("dv", [m_dv], ["__row", "dt"], distinct_ratios={"dt": 0.1})
    assert "__dict_" in sql_dv
    mem_db.execute(sql_dv)
    assert mem_db.execute("SELECT dt_iso FROM norm_dv ORDER BY __row").fetchall() == [("2024-03-15",), (None,)]

    with ProjectStore(":memory:", in_memory=True) as pst:
        pst.initialize_layout("ProfSample")
        pcon = pst.get_duckdb_connection()
        pcon.execute("CREATE VIEW src_big AS SELECT i AS id, 'v_' || (i % 17) AS val FROM range(250) t(i)")
        with pst.get_sqlite_session() as s:
            s.add_all(
                [Job(id="jp1", kind="profile", status="running"), Job(id="jp2", kind="profile", status="running")]
            )
            s.commit()
        run_profile_job(
            JobContext("jp1", "profile", {"source_name": "big", "sample_size": 100}, pst, threading.Event())
        )
        p1 = get_column_profile_cache(pcon, "big", "val")
        invalidate_profile_cache(pcon, "big")
        run_profile_job(
            JobContext("jp2", "profile", {"source_name": "big", "sample_size": 100}, pst, threading.Event())
        )
        p2 = get_column_profile_cache(pcon, "big", "val")
        assert p1 is not None
        assert p2 is not None
        assert p1.total_count == 100
        assert [(f.value, f.count) for f in p1.top_frequencies] == [(f.value, f.count) for f in p2.top_frequencies]


def test_profile_persist_error_propagates_and_extreme_double_histogram(tmp_path: Path) -> None:
    """Verify run_profile_job propagates cache Parquet write errors and extreme DOUBLE histograms avoid overflow."""
    con_hist = duckdb.connect(":memory:")
    try:
        con_hist.execute(
            "CREATE TABLE textreme (v DOUBLE); INSERT INTO textreme VALUES (-1e308), (-5e307), (0.0), (5e307), (1e308);"
        )
        buckets = compute_histogram_buckets(con_hist, "textreme", "v", dtype="DOUBLE", num_bins=10, total_rows=5)
        assert len(buckets) == 10
        assert sum(b.count for b in buckets) == 5
        assert all(
            isinstance(b.bucket_min, float)
            and math.isfinite(b.bucket_min)
            and isinstance(b.bucket_max, float)
            and math.isfinite(b.bucket_max)
            for b in buckets
        )
    finally:
        con_hist.close()

    with ProjectStore(tmp_path / "p_prof_err") as st:
        st.initialize_layout("Prof Persist Err")
        pcon = st.get_duckdb_connection()
        pcon.execute("CREATE VIEW src_err AS SELECT 1 AS id, 'Alice' AS name")
        with st.get_sqlite_session() as s:
            s.add(Job(id="j_perr", kind="profile", status="running"))
            s.commit()
        with (
            patch.object(st, "write_parquet_atomic", side_effect=OSError("disk full")),
            pytest.raises(OSError, match="disk full"),
        ):
            run_profile_job(JobContext("j_perr", "profile", {"source_name": "err"}, st, threading.Event()))
        with st.get_sqlite_session() as s:
            cache_cps = s.scalars(
                select(JobCheckpoint).where(JobCheckpoint.job_id == "j_perr", JobCheckpoint.step == "cache")
            ).all()
            assert cache_cps == []


def test_ensure_profile_table_healthy_and_stale_view_reprofiling(
    mem_db: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify ensure_profile_table migrates healthy hydrated VIEWs preserving rows and drops missing/corrupt/old-schema VIEWs cleanly."""
    ensure_profile_table(mem_db, "seed")
    cp_a = ColumnProfile(
        "a", "VARCHAR", 5, 0, 0.0, 3, "a", "z", 1.5, [], [], JunkStats(), "categorical", 0.75, datetime.now(UTC)
    )
    cp_b = ColumnProfile(
        "b", "BIGINT", 5, 1, 20.0, 4, "1", "9", None, [], [], JunkStats(), "numeric", 0.85, datetime.now(UTC)
    )
    save_column_profile(mem_db, "seed", cp_a)
    good_pq = tmp_path / "good_prof.parquet"
    old_pq = tmp_path / "old_prof.parquet"
    corrupt_pq = tmp_path / "corrupt_prof.parquet"
    missing_pq = tmp_path / "missing_prof.parquet"
    mem_db.execute(f"COPY profile_seed TO '{good_pq.as_posix()}' (FORMAT PARQUET)")
    mem_db.execute(f"COPY (SELECT 'a' AS column_name) TO '{old_pq.as_posix()}' (FORMAT PARQUET)")
    corrupt_pq.write_bytes(good_pq.read_bytes())
    missing_pq.write_bytes(good_pq.read_bytes())

    mem_db.execute(f"CREATE VIEW profile_healthy AS SELECT * FROM read_parquet('{good_pq.as_posix()}')")
    mem_db.execute(f"CREATE VIEW profile_missing AS SELECT * FROM read_parquet('{missing_pq.as_posix()}')")
    mem_db.execute(f"CREATE VIEW profile_corrupt AS SELECT * FROM read_parquet('{corrupt_pq.as_posix()}')")
    mem_db.execute(f"CREATE VIEW profile_old AS SELECT * FROM read_parquet('{old_pq.as_posix()}')")
    corrupt_pq.write_bytes(b"not-a-parquet-file")
    missing_pq.unlink()

    save_column_profile(mem_db, "healthy", cp_b)
    for broken in ("missing", "corrupt", "old"):
        save_column_profile(mem_db, broken, cp_b)

    assert get_column_profile_cache(mem_db, "healthy", "a") is not None
    assert get_column_profile_cache(mem_db, "healthy", "b") is not None
    for src in ("healthy", "missing", "corrupt", "old"):
        t_row = mem_db.execute(
            "SELECT table_type FROM information_schema.tables WHERE table_name = ?", [f"profile_{src}"]
        ).fetchone()
        assert t_row == ("BASE TABLE",)
        assert get_column_profile_cache(mem_db, src, "b") is not None


def test_run_profile_job_shared_100k_sample_and_all_null_no_rescan() -> None:
    """Verify run_profile_job shares one 100k temp sample across freq/hist on >100k rows and passes cur=None on 100%-NULL columns."""
    with ProjectStore(":memory:", in_memory=True) as pst:
        pst.initialize_layout("Prof120k")
        pcon = pst.get_duckdb_connection()
        pcon.execute(
            "CREATE VIEW src_huge AS SELECT i AS id, 'cat_a' AS cat, NULL::VARCHAR AS empty_col FROM range(120000) t(i)"
        )
        with pst.get_sqlite_session() as s:
            s.add(Job(id="jp_huge", kind="profile", status="running"))
            s.commit()

        with (
            patch("fused_engine.profile.compute_top_frequencies", wraps=compute_top_frequencies) as spy_freq,
            patch("fused_engine.profile.compute_histogram_buckets", wraps=compute_histogram_buckets) as spy_hist,
            patch("fused_engine.profile.suggest_semantic_type", wraps=suggest_semantic_type) as spy_sug,
        ):
            run_profile_job(JobContext("jp_huge", "profile", {"source_name": "huge"}, pst, threading.Event()))

        assert all(
            c.args[1] == "_fuse_prof_smp_huge" and c.kwargs.get("sample_rows") == 100_000
            for c in spy_freq.call_args_list
        )
        assert all(
            c.args[1] == "_fuse_prof_smp_huge" and c.kwargs.get("sample_rows") == 100_000
            for c in spy_hist.call_args_list
        )
        sug_by_col = {c.args[0]: c.kwargs.get("cur") for c in spy_sug.call_args_list}
        assert sug_by_col["empty_col"] is None
        assert sug_by_col["cat"] is not None
        assert (
            pcon.execute("SELECT 1 FROM information_schema.tables WHERE table_name = '_fuse_prof_smp_huge'").fetchone()
            is None
        )
        cp_cat = get_column_profile_cache(pcon, "huge", "cat")
        cp_id = get_column_profile_cache(pcon, "huge", "id")
        assert cp_cat is not None
        assert cp_cat.total_count == 120_000
        assert cp_cat.top_frequencies[0].count == 120_000
        assert cp_id is not None
        assert sum(b.count for b in cp_id.histogram_buckets) == 120_000


def test_run_profile_job_batches_metrics_and_samples_placeholder_breakdown() -> None:
    """Verify run_profile_job batches metrics/junk into one scan over prof_tbl and falls back per-column on batch expression failure."""
    with ProjectStore(":memory:", in_memory=True) as pst:
        pst.initialize_layout("ProfBatch")
        pcon = pst.get_duckdb_connection()
        pcon.execute(
            "CREATE VIEW src_batch AS SELECT i AS id, CASE WHEN i % 2 = 0 THEN 'n/a' WHEN i % 5 = 0 THEN 'null' ELSE 'active' END AS status, CASE WHEN i % 3 = 0 THEN 'na' ELSE 'ok' END AS note FROM range(120000) t(i)"
        )
        with pst.get_sqlite_session() as s:
            s.add_all(
                [Job(id="jb1", kind="profile", status="running"), Job(id="jb2", kind="profile", status="running")]
            )
            s.commit()

        with (
            patch("fused_engine.profile._try_rows", wraps=_try_rows) as spy_rows,
            patch(
                "fused_engine.profile.profile_column_metrics_and_junk", wraps=profile_column_metrics_and_junk
            ) as spy_single,
        ):
            run_profile_job(JobContext("jb1", "profile", {"source_name": "batch"}, pst, threading.Event()))

        full_scans = [c.args[1] for c in spy_rows.call_args_list if '"src_batch"' in c.args[1]]
        bd_queries = [
            c.args[1] for c in spy_rows.call_args_list if "GROUP BY 1 ORDER BY c DESC, 1 ASC LIMIT 10" in c.args[1]
        ]
        assert len(full_scans) == 1
        assert spy_single.call_count == 0
        assert len(bd_queries) == 2
        assert all('"_fuse_prof_smp_batch"' in q for q in bd_queries)
        cp_status = get_column_profile_cache(pcon, "batch", "status")
        assert cp_status is not None
        assert cp_status.junk_stats is not None
        assert cp_status.junk_stats.placeholder_count == 72_000
        assert set(cp_status.junk_stats.placeholder_breakdown) == {"n/a", "null"}
        cp_note = get_column_profile_cache(pcon, "batch", "note")
        assert cp_note is not None
        assert cp_note.junk_stats is not None
        assert cp_note.junk_stats.placeholder_count == 40_000

        invalidate_profile_cache(pcon, "batch")

        def _fail_batch_once(cur: duckdb.DuckDBPyConnection, sql: str) -> list[object]:
            if '"src_batch"' in sql and sql.count("count(DISTINCT ") > 1:
                return []
            return _try_rows(cur, sql)

        with (
            patch("fused_engine.profile._try_rows", side_effect=_fail_batch_once),
            patch(
                "fused_engine.profile.profile_column_metrics_and_junk", wraps=profile_column_metrics_and_junk
            ) as spy_fallback,
        ):
            run_profile_job(JobContext("jb2", "profile", {"source_name": "batch"}, pst, threading.Event()))

        assert spy_fallback.call_count == 3
        assert all(
            c.kwargs.get("breakdown_table") == "_fuse_prof_smp_batch"
            and c.kwargs.get("breakdown_sample_rows") == 100_000
            for c in spy_fallback.call_args_list
        )
        cp_fb = get_column_profile_cache(pcon, "batch", "status")
        assert cp_fb is not None
        assert cp_fb.junk_stats is not None
        assert cp_fb.junk_stats.placeholder_count == 72_000


def test_profile_hll_clamp_float_nan_guard_and_resumed_session_eta(mem_db: duckdb.DuckDBPyConnection) -> None:
    """Verify HLL distinct_count clamps to total-nulls, float min/max ignores NaN, and resumed ETA uses session-only column rate."""
    mem_db.execute(
        "CREATE TABLE thll AS SELECT i FROM range(600000) t(i); CREATE TABLE tnan (v DOUBLE); INSERT INTO tnan VALUES (1.0), (2.0), (CAST('NaN' AS DOUBLE));"
    )
    m_hll, _ = profile_column_metrics_and_junk(mem_db, "thll", "i", dtype="BIGINT", total_rows=600_000)
    assert m_hll.distinct_count == 600_000

    m_nan, _ = profile_column_metrics_and_junk(mem_db, "tnan", "v", dtype="DOUBLE", total_rows=3)
    assert m_nan.min_value == "1.0"
    assert m_nan.max_value == "2.0"

    with ProjectStore(":memory:", in_memory=True) as pst:
        pst.initialize_layout("ProfResumeEta")
        pcon = pst.get_duckdb_connection()
        cols_ddl = ", ".join(f"'v' AS c{k}" for k in range(1, 11))
        pcon.execute(f"CREATE VIEW src_res_eta AS SELECT {cols_ddl}")
        ensure_profile_table(pcon, "res_eta")
        with pst.get_sqlite_session() as s:
            s.add(Job(id="j_res_eta", kind="profile", status="running"))
            s.commit()
        ctx = JobContext("j_res_eta", "profile", {"source_name": "res_eta"}, pst, threading.Event())
        for k in range(1, 9):
            col_k = f"c{k}"
            save_column_profile(
                pcon,
                "res_eta",
                ColumnProfile(
                    col_k, "VARCHAR", 1, 0, 0.0, 1, "v", "v", 1.0, [], [], JunkStats(), None, None, datetime.now(UTC)
                ),
            )
            ctx.record_checkpoint("column", col_k, "src_res_eta", 1, 1, "done")

        etas: list[int] = []
        orig_report = ctx.report_progress

        def _capture_progress(*args: object, **kwargs: object) -> None:
            eta_val = kwargs.get("eta_s")
            if isinstance(eta_val, int):
                etas.append(eta_val)
            orig_report(*args, **kwargs)  # type: ignore[arg-type]

        clock = [100.0]

        def _fake_mono() -> float:
            clock[0] += 2.0
            return clock[0]

        with (
            patch.object(ctx, "report_progress", side_effect=_capture_progress),
            patch("fused_engine.profile.time.monotonic", side_effect=_fake_mono),
        ):
            run_profile_job(ctx)

        assert etas[0] >= 10


def test_profile_samples_regex_and_junk_counts_above_500k_rows() -> None:
    """Verify run_profile_job runs regex/junk counts on the 100k sample when total_rows > 500_000 (both batched and fallback paths) and scales counts consistently."""
    with ProjectStore(":memory:", in_memory=True) as pst:
        pst.initialize_layout("Prof510k")
        pcon = pst.get_duckdb_connection()
        pcon.execute(
            "CREATE VIEW src_large AS SELECT i AS id, CASE WHEN i % 10 = 0 THEN ' n/a ' WHEN i % 10 = 1 THEN chr(1) || 'ctrl' WHEN i % 10 = 2 THEN '\u0420aypal' ELSE 'clean' END AS text_col FROM range(510000) t(i)"
        )
        with pst.get_sqlite_session() as s:
            s.add_all(
                [Job(id="j_lg1", kind="profile", status="running"), Job(id="j_lg2", kind="profile", status="running")]
            )
            s.commit()

        with patch("fused_engine.profile._try_rows", wraps=_try_rows) as spy_rows:
            run_profile_job(JobContext("j_lg1", "profile", {"source_name": "large"}, pst, threading.Event()))

        full_regex_q = [
            c.args[1] for c in spy_rows.call_args_list if '"src_large"' in c.args[1] and "REGEXP_MATCHES" in c.args[1]
        ]
        smp_regex_q = [
            c.args[1]
            for c in spy_rows.call_args_list
            if '"_fuse_prof_smp_large"' in c.args[1] and "REGEXP_MATCHES" in c.args[1]
        ]
        assert full_regex_q == []
        assert len(smp_regex_q) == 1

        cp = get_column_profile_cache(pcon, "large", "text_col")
        assert cp is not None
        assert cp.total_count == 510_000
        assert cp.junk_stats is not None
        assert 45_000 <= cp.junk_stats.placeholder_count <= 57_000
        assert 45_000 <= cp.junk_stats.control_char_count <= 57_000
        assert 45_000 <= cp.junk_stats.mixed_script_count <= 57_000
        assert 140_000 <= cp.junk_stats.total_junk_count <= 165_000
        assert 27.0 <= cp.junk_stats.junk_percentage <= 33.0
        assert {"untrimmed_whitespace", "control_characters", "placeholder_values", "mixed_script_confusables"} <= set(
            cp.junk_stats.detected_patterns
        )

        invalidate_profile_cache(pcon, "large")

        def _fail_batch(cur: duckdb.DuckDBPyConnection, sql: str) -> list[object]:
            if '"src_large"' in sql and sql.count("approx_count_distinct(") > 1:
                return []
            return _try_rows(cur, sql)

        with patch("fused_engine.profile._try_rows", side_effect=_fail_batch) as spy_fb:
            run_profile_job(JobContext("j_lg2", "profile", {"source_name": "large"}, pst, threading.Event()))

        fb_full_regex = [
            c.args[1] for c in spy_fb.call_args_list if '"src_large"' in c.args[1] and "REGEXP_MATCHES" in c.args[1]
        ]
        fb_smp_regex = [
            c.args[1]
            for c in spy_fb.call_args_list
            if '"_fuse_prof_smp_large"' in c.args[1] and "REGEXP_MATCHES" in c.args[1]
        ]
        assert fb_full_regex == []
        assert len(fb_smp_regex) == 2
        cp_fb = get_column_profile_cache(pcon, "large", "text_col")
        assert cp_fb is not None
        assert cp_fb.junk_stats is not None
        assert 140_000 <= cp_fb.junk_stats.total_junk_count <= 165_000


def test_profile_sampled_junk_scaling_thresholds_and_fallbacks(mem_db: duckdb.DuckDBPyConnection) -> None:
    """Verify 500k sampling threshold boundaries, _scale_junk_counts clamping/indexing, and sampled fallback branches."""
    assert _should_sample_junk(500_000, "bd", 10) is False
    assert _should_sample_junk(500_001, "bd", 10) is True
    assert _should_sample_junk(500_001, "bd", 0) is False
    assert _should_sample_junk(500_001, "bd", -1) is False
    assert _should_sample_junk(500_001, None, 10) is False

    assert _scale_junk_counts((1, 2, 3, 4, 5, 6, 7, 8), 100, 10, scale=False) == (1, 2, 3, 4, 5, 6, 7, 8)
    assert _scale_junk_counts((1, 2, 3, 4, 5, 6, 7, 8), 100, 0, scale=True) == (1, 2, 3, 4, 5, 6, 7, 8)
    assert _scale_junk_counts((1, 2, 3, 4, 5, 6, 7, 8), 100, -1, scale=True) == (1, 2, 3, 4, 5, 6, 7, 8)
    assert _scale_junk_counts((1, 2), 100, None, scale=True) == (1, 2, 0, 0, 0, 0, 0, 0)
    assert _scale_junk_counts((1, 2, 3, 4, 5, 6, 7, 8), 1000, 100, scale=True) == (10, 20, 30, 40, 50, 60, 70, 80)
    assert _scale_junk_counts((0, 1, 200, None, 0, 0, 0, 0), 10, 100, scale=True) == (0, 1, 10, 0, 0, 0, 0, 0)

    mem_db.execute(
        "CREATE TABLE tp_all AS "
        "SELECT col0 AS c, 'v' || row_number() OVER () AS d FROM (VALUES "
        "(' l1'), (' l2'), (' l3'), (' l4'), (' l5'), "
        "('t1 '), ('t2 '), ('t3 '), ('t4 '), ('t5 '), ('t6 '), "
        "(chr(1)||'c1'), (''), (''), ('n/a'), "
        "('\u0420a1'), ('\u0420a2'), ('\u0420a3'), ('\u0420a4')"
        ") v(col0) "
        "UNION ALL SELECT 'clean', 'c' || i FROM range(21) t(i)"
    )
    m_unscaled, j_unscaled = profile_column_metrics_and_junk(
        mem_db, "tp_all", "c", total_rows=500_000, breakdown_table="tp_all", breakdown_sample_rows=20
    )
    assert (m_unscaled.total_count, m_unscaled.distinct_count) == (40, 19)
    assert (
        j_unscaled.untrimmed_whitespace_count,
        j_unscaled.leading_whitespace_count,
        j_unscaled.trailing_whitespace_count,
    ) == (11, 5, 6)
    assert (
        j_unscaled.control_char_count,
        j_unscaled.empty_string_count,
        j_unscaled.placeholder_count,
        j_unscaled.mixed_script_count,
        j_unscaled.total_junk_count,
    ) == (1, 2, 3, 4, 19)

    m_scaled, j_scaled = profile_column_metrics_and_junk(
        mem_db, "tp_all", "c", total_rows=500_001, breakdown_table="tp_all", breakdown_sample_rows=20
    )
    assert m_scaled.total_count == 40
    assert m_scaled.avg_string_length is not None
    assert m_scaled.avg_string_length > 0
    assert (
        j_scaled.untrimmed_whitespace_count,
        j_scaled.leading_whitespace_count,
        j_scaled.trailing_whitespace_count,
    ) == (22, 10, 12)
    assert (
        j_scaled.control_char_count,
        j_scaled.empty_string_count,
        j_scaled.placeholder_count,
        j_scaled.mixed_script_count,
        j_scaled.total_junk_count,
    ) == (2, 4, 6, 8, 38)

    def _fallback_m(_cur: duckdb.DuckDBPyConnection, sql: str) -> list[Any]:
        if "round(avg(" in sql:
            return []
        if "NULL, NULL, NULL FROM" in sql:
            return [(10, 1, 8, None, None, None)]
        return []

    with patch("fused_engine.profile._try_rows", side_effect=_fallback_m):
        m_fb, j_fb = profile_column_metrics_and_junk(
            mem_db, "tp_all", "c", total_rows=500_001, breakdown_table="tp_all", breakdown_sample_rows=5
        )
    assert (m_fb.total_count, m_fb.null_count, m_fb.distinct_count, m_fb.min_value) == (10, 1, 8, None)
    assert j_fb.total_junk_count == 0

    with patch("fused_engine.profile._try_rows", return_value=[]):
        m_empty, j_empty = profile_column_metrics_and_junk(
            mem_db, "tp_all", "c", total_rows=500_001, breakdown_table="tp_all", breakdown_sample_rows=5
        )
    assert m_empty == ColumnMetricsResult("c", "VARCHAR", 0, 0, 0.0, 0, None, None, None)
    assert j_empty.total_junk_count == 0

    batched = _batch_profile_metrics_and_junk(
        mem_db, "tp_all", [("c", "VARCHAR"), ("d", "VARCHAR")], 500_001, "tp_all", 20
    )
    assert set(batched) == {"c", "d"}
    assert batched["c"][1].leading_whitespace_count == 10
    assert (batched["d"][0].min_value, batched["d"][0].max_value) == ("c0", "v9")

    def _no_bd_rows(_cur: duckdb.DuckDBPyConnection, sql: str) -> list[Any]:
        return [(10, 0, 9, "a", "z", 2.0, 0, 9, "a", "j", 1.0)] if "round(avg(" in sql else []

    with patch("fused_engine.profile._try_rows", side_effect=_no_bd_rows):
        assert (
            _fetch_batched_profile_slices(
                mem_db, '"tp_all"', '"tp_all"', [("c", "VARCHAR"), ("d", "VARCHAR")], 500_001, "NULL", sample_junk=True
            )
            is None
        )


def test_profile_distinct_fallback_sql_and_junk_default_scale(mem_db: duckdb.DuckDBPyConnection) -> None:
    """Verify fallback SQL uses count(DISTINCT) <= 500k and approx_count_distinct > 500k, and _build_junk_stats defaults scale_junk_counts=False."""
    mem_db.execute("CREATE TABLE tp_fb (c VARCHAR); INSERT INTO tp_fb VALUES ('a'), ('b'), ('\u0420aypal');")
    assert (
        _build_junk_stats(
            mem_db, '"c"', '"tp_fb"', 40, (1, 0, 0, 0, 0, 0, 1, 0), set(), "NULL", sample_rows=20
        ).untrimmed_whitespace_count
        == 1
    )

    seen_sqls: list[str] = []

    def _force_fallback(cur: duckdb.DuckDBPyConnection, sql: str) -> list[Any]:
        seen_sqls.append(sql)
        if "round(avg(" in sql:
            return []
        return _try_rows(cur, sql)

    for tot_rows, expected_fn in (
        (None, "count(DISTINCT "),
        (500_000, "count(DISTINCT "),
        (500_001, "approx_count_distinct("),
    ):
        seen_sqls.clear()
        with patch("fused_engine.profile._try_rows", side_effect=_force_fallback):
            m_res, _ = profile_column_metrics_and_junk(mem_db, "tp_fb", "c", total_rows=tot_rows)
        assert m_res.total_count == 3
        assert any(expected_fn in q and "NULL, NULL, NULL" in q for q in seen_sqls)

    with patch("fused_engine.profile._try_rows", side_effect=_force_fallback):
        _, j_smp = profile_column_metrics_and_junk(
            mem_db, "tp_fb", "c", total_rows=500_001, breakdown_table="tp_fb", breakdown_sample_rows=3
        )
    assert j_smp.mixed_script_count == 1


def test_profile_columns_loop_preserves_prof_rows_after_zero_row_fallback(mem_db: duckdb.DuckDBPyConnection) -> None:
    """Verify T3-06: _run_profile_columns_loop keeps prof_rows > 0 when a single column returns eff_rows == 0."""
    from types import SimpleNamespace

    from fused_engine.profile import _run_profile_columns_loop

    seen_rows: list[int] = []
    dummy_ctx = SimpleNamespace(
        is_checkpoint_done=lambda *_a: False, check_cancelled=lambda: None, report_progress=lambda **_kw: None
    )

    def _fake_single(
        _ctx: Any, _cur: Any, _src: str, col_name: str, _dt: str, _pt: str, prof_rows: int, *_args: Any
    ) -> int:
        seen_rows.append(prof_rows)
        return 0 if col_name == "bad_col" else prof_rows

    with (
        patch("fused_engine.profile._batch_profile_metrics_and_junk", return_value={}),
        patch("fused_engine.profile._profile_single_column", side_effect=_fake_single),
    ):
        _run_profile_columns_loop(
            dummy_ctx,
            mem_db,
            "t",
            {"bad_col": "VARCHAR", "ok_col": "VARCHAR"},
            ["bad_col", "ok_col"],
            "src_t",
            600_000,
            "src_t",
            None,
            42,
            "profile_t",
            600_000,
            3,
        )
    assert seen_rows == [600_000, 600_000]


def test_complex_and_interval_types_not_misclassified_and_batch_profile_succeeds(
    mem_db: duckdb.DuckDBPyConnection,
) -> None:
    """Verify F-085: DOUBLE[], FLOAT[], INTEGER[], INTERVAL, and STRUCT are never misclassified as float/numeric/temporal."""
    for non_scalar in (
        "DOUBLE[]",
        "FLOAT[]",
        "DOUBLE[3]",
        "INTEGER[]",
        "DECIMAL(10, 2)[]",
        "INTERVAL",
        "STRUCT(a INTEGER, b VARCHAR)",
        "MAP(VARCHAR, DOUBLE)",
        "LIST(DOUBLE)",
    ):
        assert not is_float_type(non_scalar), non_scalar
        assert not is_numeric_type(non_scalar), non_scalar
    for non_temp in ("DATE[]", "TIMESTAMP[]", "STRUCT(d DATE)", "INTERVAL"):
        assert not is_temporal_type(non_temp), non_temp
    for flt in ("FLOAT", "FLOAT4", "FLOAT8", "DOUBLE", "DOUBLE PRECISION", "REAL"):
        assert is_float_type(flt)
        assert is_numeric_type(flt)
    for num in ("TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT", "UBIGINT", "DECIMAL(10, 2)", "NUMERIC(18, 4)"):
        assert is_numeric_type(num)
        assert not is_float_type(num)
    for tmp in ("DATE", "TIMESTAMP", "TIMESTAMPTZ", "TIMESTAMP WITH TIME ZONE"):
        assert is_temporal_type(tmp)

    mem_db.execute(
        "CREATE TABLE tp_complex AS "
        "SELECT [1.0, 2.0]::DOUBLE[] AS emb, [0.5, 1.5]::FLOAT[] AS fvec, [10, 20]::INTEGER[] AS ids, "
        "INTERVAL 2 DAY AS dur, {'a': 1, 'b': 'x'} AS meta, 3.5::DOUBLE AS score, 'Alice' AS name "
        "UNION ALL "
        "SELECT [3.0, 4.0]::DOUBLE[], [2.5, 3.5]::FLOAT[], [30, 40]::INTEGER[], INTERVAL 5 DAY, {'a': 2, 'b': 'y'}, 7.5::DOUBLE, 'Bob'"
    )
    cols_and_dtypes = [(str(r[0]), str(r[1])) for r in mem_db.execute("DESCRIBE tp_complex").fetchall()]
    batched = _batch_profile_metrics_and_junk(mem_db, "tp_complex", cols_and_dtypes, 2, "tp_complex", None)
    assert set(batched) == {"emb", "fvec", "ids", "dur", "meta", "score", "name"}
    emb_m, _ = batched["emb"]
    assert emb_m.min_value == "[1.0, 2.0]"
    assert emb_m.max_value == "[3.0, 4.0]"
    assert emb_m.avg_string_length is not None
    assert emb_m.avg_string_length > 0.0
    assert compute_histogram_buckets(mem_db, "tp_complex", "emb", dtype="DOUBLE[]", total_rows=2) == []
    assert compute_histogram_buckets(mem_db, "tp_complex", "dur", dtype="INTERVAL", total_rows=2) == []
    assert (
        compute_histogram_buckets(mem_db, "tp_complex", "meta", dtype="STRUCT(a INTEGER, b VARCHAR)", total_rows=2)
        == []
    )
    assert (
        suggest_semantic_type(
            "emb", "DOUBLE[]", sample_values=["[1.0, 2.0]", "[3.0, 4.0]"], total_count=2, distinct_count=2
        ).suggested_type
        != "numeric"
    )
    assert (
        suggest_semantic_type(
            "dur", "INTERVAL", sample_values=["2 days", "5 days"], total_count=2, distinct_count=2
        ).suggested_type
        != "numeric"
    )


def test_suggest_semantic_type_name_only_and_confidence_ordering() -> None:
    """Verify name-only suggestions work with empty samples and higher sample confidence beats lower-named ties."""
    name_only = suggest_semantic_type("email", "VARCHAR", sample_values=[])
    assert name_only.suggested_type == "email"
    assert name_only.confidence >= 0.7

    # 'address' sorts before 'email' alphabetically, so sample-backed 'email' (0.85) must beat name-only 'address' (0.75).
    sample_wins = suggest_semantic_type("address", "VARCHAR", sample_values=["a@b.com", "c@d.com"])
    assert sample_wins.suggested_type == "email"
    assert sample_wins.confidence > 0.75


def test_pr43_32_profile_num_bins_guard_inf_minmax_denominator_parity_and_tiny_bounds(
    mem_db: duckdb.DuckDBPyConnection,
) -> None:
    """PR43-32: Reject num_bins<=0, exclude ±inf from float min/max, align hist/top-freq denominators, and preserve [1e-9, 5e-9] bounds."""
    mem_db.execute(
        "CREATE TABLE t_pr32 (v DOUBLE); "
        "INSERT INTO t_pr32 VALUES (1.0), (2.0), (3.0), (4.0), (5.0), (6.0), (NULL), (NULL), (NULL), (NULL);"
    )
    with pytest.raises(ValueError, match="num_bins"):
        compute_histogram_buckets(mem_db, "t_pr32", "v", dtype="DOUBLE", num_bins=0)

    # Denominator parity: 6 non-nulls out of 10 total rows -> both top-freq and histogram sum to 60.0%
    top_f = compute_top_frequencies(mem_db, "t_pr32", "v", limit=10, total_rows=10)
    hist_b = compute_histogram_buckets(mem_db, "t_pr32", "v", dtype="DOUBLE", num_bins=3, total_rows=10)
    assert sum(f.percentage for f in top_f) == pytest.approx(60.0, abs=0.01)
    assert sum(b.percentage for b in hist_b) == pytest.approx(60.0, abs=0.01)

    # ±inf excluded from float min/max
    mem_db.execute(
        "CREATE TABLE t_inf (v DOUBLE); "
        "INSERT INTO t_inf VALUES (CAST('-inf' AS DOUBLE)), (1.5), (4.5), (CAST('inf' AS DOUBLE)), (CAST('NaN' AS DOUBLE));"
    )
    m_inf, _ = profile_column_metrics_and_junk(mem_db, "t_inf", "v", dtype="DOUBLE", total_rows=5)
    assert m_inf.min_value == "1.5"
    assert m_inf.max_value == "4.5"

    # Tiny range [1e-9, 5e-9] must not collapse bounds to (0.0, 0.0)
    mem_db.execute("CREATE TABLE t_tiny (v DOUBLE); INSERT INTO t_tiny VALUES (1e-9), (2e-9), (3e-9), (4e-9), (5e-9);")
    tiny_b = compute_histogram_buckets(mem_db, "t_tiny", "v", dtype="DOUBLE", num_bins=4, total_rows=5)
    assert len(tiny_b) == 4
    assert tiny_b[0].bucket_min == pytest.approx(1e-9, rel=1e-6)
    assert tiny_b[-1].bucket_max == pytest.approx(5e-9, rel=1e-6)
    assert all(
        isinstance(b.bucket_min, float) and isinstance(b.bucket_max, float) and b.bucket_max > b.bucket_min
        for b in tiny_b
    )


def test_pr43_61_uts39_confusables_detect_extended_latin_whole_script_cyrillic_and_armenian(
    mem_db: duckdb.DuckDBPyConnection,
) -> None:
    """PR43-61: UTS #39 confusable detection covers Extended Latin+Cyrillic, whole-script Cyrillic homoglyphs, and Armenian without false-flagging normal Russian."""
    mem_db.execute(
        "CREATE TABLE t_uts39 (s VARCHAR); INSERT INTO t_uts39 VALUES "
        "('\u00e9\u00f1\u0440\u0430'), "  # Extended Latin (zero ASCII) + Cyrillic
        "('p\u0585st'), "  # Latin + Armenian oh
        "('\u0430\u043e\u0440\u0435\u0441\u0445'), "  # Whole-script Cyrillic Latin-confusable homoglyphs
        "('\u041e\u041e\u041e \u0420\u043e\u043c\u0430\u0448\u043a\u0430'), "  # Legitimate Russian (not confusable)
        "('PE\u00d1A CAF\u00c9');"  # Legitimate Extended Latin
    )
    _, junk = profile_column_metrics_and_junk(mem_db, "t_uts39", "s", dtype="VARCHAR", total_rows=5)
    assert junk.mixed_script_count == 3


def test_pr43_124_date_infinity_excluded_and_subnormal_double_histogram_preserved(
    mem_db: duckdb.DuckDBPyConnection,
) -> None:
    """PR43-124: DATE ±infinity must be excluded from finite histogram buckets and subnormal DOUBLE (0.0, 5e-324) must not underflow to []."""
    mem_db.execute(
        "CREATE TABLE t_dinf (d DATE); "
        "INSERT INTO t_dinf VALUES (DATE '2020-01-01'), (DATE '2020-06-01'), (DATE '2020-12-31'), (DATE 'infinity'), (DATE '-infinity');"
    )
    dbuckets = compute_histogram_buckets(mem_db, "t_dinf", "d", dtype="DATE", num_bins=3, total_rows=5)
    assert len(dbuckets) == 3
    assert sum(b.count for b in dbuckets) == 3
    assert sum(b.percentage for b in dbuckets) == pytest.approx(60.0, abs=0.01)

    mem_db.execute("CREATE TABLE t_subn (v DOUBLE); INSERT INTO t_subn VALUES (0.0), (5e-324);")
    sbuckets = compute_histogram_buckets(mem_db, "t_subn", "v", dtype="DOUBLE", num_bins=2, total_rows=2)
    assert len(sbuckets) == 2
    assert sum(b.count for b in sbuckets) == 2


def test_pr43_34_single_noisy_digit_does_not_flip_person_name_column() -> None:
    """PR43-34: A single row with a digit in 100 person names must keep full_name classified as person_name."""
    firsts = ["Alice", "Bob", "Carol", "David", "Eve", "Frank", "Grace", "Henry", "Iris", "Jack"]
    lasts = ["Smith", "Jones", "Brown", "Taylor", "Wilson", "Davis", "Clark", "Lewis", "Walker", "Hall"]
    samples = [f"{firsts[i % 10]} {lasts[i // 10]}" for i in range(99)] + ["John Smith 2"]
    sug = suggest_semantic_type("full_name", "VARCHAR", sample_values=samples, total_count=100, distinct_count=100)
    assert sug.suggested_type == "person_name"
    assert sug.confidence >= 0.9


def test_pr43_99_five_digit_us_zip_codes_classify_as_postal_code_not_phone() -> None:
    """PR43-99: 5-digit US ZIP codes must classify as postal_code instead of tying phone and breaking alphabetically."""
    zips = ["10001", "90210", "02138", "60601", "94105", "30301", "78701", "98101"]
    sug = suggest_semantic_type("col_x", "VARCHAR", sample_values=zips, total_count=len(zips), distinct_count=len(zips))
    assert sug.suggested_type == "postal_code"
    assert sug.confidence >= 0.8

    # Valid 7+ digit phone numbers still classify as phone
    phones = ["555-1234", "(415) 555-0199", "+1-212-555-0100", "4155550199"]
    sug_ph = suggest_semantic_type(
        "col_y", "VARCHAR", sample_values=phones, total_count=len(phones), distinct_count=len(phones)
    )
    assert sug_ph.suggested_type == "phone"
