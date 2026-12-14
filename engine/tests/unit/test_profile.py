"""Unit tests for P-08/A-09 fast column profiling, REPEATABLE(seed) sampling, junk detection, and profile cache."""

from __future__ import annotations

import math
import threading
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch

import duckdb
import pytest
from sqlalchemy import select

from fused_engine.jobs.context import JobContext
from fused_engine.normalize import MacroCompiler
from fused_engine.profile import (
    COMPILED_PATTERNS,
    DEFAULT_JUNK_PLACEHOLDERS,
    ColumnMetricsResult,
    ColumnProfile,
    DatasetProfile,
    _batch_profile_metrics_and_junk,
    _build_junk_stats,
    _fetch_batched_profile_slices,
    _scale_junk_counts,
    _should_sample_junk,
    _try_rows,
    compute_histogram_buckets,
    compute_top_frequencies,
    ensure_profile_table,
    evaluate_column_name_heuristics,
    get_column_profile_cache,
    get_profile_cache,
    get_recommended_normalizations,
    invalidate_profile_cache,
    is_float_type,
    is_numeric_type,
    is_temporal_type,
    profile_column_metrics_and_junk,
    run_profile_job,
    save_column_profile,
    submit_profile_job,
    suggest_semantic_type,
)
from fused_engine.schemas import FrequencyItem, HistogramBucket, JunkStats, MacroDefinition, MacroStep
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


@pytest.mark.parametrize(
    ("sem_type", "expected"),
    [
        ("email", ["trim", "lower"]),
        ("phone", ["trim", "phone_e164"]),
        ("person_name", ["trim", "strip_accents", "title", "double_metaphone"]),
        ("date", ["trim", "date_iso"]),
        ("datetime", ["trim", "date_iso"]),
        ("url", ["trim", "lower"]),
        ("ip_address", ["trim", "lower"]),
        ("postal_code", ["trim", "upper"]),
        ("numeric_id", ["trim"]),
        ("uuid", ["trim", "lower"]),
        ("boolean", ["trim", "lower"]),
        ("categorical", ["trim", "upper"]),
        ("free_text", ["trim", "collapse_spaces"]),
        ("address", ["trim", "title", "collapse_spaces"]),
        ("company_name", ["trim", "strip_accents", "upper"]),
        ("numeric", ["trim"]),
        ("unknown", []),
        ("unregistered_type", []),
    ],
)
def test_get_recommended_normalizations_all_types(sem_type: str, expected: list[str]) -> None:
    """Verify get_recommended_normalizations returns exact normalized pipelines for every semantic type."""
    res = get_recommended_normalizations(sem_type)
    assert res == expected
    res.append("mutated")
    assert get_recommended_normalizations(sem_type) == expected


@pytest.mark.parametrize(
    ("col_name", "expected_scores"),
    [
        ("email", {"email": 1.0}),
        ("my_e_mail", {"email": 0.75}),
        ("email_verified", {"email": 0.0}),
        ("phone_verified", {"phone": 0.0}),
        ("file_name", {"person_name": 0.0}),
        ("company_name", {"person_name": 0.0, "company_name": 1.0}),
        ("zz_arbitrary_col", {}),
    ],
)
def test_evaluate_column_name_heuristics_exact_contains_and_negatives(
    col_name: str, expected_scores: dict[str, float]
) -> None:
    """Verify exact (1.0), contains (0.75), and negative (0.0) name heuristic scoring."""
    assert evaluate_column_name_heuristics(col_name) == expected_scores


@pytest.mark.parametrize(
    ("col_name", "expected_winner"),
    [
        ("uuid_email", "uuid"),
        ("email_ip_addr", "email"),
        ("ip_addr_website", "ip_address"),
        ("website_postal", "url"),
        ("postal_dob", "postal_code"),
        ("dob_telephone", "date"),
        ("telephone_flag_", "phone"),
        ("has_first_name", "boolean"),
        ("first_name_company", "person_name"),
        ("company_street", "company_name"),
        ("street_identifier", "address"),
        ("identifier_category", "numeric_id"),
        ("category_notes", "categorical"),
    ],
)
def test_semantic_tie_priority_all_adjacent_pairs(col_name: str, expected_winner: str) -> None:
    """Verify _SEMANTIC_TIE_PRIORITY breaks equal-confidence ties deterministically across all pairs."""
    sug = suggest_semantic_type(col_name, "VARCHAR")
    assert sug.suggested_type == expected_winner
    assert sug.confidence == 0.375


def test_semantic_tie_numeric_vs_categorical_and_numeric_id() -> None:
    """Verify _SEMANTIC_TIE_PRIORITY between numeric_id, numeric, and categorical."""
    num_sug = suggest_semantic_type("val", "DOUBLE", sample_values=[-1.5, 2.5, 3.5], total_count=3, distinct_count=3)
    assert num_sug.suggested_type == "numeric"
    assert num_sug.confidence == 0.7225
    assert num_sug.scores["numeric"] == 0.7225
    assert num_sug.scores["categorical"] == 0.525

    nid_sug = suggest_semantic_type(
        "val", "BIGINT", sample_values=["100", "101", "102", "103", "104"], total_count=5, distinct_count=5
    )
    assert nid_sug.suggested_type == "numeric_id"
    assert nid_sug.scores["numeric_id"] == 0.68
    assert nid_sug.scores["numeric"] == 0.525


@pytest.mark.parametrize(
    ("col", "dtype", "samples", "tot", "dist", "avg_len", "exp_type", "exp_conf", "exp_rule"),
    [
        ("x", "DATE", ["2024-01-01"], 1, 1, None, "date", 0.8075, "value_pattern_dominant(date)"),
        ("x", "TIME", ["12:30:00"], 1, 1, None, "date", 0.8075, "value_pattern_dominant(date)"),
        ("x", "BOOLEAN", ["true", "false"], 2, 2, None, "boolean", 0.8075, "value_pattern_dominant(boolean)"),
        (
            "x",
            "VARCHAR",
            ["2024-01-01T12:30:00Z", "03/15/2024", "15.03.2024"],
            30,
            30,
            None,
            "date",
            0.85,
            "value_pattern_dominant(date)",
        ),
        (
            "x",
            "VARCHAR",
            ["192.168.0.1", "10.0.0.255"],
            30,
            30,
            None,
            "ip_address",
            0.85,
            "value_pattern_dominant(ip_address)",
        ),
        ("x", "VARCHAR", ["https://a.com/x", "www.b.org"], 30, 30, None, "url", 0.85, "value_pattern_dominant(url)"),
        (
            "x",
            "VARCHAR",
            ["SW1A 1AA", "K1A 0B1", "10001-1234"],
            30,
            30,
            None,
            "postal_code",
            0.85,
            "value_pattern_dominant(postal_code)",
        ),
        (
            "x",
            "VARCHAR",
            ["123 Main St.", "456 Oak Ave"],
            30,
            30,
            None,
            "address",
            0.85,
            "value_pattern_dominant(address)",
        ),
        (
            "x",
            "VARCHAR",
            ["Acme Inc.", "Globex LLC"],
            30,
            30,
            None,
            "company_name",
            0.85,
            "value_pattern_dominant(company_name)",
        ),
        (
            "x",
            "VARCHAR",
            ["Alice Smith", "Bob Jones"],
            30,
            30,
            None,
            "person_name",
            0.4275,
            "value_pattern_dominant(person_name)",
        ),
        ("x", "VARCHAR", ["Alice", "Bob"], 30, 30, None, "unknown", 0.0, ""),
        (
            "x",
            "VARCHAR",
            ["Alice", "Bob", "Alice"],
            30,
            30,
            None,
            "categorical",
            0.525,
            "value_pattern_weak(categorical)",
        ),
        (
            "x",
            "VARCHAR",
            ["yes", "no", "true", "false"],
            4,
            2,
            None,
            "boolean",
            0.85,
            "value_pattern_dominant(boolean)",
        ),
        ("x", "VARCHAR", ["yes", "no", "maybe"], 3, 3, None, "categorical", 0.525, "value_pattern_weak(categorical)"),
        (
            "x",
            "VARCHAR",
            ["a " * 20] * 4 + ["nospace" * 5],
            30,
            30,
            None,
            "free_text",
            0.7225,
            "value_pattern_dominant(free_text)",
        ),
        (
            "x",
            "VARCHAR",
            ["a " * 20] * 3 + ["nospace" * 5] * 2,
            5,
            5,
            40.0,
            "categorical",
            0.525,
            "value_pattern_weak(categorical)",
        ),
        ("x", "VARCHAR", ["short a b"] * 4, 4, 4, 35.0, "categorical", 0.525, "value_pattern_weak(categorical)"),
        ("x", "VARCHAR", ["short a b"] * 4, 4, 4, 35.1, "free_text", 0.7225, "value_pattern_dominant(free_text)"),
        ("email", "VARCHAR", ["a@b.com", "not_email"], 2, 2, None, "dual_test", 0.0, ""),
        ("email", "VARCHAR", ["not_an_email"], 30, 30, None, "unknown", 0.0, ""),
        ("email", "VARCHAR", ["a@b.com"] + ["bad"] * 9, 30, 30, None, "email", 0.0, ""),
        ("email", "VARCHAR", None, 0, 0, None, "email", 0.75, "name_heuristic_dominant(email)"),
        ("phone", "BIGINT", ["5551234", "5555678"], 2, 2, None, "phone", 1.0, "dual_evidence(phone)"),
        ("x", "BIGINT", ["5551234", "5555678"], 2, 2, None, "numeric_id", 0.68, "value_pattern_dominant(numeric_id)"),
        (
            "x",
            "VARCHAR",
            ["1", "2", "3", "4", "5", "6"],
            200,
            26,
            None,
            "categorical",
            0.525,
            "value_pattern_weak(categorical)",
        ),
        ("x", "VARCHAR", ["a", "b", "c", "d", "e", "f"], 200, 30, None, "unknown", 0.0, ""),
        ("x", "VARCHAR", ["a", "b", "c", "d", "e", "f"], 50, 26, None, "unknown", 0.0, ""),
        (
            "x",
            "VARCHAR",
            ["a", "b", "c", "d", "e", "f"],
            51,
            7,
            None,
            "categorical",
            0.525,
            "value_pattern_weak(categorical)",
        ),
        (
            "x",
            "VARCHAR",
            ["a", "b", "c", "d", "e", "f"],
            0,
            25,
            None,
            "categorical",
            0.525,
            "value_pattern_weak(categorical)",
        ),
        ("x", "VARCHAR", ["a", "b", "c", "d", "e", "f"], 0, 26, None, "unknown", 0.0, ""),
        ("x", "VARCHAR", ["a", "b"], 0, 0, None, "unknown", 0.0, ""),
    ],
)
def test_semantic_patterns_boundaries_and_combine_pair(
    col: str,
    dtype: str,
    samples: list[str] | None,
    tot: int,
    dist: int,
    avg_len: float | None,
    exp_type: str,
    exp_conf: float,
    exp_rule: str,
) -> None:
    """Verify COMPILED_PATTERNS, categorical/free_text/boolean/numeric boundaries, and _combine_pair scores."""
    sug = suggest_semantic_type(
        col, dtype, sample_values=samples, total_count=tot, distinct_count=dist, avg_length=avg_len
    )
    if exp_type == "dual_test":
        assert sug.suggested_type == "email"
        assert sug.confidence == 0.75
        assert "dual_evidence(email)" in sug.matched_rules
    elif col == "email" and samples and len(samples) == 10:
        # sv == 0.1 must NOT hit the sv < 0.1 suppression (which yields 0.05)
        assert sug.scores["email"] == 0.2
    else:
        assert sug.suggested_type == exp_type
        assert sug.confidence == exp_conf
        if exp_rule:
            assert exp_rule in sug.matched_rules


def test_semantic_numeric_id_density_person_suppression_and_junk_thresholds(mem_db: duckdb.DuckDBPyConnection) -> None:
    """Verify numeric_id distinct-ratio, person_name digit/url suppression, junk thresholds, and DuckDB sampling."""
    nid_lo = suggest_semantic_type(
        "x", "VARCHAR", sample_values=["1", "2", "3", "4", "x"], total_count=10, distinct_count=5
    )
    assert nid_lo.scores["numeric_id"] == 0.16
    nid_hi = suggest_semantic_type(
        "x", "VARCHAR", sample_values=["1", "2", "3", "4", "x"], total_count=10, distinct_count=6
    )
    assert nid_hi.scores["numeric_id"] == 0.448
    nid_miss = suggest_semantic_type(
        "x", "VARCHAR", sample_values=["1", "2", "3", "x", "y"], total_count=10, distinct_count=10
    )
    assert nid_miss.scores["numeric_id"] == 0.0

    # digit_ratio >= 0.2 or url >= 0.2 suppresses person_name
    pn_digit = suggest_semantic_type(
        "x", "VARCHAR", sample_values=["Alice", "Bob", "Carol", "Dave", "E1"], total_count=5, distinct_count=5
    )
    assert pn_digit.scores["person_name"] == 0.0
    pn_url = suggest_semantic_type(
        "x", "VARCHAR", sample_values=["a.com", "Alice", "Bob", "Carol", "Dave"], total_count=5, distinct_count=5
    )
    assert pn_url.scores["person_name"] == 0.0

    # Junk percentage thresholds: 50.0 (0.7), 20.0 (0.85), 5.0 (0.95), 4.9+ctrl (0.95), 4.9+no_ctrl (1.0), <0.35->unknown
    assert suggest_semantic_type("email", "VARCHAR", junk_stats=JunkStats(junk_percentage=50.0)).confidence == 0.525
    assert suggest_semantic_type("email", "VARCHAR", junk_stats=JunkStats(junk_percentage=49.9)).confidence == 0.6375
    assert suggest_semantic_type("email", "VARCHAR", junk_stats=JunkStats(junk_percentage=20.0)).confidence == 0.6375
    assert suggest_semantic_type("email", "VARCHAR", junk_stats=JunkStats(junk_percentage=19.9)).confidence == 0.7125
    assert suggest_semantic_type("email", "VARCHAR", junk_stats=JunkStats(junk_percentage=5.0)).confidence == 0.7125
    assert suggest_semantic_type("email", "VARCHAR", junk_stats=JunkStats(junk_percentage=4.9)).confidence == 0.75
    assert (
        suggest_semantic_type(
            "email", "VARCHAR", junk_stats=JunkStats(junk_percentage=4.9, control_char_count=1)
        ).confidence
        == 0.7125
    )

    drop_unk = suggest_semantic_type("my_e_mail", "VARCHAR", junk_stats=JunkStats(junk_percentage=50.0))
    assert (drop_unk.suggested_type, drop_unk.confidence) == ("unknown", 0.0)
    keep_mod = suggest_semantic_type("my_e_mail", "VARCHAR", junk_stats=JunkStats(junk_percentage=5.0))
    assert (keep_mod.suggested_type, keep_mod.confidence) == ("email", 0.3562)

    # Whitespace & control_char norm injection on type without default trim
    ws_unk = suggest_semantic_type(
        "zzz", "VARCHAR", junk_stats=JunkStats(leading_whitespace_count=1, control_char_count=1)
    )
    assert ws_unk.suggested_type == "unknown"
    assert ws_unk.recommended_normalizations == ["trim", "collapse_spaces"]
    tws_unk = suggest_semantic_type("zzz", "VARCHAR", junk_stats=JunkStats(trailing_whitespace_count=1))
    assert tws_unk.recommended_normalizations == ["trim"]

    # Ground-truth exclusions
    for gt_col in ("cluster", "ground_truth", "__fuse_truth_cluster", "rec_id", "__raw_rec_id"):
        gt_sug = suggest_semantic_type(gt_col, "VARCHAR")
        assert (gt_sug.suggested_type, gt_sug.confidence, gt_sug.scores) == ("ground_truth", 1.0, {"ground_truth": 1.0})

    # top_frequencies & DuckDB cur sampling fallback
    freq_sug = suggest_semantic_type(
        "col_f", "VARCHAR", top_frequencies=[FrequencyItem(value="a@b.com", count=5, percentage=100.0)]
    )
    assert freq_sug.suggested_type == "email"

    mem_db.execute(
        "CREATE VIEW src_sem_smp AS SELECT 'u@x.org' AS col_db UNION ALL SELECT NULL UNION ALL SELECT 'v@y.org'"
    )
    db_sug = suggest_semantic_type("col_db", "VARCHAR", cur=mem_db, source_name="sem_smp", seed=7)
    assert db_sug.suggested_type == "email"


def test_profile_cache_roundtrip_missing_empty_and_invalidation(
    mem_db: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify cache.py round-trip, naive/aware timestamps, empty/missing cache, and all invalidation paths."""
    assert get_profile_cache(mem_db, "missing_tbl") is None
    assert get_column_profile_cache(mem_db, "missing_tbl", "c") is None

    ensure_profile_table(mem_db, "empty_tbl")
    assert get_profile_cache(mem_db, "empty_tbl") is None

    t1 = datetime(2025, 1, 1, 12, 0, 0, tzinfo=UTC).replace(tzinfo=None)
    t2 = datetime(2025, 1, 2, 12, 0, 0, tzinfo=UTC)
    cp1 = ColumnProfile(
        "c1",
        "VARCHAR",
        10,
        2,
        20.0,
        5,
        None,
        None,
        None,
        [FrequencyItem(value="a", count=3, percentage=30.0)],
        [HistogramBucket(bucket_index=0, bucket_min=0.0, bucket_max=1.0, count=2, percentage=20.0)],
        None,
        None,
        None,
        t1,
    )
    cp2 = ColumnProfile("c2", "DOUBLE", 10, 0, 0.0, 8, "1.0", "9.0", 3.0, [], [], JunkStats(), "numeric", 0.85, t2)
    save_column_profile(mem_db, "rt", cp1)
    save_column_profile(mem_db, "rt", cp2)

    got_c1 = get_column_profile_cache(mem_db, "rt", "c1")
    assert got_c1 is not None
    assert (
        got_c1.min_value,
        got_c1.max_value,
        got_c1.avg_string_length,
        got_c1.suggested_semantic_type,
        got_c1.confidence,
    ) == (None, None, None, None, None)
    assert got_c1.profiled_at.tzinfo is not None
    assert got_c1.top_frequencies == [FrequencyItem(value="a", count=3, percentage=30.0)]
    assert got_c1.histogram_buckets == [
        HistogramBucket(bucket_index=0, bucket_min=0.0, bucket_max=1.0, count=2, percentage=20.0)
    ]

    ds = get_profile_cache(mem_db, "rt")
    assert isinstance(ds, DatasetProfile)
    assert (ds.source_name, ds.row_count, len(ds.columns), ds.profiled_at) == ("rt", 10, 2, t2)

    # Invalidate VIEW, explicit cache_dir, temp_directory fallback, and closed connection error
    mem_db.execute("CREATE VIEW profile_v_inv AS SELECT 'c' AS column_name")
    cdir = tmp_path / "explicit_cache"
    cdir.mkdir()
    pq_v = cdir / "profile_v_inv.parquet"
    pq_v.write_bytes(b"pq")
    assert invalidate_profile_cache(mem_db, "v_inv", cache_dir=cdir) is True
    assert not pq_v.exists()

    temp_root = tmp_path / "proj_td"
    (temp_root / "cache").mkdir(parents=True)
    td_dir = temp_root / "temp"
    td_dir.mkdir()
    pq_td = temp_root / "cache" / "profile_td_src.parquet"
    pq_td.write_bytes(b"pq")
    mem_db.execute(f"SET temp_directory = '{td_dir.as_posix()}'")
    assert invalidate_profile_cache(mem_db, "td_src") is True
    assert not pq_td.exists()

    with ProjectStore(":memory:", in_memory=True) as mem_st:
        assert invalidate_profile_cache(mem_st.get_duckdb_connection(), "any_s", project_store=mem_st) is True

    closed_con = duckdb.connect(":memory:")
    closed_con.close()
    assert invalidate_profile_cache(closed_con, "rt") is False
    assert is_temporal_type("TIME") is False
    assert is_temporal_type("TIMESTAMP_S") is True


def test_metrics_junk_patterns_and_top_frequencies(mem_db: duckdb.DuckDBPyConnection) -> None:
    """Verify empty tables, isolated junk patterns, breakdown scaling, and frequency limits/boundaries."""
    mem_db.execute("CREATE TABLE t_empty (c VARCHAR, v DOUBLE)")
    m_emp, j_emp = profile_column_metrics_and_junk(mem_db, "t_empty", "c", dtype="VARCHAR", total_rows=0)
    assert (m_emp.total_count, m_emp.null_percentage, j_emp.junk_percentage) == (0, 0.0, 0.0)
    assert compute_top_frequencies(mem_db, "t_empty", "c", total_rows=0) == []
    assert compute_histogram_buckets(mem_db, "t_empty", "v", dtype="DOUBLE", total_rows=0) == []

    mem_db.execute(
        "CREATE TABLE t_iso (ws VARCHAR, ct VARCHAR, em VARCHAR, ph VARCHAR, mx VARCHAR); "
        "INSERT INTO t_iso VALUES (' a', chr(2), '', 'n/a', '\u03b1\u0585');"
    )
    for col, pat in (
        ("ws", ["untrimmed_whitespace"]),
        ("ct", ["control_characters"]),
        ("em", ["empty_strings", "placeholder_values"]),
        ("ph", ["placeholder_values"]),
        ("mx", ["mixed_script_confusables"]),
    ):
        _, jk = profile_column_metrics_and_junk(mem_db, "t_iso", col, total_rows=1)
        assert jk.detected_patterns == pat

    _, jk_emp_only = profile_column_metrics_and_junk(mem_db, "t_iso", "em", total_rows=1, placeholders=set())
    assert jk_emp_only.detected_patterns == ["empty_strings"]

    _, jk_no_ph = profile_column_metrics_and_junk(mem_db, "t_iso", "ph", total_rows=1, placeholders=set())
    assert (jk_no_ph.placeholder_count, jk_no_ph.placeholder_breakdown) == (0, {})
    assert "n/a" in DEFAULT_JUNK_PLACEHOLDERS

    mem_db.execute(
        "CREATE TABLE t_bd (c VARCHAR); INSERT INTO t_bd SELECT CASE WHEN i < 2 THEN 'na' ELSE 'ok' END FROM range(10) t(i)"
    )
    _, jk_bd = profile_column_metrics_and_junk(
        mem_db, "t_bd", "c", total_rows=500_001, breakdown_table="t_bd", breakdown_sample_rows=5
    )
    assert jk_bd.placeholder_breakdown["na"] == 4

    mem_db.execute("CREATE TABLE t_nulls (c VARCHAR, v DOUBLE); INSERT INTO t_nulls VALUES (NULL, NULL), (NULL, NULL)")
    assert compute_top_frequencies(mem_db, "t_nulls", "c") == []
    assert compute_histogram_buckets(mem_db, "t_nulls", "v", dtype="DOUBLE") == []

    mem_db.execute(
        "CREATE TABLE t_freq15 (c VARCHAR); INSERT INTO t_freq15 SELECT 'k_' || printf('%02d', i % 15) FROM range(30) t(i)"
    )
    assert len(compute_top_frequencies(mem_db, "t_freq15", "c")) == 10
    assert compute_top_frequencies(mem_db, "t_freq15", "c", sample_rows=0) == []
    scaled_f = compute_top_frequencies(mem_db, "t_freq15", "c", limit=2, total_rows=60, sample_rows=30)
    assert (scaled_f[0].count, scaled_f[0].percentage) == (4, 6.6667)


def test_metrics_histogram_spans_and_boundaries(mem_db: duckdb.DuckDBPyConnection) -> None:
    """Verify 100k/100k+1 sampling boundaries, invalid num_bins, constant buckets, and medium/small/tiny spans."""
    mem_db.execute("CREATE TABLE t_100k AS SELECT i % 2 AS k FROM range(100000) t(i)")
    assert compute_top_frequencies(mem_db, "t_100k", "k", total_rows=100_000)[0].count == 50_000
    assert len(compute_histogram_buckets(mem_db, "t_100k", "k", dtype="BIGINT", num_bins=1, total_rows=100_000)) == 1

    mem_db.execute("CREATE TABLE t_100k1 AS SELECT i % 2 AS k FROM range(100001) t(i)")
    assert len(compute_top_frequencies(mem_db, "t_100k1", "k")) == 2
    assert len(compute_histogram_buckets(mem_db, "t_100k1", "k", dtype="BIGINT")) == 10

    for bad_bins in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="num_bins"):
            compute_histogram_buckets(mem_db, "t_100k", "k", dtype="DOUBLE", num_bins=bad_bins)  # type: ignore[arg-type]

    assert compute_histogram_buckets(mem_db, "t_100k", "k", dtype="VARCHAR") == []
    assert compute_histogram_buckets(mem_db, "t_100k", "k", dtype="DOUBLE", sample_rows=0) == []

    mem_db.execute(
        "CREATE TABLE t_const (v DOUBLE, d DATE); INSERT INTO t_const VALUES (0.0, DATE '2024-01-01'), (0.0, DATE '2024-01-01'), (NULL, NULL)"
    )
    c_num = compute_histogram_buckets(mem_db, "t_const", "v", dtype="DOUBLE", num_bins=4, total_rows=3)
    assert len(c_num) == 1
    assert (c_num[0].bucket_min, c_num[0].bucket_max, c_num[0].count, c_num[0].percentage) == (0.0, 0.0, 2, 66.6667)
    c_dt = compute_histogram_buckets(mem_db, "t_const", "d", dtype="DATE", num_bins=4, total_rows=3)
    assert (c_dt[0].bucket_min, c_dt[0].bucket_max, c_dt[0].count) == ("2024-01-01", "2024-01-01", 2)

    mem_db.execute(
        "CREATE TABLE t_spans (med DOUBLE, sml DOUBLE, tiny DOUBLE, ts TIMESTAMP); INSERT INTO t_spans VALUES (0.0, 1e-6, 0.0, TIMESTAMP '2024-01-01 00:00:00'), (10.0, 5e-6, 1e-13, TIMESTAMP '2024-01-02 12:00:00')"
    )
    med_b = compute_histogram_buckets(mem_db, "t_spans", "med", dtype="DOUBLE", num_bins=5, total_rows=2)
    assert (med_b[0].bucket_min, med_b[0].bucket_max, med_b[0].count, med_b[1].count, med_b[4].count) == (
        0.0,
        2.0,
        1,
        0,
        1,
    )
    sml_b = compute_histogram_buckets(mem_db, "t_spans", "sml", dtype="DOUBLE", num_bins=4, total_rows=2)
    assert sml_b[1].bucket_min == 2e-6
    tiny_b = compute_histogram_buckets(mem_db, "t_spans", "tiny", dtype="DOUBLE", num_bins=2, total_rows=2)
    assert tiny_b[-1].bucket_max == 1e-13
    ts_b = compute_histogram_buckets(mem_db, "t_spans", "ts", dtype="TIMESTAMP", num_bins=2, total_rows=2)
    assert ts_b[0].bucket_min == "2024-01-01 00:00:00"


def test_profile_runner_orchestration_errors_sampling_and_resume(tmp_path: Path) -> None:
    """Verify submit_profile_job, run_profile_job error guards, sample_size boundaries, disk Parquet write, and resume."""
    fake_jm = MagicMock()
    fake_jm.submit_job.return_value = "j_prof_1"
    jid = submit_profile_job("store_x", "src_x", columns=["a"], sample_size=50, job_manager=fake_jm)
    assert jid == "j_prof_1"
    assert fake_jm.submit_job.call_args.kwargs["params"] == {
        "source_name": "src_x",
        "columns": ["a"],
        "sample_size": 50,
    }

    with ProjectStore(tmp_path / "p_run_err") as st:
        st.initialize_layout("ProfRunner")
        pcon = st.get_duckdb_connection()
        pcon.execute("CREATE VIEW src_p1 AS SELECT i AS __row, i AS id, 'v' || i AS name FROM range(100) t(i)")
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="jr_bad", kind="profile", status="running"),
                    Job(id="jr_sub", kind="profile", status="running"),
                    Job(id="jr_smp", kind="profile", status="running"),
                    Job(id="jr_res", kind="profile", status="running"),
                ]
            )
            s.commit()

        with pytest.raises(ValueError, match="Invalid source identifier"):
            run_profile_job(JobContext("jr_bad", "profile", {"source_name": "bad-name!"}, st, threading.Event()))
        with pytest.raises(ValueError, match="does not exist"):
            run_profile_job(JobContext("jr_bad", "profile", {"source_name": "missing"}, st, threading.Event()))
        with pytest.raises(ValueError, match="not found"):
            run_profile_job(
                JobContext("jr_bad", "profile", {"source_name": "p1", "columns": ["nope"]}, st, threading.Event())
            )

        run_profile_job(
            JobContext(
                "jr_sub",
                "profile",
                {"source_name": "p1", "columns": ["id"], "sample_size": True},
                st,
                threading.Event(),
            )
        )
        assert get_column_profile_cache(pcon, "p1", "id") is not None
        assert get_column_profile_cache(pcon, "p1", "name") is None
        assert (st.cache_dir / "profile_p1.parquet").is_file()
        assert st.get_table_count("p1") == 100

        invalidate_profile_cache(pcon, "p1", project_store=st)
        run_profile_job(
            JobContext("jr_smp", "profile", {"source_name": "p1", "sample_size": 25}, st, threading.Event())
        )
        cp_smp = get_column_profile_cache(pcon, "p1", "name")
        assert cp_smp is not None
        assert cp_smp.total_count == 25

        ctx_res = JobContext("jr_res", "profile", {"source_name": "p1"}, st, threading.Event())
        ctx_res.record_checkpoint("column", "id", str(st.duckdb_path), 100, 1, "done")
        ctx_res.record_checkpoint("column", "name", str(st.duckdb_path), 100, 1, "done")
        ensure_profile_table(pcon, "p1")
        pcon.execute("DELETE FROM profile_p1 WHERE column_name = 'name'")
        prog_events: list[tuple[int, int, int | None]] = []
        orig_rp = ctx_res.report_progress

        def _cap_rp(units_done: int, units_total: int, eta_s: int | None = None, rows_out: int | None = None) -> None:
            prog_events.append((units_done, units_total, eta_s))
            orig_rp(units_done=units_done, units_total=units_total, eta_s=eta_s, rows_out=rows_out)

        with patch.object(ctx_res, "report_progress", side_effect=_cap_rp):
            run_profile_job(ctx_res)
        assert prog_events[0] == (1, 4, None)
        assert prog_events[1] == (2, 4, None)
        assert prog_events[2][0:2] == (3, 4)
        assert prog_events[2][2] is not None
        assert prog_events[3] == (4, 4, 0)
        assert (cp_res := get_column_profile_cache(pcon, "p1", "name")) is not None
        assert cp_res.total_count == 100


def test_profile_runner_empty_view_and_exact_100k_boundary(tmp_path: Path) -> None:
    """Verify run_profile_job handles 0-row views and does not sample at exact 100,000 rows."""
    with ProjectStore(tmp_path / "p_run_100k") as st:
        st.initialize_layout("Prof100k")
        pcon = st.get_duckdb_connection()
        pcon.execute("CREATE VIEW src_p_empty AS SELECT 1 AS id, 'x' AS v WHERE 1 = 0")
        pcon.execute("CREATE VIEW src_p_100k AS SELECT i AS id FROM range(100000) t(i)")
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="jr_emp", kind="profile", status="running"),
                    Job(id="jr_100k", kind="profile", status="running"),
                ]
            )
            s.commit()
        run_profile_job(JobContext("jr_emp", "profile", {"source_name": "p_empty"}, st, threading.Event()))
        assert (cp_emp := get_column_profile_cache(pcon, "p_empty", "id")) is not None
        assert cp_emp.total_count == 0
        with patch("fused_engine.profile.compute_top_frequencies", wraps=compute_top_frequencies) as spy_tf:
            run_profile_job(JobContext("jr_100k", "profile", {"source_name": "p_100k"}, st, threading.Event()))
        assert spy_tf.call_args.args[1] == "src_p_100k"
        assert spy_tf.call_args.kwargs.get("sample_rows") is None
