"""Background profiling job submission and checkpointed column-profiling execution."""

from __future__ import annotations

import contextlib
import importlib
import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from fused_engine import sqlutil as su
from fused_engine.profile.cache import (
    PROFILE_COLUMNS_SQL,
    ColumnMetricsResult,
    ColumnProfile,
    _pkg_attr,
    ensure_profile_table,
    get_column_profile_cache,
    save_column_profile,
)
from fused_engine.profile.metrics import (
    _batch_profile_metrics_and_junk,
    compute_histogram_buckets,
    compute_top_frequencies,
    profile_column_metrics_and_junk,
)
from fused_engine.profile.semantic import suggest_semantic_type

if TYPE_CHECKING:
    from collections.abc import Mapping

    import duckdb

    from fused_engine.schemas import JunkStats
    from fused_engine.schemas.common import JobContext


def submit_profile_job(
    store: Any,
    source_name: str,
    columns: list[str] | None = None,
    sample_size: int | None = None,
    job_manager: Any = None,
) -> str:
    jm = job_manager or importlib.import_module("fused_engine.jobs.manager").job_manager
    return str(
        jm.submit_job(
            store=store,
            kind="profile",
            params={"source_name": source_name, "columns": columns, "sample_size": sample_size},
            runner=run_profile_job,
        )
    )


def _prepare_profile_tables(
    cur: duckdb.DuckDBPyConnection,
    view_name: str,
    source_name: str,
    targets: list[str],
    total_rows: int,
    sample_cap: int | None,
    seed: int,
) -> tuple[str | None, str, int, str, int | None]:
    cap = (
        sample_cap
        if sample_cap is not None and total_rows > sample_cap
        else (100_000 if sample_cap is None and total_rows > 100_000 else None)
    )
    if not targets or cap is None:
        return None, view_name, total_rows, view_name, None
    smp_tbl = f"_fuse_prof_smp_{source_name}"
    proj = ", ".join(su.escape_identifier(c) for c in targets)
    cur.execute(
        f"CREATE OR REPLACE TEMP TABLE {su.escape_identifier(smp_tbl)} AS SELECT {proj} FROM {su.escape_identifier(view_name)} USING SAMPLE reservoir({cap} ROWS) REPEATABLE ({seed})"  # noqa: S608
    )
    smp_rows = su.count_table_rows(cur, smp_tbl)
    return (
        (smp_tbl, smp_tbl, smp_rows, smp_tbl, None)
        if sample_cap is not None
        else (smp_tbl, view_name, total_rows, smp_tbl, smp_rows)
    )


def _resolve_profile_targets(
    cur: duckdb.DuckDBPyConnection, view_name: str, req_cols: Any
) -> tuple[dict[str, str], list[str]]:
    if not su.table_exists(cur, view_name):
        raise ValueError(f"Source table or view '{view_name}' does not exist in DuckDB.")
    schema = {
        str(c[0]): str(c[1])
        for c in cur.execute(f"DESCRIBE {su.escape_identifier(view_name)}").fetchall()
        if str(c[0]) != "__row"
    }
    if not req_cols:
        return schema, list(schema)
    targets = [c for c in req_cols if c in schema]
    if not targets:
        raise ValueError(f"Requested columns {req_cols} not found in '{view_name}'")
    return schema, targets


def _profile_single_column(
    ctx: JobContext,
    cur: duckdb.DuckDBPyConnection,
    source_name: str,
    col: str,
    dt: str,
    prof_tbl: str,
    prof_rows: int,
    fh_tbl: str,
    fh_smp_rows: int | None,
    batched: Mapping[str, tuple[ColumnMetricsResult, JunkStats]],
    seed: int,
    chk_out: str,
    total_rows: int,
) -> int:
    time_mod = _pkg_attr("time", time)
    col_metrics_fn = _pkg_attr("profile_column_metrics_and_junk", profile_column_metrics_and_junk)
    top_freq_fn = _pkg_attr("compute_top_frequencies", compute_top_frequencies)
    hist_fn = _pkg_attr("compute_histogram_buckets", compute_histogram_buckets)
    sug_fn = _pkg_attr("suggest_semantic_type", suggest_semantic_type)
    save_fn = _pkg_attr("save_column_profile", save_column_profile)
    c_t0 = float(time_mod.monotonic())
    m, jk = (
        batched[col]
        if col in batched
        else col_metrics_fn(
            cur, prof_tbl, col, dt, prof_rows, breakdown_table=fh_tbl, breakdown_sample_rows=fh_smp_rows
        )
    )
    eff_rows = m.total_count
    ctx.check_cancelled()
    freqs = top_freq_fn(cur, fh_tbl, col, 10, eff_rows, seed=seed, sample_rows=fh_smp_rows)
    ctx.check_cancelled()
    hist = hist_fn(cur, fh_tbl, col, dt, 10, eff_rows, seed=seed, sample_rows=fh_smp_rows)
    ctx.check_cancelled()
    sg_cur = None if m.null_count >= m.total_count else cur
    sg = sug_fn(
        col,
        dt,
        total_count=m.total_count,
        distinct_count=m.distinct_count,
        avg_length=m.avg_string_length,
        top_frequencies=freqs,
        junk_stats=jk,
        cur=sg_cur,
        source_name=source_name,
        seed=seed,
    )
    save_fn(
        cur,
        source_name,
        ColumnProfile(
            col,
            dt,
            m.total_count,
            m.null_count,
            m.null_percentage,
            m.distinct_count,
            m.min_value,
            m.max_value,
            m.avg_string_length,
            freqs,
            hist,
            jk,
            sg.suggested_type,
            sg.confidence,
            datetime.now(UTC),
        ),
    )
    ctx.record_checkpoint("column", col, chk_out, total_rows, int((float(time_mod.monotonic()) - c_t0) * 1000), "done")
    return eff_rows


def _run_profile_columns_loop(
    ctx: JobContext,
    cur: duckdb.DuckDBPyConnection,
    source_name: str,
    schema: Mapping[str, str],
    targets: list[str],
    prof_tbl: str,
    prof_rows: int,
    fh_tbl: str,
    fh_smp_rows: int | None,
    seed: int,
    chk_out: str,
    total_rows: int,
    units_total: int,
) -> None:
    time_mod = _pkg_attr("time", time)
    batch_fn = _pkg_attr("_batch_profile_metrics_and_junk", _batch_profile_metrics_and_junk)
    single_fn = _pkg_attr("_profile_single_column", _profile_single_column)
    session_t0 = float(time_mod.monotonic())
    pending = [
        (c, schema[c])
        for c in targets
        if not (ctx.is_checkpoint_done("column", c) and get_column_profile_cache(cur, source_name, c) is not None)
    ]
    batched = batch_fn(cur, prof_tbl, pending, prof_rows, fh_tbl, fh_smp_rows, ctx=ctx)
    session_done = 0
    for idx, col in enumerate(targets, 1):
        ctx.check_cancelled()
        done = 1 + idx
        if ctx.is_checkpoint_done("column", col) and get_column_profile_cache(cur, source_name, col) is not None:
            ctx.report_progress(units_done=done, units_total=units_total, rows_out=total_rows)
            continue
        eff_rows = int(
            single_fn(
                ctx,
                cur,
                source_name,
                col,
                schema[col],
                prof_tbl,
                prof_rows,
                fh_tbl,
                fh_smp_rows,
                batched,
                seed,
                chk_out,
                total_rows,
            )
        )
        if eff_rows > 0:
            prof_rows = eff_rows
        session_done += 1
        elapsed = max(float(time_mod.monotonic()) - session_t0, 0.001)
        eta_s = int((units_total - done) / (session_done / elapsed))
        ctx.report_progress(units_done=done, units_total=units_total, eta_s=eta_s, rows_out=total_rows)


def _parse_profile_sample_cap(raw_ss: Any) -> int | None:
    if isinstance(raw_ss, int) and not isinstance(raw_ss, bool) and raw_ss > 0:
        return int(raw_ss)
    return None


def _cleanup_profile_cursor(cur: duckdb.DuckDBPyConnection, smp_tbl: str | None) -> None:
    if smp_tbl:
        with contextlib.suppress(Exception):
            cur.execute(f"DROP TABLE IF EXISTS {su.escape_identifier(smp_tbl)}")
    with contextlib.suppress(Exception):
        cur.close()


def run_profile_job(ctx: JobContext) -> None:
    time_mod = _pkg_attr("time", time)
    source_name = ctx.params.get("source_name") or "default"
    if not su.SAFE_IDENTIFIER_REGEX.match(source_name):
        raise ValueError(f"Invalid source identifier: '{source_name}'")
    t0 = float(time_mod.monotonic())
    cur = ctx.get_duckdb_cursor()
    view_name = f"src_{source_name}"
    sample_cap = _parse_profile_sample_cap(ctx.params.get("sample_size"))
    read_cfg = getattr(ctx.store, "read_config", None)
    seed = su.resolve_project_seed(read_cfg() if callable(read_cfg) else None)
    smp_tbl: str | None = None
    try:
        ctx.check_cancelled()
        schema, targets = _resolve_profile_targets(cur, view_name, ctx.params.get("columns"))
        total_rows = su.count_table_rows(cur, view_name, ctx.store, source_name)
        if callable(upd_cnt := getattr(ctx.store, "update_table_count", None)):
            with contextlib.suppress(Exception):
                upd_cnt(source_name, total_rows)
        smp_tbl, prof_tbl, prof_rows, fh_tbl, fh_smp_rows = _prepare_profile_tables(
            cur, view_name, source_name, targets, total_rows, sample_cap, seed
        )
        ensure_profile_table(cur, source_name)
        chk_out = str(ctx.store.duckdb_path) if not ctx.store.in_memory else view_name
        units_total = len(targets) + 2
        ctx.record_checkpoint(
            "init", source_name, chk_out, total_rows, int((float(time_mod.monotonic()) - t0) * 1000), "done"
        )
        ctx.report_progress(units_done=1, units_total=units_total, rows_out=total_rows)
        _run_profile_columns_loop(
            ctx,
            cur,
            source_name,
            schema,
            targets,
            prof_tbl,
            prof_rows,
            fh_tbl,
            fh_smp_rows,
            seed,
            chk_out,
            total_rows,
            units_total,
        )
        ctx.check_cancelled()
        if not ctx.store.in_memory:
            ptbl = f"profile_{source_name}"
            ctx.store.write_parquet_atomic(
                f"SELECT {PROFILE_COLUMNS_SQL} FROM {su.escape_identifier(ptbl)}",  # noqa: S608
                ctx.store.cache_dir / f"{ptbl}.parquet",
                con=cur,
                mount_view_as=ptbl,
            )
        ctx.record_checkpoint(
            "cache", source_name, chk_out, total_rows, int((float(time_mod.monotonic()) - t0) * 1000), "done"
        )
        ctx.report_progress(units_done=units_total, units_total=units_total, eta_s=0, rows_out=total_rows)
    finally:
        _cleanup_profile_cursor(cur, smp_tbl)
