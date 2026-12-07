"""DuckDB column metrics, UTS #39 junk detection, top frequencies, and histogram buckets."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from fused_engine import sqlutil as su
from fused_engine.profile.cache import (
    ColumnMetricsResult,
    _pkg_attr,
    _table_count,
    _table_ref,
    _try_rows,
    is_float_type,
    is_numeric_type,
    is_temporal_type,
)
from fused_engine.schemas import FrequencyItem, HistogramBucket, JunkStats

if TYPE_CHECKING:
    import duckdb

    from fused_engine.schemas.common import JobContext

_CTRL_PAT, _CYR_GRK_PAT = (
    "[\\x00-\\x08\\x0b\\x0c\\x0e-\\x1f\\x7f\ufffd\ufeff]",
    "[\u0400-\u04ff\u0500-\u052f\u0370-\u03ff]",
)
_EP0 = datetime(1970, 1, 1, tzinfo=UTC)
_JUNK_SAMPLE_THRESHOLD = 500_000
DEFAULT_JUNK_PLACEHOLDERS: frozenset[str] = frozenset(
    {
        "",
        "n/a",
        "na",
        "null",
        "none",
        "-",
        "--",
        "---",
        ".",
        "..",
        "...",
        "?",
        "???",
        "missing",
        "undefined",
        "test",
        "unknown",
        "unk",
        "nil",
        "#n/a",
        "n.a.",
        "blank",
        "void",
        "asdf",
        "xxx",
        "999999",
        "-999",
    }
)


def _junk_filter_sql(ce: str, ph_sql: str) -> str:
    vs = f"CAST({ce} AS VARCHAR)"
    cm, mm = (
        f"REGEXP_MATCHES({vs}, '{_CTRL_PAT}')",
        f"REGEXP_MATCHES({vs}, '[A-Za-z]') AND REGEXP_MATCHES({vs}, '{_CYR_GRK_PAT}')",
    )
    conds = (
        f"{vs} != TRIM({vs})",
        f"{vs} != LTRIM({vs})",
        f"{vs} != RTRIM({vs})",
        cm,
        f"{vs} = ''",
        f"LOWER(TRIM({vs})) IN ({ph_sql})",
        f"({vs} != TRIM({vs}) OR {cm} OR {vs} = '' OR LOWER(TRIM({vs})) IN ({ph_sql}) OR ({mm}))",
        mm,
    )
    return ", ".join(f"count_if({ce} IS NOT NULL AND {c})" for c in conds)


def _resolve_placeholders(placeholders: set[str] | frozenset[str] | None) -> tuple[set[str], str]:
    raw_ph: Any = placeholders if placeholders is not None else DEFAULT_JUNK_PLACEHOLDERS
    active_ph = {str(p).strip().lower() for p in raw_ph if p is not None}
    ph_sql = ", ".join(su.sql_str(p) for p in sorted(active_ph)) if active_ph else "NULL"
    return active_ph, ph_sql


def _col_metric_exprs(ce: str, total_rows: int | None, dtype: str = "VARCHAR") -> str:
    df = (
        f"approx_count_distinct({ce})"
        if total_rows is not None and total_rows > _JUNK_SAMPLE_THRESHOLD
        else f"count(DISTINCT {ce})"
    )
    nan_flt = f" FILTER (WHERE NOT isnan({ce}))" if is_float_type(dtype) else ""
    return f"count(*) - count({ce}), {df}, cast(min({ce}){nan_flt} as varchar), cast(max({ce}){nan_flt} as varchar), round(avg(length(cast({ce} as varchar))), 4)"


def _col_agg_exprs(ce: str, ph_sql: str, total_rows: int | None, dtype: str = "VARCHAR") -> str:
    return f"{_col_metric_exprs(ce, total_rows, dtype)}, {_junk_filter_sql(ce, ph_sql)}"


def _should_sample_junk(total_rows: int | None, bd_tbl: str | None, bd_sample_rows: int | None) -> bool:
    return (
        total_rows is not None
        and total_rows > _JUNK_SAMPLE_THRESHOLD
        and bd_tbl is not None
        and bd_sample_rows is not None
        and bd_sample_rows > 0
    )


def _scale_junk_counts(
    jrow: tuple[Any, ...], tot: int, sample_rows: int | None, *, scale: bool
) -> tuple[int, int, int, int, int, int, int, int]:
    raw = tuple(int(jrow[i] or 0) if i < len(jrow) else 0 for i in range(8))
    if not scale or sample_rows is None or sample_rows <= 0:
        return raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7]
    sf = tot / float(sample_rows)
    s = tuple(0 if v == 0 else min(tot, max(1, round(v * sf))) for v in raw)
    return s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]


def _build_junk_stats(
    cur: duckdb.DuckDBPyConnection,
    col_esc: str,
    tbl_esc: str,
    tot: int,
    jrow: tuple[Any, ...],
    active_ph: set[str],
    ph_sql: str,
    *,
    sample_rows: int | None = None,
    scale_junk_counts: bool = False,
) -> JunkStats:
    try_rows = _pkg_attr("_try_rows", _try_rows)
    untr, lws, tws, ctrl, emp, ph_cnt, tot_j, mix = _scale_junk_counts(jrow, tot, sample_rows, scale=scale_junk_counts)
    bd: dict[str, int] = {}
    if ph_cnt > 0 and active_ph and (sample_rows is None or sample_rows > 0):
        q = f"SELECT LOWER(TRIM(CAST({col_esc} AS VARCHAR))), count(*) AS c FROM {tbl_esc} WHERE {col_esc} IS NOT NULL AND LOWER(TRIM(CAST({col_esc} AS VARCHAR))) IN ({ph_sql}) GROUP BY 1 ORDER BY c DESC, 1 ASC LIMIT 10"  # noqa: S608
        sf = (tot / float(sample_rows)) if sample_rows is not None else 1.0
        bd = {str(r[0]): max(1, round(int(r[1]) * sf)) for r in try_rows(cur, q)}
    pats = [
        t
        for c, t in (
            (untr > 0, "untrimmed_whitespace"),
            (ctrl > 0, "control_characters"),
            (emp > 0, "empty_strings"),
            (ph_cnt > 0, "placeholder_values"),
            (mix > 0, "mixed_script_confusables"),
        )
        if c
    ]
    return JunkStats(
        total_junk_count=tot_j,
        junk_percentage=round(tot_j * 100.0 / tot, 4) if tot > 0 else 0.0,
        untrimmed_whitespace_count=untr,
        leading_whitespace_count=lws,
        trailing_whitespace_count=tws,
        control_char_count=ctrl,
        empty_string_count=emp,
        placeholder_count=ph_cnt,
        mixed_script_count=mix,
        placeholder_breakdown=bd,
        detected_patterns=pats,
    )


def _materialize_col_metrics_and_junk(
    cur: duckdb.DuckDBPyConnection,
    col: str,
    dtype: str,
    tot: int,
    vals: tuple[Any, ...],
    bd_te: str,
    active_ph: set[str],
    ph_sql: str,
    bd_sample_rows: int | None = None,
    *,
    scale_junk_counts: bool = False,
) -> tuple[ColumnMetricsResult, JunkStats]:
    nulls = int(vals[0] or 0)
    dist = min(max(0, tot - nulls), int(vals[1] or 0))
    min_v = vals[2]
    max_v = vals[3]
    avg_l = vals[4]
    npct = round(nulls * 100.0 / tot, 4) if tot > 0 else 0.0
    m = ColumnMetricsResult(
        col,
        dtype,
        tot,
        nulls,
        npct,
        dist,
        None if min_v is None else str(min_v),
        None if max_v is None else str(max_v),
        None if avg_l is None else float(avg_l),
    )
    return m, _build_junk_stats(
        cur,
        su.escape_identifier(col),
        bd_te,
        tot,
        vals[5:13],
        active_ph,
        ph_sql,
        sample_rows=bd_sample_rows,
        scale_junk_counts=scale_junk_counts,
    )


def _profile_sampled_col_metrics_and_junk(
    cur: duckdb.DuckDBPyConnection,
    te: str,
    bd_te: str,
    column_name: str,
    dtype: str,
    total_rows: int | None,
    ce: str,
    df: str,
    jf: str,
    active_ph: set[str],
    ph_sql: str,
    bd_sample_rows: int | None,
) -> tuple[ColumnMetricsResult, JunkStats]:
    try_rows = _pkg_attr("_try_rows", _try_rows)
    m_mids = (_col_metric_exprs(ce, total_rows, dtype), f"count(*) - count({ce}), {df}, NULL, NULL, NULL")
    m_rows: list[Any] = next((rs for mid in m_mids if (rs := try_rows(cur, f"SELECT count(*), {mid} FROM {te}"))), [])  # noqa: S608
    if not m_rows:
        return ColumnMetricsResult(column_name, dtype, 0, 0, 0.0, 0, None, None, None), JunkStats()
    j_rows = try_rows(cur, f"SELECT {jf} FROM {bd_te}")  # noqa: S608
    j_vals = tuple(j_rows[0][:8]) if j_rows else (0,) * 8
    return _materialize_col_metrics_and_junk(
        cur,
        column_name,
        dtype,
        int(m_rows[0][0]),
        (*m_rows[0][1:6], *j_vals),
        bd_te,
        active_ph,
        ph_sql,
        bd_sample_rows,
        scale_junk_counts=True,
    )


def profile_column_metrics_and_junk(
    cur: duckdb.DuckDBPyConnection,
    table_name: str,
    column_name: str,
    dtype: str = "VARCHAR",
    total_rows: int | None = None,
    placeholders: set[str] | frozenset[str] | None = None,
    *,
    breakdown_table: str | None = None,
    breakdown_sample_rows: int | None = None,
) -> tuple[ColumnMetricsResult, JunkStats]:
    try_rows = _pkg_attr("_try_rows", _try_rows)
    active_ph, ph_sql = _resolve_placeholders(placeholders)
    ce, te = su.escape_identifier(column_name), _table_ref(table_name)
    bd_te = _table_ref(breakdown_table) if breakdown_table is not None else te
    df = (
        f"approx_count_distinct({ce})"
        if total_rows is not None and total_rows > _JUNK_SAMPLE_THRESHOLD
        else f"count(DISTINCT {ce})"
    )
    jf = _junk_filter_sql(ce, ph_sql)
    if _should_sample_junk(total_rows, breakdown_table, breakdown_sample_rows):
        return _profile_sampled_col_metrics_and_junk(
            cur, te, bd_te, column_name, dtype, total_rows, ce, df, jf, active_ph, ph_sql, breakdown_sample_rows
        )
    mids = (
        _col_agg_exprs(ce, ph_sql, total_rows, dtype),
        f"count(*) - count({ce}), {df}, NULL, NULL, NULL, {jf}",
        f"count(*) - count({ce}), {df}, NULL, NULL, NULL, 0, 0, 0, 0, 0, 0, 0, 0",
    )
    rows: list[Any] = next((rs for mid in mids if (rs := try_rows(cur, f"SELECT count(*), {mid} FROM {te}"))), [])  # noqa: S608
    if not rows:
        return ColumnMetricsResult(column_name, dtype, 0, 0, 0.0, 0, None, None, None), JunkStats()
    row = rows[0]
    return _materialize_col_metrics_and_junk(
        cur, column_name, dtype, int(row[0]), row[1:14], bd_te, active_ph, ph_sql, breakdown_sample_rows
    )


def _fetch_batched_profile_slices(
    cur: duckdb.DuckDBPyConnection,
    prof_te: str,
    bd_te: str,
    cols_and_dtypes: list[tuple[str, str]],
    total_rows: int,
    ph_sql: str,
    *,
    sample_junk: bool,
) -> tuple[int, list[tuple[Any, ...]]] | None:
    try_rows = _pkg_attr("_try_rows", _try_rows)
    if sample_junk:
        m_exprs = ", ".join(_col_metric_exprs(su.escape_identifier(c), total_rows, dt) for c, dt in cols_and_dtypes)
        j_exprs = ", ".join(_junk_filter_sql(su.escape_identifier(c), ph_sql) for c, _ in cols_and_dtypes)
        if not (m_rows := try_rows(cur, f"SELECT count(*), {m_exprs} FROM {prof_te}")) or not (  # noqa: S608
            j_rows := try_rows(cur, f"SELECT {j_exprs} FROM {bd_te}")  # noqa: S608
        ):
            return None
        mrow, jrow = m_rows[0], j_rows[0]
        return int(mrow[0]), [
            (*mrow[1 + i * 5 : 1 + (i + 1) * 5], *jrow[i * 8 : (i + 1) * 8]) for i in range(len(cols_and_dtypes))
        ]
    exprs = ", ".join(_col_agg_exprs(su.escape_identifier(c), ph_sql, total_rows, dt) for c, dt in cols_and_dtypes)
    if not (rows := try_rows(cur, f"SELECT count(*), {exprs} FROM {prof_te}")):  # noqa: S608
        return None
    row = rows[0]
    return int(row[0]), [tuple(row[1 + i * 13 : 1 + (i + 1) * 13]) for i in range(len(cols_and_dtypes))]


def _batch_profile_metrics_and_junk(
    cur: duckdb.DuckDBPyConnection,
    prof_tbl: str,
    cols_and_dtypes: list[tuple[str, str]],
    total_rows: int,
    bd_tbl: str,
    bd_sample_rows: int | None,
    ctx: JobContext | None = None,
) -> dict[str, tuple[ColumnMetricsResult, JunkStats]]:
    if not cols_and_dtypes:
        return {}
    active_ph, ph_sql = _resolve_placeholders(None)
    prof_te, bd_te = _table_ref(prof_tbl), _table_ref(bd_tbl)
    sample_junk = _should_sample_junk(total_rows, bd_tbl, bd_sample_rows)
    if (
        fetched := _fetch_batched_profile_slices(
            cur, prof_te, bd_te, cols_and_dtypes, total_rows, ph_sql, sample_junk=sample_junk
        )
    ) is None:
        return {}
    tot, slices = fetched
    out: dict[str, tuple[ColumnMetricsResult, JunkStats]] = {}
    for (col, dt), vals in zip(cols_and_dtypes, slices, strict=True):
        if ctx is not None:
            ctx.check_cancelled()
        out[col] = _materialize_col_metrics_and_junk(
            cur, col, dt, tot, vals, bd_te, active_ph, ph_sql, bd_sample_rows, scale_junk_counts=sample_junk
        )
    return out


def compute_top_frequencies(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
    column_name: str,
    limit: int = 10,
    total_rows: int | None = None,
    seed: int = 42,
    *,
    sample_rows: int | None = None,
) -> list[FrequencyItem]:
    try_rows = _pkg_attr("_try_rows", _try_rows)
    ce, te = su.escape_identifier(column_name), _table_ref(table_name)
    if (tot := _table_count(con, te, total_rows)) == 0 or (sample_rows is not None and sample_rows <= 0):
        return []
    if sample_rows is not None:
        rel, sf = te, tot / float(sample_rows)
    else:
        rel, sf = (
            (f"(SELECT {ce} FROM {te} USING SAMPLE reservoir(100000 ROWS) REPEATABLE ({int(seed)}))", tot / 100_000.0)  # noqa: S608
            if tot > 100_000
            else (te, 1.0)
        )
    q = f"WITH c AS (SELECT cast({ce} as varchar) AS v, count(*) AS f FROM {rel} WHERE {ce} IS NOT NULL GROUP BY 1) SELECT v, round(f * {sf}), round(cast(f * {sf} as double) / {max(tot, 1)} * 100.0, 4) FROM c ORDER BY f DESC, v ASC LIMIT {limit}"  # noqa: S608
    return [FrequencyItem(value=str(r[0]), count=int(r[1]), percentage=float(r[2] or 0.0)) for r in try_rows(con, q)]


def _hbound(v: float, is_num: bool, fmt: str) -> float | str:
    return (
        round(v, 6) if is_num else (_EP0 + timedelta(seconds=max(-62135596800.0, min(253402214400.0, v)))).strftime(fmt)
    )


def compute_histogram_buckets(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
    column_name: str,
    dtype: str,
    num_bins: int = 10,
    total_rows: int | None = None,
    seed: int = 42,
    *,
    sample_rows: int | None = None,
) -> list[HistogramBucket]:
    try_rows = _pkg_attr("_try_rows", _try_rows)
    if not (is_num := is_numeric_type(dtype)) and not is_temporal_type(dtype):
        return []
    ce, te = su.escape_identifier(column_name), _table_ref(table_name)
    if (tot := _table_count(con, te, total_rows)) == 0 or (sample_rows is not None and sample_rows <= 0):
        return []
    if sample_rows is not None:
        smp, sf = "", tot / float(sample_rows)
    else:
        smp, sf = (
            (f"USING SAMPLE reservoir(100000 ROWS) REPEATABLE ({int(seed)})", tot / 100_000.0)
            if tot > 100_000
            else ("", 1.0)
        )
    nf = f"AND NOT isnan({ce}) AND NOT isinf({ce})" if is_num and is_float_type(dtype) else ""
    ve = f"{ce}::DOUBLE" if is_num else f"epoch({ce})::DOUBLE"
    tve, tnf = ve.replace(ce, f"t.{ce}"), nf.replace(ce, f"t.{ce}")
    q = (
        f"WITH sd AS MATERIALIZED (SELECT {ce} FROM {te} {smp}), "  # noqa: S608
        f"s AS (SELECT min({ve}) AS mn, max({ve}) AS mx, min({ce})::VARCHAR AS mns, max({ce})::VARCHAR AS mxs, count({ce}) AS tc FROM sd WHERE {ce} IS NOT NULL {nf}), "
        f"b AS (SELECT s.mn, s.mx, s.mns, s.mxs, s.tc, CASE WHEN s.mx = s.mn THEN 0 ELSE greatest(0, least(cast(floor(({tve} * 0.5 - s.mn * 0.5) / (s.mx * 0.5 - s.mn * 0.5) * {num_bins}) as integer), {num_bins - 1})) END AS bi "
        f"FROM sd t CROSS JOIN s WHERE t.{ce} IS NOT NULL {tnf} AND s.tc > 0) SELECT bi, mn, mx, mns, mxs, tc, round(count(*) * {sf}), round(count(*) * 100.0 / tc, 4) FROM b GROUP BY 1, 2, 3, 4, 5, 6 ORDER BY 1"
    )
    if not (rows := try_rows(con, q)) or rows[0][1] is None or rows[0][2] is None or rows[0][5] == 0:
        return []
    mn_f, mx_f, mns, mxs, tc = float(rows[0][1]), float(rows[0][2]), str(rows[0][3]), str(rows[0][4]), int(rows[0][5])
    if mn_f == mx_f:
        return [
            HistogramBucket(
                bucket_index=0,
                bucket_min=round(mn_f, 6) if is_num else mns,
                bucket_max=round(mx_f, 6) if is_num else mxs,
                count=round(tc * sf),
                percentage=100.0,
            )
        ]
    by_idx, half_step = {int(r[0]): (int(r[6]), float(r[7])) for r in rows}, (mx_f * 0.5 - mn_f * 0.5) / num_bins
    fmt = "%Y-%m-%d" if ("DATE" in dtype.upper() and "TIMESTAMP" not in dtype.upper()) else "%Y-%m-%d %H:%M:%S"
    return [
        HistogramBucket(
            bucket_index=i,
            bucket_min=_hbound(mn_f + i * half_step + i * half_step, is_num, fmt),
            bucket_max=_hbound(mn_f + (i + 1) * half_step + (i + 1) * half_step, is_num, fmt),
            count=by_idx.get(i, (0, 0.0))[0],
            percentage=by_idx.get(i, (0, 0.0))[1],
        )
        for i in range(num_bins)
    ]
