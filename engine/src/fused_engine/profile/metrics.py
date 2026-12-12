"""DuckDB column metrics, UTS #39 junk detection, top frequencies, and histogram buckets."""

from __future__ import annotations

import math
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

_CTRL_PAT = "[\\x00-\\x08\\x0b\\x0c\\x0e-\\x1f\\x7f\ufffd\ufeff]"
_NON_LATIN_CONFUSABLE_SCRIPTS = "[\\p{Cyrillic}\\p{Greek}\\p{Armenian}]"
# UTS #39 whole-script Cyrillic characters visually confusable with Latin letters.
_CYR_WHOLE_SCRIPT_CONFUSABLE = "\u0410\u0412\u0415\u041a\u041c\u041d\u041e\u0420\u0421\u0422\u0425\u0406\u0408\u0405\u0430\u0435\u043e\u0440\u0441\u0443\u0445\u0456\u0458\u0455\u04cf"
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
    cm = f"REGEXP_MATCHES({vs}, '{_CTRL_PAT}')"
    # UTS #39 confusables: Extended Latin + Cyrillic/Greek/Armenian, cross-script Cyrillic/Greek/Armenian,
    # or whole-script Cyrillic strings composed solely of Latin-homoglyph letters (PR43-61).
    mm = (
        f"((REGEXP_MATCHES({vs}, '\\p{{Latin}}') AND REGEXP_MATCHES({vs}, '{_NON_LATIN_CONFUSABLE_SCRIPTS}'))"
        f" OR (REGEXP_MATCHES({vs}, '\\p{{Cyrillic}}') AND REGEXP_MATCHES({vs}, '[\\p{{Greek}}\\p{{Armenian}}]'))"
        f" OR (REGEXP_MATCHES({vs}, '\\p{{Greek}}') AND REGEXP_MATCHES({vs}, '\\p{{Armenian}}'))"
        f" OR (REGEXP_MATCHES({vs}, '^[{_CYR_WHOLE_SCRIPT_CONFUSABLE}0-9\\s\\p{{P}}]+$') AND REGEXP_MATCHES({vs}, '[{_CYR_WHOLE_SCRIPT_CONFUSABLE}]')))"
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
    nan_flt = f" FILTER (WHERE isfinite({ce}))" if is_float_type(dtype) else ""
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


def _round_hist_num(v: float, span: float) -> float:
    if v == 0.0:
        return 0.0
    ref = span if span > 0.0 else abs(v)
    if ref >= 1e-3:
        return round(v, 6)
    if ref > 0.0:
        digits = -math.floor(math.log10(ref)) + 4
        if digits <= 15:
            return round(v, digits)
    return float(v)


def _hbound(v: float, is_num: bool, fmt: str, span: float = 1.0) -> float | str:
    return (
        _round_hist_num(v, span)
        if is_num
        else (_EP0 + timedelta(seconds=max(-62135596800.0, min(253402214400.0, v)))).strftime(fmt)
    )


def _hist_bucket_bounds(
    mn_f: float, mx_f: float, num_bins: int, is_num: bool, fmt: str
) -> list[tuple[float | str, float | str]]:
    half_span = mx_f * 0.5 - mn_f * 0.5
    use_half = half_span > 0.0
    span = (half_span * 2.0 if math.isfinite(half_span * 2.0) else half_span) if use_half else (mx_f - mn_f)
    half_step = half_span / num_bins
    out: list[tuple[float | str, float | str]] = []
    for i in range(num_bins):
        if use_half:
            lo = mn_f + i * half_step + i * half_step
            hi = mx_f if i == num_bins - 1 else (mn_f + (i + 1) * half_step + (i + 1) * half_step)
        else:
            lo = mn_f + span * (i / num_bins)
            hi = mx_f if i == num_bins - 1 else (mn_f + span * ((i + 1) / num_bins))
        out.append((_hbound(lo, is_num, fmt, span), _hbound(hi, is_num, fmt, span)))
    return out


def _validate_num_bins(num_bins: object) -> int:
    if isinstance(num_bins, bool) or not isinstance(num_bins, int) or num_bins < 1:
        raise ValueError(f"num_bins must be an integer >= 1, got {num_bins!r}")
    return num_bins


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
    valid_bins = _validate_num_bins(num_bins)
    num_bins = valid_bins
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
    # Exclude NaN/±inf floats AND ±infinity DATE/TIMESTAMP values (PR43-32, PR43-124).
    nf = f"AND isfinite({ce})" if (is_num and is_float_type(dtype)) or is_temporal_type(dtype) else ""
    ve = f"{ce}::DOUBLE" if is_num else f"epoch({ce})::DOUBLE"
    tve, tnf = ve.replace(ce, f"t.{ce}"), nf.replace(ce, f"t.{ce}")
    bin_expr = (
        f"CASE WHEN s.mx = s.mn THEN 0 "
        f"WHEN (s.mx * 0.5 - s.mn * 0.5) > 0 THEN "
        f"greatest(0, least(cast(floor(({tve} * 0.5 - s.mn * 0.5) / (s.mx * 0.5 - s.mn * 0.5) * {num_bins}) as integer), {num_bins - 1})) "
        f"ELSE greatest(0, least(cast(floor(({tve} - s.mn) / (s.mx - s.mn) * {num_bins}) as integer), {num_bins - 1})) END"
    )
    # Divide bucket percentages by total sample rows sd_tot (matching compute_top_frequencies denominator, PR43-32).
    q = (
        f"WITH sd AS MATERIALIZED (SELECT {ce} FROM {te} {smp}), "  # noqa: S608
        f"s AS (SELECT count(*) AS sd_tot, min({ve}) FILTER (WHERE {ce} IS NOT NULL {nf}) AS mn, "
        f"max({ve}) FILTER (WHERE {ce} IS NOT NULL {nf}) AS mx, "
        f"min({ce}) FILTER (WHERE {ce} IS NOT NULL {nf})::VARCHAR AS mns, "
        f"max({ce}) FILTER (WHERE {ce} IS NOT NULL {nf})::VARCHAR AS mxs, "
        f"count({ce}) FILTER (WHERE {ce} IS NOT NULL {nf}) AS tc FROM sd), "
        f"b AS (SELECT s.mn, s.mx, s.mns, s.mxs, s.tc, s.sd_tot, {bin_expr} AS bi "
        f"FROM sd t CROSS JOIN s WHERE t.{ce} IS NOT NULL {tnf} AND s.tc > 0) "
        f"SELECT bi, mn, mx, mns, mxs, tc, round(count(*) * {sf}), round(count(*) * 100.0 / greatest(sd_tot, 1), 4), sd_tot "
        f"FROM b GROUP BY 1, 2, 3, 4, 5, 6, 9 ORDER BY 1"
    )
    if not (rows := try_rows(con, q)) or rows[0][1] is None or rows[0][2] is None or rows[0][5] == 0:
        return []
    mn_f, mx_f, mns, mxs, tc = float(rows[0][1]), float(rows[0][2]), str(rows[0][3]), str(rows[0][4]), int(rows[0][5])
    sd_tot = max(1, int(rows[0][8]))
    if mn_f == mx_f:
        return [
            HistogramBucket(
                bucket_index=0,
                bucket_min=_round_hist_num(mn_f, 0.0) if is_num else mns,
                bucket_max=_round_hist_num(mx_f, 0.0) if is_num else mxs,
                count=round(tc * sf),
                percentage=round(tc * 100.0 / sd_tot, 4),
            )
        ]
    by_idx = {int(r[0]): (int(r[6]), float(r[7])) for r in rows}
    fmt = "%Y-%m-%d" if ("DATE" in dtype.upper() and "TIMESTAMP" not in dtype.upper()) else "%Y-%m-%d %H:%M:%S"
    bounds = _hist_bucket_bounds(mn_f, mx_f, num_bins, is_num, fmt)
    return [
        HistogramBucket(
            bucket_index=i,
            bucket_min=bounds[i][0],
            bucket_max=bounds[i][1],
            count=by_idx.get(i, (0, 0.0))[0],
            percentage=by_idx.get(i, (0, 0.0))[1],
        )
        for i in range(num_bins)
    ]
