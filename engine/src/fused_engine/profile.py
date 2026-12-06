"""DuckDB analytical profiling: cache, UTS #39 junk, histograms, semantic auto-suggester, runner."""

from __future__ import annotations

import contextlib
import importlib
import re
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import duckdb
import orjson
from pydantic import Field

from fused_engine import sqlutil as su
from fused_engine.schemas import FrequencyItem, FuseBaseModel, HistogramBucket, JunkStats

if TYPE_CHECKING:
    from collections.abc import Mapping

_PC = "column_name dtype total_count null_count null_percentage distinct_count min_value max_value avg_string_length top_frequencies_json histogram_buckets_json junk_stats_json suggested_semantic_type confidence profiled_at"
PROFILE_COLUMNS: tuple[str, ...] = tuple(_PC.split())
PROFILE_COLUMNS_SQL: str = ", ".join(f'"{c}"' for c in PROFILE_COLUMNS)
_CTRL_PAT, _CYR_GRK_PAT = (
    "[\\x00-\\x08\\x0b\\x0c\\x0e-\\x1f\\x7f\ufffd\ufeff]",
    "[\u0400-\u04ff\u0500-\u052f\u0370-\u03ff]",
)
_EP0 = datetime(1970, 1, 1, tzinfo=UTC)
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
_I = re.IGNORECASE
COMPILED_PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+$"),
    "phone": re.compile(r"^\+?[0-9]{1,4}?[-.\s]?\(?[0-9]{1,4}?\)?[-.\s]?[0-9]{1,4}[-.\s]?[0-9]{1,4}[-.\s]?[0-9]{1,9}$"),
    "person_name": re.compile(r"^[A-Za-zÀ-ÖØ-öø-ÿ'\u2019\-\.\s]{2,50}$"),
    "date_iso": re.compile(r"^\d{4}-\d{2}-\d{2}(?:[T\s]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?$"),
    "date_us": re.compile(r"^\d{1,2}/\d{1,2}/\d{2,4}$"),
    "date_eu": re.compile(r"^\d{1,2}[-.]\d{1,2}[-.]\d{2,4}$"),
    "numeric_id": re.compile(r"^[0-9]+$"),
    "url": re.compile(r"^(?:https?:\/\/)?(?:www\.)?[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+(?:\/[^\s]*)?$", _I),
    "ip_address": re.compile(
        r"^(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)$"
    ),
    "postal_code": re.compile(r"^(?:\d{5}(?:-\d{4})?|[A-Z]{1,2}\d[A-Z\d]? ?\d[A-Z]{2}|[A-Z]\d[A-Z] ?\d[A-Z]\d)$", _I),
    "uuid": re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-8][0-9a-fA-F]{3}-[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}$"),
    "address_suffix": re.compile(
        r"\b(?:Street|St\.?|Road|Rd\.?|Avenue|Ave\.?|Boulevard|Blvd\.?|Lane|Ln\.?|Drive|Dr\.?|Way|Court|Ct\.?|Highway|Hwy\.?)\b",
        _I,
    ),
    "company_suffix": re.compile(r"\b(?:Inc\.?|LLC|Ltd\.?|GmbH|Corp\.?|Corporation|Company|Co\.?|SA|BV|AG)\b", _I),
}
_NH_SPEC = (
    ("email", "email e_mail mail email_address emailaddress", "email e_mail mail_addr"),
    (
        "phone",
        "phone tel mobile cell fax telephone phone_number phonenumber",
        "phone telephone mobile phone_no phone_num cell_phone",
    ),
    (
        "person_name",
        "name full_name first_name last_name fname lname surname given_name forename fullname firstname lastname",
        "name first_name last_name surname given_name full_name",
    ),
    (
        "date",
        "date dob birth_date birthdate created_at updated_at timestamp registered_at",
        "date time dob created updated timestamp",
    ),
    ("url", "url website link homepage web_address", "url website web_addr link href"),
    ("ip_address", "ip ip_address client_ip remote_ip ipv4 ipv6", "ip_addr client_ip remote_ip"),
    ("postal_code", "zip zipcode postal postal_code postcode pincode zip_code", "zip postal postcode"),
    ("numeric_id", "id pk key identifier ssn code", "_id id_ identifier"),
    ("uuid", "uuid guid", "uuid guid"),
    ("boolean", "active enabled is_active has_account flag status_flag", "is_ has_ flag_ can_ should_"),
    (
        "categorical",
        "category type status tier gender role country state priority",
        "category type status tier gender role",
    ),
    ("address", "address street addr line1 line2 street_address", "address street addr"),
    (
        "free_text",
        "notes comment comments description details remarks summary text message body bio",
        "notes comment description details remarks summary text body bio",
    ),
    (
        "company_name",
        "company company_name org organization firm employer vendor agency",
        "company org_ _org organization firm vendor",
    ),
)
NAME_HEURISTICS: dict[str, dict[str, list[str]]] = {
    k: {"exact": ex.split(), "contains": ct.split()} for k, ex, ct in _NH_SPEC
}
_NEG_NAMES: dict[str, tuple[str, ...]] = {
    "person_name": (
        "file_name",
        "filename",
        "table_name",
        "column_name",
        "database_name",
        "event_name",
        "product_name",
        "company_name",
        "org_name",
        "domain_name",
        "tag_name",
        "type_name",
        "status_name",
        "item_name",
        "project_name",
    ),
    "email": ("email_verified", "is_email", "has_email"),
    "phone": ("phone_verified", "has_phone", "is_phone"),
}
_NORM_RAW = "email:trim lower|phone:trim phone_e164|person_name:trim strip_accents title double_metaphone|date:trim date_iso|datetime:trim date_iso|url:trim lower|ip_address:trim lower|postal_code:trim upper|numeric_id:trim|uuid:trim lower|boolean:trim lower|categorical:trim upper|free_text:trim collapse_spaces|address:trim title collapse_spaces|company_name:trim strip_accents upper|numeric:trim|unknown:"
_NORMS: dict[str, list[str]] = {k: v.split() for part in _NORM_RAW.split("|") for k, v in [part.split(":", 1)]}
_FLOAT_TYPES = frozenset({"FLOAT", "FLOAT4", "FLOAT8", "DOUBLE", "DOUBLE PRECISION", "REAL"})
_INT_TYPES = frozenset(
    {
        "TINYINT",
        "SMALLINT",
        "INTEGER",
        "INT",
        "BIGINT",
        "HUGEINT",
        "UTINYINT",
        "USMALLINT",
        "UINTEGER",
        "UBIGINT",
        "UHUGEINT",
        "INT1",
        "INT2",
        "INT4",
        "INT8",
        "INT16",
        "INT32",
        "INT64",
        "INT128",
        "UINT8",
        "UINT16",
        "UINT32",
        "UINT64",
        "UINT128",
        "SHORT",
        "LONG",
        "SIGNED",
    }
)
_DEC_TYPES = frozenset({"DECIMAL", "NUMERIC", "DEC"})
_TEMPORAL_TYPES = frozenset(
    {
        "DATE",
        "TIMESTAMP",
        "TIMESTAMPTZ",
        "TIMESTAMP WITH TIME ZONE",
        "TIMESTAMP WITHOUT TIME ZONE",
        "TIMESTAMP_S",
        "TIMESTAMP_MS",
        "TIMESTAMP_NS",
        "TIMESTAMP_US",
        "DATETIME",
    }
)
_TIME_TYPES = frozenset({"TIME", "TIMETZ", "TIME WITH TIME ZONE", "TIME WITHOUT TIME ZONE"})
_BOOL_TYPES = frozenset({"BOOL", "BOOLEAN"})


@dataclass
class ColumnProfile:
    column_name: str
    dtype: str
    total_count: int
    null_count: int
    null_percentage: float
    distinct_count: int
    min_value: str | None
    max_value: str | None
    avg_string_length: float | None
    top_frequencies: list[FrequencyItem]
    histogram_buckets: list[HistogramBucket]
    junk_stats: JunkStats | None
    suggested_semantic_type: str | None
    confidence: float | None
    profiled_at: datetime


@dataclass
class DatasetProfile:
    source_name: str
    row_count: int
    columns: list[ColumnProfile]
    profiled_at: datetime


class ColumnMetricsResult(NamedTuple):
    column_name: str
    dtype: str
    total_count: int
    null_count: int
    null_percentage: float
    distinct_count: int
    min_value: str | None
    max_value: str | None
    avg_string_length: float | None


class SemanticSuggestion(FuseBaseModel):
    column: str
    suggested_type: str
    confidence: float = Field(ge=0.0, le=1.0)
    recommended_normalizations: list[str] = Field(default_factory=list)
    matched_rules: list[str] = Field(default_factory=list)
    scores: dict[str, float] = Field(default_factory=dict)


def ensure_profile_table(con: duckdb.DuckDBPyConnection, source_name: str) -> str:
    tbl, tbl_esc, existing, t_row = (
        f"profile_{source_name}",
        su.escape_identifier(f"profile_{source_name}"),
        list[Any](),
        None,
    )
    with contextlib.suppress(Exception):
        t_row = con.execute("SELECT table_type FROM information_schema.tables WHERE table_name = ?", [tbl]).fetchone()
    if t_row and str(t_row[0]).upper() == "VIEW":
        with contextlib.suppress(Exception):
            existing = con.execute(f"SELECT {PROFILE_COLUMNS_SQL} FROM {tbl_esc}").fetchall()  # noqa: S608
        con.execute(f"DROP VIEW IF EXISTS {tbl_esc}")
    con.execute(
        f"CREATE TABLE IF NOT EXISTS {tbl_esc} (column_name VARCHAR PRIMARY KEY, dtype VARCHAR NOT NULL, total_count BIGINT NOT NULL, null_count BIGINT NOT NULL, "
        "null_percentage DOUBLE NOT NULL, distinct_count BIGINT NOT NULL, min_value VARCHAR, max_value VARCHAR, avg_string_length DOUBLE, "
        "top_frequencies_json VARCHAR NOT NULL DEFAULT '[]', histogram_buckets_json VARCHAR NOT NULL DEFAULT '[]', junk_stats_json VARCHAR NOT NULL DEFAULT '{}', "
        "suggested_semantic_type VARCHAR, confidence DOUBLE, profiled_at TIMESTAMP NOT NULL);"
    )
    if existing:
        con.executemany(
            f"INSERT OR IGNORE INTO {tbl_esc} VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",  # noqa: S608
            existing,
        )
    return tbl


def _jstr(obj: Any) -> str:
    return orjson.dumps(
        {} if obj is None else obj, default=lambda x: x.model_dump() if hasattr(x, "model_dump") else asdict(x)
    ).decode()


def save_column_profile(con: duckdb.DuckDBPyConnection, source_name: str, cp: ColumnProfile) -> None:
    tbl = ensure_profile_table(con, source_name)
    vals = [
        cp.column_name,
        cp.dtype,
        cp.total_count,
        cp.null_count,
        cp.null_percentage,
        cp.distinct_count,
        cp.min_value,
        cp.max_value,
        cp.avg_string_length,
        _jstr(cp.top_frequencies),
        _jstr(cp.histogram_buckets),
        _jstr(cp.junk_stats),
        cp.suggested_semantic_type,
        cp.confidence,
        cp.profiled_at.isoformat(),
    ]
    con.execute(
        f"INSERT OR REPLACE INTO {su.escape_identifier(tbl)} ({PROFILE_COLUMNS_SQL}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);",  # noqa: S608
        vals,
    )


def _row_to_col(row: tuple[Any, ...]) -> ColumnProfile:
    cn, dt, tc, nc, np, dc, mnv, mxv, avgl, fj, hj, jj, st, cf, pat = row
    freqs = [
        FrequencyItem(
            value=str(x.get("value", "")), count=int(x.get("count", 0)), percentage=float(x.get("percentage", 0.0))
        )
        for x in orjson.loads(fj or "[]")
    ]
    hb_keys, jk_keys = {"bucket_index", "bucket_min", "bucket_max", "count", "percentage"}, set(JunkStats.model_fields)
    hists = [
        HistogramBucket(**{"bucket_index": i, **{k: v for k, v in b.items() if k in hb_keys}})
        for i, b in enumerate(orjson.loads(hj or "[]"))
    ]
    jd = {k: v for k, v in orjson.loads(jj or "{}").items() if k in jk_keys}
    ts = pat if isinstance(pat, datetime) else datetime.now(UTC)
    if isinstance(pat, str):
        with contextlib.suppress(ValueError):
            ts = datetime.fromisoformat(pat)
    return ColumnProfile(
        str(cn),
        str(dt),
        int(tc),
        int(nc),
        float(np),
        int(dc),
        None if mnv is None else str(mnv),
        None if mxv is None else str(mxv),
        None if avgl is None else float(avgl),
        freqs,
        hists,
        JunkStats(**jd) if jd else JunkStats(),
        None if st is None else str(st),
        None if cf is None else float(cf),
        ts.replace(tzinfo=UTC) if ts.tzinfo is None else ts,
    )


def get_column_profile_cache(
    con: duckdb.DuckDBPyConnection, source_name: str, column_name: str
) -> ColumnProfile | None:
    try:
        tbl_esc = su.escape_identifier(f"profile_{source_name}")
        row = con.execute(
            f"SELECT {PROFILE_COLUMNS_SQL} FROM {tbl_esc} WHERE column_name = ?",  # noqa: S608
            [column_name],
        ).fetchone()
        return _row_to_col(row) if row else None
    except Exception:
        return None


def get_profile_cache(con: duckdb.DuckDBPyConnection, source_name: str) -> DatasetProfile | None:
    try:
        tbl_esc = su.escape_identifier(f"profile_{source_name}")
        if not (rows := con.execute(f"SELECT {PROFILE_COLUMNS_SQL} FROM {tbl_esc}").fetchall()):  # noqa: S608
            return None
        cols = [_row_to_col(r) for r in rows]
        return DatasetProfile(
            source_name, cols[0].total_count, cols, max((c.profiled_at for c in cols), default=datetime.now(UTC))
        )
    except Exception:
        return None


def _resolve_cache_dir(con: duckdb.DuckDBPyConnection, store: Any, cache_dir: Path | str | None) -> Path | None:
    if getattr(store, "in_memory", False):
        return None
    target: Path | None = Path(cache_dir) if cache_dir is not None else None
    if target is None and store is not None:
        target = (
            Path(rc)
            if (rc := getattr(store, "cache_dir", None)) is not None
            else Path(getattr(store, "project_dir", store)) / "cache"
        )
    elif target is None:
        with contextlib.suppress(Exception):
            td = con.execute("SELECT current_setting('temp_directory')").fetchone()
            if td and td[0] and Path(str(td[0])).is_absolute() and (cand := Path(str(td[0])).parent / "cache").is_dir():
                target = cand
    return None if target is None or str(target).startswith(":memory:") else target


def invalidate_profile_cache(
    con: duckdb.DuckDBPyConnection, source_name: str, project_store: Any = None, cache_dir: Path | str | None = None
) -> bool:
    tbl, tbl_esc, ok = f"profile_{source_name}", su.escape_identifier(f"profile_{source_name}"), True
    try:
        t_row = con.execute("SELECT table_type FROM information_schema.tables WHERE table_name = ?", [tbl]).fetchone()
        con.execute(f"DROP {'VIEW' if t_row and str(t_row[0]).upper() == 'VIEW' else 'TABLE'} IF EXISTS {tbl_esc}")
    except Exception:
        ok = False
    if (c_dir := _resolve_cache_dir(con, project_store, cache_dir)) is not None:
        with contextlib.suppress(OSError):
            (c_dir / f"profile_{source_name}.parquet").unlink(missing_ok=True)
    su.invalidate_tf_cache(con, c_dir)
    return ok


def _scalar_base_type(dtype: str) -> str:
    u = dtype.strip().upper()
    if "[" in u or "]" in u:
        return ""
    return u.split("(", 1)[0].strip()


def is_float_type(dtype: str) -> bool:
    return _scalar_base_type(dtype) in _FLOAT_TYPES


def is_numeric_type(dtype: str) -> bool:
    base = _scalar_base_type(dtype)
    return base in _FLOAT_TYPES or base in _INT_TYPES or base in _DEC_TYPES


def is_temporal_type(dtype: str) -> bool:
    return _scalar_base_type(dtype) in _TEMPORAL_TYPES


def _try_rows(cur: duckdb.DuckDBPyConnection, sql: str) -> list[Any]:
    try:
        return cur.execute(sql).fetchall()
    except duckdb.InterruptException:
        raise
    except Exception:
        return []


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


def _table_ref(table_name: str) -> str:
    return (
        table_name
        if (table_name.startswith('"') or "(" in table_name or " " in table_name)
        else su.escape_identifier(table_name)
    )


def _resolve_placeholders(placeholders: set[str] | frozenset[str] | None) -> tuple[set[str], str]:
    raw_ph: Any = placeholders if placeholders is not None else DEFAULT_JUNK_PLACEHOLDERS
    active_ph = {str(p).strip().lower() for p in raw_ph if p is not None}
    ph_sql = ", ".join(su.sql_str(p) for p in active_ph) if active_ph else "NULL"
    return active_ph, ph_sql


_JUNK_SAMPLE_THRESHOLD = 500_000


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
    untr, lws, tws, ctrl, emp, ph_cnt, tot_j, mix = _scale_junk_counts(jrow, tot, sample_rows, scale=scale_junk_counts)
    bd: dict[str, int] = {}
    if ph_cnt > 0 and active_ph and (sample_rows is None or sample_rows > 0):
        q = f"SELECT LOWER(TRIM(CAST({col_esc} AS VARCHAR))), count(*) AS c FROM {tbl_esc} WHERE {col_esc} IS NOT NULL AND LOWER(TRIM(CAST({col_esc} AS VARCHAR))) IN ({ph_sql}) GROUP BY 1 ORDER BY c DESC LIMIT 10"  # noqa: S608
        sf = (tot / float(sample_rows)) if sample_rows is not None else 1.0
        bd = {str(r[0]): max(1, round(int(r[1]) * sf)) for r in _try_rows(cur, q)}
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
    m_mids = (_col_metric_exprs(ce, total_rows, dtype), f"count(*) - count({ce}), {df}, NULL, NULL, NULL")
    if not (m_rows := next((rs for mid in m_mids if (rs := _try_rows(cur, f"SELECT count(*), {mid} FROM {te}"))), [])):  # noqa: S608
        return ColumnMetricsResult(column_name, dtype, 0, 0, 0.0, 0, None, None, None), JunkStats()
    j_rows = _try_rows(cur, f"SELECT {jf} FROM {bd_te}")  # noqa: S608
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
    if not (rows := next((rs for mid in mids if (rs := _try_rows(cur, f"SELECT count(*), {mid} FROM {te}"))), [])):  # noqa: S608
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
    if sample_junk:
        m_exprs = ", ".join(_col_metric_exprs(su.escape_identifier(c), total_rows, dt) for c, dt in cols_and_dtypes)
        j_exprs = ", ".join(_junk_filter_sql(su.escape_identifier(c), ph_sql) for c, _ in cols_and_dtypes)
        if not (m_rows := _try_rows(cur, f"SELECT count(*), {m_exprs} FROM {prof_te}")) or not (  # noqa: S608
            j_rows := _try_rows(cur, f"SELECT {j_exprs} FROM {bd_te}")  # noqa: S608
        ):
            return None
        mrow, jrow = m_rows[0], j_rows[0]
        return int(mrow[0]), [
            (*mrow[1 + i * 5 : 1 + (i + 1) * 5], *jrow[i * 8 : (i + 1) * 8]) for i in range(len(cols_and_dtypes))
        ]
    exprs = ", ".join(_col_agg_exprs(su.escape_identifier(c), ph_sql, total_rows, dt) for c, dt in cols_and_dtypes)
    if not (rows := _try_rows(cur, f"SELECT count(*), {exprs} FROM {prof_te}")):  # noqa: S608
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
    ctx: Any = None,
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


def _table_count(con: duckdb.DuckDBPyConnection, table_esc: str, total_rows: int | None) -> int:
    return (
        total_rows
        if total_rows is not None
        else (int(rs[0][0]) if (rs := _try_rows(con, f"SELECT count(*) FROM {table_esc}")) else 0)  # noqa: S608
    )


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
    return [FrequencyItem(value=str(r[0]), count=int(r[1]), percentage=float(r[2] or 0.0)) for r in _try_rows(con, q)]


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
    if not (rows := _try_rows(con, q)) or rows[0][1] is None or rows[0][2] is None or rows[0][5] == 0:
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


def get_recommended_normalizations(semantic_type: str) -> list[str]:
    return list(_NORMS.get(semantic_type, []))


def evaluate_column_name_heuristics(column_name: str) -> dict[str, float]:
    c, scores = column_name.lower().strip(), dict[str, float]()
    for sem, pat in NAME_HEURISTICS.items():
        if any(neg in c for neg in _NEG_NAMES.get(sem, ())):
            scores[sem] = 0.0
        elif c in pat["exact"] or any(sub in c for sub in pat["contains"]):
            scores[sem] = 1.0 if c in pat["exact"] else 0.75
    return scores


def _score_text_patterns(
    vs: list[str], dtype: str, total_count: int, distinct_count: int, avg_length: float | None
) -> dict[str, float]:
    n, p = len(vs), COMPILED_PATTERNS
    sc: dict[str, float] = {
        k: sum(1 for v in vs if p[k].match(v)) / n
        for k in ("email", "phone", "url", "ip_address", "postal_code", "uuid")
    }
    sc["date"] = sum(1 for v in vs if p["date_iso"].match(v) or p["date_us"].match(v) or p["date_eu"].match(v)) / n
    bool_set = {"true", "false", "0", "1", "yes", "no", "t", "f", "y", "n"}
    sc["boolean"] = (sum(1 for v in vs if v.lower() in bool_set) / n) if distinct_count <= 2 else 0.0
    sc["address"] = sum(1 for v in vs if p["address_suffix"].search(v)) / n
    sc["company_name"] = sum(1 for v in vs if p["company_suffix"].search(v)) / n
    if sc["email"] < 0.2 and sc["url"] < 0.2 and not any(any(ch.isdigit() for ch in v) for v in vs):
        mw = sum(1 for v in vs if len(v.split()) >= 2) / n
        sc["person_name"] = (sum(1 for v in vs if p["person_name"].match(v)) / n) * (0.95 if mw >= 0.5 else 0.4)
    if (nid := sum(1 for v in vs if p["numeric_id"].match(v)) / n) >= 0.8:
        dr = distinct_count / max(total_count, 1) if total_count > 0 else 1.0
        sc["numeric_id"] = nid * (0.8 if dr > 0.5 else 0.5)
    if is_numeric_type(dtype):
        sc["numeric"] = 0.75 if sc.get("numeric_id", 0.0) >= 0.8 else 0.85
    return sc


def _score_values(
    values: list[Any], dtype: str, total_count: int, distinct_count: int, avg_length: float | None
) -> dict[str, float]:
    if not (vs := [str(v).strip() for v in values if v is not None and str(v).strip() != ""]):
        return {}
    base = _scalar_base_type(dtype)
    if is_temporal_type(dtype) or base in _TIME_TYPES:
        return {"date": 0.95}
    if base in _BOOL_TYPES:
        return {"boolean": 0.95}
    sc = _score_text_patterns(vs, dtype, total_count, distinct_count, avg_length)
    n = len(vs)
    if (
        distinct_count > 0 and (distinct_count <= 25 or (total_count > 50 and distinct_count / total_count < 0.15))
    ) or (len(set(vs)) <= 5 and n >= 3):
        sc["categorical"] = 0.75
    if (avg_length if avg_length is not None else sum(len(v) for v in vs) / n) > 35 and sum(
        1 for v in vs if " " in v
    ) / n > 0.6:
        sc["free_text"] = 0.85
    return sc


def _combine_pair(sem: str, sn: float, sv: float, is_num: bool, has_samples: bool) -> tuple[float, str | None]:
    if is_num and (
        sem in ("email", "url", "person_name", "free_text", "address", "company_name") or (sem == "phone" and sn == 0.0)
    ):
        return 0.02, None
    if sem in ("email", "phone", "ip_address", "url") and sn > 0.5 and has_samples and sv < 0.1:
        return 0.05, None
    if sv >= 0.5 and sn > 0:
        c, r = min(0.6 * sv + 0.4 * sn + 0.05, 1.0), f"dual_evidence({sem})"
    elif sv >= 0.8:
        c, r = (0.45 * sv if sem == "person_name" and sn == 0 else 0.85 * sv), f"value_pattern_dominant({sem})"
    elif sn >= 0.85 and (sv > 0.2 or not has_samples):
        c, r = 0.75 * sn, f"name_heuristic_dominant({sem})"
    elif sn > 0.5 and (sv > 0.2 or not has_samples):
        c, r = 0.5 * sn, f"name_heuristic_moderate({sem})"
    elif sv > 0.4:
        c, r = sv * 0.7, f"value_pattern_weak({sem})"
    else:
        c, r = max(sv * 0.4, sn * 0.2), f"weak({sem})"
    return (rc := round(c, 4)), (r if rc > 0.35 else None)


def _apply_junk_adjustments(best_type: str, best_conf: float, junk_stats: Any) -> tuple[str, float, list[str]]:
    if junk_stats is not None:
        jp = junk_stats.junk_percentage
        mult = (
            0.7
            if jp >= 50.0
            else (0.85 if jp >= 20.0 else (0.95 if jp >= 5.0 or junk_stats.control_char_count > 0 else 1.0))
        )
        best_conf = max(0.0, round(best_conf * mult, 4))
    if best_conf < 0.35:
        best_type, best_conf = "unknown", 0.0
    norms = get_recommended_normalizations(best_type)
    if junk_stats is not None:
        if (
            junk_stats.untrimmed_whitespace_count
            or junk_stats.leading_whitespace_count
            or junk_stats.trailing_whitespace_count
        ) and "trim" not in norms:
            norms.append("trim")
        if junk_stats.control_char_count > 0:
            norms.extend(nm for nm in ("collapse_spaces", "trim") if nm not in norms)
    return best_type, best_conf, norms


def suggest_semantic_type(
    column_name: str,
    dtype: str = "VARCHAR",
    sample_values: list[Any] | None = None,
    total_count: int = 0,
    distinct_count: int = 0,
    avg_length: float | None = None,
    top_frequencies: list[Any] | None = None,
    junk_stats: Any = None,
    cur: Any = None,
    source_name: str | None = None,
    seed: int = 42,
) -> SemanticSuggestion:
    if column_name.strip().lower() in {*su.TRUTH_COL_CANDIDATES, "rec_id", "__raw_rec_id"}:
        return SemanticSuggestion(
            column=column_name,
            suggested_type="ground_truth",
            confidence=1.0,
            matched_rules=["ground_truth_exclusion(G-16)"],
            scores={"ground_truth": 1.0},
        )
    samples = (
        list(sample_values)
        if sample_values is not None
        else ([f.value for f in top_frequencies] if top_frequencies else [])
    )
    if not samples and cur and source_name:
        with contextlib.suppress(Exception):
            ve, ce = su.escape_identifier(f"src_{source_name}"), su.escape_identifier(column_name)
            samples = [
                r[0]
                for r in cur.execute(
                    f"SELECT cast({ce} as varchar) FROM {ve} WHERE {ce} IS NOT NULL USING SAMPLE reservoir(100 ROWS) REPEATABLE ({int(seed)})"  # noqa: S608
                ).fetchall()
                if r[0] is not None
            ]
    ns, vs, is_num = (
        evaluate_column_name_heuristics(column_name),
        _score_values(samples, dtype, total_count, distinct_count, avg_length),
        is_numeric_type(dtype),
    )
    combined, rules = dict[str, float](), list[str]()
    for sem in set(NAME_HEURISTICS) | set(vs):
        combined[sem], r = _combine_pair(sem, ns.get(sem, 0.0), vs.get(sem, 0.0), is_num, bool(samples))
        if r:
            rules.append(r)
    best_type, best_conf = max(combined.items(), key=lambda x: x[1]) if combined else ("unknown", 0.0)
    best_type, best_conf, norms = _apply_junk_adjustments(best_type, best_conf, junk_stats)
    return SemanticSuggestion(
        column=column_name,
        suggested_type=best_type,
        confidence=best_conf,
        recommended_normalizations=norms,
        matched_rules=rules,
        scores=combined,
    )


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
    ctx: Any,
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
    c_t0 = time.monotonic()
    m, jk = (
        batched[col]
        if col in batched
        else profile_column_metrics_and_junk(
            cur, prof_tbl, col, dt, prof_rows, breakdown_table=fh_tbl, breakdown_sample_rows=fh_smp_rows
        )
    )
    eff_rows = m.total_count
    ctx.check_cancelled()
    freqs = compute_top_frequencies(cur, fh_tbl, col, 10, eff_rows, seed=seed, sample_rows=fh_smp_rows)
    ctx.check_cancelled()
    hist = compute_histogram_buckets(cur, fh_tbl, col, dt, 10, eff_rows, seed=seed, sample_rows=fh_smp_rows)
    ctx.check_cancelled()
    sg_cur = None if m.null_count >= m.total_count else cur
    sg = suggest_semantic_type(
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
    save_column_profile(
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
    ctx.record_checkpoint("column", col, chk_out, total_rows, int((time.monotonic() - c_t0) * 1000), "done")
    return eff_rows


def _run_profile_columns_loop(
    ctx: Any,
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
    session_t0 = time.monotonic()
    pending = [
        (c, schema[c])
        for c in targets
        if not (ctx.is_checkpoint_done("column", c) and get_column_profile_cache(cur, source_name, c) is not None)
    ]
    batched = _batch_profile_metrics_and_junk(cur, prof_tbl, pending, prof_rows, fh_tbl, fh_smp_rows, ctx=ctx)
    session_done = 0
    for idx, col in enumerate(targets, 1):
        ctx.check_cancelled()
        done = 1 + idx
        if ctx.is_checkpoint_done("column", col) and get_column_profile_cache(cur, source_name, col) is not None:
            ctx.report_progress(units_done=done, units_total=units_total, rows_out=total_rows)
            continue
        eff_rows = _profile_single_column(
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
        if eff_rows > 0:
            prof_rows = eff_rows
        session_done += 1
        elapsed = max(time.monotonic() - session_t0, 0.001)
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


def run_profile_job(ctx: Any) -> None:
    source_name = ctx.params.get("source_name") or "default"
    if not su.SAFE_IDENTIFIER_REGEX.match(source_name):
        raise ValueError(f"Invalid source identifier: '{source_name}'")
    t0 = time.monotonic()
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
        if callable(set_cnt := getattr(ctx.store, "set_table_count", None)):
            with contextlib.suppress(Exception):
                set_cnt(source_name, total_rows)
        smp_tbl, prof_tbl, prof_rows, fh_tbl, fh_smp_rows = _prepare_profile_tables(
            cur, view_name, source_name, targets, total_rows, sample_cap, seed
        )
        ensure_profile_table(cur, source_name)
        chk_out = str(ctx.store.duckdb_path) if not ctx.store.in_memory else view_name
        units_total = len(targets) + 2
        ctx.record_checkpoint("init", source_name, chk_out, total_rows, int((time.monotonic() - t0) * 1000), "done")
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
        ctx.record_checkpoint("cache", source_name, chk_out, total_rows, int((time.monotonic() - t0) * 1000), "done")
        ctx.report_progress(units_done=units_total, units_total=units_total, eta_s=0, rows_out=total_rows)
    finally:
        _cleanup_profile_cursor(cur, smp_tbl)
