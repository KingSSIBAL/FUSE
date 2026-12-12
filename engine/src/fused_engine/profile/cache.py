"""Profile data models, DuckDB profile cache persistence, and column type predicates."""

from __future__ import annotations

import contextlib
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple

import duckdb
import pydantic_core

from fused_engine import sqlutil as su
from fused_engine.schemas import FrequencyItem, HistogramBucket, JunkStats

_PC = "column_name dtype total_count null_count null_percentage distinct_count min_value max_value avg_string_length top_frequencies_json histogram_buckets_json junk_stats_json suggested_semantic_type confidence profiled_at"
PROFILE_COLUMNS: tuple[str, ...] = tuple(_PC.split())
PROFILE_COLUMNS_SQL: str = ", ".join(f'"{c}"' for c in PROFILE_COLUMNS)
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


def _pkg_attr(name: str, default: Any) -> Any:
    return getattr(sys.modules.get("fused_engine.profile"), name, default)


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
    return pydantic_core.to_json(
        {} if obj is None else obj,
        inf_nan_mode="null",
        fallback=lambda x: x.model_dump() if hasattr(x, "model_dump") else asdict(x),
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
        for x in pydantic_core.from_json(fj or "[]")
    ]
    hb_keys, jk_keys = {"bucket_index", "bucket_min", "bucket_max", "count", "percentage"}, set(JunkStats.model_fields)
    hists = [
        HistogramBucket(**{"bucket_index": i, **{k: v for k, v in b.items() if k in hb_keys}})
        for i, b in enumerate(pydantic_core.from_json(hj or "[]"))
    ]
    jd = {k: v for k, v in pydantic_core.from_json(jj or "{}").items() if k in jk_keys}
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


def _table_ref(table_name: str) -> str:
    return (
        table_name
        if (table_name.startswith('"') or "(" in table_name or " " in table_name)
        else su.escape_identifier(table_name)
    )


def _table_count(con: duckdb.DuckDBPyConnection, table_esc: str, total_rows: int | None) -> int:
    try_rows = _pkg_attr("_try_rows", _try_rows)
    return (
        total_rows
        if total_rows is not None
        else (int(rs[0][0]) if (rs := try_rows(con, f"SELECT count(*) FROM {table_esc}")) else 0)  # noqa: S608
    )
