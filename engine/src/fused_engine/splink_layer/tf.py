"""Splink Layer Term Frequency (TF) Table Computation, Parquet Caching & Lookup Registration (TRN-07)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import duckdb

from fused_engine.sqlutil import SAFE_IDENTIFIER_REGEX, copy_parquet_atomic, drop_rel, escape_identifier, is_valid_parquet, project_select_sql, sql_str, table_exists, unquote_identifier

from . import _compat as _c

type _Con = duckdb.DuckDBPyConnection


def tf_table_name(column: str) -> str:
    """Return the canonical `tf_<col>` view/table name after validating the column identifier."""
    col = unquote_identifier(column)
    if not SAFE_IDENTIFIER_REGEX.match(col):
        raise ValueError(f"Unsafe term-frequency column identifier: {column!r}")
    return f"tf_{col}"


def _normalize_tables(tables: Mapping[str, str] | Sequence[str] | str) -> list[str]:
    if isinstance(tables, str):
        items = [tables]
    elif isinstance(tables, Mapping):
        items = list(tables.values())
    else:
        items = list(tables)
    if not items:
        raise ValueError("At least one input table is required to compute term frequencies.")
    return items


def _mount_cached_tf_parquet(con: _Con, tf_view: str, qtf: str, cache_dir: Path | None) -> bool:
    if cache_dir is None:
        return False
    tf_pq = cache_dir / f"{tf_view}.parquet"
    if not (tf_pq.is_file() and is_valid_parquet(tf_pq)):
        return False
    drop_rel(con, tf_view)
    con.execute(f"CREATE OR REPLACE VIEW {qtf} AS {project_select_sql(con, f'read_parquet({sql_str(tf_pq.resolve())})', is_table=False)}")
    return True


def _can_reuse_existing_tf(con: _Con, tf_view: str, qtf: str, cache_dir: Path | None) -> bool:
    if cache_dir is None:
        return table_exists(con, tf_view)
    tf_pq = cache_dir / f"{tf_view}.parquet"
    if not (tf_pq.is_file() and is_valid_parquet(tf_pq)):
        return False
    return table_exists(con, tf_view) or _mount_cached_tf_parquet(con, tf_view, qtf, cache_dir)


def compute_tf_table(con: _Con, tables: Mapping[str, str] | Sequence[str] | str, column: str, cache_dir: Path | str | None = None, *, force: bool = False) -> str:
    """Compute a population term-frequency table `tf_<col>`, persisting to `cache/tf_<col>.parquet` when `cache_dir` is set."""
    col = unquote_identifier(column)
    tf_view = tf_table_name(col)
    qtf = escape_identifier(tf_view)
    cdir = Path(cache_dir) if cache_dir is not None else None
    if not force and _can_reuse_existing_tf(con, tf_view, qtf, cdir):
        return tf_view
    tbl_list = _normalize_tables(tables)
    qc = escape_identifier(col)
    src_sql = escape_identifier(tbl_list[0]) if len(tbl_list) == 1 else f"({' UNION ALL '.join(f'SELECT {qc} FROM {escape_identifier(t)}' for t in tbl_list)})"
    tf_sql = f"SELECT {qc}, CAST(COUNT(*) AS DOUBLE) / NULLIF(CAST(SUM(COUNT(*)) OVER () AS DOUBLE), 0.0) AS {qtf} FROM {src_sql} WHERE {qc} IS NOT NULL GROUP BY {qc}"
    if cdir is not None:
        tf_pq = cdir / f"{tf_view}.parquet"
        copy_parquet_atomic(con, tf_sql, tf_pq)
        drop_rel(con, tf_view)
        con.execute(f"CREATE OR REPLACE VIEW {qtf} AS {project_select_sql(con, f'read_parquet({sql_str(tf_pq.resolve())})', is_table=False)}")
    else:
        drop_rel(con, tf_view)
        con.execute(f"CREATE OR REPLACE TABLE {qtf} AS {tf_sql}")
    return tf_view


def register_term_frequency_lookup(linker: Any, con: _Con, source: str | Path | duckdb.DuckDBPyRelation, col_name: str) -> Any:
    """Register a DuckDB table/view, Parquet file, or DuckDB relation as a Splink term-frequency lookup."""
    col = unquote_identifier(col_name)
    raw_con = getattr(con, "_raw", con)
    if isinstance(source, duckdb.DuckDBPyRelation):
        rel = source
    elif isinstance(source, Path) or source.endswith(".parquet"):
        pq_path = Path(source).resolve()
        if not pq_path.is_file():
            raise FileNotFoundError(f"Term-frequency Parquet file does not exist: '{pq_path}'")
        rel = raw_con.read_parquet(str(pq_path))
    else:
        rel = raw_con.table(str(source))
    return _c.register_linker_tf_lookup(linker, raw_con, rel, col)


def materialize_tf_tables(
    con: _Con, linker: Any | None, tables: Mapping[str, str] | Sequence[str] | str, cache_dir: Path | str | None = None, *, columns: Sequence[str] | None = None, register: bool = True, force: bool = False
) -> list[Any]:
    """Compute/mount `tf_<col>` population tables for all TF columns and optionally register them on `linker`."""
    raw_cols = list(columns) if columns is not None else (_c.linker_tf_column_names(linker) if linker is not None else [])
    seen: set[str] = set()
    results: list[Any] = []
    for raw_col in raw_cols:
        col = unquote_identifier(raw_col)
        if not SAFE_IDENTIFIER_REGEX.match(col) or col in seen:
            continue
        seen.add(col)
        tf_view = compute_tf_table(con, tables, col, cache_dir=cache_dir, force=force)
        if register and linker is not None:
            results.append(register_term_frequency_lookup(linker, con, tf_view, col))
        else:
            results.append(tf_view)
    return results
