"""Splink Layer Term Frequency (TF) Table Computation, Parquet Caching & Lookup Registration (TRN-07)."""

from __future__ import annotations

import contextlib
import hashlib
import json
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import duckdb

from fused_engine.sqlutil import SAFE_IDENTIFIER_REGEX, copy_parquet_atomic, drop_rel, escape_identifier, is_valid_parquet, project_select_sql, replace_atomic, sql_str, table_exists, unquote_identifier

from . import _compat as _c

type _Con = duckdb.DuckDBPyConnection
_INMEM_TF_SIGS: dict[tuple[int, str], str] = {}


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


def _tf_meta_path(cache_dir: Path, tf_view: str) -> Path:
    return cache_dir / f"{tf_view}.meta.json"


def _write_tf_meta(meta_path: Path, col: str, num_tables: int, sig: str) -> None:
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = meta_path.parent / f".{meta_path.name}.tmp_{uuid.uuid4().hex[:8]}"
    payload = {"column": col, "num_tables": num_tables, "signature": sig}
    try:
        tmp.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        replace_atomic(tmp, meta_path)
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)


def _read_tf_meta_sig(meta_path: Path) -> str | None:
    if not meta_path.is_file():
        return None
    with contextlib.suppress(OSError, ValueError, TypeError):
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(sig := data.get("signature"), str):
            return sig
    return None


def _table_col_fingerprint(con: _Con, tbl: str, qc: str) -> tuple[int, int, str]:
    qt = escape_identifier(tbl)
    try:
        row = con.execute(f"SELECT COUNT(*), COUNT({qc}), COALESCE(SUM(CAST(hash({qc}) AS HUGEINT)), 0)::VARCHAR FROM {qt}").fetchone()
        if row is not None:
            return int(row[0] or 0), int(row[1] or 0), str(row[2] or "0")
    except Exception:
        row = con.execute(f"SELECT COUNT(*), COUNT({qc}) FROM {qt}").fetchone()
        if row is not None:
            return int(row[0] or 0), int(row[1] or 0), tbl
    return 0, 0, tbl


def _compute_tf_signature(con: _Con, tbl_list: Sequence[str], col: str) -> str:
    qc = escape_identifier(col)
    fps = sorted(_table_col_fingerprint(con, t, qc) for t in tbl_list)
    raw = json.dumps({"col": col.lower(), "n": len(tbl_list), "fps": fps}, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _mount_cached_tf_parquet(con: _Con, tf_view: str, qtf: str, cache_dir: Path | None) -> bool:
    if cache_dir is None:
        return False
    tf_pq = cache_dir / f"{tf_view}.parquet"
    if not (tf_pq.is_file() and is_valid_parquet(tf_pq)):
        return False
    drop_rel(con, tf_view)
    con.execute(f"CREATE OR REPLACE VIEW {qtf} AS {project_select_sql(con, f'read_parquet({sql_str(tf_pq.resolve())})', is_table=False)}")
    return True


def _can_reuse_existing_tf(con: _Con, tf_view: str, qtf: str, cache_dir: Path | None, sig: str) -> bool:
    if cache_dir is None:
        raw_id = id(getattr(con, "_raw", con))
        return table_exists(con, tf_view) and _INMEM_TF_SIGS.get((raw_id, tf_view)) == sig
    tf_pq = cache_dir / f"{tf_view}.parquet"
    if not (tf_pq.is_file() and is_valid_parquet(tf_pq)):
        return False
    if _read_tf_meta_sig(_tf_meta_path(cache_dir, tf_view)) != sig:
        return False
    return table_exists(con, tf_view) or _mount_cached_tf_parquet(con, tf_view, qtf, cache_dir)


def compute_tf_table(con: _Con, tables: Mapping[str, str] | Sequence[str] | str, column: str, cache_dir: Path | str | None = None, *, force: bool = False) -> str:
    """Compute a population term-frequency table `tf_<col>`, persisting to `cache/tf_<col>.parquet` when `cache_dir` is set."""
    col = unquote_identifier(column)
    tf_view = tf_table_name(col)
    qtf = escape_identifier(tf_view)
    cdir = Path(cache_dir) if cache_dir is not None else None
    tbl_list = _normalize_tables(tables)
    sig = _compute_tf_signature(con, tbl_list, col)
    if not force and _can_reuse_existing_tf(con, tf_view, qtf, cdir, sig):
        return tf_view
    qc = escape_identifier(col)
    src_sql = escape_identifier(tbl_list[0]) if len(tbl_list) == 1 else f"({' UNION ALL '.join(f'SELECT {qc} FROM {escape_identifier(t)}' for t in tbl_list)})"
    tf_sql = f"SELECT {qc}, CAST(COUNT(*) AS DOUBLE) / NULLIF(CAST(SUM(COUNT(*)) OVER () AS DOUBLE), 0.0) AS {qtf} FROM {src_sql} WHERE {qc} IS NOT NULL GROUP BY {qc}"
    if cdir is not None:
        tf_pq = cdir / f"{tf_view}.parquet"
        copy_parquet_atomic(con, tf_sql, tf_pq)
        _write_tf_meta(_tf_meta_path(cdir, tf_view), col, len(tbl_list), sig)
        drop_rel(con, tf_view)
        con.execute(f"CREATE OR REPLACE VIEW {qtf} AS {project_select_sql(con, f'read_parquet({sql_str(tf_pq.resolve())})', is_table=False)}")
    else:
        drop_rel(con, tf_view)
        con.execute(f"CREATE OR REPLACE TABLE {qtf} AS {tf_sql}")
        _INMEM_TF_SIGS[(id(getattr(con, "_raw", con)), tf_view)] = sig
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
