"""Splink Layer Term Frequency (TF) Table Computation, Parquet Caching & Lookup Registration (TRN-07)."""

from __future__ import annotations

import contextlib
import hashlib
import json
import uuid
import weakref
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import duckdb
import pyarrow.parquet as pq
import sqlglot
from sqlglot import exp

from fused_engine.sqlutil import (
    SAFE_IDENTIFIER_REGEX,
    copy_parquet_atomic,
    drop_rel,
    escape_identifier,
    is_valid_parquet,
    project_select_sql,
    replace_atomic,
    sql_str,
    table_exists,
    unquote_identifier,
)

from . import _compat as _c

type _Con = duckdb.DuckDBPyConnection
_INMEM_TF_SIGS: weakref.WeakKeyDictionary[Any, dict[str, str]] = weakref.WeakKeyDictionary()
_TABLE_MUTATION_GEN: weakref.WeakKeyDictionary[Any, dict[str, int]] = weakref.WeakKeyDictionary()
_SELECT_MODS = ("joins", "where", "group", "having", "limit", "offset", "sample", "distinct")
_FLOAT_TYPES = frozenset({"FLOAT", "DOUBLE", "REAL", "FLOAT4", "FLOAT8"})


def track_table_mutation(con: _Con, table_name: str) -> int:
    """Bump the per-connection metadata version for `table_name` so cached TF signatures invalidate in O(1)."""
    raw = getattr(con, "_raw", con)
    key = unquote_identifier(table_name).lower()
    with contextlib.suppress(TypeError):
        gens = _TABLE_MUTATION_GEN.setdefault(raw, {})
        gens[key] = gens.get(key, 0) + 1
        return gens[key]
    return 0


def invalidate_tf_cache(con: _Con, table_name: str | None = None) -> None:
    """Invalidate cached TF signatures on `con` for one table or globally in O(1)."""
    raw = getattr(con, "_raw", con)
    with contextlib.suppress(TypeError):
        if cached := _INMEM_TF_SIGS.get(raw):
            cached.clear()
        gens = _TABLE_MUTATION_GEN.setdefault(raw, {})
        key = "*" if table_name is None else unquote_identifier(table_name).lower()
        gens[key] = gens.get(key, 0) + 1


def _table_mutation_gen(con: _Con, tbl_low: str) -> tuple[int, int]:
    raw = getattr(con, "_raw", con)
    with contextlib.suppress(TypeError):
        gens = _TABLE_MUTATION_GEN.get(raw) or {}
        return gens.get("*", 0), gens.get(tbl_low, 0)
    return 0, 0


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


def _get_inmem_sig(con: _Con, tf_view: str) -> str | None:
    raw = getattr(con, "_raw", con)
    with contextlib.suppress(TypeError):
        return (_INMEM_TF_SIGS.get(raw) or {}).get(tf_view)
    return None


def _set_inmem_sig(con: _Con, tf_view: str, sig: str) -> None:
    raw = getattr(con, "_raw", con)
    with contextlib.suppress(TypeError):
        _INMEM_TF_SIGS.setdefault(raw, {})[tf_view] = sig


def _extract_parquet_paths(from_expr: Any) -> list[str] | None:
    node = from_expr.this if isinstance(from_expr, exp.Table) else from_expr
    if not isinstance(node, exp.ReadParquet) and not (
        isinstance(node, exp.Anonymous) and node.name.lower() == "read_parquet"
    ):
        return None
    first = node.expressions[0] if node.expressions else node.this
    inner = first.expression if isinstance(first, exp.Dot) else first
    is_list = isinstance(inner, (exp.Array, exp.Tuple)) or (
        isinstance(inner, exp.Anonymous) and inner.name.lower() in {"list_value", "array_value"}
    )
    lits = list(inner.expressions) if is_list and inner is not None else ([first] if first is not None else [])
    paths = [str(lit.this) for lit in lits if isinstance(lit, exp.Literal) and lit.is_string]
    return paths if paths and len(paths) == len(lits) else None


def _trace_select_column(sel: exp.Select, col_low: str) -> tuple[str | None, str | None, bool]:
    has_star = False
    for e in sel.expressions:
        if isinstance(e, exp.Star) or (isinstance(e, exp.Column) and isinstance(e.this, exp.Star)):
            has_star = True
            continue
        if e.alias_or_name.lower() != col_low:
            continue
        inner = e.this if isinstance(e, exp.Alias) else e
        if isinstance(inner, exp.Column):
            return inner.name, None, True
        if isinstance(inner, (exp.Cast, exp.TryCast)):
            cast_sql = inner.to.sql(dialect="duckdb")
            if isinstance(inner.this, exp.Null):
                return None, cast_sql, True
            if isinstance(inner.this, exp.Column):
                return inner.this.name, cast_sql, True
        return None, None, False
    return (col_low, None, True) if has_star else (None, None, False)


def _parse_simple_view_select(ddl: str) -> tuple[exp.Select, exp.From] | None:
    ast = sqlglot.parse_one(ddl, read="duckdb")
    sel = ast.expression if isinstance(ast, exp.Create) else ast
    if not isinstance(sel, exp.Select) or any(sel.args.get(k) for k in _SELECT_MODS):
        return None
    from_clause = sel.args.get("from_") or sel.args.get("from")
    return (sel, from_clause) if isinstance(from_clause, exp.From) else None


def _step_parquet_view(
    ddl: str, cur_col: str, cast_chain: list[str]
) -> tuple[str | None, str | None, list[str] | None]:
    parsed = _parse_simple_view_select(ddl)
    if parsed is None:
        return None, None, None
    sel, from_clause = parsed
    next_col, cast_t, ok = _trace_select_column(sel, cur_col.lower())
    if not ok:
        return None, None, None
    if cast_t:
        cast_chain.insert(0, cast_t)
    if next_col is None:
        return None, None, []
    if (pq_paths := _extract_parquet_paths(from_clause.this)) is not None:
        return None, next_col, pq_paths
    if isinstance(from_clause.this, exp.Table) and from_clause.this.name:
        return from_clause.this.name, next_col, None
    return None, None, None


def _resolve_parquet_view_target(
    tbl: str, col: str, view_sqls: Mapping[str, str]
) -> tuple[list[str] | None, str | None, str | None]:
    cur_tbl = unquote_identifier(tbl)
    cur_col = col
    cast_chain: list[str] = []
    for _ in range(4):
        if (ddl := view_sqls.get(cur_tbl.lower())) is None:
            return None, None, None
        next_tbl, next_col, pq_paths = _step_parquet_view(ddl, cur_col, cast_chain)
        if pq_paths is not None:
            return pq_paths, next_col, "->".join(cast_chain) or ("SQLNULL" if not pq_paths else "")
        if next_tbl is None or next_col is None:
            return None, None, None
        cur_tbl, cur_col = next_tbl, next_col
    return None, None, None


def _parquet_file_col_meta(pq_path: Path, col_low: str) -> tuple[Any, ...]:
    st = pq_path.stat()
    meta = pq.read_metadata(pq_path)
    names_low = [str(n).lower() for n in meta.schema.names]
    col_idx = names_low.index(col_low) if col_low in names_low else -1
    chunks: list[tuple[int, int, int, int | None]] = []
    if col_idx >= 0:
        for i in range(meta.num_row_groups):
            cc = meta.row_group(i).column(col_idx)
            nc = getattr(cc.statistics, "null_count", None) if cc.is_stats_set else None
            chunks.append(
                (
                    int(cc.num_values),
                    int(cc.total_compressed_size),
                    int(cc.total_uncompressed_size),
                    int(nc) if nc is not None else None,
                )
            )
    return pq_path.as_posix(), int(st.st_mtime_ns), int(st.st_size), int(meta.num_rows), chunks


def _parquet_view_fingerprint(tbl: str, col: str, view_sqls: Mapping[str, str]) -> tuple[int, int, str] | None:
    if not view_sqls:
        return None
    with contextlib.suppress(Exception):
        pq_paths, src_col, cast_sig = _resolve_parquet_view_target(tbl, col, view_sqls)
        if pq_paths is None:
            return None
        if not pq_paths:
            return 0, 0, f"null:{cast_sig}"
        resolved = [Path(p).resolve() for p in pq_paths]
        if not all(p.is_file() for p in resolved) or src_col is None:
            return None
        fmetas = [_parquet_file_col_meta(p, src_col.lower()) for p in resolved]
        tot_rows = sum(int(m[3]) for m in fmetas)
        payload = json.dumps({"cast": cast_sig or "", "files": fmetas}, sort_keys=True)
        return tot_rows, tot_rows, hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return None


def _load_table_meta(con: _Con) -> dict[str, tuple[int, int, str]]:
    with contextlib.suppress(Exception):
        rows = con.execute(
            "SELECT table_name, table_oid, estimated_size, sql FROM duckdb_tables() WHERE NOT internal"
        ).fetchall()
        return {str(n).lower(): (int(oid or 0), int(est or 0), str(sql or "")) for n, oid, est, sql in rows if n}
    return {}


def _storage_col_meta(con: _Con, tbl: str, col_low: str) -> tuple[list[tuple[int, int, str, str, bool]], bool]:
    with contextlib.suppress(Exception):
        rows = con.execute(
            "SELECT row_group_id, count, compression, stats, has_updates FROM pragma_storage_info(?) WHERE lower(column_name) = ?",
            [tbl, col_low],
        ).fetchall()
        rg = [(int(rg_id), int(cnt), str(comp), str(stats), bool(upd)) for rg_id, cnt, comp, stats, upd in rows]
        return rg, any(upd for _, _, _, _, upd in rg)
    return [], False


def _storage_table_has_updates(con: _Con, tbl: str) -> bool:
    with contextlib.suppress(Exception):
        row = con.execute("SELECT BOOL_OR(has_updates) FROM pragma_storage_info(?)", [tbl]).fetchone()
        return bool(row and row[0])
    return False


def _base_table_content_sig(con: _Con, tbl: str) -> tuple[int, str] | None:
    with contextlib.suppress(Exception):
        qt = escape_identifier(tbl)
        row = con.execute(
            f"SELECT COUNT(*), COALESCE(SUM(CAST(hash(__fuse_row) AS HUGEINT)), 0) FROM {qt} AS __fuse_row"  # noqa: S608
        ).fetchone()
        if row is not None:
            return int(row[0]), str(row[1])
    return None


def _base_table_col_fingerprint(
    con: _Con, tbl: str, col: str, meta: tuple[int, int, str], gen: tuple[int, int]
) -> tuple[int, int, str]:
    table_oid, est_size, ddl_sql = meta
    rg_meta, col_updates = _storage_col_meta(con, tbl, col.lower())
    if col_updates or _storage_table_has_updates(con, tbl):
        # DuckDB pragma_storage_info only exposes a boolean has_updates flag (not an update counter),
        # so bypass TF caching on in-place UPDATED base tables (including renamed/filter columns in views).
        return est_size, est_size, f"dirty:{uuid.uuid4().hex}"
    content_sig = _base_table_content_sig(con, tbl)
    row_cnt = content_sig[0] if content_sig is not None else est_size
    payload = json.dumps(
        {
            "oid": table_oid,
            "est": est_size,
            "sql": ddl_sql,
            "rg": rg_meta,
            "content": list(content_sig) if content_sig is not None else None,
            "gen": list(gen),
        },
        sort_keys=True,
    )
    return row_cnt, row_cnt, hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _extract_view_ref_tables(ddl: str) -> list[str]:
    with contextlib.suppress(Exception):
        ast = sqlglot.parse_one(ddl, read="duckdb")
        ctes = {cte.alias_or_name.lower() for cte in ast.find_all(exp.CTE) if cte.alias_or_name}
        refs = {t.name for t in ast.find_all(exp.Table) if t.name and t.name.lower() not in ctes}
        return sorted(refs)
    return []


def _extract_view_parquet_paths(ddl: str) -> list[str]:
    with contextlib.suppress(Exception):
        ast = sqlglot.parse_one(ddl, read="duckdb")
        paths: list[str] = []
        for node in (*ast.find_all(exp.ReadParquet), *ast.find_all(exp.Anonymous)):
            if extracted := _extract_parquet_paths(node):
                paths.extend(extracted)
        return sorted(dict.fromkeys(paths))
    return []


def _parquet_ref_sigs(pq_paths: Sequence[str], col_low: str) -> list[Any]:
    out: list[Any] = []
    for raw_p in pq_paths:
        p = Path(raw_p).resolve()
        if not p.is_file():
            out.append(["missing", raw_p, uuid.uuid4().hex])
            continue
        with contextlib.suppress(Exception):
            out.append(list(_parquet_file_col_meta(p, col_low)))
            continue
        out.append(["unreadable", p.as_posix(), uuid.uuid4().hex])
    return out


def _relation_describe_sig(con: _Con, tbl: str) -> list[tuple[str, str]]:
    with contextlib.suppress(Exception):
        qt = escape_identifier(tbl)
        return [(str(r[0]).lower(), str(r[1])) for r in con.execute(f"DESCRIBE {qt}").fetchall()]
    return []


def _complex_view_fingerprint(
    con: _Con,
    tbl: str,
    col: str,
    qc: str,
    view_sqls: Mapping[str, str],
    table_meta: Mapping[str, tuple[int, int, str]],
    gen: tuple[int, int],
    visited: frozenset[str],
) -> tuple[int, int, str]:
    tbl_low = unquote_identifier(tbl).lower()
    ddl = view_sqls[tbl_low]
    next_seen = visited | {tbl_low}
    ref_fps = [
        [ref.lower(), list(_table_col_fingerprint(con, ref, col, qc, view_sqls, table_meta, next_seen))]
        for ref in _extract_view_ref_tables(ddl)
        if ref.lower() not in next_seen
    ]
    pq_sigs = _parquet_ref_sigs(_extract_view_parquet_paths(ddl), col.lower())
    payload = json.dumps(
        {
            "view": tbl_low,
            "sql": ddl,
            "schema": _relation_describe_sig(con, tbl),
            "refs": ref_fps,
            "pq_refs": pq_sigs,
            "gen": list(gen),
        },
        sort_keys=True,
    )
    return 0, 0, hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _table_col_fingerprint(
    con: _Con,
    tbl: str,
    col: str,
    qc: str,
    view_sqls: Mapping[str, str],
    table_meta: Mapping[str, tuple[int, int, str]] | None = None,
    visited: frozenset[str] = frozenset(),
) -> tuple[int, int, str]:
    tbl_clean = unquote_identifier(tbl)
    tbl_low = tbl_clean.lower()
    gen = _table_mutation_gen(con, tbl_low)
    if (pq_fp := _parquet_view_fingerprint(tbl_clean, col, view_sqls)) is not None:
        if any(gen):
            n_total, n_non_null, digest = pq_fp
            g_glob, g_tbl = gen
            return n_total, n_non_null, f"{digest}:{g_glob}:{g_tbl}"
        return pq_fp
    tmeta = _load_table_meta(con) if table_meta is None else table_meta
    if (meta := tmeta.get(tbl_low)) is not None:
        return _base_table_col_fingerprint(con, tbl_clean, col, meta, gen)
    if tbl_low in view_sqls:
        return _complex_view_fingerprint(con, tbl_clean, col, qc, view_sqls, tmeta, gen, visited)
    # Ephemeral registered relations (con.register) have no catalog OID/storage metadata; bypass cache safely.
    return 0, 0, f"unregistered:{uuid.uuid4().hex}"


def _load_view_sqls(con: _Con) -> dict[str, str]:
    with contextlib.suppress(Exception):
        return {
            str(v).lower(): str(s)
            for v, s in con.execute("SELECT view_name, sql FROM duckdb_views() WHERE NOT internal").fetchall()
            if v and s
        }
    return {}


def _compute_tf_signature(con: _Con, tbl_list: Sequence[str], col: str) -> str:
    qc = escape_identifier(col)
    view_sqls = _load_view_sqls(con)
    table_meta = _load_table_meta(con)
    fps = sorted(_table_col_fingerprint(con, t, col, qc, view_sqls, table_meta) for t in tbl_list)
    raw = json.dumps({"col": col.lower(), "n": len(tbl_list), "fps": fps}, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _mount_cached_tf_parquet(con: _Con, tf_view: str, qtf: str, cache_dir: Path | None) -> bool:
    if cache_dir is None:
        return False
    tf_pq = cache_dir / f"{tf_view}.parquet"
    if not (tf_pq.is_file() and is_valid_parquet(tf_pq)):
        return False
    drop_rel(con, tf_view)
    con.execute(
        f"CREATE OR REPLACE VIEW {qtf} AS {project_select_sql(con, f'read_parquet({sql_str(tf_pq.resolve())})', is_table=False)}"
    )
    return True


def _view_points_to_parquet(con: _Con, tf_view: str, tf_pq: Path) -> bool:
    tf_low = unquote_identifier(tf_view).lower()
    if tf_low in _load_table_meta(con):
        return False
    if (ddl := _load_view_sqls(con).get(tf_low)) is None:
        return False
    pq_paths = _extract_view_parquet_paths(ddl)
    return len(pq_paths) == 1 and Path(pq_paths[0]).resolve() == tf_pq.resolve()


def _has_float_col(con: _Con, tbl_list: Sequence[str], col: str) -> bool:
    col_low = col.lower()
    for tbl in tbl_list:
        for cname, ctype in _relation_describe_sig(con, tbl):
            if cname == col_low and ctype.strip().upper() in _FLOAT_TYPES:
                return True
    return False


def _can_reuse_existing_tf(con: _Con, tf_view: str, qtf: str, cache_dir: Path | None, sig: str) -> bool:
    if cache_dir is None:
        return table_exists(con, tf_view) and _get_inmem_sig(con, tf_view) == sig
    tf_pq = cache_dir / f"{tf_view}.parquet"
    if not (tf_pq.is_file() and is_valid_parquet(tf_pq)):
        return False
    if _read_tf_meta_sig(_tf_meta_path(cache_dir, tf_view)) != sig:
        return False
    return _view_points_to_parquet(con, tf_view, tf_pq) or _mount_cached_tf_parquet(con, tf_view, qtf, cache_dir)


def compute_tf_table(
    con: _Con,
    tables: Mapping[str, str] | Sequence[str] | str,
    column: str,
    cache_dir: Path | str | None = None,
    *,
    force: bool = False,
) -> str:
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
    # Multi-source UNION ALL pooling matches Splink 5's default population TF semantics.
    src_sql = (
        escape_identifier(tbl_list[0])
        if len(tbl_list) == 1
        else f"({' UNION ALL '.join(f'SELECT {qc} FROM {escape_identifier(t)}' for t in tbl_list)})"  # noqa: S608
    )
    where_sql = f"{qc} IS NOT NULL AND NOT isnan({qc})" if _has_float_col(con, tbl_list, col) else f"{qc} IS NOT NULL"
    tf_sql = f"SELECT {qc}, CAST(COUNT(*) AS DOUBLE) / NULLIF(CAST(SUM(COUNT(*)) OVER () AS DOUBLE), 0.0) AS {qtf} FROM {src_sql} WHERE {where_sql} GROUP BY {qc}"  # noqa: S608
    if cdir is not None:
        tf_pq = cdir / f"{tf_view}.parquet"
        copy_parquet_atomic(con, tf_sql, tf_pq)
        _write_tf_meta(_tf_meta_path(cdir, tf_view), col, len(tbl_list), sig)
        drop_rel(con, tf_view)
        con.execute(
            f"CREATE OR REPLACE VIEW {qtf} AS {project_select_sql(con, f'read_parquet({sql_str(tf_pq.resolve())})', is_table=False)}"
        )
    else:
        drop_rel(con, tf_view)
        con.execute(f"CREATE OR REPLACE TABLE {qtf} AS {tf_sql}")
        _set_inmem_sig(con, tf_view, sig)
    return tf_view


def register_term_frequency_lookup(
    linker: Any, con: _Con, source: str | Path | duckdb.DuckDBPyRelation, col_name: str
) -> Any:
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
    con: _Con,
    linker: Any | None,
    tables: Mapping[str, str] | Sequence[str] | str,
    cache_dir: Path | str | None = None,
    *,
    columns: Sequence[str] | None = None,
    register: bool = True,
    force: bool = False,
) -> list[Any]:
    """Compute/mount `tf_<col>` population tables for all TF columns and optionally register them on `linker`."""
    raw_cols = (
        list(columns) if columns is not None else (_c.linker_tf_column_names(linker) if linker is not None else [])
    )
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
