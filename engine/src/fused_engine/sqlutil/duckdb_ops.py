"""DuckDB catalog inspection, ephemeral connections, table counting, and input/cluster resolution."""

from __future__ import annotations

import re
import sys
from collections.abc import Mapping
from contextlib import suppress
from typing import TYPE_CHECKING, Any

from fused_engine.sqlutil.identifiers import (
    canonical_source_name,
    escape_identifier,
    normalize_link_mode,
    sql_str,
    unquote_identifier,
)

if TYPE_CHECKING:
    from pathlib import Path

_EXS = "__ sqlite_ _ profile_ clusters scored pairs tf_ edges_ blocking_ review_ round_ pool labels"
_EXCL = tuple(re.findall(r"\S+", _EXS))


def open_ephemeral_duckdb(memory_limit: str = "256MB") -> Any:
    import duckdb

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            f"PRAGMA autoinstall_known_extensions=false; PRAGMA autoload_known_extensions=false; SET allow_community_extensions = false; SET preserve_insertion_order = false; SET threads = 1; SET memory_limit = {sql_str(memory_limit)};"
        )
    except Exception:
        with suppress(Exception):
            con.close()
        raise
    return con


def drop_rel(con: Any, name: str | None) -> None:
    if name:
        q, raw = escape_identifier(name), getattr(con, "_raw", getattr(con, "_cursor", con))
        for kind in ("TABLE", "VIEW"):
            with suppress(Exception):
                raw.execute(f"DROP {kind} IF EXISTS {q}")


def invalidate_tf_cache(con: Any, cache_dir: Path | None = None) -> None:
    with suppress(Exception):
        for (tn,) in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE starts_with(table_name, 'tf_')"
        ).fetchall():
            cols = [str(r[0]) for r in con.execute(f"DESCRIBE {escape_identifier(str(tn))}").fetchall()]
            if len(cols) == 2 and str(tn) in cols:
                drop_rel(con, str(tn))
    if cache_dir is not None and cache_dir.is_dir():
        for tf_pq in cache_dir.glob("tf_*.parquet"):
            with suppress(OSError):
                tf_pq.unlink(missing_ok=True)


def table_exists(con: Any, name: str) -> bool:
    with suppress(Exception):
        q = "SELECT 1 FROM information_schema.tables WHERE table_name = ? LIMIT 1"
        return con.execute(q, [unquote_identifier(name)]).fetchone() is not None
    return False


def describe_cols(con: Any, table: str, *, is_table: bool = True) -> list[str]:
    q = f"DESCRIBE {escape_identifier(table)}" if is_table else f"DESCRIBE FROM {table}"
    return [str(r[0]) for r in con.execute(q).fetchall()]


def project_select_sql(con: Any, table: str, *, is_table: bool = True, alias: str = "") -> str:
    expr = escape_identifier(table) if is_table else table
    pfx = f"{escape_identifier(alias)}." if alias else ""
    desc_fn = getattr(sys.modules.get("fused_engine.sqlutil"), "describe_cols", describe_cols)
    col_names = desc_fn(con, table, is_table=is_table)
    if not col_names:
        raise ValueError(f"Table or relation '{table}' has no columns to select")
    cols = ", ".join(f"{pfx}{escape_identifier(c)}" for c in col_names)
    return f"SELECT {cols} FROM {expr}{f' AS {escape_identifier(alias)}' if alias else ''}"  # noqa: S608


def count_table_rows(con: Any, table: str, store: Any = None, *cache_keys: str) -> int:
    is_tmp = table.startswith("_fuse")
    if not is_tmp and store is not None and callable(gc := getattr(store, "get_table_count", None)):
        for k in (table, *cache_keys):
            if (v := gc(k)) is not None and int(v) >= 0:
                return int(v)
    row = con.execute(f"SELECT COUNT(*) FROM {escape_identifier(table)}").fetchone()  # noqa: S608
    cnt = int(row[0]) if row and row[0] is not None else 0
    if not is_tmp and store is not None and callable(sc := getattr(store, "update_table_count", None)):
        with suppress(Exception):
            sc(table, cnt)
    return cnt


def _dedupe_input_tables(con: Any, c: Any, fnd: dict[str, str]) -> dict[str, str]:
    if isinstance(c, Mapping) and not c.get("_skip_delta_union"):
        inc_names = [
            sn
            for s in (c.get("sources") or ())[1:]
            if isinstance(s, Mapping) and s.get("incremental_delta") and (sn := str(s.get("name") or "")) in fnd
        ]
        if inc_names:
            pk = next(iter(fnd))
            sel = [fnd[k] for k in (pk, *inc_names)]
            con.execute(
                f'CREATE OR REPLACE TEMP VIEW "_fuse_dedupe_all" AS {" UNION ALL BY NAME ".join(project_select_sql(con, t) for t in sel)}'
            )
            return {pk: "_fuse_dedupe_all"}
    return dict([next(iter(fnd.items()))])


def resolve_input_tables(con: Any, cfg: Any = None) -> dict[str, str]:
    c, fnd = cfg or {}, dict[str, str]()
    q = "SELECT 1 FROM information_schema.tables WHERE table_schema='main' AND table_name=?"
    ded = normalize_link_mode(c.get("link_mode") if isinstance(c, Mapping) else None) in ("dedupe", "dedupe_only")
    for s in c.get("sources", []):
        n = s.get("name") if isinstance(s, dict) else None
        ts = (f"norm_{n}", f"src_{n}", str(n)) if n else ()
        if n and (h := next((t for t in ts if con.execute(q, [t]).fetchone()), None)):
            fnd[str(n)] = h
    if not fnd:
        tq = "SELECT table_name FROM information_schema.tables WHERE table_schema='main'"
        ut = [str(r[0]) for r in con.execute(tq).fetchall() if not str(r[0]).lower().startswith(_EXCL)]
        for t in sorted(ut, key=lambda t: (0 if t[:5] == "norm_" else (1 if t[:4] == "src_" else 2), t)):
            fnd.setdefault(canonical_source_name(t), t)
    if ded and len(fnd) > 1:
        return _dedupe_input_tables(con, c, fnd)
    mix = not ded and len(fnd) > 1 and any(ns := [v[:5] == "norm_" for v in fnd.values()]) and not all(ns)
    for k in [k for k, v in fnd.items() if mix and v[:5] == "norm_"]:
        fnd[k] = f"src_{k}" if con.execute(q, [f"src_{k}"]).fetchone() else fnd[k]
    return fnd


def resolve_active_clusters_table(con: Any, default_table: str = "clusters") -> str | None:
    raw_dt: object = default_table
    dt = raw_dt if isinstance(raw_dt, str) and raw_dt.strip() else "clusters"
    tb = "FROM information_schema.tables WHERE table_schema='main' AND table_name"
    q2 = f"SELECT table_name {tb} LIKE 'clusters_v%' ORDER BY TRY_CAST(REGEXP_EXTRACT(table_name,'clusters_v(\\d+)',1) AS BIGINT) DESC NULLS LAST, table_name DESC LIMIT 1"
    with suppress(Exception):
        if (chk := con.execute(f"SELECT count(*) {tb}=?", [dt]).fetchone()) and chk[0] > 0:
            return dt
        if dt == "clusters" and (vc := con.execute(q2).fetchone()) and vc[0]:
            return str(vc[0])
    return None
