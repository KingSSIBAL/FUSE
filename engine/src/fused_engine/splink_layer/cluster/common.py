"""Shared constants, package-attribute lookup, and DuckDB helpers for Splink clustering."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

from fused_engine.sqlutil import drop_rel, escape_identifier

if TYPE_CHECKING:
    import duckdb

type _Con = duckdb.DuckDBPyConnection

_GM_FETCH_CHUNK_SIZE: int = 10_000
GM_MAX_NON_CLIQUE_EDGES: int = 200_000
GM_TOP_CANDIDATE_CLUSTERS: int = 2_000
GM_BATCH_EDGE_LIMIT: int = 50_000
_SBL_BIPARTITE_MAX_COMP_EDGES: int = 50_000
_SBL_BMAP_FLUSH_SIZE: int = 25_000


def _pkg_attr(name: str, default: Any) -> Any:
    return getattr(sys.modules.get("fused_engine.splink_layer.cluster"), name, default)


def _fetch_chunk_size() -> int:
    return int(_pkg_attr("_GM_FETCH_CHUNK_SIZE", _GM_FETCH_CHUNK_SIZE))


def _cols_sql(con: _Con, tbl_expr: str, alias: str = "", exclude: set[str] | frozenset[str] = frozenset()) -> str:
    pfx, rows = (f"{alias}." if alias else ""), con.execute(f"DESCRIBE {tbl_expr}").fetchall()
    return ", ".join(f"{pfx}{escape_identifier(str(r[0]))}" for r in rows if str(r[0]).lower() not in exclude)


def _drop_tbls(con: _Con, *names: str) -> None:
    for n in names:
        drop_rel(con, n)
