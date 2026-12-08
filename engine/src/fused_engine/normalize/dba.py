"""Spillable DuckDB SQL compiler for stripping trailing DBA and trade-name boilerplate."""

from __future__ import annotations

from typing import Any

from fused_engine.sqlutil import sql_str

STRIP_DBA_STEP = "strip_dba_boilerplate"
STRIP_DBA_ALIASES: tuple[str, ...] = ("strip_dba", "dba_strip")

_DBA_CLAUSE_PATTERN = (
    r"(?is)^(.+?)(?:\s*[,;\-(/]+\s*|\s+)"
    r"(?:doing\s+business\s+under(?:\s+the\s+(?:name(?:\s+and\s+style)?|style)(?:\s+of)?)?"
    r"|doing\s+business\s+as"
    r"|d\.b\.a\.?|d/b/a|dba\.?"
    r"|trading\s+as|t/a)"
    r"(?:\s|[:\-/)]|$).*$"
)
_TRAILING_PUNCT_PATTERN = r"[\s,;:\-(/]+$"


def compile_strip_dba_sql(expr: str, params: dict[str, Any] | None = None) -> str:
    """Compile a spillable DuckDB expression stripping trailing DBA/trade-name boilerplate."""
    _ = params
    trimmed = f"TRIM(CAST({expr} AS VARCHAR))"
    stripped = f"REGEXP_REPLACE({trimmed}, {sql_str(_DBA_CLAUSE_PATTERN)}, '\\1')"
    return f"TRIM(REGEXP_REPLACE({stripped}, {sql_str(_TRAILING_PUNCT_PATTERN)}, ''))"
