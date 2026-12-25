"""Read-only SQL AST validation, blocking/AST transforms, and canonical SQL expression builders."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp

from fused_engine.sqlutil.identifiers import (
    SAFE_IDENTIFIER_REGEX,
    escape_identifier,
    format_mapped_select_cols,
    sql_str,
    unquote_identifier,
)

_FFS = (
    "read_text read_blob read_csv read_csv_auto read_parquet read_json read_json_auto "
    "glob query read_json_objects read_json_objects_auto read_ndjson read_ndjson_auto "
    "read_xlsx st_read read_ndjson_objects read_duckdb parquet_scan scan_parquet "
    "parquet_metadata parquet_schema parquet_file_metadata parquet_kv_metadata "
    "parquet_full_metadata scan_csv st_read_meta parquet_bloom_probe csv_sniffer "
    "sniff_csv sniff_json getenv duckdb_secrets which_secret duckdb_logs "
    "duckdb_logs_parsed write_log truncate_duckdb_logs sqlite_scan sqlite_attach "
    "postgres_scan mysql_scan iceberg_scan delta_scan json_execute_serialized_sql "
    "json_serialize_sql import_database copy_database query_table enable_logging "
    "disable_logging enable_profiling disable_profiling checkpoint force_checkpoint "
    "read_avro avro_scan arrow_scan arrow_scan_dumb pandas_scan sqlite_query "
    "postgres_query mysql_query postgres_execute mysql_execute "
    "duckdb_temporary_files duckdb_external_file_cache "
    "duckdb_views duckdb_settings duckdb_extensions current_setting "
    "current_query current_query_id current_connection_id current_transaction_id "
    "current_database current_catalog current_schema current_schemas getvariable"
)
_FF = set(re.findall(r"\w+", _FFS))
_PROHIBITED_FUNC_PREFIXES: tuple[str, ...] = ("duckdb_", "pragma_")
PROHIBITED_FILE_FUNC_PATTERN = re.compile(
    rf"\b(?:(?:duckdb|pragma)_\w+|{'|'.join(sorted(_FF, key=len)[::-1])})\s*\(", re.I
)
_AN = "Drop Delete Insert Update Create Alter Command Copy LoadData Pragma Set Attach Detach Kill Merge Into TruncateTable Use Transaction Commit Rollback Grant Revoke Export Execute"
_BAD_AST = tuple(getattr(exp, n) for n in re.findall(r"\w+", _AN) if hasattr(exp, n))
_ROOTS = (exp.Select, exp.SetOperation, exp.Describe, exp.Show, exp.Summarize)
_CMD_RE = re.compile(
    r"\b(DELETE|INSERT|UPDATE|DROP|ATTACH|DETACH|INSTALL|TRUNCATE|CHECKPOINT|PRAGMA|ALTER|CREATE|COPY|RESET)\b|\bCALL\s+[A-Za-z0-9_.]+\s*\(|\bSET\s+[A-Za-z0-9_.]+\s*(=|TO\b)|\bLOAD\s+(['\"][^'\"]+['\"]|[A-Za-z0-9_]+(?:\s*;|\s*\)|\s*$))",
    re.I,
)
_DOLLAR_TAG_RE = re.compile(r"\$(?:[A-Za-z_\u0080-\U0010ffff][A-Za-z0-9_\u0080-\U0010ffff]*)?\$")
_EXTS = "parquet csv json jsonl ndjson xlsx db ddb sqlite duckdb txt tsv arrow feather ipc orc avro"
_BAD_EXT = tuple(f".{x}" for x in re.findall(r"\w+", _EXTS))
_COMP_EXT_RE = re.compile(r"\.(?:b?gz|zst)$")
_EXPLAIN_KW_RE = re.compile(r"EXPLAIN(?![A-Za-z0-9_])", re.IGNORECASE)
_ANALYZE_KW_RE = re.compile(r"ANALYZE(?![A-Za-z0-9_])", re.IGNORECASE)
_EXPLAIN_OPT_ANALYZE_RE = re.compile(r"\bANALYZE\b(?!\s*(?:FALSE|0)\b)", re.IGNORECASE)
_BAD_EXPLODE_TOKENS = ("\x00", "\r", "\n", ";", "--", "/*", "*/")
_BAD_EXPLODE_EXPR_CHARS = frozenset("()[],'=")


class ReadOnlySQLViolationError(ValueError):
    pass


def _skip_line_comment(sql: str, pos: int) -> int:
    pos += 2
    while pos < len(sql) and sql[pos] not in "\r\n":
        pos += 1
    return pos


def _skip_block_comment(sql: str, pos: int) -> int:
    pos, depth = pos + 2, 1
    while pos < len(sql) and depth:
        if sql.startswith("/*", pos):
            depth += 1
            pos += 2
        elif sql.startswith("*/", pos):
            depth -= 1
            pos += 2
        else:
            pos += 1
    return pos if not depth else -1


def _skip_sql_trivia(sql: str, pos: int) -> int:
    while pos < len(sql):
        if sql[pos].isspace():
            pos += 1
        elif sql.startswith("--", pos):
            pos = _skip_line_comment(sql, pos)
        elif sql.startswith("/*", pos):
            end = _skip_block_comment(sql, pos)
            if end < 0:
                return len(sql)
            pos = end
        else:
            break
    return pos


def _step_explain_paren(sql: str, i: int, depth: int) -> tuple[int, int]:
    nxt = _skip_sql_trivia(sql, i)
    if nxt > i:
        return nxt, depth
    if quoted := _mask_sql_quote(sql, i):
        return quoted[1], depth
    ch = sql[i]
    return i + 1, depth + (1 if ch == "(" else (-1 if ch == ")" else 0))


def _scan_explain_parens(sql: str, pos: int) -> tuple[int, bool] | None:
    i, depth, start = pos + 1, 1, pos + 1
    while i < len(sql) and depth:
        i, depth = _step_explain_paren(sql, i, depth)
    if depth:
        return None
    opts_masked, _ = _mask_sql(sql[start : i - 1])
    after = _skip_sql_trivia(sql, i)
    return (after, bool(_EXPLAIN_OPT_ANALYZE_RE.search(opts_masked))) if after < len(sql) else None


def _parse_explain_header(sql: str) -> tuple[int, bool] | None:
    pos = _skip_sql_trivia(sql, 0)
    if not _EXPLAIN_KW_RE.match(sql, pos):
        return None
    after_ex = pos + 7
    pos = _skip_sql_trivia(sql, after_ex)
    if pos < len(sql) and sql[pos] == "(":
        return _scan_explain_parens(sql, pos)
    if pos == after_ex:
        return None
    if _ANALYZE_KW_RE.match(sql, pos):
        nxt = _skip_sql_trivia(sql, pos + 7)
        return (nxt, True) if nxt > pos + 7 and nxt < len(sql) else None
    return (pos, False) if pos < len(sql) else None


def explain_prefix(sql: str) -> int | None:
    parsed = _parse_explain_header(sql)
    return parsed[0] if parsed is not None else None


def is_explain_analyze(sql: str) -> bool:
    parsed = _parse_explain_header(sql)
    return bool(parsed and parsed[1])


def _scan_quoted(sql: str, pos: int, quote: str, *, escape_backslash: bool = False) -> int:
    pos += 1
    while pos < len(sql):
        ch = sql[pos]
        if escape_backslash and ch == "\\":
            pos += 2
        elif ch == quote:
            if pos + 1 < len(sql) and sql[pos + 1] == quote:
                pos += 2
            else:
                return pos + 1
        else:
            pos += 1
    raise ReadOnlySQLViolationError("Invalid SQL syntax")


def _scan_dollar_quote(sql: str, pos: int) -> int | None:
    if not (m := _DOLLAR_TAG_RE.match(sql, pos)):
        return None
    delim = m.group(0)
    close = sql.find(delim, m.end())
    if close == -1:
        raise ReadOnlySQLViolationError("Invalid SQL syntax")
    return close + len(delim)


def _is_escape_str_start(sql: str, pos: int) -> bool:
    return (
        pos + 1 < len(sql)
        and sql[pos] in "eE"
        and sql[pos + 1] == "'"
        and (pos == 0 or not (sql[pos - 1].isalnum() or sql[pos - 1] == "_"))
    )


def _mask_sql_quote(sql: str, pos: int) -> tuple[str, int] | None:
    ch = sql[pos]
    if ch == "'":
        return "''", _scan_quoted(sql, pos, "'")
    if ch == '"':
        return '""', _scan_quoted(sql, pos, '"')
    if _is_escape_str_start(sql, pos):
        return "''", _scan_quoted(sql, pos + 1, "'", escape_backslash=True)
    if ch == "$" and (nxt := _scan_dollar_quote(sql, pos)) is not None:
        return "''", nxt
    return None


def _mask_sql(sql: str) -> tuple[str, bool]:
    if "\x00" in sql:
        raise ReadOnlySQLViolationError("Invalid SQL syntax")
    out: list[str] = []
    pos, eof_comment = 0, False
    while pos < len(sql):
        if quoted := _mask_sql_quote(sql, pos):
            tok, pos = quoted
            out.append(tok)
        elif sql.startswith("--", pos):
            pos = _skip_line_comment(sql, pos)
            eof_comment = pos == len(sql)
            out.append(" ")
        elif sql.startswith("/*", pos):
            end = _skip_block_comment(sql, pos)
            if end < 0:
                raise ReadOnlySQLViolationError("Invalid SQL syntax")
            pos = end
            out.append(" ")
        else:
            out.append(sql[pos])
            pos += 1
    return "".join(out), eof_comment


def _is_prohibited_func_name(name: str) -> bool:
    low = name.strip().lower()
    return low in _FF or low.startswith(_PROHIBITED_FUNC_PREFIXES)


def _check_ast_node(n: Any) -> None:
    if isinstance(n, _BAD_AST):
        raise ReadOnlySQLViolationError("Modifying AST node prohibited")
    if isinstance(n, exp.Table):
        tn, qt = (n.name or "").strip().lower(), bool(getattr(n.this, "quoted", False))
        parts = [p.name.strip().lower() for p in n.parts if p.name]
        bad_p = any("/" in p or "\\" in p or ".." in p or p.endswith(_BAD_EXT) for p in parts)
        full = ".".join(parts)
        bad_full = len(parts) > 1 and (full.endswith(_BAD_EXT) or _COMP_EXT_RE.sub("", full).endswith(_BAD_EXT))
        bad_t = isinstance(n.this, exp.Literal) or (not qt and tn == "table") or (qt and "." in tn) or bad_p or bad_full
        if bad_t or tn.endswith(_BAD_EXT) or _is_prohibited_func_name(tn):
            raise ReadOnlySQLViolationError("Replacement scans are prohibited")
    elif (
        (isinstance(n, exp.CTE) and not isinstance(n.this, (exp.Query, exp.Values)))
        or (
            isinstance(n, exp.Column)
            and not getattr(n, "table", None)
            and not getattr(n.this, "quoted", False)
            and (n.name or "").strip().lower() in ("table", "current_schema")
        )
        or (isinstance(n, (exp.Summarize, exp.Describe)) and not isinstance(n.this, (exp.Table, exp.Query, exp.Values)))
    ):
        raise ReadOnlySQLViolationError("Replacement scans are prohibited")
    elif isinstance(n, (exp.Anonymous, exp.Func)):
        fn = n.name if isinstance(n, exp.Anonymous) else (getattr(n, "sql_name", str)() or n.key)
        if _is_prohibited_func_name(str(fn)):
            raise ReadOnlySQLViolationError("File-reading functions are prohibited")


def validate_read_only_sql(sql: str) -> exp.Expression:
    raw_sql: object = sql
    if not isinstance(raw_sql, str) or not (s := raw_sql.strip().rstrip(";").strip()):
        raise ReadOnlySQLViolationError("SQL query cannot be empty")
    cl, _ = _mask_sql(s)
    if ";" in cl or _CMD_RE.search(cl) or PROHIBITED_FILE_FUNC_PATTERN.search(cl):
        raise ReadOnlySQLViolationError("Prohibited SQL command or file function")
    ex_end = explain_prefix(s)
    if not (pt := s[ex_end:].strip() if ex_end is not None else s):
        raise ReadOnlySQLViolationError("SQL query cannot be empty")
    try:
        stmts = sqlglot.parse(pt, read="duckdb")
    except Exception as exc:
        raise ReadOnlySQLViolationError("Invalid SQL syntax") from exc
    if len(stmts) != 1 or not isinstance(st := stmts[0], _ROOTS):
        raise ReadOnlySQLViolationError("Only single read-only SQL statements are allowed")
    for n in st.walk():
        _check_ast_node(n)
    return st


def validate_where_clause(where_clause: str) -> None:
    raw_wc: object = where_clause
    c = raw_wc.strip() if isinstance(raw_wc, str) else ""
    if not c:
        raise ReadOnlySQLViolationError("Invalid WHERE clause")
    cl, eof_comment = _mask_sql(c)
    if ";" in cl or eof_comment:
        raise ReadOnlySQLViolationError("Invalid WHERE clause")
    st = validate_read_only_sql(f"SELECT 1 WHERE {c}")
    if not isinstance(st, exp.Select) or ({k for k, v in st.args.items() if v} - {"expressions", "where"}):
        raise ReadOnlySQLViolationError("Invalid WHERE clause")


def register_sql_macros(con: Any) -> None:
    m1 = "CASE WHEN v IS NULL THEN NULL WHEN TRIM(v)='' THEN '' ELSE array_to_string(list_sort("
    m1 += "str_split(REGEXP_REPLACE(TRIM(v),'\\s+',' ','g'),' ')),' ') END"
    m2 = "CASE WHEN v IS NULL THEN NULL WHEN v='' THEN '' ELSE array_to_string(list_transform("
    m2 += "str_split(LOWER(v),' '),x->upper(substr(x,1,1))||substr(x,2)),' ') END"
    m3 = (
        "CASE WHEN v IS NULL THEN NULL "
        "WHEN TRIM(CAST(v AS VARCHAR))='' THEN CAST([] AS VARCHAR[]) "
        "ELSE list_transform("
        "[list_filter(list_transform(str_split(REGEXP_REPLACE(TRIM(CAST(v AS VARCHAR)),'\\s+',' ','g'),' '),"
        "w->double_metaphone(w)),dm->len(dm)>0)],"
        "codes->CASE WHEN len(codes)=0 THEN CAST([] AS VARCHAR[]) "
        "ELSE list_transform([[array_to_string(list_transform(codes,c->c[1]),' '),"
        "array_to_string(list_transform(codes,c->COALESCE(c[2],c[1])),' ')]],"
        "pa->CASE WHEN pa[1]=pa[2] THEN [pa[1]] ELSE [pa[1],pa[2]] END)[1] END"
        ")[1] END"
    )
    mc = "CREATE OR REPLACE MACRO"
    con.execute(f"{mc} token_sort(v) AS ({m1}); {mc} initcap(v) AS ({m2}); {mc} fuse_double_metaphone(v) AS ({m3});")


def split_top_level_or_rules(sql: str, dialect: Any = "duckdb", known_columns: Any = None) -> Any:
    del known_columns
    raw_sql: object = sql
    if not isinstance(raw_sql, str) or not (s := raw_sql.strip()):
        return []
    d, br = dialect or "duckdb", list[Any]()
    try:
        stk: list[Any] = [sqlglot.parse_one(s.rstrip(";"), read=d)]
    except Exception:
        return [s]
    while stk:
        if isinstance(n := stk.pop(), exp.Paren):
            stk.append(n.this)
        elif isinstance(n, exp.Or):
            stk.extend((n.right, n.left))
        elif n:
            br.append(n)
    return [b.sql(dialect=d) for b in br] if len(br) > 1 else [s]


def _is_bare_duckdb_ident(col: str) -> bool:
    if not SAFE_IDENTIFIER_REGEX.fullmatch(col):
        return False
    try:
        parsed = sqlglot.parse_one(f"SELECT unnest({col}) AS {col} FROM _t", read="duckdb")  # noqa: S608
    except Exception:
        return False
    return isinstance(parsed, exp.Select) and len(parsed.expressions) == 1


def _validate_explode_col(item: Any) -> str:
    if not isinstance(item, str) or not (s := item.strip()):
        raise ValueError("arrays_to_explode entries must be non-empty strings")
    if any(tok in s for tok in _BAD_EXPLODE_TOKENS) or PROHIBITED_FILE_FUNC_PATTERN.search(s):
        raise ValueError(f"Prohibited or multi-statement token in arrays_to_explode: {item!r}")
    is_quoted = len(s) >= 2 and s[0] == '"' and s[-1] == '"'
    if not is_quoted and any(ch in _BAD_EXPLODE_EXPR_CHARS for ch in s):
        raise ValueError(f"Invalid SQL expression characters in arrays_to_explode: {item!r}")
    if not (col := unquote_identifier(s)):
        raise ValueError("arrays_to_explode entries must not be empty")
    return col if _is_bare_duckdb_ident(col) else escape_identifier(col)


def validate_arrays_to_explode(raw: Any) -> list[str] | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)):
        raise ValueError("arrays_to_explode must be a list of column names")
    return list(dict.fromkeys(_validate_explode_col(item) for item in raw))


def normalize_lr_suffix_ast(ast: Any, known: set[str] | None = None, *, dialect: str = "duckdb") -> Any:
    """Rewrite unqualified *_l / *_r columns to l.<col> / r.<col>, guarding empty bases and known literal columns."""

    def _fix_col(n: Any) -> Any:
        if not isinstance(n, exp.Column) or n.table or not n.name.lower().endswith(("_l", "_r")):
            return n
        base = n.name[:-2]
        if len(n.name) <= 2 or not base.strip() or (known and n.name.lower() in known):
            return n
        return exp.Column(this=exp.to_identifier(base), table=exp.to_identifier(n.name.lower()[-1]))

    with suppress(Exception):
        parsed = sqlglot.parse_one(ast, read=dialect) if isinstance(ast, str) else ast
        return parsed.transform(_fix_col)
    return None


def match_weight_to_probability(match_weight: float, *, clamp: float = 500.0) -> float:
    """Convert a Splink log2 match weight to posterior probability with overflow clamping."""
    val = float(match_weight)
    if not math.isfinite(val):
        return 0.0
    return 1.0 / (1.0 + math.pow(2.0, -max(-clamp, min(clamp, val))))


def match_probability_sql(source_expr: str, cols: Mapping[str, str] | Sequence[str]) -> str | None:
    """Build a canonical DuckDB query projecting ``match_probability`` from a scored relation or parquet scan."""
    col_map = (
        {str(k).lower(): str(v) for k, v in cols.items()} if isinstance(cols, Mapping) else {c.lower(): c for c in cols}
    )
    if "match_probability" in col_map:
        q_mp = escape_identifier(col_map["match_probability"])
        return f"SELECT CAST({q_mp} AS DOUBLE) AS match_probability FROM {source_expr}"  # noqa: S608
    if "match_weight" in col_map:
        q_mw = escape_identifier(col_map["match_weight"])
        return f"SELECT 1.0 / (1.0 + pow(2.0, -CAST({q_mw} AS DOUBLE))) AS match_probability FROM {source_expr}"  # noqa: S608
    return None


def build_source_view_select_sql(
    parquet_path: Path | str, existing_cols: Sequence[str], col_map: Mapping[str, str] | None = None
) -> str:
    """Build canonical source-view SELECT SQL ensuring deterministic ``__row`` hydration."""
    pq_ref = sql_str(Path(parquet_path).resolve())
    cols = list(existing_cols)
    if not cols:
        return f"SELECT row_number() OVER () AS __row, * FROM read_parquet({pq_ref})"  # noqa: S608
    other_cols = [c for c in cols if c != "__row"]
    cols_sql = ", ".join(format_mapped_select_cols(other_cols, col_map))
    if "__row" in cols:
        proj = f'"__row", {cols_sql}' if cols_sql else '"__row"'
        return f"SELECT {proj} FROM read_parquet({pq_ref})"  # noqa: S608
    if any(c.lower() == "file_row_number" for c in cols):
        # shortcut: uningested raw Parquets with a user file_row_number column lack persisted __row, re-ingest via IngestPipeline to persist __row.
        ord_sql = f"ORDER BY {', '.join(escape_identifier(c) for c in other_cols)}"
        return f"SELECT row_number() OVER ({ord_sql}) AS __row, {cols_sql} FROM read_parquet({pq_ref})"  # noqa: S608
    return f"SELECT file_row_number + 1 AS __row, {cols_sql} FROM read_parquet({pq_ref}, file_row_number=true)"  # noqa: S608
