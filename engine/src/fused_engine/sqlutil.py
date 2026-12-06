import hashlib
import json
import os
import random
import re
import sys
import uuid
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

import sqlglot
import tenacity
from sqlglot import exp

SAFE_IDENTIFIER_REGEX = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
TRUTH_COL_CANDIDATES: tuple[str, ...] = ("__fuse_truth_cluster", "cluster", "ground_truth", "rec_id", "__raw_rec_id")
_PQ_OPTS = "(FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 122880)"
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
_EXS = "__ sqlite_ _ profile_ clusters scored pairs tf_ edges_ blocking_ review_ round_ pool labels"
_EXCL = tuple(re.findall(r"\S+", _EXS))
_SRC_PFX_RE = re.compile(r"^(?:norm_)?(?:src_)?", re.IGNORECASE)
_LINK_TYPE_MAP: dict[str, str] = {
    "dedupe": "dedupe_only",
    "dedupe_only": "dedupe_only",
    "link": "link_only",
    "link_only": "link_only",
    "link_and_dedupe": "link_and_dedupe",
    "link_dedupe": "link_and_dedupe",
}
_EXPLAIN_KW_RE = re.compile(r"EXPLAIN(?![A-Za-z0-9_])", re.IGNORECASE)
_ANALYZE_KW_RE = re.compile(r"ANALYZE(?![A-Za-z0-9_])", re.IGNORECASE)
_EXPLAIN_OPT_ANALYZE_RE = re.compile(r"\bANALYZE\b(?!\s*(?:FALSE|0)\b)", re.IGNORECASE)
_WIN_DRIVE_PREFIXES: tuple[str, ...] = tuple(f"{c}:\\" for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")


def is_unc_or_device_path(raw: Path | str) -> bool:
    s = str(raw).strip()
    if len(s) >= 2 and s[0] in ("\\", "/") and s[1] in ("\\", "/"):
        return True
    return len(s) >= 4 and s[0] in ("\\", "/") and s[1:3] == "??" and s[3] in ("\\", "/")


def resolve_local_abs_path(raw: Path | str, *, subject: str = "Path") -> Path:
    if is_unc_or_device_path(raw):
        raise ValueError(f"{subject} must reside on a local drive root.")
    resolved_abs = os.path.normpath(os.path.realpath(raw))
    if is_unc_or_device_path(resolved_abs):
        raise ValueError(f"{subject} must reside on a local drive root.")
    if os.name == "nt":
        if not resolved_abs.startswith(_WIN_DRIVE_PREFIXES):
            raise ValueError(f"{subject} must reside on a local drive root.")
    elif not resolved_abs.startswith(os.sep):
        raise ValueError(f"{subject} must reside under the local filesystem root.")
    return Path(resolved_abs)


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


def resolve_resources_dir() -> Path:
    if env_dir := os.environ.get("FUSE_RESOURCES_DIR"):
        return Path(env_dir)
    here = Path(__file__).resolve()
    for p in here.parents:
        if (cand := p / "resources").is_dir():
            return cand
    if sys.executable and (ec := Path(sys.executable).resolve().parent / "resources").is_dir():
        return ec
    base = here.parents[min(3, len(here.parents) - 1)] if here.parents else here.parent
    return base / "resources"


@tenacity.retry(
    retry=tenacity.retry_if_exception_type((PermissionError, OSError)),
    stop=tenacity.stop_after_attempt(5),
    wait=tenacity.wait_exponential(multiplier=0.05, min=0.05, max=0.5),
    reraise=True,
)
def replace_atomic(src: Path | str, dst: Path | str) -> None:
    dst_p = Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    Path(src).replace(dst_p)


def copy_parquet_atomic(con: Any, select_sql: str, dest: Path | str) -> int:
    dst = Path(dest).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f"{dst.stem}.tmp_{uuid.uuid4().hex[:8]}.parquet"
    try:
        con.execute(f"COPY ({select_sql}) TO {sql_str(tmp)} {_PQ_OPTS}")
        replace_atomic(tmp, dst)
        try:
            pq = __import__("pyarrow.parquet", fromlist=["read_metadata"])
            return int(pq.read_metadata(dst).num_rows)
        except Exception:
            row = con.execute(f"SELECT COUNT(*) FROM read_parquet({sql_str(dst)})").fetchone()  # noqa: S608
            return int(row[0]) if row and row[0] is not None else 0
    finally:
        with suppress(OSError):
            tmp.unlink(missing_ok=True)


def unquote_identifier(name: str) -> str:
    raw: object = name
    s = raw.strip() if isinstance(raw, str) else ""
    q = len(s) >= 2 and ((s[0] == s[-1] and s[0] in '"`') or (s[0] == "[" and s[-1] == "]"))
    return s[1:-1].replace(s[0] * 2, s[0]) if q else s


def canonical_source_name(name: Any, *, lower: bool = False) -> str:
    raw = name if isinstance(name, str) else str(name or "")
    s = _SRC_PFX_RE.sub("", unquote_identifier(raw).strip())
    return s.lower() if lower else s


def _canon_src_case_sql(base: str, source_canon_map: Mapping[str, str], *, lower: bool) -> str:
    lhs = base if lower else f"LOWER({base})"
    cases = " ".join(
        f"WHEN {lhs} = {sql_str(k.lower())} THEN {sql_str(v.lower() if lower else v)}"
        for k, v in source_canon_map.items()
    )
    return f"CASE {cases} ELSE {base} END"


def canon_src_sql(
    expr: str,
    source_canon_map: Mapping[str, str] | None = None,
    *,
    lower: bool = True,
    default_empty: str | None = "default",
) -> str:
    if not source_canon_map and lower and default_empty == "default" and expr.strip() == "'default'":
        return "'default'"
    val = (
        f"TRIM(COALESCE(CAST({expr} AS VARCHAR), ''))"
        if default_empty is not None
        else f"TRIM(CAST({expr} AS VARCHAR))"
    )
    norm = f"LOWER({val})" if lower else val
    stripped = f"regexp_replace({norm}, '^(?:norm_|src_|input_)+', '', 'i')"
    base = f"COALESCE(NULLIF({stripped}, ''), {sql_str(default_empty)})" if default_empty is not None else stripped
    return _canon_src_case_sql(base, source_canon_map, lower=lower) if source_canon_map else base


def qualify_uid_sql(col_expr: str, src_expr: str) -> str:
    u_str = f"CAST({col_expr} AS VARCHAR)"
    c_src = canon_src_sql(src_expr)
    pfx = f"split_part({u_str}, ':', 1)"
    rest = f"substr({u_str}, strpos({u_str}, ':') + 1)"
    c_pfx = canon_src_sql(pfx)
    return f"CASE WHEN {src_expr} IS NULL OR TRIM(CAST({src_expr} AS VARCHAR)) = '' THEN {u_str} WHEN strpos({u_str}, ':') > 0 AND TRIM({pfx}) != '' AND {c_pfx} = {c_src} THEN ({c_src} || ':' || {rest}) ELSE ({c_src} || ':' || {u_str}) END"


def escape_identifier(name: str) -> str:
    if not isinstance(name, str):
        raise TypeError(f"Identifier must be a string, got {type(name).__name__}")
    if "\x00" in name or not (u := unquote_identifier(name.strip())):
        raise ValueError("Invalid SQL identifier")
    return exp.to_identifier(u).sql(dialect="duckdb", identify=True)


def sql_str(val: str | Path | None) -> str:
    s = "" if val is None else (val.as_posix() if isinstance(val, Path) else str(val))
    if "\x00" in s:
        raise ValueError("SQL string literal cannot contain NUL bytes")
    return "NULL" if val is None else "'" + s.replace("'", "''") + "'"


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


def is_valid_parquet(f: Path | str) -> bool:
    n, bad = Path(f).name, (".tmp.parquet", ".part.parquet")
    return n.endswith(".parquet") and ".tmp_" not in n and not n.endswith(bad)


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
    col_names = describe_cols(con, table, is_table=is_table)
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


def canonical_link_type(mode: Any, default: str = "dedupe_only") -> str:
    m = str(mode or "").strip().lower() or default
    return _LINK_TYPE_MAP.get(m, m)


def normalize_link_mode(mode: Any, default: str = "dedupe_only") -> str:
    m = str(mode or "").strip().lower() or default
    return "link_and_dedupe" if m == "link_dedupe" else m


def resolve_link_type(cfg: Any, num_tables: int) -> str:
    m = canonical_link_type((cfg if isinstance(cfg, Mapping) else {}).get("link_mode"))
    return "dedupe_only" if num_tables < 2 or m == "dedupe_only" else m


def reconcile_link_type(settings_or_lt: Any, cfg: Mapping[str, Any], num_tables: int) -> str:
    stored_lt = settings_or_lt.get("link_type") if isinstance(settings_or_lt, Mapping) else settings_or_lt
    if num_tables >= 2 and canonical_link_type(stored_lt) == "dedupe_only":
        return resolve_link_type(cfg, num_tables)
    return resolve_link_type({"link_mode": stored_lt or cfg.get("link_mode", "dedupe_only")}, num_tables)


def _resolve_primary_mapping(
    m0: dict[Any, Any], rs: set[str], others: list[dict[Any, Any]], shared_targets: set[str], other_cols: set[str]
) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in m0.items():
        if k is None or v is None:
            continue
        ks = str(k)
        vs = str(v)
        if ks != vs and ks in rs and (not others or vs in shared_targets or (other_cols and vs not in other_cols)):
            out[ks] = vs
    return out


def _resolve_secondary_mapping(
    m0: dict[Any, Any], s1: dict[Any, Any], rs: set[str], shared_targets: set[str]
) -> dict[str, str]:
    out: dict[str, str] = {}
    for mp, inv in ((m0, True), (s1.get("mapping"), False)):
        if not isinstance(mp, dict):
            continue
        for k, v in mp.items():
            if k is None or v is None:
                continue
            ks = str(k)
            vs = str(v)
            if not ks or not vs or ks == vs:
                continue
            if (inv and vs in rs and vs not in shared_targets) or (not inv and vs in rs and ks not in rs):
                out[vs] = ks
            elif not inv and ks in rs:
                out[ks] = vs
    return out


def resolve_source_column_mapping(sources: Any, source_name: str, raw_cols: Any) -> dict[str, str]:
    if not isinstance(sources, list) or not sources or not source_name:
        return {}
    cn = canonical_source_name(source_name)
    rs = set(raw_cols or ())
    p0 = sources[0] if isinstance(sources[0], dict) else {}
    mp0 = p0.get("mapping")
    m0: dict[Any, Any] = mp0 if isinstance(mp0, dict) else {}
    others = [s for s in sources[1:] if isinstance(s, dict)]
    shared_targets = {
        str(v) for s in others if isinstance(mp := s.get("mapping"), dict) for v in mp.values() if v is not None
    }
    other_cols = {str(c) for s in others for c in (s.get("columns") or ()) if c is not None}
    if str(p0.get("name", "")) == cn:
        return _resolve_primary_mapping(m0, rs, others, shared_targets, other_cols)
    s1 = next((s for s in others if str(s.get("name", "")) == cn), {})
    return _resolve_secondary_mapping(m0, s1, rs, shared_targets)


def format_mapped_select_cols(cols: list[str], column_mapping: Any = None) -> list[str]:
    mp = {str(k): str(v) for k, v in (column_mapping or {}).items() if k is not None and v}
    vc = [c for c in cols if c and isinstance(c, str)]
    mt, used, out = {v for k, v in mp.items() if k != v and k in vc}, set[str](), list[str]()
    for c in vc:
        if (c in mp or c not in mt) and (t := mp.get(c) or c) not in used:
            used.add(t)
            qc = escape_identifier(c)
            out.append(f"{qc} AS {escape_identifier(t)}" if t != c else qc)
    return out


def register_sql_macros(con: Any) -> None:
    m1 = "CASE WHEN v IS NULL THEN NULL WHEN TRIM(v)='' THEN '' ELSE array_to_string(list_sort("
    m1 += "str_split(REGEXP_REPLACE(TRIM(v),'\\s+',' ','g'),' ')),' ') END"
    m2 = "CASE WHEN v IS NULL THEN NULL WHEN v='' THEN '' ELSE array_to_string(list_transform("
    m2 += "str_split(LOWER(v),' '),x->upper(substr(x,1,1))||substr(x,2)),' ') END"
    mc = "CREATE OR REPLACE MACRO"
    con.execute(f"{mc} token_sort(v) AS ({m1}); {mc} initcap(v) AS ({m2});")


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


_PAIR_META_PFXS = ("tf_", "gamma_", "bf_", "mw_")
_PAIR_SKIP_BASES = ("source_dataset", "join_key")


def resolve_pair_id_col(
    cols: Sequence[str], side: str, *, preferred_uid: str | None = None, default: str | None = None
) -> str | None:
    lmap = {c.lower(): c for c in cols}
    sl = side.lower()
    other, sfx = ("r" if sl == "l" else "l"), f"_{sl}"
    cands: list[str] = [f"{preferred_uid.lower()}{sfx}"] if preferred_uid else []
    cands.extend((f"unique_id{sfx}", f"id{sfx}", f"uid{sfx}"))
    for k in cands:
        if k in lmap:
            return lmap[k]
    paired = [
        (cl, b, orig)
        for cl, orig in lmap.items()
        if cl.endswith(sfx)
        and (b := cl[:-2])
        and b not in _PAIR_SKIP_BASES
        and f"{b}_{other}" in lmap
        and not cl.startswith(_PAIR_META_PFXS)
    ]
    if hit := next((orig for _, b, orig in paired if b.endswith("_id")), None):
        return hit
    for b in ("pk", "key"):
        if (k := f"{b}{sfx}") in lmap and f"{b}_{other}" in lmap:
            return lmap[k]
    if (jk := f"join_key{sfx}") in lmap:
        return lmap[jk]
    return paired[0][2] if paired else default


def _match_table_col(name: Any, col_set: set[str], cm: dict[str, str]) -> str | None:
    if isinstance(name, str) and (s := name.strip()):
        return s if s in col_set else cm.get(s.lower())
    return None


def _resolve_cfg_unique_id(
    cfg: Mapping[str, Any], target_name: str, col_set: set[str], cm: dict[str, str]
) -> str | None:
    target_canon = canonical_source_name(target_name)
    srcs = [s for s in (cfg.get("sources") or ()) if isinstance(s, Mapping)]
    matched_no_uid, src_uids = False, list[str]()
    for s in srcs:
        uid = u.strip() if isinstance(u := s.get("unique_id_col"), str) and u.strip() else ""
        src_uids.append(uid)
        cands = [canonical_source_name(v) for k in ("name", "alias") if isinstance(v := s.get(k), str) and v.strip()]
        if target_canon in cands:
            if uid and (hit := _match_table_col(uid, col_set, cm)):
                return hit
            if not uid:
                matched_no_uid = True
    if (
        not matched_no_uid
        and srcs
        and all(src_uids)
        and len(set(src_uids)) == 1
        and (hit := _match_table_col(src_uids[0], col_set, cm))
    ):
        return hit
    return _match_table_col(cfg.get("unique_id_column_name"), col_set, cm)


def resolve_unique_id_col(
    con: Any, table_name: str, cfg: Mapping[str, Any] | None = None, *, source_name: str | None = None
) -> str:
    with suppress(Exception):
        if table_name and (rows := describe_cols(con, table_name)):
            col_set, cm = set(rows), {c.lower(): c for c in rows}
            if isinstance(cfg, Mapping) and (
                hit := _resolve_cfg_unique_id(cfg, source_name or table_name, col_set, cm)
            ):
                return hit
            return cm.get("unique_id") or cm.get("id") or rows[0]
    if isinstance(cfg, Mapping) and isinstance(top_uid := cfg.get("unique_id_column_name"), str) and top_uid.strip():
        return top_uid.strip()
    return "unique_id"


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


def _fmt_interval(v: Any) -> str | None:
    if v is None:
        return None
    m, d, ns = (
        (v, 0, 0)
        if isinstance(v, int)
        else ((0, int(v[0]), int(v[1]) * 1_000_000) if len(v) == 2 else (int(v[0]), int(v[1]), int(v[2])))
    )
    y, mo, ms = abs(m) // 12, abs(m) % 12, "-" if m < 0 else ""
    pts = [
        *(f"{ms}{x} {u}{'s' * (x != 1)}" for x, u in ((y, "year"), (mo, "month")) if x),
        *([f"{d} day{'s' * (abs(d) != 1)}"] if d else []),
    ]
    if ns or not pts:
        hr, rem = divmod(abs(ns), 3_600_000_000_000)
        mn, rem = divmod(rem, 60_000_000_000)
        sc, sub = divmod(rem, 1_000_000_000)
        pts.append(f"{'-' * (ns < 0)}{hr:02d}:{mn:02d}:{sc:02d}{f'.{sub:09d}'.rstrip('0') if sub else ''}")
    return " ".join(pts)


def fetch_arrow_page(cur: Any, query: str, params: Any = None) -> tuple[list[str], Any]:
    raw_q: object = query
    if not isinstance(raw_q, str) or not raw_q.strip():
        raise ValueError("Query cannot be empty")
    res = cur.execute(query, params) if params is not None else cur.execute(query)
    fns = (getattr(res, a, None) for a in ("to_arrow_table", "fetch_arrow_table"))
    if fn := next((f for f in fns if callable(f)), None):
        pa, tbl = __import__("pyarrow"), fn()
        for i, fld in enumerate(tbl.schema):
            if pa.types.is_decimal(fld.type):
                if fld.type.scale == 0:
                    try:
                        col = tbl.column(i).cast(pa.int64())
                    except Exception:
                        col = tbl.column(i).cast(pa.string())
                    tbl = tbl.set_column(i, fld.name, col)
                else:
                    with suppress(Exception):
                        tbl = tbl.set_column(i, fld.name, tbl.column(i).cast(pa.float64()))
            elif pa.types.is_interval(fld.type):
                tbl = tbl.set_column(
                    i, fld.name, pa.array(list(map(_fmt_interval, tbl.column(i).to_pylist())), type=pa.string())
                )
        return list(tbl.column_names), list(tbl.to_pylist())
    cols = [str(d[0]) for d in (cur.description or ())]
    return cols, [dict(zip(cols, r, strict=False)) for r in res.fetchall()]


def resolve_project_seed(cfg: Any = None, override_seed: Any = None, **kw: Any) -> int:
    raw = override_seed if override_seed is not None else (cfg or {}).get("seed", 42)
    out = [42, 0]
    for i, val in enumerate((raw, kw.get("step_offset", 0))):
        if val is not None and not isinstance(val, bool):
            with suppress(TypeError, ValueError, OverflowError):
                out[i] = abs(int(val))
    return min(2_147_483_647, out[0] + out[1])


def apply_deterministic_seed(con: Any, seed: int = 42) -> int:
    # shortcut: setseed() only seeds single-threaded DuckDB random(), use REPEATABLE (seed) or hash(col, seed) for parallel scans.
    eff = resolve_project_seed(override_seed=seed)
    random.seed(eff)
    with suppress(Exception):
        con.execute("SELECT setseed(?)", [(eff & 0x7FFFFFFF) / float(0x7FFFFFFF)])
    return eff


def build_uk_rap_provenance(cfg: Any = None, *, seed: int | None = None) -> dict[str, Any]:
    import importlib.metadata

    import duckdb

    c = cfg or {}
    eff = resolve_project_seed(cfg, override_seed=seed)
    can = {k: v for k, v in c.items() if k not in ("active_model_version", "calibration")}
    h16 = hashlib.sha256(json.dumps(can | {"seed": eff}, sort_keys=True, default=str).encode())
    sv = importlib.metadata.version("splink")
    d = {"standard": "GUILD / UK-RAP-AQUA", "seed": eff, "duckdb_version": str(duckdb.__version__)}
    return d | {"settings_hash16": h16.hexdigest()[:16], "splink_version": sv}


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


_BAD_EXPLODE_TOKENS = ("\x00", "\r", "\n", ";", "--", "/*", "*/")
_BAD_EXPLODE_EXPR_CHARS = frozenset("()[],'=")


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


def preferred_uid_from_cfg(cfg: Mapping[str, Any]) -> str | None:
    top = str(cfg.get("unique_id_column_name") or "").strip()
    if top and top != "unique_id":
        return top
    uids = {
        str(s["unique_id_col"]).strip()
        for s in (cfg.get("sources") or ())
        if isinstance(s, dict) and s.get("unique_id_col") and str(s["unique_id_col"]).strip()
    }
    return (next(iter(uids)) if len(uids) == 1 else None) or (top or None)


def format_join_key_expr(
    uid_col: str | None,
    src_col: str | None,
    jk_col: str | None,
    side: str,
    *,
    multi_source: bool = False,
    quoted_alias: bool = True,
) -> str | None:
    jk = f"join_key_{side}"
    alias = escape_identifier(jk) if quoted_alias else jk
    if multi_source and src_col is not None and uid_col is not None and uid_col.lower() != jk:
        return f"concat(CAST({escape_identifier(src_col)} AS VARCHAR), '-__-', CAST({escape_identifier(uid_col)} AS VARCHAR)) AS {alias}"
    if uid_col is not None and uid_col.lower() != jk and (not multi_source or jk_col is None):
        return f"{escape_identifier(uid_col)} AS {alias}"
    return escape_identifier(jk_col) if jk_col is not None else None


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


def derive_table_sample_seed(seed: int, index: int) -> int:
    """Derive an independent deterministic 31-bit DuckDB sampling seed for each source table index."""
    base = int(seed)
    if index <= 0:
        return base
    digest = hashlib.blake2b(f"{base}:{index}".encode(), digest_size=4).digest()
    derived = int.from_bytes(digest, "little") & 0x7FFFFFFF
    return derived if derived != base else ((derived + 1) & 0x7FFFFFFF)
