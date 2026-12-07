"""Blocking rule AST validation, equi-join anchor checks, OR-splitting, and rule normalization."""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Mapping
from typing import Any, NamedTuple

import sqlglot
from sqlglot import exp as e

from fused_engine import sqlutil as su
from fused_engine.splink_layer.settings import _filter_branch_arrays, _infer_explode_arrays, _pos_single_afn

split_top_level_or_rules = su.split_top_level_or_rules
validate_arrays_to_explode = su.validate_arrays_to_explode
_BAD = (e.Drop, e.Create, e.Insert, e.Delete, e.Update, e.Alter, e.Command, e.Select)
_BOTH = {frozenset({"l"}), frozenset({"r"})}
_KEYS = ("rule_sql", "blocking_rule_sql", "blocking_rule", "sql_condition", "rule", "sql", "_engine_sql")
_ID_COL_NAMES = frozenset({"unique_id", "id", "uid", "__row", "rec_id", "record_id", "pk"})
_ID_COL_SUFFIXES = ("_id", "_uid", "_key", "_pk")


def _pkg_attr(name: str, default: Any) -> Any:
    return getattr(sys.modules.get("fused_engine.blocking"), name, default)


class ComparisonCountResult(NamedTuple):
    rule_id: str
    rule_sql: str
    pair_count: int
    cumulative_pair_count: int


class BlockSkewResult(NamedTuple):
    block_key: str
    block_size: int


def is_id_like_column(col_name: str) -> bool:
    low = col_name.lower()
    return low in _ID_COL_NAMES or low.endswith(_ID_COL_SUFFIXES)


def normalize_sql_ast(ast: Any, known: set[str] | None = None, *, dialect: str = "duckdb") -> Any:
    return su.normalize_lr_suffix_ast(ast, known, dialect=dialect)


def _sides(n: Any) -> frozenset[str]:
    return frozenset(t for c in n.find_all(e.Column) if (t := (c.table or "").lower()) in ("l", "r"))


def _is_list_intersect_fn(n: Any) -> bool:
    return isinstance(n, e.Func) and (
        n.name.lower() in ("array_intersect", "list_intersect") or n.sql_name().lower() == "array_intersect"
    )


def _has_bare_list_intersect(ast: Any) -> bool:
    for fn in ast.find_all(e.Func):
        if _is_list_intersect_fn(fn):
            cur, p = fn, fn.parent
            while isinstance(p, e.Paren):
                cur, p = p, p.parent
            if p is None or isinstance(p, (e.And, e.Or, e.Not, e.Xor)) or (isinstance(p, e.If) and p.this is cur):
                return True
    return False


def _fmt_side_expr(node: Any, qual: str | None = None) -> str:
    def _tr(c: Any) -> Any:
        if not isinstance(c, e.Column):
            return c
        return (
            e.Column(this=e.to_identifier(c.name, quoted=True), table=e.to_identifier(qual))
            if qual
            else e.column(c.name, quoted=True)
        )

    return str(node.copy().transform(_tr).sql("duckdb", identify=True))


def _leaf_equi_lr(n: Any, explode: set[str] | None = None) -> tuple[list[Any], list[Any]] | None:
    u = n.unnest() if hasattr(n, "unnest") else n
    if (
        isinstance(u, (e.EQ, e.NullSafeEQ))
        and {_sides(u.left), _sides(u.right)} == _BOTH
        and not u.left.find(e.EQ, e.NEQ, e.GT, e.GTE, e.LT, e.LTE, e.NullSafeEQ, e.Is, e.And, e.Or, e.Not)
        and not u.right.find(e.EQ, e.NEQ, e.GT, e.GTE, e.LT, e.LTE, e.NullSafeEQ, e.Is, e.And, e.Or, e.Not)
    ):
        le, re_ = (u.left, u.right) if _sides(u.left) == {"l"} else (u.right, u.left)
        return [le], [re_]
    if (
        (fn := _pos_single_afn(u)) is not None
        and not (fn is u and _is_list_intersect_fn(fn))
        and len(args := list(fn.iter_expressions())) == 2
        and {_sides(args[0]), _sides(args[1])} == _BOTH
        and (explode is None or any(x.name.lower() in explode for x in fn.find_all(e.Column) if _sides(x)))
    ):
        lc = [x for x in fn.find_all(e.Column) if "l" in _sides(x)]
        rc = [x for x in fn.find_all(e.Column) if "r" in _sides(x)]
        return lc, rc
    return None


def _equi_keys(b: Any, explode: set[str] | None = None) -> list[str]:
    n = b.unnest() if hasattr(b, "unnest") else b
    if isinstance(n, e.And):
        return list(dict.fromkeys(_equi_keys(n.left, explode) + _equi_keys(n.right, explode)))
    if isinstance(n, e.Or):
        lk, rk = _equi_keys(n.left, explode), _equi_keys(n.right, explode)
        return list(dict.fromkeys(lk + rk)) if (lk and rk) else []
    if isinstance(n, e.Not) or (lr := _leaf_equi_lr(n, explode)) is None:
        return []
    return list(dict.fromkeys(_fmt_side_expr(x) for x in lr[0]))


def validate_blocking_sql(sql_str: str, dialect: str = "duckdb", known_columns: Any = None) -> str:
    s, body = sql_str.strip(), sql_str.strip().rstrip(";")
    if not s or ";" in body or any(t in s for t in ("--", "/*", "*/")) or su.PROHIBITED_FILE_FUNC_PATTERN.search(s):
        raise ValueError("Invalid, multi-statement, or prohibited SQL in blocking rule")
    if dialect == "duckdb":
        su.validate_where_clause(body)
    try:
        stmts = [p for p in sqlglot.parse(body, read=dialect) if p is not None]
    except Exception as pe:
        raise ValueError(f"Invalid SQL syntax in blocking rule: {pe}") from pe
    if len(stmts) != 1 or stmts[0].find(e.AggFunc, e.Window, e.ByteString) or any(stmts[0].find(t) for t in _BAD):
        raise ValueError("DDL, DML, SELECT, aggregates, and window functions are forbidden in blocking rules")
    ast = su.normalize_lr_suffix_ast(
        stmts[0], {c.lower() for c in known_columns} if known_columns else None, dialect=dialect
    )
    if ast is None:
        raise ValueError("Invalid SQL in blocking rule")
    if not _equi_keys(ast):
        raise ValueError("BLOCKING_NO_EQUI_JOIN: Blocking rule requires an equi-join anchor")
    if _has_bare_list_intersect(ast):
        raise ValueError("array_intersect and list_intersect require an explicit length comparison")
    return str(ast.sql(dialect=dialect))


def is_rule_enabled(r: Any) -> bool:
    return (r.get("enabled") if isinstance(r, dict) else getattr(r, "enabled", True)) is not False


def extract_rule_sql(r: Any) -> str:
    if isinstance(r, str):
        return r
    for k in _KEYS:
        v = r.get(k) if isinstance(r, dict) else getattr(r, k, None)
        if isinstance(v, str) and v:
            return v
    if not isinstance(r, dict) and callable(get_rule := getattr(r, "get_blocking_rule", None)):
        with contextlib.suppress(Exception):
            if isinstance(v := getattr(get_rule("duckdb"), "blocking_rule_sql", None), str) and v:
                return v
    return "" if isinstance(r, dict) else str(r)


def _raw_rule_arrays(r: Any) -> list[str] | None:
    raw = r.get("arrays_to_explode") if isinstance(r, dict) else getattr(r, "arrays_to_explode", None)
    return validate_arrays_to_explode(raw)


def extract_rule_arrays(r: Any) -> list[str]:
    return _raw_rule_arrays(r) or []


def filter_branch_arrays(
    branch_sql: str, arrays_to_explode: list[str] | None, dialect: str = "duckdb"
) -> list[str] | None:
    if (validated := validate_arrays_to_explode(arrays_to_explode)) is None:
        return None
    return [
        str(c)
        for c in _filter_branch_arrays(
            su.normalize_lr_suffix_ast(branch_sql, dialect=dialect), branch_sql, dialect, validated
        )
    ]


def expand_blocking_rule(r: Any) -> list[Any]:
    if not is_rule_enabled(r) or not (sq := extract_rule_sql(r).strip()):
        return []
    arr = _raw_rule_arrays(r)
    kept = [b for b in split_top_level_or_rules(sq) if b]
    multi = len(kept) > 1
    out: list[Any] = []
    for b in kept:
        ast = su.normalize_lr_suffix_ast(b)
        b_arr = _filter_branch_arrays(ast, b, "duckdb", arr) if (multi and arr is not None) else arr
        if b_arr is None or (
            multi and bool(arr) and b_arr == [] and _infer_explode_arrays(ast if ast is not None else b) is None
        ):
            out.append(b)
        else:
            out.append({"blocking_rule": b, "arrays_to_explode": b_arr})
    return out


def filter_rules_for_tables(con: Any, tables: Any, rules: list[Any]) -> list[Any]:
    avail: set[str] = set()
    for t in tables:
        with contextlib.suppress(Exception):
            avail |= {c.lower() for c in su.describe_cols(con, t) if c}
    if not avail or not rules:
        return rules
    ok = [
        r
        for r in rules
        if not (a := su.normalize_lr_suffix_ast(extract_rule_sql(r), avail))
        or {c.name.lower() for c in a.find_all(e.Column) if len(_sides(c)) == 1} <= avail
    ]
    return ok or rules


def _tables(con: Any, tbls: Any) -> list[str]:
    ns = [tbls] if isinstance(tbls, str) else list(tbls.values() if isinstance(tbls, dict) else tbls)
    if not ns:
        raise ValueError("input_tables must not be empty")
    for t in ns:
        try:
            con.execute(f"SELECT 1 FROM {su.escape_identifier(t)} LIMIT 0")  # noqa: S608
        except Exception as err:
            raise ValueError(f"Table '{t}' does not exist: {err}") from err
    return ns


def _resolve_count_uid(con: Any, targets: list[str], lt: Any, raw_uid: Any, cfg_map: Mapping[str, Any] | None) -> str:
    uid_col = str(raw_uid) if raw_uid else su.resolve_unique_id_col(con, targets[0], cfg_map)
    if len(targets) <= 1 or su.normalize_link_mode(lt) in ("dedupe", "dedupe_only"):
        return uid_col
    t_cols = [{c.lower() for c in su.describe_cols(con, t)} for t in targets]
    if raw_uid:
        return uid_col if all(uid_col.lower() in cs for cs in t_cols) else "__fuse_uid"
    t_uids = [su.resolve_unique_id_col(con, t, cfg_map) for t in targets]
    src_uids = (
        [s.get("unique_id_col") for s in (cfg_map.get("sources") or ()) if isinstance(s, Mapping)] if cfg_map else []
    )
    top_uids = [cfg_map.get("unique_id_column_name")] if cfg_map else []
    cfg_uids = {u.strip().lower() for u in (*top_uids, *src_uids) if isinstance(u, str) and u.strip()}
    if (
        len({u.lower() for u in t_uids}) == 1
        and (uid_col.lower() in cfg_uids or is_id_like_column(uid_col))
        and all(uid_col.lower() in cs for cs in t_cols)
    ):
        return uid_col
    return "__fuse_uid"


def _normalize_blocking_rules(rules: Any) -> list[tuple[str, str, str, Any, str]]:
    norm: list[tuple[str, str, str, Any, str]] = []
    for i, r in enumerate(rules):
        raw_id = r.get("id") if isinstance(r, dict) else getattr(r, "id", None)
        rid = str(raw_id or f"rule_{i + 1}")
        bs = expand_blocking_rule(r)
        if not bs:
            continue
        for j, b in enumerate(bs, start=1):
            d = extract_rule_sql(b)
            ast_node = su.normalize_lr_suffix_ast(d)
            es = str(ast_node.sql("duckdb")) if ast_node else d
            arr = _raw_rule_arrays(b)
            srule: Any = {"blocking_rule": es, "arrays_to_explode": arr} if arr is not None else es
            fp = f"{es}|arr={','.join(arr)}" if arr is not None else es
            norm.append((f"{rid}_{j}" if len(bs) > 1 else rid, d, es, srule, fp))
    return norm
