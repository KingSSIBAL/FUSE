"""Splink blocking rule builders, array-explosion inference, and OR-branch compilation."""

from __future__ import annotations

import contextlib
import re
from typing import TYPE_CHECKING, Any, cast

import sqlglot
from splink.blocking_rule_library import CustomRule, block_on
from sqlglot import exp

from fused_engine.splink_layer import _compat as _c
from fused_engine.sqlutil import (
    normalize_lr_suffix_ast,
    split_top_level_or_rules,
    unquote_identifier,
    validate_arrays_to_explode,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

_AFNS = ("array_intersect", "list_intersect", "list_has_any", "array_has_any")


def _g(obj: Any, key: str, default: Any = None) -> Any:
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def _first_not_none(kw: Mapping[str, Any], *keys: str) -> Any:
    for k in keys:
        if (v := kw.get(k)) is not None:
            return v
    return None


def _norm(name: str) -> str:
    return re.sub(r"[_\s\-]+", "", name.strip().lower())


def _nd(d: Any) -> str:
    sub = getattr(d, "sql_dialect", d)
    s = getattr(sub, "sql_dialect_str", None) or getattr(d, "sql_dialect_str", sub)
    return (s.strip().lower() if isinstance(s, str) else str(s or "").strip().lower()) or "duckdb"


def _salt(rule: _c.BlockingRuleCreator, salt: int | None) -> _c.BlockingRuleCreator:
    if salt is not None:
        cast("Any", rule).salting_partitions = salt
    return rule


def _is_afn(n: Any) -> bool:
    return isinstance(n, exp.Func) and (
        n.name.lower() in _AFNS or n.sql_name().lower() in _AFNS or type(n).__name__ == "ArrayOverlaps"
    )


def _unwrap_len(n: Any) -> Any:
    u = n.unnest()
    if isinstance(u, (exp.Length, exp.ArraySize, exp.Cardinality)):
        return u.this
    if (
        isinstance(u, exp.Anonymous)
        and u.name.lower() in {"len", "length", "array_length", "list_length", "cardinality", "size"}
        and len(u.expressions) == 1
    ):
        return u.expressions[0]
    return u


def _num_lit(n: Any) -> float | None:
    u = n.unnest()
    if isinstance(u, exp.Neg) and isinstance(u.this, exp.Literal) and u.this.is_number:
        return -float(u.this.this)
    return float(u.this) if isinstance(u, exp.Literal) and u.is_number else None


def _pos_single_afn(n: Any) -> Any:
    u = n.unnest()
    if _is_afn(u):
        return u
    tgt: Any = None
    if (isinstance(u, exp.GT) and (v := _num_lit(u.right)) is not None and 0 <= v < 1) or (
        isinstance(u, exp.GTE) and (v := _num_lit(u.right)) is not None and 0 < v <= 1
    ):
        tgt = u.left
    elif (isinstance(u, exp.LT) and (v := _num_lit(u.left)) is not None and 0 <= v < 1) or (
        isinstance(u, exp.LTE) and (v := _num_lit(u.left)) is not None and 0 < v <= 1
    ):
        tgt = u.right
    if tgt is not None:
        inner = _unwrap_len(tgt).unnest()
        if _is_afn(inner):
            return inner
    return None


def _afn_direct_args(fn: Any) -> list[Any]:
    if isinstance(fn, exp.Anonymous):
        return list(fn.expressions)
    args: list[Any] = []
    if isinstance(fn.this, exp.Expression):
        args.append(fn.this)
    if isinstance(fn.expression, exp.Expression):
        args.append(fn.expression)
    args.extend(e for e in (fn.expressions or ()) if isinstance(e, exp.Expression))
    return args


def _afn_cols_and_eq(fn: Any) -> tuple[list[str], Any]:
    args = _afn_direct_args(fn)
    if len(args) != 2:
        return [], None
    a0, a1 = args[0].unnest(), args[1].unnest()
    if not (isinstance(a0, exp.Column) and isinstance(a1, exp.Column)):
        return [], None
    t0, t1 = (a0.table or "").lower(), (a1.table or "").lower()
    if {t0, t1} != {"l", "r"}:
        return [], None
    lc, rc = (a0, a1) if t0 == "l" else (a1, a0)
    names = list(dict.fromkeys([lc.name, rc.name]))
    eq = exp.EQ(
        this=exp.Column(this=lc.this.copy(), table=exp.to_identifier("l")),
        expression=exp.Column(this=rc.this.copy(), table=exp.to_identifier("r")),
    )
    return names, eq


def _iter_pos_afn_matches(ast: Any) -> list[tuple[Any, list[str], Any]]:
    matches: list[tuple[Any, list[str], Any]] = []

    def _walk(n: Any) -> None:
        if isinstance(n, exp.Paren):
            _walk(n.this)
            return
        if isinstance(n, exp.And):
            _walk(n.left)
            _walk(n.right)
            return
        if isinstance(n, exp.Not):
            return
        if (fn := _pos_single_afn(n)) is not None:
            names, eq = _afn_cols_and_eq(fn)
            if names:
                matches.append((n, names, eq))

    _walk(ast)
    return matches


def _unrewritten_cols(root: Any, skip_ids: set[int]) -> set[str]:
    seen: set[str] = set()

    def _scan(node: Any) -> None:
        if id(node) in skip_ids:
            return
        if isinstance(node, exp.Column):
            seen.add(node.name.lower())
            return
        for child in node.iter_expressions():
            _scan(child)

    _scan(root)
    return seen


def _rewrite_afn_for_exploded(eq: Any, explode_set: set[str], fallback: Any) -> Any:
    l_in = eq.this.name.lower() in explode_set
    r_in = eq.expression.name.lower() in explode_set
    if l_in and r_in:
        return eq
    if l_in:
        return exp.Anonymous(this="list_contains", expressions=[eq.expression.copy(), eq.this.copy()])
    if r_in:
        return exp.Anonymous(this="list_contains", expressions=[eq.this.copy(), eq.expression.copy()])
    return fallback


def _rewrite_exploded_array_preds(ast: Any, explode_cols: list[str]) -> Any:
    explode_set = {unquote_identifier(str(c)).lower() for c in explode_cols if c}
    if not explode_set:
        return ast

    def _rw(n: Any) -> Any:
        if isinstance(n, exp.Paren):
            return exp.Paren(this=_rw(n.this))
        if isinstance(n, exp.And):
            return exp.And(this=_rw(n.left), expression=_rw(n.right))
        if isinstance(n, exp.Not):
            return n
        if (fn := _pos_single_afn(n)) is not None:
            _, eq = _afn_cols_and_eq(fn)
            if eq is not None:
                return _rewrite_afn_for_exploded(eq, explode_set, n)
        return n

    return _rw(ast)


def _infer_explode_arrays(sql_or_ast: Any, dialect: str = "duckdb") -> list[str] | None:
    with contextlib.suppress(Exception):
        ast = sqlglot.parse_one(sql_or_ast, read=dialect) if isinstance(sql_or_ast, str) else sql_or_ast
        kept = [
            (n, ns, eq)
            for n, ns, eq in _iter_pos_afn_matches(ast)
            if eq is not None and len({c.lower() for c in ns}) == 1
        ]
        while kept:
            blocked = _unrewritten_cols(ast, {id(n) for n, _, _ in kept})
            nxt = [(n, ns, eq) for n, ns, eq in kept if not any(c.lower() in blocked for c in ns)]
            if len(nxt) == len(kept):
                return list(dict.fromkeys(c for _, ns, _ in kept for c in ns)) or None
            kept = nxt
    return None


def _filter_branch_arrays(ast: Any, sql: str, dialect: str, arr: Any) -> Any:
    if arr is None:
        return None
    if not arr:
        return list(arr)
    parsed = ast
    if parsed is None:
        with contextlib.suppress(Exception):
            parsed = sqlglot.parse_one(sql, read=dialect)
    if parsed is None:
        return list(arr)
    refs = {c.name.lower() for c in parsed.find_all(exp.Column)}
    return [c for c in arr if unquote_identifier(str(c)).lower() in refs]


def create_custom_blocking_rule(blocking_rule: str, **kw: Any) -> _c.BlockingRuleCreator:
    d = _nd(kw.get("sql_dialect"))
    known = {str(c).lower() for c in kc} if (kc := kw.get("known_columns")) else None
    a = normalize_lr_suffix_ast(blocking_rule, known, dialect=d)
    norm = str(a.sql(dialect=d)) if a is not None else blocking_rule
    arr = validate_arrays_to_explode(kw.get("arrays_to_explode"))
    if arr is None:
        arr = _infer_explode_arrays(norm, d)
    if arr and a is not None:
        norm = str(_rewrite_exploded_array_preds(a, [str(c) for c in arr]).sql(dialect=d))
    return _salt(
        CustomRule(norm, sql_dialect=kw.get("sql_dialect"), arrays_to_explode=arr), kw.get("salting_partitions")
    )


def create_block_on_rule(*col_names_or_exprs: Any, **kw: Any) -> _c.BlockingRuleCreator:
    c0 = (
        col_names_or_exprs[0]
        if len(col_names_or_exprs) == 1 and isinstance(col_names_or_exprs[0], (list, tuple))
        else col_names_or_exprs
    )
    return _salt(
        block_on(*[str(c) for c in c0], arrays_to_explode=validate_arrays_to_explode(kw.get("arrays_to_explode"))),
        kw.get("salting_partitions"),
    )


def _compile_blocking_rule_sql(sql: str, arr: Any = None, dial: Any = None, salt: Any = None) -> Any:
    if not (clean := sql.strip()):
        raise ValueError("Blocking rule SQL expression cannot be empty")
    nd = _nd(dial) if dial is not None else None
    d = _nd(nd)
    if ast := normalize_lr_suffix_ast(clean, dialect=d):
        clean = str(ast.sql(dialect=d))
    parts = [clean]
    if " or " in clean.lower():
        with contextlib.suppress(Exception):
            parts = split_top_level_or_rules(clean, dialect=d) or [clean]
    multi = len(parts) > 1
    res: list[_c.BlockingRuleCreator] = []
    for s in parts:
        a = normalize_lr_suffix_ast(s, dialect=d)
        ns = str(a.sql(dialect=d)) if a is not None else s
        b_arr = _filter_branch_arrays(a, ns, d, arr) if (multi and arr is not None) else arr
        res.append(
            create_custom_blocking_rule(
                ns,
                arrays_to_explode=b_arr if b_arr is not None else _infer_explode_arrays(ns, d),
                sql_dialect=nd,
                salting_partitions=salt,
            )
        )
    return res if len(res) > 1 else res[0]


def _build_blocking_rule_creator(rule: Any) -> Any:
    if isinstance(rule, _c.BlockingRuleCreator):
        sql = getattr(rule, "sql_condition", None) or getattr(rule, "blocking_rule", None)
        if isinstance(sql, str):
            return _compile_blocking_rule_sql(
                sql,
                getattr(rule, "arrays_to_explode", None),
                getattr(rule, "sql_dialect", None),
                getattr(rule, "salting_partitions", None),
            )
        return rule
    if isinstance(rule, str):
        return _compile_blocking_rule_sql(rule)
    if isinstance(rule, dict):
        g = rule.get
        if cols := g("columns") or g("block_on"):
            return create_block_on_rule(
                [cols] if isinstance(cols, str) else [str(c) for c in cols],
                arrays_to_explode=g("arrays_to_explode"),
                salting_partitions=g("salting_partitions"),
            )
        return _compile_blocking_rule_sql(
            str(g("rule_sql") or g("blocking_rule") or g("sql_condition") or g("rule") or ""),
            g("arrays_to_explode"),
            g("sql_dialect"),
            g("salting_partitions"),
        )
    if hasattr(rule, "blocking_rule") or hasattr(rule, "rule_sql") or hasattr(rule, "sql_condition"):
        return _compile_blocking_rule_sql(
            str(
                getattr(rule, "blocking_rule", None)
                or getattr(rule, "rule_sql", None)
                or getattr(rule, "sql_condition", None)
                or ""
            ),
            getattr(rule, "arrays_to_explode", None),
            getattr(rule, "sql_dialect", None),
            getattr(rule, "salting_partitions", None),
        )
    raise TypeError(f"Unsupported blocking rule specification type: {type(rule)}")
