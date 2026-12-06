"""Normalization macro compiler, phonetic UDFs, `@distinct_values` pushdown, preview, and runner."""

from __future__ import annotations

import logging
import re
import time
import unicodedata
import uuid
from contextlib import suppress
from graphlib import CycleError, TopologicalSorter
from itertools import pairwise
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

import pyarrow as pa
import pyarrow.compute as pc
import sqlglot
from sqlglot import exp

from fused_engine.libraries import SynonymStore, compile_nfkc_sql, compile_synonym_replace_sql
from fused_engine.schemas import JobContext, MacroDefinition, MacroPreviewResponse, MacroPreviewRow
from fused_engine.sqlutil import (
    SAFE_IDENTIFIER_REGEX,
    escape_identifier,
    invalidate_tf_cache,
    open_ephemeral_duckdb,
    register_sql_macros,
    resolve_link_type,
    sql_str,
    validate_where_clause,
)
from fused_engine.storage.store import _format_phone_e164
from fused_engine.storage.store import double_metaphone as double_metaphone
from fused_engine.storage.store import register_phonetic_udfs as register_phonetic_udfs
from fused_engine.storage.store import soundex as soundex

_AL = (
    "strip:trim|lowercase:lower|uppercase:upper|titlecase:title|capitalize:title|"
    "collapse_spaces:collapse_whitespace|clean_spaces:collapse_whitespace|"
    "replace_regex:regex_replace|regex_sub:regex_replace|extract_regex:regex_extract|"
    "strip_diacritics:strip_accents|unaccent:strip_accents|date_parse:date_iso|"
    "date_standardize:date_iso|string_sort:token_sort|sorted_tokens:token_sort|"
    "dmeta:double_metaphone|null_junk:null_if|substr:substring|first_n:substring|"
    "synonyms:synonym_replace|replace_synonyms:synonym_replace|clean_unicode:nfkc|"
    "unicode_normalize:nfkc|phone:phone_e164|phone_standardize:phone_e164|"
    "e164:phone_e164|email:email_rfc5321|email_standardize:email_rfc5321|"
    "rfc5321:email_rfc5321"
)
STEP_ALIASES: dict[str, str] = dict(x.split(":") for x in _AL.split("|"))
_DO = "double_metaphone soundex token_sort synonym_replace nfkc phone_e164 title"
DISTINCT_EVAL_OPS: set[str] = {*_DO.split(), *(k for k, v in STEP_ALIASES.items() if v in _DO)}
_SIDES = ("both", "leading", "left", "l", "trailing", "right", "r")
_SP = "trim:characters|collapse_whitespace:replacement|regex_replace:pattern,replacement,flags|"
_SP += "regex_extract:pattern|synonym_replace:category|phone_e164:country"
_STR_P = {k: v.split(",") for x in _SP.split("|") for k, v in [x.split(":")]}
NON_SPILLABLE_FUNCS: set[str] = set(
    re.findall(
        r"\S+",
        "list string_agg group_concat array_agg list_sort list_transform list_filter array_sort array_filter transform pivot",
    )
)


def escape_literal(val: Any) -> str:
    return "NULL" if val is None else sql_str(str(val))


def _b(v: Any, d: bool = False) -> bool:
    s = ("1" if d else "") if v is None else str(v).strip().lower()
    return v if isinstance(v, bool) else s in ("true", "1", "yes", "t", "on")


def _opt_str(p: Mapping[str, Any], key: str, default: str) -> str:
    val = p.get(key)
    return default if val is None else str(val)


def normalize_step_type(step_type: str) -> str:
    return STEP_ALIASES.get(r := step_type.strip().lower(), r)


def is_array_step(step_type: str, params: dict[str, Any] | None = None) -> bool:
    rm = str((params or {}).get("return_mode") or "array").lower()
    return normalize_step_type(step_type) == "double_metaphone" and rm != "primary"


def _as_varchar(e: str) -> str:
    s = str(e).strip()
    if s.upper().startswith("CAST(") and s.upper().endswith("AS VARCHAR)"):
        return s
    return f"CAST({s} AS VARCHAR)"


def _g1_date_iso(ce: str, p: dict[str, Any]) -> str:
    fs = list(p.get("formats") or ())
    fb = [
        f"TRY_STRPTIME({ce}, {escape_literal(f)})::DATE"
        for f in ("%m/%d/%Y", "%d/%m/%Y", "%d-%m-%Y", "%Y/%m/%d")
        if f not in fs
    ]
    bs = [*(f"TRY_STRPTIME({ce}, {escape_literal(f)})::DATE" for f in fs), f"TRY_CAST({ce} AS DATE)", *fb]
    return f"STRFTIME(COALESCE({', '.join(bs)}), '%Y-%m-%d')"


def _g1_null_if(e: str, ce: str, p: dict[str, Any]) -> str:
    raw_v = p.get("values")
    rv = [] if raw_v is None else raw_v
    vs = list(rv) if isinstance(rv, (list, tuple)) else ([""] if rv == "" else [])
    if isinstance(rv, str) and rv:
        vs = ["" if (s := v.strip()) in ('""', "''") else s for v in rv.split(",")]
    return f"CASE WHEN {ce} IN ({', '.join(map(escape_literal, vs))}) THEN NULL ELSE {e} END" if vs else e


def _g1_trim(e: str, p: dict[str, Any]) -> str:
    sd = str(p.get("side") or "both").lower()
    ch = p.get("characters")
    fn = "LTRIM" if sd in _SIDES[1:4] else ("RTRIM" if sd in _SIDES[4:] else "TRIM")
    return f"{fn}({e}{f', {escape_literal(ch)}' if ch else ''})"


def _g1_token_sort(e: str, p: dict[str, Any]) -> str:
    rp = f"REGEXP_REPLACE(TRIM({e}), '[^\\p{{L}}\\p{{N}}\\s]', ' ', 'g')"
    s = rp if _b(p.get("strip_punctuation")) else f"TRIM({e})"
    s = f"LOWER({s})" if _b(p.get("to_lower")) else s
    return f"array_to_string(list_sort(str_split(TRIM(REGEXP_REPLACE({s}, '\\s+', ' ', 'g')), ' ')), ' ')"


def _g1(k: str, e: str, p: dict[str, Any]) -> str:
    ce, el = f"CAST({e} AS VARCHAR)", escape_literal
    if k == "trim":
        return _g1_trim(e, p)
    if k == "collapse_whitespace":
        tg = f"TRIM({ce})" if _b(p.get("strip_edges"), True) else ce
        return f"REGEXP_REPLACE({tg}, '\\s+', {el(_opt_str(p, 'replacement', ' '))}, 'g')"
    if k == "regex_replace":
        return f"REGEXP_REPLACE({ce}, {el(_opt_str(p, 'pattern', ''))}, {el(_opt_str(p, 'replacement', ''))}, {el(_opt_str(p, 'flags', 'g'))})"
    if k == "regex_extract":
        g = int(p.get("group") or p.get("group_index") or 0)
        return f"REGEXP_EXTRACT({ce}, {el(_opt_str(p, 'pattern', ''))}, {g})"
    if k == "date_iso":
        return _g1_date_iso(ce, p)
    if k == "token_sort":
        return _g1_token_sort(e, p)
    if k == "null_if":
        return _g1_null_if(e, ce, p)
    sq = str(p.get("sql_expression") or p.get("expression") or "{col}")
    validate_where_clause(sq.replace("{col}", "1").replace("{}", "1"))
    return sq.replace("{col}", e).replace("{}", e)


def _mk_fn(k: str) -> Callable[[str, dict[str, Any]], str]:
    return lambda e, p: _g1(k, e, p)


_NFKC_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200d\ufeff]")
_PYARROW_ALWAYS_OPS: frozenset[str] = frozenset({"nfkc", "phone_e164", "synonym_replace"})
_PYARROW_FALLBACK_OPS: frozenset[str] = frozenset({"double_metaphone", "soundex"})
_PYARROW_BATCH_SIZE: int = 65_536
_PH, _DM = "fuse_phone_e164(CAST({} AS VARCHAR), {})", "double_metaphone({}){}"
_EM = "REGEXP_REPLACE(LOWER(TRIM({})), '\\+[^@]+@', '@')"
_REM = "trim collapse_whitespace regex_replace regex_extract date_iso token_sort null_if custom_sql"
STEP_REGISTRY: dict[str, Callable[[str, dict[str, Any]], str]] = {
    "title": lambda e, _p: f"INITCAP({e})",
    "lower": lambda e, _p: f"LOWER({e})",
    "upper": lambda e, _p: f"UPPER({e})",
    "soundex": lambda e, _p: f"soundex({e})",
    "strip_accents": lambda e, _p: f"strip_accents(CAST({e} AS VARCHAR))",
    "nfkc": lambda e, _p: f"TRIM(REGEXP_REPLACE({compile_nfkc_sql(e)}, '[\u200b-\u200d\ufeff]', '', 'g'))",
    "phone_e164": lambda e, p: _PH.format(e, escape_literal(p.get("country") or "")),
    "synonym_replace": lambda e, p: compile_synonym_replace_sql(e, p.get("mapping") or {}),
    "substring": lambda e, p: (
        f"SUBSTR({e}, {int(p.get('start') or 1)}, {100 if p.get('length') is None else int(p['length'])})"
    ),
    "double_metaphone": lambda e, p: _DM.format(e, "" if is_array_step("dmeta", p) else "[1]"),
    "email_rfc5321": lambda e, p: _EM.format(e) if _b(p.get("strip_tag")) else f"LOWER(TRIM({e}))",
    **{k: _mk_fn(k) for k in _REM.split()},
}


def _apply_nfkc(val: Any) -> str | None:
    return None if val is None else _NFKC_ZERO_WIDTH_RE.sub("", unicodedata.normalize("NFKC", str(val))).strip()


def _apply_pyarrow_step(step_type: str, params: dict[str, Any], vals: list[Any]) -> pa.Array:
    if step_type == "nfkc":
        return pa.array([_apply_nfkc(v) for v in vals], type=pa.string())
    if step_type == "synonym_replace":
        return pa.array([None if v is None else unicodedata.normalize("NFKC", str(v)) for v in vals], type=pa.string())
    if step_type == "phone_e164":
        cc = str(params.get("country") or "")
        return pa.array([_format_phone_e164(None if v is None else str(v), cc) for v in vals], type=pa.string())
    if step_type == "soundex":
        return pa.array([soundex(None if v is None else str(v)) for v in vals], type=pa.string())
    strs = [None if v is None else str(v) for v in vals]
    if is_array_step("double_metaphone", params):
        return pa.array([double_metaphone(v) for v in strs], type=pa.list_(pa.string()))
    return pa.array([(dm[0] if (dm := double_metaphone(v)) else None) for v in strs], type=pa.string())


def _has_duckdb_fn(cur: Any, name: str) -> bool:
    with suppress(Exception):
        return (
            cur.execute("SELECT 1 FROM duckdb_functions() WHERE function_name = ? LIMIT 1", [name]).fetchone()
            is not None
        )
    return False


def _pyarrow_ops_for_cursor(cur: Any) -> frozenset[str]:
    missing = {op for op in _PYARROW_FALLBACK_OPS if not _has_duckdb_fn(cur, op)}
    return _PYARROW_ALWAYS_OPS | missing


def _step_needs_pyarrow(s: Any, pa_ops: frozenset[str]) -> bool:
    if (nt := normalize_step_type(s.type)) not in pa_ops:
        return False
    return bool((s.params or {}).get("mapping")) if nt == "synonym_replace" else True


def _macro_needs_pyarrow(m: MacroDefinition, pa_ops: frozenset[str]) -> bool:
    return any(_step_needs_pyarrow(s, pa_ops) for s in (m.steps or ()) if getattr(s, "enabled", True))


def _validate_step_collections(n: str, p: dict[str, Any]) -> None:
    f = p.get("formats")
    v = p.get("values")
    m = p.get("mapping")
    ok_f = isinstance(f, (list, tuple)) and all(isinstance(x, str) for x in f)
    bn = n == "null_if" and v is not None and not isinstance(v, (list, tuple, str))
    bm = n == "synonym_replace" and m is not None and not isinstance(m, dict)
    if (n == "date_iso" and f is not None and not ok_f) or bn or bm:
        raise TypeError("Invalid collection parameter")


def _validate_step_enums_and_ints(n: str, p: dict[str, Any]) -> None:
    dm = (("trim", "side", _SIDES), ("double_metaphone", "return_mode", ("array", "primary")))
    for g, k, d in dm:
        if n == g and (v := p.get(k)) is not None and not (isinstance(v, str) and v.lower() in d):
            raise ValueError(f"Invalid {k}")
    bounds = (
        (("group", 0), ("group_index", 0))
        if n == "regex_extract"
        else ((("start", 1), ("length", 0)) if n == "substring" else ())
    )
    for k, mn in bounds:
        if (x := p.get(k)) is not None and (isinstance(x, bool) or int(x) < mn):
            raise ValueError(f"Invalid {k}")


def validate_step(step_type: str, params: dict[str, Any] | None = None) -> None:
    if (n := normalize_step_type(step_type)) not in STEP_REGISTRY:
        raise ValueError(f"Unknown macro step type: '{step_type}'")
    p = {} if params is None else params
    if not isinstance(p, dict):
        raise TypeError("Macro step params must be a dict")
    if n == "custom_sql":
        ex = p.get("sql_expression", p.get("expression", "{col}"))
        if not isinstance(ex, str) or not ex.strip():
            raise ValueError("custom_sql requires a non-empty sql_expression")
        validate_where_clause(ex.replace("{col}", "1").replace("{}", "1"))
    if any(p.get(k) is not None and not isinstance(p[k], str) for k in _STR_P.get(n, ())):
        raise TypeError("Expected str parameter")
    _validate_step_enums_and_ints(n, p)
    _validate_step_collections(n, p)


def _has_non_spillable_or_heavy_op(m: MacroDefinition, expr: str) -> bool:
    en = (normalize_step_type(s.type) for s in m.steps or () if getattr(s, "enabled", True))
    if not DISTINCT_EVAL_OPS.isdisjoint(en):
        return True
    with suppress(Exception):
        a = sqlglot.parse_one(expr, read="duckdb")
        fs = [(f.name if isinstance(f, exp.Anonymous) else f.sql_name()).lower() for f in a.find_all(exp.Func)]
        ag = a.find(exp.AggFunc, exp.Pivot, exp.SortArray, exp.ArrayFilter, exp.Transform)
        return bool(ag or any(x in fn for fn in fs for x in NON_SPILLABLE_FUNCS))
    return False


def _only_raw_val_col(m: MacroDefinition) -> bool:
    for s in m.steps or ():
        if getattr(s, "enabled", True) and normalize_step_type(s.type) == "custom_sql":
            p = s.params or {}
            sq = (
                str(p.get("sql_expression") or p.get("expression") or "{col}")
                .replace("{col}", '"__raw_val"')
                .replace("{}", '"__raw_val"')
            )
            try:
                cols = sqlglot.parse_one(sq, read="duckdb").find_all(exp.Column)
            except Exception:
                return False
            if any(c.name != "__raw_val" or bool(c.table) for c in cols):
                return False
    return True


def _has_custom_sql_step(m: MacroDefinition) -> bool:
    return any(normalize_step_type(s.type) == "custom_sql" for s in (m.steps or ()) if getattr(s, "enabled", True))


def _can_pushdown_distinct(m: MacroDefinition, ce: str, rt: float | None) -> bool:
    return _only_raw_val_col(m) and ((rt is not None and rt < 0.25) or _has_non_spillable_or_heavy_op(m, ce))


def _build_macro_deps(macros: list[MacroDefinition]) -> dict[int, list[int]]:
    ch: dict[str, list[int]] = {}
    deps: dict[int, list[int]] = {i: [] for i in range(len(macros))}
    for i, m in enumerate(macros):
        ch.setdefault(m.output_column.lower(), []).append(i)
    for col, ms in ch.items():
        # Order out-of-place producers before in-place modifiers for each output column.
        ordered_ms = sorted(ms, key=lambda idx: macros[idx].input_column.lower() == col)
        ch[col] = ordered_ms
        for a, b in pairwise(ordered_ms):
            if a != b and a not in deps[b]:
                deps[b].append(a)
    for i, m in enumerate(macros):
        ic_low = m.input_column.lower()
        ms = ch.get(ic_low, [])
        if not ms:
            continue
        bf = [x for x in ms if x < i]
        alt = ms[-1] if m.output_column.lower() != ic_low and ms[-1] != i else None
        target = bf[-1] if bf else alt
        if target is not None and target not in deps[i]:
            deps[i].append(target)
    return deps


class MacroCompiler:
    @classmethod
    def _compile_step(
        cls, step_type: str, expr: str, params: dict[str, Any] | None = None, synonym_store: Any = None
    ) -> tuple[str, bool]:
        validate_step(nt := normalize_step_type(step_type), params)
        sp = dict(params or {})
        c = sp.get("category")
        if nt == "synonym_replace" and not sp.get("mapping") and synonym_store and c:
            sp["mapping"] = synonym_store.get_canonical_mapping(c)
        in_expr = expr if nt == "custom_sql" else _as_varchar(expr)
        compiled = STEP_REGISTRY[nt](in_expr, sp)
        return compiled, is_array_step(nt, sp)

    @classmethod
    def compile(cls, macro: MacroDefinition, column_identifier: str | None = None, synonym_store: Any = None) -> str:
        _validate_macro_steps(macro)
        cur, arr = column_identifier or escape_identifier(macro.input_column), False
        for st in (s for s in macro.steps or () if getattr(s, "enabled", True)):
            cur, arr = cls._compile_step(st.type, cur, st.params, synonym_store)
        return f"CAST({cur} AS {'VARCHAR[]' if arr else 'VARCHAR'})"

    @classmethod
    def sort_macros_topologically(cls, macros: list[MacroDefinition]) -> list[MacroDefinition]:
        if len(macros) <= 1:
            return macros
        deps = _build_macro_deps(macros)
        with suppress(CycleError):
            return [macros[i] for i in TopologicalSorter(deps).static_order()]
        return list(macros)

    @classmethod
    def compile_table_materialization_sql(
        cls, source_name: str, macros: Any, raw_columns: Any = None, *a: Any, **kw: Any
    ) -> str:
        syn, rts = (a[0] if a else kw.get("synonym_store")), (a[1] if a[1:] else kw.get("distinct_ratios")) or {}
        return _run_norm_plan(
            None, source_name, list(macros), list(raw_columns or ()), syn, rts, target_table=kw.get("target_table")
        )[0]


def _validate_macro_steps(macro: MacroDefinition) -> bool:
    arr, prev_type = False, None
    for st in (s for s in (macro.steps or ()) if getattr(s, "enabled", True)):
        if arr:
            raise ValueError(f"Cannot chain step '{st.type}' after array-producing step '{prev_type}'")
        validate_step(nt := normalize_step_type(st.type), st.params)
        arr, prev_type = is_array_step(nt, st.params), st.type
    if arr and macro.output_column.strip().lower() == macro.input_column.strip().lower():
        raise ValueError(
            f"Array-producing step '{prev_type}' cannot overwrite column '{macro.input_column}' in-place; use a derived output_column (e.g. '{macro.input_column}_dmeta') or set return_mode='primary'."
        )
    return arr


def _resolve_macro_synonyms(m: MacroDefinition, syn: Any, syn_cache: dict[str, dict[str, str]]) -> MacroDefinition:
    if syn is None:
        return m
    changed, new_steps = False, []
    for st in m.steps or ():
        sp: dict[str, Any] = dict(st.params or {})
        if (
            getattr(st, "enabled", True)
            and normalize_step_type(st.type) == "synonym_replace"
            and not sp.get("mapping")
            and isinstance(cat := sp.get("category"), str)
            and cat
        ):
            if cat not in syn_cache:
                syn_cache[cat] = syn.get_canonical_mapping(cat)
            sp["mapping"] = syn_cache[cat]
            new_steps.append(st.model_copy(update={"params": sp}))
            changed = True
        else:
            new_steps.append(st)
    return m.model_copy(update={"steps": new_steps}) if changed else m


def _compile_steps(expr: str, steps: list[Any]) -> tuple[str, str, bool]:
    cur, arr = expr, False
    for st in steps:
        cur, arr = MacroCompiler._compile_step(st.type, cur, st.params)
    return cur, ("VARCHAR[]" if arr else "VARCHAR"), arr


def _compile_pyarrow_plan(steps: list[Any], pa_ops: frozenset[str]) -> tuple[list[tuple[str, Any]], bool]:
    plan, sql_run, is_arr = list[tuple[str, Any]](), list[Any](), False
    for st in steps:
        if _step_needs_pyarrow(st, pa_ops):
            if sql_run:
                expr, cast_t, is_arr = _compile_steps('"__cur_val"', sql_run)
                plan.append(("sql", (expr, cast_t)))
                sql_run = []
            nt = normalize_step_type(st.type)
            plan.append(("py", (nt, dict(st.params or {}))))
            is_arr = is_array_step(nt, st.params)
            if nt == "synonym_replace":
                sql_run.append(st)
        else:
            sql_run.append(st)
    if sql_run or not steps:
        expr, cast_t, is_arr = _compile_steps('"__cur_val"', sql_run)
        plan.append(("sql", (expr, cast_t)))
    return plan, is_arr


def _eval_sql_run_arrow(cur: Any, tbl: pa.Table, expr: str, cast_t: str) -> pa.Table:
    reg = f"__fuse_pa_{uuid.uuid4().hex[:10]}"
    cur.register(reg, tbl)
    try:
        return cur.execute(
            f'SELECT "__raw_val", CAST({expr} AS {cast_t}) AS "__cur_val" FROM {escape_identifier(reg)}'  # noqa: S608
        ).to_arrow_table()
    finally:
        with suppress(Exception):
            cur.unregister(reg)


def _eval_plan_on_chunk(
    cur: Any, plan: Sequence[tuple[str, Any]], chunk_tbl: pa.Table, *, mask_nulls: bool
) -> pa.Table:
    raw_col = chunk_tbl.column("__raw_val")
    tbl = pa.table({"__raw_val": raw_col, "__cur_val": raw_col})
    for kind, payload in plan:
        if kind == "py":
            out_arr = _apply_pyarrow_step(payload[0], payload[1], tbl.column("__cur_val").to_pylist())
            tbl = pa.table({"__raw_val": raw_col, "__cur_val": out_arr})
        else:
            tbl = _eval_sql_run_arrow(cur, tbl, payload[0], payload[1])
    cur_col = tbl.column("__cur_val")
    norm_col = pc.if_else(pc.is_null(raw_col), pa.scalar(None, type=cur_col.type), cur_col) if mask_nulls else cur_col
    return pa.table({"__raw_val": raw_col, "__norm_val": norm_col})


def _write_dict_chunk(cur: Any, dt: str, out_tbl: pa.Table, *, created: bool) -> None:
    reg = f"__fuse_dict_{uuid.uuid4().hex[:10]}"
    cur.register(reg, out_tbl)
    try:
        prefix = f"CREATE OR REPLACE TEMP TABLE {dt} AS" if not created else f"INSERT INTO {dt}"
        cur.execute(f'{prefix} SELECT "__raw_val", "__norm_val" FROM {escape_identifier(reg)};')  # noqa: S608
    finally:
        with suppress(Exception):
            cur.unregister(reg)


def _stream_pyarrow_dict(
    cur: Any,
    dt: str,
    sq_q: str,
    steps: list[Any],
    pa_ops: frozenset[str],
    *,
    check_cancelled: Callable[[], None] | None = None,
) -> None:
    plan, is_arr = _compile_pyarrow_plan(steps, pa_ops)
    mask_nulls = not any(normalize_step_type(s.type) == "custom_sql" for s in steps)
    dt_in = escape_identifier(f"__dict_in_{uuid.uuid4().hex[:10]}")
    cur.execute(f"CREATE OR REPLACE TEMP TABLE {dt_in} AS {sq_q};")
    try:
        bounds = cur.execute(f"SELECT MIN(rowid), MAX(rowid), COUNT(*) FROM {dt_in}").fetchone()  # noqa: S608
        if not bounds or int(bounds[2] or 0) == 0:
            out_t = "VARCHAR[]" if is_arr else "VARCHAR"
            cur.execute(
                f'CREATE OR REPLACE TEMP TABLE {dt} AS SELECT "__raw_val", CAST(NULL AS {out_t}) AS "__norm_val" FROM {dt_in} WHERE 1=0;'  # noqa: S608
            )
            return
        mn, mx, created = int(bounds[0]), int(bounds[1]), False
        for lo in range(mn, mx + 1, _PYARROW_BATCH_SIZE):
            if check_cancelled is not None:
                check_cancelled()
            chunk = cur.execute(
                f'SELECT "__raw_val" FROM {dt_in} WHERE rowid >= {lo} AND rowid < {lo + _PYARROW_BATCH_SIZE}'  # noqa: S608
            ).to_arrow_table()
            if chunk.num_rows:
                _write_dict_chunk(
                    cur, dt, _eval_plan_on_chunk(cur, plan, chunk, mask_nulls=mask_nulls), created=created
                )
                created = True
    finally:
        with suppress(Exception):
            cur.execute(f"DROP TABLE IF EXISTS {dt_in};")


def _is_sibling_custom_sql(st: Any) -> bool:
    if normalize_step_type(st.type) != "custom_sql":
        return False
    return not _only_raw_val_col(
        MacroDefinition(id="_sib", name="_sib", input_column="_c", output_column="_c", steps=[st])
    )


def _distinct_source_sql(
    ic: str, me: str, st: str, sa: str, rv: str, jns: Sequence[str], d_by: Mapping[str, tuple[str, str]]
) -> str:
    if ic in d_by:
        return f"SELECT DISTINCT {d_by[ic][1]} AS {rv} FROM {d_by[ic][0]}"  # noqa: S608
    js = f"\n{'\n'.join(jns)}" if jns else ""
    return f"SELECT DISTINCT {me} AS {rv} FROM {st} AS {sa}{js}"  # noqa: S608


def _split_macro_segments(m: MacroDefinition) -> list[tuple[bool, list[Any]]]:
    segs, buf = list[tuple[bool, list[Any]]](), list[Any]()
    for st in (s for s in (m.steps or ()) if getattr(s, "enabled", True)):
        if _is_sibling_custom_sql(st):
            if buf:
                segs.append((False, buf))
                buf = []
            segs.append((True, [st]))
        else:
            buf.append(st)
    if buf:
        segs.append((False, buf))
    return segs


def _apply_pyarrow_macro(
    cur: Any,
    idx: int,
    m: MacroDefinition,
    me: str,
    st: str,
    sa: str,
    pa_ops: frozenset[str],
    jns: list[str],
    drops: list[str],
    d_by: Mapping[str, tuple[str, str]],
    *,
    check_cancelled: Callable[[], None] | None = None,
) -> tuple[str, tuple[str, str] | None]:
    ei = escape_identifier
    rv, nv = ei("__raw_val"), ei("__norm_val")
    cur_expr, cur_d_by = me, d_by.get(m.input_column.lower())
    for seg_i, (is_sib, steps) in enumerate(_split_macro_segments(m)):
        if is_sib:
            c, t, _ = _compile_steps(cur_expr, steps)
            cur_expr, cur_d_by = f"CAST({c} AS {t})", None
        elif any(_step_needs_pyarrow(s, pa_ops) for s in steps):
            dt = ei(f"__dict_{idx}_{seg_i}_{abs(hash(m.id)) % 100000}")
            sq_q = (
                f"SELECT DISTINCT {cur_d_by[1]} AS {rv} FROM {cur_d_by[0]}"  # noqa: S608
                if cur_d_by is not None
                else _distinct_source_sql("", cur_expr, st, sa, rv, jns, {})
            )
            drops.append(f"DROP TABLE IF EXISTS {dt};")
            _stream_pyarrow_dict(cur, dt, sq_q, steps, pa_ops, check_cancelled=check_cancelled)
            jns.append(f"LEFT JOIN {dt} ON ({cur_expr}) IS NOT DISTINCT FROM {dt}.{rv}")
            cur_expr, cur_d_by = f"{dt}.{nv}", (dt, nv)
        else:
            c, t, _ = _compile_steps(cur_expr, steps)
            cur_expr = f"CAST({c} AS {t})"
            if cur_d_by is not None:
                dc, dt_t, _ = _compile_steps(cur_d_by[1], steps)
                cur_d_by = (cur_d_by[0], f"CAST({dc} AS {dt_t})")
    return cur_expr, cur_d_by


def _plan_sql_macro(
    cur: Any | None,
    idx: int,
    m: MacroDefinition,
    me: str,
    st: str,
    sa: str,
    rt: float | None,
    ddls: list[str],
    jns: list[str],
    drops: list[str],
    d_by: dict[str, tuple[str, str]],
) -> str:
    ic, oc, rv, nv = (
        m.input_column.lower(),
        m.output_column.lower(),
        escape_identifier("__raw_val"),
        escape_identifier("__norm_val"),
    )
    en_ops = (normalize_step_type(s.type) for s in m.steps or () if getattr(s, "enabled", True))
    may_pd = _only_raw_val_col(m) and (
        (rt is not None and rt < 0.25) or _has_custom_sql_step(m) or not DISTINCT_EVAL_OPS.isdisjoint(en_ops)
    )
    ce = MacroCompiler.compile(m, rv) if may_pd else ""
    if may_pd and _can_pushdown_distinct(m, ce, rt):
        dt = escape_identifier(f"__dict_{idx}_{abs(hash(m.id)) % 100000}")
        sq = f"({_distinct_source_sql(ic, me, st, sa, rv, jns, d_by)}) AS __dr"
        val_expr = ce if _has_custom_sql_step(m) else f"CASE WHEN {rv} IS NULL THEN NULL ELSE {ce} END"
        ddl = f"CREATE OR REPLACE TEMP TABLE {dt} AS SELECT DISTINCT {rv}, {val_expr} AS {nv} FROM {sq};"  # noqa: S608
        drops.append(f"DROP TABLE IF EXISTS {dt};")
        cur.execute(ddl) if cur is not None else ddls.append(ddl)
        jns.append(f"LEFT JOIN {dt} ON ({me}) IS NOT DISTINCT FROM {dt}.{rv}")
        d_by[oc] = (dt, nv)
        return f"{dt}.{nv}"
    if ic in d_by and _only_raw_val_col(m):
        d_by[oc] = (d_by[ic][0], MacroCompiler.compile(m, d_by[ic][1]))
    else:
        d_by.pop(oc, None)
    return MacroCompiler.compile(m, me)


def _can_stream_norm_parquet(store: Any) -> bool:
    return (
        store is not None
        and not getattr(store, "in_memory", False)
        and callable(getattr(store, "write_parquet_atomic", None))
    )


def _write_norm_parquet(store: Any, cur: Any, src: str, select_sql: str, target_name: str | None = None) -> int | None:
    if not SAFE_IDENTIFIER_REGEX.match(src):
        raise ValueError(f"Invalid source identifier: '{src}'")
    nt = target_name or f"norm_{src}"
    try:
        res = store.write_parquet_atomic(select_sql, store.cache_dir / f"{nt}.parquet", con=cur, mount_view_as=nt)
        return res if isinstance(res, int) else None
    except Exception as e:
        logging.getLogger(__name__).error("Failed to persist norm cache for '%s': %s", src, e)
        if hasattr(store, "cache_dir"):
            for tf in store.cache_dir.glob(f"{nt}.parquet.*.tmp"):
                with suppress(Exception):
                    tf.unlink(missing_ok=True)
        raise


def _build_norm_select_sql(
    source_name: str, raw_columns: Sequence[str], ovw_low: set[str], jns: Sequence[str], drv: Mapping[str, str]
) -> str:
    ei = escape_identifier
    st, sa, rw = ei(f"src_{source_name}"), ei("src"), ei("__row")
    has_row = any(c.lower() == "__row" for c in raw_columns)
    ord_cols = ", ".join(f"{sa}.{ei(c)}" for c in raw_columns)
    ord_sql = f"ORDER BY {ord_cols}" if ord_cols else ""
    rc = f"    {sa}.{rw}" if has_row else f"    row_number() OVER ({ord_sql}) AS {rw}"
    skip = {*ovw_low, "__row"}
    raw_p = (f"    {sa}.{ei(c)}" for c in raw_columns if c.lower() not in skip)
    ps, js = ",\n".join([rc, *raw_p, *drv.values()]), (f"\n{'\n'.join(jns)}" if jns else "")
    return f"SELECT\n{ps}\nFROM {st} AS {sa}{js}"


def _exec_norm_plan(cur: Any, source_name: str, select_sql: str, target_name: str, store: Any) -> int | None:
    if _can_stream_norm_parquet(store):
        return _write_norm_parquet(store, cur, source_name, select_sql, target_name=target_name)
    cur.execute(f"CREATE OR REPLACE TABLE {escape_identifier(target_name)} AS\n{select_sql};")
    return None


def _norm_plan_maps(
    raw_columns: Sequence[str], ord_m: Sequence[MacroDefinition], rts: Mapping[str, float] | None
) -> tuple[dict[str, str], set[str], dict[str, float]]:
    raw_map = {c.lower(): c for c in raw_columns}
    ovw_low = {m.output_column.lower() for m in ord_m}
    rts_ci = {k.lower(): v for k, v in (rts or {}).items()}
    return raw_map, ovw_low, rts_ci


def _run_norm_plan(
    cur: Any | None,
    source_name: str,
    macros: Sequence[MacroDefinition],
    raw_columns: Sequence[str],
    syn: Any = None,
    rts: Mapping[str, float] | None = None,
    *,
    target_table: str | None = None,
    store: Any = None,
    check_cancelled: Callable[[], None] | None = None,
) -> tuple[str, int | None]:
    if not raw_columns:
        raise ValueError("raw_columns must be provided")
    ei, pa_ops = escape_identifier, (_pyarrow_ops_for_cursor(cur) if cur is not None else frozenset[str]())
    ord_m = MacroCompiler.sort_macros_topologically(list(macros))
    nt_name = target_table or f"norm_{source_name}"
    raw_map, ovw_low, rts_ci = _norm_plan_maps(raw_columns, ord_m, rts)
    st, nt, sa = ei(f"src_{source_name}"), ei(nt_name), ei("src")
    ddls, jns, drops, drv, c_main, d_by, syn_cache = (
        list[str](),
        list[str](),
        list[str](),
        dict[str, str](),
        dict[str, str](),
        dict[str, tuple[str, str]](),
        dict[str, dict[str, str]](),
    )
    try:
        for idx, raw_m in enumerate(ord_m):
            m = _resolve_macro_synonyms(raw_m, syn, syn_cache)
            ic_low, oc_low = m.input_column.lower(), m.output_column.lower()
            me, oce = c_main.get(ic_low, f"{sa}.{ei(raw_map.get(ic_low, m.input_column))}"), ei(m.output_column)
            if cur is not None and _macro_needs_pyarrow(m, pa_ops):
                _validate_macro_steps(m)
                ome, next_d_by = _apply_pyarrow_macro(
                    cur, idx, m, me, st, sa, pa_ops, jns, drops, d_by, check_cancelled=check_cancelled
                )
                if next_d_by is not None:
                    d_by[oc_low] = next_d_by
                else:
                    d_by.pop(oc_low, None)
            else:
                ome = _plan_sql_macro(cur, idx, m, me, st, sa, rts_ci.get(ic_low), ddls, jns, drops, d_by)
            drv[oc_low], c_main[oc_low] = f"    {ome} AS {oce}", ome
        select_sql = _build_norm_select_sql(source_name, raw_columns, ovw_low, jns, drv)
        if cur is not None:
            return "", _exec_norm_plan(cur, source_name, select_sql, nt_name, store)
        return "\n\n".join([*ddls, f"CREATE OR REPLACE TABLE {nt} AS\n{select_sql};", *drops]), None
    finally:
        if cur is not None:
            for d in reversed(drops):
                with suppress(Exception):
                    cur.execute(d)


def materialize_table_macros(
    cur: Any,
    source_name: str,
    macros: Sequence[MacroDefinition],
    raw_columns: Sequence[str],
    syn: Any = None,
    rts: Mapping[str, float] | None = None,
    *,
    target_table: str | None = None,
    store: Any = None,
    check_cancelled: Callable[[], None] | None = None,
) -> int | None:
    return _run_norm_plan(
        cur,
        source_name,
        macros,
        raw_columns,
        syn,
        rts,
        target_table=target_table,
        store=store,
        check_cancelled=check_cancelled,
    )[1]


def preview_macro_transformations(
    macro: MacroDefinition, sample_values: Sequence[str | None], con: Any = None, **kw: Any
) -> MacroPreviewResponse:
    if not sample_values:
        return MacroPreviewResponse(input_values=[], output_values=[], rows=[])
    m_res = _resolve_macro_synonyms(macro, kw.get("synonym_store"), {})
    _validate_macro_steps(m_res)
    c = open_ephemeral_duckdb() if con is None else con
    if con is None:
        register_phonetic_udfs(c)
        with suppress(Exception):
            register_sql_macros(c)
    try:
        uniq = list(dict.fromkeys(sample_values))
        raw_tbl = pa.table({"__raw_val": pa.array([None if v is None else str(v) for v in uniq], type=pa.string())})
        enabled = [s for s in (m_res.steps or ()) if getattr(s, "enabled", True)]
        plan, _ = _compile_pyarrow_plan(enabled, _pyarrow_ops_for_cursor(c))
        res_tbl = _eval_plan_on_chunk(c, plan, raw_tbl, mask_nulls=not _has_custom_sql_step(m_res))
        mp = dict(zip(uniq, res_tbl.column("__norm_val").to_pylist(), strict=True))
        outs, rows = list[str | None](), list[MacroPreviewRow]()
        for iv in sample_values:
            ov, si = mp.get(iv), (None if iv is None else str(iv))
            fmt = "[" + ", ".join(f"'{x}'" for x in ov) + "]" if isinstance(ov, list) else str(ov)
            outs.append(so := (None if ov is None else fmt))
            rows.append(MacroPreviewRow(input_value=si, output_value=so))
        return MacroPreviewResponse(input_values=list(sample_values), output_values=outs, rows=rows)
    finally:
        if con is None:
            c.close()


def _cp(ctx: JobContext, s: str, src: str, out: str, c: int, t0: float, d: int, tot: int) -> None:
    ms = max(1, int((time.monotonic() - t0) * 1000))
    ctx.record_checkpoint(s, src, output_path=out, row_count=c, duration_ms=ms, status="done")
    ctx.report_progress(units_done=d, units_total=tot, **({"rows_out": c} if s == "materialize" else {}))


def _sample_distinct_ratios(cur: Any, ste: str, cols: list[str]) -> dict[str, float]:
    if not cols:
        return {}
    with suppress(Exception):
        aggs = ", ".join(f"approx_count_distinct({escape_identifier(c)})" for c in cols)
        row = cur.execute(f"SELECT COUNT(*), {aggs} FROM {ste}").fetchone()  # noqa: S608
        if row and (tot := int(row[0] or 0)) > 0:
            return {c: min(1.0, float(row[i + 1] or 0) / float(tot)) for i, c in enumerate(cols)}
    return {}


def _resolve_norm_inputs(
    cur: Any, src: str, ms: Sequence[MacroDefinition]
) -> tuple[list[str], list[MacroDefinition], dict[str, float]]:
    ste = escape_identifier(f"src_{src}")
    rcols = [str(d[0]) for d in cur.execute(f"DESCRIBE {ste}").fetchall()]
    raw_map = {c.lower(): c for c in rcols}
    av, eff, rts = set(raw_map), list[MacroDefinition](), dict[str, float]()
    for m in MacroCompiler.sort_macros_topologically(list(ms)):
        if m.input_column.lower() in av:
            eff.append(m)
            av.add(m.output_column.lower())
    with suppress(Exception):
        pq = f"SELECT column_name, distinct_count, total_count FROM {escape_identifier(f'profile_{src}')}"  # noqa: S608
        rts = {str(c): float(d) / float(t) for c, d, t in cur.execute(pq).fetchall() if int(t) > 0}
    if not rts and eff:
        raw_inputs = [
            rc for c in dict.fromkeys(m.input_column.lower() for m in eff) if (rc := raw_map.get(c)) is not None
        ]
        rts = _sample_distinct_ratios(cur, ste, raw_inputs)
    return rcols, eff, rts


def _exec_source_norm_sql(
    store: Any,
    cur: Any,
    src: str,
    eff: Sequence[MacroDefinition],
    rcols: Sequence[str],
    syn: Any = None,
    rts: Mapping[str, float] | None = None,
    *,
    check_cancelled: Callable[[], None] | None = None,
) -> int:
    nt, nte = f"norm_{src}", escape_identifier(f"norm_{src}")
    if not _can_stream_norm_parquet(store):
        with suppress(Exception):
            cur.execute(f"DROP VIEW IF EXISTS {nte};")
    try:
        streamed_rows = materialize_table_macros(
            cur, src, eff, rcols, syn, rts, store=store, check_cancelled=check_cancelled
        )
    except Exception:
        with suppress(Exception):
            cur.execute(f"DROP TABLE IF EXISTS {nte}; DROP VIEW IF EXISTS {nte};")
            qs = "SELECT table_name FROM information_schema.tables WHERE starts_with(table_name, '__dict_')"
            for (tn,) in cur.execute(qs).fetchall():
                cur.execute(f"DROP TABLE IF EXISTS {escape_identifier(tn)};")
        raise
    if isinstance(streamed_rows, int):
        nc = streamed_rows
    else:
        nr = cur.execute(f"SELECT COUNT(*) FROM {nte}").fetchone()  # noqa: S608
        nc = int(nr[0]) if nr else 0
    if callable(upd := getattr(store, "update_table_count", None)):
        upd(nt, nc)
    invalidate_tf_cache(cur, None if getattr(store, "in_memory", False) else getattr(store, "cache_dir", None))
    return nc


def materialize_source_norm(store: Any, cur: Any, src: str, macros: Sequence[MacroDefinition], syn: Any = None) -> int:
    rcols, eff, rts = _resolve_norm_inputs(cur, src, macros)
    return _exec_source_norm_sql(store, cur, src, eff, rcols, syn, rts)


def _norm_one(ctx: JobContext, cur: Any, src: str, ms: Any, syn: Any, b: int, tot: int) -> int:
    t0, st, nt = time.monotonic(), f"src_{src}", f"norm_{src}"
    ste, nte = escape_identifier(st), escape_identifier(nt)
    try:
        r0 = cur.execute(f"SELECT COUNT(*) FROM {ste}").fetchone()  # noqa: S608
        ctx.store.update_table_count(st, cnt := (int(r0[0]) if r0 else 0))
    except Exception as e:
        raise RuntimeError(f"Failed to query source view/table '{st}': {e}") from e
    _cp(ctx, "init", src, "", cnt, t0, b + 1, tot)
    ctx.check_cancelled()
    t1 = time.monotonic()
    rcols, eff, rts = _resolve_norm_inputs(cur, src, ms)
    for m in eff:
        _validate_macro_steps(m)
    _cp(ctx, "compile", src, "", cnt, t1, b + 2, tot)
    ctx.check_cancelled()
    if ctx.is_checkpoint_done("materialize", src):
        with suppress(Exception):
            if (tc := cur.execute(f"SELECT count(*) FROM {nte}").fetchone()) is not None:  # noqa: S608
                ctx.store.update_table_count(nt, nc := int(tc[0]))
                ctx.report_progress(b + 3, tot, rows_out=nc)
                return nc
    t2 = time.monotonic()
    nc = _exec_source_norm_sql(ctx.store, cur, src, eff, rcols, syn, rts, check_cancelled=ctx.check_cancelled)
    ctx.check_cancelled()
    _cp(ctx, "materialize", src, nt, nc, t2, b + 3, tot)
    return nc


def _resolve_normalize_targets(sn: Any, cfg: Mapping[str, Any]) -> list[str]:
    srcs = [s for s in (cfg.get("sources") or []) if isinstance(s, dict) and s.get("name")]
    ns = [str(s["name"]) for s in srcs]
    if not sn:
        if not ns:
            raise ValueError("No source_name provided")
        return ns
    sname = str(sn)
    if ns[1:] and resolve_link_type(cfg, len(ns)) != "dedupe_only" and sname in ns:
        return ns
    inc = [str(s["name"]) for s in srcs[1:] if s.get("incremental_delta")]
    if ns and inc and sname in {ns[0], *inc}:
        return [ns[0], *inc]
    return [sname]


def run_normalize_job(ctx: JobContext) -> None:
    ctx.check_cancelled()
    cfg = ctx.store.read_config()
    ts = _resolve_normalize_targets(ctx.params.get("source_name"), cfg)
    mr = (cfg.get("macros") or []) if (m0 := ctx.params.get("macros")) is None else m0
    ms = [MacroDefinition(**m) if isinstance(m, dict) else m for m in mr]
    tot = 3 * len(ts)
    rows = 0
    with ctx.get_duckdb_cursor() as cur:
        syn = SynonymStore(ctx.store)
        for i, s in enumerate(ts):
            rows += _norm_one(ctx, cur, s, ms, syn, i * 3, tot)
        with suppress(Exception):
            rsn = f"Normalized {', '.join(ts)} materialized ({rows} rows)"
            ctx.store.mark_stage_done("normalize", invalidate_downstream=True, reason=rsn)


def submit_normalize_job(job_manager: Any, store: Any, source_name: Any, macros: Any = None) -> str:
    p: dict[str, Any] = {} if source_name is None else {"source_name": source_name}
    if macros is not None:
        p["macros"] = [m.model_dump() for m in macros]
    jid = job_manager.submit_job(store=store, kind="normalize", params=p, runner=run_normalize_job)
    return str(jid)
