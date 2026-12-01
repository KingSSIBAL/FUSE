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

import duckdb
import pyarrow as pa
import sqlglot
from sqlglot import exp

from fused_engine.libraries import SynonymStore, compile_nfkc_sql, compile_synonym_replace_sql
from fused_engine.schemas import JobContext, MacroDefinition, MacroPreviewResponse, MacroPreviewRow
from fused_engine.sqlutil import SAFE_IDENTIFIER_REGEX, escape_identifier, invalidate_tf_cache, register_sql_macros, resolve_link_type, resolve_project_seed, sql_str, validate_where_clause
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
NON_SPILLABLE_FUNCS: set[str] = set(re.findall(r"\S+", "list string_agg group_concat array_agg list_sort list_transform list_filter array_sort array_filter transform pivot"))


def escape_literal(val: Any) -> str:
    return "NULL" if val is None else sql_str(str(val))


def _b(v: Any, d: bool = False) -> bool:
    s = ("1" if d else "") if v is None else str(v).strip().lower()
    return v if isinstance(v, bool) else s in ("true", "1", "yes", "t", "on")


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
    fb = [f"TRY_STRPTIME({ce}, {escape_literal(f)})::DATE" for f in ("%m/%d/%Y", "%d/%m/%Y", "%d-%m-%Y", "%Y/%m/%d") if f not in fs]
    bs = [*(f"TRY_STRPTIME({ce}, {escape_literal(f)})::DATE" for f in fs), f"TRY_CAST({ce} AS DATE)", *fb]
    return f"STRFTIME(COALESCE({', '.join(bs)}), '%Y-%m-%d')"


def _g1_null_if(e: str, ce: str, p: dict[str, Any]) -> str:
    raw_v = p.get("values")
    rv = [] if raw_v is None else raw_v
    vs = list(rv) if isinstance(rv, (list, tuple)) else ([""] if rv == "" else [])
    if isinstance(rv, str) and rv:
        vs = ["" if (s := v.strip()) in ('""', "''") else s for v in rv.split(",")]
    return f"CASE WHEN {ce} IN ({', '.join(map(escape_literal, vs))}) THEN NULL ELSE {e} END" if vs else e


def _g1(k: str, e: str, p: dict[str, Any]) -> str:
    ce = f"CAST({e} AS VARCHAR)"
    el = escape_literal
    if k == "trim":
        sd = str(p.get("side") or "both").lower()
        ch = p.get("characters")
        fn = "LTRIM" if sd in _SIDES[1:4] else ("RTRIM" if sd in _SIDES[4:] else "TRIM")
        return f"{fn}({e}{f', {el(ch)}' if ch else ''})"
    if k == "collapse_whitespace":
        tg = f"TRIM({ce})" if _b(p.get("strip_edges"), True) else ce
        return f"REGEXP_REPLACE({tg}, '\\s+', {el(p.get('replacement') or ' ')}, 'g')"
    if k == "regex_replace":
        return f"REGEXP_REPLACE({ce}, {el(p.get('pattern') or '')}, {el(p.get('replacement') or '')}, {el(p.get('flags') or 'g')})"
    if k == "regex_extract":
        g = int(p.get("group") or p.get("group_index") or 0)
        return f"REGEXP_EXTRACT({ce}, {el(p.get('pattern') or '')}, {g})"
    if k == "date_iso":
        return _g1_date_iso(ce, p)
    if k == "token_sort":
        rp = f"REGEXP_REPLACE(TRIM({e}), '[^\\p{{L}}\\p{{N}}\\s]', ' ', 'g')"
        s = rp if _b(p.get("strip_punctuation")) else f"TRIM({e})"
        s = f"LOWER({s})" if _b(p.get("to_lower")) else s
        return f"array_to_string(list_sort(str_split(TRIM(REGEXP_REPLACE({s}, '\\s+', ' ', 'g')), ' ')), ' ')"
    if k == "null_if":
        return _g1_null_if(e, ce, p)
    sq = str(p.get("sql_expression") or p.get("expression") or "{col}")
    validate_where_clause(sq.replace("{col}", "1").replace("{}", "1"))
    return sq.replace("{col}", e).replace("{}", e)


def _mk_fn(k: str) -> Callable[[str, dict[str, Any]], str]:
    return lambda e, p: _g1(k, e, p)


_NFKC_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200d\ufeff]")
_PYARROW_ALWAYS_OPS: frozenset[str] = frozenset({"nfkc", "phone_e164"})
_PYARROW_FALLBACK_OPS: frozenset[str] = frozenset({"double_metaphone", "soundex"})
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
    "substring": lambda e, p: f"SUBSTR({e}, {int(p.get('start') or 1)}, {100 if p.get('length') is None else int(p['length'])})",
    "double_metaphone": lambda e, p: _DM.format(e, "" if is_array_step("dmeta", p) else "[1]"),
    "email_rfc5321": lambda e, p: _EM.format(e) if _b(p.get("strip_tag")) else f"LOWER(TRIM({e}))",
    **{k: _mk_fn(k) for k in _REM.split()},
}


def _apply_nfkc(val: Any) -> str | None:
    return None if val is None else _NFKC_ZERO_WIDTH_RE.sub("", unicodedata.normalize("NFKC", str(val))).strip()


def _apply_pyarrow_step(step_type: str, params: dict[str, Any], vals: list[Any]) -> pa.Array:
    if step_type == "nfkc":
        return pa.array([_apply_nfkc(v) for v in vals], type=pa.string())
    if step_type == "phone_e164":
        cc = str(params.get("country") or "")
        return pa.array([_format_phone_e164(None if v is None else str(v), cc) for v in vals], type=pa.string())
    if step_type == "soundex":
        return pa.array([soundex(None if v is None else str(v)) for v in vals], type=pa.string())
    if is_array_step("double_metaphone", params):
        return pa.array([double_metaphone(v) for v in vals], type=pa.list_(pa.string()))
    return pa.array([(dm[0] if (dm := double_metaphone(v)) else None) for v in vals], type=pa.string())


def _has_duckdb_fn(cur: Any, name: str) -> bool:
    with suppress(Exception):
        return cur.execute("SELECT 1 FROM duckdb_functions() WHERE function_name = ? LIMIT 1", [name]).fetchone() is not None
    return False


def _pyarrow_ops_for_cursor(cur: Any) -> frozenset[str]:
    missing = {op for op in _PYARROW_FALLBACK_OPS if not _has_duckdb_fn(cur, op)}
    return _PYARROW_ALWAYS_OPS | missing


def _macro_needs_pyarrow(m: MacroDefinition, pa_ops: frozenset[str]) -> bool:
    return any(normalize_step_type(s.type) in pa_ops for s in (m.steps or ()) if getattr(s, "enabled", True))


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
    bounds = (("group", 0), ("group_index", 0)) if n == "regex_extract" else ((("start", 1), ("length", 0)) if n == "substring" else ())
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
            sq = str(p.get("sql_expression") or p.get("expression") or "{col}").replace("{col}", '"__raw_val"').replace("{}", '"__raw_val"')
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
        ch.setdefault(m.output_column, []).append(i)
    for col, ms in ch.items():
        # Order out-of-place producers before in-place modifiers for each output column.
        ordered_ms = sorted(ms, key=lambda idx: macros[idx].input_column == col)
        ch[col] = ordered_ms
        for a, b in pairwise(ordered_ms):
            if a != b and a not in deps[b]:
                deps[b].append(a)
    for i, m in enumerate(macros):
        ms = ch.get(m.input_column, [])
        if not ms:
            continue
        bf = [x for x in ms if x < i]
        alt = ms[-1] if m.output_column != m.input_column and ms[-1] != i else None
        target = bf[-1] if bf else alt
        if target is not None and target not in deps[i]:
            deps[i].append(target)
    return deps


class MacroCompiler:
    @classmethod
    def _compile_step(cls, step_type: str, expr: str, params: dict[str, Any] | None = None, synonym_store: Any = None) -> tuple[str, bool]:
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
        cur, arr = column_identifier or escape_identifier(macro.input_column), False
        prev_type: str | None = None
        for st in (s for s in macro.steps or () if getattr(s, "enabled", True)):
            if arr:
                raise ValueError(f"Cannot chain step '{st.type}' after array-producing step '{prev_type}'")
            cur, arr = cls._compile_step(st.type, cur, st.params, synonym_store)
            prev_type = st.type
        if arr and macro.output_column.strip().lower() == macro.input_column.strip().lower():
            raise ValueError(f"Array-producing step '{prev_type}' cannot overwrite column '{macro.input_column}' in-place; use a derived output_column (e.g. '{macro.input_column}_dmeta') or set return_mode='primary'.")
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
    def compile_table_materialization_sql(cls, source_name: str, macros: Any, raw_columns: Any = None, *a: Any, **kw: Any) -> str:
        if not raw_columns:
            raise ValueError("raw_columns must be provided")
        ei, syn = escape_identifier, (a[0] if a else kw.get("synonym_store"))
        rts = (a[1] if a[1:] else kw.get("distinct_ratios")) or {}
        ord_m = cls.sort_macros_topologically(macros)
        ovw, st = {m.output_column for m in ord_m} & set(raw_columns), ei(f"src_{source_name}")
        nt = ei(kw.get("target_table") or f"norm_{source_name}")
        sa, rv, nv = map(ei, ("src", "__raw_val", "__norm_val"))
        ddls, jns, drops, drv = list[str](), list[str](), list[str](), dict[str, str]()
        c_src, c_main, d_by = dict[str, str](), dict[str, str](), dict[str, tuple[str, str]]()
        for idx, m in enumerate(ord_m):
            ic, oc = m.input_column, m.output_column
            ice, oce = ei(ic), ei(oc)
            se, me = c_src.get(ic, ice), c_main.get(ic, f"{sa}.{ice}")
            inl, rt, ce = cls.compile(m, se, syn), rts.get(ic), cls.compile(m, rv, syn)
            if _can_pushdown_distinct(m, ce, rt):
                dt = ei(f"__dict_{idx}_{abs(hash(m.id)) % 100000}")
                sq = f"(SELECT DISTINCT {d_by[ic][1]} AS {rv} FROM {d_by[ic][0]}) AS __dr" if ic in d_by else f"(SELECT DISTINCT {se} AS {rv} FROM {st}) AS __dr"
                val_expr = ce if _has_custom_sql_step(m) else f"CASE WHEN {rv} IS NULL THEN NULL ELSE {ce} END"
                ddls.append(f"CREATE OR REPLACE TEMP TABLE {dt} AS SELECT DISTINCT {rv}, {val_expr} AS {nv} FROM {sq};")
                jns.append(f"LEFT JOIN {dt} ON {me} IS NOT DISTINCT FROM {dt}.{rv}")
                drops.append(f"DROP TABLE IF EXISTS {dt};")
                ome, d_by[oc] = f"{dt}.{nv}", (dt, nv)
            else:
                if ic in d_by and _only_raw_val_col(m):
                    d_by[oc] = (d_by[ic][0], cls.compile(m, d_by[ic][1], syn))
                else:
                    d_by.pop(oc, None)
                ome = cls.compile(m, me, syn)
            drv[oce], c_src[oc], c_main[oc] = f"    {ome} AS {oce}", inl, ome
        rw = ei("__row")
        rc = f"    {sa}.{rw}" if "__row" in raw_columns else f"    row_number() OVER () AS {rw}"
        raw_p = (f"    {sa}.{ei(c)}" for c in raw_columns if c not in {*ovw, "__row"})
        ps, js = ",\n".join([rc, *raw_p, *drv.values()]), (f"\n{'\n'.join(jns)}" if jns else "")
        body = f"CREATE OR REPLACE TABLE {nt} AS\nSELECT\n{ps}\nFROM {st} AS {sa}{js};"
        return "\n\n".join([*ddls, body, *drops])


def _eval_sql_run_arrow(cur: Any, tbl: pa.Table, steps: list[Any], synonym_store: Any) -> pa.Table:
    expr, arr = '"__cur_val"', False
    for st in steps:
        expr, arr = MacroCompiler._compile_step(st.type, expr, st.params, synonym_store)
    cast_t = "VARCHAR[]" if arr else "VARCHAR"
    reg = f"__fuse_pa_{uuid.uuid4().hex[:10]}"
    cur.register(reg, tbl)
    try:
        return cur.execute(f'SELECT "__raw_val", CAST({expr} AS {cast_t}) AS "__cur_val" FROM {escape_identifier(reg)}').to_arrow_table()
    finally:
        with suppress(Exception):
            cur.unregister(reg)


def _eval_macro_distinct_pyarrow(cur: Any, macro: MacroDefinition, raw_vals_tbl: pa.Table, synonym_store: Any, pa_ops: frozenset[str]) -> pa.Table:
    MacroCompiler.compile(macro, synonym_store=synonym_store)
    enabled = [s for s in (macro.steps or ()) if getattr(s, "enabled", True)]
    tbl = pa.table({"__raw_val": raw_vals_tbl.column("__raw_val"), "__cur_val": raw_vals_tbl.column("__raw_val")})
    sql_run: list[Any] = []
    for st in enabled:
        nt = normalize_step_type(st.type)
        if nt in pa_ops:
            if sql_run:
                tbl = _eval_sql_run_arrow(cur, tbl, sql_run, synonym_store)
                sql_run = []
            out_arr = _apply_pyarrow_step(nt, dict(st.params or {}), tbl.column("__cur_val").to_pylist())
            tbl = pa.table({"__raw_val": tbl.column("__raw_val"), "__cur_val": out_arr})
        else:
            sql_run.append(st)
    if sql_run or not enabled:
        tbl = _eval_sql_run_arrow(cur, tbl, sql_run, synonym_store)
    if not _has_custom_sql_step(macro):
        cur_col = tbl.column("__cur_val")
        masked = [None if r is None else v for r, v in zip(tbl.column("__raw_val").to_pylist(), cur_col.to_pylist(), strict=True)]
        return pa.table({"__raw_val": tbl.column("__raw_val"), "__norm_val": pa.array(masked, type=cur_col.type)})
    return pa.table({"__raw_val": tbl.column("__raw_val"), "__norm_val": tbl.column("__cur_val")})


def _materialize_dict_arrow(cur: Any, dt: str, dict_tbl: pa.Table) -> None:
    reg = f"__fuse_dict_{uuid.uuid4().hex[:10]}"
    cur.register(reg, dict_tbl)
    try:
        cur.execute(f'CREATE OR REPLACE TEMP TABLE {dt} AS SELECT "__raw_val", "__norm_val" FROM {escape_identifier(reg)};')
    finally:
        with suppress(Exception):
            cur.unregister(reg)


def _is_sibling_custom_sql(st: Any) -> bool:
    if normalize_step_type(st.type) != "custom_sql":
        return False
    probe = MacroDefinition(id="_sib", name="_sib", input_column="_c", output_column="_c", steps=[st])
    return not _only_raw_val_col(probe)


def _distinct_source_sql(ic: str, me: str, st: str, sa: str, rv: str, jns: Sequence[str], d_by: Mapping[str, tuple[str, str]]) -> str:
    if ic in d_by:
        return f"SELECT DISTINCT {d_by[ic][1]} AS {rv} FROM {d_by[ic][0]}"
    js = f"\n{'\n'.join(jns)}" if jns else ""
    return f"SELECT DISTINCT {me} AS {rv} FROM {st} AS {sa}{js}"


def _split_macro_segments(m: MacroDefinition) -> list[tuple[bool, list[Any]]]:
    segs: list[tuple[bool, list[Any]]] = []
    buf: list[Any] = []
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


def _compile_steps_cast(expr: str, steps: list[Any], syn: Any) -> str:
    cur, arr = expr, False
    for st in steps:
        cur, arr = MacroCompiler._compile_step(st.type, cur, st.params, syn)
    return f"CAST({cur} AS {'VARCHAR[]' if arr else 'VARCHAR'})"


def _apply_pyarrow_macro(cur: Any, idx: int, m: MacroDefinition, me: str, st: str, sa: str, syn: Any, pa_ops: frozenset[str], jns: list[str], drops: list[str], d_by: Mapping[str, tuple[str, str]]) -> tuple[str, tuple[str, str] | None]:
    ei = escape_identifier
    rv, nv = ei("__raw_val"), ei("__norm_val")
    cur_expr, cur_d_by = me, d_by.get(m.input_column)
    for seg_i, (is_sib, steps) in enumerate(_split_macro_segments(m)):
        if is_sib:
            cur_expr, cur_d_by = _compile_steps_cast(cur_expr, steps, syn), None
            continue
        sub_m = MacroDefinition(id=m.id, name=m.name, input_column=m.input_column, output_column=f"{m.output_column}__s{seg_i}", steps=steps)
        if _macro_needs_pyarrow(sub_m, pa_ops):
            dt = ei(f"__dict_{idx}_{seg_i}_{abs(hash(m.id)) % 100000}")
            sq_q = f"SELECT DISTINCT {cur_d_by[1]} AS {rv} FROM {cur_d_by[0]}" if cur_d_by is not None else _distinct_source_sql("", cur_expr, st, sa, rv, jns, {})
            _materialize_dict_arrow(cur, dt, _eval_macro_distinct_pyarrow(cur, sub_m, cur.execute(sq_q).to_arrow_table(), syn, pa_ops))
            jns.append(f"LEFT JOIN {dt} ON ({cur_expr}) IS NOT DISTINCT FROM {dt}.{rv}")
            drops.append(f"DROP TABLE IF EXISTS {dt};")
            cur_expr, cur_d_by = f"{dt}.{nv}", (dt, nv)
        else:
            cur_expr = _compile_steps_cast(cur_expr, steps, syn)
            cur_d_by = (cur_d_by[0], _compile_steps_cast(cur_d_by[1], steps, syn)) if cur_d_by is not None else None
    return cur_expr, cur_d_by


def _materialize_table_pyarrow(cur: Any, source_name: str, macros: Sequence[MacroDefinition], raw_columns: Sequence[str], syn: Any = None, rts: Mapping[str, float] | None = None, *, target_table: str | None = None) -> None:
    pa_ops = _pyarrow_ops_for_cursor(cur)
    if not any(_macro_needs_pyarrow(m, pa_ops) for m in macros):
        cur.execute(MacroCompiler.compile_table_materialization_sql(source_name, list(macros), list(raw_columns), syn, dict(rts or {}), target_table=target_table))
        return
    ei = escape_identifier
    ord_m = MacroCompiler.sort_macros_topologically(list(macros))
    ovw, st, nt = {m.output_column for m in ord_m} & set(raw_columns), ei(f"src_{source_name}"), ei(target_table or f"norm_{source_name}")
    sa, rv, nv = map(ei, ("src", "__raw_val", "__norm_val"))
    jns, drops, drv = list[str](), list[str](), dict[str, str]()
    c_main, d_by = dict[str, str](), dict[str, tuple[str, str]]()
    try:
        for idx, m in enumerate(ord_m):
            ic, oc = m.input_column, m.output_column
            me, oce = c_main.get(ic, f"{sa}.{ei(ic)}"), ei(oc)
            rt, ce = (rts or {}).get(ic), MacroCompiler.compile(m, rv, syn)
            if _macro_needs_pyarrow(m, pa_ops):
                ome, next_d_by = _apply_pyarrow_macro(cur, idx, m, me, st, sa, syn, pa_ops, jns, drops, d_by)
                if next_d_by is not None:
                    d_by[oc] = next_d_by
                else:
                    d_by.pop(oc, None)
            elif _can_pushdown_distinct(m, ce, rt):
                dt = ei(f"__dict_{idx}_{abs(hash(m.id)) % 100000}")
                sq = f"({_distinct_source_sql(ic, me, st, sa, rv, jns, d_by)}) AS __dr"
                val_expr = ce if _has_custom_sql_step(m) else f"CASE WHEN {rv} IS NULL THEN NULL ELSE {ce} END"
                cur.execute(f"CREATE OR REPLACE TEMP TABLE {dt} AS SELECT DISTINCT {rv}, {val_expr} AS {nv} FROM {sq};")
                jns.append(f"LEFT JOIN {dt} ON ({me}) IS NOT DISTINCT FROM {dt}.{rv}")
                drops.append(f"DROP TABLE IF EXISTS {dt};")
                ome, d_by[oc] = f"{dt}.{nv}", (dt, nv)
            else:
                if ic in d_by and _only_raw_val_col(m):
                    d_by[oc] = (d_by[ic][0], MacroCompiler.compile(m, d_by[ic][1], syn))
                else:
                    d_by.pop(oc, None)
                ome = MacroCompiler.compile(m, me, syn)
            drv[oce], c_main[oc] = f"    {ome} AS {oce}", ome
        rw = ei("__row")
        rc = f"    {sa}.{rw}" if "__row" in raw_columns else f"    row_number() OVER () AS {rw}"
        raw_p = (f"    {sa}.{ei(c)}" for c in raw_columns if c not in {*ovw, "__row"})
        ps, js = ",\n".join([rc, *raw_p, *drv.values()]), (f"\n{'\n'.join(jns)}" if jns else "")
        cur.execute(f"CREATE OR REPLACE TABLE {nt} AS\nSELECT\n{ps}\nFROM {st} AS {sa}{js};")
    finally:
        for d in drops:
            with suppress(Exception):
                cur.execute(d)


def preview_macro_transformations(macro: MacroDefinition, sample_values: Sequence[str | None], con: Any = None, **kw: Any) -> MacroPreviewResponse:
    if not sample_values:
        return MacroPreviewResponse(input_values=[], output_values=[], rows=[])
    syn = kw.get("synonym_store")
    MacroCompiler.compile(macro, "val", syn)
    c = duckdb.connect(":memory:") if con is None else con
    if con is None:
        register_phonetic_udfs(c)
        with suppress(Exception):
            register_sql_macros(c)
    try:
        uniq = list(dict.fromkeys(sample_values))
        raw_tbl = pa.table({"__raw_val": pa.array([None if v is None else str(v) for v in uniq], type=pa.string())})
        res_tbl = _eval_macro_distinct_pyarrow(c, macro, raw_tbl, syn, _pyarrow_ops_for_cursor(c))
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


def _sample_distinct_ratios(cur: Any, ste: str, cols: list[str], seed: int = 42) -> dict[str, float]:
    del seed
    if not cols:
        return {}
    with suppress(Exception):
        aggs = ", ".join(f"approx_count_distinct({escape_identifier(c)})" for c in cols)
        row = cur.execute(f"SELECT COUNT(*), {aggs} FROM {ste}").fetchone()
        if row and (tot := int(row[0] or 0)) > 0:
            return {c: min(1.0, float(row[i + 1] or 0) / float(tot)) for i, c in enumerate(cols)}
    return {}


def _resolve_norm_inputs(cur: Any, src: str, ms: Sequence[MacroDefinition], seed: int = 42) -> tuple[list[str], list[MacroDefinition], dict[str, float]]:
    ste = escape_identifier(f"src_{src}")
    rcols = [str(d[0]) for d in cur.execute(f"DESCRIBE {ste}").fetchall()]
    av, eff, rts = set(rcols), list[MacroDefinition](), dict[str, float]()
    for m in MacroCompiler.sort_macros_topologically(list(ms)):
        if m.input_column in av:
            eff.append(m)
            av.add(m.output_column)
    with suppress(Exception):
        pq = f"SELECT column_name, distinct_count, total_count FROM {escape_identifier(f'profile_{src}')}"
        rts = {str(c): float(d) / float(t) for c, d, t in cur.execute(pq).fetchall() if int(t) > 0}
    if not rts and eff:
        raw_inputs = [c for c in dict.fromkeys(m.input_column for m in eff) if c in rcols]
        rts = _sample_distinct_ratios(cur, ste, raw_inputs, seed)
    return rcols, eff, rts


def _prepare_source_norm(cur: Any, src: str, ms: Sequence[MacroDefinition], syn: Any, seed: int = 42) -> tuple[str, int]:
    rcols, eff, rts = _resolve_norm_inputs(cur, src, ms, seed=seed)
    return MacroCompiler.compile_table_materialization_sql(src, eff, rcols, syn, rts), len(rcols)


def persist_normalized_table(store: Any, cur: Any, src: str) -> None:
    if not SAFE_IDENTIFIER_REGEX.match(src):
        raise ValueError(f"Invalid source identifier: '{src}'")
    if getattr(store, "in_memory", False):
        return
    nt, nte = f"norm_{src}", escape_identifier(f"norm_{src}")
    try:
        cols = [escape_identifier(str(d[0])) for d in cur.execute(f"DESCRIBE {nte}").fetchall()]
        store.write_parquet_atomic(f"SELECT {', '.join(cols)} FROM {nte}", store.cache_dir / f"{nt}.parquet", con=cur, mount_view_as=nt)
    except Exception as e:
        logging.getLogger(__name__).error("Failed to persist norm cache for '%s': %s", src, e)
        if hasattr(store, "cache_dir"):
            for tf in store.cache_dir.glob(f"{nt}.parquet.*.tmp"):
                with suppress(Exception):
                    tf.unlink(missing_ok=True)
        raise


def _exec_source_norm_sql(store: Any, cur: Any, src: str, sql_or_exec: str | Callable[[], None]) -> int:
    nt, nte = f"norm_{src}", escape_identifier(f"norm_{src}")
    with suppress(Exception):
        cur.execute(f"DROP VIEW IF EXISTS {nte};")
    try:
        if callable(sql_or_exec):
            sql_or_exec()
        else:
            cur.execute(sql_or_exec)
    except Exception:
        with suppress(Exception):
            cur.execute(f"DROP TABLE IF EXISTS {nte}; DROP VIEW IF EXISTS {nte};")
            qs = "SELECT table_name FROM information_schema.tables WHERE starts_with(table_name, '__dict_')"
            for (tn,) in cur.execute(qs).fetchall():
                cur.execute(f"DROP TABLE IF EXISTS {escape_identifier(tn)};")
        raise
    nr = cur.execute(f"SELECT COUNT(*) FROM {nte}").fetchone()
    nc = int(nr[0]) if nr else 0
    if callable(upd := getattr(store, "update_table_count", None)):
        upd(nt, nc)
    persist_normalized_table(store, cur, src)
    invalidate_tf_cache(cur, None if getattr(store, "in_memory", False) else getattr(store, "cache_dir", None))
    return nc


def materialize_source_norm(store: Any, cur: Any, src: str, macros: Sequence[MacroDefinition], syn: Any = None) -> int:
    seed = resolve_project_seed(store.read_config() if callable(getattr(store, "read_config", None)) else None)
    rcols, eff, rts = _resolve_norm_inputs(cur, src, macros, seed=seed)
    return _exec_source_norm_sql(store, cur, src, lambda: _materialize_table_pyarrow(cur, src, eff, rcols, syn, rts))


def _norm_one(ctx: JobContext, cur: Any, src: str, ms: Any, syn: Any, b: int, tot: int) -> int:
    t0, st, nt = time.monotonic(), f"src_{src}", f"norm_{src}"
    ste, nte = escape_identifier(st), escape_identifier(nt)
    try:
        r0 = cur.execute(f"SELECT COUNT(*) FROM {ste}").fetchone()
        ctx.store.update_table_count(st, cnt := (int(r0[0]) if r0 else 0))
    except Exception as e:
        raise RuntimeError(f"Failed to query source view/table '{st}': {e}") from e
    _cp(ctx, "init", src, "", cnt, t0, b + 1, tot)
    ctx.check_cancelled()
    t1 = time.monotonic()
    seed = resolve_project_seed(ctx.store.read_config() if callable(getattr(ctx.store, "read_config", None)) else None)
    rcols, eff, rts = _resolve_norm_inputs(cur, src, ms, seed=seed)
    for m in eff:
        MacroCompiler.compile(m, synonym_store=syn)
    _cp(ctx, "compile", src, "", cnt, t1, b + 2, tot)
    ctx.check_cancelled()
    if ctx.is_checkpoint_done("materialize", src):
        with suppress(Exception):
            if (tc := cur.execute(f"SELECT count(*) FROM {nte}").fetchone()) is not None:
                ctx.store.update_table_count(nt, nc := int(tc[0]))
                ctx.report_progress(b + 3, tot, rows_out=nc)
                return nc
    t2 = time.monotonic()
    nc = _exec_source_norm_sql(ctx.store, cur, src, lambda: _materialize_table_pyarrow(cur, src, eff, rcols, syn, rts))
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
