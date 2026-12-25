"""Normalization macro step registry, validation, SQL compilation, and dependency ordering."""

from __future__ import annotations

import re
import sys
from contextlib import suppress
from graphlib import CycleError, TopologicalSorter
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import sqlglot
from sqlglot import exp

from fused_engine.libraries import compile_nfkc_sql, compile_synonym_replace_sql
from fused_engine.normalize.dba import compile_strip_dba_sql
from fused_engine.normalize.org_signature import ORG_SIMHASH_STEP, validate_org_simhash_params
from fused_engine.sqlutil import escape_identifier, sql_str, validate_where_clause

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from fused_engine.schemas import MacroDefinition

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
    "rfc5321:email_rfc5321|strip_dba:strip_dba_boilerplate|dba_strip:strip_dba_boilerplate|"
    "idf_rare_tokens:rare_token_idf|b1_idf:rare_token_idf|"
    "simhash_128:org_simhash_128|s2_br:org_simhash_128"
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
_NFKC_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200d\ufeff]")
_PYARROW_ALWAYS_OPS: frozenset[str] = frozenset({"nfkc", "phone_e164", "synonym_replace"})
_PYARROW_FALLBACK_OPS: frozenset[str] = frozenset({"double_metaphone", "soundex"})
_PYARROW_BATCH_SIZE: int = 65_536


def _pkg_attr(name: str, default: Any) -> Any:
    return getattr(sys.modules.get("fused_engine.normalize"), name, default)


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
    nt = normalize_step_type(step_type)
    if nt == "rare_token_idf":
        return True
    rm = str((params or {}).get("return_mode") or "array").lower()
    return nt == "double_metaphone" and rm != "primary"


def _is_struct_step(step_type: str) -> bool:
    return normalize_step_type(step_type) == ORG_SIMHASH_STEP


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


_PH, _DM = "fuse_phone_e164(CAST({} AS VARCHAR), {})", "fuse_double_metaphone({}){}"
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
    "strip_dba_boilerplate": compile_strip_dba_sql,
    "rare_token_idf": lambda e, _p: (
        f"CASE WHEN ({e}) IS NULL THEN CAST(NULL AS VARCHAR[]) ELSE CAST([] AS VARCHAR[]) END"
    ),
    "org_simhash_128": lambda e, _p: (
        f"CASE WHEN ({e}) IS NULL THEN CAST(NULL AS STRUCT(lo UBIGINT, hi UBIGINT)) "
        "ELSE {'lo': CAST(0 AS UBIGINT), 'hi': CAST(0 AS UBIGINT)} END"
    ),
    **{k: _mk_fn(k) for k in _REM.split()},
}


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


def _validate_special_step_params(n: str, p: dict[str, Any]) -> None:
    if n == "rare_token_idf":
        from fused_engine.normalize.rare_tokens import validate_rare_token_idf_params

        validate_rare_token_idf_params(p)
    elif n == ORG_SIMHASH_STEP:
        validate_org_simhash_params(p)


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
    _validate_special_step_params(n, p)


def _has_non_spillable_or_heavy_op(m: MacroDefinition, expr: str) -> bool:
    en = (normalize_step_type(s.type) for s in m.steps or () if getattr(s, "enabled", True))
    if not DISTINCT_EVAL_OPS.isdisjoint(en):
        return True
    with suppress(Exception):
        a = sqlglot.parse_one(expr, read="duckdb")
        fs = [(f.name if isinstance(f, exp.Anonymous) else f.sql_name()).lower() for f in a.find_all(exp.Func)]
        ag = a.find(exp.AggFunc, exp.Pivot, exp.ArraySort, exp.ArrayFilter, exp.Transform)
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


def _terminal_step_kind(nt: str, params: dict[str, Any] | None) -> str | None:
    if is_array_step(nt, params):
        return "array"
    return "signature" if _is_struct_step(nt) else None


def _raise_inplace_terminal_error(terminal_kind: str, prev_type: str, input_col: str) -> None:
    if terminal_kind == "signature":
        raise ValueError(
            f"Signature step '{prev_type}' cannot overwrite column '{input_col}' in-place; "
            f"use a derived output_column (e.g. '{input_col}_s2br')."
        )
    is_rt = normalize_step_type(prev_type) == "rare_token_idf"
    suffix = "_rare_tokens" if is_rt else "_dmeta"
    hint = "" if is_rt else " or set return_mode='primary'"
    raise ValueError(
        f"Array-producing step '{prev_type}' cannot overwrite column '{input_col}' in-place; "
        f"use a derived output_column (e.g. '{input_col}{suffix}'){hint}."
    )


def _validate_macro_steps(macro: MacroDefinition) -> bool:
    terminal_kind: str | None = None
    prev_type = ""
    for st in (s for s in (macro.steps or ()) if getattr(s, "enabled", True)):
        if terminal_kind is not None:
            raise ValueError(f"Cannot chain step '{st.type}' after {terminal_kind}-producing step '{prev_type}'")
        validate_step(nt := normalize_step_type(st.type), st.params)
        terminal_kind, prev_type = _terminal_step_kind(nt, st.params), st.type
    if terminal_kind is not None and macro.output_column.strip().lower() == macro.input_column.strip().lower():
        _raise_inplace_terminal_error(terminal_kind, prev_type, macro.input_column)
    return terminal_kind == "array"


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
        cur, arr, sig = column_identifier or escape_identifier(macro.input_column), False, False
        for st in (s for s in macro.steps or () if getattr(s, "enabled", True)):
            cur, arr = cls._compile_step(st.type, cur, st.params, synonym_store)
            sig = _is_struct_step(st.type)
        out_t = "STRUCT(lo UBIGINT, hi UBIGINT)" if sig else ("VARCHAR[]" if arr else "VARCHAR")
        return f"CAST({cur} AS {out_t})"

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
        from fused_engine.normalize.runner import _run_norm_plan

        syn, rts = (a[0] if a else kw.get("synonym_store")), (a[1] if a[1:] else kw.get("distinct_ratios")) or {}
        return _run_norm_plan(
            None, source_name, list(macros), list(raw_columns or ()), syn, rts, target_table=kw.get("target_table")
        )[0]
