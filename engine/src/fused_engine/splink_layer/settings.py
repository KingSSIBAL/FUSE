"""Splink 5 settings compiler, blocking & comparison builders (P-02, P-11, A-03)."""

from __future__ import annotations

import contextlib
import json
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, cast

import splink.comparison_level_library as cll
import splink.comparison_library as cl
import sqlglot
import yaml
from splink import ColumnExpression, SettingsCreator
from splink.blocking_rule_library import CustomRule, block_on
from sqlglot import exp

from fused_engine.sqlutil import (
    SAFE_IDENTIFIER_REGEX,
    escape_identifier,
    normalize_lr_suffix_ast,
    split_top_level_or_rules,
    unquote_identifier,
    validate_arrays_to_explode,
    validate_where_clause,
)

from . import _compat as _c

LinkTypeLiteral = Literal["dedupe_only", "link_only", "link_and_dedupe"]
_LT_MAP: dict[str, str] = {
    "dedupe": "dedupe_only",
    "dedupe_only": "dedupe_only",
    "link": "link_only",
    "link_only": "link_only",
    "link_and_dedupe": "link_and_dedupe",
    "link_dedupe": "link_and_dedupe",
}
_BR_K = "blocking_rules_to_generate_predictions"
_SPLINK_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}")
_DA, _SA = "distance_threshold_or_thresholds", "score_threshold_or_thresholds"
_AFNS = ("array_intersect", "list_intersect", "list_has_any", "array_has_any")
_DEFAULTS: dict[str, Any] = {
    "probability_two_random_records_match": 0.0001,
    "em_convergence": 0.0001,
    "max_iterations": 25,
    "retain_matching_columns": True,
    "retain_intermediate_calculation_columns": False,
    "additional_columns_to_retain": [],
    "unique_id_column_name": "unique_id",
    "source_dataset_column_name": "source_dataset",
    "match_weight_column_prefix": "mw_",
    "term_frequency_adjustment_column_prefix": "tf_",
    "comparison_vector_value_column_prefix": "gamma_",
    "linker_uid": None,
}


def _cls_map(mod: Any, base: type[Any]) -> dict[str, Any]:
    return {n.lower(): c for n in dir(mod) if isinstance(c := getattr(mod, n), type) and issubclass(c, base)}


_CMP_CLS = _cls_map(cl, _c.ComparisonCreator)
_STR_M: dict[str, tuple[Any, str, str, Any]] = {
    "levenshtein": (cl.LevenshteinAtThresholds, "levenshtein", _DA, [1, 2]),
    "dameraulevenshtein": (cl.DamerauLevenshteinAtThresholds, "damerau_levenshtein", _DA, [1, 2]),
    "jarowinkler": (cl.JaroWinklerAtThresholds, "jaro_winkler_similarity", _SA, [0.92, 0.88]),
    "jaro": (cl.JaroAtThresholds, "jaro_similarity", _SA, [0.9, 0.7]),
    "jaccard": (cl.JaccardAtThresholds, "jaccard", _SA, [0.9, 0.7]),
}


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
    if isinstance(u, (exp.Length, exp.ArraySize)):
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


def _afn_cols_and_eq(fn: Any) -> tuple[list[str], Any]:
    cols = list(fn.find_all(exp.Column))
    lc = [c for c in cols if (c.table or "").lower() == "l"]
    rc = [c for c in cols if (c.table or "").lower() == "r"]
    names = list(dict.fromkeys(c.name for c in cols if (c.table or "").lower() in ("l", "r")))
    eq = (
        exp.EQ(
            this=exp.Column(this=lc[0].this.copy(), table=exp.to_identifier("l")),
            expression=exp.Column(this=rc[0].this.copy(), table=exp.to_identifier("r")),
        )
        if len(lc) == 1 and len(rc) == 1
        else None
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
            names, eq = _afn_cols_and_eq(fn)
            if eq is not None and any(nm.lower() in explode_set for nm in names):
                return eq
        return n

    return _rw(ast)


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


def _rw_col(n: exp.Expression) -> exp.Expression:
    if isinstance(n, exp.Column) and (s := (n.table or "").lower()) in ("l", "r"):
        return exp.Column(this=exp.Identifier(this=f"{n.name}_{s}", quoted=True))
    return n


def normalize_custom_level_sql(sql_condition: str) -> str:
    if not (clean := sql_condition.strip()):
        raise ValueError("CustomLevel sql_condition cannot be empty")
    if clean.upper() == "ELSE":
        return "ELSE"
    validate_where_clause(clean)
    try:
        ast = sqlglot.parse_one(clean, read="duckdb")
    except Exception as exc:
        raise ValueError(f"Invalid CustomLevel SQL syntax: {exc}") from exc
    if isinstance(ast, exp.Query) or ast.find(exp.Query, exp.AggFunc, exp.Window, exp.ByteString):
        raise ValueError("CustomLevel sql_condition must be a scalar boolean predicate")
    has_lr = False
    for col in ast.find_all(exp.Column):
        if (tbl := (col.table or "").lower()) in ("l", "r"):
            has_lr = True
        elif tbl and not tbl.endswith(("_l", "_r")):
            raise ValueError(f"Invalid table alias '{col.table}'; use _l/_r suffixes")
    return ast.transform(_rw_col).sql(dialect="duckdb") if has_lr else clean


_STRING_COL_TYPES = frozenset({"VARCHAR", "TEXT", "STRING", "CHAR", "BPCHAR", "NVARCHAR"})
_CAST_STR_BASES = frozenset({*_STR_M, "name", "postcode", "zipcode", "email", "forenamesurname", "namereversed"})


def is_non_string_col_type(column_type: Any) -> bool:
    raw = str(column_type or "").strip().upper()
    if not raw or "[" in raw or raw.startswith(("LIST", "ARRAY", "STRUCT", "MAP")):
        return False
    base = raw.split("(", 1)[0].split()[0]
    return bool(base) and base not in _STRING_COL_TYPES


def _col_expr(col: str, cast_str: bool) -> Any:
    return ColumnExpression(col).cast_to_string() if cast_str else col


def _unwrap_exact_null_casts(comp: _c.ComparisonCreator, cols: list[str], *, tf: bool = False) -> _c.ComparisonCreator:
    d = comp.create_comparison_dict("duckdb")
    for lv in d.get("comparison_levels") or ():
        sql = str(lv.get("sql_condition") or "")
        for c in cols:
            q = unquote_identifier(c).replace('"', '""')
            esc = re.escape(q)
            sql = re.sub(
                rf'CAST\("{esc}_l"\s+AS\s+(?:TEXT|VARCHAR)\)\s*=\s*CAST\("{esc}_r"\s+AS\s+(?:TEXT|VARCHAR)\)',
                f'"{q}_l" = "{q}_r"',
                sql,
                flags=re.I,
            )
            sql = re.sub(
                rf'CAST\("{esc}_([lr])"\s+AS\s+(?:TEXT|VARCHAR)\)\s+IS\s+NULL', rf'"{q}_\1" IS NULL', sql, flags=re.I
            )
        lv["sql_condition"] = sql
        if tf and not lv.get("is_null_level") and lv.get("tf_adjustment_column") is None:
            for c in cols:
                if _is_exact(sql, c):
                    lv["tf_adjustment_column"] = unquote_identifier(c)
                    break
    return cast("_c.ComparisonCreator", _build_cmp(d))


def _is_str(kw: dict[str, Any]) -> bool:
    return (
        bool(kw["input_is_string"])
        if kw.get("input_is_string") is not None
        else not str(kw.get("column_type", "")).strip().upper().startswith(("DATE", "TIMESTAMP"))
    )


def _num_thresholds(raw: Any, default: list[Any]) -> list[int | float]:
    if raw is None or raw == [] or raw == ():
        return list(default)
    vals = (
        [raw]
        if isinstance(raw, (int, float)) and not isinstance(raw, bool)
        else (list(raw) if isinstance(raw, (list, tuple)) else None)
    )
    if not vals or any(
        isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)) for x in vals
    ):
        raise ValueError("Thresholds must be finite numbers")
    return vals


def _safe_dt_fmt(fmt: Any) -> str | None:
    if fmt is None:
        return None
    if not isinstance(fmt, str) or "'" in fmt or any(ord(c) < 0x20 or ord(c) == 0x7F for c in fmt):
        raise ValueError("Invalid datetime_format")
    return fmt


_VALID_DT_METRICS = ("second", "minute", "hour", "day", "month", "year")


def _dt_metrics(
    raw_m: Any, default_m: str, count: int
) -> list[Literal["second", "minute", "hour", "day", "month", "year"]]:
    if raw_m is None or raw_m == [] or raw_m == ():
        return [cast("Literal['second', 'minute', 'hour', 'day', 'month', 'year']", default_m)] * max(1, count)
    items = [raw_m] if isinstance(raw_m, str) else list(raw_m)
    out = [str(items[0])] * max(1, count) if len(items) == 1 else [str(m) for m in items]
    if any(not SAFE_IDENTIFIER_REGEX.fullmatch(m) or m not in _VALID_DT_METRICS for m in out):
        raise ValueError("Invalid datetime metric")
    return cast("list[Literal['second', 'minute', 'hour', 'day', 'month', 'year']]", out)


def _build_forename_surname_cmp(col: Any, kw: dict[str, Any]) -> _c.ComparisonCreator:
    if not (sn := kw.get("surname_col_name") or kw.get("surname_col") or kw.get("surname")):
        raise ValueError("ForenameSurnameComparison requires 'surname_col_name'")
    jw_raw = _first_not_none(kw, "jaro_winkler_thresholds", "score_thresholds")
    jw_t = [float(x) for x in _num_thresholds(jw_raw, [0.92, 0.88])]
    cast_sn = isinstance(col, ColumnExpression) or is_non_string_col_type(kw.get("surname_column_type"))
    sn_arg: Any = _col_expr(str(sn), cast_sn)
    return cl.ForenameSurnameComparison(
        col,
        sn_arg,
        jaro_winkler_thresholds=jw_t,
        forename_surname_concat_col_name=kw.get("forename_surname_concat_col_name"),
    )


def _build_dob_cmp(col: str, kw: dict[str, Any]) -> _c.ComparisonCreator:
    raw_t, raw_m = kw.get("datetime_thresholds"), kw.get("datetime_metrics")
    thresholds = _num_thresholds(raw_t, [1, 1, 10])
    is_def = (raw_t is None or raw_t == [] or raw_t == ()) and (raw_m is None or raw_m == [] or raw_m == ())
    return cl.DateOfBirthComparison(
        col,
        input_is_string=_is_str(kw),
        datetime_format=_safe_dt_fmt(kw.get("datetime_format")),
        datetime_thresholds=thresholds,
        datetime_metrics=["month", "year", "year"] if is_def else _dt_metrics(raw_m, "year", len(thresholds)),
        invalid_dates_as_null=kw.get("invalid_dates_as_null", True),
    )


def _build_datetime_cmp(base: str, col: str, kw: dict[str, Any]) -> _c.ComparisonCreator:
    is_time = base == "absolutetimedifference"
    cls = cl.AbsoluteTimeDifferenceAtThresholds if is_time else cl.AbsoluteDateDifferenceAtThresholds
    raw_t = _first_not_none(kw, "thresholds", "datetime_thresholds")
    thresholds = _num_thresholds(raw_t, [60, 3600] if is_time else [30])
    raw_m = _first_not_none(kw, "metrics", "datetime_metrics")
    metrics = _dt_metrics(raw_m, "second" if is_time else "day", len(thresholds))
    return cls(
        col,
        input_is_string=_is_str(kw),
        metrics=metrics,
        thresholds=thresholds,
        datetime_format=_safe_dt_fmt(kw.get("datetime_format")),
        term_frequency_adjustments=bool(kw.get("term_frequency_adjustments", False)),
        invalid_dates_as_null=kw.get("invalid_dates_as_null", True),
    )


def _build_distance_km_cmp(col: str, kw: dict[str, Any]) -> _c.ComparisonCreator:
    lat = str(kw.get("lat_col") or col)
    lon = kw.get("long_col")
    if not lon:
        raise ValueError("DistanceInKMAtThresholds requires 'long_col'")
    raw_km = _first_not_none(kw, "km_thresholds", "thresholds")
    km_t = [float(x) for x in _num_thresholds(raw_km, [5, 25])]
    return cl.DistanceInKMAtThresholds(lat, str(lon), km_thresholds=km_t)


def _build_pairwise_str_dist_cmp(col: str, kw: dict[str, Any]) -> _c.ComparisonCreator:
    fn = str(kw.get("distance_function_name") or "levenshtein")
    if fn not in ("levenshtein", "damerau_levenshtein", "jaro_winkler", "jaro"):
        raise ValueError(f"Invalid pairwise string distance function '{fn}'")
    raw_thr = _first_not_none(
        kw, "distance_threshold_or_thresholds", "distance_thresholds", "score_thresholds", "thresholds"
    )
    thr = _num_thresholds(raw_thr, [0.92, 0.8] if fn in ("jaro_winkler", "jaro") else [1, 2])
    return cl.PairwiseStringDistanceFunctionAtThresholds(
        col, distance_function_name=cast("Any", fn), distance_threshold_or_thresholds=thr
    )


def _build_distance_fn_cmp(col: str, kw: dict[str, Any]) -> _c.ComparisonCreator:
    fn = str(kw.get("distance_function_name") or "jaro_winkler_similarity")
    if not SAFE_IDENTIFIER_REGEX.fullmatch(fn):
        raise ValueError(f"Invalid distance_function_name '{fn}'")
    validate_where_clause(f"{fn}(1, 2) <= 1")
    sim_fn = "similarity" in fn or fn in ("jaro", "jaro_winkler", "jaccard")
    raw_thr = _first_not_none(
        kw, "distance_threshold_or_thresholds", "distance_thresholds", "score_thresholds", "thresholds"
    )
    thr = [float(x) for x in _num_thresholds(raw_thr, [0.9, 0.8] if sim_fn else [1, 2])]
    hims = bool(kw["higher_is_more_similar"]) if kw.get("higher_is_more_similar") is not None else sim_fn
    return cl.DistanceFunctionAtThresholds(
        col, distance_function_name=fn, distance_threshold_or_thresholds=thr, higher_is_more_similar=hims
    )


def _build_cosine_cmp(col: str, kw: dict[str, Any]) -> _c.ComparisonCreator:
    raw_t = _first_not_none(kw, "score_thresholds", _SA, "thresholds")
    thr = [float(x) for x in _num_thresholds(raw_t, [0.9, 0.8, 0.7])]
    return cl.CosineSimilarityAtThresholds(col, score_threshold_or_thresholds=thr)


def _build_array_cmp(col: str, kw: dict[str, Any]) -> _c.ComparisonCreator:
    raw_s = _first_not_none(kw, "size_thresholds", "size_threshold_or_thresholds", "sizes")
    sizes = [int(x) for x in _num_thresholds(raw_s, [1])]
    return cl.ArrayIntersectAtSizes(col, size_threshold_or_thresholds=sizes)


def _build_name_cmp(col: Any, kw: dict[str, Any]) -> _c.ComparisonCreator:
    jw_t = [float(x) for x in _num_thresholds(kw.get("jaro_winkler_thresholds"), [0.92, 0.88, 0.7])]
    return cl.NameComparison(col, jaro_winkler_thresholds=jw_t, dmeta_col_name=kw.get("dmeta_col_name"))


def _build_postcode_cmp(col: Any, kw: dict[str, Any]) -> _c.ComparisonCreator:
    km_t = [float(x) for x in _num_thresholds(kw.get("km_thresholds"), [1, 10, 100])]
    return cl.PostcodeComparison(
        col,
        lat_col=kw.get("lat_col"),
        long_col=kw.get("long_col"),
        km_thresholds=km_t,
        invalid_postcodes_as_null=kw.get("invalid_postcodes_as_null", False),
    )


def _build_custom_cmp(col: str, kw: dict[str, Any]) -> _c.ComparisonCreator:
    return cast(
        "_c.ComparisonCreator",
        _build_cmp(
            {
                "output_column_name": str(kw.get("output_column_name") or col),
                "comparison_levels": list(kw.get("comparison_levels") or ()),
                "comparison_description": kw.get("comparison_description"),
            }
        ),
    )


_SPECIAL_BUILDERS = {
    "cosinesimilarity": _build_cosine_cmp,
    "cosine": _build_cosine_cmp,
    "arrayintersectatsizes": _build_array_cmp,
    "arrayintersect": _build_array_cmp,
    "name": _build_name_cmp,
    "forenamesurname": _build_forename_surname_cmp,
    "namereversed": _build_forename_surname_cmp,
    "dateofbirth": _build_dob_cmp,
    "dob": _build_dob_cmp,
    "postcode": _build_postcode_cmp,
    "zipcode": _build_postcode_cmp,
    "custom": _build_custom_cmp,
    "distanceinkm": _build_distance_km_cmp,
    "distancekm": _build_distance_km_cmp,
    "pairwisestringdistancefunction": _build_pairwise_str_dist_cmp,
    "distancefunction": _build_distance_fn_cmp,
}


def _build_special_cmp(base: str, col: Any, kw: dict[str, Any]) -> _c.ComparisonCreator | None:
    if base in ("absolutedatedifference", "absolutetimedifference"):
        return _build_datetime_cmp(base, str(col), kw)
    builder = _SPECIAL_BUILDERS.get(base)
    return builder(col, kw) if builder is not None else None


def _configure_cmp(comp: _c.ComparisonCreator, kw: dict[str, Any]) -> _c.ComparisonCreator:
    cfg: dict[str, Any] = {}
    if kw.get("term_frequency_adjustments") is not None:
        cfg["term_frequency_adjustments"] = bool(kw["term_frequency_adjustments"])
    if (mp := kw.get("m_probabilities")) is not None:
        cfg["m_probabilities"] = list(mp)
    if (up := kw.get("u_probabilities")) is not None:
        cfg["u_probabilities"] = list(up)
    return comp.configure(**cfg) if cfg else comp


def _build_str_m_cmp(
    base: str, column_name: str, col_arg: Any, cast_str: bool, kw: dict[str, Any]
) -> _c.ComparisonCreator:
    cls, fn, arg, dt = _STR_M[base]
    g = kw.get
    t = _num_thresholds(_first_not_none(kw, "score_thresholds", "distance_thresholds", arg, "thresholds"), dt)
    comp: _c.ComparisonCreator = _configure_cmp(cls(col_name=col_arg, **{arg: t}), kw)
    if g("sentinel_hoisting", True) and len(t) >= 2:
        if lvs := list[Any](comp.get_configured_comparison_levels()):
            sc = column_name.strip('"').replace('"', '""')
            al = f'CAST("{sc}_l" AS VARCHAR)' if cast_str else f'"{sc}_l"'
            ar = f'CAST("{sc}_r" AS VARCHAR)' if cast_str else f'"{sc}_r"'
            null_sql = (
                f'"{sc}_l" IS NULL OR "{sc}_r" IS NULL OR length({al}) = 0 OR length({ar}) = 0'
                if base == "jaccard"
                else f'{fn}({al}, {ar}) = -100 OR "{sc}_l" IS NULL OR "{sc}_r" IS NULL'
            )
            nl = cll.CustomLevel(null_sql, "Null")
            nl.configure(is_null_level=True)
            lvs[0] = nl
        comp = cl.CustomComparison(
            lvs,
            output_column_name=comp.create_output_column_name() or column_name,
            comparison_description=comp.create_description(),
        )
    return _unwrap_exact_null_casts(comp, [column_name], tf=bool(g("term_frequency_adjustments"))) if cast_str else comp


def build_splink_comparison(comparison_type: str, column_name: str, **kw: Any) -> _c.ComparisonCreator:
    nt, g = _norm(comparison_type), kw.get
    b1 = nt[:-12] if nt.endswith("atthresholds") else nt
    base = b1[:-10] if b1.endswith("comparison") else b1
    if base in ("exactmatch", "exact"):
        return _configure_cmp(cl.ExactMatch(col_name=column_name), kw)
    cast_str = (base in _CAST_STR_BASES and is_non_string_col_type(g("column_type"))) or (
        base in ("forenamesurname", "namereversed") and is_non_string_col_type(g("surname_column_type"))
    )
    col_arg = _col_expr(column_name, base in _CAST_STR_BASES and is_non_string_col_type(g("column_type")))
    tf_adj = bool(g("term_frequency_adjustments"))
    if base == "email":
        comp = _configure_cmp(cl.EmailComparison(col_name=col_arg), kw)
        return _unwrap_exact_null_casts(comp, [column_name], tf=tf_adj) if cast_str else comp
    if base in _STR_M:
        return _build_str_m_cmp(base, column_name, col_arg, cast_str, kw)
    if (sp := _build_special_cmp(base, col_arg if base in _CAST_STR_BASES else column_name, kw)) is not None:
        comp = _configure_cmp(sp, kw)
        if not cast_str:
            return comp
        sn = g("surname_col_name") or g("surname_col") or g("surname")
        return _unwrap_exact_null_casts(comp, [column_name, *([str(sn)] if sn else ())], tf=tf_adj)
    if (cls := _CMP_CLS.get(nt)) is not None:
        clean_kw = {
            k: v
            for k, v in kw.items()
            if k
            not in (
                "term_frequency_adjustments",
                "m_probabilities",
                "u_probabilities",
                "sentinel_hoisting",
                "column_type",
                "surname_column_type",
            )
        }
        return _configure_cmp(cast("_c.ComparisonCreator", cls(col_name=column_name, **clean_kw)), kw)
    raise ValueError(f"Unknown comparison type '{comparison_type}'")


_EXACT_PAIR_RE = re.compile(r'^"?([A-Za-z_][A-Za-z0-9_]*)_([lr])"?\s*=\s*"?\1_([lr])"?$', re.I)


def _is_exact(sql_cond: str, col: str) -> bool:
    s = sql_cond.strip()
    while s.startswith("(") and s.endswith(")"):
        s = s[1:-1].strip()
    if not s or s.upper() == "ELSE":
        return False
    e = re.escape(col.strip('"').replace('"', '""'))
    return bool(re.match(rf'^"?{e}_l"?\s*=\s*"?{e}_r"?$|^"?{e}_r"?\s*=\s*"?{e}_l"?$', s, flags=re.I))


def _exact_col_name(sql_cond: str) -> str | None:
    s = sql_cond.strip()
    while s.startswith("(") and s.endswith(")"):
        s = s[1:-1].strip()
    m = _EXACT_PAIR_RE.match(s)
    return m.group(1).lower() if m and m.group(2).lower() != m.group(3).lower() else None


def _validate_tf_col(raw: Any) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ValueError(f"Invalid tf_adjustment_column: {raw!r}")
    col = unquote_identifier(raw)
    if not SAFE_IDENTIFIER_REGEX.fullmatch(col):
        raise ValueError(f"Invalid tf_adjustment_column '{raw}'")
    return col


def _validate_open_unit_prob(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be in (0.0, 1.0), got {val}")
    fp = float(val)
    if not math.isfinite(fp) or not (0.0 < fp < 1.0):
        raise ValueError(f"{name} must be in (0.0, 1.0), got {val}")
    return fp


def _apply_prob_and_fix_flags(kw: dict[str, Any], d: dict[str, Any], is_nl: bool) -> None:
    for a, f in (("m_probability", "fix_m_probability"), ("u_probability", "fix_u_probability")):
        has_valid = False
        if (pv := d.get(a)) is not None:
            fp = _validate_open_unit_prob(pv, a)
            has_valid = True
            if not is_nl:
                kw[a] = max(1e-6, min(1.0 - 1e-6, fp))
        if not is_nl and has_valid and d.get(f):
            kw[f] = True


def _apply_tf_config(
    kw: dict[str, Any],
    d: dict[str, Any],
    sql_cond: str,
    parent_col: str,
    is_nl: bool,
    allow_non_exact_tf: bool,
    exact_cols: set[str],
) -> None:
    explicit_tc = _validate_tf_col(d.get("tf_adjustment_column"))
    if is_nl or sql_cond.strip().upper() == "ELSE":
        return
    if (
        (tw := d.get("tf_adjustment_weight")) is not None
        and not isinstance(tw, bool)
        and isinstance(tw, (int, float))
        and math.isfinite(float(tw))
        and float(tw) == 0.0
    ):
        return
    dis_tf = bool(d.get("disable_tf_exact_match_detection"))
    tc = explicit_tc or (parent_col if d.get("tf_adjustment") else None)
    if not tc:
        return
    if not (
        explicit_tc is not None or allow_non_exact_tf or dis_tf or _is_exact(sql_cond, tc) or tc.lower() in exact_cols
    ):
        return
    kw["tf_adjustment_column"] = tc
    for tk in ("tf_adjustment_weight", "tf_minimum_u_value"):
        if (tv := d.get(tk)) is not None:
            kw[tk] = tv
    if dis_tf:
        kw["disable_tf_exact_match_detection"] = True


def _apply_level_config(
    d: dict[str, Any],
    sql_cond: str,
    parent_col: str,
    is_nl: bool,
    allow_non_exact_tf: bool,
    exact_cols: set[str] | None = None,
) -> dict[str, Any]:
    kw: dict[str, Any] = {"is_null_level": True} if is_nl else {}
    _apply_prob_and_fix_flags(kw, d, is_nl)
    _apply_tf_config(kw, d, sql_cond, parent_col, is_nl, allow_non_exact_tf, exact_cols or set())
    return kw


def _build_comparison_level_creator(
    level_cfg: Any, parent_column_name: str, *, allow_non_exact_tf: bool = True, exact_cols: set[str] | None = None
) -> _c.ComparisonLevelCreator:
    if isinstance(level_cfg, _c.ComparisonLevelCreator):
        if isinstance(sc := getattr(level_cfg, "sql_condition", None), str):
            cast("Any", level_cfg).sql_condition = normalize_custom_level_sql(sc)
        return level_cfg
    if isinstance(level_cfg, dict):
        d = dict(level_cfg)
    elif hasattr(level_cfg, "sql_condition"):
        d = dict(level_cfg.model_dump() if hasattr(level_cfg, "model_dump") else level_cfg.__dict__)
    else:
        raise TypeError(f"Unsupported comparison level specification: {type(level_cfg)}")
    col = d.get("column_name") or d.get("col_name") or parent_column_name
    is_nl = bool(d.get("is_null_level")) or str(d.get("type", "")).lower() in ("nulllevel", "null")
    if not d.get("sql_condition") and is_nl and col:
        d["sql_condition"] = f"{escape_identifier(f'{col}_l')} IS NULL OR {escape_identifier(f'{col}_r')} IS NULL"
        d["is_null_level"] = True
        d.setdefault("label_for_charts", "Null")
    rc, lbl = (
        str(d.get("sql_condition") or ""),
        str(d.get("label_for_charts") or d.get("label") or d.get("sql_condition") or ""),
    )
    sql_cond = normalize_custom_level_sql(rc)
    lvl = cll.CustomLevel(sql_condition=sql_cond, label_for_charts=lbl)
    if kw := _apply_level_config(d, sql_cond, parent_column_name, is_nl, allow_non_exact_tf, exact_cols):
        lvl.configure(**kw)
    return lvl


def _level_sql_summary(lv: Any) -> tuple[str, bool]:
    is_else = bool(_g(lv, "is_else_level")) or (_g(lv, "type") or type(lv).__name__) == "ElseLevel"
    sql_upper = "ELSE" if is_else else str(_g(lv, "sql_condition") or "").strip().upper()
    return sql_upper, bool(_g(lv, "is_null_level", False))


def _validate_cmp_dict(comp: dict[str, Any]) -> None:
    if any(k in comp for k in ("comparison_type", "type", "metric", "template")) and "comparison_levels" not in comp:
        return
    if not str(
        comp.get("output_column_name") or comp.get("column_name") or comp.get("col_name") or comp.get("column") or ""
    ).strip():
        raise ValueError("output_column_name cannot be empty")
    if not (lvs := comp.get("comparison_levels") or []):
        raise ValueError("Comparison must contain at least one comparison level")
    parsed = [_level_sql_summary(lv) for lv in lvs]
    if not any(not null and cu != "ELSE" for cu, null in parsed) or parsed[-1][0] != "ELSE":
        raise ValueError("Comparison levels require >=1 non-null match level and trailing ELSE")
    for lv in lvs:
        _validate_tf_col(_g(lv, "tf_adjustment_column"))


def _collect_exact_cols(lvs: list[Any], oc: str) -> tuple[bool, set[str]]:
    allow_all = any(isinstance(r, _c.ComparisonLevelCreator) for r in lvs)
    exact_cols: set[str] = set()
    for r in lvs:
        if _g(r, "is_null_level", False) or not isinstance(rs := _g(r, "sql_condition", ""), str) or not rs.strip():
            continue
        with contextlib.suppress(Exception):
            norm_sql = normalize_custom_level_sql(rs)
            if c := _exact_col_name(norm_sql):
                exact_cols.add(c)
            elif oc and _is_exact(norm_sql, oc):
                exact_cols.add(oc.lower())
    return allow_all, exact_cols


def _build_cmp(comp: Any) -> _c.ComparisonCreator | dict[str, Any]:
    if isinstance(comp, _c.ComparisonCreator):
        return comp
    if isinstance(comp, dict) and not isinstance(comp.get("comparison_levels"), list):
        g = comp.get
        ct, cn = (
            g("comparison_type") or g("type") or g("metric") or g("template"),
            g("column_name") or g("col_name") or g("output_column_name") or g("column"),
        )
        if not (ct and cn):
            _validate_cmp_dict(comp)
            return comp
        sk = {
            "comparison_type",
            "type",
            "metric",
            "template",
            "column_name",
            "col_name",
            "output_column_name",
            "column",
        }
        return build_splink_comparison(ct, cn, **{k: v for k, v in comp.items() if k not in sk})
    if isinstance(comp, dict):
        _validate_cmp_dict(comp)
    if isinstance(comp, dict) or hasattr(comp, "comparison_levels"):
        oc = str(
            _g(comp, "output_column_name")
            or _g(comp, "column_name")
            or _g(comp, "col_name")
            or _g(comp, "column")
            or ""
        ).strip()
        lvs = list(_g(comp, "comparison_levels") or ())
        allow_all, exact_cols = _collect_exact_cols(lvs, oc) if oc else (False, set())
        built: list[_c.ComparisonLevelCreator | dict[str, Any]] = [
            _build_comparison_level_creator(lv, oc, allow_non_exact_tf=allow_all, exact_cols=exact_cols) for lv in lvs
        ]
        return cl.CustomComparison(
            built, output_column_name=oc, comparison_description=_g(comp, "comparison_description")
        )
    raise TypeError(f"Unsupported comparison specification type: {type(comp)}")


def _infer_explode_arrays(sql_or_ast: Any, dialect: str = "duckdb") -> list[str] | None:
    with contextlib.suppress(Exception):
        ast = sqlglot.parse_one(sql_or_ast, read=dialect) if isinstance(sql_or_ast, str) else sql_or_ast
        kept = [
            (n, ns, eq)
            for n, ns, eq in _iter_pos_afn_matches(ast)
            if eq is not None
            and len({(c.table or "").lower() for c in n.find_all(exp.Column) if (c.table or "").lower() in ("l", "r")})
            == 2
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


def _coerce_config_mapping(parsed: Any) -> dict[str, Any]:
    if not isinstance(parsed, Mapping):
        raise ValueError("Configuration must deserialize to a mapping")
    return dict(parsed)


def _parse_raw_config(config: Any) -> dict[str, Any]:
    if isinstance(config, Path):
        txt = config.read_text(encoding="utf-8")
        return _coerce_config_mapping(
            yaml.safe_load(txt) if config.suffix.lower() in (".yaml", ".yml") else json.loads(txt)
        )
    if isinstance(config, str):
        s = config.strip()
        return _coerce_config_mapping(json.loads(s) if s.startswith("{") else yaml.safe_load(s))
    if isinstance(config, dict):
        return dict(config)
    if hasattr(config, "model_dump"):
        return dict(config.model_dump())
    raise TypeError(f"Unsupported configuration input type: {type(config)}")


def _compile_blocking_rules(d: dict[str, Any]) -> list[Any]:
    raw_brs = d[_BR_K] if _BR_K in d else (d.get("blocking_rules") if "blocking_rules" in d else d.get("blocking"))
    brs: list[Any] = []
    for r in raw_brs or ():
        if _g(r, "enabled", True) is not False:
            b = _build_blocking_rule_creator(r)
            brs.extend(b) if isinstance(b, list) else brs.append(b)
    return brs


def _resolve_compile_kwargs(d: dict[str, Any]) -> dict[str, Any]:
    kw: dict[str, Any] = {k: d.get(k, v) if d.get(k) is not None else v for k, v in _DEFAULTS.items()}
    if "linker_uid" in d:
        kw["linker_uid"] = d["linker_uid"]
    for fn in ("unique_id_column_name", "source_dataset_column_name"):
        raw_cid = kw[fn]
        if not isinstance(raw_cid, str) or not (cid := raw_cid.strip()) or not _SPLINK_IDENT_RE.fullmatch(cid):
            raise ValueError(f"'{raw_cid}' is not a valid identifier")
        kw[fn] = cid
    pr = _validate_open_unit_prob(kw["probability_two_random_records_match"], "probability_two_random_records_match")
    kw["probability_two_random_records_match"] = max(1e-9, min(1.0 - 1e-9, pr))
    raw_emc, raw_mi = kw["em_convergence"], kw["max_iterations"]
    if (
        isinstance(raw_emc, bool)
        or not math.isfinite(emc := float(raw_emc))
        or emc <= 0.0
        or isinstance(raw_mi, bool)
        or int(raw_mi) <= 0
    ):
        raise ValueError("em_convergence and max_iterations must be positive")
    kw[_BR_K] = _compile_blocking_rules(d)
    return kw


def compile_settings(
    config: Any, sql_dialect: Any = "duckdb", *, allow_empty_comparisons: bool = False
) -> SettingsCreator:
    ds = _nd(sql_dialect)
    d = _parse_raw_config(config)
    rlt = d.get("link_type") if "link_type" in d else d.get("link_mode", "dedupe_only")
    if not isinstance(rlt, str) or (lt := _LT_MAP.get(rlt.strip().lower())) is None:
        raise ValueError(f"Invalid link_type '{rlt}'")
    comps = list(d.get("comparisons") or ())
    if not comps and not allow_empty_comparisons:
        raise ValueError("At least one comparison is required")
    kw = _resolve_compile_kwargs(d)
    sc = SettingsCreator(link_type=cast("LinkTypeLiteral", lt), comparisons=[_build_cmp(c) for c in comps], **kw)
    try:
        sc.get_settings(ds)
    except Exception as exc:
        raise ValueError(f"Settings failed dialect validation for '{ds}': {exc}") from exc
    return sc


def compile_settings_dict(config: Any, sql_dialect: Any = "duckdb") -> dict[str, Any]:
    return compile_settings(config, sql_dialect=(ds := _nd(sql_dialect))).create_settings_dict(ds)
