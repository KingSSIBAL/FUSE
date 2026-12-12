"""Splink comparison builders with sentinel hoisting and non-string column casting."""

from __future__ import annotations

import math
import re
from typing import Any, Literal, cast

import splink.comparison_level_library as cll
import splink.comparison_library as cl
from splink import ColumnExpression

from fused_engine.splink_layer import _compat as _c
from fused_engine.splink_layer.settings.blocking import _first_not_none, _norm
from fused_engine.splink_layer.settings.levels import (
    _build_custom_comparison_from_levels,
    _is_exact,
    _validate_prob_vector,
)
from fused_engine.sqlutil import SAFE_IDENTIFIER_REGEX, unquote_identifier, validate_where_clause

_DA, _SA = "distance_threshold_or_thresholds", "score_threshold_or_thresholds"
_STRING_COL_TYPES = frozenset({"VARCHAR", "TEXT", "STRING", "CHAR", "BPCHAR", "NVARCHAR"})
_VALID_DT_METRICS = ("second", "minute", "hour", "day", "month", "year")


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
    return _build_custom_comparison_from_levels(d)


def _is_str(kw: dict[str, Any]) -> bool:
    return (
        bool(kw["input_is_string"])
        if kw.get("input_is_string") is not None
        else not str(kw.get("column_type", "")).strip().upper().startswith(("DATE", "TIMESTAMP"))
    )


def _num_thresholds(raw: Any, default: list[Any], *, descending: bool | None = None) -> list[int | float]:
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
    if descending is None:
        return vals
    deduped: list[int | float] = []
    for v in sorted(vals, reverse=descending):
        if not deduped or float(v) != float(deduped[-1]):
            deduped.append(v)
    return deduped


def _safe_dt_fmt(fmt: Any) -> str | None:
    if fmt is None:
        return None
    if not isinstance(fmt, str) or "'" in fmt or any(ord(c) < 0x20 or ord(c) == 0x7F for c in fmt):
        raise ValueError("Invalid datetime_format")
    return fmt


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
    jw_t = [float(x) for x in _num_thresholds(jw_raw, [0.92, 0.88], descending=True)]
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
    km_t = [float(x) for x in _num_thresholds(raw_km, [5, 25], descending=False)]
    return cl.DistanceInKMAtThresholds(lat, str(lon), km_thresholds=km_t)


def _build_pairwise_str_dist_cmp(col: str, kw: dict[str, Any]) -> _c.ComparisonCreator:
    fn = str(kw.get("distance_function_name") or "levenshtein").strip().lower()
    if fn not in ("levenshtein", "damerau_levenshtein", "jaro_winkler", "jaro"):
        raise ValueError(f"Invalid pairwise string distance function '{fn}'")
    is_sim = fn in ("jaro_winkler", "jaro")
    raw_thr = _first_not_none(
        kw, "distance_threshold_or_thresholds", "distance_thresholds", "score_thresholds", "thresholds"
    )
    thr = _num_thresholds(raw_thr, [0.92, 0.8] if is_sim else [1, 2], descending=is_sim)
    return cl.PairwiseStringDistanceFunctionAtThresholds(
        col, distance_function_name=cast("Any", fn), distance_threshold_or_thresholds=thr
    )


def _build_distance_fn_cmp(col: str, kw: dict[str, Any]) -> _c.ComparisonCreator:
    fn = str(kw.get("distance_function_name") or "jaro_winkler_similarity")
    if not SAFE_IDENTIFIER_REGEX.fullmatch(fn):
        raise ValueError(f"Invalid distance_function_name '{fn}'")
    validate_where_clause(f"{fn}(1, 2) <= 1")
    fn_low = fn.lower()
    sim_fn = "similarity" in fn_low or fn_low in ("jaro", "jaro_winkler", "jaccard")
    hims = bool(kw["higher_is_more_similar"]) if kw.get("higher_is_more_similar") is not None else sim_fn
    raw_thr = _first_not_none(
        kw, "distance_threshold_or_thresholds", "distance_thresholds", "score_thresholds", "thresholds"
    )
    thr = [float(x) for x in _num_thresholds(raw_thr, [0.9, 0.8] if sim_fn else [1, 2], descending=hims)]
    return cl.DistanceFunctionAtThresholds(
        col, distance_function_name=fn, distance_threshold_or_thresholds=thr, higher_is_more_similar=hims
    )


def _build_cosine_cmp(col: str, kw: dict[str, Any]) -> _c.ComparisonCreator:
    raw_t = _first_not_none(kw, "score_thresholds", _SA, "thresholds")
    thr = [float(x) for x in _num_thresholds(raw_t, [0.9, 0.8, 0.7], descending=True)]
    return cl.CosineSimilarityAtThresholds(col, score_threshold_or_thresholds=thr)


def _build_array_cmp(col: str, kw: dict[str, Any]) -> _c.ComparisonCreator:
    raw_s = _first_not_none(kw, "size_thresholds", "size_threshold_or_thresholds", "sizes")
    sizes = [int(x) for x in _num_thresholds(raw_s, [1], descending=True)]
    return cl.ArrayIntersectAtSizes(col, size_threshold_or_thresholds=sizes)


def _build_name_cmp(col: Any, kw: dict[str, Any]) -> _c.ComparisonCreator:
    jw_t = [float(x) for x in _num_thresholds(kw.get("jaro_winkler_thresholds"), [0.92, 0.88, 0.7], descending=True)]
    return cl.NameComparison(col, jaro_winkler_thresholds=jw_t, dmeta_col_name=kw.get("dmeta_col_name"))


def _build_postcode_cmp(col: Any, kw: dict[str, Any]) -> _c.ComparisonCreator:
    km_t = [float(x) for x in _num_thresholds(kw.get("km_thresholds"), [1, 10, 100], descending=False)]
    return cl.PostcodeComparison(
        col,
        lat_col=kw.get("lat_col"),
        long_col=kw.get("long_col"),
        km_thresholds=km_t,
        invalid_postcodes_as_null=kw.get("invalid_postcodes_as_null", False),
    )


def _build_custom_cmp(col: str, kw: dict[str, Any]) -> _c.ComparisonCreator:
    return _build_custom_comparison_from_levels(
        {
            "output_column_name": str(kw.get("output_column_name") or col),
            "comparison_levels": list(kw.get("comparison_levels") or ()),
            "comparison_description": kw.get("comparison_description"),
        }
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
        cfg["m_probabilities"] = _validate_prob_vector(mp, "m_probabilities")
    if (up := kw.get("u_probabilities")) is not None:
        cfg["u_probabilities"] = _validate_prob_vector(up, "u_probabilities")
    return comp.configure(**cfg) if cfg else comp


def _build_str_m_cmp(
    base: str, column_name: str, col_arg: Any, cast_str: bool, kw: dict[str, Any]
) -> _c.ComparisonCreator:
    cls, fn, arg, dt = _STR_M[base]
    g = kw.get
    t = _num_thresholds(
        _first_not_none(kw, "score_thresholds", "distance_thresholds", arg, "thresholds"), dt, descending=(arg == _SA)
    )
    comp: _c.ComparisonCreator = _configure_cmp(cls(col_name=col_arg, **{arg: t}), kw)
    if g("sentinel_hoisting", True) or base == "jaccard":
        if lvs := list[Any](comp.get_configured_comparison_levels()):
            sc = column_name.strip('"').replace('"', '""')
            al = f'CAST("{sc}_l" AS VARCHAR)' if cast_str else f'"{sc}_l"'
            ar = f'CAST("{sc}_r" AS VARCHAR)' if cast_str else f'"{sc}_r"'
            null_sql = (
                f'"{sc}_l" IS NULL OR "{sc}_r" IS NULL OR length({al}) = 0 OR length({ar}) = 0'
                if base == "jaccard"
                else f'{fn}({al}, {ar}) = -100 OR "{sc}_l" IS NULL OR "{sc}_r" IS NULL OR length({al}) = 0 OR length({ar}) = 0'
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
