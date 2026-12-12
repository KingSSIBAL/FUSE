"""Custom comparison level SQL normalization, validation, TF configuration, and level building."""

from __future__ import annotations

import contextlib
import math
import re
from typing import Any, cast

import splink.comparison_level_library as cll
import splink.comparison_library as cl
import sqlglot
from sqlglot import exp

from fused_engine.splink_layer import _compat as _c
from fused_engine.splink_layer.settings.blocking import _g
from fused_engine.sqlutil import SAFE_IDENTIFIER_REGEX, escape_identifier, unquote_identifier, validate_where_clause

_EXACT_PAIR_RE = re.compile(r'^"?([A-Za-z_][A-Za-z0-9_]*)_([lr])"?\s*=\s*"?\1_([lr])"?$', re.I)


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


def _validate_tf_weight(val: Any) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"tf_adjustment_weight must be in [0.0, 1.0], got {val}")
    fp = float(val)
    if not math.isfinite(fp) or not (0.0 <= fp <= 1.0):
        raise ValueError(f"tf_adjustment_weight must be in [0.0, 1.0], got {val}")
    return fp


def _clamp_and_normalize_probs(probs: list[float], eps: float = 1e-6) -> list[float]:
    n = len(probs)
    if n <= 1:
        return [max(eps, min(1.0 - eps, p)) for p in probs]
    out = [max(eps, min(1.0 - eps, p)) for p in probs]
    for _ in range(n + 2):
        total = sum(out)
        if abs(total - 1.0) <= 1e-12:
            break
        free = [i for i, v in enumerate(out) if (v > eps if total > 1.0 else v < 1.0 - eps)]
        if not free:
            break
        fixed_sum = sum(v for i, v in enumerate(out) if i not in free)
        scale = (1.0 - fixed_sum) / sum(out[i] for i in free)
        out = [max(eps, min(1.0 - eps, out[i] * scale)) if i in free else out[i] for i in range(n)]
    return out


def _validate_prob_vector(raw: Any, name: str) -> list[float]:
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError(f"{name} must be a non-empty sequence of probabilities")
    vals = [_validate_open_unit_prob(p, name) for p in raw]
    total = sum(vals)
    if abs(total - 1.0) > 1e-4:
        raise ValueError(f"{name} must sum to 1.0, got {total}")
    return _clamp_and_normalize_probs(vals)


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
    tw_val = _validate_tf_weight(d["tf_adjustment_weight"]) if d.get("tf_adjustment_weight") is not None else None
    min_u = (
        _validate_open_unit_prob(d["tf_minimum_u_value"], "tf_minimum_u_value")
        if d.get("tf_minimum_u_value") is not None
        else None
    )
    if is_nl or sql_cond.strip().upper() == "ELSE" or tw_val == 0.0:
        return
    dis_tf = bool(d.get("disable_tf_exact_match_detection"))
    tc = explicit_tc or (parent_col if d.get("tf_adjustment") else None)
    if not tc:
        return
    if not (
        explicit_tc is not None or allow_non_exact_tf or dis_tf or _is_exact(sql_cond, tc) or tc.lower() in exact_cols
    ):
        raise ValueError(
            f"Term frequency adjustment on non-exact level for '{tc}' requires an exact match level or disable_tf_exact_match_detection=True"
        )
    kw["tf_adjustment_column"] = tc
    if tw_val is not None:
        kw["tf_adjustment_weight"] = tw_val
    if min_u is not None:
        kw["tf_minimum_u_value"] = min_u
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
    if any(cu == "ELSE" for cu, _ in parsed[:-1]):
        raise ValueError("ELSE level is only permitted as the final comparison level")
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


def _level_as_mutable_dict(lv: Any) -> dict[str, Any] | None:
    if isinstance(lv, _c.ComparisonLevelCreator):
        return None
    if isinstance(lv, dict):
        return dict(lv)
    if hasattr(lv, "sql_condition"):
        return dict(lv.model_dump() if hasattr(lv, "model_dump") else lv.__dict__)
    return None


def _reconcile_prob_attr(items: list[Any], non_null_idxs: list[int], attr: str) -> None:
    present: list[tuple[int, float]] = []
    for idx in non_null_idxs:
        item = items[idx]
        if isinstance(item, dict) and (pv := item.get(attr)) is not None:
            present.append((idx, _validate_open_unit_prob(pv, attr)))
    if not present:
        return
    raw_sum = sum(p for _, p in present)
    if len(present) == len(non_null_idxs):
        if abs(raw_sum - 1.0) > 1e-4:
            raise ValueError(f"{attr} values across non-null levels must sum to 1.0, got {raw_sum}")
        for (idx, _), np_val in zip(present, _clamp_and_normalize_probs([p for _, p in present]), strict=True):
            items[idx][attr] = np_val
    elif raw_sum >= 1.0:
        raise ValueError(f"Partial {attr} values across non-null levels must sum to < 1.0, got {raw_sum}")


def _reconcile_comparison_levels(lvs: list[Any]) -> list[Any]:
    items = [d if (d := _level_as_mutable_dict(lv)) is not None else lv for lv in lvs]
    non_null_idxs = [
        i
        for i, it in enumerate(items)
        if not (bool(_g(it, "is_null_level", False)) or str(_g(it, "type", "")).lower() in ("nulllevel", "null"))
    ]
    if non_null_idxs and all(isinstance(items[i], dict) for i in non_null_idxs):
        _reconcile_prob_attr(items, non_null_idxs, "m_probability")
        _reconcile_prob_attr(items, non_null_idxs, "u_probability")
    return items


def _build_custom_comparison_from_levels(comp: Any) -> _c.ComparisonCreator:
    if isinstance(comp, dict):
        _validate_cmp_dict(comp)
    oc = str(
        _g(comp, "output_column_name") or _g(comp, "column_name") or _g(comp, "col_name") or _g(comp, "column") or ""
    ).strip()
    lvs = _reconcile_comparison_levels(list(_g(comp, "comparison_levels") or ()))
    allow_all, exact_cols = _collect_exact_cols(lvs, oc) if oc else (False, set())
    built: list[_c.ComparisonLevelCreator | dict[str, Any]] = [
        _build_comparison_level_creator(lv, oc, allow_non_exact_tf=allow_all, exact_cols=exact_cols) for lv in lvs
    ]
    return cl.CustomComparison(built, output_column_name=oc, comparison_description=_g(comp, "comparison_description"))
