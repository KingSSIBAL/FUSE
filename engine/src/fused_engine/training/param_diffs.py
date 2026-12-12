"""Model parameter diffing (prior, m/u probabilities, and Bayes log2 weights)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from .model_registry import is_finite_num


def _raw_finite_prob(val: Any) -> float | None:
    return float(val) if is_finite_num(val) else None


def _finite_prob(val: Any, digits: int = 9) -> float | None:
    f = _raw_finite_prob(val)
    return round(f, digits) if f is not None else None


def _raw_bayes_weight(m_prob: float | None, u_prob: float | None) -> float | None:
    if m_prob is None or u_prob is None or m_prob <= 0.0 or u_prob <= 0.0:
        return None
    w = math.log2(m_prob) - math.log2(u_prob)
    return w if math.isfinite(w) else None


def _bayes_weight(m_prob: float | None, u_prob: float | None) -> float | None:
    w = _raw_bayes_weight(m_prob, u_prob)
    return round(w, 4) if w is not None else None


def _level_key_and_label(lvl: Mapping[str, Any], idx: int) -> tuple[str, str]:
    sql_cond = " ".join(str(lvl.get("sql_condition") or "").split())
    label = str(lvl.get("label_for_charts") or sql_cond or f"Level {idx + 1}").strip()
    return (sql_cond or label or f"level_{idx}"), label


def _diff_level_pair(l_lvl: Mapping[str, Any], r_lvl: Mapping[str, Any], fallback_label: str) -> dict[str, Any] | None:
    m_l_raw, m_r_raw = _raw_finite_prob(l_lvl.get("m_probability")), _raw_finite_prob(r_lvl.get("m_probability"))
    u_l_raw, u_r_raw = _raw_finite_prob(l_lvl.get("u_probability")), _raw_finite_prob(r_lvl.get("u_probability"))
    if (
        (l_lvl.get("is_null_level") or r_lvl.get("is_null_level"))
        and m_l_raw is None
        and m_r_raw is None
        and u_l_raw is None
        and u_r_raw is None
    ):
        return None
    w_l_raw = 0.0 if l_lvl.get("is_null_level") else _raw_bayes_weight(m_l_raw, u_l_raw)
    w_r_raw = 0.0 if r_lvl.get("is_null_level") else _raw_bayes_weight(m_r_raw, u_r_raw)
    w_delta_raw = (w_r_raw - w_l_raw) if (w_l_raw is not None and w_r_raw is not None) else None
    w_delta = round(w_delta_raw, 4) if (w_delta_raw is not None and math.isfinite(w_delta_raw)) else None
    return {
        "label": str(r_lvl.get("label_for_charts") or l_lvl.get("label_for_charts") or fallback_label),
        "sql_condition": str(r_lvl.get("sql_condition") or l_lvl.get("sql_condition") or ""),
        "m_left": round(m_l_raw, 9) if m_l_raw is not None else None,
        "m_right": round(m_r_raw, 9) if m_r_raw is not None else None,
        "m_delta": round(m_r_raw - m_l_raw, 9) if m_l_raw is not None and m_r_raw is not None else None,
        "u_left": round(u_l_raw, 9) if u_l_raw is not None else None,
        "u_right": round(u_r_raw, 9) if u_r_raw is not None else None,
        "u_delta": round(u_r_raw - u_l_raw, 9) if u_l_raw is not None and u_r_raw is not None else None,
        "weight_left": round(w_l_raw, 4) if w_l_raw is not None else None,
        "weight_right": round(w_r_raw, 4) if w_r_raw is not None else None,
        "weight_delta": w_delta,
        "changed": bool(l_lvl) != bool(r_lvl) or m_l_raw != m_r_raw or u_l_raw != u_r_raw,
    }


def _index_comparisons(settings: Mapping[str, Any] | None) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    raw_comps = (settings or {}).get("comparisons")
    if not isinstance(raw_comps, list):
        return out
    for idx, comp in enumerate(raw_comps):
        if not isinstance(comp, Mapping):
            continue
        col = str(
            comp.get("output_column_name")
            or comp.get("column_name")
            or comp.get("col_name")
            or comp.get("column")
            or f"comparison_{idx}"
        ).strip()
        lvls = comp.get("comparison_levels")
        out[col] = [dict(lv) for lv in lvls if isinstance(lv, Mapping)] if isinstance(lvls, list) else []
    return out


def _diff_comparison_levels(l_lvls: list[dict[str, Any]], r_lvls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    l_map = {_level_key_and_label(lv, i)[0]: (lv, _level_key_and_label(lv, i)[1]) for i, lv in enumerate(l_lvls)}
    r_map = {_level_key_and_label(lv, i)[0]: (lv, _level_key_and_label(lv, i)[1]) for i, lv in enumerate(r_lvls)}
    diffs: list[dict[str, Any]] = []
    for k in dict.fromkeys([*l_map, *r_map]):
        l_lv, l_lbl = l_map.get(k, ({}, ""))
        r_lv, r_lbl = r_map.get(k, ({}, ""))
        if (entry := _diff_level_pair(l_lv, r_lv, r_lbl or l_lbl)) is not None:
            diffs.append(entry)
    return diffs


def _effective_prior_raw(settings: Mapping[str, Any] | None) -> float | None:
    if not settings:
        return None
    raw = settings.get("probability_two_random_records_match")
    if raw is None:
        return 0.0001
    return _raw_finite_prob(raw)


def compute_model_parameter_diffs(
    left_settings: Mapping[str, Any] | None, right_settings: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Compare prior and per-comparison m/u probabilities between two model settings payloads."""
    out: dict[str, Any] = {}
    l_p_raw = _effective_prior_raw(left_settings)
    r_p_raw = _effective_prior_raw(right_settings)
    if l_p_raw is not None or r_p_raw is not None:
        out["probability_two_random_records_match"] = {
            "left": round(l_p_raw, 9) if l_p_raw is not None else None,
            "right": round(r_p_raw, 9) if r_p_raw is not None else None,
            "delta": round(r_p_raw - l_p_raw, 9) if l_p_raw is not None and r_p_raw is not None else None,
        }
    l_comps, r_comps = _index_comparisons(left_settings), _index_comparisons(right_settings)
    comp_diffs = [
        {"column": col, "levels": lv_diffs}
        for col in dict.fromkeys([*l_comps, *r_comps])
        if (lv_diffs := _diff_comparison_levels(l_comps.get(col, []), r_comps.get(col, [])))
    ]
    if comp_diffs:
        out["comparisons"] = comp_diffs
    return out
