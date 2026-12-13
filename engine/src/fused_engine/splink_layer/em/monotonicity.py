"""Non-mutating Bayes-factor (m / u) monotonicity diagnostic for Splink settings dicts."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

_MONOTONICITY_TOL = 1e-6


def _open_unit_prob(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    fval = float(val)
    return fval if math.isfinite(fval) and 0.0 < fval < 1.0 else None


def _is_excluded_level(lvl: Mapping[str, Any]) -> bool:
    if bool(lvl.get("is_null_level", False)):
        return True
    return str(lvl.get("sql_condition") or "").strip().upper() == "ELSE"


def _extract_ordered_level_bfs(raw_levels: Any) -> list[tuple[int, str, float]]:
    if not isinstance(raw_levels, Sequence) or isinstance(raw_levels, (str, bytes)):
        return []
    entries: list[tuple[int, str, float]] = []
    for idx, lvl in enumerate(raw_levels):
        if not isinstance(lvl, Mapping) or _is_excluded_level(lvl):
            continue
        m_val = _open_unit_prob(lvl.get("m_probability"))
        u_val = _open_unit_prob(lvl.get("u_probability"))
        if m_val is None or u_val is None:
            continue
        label = str(lvl.get("label_for_charts") or lvl.get("label") or lvl.get("sql_condition") or f"level_{idx}")
        entries.append((idx, label, math.log2(m_val / u_val)))
    return entries


def _check_comparison_levels(comp_name: str, levels: Sequence[tuple[int, str, float]]) -> list[dict[str, Any]]:
    warnings: list[dict[str, Any]] = []
    for pos_i, (idx_i, lbl_i, bf_i) in enumerate(levels):
        for idx_j, lbl_j, bf_j in levels[pos_i + 1 :]:
            if bf_j > bf_i + _MONOTONICITY_TOL:
                warnings.append(
                    {
                        "comparison": comp_name,
                        "higher_level_index": idx_i,
                        "higher_level_label": lbl_i,
                        "higher_log2_bf": round(bf_i, 6),
                        "lower_level_index": idx_j,
                        "lower_level_label": lbl_j,
                        "lower_log2_bf": round(bf_j, 6),
                        "message": (
                            f"Comparison '{comp_name}': weaker level '{lbl_j}' "
                            f"(log2 BF={bf_j:.3f}) exceeds stricter level '{lbl_i}' (log2 BF={bf_i:.3f})."
                        ),
                    }
                )
    return warnings


def check_bayes_factor_monotonicity(settings_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Inspect non-null, non-ELSE comparison levels for non-monotonic log2(m / u) without mutating settings."""
    raw_comps = settings_dict.get("comparisons")
    if not isinstance(raw_comps, Sequence) or isinstance(raw_comps, (str, bytes)):
        return {"is_monotonic": True, "warning_count": 0, "warnings": []}
    warnings: list[dict[str, Any]] = []
    for comp in raw_comps:
        if not isinstance(comp, Mapping):
            continue
        comp_name = str(comp.get("output_column_name") or comp.get("column_name") or "unknown")
        levels = _extract_ordered_level_bfs(comp.get("comparison_levels"))
        warnings.extend(_check_comparison_levels(comp_name, levels))
    return {"is_monotonic": len(warnings) == 0, "warning_count": len(warnings), "warnings": warnings}
