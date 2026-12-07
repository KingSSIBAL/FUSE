"""Bounded simplex projection and probability clamping for Splink m/u and prior parameters."""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, TypeGuard, cast

from fused_engine.splink_layer import _compat as _c

if TYPE_CHECKING:
    from collections.abc import Sequence

    from splink import Linker

PROB_EPSILON: float = 1e-6


def _is_finite_num(val: Any) -> TypeGuard[int | float]:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _clamp(val: float) -> float:
    if not _is_finite_num(val):
        raise ValueError(f"Probability must be a finite float, got {val!r}")
    return max(PROB_EPSILON, min(1.0 - PROB_EPSILON, float(val)))


def _is_fixed_m(lv: Any) -> bool:
    return (
        bool(lv.get("fix_m_probability", False))
        if isinstance(lv, Mapping)
        else bool(getattr(lv, "_fix_m_probability", False))
    )


def _raw_level_m(lv: Any) -> Any:
    if isinstance(lv, Mapping):
        return lv.get("m_probability")
    raw = getattr(lv, "_m_probability", None)
    if raw is not None:
        return raw
    if isinstance(d := getattr(lv, "_comparison_level_dict", None), Mapping) and "m_probability" in d:
        return d["m_probability"]
    return _c.safe_level_probabilities(lv, raw=False)[0]


def _parse_fixed_values(fixed_lvs: Sequence[Any], total_levels: int, cname: str) -> list[tuple[Any, float]]:
    hi = (1.0 - PROB_EPSILON) if total_levels >= 2 else (1.0 + 1e-9)
    out: list[tuple[Any, float]] = []
    for lv in fixed_lvs:
        val = _raw_level_m(lv)
        if not _is_finite_num(val) or not (PROB_EPSILON <= float(val) <= hi):
            raise ValueError(
                f"Fixed m probabilities for comparison '{cname}' must be finite numbers in [{PROB_EPSILON}, {1.0 - PROB_EPSILON}]."
            )
        out.append((lv, float(val)))
    return out


def _validate_fixed_levels(nn: Sequence[Any], cname: str) -> tuple[list[tuple[Any, float]], list[Any], float]:
    fixed_lvs = [lv for lv in nn if _is_fixed_m(lv)]
    unfixed = [lv for lv in nn if not _is_fixed_m(lv)]
    if not fixed_lvs:
        return [], unfixed, 0.0
    fixed = _parse_fixed_values(fixed_lvs, len(nn), cname)
    mass = sum(p for _, p in fixed)
    if mass > 1.0 + 1e-9:
        raise ValueError(f"Fixed m probabilities for comparison '{cname}' sum to {mass:.6f}, exceeding 1.0.")
    if not unfixed and abs(mass - 1.0) > 1e-9:
        raise ValueError(
            f"Fixed m probabilities for comparison '{cname}' cover all levels and must sum to 1.0 (got {mass:.6f})."
        )
    if unfixed and mass > 1.0 - len(unfixed) * PROB_EPSILON + 1e-12:
        raise ValueError(
            f"Fixed m probabilities for comparison '{cname}' leave insufficient residual mass for {len(unfixed)} unfixed level(s)."
        )
    return fixed, unfixed, mass


def _waterfill_simplex(w: list[float], rem: float, floor: float) -> list[float]:
    out = [0.0] * len(w)
    active = list(range(len(w)))
    while active:
        w_sum = sum(w[i] for i in active)
        cand = {i: (rem / len(active) if w_sum <= 0.0 else rem * w[i] / w_sum) for i in active}
        low = {i for i in active if cand[i] < floor}
        if not low:
            for i in active:
                out[i] = cand[i]
            break
        for i in low:
            out[i] = floor
        rem -= floor * len(low)
        active = [i for i in active if i not in low]
    return out


def _project_bounded_simplex(weights: Sequence[float], total_mass: float, floor: float = PROB_EPSILON) -> list[float]:
    if not _is_finite_num(total_mass):
        raise ValueError(f"total_mass must be a finite float, got {total_mass!r}")
    if not _is_finite_num(floor) or float(floor) < 0.0:
        raise ValueError(f"floor must be a finite non-negative float, got {floor!r}")
    flr = float(floor)
    tm = float(total_mass)
    k = len(weights)
    if k == 0:
        return []
    if k == 1:
        return [max(flr, min(1.0 - PROB_EPSILON, tm))]
    if tm <= k * flr:
        return [flr] * k
    w = [max(0.0, float(x)) if _is_finite_num(x) else 0.0 for x in weights]
    w_max = max(w)
    if w_max > 0.0:
        w = [x / w_max for x in w]
    return _waterfill_simplex(w, tm, flr)


def _any_prob_out_of_bounds(fvals: Sequence[float]) -> bool:
    return any(f < PROB_EPSILON or f > 1.0 - PROB_EPSILON for f in fvals)


def _needs_simplex_project(fvals: Sequence[float], total_mass: float, *, all_finite: bool, force_simplex: bool) -> bool:
    if not all_finite or _any_prob_out_of_bounds(fvals):
        return True
    if abs(sum(fvals) - total_mass) <= 1e-12:
        return False
    return force_simplex or any(f <= PROB_EPSILON or f >= 1.0 - PROB_EPSILON for f in fvals)


def _project_level_probs(
    targets: Sequence[dict[str, Any]], key: str, total_mass: float, *, force_simplex: bool = False
) -> None:
    if not targets:
        return
    raw = [lv.get(key) for lv in targets]
    fvals = [float(v) for v in raw if _is_finite_num(v)]
    if not fvals:
        return
    all_finite = len(fvals) == len(raw)
    if not _needs_simplex_project(fvals, total_mass, all_finite=all_finite, force_simplex=force_simplex):
        return
    if not force_simplex and all_finite and abs(sum(fvals) - total_mass) > 1e-3:
        for lv, f in zip(targets, fvals, strict=True):
            lv[key] = _clamp(f)
        return
    vals = [float(v) if _is_finite_num(v) else 0.0 for v in raw]
    for lv, prob in zip(
        targets, _project_bounded_simplex(vals, max(len(targets) * PROB_EPSILON, total_mass)), strict=True
    ):
        lv[key] = prob


def _clamp_u_levels(nn: list[dict[str, Any]]) -> None:
    fixed_u = [lv for lv in nn if bool(lv.get("fix_u_probability", False))]
    if not fixed_u:
        _project_level_probs(nn, "u_probability", 1.0)
        return
    fixed_mass = 0.0
    for lv in fixed_u:
        if _is_finite_num(u := lv.get("u_probability")):
            clamped = _clamp(float(u))
            lv["u_probability"] = clamped
            fixed_mass += clamped
    unfixed_u = [lv for lv in nn if not bool(lv.get("fix_u_probability", False))]
    _project_level_probs(
        unfixed_u, "u_probability", max(len(unfixed_u) * PROB_EPSILON, 1.0 - fixed_mass), force_simplex=True
    )


def _clamp_comparison_levels(comp: Mapping[str, Any]) -> dict[str, Any]:
    cd = dict(comp)
    if not isinstance(raw_levels := cd.get("comparison_levels"), list):
        return cd
    levels = [dict(lv) if isinstance(lv, Mapping) else lv for lv in raw_levels]
    nn = [lv for lv in levels if isinstance(lv, dict) and not lv.get("is_null_level")]
    _clamp_u_levels(nn)
    if any(_is_fixed_m(lv) for lv in nn):
        _, unfixed, fixed_mass = _validate_fixed_levels(nn, str(cd.get("output_column_name") or ""))
        _project_level_probs(
            unfixed, "m_probability", max(len(unfixed) * PROB_EPSILON, 1.0 - fixed_mass), force_simplex=True
        )
    else:
        _project_level_probs(nn, "m_probability", 1.0)
    cd["comparison_levels"] = levels
    return cd


def clamp_linker_probabilities(linker: Linker) -> Linker:
    raw = _c.linker_settings_dict(linker)
    overrides: dict[str, Any] = {}
    if _is_finite_num(p := raw.get("probability_two_random_records_match")):
        clamped_p = max(1e-9, min(1.0 - 1e-9, float(p)))
        if clamped_p != float(p):
            overrides["probability_two_random_records_match"] = clamped_p
    if isinstance(comps := raw.get("comparisons"), list):
        patched = [_clamp_comparison_levels(c) if isinstance(c, Mapping) else c for c in comps]
        if patched != comps:
            overrides["comparisons"] = patched
    return cast("Linker", _c.clone_linker_with_settings(linker, **overrides)) if overrides else linker


def _clamp_subfloor_levels(comp: Mapping[str, Any]) -> dict[str, Any]:
    cd = dict(comp)
    if not isinstance(raw_levels := cd.get("comparison_levels"), list):
        return cd
    levels = [dict(lv) for lv in raw_levels if isinstance(lv, Mapping)]
    nn = [lv for lv in levels if not lv.get("is_null_level")]
    for key, fix_key in (("u_probability", "fix_u_probability"), ("m_probability", "fix_m_probability")):
        num = [lv for lv in nn if not lv.get(fix_key) and _is_finite_num(lv.get(key))]
        if not num:
            continue
        vals = [float(lv[key]) for lv in num]
        fixed_mass = sum(float(lv[key]) for lv in nn if lv.get(fix_key) and _is_finite_num(lv.get(key)))
        cap = max(len(num) * PROB_EPSILON, 1.0 - fixed_mass)
        if any(v < PROB_EPSILON or v > 1.0 - PROB_EPSILON for v in vals) or sum(vals) > cap + 1e-12:
            target_mass = min(sum(vals), cap)
            for lv, prob in zip(num, _project_bounded_simplex(vals, target_mass), strict=True):
                lv[key] = prob
    cd["comparison_levels"] = levels
    return cd


def stabilize_em_subfloor(linker: Linker) -> tuple[Linker, dict[tuple[str, int, str], list[float]], bool]:
    """Clamp only comparisons with trained sub-epsilon numeric values between EM sessions without touching None levels."""
    samples, subfloor_comps = _c.trained_prob_snapshots(linker, PROB_EPSILON)
    if not subfloor_comps or not isinstance(comps := _c.linker_settings_dict(linker).get("comparisons"), list):
        return linker, {}, False
    patched = [
        _clamp_subfloor_levels(c) if str(c.get("output_column_name") or "") in subfloor_comps else c for c in comps
    ]
    if patched == comps:
        return linker, {}, False
    return cast("Linker", _c.clone_linker_with_settings(linker, comparisons=patched)), samples, True


def _merge_sample_map(
    prior: Mapping[tuple[str, int, str], list[float]], current: Mapping[tuple[str, int, str], list[float]]
) -> dict[tuple[str, int, str], list[float]]:
    merged: dict[tuple[str, int, str], list[float]] = {k: list(vs) for k, vs in prior.items()}
    for k, vs in current.items():
        merged.setdefault(k, []).extend(vs)
    return merged


def _reproject_median_key(nn: Sequence[dict[str, Any]], key: str, fix_key: str) -> None:
    unfixed_num = [lv for lv in nn if not lv.get(fix_key) and _is_finite_num(lv.get(key))]
    if not unfixed_num:
        return
    fixed_mass = sum(float(lv[key]) for lv in nn if lv.get(fix_key) and _is_finite_num(lv.get(key)))
    residual = max(len(unfixed_num) * PROB_EPSILON, 1.0 - fixed_mass)
    vals = [float(lv[key]) for lv in unfixed_num]
    all_num = all(_is_finite_num(lv.get(key)) for lv in nn)
    target_mass = residual if all_num else min(sum(vals), residual)
    for lv, prob in zip(unfixed_num, _project_bounded_simplex(vals, target_mass), strict=True):
        lv[key] = prob


def _apply_median_probs(
    comp: Mapping[str, Any], all_samples: Mapping[tuple[str, int, str], list[float]], shared_comps: set[str]
) -> dict[str, Any]:
    cname = str(comp.get("output_column_name") or "")
    if cname not in shared_comps or not isinstance(raw_levels := comp.get("comparison_levels"), list):
        return dict(comp)
    cd = dict(comp)
    levels = [dict(lv) for lv in raw_levels if isinstance(lv, Mapping)]
    nn = [lv for lv in levels if not lv.get("is_null_level")]
    touched: set[str] = set()
    for idx, lv in enumerate(nn):
        for tag, key, fix_key in (
            ("m", "m_probability", "fix_m_probability"),
            ("u", "u_probability", "fix_u_probability"),
        ):
            if (vs := all_samples.get((cname, idx, tag))) and not lv.get(fix_key):
                lv[key] = statistics.median(vs)
                touched.add(key)
    for key, fix_key in (("m_probability", "fix_m_probability"), ("u_probability", "fix_u_probability")):
        if key in touched:
            _reproject_median_key(nn, key, fix_key)
    cd["comparison_levels"] = levels
    return cd


def reconcile_em_session_medians(linker: Linker, prior_samples: Mapping[tuple[str, int, str], list[float]]) -> Linker:
    """Reconcile cross-session median EM estimates when a recovery clone reset native Splink session history."""
    if not prior_samples:
        return linker
    cur_samples, _ = _c.trained_prob_snapshots(linker, PROB_EPSILON)
    shared = {k[0] for k in prior_samples if k in cur_samples}
    if not shared or not isinstance(comps := _c.linker_settings_dict(linker).get("comparisons"), list):
        return linker
    merged = _merge_sample_map(prior_samples, cur_samples)
    patched = [_apply_median_probs(c, merged, shared) if isinstance(c, Mapping) else c for c in comps]
    return cast("Linker", _c.clone_linker_with_settings(linker, comparisons=patched)) if patched != comps else linker
