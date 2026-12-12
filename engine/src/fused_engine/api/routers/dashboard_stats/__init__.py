"""Statistical estimators, survey CIs, Manski bounds, and model delta helpers for Dashboard."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fused_engine.api.routers.dashboard_stats.survey_ci import _beta_ppf as _beta_ppf
from fused_engine.api.routers.dashboard_stats.survey_ci import _beta_step as _beta_step
from fused_engine.api.routers.dashboard_stats.survey_ci import _betainc as _betainc
from fused_engine.api.routers.dashboard_stats.survey_ci import (
    _has_valid_ht_strata,
    _ht_confusion_totals,
    _ht_weighted_totals,
    _is_finite_real,
    _tally_ht_band_confusion,
    ht_linearized_f1_var_and_df,
    ht_linearized_precision_var_and_df,
    ht_linearized_recall_var_and_df,
)
from fused_engine.api.routers.dashboard_stats.survey_ci import _korn_graubard_ci95 as _korn_graubard_ci95
from fused_engine.api.routers.dashboard_stats.survey_ci import (
    _wendell_schmee_zero_hit_upper_95 as _wendell_schmee_zero_hit_upper_95,
)
from fused_engine.api.routers.dashboard_stats.survey_ci import _ws_hypergeom_upper_95 as _ws_hypergeom_upper_95
from fused_engine.api.routers.dashboard_stats.survey_ci import fbeta as fbeta
from fused_engine.api.routers.dashboard_stats.survey_ci import finite_metric as finite_metric
from fused_engine.api.routers.dashboard_stats.survey_ci import ht_linearized_f1_variance as ht_linearized_f1_variance
from fused_engine.api.routers.dashboard_stats.survey_ci import (
    ht_linearized_precision_variance as ht_linearized_precision_variance,
)
from fused_engine.api.routers.dashboard_stats.survey_ci import (
    ht_linearized_recall_variance as ht_linearized_recall_variance,
)
from fused_engine.api.routers.dashboard_stats.survey_ci import safe_float as safe_float
from fused_engine.api.routers.dashboard_stats.survey_ci import wendell_schmee_joint_upper as wendell_schmee_joint_upper
from fused_engine.schemas.review_outputs import ConfidenceInterval95
from fused_engine.sqlutil import match_weight_to_probability
from fused_engine.storage.models import version_variants

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from fused_engine.storage.models import ModelVersion

_UNSUPERVISED_KINDS = frozenset({"em", "u", "prior"})
COMPARE_METRIC_KEYS: tuple[str, ...] = ("f1", "precision", "recall", "f0_5", "f2", "b3_f1", "pr_auc", "mcc")


def _zero_hit_fn_strata(
    pops: Mapping[int, float], counts: Mapping[int, list[int]]
) -> tuple[list[tuple[float, int]], list[float]]:
    strata: list[tuple[float, int]] = []
    caps: list[float] = []
    for b, (n_h, tp_h, fp_h, fn_h) in counts.items():
        n_pop = pops.get(b, 0.0)
        tn_h = n_h - tp_h - fp_h - fn_h
        if n_pop > n_h and tn_h > 0 and fn_h == 0 and n_h > 0:
            strata.append((n_pop, n_h))
            caps.append((max(n_pop, float(n_h)) / n_h) * tn_h)
    return strata, caps


def _zero_hit_fp_strata(
    pops: Mapping[int, float], counts: Mapping[int, list[int]]
) -> tuple[list[tuple[float, int]], list[float]]:
    strata: list[tuple[float, int]] = []
    caps: list[float] = []
    for b, c in counts.items():
        n_pop = pops.get(b, 0.0)
        n_h = c[0]
        if n_pop > n_h and c[1] > 0 and c[2] == 0 and n_h > 0:
            strata.append((n_pop, n_h))
            caps.append((max(n_pop, float(n_h)) / n_h) * c[1])
    return strata, caps


def _ht_zero_hit_fn_upper(pops: Mapping[int, float], counts: Mapping[int, list[int]], *, alpha: float = 0.025) -> float:
    strata, caps = _zero_hit_fn_strata(pops, counts)
    return wendell_schmee_joint_upper(strata, alpha=alpha, caps=caps)


def _ht_zero_hit_fp_upper(pops: Mapping[int, float], counts: Mapping[int, list[int]], *, alpha: float = 0.025) -> float:
    strata, caps = _zero_hit_fp_strata(pops, counts)
    return wendell_schmee_joint_upper(strata, alpha=alpha, caps=caps)


def _incomplete_strata_df(pops: Mapping[int, float], counts: Mapping[int, list[int]]) -> int:
    return max(1, sum(c[0] - 1 for b, c in counts.items() if pops.get(b, 0.0) > c[0] and c[0] > 1))


def _has_incomplete_count(pops: Mapping[int, float], counts: Mapping[int, list[int]], col_idx: int) -> bool:
    return any(pops.get(b, 0.0) > c[0] and c[col_idx] > 0 for b, c in counts.items())


def _combine_kg_and_ws_bounds(
    est: float, tp_hat: float, kg_bounds: tuple[float, float] | None, ws_lo: float | None, has_inc_err: bool
) -> tuple[float | None, tuple[float, float, float] | None]:
    if ws_lo is None:
        if kg_bounds is None:
            return None, None
        lo, hi = round(kg_bounds[0], 4), round(kg_bounds[1], 4)
        hw = round(max(0.0, hi - lo) / 2.0, 4)
        return hw, (lo, hi, hw)
    if tp_hat <= 0.0:
        return None, None
    if kg_bounds is not None and ws_lo >= kg_bounds[0]:
        lo, hi = round(kg_bounds[0], 4), round(kg_bounds[1], 4)
        hw = round(max(0.0, hi - lo) / 2.0, 4)
        return hw, (lo, hi, hw)
    lo = round(max(0.0, ws_lo), 4)
    hi = (
        round(min(1.0, kg_bounds[1]), 4) if kg_bounds is not None else (1.0 if has_inc_err else round(min(1.0, est), 4))
    )
    return None, (lo, hi, round(max(0.0, hi - lo) / 2.0, 4))


def compute_ht_f1_ci95_bounds(
    scored_rows: Sequence[Mapping[str, Any]], band_populations: Sequence[float], threshold_w: float
) -> tuple[float | None, tuple[float, float, float] | None]:
    if not _is_finite_real(threshold_w) or any(not _is_finite_real(v) for v in band_populations):
        return None, None
    pops = {i: float(v) for i, v in enumerate(band_populations)}
    conf_counts = _tally_ht_band_confusion(scored_rows, threshold_w)
    counts = {b: [c[0], c[1], c[2] + c[3]] for b, c in conf_counts.items()}
    if not _has_valid_ht_strata(pops, counts):
        return None, None
    tp_hat, err_hat, incomplete = _ht_weighted_totals(pops, counts)
    denom = 2.0 * tp_hat + err_hat
    if denom <= 0.0:
        return (None, None) if incomplete else (0.0, (0.0, 0.0, 0.0))
    f1_hat = (2.0 * tp_hat) / denom
    if not incomplete:
        v = round(max(0.0, min(1.0, f1_hat)), 4)
        return 0.0, (v, v, 0.0)
    n_tot = sum(c[0] for c in counts.values())
    var_f1, satt_df = (
        ht_linearized_f1_var_and_df(pops, counts, tp_hat, err_hat, denom)
        if (tp_hat > 0.0 and err_hat > 0.0)
        else (0.0, float(_incomplete_strata_df(pops, counts)))
    )
    kg_bounds = _korn_graubard_ci95(f1_hat, var_f1, n_tot, len(counts), df=satt_df)
    fn_strata, fn_caps = _zero_hit_fn_strata(pops, conf_counts)
    fp_strata, fp_caps = _zero_hit_fp_strata(pops, conf_counts)
    alpha_ws = 0.0125 if (fn_strata and fp_strata) else 0.025
    e_zero_fn = wendell_schmee_joint_upper(fn_strata, alpha=alpha_ws, caps=fn_caps)
    d_fp = wendell_schmee_joint_upper(fp_strata, alpha=alpha_ws, caps=fp_caps)
    has_ws = (e_zero_fn + d_fp) > 0.0
    ws_denom = denom - d_fp + e_zero_fn
    ws_lo = (max(0.0, 2.0 * (tp_hat - d_fp)) / ws_denom) if (has_ws and ws_denom > 0.0) else (0.0 if has_ws else None)
    has_inc_err = _has_incomplete_count(pops, counts, 2)
    return _combine_kg_and_ws_bounds(f1_hat, tp_hat, kg_bounds, ws_lo, has_inc_err)


def _compute_precision_ci95(
    pops: Mapping[int, float], counts: Mapping[int, list[int]], tp_hat: float, fp_hat: float, incomplete: bool
) -> tuple[float, float, float] | None:
    denom_p = tp_hat + fp_hat
    if denom_p <= 0.0:
        return None if incomplete else (0.0, 0.0, 0.0)
    p_hat = tp_hat / denom_p
    if not incomplete:
        v = round(max(0.0, min(1.0, p_hat)), 4)
        return (v, v, 0.0)
    n_tot = sum(c[0] for c in counts.values())
    var_p, satt_df = (
        ht_linearized_precision_var_and_df(pops, counts, tp_hat, fp_hat)
        if (tp_hat > 0.0 and fp_hat > 0.0)
        else (0.0, float(_incomplete_strata_df(pops, counts)))
    )
    kg_bounds = _korn_graubard_ci95(p_hat, var_p, n_tot, len(counts), df=satt_df)
    d_fp = _ht_zero_hit_fp_upper(pops, counts, alpha=0.025)
    ws_lo = (max(0.0, tp_hat - d_fp) / denom_p) if d_fp > 0.0 else None
    has_inc_fp = _has_incomplete_count(pops, counts, 2)
    return _combine_kg_and_ws_bounds(p_hat, tp_hat, kg_bounds, ws_lo, has_inc_fp)[1]


def _compute_recall_ci95(
    pops: Mapping[int, float], counts: Mapping[int, list[int]], tp_hat: float, fn_hat: float, incomplete: bool
) -> tuple[float, float, float] | None:
    denom_r = tp_hat + fn_hat
    if denom_r <= 0.0:
        return None if incomplete else (0.0, 0.0, 0.0)
    r_hat = tp_hat / denom_r
    if not incomplete:
        v = round(max(0.0, min(1.0, r_hat)), 4)
        return (v, v, 0.0)
    n_tot = sum(c[0] for c in counts.values())
    var_r, satt_df = (
        ht_linearized_recall_var_and_df(pops, counts, tp_hat, fn_hat)
        if (tp_hat > 0.0 and fn_hat > 0.0)
        else (0.0, float(_incomplete_strata_df(pops, counts)))
    )
    kg_bounds = _korn_graubard_ci95(r_hat, var_r, n_tot, len(counts), df=satt_df)
    e_zero = _ht_zero_hit_fn_upper(pops, counts, alpha=0.025)
    ws_lo = (tp_hat / (denom_r + e_zero)) if e_zero > 0.0 else None
    has_inc_fn = _has_incomplete_count(pops, counts, 3)
    return _combine_kg_and_ws_bounds(r_hat, tp_hat, kg_bounds, ws_lo, has_inc_fn)[1]


def compute_ht_precision_recall_ci95(
    scored_rows: Sequence[Mapping[str, Any]], band_populations: Sequence[float], threshold_w: float
) -> tuple[tuple[float, float, float] | None, tuple[float, float, float] | None]:
    if not _is_finite_real(threshold_w) or any(not _is_finite_real(v) for v in band_populations):
        return None, None
    pops = {i: float(v) for i, v in enumerate(band_populations)}
    counts = _tally_ht_band_confusion(scored_rows, threshold_w)
    if not _has_valid_ht_strata(pops, counts):
        return None, None
    tp_hat, fp_hat, fn_hat, incomplete = _ht_confusion_totals(pops, counts)
    prec_ci = _compute_precision_ci95(pops, counts, tp_hat, fp_hat, incomplete)
    rec_ci = _compute_recall_ci95(pops, counts, tp_hat, fn_hat, incomplete)
    return prec_ci, rec_ci


def _tally_unsure_by_band(
    unsure_rows: Sequence[Mapping[str, Any]],
    threshold_w: float,
    missing_unsure_by_band: Mapping[int, int] | None = None,
) -> dict[int, list[int]]:
    if not _is_finite_real(threshold_w):
        return {}
    tw = float(threshold_w)
    uns: dict[int, list[int]] = {}
    for r in unsure_rows:
        mw = r.get("match_weight")
        if mw is not None and not _is_finite_real(mw):
            continue
        raw_b = r.get("band_id", 0)
        if isinstance(raw_b, bool):
            continue
        cell = uns.setdefault(int(raw_b), [0, 0])
        if mw is not None and bool(r.get("found_by_blocking_rules", True)) and float(mw) >= tw:
            cell[0] += 1
        else:
            cell[1] += 1
    for b, cnt in (missing_unsure_by_band or {}).items():
        if cnt > 0:
            uns.setdefault(int(b), [0, 0])[1] += int(cnt)
    return uns


def _has_valid_manski_strata(
    pops: Mapping[int, float], dec_counts: Mapping[int, list[int]], uns_counts: Mapping[int, list[int]]
) -> bool:
    all_bands = set(dec_counts) | set(uns_counts)
    if any(pops.get(b, 0.0) <= 0.0 for b in all_bands):
        return False
    return not any(
        n_pop > 0.0 and (dec_counts.get(b, [0])[0] + sum(uns_counts.get(b, [0, 0]))) == 0 for b, n_pop in pops.items()
    )


def _manski_weighted_totals(
    pops: Mapping[int, float], is_strat: bool, dec_counts: Mapping[int, list[int]], uns_counts: Mapping[int, list[int]]
) -> tuple[float, float, float, float]:
    tp_d, err_d, w_u1, w_u0 = 0.0, 0.0, 0.0, 0.0
    for b in set(dec_counts) | set(uns_counts):
        n_dec, tp_h, fp_h, fn_h = dec_counts.get(b, [0, 0, 0, 0])
        u1_h, u0_h = uns_counts.get(b, [0, 0])
        n_tot = n_dec + u1_h + u0_h
        if n_tot <= 0:
            continue
        w = (max(pops[b], float(n_tot)) / float(n_tot)) if is_strat else 1.0
        tp_d += w * tp_h
        err_d += w * (fp_h + fn_h)
        w_u1 += w * u1_h
        w_u0 += w * u0_h
    return tp_d, err_d, w_u1, w_u0


def compute_ht_manski_f1_bounds(
    decided_rows: Sequence[Mapping[str, Any]],
    unsure_rows: Sequence[Mapping[str, Any]],
    band_populations: Sequence[float],
    threshold_w: float,
    *,
    missing_unsure_by_band: Mapping[int, int] | None = None,
) -> tuple[float | None, float | None]:
    if not _is_finite_real(threshold_w) or any(not _is_finite_real(v) for v in band_populations):
        return None, None
    uns_counts = _tally_unsure_by_band(unsure_rows, threshold_w, missing_unsure_by_band)
    if sum(u1 + u0 for u1, u0 in uns_counts.values()) <= 0:
        return None, None
    dec_counts = _tally_ht_band_confusion(decided_rows, threshold_w)
    pops = {i: float(v) for i, v in enumerate(band_populations)}
    is_strat = any(v > 0.0 for v in pops.values())
    if is_strat and not _has_valid_manski_strata(pops, dec_counts, uns_counts):
        return None, None
    tp_d, err_d, w_u1, w_u0 = _manski_weighted_totals(pops, is_strat, dec_counts, uns_counts)
    denom_lo = 2.0 * tp_d + err_d + w_u1 + w_u0
    f1_lo = max(0.0, min(1.0, (2.0 * tp_d) / denom_lo)) if denom_lo > 0.0 else 0.0
    tp_hi = tp_d + w_u1
    denom_hi = 2.0 * tp_hi + err_d
    f1_hi = max(0.0, min(1.0, (2.0 * tp_hi) / denom_hi)) if denom_hi > 0.0 else 0.0
    return f1_lo, f1_hi


def _missing_unsure_counts(
    expected: Mapping[int, int] | None, scored_unsure: Sequence[Mapping[str, Any]], *, stratified_bands: bool = True
) -> dict[int, int]:
    if not expected:
        return {}
    if not stratified_bands:
        rem = sum(expected.values()) - len(scored_unsure)
        return {0: rem} if rem > 0 else {}
    seen: dict[int, int] = {}
    for r in scored_unsure:
        bk = int(r.get("band_id", 0))
        seen[bk] = seen.get(bk, 0) + 1
    return {b: cnt - seen.get(b, 0) for b, cnt in expected.items() if cnt > seen.get(b, 0)}


def attach_holdout_intervals(
    metrics: dict[str, float],
    decided_rows: Sequence[Mapping[str, Any]],
    unsure_rows: Sequence[Mapping[str, Any]],
    band_populations: Sequence[float],
    threshold_w: float,
    *,
    has_recs: bool,
    n_unsure: int,
    expected_unsure_by_band: Mapping[int, int] | None,
    stratified_bands: bool = True,
) -> None:
    if has_recs:
        ci95, ci_bounds = compute_ht_f1_ci95_bounds(decided_rows, band_populations, threshold_w)
        if ci95 is not None:
            metrics["f1_ci95"] = ci95
        if ci_bounds is not None:
            metrics["ci_95_lower"], metrics["ci_95_upper"], metrics["ci_95_half_width"] = ci_bounds
        p_ci, r_ci = compute_ht_precision_recall_ci95(decided_rows, band_populations, threshold_w)
        if p_ci is not None:
            (
                metrics["precision_ci_95_lower"],
                metrics["precision_ci_95_upper"],
                metrics["precision_ci_95_half_width"],
            ) = p_ci
        if r_ci is not None:
            metrics["recall_ci_95_lower"], metrics["recall_ci_95_upper"], metrics["recall_ci_95_half_width"] = r_ci
    if n_unsure > 0:
        missing = _missing_unsure_counts(expected_unsure_by_band, unsure_rows, stratified_bands=stratified_bands)
        m_lo, m_hi = compute_ht_manski_f1_bounds(
            decided_rows, unsure_rows, band_populations, threshold_w, missing_unsure_by_band=missing
        )
        if m_lo is not None and m_hi is not None:
            metrics["f1_manski_lower"], metrics["f1_manski_upper"] = m_lo, m_hi


def build_ci95_from_prefix(metrics: Mapping[str, Any] | None, prefix: str) -> ConfidenceInterval95 | None:
    if metrics is None:
        return None
    lo_raw, hi_raw = metrics.get(f"{prefix}_lower"), metrics.get(f"{prefix}_upper")
    if _is_finite_real(lo_raw) and _is_finite_real(hi_raw):
        lo = round(safe_float(lo_raw), 4)
        hi = round(max(lo, safe_float(hi_raw)), 4)
        hw_raw = metrics.get(f"{prefix}_half_width")
        hw = round(safe_float(hw_raw), 4) if _is_finite_real(hw_raw) else round((hi - lo) / 2.0, 4)
        return ConfidenceInterval95(lower=lo, upper=hi, half_width=hw)
    return None


def build_ci95(
    f1_val: float, f1_ci: float | None, metrics: Mapping[str, Any] | None = None
) -> ConfidenceInterval95 | None:
    if (ci := build_ci95_from_prefix(metrics, "ci_95")) is not None:
        return ci
    if f1_ci is None:
        return None
    return ConfidenceInterval95(
        lower=round(max(0.0, f1_val - f1_ci), 4), upper=round(min(1.0, f1_val + f1_ci), 4), half_width=round(f1_ci, 4)
    )


def extract_holdout_bounds_and_cis(
    metrics: Mapping[str, Any], is_holdout: bool, n_unsure: int
) -> tuple[float | None, float | None, ConfidenceInterval95 | None, ConfidenceInterval95 | None]:
    if not is_holdout:
        return None, None, None, None
    m_lo = finite_metric(metrics.get("f1_manski_lower")) if n_unsure > 0 else None
    m_hi = finite_metric(metrics.get("f1_manski_upper")) if n_unsure > 0 else None
    if m_lo is None or m_hi is None:
        m_lo, m_hi = None, None
    return (
        m_lo,
        m_hi,
        build_ci95_from_prefix(metrics, "precision_ci_95"),
        build_ci95_from_prefix(metrics, "recall_ci_95"),
    )


def resolve_opt_threshold(
    metrics: Mapping[str, Any], threshold_w: float, has_saved_tw: bool
) -> tuple[float | None, float | None]:
    raw_opt = metrics.get("optimal_threshold_weight")
    opt_tw = float(raw_opt) if _is_finite_real(raw_opt) else (threshold_w if has_saved_tw else None)
    if opt_tw is None:
        return None, None
    prob_val = match_weight_to_probability(opt_tw, clamp=60.0)
    return round(opt_tw, 4), round(safe_float(prob_val), 6)


def _present_metric_values(m: Mapping[str, Any]) -> list[float]:
    out: list[float] = []
    for k in COMPARE_METRIC_KEYS:
        val = finite_metric(m.get(k), min_val=-1.0 if k == "mcc" else 0.0)
        if val is not None:
            out.append(val)
    return out


def _is_uncalibrated_unsupervised(mv: ModelVersion) -> bool:
    if str(mv.kind or "").strip().lower() not in _UNSUPERVISED_KINDS:
        return False
    if mv.label_set_id or int(mv.label_count or 0) > 0:
        return False
    m = mv.metrics_json or {}
    if "optimal_threshold_weight" in m or finite_metric(m.get("baseline_f1")) is not None:
        return False
    vals = _present_metric_values(m)
    return not vals or all(v == 0.0 for v in vals)


def evaluated_metric(mv: ModelVersion | None, key: str) -> float | None:
    if mv is None or _is_uncalibrated_unsupervised(mv):
        return None
    m = mv.metrics_json or {}
    return finite_metric(m.get(key), min_val=-1.0 if key == "mcc" else 0.0)


def round_f1_and_delta(
    in_mv: ModelVersion | None, out_mv: ModelVersion | None, has_out_ver: bool
) -> tuple[float | None, float | None]:
    in_f1 = evaluated_metric(in_mv, "f1")
    if not has_out_ver:
        return in_f1, None
    out_f1 = evaluated_metric(out_mv, "f1")
    if out_f1 is None:
        return None, None
    base_f1 = finite_metric((out_mv.metrics_json or {}).get("baseline_f1")) if out_mv is not None else None
    ref_f1 = base_f1 if base_f1 is not None else in_f1
    return out_f1, (round(out_f1 - ref_f1, 4) if ref_f1 is not None else None)


def _paired_f1_override(left: ModelVersion, right: ModelVersion) -> tuple[float | None, float | None]:
    if right.parent_version and str(right.parent_version) in set(version_variants(str(left.version))):
        base_r = finite_metric((right.metrics_json or {}).get("baseline_f1"))
        if base_r is not None:
            return base_r, evaluated_metric(right, "f1")
    if left.parent_version and str(left.parent_version) in set(version_variants(str(right.version))):
        base_l = finite_metric((left.metrics_json or {}).get("baseline_f1"))
        if base_l is not None:
            return evaluated_metric(left, "f1"), base_l
    return evaluated_metric(left, "f1"), evaluated_metric(right, "f1")


def compute_model_metric_deltas(left: ModelVersion, right: ModelVersion) -> dict[str, float]:
    deltas: dict[str, float] = {}
    for k in COMPARE_METRIC_KEYS:
        l_val, r_val = (
            _paired_f1_override(left, right) if k == "f1" else (evaluated_metric(left, k), evaluated_metric(right, k))
        )
        if l_val is not None and r_val is not None:
            deltas[k] = round(r_val - l_val, 4)
    return deltas
