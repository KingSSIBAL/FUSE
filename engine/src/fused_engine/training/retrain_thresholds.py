"""Retrain settings construction, threshold shrinkage selection, and threshold evaluation stage."""

from __future__ import annotations

import copy
import math
from typing import TYPE_CHECKING, Any

import fused_engine.splink_layer.training as _st
from fused_engine import blocking as bc
from fused_engine import sqlutil as su
from fused_engine.splink_layer.em import build_oof_scored_labels_table

from .model_registry import _done, _tr_pkg, is_finite_num, sanitize_float

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from fused_engine.schemas import JobContext


def _retrain_blocking_rules(
    con: Any, aligned_tables: Mapping[str, str], cfg: Mapping[str, Any], settings_dict: Mapping[str, Any]
) -> list[Any]:
    expanded = [b for r in (cfg.get("blocking") or []) for b in bc.expand_blocking_rule(r)]
    return bc.filter_rules_for_tables(con, list(aligned_tables.values()), expanded) or list(
        settings_dict.get("blocking_rules_to_generate_predictions") or []
    )


def _resolve_retrain_link_type(cfg: dict[str, Any], input_tables: dict[str, str], link_type: Any) -> Any:
    if len(input_tables) >= 2 and su.normalize_link_mode(link_type) in ("dedupe", "dedupe_only"):
        lt_src: dict[str, Any] = cfg
    else:
        lt_src = {"link_mode": link_type or cfg.get("link_mode", "dedupe_only")}
    return su.resolve_link_type(lt_src, len(input_tables))


def _strip_unfixed_m_probs(comparisons: Any) -> list[Any]:
    if not isinstance(comparisons, list):
        return []
    out: list[Any] = []
    for comp in copy.deepcopy(comparisons):
        if isinstance(comp, dict) and isinstance(lvs := comp.get("comparison_levels"), list):
            for lv in lvs:
                if isinstance(lv, dict) and not lv.get("fix_m_probability"):
                    lv.pop("m_probability", None)
        out.append(comp)
    return out


def _default_retrain_settings_dict(
    cfg: dict[str, Any],
    input_tables: dict[str, str],
    params: dict[str, Any],
    uid_col: str,
    fallback_settings: Mapping[str, Any] | None,
) -> dict[str, Any]:
    fb = fallback_settings or {}
    blocking_rules = [b for r in (cfg.get("blocking") or []) for b in bc.expand_blocking_rule(r)] or list(
        fb.get("blocking_rules_to_generate_predictions") or []
    )
    cmps = (
        copy.deepcopy(cfg.get("comparisons"))
        if cfg.get("comparisons")
        else _strip_unfixed_m_probs(params.get("comparisons") or fb.get("comparisons"))
    )
    return {
        "link_type": su.resolve_link_type(cfg, len(input_tables)),
        "unique_id_column_name": uid_col,
        "blocking_rules_to_generate_predictions": blocking_rules,
        "comparisons": cmps,
    }


def _build_retrain_settings(
    con: Any,
    cfg: dict[str, Any],
    input_tables: dict[str, str],
    params: dict[str, Any],
    saved: dict[str, Any],
    active_settings: dict[str, Any] | None,
    *,
    fallback_settings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    first_src, first_tbl = next(iter(input_tables.items()))
    fb_uid = (fallback_settings or {}).get("unique_id_column_name")
    uid_col = str(
        params.get("unique_id_column_name")
        or fb_uid
        or cfg.get("unique_id_column_name")
        or su.resolve_unique_id_col(con, first_tbl, cfg=cfg, source_name=first_src)
    )
    if "settings_dict" in saved:
        settings_dict = dict(saved["settings_dict"])
    elif active_settings:
        settings_dict = copy.deepcopy(dict(active_settings))
    else:
        settings_dict = _default_retrain_settings_dict(cfg, input_tables, params, uid_col, fallback_settings)
    if not settings_dict.get("unique_id_column_name"):
        settings_dict["unique_id_column_name"] = uid_col
    settings_dict.pop("__fuse_splink_version", None)
    settings_dict["link_type"] = _resolve_retrain_link_type(cfg, input_tables, settings_dict.get("link_type"))
    if not settings_dict.get("comparisons"):
        raise ValueError("Comparisons are required for retrain_round job.")
    return settings_dict


def _rec_at_threshold(recs: Sequence[Mapping[str, Any]], thr_w: float) -> Mapping[str, Any]:
    above = [r for r in recs if sanitize_float(r.get("truth_threshold", thr_w)) >= thr_w - 1e-6]
    if above:
        return min(above, key=lambda r: sanitize_float(r.get("truth_threshold", thr_w)))
    p = sanitize_float(recs[0].get("p", 0.0)) if recs else 0.0
    n = sanitize_float(recs[0].get("n", 0.0)) if recs else 0.0
    return {
        "truth_threshold": thr_w,
        "f1": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "f0_5": 0.0,
        "f2": 0.0,
        "phi": 0.0,
        "accuracy": n / (p + n) if (p + n) > 0.0 else 0.0,
    }


def _clamp_shrunk_threshold(recs: Sequence[Mapping[str, Any]], raw_thr: float, candidate: float) -> float:
    pos_rows = [r for r in recs if sanitize_float(r.get("tp", 0.0)) > 0.0] or [
        r for r in recs if sanitize_float(r.get("f1", 0.0)) > 0.0
    ]
    max_pos = max((sanitize_float(r.get("truth_threshold", raw_thr)) for r in pos_rows), default=raw_thr)
    sep_rows = [r for r in recs if sanitize_float(r.get("tn", 0.0)) > 0.0]
    min_sep = (
        min(raw_thr, min(sanitize_float(r.get("truth_threshold", raw_thr)) for r in sep_rows))
        if sep_rows
        else min(raw_thr, max_pos)
    )
    hi = math.floor((max_pos + 1e-6) * 10.0) / 10.0
    lo = math.ceil((min_sep - 1e-6) * 10.0) / 10.0
    return max(lo, min(hi, candidate)) if lo <= hi else min(hi, round(raw_thr, 1))


def _select_retrain_threshold_metrics(
    recs: Sequence[Mapping[str, Any]],
    pos_cnt: int,
    neg_cnt: int,
    parent_thr: float,
    thr_w: float,
    saved: dict[str, Any],
    *,
    anchor_thr: float | None = None,
) -> tuple[dict[str, float], float]:
    best = max(
        recs,
        key=lambda r: (
            sanitize_float(r.get("f1", 0.0)),
            sanitize_float(r.get("accuracy", 0.0)),
            sanitize_float(r.get("truth_threshold", parent_thr)),
        ),
    )
    has_enough = pos_cnt >= 2 and neg_cnt >= 2
    if has_enough and sanitize_float(best.get("f1", 0.0)) > 0.0:
        raw_thr = sanitize_float(best.get("truth_threshold", parent_thr))
        if anchor_thr is not None:
            w_shr = min(1.0, min(pos_cnt, neg_cnt) / 25.0)
            cand = round(anchor_thr + w_shr * (raw_thr - anchor_thr), 1)
        else:
            cand = round(raw_thr, 1)
        thr_w = _clamp_shrunk_threshold(recs, raw_thr, cand)
    chosen = _rec_at_threshold(recs, thr_w)
    raw_mcc = chosen.get("mcc") if chosen.get("mcc") is not None else chosen.get("phi", 0.0)
    metrics = {k: sanitize_float(chosen.get(k, 0.0)) for k in ("f1", "precision", "recall", "accuracy", "f0_5", "f2")}
    metrics["mcc"] = sanitize_float(raw_mcc)
    metrics["pr_auc"] = _st.compute_pr_auc([dict(r) for r in recs if r.get("truth_threshold") is not None])
    if is_finite_num(bf1 := saved.get("baseline_f1")):
        metrics["baseline_f1"] = sanitize_float(bf1)
    return metrics, thr_w


def _evaluate_retrain_recs(
    linker: Any, prior_linker: Any, labels_tbl: str, pos_cnt: int, neg_cnt: int
) -> list[dict[str, Any]]:
    is_real_eval = (
        getattr(_st.evaluate_thresholds_from_labels, "__module__", "") == "fused_engine.splink_layer.evaluation.holdout"
    )
    if prior_linker is not None and is_real_eval and pos_cnt >= 2 and neg_cnt >= 2:
        oof = build_oof_scored_labels_table(prior_linker, labels_tbl, n_folds=min(5, pos_cnt))
        if oof is not None:
            con_oof, oof_tbl = oof
            try:
                sql = f"SELECT clerical_match_score, match_weight, found_by_blocking_rules FROM {su.escape_identifier(oof_tbl)}"  # noqa: S608
                return _st.compute_splink_truth_space_from_scored(con_oof, sql, match_weight_round_to_nearest=0.1)
            finally:
                su.drop_rel(con_oof, oof_tbl)
    return _st.evaluate_thresholds_from_labels(linker, labels_table_name=labels_tbl, match_weight_round_to_nearest=0.1)


def _retrain_evaluate_thresholds_stage(
    ctx: JobContext,
    linker: Any,
    labels_tbl: str,
    lcnt: int,
    pos_cnt: int,
    neg_cnt: int,
    parent_thr: float,
    saved: dict[str, Any],
    ckpt_file: Path,
    *,
    anchor_thr: float | None = None,
    prior_linker: Any = None,
) -> tuple[dict[str, float], float]:
    metrics: dict[str, float] = saved.get("metrics_dict", {"f1": 0.0, "precision": 0.0, "recall": 0.0})
    thr_w = round(float(saved.get("threshold_weight", parent_thr)), 1)
    if not _tr_pkg()._begin(ctx, "evaluate_thresholds", 85, saved, "thresholds_evaluated"):
        return metrics, thr_w
    recs = _evaluate_retrain_recs(linker, prior_linker, labels_tbl, pos_cnt, neg_cnt)
    if recs:
        metrics, thr_w = _select_retrain_threshold_metrics(
            recs, pos_cnt, neg_cnt, parent_thr, thr_w, saved, anchor_thr=anchor_thr
        )
        saved.update(metrics_dict=metrics, threshold_weight=thr_w, thresholds_evaluated=True)
        _done(ctx, "evaluate_thresholds", lcnt, ckpt=(ckpt_file, saved))
    else:
        _done(ctx, "evaluate_thresholds", lcnt, ckpt=None)
    return metrics, thr_w
