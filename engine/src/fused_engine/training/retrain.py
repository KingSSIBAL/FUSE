"""Active-learning clerical retraining orchestration, threshold selection, and round updates."""

from __future__ import annotations

import contextlib
import copy
from typing import TYPE_CHECKING, Any, cast

from sqlalchemy import func, select

import fused_engine.splink_layer.training as _st
from fused_engine import sqlutil as su
from fused_engine.errors import FuseProblemError
from fused_engine.splink_layer.em import ACTIVE_LEARNING_QUEUE_SOURCES, check_bayes_factor_monotonicity
from fused_engine.splink_layer.predict import create_splink_linker
from fused_engine.storage.models import Label, LabelSet, ModelVersion, ReviewRound, resolve_model_version

from .cleanlab_filter import filter_suspected_mislabels_in_table
from .holdout_benchmark import _collect_non_holdout_seen_pairs as _collect_non_holdout_seen_pairs
from .holdout_benchmark import _compute_source_row_counts as _compute_source_row_counts
from .holdout_benchmark import _fallback_cfg_source_count as _fallback_cfg_source_count
from .holdout_benchmark import _resolve_holdout_uid_and_source as _resolve_holdout_uid_and_source
from .holdout_benchmark import discover_holdout_pair_files as discover_holdout_pair_files
from .holdout_benchmark import persist_holdout_sample_round as persist_holdout_sample_round
from .holdout_benchmark import run_holdout_benchmark_job as run_holdout_benchmark_job
from .label_prep import _canon_quarantine_pair as _canon_quarantine_pair
from .label_prep import _collect_holdout_quarantine_pairs as _collect_holdout_quarantine_pairs
from .label_prep import _count_registered_labels as _count_registered_labels
from .label_prep import _extract_holdout_round_raw_pairs as _extract_holdout_round_raw_pairs
from .label_prep import _fallback_colon_token as _fallback_colon_token
from .label_prep import _match_source_prefixed_token as _match_source_prefixed_token
from .label_prep import _normalize_label_side as _normalize_label_side
from .label_prep import _orient_label_pair as _orient_label_pair
from .label_prep import _populate_label_source_maps as _populate_label_source_maps
from .label_prep import _query_native_colon_uids as _query_native_colon_uids
from .label_prep import _query_retrain_label_rows as _query_retrain_label_rows
from .label_prep import _raise_empty_label_set
from .label_prep import _register_labels_table as _register_labels_table
from .label_prep import _strip_src_prefix as _strip_src_prefix
from .label_prep import known_token_sources as known_token_sources
from .label_prep import parse_review_pair_token as parse_review_pair_token
from .model_registry import (
    DEFAULT_UNCALIBRATED_THRESHOLD_WEIGHT,
    _as_dict,
    _clamp_settings_probabilities,
    _cleanup_linker_cursor,
    _done,
    _finish_job,
    _model_blocking_hash,
    _resolve_temp_dir,
    _tr_pkg,
    _ver_num,
    cleanup_linker_tables,
    sanitize_float,
)
from .retrain_pool import _load_round_in_meta as _load_round_in_meta
from .retrain_pool import _parquet_has_rows as _parquet_has_rows
from .retrain_pool import _persist_completed_round as _persist_completed_round
from .retrain_pool import _rescore_round_if_eligible as _rescore_round_if_eligible
from .retrain_pool import _rescore_round_pool as _rescore_round_pool
from .retrain_pool import _update_round_on_retrain as _update_round_on_retrain
from .retrain_pool import _write_rescored_pool as _write_rescored_pool
from .retrain_thresholds import _build_retrain_settings
from .retrain_thresholds import _clamp_shrunk_threshold as _clamp_shrunk_threshold
from .retrain_thresholds import _rec_at_threshold as _rec_at_threshold
from .retrain_thresholds import _resolve_retrain_link_type as _resolve_retrain_link_type
from .retrain_thresholds import _retrain_blocking_rules as _retrain_blocking_rules
from .retrain_thresholds import _retrain_evaluate_thresholds_stage as _retrain_evaluate_thresholds_stage
from .retrain_thresholds import _select_retrain_threshold_metrics as _select_retrain_threshold_metrics
from .retrain_thresholds import _strip_unfixed_m_probs as _strip_unfixed_m_probs
from .training_runner import _init_env, _raise_holdout_retrain_forbidden

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from sqlalchemy.orm import Session

    from fused_engine.schemas import JobContext
    from fused_engine.storage.store import ProjectStore


def _latest_round_out_model(session: Session, lsid: str) -> ModelVersion | None:
    q = (
        select(ReviewRound.model_out_version)
        .where(
            ReviewRound.label_set_id == lsid,
            ReviewRound.status != "aborted",
            ReviewRound.model_out_version.is_not(None),
        )
        .order_by(ReviewRound.finished_at.desc(), ReviewRound.started_at.desc(), ReviewRound.id.desc())
    )
    pkg = _tr_pkg()
    for out_ver in session.scalars(q):
        if (mv := cast("ModelVersion | None", pkg._get_model_version(session, out_ver))) is not None:
            return mv
    return None


def _resolve_retrain_parent(session: Session, lsid: str, round_id: str | None) -> ModelVersion | None:
    pkg = _tr_pkg()
    if round_id and (rr := session.get(ReviewRound, round_id)) is not None:
        if isinstance(rr.metrics_delta_json, dict) and rr.metrics_delta_json.get("kind") == "holdout_4band":
            _raise_holdout_retrain_forbidden()
        if (in_mv := cast("ModelVersion | None", pkg._get_model_version(session, rr.model_in_version))) is not None:
            return in_mv
    fallback = resolve_model_version(session, None, fallback_active=True)
    round_mv = _latest_round_out_model(session, lsid)
    if round_mv is not None and (
        fallback is None
        or (round_mv.created_at, _ver_num(round_mv.version)) > (fallback.created_at, _ver_num(fallback.version))
    ):
        return round_mv
    return fallback


def _find_em_root(session: Session, parent_ver: str | None) -> ModelVersion | None:
    if not parent_ver:
        return None
    pkg = _tr_pkg()
    cur: ModelVersion | None = pkg._get_model_version(session, parent_ver)
    seen: set[str] = set()
    while cur is not None and cur.kind == "labels":
        if cur.version in seen or not cur.parent_version:
            return None
        seen.add(cur.version)
        cur = pkg._get_model_version(session, cur.parent_version)
    return cur


def _resolve_retrain_prior(store: ProjectStore, parent_ver: str | None) -> tuple[dict[str, Any] | None, float]:
    if not parent_ver:
        return None, DEFAULT_UNCALIBRATED_THRESHOLD_WEIGHT
    with store.get_sqlite_session() as session:
        cur = _find_em_root(session, parent_ver)
        if cur is None:
            return None, DEFAULT_UNCALIBRATED_THRESHOLD_WEIGHT
        raw_tw: float | None = cur.threshold_weight
        thr = float(raw_tw) if raw_tw is not None else DEFAULT_UNCALIBRATED_THRESHOLD_WEIGHT
        return (dict(cur.settings_json) if cur.settings_json else None), thr


def _load_retrain_state(
    store: ProjectStore, lsid: str, round_id: str | None = None
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, str | None, float]:
    with store.get_sqlite_session() as session:
        ls = session.get(LabelSet, lsid)
        if ls is None:
            raise FuseProblemError(
                404,
                f"Label set '{lsid}' not found.",
                title="Label Set Not Found",
                code="LABEL_SET_NOT_FOUND",
                remediation="Ensure the label_set_id exists in the active project.",
                context={"label_set_id": lsid},
            )
        if ls.kind == "holdout":
            _raise_holdout_retrain_forbidden()
        if not (
            session.scalar(
                select(func.count(Label.id)).where(Label.label_set_id == lsid, Label.clerical_match_score.is_not(None))
            )
            or 0
        ):
            _raise_empty_label_set(lsid)
        pylist = _tr_pkg()._query_retrain_label_rows(session, lsid)
        mv = _resolve_retrain_parent(session, lsid, round_id)
        parent_settings = dict(mv.settings_json) if mv and mv.settings_json else None
        parent_ver = mv.version if mv else None
        parent_thr = (
            float(mv.threshold_weight)
            if mv and mv.threshold_weight is not None
            else DEFAULT_UNCALIBRATED_THRESHOLD_WEIGHT
        )
        return pylist, parent_settings, parent_ver, parent_thr


def _is_calibrated_threshold(mv: ModelVersion | None) -> bool:
    if mv is None or mv.threshold_weight is None:
        return False
    if abs(float(mv.threshold_weight) - DEFAULT_UNCALIBRATED_THRESHOLD_WEIGHT) > 1e-9:
        return True
    return (
        mv.kind == "labels"
        or int(mv.label_count or 0) > 0
        or bool((mv.settings_json or {}).get("__fuse_threshold_calibrated"))
    )


def _resolve_parent_threshold_anchor(store: ProjectStore, parent_ver: str | None) -> float | None:
    if not parent_ver:
        return None
    with store.get_sqlite_session() as session:
        root = _find_em_root(session, parent_ver)
        return float(root.threshold_weight) if root is not None and root.threshold_weight is not None else None


def _compute_parent_baseline_f1(
    con: Any,
    store: ProjectStore,
    aligned_tables: Mapping[str, str],
    cfg: dict[str, Any],
    input_tables: dict[str, str],
    params: dict[str, Any],
    linker: Any,
    labels_tbl: str,
    parent_settings: dict[str, Any] | None,
    prior_settings: dict[str, Any] | None,
    parent_thr: float,
) -> float | None:
    if not parent_settings or parent_settings == prior_settings:
        in_recs = _st.evaluate_thresholds_from_labels(
            linker, labels_table_name=labels_tbl, match_weight_round_to_nearest=0.1
        )
        return sanitize_float(_rec_at_threshold(in_recs, parent_thr).get("f1", 0.0)) if in_recs else None
    p_linker: Any = None
    try:
        p_sdict = _build_retrain_settings(con, cfg, input_tables, params, {}, parent_settings)
        p_linker = create_splink_linker(
            con=con,
            input_tables=aligned_tables,
            settings=p_sdict,
            temp_dir=_resolve_temp_dir(store),
            validate_settings=False,
        )
        with contextlib.suppress(Exception):
            _tr_pkg().materialize_tf_tables(
                con,
                p_linker,
                list(aligned_tables.values()),
                cache_dir=None if getattr(store, "in_memory", False) else store.cache_dir,
                force=False,
            )
        in_recs = _st.evaluate_thresholds_from_labels(
            p_linker, labels_table_name=labels_tbl, match_weight_round_to_nearest=0.1
        )
        return sanitize_float(_rec_at_threshold(in_recs, parent_thr).get("f1", 0.0)) if in_recs else None
    finally:
        cleanup_linker_tables(con, p_linker)


def _retrain_estimate_m_stage(
    ctx: JobContext,
    linker: Any,
    labels_tbl: str,
    lcnt: int,
    has_pos: bool,
    parent_ver: Any,
    prior_thr: float,
    saved: dict[str, Any],
    ckpt_file: Path,
    *,
    baseline_fn: Any = None,
) -> Any:
    pkg = _tr_pkg()
    if not pkg._begin(ctx, "estimate_m", 60, saved, "settings_dict"):
        return linker
    if "baseline_f1" not in saved:
        with contextlib.suppress(Exception):
            if baseline_fn is not None:
                if (bf1 := baseline_fn()) is not None:
                    saved["baseline_f1"] = bf1
            elif in_recs := _st.evaluate_thresholds_from_labels(
                linker, labels_table_name=labels_tbl, match_weight_round_to_nearest=0.1
            ):
                saved["baseline_f1"] = sanitize_float(_rec_at_threshold(in_recs, prior_thr).get("f1", 0.0))
    if has_pos:
        linker = (
            pkg.estimate_m_from_pairwise_labels(
                linker, labels_table_name=labels_tbl, exclude_queue_sources=ACTIVE_LEARNING_QUEUE_SOURCES
            )
            or linker
        )
    saved.setdefault("parent_version", parent_ver)
    saved.setdefault("threshold_weight", round(prior_thr, 1))
    saved["settings_dict"] = _as_dict(linker)
    _done(ctx, "estimate_m", lcnt, ckpt=(ckpt_file, saved))
    return linker


def _retrain_save_model_stage(
    ctx: JobContext,
    con: Any,
    store: ProjectStore,
    linker: Any,
    input_tables: dict[str, str],
    aligned_tables: dict[str, str],
    cfg: dict[str, Any],
    settings_dict: dict[str, Any],
    lsid: Any,
    lcnt: int,
    seed: int,
    parent_ver: Any,
    thr_w: float,
    metrics: dict[str, float],
    saved: dict[str, Any],
    ckpt_file: Path,
    *,
    applied: bool = False,
    cleanlab_exclusion_enabled: bool = False,
    cleanlab_excluded_count: int = 0,
) -> None:
    pkg = _tr_pkg()
    if not pkg._begin(ctx, "save_model", 95, saved, "model_version"):
        return
    if not (out_ver := str(saved.get("model_version") or "")):
        linker = cast("Any", _st.clamp_linker_probabilities(linker)) or linker
        clamped_settings = _clamp_settings_probabilities(_as_dict(linker))
        bf_diag = check_bayes_factor_monotonicity(clamped_settings)
        out_metrics: dict[str, Any] = {
            **metrics,
            "bayes_factor_monotonicity": bf_diag,
            "cleanlab_exclusion_enabled": bool(cleanlab_exclusion_enabled),
            "cleanlab_excluded_count": int(cleanlab_excluded_count),
        }
        meta = {
            "kind": "labels",
            "parent_version": saved.get("parent_version", parent_ver),
            "blocking_hash": _model_blocking_hash(
                con,
                input_tables,
                _retrain_blocking_rules(con, aligned_tables, cfg, settings_dict),
                link_type=su.reconcile_link_type(settings_dict, cfg, len(input_tables)),
                metablocking=cfg.get("metablocking"),
            ),
            "label_set_id": lsid,
            "label_count": lcnt,
            "threshold_weight": thr_w,
            "applied": applied,
            "description": f"Retrained model with label set {lsid} (seed={seed})",
            "seed": seed,
            "metrics": out_metrics,
        }
        mv = pkg.save_model_version(None, store, clamped_settings, meta)
        out_ver = mv.version
        saved.update(model_version=out_ver, threshold_weight=thr_w)
    _done(ctx, "save_model", lcnt, ckpt=(ckpt_file, saved))


def run_retrain_round_job(ctx: JobContext) -> None:
    pkg = _tr_pkg()
    ctx.check_cancelled()
    store = ctx.store
    params = dict(getattr(ctx, "params", {}) or {})
    if not (lsid := params.get("label_set_id")):
        raise ValueError("label_set_id is required for retrain_round job.")
    rid = str(params["round_id"]) if params.get("round_id") is not None else None
    pylist, parent_settings, parent_ver, parent_thr = pkg._load_retrain_state(store, str(lsid), round_id=rid)
    prior_settings, prior_thr = _resolve_retrain_prior(store, parent_ver)
    eff_prior_thr = prior_thr if prior_settings is not None else parent_thr
    anchor_thr = _resolve_parent_threshold_anchor(store, parent_ver)
    con: Any = None
    linker: Any = None
    oof_prior_linker: Any = None
    labels_tbl: str | None = None
    temp_views: list[str] = []
    try:
        con, cfg, seed, input_tables, ckpt_file, saved = _init_env(ctx, params, "retrain_ckpt", "retrain_round job")
        settings_dict = _build_retrain_settings(
            con, cfg, input_tables, params, saved, prior_settings, fallback_settings=parent_settings
        )
        aligned_tables = pkg.prepare_widened_multisource_views(
            con, input_tables, temp_views, cfg=cfg, uid_col=settings_dict.get("unique_id_column_name")
        )
        labels_tbl = _register_labels_table(
            con, input_tables, cfg, settings_dict, str(lsid), pylist, aligned_tables=aligned_tables
        )
        cleanlab_enabled = bool(params.get("exclude_suspected_mislabels", False))
        cleanlab_excluded = (
            filter_suspected_mislabels_in_table(
                con, labels_tbl, aligned_tables, settings_dict, cfg, _resolve_temp_dir(store), seed=seed
            )
            if cleanlab_enabled
            else 0
        )
        pos_cnt, neg_cnt, lcnt = _count_registered_labels(con, labels_tbl, str(lsid))
        linker = create_splink_linker(
            con=con,
            input_tables=aligned_tables,
            settings=settings_dict,
            temp_dir=_resolve_temp_dir(store),
            validate_settings=False,
        )
        with contextlib.suppress(Exception):
            pkg.materialize_tf_tables(
                con,
                linker,
                list(aligned_tables.values()),
                cache_dir=None if getattr(store, "in_memory", False) else store.cache_dir,
                force=False,
            )

        def _bf1() -> float | None:
            return _compute_parent_baseline_f1(
                con,
                store,
                aligned_tables,
                cfg,
                input_tables,
                params,
                linker,
                labels_tbl,
                parent_settings,
                prior_settings,
                parent_thr,
            )

        pre_m_settings = copy.deepcopy(_as_dict(linker))
        linker = (
            _retrain_estimate_m_stage(
                ctx,
                linker,
                labels_tbl,
                lcnt,
                pos_cnt > 0,
                parent_ver,
                eff_prior_thr,
                saved,
                ckpt_file,
                baseline_fn=_bf1,
            )
            or linker
        )
        if pos_cnt >= 2 and neg_cnt >= 2 and _as_dict(linker) != pre_m_settings:
            with contextlib.suppress(Exception):
                oof_prior_linker = create_splink_linker(
                    con=con,
                    input_tables=aligned_tables,
                    settings=pre_m_settings,
                    temp_dir=_resolve_temp_dir(store),
                    validate_settings=False,
                )
                with contextlib.suppress(Exception):
                    pkg.materialize_tf_tables(
                        con,
                        oof_prior_linker,
                        list(aligned_tables.values()),
                        cache_dir=None if getattr(store, "in_memory", False) else store.cache_dir,
                        force=False,
                    )
        metrics, thr_w = pkg._retrain_evaluate_thresholds_stage(
            ctx,
            linker,
            labels_tbl,
            lcnt,
            pos_cnt,
            neg_cnt,
            eff_prior_thr,
            saved,
            ckpt_file,
            anchor_thr=anchor_thr,
            prior_linker=oof_prior_linker,
        )
        applied = bool(params["applied"]) if "applied" in params else not bool(rid)
        _retrain_save_model_stage(
            ctx,
            con,
            store,
            linker,
            input_tables,
            aligned_tables,
            cfg,
            settings_dict,
            lsid,
            lcnt,
            seed,
            parent_ver,
            thr_w,
            metrics,
            saved,
            ckpt_file,
            applied=applied,
            cleanlab_exclusion_enabled=cleanlab_enabled,
            cleanlab_excluded_count=cleanlab_excluded,
        )
        out_ver = str(saved.get("model_version") or "")
        if rid and out_ver and pkg._begin(ctx, "update_round", 98):
            linker = cast("Any", _st.clamp_linker_probabilities(linker)) or linker
            _update_round_on_retrain(
                con,
                store,
                linker,
                rid,
                out_ver,
                thr_w,
                prev_thr=parent_thr,
                seed=seed,
                pos_cnt=pos_cnt,
                neg_cnt=neg_cnt,
            )
            _done(ctx, "update_round", lcnt)
        _finish_job(ctx, store, backup=True, applied=applied)
        ckpt_file.unlink(missing_ok=True)
    finally:
        cleanup_linker_tables(con, oof_prior_linker)
        _cleanup_linker_cursor(con, linker, labels_tbl, temp_views=temp_views)
