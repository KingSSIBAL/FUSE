"""Review router endpoints for submitting, importing, auditing, and calibrating clerical labels."""

from __future__ import annotations

import contextlib
from datetime import UTC, datetime
from typing import Any

import duckdb
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm.attributes import flag_modified

from fused_engine.api.deps import count_decided_labels, get_current_store, prob, verify_token
from fused_engine.api.routers.dashboard import has_blind_locked_holdout_round
from fused_engine.api.routers.review_common import (
    invalidate_label_stages,
    is_holdout_round,
    strip_src_norm_ci,
    uid_sort_key,
)
from fused_engine.api.routers.review_labels.calibration import (
    _apply_saved_beta,
    _calibration_reliability,
    _compute_active_importance_weights,
    _LabeledScoredPair,
    _load_labeled_scored_pairs,
    _oof_beta_calibrated_probs,
    _stratified_beta_ltt_split,
    _zone_empirical_stats,
)
from fused_engine.api.routers.review_labels.importing import (
    _bulk_insert_imported_labels,
    _prepare_deduped_import,
    _resolve_import_target_set_and_round,
    _sync_imported_holdout_round,
    _validate_import_file,
)
from fused_engine.cache import invalidate_cache_sync
from fused_engine.ingest import CorruptedFileError
from fused_engine.review import (
    apply_beta_calibration,
    certify_ltt_3zone_thresholds,
    detect_noisy_labels_confident_learning,
    fit_asymmetric_beta_calibration,
    fit_noise_aware_beta_calibration,
)
from fused_engine.schemas import (
    BetaCalibrationRequest,
    BetaCalibrationResponse,
    LabelImportRequest,
    LabelImportResponse,
    LabelNoiseItem,
    LabelNoiseResponse,
    LabelSubmitResponse,
    LttConfig,
    LttThresholdsRequest,
    LttThresholdsResponse,
)
from fused_engine.schemas.review_outputs import ReviewLabelSubmitRequest
from fused_engine.sqlutil import canonical_source_name, resolve_project_seed
from fused_engine.storage.database import retriable_uow
from fused_engine.storage.models import Label, LabelSet, ModelVersion, ReviewRound, _uuid7_str, resolve_model_version
from fused_engine.storage.store import ProjectStore

router = APIRouter(tags=["Review"])


@router.post("/review/labels", response_model=LabelSubmitResponse, dependencies=[Depends(verify_token)])
def submit_label(
    req: ReviewLabelSubmitRequest, store: ProjectStore = Depends(get_current_store)
) -> LabelSubmitResponse:
    canon_l = strip_src_norm_ci(canonical_source_name(req.src_l, lower=True)) or "default"
    canon_r = strip_src_norm_ci(canonical_source_name(req.src_r, lower=True)) or "default"
    if str(req.uid_l) == str(req.uid_r) and canon_l == canon_r:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Cannot label a record against itself")

    @retriable_uow()
    def _submit() -> LabelSubmitResponse:
        with store.get_sqlite_session() as session:
            ls = session.get(LabelSet, req.label_set_id) if req.label_set_id else None
            if req.label_set_id and ls is None:
                raise prob(
                    status.HTTP_404_NOT_FOUND,
                    "LABEL_SET_NOT_FOUND",
                    f"Label set '{req.label_set_id}' not found",
                    "Create or select an existing label set before submitting labels.",
                )
            rr = session.get(ReviewRound, req.round_id) if req.round_id is not None else None
            if req.round_id is not None and rr is None:
                raise prob(
                    status.HTTP_404_NOT_FOUND,
                    "ROUND_NOT_FOUND",
                    f"Review round '{req.round_id}' not found",
                    "Start or select an existing review round before submitting labels.",
                )
            canon_mv: str | None = None
            if req.model_version and (mv_raw := req.model_version.strip()):
                canon_mv = mv.version if (mv := resolve_model_version(session, mv_raw)) is not None else None
            blind_locked = (
                (ls is not None and ls.kind == "holdout")
                or is_holdout_round(rr, ls.kind if ls is not None else None)
                or has_blind_locked_holdout_round(session)
            )
            eff_scores_visible = False if blind_locked else bool(req.scores_visible)
            uid_l, src_l, uid_r, src_r = req.uid_l, canon_l, req.uid_r, canon_r
            if (src_l, uid_sort_key(uid_l)) > (src_r, uid_sort_key(uid_r)):
                uid_l, uid_r, src_l, src_r = uid_r, uid_l, src_r, src_l
            lbl = Label(
                id=_uuid7_str(),
                label_set_id=req.label_set_id,
                round_id=req.round_id,
                uid_l=uid_l,
                src_l=src_l,
                uid_r=uid_r,
                src_r=src_r,
                clerical_match_score=req.clerical_match_score,
                reviewer=req.reviewer,
                queue_source=req.queue_source,
                model_version=canon_mv,
                scores_visible=eff_scores_visible,
                note=req.note,
                created_at=datetime.now(UTC),
            )
            session.add(lbl)
            invalidate_label_stages(session, "Clerical label submitted")
            session.commit()
            store.update_table_count("labels", count_decided_labels(session))
            invalidate_cache_sync("charts")
            return LabelSubmitResponse(status="saved", label_id=lbl.id)

    return _submit()


@router.post("/review/labels/import", response_model=LabelImportResponse, dependencies=[Depends(verify_token)])
def import_labels(req: LabelImportRequest, store: ProjectStore = Depends(get_current_store)) -> LabelImportResponse:
    path = _validate_import_file(req.file_path)
    con = store.get_duckdb_cursor()
    try:
        try:
            skipped_count = _prepare_deduped_import(con, req, path, store)
        except duckdb.InterruptException:
            raise
        except duckdb.Error as exc:
            raise CorruptedFileError(f"Error reading '{path.name}': {exc}") from exc

        @retriable_uow()
        def _save() -> tuple[LabelImportResponse, bool]:
            with store.get_sqlite_session() as session:
                ls, rr = _resolve_import_target_set_and_round(session, req)
                active_mv = session.scalar(select(ModelVersion).where(ModelVersion.applied.is_(True)))
                mv_ver = active_mv.version if active_mv else None
                total_imported, pos_cnt, neg_cnt = _bulk_insert_imported_labels(con, session, ls, rr, mv_ver, path.name)
                ho_completed = _sync_imported_holdout_round(session, rr, store) if ls.kind == "holdout" else False
                invalidate_label_stages(session, "Labels imported")
                session.commit()
                store.update_table_count("labels", count_decided_labels(session))
                invalidate_cache_sync("charts")
                return LabelImportResponse(
                    status="imported",
                    label_set_id=str(ls.id),
                    imported_count=total_imported,
                    skipped_count=skipped_count,
                    positive_count=pos_cnt,
                    negative_count=neg_cnt,
                ), ho_completed

        resp, should_backup = _save()
        if should_backup:
            store.backup_sqlite()
        return resp
    finally:
        with contextlib.suppress(Exception):
            con.execute(
                "DROP TABLE IF EXISTS _fused_raw_labels; DROP TABLE IF EXISTS _fused_canon_labels; DROP TABLE IF EXISTS _fused_deduped_labels"
            )
        con.close()


@router.get("/review/label-noise", response_model=LabelNoiseResponse, dependencies=[Depends(verify_token)])
def get_label_noise(
    label_set_id: str | None = None,
    model_version: str | None = None,
    folds: int = Query(default=5, ge=2, le=20),
    l2: float = Query(default=2.0, ge=0.0, le=1000.0),
    store: ProjectStore = Depends(get_current_store),
) -> LabelNoiseResponse:
    with store.get_sqlite_session() as session:
        mv, rows = _load_labeled_scored_pairs(store, session, label_set_id=label_set_id, model_version=model_version)
        mv_ver = mv.version if mv is not None else model_version
        if not rows:
            return LabelNoiseResponse(model_version=mv_ver, total_labeled=0, suspected_count=0, items=[])
        seed = resolve_project_seed(store.read_config())
        keep_mask, self_conf = detect_noisy_labels_confident_learning(
            [r.features for r in rows], [r.binary_label for r in rows], folds=folds, l2=l2, seed=seed
        )
        items = [
            LabelNoiseItem(
                uid_l=r.uid_l,
                src_l=r.src_l,
                uid_r=r.uid_r,
                src_r=r.src_r,
                clerical_match_score=r.clerical_match_score,
                predicted_probability=round(r.predicted_probability, 6),
                self_confidence=round(conf, 6),
                suspected_mislabel=not keep,
                label_set_id=r.label_set_id,
                round_id=r.round_id,
            )
            for r, keep, conf in zip(rows, keep_mask, self_conf, strict=True)
        ]
        items.sort(key=lambda it: (not it.suspected_mislabel, it.self_confidence))
        return LabelNoiseResponse(
            model_version=mv_ver,
            total_labeled=len(items),
            suspected_count=sum(1 for it in items if it.suspected_mislabel),
            items=items,
        )


_DEFAULT_FIT_BETA = fit_noise_aware_beta_calibration


def _fit_beta_compat(
    raw_probs: list[float], ys: list[int], *, max_eta: float, weights: list[float] | None
) -> tuple[float, float, float, float]:
    if weights is None:
        return fit_noise_aware_beta_calibration(raw_probs, ys, max_eta=max_eta)
    return fit_noise_aware_beta_calibration(raw_probs, ys, max_eta=max_eta, weights=weights)


def _fit_beta_asymmetric_compat(
    raw_probs: list[float], ys: list[int], *, max_eta: float, weights: list[float] | None
) -> tuple[float, float, float, float, float]:
    if fit_noise_aware_beta_calibration is not _DEFAULT_FIT_BETA:
        a, b, c, eta = _fit_beta_compat(raw_probs, ys, max_eta=max_eta, weights=weights)
        return a, b, c, eta, eta
    if weights is None:
        return fit_asymmetric_beta_calibration(raw_probs, ys, max_eta=max_eta)
    return fit_asymmetric_beta_calibration(raw_probs, ys, max_eta=max_eta, weights=weights)


def _prepare_ltt_calibration_split(
    store: ProjectStore, mv: ModelVersion | None, rows: list[_LabeledScoredPair], req: LttThresholdsRequest
) -> tuple[list[_LabeledScoredPair], list[float], list[float] | None, float | None]:
    mv_ver = mv.version if mv is not None else req.model_version
    eff_w: list[float] | None = list(req.weights) if req.weights is not None else None
    eff_mw: float | None = req.max_weight
    if eff_w is None:
        eff_w, eff_mw = _compute_active_importance_weights(store, mv_ver, rows)
    elif len(eff_w) != len(rows):
        return rows, [r.predicted_probability for r in rows], eff_w, eff_mw
    if not req.use_beta_calibration:
        return rows, [r.predicted_probability for r in rows], eff_w, eff_mw
    bc = (mv.metrics_json or {}).get("beta_calibration") if mv is not None else None
    fitted_keys = set(bc.get("fitted_pair_keys", [])) if isinstance(bc, dict) else set()
    overlaps = bool(fitted_keys) and any(r.pair_key in fitted_keys for r in rows)
    if not overlaps:
        return rows, _apply_saved_beta(mv, [r.predicted_probability for r in rows]), eff_w, eff_mw
    disjoint_idx = [i for i, r in enumerate(rows) if r.pair_key not in fitted_keys]
    if len(disjoint_idx) >= 2:
        sub_rows = [rows[i] for i in disjoint_idx]
        sub_w = [eff_w[i] for i in disjoint_idx] if eff_w is not None else None
        return sub_rows, _apply_saved_beta(mv, [r.predicted_probability for r in sub_rows]), sub_w, eff_mw
    seed = resolve_project_seed(store.read_config())
    fit_idx, cert_idx = _stratified_beta_ltt_split(rows, seed=seed)
    if not fit_idx or not cert_idx:
        return rows, [r.predicted_probability for r in rows], eff_w, eff_mw
    fit_w = [eff_w[i] for i in fit_idx] if eff_w is not None else None
    max_eta = float(bc.get("max_eta", 0.30)) if isinstance(bc, dict) else 0.30
    a, b, c, _ = _fit_beta_compat(
        [rows[i].predicted_probability for i in fit_idx],
        [rows[i].binary_label for i in fit_idx],
        max_eta=max_eta,
        weights=fit_w,
    )
    cert_rows = [rows[i] for i in cert_idx]
    cert_w = [eff_w[i] for i in cert_idx] if eff_w is not None else None
    return cert_rows, apply_beta_calibration([r.predicted_probability for r in cert_rows], a, b, c), cert_w, eff_mw


@router.post("/review/calibrate-beta", response_model=BetaCalibrationResponse, dependencies=[Depends(verify_token)])
def calibrate_beta(
    req: BetaCalibrationRequest, store: ProjectStore = Depends(get_current_store)
) -> BetaCalibrationResponse:
    @retriable_uow()
    def _run() -> BetaCalibrationResponse:
        with store.get_sqlite_session() as session:
            mv, rows = _load_labeled_scored_pairs(
                store, session, label_set_id=req.label_set_id, model_version=req.model_version
            )
            seen_pair_keys = [r.pair_key for r in rows]
            seed = resolve_project_seed(store.read_config())
            if req.exclude_suspected_mislabels and rows:
                keep_mask, _ = detect_noisy_labels_confident_learning(
                    [r.features for r in rows], [r.binary_label for r in rows], seed=seed
                )
                rows = [r for r, keep in zip(rows, keep_mask, strict=True) if keep]
            if not rows:
                raise prob(
                    status.HTTP_422_UNPROCESSABLE_CONTENT,
                    "INSUFFICIENT_LABELS",
                    "No scored clerical labels available for Beta calibration.",
                    "Label candidate pairs and run predictions before calibrating.",
                )
            mv_ver = mv.version if mv is not None else req.model_version
            raw_probs = [r.predicted_probability for r in rows]
            ys = [r.binary_label for r in rows]
            imp_weights, _ = _compute_active_importance_weights(store, mv_ver, rows)
            a, b, c, e01, e10 = _fit_beta_asymmetric_compat(raw_probs, ys, max_eta=req.max_eta, weights=imp_weights)
            eta = 0.5 * (e01 + e10)
            oof_probs = _oof_beta_calibrated_probs(raw_probs, ys, max_eta=req.max_eta, weights=imp_weights, seed=seed)
            ece_before, brier_before, _ = _calibration_reliability(
                raw_probs, ys, req.bins, weights=imp_weights, eta_01=e01, eta_10=e10
            )
            ece_after, brier_after, rel_bins = _calibration_reliability(
                oof_probs, ys, req.bins, weights=imp_weights, eta_01=e01, eta_10=e10
            )
            eta_out = min(0.499999, round(eta, 6))
            persisted = False
            if mv is not None:
                summary: dict[str, object] = {
                    "a": round(a, 6),
                    "b": round(b, 6),
                    "c": round(c, 6),
                    "eta": eta_out,
                    "max_eta": req.max_eta,
                    "ece_before": ece_before,
                    "ece_after": ece_after,
                    "brier_before": brier_before,
                    "brier_after": brier_after,
                    "sample_count": len(rows),
                    "excluded_suspected_mislabels": req.exclude_suspected_mislabels,
                    "importance_weighted": imp_weights is not None,
                    "fitted_pair_keys": seen_pair_keys,
                    "updated_at": datetime.now(UTC).isoformat(),
                }
                mv.metrics_json = {**(dict(mv.metrics_json or {})), "beta_calibration": summary}
                flag_modified(mv, "metrics_json")
                session.add(mv)
                session.commit()
                persisted = True
            return BetaCalibrationResponse(
                model_version=mv_ver,
                sample_count=len(rows),
                a=round(a, 6),
                b=round(b, 6),
                c=round(c, 6),
                eta=eta_out,
                ece_before=ece_before,
                ece_after=ece_after,
                brier_before=brier_before,
                brier_after=brier_after,
                reliability_bins=rel_bins,
                persisted=persisted,
            )

    return _run()


@router.post("/review/ltt-thresholds", response_model=LttThresholdsResponse, dependencies=[Depends(verify_token)])
def certify_ltt_thresholds_endpoint(
    req: LttThresholdsRequest, store: ProjectStore = Depends(get_current_store)
) -> LttThresholdsResponse:
    @retriable_uow()
    def _run() -> LttThresholdsResponse:
        with store.get_sqlite_session() as session:
            mv, rows = _load_labeled_scored_pairs(
                store, session, label_set_id=req.label_set_id, model_version=req.model_version
            )
            if not rows:
                raise prob(
                    status.HTTP_422_UNPROCESSABLE_CONTENT,
                    "INSUFFICIENT_LABELS",
                    "No scored clerical labels available for LTT certification.",
                    "Label candidate pairs and run predictions before certifying LTT thresholds.",
                )
            cert_rows, cal_probs, eff_w, eff_mw = _prepare_ltt_calibration_split(store, mv, rows, req)
            ys = [r.binary_label for r in cert_rows]
            try:
                certified = certify_ltt_3zone_thresholds(
                    cal_probs,
                    ys,
                    alpha_fdr=req.alpha_fdr,
                    alpha_fnr=req.alpha_fnr,
                    delta=req.delta,
                    grid_steps=req.grid_steps,
                    upper_grid=req.upper_grid,
                    lower_grid=req.lower_grid,
                    weights=eff_w,
                    max_weight=eff_mw,
                )
            except ValueError as exc:
                raise prob(
                    status.HTTP_422_UNPROCESSABLE_CONTENT,
                    "INVALID_LTT_PARAMS",
                    str(exc),
                    "Verify LTT grid, alpha/delta, and weights parameters.",
                ) from exc
            alpha = max(req.alpha_fdr, req.alpha_fnr)
            mv_ver = mv.version if mv is not None else req.model_version
            if certified is None:
                return LttThresholdsResponse(
                    model_version=mv_ver,
                    certified=False,
                    sample_count=len(cert_rows),
                    alpha=alpha,
                    alpha_fdr=req.alpha_fdr,
                    alpha_fnr=req.alpha_fnr,
                    delta=req.delta,
                    clerical_count=len(cert_rows),
                    persisted=False,
                )
            tau_lo, tau_hi = certified
            n_rej, n_clr, n_acc, emp_fdr, emp_fnr = _zone_empirical_stats(cal_probs, ys, eff_w, tau_lo, tau_hi)
            now = datetime.now(UTC)
            if mv is not None:
                ltt_metrics: dict[str, object] = {
                    "tau_lo": tau_lo,
                    "tau_hi": tau_hi,
                    "alpha": alpha,
                    "alpha_fdr": req.alpha_fdr,
                    "alpha_fnr": req.alpha_fnr,
                    "delta": req.delta,
                    "empirical_fdr": emp_fdr,
                    "empirical_fnr": emp_fnr,
                    "auto_reject_count": n_rej,
                    "clerical_count": n_clr,
                    "auto_accept_count": n_acc,
                    "sample_count": len(cert_rows),
                    "updated_at": now.isoformat(),
                }
                mv.metrics_json = {**(dict(mv.metrics_json or {})), "ltt_thresholds": ltt_metrics}
                flag_modified(mv, "metrics_json")
                session.add(mv)
                session.commit()
        ltt_cfg = LttConfig(enabled=True, lower_threshold=tau_lo, upper_threshold=tau_hi, alpha=alpha).model_dump()

        def _set_ltt(cfg: dict[str, Any]) -> None:
            cfg["ltt"] = ltt_cfg

        store.update_config(_set_ltt)
        return LttThresholdsResponse(
            model_version=mv_ver,
            certified=True,
            sample_count=len(cert_rows),
            tau_lo=tau_lo,
            tau_hi=tau_hi,
            alpha=alpha,
            alpha_fdr=req.alpha_fdr,
            alpha_fnr=req.alpha_fnr,
            delta=req.delta,
            empirical_fdr=emp_fdr,
            empirical_fnr=emp_fnr,
            auto_reject_count=n_rej,
            clerical_count=n_clr,
            auto_accept_count=n_acc,
            persisted=True,
        )

    return _run()
