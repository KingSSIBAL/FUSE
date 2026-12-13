"""Review router endpoints for label sets, active-learning rounds, retrain, and holdout sampling."""

from __future__ import annotations

import contextlib
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Annotated, Any, cast

from fastapi import APIRouter, Body, Depends, HTTPException, status
from sqlalchemy import select

from fused_engine.api.deps import get_current_store, prob, verify_token
from fused_engine.api.routers.dashboard import compute_source_row_counts
from fused_engine.api.routers.review_common import (
    is_holdout_round,
    review_hook,
    round_labeled_counts,
    round_to_response,
)
from fused_engine.api.routers.review_rounds.holdout import (
    _compute_round_oasis_metrics,
    _ensure_holdout_pipeline_ready,
    _ensure_holdout_round_completable,
    _find_or_create_holdout_set_and_round,
    _holdout_response_from_round,
    _parse_holdout_sample_request,
    _resolve_sync_holdout_sources,
)
from fused_engine.api.routers.review_rounds.sampling import _collect_suspicious_uids, _sample_round_ids
from fused_engine.api.routers.review_rounds.sampling import dedup_and_format_batch as dedup_and_format_batch
from fused_engine.cache import invalidate_cache_sync
from fused_engine.jobs.manager import job_manager
from fused_engine.schemas import (
    HoldoutSampleRequest,
    JobSubmitResponse,
    LabelSetCreateRequest,
    LabelSetSummary,
    ReviewCursorUpdateRequest,
    ReviewRoundCreateRequest,
)
from fused_engine.schemas.review_outputs import (
    HoldoutSampleDetailResponse,
    OasisActiveInferenceMetrics,
    ReviewRoundDetailResponse,
)
from fused_engine.sqlutil import resolve_input_tables, resolve_project_seed
from fused_engine.storage.database import retriable_uow
from fused_engine.storage.models import Label, LabelSet, ModelVersion, ReviewRound, _uuid7_str, resolve_model_version
from fused_engine.storage.store import ProjectStore
from fused_engine.training import persist_holdout_sample_round, run_holdout_benchmark_job, run_retrain_round_job

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

router = APIRouter(tags=["Review"])


@router.get("/review/label-sets", response_model=list[LabelSetSummary], dependencies=[Depends(verify_token)])
def list_label_sets(store: ProjectStore = Depends(get_current_store)) -> list[LabelSetSummary]:
    with store.get_sqlite_session() as session:
        return [
            LabelSetSummary(id=s.id, name=s.name, kind=s.kind, created_at=s.created_at.isoformat())
            for s in session.execute(select(LabelSet).order_by(LabelSet.created_at.asc())).scalars()
        ]


@router.post(
    "/review/label-sets",
    response_model=LabelSetSummary,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(verify_token)],
)
def create_label_set(req: LabelSetCreateRequest, store: ProjectStore = Depends(get_current_store)) -> LabelSetSummary:
    @retriable_uow()
    def _create() -> LabelSetSummary:
        with store.get_sqlite_session() as session:
            s = LabelSet(id=_uuid7_str(), name=req.name, kind=req.kind, created_at=datetime.now(UTC))
            session.add(s)
            session.commit()
            return LabelSetSummary(id=s.id, name=s.name, kind=s.kind, created_at=s.created_at.isoformat())

    return _create()


def _select_active_oasis_indices(responses: list[ReviewRoundDetailResponse]) -> list[int]:
    by_ls: dict[str, list[int]] = {}
    for idx, resp in enumerate(responses):
        if not resp.is_holdout:
            by_ls.setdefault(resp.label_set_id, []).append(idx)
    chosen: list[int] = []
    for idxs in by_ls.values():
        active = next((i for i in idxs if responses[i].status == "in_progress"), None)
        non_aborted = next((i for i in idxs if responses[i].status != "aborted"), None)
        chosen.append(active if active is not None else (non_aborted if non_aborted is not None else idxs[0]))
    return chosen


def _attach_latest_oasis_metrics(
    store: ProjectStore, responses: list[ReviewRoundDetailResponse], mv_thresholds: dict[str, float]
) -> list[ReviewRoundDetailResponse]:
    oasis_cache: dict[tuple[str, str], OasisActiveInferenceMetrics | None] = {}
    for idx in _select_active_oasis_indices(responses):
        resp = responses[idx]
        key = (resp.model_in_version, resp.label_set_id)
        if key not in oasis_cache:
            oasis_cache[key] = _compute_round_oasis_metrics(
                store,
                resp.model_in_version,
                mv_thresholds.get(resp.model_in_version, 0.0),
                label_set_id=resp.label_set_id,
            )
        if oasis_cache[key] is not None:
            responses[idx] = resp.model_copy(update={"oasis_metrics": oasis_cache[key]})
    return responses


@router.get("/review/rounds", response_model=list[ReviewRoundDetailResponse], dependencies=[Depends(verify_token)])
def list_review_rounds(
    label_set_id: str | None = None, store: ProjectStore = Depends(get_current_store)
) -> list[ReviewRoundDetailResponse]:
    with store.get_sqlite_session() as session:
        q = select(ReviewRound).where(ReviewRound.label_set_id == label_set_id) if label_set_id else select(ReviewRound)
        rows = list(session.execute(q.order_by(ReviewRound.started_at.desc())).scalars())
        counts = round_labeled_counts(session, [r.id for r in rows], store=store)
        ls_kinds = {str(s.id): str(s.kind) for s in session.scalars(select(LabelSet))}
        mv_vers = list({str(r.model_in_version) for r in rows if r.model_in_version})
        mv_thresholds = (
            {
                str(m.version): float(m.threshold_weight)
                for m in session.scalars(select(ModelVersion).where(ModelVersion.version.in_(mv_vers)))
            }
            if mv_vers
            else {}
        )
        responses = [
            round_to_response(r, labeled_count=counts.get(r.id, 0), label_set_kind=ls_kinds.get(r.label_set_id))
            for r in rows
        ]
    return _attach_latest_oasis_metrics(store, responses, mv_thresholds)


def _model_order_key(mv: ModelVersion) -> tuple[datetime, int, int, str]:
    digits = str(mv.version or "").removeprefix("v")
    is_num = digits.isascii() and digits.isdigit()
    return (mv.created_at, 1 if is_num else 0, int(digits) if is_num else 0, str(mv.version or ""))


def _resolve_round_chain_model(session: Session, label_set_id: str, active_mv: ModelVersion) -> ModelVersion:
    stmt = (
        select(ReviewRound.model_out_version)
        .where(
            ReviewRound.label_set_id == label_set_id,
            ReviewRound.status != "aborted",
            ReviewRound.model_out_version.is_not(None),
        )
        .order_by(ReviewRound.finished_at.desc().nulls_last(), ReviewRound.started_at.desc(), ReviewRound.id.desc())
    )
    for out_ver in session.scalars(stmt):
        if out_ver and (cand := resolve_model_version(session, str(out_ver))) is not None:
            return cand if _model_order_key(cand) > _model_order_key(active_mv) else active_mv
    return active_mv


@router.post("/review/rounds", response_model=ReviewRoundDetailResponse, dependencies=[Depends(verify_token)])
def create_review_round(
    req: ReviewRoundCreateRequest, store: ProjectStore = Depends(get_current_store)
) -> ReviewRoundDetailResponse:
    active_model = store.get_active_or_latest_model()
    if active_model is None:
        raise prob(
            status.HTTP_409_CONFLICT,
            "NO_TRAINED_MODEL",
            "No trained model version found. Train a model before starting a review round.",
            "Run EM training via POST /api/v1/training/run before creating a review round.",
        )
    rr_id = _uuid7_str()
    cfg = store.read_config()

    @retriable_uow()
    def _read_prior() -> tuple[ModelVersion, str, list[Any], list[Any], list[Any], list[Any], list[Any]]:
        with store.get_sqlite_session() as session:
            ls = session.get(LabelSet, req.label_set_id)
            if ls is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND, detail=f"LabelSet '{req.label_set_id}' not found"
                )
            chained_mv = _resolve_round_chain_model(session, req.label_set_id, active_model)
            rounds = list(
                session.execute(
                    select(ReviewRound.id, ReviewRound.record_ids_json, ReviewRound.status).where(
                        ReviewRound.label_set_id == req.label_set_id
                    )
                ).all()
            )
            labels = list(
                session.execute(
                    select(Label.src_l, Label.uid_l, Label.src_r, Label.uid_r)
                    .where(Label.label_set_id == req.label_set_id)
                    .distinct()
                ).all()
            )
            imp_ids = select(LabelSet.id).where(LabelSet.kind == "imported")
            imp_labels = list(
                session.execute(
                    select(Label.src_l, Label.uid_l, Label.src_r, Label.uid_r)
                    .where(Label.label_set_id.in_(imp_ids))
                    .distinct()
                ).all()
            )
            ho_ids = select(LabelSet.id).where(LabelSet.kind == "holdout")
            ho_rounds = list(
                session.execute(
                    select(ReviewRound.id, ReviewRound.record_ids_json, ReviewRound.status).where(
                        ReviewRound.label_set_id.in_(ho_ids)
                    )
                ).all()
            )
            ho_labels = list(
                session.execute(
                    select(Label.src_l, Label.uid_l, Label.src_r, Label.uid_r)
                    .where(Label.label_set_id.in_(ho_ids))
                    .distinct()
                ).all()
            )
            return chained_mv, str(ls.kind), rounds, labels, imp_labels, ho_rounds, ho_labels

    eff_mv, ls_kind, prior_rounds, prior_labels, imp_labels, ho_rounds, ho_labels = _read_prior()
    model_ver = eff_mv.version
    threshold_w = float(eff_mv.threshold_weight)
    suspicious_uids = _collect_suspicious_uids(eff_mv)
    if ls_kind == "holdout":
        raise prob(
            status.HTTP_409_CONFLICT,
            "HOLDOUT_ACTIVE_ROUND_FORBIDDEN",
            "Cannot create an unstratified active-learning round on a holdout label set.",
            "Use POST /api/v1/review/holdout-sample to generate a stratified 4-band holdout round, or select a 'human' label set.",
        )
    sample_ids = _sample_round_ids(
        store,
        req,
        cfg,
        model_ver,
        threshold_w,
        rr_id,
        prior_rounds,
        prior_labels,
        suspicious_uids,
        imported_labels=imp_labels,
        holdout_rounds=ho_rounds,
        holdout_labels=ho_labels,
    )
    if not sample_ids:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="No candidate pairs available in review pool for active learning round",
        )

    oasis_metrics = _compute_round_oasis_metrics(store, model_ver, threshold_w, label_set_id=req.label_set_id)

    @retriable_uow()
    def _save_round() -> ReviewRoundDetailResponse:
        with store.get_sqlite_session() as session:
            rr = ReviewRound(
                id=rr_id,
                label_set_id=req.label_set_id,
                model_in_version=model_ver,
                record_ids_json=sample_ids,
                started_at=datetime.now(UTC),
            )
            session.add(rr)
            session.commit()
            return ReviewRoundDetailResponse(
                id=rr.id,
                label_set_id=rr.label_set_id,
                label_set_kind=ls_kind,
                is_holdout=False,
                model_in_version=rr.model_in_version,
                labeled_count=0,
                record_ids=cast("list[str | int]", sample_ids),
                started_at=rr.started_at.isoformat(),
                oasis_metrics=oasis_metrics,
            )

    return _save_round()


@router.put(
    "/review/rounds/{round_id}/cursor", response_model=ReviewRoundDetailResponse, dependencies=[Depends(verify_token)]
)
def update_round_cursor(
    round_id: str, req: ReviewCursorUpdateRequest, store: ProjectStore = Depends(get_current_store)
) -> ReviewRoundDetailResponse:
    @retriable_uow()
    def _update() -> tuple[ReviewRoundDetailResponse, bool]:
        with store.get_sqlite_session() as session:
            if (rr := session.get(ReviewRound, round_id)) is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND, detail=f"Review round '{round_id}' not found"
                )
            ls = session.get(LabelSet, rr.label_set_id)
            if req.status == "completed":
                _ensure_holdout_round_completable(session, rr, ls.kind if ls else None)
            rr.current_index = req.current_index
            status_changed = bool(req.status and req.status != rr.status)
            if req.status:
                rr.status = req.status
                if req.status in ("completed", "aborted") and rr.finished_at is None:
                    rr.finished_at = datetime.now(UTC)
            session.add(rr)
            session.commit()
            if status_changed:
                invalidate_cache_sync("charts")
            resp = round_to_response(
                rr,
                labeled_count=round_labeled_counts(session, [rr.id], store=store).get(rr.id, 0),
                label_set_kind=ls.kind if ls else None,
            )
            return resp, bool(status_changed and req.status in ("completed", "ready_to_retrain"))

    resp, should_backup = _update()
    if should_backup:
        store.backup_sqlite()
    return resp


@router.post(
    "/review/rounds/{round_id}/retrain",
    response_model=JobSubmitResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(verify_token)],
)
def retrain_round(
    round_id: str, exclude_suspected_mislabels: bool = False, store: ProjectStore = Depends(get_current_store)
) -> JobSubmitResponse:
    @retriable_uow()
    def _load_label_set_id() -> str:
        with store.get_sqlite_session() as session:
            if (rr := session.get(ReviewRound, round_id)) is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND, detail=f"Review round '{round_id}' not found"
                )
            ls = session.get(LabelSet, rr.label_set_id)
            if is_holdout_round(rr, ls.kind if ls is not None else None):
                raise prob(
                    status.HTTP_409_CONFLICT,
                    "HOLDOUT_RETRAIN_FORBIDDEN",
                    "Cannot retrain model using holdout evaluation dataset.",
                    "Use an active-learning ('human') review round to retrain the model; holdout sets are quarantined for unbiased evaluation.",
                )
            return rr.label_set_id

    label_set_id = _load_label_set_id()
    store.backup_sqlite()
    jm = review_hook("job_manager", job_manager)
    job_id = jm.submit_job(
        store=store,
        kind="retrain_round",
        params={
            "round_id": round_id,
            "label_set_id": label_set_id,
            "kind": "retrain_round",
            "exclude_suspected_mislabels": exclude_suspected_mislabels,
        },
        runner=run_retrain_round_job,
    )
    return JobSubmitResponse(job_id=job_id, message="Round retrain job queued")


@router.post("/review/holdout-sample", response_model=HoldoutSampleDetailResponse, dependencies=[Depends(verify_token)])
def holdout_sample(
    req: Annotated[HoldoutSampleRequest | None, Body()] = None, store: ProjectStore = Depends(get_current_store)
) -> HoldoutSampleDetailResponse:
    eff_req, cuts, per_band = _parse_holdout_sample_request(req)
    cfg = store.read_config()
    eff_seed = resolve_project_seed(cfg, eff_req.seed)
    req_mv = eff_req.model_version.strip() if eff_req.model_version else None
    mv = store.get_active_or_latest_model(req_mv)
    if req_mv and mv is None:
        raise prob(
            status.HTTP_404_NOT_FOUND,
            "MODEL_NOT_FOUND",
            f"Model version '{req_mv}' not found.",
            "Specify an existing model version or omit model_version.",
        )
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        if not resolve_input_tables(con, cfg):
            raise prob(
                status.HTTP_409_CONFLICT,
                "NO_INPUT_SOURCES",
                "No ingested source tables found in project.",
                "Ingest at least one dataset before building a measuring sample.",
            )
        cur_bhash, b_src, s_src = _resolve_sync_holdout_sources(con, store, mv, cfg, min_cutpoint=cuts[0])
        if s_src is None or mv is None:
            _ensure_holdout_pipeline_ready(cfg, mv)
        cur_row_counts = compute_source_row_counts(con, cfg, store)
        ls_id, existing = _find_or_create_holdout_set_and_round(
            store, eff_req, cuts, per_band, cur_bhash, eff_seed, cur_row_counts
        )
        if existing is not None:
            return _holdout_response_from_round(existing, cuts, "Reused existing holdout measuring sample")
        if s_src is not None and mv is not None:
            rr, _ = persist_holdout_sample_round(
                con,
                store,
                label_set_id=ls_id,
                model_version=mv.version,
                blocked_src=b_src,
                scored_src=s_src,
                cutpoints=cuts,
                n_per_band=per_band,
                seed=eff_seed,
                blocking_hash=cur_bhash,
            )
            invalidate_cache_sync("charts")
            rr_resp = round_to_response(rr, labeled_count=0, label_set_kind="holdout")
            return _holdout_response_from_round(rr_resp, cuts, "Holdout measuring sample ready")
    job_params: dict[str, Any] = {
        "label_set_id": ls_id,
        "cutpoints": cuts,
        "n_per_band": per_band,
        "seed": eff_seed,
        "model_version": eff_req.model_version,
    }
    jm = review_hook("job_manager", job_manager)
    job_id = jm.submit_job(store=store, kind="benchmark", params=job_params, runner=run_holdout_benchmark_job)
    return HoldoutSampleDetailResponse(
        status="queued", job_id=job_id, label_set_id=ls_id, cutpoints=cuts, message="Holdout benchmark job queued"
    )
