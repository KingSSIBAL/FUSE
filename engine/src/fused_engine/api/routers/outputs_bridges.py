"""Outputs bridge listing and resolution routes."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from datetime import UTC, datetime
from typing import Annotated, Any, cast

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm.attributes import flag_modified

from fused_engine.api.deps import get_current_store, prob, verify_token
from fused_engine.api.routers.outputs_export import _mark_stages_stale
from fused_engine.cache import invalidate_cache_sync
from fused_engine.cluster.incremental import _parse_bridge_candidates
from fused_engine.cluster.runner import apply_bridge_resolution_to_clusters
from fused_engine.export import execute_clusters_export_job as execute_clusters_export_job
from fused_engine.schemas import BridgeItemResponse, BridgeResolveRequest, BridgeResolveResponse
from fused_engine.storage.database import with_db_retry
from fused_engine.storage.models import (
    BridgeResolution,
    ClusterTombstone,
    Job,
    ModelVersion,
    canonical_model_version_id,
)
from fused_engine.storage.store import ProjectStore

router = APIRouter(tags=["Outputs"], dependencies=[Depends(verify_token)])


def _extract_job_model_version(job_params: Any) -> str | None:
    if isinstance(job_params, Mapping) and isinstance(raw := job_params.get("model_version"), str) and raw.strip():
        return canonical_model_version_id(raw.strip())
    return None


def _bridge_matches_version_filter(job_mv: str | None, req_ver: str | None, active_ver: str | None) -> bool:
    if not req_ver:
        return True
    target = canonical_model_version_id(req_ver)
    if job_mv is not None:
        return job_mv == target
    return active_ver is None or canonical_model_version_id(active_ver) == target


@router.get("/outputs/bridges", response_model=list[BridgeItemResponse])
def list_bridge_items(
    model_version: Annotated[str | None, Query()] = None, store: ProjectStore = Depends(get_current_store)
) -> list[BridgeItemResponse]:
    clean_mv = model_version.strip() or None if isinstance(model_version, str) else None
    active_mv_obj = store.get_active_or_latest_model()
    active_ver = str(active_mv_obj.version) if active_mv_obj and active_mv_obj.version else None
    eff_filter = clean_mv or active_ver
    with store.get_sqlite_session() as session:
        rows = session.execute(
            select(BridgeResolution, Job.created_at, Job.params_json)
            .outerjoin(Job, BridgeResolution.incremental_job_id == Job.id)
            .where(BridgeResolution.status == "pending")
        ).all()
        items: list[BridgeItemResponse] = []
        for r, job_created, job_params in rows:
            job_mv = _extract_job_model_version(job_params)
            if not _bridge_matches_version_filter(job_mv, eff_filter, active_ver):
                continue
            cids, weights = _parse_bridge_candidates(r.candidate_cluster_ids_json)
            items.append(
                BridgeItemResponse(
                    id=str(r.id),
                    record_id=str(r.uid),
                    source_dataset=str(r.src or ""),
                    candidate_cluster_ids=cids,
                    match_weights=weights,
                    model_version=job_mv,
                    created_at=(
                        jc.isoformat()
                        if (jc := cast("datetime | None", job_created)) is not None
                        else datetime.now(UTC).isoformat()
                    ),
                )
            )
        return items


def _apply_bridge_resolution_to_clusters(
    store: ProjectStore,
    br_uid: str,
    cand_cids: list[str],
    action: str,
    target_cid: str,
    *,
    br_src: str | None = None,
    model_version: str | None = None,
) -> Callable[[bool], None] | None:
    try:
        return apply_bridge_resolution_to_clusters(
            store, br_uid, cand_cids, action, target_cid, br_src=br_src, model_version=model_version
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to persist bridge resolution to cluster store: {exc}",
        ) from exc


def _default_bridge_target_cid(br_id: str, action: str, cands: list[str], weights: Mapping[str, float]) -> str:
    if action == "new_cluster" or not cands:
        return f"bridge_{br_id}"
    if action == "attach" and weights:
        return max(cands, key=lambda cid: weights.get(cid, float("-inf")))
    return cands[0]


@with_db_retry()
def _load_pending_bridge(
    store: ProjectStore, bridge_id: str, req: BridgeResolveRequest
) -> tuple[str, str, list[str], str, str | None]:
    with store.get_sqlite_session() as session:
        if (br := session.get(BridgeResolution, bridge_id)) is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Bridge item '{bridge_id}' not found")
        if br.status == "resolved":
            raise prob(
                status.HTTP_409_CONFLICT,
                "BRIDGE_ALREADY_RESOLVED",
                f"Bridge item '{bridge_id}' has already been resolved.",
                "Refresh the pending bridge items list before resolving.",
            )
        cands, weights = _parse_bridge_candidates(br.candidate_cluster_ids_json)
        if (
            req.action in ("attach", "merge")
            and req.target_cluster_id is not None
            and req.target_cluster_id not in cands
        ):
            raise prob(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "INVALID_TARGET_CLUSTER_ID",
                f"target_cluster_id '{req.target_cluster_id}' is not in candidate_cluster_ids {cands}.",
                "Specify a target_cluster_id from candidate_cluster_ids.",
            )
        tcid = str(
            req.target_cluster_id
            if req.target_cluster_id is not None
            else _default_bridge_target_cid(str(br.id), req.action, cands, weights)
        )
        job_obj = session.get(Job, br.incremental_job_id) if br.incremental_job_id else None
        return (
            str(br.uid),
            str(br.src or ""),
            cands,
            tcid,
            _extract_job_model_version(job_obj.params_json if job_obj else None),
        )


def _update_parent_bridge_job_and_staleness(session: Any, br_row: BridgeResolution, action: str) -> None:
    if br_row.incremental_job_id and (job_obj := session.get(Job, br_row.incremental_job_id)) is not None:
        params = dict(job_obj.params_json or {})
        stat_key = "new_singletons" if action == "new_cluster" else "directly_attached"
        params[stat_key] = int(params.get(stat_key) or 0) + 1
        if "bridge_items_queued" in params and isinstance(params["bridge_items_queued"], int):
            params["bridge_items_queued"] = max(0, params["bridge_items_queued"] - 1)
        job_obj.params_json = params
        session.add(job_obj)
    _mark_stages_stale(session, ("export", "outputs"), "Cluster assignments updated by bridge resolution")


def _finite_weight(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return round(float(val), 4)
    return None


def _merge_bridge_candidate_entry(out: list[Any], pos: dict[str, int], mapped: str, item: Any) -> bool:
    w_in = _finite_weight(item.get("weight")) if isinstance(item, Mapping) else None
    if mapped not in pos:
        entry: Any = {**item, "id": mapped} if isinstance(item, Mapping) else mapped
        pos[mapped] = len(out)
        out.append(entry)
        return False
    if w_in is not None:
        idx = pos[mapped]
        prev = out[idx]
        prev_w = _finite_weight(prev.get("weight")) if isinstance(prev, Mapping) else None
        best_w = max(prev_w, w_in) if prev_w is not None else w_in
        out[idx] = {**(dict(prev) if isinstance(prev, Mapping) else {}), "id": mapped, "weight": best_w}
    return True


def _rewrite_bridge_candidates(
    raw: Sequence[Any] | None, old_cids: AbstractSet[str], target_cid: str
) -> tuple[list[Any], bool]:
    out: list[Any] = []
    pos: dict[str, int] = {}
    changed = False
    for item in raw or ():
        cid = str(item.get("id", "")).strip() if isinstance(item, Mapping) else str(item).strip()
        if not cid:
            continue
        mapped = target_cid if cid in old_cids else cid
        if mapped != cid:
            changed = True
        if _merge_bridge_candidate_entry(out, pos, mapped, item):
            changed = True
    return out, changed


def _rewrite_pending_bridges_after_merge(
    session: Any, br_row: BridgeResolution, cand_cids: Sequence[str], target_cid: str
) -> None:
    old_cids = {c for c in cand_cids if c != target_cid}
    if not old_cids:
        return
    br_job = session.get(Job, br_row.incremental_job_id) if br_row.incremental_job_id else None
    br_mv = _extract_job_model_version(br_job.params_json if br_job else None)
    active_mv = session.scalar(select(ModelVersion.version).where(ModelVersion.applied.is_(True)))
    active_ver = str(active_mv) if active_mv else None
    eff_filter = br_mv or active_ver
    rows = session.execute(
        select(BridgeResolution, Job.params_json)
        .outerjoin(Job, BridgeResolution.incremental_job_id == Job.id)
        .where(BridgeResolution.status == "pending", BridgeResolution.id != br_row.id)
    ).all()
    for other_br, other_params in rows:
        if not _bridge_matches_version_filter(_extract_job_model_version(other_params), eff_filter, active_ver):
            continue
        rewritten, changed = _rewrite_bridge_candidates(other_br.candidate_cluster_ids_json, old_cids, target_cid)
        if changed:
            other_br.candidate_cluster_ids_json = rewritten
            flag_modified(other_br, "candidate_cluster_ids_json")
            session.add(other_br)


@with_db_retry()
def _commit_bridge_resolved(
    store: ProjectStore, bridge_id: str, action: str, target_cid: str, cand_cids: Sequence[str] | None = None
) -> None:
    with store.get_sqlite_session() as session:
        if (br_row := session.get(BridgeResolution, bridge_id)) is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Bridge item '{bridge_id}' not found")
        if br_row.status == "resolved":
            raise prob(
                status.HTTP_409_CONFLICT,
                "BRIDGE_ALREADY_RESOLVED",
                f"Bridge item '{bridge_id}' has already been resolved.",
                "Refresh the pending bridge items list before resolving.",
            )
        br_row.status, br_row.resolution_action, br_row.target_cluster_id, br_row.resolved_at = (
            "resolved",
            action,
            target_cid,
            datetime.now(UTC),
        )
        session.add(br_row)
        if action == "merge":
            eff_cands = (
                list(cand_cids)
                if cand_cids is not None
                else _parse_bridge_candidates(br_row.candidate_cluster_ids_json)[0]
            )
            _rewrite_pending_bridges_after_merge(session, br_row, eff_cands, target_cid)
            for old_cid in sorted({c for c in eff_cands if c != target_cid}):
                session.add(
                    ClusterTombstone(
                        old_cluster_id=old_cid,
                        new_cluster_id=target_cid,
                        event_type="merge",
                        batch_id=f"bridge_{bridge_id}",
                    )
                )
        _update_parent_bridge_job_and_staleness(session, br_row, action)
        session.commit()


_BRIDGE_CONFLICT_JOB_KINDS = ("cluster", "graph_metrics", "incremental_match", "match_incremental")
_ACTIVE_JOB_STATUSES = ("queued", "running", "pending")


@with_db_retry()
def _ensure_no_active_cluster_jobs(store: ProjectStore) -> None:
    with store.get_sqlite_session() as session:
        active = session.scalar(
            select(Job).where(Job.status.in_(_ACTIVE_JOB_STATUSES), Job.kind.in_(_BRIDGE_CONFLICT_JOB_KINDS)).limit(1)
        )
    if active is not None:
        raise prob(
            status.HTTP_409_CONFLICT,
            "CLUSTER_JOB_ACTIVE",
            f"Cannot resolve bridge while {active.kind} job '{active.id}' is {active.status}.",
            "Wait for the active clustering or incremental matching job to finish before resolving bridge items.",
        )


@router.post("/outputs/bridges/{bridge_id}/resolve", response_model=BridgeResolveResponse)
def resolve_bridge(
    bridge_id: str, req: BridgeResolveRequest, store: ProjectStore = Depends(get_current_store)
) -> BridgeResolveResponse:
    sqlite_lock = getattr(store, "_sqlite_lock", None) or contextlib.nullcontext()
    lock_ctx = getattr(store, "_lock", None) or contextlib.nullcontext()
    with sqlite_lock, lock_ctx:
        _ensure_no_active_cluster_jobs(store)
        br_uid, br_src, cand_cids, target_cid, br_mv = _load_pending_bridge(store, bridge_id, req)
        finalize_clusters = _apply_bridge_resolution_to_clusters(
            store, br_uid, cand_cids, req.action, target_cid, br_src=br_src, model_version=br_mv
        )
        try:
            _commit_bridge_resolved(store, bridge_id, req.action, target_cid, cand_cids=cand_cids)
        except Exception:
            if callable(finalize_clusters):
                finalize_clusters(False)
            raise
        if callable(finalize_clusters):
            finalize_clusters(True)
    for ns in ("tables", "dashboard", "outputs", "charts"):
        invalidate_cache_sync(ns)
    return BridgeResolveResponse(bridge_id=bridge_id, status="resolved")
