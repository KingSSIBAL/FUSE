"""Holdout context resolution, SQLite label deduplication, and source row count helpers."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from fastapi import HTTPException, status
from sqlalchemy import select, text

from fused_engine.api.routers.dashboard_holdout_context.labels import _HOLDOUT_CACHE_LOCK as _HOLDOUT_CACHE_LOCK
from fused_engine.api.routers.dashboard_holdout_context.labels import _HOLDOUT_SCORED_CACHE as _HOLDOUT_SCORED_CACHE
from fused_engine.api.routers.dashboard_holdout_context.labels import _INT_TYPES as _INT_TYPES
from fused_engine.api.routers.dashboard_holdout_context.labels import _UNSURE_SCORE_SENTINEL as _UNSURE_SCORE_SENTINEL
from fused_engine.api.routers.dashboard_holdout_context.labels import (
    _canon_label_pair,
    _infer_single_label_source,
    _normalize_row_count_map,
)
from fused_engine.api.routers.dashboard_holdout_context.labels import (
    compute_source_row_counts as compute_source_row_counts,
)
from fused_engine.api.routers.dashboard_holdout_context.labels import (
    count_non_holdout_labels_sql as count_non_holdout_labels_sql,
)
from fused_engine.api.routers.dashboard_holdout_context.labels import load_sqlite_label_rows as load_sqlite_label_rows
from fused_engine.api.routers.dashboard_holdout_context.labels import (
    resolve_single_holdout_src as resolve_single_holdout_src,
)
from fused_engine.api.routers.dashboard_holdout_context.labels import store_source_row_counts as store_source_row_counts
from fused_engine.storage.models import Label, LabelSet, ReviewRound

logger = logging.getLogger(__name__)
EvalModeParam = Literal["auto", "holdout", "training"]


@dataclass(slots=True)
class HoldoutEvalContext:
    round_id: str | None
    label_set_id: str
    cutpoints: list[float]
    band_populations: list[float]
    pair_band_ci: dict[str, int]
    rows: list[tuple[str, str, float, str, str]]
    unsure_rows: list[tuple[str, str, str, str]] = field(default_factory=list)
    total_sampled: int = 0
    n_unsure: int = 0
    response_rate: float | None = None
    stale: bool = False
    stale_reason: str | None = None


def normalize_eval_mode(evaluation_mode: Any, holdout_round_id: Any) -> tuple[str, str | None]:
    rid = holdout_round_id.strip() if isinstance(holdout_round_id, str) and holdout_round_id.strip() else None
    mode = evaluation_mode.strip().lower() if isinstance(evaluation_mode, str) and evaluation_mode.strip() else "auto"
    if rid is not None:
        return "holdout", rid
    return mode, None


def _check_holdout_staleness(
    raw_meta: Any, mv_blocking_hash: str | None, cur_row_counts: Mapping[str, int] | None
) -> tuple[bool, str | None]:
    md = raw_meta if isinstance(raw_meta, Mapping) else {}
    reasons: list[str] = []
    ho_bhash = str(md.get("blocking_hash") or "").strip()
    cur_bhash = str(mv_blocking_hash or "").strip()
    if ho_bhash and cur_bhash and ho_bhash != cur_bhash:
        reasons.append(f"blocking rules changed (holdout {ho_bhash[:8]} vs model {cur_bhash[:8]})")
    ho_counts = _normalize_row_count_map(md.get("source_row_counts"))
    if ho_counts and cur_row_counts and dict(cur_row_counts) != ho_counts:
        reasons.append("source dataset row counts changed since holdout sampling")
    if not reasons:
        return False, None
    return True, "Holdout sample is stale: " + "; ".join(reasons) + ". Resample a fresh holdout set."


def _parse_holdout_meta(raw_meta: Any) -> tuple[list[float], list[float], dict[str, int]]:
    meta = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
    raw_cp = meta.get("cutpoints")
    cutpoints = [float(x) for x in raw_cp] if isinstance(raw_cp, (list, tuple)) and raw_cp else [-4.0, 0.0, 4.0]
    raw_nh = meta.get("N_h")
    pops = [float(x) for x in raw_nh] if isinstance(raw_nh, (list, tuple)) else []
    raw_pb = meta.get("pair_band")
    pb = {str(k).lower(): int(v) for k, v in raw_pb.items() if v is not None} if isinstance(raw_pb, Mapping) else {}
    return cutpoints, pops, pb


def _is_holdout_round_blind_locked(session: Any, rr: ReviewRound | None) -> bool:
    if rr is None or rr.status != "in_progress":
        return False
    total_target = len(rr.record_ids_json or [])
    if total_target <= 0:
        return False
    try:
        cnt = int(
            session.scalar(
                text(
                    "SELECT COUNT(*) FROM labels_current WHERE label_set_id = :lsid AND round_id = :rid AND clerical_match_score IS NOT NULL"
                ),
                {"lsid": rr.label_set_id, "rid": rr.id},
            )
            or 0
        )
    except Exception:
        cnt = len(
            list(
                session.scalars(
                    select(Label.id).where(
                        Label.label_set_id == rr.label_set_id,
                        Label.round_id == rr.id,
                        Label.clerical_match_score.is_not(None),
                    )
                ).all()
            )
        )
    return cnt < total_target


def _query_holdout_rows(
    session: Any, label_set_id: str, round_id: str | None
) -> list[tuple[str, str, float, str, str]]:
    base = "SELECT uid_l, uid_r, clerical_match_score, src_l, src_r FROM labels_current WHERE clerical_match_score IS NOT NULL AND label_set_id = :lsid"
    sql_q = f"{base} AND round_id = :rid" if round_id is not None else f"{base} AND round_id IS NULL"
    params: dict[str, Any] = {"lsid": label_set_id, **({"rid": round_id} if round_id is not None else {})}
    try:
        raw = list(session.execute(text(sql_q), params).all())
    except Exception:
        conds = [
            Label.clerical_match_score.is_not(None),
            Label.label_set_id == label_set_id,
            Label.round_id == round_id if round_id is not None else Label.round_id.is_(None),
        ]
        raw = list(
            session.execute(
                select(Label.uid_l, Label.uid_r, Label.clerical_match_score, Label.src_l, Label.src_r).where(*conds)
            ).all()
        )
    return [(str(r[0]), str(r[1]), float(r[2]), str(r[3] or ""), str(r[4] or "")) for r in raw]


def _query_holdout_unsure_rows(
    session: Any, label_set_id: str, round_id: str | None
) -> list[tuple[str, str, str, str]]:
    base = "SELECT uid_l, uid_r, src_l, src_r FROM labels_current WHERE clerical_match_score IS NULL AND label_set_id = :lsid"
    sql_q = f"{base} AND round_id = :rid" if round_id is not None else f"{base} AND round_id IS NULL"
    params: dict[str, Any] = {"lsid": label_set_id, **({"rid": round_id} if round_id is not None else {})}
    try:
        raw = list(session.execute(text(sql_q), params).all())
    except Exception:
        conds = [
            Label.clerical_match_score.is_(None),
            Label.label_set_id == label_set_id,
            Label.round_id == round_id if round_id is not None else Label.round_id.is_(None),
        ]
        raw = list(session.execute(select(Label.uid_l, Label.uid_r, Label.src_l, Label.src_r).where(*conds)).all())
    return [(str(r[0]), str(r[1]), str(r[2] or ""), str(r[3] or "")) for r in raw]


def _unannotated_holdout_pairs(
    session: Any,
    rr: ReviewRound,
    rows: Sequence[tuple[str, str, float, str, str]],
    unsure_rows: Sequence[tuple[str, str, str, str]],
) -> list[tuple[str, str, str, str]]:
    single_src = _infer_single_label_source(session, [(r[0], r[1], None, r[3], r[4]) for r in rows])
    seen = {_canon_label_pair(r[0], r[1], r[3], r[4], single_src) for r in rows}
    seen.update(_canon_label_pair(r[0], r[1], r[2], r[3], single_src) for r in unsure_rows)
    extra: list[tuple[str, str, str, str]] = []
    for raw_tok in rr.record_ids_json or ():
        parts = str(raw_tok).split(":::")
        if len(parts) != 4:
            continue
        sl, ul, sr, ur = parts
        key = _canon_label_pair(ul, ur, sl, sr, single_src)
        if key not in seen:
            seen.add(key)
            extra.append((ul, ur, sl, sr))
    return extra


def _build_holdout_ctx(
    session: Any,
    lsid: str,
    rr: ReviewRound | None,
    mv_blocking_hash: str | None,
    cur_row_counts: Mapping[str, int] | None,
) -> HoldoutEvalContext:
    raw_meta = rr.metrics_delta_json if rr is not None else None
    cp, pops, pb = _parse_holdout_meta(raw_meta)
    stale, stale_reason = (
        _check_holdout_staleness(raw_meta, mv_blocking_hash, cur_row_counts) if rr is not None else (False, None)
    )
    rid = rr.id if rr is not None else None
    if _is_holdout_round_blind_locked(session, rr):
        return HoldoutEvalContext(
            round_id=rid,
            label_set_id=lsid,
            cutpoints=cp,
            band_populations=pops,
            pair_band_ci=pb,
            rows=[],
            stale=stale,
            stale_reason=stale_reason,
        )
    rows = _query_holdout_rows(session, lsid, rid)
    unsure_rows = _query_holdout_unsure_rows(session, lsid, rid)
    target_n = len(rr.record_ids_json or []) if rr is not None else 0
    if rr is not None and target_n > len(rows) + len(unsure_rows):
        unsure_rows.extend(_unannotated_holdout_pairs(session, rr, rows, unsure_rows))
    explicit_unsure = len(unsure_rows)
    total_sampled = max(target_n, len(rows) + explicit_unsure)
    n_unsure = max(explicit_unsure, max(0, total_sampled - len(rows)))
    resp_rate = round(len(rows) / float(total_sampled), 4) if total_sampled > 0 else None
    return HoldoutEvalContext(
        round_id=rid,
        label_set_id=lsid,
        cutpoints=cp,
        band_populations=pops,
        pair_band_ci=pb,
        rows=rows,
        unsure_rows=unsure_rows,
        total_sampled=total_sampled,
        n_unsure=n_unsure,
        response_rate=resp_rate,
        stale=stale,
        stale_reason=stale_reason,
    )


def _collect_holdout_candidates(session: Any) -> list[tuple[str, ReviewRound | None]]:
    ho_lsids = list(
        session.scalars(
            select(LabelSet.id)
            .where(LabelSet.kind == "holdout")
            .order_by(LabelSet.created_at.desc(), text("rowid DESC"))
        ).all()
    )
    ho_set = set(ho_lsids)
    candidates: list[tuple[str, ReviewRound | None]] = []
    for rr in session.scalars(
        select(ReviewRound)
        .where(ReviewRound.status != "aborted")
        .order_by(ReviewRound.started_at.desc(), text("rowid DESC"))
    ).all():
        md = rr.metrics_delta_json if isinstance(rr.metrics_delta_json, Mapping) else {}
        if rr.label_set_id in ho_set or md.get("kind") == "holdout_4band":
            candidates.append((rr.label_set_id, rr))
    seen_lsids = {lsid for lsid, _ in candidates}
    candidates.extend((lsid, None) for lsid in ho_lsids if lsid not in seen_lsids)
    return candidates


def has_blind_locked_holdout_round(session: Any) -> bool:
    return any(
        _is_holdout_round_blind_locked(session, rr) for _, rr in _collect_holdout_candidates(session) if rr is not None
    )


def _select_auto_holdout_target(
    session: Any,
    *,
    mv_blocking_hash: str | None = None,
    cur_row_counts: Mapping[str, int] | None = None,
    skip_stale: bool = False,
) -> tuple[str, ReviewRound | None] | None:
    candidates = _collect_holdout_candidates(session)
    if not candidates:
        return None
    for lsid, rr in candidates:
        if rr is not None and _is_holdout_round_blind_locked(session, rr):
            continue
        if (
            skip_stale
            and rr is not None
            and _check_holdout_staleness(rr.metrics_delta_json, mv_blocking_hash, cur_row_counts)[0]
        ):
            continue
        if _query_holdout_rows(session, lsid, rr.id if rr is not None else None):
            return lsid, rr
    return None if skip_stale else candidates[0]


def resolve_holdout_evaluation_context(
    session: Any,
    *,
    holdout_round_id: str | None = None,
    mv_blocking_hash: str | None = None,
    cur_row_counts: Mapping[str, int] | None = None,
    skip_stale: bool = False,
) -> HoldoutEvalContext | None:
    if isinstance(holdout_round_id, str) and (rid := holdout_round_id.strip()):
        rr = session.get(ReviewRound, rid)
        if rr is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail=f"Holdout review round '{rid}' not found."
            )
        return _build_holdout_ctx(session, rr.label_set_id, rr, mv_blocking_hash, cur_row_counts)
    target = _select_auto_holdout_target(
        session, mv_blocking_hash=mv_blocking_hash, cur_row_counts=cur_row_counts, skip_stale=skip_stale
    )
    if target is None:
        return None
    lsid, rr = target
    return _build_holdout_ctx(session, lsid, rr, mv_blocking_hash, cur_row_counts)
