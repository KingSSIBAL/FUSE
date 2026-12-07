"""Review router endpoints for worksheet export and simulation-oracle auto-labeling."""

from __future__ import annotations

import contextlib
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Body, Depends, status

from fused_engine.api.deps import count_decided_labels, get_current_store, prob, verify_token
from fused_engine.api.routers.review_common import invalidate_label_stages, is_holdout_round, round_to_response
from fused_engine.api.routers.review_oracle.oracle import (
    _build_round_oracle_lookup,
    _get_in_progress_round,
    _insert_oracle_labels,
)
from fused_engine.api.routers.review_oracle.worksheet import (
    _build_worksheet_arrow_table,
    _load_worksheet_round_context,
    _resolve_worksheet_dest_and_format,
    _write_worksheet_export,
)
from fused_engine.cache import invalidate_cache_sync
from fused_engine.schemas import WorksheetExportRequest, WorksheetExportResponse
from fused_engine.schemas.review_outputs import ReviewRoundDetailResponse
from fused_engine.storage.database import retriable_uow
from fused_engine.storage.models import LabelSet
from fused_engine.storage.store import ProjectStore

router = APIRouter(tags=["Review"])


@retriable_uow()
def _commit_auto_label_round(round_id: str, store: ProjectStore) -> ReviewRoundDetailResponse:
    with store.get_sqlite_session() as session:
        rr = _get_in_progress_round(session, round_id)
        ls = session.get(LabelSet, rr.label_set_id)
        is_holdout = is_holdout_round(rr, ls.kind if ls is not None else None)
        record_ids = [str(x) for x in (rr.record_ids_json or [])]
        with contextlib.closing(store.get_duckdb_cursor()) as con:
            oracle = _build_round_oracle_lookup(con, store, session, round_id, record_ids)
        labeled_count = _insert_oracle_labels(session, rr, oracle)
        if record_ids and not oracle.has_truth and labeled_count == 0:
            raise prob(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "NO_TRUTH_LABELS_MATCHED",
                "No ground-truth cluster values matched the pairs in this review round.",
                "Select a populated ground-truth column or label pairs manually.",
            )
        total_target = len(record_ids)
        if is_holdout:
            if total_target == 0 or labeled_count >= total_target:
                rr.current_index = total_target
                rr.status = "completed"
                rr.finished_at = datetime.now(UTC)
            else:
                rr.current_index = labeled_count
        else:
            rr.current_index = total_target
            rr.status = "ready_to_retrain"
        session.add(rr)
        invalidate_label_stages(session, "Simulation oracle auto-labeled pairs")
        session.commit()
        store.update_table_count("labels", count_decided_labels(session))
        invalidate_cache_sync("charts")
        return round_to_response(rr, labeled_count=labeled_count, label_set_kind=ls.kind if ls is not None else None)


@router.post(
    "/review/rounds/{round_id}/export-worksheet",
    response_model=WorksheetExportResponse,
    dependencies=[Depends(verify_token)],
)
def export_round_worksheet(
    round_id: str,
    req: Annotated[WorksheetExportRequest | None, Body()] = None,
    store: ProjectStore = Depends(get_current_store),
) -> WorksheetExportResponse:
    try:
        dest_path, fmt = _resolve_worksheet_dest_and_format(round_id, req, store)
    except (ValueError, OSError) as exc:
        raise prob(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "INVALID_WORKSHEET_EXPORT",
            str(exc),
            "Provide a valid .xlsx or .csv worksheet export destination path.",
        ) from exc
    record_ids, existing_labels, meta_truth = _load_worksheet_round_context(store, round_id)
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        arrow_tbl, col_names = _build_worksheet_arrow_table(
            con, store, round_id, record_ids, existing_labels, meta_truth
        )
        out_path = _write_worksheet_export(con, store, arrow_tbl, col_names, dest_path, fmt)
    return WorksheetExportResponse(
        status="exported",
        round_id=round_id,
        path=str(out_path),
        format=fmt,
        row_count=arrow_tbl.num_rows,
        columns=col_names,
    )


@router.post(
    "/review/rounds/{round_id}/auto-label",
    response_model=ReviewRoundDetailResponse,
    dependencies=[Depends(verify_token)],
)
def auto_label_round(round_id: str, store: ProjectStore = Depends(get_current_store)) -> ReviewRoundDetailResponse:
    resp = _commit_auto_label_round(round_id, store)
    store.backup_sqlite()
    return resp
