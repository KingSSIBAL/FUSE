"""Review router endpoints for SLT iframe tickets, wide scoring, and tool page rendering."""

from __future__ import annotations

import contextlib
import os
import secrets
import threading
import time
import uuid
from collections.abc import Mapping
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import HTMLResponse

from fused_engine.api.deps import get_current_store, prob, verify_token
from fused_engine.api.routers.dashboard import has_blind_locked_holdout_round
from fused_engine.api.routers.review_common import is_holdout_round
from fused_engine.api.routers.review_tickets.candidates import _load_active_review_settings
from fused_engine.api.routers.review_tickets.hydration import _collect_tool_wide_recs
from fused_engine.schemas import ReviewTicketResponse
from fused_engine.schemas.review_outputs import QueueSourceKind
from fused_engine.splink_layer.slt_scoring import render_labelling_tool_html
from fused_engine.sqlutil import preferred_uid_from_cfg
from fused_engine.storage.models import LabelSet, ReviewRound
from fused_engine.storage.store import ProjectStore

router = APIRouter(tags=["Review"])
_PROD_FRAME_ANCESTORS = ("http://tauri.localhost", "https://tauri.localhost")
_DEV_LOCAL_ORIGINS = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:1420",
    "http://127.0.0.1:1420",
)


def _allowed_slt_origins() -> tuple[list[str], set[str]]:
    ancestors = list(_PROD_FRAME_ANCESTORS)
    allowed = {*_PROD_FRAME_ANCESTORS, "tauri://localhost"}
    if os.environ.get("FUSE_DEV_MODE") == "1":
        dev = list(_DEV_LOCAL_ORIGINS)
        raw_port = os.environ.get("FUSED_FRONTEND_PORT", "").strip()
        if raw_port.isascii() and raw_port.isdigit() and 1 <= (port := int(raw_port)) <= 65535:
            dev.extend((f"http://127.0.0.1:{port}", f"http://localhost:{port}"))
        ancestors = list(dict.fromkeys([*ancestors, *dev]))
        allowed |= set(dev)
    return ancestors, allowed


def _build_tool_csp(nonce: str) -> str:
    ancestors, _ = _allowed_slt_origins()
    return f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'unsafe-inline'; img-src 'self' data:; font-src 'self' data:; frame-ancestors {' '.join(ancestors)}"


def _optional_request(request: Request) -> Request:
    return request


def _resolve_ticket_parent_origin(request: Request | None) -> str:
    raw_origin = request.headers.get("origin") if isinstance(request, Request) else None
    if raw_origin is None or not (origin := raw_origin.strip().rstrip("/")):
        return "http://tauri.localhost"
    _, allowed = _allowed_slt_origins()
    norm_map = {o.lower(): o for o in allowed}
    if (matched := norm_map.get(origin.lower())) is None:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Disallowed Origin for review tool ticket")
    return matched


def store_identity(store: ProjectStore | None) -> str | None:
    if store is None:
        return None
    return f"mem:{id(store)}" if store.in_memory else f"{store.project_dir.resolve()}:{id(store)}"


class TicketStore:
    def __init__(self, max_capacity: int = 1000) -> None:
        self._tickets: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()
        self._max_capacity = max_capacity
        self._active_project_key: str | None = None

    def clear(self) -> None:
        with self._lock:
            self._tickets.clear()
            self._active_project_key = None

    def issue_ticket_with_nonce(
        self,
        record_id: str = "",
        model_version: str | None = None,
        round_id: str | None = None,
        ttl_seconds: float = 60.0,
        scores_visible: bool = False,
        *,
        queue_source: str | None = None,
        bridge_id: str | None = None,
        project_key: str | None = None,
        parent_origin: str = "http://tauri.localhost",
    ) -> tuple[str, str]:
        now, tid, nonce = time.time(), str(uuid.uuid4()), secrets.token_hex(16)
        with self._lock:
            if project_key is not None:
                if self._active_project_key is not None and self._active_project_key != project_key:
                    self.clear()
                self._active_project_key = project_key
            for k in [k for k, v in self._tickets.items() if now > v.get("expiry", 0.0)]:
                self._tickets.pop(k, None)
            while len(self._tickets) >= self._max_capacity:
                self._tickets.pop(next(iter(self._tickets)), None)
            self._tickets[tid] = {
                "expiry": now + ttl_seconds,
                "record_id": record_id,
                "model_version": model_version,
                "round_id": round_id,
                "nonce": nonce,
                "scores_visible": bool(scores_visible),
                "queue_source": queue_source,
                "bridge_id": bridge_id,
                "project_key": project_key,
                "parent_origin": parent_origin,
            }
        return tid, nonce

    def validate_and_consume(self, ticket: str, *, project_key: str | None = None) -> dict[str, Any] | None:
        with self._lock:
            if (
                project_key is not None
                and self._active_project_key is not None
                and self._active_project_key != project_key
            ):
                for k in [k for k, v in self._tickets.items() if v.get("project_key") not in (None, project_key)]:
                    self._tickets.pop(k, None)
                self._active_project_key = project_key
            info = self._tickets.pop(ticket, None)
        if info is None or time.time() > info.get("expiry", 0.0):
            return None
        bound_key = info.get("project_key")
        return None if (bound_key is not None and bound_key != project_key) else info


ticket_store = TicketStore()


@router.get("/review/tool-ticket", response_model=ReviewTicketResponse, dependencies=[Depends(verify_token)])
def issue_tool_ticket(
    record_id: Annotated[str, Query(description="Target record identifier")] = "",
    model_version: Annotated[str | None, Query(description="Model version context")] = None,
    round_id: Annotated[str | None, Query(pattern=r"^[A-Za-z0-9_-]{1,64}$", description="Review round context")] = None,
    scores_visible: Annotated[bool, Query(description="Whether prediction scores are visible")] = False,
    queue_source: Annotated[QueueSourceKind | None, Query(description="Review queue source")] = None,
    bridge_id: Annotated[
        str | None, Query(pattern=r"^[A-Za-z0-9_-]{1,64}$", description="Bridge resolution item ID")
    ] = None,
    request: Annotated[Request | None, Depends(_optional_request)] = None,
) -> ReviewTicketResponse:
    parent_origin = _resolve_ticket_parent_origin(request)
    store = get_current_store()
    req_mv = model_version.strip() if model_version is not None else ""
    if req_mv and store.get_active_or_latest_model(req_mv) is None:
        raise prob(
            status.HTTP_404_NOT_FOUND,
            "MODEL_NOT_FOUND",
            f"Model version '{req_mv}' not found.",
            "Specify an existing model version or omit model_version.",
        )
    tid, nonce = ticket_store.issue_ticket_with_nonce(
        record_id,
        req_mv or None,
        round_id,
        60.0,
        scores_visible,
        queue_source=queue_source,
        bridge_id=bridge_id,
        project_key=store_identity(store),
        parent_origin=parent_origin,
    )
    return ReviewTicketResponse(ticket_id=tid, nonce=nonce, url=f"/api/v1/review/tool/{tid}", expires_in_s=60)


def _is_holdout_round_id(store: ProjectStore, round_id: Any) -> bool:
    if not round_id:
        return False
    with contextlib.suppress(Exception), store.get_sqlite_session() as session:
        if (rr := session.get(ReviewRound, str(round_id))) is not None:
            ls = session.get(LabelSet, rr.label_set_id)
            return is_holdout_round(rr, ls.kind if ls is not None else None)
    return False


def _store_has_blind_holdout(store: ProjectStore) -> bool:
    with contextlib.suppress(Exception), store.get_sqlite_session() as session:
        return has_blind_locked_holdout_round(session)
    return False


@router.get("/review/tool/{ticket}", response_class=HTMLResponse)
def get_tool_page(
    ticket: str,
    scores_visible: Annotated[bool | None, Query()] = None,
    store: ProjectStore = Depends(get_current_store),
) -> HTMLResponse:
    eff_store = store if hasattr(store, "read_config") else get_current_store()
    if not (ticket_info := ticket_store.validate_and_consume(ticket, project_key=store_identity(eff_store))):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired review tool ticket")
    record_id, nonce = str(ticket_info.get("record_id", "")), str(ticket_info.get("nonce", ""))
    parent_origin = str(ticket_info.get("parent_origin") or "http://tauri.localhost")
    holdout_locked = _is_holdout_round_id(eff_store, ticket_info.get("round_id")) or _store_has_blind_holdout(eff_store)
    show_preds = bool(ticket_info.get("scores_visible", False)) and (scores_visible is not False) and not holdout_locked
    cfg = eff_store.read_config()
    settings = _load_active_review_settings(eff_store, cfg, ticket_info.get("model_version"))
    pref_uid = str(settings.get("unique_id_column_name") or "").strip() or preferred_uid_from_cfg(cfg)
    wide_scored_recs = _collect_tool_wide_recs(eff_store, cfg, settings, ticket_info, record_id, pref_uid)
    hidden_cols = [
        t
        for s in (cfg.get("sources") or ())
        if isinstance(s, Mapping) and isinstance(t := s.get("truth_col"), str) and t.strip()
    ]
    if isinstance(top_tc := cfg.get("truth_col"), str) and top_tc.strip():
        hidden_cols.append(top_tc.strip())
    rendered = render_labelling_tool_html(
        comparisons_recs=wide_scored_recs,
        settings=settings,
        nonce=nonce,
        show_predictions=show_preds and not holdout_locked,
        hidden_columns=hidden_cols,
        holdout_locked=holdout_locked,
        parent_origin=parent_origin,
    )
    return HTMLResponse(
        content=rendered, headers={"Content-Security-Policy": _build_tool_csp(nonce), "Cache-Control": "no-store"}
    )
