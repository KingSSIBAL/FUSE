"""Review router endpoints for SLT iframe tickets, wide scoring, and tool page rendering."""

from __future__ import annotations

import contextlib
import os
import secrets
import tempfile
import threading
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import HTMLResponse
from sqlalchemy import select

from fused_engine.api.deps import (
    fetch_records_by_uids,
    get_current_store,
    preferred_uid_from_cfg,
    prob,
    reconcile_link_type,
    verify_token,
)
from fused_engine.api.routers.dashboard import has_blind_locked_holdout_round
from fused_engine.api.routers.review_common import (
    candidate_uid_fragments,
    is_holdout_round,
    is_known_source_prefix,
    is_single_source_cfg,
    known_sources_from_cfg,
    load_round_candidate_pairs,
    lookup_hydrated_record,
    query_matching_uids,
    resolve_source_pk_map,
    review_hook,
    source_variants,
    split_anchor_source_uid,
    split_pair_id,
    strip_redundant_src_prefix,
    strip_src_norm_ci,
)
from fused_engine.cluster.incremental import _parse_bridge_candidates
from fused_engine.cluster.runner import resolve_clusters_uid_col
from fused_engine.schemas import ReviewTicketResponse
from fused_engine.schemas.review_outputs import QueueSourceKind
from fused_engine.splink_layer.slt_scoring import render_labelling_tool_html, score_pairs_wide
from fused_engine.sqlutil import (
    canonical_source_name,
    describe_cols,
    escape_identifier,
    is_valid_parquet,
    resolve_active_clusters_table,
    resolve_input_tables,
    resolve_link_type,
    resolve_pair_id_col,
    table_exists,
)
from fused_engine.storage.models import BridgeResolution, LabelSet, ReviewRound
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


def _matches_target_pair(
    rec: dict[str, Any], s_l: str | None, u_l: str, s_r: str | None, u_r: str, *, preferred_uid: str | None = None
) -> bool:
    cols = list(rec.keys())
    col_l = resolve_pair_id_col(cols, "l", preferred_uid=preferred_uid, default="unique_id_l") or "unique_id_l"
    col_r = resolve_pair_id_col(cols, "r", preferred_uid=preferred_uid, default="unique_id_r") or "unique_id_r"
    ru_l, ru_r = str(rec.get(col_l, "")), str(rec.get(col_r, ""))
    lmap = {c.lower(): c for c in cols}
    sl_k, sr_k = (
        lmap.get("source_dataset_l") or lmap.get("src_l") or "source_dataset_l",
        lmap.get("source_dataset_r") or lmap.get("src_r") or "source_dataset_r",
    )
    rs_l, rs_r = str(rec.get(sl_k) or "default"), str(rec.get(sr_k) or "default")

    def _eq(req_s: str | None, req_u: str, row_s: str, row_u: str) -> bool:
        req_sl, row_sl = (req_s or "").lower(), row_s.lower()
        return req_u == row_u and (
            not req_sl
            or req_sl == "default"
            or row_sl == "default"
            or req_sl == row_sl
            or canonical_source_name(req_sl) == canonical_source_name(row_sl)
        )

    return (_eq(s_l, str(u_l), rs_l, ru_l) and _eq(s_r, str(u_r), rs_r, ru_r)) or (
        _eq(s_l, str(u_l), rs_r, ru_r) and _eq(s_r, str(u_r), rs_l, ru_l)
    )


def _load_active_review_settings(store: ProjectStore, cfg: dict[str, Any], requested_mv: Any) -> dict[str, Any]:
    srcs = [s for s in (cfg.get("sources") or ()) if isinstance(s, dict)]
    uid_col = preferred_uid_from_cfg(cfg) or "unique_id"
    settings: dict[str, Any] = {
        "unique_id_column_name": uid_col,
        "link_type": resolve_link_type(cfg, len(srcs)),
        "comparisons": cfg.get("comparisons") or [],
        "blocking_rules_to_generate_predictions": cfg.get("blocking") or [],
    }
    req_mv = str(requested_mv).strip() if requested_mv is not None else ""
    mv = store.get_active_or_latest_model(req_mv or None)
    if req_mv and mv is None:
        raise prob(
            status.HTTP_404_NOT_FOUND,
            "MODEL_NOT_FOUND",
            f"Model version '{req_mv}' not found.",
            "Specify an existing model version or omit model_version.",
        )
    if mv is not None and mv.settings_json:
        cleaned_mv = {k: v for k, v in mv.settings_json.items() if not str(k).startswith("__fuse_")}
        settings = {**settings, **cleaned_mv}
        mv_uid = str(cleaned_mv.get("unique_id_column_name") or "").strip()
        if not mv_uid or (mv_uid == "unique_id" and uid_col != "unique_id"):
            settings["unique_id_column_name"] = uid_col
        settings["link_type"] = reconcile_link_type(settings.get("link_type"), cfg, len(srcs))
    return settings


def _side_sql(id_col: str, src_col: str | None, uids: list[str], src: str | None) -> tuple[str, list[Any]]:
    sql = f"CAST({id_col} AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[]))"
    params: list[Any] = [uids]
    if src_col and src and src.lower() != "default":
        sql = f"({sql} AND LOWER(COALESCE(NULLIF(CAST({escape_identifier(src_col)} AS VARCHAR), ''), 'default')) IN (SELECT UNNEST(?::VARCHAR[])))"
        params.append(source_variants(src))
    return sql, params


def _target_pair_where(
    id_l: str,
    id_r: str,
    sl_col: str | None,
    sr_col: str | None,
    lookup_ids: list[str],
    target_pair: tuple[str | None, str, str | None, str],
) -> tuple[str, list[Any], list[str]]:
    s_l, u_l, s_r, u_r = target_pair
    l_uids = list(
        dict.fromkeys(
            [
                u_l,
                *([f"{s_l}:{u_l}", *(f"{sv}:{u_l}" for sv in source_variants(s_l) if sv != "default")] if s_l else []),
            ]
        )
    )
    r_uids = list(
        dict.fromkeys(
            [
                u_r,
                *([f"{s_r}:{u_r}", *(f"{sv}:{u_r}" for sv in source_variants(s_r) if sv != "default")] if s_r else []),
            ]
        )
    )
    l1, p1 = _side_sql(id_l, sl_col, l_uids, s_l)
    r1, p2 = _side_sql(id_r, sr_col, r_uids, s_r)
    l2, p3 = _side_sql(id_l, sl_col, r_uids, s_r)
    r2, p4 = _side_sql(id_r, sr_col, l_uids, s_l)
    return (
        f"(({l1} AND {r1}) OR ({l2} AND {r2}))",
        [*p1, *p2, *p3, *p4],
        list(dict.fromkeys([*lookup_ids, *l_uids, *r_uids])),
    )


def _anchor_where(
    id_l: str, id_r: str, sl_col: str | None, sr_col: str | None, anc_col: str | None, anchor: tuple[str, str]
) -> tuple[str, list[Any], list[str]]:
    anc_src, anc_uid = anchor
    anc_pref = [f"{anc_src}:{anc_uid}", *(f"{sv}:{anc_uid}" for sv in source_variants(anc_src) if sv != "default")]
    anc_uids = list(dict.fromkeys([anc_uid, *anc_pref]))
    lsql, lp = _side_sql(id_l, sl_col, anc_uids, anc_src)
    rsql, rp = _side_sql(id_r, sr_col, anc_uids, anc_src)
    parts, params = [lsql, rsql], [*lp, *rp]
    anc_match_ids = (
        list(dict.fromkeys(anc_pref)) if (sl_col or sr_col) and anc_pref and anc_src.lower() != "default" else anc_uids
    )
    if anc_col:
        parts.insert(0, f"CAST({escape_identifier(anc_col)} AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[]))")
        params.insert(0, anc_match_ids)
    return "(" + " OR ".join(parts) + ")", params, anc_match_ids


def _build_candidate_query_clauses(
    raw_cols: list[str],
    lookup_ids: list[str],
    *,
    preferred_uid: str | None = None,
    target_pair: tuple[str | None, str, str | None, str] | None = None,
    anchor: tuple[str, str] | None = None,
) -> tuple[str, list[Any], str, list[Any]]:
    lmap = {c.lower(): c for c in raw_cols}
    id_l = escape_identifier(
        resolve_pair_id_col(raw_cols, "l", preferred_uid=preferred_uid, default="unique_id_l") or "unique_id_l"
    )
    id_r = escape_identifier(
        resolve_pair_id_col(raw_cols, "r", preferred_uid=preferred_uid, default="unique_id_r") or "unique_id_r"
    )
    sl_col, sr_col = (
        lmap.get("source_dataset_l") or lmap.get("src_l"),
        lmap.get("source_dataset_r") or lmap.get("src_r"),
    )
    anc_col, mw_col = lmap.get("anchor_uid"), lmap.get("match_weight")
    if target_pair is not None:
        where_sql, where_params, anc_match_ids = _target_pair_where(id_l, id_r, sl_col, sr_col, lookup_ids, target_pair)
    elif anchor is not None:
        where_sql, where_params, anc_match_ids = _anchor_where(id_l, id_r, sl_col, sr_col, anc_col, anchor)
    else:
        parts = [
            f"CAST({id_l} AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[]))",
            f"CAST({id_r} AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[]))",
        ]
        where_params, anc_match_ids = [lookup_ids, lookup_ids], lookup_ids
        if anc_col:
            parts.insert(0, f"CAST({escape_identifier(anc_col)} AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[]))")
            where_params.insert(0, anc_match_ids)
        where_sql = "(" + " OR ".join(parts) + ")"
    order_parts, order_params = list[str](), list[Any]()
    if anc_col:
        order_parts.append(
            f"(CASE WHEN CAST({escape_identifier(anc_col)} AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[])) THEN 0 ELSE 1 END) ASC"
        )
        order_params.append(anc_match_ids)
    if mw_col:
        order_parts.append(f"{escape_identifier(mw_col)} DESC NULLS LAST")
    return where_sql, where_params, (f" ORDER BY {', '.join(order_parts)}" if order_parts else ""), order_params


def _candidate_parquet_files(store: ProjectStore, round_id: Any) -> list[Path]:
    if store.in_memory or not (rdir := store.project_dir / "review").is_dir():
        return []
    if round_id and (exact := rdir / f"round_{round_id}_candidates.parquet").is_file() and is_valid_parquet(exact):
        return [exact]
    return sorted(
        (p for p in rdir.glob("round_*_candidates.parquet") if p.is_file() and is_valid_parquet(p)),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )[:2]


def _load_candidate_comparisons(
    con: Any,
    store: ProjectStore,
    ticket_info: dict[str, Any],
    lookup_ids: list[str],
    *,
    preferred_uid: str | None = None,
    target_pair: tuple[str | None, str, str | None, str] | None = None,
    anchor: tuple[str, str] | None = None,
) -> list[dict[str, Any]]:
    if not lookup_ids and target_pair is None and anchor is None:
        return []
    for cf in _candidate_parquet_files(store, ticket_info.get("round_id")):
        with contextlib.suppress(Exception):
            cf_posix = cf.resolve().as_posix()
            raw_pq_cols = list(con.read_parquet(cf_posix).columns)
            pq_cols = ", ".join(escape_identifier(c) for c in raw_pq_cols)
            where_sql, w_params, order_sql, o_params = _build_candidate_query_clauses(
                raw_pq_cols, lookup_ids, preferred_uid=preferred_uid, target_pair=target_pair, anchor=anchor
            )
            res = con.execute(
                f"SELECT {pq_cols} FROM read_parquet(?) WHERE {where_sql}{order_sql} LIMIT 100",  # noqa: S608
                [cf_posix, *w_params, *o_params],
            )
            cols = [d[0] for d in res.description] if res.description else []
            if rows := res.fetchall():
                return [dict(zip(cols, r, strict=False)) for r in rows]
    if table_exists(con, "scored_pairs"):
        raw_sp_cols = describe_cols(con, "scored_pairs")
        sp_cols = ", ".join(escape_identifier(c) for c in raw_sp_cols)
        where_sql, w_params, order_sql, o_params = _build_candidate_query_clauses(
            raw_sp_cols, lookup_ids, preferred_uid=preferred_uid, target_pair=target_pair, anchor=anchor
        )
        res = con.execute(
            f'SELECT {sp_cols} FROM "scored_pairs" WHERE {where_sql}{order_sql} LIMIT 100',  # noqa: S608
            [*w_params, *o_params],
        )
        cols = [d[0] for d in res.description] if res.description else []
        return [dict(zip(cols, r, strict=False)) for r in res.fetchall()]
    return []


def _comp_pair_cols(comp: dict[str, Any], preferred_uid: str | None) -> tuple[str, str]:
    keys = list(comp.keys())
    return (
        resolve_pair_id_col(keys, "l", preferred_uid=preferred_uid, default="unique_id_l") or "unique_id_l",
        resolve_pair_id_col(keys, "r", preferred_uid=preferred_uid, default="unique_id_r") or "unique_id_r",
    )


def _resolve_all_review_tables(
    con: Any, cfg: Mapping[str, Any], *, include_all_sources: bool = False
) -> dict[str, str]:
    eff_cfg = {**cfg, "link_mode": "link_and_dedupe"} if include_all_sources else dict(cfg)
    input_tables = resolve_input_tables(con, eff_cfg)
    if not include_all_sources:
        return input_tables
    for s in cfg.get("sources") or ():
        if isinstance(s, Mapping) and (sn := str(s.get("name") or "").strip()) and sn not in input_tables:
            raw_t = str(s.get("table") or "").strip()
            if hit := next((c for c in (f"norm_{sn}", f"src_{sn}", raw_t, sn) if c and table_exists(con, c)), None):
                input_tables[sn] = hit
    return input_tables


def _comp_side_src(row: Mapping[str, Any], side: str) -> str | None:
    return str(row.get(f"source_dataset_{side}") or row.get(f"src_{side}") or "") or None


def _collect_hydration_uids(comps: list[dict[str, Any]], comp_cols: list[tuple[str, str]]) -> list[str]:
    uids: set[str] = set()
    for r, (kl, kr) in zip(comps, comp_cols, strict=True):
        for k, side in ((kl, "l"), (kr, "r")):
            if (val := r.get(k)) is not None:
                raw_u, side_src = str(val), _comp_side_src(r, side)
                uids.update((raw_u, strip_redundant_src_prefix(side_src, raw_u)))
                if side_src and side_src.lower() != "default":
                    uids.add(f"{canonical_source_name(side_src)}:{raw_u}")
    return sorted(uids)


def _has_src_uid_ci(src: str, cand: str, recs_by_key_ci: Mapping[tuple[str, str], dict[str, Any]]) -> bool:
    s_low = strip_src_norm_ci(src)
    return any((k, cand) in recs_by_key_ci for k in (src.lower(), s_low, f"src_{s_low}", f"norm_{s_low}"))


def _resolve_hydration_uid(
    uid: str,
    src: str | None,
    recs_by_key_ci: Mapping[tuple[str, str], dict[str, Any]],
    recs_by_uid: Mapping[str, dict[str, Any]],
) -> str:
    stripped = strip_redundant_src_prefix(src, uid)
    if src and src.lower() != "default":
        if _has_src_uid_ci(src, uid, recs_by_key_ci):
            return uid
        if stripped != uid and _has_src_uid_ci(src, stripped, recs_by_key_ci):
            return stripped
        pref = f"{canonical_source_name(src)}:{uid}"
        return pref if _has_src_uid_ci(src, pref, recs_by_key_ci) else stripped
    return uid if (stripped == uid or uid in recs_by_uid) else stripped


def _hydrate_and_score_wide(
    con: Any,
    store: ProjectStore,
    cfg: dict[str, Any],
    settings: dict[str, Any],
    comps: list[dict[str, Any]],
    *,
    is_bridge: bool = False,
) -> list[dict[str, Any]]:
    has_multi_src = (
        is_bridge
        or len(
            {str(r.get("source_dataset_l") or r.get("src_l") or "default").lower() for r in comps}
            | {str(r.get("source_dataset_r") or r.get("src_r") or "default").lower() for r in comps} - {"default", ""}
        )
        > 1
    )
    input_tables = _resolve_all_review_tables(con, cfg, include_all_sources=has_multi_src)
    pref_uid = str(settings.get("unique_id_column_name") or "").strip() or preferred_uid_from_cfg(cfg)
    comp_cols = [_comp_pair_cols(r, pref_uid) for r in comps]
    pair_uids = _collect_hydration_uids(comps, comp_cols)
    if not input_tables or not pair_uids:
        return comps
    recs_by_key, recs_by_uid, fallback_ucol = fetch_records_by_uids(con, input_tables, pair_uids, cfg=cfg)
    recs_by_key_ci = {(str(sk).lower(), su): v for (sk, su), v in recs_by_key.items()}
    src_pks = resolve_source_pk_map(con, input_tables, cfg)
    uc = str(settings.get("unique_id_column_name") or "").strip() or fallback_ucol
    if fallback_ucol and (
        uc.lower() == fallback_ucol.lower()
        or (len(input_tables) == 1 and uc == "unique_id" and fallback_ucol != "__row")
    ):
        uc = fallback_ucol
        settings["unique_id_column_name"] = uc

    def _hydrate(uid: str, src: str | None) -> dict[str, Any]:
        eff_u = _resolve_hydration_uid(uid, src, recs_by_key_ci, recs_by_uid)
        return lookup_hydrated_record(
            eff_u, src, recs_by_key, recs_by_key_ci, recs_by_uid, src_pks, uc, fallback_ucol, len(input_tables)
        )

    pairs = [
        (_hydrate(str(r.get(kl, "")), _comp_side_src(r, "l")), _hydrate(str(r.get(kr, "")), _comp_side_src(r, "r")))
        for r, (kl, kr) in zip(comps, comp_cols, strict=True)
    ]
    eff_cfg = {**cfg, "link_mode": "link_and_dedupe"} if len(input_tables) >= 2 and has_multi_src else cfg
    settings["link_type"] = reconcile_link_type(settings.get("link_type"), eff_cfg, len(input_tables))
    temp_dir = store.project_dir / "temp" if not store.in_memory else Path(tempfile.gettempdir())
    scorer = review_hook("score_pairs_wide", score_pairs_wide)
    try:
        wide = scorer(
            con=con, settings=settings, temp_dir=temp_dir, pairs=pairs, input_tables=input_tables, cfg=eff_cfg
        )
        for idx, comp_row in enumerate(comps[: len(wide)]):
            for mk in ("source_dataset_l", "source_dataset_r", "match_weight", "match_probability"):
                if wide[idx].get(mk) is None and comp_row.get(mk) is not None:
                    wide[idx][mk] = comp_row[mk]
        return wide or comps
    except Exception:
        return comps


def _matches_anchor_side(rec: dict[str, Any], anc_src: str, anc_uid: str, *, preferred_uid: str | None = None) -> bool:
    kl, kr = _comp_pair_cols(rec, preferred_uid)
    lmap = {c.lower(): c for c in rec}
    sl_k = lmap.get("source_dataset_l") or lmap.get("src_l") or "source_dataset_l"
    sr_k = lmap.get("source_dataset_r") or lmap.get("src_r") or "source_dataset_r"
    canon_anc = canonical_source_name(anc_src.lower())
    for uk, sk in ((kl, sl_k), (kr, sr_k)):
        row_uid = str(rec.get(uk, ""))
        row_src = str(rec.get(sk) or "default").lower()
        if row_uid == anc_uid and (row_src == "default" or canonical_source_name(row_src) == canon_anc):
            return True
    return False


def _load_bridge_ticket_item(
    store: ProjectStore, bridge_id: str | None, record_id: str
) -> tuple[str, str, list[str], dict[str, float]] | None:
    with contextlib.suppress(Exception), store.get_sqlite_session() as session:
        br = session.get(BridgeResolution, bridge_id) if bridge_id else None
        if br is None and record_id:
            bare = record_id.split(":", 1)[1] if ":" in record_id else record_id
            br = session.scalar(
                select(BridgeResolution)
                .where(BridgeResolution.uid.in_([record_id, bare]), BridgeResolution.status == "pending")
                .order_by(BridgeResolution.id.asc())
            )
        if br is not None:
            cids, weights = _parse_bridge_candidates(br.candidate_cluster_ids_json)
            return str(br.src or "default"), str(br.uid), cids, weights
    return None


def _synthesize_bridge_cluster_pairs(
    con: Any,
    cfg: Mapping[str, Any],
    br_src: str,
    br_uid: str,
    cand_cids: list[str],
    weights: Mapping[str, float],
    pref_uid: str | None,
) -> list[dict[str, Any]]:
    cl_tbl = resolve_active_clusters_table(con)
    if not cl_tbl or not cand_cids:
        return []
    c_uid_col = resolve_clusters_uid_col(con, cl_tbl, cfg)
    cl_cols = {c.lower(): c for c in describe_cols(con, cl_tbl)}
    src_expr = (
        f"CAST({escape_identifier(cl_cols['source_dataset'])} AS VARCHAR)" if "source_dataset" in cl_cols else "NULL"
    )
    rows = con.execute(
        f"SELECT CAST(cluster_id AS VARCHAR), CAST({escape_identifier(c_uid_col)} AS VARCHAR), {src_expr} FROM {escape_identifier(cl_tbl)} WHERE CAST(cluster_id AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[])) LIMIT 50",  # noqa: S608
        [cand_cids],
    ).fetchall()
    srcs = [s for s in (cfg.get("sources") or ()) if isinstance(s, Mapping)]
    def_src = str(srcs[0].get("name") or "default") if srcs else "default"
    uid_k = pref_uid or "unique_id"
    bare_br = (
        br_uid.split(":", 1)[1]
        if ":" in br_uid
        and canonical_source_name(br_uid.split(":", 1)[0].lower()) == canonical_source_name(br_src.lower())
        else br_uid
    )
    out: list[dict[str, Any]] = []
    for cid, m_uid, m_src in rows:
        t_src = str(m_src).strip() if m_src else def_src
        t_uid = str(m_uid)
        if ":" in t_uid and not m_src:
            pfx, rest = t_uid.split(":", 1)
            if is_known_source_prefix(pfx, known_sources_from_cfg(cfg)):
                t_src, t_uid = pfx, rest
        if t_uid == bare_br and canonical_source_name(t_src.lower()) == canonical_source_name(br_src.lower()):
            continue
        mw = weights.get(str(cid))
        out.append(
            {
                f"{uid_k}_l": bare_br,
                "source_dataset_l": br_src,
                f"{uid_k}_r": t_uid,
                "source_dataset_r": t_src,
                **({"match_weight": mw} if mw is not None else {}),
            }
        )
    return out


def _seed_known_pairs_from_candidates(
    con: Any, store: ProjectStore, ticket_info: dict[str, Any], frags: list[str], pref_uid: str | None
) -> set[tuple[str | None, str, str | None, str]]:
    seeded: set[tuple[str | None, str, str | None, str]] = set()
    for row in _load_candidate_comparisons(con, store, ticket_info, frags, preferred_uid=pref_uid):
        kl, kr = _comp_pair_cols(row, pref_uid)
        ul, ur = str(row.get(kl, "")), str(row.get(kr, ""))
        sl = str(row.get("source_dataset_l") or row.get("src_l") or "default")
        sr = str(row.get("source_dataset_r") or row.get("src_r") or "default")
        if ul and ur:
            seeded.update(((sl, ul, sr, ur), (sr, ur, sl, ul)))
            if sl == "default" and sr == "default":
                seeded.update(((None, ul, None, ur), (None, ur, None, ul)))
    return seeded


def _build_tool_lookup_ids(
    record_id: str, target_pair: tuple[str | None, str, str | None, str] | None, anc: tuple[str, str] | None
) -> list[str]:
    if target_pair is not None:
        s_l, u_l, s_r, u_r = target_pair
        return list(dict.fromkeys([record_id, u_l, u_r, *([f"{s_l}:{u_l}", f"{s_r}:{u_r}"] if s_l and s_r else [])]))
    if anc is not None:
        cs = canonical_source_name(anc[0])
        return list(
            dict.fromkeys(
                [record_id, anc[1], f"{anc[0]}:{anc[1]}", f"{cs}:{anc[1]}", f"src_{cs}:{anc[1]}", f"norm_{cs}:{anc[1]}"]
            )
        )
    return [record_id]


def _resolve_tool_comparisons(
    con: Any,
    store: ProjectStore,
    cfg: dict[str, Any],
    ticket_info: dict[str, Any],
    record_id: str,
    pref_uid: str | None,
    *,
    is_bridge: bool = False,
) -> list[dict[str, Any]]:
    input_tables = _resolve_all_review_tables(con, cfg, include_all_sources=is_bridge)
    known_sources = known_sources_from_cfg(cfg, input_tables)
    single_source = False if is_bridge and len(input_tables) >= 2 else is_single_source_cfg(cfg, input_tables)
    round_id = ticket_info.get("round_id")
    known_pairs = load_round_candidate_pairs(con, store, str(round_id) if round_id else None, preferred_uid=pref_uid)
    frags = candidate_uid_fragments(record_id, known_sources)
    known_uids = query_matching_uids(con, input_tables, frags, cfg=cfg)
    if not known_pairs and not known_uids:
        known_pairs = _seed_known_pairs_from_candidates(con, store, ticket_info, frags, pref_uid)
    target_pair = split_pair_id(
        record_id,
        known_sources=known_sources,
        known_uids=known_uids,
        known_pairs=known_pairs,
        single_source=single_source,
    )
    anc = (
        split_anchor_source_uid(record_id, known_sources)
        if target_pair is None and record_id not in known_uids
        else None
    )
    lookup_ids = _build_tool_lookup_ids(record_id, target_pair, anc)
    comps = _load_candidate_comparisons(
        con, store, ticket_info, lookup_ids, preferred_uid=pref_uid, target_pair=target_pair, anchor=anc
    )
    if target_pair is not None:
        s_l, u_l, s_r, u_r = target_pair
        exact = [r for r in comps if _matches_target_pair(r, s_l, u_l, s_r, u_r, preferred_uid=pref_uid)]
        uid_k = pref_uid or "unique_id"
        return (
            [exact[0]]
            if exact
            else (
                [{f"{uid_k}_l": u_l, "source_dataset_l": s_l, f"{uid_k}_r": u_r, "source_dataset_r": s_r}]
                if s_l and s_r
                else [{f"{uid_k}_l": u_l, f"{uid_k}_r": u_r}]
            )
        )
    if anc is not None:
        comps = [r for r in comps if _matches_anchor_side(r, anc[0], anc[1], preferred_uid=pref_uid)]
    return comps if is_bridge else comps[:1]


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


def _bridge_fallback_record_id(br_info: tuple[str, str, list[str], dict[str, float]] | None) -> str:
    if br_info is None:
        return ""
    bare_u = strip_redundant_src_prefix(br_info[0], br_info[1])
    return f"{br_info[0]}:{bare_u}" if br_info[0] != "default" else bare_u


def _collect_tool_wide_recs(
    store: ProjectStore,
    cfg: dict[str, Any],
    settings: dict[str, Any],
    ticket_info: dict[str, Any],
    record_id: str,
    pref_uid: str | None,
) -> list[dict[str, Any]]:
    bridge_id = str(ticket_info.get("bridge_id") or "").strip() or None
    is_bridge = bool(bridge_id or ticket_info.get("queue_source") == "bridge")
    br_info = _load_bridge_ticket_item(store, bridge_id, record_id) if is_bridge else None
    eff_record_id = record_id or _bridge_fallback_record_id(br_info)
    if not eff_record_id:
        return []
    with contextlib.suppress(Exception), contextlib.closing(store.get_duckdb_cursor()) as con:
        comps = _resolve_tool_comparisons(con, store, cfg, ticket_info, eff_record_id, pref_uid, is_bridge=is_bridge)
        if not comps and br_info is not None:
            comps = _synthesize_bridge_cluster_pairs(con, cfg, br_info[0], br_info[1], br_info[2], br_info[3], pref_uid)
        if comps:
            return _hydrate_and_score_wide(con, store, cfg, settings, comps, is_bridge=is_bridge)
    return []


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
