"""Review router: clerical review, label sets, active learning rounds, auto-label, and labelling tool."""

from __future__ import annotations

import contextlib
import math
import re
import secrets
import tempfile
import threading
import time
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, cast

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
from fastapi import APIRouter, Body, Depends, HTTPException, Query, status
from fastapi.responses import HTMLResponse
from sqlalchemy import insert, select, text
from sqlalchemy.orm.attributes import flag_modified

from fused_engine.api.deps import count_decided_labels, fetch_records_by_uids, find_pool_parquets, find_scored_parquets, get_current_store, preferred_uid_from_cfg, prob, verify_token
from fused_engine.api.routers.dashboard import compute_source_row_counts, has_blind_locked_holdout_round
from fused_engine.cache import invalidate_cache_sync
from fused_engine.cluster.incremental import _parse_bridge_candidates
from fused_engine.cluster.runner import _model_version_variants, clean_truth_expr, resolve_clusters_uid_col, verify_truth_cluster_cardinality
from fused_engine.export import export_to_csv, export_to_excel, resolve_export_destination
from fused_engine.ingest import CorruptedFileError, EmptyFileError, _validate_source_file, open_source_sql, validate_local_file_path
from fused_engine.jobs.manager import job_manager
from fused_engine.logging import _format_utc_z
from fused_engine.review import canonical_holdout_pair_key, materialize_round_candidates, sample_review_batch_cte
from fused_engine.schemas import (
    HoldoutSampleRequest,
    JobSubmitResponse,
    LabelImportRequest,
    LabelImportResponse,
    LabelSetCreateRequest,
    LabelSetSummary,
    LabelSubmitResponse,
    ReviewCursorUpdateRequest,
    ReviewRoundCreateRequest,
    ReviewTicketResponse,
    WorksheetExportRequest,
    WorksheetExportResponse,
)
from fused_engine.schemas.review_outputs import HoldoutSampleDetailResponse, QueueSourceKind, ReviewLabelSubmitRequest, ReviewRoundDetailResponse
from fused_engine.splink_layer.slt_scoring import render_labelling_tool_html, score_pairs_wide
from fused_engine.sqlutil import (
    TRUTH_COL_CANDIDATES,
    canonical_source_name,
    describe_cols,
    drop_rel,
    escape_identifier,
    is_valid_parquet,
    normalize_link_mode,
    resolve_active_clusters_table,
    resolve_input_tables,
    resolve_link_type,
    resolve_pair_id_col,
    resolve_project_seed,
    resolve_source_column_mapping,
    resolve_unique_id_col,
    sql_str,
    table_exists,
)
from fused_engine.storage.database import with_db_retry
from fused_engine.storage.models import BridgeResolution, Label, LabelSet, Meta, ModelVersion, ReviewRound, _uuid7_str
from fused_engine.storage.store import ProjectStore
from fused_engine.training import discover_holdout_pair_files, persist_holdout_sample_round, run_holdout_benchmark_job, run_retrain_round_job

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

router = APIRouter(tags=["Review"])
_TOOL_CSP_TEMPLATE = (
    "default-src 'none'; script-src 'nonce-{nonce}'; style-src 'unsafe-inline'; img-src 'self' data:; font-src 'self' data:; frame-ancestors http://tauri.localhost https://tauri.localhost http://localhost:5173 http://127.0.0.1:*"
)


class TicketStore:
    def __init__(self, max_capacity: int = 1000) -> None:
        self._tickets, self._lock, self._max_capacity = dict[str, dict[str, Any]](), threading.Lock(), max_capacity

    def issue_ticket_with_nonce(
        self, record_id: str = "", model_version: str | None = None, round_id: str | None = None, ttl_seconds: float = 60.0, scores_visible: bool = False, *, queue_source: str | None = None, bridge_id: str | None = None
    ) -> tuple[str, str]:
        now, tid, nonce = time.time(), str(uuid.uuid4()), secrets.token_hex(16)
        with self._lock:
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
            }
        return tid, nonce

    def validate_and_consume(self, ticket: str) -> dict[str, Any] | None:
        with self._lock:
            info = self._tickets.pop(ticket, None)
        return None if info is None or time.time() > info.get("expiry", 0.0) else info


ticket_store = TicketStore()


def _round_labeled_counts(session: Any, round_ids: Iterable[str], store: ProjectStore | None = None) -> dict[str, int]:
    rids = list(dict.fromkeys(r for r in round_ids if r))
    if not rids:
        return {}
    cfg = store.read_config() if store is not None else {}
    srcs = [s for s in (cfg.get("sources") or ()) if isinstance(s, Mapping)]
    single_src = len(srcs) <= 1 and resolve_link_type(dict(cfg), max(1, len(srcs))) == "dedupe_only"
    def_src = canonical_source_name(str(srcs[0].get("name") or "default")).lower() if single_src and srcs else "default"
    by_round: dict[str, set[tuple[tuple[str, str], tuple[str, str]]]] = {}
    for rid, sl, ul, sr, ur in session.execute(select(Label.round_id, Label.src_l, Label.uid_l, Label.src_r, Label.uid_r).where(Label.round_id.in_(rids))).all():
        s_a = def_src if single_src and (not sl or str(sl).strip().lower() == "default") else (canonical_source_name(str(sl or "default")).lower() or "default")
        s_b = def_src if single_src and (not sr or str(sr).strip().lower() == "default") else (canonical_source_name(str(sr or "default")).lower() or "default")
        u_a, u_b = str(ul), str(ur)
        ka, kb = (s_a, u_a), (s_b, u_b)
        by_round.setdefault(str(rid), set()).add((ka, kb) if (s_a, _uid_sort_key(u_a)) <= (s_b, _uid_sort_key(u_b)) else (kb, ka))
    return {rid: len(pairs) for rid, pairs in by_round.items()}


def _is_holdout_round(rr: ReviewRound | None, label_set_kind: str | None = None) -> bool:
    if label_set_kind == "holdout":
        return True
    return bool(rr is not None and isinstance(rr.metrics_delta_json, dict) and rr.metrics_delta_json.get("kind") == "holdout_4band")


def _round_to_response(r: ReviewRound, *, labeled_count: int | None = None, label_set_kind: str | None = None) -> ReviewRoundDetailResponse:
    is_ho = _is_holdout_round(r, label_set_kind)
    eff_kind = label_set_kind or ("holdout" if is_ho else None)
    return ReviewRoundDetailResponse(
        id=r.id,
        label_set_id=r.label_set_id,
        label_set_kind=eff_kind,
        is_holdout=is_ho,
        model_in_version=r.model_in_version,
        model_out_version=r.model_out_version,
        status=getattr(r, "status", "in_progress"),
        current_index=getattr(r, "current_index", 0),
        labeled_count=labeled_count,
        record_ids=r.record_ids_json or [],
        pool_pair_flips=r.pool_pair_flips,
        pool_flip_rate=r.pool_flip_rate,
        started_at=r.started_at.isoformat(),
        finished_at=r.finished_at.isoformat() if r.finished_at else None,
        metrics_delta=r.metrics_delta_json if isinstance(r.metrics_delta_json, dict) else None,
    )


def _known_sources_from_cfg(cfg: Mapping[str, Any] | None = None, input_tables: Mapping[str, str] | None = None, extra_sources: Iterable[Any] = ()) -> set[str]:
    names: set[str] = {"default"}
    for raw in (
        *(s[k] for s in ((cfg or {}).get("sources") or ()) if isinstance(s, Mapping) for k in ("name", "alias") if s.get(k)),
        *(input_tables.keys() if input_tables else ()),
        *(input_tables.values() if input_tables else ()),
        *extra_sources,
    ):
        if raw and (s := str(raw).strip()):
            cs = canonical_source_name(s)
            names.update((s, cs, f"src_{cs}", f"norm_{cs}"))
    return names


def _is_single_source_cfg(cfg: Mapping[str, Any] | None, input_tables: Mapping[str, str] | None = None) -> bool:
    n_src = len(input_tables) if input_tables is not None else len((cfg or {}).get("sources") or ())
    return resolve_link_type(dict(cfg) if cfg else {}, n_src) == "dedupe_only"


def _extract_root_colon_fragments(root: str, srcs: list[str]) -> list[str]:
    out: list[str] = [root]
    idxs = [i for i, ch in enumerate(root) if ch == ":"]
    for i in idxs[:20]:
        if 0 < i < len(root) - 1:
            out.extend((root[:i], root[i + 1 :]))
    for sr in srcs:
        for m in re.finditer(rf"(?i)(?=:(?P<sr>{re.escape(sr)}):)", root):
            pos, sr_len = m.start(), len(m.group("sr"))
            if pos > 0 and pos + 2 + sr_len < len(root):
                out.extend((root[:pos], root[pos + 2 + sr_len :]))
    return out


def _strip_src_norm_ci(val: str | None) -> str:
    return re.sub(r"^(?:norm_|src_)+", "", (val or "").strip().lower())


def _strip_redundant_src_prefix(src: str | None, uid: str, known_uids: set[str] | None = None) -> str:
    s_canon = _strip_src_norm_ci(src)
    if ":" not in uid or s_canon in ("", "default"):
        return uid
    if known_uids is not None and uid in known_uids:
        return uid
    pfx, _, rest = uid.partition(":")
    if rest and _strip_src_norm_ci(pfx) == s_canon:
        return rest
    return uid


def _triple_colon_fragments(s: str) -> list[str]:
    p3 = s.split(":::", 3)
    if len(p3) != 4:
        return [s]
    raw = (p3[1], _strip_redundant_src_prefix(p3[0], p3[1]), p3[3], _strip_redundant_src_prefix(p3[2], p3[3]))
    return list(dict.fromkeys(f for f in raw if f))


def _candidate_uid_fragments(rec_id: str, known_sources: Iterable[str] = ()) -> list[str]:
    s = str(rec_id)
    if not s:
        return []
    if ":::" in s:
        return _triple_colon_fragments(s)
    srcs = sorted({str(src) for src in known_sources if src}, key=len, reverse=True)
    roots = [s, *(m.group(1) for sl in srcs if (m := re.match(rf"(?i){re.escape(sl)}:(.+)\Z", s, re.DOTALL)))]
    frags = [s, *(f for root in roots for f in _extract_root_colon_fragments(root, srcs))]
    return list(dict.fromkeys(f for f in frags if f))


def _load_round_candidate_pairs(con: Any, store: ProjectStore, round_id: str | None = None, *, preferred_uid: str | None = None) -> set[tuple[str | None, str, str | None, str]]:
    pairs: set[tuple[str | None, str, str | None, str]] = set()
    if con is None or store.in_memory or not round_id:
        return pairs
    cf = store.project_dir / "review" / f"round_{round_id}_candidates.parquet"
    if not cf.is_file() or not is_valid_parquet(cf):
        return pairs
    with contextlib.suppress(Exception):
        cf_posix = cf.resolve().as_posix()
        cols = list(con.read_parquet(cf_posix).columns)
        lmap = {c.lower(): c for c in cols}
        id_l = resolve_pair_id_col(cols, "l", preferred_uid=preferred_uid, default="unique_id_l") or "unique_id_l"
        id_r = resolve_pair_id_col(cols, "r", preferred_uid=preferred_uid, default="unique_id_r") or "unique_id_r"
        sl_col = lmap.get("source_dataset_l") or lmap.get("src_l")
        sr_col = lmap.get("source_dataset_r") or lmap.get("src_r")
        sl_sql = f"COALESCE(CAST({escape_identifier(sl_col)} AS VARCHAR), 'default')" if sl_col else "'default'"
        sr_sql = f"COALESCE(CAST({escape_identifier(sr_col)} AS VARCHAR), 'default')" if sr_col else "'default'"
        rows = con.execute(f"SELECT {sl_sql}, CAST({escape_identifier(id_l)} AS VARCHAR), {sr_sql}, CAST({escape_identifier(id_r)} AS VARCHAR) FROM read_parquet(?)", [cf_posix]).fetchall()
        for sl, ul, sr, ur in rows:
            sl_s, ul_s, sr_s, ur_s = str(sl or "default"), str(ul), str(sr or "default"), str(ur)
            pairs.add((sl_s, ul_s, sr_s, ur_s))
            pairs.add((sr_s, ur_s, sl_s, ul_s))
            if sl_s == "default" and sr_s == "default":
                pairs.add((None, ul_s, None, ur_s))
                pairs.add((None, ur_s, None, ul_s))
    return pairs


def _query_matching_uids(con: Any, input_tables: Mapping[str, str], fragments: list[str], *, cfg: Mapping[str, Any] | None = None) -> set[str]:
    found: set[str] = set()
    if not input_tables or not fragments:
        return found
    for src_name, tbl_name in input_tables.items():
        with contextlib.suppress(Exception):
            uid_col = resolve_unique_id_col(con, tbl_name, cfg=cfg, source_name=src_name)
            rows = con.execute(f"SELECT DISTINCT CAST({escape_identifier(uid_col)} AS VARCHAR) FROM {escape_identifier(tbl_name)} WHERE CAST({escape_identifier(uid_col)} AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[]))", [fragments]).fetchall()
            found.update(str(r[0]) for r in rows if r[0] is not None)
    return found


def _split_source_prefixed(s: str, src_list: list[str]) -> list[tuple[str, str, str, str]]:
    cands: list[tuple[str, str, str, str]] = []
    for sl in src_list:
        if not (m_sl := re.match(rf"(?i)(?P<sl>{re.escape(sl)}):(?P<rest>.+)\Z", s, re.DOTALL)):
            continue
        actual_sl, rest = m_sl.group("sl"), m_sl.group("rest")
        for sr in src_list:
            for m_sr in re.finditer(rf"(?i)(?=:(?P<sr>{re.escape(sr)}):)", rest):
                pos = m_sr.start()
                actual_sr = m_sr.group("sr")
                ul, ur = rest[:pos], rest[pos + 2 + len(actual_sr) :]
                if ul and ur:
                    cands.append((actual_sl, ul, actual_sr, ur))
    return list(dict.fromkeys(cands))


def _match_known_pair(s: str, known_pairs: set[tuple[str | None, str, str | None, str]]) -> tuple[str | None, str, str | None, str] | None:
    for ps_l, pu_l, ps_r, pu_r in known_pairs:
        if ps_l and ps_r and f"{ps_l}:{pu_l}:{ps_r}:{pu_r}" == s:
            return (ps_l, pu_l, ps_r, pu_r)
    for ps_l, pu_l, ps_r, pu_r in known_pairs:
        if ps_l and ps_r and len(s) == len(ps_l) + len(pu_l) + len(ps_r) + len(pu_r) + 3:
            i1, i2, i3 = len(ps_l), len(ps_l) + 1 + len(pu_l), len(ps_l) + 2 + len(pu_l) + len(ps_r)
            if s[:i1].lower() == ps_l.lower() and s[i1 : i2 + 1] == f":{pu_l}:" and s[i2 + 1 : i3].lower() == ps_r.lower() and s[i3:] == f":{pu_r}":
                return (ps_l, pu_l, ps_r, pu_r)
    for ps_l, pu_l, ps_r, pu_r in known_pairs:
        if f"{pu_l}:{pu_r}" == s:
            return (None if ps_l and ps_l.lower() == "default" else ps_l, pu_l, None if ps_r and ps_r.lower() == "default" else ps_r, pu_r)
    return None


def _is_known_source_prefix(prefix: str, known_sources: Iterable[str] | None) -> bool:
    if not known_sources:
        return False
    raw_known = {str(x).lower() for x in known_sources if x}
    canon_known = {canonical_source_name(s) for s in raw_known}
    p_low = prefix.lower()
    return p_low in raw_known or canonical_source_name(p_low) in canon_known


def _fallback_colon_pair_split(s: str, known_sources: Iterable[str] | None, known_uids: set[str] | None, single_source: bool) -> tuple[str | None, str, str | None, str] | None:
    parts = s.split(":")
    prefix, _, rest = s.partition(":")
    if _is_known_source_prefix(prefix, known_sources) and prefix not in (known_uids or ()) and (len(parts) == 2 or (known_uids is not None and rest in known_uids)):
        return None
    if len(parts) == 2:
        return (None, parts[0], None, parts[1])
    if single_source or len(parts) == 3:
        if len(parts) % 2 == 0:
            mid = len(parts) // 2
            return (None, ":".join(parts[:mid]), None, ":".join(parts[mid:]))
        if parts[0].isascii() and parts[0].isdigit() and not (parts[-1].isascii() and parts[-1].isdigit()):
            return (None, parts[0], None, ":".join(parts[1:]))
        return (None, ":".join(parts[:-1]), None, parts[-1])
    return (parts[0], parts[1], parts[2], ":".join(parts[3:])) if len(parts) >= 4 else None


def _split_triple_colon_pair(s: str, known_uids: set[str] | None) -> tuple[str | None, str, str | None, str] | None:
    p3 = s.split(":::", 3)
    if len(p3) != 4 or not p3[1] or not p3[3]:
        return None
    ul = _strip_redundant_src_prefix(p3[0], p3[1], known_uids)
    ur = _strip_redundant_src_prefix(p3[2], p3[3], known_uids)
    return (p3[0] or None, ul, p3[2] or None, ur)


def _strip_pair_prefixes(cand: tuple[str, str, str, str], known_uids: set[str] | None) -> tuple[str, str, str, str]:
    return (cand[0], _strip_redundant_src_prefix(cand[0], cand[1], known_uids), cand[2], _strip_redundant_src_prefix(cand[2], cand[3], known_uids))


def _match_src_cand_uids(src_cands: list[tuple[str, str, str, str]], known_uids: set[str]) -> tuple[str, str, str, str] | None:
    if exact := next((c for c in src_cands if c[1] in known_uids and c[3] in known_uids), None):
        return exact
    return next((sc for c in src_cands if (sc := _strip_pair_prefixes(c, known_uids))[1] in known_uids and sc[3] in known_uids), None)


def _match_bare_colon_uids(s: str, known_uids: set[str]) -> tuple[None, str, None, str] | None:
    for i, ch in enumerate(s):
        if ch == ":" and 0 < i < len(s) - 1 and s[:i] in known_uids and s[i + 1 :] in known_uids:
            return (None, s[:i], None, s[i + 1 :])
    return None


def split_pair_id(
    rec_id: str, *, known_sources: Iterable[str] | None = None, known_uids: set[str] | None = None, known_pairs: set[tuple[str | None, str, str | None, str]] | None = None, single_source: bool = False
) -> tuple[str | None, str, str | None, str] | None:
    s = str(rec_id) if rec_id else ""
    if ":" not in s:
        return None
    if ":::" in s:
        return _split_triple_colon_pair(s, known_uids)
    if known_pairs and (kp_hit := _match_known_pair(s, known_pairs)):
        return kp_hit
    src_dedup = {str(x).lower(): str(x) for x in (known_sources or ()) if x}
    src_dedup.setdefault("default", "default")
    src_cands = _split_source_prefixed(s, sorted(src_dedup.values(), key=len, reverse=True))
    if known_uids:
        if hit := _match_src_cand_uids(src_cands, known_uids) or _match_bare_colon_uids(s, known_uids):
            return hit
        if s in known_uids:
            return None
    return _strip_pair_prefixes(src_cands[0], known_uids) if src_cands else _fallback_colon_pair_split(s, known_sources, known_uids, single_source)


def _uid_sort_key(uid: object) -> tuple[int, int | str]:
    s = str(uid).strip()
    is_int = (s.isascii() and s.isdigit()) or (s.startswith("-") and s[1:].isascii() and s[1:].isdigit())
    return (0, int(s)) if is_int else (1, s)


def _invalidate_label_stages(session: Any, reason: str) -> None:
    with contextlib.suppress(Exception):
        if (meta := session.get(Meta, 1)) is None:
            return
        state, now_iso = dict(meta.stage_state_json or {}), _format_utc_z()
        for st in ("training", "export", "dashboard"):
            if (st in state and state[st].get("status") == "done") or st == "dashboard":
                state[st] = {**state.get(st, {}), "status": "stale", "stale_reason": reason, "stale_since": now_iso}
        meta.stage_state_json, meta.updated_at = state, datetime.now(UTC)
        flag_modified(meta, "stage_state_json")
        session.add(meta)


@router.get("/review/label-sets", response_model=list[LabelSetSummary], dependencies=[Depends(verify_token)])
def list_label_sets(store: ProjectStore = Depends(get_current_store)) -> list[LabelSetSummary]:
    with store.get_sqlite_session() as session:
        return [LabelSetSummary(id=s.id, name=s.name, kind=s.kind, created_at=s.created_at.isoformat()) for s in session.execute(select(LabelSet).order_by(LabelSet.created_at.asc())).scalars()]


@router.post("/review/label-sets", response_model=LabelSetSummary, status_code=status.HTTP_201_CREATED, dependencies=[Depends(verify_token)])
def create_label_set(req: LabelSetCreateRequest, store: ProjectStore = Depends(get_current_store)) -> LabelSetSummary:
    @with_db_retry()
    def _create() -> LabelSetSummary:
        with store.get_sqlite_session() as session:
            s = LabelSet(id=_uuid7_str(), name=req.name, kind=req.kind, created_at=datetime.now(UTC))
            session.add(s)
            session.commit()
            return LabelSetSummary(id=s.id, name=s.name, kind=s.kind, created_at=s.created_at.isoformat())

    return _create()


@router.get("/review/rounds", response_model=list[ReviewRoundDetailResponse], dependencies=[Depends(verify_token)])
def list_review_rounds(label_set_id: str | None = None, store: ProjectStore = Depends(get_current_store)) -> list[ReviewRoundDetailResponse]:
    with store.get_sqlite_session() as session:
        q = select(ReviewRound).where(ReviewRound.label_set_id == label_set_id) if label_set_id else select(ReviewRound)
        rows = list(session.execute(q.order_by(ReviewRound.started_at.desc())).scalars())
        counts = _round_labeled_counts(session, [r.id for r in rows], store=store)
        ls_kinds = {str(s.id): str(s.kind) for s in session.scalars(select(LabelSet))}
        return [_round_to_response(r, labeled_count=counts.get(r.id, 0), label_set_kind=ls_kinds.get(r.label_set_id)) for r in rows]


def _add_seen_uid(seen: set[str], uid: str, src: str | None, eff_sources: set[str], *, single_source: bool = False) -> None:
    s_clean = str(src).strip() if src is not None else ""
    is_default = not s_clean or s_clean.lower() == "default"
    if single_source or is_default:
        seen.update((uid, f"default:{uid}", *([f"{s_clean}:{uid}"] if s_clean and is_default else [])))
    targets = [s_clean] if (s_clean and not is_default) else ([str(s).strip() for s in eff_sources] if is_default else [])
    for t in targets:
        if t and t.lower() != "default":
            cs = re.sub(r"^src_", "", re.sub(r"^norm_", "", t, flags=re.IGNORECASE), flags=re.IGNORECASE)
            cs_low = cs.lower()
            seen.update((f"{t}:{uid}", f"{t.lower()}:{uid}", f"{cs}:{uid}", f"{cs_low}:{uid}", f"src_{cs}:{uid}", f"src_{cs_low}:{uid}", f"norm_{cs}:{uid}", f"norm_{cs_low}:{uid}"))


def _split_anchor_source_uid(rec_id: str, known_sources: Iterable[str]) -> tuple[str, str] | None:
    for src in sorted({str(x) for x in known_sources if x}, key=len, reverse=True):
        if m := re.match(rf"(?i)(?P<src>{re.escape(src)}):(?P<rest>.+)\Z", rec_id, re.DOTALL):
            return m.group("src"), m.group("rest")
    prefix, sep, rest = rec_id.partition(":")
    if sep and rest and _is_known_source_prefix(prefix, known_sources):
        return prefix, rest
    return None


def _cached_round_pairs(con: Any, store: ProjectStore | None, rid: Any, preferred_uid: str | None, cache: dict[str, set[tuple[str | None, str, str | None, str]]] | None) -> set[tuple[str | None, str, str | None, str]]:
    if store is None or not rid:
        return set()
    s_rid = str(rid)
    if cache is not None and s_rid in cache:
        return cache[s_rid]
    res = _load_round_candidate_pairs(con, store, s_rid, preferred_uid=preferred_uid)
    if cache is not None:
        cache[s_rid] = res
    return res


def _add_round_item_uids(seen: set[str], s_item: str, eff_sources: set[str], eff_uids: set[str], round_pairs: set[tuple[str | None, str, str | None, str]], *, single_source: bool) -> None:
    if s_item in eff_uids:
        _add_seen_uid(seen, s_item, None, eff_sources, single_source=single_source)
    elif pair := split_pair_id(s_item, known_sources=eff_sources, known_uids=eff_uids, known_pairs=round_pairs, single_source=single_source):
        _add_seen_uid(seen, pair[1], pair[0], eff_sources, single_source=single_source)
        _add_seen_uid(seen, pair[3], pair[2], eff_sources, single_source=single_source)
    elif anc := _split_anchor_source_uid(s_item, eff_sources):
        _add_seen_uid(seen, anc[1], anc[0], eff_sources, single_source=single_source)
    else:
        _add_seen_uid(seen, s_item, None, eff_sources, single_source=single_source)


def _collect_seen_uids(
    prior_rounds: list[Any],
    prior_labels: list[Any],
    *,
    known_sources: Iterable[str] | None = None,
    known_uids: set[str] | None = None,
    single_source: bool = False,
    store: ProjectStore | None = None,
    con: Any | None = None,
    preferred_uid: str | None = None,
    round_pairs_cache: dict[str, set[tuple[str | None, str, str | None, str]]] | None = None,
) -> set[str]:
    seen: set[str] = set()
    eff_sources = {*(str(s) for s in (known_sources or ()) if s), "default"}
    eff_uids = set(known_uids or ())
    for lbl in prior_labels:
        src_l, uid_l, src_r, uid_r = lbl if isinstance(lbl, tuple) else (lbl.src_l, lbl.uid_l, lbl.src_r, lbl.uid_r)
        for src, uid in ((src_l, uid_l), (src_r, uid_r)):
            if src:
                eff_sources.add(str(src))
            u_str = str(uid)
            eff_uids.add(u_str)
            _add_seen_uid(seen, u_str, str(src) if src else None, eff_sources, single_source=single_source)
    for pr in prior_rounds:
        round_pairs = _cached_round_pairs(con, store, getattr(pr, "id", None), preferred_uid, round_pairs_cache)
        for item in pr.record_ids_json or []:
            _add_round_item_uids(seen, str(item), eff_sources, eff_uids, round_pairs, single_source=single_source)
    return seen


def _collect_suspicious_uids(active_model: ModelVersion | None) -> list[str]:
    if not active_model or not isinstance(active_model.metrics_json, dict):
        return []
    raw_susp = active_model.metrics_json.get("suspicious_uids", [])
    uids = [str(u) for u in raw_susp] if isinstance(raw_susp, list) else []
    cm = active_model.metrics_json.get("cluster_metrics")
    for sc in cm.get("suspicious_clusters", []) if isinstance(cm, dict) else []:
        for edge in sc.get("bridge_edges", []) if isinstance(sc, dict) else []:
            if isinstance(edge, (list, tuple)) and len(edge) >= 2:
                uids.extend([str(edge[0]), str(edge[1])])
    return uids


def _discover_pair_parquets(store: ProjectStore, model_ver: str) -> tuple[list[str], list[str]]:
    if store.in_memory or not store.pairs_dir.exists():
        return [], []
    pool_paths = find_pool_parquets(store, model_ver, fallback_any=False)
    scored_paths = find_scored_parquets(store, model_ver, fallback_any=False)
    if scored_paths:
        variants = set(_model_version_variants(model_ver))
        stems = {f"scored_{v}" for v in variants} | {v for v in variants if v and not (v.isascii() and v.isdigit())}
        bases = {p.parent for p in scored_paths} | {p.parent.parent for p in scored_paths if p.parent.name in variants}
        scored_paths = [*scored_paths, *(c for b in bases for st in stems if (c := b / f"{st}.parquet").is_file() and is_valid_parquet(c))]
    return sorted({str(p) for p in pool_paths}), sorted({str(p) for p in scored_paths})


def _format_round_pair_id(src_l: Any, uid_l: Any, src_r: Any, uid_r: Any) -> str:
    s_l, u_l = str(src_l or "default"), str(uid_l)
    s_r, u_r = str(src_r or "default"), str(uid_r)
    if s_l != "default" or s_r != "default" or ":" in u_l or ":" in u_r:
        return f"{s_l}:{u_l}:{s_r}:{u_r}"
    return f"{u_l}:{u_r}"


def _canon_batch_src(val: Any) -> str:
    s = re.sub(r"^(?:norm_|src_|input_)+", "", str(val or "default").strip(), flags=re.IGNORECASE).lower()
    return s or "default"


def dedup_and_format_batch(batch: list[dict[str, Any]], sample_size: int) -> tuple[list[dict[str, Any]], list[str]]:
    dedup: list[dict[str, Any]] = []
    seen_canon: set[tuple[tuple[str, str], tuple[str, str]]] = set()
    for r in batch:
        u_a = str(r["unique_id"])
        b_id = r.get("best_candidate_id")
        if b_id is not None:
            k_a = (_canon_batch_src(r.get("source_dataset")), u_a)
            k_b = (_canon_batch_src(r.get("best_candidate_src")), str(b_id))
            canon = (k_a, k_b) if k_a <= k_b else (k_b, k_a)
            if canon in seen_canon:
                continue
            seen_canon.add(canon)
        dedup.append(r)
        if len(dedup) >= sample_size:
            break
    ids = [_format_round_pair_id(r.get("source_dataset"), r["unique_id"], r.get("best_candidate_src"), r["best_candidate_id"]) if r.get("best_candidate_id") is not None else str(r["unique_id"]) for r in dedup]
    return dedup, ids


def _nonempty_table(con: Any, name: str) -> bool:
    return table_exists(con, name) and con.execute(f"SELECT 1 FROM {escape_identifier(name)} LIMIT 1").fetchone() is not None


def _collect_seen_pairs(
    prior_rounds: list[Any],
    prior_labels: list[Any],
    *,
    known_sources: Iterable[str] | None = None,
    known_uids: set[str] | None = None,
    single_source: bool = False,
    store: ProjectStore | None = None,
    con: Any | None = None,
    preferred_uid: str | None = None,
    round_pairs_cache: dict[str, set[tuple[str | None, str, str | None, str]]] | None = None,
) -> list[tuple[str, str, str, str]]:
    pairs: set[tuple[str, str, str, str]] = set()
    eff_sources = {*(str(s) for s in (known_sources or ()) if s), "default"}
    eff_uids = set(known_uids or ())
    for lbl in prior_labels:
        sl, ul, sr, ur = lbl if isinstance(lbl, tuple) else (lbl.src_l, lbl.uid_l, lbl.src_r, lbl.uid_r)
        s_a, u_a, s_b, u_b = str(sl or "default"), str(ul), str(sr or "default"), str(ur)
        pairs.add((s_a, u_a, s_b, u_b) if (s_a, u_a) <= (s_b, u_b) else (s_b, u_b, s_a, u_a))
    for pr in prior_rounds:
        round_pairs = _cached_round_pairs(con, store, getattr(pr, "id", None), preferred_uid, round_pairs_cache)
        for item in pr.record_ids_json or []:
            s_item = str(item)
            if s_item not in eff_uids and (pair := split_pair_id(s_item, known_sources=eff_sources, known_uids=eff_uids, known_pairs=round_pairs, single_source=single_source)):
                s_a, u_a, s_b, u_b = str(pair[0] or "default"), str(pair[1]), str(pair[2] or "default"), str(pair[3])
                pairs.add((s_a, u_a, s_b, u_b) if (s_a, u_a) <= (s_b, u_b) else (s_b, u_b, s_a, u_a))
    return sorted(pairs)


def _prune_completed_round_candidates(store: ProjectStore, prior_rounds: list[Any]) -> None:
    if store.in_memory:
        return
    rdir = store.project_dir / "review"
    for pr in prior_rounds:
        if getattr(pr, "status", None) in ("completed", "aborted") and (rid := getattr(pr, "id", None)):
            with contextlib.suppress(OSError):
                (rdir / f"round_{rid}_candidates.parquet").unlink(missing_ok=True)


def _nonempty_parquets(files: list[str]) -> list[str]:
    out: list[str] = []
    for f in files:
        try:
            if pq.read_metadata(f).num_rows > 0:
                out.append(f)
        except Exception:
            out.append(f)
    return out


def _find_incremental_edge_parquets(store: ProjectStore, model_ver: str, ne_scored: list[str]) -> list[str]:
    from_scored = [f for f in ne_scored if Path(f).name == "incremental_edges.parquet"]
    if from_scored or store.in_memory or not store.pairs_dir.is_dir():
        return from_scored
    variants = set(_model_version_variants(model_ver))
    extra = [str(p) for p in sorted(store.pairs_dir.rglob("incremental_edges.parquet")) if (p.parent == store.pairs_dir or p.parent.name in variants) and is_valid_parquet(p)]
    return _nonempty_parquets(extra)


def _resolve_active_pool_sources(con: Any, store: ProjectStore, model_ver: str) -> tuple[Any, Any]:
    pool_files, scored_files = _discover_pair_parquets(store, model_ver)
    ne_pools, ne_scored = _nonempty_parquets(pool_files), _nonempty_parquets(scored_files)
    inc_files = _find_incremental_edge_parquets(store, model_ver, ne_scored)
    merged_pools = list(dict.fromkeys([*ne_pools, *inc_files]))
    has_full_scored = any(Path(f).name != "incremental_edges.parquet" for f in ne_scored)
    pool_src: Any = merged_pools or ne_scored
    cand_src: Any = ne_scored if has_full_scored else (list(dict.fromkeys([*ne_scored, *ne_pools])) or None)
    if pool_src:
        return pool_src, cand_src
    has_pool = _nonempty_table(con, "review_pool")
    has_scored = _nonempty_table(con, "scored_pairs")
    pool_tbl = "review_pool" if has_pool else ("scored_pairs" if has_scored else None)
    cand_tbl = "scored_pairs" if has_scored else ("review_pool" if has_pool else None)
    return pool_tbl, cand_tbl


def _fallback_raw_parquet_pairs(con: Any, pool_src: list[str], pref_uid: str | None, limit_n: int) -> list[str]:
    p_cols = list(con.read_parquet(pool_src, union_by_name=True).columns)
    pmap = {c.lower(): c for c in p_cols}
    id_l = escape_identifier(resolve_pair_id_col(p_cols, "l", preferred_uid=pref_uid, default="unique_id_l") or "unique_id_l")
    id_r = escape_identifier(resolve_pair_id_col(p_cols, "r", preferred_uid=pref_uid, default="unique_id_r") or "unique_id_r")
    sl_sql = f"COALESCE(CAST({escape_identifier(pmap['source_dataset_l'])} AS VARCHAR), 'default')" if "source_dataset_l" in pmap else "'default'"
    sr_sql = f"COALESCE(CAST({escape_identifier(pmap['source_dataset_r'])} AS VARCHAR), 'default')" if "source_dataset_r" in pmap else "'default'"
    rows = con.execute(f"SELECT {sl_sql}, CAST({id_l} AS VARCHAR), {sr_sql}, CAST({id_r} AS VARCHAR) FROM read_parquet(?, union_by_name=true) LIMIT ?", [pool_src, limit_n]).fetchall()
    return [_format_round_pair_id(r[0], r[1], r[2], r[3]) for r in rows]


def _run_active_cte_sample(
    con: Any, pool_src: Any, req: ReviewRoundCreateRequest, threshold_w: float, round_seed: int, seen_uids: set[str], seen_pairs: list[tuple[str, str, str, str]], susp: list[str] | None, pref_uid: str | None
) -> tuple[list[dict[str, Any]], list[str]]:
    batch = sample_review_batch_cte(
        con,
        pool_src,
        batch_size=req.sample_size,
        threshold_weight=threshold_w,
        seed=round_seed,
        seen_uids=sorted(seen_uids) or None,
        seen_pairs=seen_pairs or None,
        suspicious_uids=susp,
        mix_uncertain=req.mix_uncertain,
        mix_random=req.mix_random,
        mix_suspicious=req.mix_suspicious,
        preferred_uid=pref_uid,
        dedup_pairs=True,
    )
    dedup, sample_ids = dedup_and_format_batch(batch, req.sample_size)
    if not seen_uids or len(dedup) >= req.sample_size:
        return dedup, sample_ids
    extra_seen = [*seen_pairs, *((str(r.get("source_dataset") or "default"), str(r["unique_id"]), str(r.get("best_candidate_src") or "default"), str(r["best_candidate_id"])) for r in dedup if r.get("best_candidate_id") is not None)]
    extra = sample_review_batch_cte(
        con,
        pool_src,
        batch_size=req.sample_size - len(dedup),
        threshold_weight=threshold_w,
        seed=round_seed,
        seen_uids=None,
        seen_pairs=extra_seen or None,
        suspicious_uids=susp,
        mix_uncertain=req.mix_uncertain,
        mix_random=req.mix_random,
        mix_suspicious=req.mix_suspicious,
        preferred_uid=pref_uid,
        dedup_pairs=True,
    )
    return dedup_and_format_batch([*dedup, *extra], req.sample_size) if extra else (dedup, sample_ids)


def _round_candidates_min_weight(threshold_w: float, dedup: list[dict[str, Any]]) -> float:
    floor = min(-4.0, threshold_w - 6.0)
    for r in dedup:
        if isinstance(mw := r.get("match_weight"), (int, float)) and math.isfinite(float(mw)):
            floor = min(floor, float(mw) - 1e-6)
    return floor


def _sample_round_ids(
    store: ProjectStore,
    req: ReviewRoundCreateRequest,
    cfg: dict[str, Any],
    model_ver: str,
    threshold_w: float,
    rr_id: str,
    prior_rounds: list[Any],
    prior_labels: list[Any],
    suspicious_uids: list[str],
    *,
    imported_labels: Iterable[Any] = (),
    holdout_rounds: Iterable[Any] = (),
    holdout_labels: Iterable[Any] = (),
) -> list[str]:
    round_seed = resolve_project_seed(cfg) + len(prior_rounds)
    _prune_completed_round_candidates(store, prior_rounds)
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        pool_src, cand_src = _resolve_active_pool_sources(con, store, model_ver)
        if not pool_src:
            return []
        pref_uid = preferred_uid_from_cfg(cfg)
        input_tables = resolve_input_tables(con, cfg)
        known_sources = _known_sources_from_cfg(cfg, input_tables)
        single_source = _is_single_source_cfg(cfg, input_tables)
        all_pair_rounds = [*prior_rounds, *holdout_rounds]
        frags = [f for pr in all_pair_rounds for item in (pr.record_ids_json or []) for f in _candidate_uid_fragments(str(item), known_sources)]
        known_uids = _query_matching_uids(con, input_tables, list(dict.fromkeys(frags)), cfg=cfg) if frags else set()
        rp_cache: dict[str, set[tuple[str | None, str, str | None, str]]] = {}
        seen_uids = _collect_seen_uids(prior_rounds, prior_labels, known_sources=known_sources, known_uids=known_uids, single_source=single_source, store=store, con=con, preferred_uid=pref_uid, round_pairs_cache=rp_cache)
        seen_pairs = _collect_seen_pairs(
            all_pair_rounds, [*prior_labels, *imported_labels, *holdout_labels], known_sources=known_sources, known_uids=known_uids, single_source=single_source, store=store, con=con, preferred_uid=pref_uid, round_pairs_cache=rp_cache
        )
        if not single_source:
            seen_uids = {u for u in seen_uids if ":" in u}
        susp = sorted(set(suspicious_uids)) or None
        dedup, sample_ids = _run_active_cte_sample(con, pool_src, req, threshold_w, round_seed, seen_uids, seen_pairs, susp, pref_uid)
        if dedup:
            if not store.in_memory and cand_src:
                anchors = [f"{r['source_dataset']}:{r['unique_id']}" if r.get("source_dataset") and r["source_dataset"] != "default" else str(r["unique_id"]) for r in dedup]
                cand_min_w = _round_candidates_min_weight(threshold_w, dedup)
                materialize_round_candidates(con, cand_src, anchors, store.project_dir / "review" / f"round_{rr_id}_candidates.parquet", min_weight=cand_min_w, preferred_uid=pref_uid)
            return sample_ids
        if isinstance(pool_src, list) and not seen_uids and not seen_pairs:
            return _fallback_raw_parquet_pairs(con, pool_src, pref_uid, req.sample_size)
        return []


def _model_order_key(mv: ModelVersion) -> tuple[datetime, int, int, str]:
    digits = str(mv.version or "").removeprefix("v")
    is_num = digits.isascii() and digits.isdigit()
    return (mv.created_at, 1 if is_num else 0, int(digits) if is_num else 0, str(mv.version or ""))


def _resolve_round_chain_model(session: Session, label_set_id: str, active_mv: ModelVersion) -> ModelVersion:
    stmt = (
        select(ReviewRound.model_out_version)
        .where(ReviewRound.label_set_id == label_set_id, ReviewRound.status != "aborted", ReviewRound.model_out_version.is_not(None))
        .order_by(ReviewRound.finished_at.desc().nulls_last(), ReviewRound.started_at.desc(), ReviewRound.id.desc())
    )
    for out_ver in session.scalars(stmt):
        if out_ver and (cand := next((m for v in _model_version_variants(str(out_ver)) if (m := session.get(ModelVersion, v)) is not None), None)) is not None:
            return cand if _model_order_key(cand) > _model_order_key(active_mv) else active_mv
    return active_mv


@router.post("/review/rounds", response_model=ReviewRoundDetailResponse, dependencies=[Depends(verify_token)])
def create_review_round(req: ReviewRoundCreateRequest, store: ProjectStore = Depends(get_current_store)) -> ReviewRoundDetailResponse:
    active_model = store.get_active_or_latest_model()
    if active_model is None:
        raise prob(status.HTTP_409_CONFLICT, "NO_TRAINED_MODEL", "No trained model version found. Train a model before starting a review round.", "Run EM training via POST /api/v1/training/run before creating a review round.")
    rr_id = _uuid7_str()
    cfg = store.read_config()

    @with_db_retry()
    def _read_prior() -> tuple[ModelVersion, str, list[Any], list[Any], list[Any], list[Any], list[Any]]:
        with store.get_sqlite_session() as session:
            ls = session.get(LabelSet, req.label_set_id)
            if ls is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"LabelSet '{req.label_set_id}' not found")
            chained_mv = _resolve_round_chain_model(session, req.label_set_id, active_model)
            rounds = list(session.execute(select(ReviewRound.id, ReviewRound.record_ids_json, ReviewRound.status).where(ReviewRound.label_set_id == req.label_set_id)).all())
            labels = list(session.execute(select(Label.src_l, Label.uid_l, Label.src_r, Label.uid_r).where(Label.label_set_id == req.label_set_id).distinct()).all())
            imp_ids = select(LabelSet.id).where(LabelSet.kind == "imported")
            imp_labels = list(session.execute(select(Label.src_l, Label.uid_l, Label.src_r, Label.uid_r).where(Label.label_set_id.in_(imp_ids)).distinct()).all())
            ho_ids = select(LabelSet.id).where(LabelSet.kind == "holdout")
            ho_rounds = list(session.execute(select(ReviewRound.id, ReviewRound.record_ids_json, ReviewRound.status).where(ReviewRound.label_set_id.in_(ho_ids))).all())
            ho_labels = list(session.execute(select(Label.src_l, Label.uid_l, Label.src_r, Label.uid_r).where(Label.label_set_id.in_(ho_ids)).distinct()).all())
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
    sample_ids = _sample_round_ids(store, req, cfg, model_ver, threshold_w, rr_id, prior_rounds, prior_labels, suspicious_uids, imported_labels=imp_labels, holdout_rounds=ho_rounds, holdout_labels=ho_labels)
    if not sample_ids:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail="No candidate pairs available in review pool for active learning round")

    @with_db_retry()
    def _save_round() -> ReviewRoundDetailResponse:
        with store.get_sqlite_session() as session:
            rr = ReviewRound(id=rr_id, label_set_id=req.label_set_id, model_in_version=model_ver, record_ids_json=sample_ids, started_at=datetime.now(UTC))
            session.add(rr)
            session.commit()
            return ReviewRoundDetailResponse(
                id=rr.id, label_set_id=rr.label_set_id, label_set_kind=ls_kind, is_holdout=False, model_in_version=rr.model_in_version, labeled_count=0, record_ids=cast("list[str | int]", sample_ids), started_at=rr.started_at.isoformat()
            )

    return _save_round()


def _holdout_round_annotation_counts(session: Session, rr: ReviewRound) -> tuple[int, int]:
    row = session.execute(
        text("SELECT COUNT(*), COALESCE(SUM(CASE WHEN clerical_match_score IS NOT NULL THEN 1 ELSE 0 END), 0) FROM labels_current WHERE label_set_id = :lsid AND round_id = :rid"), {"lsid": rr.label_set_id, "rid": rr.id}
    ).fetchone()
    return (int(row[0] or 0), int(row[1] or 0)) if row else (0, 0)


def _ensure_holdout_round_completable(session: Session, rr: ReviewRound, label_set_kind: str | None) -> None:
    if not _is_holdout_round(rr, label_set_kind):
        return
    total_target = len(rr.record_ids_json or [])
    if total_target <= 0:
        return
    annotated, decided = _holdout_round_annotation_counts(session, rr)
    if annotated < total_target or decided < 1:
        raise prob(
            status.HTTP_409_CONFLICT,
            "HOLDOUT_INCOMPLETE",
            f"Cannot complete holdout round: {annotated} of {total_target} pairs annotated ({decided} decided).",
            "Annotate all sampled holdout pairs (with at least one Match or Non-Match decision) or abort the round.",
        )


@router.put("/review/rounds/{round_id}/cursor", response_model=ReviewRoundDetailResponse, dependencies=[Depends(verify_token)])
def update_round_cursor(round_id: str, req: ReviewCursorUpdateRequest, store: ProjectStore = Depends(get_current_store)) -> ReviewRoundDetailResponse:
    @with_db_retry()
    def _update() -> tuple[ReviewRoundDetailResponse, bool]:
        with store.get_sqlite_session() as session:
            if (rr := session.get(ReviewRound, round_id)) is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Review round '{round_id}' not found")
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
            resp = _round_to_response(rr, labeled_count=_round_labeled_counts(session, [rr.id], store=store).get(rr.id, 0), label_set_kind=ls.kind if ls else None)
            return resp, bool(status_changed and req.status in ("completed", "ready_to_retrain"))

    resp, should_backup = _update()
    if should_backup:
        store.backup_sqlite()
    return resp


@router.post("/review/rounds/{round_id}/retrain", response_model=JobSubmitResponse, status_code=status.HTTP_202_ACCEPTED, dependencies=[Depends(verify_token)])
def retrain_round(round_id: str, store: ProjectStore = Depends(get_current_store)) -> JobSubmitResponse:
    @with_db_retry()
    def _load_label_set_id() -> str:
        with store.get_sqlite_session() as session:
            if (rr := session.get(ReviewRound, round_id)) is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Review round '{round_id}' not found")
            ls = session.get(LabelSet, rr.label_set_id)
            if _is_holdout_round(rr, ls.kind if ls is not None else None):
                raise prob(
                    status.HTTP_409_CONFLICT,
                    "HOLDOUT_RETRAIN_FORBIDDEN",
                    "Cannot retrain model using holdout evaluation dataset.",
                    "Use an active-learning ('human') review round to retrain the model; holdout sets are quarantined for unbiased evaluation.",
                )
            return rr.label_set_id

    label_set_id = _load_label_set_id()
    store.backup_sqlite()
    job_id = job_manager.submit_job(store=store, kind="retrain_round", params={"round_id": round_id, "label_set_id": label_set_id, "kind": "retrain_round"}, runner=run_retrain_round_job)
    return JobSubmitResponse(job_id=job_id, message="Round retrain job queued")


def _parse_holdout_sample_request(req: HoldoutSampleRequest | None) -> tuple[HoldoutSampleRequest, list[float], int]:
    eff = req or HoldoutSampleRequest()
    cuts = [float(x) for x in eff.cutpoints]
    if len(cuts) != 3 or not all(math.isfinite(c) for c in cuts) or not (cuts[0] < cuts[1] < cuts[2]):
        raise prob(status.HTTP_422_UNPROCESSABLE_CONTENT, "INVALID_CUTPOINTS", f"Cutpoints must be 3 strictly ascending finite numbers, got {eff.cutpoints!r}.", "Provide 3 ascending cutpoints such as [-4.0, 0.0, 4.0].")
    return eff, cuts, int(eff.n_per_band)


def _holdout_response_from_round(rr_resp: ReviewRoundDetailResponse, cuts: list[float], message: str) -> HoldoutSampleDetailResponse:
    md = rr_resp.metrics_delta if isinstance(rr_resp.metrics_delta, Mapping) else {}
    raw_nh = md.get("N_h")
    raw_ns = md.get("n_sampled")
    nh = [int(x) for x in raw_nh if isinstance(x, (int, float))] if isinstance(raw_nh, list) else []
    ns = [int(x) for x in raw_ns if isinstance(x, (int, float))] if isinstance(raw_ns, list) else []
    return HoldoutSampleDetailResponse(status="ready", round_id=rr_resp.id, label_set_id=rr_resp.label_set_id, round=rr_resp, cutpoints=cuts, N_h=nh, n_sampled=ns, total_sampled=len(rr_resp.record_ids), message=message)


def _norm_holdout_row_counts(raw: Any) -> dict[str, int]:
    if not isinstance(raw, Mapping):
        return {}
    return {ck: int(v) for k, v in raw.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and (ck := canonical_source_name(str(k)).lower())}


def _holdout_round_matches(rr: ReviewRound, cuts: list[float], per_band: int, eff_seed: int, cur_bhash: str, mv_variants: set[str], cur_row_counts: Mapping[str, int] | None = None) -> bool:
    md = rr.metrics_delta_json if isinstance(rr.metrics_delta_json, Mapping) else {}
    if md.get("kind") != "holdout_4band" or not rr.record_ids_json or md.get("cutpoints") != cuts:
        return False
    if md.get("n_per_band") is not None and int(md["n_per_band"]) != per_band:
        return False
    if resolve_project_seed(override_seed=md.get("seed")) != eff_seed:
        return False
    if cur_bhash and md.get("blocking_hash") and str(md["blocking_hash"]) != cur_bhash:
        return False
    ho_counts = _norm_holdout_row_counts(md.get("source_row_counts"))
    if ho_counts and cur_row_counts and dict(cur_row_counts) != ho_counts:
        return False
    return not mv_variants or rr.model_in_version in mv_variants


@with_db_retry()
def _find_or_create_holdout_set_and_round(
    store: ProjectStore, eff_req: HoldoutSampleRequest, cuts: list[float], per_band: int, cur_bhash: str, eff_seed: int, cur_row_counts: Mapping[str, int] | None = None
) -> tuple[str, ReviewRoundDetailResponse | None]:
    mv_variants = set(_model_version_variants(eff_req.model_version)) if eff_req.model_version else set()
    with store.get_sqlite_session() as session:
        ho_sets = list(session.scalars(select(LabelSet).where(LabelSet.kind == "holdout").order_by(LabelSet.created_at.desc())))
        ho_ids = [s.id for s in ho_sets]
        if not eff_req.force_resample and ho_ids:
            rounds = list(session.scalars(select(ReviewRound).where(ReviewRound.label_set_id.in_(ho_ids), ReviewRound.status != "aborted").order_by(ReviewRound.started_at.desc())))
            for rr in rounds:
                if _holdout_round_matches(rr, cuts, per_band, eff_seed, cur_bhash, mv_variants, cur_row_counts):
                    cnt = _round_labeled_counts(session, [rr.id], store=store).get(rr.id, 0)
                    return str(rr.label_set_id), _round_to_response(rr, labeled_count=cnt, label_set_kind="holdout")
        for cand_ls in ho_sets:
            has_rr = session.scalar(select(ReviewRound.id).where(ReviewRound.label_set_id == cand_ls.id).limit(1)) is not None
            has_lbl = session.scalar(select(Label.id).where(Label.label_set_id == cand_ls.id).limit(1)) is not None
            if not has_rr and not has_lbl:
                return str(cand_ls.id), None
        ls = LabelSet(id=_uuid7_str(), name=eff_req.label_set_name, kind="holdout", created_at=datetime.now(UTC))
        session.add(ls)
        session.commit()
        return str(ls.id), None


def _ensure_holdout_pipeline_ready(cfg: Mapping[str, Any], mv: ModelVersion | None) -> None:
    sdict = mv.settings_json if mv is not None and isinstance(mv.settings_json, Mapping) else {}
    has_blocking = bool(cfg.get("blocking") or sdict.get("blocking_rules_to_generate_predictions"))
    has_comps = bool(cfg.get("comparisons") or sdict.get("comparisons"))
    if not has_blocking or not has_comps:
        raise prob(
            status.HTTP_409_CONFLICT,
            "MISSING_PIPELINE_CONFIG",
            "Blocking rules and comparisons are required to generate a holdout measuring sample.",
            "Configure blocking rules and comparisons in Match Settings before building the measuring dataset.",
        )


def _resolve_sync_holdout_sources(con: Any, store: ProjectStore, mv: ModelVersion | None, cfg: Mapping[str, Any]) -> tuple[str, Any, Any | None]:
    if mv is None:
        return "", None, None
    bhash, bfiles, sfiles = discover_holdout_pair_files(con, store, mv, cfg)
    if bfiles and sfiles:
        return bhash, bfiles, sfiles
    raw_rules = cfg.get("blocking") or (mv.settings_json or {}).get("blocking_rules_to_generate_predictions") or []
    if not raw_rules and _nonempty_table(con, "scored_pairs"):
        b_tbl = "blocked_pairs" if _nonempty_table(con, "blocked_pairs") else None
        return bhash, b_tbl, "scored_pairs"
    return bhash, None, None


@router.post("/review/holdout-sample", response_model=HoldoutSampleDetailResponse, dependencies=[Depends(verify_token)])
def holdout_sample(req: Annotated[HoldoutSampleRequest | None, Body()] = None, store: ProjectStore = Depends(get_current_store)) -> HoldoutSampleDetailResponse:
    eff_req, cuts, per_band = _parse_holdout_sample_request(req)
    cfg = store.read_config()
    eff_seed = resolve_project_seed(cfg, eff_req.seed)
    mv = store.get_active_or_latest_model(eff_req.model_version)
    if eff_req.model_version and mv is None:
        raise prob(status.HTTP_404_NOT_FOUND, "MODEL_NOT_FOUND", f"Model version '{eff_req.model_version}' not found.", "Specify an existing model version or omit model_version.")
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        if not resolve_input_tables(con, cfg):
            raise prob(status.HTTP_409_CONFLICT, "NO_INPUT_SOURCES", "No ingested source tables found in project.", "Ingest at least one dataset before building a measuring sample.")
        cur_bhash, b_src, s_src = _resolve_sync_holdout_sources(con, store, mv, cfg)
        if s_src is None or mv is None:
            _ensure_holdout_pipeline_ready(cfg, mv)
        cur_row_counts = compute_source_row_counts(con, cfg, store)
        ls_id, existing = _find_or_create_holdout_set_and_round(store, eff_req, cuts, per_band, cur_bhash, eff_seed, cur_row_counts)
        if existing is not None:
            return _holdout_response_from_round(existing, cuts, "Reused existing holdout measuring sample")
        if s_src is not None and mv is not None:
            rr, _ = persist_holdout_sample_round(con, store, label_set_id=ls_id, model_version=mv.version, blocked_src=b_src, scored_src=s_src, cutpoints=cuts, n_per_band=per_band, seed=eff_seed, blocking_hash=cur_bhash)
            invalidate_cache_sync("charts")
            rr_resp = _round_to_response(rr, labeled_count=0, label_set_kind="holdout")
            return _holdout_response_from_round(rr_resp, cuts, "Holdout measuring sample ready")
    job_params: dict[str, Any] = {"label_set_id": ls_id, "cutpoints": cuts, "n_per_band": per_band, "seed": eff_seed, "model_version": eff_req.model_version}
    job_id = job_manager.submit_job(store=store, kind="benchmark", params=job_params, runner=run_holdout_benchmark_job)
    return HoldoutSampleDetailResponse(status="queued", job_id=job_id, label_set_id=ls_id, cutpoints=cuts, message="Holdout benchmark job queued")


@with_db_retry()
def _load_worksheet_round_context(store: ProjectStore, round_id: str) -> tuple[list[str], dict[tuple[str, str, str, str], tuple[float | None, str | None]], str | None]:
    with store.get_sqlite_session() as session:
        rr = session.get(ReviewRound, round_id)
        if rr is None:
            raise prob(status.HTTP_404_NOT_FOUND, "ROUND_NOT_FOUND", f"Review round '{round_id}' not found.", "Provide a valid existing review round ID.")
        ls = session.get(LabelSet, rr.label_set_id)
        is_ho = _is_holdout_round(rr, ls.kind if ls is not None else None)
        record_ids = [str(x) for x in (rr.record_ids_json or [])]
        existing: dict[tuple[str, str, str, str], tuple[float | None, str | None]] = {}
        where_rid = " AND round_id = :rid" if is_ho else ""
        q_params: dict[str, Any] = {"lsid": rr.label_set_id, **({"rid": rr.id} if is_ho else {})}
        rows = session.execute(text(f"SELECT src_l, uid_l, src_r, uid_r, clerical_match_score, note FROM labels_current WHERE label_set_id = :lsid{where_rid}"), q_params).all()
        for sl, ul, sr, ur, sc, nt in rows:
            nsl = canonical_source_name(str(sl or "default").lower()) or "default"
            nsr = canonical_source_name(str(sr or "default").lower()) or "default"
            u_l, u_r = str(ul), str(ur)
            key = (nsl, u_l, nsr, u_r) if (nsl, u_l) <= (nsr, u_r) else (nsr, u_r, nsl, u_l)
            existing[key] = (None if sc is None else float(sc), str(nt) if nt is not None else None)
        meta_row = session.get(Meta, 1)
        meta_draft = meta_row.draft_config_json if meta_row is not None and isinstance(meta_row.draft_config_json, dict) else {}
        meta_truth = str(meta_draft["truth_col"]) if meta_draft.get("truth_col") else None
        return record_ids, existing, meta_truth


def _worksheet_excluded_cols(cfg: Mapping[str, Any], meta_truth: str | None, src_pks: Mapping[str, str]) -> set[str]:
    excl = {
        "unique_id",
        "id",
        "source_dataset",
        "match_weight",
        "match_probability",
        "match_key",
        "band",
        "stratum",
        "pair_id",
        "anchor_uid",
        "clerical_match_score",
        "note",
        *(c.lower() for c in TRUTH_COL_CANDIDATES),
        *(pk.lower() for pk in src_pks.values() if pk),
    }
    for raw_tc in (cfg.get("truth_col"), meta_truth, *(s.get("truth_col") for s in (cfg.get("sources") or ()) if isinstance(s, Mapping))):
        if isinstance(raw_tc, str) and (tc := raw_tc.strip()) and tc != "__none__":
            excl.add(tc.lower())
    return excl


def _collect_worksheet_feature_cols(con: Any, input_tables: Mapping[str, str], excluded: set[str]) -> list[str]:
    cols: list[str] = []
    seen_low: set[str] = set()
    skip_pfxs = ("tf_", "gamma_", "bf_", "mw_", "__")
    for tbl in input_tables.values():
        with contextlib.suppress(Exception):
            for c in describe_cols(con, tbl):
                cl = c.lower()
                if cl not in seen_low and cl not in excluded and not cl.startswith(skip_pfxs):
                    seen_low.add(cl)
                    cols.append(c)
    return cols


def _resolve_worksheet_pairs(con: Any, store: ProjectStore, round_id: str, record_ids: list[str], cfg: dict[str, Any], input_tables: dict[str, str]) -> list[tuple[str, str, str, str]]:
    pref_uid = preferred_uid_from_cfg(cfg)
    known_sources = _known_sources_from_cfg(cfg, input_tables)
    single_source = _is_single_source_cfg(cfg, input_tables)
    known_pairs = _load_round_candidate_pairs(con, store, round_id, preferred_uid=pref_uid)
    frags = [f for item in record_ids for f in _candidate_uid_fragments(item, known_sources)]
    known_uids = _query_matching_uids(con, input_tables, list(dict.fromkeys(frags)), cfg=cfg) if frags else set()
    def_src = next(iter(input_tables.keys()), "default") if single_source else "default"
    pairs: list[tuple[str, str, str, str]] = []
    for rec_id in record_ids:
        if pair := split_pair_id(rec_id, known_sources=known_sources, known_uids=known_uids, known_pairs=known_pairs, single_source=single_source):
            sl = str(pair[0] or def_src)
            sr = str(pair[2] or def_src)
            pairs.append((sl, str(pair[1]), sr, str(pair[3])))
    return pairs


def _build_worksheet_arrow_table(
    con: Any, store: ProjectStore, round_id: str, record_ids: list[str], existing_labels: Mapping[tuple[str, str, str, str], tuple[float | None, str | None]], meta_truth: str | None
) -> tuple[pa.Table, list[str]]:
    cfg = store.read_config()
    input_tables = resolve_input_tables(con, cfg)
    pairs = _resolve_worksheet_pairs(con, store, round_id, record_ids, cfg, input_tables)
    all_uids = sorted({u for _, ul, _, ur in pairs for u in (ul, ur)})
    recs_by_key, recs_by_uid, fb_ucol = fetch_records_by_uids(con, input_tables, all_uids, cfg=cfg) if (input_tables and all_uids) else ({}, {}, "unique_id")
    recs_by_key_ci = {(str(sk).lower(), su_id): v for (sk, su_id), v in recs_by_key.items()}
    src_pks = _resolve_source_pk_map(con, input_tables, cfg)
    uc = preferred_uid_from_cfg(cfg) or fb_ucol
    feat_cols = _collect_worksheet_feature_cols(con, input_tables, _worksheet_excluded_cols(cfg, meta_truth, src_pks))
    col_lists: dict[str, list[Any]] = {"source_dataset_l": [], "unique_id_l": [], "source_dataset_r": [], "unique_id_r": [], **{f"{fc}_{side}": [] for fc in feat_cols for side in ("l", "r")}, "clerical_match_score": [], "note": []}
    for sl, ul, sr, ur in pairs:
        rec_l = _lookup_hydrated_record(ul, sl, recs_by_key, recs_by_key_ci, recs_by_uid, src_pks, uc, fb_ucol, len(input_tables))
        rec_r = _lookup_hydrated_record(ur, sr, recs_by_key, recs_by_key_ci, recs_by_uid, src_pks, uc, fb_ucol, len(input_tables))
        lmap_l = {k.lower(): v for k, v in rec_l.items()}
        lmap_r = {k.lower(): v for k, v in rec_r.items()}
        col_lists["source_dataset_l"].append(sl)
        col_lists["unique_id_l"].append(ul)
        col_lists["source_dataset_r"].append(sr)
        col_lists["unique_id_r"].append(ur)
        for fc in feat_cols:
            vl, vr = lmap_l.get(fc.lower()), lmap_r.get(fc.lower())
            col_lists[f"{fc}_l"].append(None if vl is None else str(vl))
            col_lists[f"{fc}_r"].append(None if vr is None else str(vr))
        nsl = canonical_source_name(sl.lower()) or "default"
        nsr = canonical_source_name(sr.lower()) or "default"
        ekey = (nsl, ul, nsr, ur) if (nsl, ul) <= (nsr, ur) else (nsr, ur, nsl, ul)
        sc_val, note_val = existing_labels.get(ekey, (None, None))
        col_lists["clerical_match_score"].append(sc_val)
        col_lists["note"].append(note_val)
    fields = [(k, pa.float64() if k == "clerical_match_score" else pa.string()) for k in col_lists]
    arrays = [pa.array(col_lists[k], type=t) for k, t in fields]
    return pa.Table.from_arrays(arrays, schema=pa.schema(fields)), list(col_lists.keys())


def _resolve_worksheet_dest_and_format(round_id: str, req: WorksheetExportRequest | None, store: ProjectStore) -> tuple[Path, Literal["xlsx", "csv"]]:
    raw_dest = (req.destination_path or "").strip() if req else ""
    req_fmt = req.format if req else None
    fmt: Literal["xlsx", "csv"] = req_fmt if req_fmt is not None else ("csv" if raw_dest.lower().endswith(".csv") else "xlsx")
    safe_rid = re.sub(r"[^A-Za-z0-9_-]", "_", round_id)[:24] or "round"
    dest_str = raw_dest or f"holdout_worksheet_{safe_rid}.{fmt}"
    p = Path(dest_str)
    if ".." in p.parts or (p.drive and not p.is_absolute()):
        raise ValueError("Path traversal or drive-relative paths are not allowed in worksheet destination.")
    if p.suffix.lower() != f".{fmt}":
        raise ValueError(f"Worksheet destination path '{dest_str}' must end with .{fmt}.")
    if hasattr(store, "project_dir") and not getattr(store, "in_memory", False):
        proj_dir = store.project_dir.resolve()
        exp_dir = (store.project_dir / "exports").resolve()
        if p.is_absolute():
            res = resolve_export_destination(p, None)
            if res.is_relative_to(proj_dir) and not res.is_relative_to(exp_dir):
                raise ValueError("In-project worksheet exports must be saved inside the project exports/ directory.")
            return res, fmt
        cand = (exp_dir / p).resolve()
        if not cand.is_relative_to(exp_dir):
            raise ValueError("Relative worksheet destination path must remain inside exports/.")
        return resolve_export_destination(cand, None), fmt
    return resolve_export_destination(p, None), fmt


def _write_worksheet_export(con: Any, store: ProjectStore, arrow_tbl: pa.Table, col_names: list[str], dest_path: Path, fmt: Literal["xlsx", "csv"]) -> Path:
    tok = uuid.uuid4().hex[:8]
    av_name, tmp_tbl = f"_fuse_ws_av_{tok}", f"_fuse_ws_{tok}"
    con.register(av_name, arrow_tbl)
    try:
        proj = ", ".join(escape_identifier(c) for c in col_names)
        con.execute(f"CREATE OR REPLACE TEMP TABLE {escape_identifier(tmp_tbl)} AS SELECT {proj} FROM {escape_identifier(av_name)}")
        common = {"store": store, "con": con, "table_name": tmp_tbl, "columns": col_names, "sanitize_formulas": True, "prevalidated_dest": True}
        if fmt == "csv":
            return export_to_csv(dest_path, **common)
        return export_to_excel(dest_path, sheet_name="Review Worksheet", **common)
    except ValueError as exc:
        raise prob(status.HTTP_422_UNPROCESSABLE_CONTENT, "INVALID_WORKSHEET_EXPORT", str(exc), "Provide a valid worksheet export destination path and format.") from exc
    finally:
        with contextlib.suppress(Exception):
            con.unregister(av_name)
        drop_rel(con, tmp_tbl)


@router.post("/review/rounds/{round_id}/export-worksheet", response_model=WorksheetExportResponse, dependencies=[Depends(verify_token)])
def export_round_worksheet(round_id: str, req: Annotated[WorksheetExportRequest | None, Body()] = None, store: ProjectStore = Depends(get_current_store)) -> WorksheetExportResponse:
    try:
        dest_path, fmt = _resolve_worksheet_dest_and_format(round_id, req, store)
    except ValueError as exc:
        raise prob(status.HTTP_422_UNPROCESSABLE_CONTENT, "INVALID_WORKSHEET_EXPORT", str(exc), "Provide a valid .xlsx or .csv worksheet export destination path.") from exc
    record_ids, existing_labels, meta_truth = _load_worksheet_round_context(store, round_id)
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        arrow_tbl, col_names = _build_worksheet_arrow_table(con, store, round_id, record_ids, existing_labels, meta_truth)
        out_path = _write_worksheet_export(con, store, arrow_tbl, col_names, dest_path, fmt)
    return WorksheetExportResponse(status="exported", round_id=round_id, path=str(out_path), format=fmt, row_count=arrow_tbl.num_rows, columns=col_names)


def _find_truth_column(con: Any, table_name: str, configured_truth_col: str | None = None, *, cfg: dict[str, Any] | None = None, source_name: str | None = None) -> tuple[str, str] | None:
    cols = describe_cols(con, table_name)
    lower_map = {c.lower(): c for c in cols}
    uid_col = resolve_unique_id_col(con, table_name, cfg=cfg, source_name=source_name)
    if configured_truth_col is not None:
        if configured_truth_col == "__none__":
            return None
        if configured_truth_col.lower() in lower_map:
            return uid_col, lower_map[configured_truth_col.lower()]
    return next(((uid_col, lower_map[cand]) for cand in TRUTH_COL_CANDIDATES if cand in lower_map), None)


def _batch_scored_candidates_with_sources(con: Any, anchors: Iterable[tuple[str, Iterable[str]]], *, preferred_uid: str | None = None, top_k: int = 3) -> dict[str, list[tuple[str | None, str, str | None, str]]]:
    anchor_list: list[tuple[str, Iterable[str]]] = []
    seen_anchors: set[str] = set()
    for rec_id, rec_sources in anchors:
        if rec_id and rec_id not in seen_anchors:
            seen_anchors.add(rec_id)
            anchor_list.append((rec_id, rec_sources))
    if not anchor_list:
        return {}
    out: dict[str, list[tuple[str | None, str, str | None, str]]] = {}
    with contextlib.suppress(Exception):
        if not table_exists(con, "scored_pairs"):
            return out
        sp_cols = describe_cols(con, "scored_pairs")
        lmap = {c.lower(): c for c in sp_cols}
        id_l = escape_identifier(resolve_pair_id_col(sp_cols, "l", preferred_uid=preferred_uid, default="unique_id_l") or "unique_id_l")
        id_r = escape_identifier(resolve_pair_id_col(sp_cols, "r", preferred_uid=preferred_uid, default="unique_id_r") or "unique_id_r")
        sl_col = lmap.get("source_dataset_l") or lmap.get("src_l")
        sr_col = lmap.get("source_dataset_r") or lmap.get("src_r")
        mw_col = lmap.get("match_weight")
        q_sl = escape_identifier(sl_col) if sl_col else None
        q_sr = escape_identifier(sr_col) if sr_col else None
        sl_sql = f"CAST(s.{q_sl} AS VARCHAR)" if q_sl else "NULL"
        sr_sql = f"CAST(s.{q_sr} AS VARCHAR)" if q_sr else "NULL"
        sl_norm = f"LOWER(COALESCE(NULLIF(CAST(s.{q_sl} AS VARCHAR), ''), 'default'))" if q_sl else "'default'"
        sr_norm = f"LOWER(COALESCE(NULLIF(CAST(s.{q_sr} AS VARCHAR), ''), 'default'))" if q_sr else "'default'"
        mw_sql = f"s.{escape_identifier(mw_col)}" if mw_col else "0.0"

        probe_anchor_ids, probe_uids, probe_srcs, probe_prios = list[str](), list[str](), list[list[str] | None](), list[int]()
        for rec_id, rec_sources in anchor_list:
            probe_anchor_ids.append(rec_id)
            probe_uids.append(rec_id)
            probe_srcs.append(None)
            probe_prios.append(0)
            if rec_sources and (anc := _split_anchor_source_uid(rec_id, rec_sources)):
                src, uid = anc
                probe_anchor_ids.append(rec_id)
                probe_uids.append(uid)
                probe_srcs.append(_source_variants(src) if src.lower() != "default" else None)
                probe_prios.append(1)

        l_src_pred = "(p.srcs IS NULL OR list_contains(p.srcs, c.sl_norm))" if q_sl else "TRUE"
        r_src_pred = "(p.srcs IS NULL OR list_contains(p.srcs, c.sr_norm))" if q_sr else "TRUE"
        # ponytail: single-pass UNNEST + QUALIFY assumes round anchor batch fits in memory; upgrade: temp table join if rounds exceed 10k anchors.
        q = (
            "WITH probes AS ("
            "SELECT UNNEST(?::VARCHAR[]) AS anchor_id, UNNEST(?::VARCHAR[]) AS uid, UNNEST(?::VARCHAR[][]) AS srcs, UNNEST(?::INT[]) AS prio"
            "), cand_rows AS ("
            f"SELECT {sl_sql} AS sl, CAST(s.{id_l} AS VARCHAR) AS ul, {sr_sql} AS sr, CAST(s.{id_r} AS VARCHAR) AS ur, {mw_sql} AS mw, {sl_norm} AS sl_norm, {sr_norm} AS sr_norm "
            'FROM "scored_pairs" s '
            f"WHERE CAST(s.{id_l} AS VARCHAR) IN (SELECT uid FROM probes) OR CAST(s.{id_r} AS VARCHAR) IN (SELECT uid FROM probes)"
            ") SELECT p.anchor_id, c.sl, c.ul, c.sr, c.ur "
            "FROM cand_rows c JOIN probes p ON ((c.ul = p.uid AND "
            f"{l_src_pred}) OR (c.ur = p.uid AND {r_src_pred})) "
            "QUALIFY p.prio = MIN(p.prio) OVER (PARTITION BY p.anchor_id) "
            f"AND ROW_NUMBER() OVER (PARTITION BY p.anchor_id, p.prio ORDER BY c.mw DESC NULLS LAST) <= {int(top_k)} "
            "ORDER BY p.anchor_id, c.mw DESC NULLS LAST"
        )
        for aid, sl, u_l, sr, u_r in con.execute(q, [probe_anchor_ids, probe_uids, probe_srcs, probe_prios]).fetchall():
            out.setdefault(str(aid), []).append((str(sl) if sl else None, str(u_l), str(sr) if sr else None, str(u_r)))
    return out


def _scored_candidates_with_sources(con: Any, rec_id: str, *, preferred_uid: str | None = None, known_sources: Iterable[str] = ()) -> list[tuple[str | None, str, str | None, str]]:
    return _batch_scored_candidates_with_sources(con, [(rec_id, known_sources)], preferred_uid=preferred_uid).get(rec_id, [])


def _resolve_verified_truth_tables(con: Any, cfg: dict[str, Any], session: Any, input_tables: dict[str, str]) -> list[tuple[str, str, str, str]]:
    meta_row = session.get(Meta, 1)
    meta_draft = meta_row.draft_config_json if meta_row is not None and isinstance(meta_row.draft_config_json, dict) else {}
    global_truth = str(cfg["truth_col"]) if cfg.get("truth_col") else (str(meta_draft["truth_col"]) if meta_draft.get("truth_col") else None)
    src_truth = {str(s["name"]): str(s["truth_col"]) for s in (cfg.get("sources") or []) if isinstance(s, dict) and s.get("name") and s.get("truth_col")}
    eff_lt = resolve_link_type(cfg, max(1, len(input_tables) or len(cfg.get("sources") or ()) or 2)) if cfg.get("link_mode") else None
    truth_tables: list[tuple[str, str, str, str]] = []
    for src_name, tbl_name in input_tables.items():
        if not (found := _find_truth_column(con, tbl_name, configured_truth_col=src_truth.get(src_name, global_truth), cfg=cfg, source_name=src_name)):
            continue
        uid_col, truth_col = found
        try:
            verify_truth_cluster_cardinality(con, tbl_name, truth_col=truth_col, link_type=eff_lt)
        except ValueError as exc:
            if "TRUTH_CLUSTER_EXPLOSION" in str(exc):
                raise prob(status.HTTP_422_UNPROCESSABLE_CONTENT, "TRUTH_CLUSTER_EXPLOSION", str(exc), "Sanitize placeholder values or choose a higher-cardinality ground-truth entity column.") from exc
            raise prob(status.HTTP_400_BAD_REQUEST, "INVALID_ORACLE", str(exc), "Sanitize ground-truth cluster placeholder values or choose a true entity ID column.") from exc
        truth_tables.append((src_name, tbl_name, uid_col, truth_col))
    if not truth_tables:
        raise prob(
            status.HTTP_400_BAD_REQUEST,
            "MISSING_TRUTH_COLUMN",
            "No ground-truth cluster column found in project sources for simulation auto-labeling.",
            "Configure a ground truth cluster column in the dataset schema or project configuration.",
        )
    return truth_tables


def _fetch_truth_rows_for_uids(
    con: Any, truth_tables: list[tuple[str, str, str, str]], uids: set[str], truth_by_uid: dict[str, tuple[str, str | None]], truth_by_src_uid: dict[tuple[str, str], tuple[str, str | None]], raw_uids: set[str]
) -> None:
    if not uids:
        return
    uid_list = list(uids)
    for src_name, tbl_name, uid_col, truth_col in truth_tables:
        q_uid = escape_identifier(uid_col)
        q_truth = clean_truth_expr(escape_identifier(truth_col))
        rows = con.execute(f"SELECT CAST({q_uid} AS VARCHAR), {q_truth} FROM {escape_identifier(tbl_name)} WHERE CAST({q_uid} AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[]))", [uid_list]).fetchall()
        cs = canonical_source_name(src_name)
        for uid_val, cid_val in rows:
            entry = (src_name, str(cid_val) if cid_val is not None else None)
            u_s = str(uid_val)
            raw_uids.add(u_s)
            truth_by_uid[u_s] = truth_by_uid[f"{src_name}:{u_s}"] = entry
            if cs != src_name:
                truth_by_uid[f"{cs}:{u_s}"] = entry
            truth_by_src_uid[(src_name, u_s)] = entry
            for s_key in (cs, f"src_{cs}", f"norm_{cs}"):
                truth_by_src_uid.setdefault((s_key, u_s), entry)


def _load_truth_lookup(
    con: Any,
    cfg: dict[str, Any],
    session: Any,
    record_ids: list[str],
    input_tables: dict[str, str],
    *,
    known_pairs: set[tuple[str | None, str, str | None, str]] | None = None,
    anchor_candidates_out: dict[str, list[tuple[str | None, str, str | None, str]]] | None = None,
) -> tuple[dict[str, tuple[str, str | None]], dict[tuple[str, str], tuple[str, str | None]], set[str]]:
    truth_tables = _resolve_verified_truth_tables(con, cfg, session, input_tables)
    pref_uid = preferred_uid_from_cfg(cfg)
    known_sources = _known_sources_from_cfg(cfg, input_tables)
    single_source = _is_single_source_cfg(cfg, input_tables)
    truth_by_uid, truth_by_src_uid, raw_uids = dict[str, tuple[str, str | None]](), dict[tuple[str, str], tuple[str, str | None]](), set[str]()

    initial_uids: set[str] = set()
    for rec_id in record_ids:
        initial_uids.update(_candidate_uid_fragments(rec_id, known_sources))
        if known_pairs and (kp := split_pair_id(rec_id, known_sources=known_sources, known_pairs=known_pairs, single_source=single_source)):
            initial_uids.update((kp[1], kp[3]))
    _fetch_truth_rows_for_uids(con, truth_tables, initial_uids, truth_by_uid, truth_by_src_uid, raw_uids)

    anchor_reqs = [
        (rec_id, () if rec_id in raw_uids else known_sources)
        for rec_id in record_ids
        if not (rec_id not in raw_uids and split_pair_id(rec_id, known_sources=known_sources, known_uids=raw_uids, known_pairs=known_pairs, single_source=single_source))
    ]
    if anchor_reqs:
        cand_map = _batch_scored_candidates_with_sources(con, anchor_reqs, preferred_uid=pref_uid)
        if anchor_candidates_out is not None:
            anchor_candidates_out.update(cand_map)
        extra_uids = {u for rows in cand_map.values() for _, u_l, _, u_r in rows for u in (u_l, u_r)} - initial_uids
        _fetch_truth_rows_for_uids(con, truth_tables, extra_uids, truth_by_uid, truth_by_src_uid, raw_uids)
    return truth_by_uid, truth_by_src_uid, raw_uids


@dataclass(frozen=True, slots=True)
class _RoundOracleLookup:
    pairs_to_label: list[tuple[str, str, str, str]]
    truth_by_uid: dict[str, tuple[str, str | None]]
    truth_by_src_uid: dict[tuple[str, str], tuple[str, str | None]]
    truth_by_src_uid_ci: dict[tuple[str, str], tuple[str, str | None]]
    default_src: str
    single_source: bool

    @property
    def has_truth(self) -> bool:
        return bool(self.truth_by_uid or self.truth_by_src_uid)

    def canon_pair_key(self, sl: str, ul: str, sr: str, ur: str) -> tuple[str, str, str, str]:
        nsl = _normalize_pair_source(sl, self.default_src, single_source=self.single_source)
        nsr = _normalize_pair_source(sr, self.default_src, single_source=self.single_source)
        if (nsl, _uid_sort_key(ul)) <= (nsr, _uid_sort_key(ur)):
            return (nsl, ul, nsr, ur)
        return (nsr, ur, nsl, ul)

    def lookup_truth(self, src: str, uid: str) -> tuple[str, str | None]:
        cs = canonical_source_name(src)
        exact_hit = self.truth_by_src_uid.get((src, uid)) or self.truth_by_src_uid.get((cs, uid))
        if exact_hit is not None:
            return exact_hit
        src_low = src.lower()
        ci_hit = self.truth_by_src_uid_ci.get((src_low, uid)) or self.truth_by_src_uid_ci.get((cs.lower(), uid)) or self.truth_by_src_uid_ci.get((canonical_source_name(src_low), uid))
        if ci_hit is not None:
            return ci_hit
        if not self.single_source or (src and src_low != "default"):
            return (src, None)
        return self.truth_by_uid.get(uid, (src, None))


def _normalize_pair_source(src: str, default_src: str, *, single_source: bool) -> str:
    effective = default_src if single_source and (not src or src.lower() == "default") else src
    return canonical_source_name(effective).lower()


def _resolve_endpoint_source(raw_src: str | None, uid: str, truth_by_uid: Mapping[str, tuple[str, str | None]], default_src: str) -> str:
    if raw_src and raw_src.lower() != "default":
        return raw_src
    return truth_by_uid.get(uid, (default_src, None))[0]


def _resolve_pair_sources(sl_raw: str | None, ul: str, sr_raw: str | None, ur: str, truth_by_uid: Mapping[str, tuple[str, str | None]], default_src: str) -> tuple[str, str, str, str]:
    sl = _resolve_endpoint_source(sl_raw, ul, truth_by_uid, default_src)
    sr = _resolve_endpoint_source(sr_raw, ur, truth_by_uid, default_src)
    return (sl, ul, sr, ur)


def _order_pair_endpoints(src_l: str, uid_l: str, src_r: str, uid_r: str) -> tuple[str, str, str, str]:
    if (src_l or "", _uid_sort_key(uid_l)) > (src_r or "", _uid_sort_key(uid_r)):
        return (src_r, uid_r, src_l, uid_l)
    return (src_l, uid_l, src_r, uid_r)


def _get_in_progress_round(session: Session, round_id: str) -> ReviewRound:
    rr = session.get(ReviewRound, round_id)
    if rr is None:
        raise prob(status.HTTP_404_NOT_FOUND, "ROUND_NOT_FOUND", f"Review round '{round_id}' not found", "Provide a valid existing review round ID.")
    if rr.status in ("ready_to_retrain", "completed", "aborted"):
        raise prob(status.HTTP_400_BAD_REQUEST, "INVALID_ROUND_STATE", f"Cannot auto-label review round in '{rr.status}' state. Round must be 'in_progress'.", "Create a new review round or resume an in-progress round.")
    return rr


def _build_round_oracle_lookup(con: duckdb.DuckDBPyConnection, store: ProjectStore, session: Session, round_id: str, record_ids: list[str]) -> _RoundOracleLookup:
    cfg = store.read_config()
    pref_uid = preferred_uid_from_cfg(cfg)
    input_tables = resolve_input_tables(con, cfg)
    known_sources = _known_sources_from_cfg(cfg, input_tables)
    single_source = _is_single_source_cfg(cfg, input_tables)
    known_pairs = _load_round_candidate_pairs(con, store, round_id, preferred_uid=pref_uid)
    anchor_cands: dict[str, list[tuple[str | None, str, str | None, str]]] = {}
    truth_by_uid, truth_by_src_uid, known_uids = _load_truth_lookup(con, cfg, session, record_ids, input_tables, known_pairs=known_pairs, anchor_candidates_out=anchor_cands)
    default_src = next(iter(input_tables.keys()), "default")
    pairs_to_label: list[tuple[str, str, str, str]] = []
    for rec_id in record_ids:
        if rec_id not in known_uids and (pair := split_pair_id(rec_id, known_sources=known_sources, known_uids=known_uids, known_pairs=known_pairs, single_source=single_source)):
            pairs_to_label.append(_resolve_pair_sources(*pair, truth_by_uid, default_src))
        else:
            cands = anchor_cands.get(rec_id, [])
            pairs_to_label.extend(_resolve_pair_sources(sl_raw, u_l, sr_raw, u_r, truth_by_uid, default_src) for sl_raw, u_l, sr_raw, u_r in cands)
    truth_by_src_uid_ci = {(str(s).lower(), u): v for (s, u), v in truth_by_src_uid.items()}
    return _RoundOracleLookup(pairs_to_label=pairs_to_label, truth_by_uid=truth_by_uid, truth_by_src_uid=truth_by_src_uid, truth_by_src_uid_ci=truth_by_src_uid_ci, default_src=default_src, single_source=single_source)


def _load_seen_round_pairs(session: Session, round_id: str, oracle: _RoundOracleLookup) -> set[tuple[str, str, str, str]]:
    rows = session.execute(select(Label.src_l, Label.uid_l, Label.src_r, Label.uid_r).where(Label.round_id == round_id, Label.clerical_match_score.is_not(None))).all()
    return {oracle.canon_pair_key(str(esl or ""), str(eul), str(esr or ""), str(eur)) for esl, eul, esr, eur in rows}


def _insert_oracle_labels(session: Session, rr: ReviewRound, oracle: _RoundOracleLookup) -> int:
    seen_pairs = _load_seen_round_pairs(session, rr.id, oracle)
    existing_count = len(seen_pairs)
    added_count = 0
    for raw_sl, raw_ul, raw_sr, raw_ur in oracle.pairs_to_label:
        src_l, uid_l, src_r, uid_r = _order_pair_endpoints(raw_sl, raw_ul, raw_sr, raw_ur)
        key = oracle.canon_pair_key(src_l, uid_l, src_r, uid_r)
        if key in seen_pairs or (key[0] == key[2] and uid_l == uid_r):
            continue
        seen_pairs.add(key)
        cid_l = oracle.lookup_truth(src_l, uid_l)[1]
        cid_r = oracle.lookup_truth(src_r, uid_r)[1]
        if cid_l is None or cid_r is None:
            continue
        score = 1.0 if cid_l == cid_r else 0.0
        added_count += 1
        session.add(
            Label(
                id=_uuid7_str(),
                label_set_id=rr.label_set_id,
                round_id=rr.id,
                uid_l=uid_l,
                src_l=src_l,
                uid_r=uid_r,
                src_r=src_r,
                clerical_match_score=score,
                reviewer="simulation_oracle",
                queue_source="simulation",
                model_version=rr.model_in_version,
                scores_visible=False,
                note="Auto-labeled via ground-truth cluster answer key",
                created_at=datetime.now(UTC),
            )
        )
    return existing_count + added_count


@with_db_retry()
def _commit_auto_label_round(round_id: str, store: ProjectStore) -> ReviewRoundDetailResponse:
    with store.get_sqlite_session() as session:
        rr = _get_in_progress_round(session, round_id)
        ls = session.get(LabelSet, rr.label_set_id)
        is_holdout = _is_holdout_round(rr, ls.kind if ls is not None else None)
        record_ids = [str(x) for x in (rr.record_ids_json or [])]
        with contextlib.closing(store.get_duckdb_cursor()) as con:
            oracle = _build_round_oracle_lookup(con, store, session, round_id, record_ids)
        labeled_count = _insert_oracle_labels(session, rr, oracle)
        if record_ids and not oracle.has_truth and labeled_count == 0:
            raise prob(status.HTTP_422_UNPROCESSABLE_CONTENT, "NO_TRUTH_LABELS_MATCHED", "No ground-truth cluster values matched the pairs in this review round.", "Select a populated ground-truth column or label pairs manually.")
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
        _invalidate_label_stages(session, "Simulation oracle auto-labeled pairs")
        session.commit()
        store.set_table_count("labels", count_decided_labels(session))
        invalidate_cache_sync("charts")
        return _round_to_response(rr, labeled_count=labeled_count, label_set_kind=ls.kind if ls is not None else None)


def _execute_auto_label_round(round_id: str, store: ProjectStore) -> ReviewRoundDetailResponse:
    resp = _commit_auto_label_round(round_id, store)
    store.backup_sqlite()
    return resp


@router.post("/review/rounds/{round_id}/auto-label", response_model=ReviewRoundDetailResponse, dependencies=[Depends(verify_token)])
def auto_label_round(round_id: str, store: ProjectStore = Depends(get_current_store)) -> ReviewRoundDetailResponse:
    return _execute_auto_label_round(round_id, store)


@router.post("/review/labels", response_model=LabelSubmitResponse, dependencies=[Depends(verify_token)])
def submit_label(req: ReviewLabelSubmitRequest, store: ProjectStore = Depends(get_current_store)) -> LabelSubmitResponse:
    if str(req.uid_l) == str(req.uid_r) and canonical_source_name(req.src_l.lower()) == canonical_source_name(req.src_r.lower()):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Cannot label a record against itself")

    @with_db_retry()
    def _submit() -> LabelSubmitResponse:
        with store.get_sqlite_session() as session:
            ls = session.get(LabelSet, req.label_set_id) if req.label_set_id else None
            if req.label_set_id and ls is None:
                raise prob(status.HTTP_404_NOT_FOUND, "LABEL_SET_NOT_FOUND", f"Label set '{req.label_set_id}' not found", "Create or select an existing label set before submitting labels.")
            rr = session.get(ReviewRound, req.round_id) if req.round_id is not None else None
            if req.round_id is not None and rr is None:
                raise prob(status.HTTP_404_NOT_FOUND, "ROUND_NOT_FOUND", f"Review round '{req.round_id}' not found", "Start or select an existing review round before submitting labels.")
            canon_mv: str | None = None
            if req.model_version and (mv_raw := req.model_version.strip()):
                canon_mv = next((ver for ver in _model_version_variants(mv_raw) if session.get(ModelVersion, ver) is not None), None)
            blind_locked = (ls is not None and ls.kind == "holdout") or _is_holdout_round(rr, ls.kind if ls is not None else None) or has_blind_locked_holdout_round(session)
            eff_scores_visible = False if blind_locked else bool(req.scores_visible)
            uid_l, src_l, uid_r, src_r = req.uid_l, req.src_l, req.uid_r, req.src_r
            if (src_l or "", _uid_sort_key(uid_l)) > (src_r or "", _uid_sort_key(uid_r)):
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
            _invalidate_label_stages(session, "Clerical label submitted")
            session.commit()
            store.set_table_count("labels", count_decided_labels(session))
            invalidate_cache_sync("charts")
            return LabelSubmitResponse(status="saved", label_id=lbl.id)

    return _submit()


def _canon_cfg_src_sql(raw: Any) -> str:
    clean = _strip_src_norm_ci(str(raw)) if raw else ""
    return sql_str(clean if clean else "default")


def _default_import_source_sqls(cfg: Mapping[str, Any]) -> tuple[str, str]:
    srcs = [s for s in (cfg.get("sources") or ()) if isinstance(s, Mapping)]
    def_l = _canon_cfg_src_sql(srcs[0].get("name") if srcs else None)
    if len(srcs) == 2 and resolve_link_type(dict(cfg), 2) == "link_only":
        s1 = srcs[1].get("name")
        return def_l, (_canon_cfg_src_sql(s1) if s1 else def_l)
    return def_l, def_l


def _pick_import_src_col(col_map: Mapping[str, str], explicit_col: str | None, side: str) -> str | None:
    if explicit_col:
        return col_map.get(explicit_col.lower())
    return col_map.get(f"source_dataset_{side}") or col_map.get(f"src_{side}")


def _resolve_import_source_and_note_exprs(col_map: dict[str, str], req: LabelImportRequest, store: ProjectStore) -> tuple[str, str, str]:
    def_sl_sql, def_sr_sql = _default_import_source_sqls(store.read_config())
    sl_col = _pick_import_src_col(col_map, req.src_l_col, "l")
    sr_col = _pick_import_src_col(col_map, req.src_r_col, "r")
    sl_expr = f"COALESCE(NULLIF(TRIM(CAST({escape_identifier(sl_col)} AS VARCHAR)), ''), {def_sl_sql})" if sl_col else def_sl_sql
    sr_expr = f"COALESCE(NULLIF(TRIM(CAST({escape_identifier(sr_col)} AS VARCHAR)), ''), {def_sr_sql})" if sr_col else def_sr_sql
    norm_sl = f"COALESCE(NULLIF(regexp_replace(regexp_replace(LOWER(TRIM({sl_expr})), '^norm_', ''), '^src_', ''), ''), {def_sl_sql})"
    norm_sr = f"COALESCE(NULLIF(regexp_replace(regexp_replace(LOWER(TRIM({sr_expr})), '^norm_', ''), '^src_', ''), ''), {def_sr_sql})"
    note_col = col_map.get("note")
    note_expr = f"NULLIF(TRIM(CAST({escape_identifier(note_col)} AS VARCHAR)), '')" if note_col else "NULL::VARCHAR"
    return norm_sl, norm_sr, note_expr


def _prepare_deduped_import(con: Any, req: LabelImportRequest, path: Path, store: ProjectStore) -> int:
    is_json = path.suffix.lower() in {".json", ".jsonl", ".ndjson"}
    src_ctx = contextlib.nullcontext((None, f"read_json_auto({sql_str(path.as_posix())})")) if is_json else open_source_sql(con, path, store)
    with src_ctx as (_, reader_sql):
        col_map = {str(r[0]).lower(): str(r[0]) for r in con.execute(f"DESCRIBE FROM {reader_sql}").fetchall()}
        uid_l_col, uid_r_col = col_map.get(req.uid_l_col.lower()), col_map.get(req.uid_r_col.lower())
        if not uid_l_col or not uid_r_col:
            raise prob(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "INVALID_LABEL_SCHEMA",
                f"Columns '{req.uid_l_col}' / '{req.uid_r_col}' not found in {list(col_map.values())}",
                f"Ensure columns '{req.uid_l_col}' and '{req.uid_r_col}' exist in the imported file.",
            )
        score_col = None if req.positive_only or not req.score_col else col_map.get(req.score_col.lower())
        if not req.positive_only and not score_col:
            raise prob(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "INVALID_LABEL_SCHEMA",
                f"Score column '{req.score_col}' not found in {list(col_map.values())}. Enable positive_only if file only contains true matches.",
                f"Ensure score column '{req.score_col}' exists or set positive_only=True.",
            )
        coerced_score = "1.0::DOUBLE"
        if not req.positive_only and score_col:
            q_sc = escape_identifier(score_col)
            if bad := con.execute(
                f"SELECT {q_sc} FROM {reader_sql} WHERE {q_sc} IS NOT NULL AND TRY_CAST({q_sc} AS DOUBLE) IS NOT NULL "
                f"AND (TRY_CAST({q_sc} AS DOUBLE) < 0.0 OR TRY_CAST({q_sc} AS DOUBLE) > 1.0 OR NOT isfinite(TRY_CAST({q_sc} AS DOUBLE))) LIMIT 1"
            ).fetchone():
                raise prob(status.HTTP_422_UNPROCESSABLE_CONTENT, "INVALID_LABEL_SCORE", f"Invalid clerical_match_score '{bad[0]}': values must be between 0.0 and 1.0.", "Ensure all clerical_match_score values are within [0.0, 1.0].")
            coerced_score = (
                f"CASE WHEN {q_sc} IS NULL THEN NULL "
                f"WHEN isfinite(TRY_CAST({q_sc} AS DOUBLE)) THEN GREATEST(0.0::DOUBLE, LEAST(1.0::DOUBLE, TRY_CAST({q_sc} AS DOUBLE))) "
                f"WHEN LOWER(TRIM(CAST({q_sc} AS VARCHAR))) IN ('1','1.0','true','t','yes','y','match','matched','positive','pos') THEN 1.0::DOUBLE "
                f"WHEN LOWER(TRIM(CAST({q_sc} AS VARCHAR))) IN ('0','0.0','false','f','no','n','non_match','non-match','nonmatch','unmatched','negative','neg') THEN 0.0::DOUBLE "
                f"WHEN TRY_CAST({q_sc} AS BOOLEAN) IS TRUE THEN 1.0::DOUBLE "
                f"WHEN TRY_CAST({q_sc} AS BOOLEAN) IS FALSE THEN 0.0::DOUBLE ELSE NULL END"
            )
        norm_sl, norm_sr, note_expr = _resolve_import_source_and_note_exprs(col_map, req, store)
        total_raw = int((con.execute(f"SELECT COUNT(*) FROM {reader_sql}").fetchone() or (0,))[0])
        q_ul, q_ur = escape_identifier(uid_l_col), escape_identifier(uid_r_col)
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE _fused_raw_labels AS "
            f"SELECT TRIM(CAST({q_ul} AS VARCHAR)) AS raw_uid_l, TRIM(CAST({q_ur} AS VARCHAR)) AS raw_uid_r, "
            f"{norm_sl} AS raw_src_l, {norm_sr} AS raw_src_r, ({coerced_score}) AS raw_score, {note_expr} AS raw_note "
            f"FROM {reader_sql} WHERE {q_ul} IS NOT NULL AND {q_ur} IS NOT NULL AND ({coerced_score}) IS NOT NULL; "
            f"CREATE OR REPLACE TEMP TABLE _fused_canon_labels AS "
            f"SELECT CASE WHEN sw THEN raw_src_r ELSE raw_src_l END AS src_l, "
            f"CASE WHEN sw THEN raw_uid_r ELSE raw_uid_l END AS uid_l, "
            f"CASE WHEN sw THEN raw_src_l ELSE raw_src_r END AS src_r, "
            f"CASE WHEN sw THEN raw_uid_l ELSE raw_uid_r END AS uid_r, raw_score AS score, raw_note "
            f"FROM (SELECT raw_src_l, raw_uid_l, raw_src_r, raw_uid_r, raw_score, raw_note, "
            f"CASE WHEN raw_src_l > raw_src_r THEN TRUE WHEN raw_src_l < raw_src_r THEN FALSE "
            f"WHEN TRY_CAST(raw_uid_l AS BIGINT) IS NOT NULL AND TRY_CAST(raw_uid_r AS BIGINT) IS NOT NULL "
            f"THEN TRY_CAST(raw_uid_l AS BIGINT) > TRY_CAST(raw_uid_r AS BIGINT) "
            f"WHEN TRY_CAST(raw_uid_l AS BIGINT) IS NOT NULL AND TRY_CAST(raw_uid_r AS BIGINT) IS NULL THEN FALSE "
            f"WHEN TRY_CAST(raw_uid_l AS BIGINT) IS NULL AND TRY_CAST(raw_uid_r AS BIGINT) IS NOT NULL THEN TRUE "
            f"ELSE raw_uid_l > raw_uid_r END AS sw "
            f"FROM _fused_raw_labels WHERE raw_uid_l != '' AND raw_uid_r != '' AND NOT (raw_uid_l = raw_uid_r AND raw_src_l = raw_src_r))"
        )
        if conflict := con.execute("SELECT src_l, uid_l, src_r, uid_r, MIN(score), MAX(score) FROM _fused_canon_labels GROUP BY 1,2,3,4 HAVING MIN(score) != MAX(score) LIMIT 1").fetchone():
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=f"Conflicting clerical_match_score for pair {conflict[0]}:{conflict[1]} - {conflict[2]}:{conflict[3]}: {conflict[4]} vs {conflict[5]}")
        con.execute("CREATE OR REPLACE TEMP TABLE _fused_deduped_labels AS SELECT src_l, uid_l, src_r, uid_r, score, MAX(raw_note) AS note FROM _fused_canon_labels GROUP BY 1,2,3,4,5")
        return total_raw - int((con.execute("SELECT COUNT(*) FROM _fused_deduped_labels").fetchone() or (0,))[0])


def _validate_import_file(file_path: str) -> Path:
    path = validate_local_file_path(file_path)
    if path.suffix.lower() in {".json", ".jsonl", ".ndjson"}:
        if path.stat().st_size == 0:
            raise EmptyFileError(f"Source file is empty: {path.name}")
        return path
    return _validate_source_file(file_path)


def _find_latest_holdout_set_and_round(session: Session, label_set_name: str | None = None) -> tuple[LabelSet | None, ReviewRound | None]:
    ho_q = select(LabelSet).where(LabelSet.kind == "holdout")
    if label_set_name:
        ho_q = ho_q.where(LabelSet.name == label_set_name)
    ho_sets = list(session.scalars(ho_q.order_by(LabelSet.created_at.desc())))
    for cand in ho_sets:
        rr = session.scalar(select(ReviewRound).where(ReviewRound.label_set_id == cand.id, ReviewRound.status != "aborted").order_by(ReviewRound.started_at.desc()))
        if rr is not None:
            return cand, rr
    return (ho_sets[0], None) if ho_sets else (None, None)


def _find_or_create_holdout_import_target(session: Session, req: LabelImportRequest) -> tuple[LabelSet, ReviewRound | None]:
    ls, rr = _find_latest_holdout_set_and_round(session, req.label_set_name)
    if ls is None:
        ls, rr = _find_latest_holdout_set_and_round(session)
    if ls is None:
        ls = LabelSet(id=_uuid7_str(), name=req.label_set_name, kind="holdout", created_at=datetime.now(UTC))
        session.add(ls)
        session.flush()
    return ls, rr


def _resolve_import_round_target(session: Session, req: LabelImportRequest) -> tuple[LabelSet, ReviewRound]:
    rr = session.get(ReviewRound, req.round_id)
    if rr is None:
        raise prob(status.HTTP_404_NOT_FOUND, "ROUND_NOT_FOUND", f"Review round '{req.round_id}' not found.", "Specify an existing review round ID or omit round_id.")
    ls = session.get(LabelSet, rr.label_set_id)
    if ls is None:
        raise prob(status.HTTP_404_NOT_FOUND, "LABEL_SET_NOT_FOUND", f"Label set '{rr.label_set_id}' not found.", "Ensure the round's label set exists.")
    if ls.kind != req.kind:
        raise prob(status.HTTP_409_CONFLICT, "LABEL_SET_KIND_CONFLICT", f"Label set '{ls.name}' already exists with kind '{ls.kind}'.", "Choose a different target round or matching import kind.")
    return ls, rr


def _resolve_import_target_set_and_round(session: Session, req: LabelImportRequest) -> tuple[LabelSet, ReviewRound | None]:
    if req.round_id:
        return _resolve_import_round_target(session, req)
    if req.kind == "holdout":
        return _find_or_create_holdout_import_target(session, req)
    ls = session.scalar(select(LabelSet).where(LabelSet.name == req.label_set_name).order_by(LabelSet.created_at.desc()))
    if ls is None:
        ls = LabelSet(id=_uuid7_str(), name=req.label_set_name, kind="imported", created_at=datetime.now(UTC))
        session.add(ls)
        session.flush()
        return ls, None
    if ls.kind != req.kind:
        raise prob(status.HTTP_409_CONFLICT, "LABEL_SET_KIND_CONFLICT", f"Label set '{req.label_set_name}' already exists with kind '{ls.kind}'.", "Choose a different label_set_name for imported labels.")
    return ls, None


def _parse_pair_band_key(raw_key: str) -> tuple[str, str, str, str] | None:
    if ":::" in raw_key:
        p3 = raw_key.split(":::", 3)
        return (p3[0], p3[1], p3[2], p3[3]) if len(p3) == 4 and p3[1] and p3[3] else None
    parts = raw_key.split(":")
    return (parts[0], parts[1], parts[2], parts[3]) if len(parts) == 4 else None


def _source_align_variants(raw_src: str, norm_src: str) -> tuple[str, ...]:
    low = raw_src.lower()
    return tuple(dict.fromkeys((norm_src, f"'{norm_src}", low, f"'{low}", f"'src_{norm_src}", f"'norm_{norm_src}")))


def _register_pair_align_variants(out: dict[tuple[str, str, str, str], tuple[str, str, str, str]], sl: str, ul: str, sr: str, ur: str) -> None:
    nsl = canonical_source_name(sl.lower()) or "default"
    nsr = canonical_source_name(sr.lower()) or "default"
    canon = canonical_holdout_pair_key(sl, ul, sr, ur)[:4]
    for s_l_v in _source_align_variants(sl, nsl):
        for s_r_v in _source_align_variants(sr, nsr):
            for u_l_v in dict.fromkeys((ul, f"'{ul}")):
                for u_r_v in dict.fromkeys((ur, f"'{ur}")):
                    out[(s_l_v, u_l_v, s_r_v, u_r_v)] = canon
                    out[(s_r_v, u_r_v, s_l_v, u_l_v)] = canon


def _build_holdout_pair_align_map(rr: ReviewRound | None) -> dict[tuple[str, str, str, str], tuple[str, str, str, str]]:
    if rr is None or not isinstance(rr.metrics_delta_json, Mapping):
        return {}
    pb = rr.metrics_delta_json.get("pair_band")
    if not isinstance(pb, Mapping):
        return {}
    out: dict[tuple[str, str, str, str], tuple[str, str, str, str]] = {}
    for k in pb:
        if (parsed := _parse_pair_band_key(str(k))) is not None:
            _register_pair_align_variants(out, *parsed)
    return out


def _bulk_insert_imported_labels(con: Any, session: Session, ls: LabelSet, rr: ReviewRound | None, mv_ver: str | None, file_name: str) -> tuple[int, int, int]:
    ls_id = str(ls.id)
    is_holdout = ls.kind == "holdout"
    target_rid = str(rr.id) if (is_holdout and rr is not None) else None
    eff_mv = rr.model_in_version if (is_holdout and rr is not None) else mv_ver
    q_source = "holdout" if is_holdout else "imported"
    align_map = _build_holdout_pair_align_map(rr) if is_holdout else {}
    now_dt = datetime.now(UTC)
    pos_cnt, neg_cnt, total_imported = 0, 0, 0
    batch: list[dict[str, Any]] = []
    cursor = con.execute("SELECT src_l, uid_l, src_r, uid_r, score, note FROM _fused_deduped_labels")
    while chunk := cursor.fetchmany(10_000):
        for sl, ul, sr, ur, sc, nt in chunk:
            s_l, u_l, s_r, u_r = str(sl), str(ul), str(sr), str(ur)
            if align_map and (aligned := align_map.get((s_l, u_l, s_r, u_r))):
                s_l, u_l, s_r, u_r = aligned
            sv = float(sc)
            pos_cnt += int(sv >= 0.5)
            neg_cnt += int(sv < 0.5)
            total_imported += 1
            batch.append(
                {
                    "id": _uuid7_str(),
                    "label_set_id": ls_id,
                    "round_id": target_rid,
                    "uid_l": u_l,
                    "src_l": s_l,
                    "uid_r": u_r,
                    "src_r": s_r,
                    "clerical_match_score": sv,
                    "reviewer": "imported",
                    "queue_source": q_source,
                    "model_version": eff_mv,
                    "scores_visible": False,
                    "note": str(nt) if nt else f"Imported from {file_name}",
                    "created_at": now_dt,
                }
            )
            if len(batch) >= 10_000:
                session.execute(insert(Label), batch)
                batch.clear()
    if batch:
        session.execute(insert(Label), batch)
    return total_imported, pos_cnt, neg_cnt


def _canon_round_pair_key(sl: str, ul: str, sr: str, ur: str, def_src: str, *, single_src: bool) -> tuple[tuple[str, str], tuple[str, str]]:
    s_a = def_src if single_src and (not sl or sl.strip().lower() == "default") else (canonical_source_name(sl.strip().lower()) or "default")
    s_b = def_src if single_src and (not sr or sr.strip().lower() == "default") else (canonical_source_name(sr.strip().lower()) or "default")
    ka, kb = (s_a, ul), (s_b, ur)
    return (ka, kb) if ka <= kb else (kb, ka)


def _parse_record_id_to_canon_key(rec_id: str, def_src: str, known_sources: set[str], *, single_src: bool) -> tuple[tuple[str, str], tuple[str, str]] | None:
    if parsed := _parse_pair_band_key(rec_id):
        return _canon_round_pair_key(*parsed, def_src, single_src=single_src)
    if pair := split_pair_id(rec_id, known_sources=known_sources, single_source=single_src):
        return _canon_round_pair_key(str(pair[0] or def_src), str(pair[1]), str(pair[2] or def_src), str(pair[3]), def_src, single_src=single_src)
    return None


def _sync_imported_holdout_round(session: Session, rr: ReviewRound | None, store: ProjectStore) -> bool:
    if rr is None:
        return False
    prev_status = rr.status
    cfg = store.read_config()
    srcs = [s for s in (cfg.get("sources") or ()) if isinstance(s, Mapping)]
    single_src = len(srcs) <= 1 and resolve_link_type(dict(cfg), max(1, len(srcs))) == "dedupe_only"
    def_src = canonical_source_name(str(srcs[0].get("name") or "default")).lower() if single_src and srcs else "default"
    known_sources = _known_sources_from_cfg(cfg)
    rows = session.execute(text("SELECT src_l, uid_l, src_r, uid_r FROM labels_current WHERE label_set_id = :lsid AND round_id = :rid AND clerical_match_score IS NOT NULL"), {"lsid": rr.label_set_id, "rid": rr.id}).all()
    decided_keys = {_canon_round_pair_key(str(sl or ""), str(ul), str(sr or ""), str(ur), def_src, single_src=single_src) for sl, ul, sr, ur in rows}
    record_ids = [str(x) for x in (rr.record_ids_json or [])]
    first_unlabeled, decided_indices = len(record_ids), list[int]()
    for idx, rec_id in enumerate(record_ids):
        key = _parse_record_id_to_canon_key(rec_id, def_src, known_sources, single_src=single_src)
        if key is not None and key in decided_keys:
            decided_indices.append(idx)
        elif first_unlabeled == len(record_ids):
            first_unlabeled = idx
    rr.current_index = first_unlabeled
    rr.metrics_delta_json = {**(dict(rr.metrics_delta_json) if isinstance(rr.metrics_delta_json, Mapping) else {}), "decided_indices": decided_indices}
    flag_modified(rr, "metrics_delta_json")
    completed_now = False
    if record_ids and len(decided_indices) >= len(record_ids):
        completed_now = prev_status != "completed"
        rr.status = "completed"
        rr.finished_at = datetime.now(UTC)
    session.add(rr)
    return completed_now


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

        @with_db_retry()
        def _save() -> tuple[LabelImportResponse, bool]:
            with store.get_sqlite_session() as session:
                ls, rr = _resolve_import_target_set_and_round(session, req)
                active_mv = session.scalar(select(ModelVersion).where(ModelVersion.applied.is_(True)))
                mv_ver = active_mv.version if active_mv else None
                total_imported, pos_cnt, neg_cnt = _bulk_insert_imported_labels(con, session, ls, rr, mv_ver, path.name)
                ho_completed = _sync_imported_holdout_round(session, rr, store) if ls.kind == "holdout" else False
                _invalidate_label_stages(session, "Labels imported")
                session.commit()
                store.set_table_count("labels", count_decided_labels(session))
                invalidate_cache_sync("charts")
                return LabelImportResponse(status="imported", label_set_id=str(ls.id), imported_count=total_imported, skipped_count=skipped_count, positive_count=pos_cnt, negative_count=neg_cnt), ho_completed

        resp, should_backup = _save()
        if should_backup:
            store.backup_sqlite()
        return resp
    finally:
        with contextlib.suppress(Exception):
            con.execute("DROP TABLE IF EXISTS _fused_raw_labels; DROP TABLE IF EXISTS _fused_canon_labels; DROP TABLE IF EXISTS _fused_deduped_labels")
        con.close()


@router.get("/review/tool-ticket", response_model=ReviewTicketResponse, dependencies=[Depends(verify_token)])
def issue_tool_ticket(
    record_id: Annotated[str, Query(description="Target record identifier")] = "",
    model_version: Annotated[str | None, Query(description="Model version context")] = None,
    round_id: Annotated[str | None, Query(pattern=r"^[A-Za-z0-9_-]{1,64}$", description="Review round context")] = None,
    scores_visible: Annotated[bool, Query(description="Whether prediction scores are visible")] = False,
    queue_source: Annotated[QueueSourceKind | None, Query(description="Review queue source")] = None,
    bridge_id: Annotated[str | None, Query(pattern=r"^[A-Za-z0-9_-]{1,64}$", description="Bridge resolution item ID")] = None,
) -> ReviewTicketResponse:
    tid, nonce = ticket_store.issue_ticket_with_nonce(record_id, model_version, round_id, 60.0, scores_visible, queue_source=queue_source, bridge_id=bridge_id)
    return ReviewTicketResponse(ticket_id=tid, nonce=nonce, url=f"/api/v1/review/tool/{tid}", expires_in_s=60)


def _matches_target_pair(rec: dict[str, Any], s_l: str | None, u_l: str, s_r: str | None, u_r: str, *, preferred_uid: str | None = None) -> bool:
    cols = list(rec.keys())
    col_l = resolve_pair_id_col(cols, "l", preferred_uid=preferred_uid, default="unique_id_l") or "unique_id_l"
    col_r = resolve_pair_id_col(cols, "r", preferred_uid=preferred_uid, default="unique_id_r") or "unique_id_r"
    ru_l, ru_r = str(rec.get(col_l, "")), str(rec.get(col_r, ""))
    lmap = {c.lower(): c for c in cols}
    sl_k, sr_k = lmap.get("source_dataset_l") or lmap.get("src_l") or "source_dataset_l", lmap.get("source_dataset_r") or lmap.get("src_r") or "source_dataset_r"
    rs_l, rs_r = str(rec.get(sl_k) or "default"), str(rec.get(sr_k) or "default")

    def _eq(req_s: str | None, req_u: str, row_s: str, row_u: str) -> bool:
        req_sl, row_sl = (req_s or "").lower(), row_s.lower()
        return req_u == row_u and (not req_sl or req_sl == "default" or row_sl == "default" or req_sl == row_sl or canonical_source_name(req_sl) == canonical_source_name(row_sl))

    return (_eq(s_l, str(u_l), rs_l, ru_l) and _eq(s_r, str(u_r), rs_r, ru_r)) or (_eq(s_l, str(u_l), rs_r, ru_r) and _eq(s_r, str(u_r), rs_l, ru_l))


def _reconcile_link_type(raw_lt: Any, cfg: Mapping[str, Any], num_tables: int) -> str:
    if num_tables >= 2 and normalize_link_mode(raw_lt) in ("dedupe", "dedupe_only"):
        return resolve_link_type(cfg, num_tables)
    return resolve_link_type({"link_mode": raw_lt or cfg.get("link_mode", "dedupe_only")}, num_tables)


def _load_active_review_settings(store: ProjectStore, cfg: dict[str, Any], requested_mv: Any) -> dict[str, Any]:
    srcs = [s for s in (cfg.get("sources") or ()) if isinstance(s, dict)]
    uid_col = preferred_uid_from_cfg(cfg) or "unique_id"
    settings: dict[str, Any] = {"unique_id_column_name": uid_col, "link_type": resolve_link_type(cfg, len(srcs)), "comparisons": cfg.get("comparisons") or [], "blocking_rules_to_generate_predictions": cfg.get("blocking") or []}
    mv = store.get_active_or_latest_model(str(requested_mv) if requested_mv else None)
    if mv is not None and mv.settings_json:
        cleaned_mv = {k: v for k, v in mv.settings_json.items() if not str(k).startswith("__fuse_")}
        settings = {**settings, **cleaned_mv}
        mv_uid = str(cleaned_mv.get("unique_id_column_name") or "").strip()
        if not mv_uid or (mv_uid == "unique_id" and uid_col != "unique_id"):
            settings["unique_id_column_name"] = uid_col
        settings["link_type"] = _reconcile_link_type(settings.get("link_type"), cfg, len(srcs))
    return settings


def _source_variants(src: str) -> list[str]:
    cs_low = canonical_source_name(src.lower())
    return sorted({src.lower(), canonical_source_name(src).lower(), cs_low, f"src_{cs_low}", f"norm_{cs_low}", "default"})


def _side_sql(id_col: str, src_col: str | None, uids: list[str], src: str | None) -> tuple[str, list[Any]]:
    sql = f"CAST({id_col} AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[]))"
    params: list[Any] = [uids]
    if src_col and src and src.lower() != "default":
        sql = f"({sql} AND LOWER(COALESCE(NULLIF(CAST({escape_identifier(src_col)} AS VARCHAR), ''), 'default')) IN (SELECT UNNEST(?::VARCHAR[])))"
        params.append(_source_variants(src))
    return sql, params


def _build_candidate_query_clauses(
    raw_cols: list[str], lookup_ids: list[str], *, preferred_uid: str | None = None, target_pair: tuple[str | None, str, str | None, str] | None = None, anchor: tuple[str, str] | None = None
) -> tuple[str, list[Any], str, list[Any]]:
    lmap = {c.lower(): c for c in raw_cols}
    id_l = escape_identifier(resolve_pair_id_col(raw_cols, "l", preferred_uid=preferred_uid, default="unique_id_l") or "unique_id_l")
    id_r = escape_identifier(resolve_pair_id_col(raw_cols, "r", preferred_uid=preferred_uid, default="unique_id_r") or "unique_id_r")
    sl_col, sr_col = lmap.get("source_dataset_l") or lmap.get("src_l"), lmap.get("source_dataset_r") or lmap.get("src_r")
    anc_col, mw_col = lmap.get("anchor_uid"), lmap.get("match_weight")
    where_params: list[Any] = []
    if target_pair is not None:
        s_l, u_l, s_r, u_r = target_pair
        l_uids = list(dict.fromkeys([u_l, *([f"{s_l}:{u_l}", *(f"{sv}:{u_l}" for sv in _source_variants(s_l) if sv != "default")] if s_l else [])]))
        r_uids = list(dict.fromkeys([u_r, *([f"{s_r}:{u_r}", *(f"{sv}:{u_r}" for sv in _source_variants(s_r) if sv != "default")] if s_r else [])]))
        l1, p1 = _side_sql(id_l, sl_col, l_uids, s_l)
        r1, p2 = _side_sql(id_r, sr_col, r_uids, s_r)
        l2, p3 = _side_sql(id_l, sl_col, r_uids, s_r)
        r2, p4 = _side_sql(id_r, sr_col, l_uids, s_l)
        where_sql, where_params = f"(({l1} AND {r1}) OR ({l2} AND {r2}))", [*p1, *p2, *p3, *p4]
        anc_match_ids = list(dict.fromkeys([*lookup_ids, *l_uids, *r_uids]))
    elif anchor is not None:
        anc_src, anc_uid = anchor
        anc_pref = [f"{anc_src}:{anc_uid}", *(f"{sv}:{anc_uid}" for sv in _source_variants(anc_src) if sv != "default")]
        anc_uids = list(dict.fromkeys([anc_uid, *anc_pref]))
        lsql, lp = _side_sql(id_l, sl_col, anc_uids, anc_src)
        rsql, rp = _side_sql(id_r, sr_col, anc_uids, anc_src)
        parts, where_params = [lsql, rsql], [*lp, *rp]
        anc_match_ids = list(dict.fromkeys(anc_pref)) if (sl_col or sr_col) and anc_pref and anc_src.lower() != "default" else anc_uids
        if anc_col:
            parts.insert(0, f"CAST({escape_identifier(anc_col)} AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[]))")
            where_params.insert(0, anc_match_ids)
        where_sql = "(" + " OR ".join(parts) + ")"
    else:
        parts = [f"CAST({id_l} AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[]))", f"CAST({id_r} AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[]))"]
        where_params = [lookup_ids, lookup_ids]
        anc_match_ids = lookup_ids
        if anc_col:
            parts.insert(0, f"CAST({escape_identifier(anc_col)} AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[]))")
            where_params.insert(0, anc_match_ids)
        where_sql = "(" + " OR ".join(parts) + ")"
    order_parts, order_params = list[str](), list[Any]()
    if anc_col:
        order_parts.append(f"(CASE WHEN CAST({escape_identifier(anc_col)} AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[])) THEN 0 ELSE 1 END) ASC")
        order_params.append(anc_match_ids)
    if mw_col:
        order_parts.append(f"{escape_identifier(mw_col)} DESC NULLS LAST")
    return where_sql, where_params, (f" ORDER BY {', '.join(order_parts)}" if order_parts else ""), order_params


def _load_candidate_comparisons(
    con: Any, store: ProjectStore, ticket_info: dict[str, Any], lookup_ids: list[str], *, preferred_uid: str | None = None, target_pair: tuple[str | None, str, str | None, str] | None = None, anchor: tuple[str, str] | None = None
) -> list[dict[str, Any]]:
    if not lookup_ids and target_pair is None and anchor is None:
        return []
    if not store.in_memory and (store.project_dir / "review").is_dir():
        rdir, target_rid = store.project_dir / "review", ticket_info.get("round_id")
        cfiles = (
            [rdir / f"round_{target_rid}_candidates.parquet"]
            if target_rid and (rdir / f"round_{target_rid}_candidates.parquet").is_file()
            else sorted(rdir.glob("round_*_candidates.parquet"), key=lambda p: p.stat().st_mtime, reverse=True)[:2]
        )
        for cf in cfiles:
            with contextlib.suppress(Exception):
                cf_posix = cf.resolve().as_posix()
                raw_pq_cols = list(con.read_parquet(cf_posix).columns)
                pq_cols = ", ".join(escape_identifier(c) for c in raw_pq_cols)
                where_sql, w_params, order_sql, o_params = _build_candidate_query_clauses(raw_pq_cols, lookup_ids, preferred_uid=preferred_uid, target_pair=target_pair, anchor=anchor)
                res = con.execute(f"SELECT {pq_cols} FROM read_parquet(?) WHERE {where_sql}{order_sql} LIMIT 100", [cf_posix, *w_params, *o_params])
                cols = [d[0] for d in res.description] if res.description else []
                if rows := res.fetchall():
                    return [dict(zip(cols, r, strict=False)) for r in rows]
    if table_exists(con, "scored_pairs"):
        raw_sp_cols = describe_cols(con, "scored_pairs")
        sp_cols = ", ".join(escape_identifier(c) for c in raw_sp_cols)
        where_sql, w_params, order_sql, o_params = _build_candidate_query_clauses(raw_sp_cols, lookup_ids, preferred_uid=preferred_uid, target_pair=target_pair, anchor=anchor)
        res = con.execute(f'SELECT {sp_cols} FROM "scored_pairs" WHERE {where_sql}{order_sql} LIMIT 100', [*w_params, *o_params])
        cols = [d[0] for d in res.description] if res.description else []
        return [dict(zip(cols, r, strict=False)) for r in res.fetchall()]
    return []


def _comp_pair_cols(comp: dict[str, Any], preferred_uid: str | None) -> tuple[str, str]:
    keys = list(comp.keys())
    return (resolve_pair_id_col(keys, "l", preferred_uid=preferred_uid, default="unique_id_l") or "unique_id_l", resolve_pair_id_col(keys, "r", preferred_uid=preferred_uid, default="unique_id_r") or "unique_id_r")


def _resolve_source_pk_map(con: Any, input_tables: dict[str, str], cfg: Mapping[str, Any]) -> dict[str, str]:  # noqa: C901  # ponytail: split when next touched
    srcs = [s for s in (cfg.get("sources") or ()) if isinstance(s, Mapping)]
    src_entries: dict[str, Mapping[str, Any]] = {}
    for s in srcs:
        for k in (s.get("name"), s.get("alias")):
            if isinstance(k, str) and (ks := k.strip()):
                for sk in (ks, canonical_source_name(ks), ks.lower(), canonical_source_name(ks).lower(), canonical_source_name(ks.lower())):
                    src_entries.setdefault(sk, s)
    top_ucol = str(cfg.get("unique_id_column_name") or "").strip() or None
    out: dict[str, str] = {}
    for alias, tbl_name in input_tables.items():
        canon = canonical_source_name(alias)
        canon_low = canonical_source_name(alias.lower())
        tbl_canon_low = canonical_source_name(tbl_name.lower())
        pk: str | None = None
        with contextlib.suppress(Exception):
            raw_cols = describe_cols(con, tbl_name)
            col_map = {c.lower(): c for c in raw_cols}
            s_entry = (
                src_entries.get(alias)
                or src_entries.get(canon)
                or src_entries.get(tbl_name)
                or src_entries.get(canonical_source_name(tbl_name))
                or src_entries.get(alias.lower())
                or src_entries.get(canon_low)
                or src_entries.get(tbl_name.lower())
                or src_entries.get(tbl_canon_low)
                or {}
            )
            if raw_u := str(s_entry.get("unique_id_col") or top_ucol or "").strip() or None:
                s_name = str(s_entry.get("name") or canon)
                mapped_u = resolve_source_column_mapping(srcs, s_name, s_entry.get("columns") or [raw_u]).get(raw_u, raw_u)
                pk = next((hit for cand in dict.fromkeys((mapped_u, raw_u)) if (hit := cand if cand in raw_cols else col_map.get(cand.lower())) is not None), None)
        pk = pk or resolve_unique_id_col(con, tbl_name, cfg=cfg, source_name=alias)
        for k in (alias, tbl_name, canon, f"norm_{canon}", f"src_{canon}", alias.lower(), tbl_name.lower(), canon_low, f"norm_{canon_low}", f"src_{canon_low}"):
            if k:
                out.setdefault(k, pk)
    return out


def _lookup_hydrated_record(  # noqa: C901  # ponytail: split when next touched
    uid: str,
    src: str | None,
    recs_by_key: Mapping[tuple[str, str], dict[str, Any]],
    recs_by_key_ci: Mapping[tuple[str, str], dict[str, Any]],
    recs_by_uid: Mapping[str, dict[str, Any]],
    src_pks: Mapping[str, str],
    uc: str,
    fallback_ucol: str,
    num_tables: int,
) -> dict[str, Any]:
    rec: dict[str, Any] | None = None
    is_explicit_src = bool(src and src.lower() != "default")
    canon_s = canonical_source_name(src) if is_explicit_src and src else ""
    canon_s_low = canonical_source_name(src.lower()) if is_explicit_src and src else ""
    if is_explicit_src and src:
        for k in (src, canon_s, f"norm_{canon_s}", f"src_{canon_s}", f"norm_{src}", f"src_{src}"):
            if (k, uid) in recs_by_key:
                rec = recs_by_key[(k, uid)]
                break
        if rec is None:
            src_low = src.lower()
            for k_low in (src_low, canon_s.lower(), canon_s_low, f"norm_{canon_s_low}", f"src_{canon_s_low}"):
                if (k_low, uid) in recs_by_key_ci:
                    rec = recs_by_key_ci[(k_low, uid)]
                    break
    if rec is None:
        rec = recs_by_uid.get(uid, {fallback_ucol: uid})
    if is_explicit_src and src:
        src_low = src.lower()
        rec_pk = src_pks.get(src) or src_pks.get(canon_s) or src_pks.get(src_low) or src_pks.get(canon_s_low)
    else:
        rec_pk = next(iter(src_pks.values()), None) if num_tables == 1 else None
    cur_val = rec.get(uc)
    if uc not in rec or cur_val is None or (rec_pk is not None and uc.lower() != rec_pk.lower()) or str(cur_val) != uid:
        cleaned = {k: v for k, v in rec.items() if k.lower() != uc.lower()}
        return {**cleaned, uc: uid}
    return rec


def _resolve_all_review_tables(con: Any, cfg: Mapping[str, Any], *, include_all_sources: bool = False) -> dict[str, str]:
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
                uids.update((raw_u, _strip_redundant_src_prefix(side_src, raw_u)))
                if side_src and side_src.lower() != "default":
                    uids.add(f"{canonical_source_name(side_src)}:{raw_u}")
    return sorted(uids)


def _has_src_uid_ci(src: str, cand: str, recs_by_key_ci: Mapping[tuple[str, str], dict[str, Any]]) -> bool:
    s_low = _strip_src_norm_ci(src)
    return any((k, cand) in recs_by_key_ci for k in (src.lower(), s_low, f"src_{s_low}", f"norm_{s_low}"))


def _resolve_hydration_uid(uid: str, src: str | None, recs_by_key_ci: Mapping[tuple[str, str], dict[str, Any]], recs_by_uid: Mapping[str, dict[str, Any]]) -> str:
    stripped = _strip_redundant_src_prefix(src, uid)
    if src and src.lower() != "default":
        if _has_src_uid_ci(src, uid, recs_by_key_ci):
            return uid
        if stripped != uid and _has_src_uid_ci(src, stripped, recs_by_key_ci):
            return stripped
        pref = f"{canonical_source_name(src)}:{uid}"
        return pref if _has_src_uid_ci(src, pref, recs_by_key_ci) else stripped
    return uid if (stripped == uid or uid in recs_by_uid) else stripped


def _hydrate_and_score_wide(con: Any, store: ProjectStore, cfg: dict[str, Any], settings: dict[str, Any], comps: list[dict[str, Any]], *, is_bridge: bool = False) -> list[dict[str, Any]]:
    has_multi_src = is_bridge or len({str(r.get("source_dataset_l") or r.get("src_l") or "default").lower() for r in comps} | {str(r.get("source_dataset_r") or r.get("src_r") or "default").lower() for r in comps} - {"default", ""}) > 1
    input_tables = _resolve_all_review_tables(con, cfg, include_all_sources=has_multi_src)
    pref_uid = str(settings.get("unique_id_column_name") or "").strip() or preferred_uid_from_cfg(cfg)
    comp_cols = [_comp_pair_cols(r, pref_uid) for r in comps]
    pair_uids = _collect_hydration_uids(comps, comp_cols)
    if not input_tables or not pair_uids:
        return comps
    recs_by_key, recs_by_uid, fallback_ucol = fetch_records_by_uids(con, input_tables, pair_uids, cfg=cfg)
    recs_by_key_ci = {(str(sk).lower(), su): v for (sk, su), v in recs_by_key.items()}
    src_pks = _resolve_source_pk_map(con, input_tables, cfg)
    uc = str(settings.get("unique_id_column_name") or "").strip() or fallback_ucol
    if fallback_ucol and (uc.lower() == fallback_ucol.lower() or (len(input_tables) == 1 and uc == "unique_id" and fallback_ucol != "__row")):
        uc = fallback_ucol
        settings["unique_id_column_name"] = uc

    def _hydrate(uid: str, src: str | None) -> dict[str, Any]:
        eff_u = _resolve_hydration_uid(uid, src, recs_by_key_ci, recs_by_uid)
        return _lookup_hydrated_record(eff_u, src, recs_by_key, recs_by_key_ci, recs_by_uid, src_pks, uc, fallback_ucol, len(input_tables))

    pairs = [(_hydrate(str(r.get(kl, "")), _comp_side_src(r, "l")), _hydrate(str(r.get(kr, "")), _comp_side_src(r, "r"))) for r, (kl, kr) in zip(comps, comp_cols, strict=True)]
    eff_cfg = {**cfg, "link_mode": "link_and_dedupe"} if len(input_tables) >= 2 and has_multi_src else cfg
    settings["link_type"] = _reconcile_link_type(settings.get("link_type"), eff_cfg, len(input_tables))
    temp_dir = store.project_dir / "temp" if not store.in_memory else Path(tempfile.gettempdir())
    try:
        wide = score_pairs_wide(con=con, settings=settings, temp_dir=temp_dir, pairs=pairs, input_tables=input_tables, cfg=eff_cfg)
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


def _load_bridge_ticket_item(store: ProjectStore, bridge_id: str | None, record_id: str) -> tuple[str, str, list[str], dict[str, float]] | None:
    with contextlib.suppress(Exception), store.get_sqlite_session() as session:
        br = session.get(BridgeResolution, bridge_id) if bridge_id else None
        if br is None and record_id:
            bare = record_id.split(":", 1)[1] if ":" in record_id else record_id
            br = session.scalar(select(BridgeResolution).where(BridgeResolution.uid.in_([record_id, bare]), BridgeResolution.status == "pending").order_by(BridgeResolution.id.asc()))
        if br is not None:
            cids, weights = _parse_bridge_candidates(br.candidate_cluster_ids_json)
            return str(br.src or "default"), str(br.uid), cids, weights
    return None


def _synthesize_bridge_cluster_pairs(con: Any, cfg: Mapping[str, Any], br_src: str, br_uid: str, cand_cids: list[str], weights: Mapping[str, float], pref_uid: str | None) -> list[dict[str, Any]]:
    cl_tbl = resolve_active_clusters_table(con)
    if not cl_tbl or not cand_cids:
        return []
    c_uid_col = resolve_clusters_uid_col(con, cl_tbl, cfg)
    cl_cols = {c.lower(): c for c in describe_cols(con, cl_tbl)}
    src_expr = f"CAST({escape_identifier(cl_cols['source_dataset'])} AS VARCHAR)" if "source_dataset" in cl_cols else "NULL"
    rows = con.execute(
        f"SELECT CAST(cluster_id AS VARCHAR), CAST({escape_identifier(c_uid_col)} AS VARCHAR), {src_expr} FROM {escape_identifier(cl_tbl)} WHERE CAST(cluster_id AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[])) LIMIT 50", [cand_cids]
    ).fetchall()
    srcs = [s for s in (cfg.get("sources") or ()) if isinstance(s, Mapping)]
    def_src = str(srcs[0].get("name") or "default") if srcs else "default"
    uid_k = pref_uid or "unique_id"
    bare_br = br_uid.split(":", 1)[1] if ":" in br_uid and canonical_source_name(br_uid.split(":", 1)[0].lower()) == canonical_source_name(br_src.lower()) else br_uid
    out: list[dict[str, Any]] = []
    for cid, m_uid, m_src in rows:
        t_src = str(m_src).strip() if m_src else def_src
        t_uid = str(m_uid)
        if ":" in t_uid and not m_src:
            pfx, rest = t_uid.split(":", 1)
            if _is_known_source_prefix(pfx, _known_sources_from_cfg(cfg)):
                t_src, t_uid = pfx, rest
        if t_uid == bare_br and canonical_source_name(t_src.lower()) == canonical_source_name(br_src.lower()):
            continue
        mw = weights.get(str(cid))
        out.append({f"{uid_k}_l": bare_br, "source_dataset_l": br_src, f"{uid_k}_r": t_uid, "source_dataset_r": t_src, **({"match_weight": mw} if mw is not None else {})})
    return out


def _resolve_tool_comparisons(  # noqa: C901  # ponytail: split when next touched
    con: Any, store: ProjectStore, cfg: dict[str, Any], ticket_info: dict[str, Any], record_id: str, pref_uid: str | None, *, is_bridge: bool = False
) -> list[dict[str, Any]]:
    input_tables = _resolve_all_review_tables(con, cfg, include_all_sources=is_bridge)
    known_sources = _known_sources_from_cfg(cfg, input_tables)
    single_source = False if is_bridge and len(input_tables) >= 2 else _is_single_source_cfg(cfg, input_tables)
    round_id = ticket_info.get("round_id")
    known_pairs = _load_round_candidate_pairs(con, store, str(round_id) if round_id else None, preferred_uid=pref_uid)
    frags = _candidate_uid_fragments(record_id, known_sources)
    known_uids = _query_matching_uids(con, input_tables, frags, cfg=cfg)
    if not known_pairs and not known_uids:
        for row in _load_candidate_comparisons(con, store, ticket_info, frags, preferred_uid=pref_uid):
            kl, kr = _comp_pair_cols(row, pref_uid)
            ul, ur = str(row.get(kl, "")), str(row.get(kr, ""))
            sl = str(row.get("source_dataset_l") or row.get("src_l") or "default")
            sr = str(row.get("source_dataset_r") or row.get("src_r") or "default")
            if ul and ur:
                known_pairs.add((sl, ul, sr, ur))
                known_pairs.add((sr, ur, sl, ul))
                if sl == "default" and sr == "default":
                    known_pairs.add((None, ul, None, ur))
                    known_pairs.add((None, ur, None, ul))
    target_pair = split_pair_id(record_id, known_sources=known_sources, known_uids=known_uids, known_pairs=known_pairs, single_source=single_source)
    anc = _split_anchor_source_uid(record_id, known_sources) if target_pair is None and record_id not in known_uids else None
    if target_pair is not None:
        lookup_ids = list(dict.fromkeys([record_id, target_pair[1], target_pair[3], *([f"{target_pair[0]}:{target_pair[1]}", f"{target_pair[2]}:{target_pair[3]}"] if target_pair[0] and target_pair[2] else [])]))
    elif anc is not None:
        cs = canonical_source_name(anc[0])
        lookup_ids = list(dict.fromkeys([record_id, anc[1], f"{anc[0]}:{anc[1]}", f"{cs}:{anc[1]}", f"src_{cs}:{anc[1]}", f"norm_{cs}:{anc[1]}"]))
    else:
        lookup_ids = [record_id]
    comps = _load_candidate_comparisons(con, store, ticket_info, lookup_ids, preferred_uid=pref_uid, target_pair=target_pair, anchor=anc)
    if target_pair is not None:
        s_l, u_l, s_r, u_r = target_pair
        exact = [r for r in comps if _matches_target_pair(r, s_l, u_l, s_r, u_r, preferred_uid=pref_uid)]
        uid_k = pref_uid or "unique_id"
        return [exact[0]] if exact else ([{f"{uid_k}_l": u_l, "source_dataset_l": s_l, f"{uid_k}_r": u_r, "source_dataset_r": s_r}] if s_l and s_r else [{f"{uid_k}_l": u_l, f"{uid_k}_r": u_r}])
    if anc is not None:
        comps = [r for r in comps if _matches_anchor_side(r, anc[0], anc[1], preferred_uid=pref_uid)]
    if is_bridge:
        return comps
    return [comps[0]] if len(comps) > 1 else comps


def _is_holdout_round_id(store: ProjectStore, round_id: Any) -> bool:
    if not round_id:
        return False
    with contextlib.suppress(Exception), store.get_sqlite_session() as session:
        if (rr := session.get(ReviewRound, str(round_id))) is not None:
            ls = session.get(LabelSet, rr.label_set_id)
            return _is_holdout_round(rr, ls.kind if ls is not None else None)
    return False


def _store_has_blind_holdout(store: ProjectStore) -> bool:
    with contextlib.suppress(Exception), store.get_sqlite_session() as session:
        return has_blind_locked_holdout_round(session)
    return False


def _bridge_fallback_record_id(br_info: tuple[str, str, list[str], dict[str, float]] | None) -> str:
    if br_info is None:
        return ""
    bare_u = _strip_redundant_src_prefix(br_info[0], br_info[1])
    return f"{br_info[0]}:{bare_u}" if br_info[0] != "default" else bare_u


def _collect_tool_wide_recs(store: ProjectStore, cfg: dict[str, Any], settings: dict[str, Any], ticket_info: dict[str, Any], record_id: str, pref_uid: str | None) -> list[dict[str, Any]]:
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
def get_tool_page(ticket: str, scores_visible: Annotated[bool | None, Query()] = None, store: ProjectStore = Depends(get_current_store)) -> HTMLResponse:
    if not (ticket_info := ticket_store.validate_and_consume(ticket)):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired review tool ticket")
    record_id, nonce = str(ticket_info.get("record_id", "")), str(ticket_info.get("nonce", ""))
    holdout_locked = _is_holdout_round_id(store, ticket_info.get("round_id")) or _store_has_blind_holdout(store)
    show_preds = bool(ticket_info.get("scores_visible", False)) and (scores_visible is not False) and not holdout_locked
    cfg = store.read_config()
    settings = _load_active_review_settings(store, cfg, ticket_info.get("model_version"))
    pref_uid = str(settings.get("unique_id_column_name") or "").strip() or preferred_uid_from_cfg(cfg)
    wide_scored_recs = _collect_tool_wide_recs(store, cfg, settings, ticket_info, record_id, pref_uid)
    hidden_cols = [t for s in (cfg.get("sources") or ()) if isinstance(s, Mapping) and isinstance(t := s.get("truth_col"), str) and t.strip()]
    if isinstance(top_tc := cfg.get("truth_col"), str) and top_tc.strip():
        hidden_cols.append(top_tc.strip())
    rendered = render_labelling_tool_html(comparisons_recs=wide_scored_recs, settings=settings, nonce=nonce, show_predictions=show_preds and not holdout_locked, hidden_columns=hidden_cols, holdout_locked=holdout_locked)
    return HTMLResponse(content=rendered, headers={"Content-Security-Policy": _TOOL_CSP_TEMPLATE.format(nonce=nonce)})
