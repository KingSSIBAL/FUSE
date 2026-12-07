"""Shared pair-ID parsing, record hydration, and round state helpers for review routers."""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import select
from sqlalchemy.orm.attributes import flag_modified

from fused_engine.api.routers.review_common.pair_ids import candidate_uid_fragments as candidate_uid_fragments
from fused_engine.api.routers.review_common.pair_ids import is_known_source_prefix as is_known_source_prefix
from fused_engine.api.routers.review_common.pair_ids import is_single_source_cfg as is_single_source_cfg
from fused_engine.api.routers.review_common.pair_ids import known_sources_from_cfg as known_sources_from_cfg
from fused_engine.api.routers.review_common.pair_ids import load_round_candidate_pairs as load_round_candidate_pairs
from fused_engine.api.routers.review_common.pair_ids import query_matching_uids as query_matching_uids
from fused_engine.api.routers.review_common.pair_ids import source_variants as source_variants
from fused_engine.api.routers.review_common.pair_ids import split_anchor_source_uid as split_anchor_source_uid
from fused_engine.api.routers.review_common.pair_ids import split_pair_id as split_pair_id
from fused_engine.api.routers.review_common.pair_ids import strip_redundant_src_prefix as strip_redundant_src_prefix
from fused_engine.api.routers.review_common.pair_ids import strip_src_norm_ci as strip_src_norm_ci
from fused_engine.logging import _format_utc_z
from fused_engine.schemas.review_outputs import ReviewRoundDetailResponse
from fused_engine.sqlutil import (
    canonical_source_name,
    describe_cols,
    resolve_link_type,
    resolve_source_column_mapping,
    resolve_unique_id_col,
)
from fused_engine.storage.models import Label, Meta, ReviewRound

if TYPE_CHECKING:
    from fused_engine.api.deps import DuckCon
    from fused_engine.storage.store import ProjectStore


def review_hook(name: str, default: Any) -> Any:
    mod = sys.modules.get("fused_engine.api.routers.review")
    return getattr(mod, name, default) if mod is not None else default


def uid_sort_key(uid: object) -> tuple[int, int | str]:
    s = str(uid).strip()
    is_int = (s.isascii() and s.isdigit()) or (s.startswith("-") and s[1:].isascii() and s[1:].isdigit())
    return (0, int(s)) if is_int else (1, s)


def round_labeled_counts(session: Any, round_ids: Iterable[str], store: ProjectStore | None = None) -> dict[str, int]:
    rids = list(dict.fromkeys(r for r in round_ids if r))
    if not rids:
        return {}
    cfg = store.read_config() if store is not None else {}
    srcs = [s for s in (cfg.get("sources") or ()) if isinstance(s, Mapping)]
    single_src = len(srcs) <= 1 and resolve_link_type(dict(cfg), max(1, len(srcs))) == "dedupe_only"
    def_src = canonical_source_name(str(srcs[0].get("name") or "default")).lower() if single_src and srcs else "default"
    by_round: dict[str, set[tuple[tuple[str, str], tuple[str, str]]]] = {}
    for rid, sl, ul, sr, ur in session.execute(
        select(Label.round_id, Label.src_l, Label.uid_l, Label.src_r, Label.uid_r).where(Label.round_id.in_(rids))
    ).all():
        s_a = (
            def_src
            if single_src and (not sl or str(sl).strip().lower() == "default")
            else (canonical_source_name(str(sl or "default")).lower() or "default")
        )
        s_b = (
            def_src
            if single_src and (not sr or str(sr).strip().lower() == "default")
            else (canonical_source_name(str(sr or "default")).lower() or "default")
        )
        u_a, u_b = str(ul), str(ur)
        ka, kb = (s_a, u_a), (s_b, u_b)
        by_round.setdefault(str(rid), set()).add(
            (ka, kb) if (s_a, uid_sort_key(u_a)) <= (s_b, uid_sort_key(u_b)) else (kb, ka)
        )
    return {rid: len(pairs) for rid, pairs in by_round.items()}


def is_holdout_round(rr: ReviewRound | None, label_set_kind: str | None = None) -> bool:
    if label_set_kind == "holdout":
        return True
    return bool(
        rr is not None
        and isinstance(rr.metrics_delta_json, dict)
        and rr.metrics_delta_json.get("kind") == "holdout_4band"
    )


def round_to_response(
    r: ReviewRound, *, labeled_count: int | None = None, label_set_kind: str | None = None
) -> ReviewRoundDetailResponse:
    is_ho = is_holdout_round(r, label_set_kind)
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


def invalidate_label_stages(session: Any, reason: str) -> None:
    with contextlib.suppress(Exception):
        if (meta := session.get(Meta, 1)) is None:
            return
        state, now_iso = dict(meta.stage_state_json or {}), _format_utc_z()
        for st in ("training", "export", "dashboard"):
            if st in state and state[st].get("status") == "done":
                state[st] = {**state.get(st, {}), "status": "stale", "stale_reason": reason, "stale_since": now_iso}
        meta.stage_state_json, meta.updated_at = state, datetime.now(UTC)
        flag_modified(meta, "stage_state_json")
        session.add(meta)


def _build_source_entry_map(srcs: list[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    entries: dict[str, Mapping[str, Any]] = {}
    for s in srcs:
        for k in (s.get("name"), s.get("alias")):
            if isinstance(k, str) and (ks := k.strip()):
                for sk in (
                    ks,
                    canonical_source_name(ks),
                    ks.lower(),
                    canonical_source_name(ks).lower(),
                    canonical_source_name(ks.lower()),
                ):
                    entries.setdefault(sk, s)
    return entries


def _find_source_entry(
    entries: Mapping[str, Mapping[str, Any]], alias: str, tbl_name: str, canon: str, canon_low: str
) -> Mapping[str, Any]:
    for cand in (
        alias,
        canon,
        tbl_name,
        canonical_source_name(tbl_name),
        alias.lower(),
        canon_low,
        tbl_name.lower(),
        canonical_source_name(tbl_name.lower()),
    ):
        if (hit := entries.get(cand)) is not None:
            return hit
    return {}


def _resolve_mapped_table_pk(
    con: DuckCon,
    tbl_name: str,
    canon: str,
    s_entry: Mapping[str, Any],
    srcs: list[Mapping[str, Any]],
    top_ucol: str | None,
) -> str | None:
    with contextlib.suppress(Exception):
        raw_cols = describe_cols(con, tbl_name)
        col_map = {c.lower(): c for c in raw_cols}
        if raw_u := str(s_entry.get("unique_id_col") or top_ucol or "").strip() or None:
            s_name = str(s_entry.get("name") or canon)
            mapped_u = resolve_source_column_mapping(srcs, s_name, s_entry.get("columns") or [raw_u]).get(raw_u, raw_u)
            return next(
                (
                    hit
                    for cand in dict.fromkeys((mapped_u, raw_u))
                    if (hit := cand if cand in raw_cols else col_map.get(cand.lower())) is not None
                ),
                None,
            )
    return None


def resolve_source_pk_map(con: DuckCon, input_tables: dict[str, str], cfg: Mapping[str, Any]) -> dict[str, str]:
    srcs = [s for s in (cfg.get("sources") or ()) if isinstance(s, Mapping)]
    entries = _build_source_entry_map(srcs)
    top_ucol = str(cfg.get("unique_id_column_name") or "").strip() or None
    out: dict[str, str] = {}
    for alias, tbl_name in input_tables.items():
        canon = canonical_source_name(alias)
        canon_low = canonical_source_name(alias.lower())
        s_entry = _find_source_entry(entries, alias, tbl_name, canon, canon_low)
        pk = _resolve_mapped_table_pk(con, tbl_name, canon, s_entry, srcs, top_ucol) or resolve_unique_id_col(
            con, tbl_name, cfg=cfg, source_name=alias
        )
        for k in (
            alias,
            tbl_name,
            canon,
            f"norm_{canon}",
            f"src_{canon}",
            alias.lower(),
            tbl_name.lower(),
            canon_low,
            f"norm_{canon_low}",
            f"src_{canon_low}",
        ):
            if k:
                out.setdefault(k, pk)
    return out


def _find_record_by_source(
    uid: str,
    src: str,
    canon_s: str,
    canon_s_low: str,
    recs_by_key: Mapping[tuple[str, str], dict[str, Any]],
    recs_by_key_ci: Mapping[tuple[str, str], dict[str, Any]],
) -> dict[str, Any] | None:
    for k in (src, canon_s, f"norm_{canon_s}", f"src_{canon_s}", f"norm_{src}", f"src_{src}"):
        if (hit := recs_by_key.get((k, uid))) is not None:
            return hit
    src_low = src.lower()
    for k_low in (src_low, canon_s.lower(), canon_s_low, f"norm_{canon_s_low}", f"src_{canon_s_low}"):
        if (hit := recs_by_key_ci.get((k_low, uid))) is not None:
            return hit
    return None


def lookup_hydrated_record(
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
    is_explicit = bool(src and src.lower() != "default")
    canon_s = canonical_source_name(src) if is_explicit and src else ""
    canon_s_low = canonical_source_name(src.lower()) if is_explicit and src else ""
    rec = (
        _find_record_by_source(uid, src, canon_s, canon_s_low, recs_by_key, recs_by_key_ci)
        if is_explicit and src
        else None
    ) or recs_by_uid.get(uid, {fallback_ucol: uid})
    rec_pk = (
        src_pks.get(src) or src_pks.get(canon_s) or src_pks.get(src.lower()) or src_pks.get(canon_s_low)
        if is_explicit and src
        else next(iter(src_pks.values()), None)
        if num_tables == 1
        else None
    )
    cur_val = rec.get(uc)
    if uc not in rec or cur_val is None or (rec_pk is not None and uc.lower() != rec_pk.lower()) or str(cur_val) != uid:
        return {**{k: v for k, v in rec.items() if k.lower() != uc.lower()}, uc: uid}
    return rec
