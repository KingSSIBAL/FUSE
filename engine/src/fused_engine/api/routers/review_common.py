"""Shared pair-ID parsing, record hydration, and round state helpers for review routers."""

from __future__ import annotations

import contextlib
import re
import sys
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import select
from sqlalchemy.orm.attributes import flag_modified

from fused_engine.logging import _format_utc_z
from fused_engine.schemas.review_outputs import ReviewRoundDetailResponse
from fused_engine.sqlutil import (
    canonical_source_name,
    describe_cols,
    escape_identifier,
    is_valid_parquet,
    resolve_link_type,
    resolve_pair_id_col,
    resolve_source_column_mapping,
    resolve_unique_id_col,
)
from fused_engine.storage.models import Label, Meta, ReviewRound

if TYPE_CHECKING:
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


def known_sources_from_cfg(
    cfg: Mapping[str, Any] | None = None,
    input_tables: Mapping[str, str] | None = None,
    extra_sources: Iterable[Any] = (),
) -> set[str]:
    names: set[str] = {"default"}
    for raw in (
        *(
            s[k]
            for s in ((cfg or {}).get("sources") or ())
            if isinstance(s, Mapping)
            for k in ("name", "alias")
            if s.get(k)
        ),
        *(input_tables.keys() if input_tables else ()),
        *(input_tables.values() if input_tables else ()),
        *extra_sources,
    ):
        if raw and (s := str(raw).strip()):
            cs = canonical_source_name(s)
            names.update((s, cs, f"src_{cs}", f"norm_{cs}"))
    return names


def is_single_source_cfg(cfg: Mapping[str, Any] | None, input_tables: Mapping[str, str] | None = None) -> bool:
    n_src = len(input_tables) if input_tables is not None else len((cfg or {}).get("sources") or ())
    return resolve_link_type(dict(cfg) if cfg else {}, n_src) == "dedupe_only"


def strip_src_norm_ci(val: str | None) -> str:
    return re.sub(r"^(?:norm_|src_)+", "", (val or "").strip().lower())


def strip_redundant_src_prefix(src: str | None, uid: str, known_uids: set[str] | None = None) -> str:
    s_canon = strip_src_norm_ci(src)
    if ":" not in uid or s_canon in ("", "default"):
        return uid
    if known_uids is not None and uid in known_uids:
        return uid
    pfx, _, rest = uid.partition(":")
    if rest and strip_src_norm_ci(pfx) == s_canon:
        return rest
    return uid


def source_variants(src: str) -> list[str]:
    cs_low = canonical_source_name(src.lower())
    return sorted(
        {src.lower(), canonical_source_name(src).lower(), cs_low, f"src_{cs_low}", f"norm_{cs_low}", "default"}
    )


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


def _triple_colon_fragments(s: str) -> list[str]:
    p3 = s.split(":::", 3)
    if len(p3) != 4:
        return [s]
    raw = (p3[1], strip_redundant_src_prefix(p3[0], p3[1]), p3[3], strip_redundant_src_prefix(p3[2], p3[3]))
    return list(dict.fromkeys(f for f in raw if f))


def candidate_uid_fragments(rec_id: str, known_sources: Iterable[str] = ()) -> list[str]:
    s = str(rec_id)
    if not s:
        return []
    if ":::" in s:
        return _triple_colon_fragments(s)
    srcs = sorted({str(src) for src in known_sources if src}, key=len, reverse=True)
    roots = [s, *(m.group(1) for sl in srcs if (m := re.match(rf"(?i){re.escape(sl)}:(.+)\Z", s, re.DOTALL)))]
    frags = [s, *(f for root in roots for f in _extract_root_colon_fragments(root, srcs))]
    return list(dict.fromkeys(f for f in frags if f))


def load_round_candidate_pairs(
    con: Any, store: ProjectStore, round_id: str | None = None, *, preferred_uid: str | None = None
) -> set[tuple[str | None, str, str | None, str]]:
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
        rows = con.execute(
            f"SELECT {sl_sql}, CAST({escape_identifier(id_l)} AS VARCHAR), {sr_sql}, CAST({escape_identifier(id_r)} AS VARCHAR) FROM read_parquet(?)",  # noqa: S608
            [cf_posix],
        ).fetchall()
        for sl, ul, sr, ur in rows:
            sl_s, ul_s, sr_s, ur_s = str(sl or "default"), str(ul), str(sr or "default"), str(ur)
            pairs.add((sl_s, ul_s, sr_s, ur_s))
            pairs.add((sr_s, ur_s, sl_s, ul_s))
            if sl_s == "default" and sr_s == "default":
                pairs.add((None, ul_s, None, ur_s))
                pairs.add((None, ur_s, None, ul_s))
    return pairs


def query_matching_uids(
    con: Any, input_tables: Mapping[str, str], fragments: list[str], *, cfg: Mapping[str, Any] | None = None
) -> set[str]:
    found: set[str] = set()
    if not input_tables or not fragments:
        return found
    for src_name, tbl_name in input_tables.items():
        with contextlib.suppress(Exception):
            uid_col = resolve_unique_id_col(con, tbl_name, cfg=cfg, source_name=src_name)
            rows = con.execute(
                f"SELECT DISTINCT CAST({escape_identifier(uid_col)} AS VARCHAR) FROM {escape_identifier(tbl_name)} WHERE CAST({escape_identifier(uid_col)} AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[]))",  # noqa: S608
                [fragments],
            ).fetchall()
            found.update(str(r[0]) for r in rows if r[0] is not None)
    return found


def is_known_source_prefix(prefix: str, known_sources: Iterable[str] | None) -> bool:
    if not known_sources:
        return False
    raw_known = {str(x).lower() for x in known_sources if x}
    canon_known = {canonical_source_name(s) for s in raw_known}
    p_low = prefix.lower()
    return p_low in raw_known or canonical_source_name(p_low) in canon_known


def split_anchor_source_uid(rec_id: str, known_sources: Iterable[str]) -> tuple[str, str] | None:
    for src in sorted({str(x) for x in known_sources if x}, key=len, reverse=True):
        if m := re.match(rf"(?i)(?P<src>{re.escape(src)}):(?P<rest>.+)\Z", rec_id, re.DOTALL):
            return m.group("src"), m.group("rest")
    prefix, sep, rest = rec_id.partition(":")
    if sep and rest and is_known_source_prefix(prefix, known_sources):
        return prefix, rest
    return None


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


def _match_known_pair(
    s: str, known_pairs: set[tuple[str | None, str, str | None, str]]
) -> tuple[str | None, str, str | None, str] | None:
    for ps_l, pu_l, ps_r, pu_r in known_pairs:
        if ps_l and ps_r and f"{ps_l}:{pu_l}:{ps_r}:{pu_r}" == s:
            return (ps_l, pu_l, ps_r, pu_r)
    for ps_l, pu_l, ps_r, pu_r in known_pairs:
        if ps_l and ps_r and len(s) == len(ps_l) + len(pu_l) + len(ps_r) + len(pu_r) + 3:
            i1, i2, i3 = len(ps_l), len(ps_l) + 1 + len(pu_l), len(ps_l) + 2 + len(pu_l) + len(ps_r)
            if (
                s[:i1].lower() == ps_l.lower()
                and s[i1 : i2 + 1] == f":{pu_l}:"
                and s[i2 + 1 : i3].lower() == ps_r.lower()
                and s[i3:] == f":{pu_r}"
            ):
                return (ps_l, pu_l, ps_r, pu_r)
    for ps_l, pu_l, ps_r, pu_r in known_pairs:
        if f"{pu_l}:{pu_r}" == s:
            return (
                None if ps_l and ps_l.lower() == "default" else ps_l,
                pu_l,
                None if ps_r and ps_r.lower() == "default" else ps_r,
                pu_r,
            )
    return None


def _fallback_colon_pair_split(
    s: str, known_sources: Iterable[str] | None, known_uids: set[str] | None, single_source: bool
) -> tuple[str | None, str, str | None, str] | None:
    parts = s.split(":")
    prefix, _, rest = s.partition(":")
    if (
        is_known_source_prefix(prefix, known_sources)
        and prefix not in (known_uids or ())
        and (len(parts) == 2 or (known_uids is not None and rest in known_uids))
    ):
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
    ul = strip_redundant_src_prefix(p3[0], p3[1], known_uids)
    ur = strip_redundant_src_prefix(p3[2], p3[3], known_uids)
    return (p3[0] or None, ul, p3[2] or None, ur)


def _strip_pair_prefixes(cand: tuple[str, str, str, str], known_uids: set[str] | None) -> tuple[str, str, str, str]:
    return (
        cand[0],
        strip_redundant_src_prefix(cand[0], cand[1], known_uids),
        cand[2],
        strip_redundant_src_prefix(cand[2], cand[3], known_uids),
    )


def _match_src_cand_uids(
    src_cands: list[tuple[str, str, str, str]], known_uids: set[str]
) -> tuple[str, str, str, str] | None:
    if exact := next((c for c in src_cands if c[1] in known_uids and c[3] in known_uids), None):
        return exact
    return next(
        (sc for c in src_cands if (sc := _strip_pair_prefixes(c, known_uids))[1] in known_uids and sc[3] in known_uids),
        None,
    )


def _match_bare_colon_uids(s: str, known_uids: set[str]) -> tuple[None, str, None, str] | None:
    for i, ch in enumerate(s):
        if ch == ":" and 0 < i < len(s) - 1 and s[:i] in known_uids and s[i + 1 :] in known_uids:
            return (None, s[:i], None, s[i + 1 :])
    return None


def split_pair_id(
    rec_id: str,
    *,
    known_sources: Iterable[str] | None = None,
    known_uids: set[str] | None = None,
    known_pairs: set[tuple[str | None, str, str | None, str]] | None = None,
    single_source: bool = False,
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
    return (
        _strip_pair_prefixes(src_cands[0], known_uids)
        if src_cands
        else _fallback_colon_pair_split(s, known_sources, known_uids, single_source)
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
    con: Any,
    tbl_name: str,
    alias: str,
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


def resolve_source_pk_map(con: Any, input_tables: dict[str, str], cfg: Mapping[str, Any]) -> dict[str, str]:
    srcs = [s for s in (cfg.get("sources") or ()) if isinstance(s, Mapping)]
    entries = _build_source_entry_map(srcs)
    top_ucol = str(cfg.get("unique_id_column_name") or "").strip() or None
    out: dict[str, str] = {}
    for alias, tbl_name in input_tables.items():
        canon = canonical_source_name(alias)
        canon_low = canonical_source_name(alias.lower())
        s_entry = _find_source_entry(entries, alias, tbl_name, canon, canon_low)
        pk = _resolve_mapped_table_pk(con, tbl_name, alias, canon, s_entry, srcs, top_ucol) or resolve_unique_id_col(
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
