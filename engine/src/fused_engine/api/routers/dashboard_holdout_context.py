"""Holdout context resolution, SQLite label deduplication, and source row count helpers."""

from __future__ import annotations

import contextlib
import logging
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from fastapi import HTTPException, status
from sqlalchemy import case, select, text

from fused_engine.sqlutil import canonical_source_name, count_table_rows, resolve_input_tables, resolve_link_type
from fused_engine.storage.models import Label, LabelSet, Meta, ReviewRound

if TYPE_CHECKING:
    from fused_engine.storage.store import ProjectStore


logger = logging.getLogger(__name__)
EvalModeParam = Literal["auto", "holdout", "training"]
_INT_TYPES = frozenset(
    {
        "TINYINT",
        "SMALLINT",
        "INTEGER",
        "INT",
        "INT1",
        "INT2",
        "INT4",
        "INT8",
        "BIGINT",
        "HUGEINT",
        "UTINYINT",
        "USMALLINT",
        "UINTEGER",
        "UBIGINT",
        "UHUGEINT",
        "INT128",
        "UINT128",
    }
)
_UNSURE_SCORE_SENTINEL = -1.0
_HOLDOUT_CACHE_LOCK = threading.Lock()
_HOLDOUT_SCORED_CACHE: dict[tuple[Any, ...], list[dict[str, Any]]] = {}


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


def _single_dedupe_src_from_cfg(cfg: Any) -> tuple[bool, str | None]:
    if isinstance(cfg, Mapping):
        srcs = [s for s in (cfg.get("sources") or ()) if isinstance(s, Mapping)]
        if srcs:
            is_ded = resolve_link_type(dict(cfg), len(srcs)) == "dedupe_only"
            return True, (canonical_source_name(srcs[0].get("name"), lower=True) or None) if is_ded else None
    return False, None


def _cfg_single_dedupe_source(sess: Any) -> tuple[bool, str | None]:
    with contextlib.suppress(Exception):
        meta = sess.get(Meta, 1)
        if meta is not None:
            return _single_dedupe_src_from_cfg(meta.draft_config_json)
    return False, None


def _infer_single_label_source(sess: Any, raw_rows: Sequence[Any]) -> str | None:
    has_cfg, cfg_src = _cfg_single_dedupe_source(sess)
    if has_cfg:
        return cfg_src
    named = {
        c for r in raw_rows for s in (r[3], r[4]) if (c := canonical_source_name(s, lower=True)) not in ("", "default")
    }
    return next(iter(named)) if len(named) == 1 else None


def _canon_label_pair(
    uid_l: Any, uid_r: Any, src_l: Any, src_r: Any, single_src: str | None
) -> tuple[str, str, str, str]:
    fb = single_src if single_src else "default"
    sl_raw = canonical_source_name(src_l, lower=True)
    sr_raw = canonical_source_name(src_r, lower=True)
    sl = fb if sl_raw in ("", "default") else sl_raw
    sr = fb if sr_raw in ("", "default") else sr_raw
    ul, ur = str(uid_l), str(uid_r)
    return (ul, ur, sl, sr) if (sl, ul) <= (sr, ur) else (ur, ul, sr, sl)


def _dedup_sqlite_label_rows(sess: Any, raw_rows: Sequence[Any]) -> list[tuple[str, str, float, str, str]]:
    if not raw_rows:
        return []
    single_src = _infer_single_label_source(sess, raw_rows)
    seen: set[tuple[str, str, str, str]] = set()
    out: list[tuple[str, str, float, str, str]] = []
    for r in raw_rows:
        ul, ur, sl, sr = _canon_label_pair(r[0], r[1], r[3], r[4], single_src)
        key = (sl, ul, sr, ur)
        if key in seen:
            continue
        seen.add(key)
        if r[2] is not None:
            out.append((ul, ur, float(r[2]), sl, sr))
    return out


def _query_raw_sqlite_labels_view(sess: Any, active_lsid: str | None) -> list[Any]:
    if active_lsid:
        if (
            sess.execute(
                text("SELECT 1 FROM labels WHERE label_set_id = :lsid LIMIT 1"), {"lsid": active_lsid}
            ).fetchone()
            is None
        ):
            return []
        merged_q = (
            "SELECT lc.uid_l, lc.uid_r, lc.clerical_match_score, lc.src_l, lc.src_r "
            "FROM labels_current lc JOIN label_sets ls ON ls.id = lc.label_set_id "
            "WHERE (lc.label_set_id = :lsid OR ls.kind = 'imported') "
            "ORDER BY CASE WHEN lc.label_set_id = :lsid THEN 0 ELSE 1 END ASC, lc.created_at DESC, lc.id DESC"
        )
        return list(sess.execute(text(merged_q), {"lsid": active_lsid}).all())
    all_q = (
        "SELECT lc.uid_l, lc.uid_r, lc.clerical_match_score, lc.src_l, lc.src_r "
        "FROM labels_current lc JOIN label_sets ls ON ls.id = lc.label_set_id "
        "WHERE ls.kind != 'holdout' "
        "ORDER BY CASE WHEN ls.kind = 'imported' THEN 1 ELSE 0 END ASC, lc.created_at DESC, lc.id DESC"
    )
    return list(sess.execute(text(all_q)).all())


def _query_raw_sqlite_labels_orm(sess: Any, active_lsid: str | None) -> list[Any]:
    base = select(Label.uid_l, Label.uid_r, Label.clerical_match_score, Label.src_l, Label.src_r).join(
        LabelSet, LabelSet.id == Label.label_set_id
    )
    if active_lsid:
        if sess.scalar(select(Label.id).where(Label.label_set_id == active_lsid).limit(1)) is None:
            return []
        prio = case((Label.label_set_id == active_lsid, 0), else_=1)
        return list(
            sess.execute(
                base.where((Label.label_set_id == active_lsid) | (LabelSet.kind == "imported")).order_by(
                    prio.asc(), Label.created_at.desc(), Label.id.desc()
                )
            ).all()
        )
    prio = case((LabelSet.kind == "imported", 1), else_=0)
    return list(
        sess.execute(
            base.where(LabelSet.kind != "holdout").order_by(prio.asc(), Label.created_at.desc(), Label.id.desc())
        ).all()
    )


def load_sqlite_label_rows(sess: Any, active_lsid: str | None) -> list[Any]:
    try:
        raw_rows = _query_raw_sqlite_labels_view(sess, active_lsid)
    except Exception:
        raw_rows = _query_raw_sqlite_labels_orm(sess, active_lsid)
    return _dedup_sqlite_label_rows(sess, raw_rows)


def _sqlite_strip_src_expr(col: str) -> str:
    low = f"LOWER(TRIM(COALESCE(CAST({col} AS TEXT), '')))"
    no_norm = f"(CASE WHEN substr({low}, 1, 5) = 'norm_' THEN substr({low}, 6) ELSE {low} END)"
    return f"(CASE WHEN substr({no_norm}, 1, 4) = 'src_' THEN substr({no_norm}, 5) ELSE {no_norm} END)"


def count_non_holdout_labels_sql(session: Any, cfg: Mapping[str, Any] | None = None) -> int:
    has_cfg, cfg_src = _single_dedupe_src_from_cfg(cfg) if cfg is not None else (False, None)
    if not has_cfg:
        has_cfg, cfg_src = _cfg_single_dedupe_source(session)
    fb_cte = (
        "SELECT :cfg_fb AS fb"
        if has_cfg
        else "SELECT CASE WHEN COUNT(DISTINCT s) = 1 THEN MAX(s) ELSE 'default' END AS fb FROM (SELECT sl0 AS s FROM base WHERE sl0 NOT IN ('', 'default') UNION SELECT sr0 AS s FROM base WHERE sr0 NOT IN ('', 'default'))"
    )
    sl_e, sr_e = _sqlite_strip_src_expr("lc.src_l"), _sqlite_strip_src_expr("lc.src_r")
    sql = (
        f"WITH base AS ("  # noqa: S608
        f"SELECT CAST(lc.uid_l AS TEXT) AS ul, CAST(lc.uid_r AS TEXT) AS ur, lc.clerical_match_score AS cms, {sl_e} AS sl0, {sr_e} AS sr0, "
        f"CASE WHEN ls.kind = 'imported' THEN 1 ELSE 0 END AS prio, lc.created_at AS cat, lc.id AS lid "
        f"FROM labels_current lc JOIN label_sets ls ON ls.id = lc.label_set_id WHERE ls.kind != 'holdout'"
        f"), fb AS ({fb_cte}), resolved AS ("
        f"SELECT ul, ur, cms, CASE WHEN sl0 IN ('', 'default') THEN fb.fb ELSE sl0 END AS sl, CASE WHEN sr0 IN ('', 'default') THEN fb.fb ELSE sr0 END AS sr, prio, cat, lid FROM base CROSS JOIN fb"
        f"), canon AS ("
        f"SELECT cms, CASE WHEN (sl < sr OR (sl = sr AND ul <= ur)) THEN sl ELSE sr END AS c_sl, "
        f"CASE WHEN (sl < sr OR (sl = sr AND ul <= ur)) THEN ul ELSE ur END AS c_ul, "
        f"CASE WHEN (sl < sr OR (sl = sr AND ul <= ur)) THEN sr ELSE sl END AS c_sr, "
        f"CASE WHEN (sl < sr OR (sl = sr AND ul <= ur)) THEN ur ELSE ul END AS c_ur, prio, cat, lid FROM resolved"
        f"), ranked AS ("
        f"SELECT cms, ROW_NUMBER() OVER (PARTITION BY c_sl, c_ul, c_sr, c_ur ORDER BY prio ASC, cat DESC, lid DESC) AS rn FROM canon"
        f") SELECT COUNT(*) FROM ranked WHERE rn = 1 AND cms IS NOT NULL"
    )
    try:
        bind = {"cfg_fb": cfg_src or "default"} if has_cfg else {}
        return int(session.scalar(text(sql), bind) or 0)
    except Exception:
        return len(load_sqlite_label_rows(session, None))


def _normalize_row_count_map(raw: Any) -> dict[str, int]:
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, int] = {}
    for k, v in raw.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            continue
        if ck := canonical_source_name(str(k), lower=True):
            out[ck] = int(v)
    return out


def _fallback_cfg_row_counts(cfg: Mapping[str, Any], store: ProjectStore | None) -> dict[str, int]:
    counts: dict[str, int] = {}
    for s in cfg.get("sources") or ():
        if not isinstance(s, Mapping) or not s.get("name"):
            continue
        raw_name = str(s["name"])
        ck = canonical_source_name(raw_name, lower=True)
        rc = s.get("row_count")
        if isinstance(rc, (int, float)) and not isinstance(rc, bool):
            counts[ck] = int(rc)
        elif store is not None:
            for cand in (f"norm_{ck}", f"src_{ck}", raw_name, ck):
                if (cached := store.get_table_count(cand)) is not None and int(cached) >= 0:
                    counts[ck] = int(cached)
                    break
    return counts


def compute_source_row_counts(
    con: Any,
    cfg: Mapping[str, Any],
    store: ProjectStore | None = None,
    *,
    input_tables: Mapping[str, str] | None = None,
) -> dict[str, int]:
    counts: dict[str, int] = {}
    if con is not None:
        with contextlib.suppress(Exception):
            tbls = input_tables if input_tables is not None else resolve_input_tables(con, dict(cfg))
            for src_name, tbl_name in tbls.items():
                if ck := canonical_source_name(src_name, lower=True):
                    with contextlib.suppress(Exception):
                        counts[ck] = int(count_table_rows(con, tbl_name, store))
    return counts or _fallback_cfg_row_counts(cfg, store)


def store_source_row_counts(store: ProjectStore, cfg: Mapping[str, Any] | None = None) -> dict[str, int]:
    eff_cfg = cfg if cfg is not None else store.read_config()
    with contextlib.suppress(Exception), contextlib.closing(store.get_duckdb_cursor()) as con:
        return compute_source_row_counts(con, eff_cfg, store)
    return _fallback_cfg_row_counts(eff_cfg, store)


def resolve_single_holdout_src(
    con: Any, cfg: Mapping[str, Any], *, input_tables: Mapping[str, str] | None = None
) -> str | None:
    tbls = (
        input_tables if input_tables is not None else (resolve_input_tables(con, dict(cfg)) if con is not None else {})
    )
    if len(tbls) == 1:
        return canonical_source_name(next(iter(tbls)), lower=True)
    srcs = [s for s in (cfg.get("sources") or ()) if isinstance(s, Mapping) and s.get("name")]
    return canonical_source_name(str(srcs[0]["name"]), lower=True) if len(srcs) == 1 else None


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
