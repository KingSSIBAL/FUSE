"""Holdout context, SQLite label deduplication, unfloored Linker scoring, and error queries for Dashboard."""

from __future__ import annotations

import contextlib
import json
import logging
import tempfile
import threading
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import duckdb
import pyarrow as pa
from fastapi import HTTPException, status
from sqlalchemy import case, select, text

from fused_engine.api.deps import find_scored_source, mount_scored_table, preferred_uid_from_cfg, prob, reconcile_link_type
from fused_engine.api.routers.dashboard_stats import attach_holdout_intervals
from fused_engine.cache import get_cache_generation
from fused_engine.cluster.runner import clean_truth_expr, resolve_all_truth_tables, verify_truth_cluster_cardinality
from fused_engine.schemas import BenchmarkErrorPair
from fused_engine.splink_layer import _compat as _sc
from fused_engine.splink_layer.predict import create_splink_linker
from fused_engine.splink_layer.slt_scoring import drop_temp_views, prepare_widened_multisource_views
from fused_engine.splink_layer.tf import materialize_tf_tables
from fused_engine.splink_layer.training import compute_horvitz_thompson_truth_space_from_scored, compute_splink_truth_space_from_scored, cutpoint_band_case_sql, extract_truth_space_metrics_at_threshold, score_holdout_labels_with_linker
from fused_engine.sqlutil import canonical_source_name, count_table_rows, describe_cols, escape_identifier, normalize_link_mode, project_select_sql, resolve_input_tables, resolve_link_type, resolve_pair_id_col, resolve_unique_id_col
from fused_engine.storage.models import Label, LabelSet, Meta, ModelVersion, ReviewRound

if TYPE_CHECKING:
    from splink import Linker

    from fused_engine.storage.store import ProjectStore

logger = logging.getLogger(__name__)
EvalModeParam = Literal["auto", "holdout", "training"]
_INT_TYPES = frozenset({"TINYINT", "SMALLINT", "INTEGER", "INT", "INT1", "INT2", "INT4", "INT8", "BIGINT", "HUGEINT", "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT", "UHUGEINT", "INT128", "UINT128"})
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
    named = {c for r in raw_rows for s in (r[3], r[4]) if (c := canonical_source_name(s, lower=True)) not in ("", "default")}
    return next(iter(named)) if len(named) == 1 else None


def _canon_label_pair(uid_l: Any, uid_r: Any, src_l: Any, src_r: Any, single_src: str | None) -> tuple[str, str, str, str]:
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
        if sess.execute(text("SELECT 1 FROM labels WHERE label_set_id = :lsid LIMIT 1"), {"lsid": active_lsid}).fetchone() is None:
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
    base = select(Label.uid_l, Label.uid_r, Label.clerical_match_score, Label.src_l, Label.src_r).join(LabelSet, LabelSet.id == Label.label_set_id)
    if active_lsid:
        if sess.scalar(select(Label.id).where(Label.label_set_id == active_lsid).limit(1)) is None:
            return []
        prio = case((Label.label_set_id == active_lsid, 0), else_=1)
        return list(sess.execute(base.where((Label.label_set_id == active_lsid) | (LabelSet.kind == "imported")).order_by(prio.asc(), Label.created_at.desc(), Label.id.desc())).all())
    prio = case((LabelSet.kind == "imported", 1), else_=0)
    return list(sess.execute(base.where(LabelSet.kind != "holdout").order_by(prio.asc(), Label.created_at.desc(), Label.id.desc())).all())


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


def compute_source_row_counts(con: Any, cfg: Mapping[str, Any], store: ProjectStore | None = None, *, input_tables: Mapping[str, str] | None = None) -> dict[str, int]:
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


def resolve_single_holdout_src(con: Any, cfg: Mapping[str, Any], *, input_tables: Mapping[str, str] | None = None) -> str | None:
    tbls = input_tables if input_tables is not None else (resolve_input_tables(con, dict(cfg)) if con is not None else {})
    if len(tbls) == 1:
        return canonical_source_name(next(iter(tbls)), lower=True)
    srcs = [s for s in (cfg.get("sources") or ()) if isinstance(s, Mapping) and s.get("name")]
    return canonical_source_name(str(srcs[0]["name"]), lower=True) if len(srcs) == 1 else None


def _check_holdout_staleness(raw_meta: Any, mv_blocking_hash: str | None, cur_row_counts: Mapping[str, int] | None) -> tuple[bool, str | None]:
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
        cnt = int(session.scalar(text("SELECT COUNT(*) FROM labels_current WHERE label_set_id = :lsid AND round_id = :rid AND clerical_match_score IS NOT NULL"), {"lsid": rr.label_set_id, "rid": rr.id}) or 0)
    except Exception:
        cnt = len(list(session.scalars(select(Label.id).where(Label.label_set_id == rr.label_set_id, Label.round_id == rr.id, Label.clerical_match_score.is_not(None))).all()))
    return cnt < total_target


def _query_holdout_rows(session: Any, label_set_id: str, round_id: str | None) -> list[tuple[str, str, float, str, str]]:
    base = "SELECT uid_l, uid_r, clerical_match_score, src_l, src_r FROM labels_current WHERE clerical_match_score IS NOT NULL AND label_set_id = :lsid"
    sql_q = f"{base} AND round_id = :rid" if round_id is not None else f"{base} AND round_id IS NULL"
    params: dict[str, Any] = {"lsid": label_set_id, **({"rid": round_id} if round_id is not None else {})}
    try:
        raw = list(session.execute(text(sql_q), params).all())
    except Exception:
        conds = [Label.clerical_match_score.is_not(None), Label.label_set_id == label_set_id, Label.round_id == round_id if round_id is not None else Label.round_id.is_(None)]
        raw = list(session.execute(select(Label.uid_l, Label.uid_r, Label.clerical_match_score, Label.src_l, Label.src_r).where(*conds)).all())
    return [(str(r[0]), str(r[1]), float(r[2]), str(r[3] or ""), str(r[4] or "")) for r in raw]


def _query_holdout_unsure_rows(session: Any, label_set_id: str, round_id: str | None) -> list[tuple[str, str, str, str]]:
    base = "SELECT uid_l, uid_r, src_l, src_r FROM labels_current WHERE clerical_match_score IS NULL AND label_set_id = :lsid"
    sql_q = f"{base} AND round_id = :rid" if round_id is not None else f"{base} AND round_id IS NULL"
    params: dict[str, Any] = {"lsid": label_set_id, **({"rid": round_id} if round_id is not None else {})}
    try:
        raw = list(session.execute(text(sql_q), params).all())
    except Exception:
        conds = [Label.clerical_match_score.is_(None), Label.label_set_id == label_set_id, Label.round_id == round_id if round_id is not None else Label.round_id.is_(None)]
        raw = list(session.execute(select(Label.uid_l, Label.uid_r, Label.src_l, Label.src_r).where(*conds)).all())
    return [(str(r[0]), str(r[1]), str(r[2] or ""), str(r[3] or "")) for r in raw]


def _unannotated_holdout_pairs(session: Any, rr: ReviewRound, rows: Sequence[tuple[str, str, float, str, str]], unsure_rows: Sequence[tuple[str, str, str, str]]) -> list[tuple[str, str, str, str]]:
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


def _build_holdout_ctx(session: Any, lsid: str, rr: ReviewRound | None, mv_blocking_hash: str | None, cur_row_counts: Mapping[str, int] | None) -> HoldoutEvalContext:
    raw_meta = rr.metrics_delta_json if rr is not None else None
    cp, pops, pb = _parse_holdout_meta(raw_meta)
    stale, stale_reason = _check_holdout_staleness(raw_meta, mv_blocking_hash, cur_row_counts) if rr is not None else (False, None)
    rid = rr.id if rr is not None else None
    if _is_holdout_round_blind_locked(session, rr):
        return HoldoutEvalContext(round_id=rid, label_set_id=lsid, cutpoints=cp, band_populations=pops, pair_band_ci=pb, rows=[], stale=stale, stale_reason=stale_reason)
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
    ho_lsids = list(session.scalars(select(LabelSet.id).where(LabelSet.kind == "holdout").order_by(LabelSet.created_at.desc(), text("rowid DESC"))).all())
    ho_set = set(ho_lsids)
    candidates: list[tuple[str, ReviewRound | None]] = []
    for rr in session.scalars(select(ReviewRound).where(ReviewRound.status != "aborted").order_by(ReviewRound.started_at.desc(), text("rowid DESC"))).all():
        md = rr.metrics_delta_json if isinstance(rr.metrics_delta_json, Mapping) else {}
        if rr.label_set_id in ho_set or md.get("kind") == "holdout_4band":
            candidates.append((rr.label_set_id, rr))
    seen_lsids = {lsid for lsid, _ in candidates}
    candidates.extend((lsid, None) for lsid in ho_lsids if lsid not in seen_lsids)
    return candidates


def has_blind_locked_holdout_round(session: Any) -> bool:
    return any(_is_holdout_round_blind_locked(session, rr) for _, rr in _collect_holdout_candidates(session) if rr is not None)


def _select_auto_holdout_target(session: Any, *, mv_blocking_hash: str | None = None, cur_row_counts: Mapping[str, int] | None = None, skip_stale: bool = False) -> tuple[str, ReviewRound | None] | None:
    candidates = _collect_holdout_candidates(session)
    if not candidates:
        return None
    for lsid, rr in candidates:
        if rr is not None and _is_holdout_round_blind_locked(session, rr):
            continue
        if skip_stale and rr is not None and _check_holdout_staleness(rr.metrics_delta_json, mv_blocking_hash, cur_row_counts)[0]:
            continue
        if _query_holdout_rows(session, lsid, rr.id if rr is not None else None):
            return lsid, rr
    return None if skip_stale else candidates[0]


def resolve_holdout_evaluation_context(session: Any, *, holdout_round_id: str | None = None, mv_blocking_hash: str | None = None, cur_row_counts: Mapping[str, int] | None = None, skip_stale: bool = False) -> HoldoutEvalContext | None:
    if isinstance(holdout_round_id, str) and (rid := holdout_round_id.strip()):
        rr = session.get(ReviewRound, rid)
        if rr is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Holdout review round '{rid}' not found.")
        return _build_holdout_ctx(session, rr.label_set_id, rr, mv_blocking_hash, cur_row_counts)
    target = _select_auto_holdout_target(session, mv_blocking_hash=mv_blocking_hash, cur_row_counts=cur_row_counts, skip_stale=skip_stale)
    if target is None:
        return None
    lsid, rr = target
    return _build_holdout_ctx(session, lsid, rr, mv_blocking_hash, cur_row_counts)


def _scored_src_where_sql(has_src: bool) -> str:
    if not has_src:
        return ""
    ns = "LOWER(regexp_replace(TRIM({s}), '^(src_|norm_)', '', 'i'))"
    nl = "LOWER(regexp_replace(TRIM({l}), '^(src_|norm_)', '', 'i'))"
    src_eq = f"({ns} IN ('', 'default') OR {nl} IN ('', 'default') OR {ns} = {nl})"
    s_l = "COALESCE(CAST(s.source_dataset_l AS VARCHAR), '')"
    s_r = "COALESCE(CAST(s.source_dataset_r AS VARCHAR), '')"
    return f" WHERE {src_eq.format(s=s_l, l='e.src_l')} AND {src_eq.format(s=s_r, l='e.src_r')}"


def _cast_uid(expr: str, col_type: str) -> str:
    return f"TRY_CAST({expr} AS {col_type})" if col_type in _INT_TYPES else expr


def _holdout_band_col_sql(mw_expr: str, cutpoints: Sequence[float], strict_bands: bool) -> str:
    return "l.band_id" if strict_bands else f"CASE WHEN l.band_id >= 0 THEN l.band_id ELSE {cutpoint_band_case_sql(mw_expr, cutpoints)} END"


def _build_scored_labels_join_sql(con: Any, scored_src: str, q_tbl: str, preferred_uid: str | None, *, include_band: bool = False, include_ids: bool = False, cutpoints: Sequence[float] = (), strict_bands: bool = False) -> str:
    is_tbl = not scored_src.lstrip().lower().startswith("read_parquet")
    desc_q = f"DESCRIBE {escape_identifier(scored_src.strip(chr(34)))}" if is_tbl else f"DESCRIBE FROM {scored_src}"
    desc_rows = con.execute(desc_q).fetchall()
    sp_cols = [str(r[0]) for r in desc_rows]
    col_types = {str(r[0]).lower(): str(r[1]).strip().upper() for r in desc_rows}
    ul_col = resolve_pair_id_col(sp_cols, "l", preferred_uid=preferred_uid, default="unique_id_l") or "unique_id_l"
    ur_col = resolve_pair_id_col(sp_cols, "r", preferred_uid=preferred_uid, default="unique_id_r") or "unique_id_r"
    t_l, t_r = col_types.get(ul_col.lower(), ""), col_types.get(ur_col.lower(), "")
    c_fl, c_fr = _cast_uid("l.uid_l", t_l), _cast_uid("l.uid_r", t_r)
    c_rl, c_rr = _cast_uid("l.uid_r", t_l), _cast_uid("l.uid_l", t_r)
    w_src = _scored_src_where_sql("source_dataset_l" in col_types and "source_dataset_r" in col_types)
    mw_expr = "COALESCE(MAX(CAST(m.match_weight AS DOUBLE)), -999.0::DOUBLE)"
    cte = (
        f"WITH expanded AS ("  # noqa: S608
        f"SELECT l._lbl_id, {c_fl} AS uid_l, {c_fr} AS uid_r, l.src_l, l.src_r FROM {q_tbl} l "
        f"UNION ALL "
        f"SELECT l._lbl_id, {c_rl} AS uid_l, {c_rr} AS uid_r, l.src_r AS src_l, l.src_l AS src_r FROM {q_tbl} l"
        f"), matched AS ("
        f"SELECT e._lbl_id, s.match_weight FROM expanded e INNER JOIN {scored_src} s "
        f"ON s.{escape_identifier(ul_col)} = e.uid_l AND s.{escape_identifier(ur_col)} = e.uid_r{w_src}"
        f") "
    )
    if not include_band:
        id_cols, grp_ids = ("l.uid_l, l.uid_r, l.src_l, l.src_r, ", ", l.uid_l, l.uid_r, l.src_l, l.src_r") if include_ids else ("", "")
        return (
            f"{cte}SELECT {id_cols}CAST(l.clerical_match_score AS DOUBLE) AS clerical_match_score, "  # noqa: S608
            f"COALESCE(BOOL_OR(m.match_weight IS NOT NULL), FALSE) AS found_by_blocking_rules, {mw_expr} AS match_weight "
            f"FROM {q_tbl} l LEFT JOIN matched m ON l._lbl_id = m._lbl_id GROUP BY l._lbl_id, l.clerical_match_score{grp_ids}"
        )
    band_col = _holdout_band_col_sql(mw_expr, cutpoints, strict_bands)
    return (
        f"{cte}SELECT l.uid_l, l.uid_r, l.src_l, l.src_r, CAST(l.clerical_match_score AS DOUBLE) AS clerical_match_score, "  # noqa: S608
        f"COALESCE(BOOL_OR(m.match_weight IS NOT NULL), FALSE) AS found_by_blocking_rules, {mw_expr} AS match_weight, "
        f"{band_col} AS band_id "
        f"FROM {q_tbl} l LEFT JOIN matched m ON l._lbl_id = m._lbl_id "
        f"GROUP BY l._lbl_id, l.uid_l, l.uid_r, l.src_l, l.src_r, l.clerical_match_score, l.band_id"
    )


@contextlib.contextmanager
def sqlite_labels_predictions_sql(
    db: Any, session: Any, scored_src: str = '"scored_pairs"', *, label_set_id: str | None = None, require_positive: bool = False, preferred_uid: str | None = None, include_ids: bool = False
) -> Iterator[str | None]:
    active_lsid = label_set_id
    if active_lsid is None and (mv := session.scalar(select(ModelVersion).where(ModelVersion.applied.is_(True)))) and mv.label_set_id:
        active_lsid = mv.label_set_id
    lbl_rows = load_sqlite_label_rows(session, active_lsid)
    if not lbl_rows or (require_positive and not any(float(r[2]) > 0.0 for r in lbl_rows)):
        yield None
        return
    tbl_alias = f"_fuse_dash_labels_{uuid.uuid4().hex[:8]}"
    db.register(
        tbl_alias,
        pa.table(
            {
                "_lbl_id": list(range(len(lbl_rows))),
                "uid_l": [str(r[0]) for r in lbl_rows],
                "uid_r": [str(r[1]) for r in lbl_rows],
                "src_l": [str(r[3] or "") for r in lbl_rows],
                "src_r": [str(r[4] or "") for r in lbl_rows],
                "clerical_match_score": [float(r[2]) for r in lbl_rows],
            }
        ),
    )
    try:
        yield _build_scored_labels_join_sql(db, scored_src, escape_identifier(tbl_alias), preferred_uid, include_band=False, include_ids=include_ids)
    finally:
        with contextlib.suppress(Exception):
            db.unregister(tbl_alias)


def compute_metrics_from_sqlite_labels(con: object, session: object, threshold_w: float, label_set_id: str | None = None, *, scored_src: str = '"scored_pairs"', preferred_uid: str | None = None) -> dict[str, float]:
    fallback_zero = {"precision": 0.0, "recall": 0.0, "f1": 0.0, "f0_5": 0.0, "f2": 0.0, "mcc": 0.0, "pr_auc": 0.0, "max_f1": 0.0, "optimal_threshold_weight": float(threshold_w)}
    with sqlite_labels_predictions_sql(con, session, scored_src, label_set_id=label_set_id, require_positive=True, preferred_uid=preferred_uid) as sql:
        if not sql:
            return fallback_zero
        try:
            return extract_truth_space_metrics_at_threshold(compute_splink_truth_space_from_scored(con, sql, total_labels=None, match_weight_round_to_nearest=None), threshold_weight=threshold_w)  # type: ignore[arg-type]
        except Exception:
            return fallback_zero


def _side_band_candidates(raw_src: str, raw_uid: str, single_src: str | None) -> tuple[list[str], list[str]]:
    s_low = raw_src.strip().lower()
    cs = canonical_source_name(s_low) or "default"
    ss = (single_src or "").strip().lower()
    extra = [ss, f"src_{ss}", f"norm_{ss}"] if ss else []
    srcs = [x for x in dict.fromkeys([cs, "default", *extra, s_low, f"src_{cs}", f"norm_{cs}"]) if x]
    u = raw_uid.strip()
    uids = [u, u.lower()]
    if ":" in u:
        pfx, bare = u.split(":", 1)
        p_low = pfx.strip().lower()
        if p_low in srcs or canonical_source_name(p_low) in srcs:
            uids.extend((bare, bare.lower()))
    return srcs, list(dict.fromkeys(uids))


def _iter_holdout_band_keys(sl_list: Sequence[str], ul_list: Sequence[str], sr_list: Sequence[str], ur_list: Sequence[str], single_src: str | None) -> Iterator[str]:
    for ul in ul_list:
        for ur in ur_list:
            for sl in sl_list:
                for sr in sr_list:
                    yield f"{sl}:::{ul}:::{sr}:::{ur}"
                    yield f"{sr}:::{ur}:::{sl}:::{ul}"
                    yield f"{sl}:{ul}:{sr}:{ur}"
                    yield f"{sr}:{ur}:{sl}:{ul}"
            if single_src is not None:
                yield f"{ul}:{ur}"
                yield f"{ur}:{ul}"


def _lookup_holdout_band(pair_band_ci: Mapping[str, int], src_l: str, uid_l: str, src_r: str, uid_r: str, single_src: str | None) -> int:
    if not pair_band_ci:
        return -1
    sl_list, ul_list = _side_band_candidates(src_l, uid_l, single_src)
    sr_list, ur_list = _side_band_candidates(src_r, uid_r, single_src)
    for cand in _iter_holdout_band_keys(sl_list, ul_list, sr_list, ur_list, single_src):
        if (hit := pair_band_ci.get(cand)) is not None:
            return int(hit)
    return -1


def compute_kish_effective_n(holdout_ctx: HoldoutEvalContext | None, single_src: str | None = None) -> float | None:
    if holdout_ctx is None or not holdout_ctx.rows:
        return None
    if not holdout_ctx.band_populations:
        return float(len(holdout_ctx.rows))
    band_n: dict[int, int] = {}
    for uid_l, uid_r, _, src_l, src_r in holdout_ctx.rows:
        b = _lookup_holdout_band(holdout_ctx.pair_band_ci, src_l, uid_l, src_r, uid_r, single_src)
        band_n[b if b >= 0 else 0] = band_n.get(b if b >= 0 else 0, 0) + 1
    sum_w = 0.0
    sum_w2 = 0.0
    for b, n_h in band_n.items():
        n_pop = float(holdout_ctx.band_populations[b]) if 0 <= b < len(holdout_ctx.band_populations) else float(n_h)
        w = max(n_pop, float(n_h)) / float(n_h)
        sum_w += n_h * w
        sum_w2 += n_h * w * w
    return round((sum_w * sum_w) / sum_w2, 2) if sum_w2 > 0 else float(len(holdout_ctx.rows))


def _build_source_alias_map(target_tables: Mapping[str, str]) -> dict[str, str]:
    alias_map: dict[str, str] = {}
    for alias, tbl in target_tables.items():
        ca = canonical_source_name(alias, lower=True)
        ct = canonical_source_name(tbl, lower=True)
        for cand in (alias, tbl, ca, ct, f"src_{ca}", f"norm_{ca}", f"src_{ct}", f"norm_{ct}"):
            if cand:
                alias_map.setdefault(cand.lower(), alias)
    if len(target_tables) == 1:
        only = next(iter(target_tables))
        alias_map.setdefault("default", only)
        alias_map.setdefault("", only)
    return alias_map


def _normalize_holdout_side(raw_uid: str, raw_src: str, alias_map: Mapping[str, str], fallback_alias: str) -> tuple[str, str]:
    s_low = raw_src.strip().lower()
    cs = canonical_source_name(s_low)
    mapped_src = alias_map.get(s_low) or alias_map.get(cs, fallback_alias or cs or "default")
    u = raw_uid.strip()
    if ":" in u:
        pfx, bare = u.split(":", 1)
        p_low = pfx.strip().lower()
        if p_low in alias_map or canonical_source_name(p_low) in alias_map or p_low == mapped_src.lower():
            return bare, mapped_src
    return u, mapped_src


def _register_holdout_arrow_table(con: Any, holdout_ctx: HoldoutEvalContext, target_tables: Mapping[str, str], eff_uid: str, single_src: str | None) -> tuple[str, set[str]]:
    alias_map = _build_source_alias_map(target_tables)
    fb_alias = next(iter(target_tables)) if len(target_tables) == 1 else "default"
    recs: list[dict[str, Any]] = []
    endpoint_uids: set[str] = set()
    all_pairs = [*holdout_ctx.rows, *((u_l, u_r, _UNSURE_SCORE_SENTINEL, s_l, s_r) for u_l, u_r, s_l, s_r in holdout_ctx.unsure_rows)]
    for uid_l, uid_r, score, src_l, src_r in all_pairs:
        ul_norm, sl_norm = _normalize_holdout_side(uid_l, src_l, alias_map, fb_alias)
        ur_norm, sr_norm = _normalize_holdout_side(uid_r, src_r, alias_map, fb_alias)
        endpoint_uids.update((ul_norm, ur_norm))
        band_id = _lookup_holdout_band(holdout_ctx.pair_band_ci, src_l, uid_l, src_r, uid_r, single_src)
        recs.append({f"{eff_uid}_l": ul_norm, "source_dataset_l": sl_norm, f"{eff_uid}_r": ur_norm, "source_dataset_r": sr_norm, "clerical_match_score": float(score), "band_id": int(band_id)})
    tbl_name = f"_fuse_ho_lbls_{uuid.uuid4().hex[:8]}"
    schema = pa.schema([(f"{eff_uid}_l", pa.string()), ("source_dataset_l", pa.string()), (f"{eff_uid}_r", pa.string()), ("source_dataset_r", pa.string()), ("clerical_match_score", pa.float64()), ("band_id", pa.int32())])
    con.register(tbl_name, pa.Table.from_pylist(recs, schema=schema))
    return tbl_name, endpoint_uids


def _ensure_population_tf_lookups(con: Any, store: ProjectStore, linker: Linker, aligned_tables: Mapping[str, str], tf_sdfs: list[Any]) -> None:
    cache_dir = None if store.in_memory else store.cache_dir
    tf_sdfs.extend(materialize_tf_tables(con, linker, aligned_tables, cache_dir=cache_dir))


def _create_subset_endpoint_views(con: Any, aligned_tables: Mapping[str, str], eff_uid: str, endpoint_uids: set[str], temp_views: list[str], ep_tbls: list[str]) -> dict[str, str]:
    tok = uuid.uuid4().hex[:8]
    ep_tbl = f"_fuse_ho_ep_{tok}"
    con.register(ep_tbl, pa.table({"uid": pa.array(sorted(endpoint_uids), type=pa.string())}))
    ep_tbls.append(ep_tbl)
    q_uid = escape_identifier(eff_uid)
    q_ep = escape_identifier(ep_tbl)
    out: dict[str, str] = {}
    for idx, (alias, tbl) in enumerate(aligned_tables.items()):
        vn = f"_fuse_ho_sub_{idx}_{tok}"
        sel = project_select_sql(con, tbl)
        con.execute(f"CREATE OR REPLACE TEMP VIEW {escape_identifier(vn)} AS {sel} WHERE CAST({q_uid} AS VARCHAR) IN (SELECT uid FROM {q_ep})")  # noqa: S608
        temp_views.append(vn)
        out[alias] = vn
    return out


@contextlib.contextmanager
def _holdout_linker_and_labels(con: Any, store: ProjectStore, settings_dict: dict[str, Any], cfg: Mapping[str, Any], input_tables: dict[str, str], holdout_ctx: HoldoutEvalContext, single_src: str | None) -> Iterator[tuple[Linker, str]]:
    eff_lt = reconcile_link_type(settings_dict, cfg, len(input_tables))
    use_all = len(input_tables) >= 2 and eff_lt in ("link_only", "link_and_dedupe")
    first_k, first_v = next(iter(input_tables.items()))
    target_tables = input_tables if use_all else {first_k: first_v}
    cfg_uid = str(settings_dict.get("unique_id_column_name") or "").strip()
    eff_uid = cfg_uid or (preferred_uid_from_cfg(cfg) if use_all else resolve_unique_id_col(con, first_v, cfg=cfg, source_name=first_k)) or "unique_id"
    temp_dir = store.project_dir / "temp" if not store.in_memory else Path(tempfile.gettempdir())
    temp_views: list[str] = []
    ep_tbls: list[str] = []
    tf_sdfs: list[Any] = []
    linker: Linker | None = None
    lbl_tbl: str | None = None
    try:
        aligned_tables = prepare_widened_multisource_views(con, target_tables, temp_views, cfg=cfg, uid_col=eff_uid)
        lbl_tbl, endpoint_uids = _register_holdout_arrow_table(con, holdout_ctx, aligned_tables, eff_uid, single_src)
        subset_tables = _create_subset_endpoint_views(con, aligned_tables, eff_uid, endpoint_uids, temp_views, ep_tbls)
        linker = create_splink_linker(con=con, input_tables=subset_tables, settings={**settings_dict, "link_type": eff_lt, "unique_id_column_name": eff_uid}, temp_dir=temp_dir, validate_settings=False)
        _ensure_population_tf_lookups(con, store, linker, aligned_tables, tf_sdfs)
        yield linker, lbl_tbl
    finally:
        for t in (lbl_tbl, *ep_tbls):
            if t is not None:
                with contextlib.suppress(Exception):
                    con.unregister(t)
        if tf_sdfs:
            _sc.drop_sdfs(*tf_sdfs, force=True)
        if linker is not None:
            _sc.drop_sdfs(*(getattr(linker, "_input_tables_dict", None) or {}).values(), force=True, evict_linker=linker)
            _sc.drop_created_tables(con, linker)
        drop_temp_views(con, temp_views)


def _canon_error_pair(u_l: Any, u_r: Any, s_l: Any, s_r: Any, mw: Any, *, is_fn: bool) -> BenchmarkErrorPair:
    sl_val = str(s_l or "").strip() or "default"
    sr_val = str(s_r or "").strip() or "default"
    ul_str, ur_str = str(u_l), str(u_r)
    is_canon = (sl_val, ul_str) <= (sr_val, ur_str)
    return BenchmarkErrorPair(
        left_id=ul_str if is_canon else ur_str,
        right_id=ur_str if is_canon else ul_str,
        src_l=sl_val if is_canon else sr_val,
        src_r=sr_val if is_canon else sl_val,
        error_type="false_negative" if is_fn else "false_positive",
        match_weight=round(float(mw), 4),
        ground_truth=is_fn,
    )


def _format_holdout_error_pairs(err_rows: Sequence[Mapping[str, Any]], threshold_w: float) -> tuple[list[BenchmarkErrorPair], int]:
    ranked = sorted(err_rows, key=lambda r: abs(float(r.get("match_weight") or 0.0) - threshold_w))
    pairs = [
        _canon_error_pair(
            row.get("uid_l") if row.get("uid_l") is not None else row.get("unique_id_l", ""),
            row.get("uid_r") if row.get("uid_r") is not None else row.get("unique_id_r", ""),
            row.get("src_l") or row.get("source_dataset_l") or "",
            row.get("src_r") or row.get("source_dataset_r") or "",
            row.get("match_weight") or 0.0,
            is_fn=str(row.get("truth_status") or "").upper() == "FN",
        )
        for row in ranked[:100]
    ]
    return pairs, len(ranked)


def _extract_error_rows_from_scored(scored_rows: Sequence[Mapping[str, Any]], threshold_w: float) -> list[dict[str, Any]]:
    tw = float(threshold_w)
    out: list[dict[str, Any]] = []
    for r in scored_rows:
        cms = float(r.get("clerical_match_score") or 0.0)
        fb = bool(r.get("found_by_blocking_rules", True))
        mw = float(r.get("match_weight") or 0.0)
        if cms < 0.5 and fb and mw >= tw:
            out.append({**r, "match_weight": mw, "truth_status": "FP"})
        elif cms >= 0.5 and (not fb or mw < tw):
            out.append({**r, "match_weight": mw if fb else -999.0, "truth_status": "FN"})
    return out


def _expected_unsure_by_band(holdout_ctx: HoldoutEvalContext, single_src: str | None) -> dict[int, int]:
    out: dict[int, int] = {}
    for u_l, u_r, s_l, s_r in holdout_ctx.unsure_rows:
        b = _lookup_holdout_band(holdout_ctx.pair_band_ci, s_l, u_l, s_r, u_r, single_src)
        bk = b if b >= 0 else 0
        out[bk] = out.get(bk, 0) + 1
    return out


def _eval_from_scored_holdout_rows(
    con: Any,
    scored_rows: Sequence[Mapping[str, Any]],
    band_populations: Sequence[float],
    threshold_w: float,
    include_errors: bool,
    *,
    n_unsure: int = 0,
    expected_unsure_by_band: Mapping[int, int] | None = None,
    stratified_bands: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, float], list[BenchmarkErrorPair], int]:
    decided_rows = [r for r in scored_rows if r.get("clerical_match_score") is not None and float(r["clerical_match_score"]) >= 0.0]
    unsure_rows = [r for r in scored_rows if r.get("clerical_match_score") is None or float(r["clerical_match_score"]) < 0.0]
    if not decided_rows:
        return [], extract_truth_space_metrics_at_threshold([], threshold_weight=threshold_w), [], 0
    tbl_alias = f"_fuse_ho_sc_{uuid.uuid4().hex[:8]}"
    schema = pa.schema([("clerical_match_score", pa.float64()), ("found_by_blocking_rules", pa.bool_()), ("match_weight", pa.float64()), ("band_id", pa.int32())])
    con.register(tbl_alias, pa.Table.from_pylist([{k: r[k] for k in schema.names} for r in decided_rows], schema=schema))
    try:
        q_sc = escape_identifier(tbl_alias)
        recs = compute_horvitz_thompson_truth_space_from_scored(con, f"SELECT clerical_match_score, found_by_blocking_rules, match_weight, band_id FROM {q_sc}", band_populations)  # noqa: S608
        metrics = extract_truth_space_metrics_at_threshold(recs, threshold_weight=threshold_w)
        attach_holdout_intervals(metrics, decided_rows, unsure_rows, band_populations, threshold_w, has_recs=bool(recs), n_unsure=n_unsure, expected_unsure_by_band=expected_unsure_by_band, stratified_bands=stratified_bands)
    finally:
        with contextlib.suppress(Exception):
            con.unregister(tbl_alias)
    if not include_errors or not recs:
        return recs, metrics, [], 0
    err_pairs, err_total = _format_holdout_error_pairs(_extract_error_rows_from_scored(decided_rows, threshold_w), threshold_w)
    return recs, metrics, err_pairs, err_total


def is_holdout_band_error(exc: ValueError) -> bool:
    msg = str(exc)
    return "HOLDOUT_INVALID_BANDS" in msg or ("holdout" in msg.lower() and ("band_id" in msg or "non-positive population" in msg))


def raise_known_truth_error(exc: ValueError) -> None:
    msg = str(exc)
    if "TRUTH_CLUSTER_EXPLOSION" in msg:
        raise prob(status.HTTP_422_UNPROCESSABLE_CONTENT, "TRUTH_CLUSTER_EXPLOSION", msg, "Sanitize placeholder values or choose a higher-cardinality ground-truth entity column.") from exc
    if "BCUBED_INVALID_UIDS" in msg:
        raise prob(status.HTTP_422_UNPROCESSABLE_CONTENT, "BCUBED_INVALID_UIDS", msg, "Ensure unique_id values are non-null and unique across clustered and ground-truth tables.") from exc
    if is_holdout_band_error(exc):
        raise prob(
            status.HTTP_422_UNPROCESSABLE_CONTENT, "HOLDOUT_INVALID_BANDS", msg, "Re-sample the stratified holdout round so every decided pair carries its original sampling stratum (band_id) and positive stratum population (N_h)."
        ) from exc


def _rethrow_if_holdout_band_error(exc: Exception) -> None:
    if isinstance(exc, ValueError) and is_holdout_band_error(exc):
        raise exc


def _resolve_scored_holdout_bands(holdout_ctx: HoldoutEvalContext, single_src: str | None) -> tuple[list[int], bool]:
    all_pairs = [*holdout_ctx.rows, *((u_l, u_r, _UNSURE_SCORE_SENTINEL, s_l, s_r) for u_l, u_r, s_l, s_r in holdout_ctx.unsure_rows)]
    bands = [_lookup_holdout_band(holdout_ctx.pair_band_ci, r[3], r[0], r[4], r[1], single_src) for r in all_pairs]
    strict_bands = bool(holdout_ctx.band_populations) or any(b >= 0 for b in bands)
    if strict_bands and any(b < 0 for b in bands):
        raise ValueError("HOLDOUT_INVALID_BANDS: Holdout labels contain missing or negative band_id while band metadata is present; refusing to re-bin by current match_weight.")
    return bands, strict_bands


def _evaluate_holdout_via_scored(
    con: Any, store: ProjectStore, mv: ModelVersion | None, cfg: Mapping[str, Any], holdout_ctx: HoldoutEvalContext, single_src: str | None, threshold_w: float, include_errors: bool
) -> tuple[list[dict[str, Any]], dict[str, float], list[BenchmarkErrorPair], int]:
    bands, strict_bands = _resolve_scored_holdout_bands(holdout_ctx, single_src)
    mv_ver = mv.version if mv is not None else None
    scored_src = find_scored_source(store, mv_ver, fallback_any=mv_ver is None, include_pool=True)
    if scored_src is None:
        return [], extract_truth_space_metrics_at_threshold([], threshold_weight=threshold_w), [], 0
    all_pairs = [*holdout_ctx.rows, *((u_l, u_r, _UNSURE_SCORE_SENTINEL, s_l, s_r) for u_l, u_r, s_l, s_r in holdout_ctx.unsure_rows)]
    tbl_alias = f"_fuse_ho_fb_{uuid.uuid4().hex[:8]}"
    con.register(
        tbl_alias,
        pa.table(
            {
                "_lbl_id": list(range(len(all_pairs))),
                "uid_l": [r[0] for r in all_pairs],
                "uid_r": [r[1] for r in all_pairs],
                "clerical_match_score": [r[2] for r in all_pairs],
                "src_l": [r[3] for r in all_pairs],
                "src_r": [r[4] for r in all_pairs],
                "band_id": bands,
            }
        ),
    )
    try:
        base_sql = _build_scored_labels_join_sql(con, scored_src, escape_identifier(tbl_alias), preferred_uid_from_cfg(cfg), include_band=True, cutpoints=holdout_ctx.cutpoints, strict_bands=strict_bands)
        scored_rows = con.sql(base_sql).to_arrow_table().to_pylist()
    finally:
        with contextlib.suppress(Exception):
            con.unregister(tbl_alias)
    exp_uns = _expected_unsure_by_band(holdout_ctx, single_src)
    strat_bands = bool(holdout_ctx.band_populations) and bool(holdout_ctx.pair_band_ci)
    return _eval_from_scored_holdout_rows(con, scored_rows, holdout_ctx.band_populations, threshold_w, include_errors, n_unsure=holdout_ctx.n_unsure, expected_unsure_by_band=exp_uns, stratified_bands=strat_bands)


def _holdout_cache_key(store: ProjectStore, mv: ModelVersion | None, clean_settings: Mapping[str, Any], input_tables: Mapping[str, str], eff_lt: str, holdout_ctx: HoldoutEvalContext) -> tuple[Any, ...]:
    proj_tok = str(store.project_dir.resolve()) if not store.in_memory else f"mem:{id(store)}"
    settings_sig = json.dumps(clean_settings, sort_keys=True, default=str)
    return (
        get_cache_generation(),
        proj_tok,
        mv.version if mv else "",
        eff_lt,
        tuple(sorted(input_tables.items())),
        settings_sig,
        holdout_ctx.round_id or holdout_ctx.label_set_id,
        tuple(holdout_ctx.cutpoints),
        bool(holdout_ctx.band_populations),
        tuple(holdout_ctx.rows),
        tuple(holdout_ctx.unsure_rows),
        tuple(sorted(holdout_ctx.pair_band_ci.items())),
    )


def compute_holdout_evaluation(
    con: Any, store: ProjectStore, mv: ModelVersion | None, cfg: Mapping[str, Any], holdout_ctx: HoldoutEvalContext, *, threshold_w: float = 0.0, include_errors: bool = False
) -> tuple[list[dict[str, Any]], dict[str, float], list[BenchmarkErrorPair], int]:
    if not holdout_ctx.rows:
        return [], extract_truth_space_metrics_at_threshold([], threshold_weight=threshold_w), [], 0
    input_tables = resolve_input_tables(con, dict(cfg))
    single_src = canonical_source_name(next(iter(input_tables)), lower=True) if len(input_tables) == 1 else None
    exp_uns = _expected_unsure_by_band(holdout_ctx, single_src)
    strat_bands = bool(holdout_ctx.band_populations) and bool(holdout_ctx.pair_band_ci)
    clean_settings = {k: v for k, v in (mv.settings_json or {}).items() if not str(k).startswith("__fuse_")} if mv is not None else {}
    if clean_settings and input_tables:
        eff_lt = reconcile_link_type(clean_settings, cfg, len(input_tables))
        ckey = _holdout_cache_key(store, mv, clean_settings, input_tables, eff_lt, holdout_ctx)
        with _HOLDOUT_CACHE_LOCK:
            cached_rows = _HOLDOUT_SCORED_CACHE.get(ckey)
        if cached_rows is not None:
            return _eval_from_scored_holdout_rows(con, cached_rows, holdout_ctx.band_populations, threshold_w, include_errors, n_unsure=holdout_ctx.n_unsure, expected_unsure_by_band=exp_uns, stratified_bands=strat_bands)
        try:
            with _holdout_linker_and_labels(con, store, clean_settings, cfg, input_tables, holdout_ctx, single_src) as (linker, lbl_tbl):
                scored_rows = score_holdout_labels_with_linker(linker, lbl_tbl, cutpoints=holdout_ctx.cutpoints, require_bands=bool(holdout_ctx.band_populations))
            with _HOLDOUT_CACHE_LOCK:
                if len(_HOLDOUT_SCORED_CACHE) >= 16:
                    _HOLDOUT_SCORED_CACHE.pop(next(iter(_HOLDOUT_SCORED_CACHE)))
                _HOLDOUT_SCORED_CACHE[ckey] = scored_rows
            return _eval_from_scored_holdout_rows(con, scored_rows, holdout_ctx.band_populations, threshold_w, include_errors, n_unsure=holdout_ctx.n_unsure, expected_unsure_by_band=exp_uns, stratified_bands=strat_bands)
        except (KeyboardInterrupt, SystemExit, duckdb.InterruptException):
            raise
        except Exception as e:
            _rethrow_if_holdout_band_error(e)
            logger.warning("Unfloored Linker holdout evaluation failed; falling back to scored pairs.", exc_info=True)
    return _evaluate_holdout_via_scored(con, store, mv, cfg, holdout_ctx, single_src, threshold_w, include_errors)


def _effective_clerical_lsid(session: Any, mv: ModelVersion | None, label_set_id: str | None) -> str | None:
    if label_set_id is not None:
        return label_set_id
    if mv is not None and mv.label_set_id:
        return mv.label_set_id
    applied = session.scalar(select(ModelVersion).where(ModelVersion.applied.is_(True)))
    return applied.label_set_id if applied and applied.label_set_id else None


def truth_space_from_scored_rows(con: Any, scored_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if not scored_rows:
        return []
    tbl_alias = f"_fuse_cl_sc_{uuid.uuid4().hex[:8]}"
    schema = pa.schema([("clerical_match_score", pa.float64()), ("found_by_blocking_rules", pa.bool_()), ("match_weight", pa.float64())])
    con.register(tbl_alias, pa.Table.from_pylist([{k: r[k] for k in schema.names} for r in scored_rows], schema=schema))
    try:
        q_sc = escape_identifier(tbl_alias)
        return compute_splink_truth_space_from_scored(con, f"SELECT clerical_match_score, found_by_blocking_rules, match_weight FROM {q_sc}", total_labels=None, match_weight_round_to_nearest=None)  # noqa: S608
    finally:
        with contextlib.suppress(Exception):
            con.unregister(tbl_alias)


def _run_unfloored_clerical_linker(con: Any, store: ProjectStore, mv: ModelVersion | None, clean_settings: dict[str, Any], cfg: Mapping[str, Any], input_tables: dict[str, str], cler_ctx: HoldoutEvalContext) -> list[dict[str, Any]] | None:
    eff_lt = reconcile_link_type(clean_settings, cfg, len(input_tables))
    ckey = _holdout_cache_key(store, mv, clean_settings, input_tables, eff_lt, cler_ctx)
    with _HOLDOUT_CACHE_LOCK:
        cached = _HOLDOUT_SCORED_CACHE.get(ckey)
    if cached is not None:
        return cached
    single_src = canonical_source_name(next(iter(input_tables)), lower=True) if len(input_tables) == 1 else None
    try:
        with _holdout_linker_and_labels(con, store, clean_settings, cfg, input_tables, cler_ctx, single_src) as (linker, lbl_tbl):
            scored_rows = score_holdout_labels_with_linker(linker, lbl_tbl, cutpoints=[])
    except (KeyboardInterrupt, SystemExit, duckdb.InterruptException):
        raise
    except Exception:
        logger.debug("Unfloored Linker clerical evaluation failed; falling back to scored source.", exc_info=True)
        return None
    if not scored_rows:
        return None
    with _HOLDOUT_CACHE_LOCK:
        if len(_HOLDOUT_SCORED_CACHE) >= 16:
            _HOLDOUT_SCORED_CACHE.pop(next(iter(_HOLDOUT_SCORED_CACHE)))
        _HOLDOUT_SCORED_CACHE[ckey] = scored_rows
    return scored_rows


def score_clerical_labels_unfloored(con: Any, store: ProjectStore, session: Any, mv: ModelVersion | None, cfg: Mapping[str, Any], label_set_id: str | None, *, require_positive: bool = False) -> list[dict[str, Any]] | None:
    active_lsid = _effective_clerical_lsid(session, mv, label_set_id)
    lbl_rows = load_sqlite_label_rows(session, active_lsid)
    if not lbl_rows or (require_positive and not any(float(r[2]) > 0.0 for r in lbl_rows)):
        return []
    clean_settings = {k: v for k, v in (mv.settings_json or {}).items() if not str(k).startswith("__fuse_")} if mv is not None else {}
    if not clean_settings.get("comparisons"):
        return None
    input_tables = resolve_input_tables(con, dict(cfg))
    if not input_tables:
        return None
    rows = [(str(r[0]), str(r[1]), float(r[2]), str(r[3] or ""), str(r[4] or "")) for r in lbl_rows]
    cler_ctx = HoldoutEvalContext(round_id=None, label_set_id=f"clerical:{active_lsid or 'all'}", cutpoints=[], band_populations=[], pair_band_ci={}, rows=rows)
    return _run_unfloored_clerical_linker(con, store, mv, clean_settings, cfg, input_tables, cler_ctx)


def evaluate_clerical_kpis(
    con: Any, store: ProjectStore, session: Any, mv: ModelVersion | None, cfg: Mapping[str, Any], mv_version: str | None, label_set_id: str | None, threshold_w: float, full_scored_src: str | None
) -> dict[str, float] | None:
    if (unfl := score_clerical_labels_unfloored(con, store, session, mv, cfg, label_set_id, require_positive=True)) is not None:
        return extract_truth_space_metrics_at_threshold(truth_space_from_scored_rows(con, unfl), threshold_weight=threshold_w)
    lbl_src = full_scored_src or find_scored_source(store, mv_version, fallback_any=mv_version is None, include_pool=True)
    if not lbl_src:
        return None
    return compute_metrics_from_sqlite_labels(con, session, threshold_w, label_set_id=label_set_id, scored_src=lbl_src, preferred_uid=preferred_uid_from_cfg(cfg))


def cfg_truth_link_type(con: Any, cfg: Mapping[str, Any] | None, *, fallback_tables: int = 0) -> str | None:
    if not cfg or not cfg.get("link_mode"):
        return None
    n_tbls = len(resolve_input_tables(con, dict(cfg))) or len(cfg.get("sources") or ()) or fallback_tables or 2
    return resolve_link_type(dict(cfg), max(1, n_tbls))


def _scored_needs_source_join(con: Any, scored_table: str, truth_srcs: Sequence[str]) -> bool:
    q_sp = escape_identifier(scored_table)
    sl_c = "NULLIF(regexp_replace(LOWER(TRIM(CAST(source_dataset_l AS VARCHAR))), '^(norm_|src_)', ''), '')"
    sr_c = "NULLIF(regexp_replace(LOWER(TRIM(CAST(source_dataset_r AS VARCHAR))), '^(norm_|src_)', ''), '')"
    t_list = sorted({s for s in truth_srcs if s})
    if t_list:
        cond = (
            f"({sl_c} IS NOT NULL AND {sr_c} IS NOT NULL AND {sl_c} != {sr_c}) "
            f"OR ({sl_c} IS NOT NULL AND {sl_c} != 'default' AND NOT ({sl_c} IN (SELECT UNNEST(?::VARCHAR[])))) "
            f"OR ({sr_c} IS NOT NULL AND {sr_c} != 'default' AND NOT ({sr_c} IN (SELECT UNNEST(?::VARCHAR[]))))"
        )
        return con.execute(f"SELECT 1 FROM {q_sp} WHERE {cond} LIMIT 1", [t_list, t_list]).fetchone() is not None  # noqa: S608
    return con.execute(f"SELECT 1 FROM {q_sp} WHERE {sl_c} IS NOT NULL AND {sr_c} IS NOT NULL AND {sl_c} != {sr_c} LIMIT 1").fetchone() is not None  # noqa: S608


def _truth_table_src_info(con: Any, tbl: str, u_col: str, t_col: str, *, link_type: str | None = None, verify_fn: Callable[..., Any] = verify_truth_cluster_cardinality) -> tuple[str, str, str, list[str], bool]:
    verify_fn(con, tbl, truth_col=t_col, link_type=link_type)
    t_cols = {c.lower(): c for c in describe_cols(con, tbl)}
    src_lit = tbl.replace("'", "''")
    tbl_src_sql = f"regexp_replace(LOWER('{src_lit}'), '^(src_|norm_)', '')"
    if "source_dataset" not in t_cols:
        return tbl_src_sql, u_col, t_col, [canonical_source_name(tbl, lower=True)], False
    q_sd = escape_identifier(t_cols["source_dataset"])
    sd_clean = f"NULLIF(regexp_replace(LOWER(TRIM(CAST({q_sd} AS VARCHAR))), '^(src_|norm_)', ''), '')"
    src_expr = f"COALESCE({sd_clean}, {tbl_src_sql})"
    distinct_srcs = [str(r[0]) for r in con.execute(f"SELECT DISTINCT {src_expr} FROM {escape_identifier(tbl)}").fetchall() if r[0]]  # noqa: S608
    return src_expr, u_col, t_col, (distinct_srcs or [canonical_source_name(tbl, lower=True)]), len(distinct_srcs) > 1


def _is_dedupe_only_cfg(cfg: Mapping[str, Any] | None, cfg_srcs_len: int) -> bool:
    if not cfg:
        return False
    if normalize_link_mode(cfg.get("link_mode"), default="") in ("dedupe", "dedupe_only"):
        return True
    return cfg_srcs_len > 1 and resolve_link_type(dict(cfg), cfg_srcs_len) == "dedupe_only"


def _build_benchmark_errors_sql(con: Any, tbl_list: list[tuple[str, str, str]], scored_table: str, cfg: Mapping[str, Any] | None, *, verify_fn: Callable[..., Any] = verify_truth_cluster_cardinality) -> str:
    sp_col_list = describe_cols(con, scored_table)
    has_sources = {"source_dataset_l", "source_dataset_r"} <= {c.lower() for c in sp_col_list}
    cfg_srcs = [s for s in ((cfg or {}).get("sources") or ()) if isinstance(s, Mapping)] if cfg else []
    eff_lt = cfg_truth_link_type(con, cfg, fallback_tables=len(tbl_list))
    infos = [_truth_table_src_info(con, tbl, u_col, t_col, link_type=eff_lt, verify_fn=verify_fn) for tbl, u_col, t_col in tbl_list]
    truth_srcs = [s for _, _, _, srcs, _ in infos for s in srcs]
    is_multi = len(tbl_list) > 1 or len(cfg_srcs) > 1 or any(ms for *_, ms in infos)
    scope_dedupe = is_multi and _is_dedupe_only_cfg(cfg, len(cfg_srcs))
    use_src_join = has_sources and (is_multi or _scored_needs_source_join(con, scored_table, truth_srcs))
    u_set = {u for _, u, _ in tbl_list}
    pref_uid = next(iter(u_set)) if len(u_set) == 1 else None
    q_uid_l = f"s.{escape_identifier(resolve_pair_id_col(sp_col_list, 'l', preferred_uid=pref_uid, default='unique_id_l') or 'unique_id_l')}"
    q_uid_r = f"s.{escape_identifier(resolve_pair_id_col(sp_col_list, 'r', preferred_uid=pref_uid, default='unique_id_r') or 'unique_id_r')}"
    union_parts: list[str] = []
    for (tbl, _, _), (src_expr, u_col, t_col, _, _) in zip(tbl_list, infos, strict=True):
        clean_c = clean_truth_expr(escape_identifier(t_col))
        cid_sql = f"CASE WHEN ({clean_c}) IS NULL THEN NULL ELSE ({src_expr}) || '::' || ({clean_c}) END" if scope_dedupe else clean_c
        union_parts.append(f"SELECT {src_expr} AS src_key, CAST({escape_identifier(u_col)} AS VARCHAR) AS uid, {cid_sql} AS raw_cid FROM {escape_identifier(tbl)} WHERE {escape_identifier(u_col)} IS NOT NULL")  # noqa: S608
    part_cols = "src_key, uid" if use_src_join else "uid"
    join_l = f"CAST({q_uid_l} AS VARCHAR) = tl.uid AND regexp_replace(LOWER(CAST(s.source_dataset_l AS VARCHAR)), '^(src_|norm_)', '') = tl.src_key" if use_src_join else f"CAST({q_uid_l} AS VARCHAR) = tl.uid"
    join_r = f"CAST({q_uid_r} AS VARCHAR) = tr.uid AND regexp_replace(LOWER(CAST(s.source_dataset_r AS VARCHAR)), '^(src_|norm_)', '') = tr.src_key" if use_src_join else f"CAST({q_uid_r} AS VARCHAR) = tr.uid"
    not_self = "NOT (tl.src_key = tr.src_key AND tl.uid = tr.uid)" if use_src_join else "tl.uid != tr.uid"
    src_cols = "CAST(s.source_dataset_l AS VARCHAR), CAST(s.source_dataset_r AS VARCHAR)" if has_sources else "'', ''"
    return (
        f"WITH raw_truth AS ({' UNION ALL '.join(union_parts)}), "  # noqa: S608
        f"dedup_truth AS (SELECT src_key, uid, raw_cid FROM raw_truth QUALIFY ROW_NUMBER() OVER (PARTITION BY {part_cols} ORDER BY raw_cid) = 1), "
        f"truth_nodes AS (SELECT src_key, uid, COALESCE(raw_cid, '__singleton_truth__' || src_key || ':' || uid) AS truth_cid FROM dedup_truth) "
        f"SELECT CAST({q_uid_l} AS VARCHAR), CAST({q_uid_r} AS VARCHAR), COALESCE(s.match_weight, 0.0)::DOUBLE, (tl.truth_cid = tr.truth_cid) AS is_tm, {src_cols}, COUNT(*) OVER () "
        f"FROM {escape_identifier(scored_table)} s INNER JOIN truth_nodes tl ON {join_l} INNER JOIN truth_nodes tr ON {join_r} "
        f"WHERE {not_self} AND ((s.match_weight >= ? AND tl.truth_cid != tr.truth_cid) OR (s.match_weight < ? AND tl.truth_cid = tr.truth_cid)) "
        f"ORDER BY ABS(COALESCE(s.match_weight, 0.0) - ?) ASC LIMIT 100"
    )


def query_benchmark_errors(
    con: Any,
    truth_tables: Sequence[tuple[str, str, str]] | None = None,
    threshold_w: float = 0.0,
    *,
    scored_table: str = "scored_pairs",
    cfg: Mapping[str, Any] | None = None,
    verify_fn: Callable[..., Any] = verify_truth_cluster_cardinality,
) -> tuple[list[BenchmarkErrorPair], int]:
    if not truth_tables:
        return [], 0
    sql = _build_benchmark_errors_sql(con, list(truth_tables), scored_table, cfg, verify_fn=verify_fn)
    rows = con.execute(sql, [threshold_w, threshold_w, threshold_w]).fetchall()
    error_pairs = [_canon_error_pair(u_l, u_r, s_l, s_r, mw, is_fn=bool(is_tm)) for u_l, u_r, mw, is_tm, s_l, s_r, _ in rows]
    return error_pairs, (int(rows[0][6]) if rows else 0)


def _holdout_errors(
    con: Any, store: ProjectStore, mv: ModelVersion | None, cfg: Mapping[str, Any], holdout_ctx: HoldoutEvalContext | None, threshold_w: float, *, precomputed_ho_errors: tuple[list[BenchmarkErrorPair], int] | None = None
) -> tuple[list[BenchmarkErrorPair], int]:
    if holdout_ctx is None or not holdout_ctx.rows:
        return [], 0
    if precomputed_ho_errors is not None:
        return precomputed_ho_errors
    _, _, err_pairs, err_total = compute_holdout_evaluation(con, store, mv, cfg, holdout_ctx, threshold_w=threshold_w, include_errors=True)
    return err_pairs, err_total


def _scored_rows_from_sql_source(con: Any, session: Any, scored_src: str | None, mv_lsid: str | None, cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    if not scored_src:
        return []
    with sqlite_labels_predictions_sql(con, session, scored_src, label_set_id=mv_lsid, preferred_uid=preferred_uid_from_cfg(cfg), include_ids=True) as sql:
        return con.sql(sql).to_arrow_table().to_pylist() if sql else []


def _query_clerical_label_errors(con: Any, store: ProjectStore, session: Any, mv: ModelVersion | None, mv_ver: str | None, threshold_w: float, cfg: Mapping[str, Any]) -> tuple[list[BenchmarkErrorPair], int]:
    mv_lsid = mv.label_set_id if mv else None
    scored_rows = score_clerical_labels_unfloored(con, store, session, mv, cfg, mv_lsid)
    if scored_rows is None:
        scored_src = find_scored_source(store, mv_ver, fallback_any=mv_ver is None, include_pool=False) or find_scored_source(store, mv_ver, fallback_any=mv_ver is None, include_pool=True)
        scored_rows = _scored_rows_from_sql_source(con, session, scored_src, mv_lsid, cfg)
    err_rows = _extract_error_rows_from_scored(scored_rows, threshold_w)
    return _format_holdout_error_pairs(err_rows, threshold_w) if err_rows else ([], 0)


def collect_dashboard_errors(
    con: Any,
    store: ProjectStore,
    session: Any,
    mv: ModelVersion | None,
    mv_ver: str | None,
    threshold_w: float,
    mode: str,
    holdout_ctx: HoldoutEvalContext | None,
    *,
    cfg: Mapping[str, Any] | None = None,
    precomputed_ho_errors: tuple[list[BenchmarkErrorPair], int] | None = None,
    verify_fn: Callable[..., Any] = verify_truth_cluster_cardinality,
) -> tuple[list[BenchmarkErrorPair], int]:
    eff_cfg = cfg if cfg is not None else store.read_config()
    if mode == "holdout":
        return _holdout_errors(con, store, mv, eff_cfg, holdout_ctx, threshold_w, precomputed_ho_errors=precomputed_ho_errors)
    if mode != "training":
        with mount_scored_table(con, store, mv_ver) as (scored_tbl, _):
            if scored_tbl and (truth_tables := resolve_all_truth_tables(con, store, cfg=eff_cfg)):
                return query_benchmark_errors(con, truth_tables=truth_tables, threshold_w=threshold_w, scored_table=scored_tbl, cfg=eff_cfg, verify_fn=verify_fn)
    if mode == "auto" and holdout_ctx is not None and holdout_ctx.rows:
        return _holdout_errors(con, store, mv, eff_cfg, holdout_ctx, threshold_w, precomputed_ho_errors=precomputed_ho_errors)
    return _query_clerical_label_errors(con, store, session, mv, mv_ver, threshold_w, eff_cfg)
