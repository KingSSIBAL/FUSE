"""Dashboard router: KPIs, diagnostic curves, cluster metrics, errors, and model comparisons."""

from __future__ import annotations

import contextlib
import html
import json
import logging
import math
import re
import tempfile
import threading
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import case, func, select, text

from fused_engine.api.deps import find_scored_source, get_current_store, get_model_version, lookup_model_version, mount_scored_table, preferred_uid_from_cfg, prob, reconcile_link_type, verify_token, write_safe_text_export
from fused_engine.cache import get_cache_generation
from fused_engine.cluster.runner import (
    _model_version_variants,
    clean_truth_expr,
    compute_bcubed_metrics,
    compute_pairwise_truth_metrics,
    compute_pairwise_truth_space,
    resolve_all_truth_tables,
    resolve_truth_table_and_col,
    summarize_cluster_sizes,
    verify_truth_cluster_cardinality,
)
from fused_engine.errors import FuseProblemError
from fused_engine.schemas import BenchmarkErrorPair, BenchmarkErrorsResponse, CurvePoint, DashboardCurvesResponse, ModelComparisonResponse
from fused_engine.schemas.review_outputs import (
    ClusterDensitySummary,
    ClusterMetricsDetailResponse,
    ConfidenceInterval95,
    DashboardKpisResponse,
    EvaluationLineageSummary,
    EvaluationReportResponse,
    EvaluationSourceKind,
    HoldoutMetricsSummary,
    ReviewRoundHistoryItem,
)
from fused_engine.splink_layer import _compat as _sc
from fused_engine.splink_layer.predict import create_splink_linker
from fused_engine.splink_layer.slt_scoring import drop_temp_views, prepare_widened_multisource_views
from fused_engine.splink_layer.tf import materialize_tf_tables
from fused_engine.splink_layer.training import compute_horvitz_thompson_truth_space_from_scored, compute_splink_truth_space_from_scored, cutpoint_band_case_sql, extract_truth_space_metrics_at_threshold, score_holdout_labels_with_linker
from fused_engine.sqlutil import (
    SAFE_IDENTIFIER_REGEX,
    build_uk_rap_provenance,
    canonical_source_name,
    count_table_rows,
    describe_cols,
    escape_identifier,
    normalize_link_mode,
    project_select_sql,
    resolve_active_clusters_table,
    resolve_input_tables,
    resolve_link_type,
    resolve_pair_id_col,
    resolve_unique_id_col,
    table_exists,
)
from fused_engine.storage.database import with_db_retry
from fused_engine.storage.models import Label, LabelSet, Meta, ModelVersion, ReviewRound, canonical_model_version_id
from fused_engine.storage.store import ProjectStore
from fused_engine.training import compute_model_parameter_diffs

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from splink import Linker

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/dashboard", tags=["Dashboard"], dependencies=[Depends(verify_token)])
_INT_TYPES = frozenset({"TINYINT", "SMALLINT", "INTEGER", "INT", "INT1", "INT2", "INT4", "INT8", "BIGINT", "HUGEINT", "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT", "UHUGEINT", "INT128", "UINT128"})


def _safe_float(val: Any, min_val: float = 0.0, max_val: float = 1.0, default: float = 0.0) -> float:
    try:
        if val is None:
            return default
        v = float(val)
        return default if (math.isnan(v) or math.isinf(v)) else max(min_val, min(max_val, v))
    except (ValueError, TypeError, ZeroDivisionError):
        return default


def fbeta(p: float, r: float, beta: float) -> float:
    b2 = beta * beta
    denom = b2 * p + r
    return round((1.0 + b2) * p * r / denom, 6) if denom > 0.0 else 0.0


def _strip_src_prefix_ci(raw: Any) -> str:
    return re.sub(r"^(?:norm_|src_)+", "", str(raw or "").strip().lower())


def _cfg_single_dedupe_source(sess: Any) -> tuple[bool, str | None]:
    with contextlib.suppress(Exception):
        meta = sess.get(Meta, 1)
        cfg = meta.draft_config_json if meta is not None else None
        if isinstance(cfg, Mapping):
            srcs = [s for s in (cfg.get("sources") or ()) if isinstance(s, Mapping)]
            if srcs:
                is_ded = resolve_link_type(dict(cfg), len(srcs)) == "dedupe_only"
                return True, (_strip_src_prefix_ci(srcs[0].get("name")) or None) if is_ded else None
    return False, None


def _infer_single_label_source(sess: Any, raw_rows: Sequence[Any]) -> str | None:
    has_cfg, cfg_src = _cfg_single_dedupe_source(sess)
    if has_cfg:
        return cfg_src
    named = {c for r in raw_rows for s in (r[3], r[4]) if (c := _strip_src_prefix_ci(s)) not in ("", "default")}
    return next(iter(named)) if len(named) == 1 else None


def _canon_label_pair(uid_l: Any, uid_r: Any, src_l: Any, src_r: Any, single_src: str | None) -> tuple[str, str, str, str]:
    fb = single_src if single_src else "default"
    sl_raw = _strip_src_prefix_ci(src_l)
    sr_raw = _strip_src_prefix_ci(src_r)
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


def _count_non_holdout_labels(session: Any) -> int:
    return len(load_sqlite_label_rows(session, None))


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


def _normalize_row_count_map(raw: Any) -> dict[str, int]:
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, int] = {}
    for k, v in raw.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            continue
        ck = canonical_source_name(str(k)).lower()
        if ck:
            out[ck] = int(v)
    return out


def _fallback_cfg_row_counts(cfg: Mapping[str, Any], store: ProjectStore | None) -> dict[str, int]:
    counts: dict[str, int] = {}
    for s in cfg.get("sources") or ():
        if not isinstance(s, Mapping) or not s.get("name"):
            continue
        raw_name = str(s["name"])
        ck = canonical_source_name(raw_name).lower()
        rc = s.get("row_count")
        if isinstance(rc, (int, float)) and not isinstance(rc, bool):
            counts[ck] = int(rc)
        elif store is not None:
            for cand in (f"norm_{ck}", f"src_{ck}", raw_name, ck):
                if (cached := store.get_table_count(cand)) is not None and int(cached) >= 0:
                    counts[ck] = int(cached)
                    break
    return counts


def compute_source_row_counts(con: Any, cfg: Mapping[str, Any], store: ProjectStore | None = None) -> dict[str, int]:
    counts: dict[str, int] = {}
    if con is not None:
        with contextlib.suppress(Exception):
            for src_name, tbl_name in resolve_input_tables(con, dict(cfg)).items():
                ck = canonical_source_name(src_name).lower()
                if ck:
                    with contextlib.suppress(Exception):
                        counts[ck] = int(count_table_rows(con, tbl_name, store))
    return counts or _fallback_cfg_row_counts(cfg, store)


def _store_source_row_counts(store: ProjectStore) -> dict[str, int]:
    cfg = store.read_config()
    with contextlib.suppress(Exception), contextlib.closing(store.get_duckdb_cursor()) as con:
        return compute_source_row_counts(con, cfg, store)
    return _fallback_cfg_row_counts(cfg, store)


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
    ho_lsids = list(session.scalars(select(LabelSet.id).where(LabelSet.kind == "holdout").order_by(LabelSet.created_at.desc())).all())
    ho_set = set(ho_lsids)
    candidates: list[tuple[str, ReviewRound | None]] = []
    for rr in session.scalars(select(ReviewRound).where(ReviewRound.status != "aborted").order_by(ReviewRound.started_at.desc())).all():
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
        f"WITH expanded AS ("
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
            f"{cte}SELECT {id_cols}CAST(l.clerical_match_score AS DOUBLE) AS clerical_match_score, "
            f"COALESCE(BOOL_OR(m.match_weight IS NOT NULL), FALSE) AS found_by_blocking_rules, {mw_expr} AS match_weight "
            f"FROM {q_tbl} l LEFT JOIN matched m ON l._lbl_id = m._lbl_id GROUP BY l._lbl_id, l.clerical_match_score{grp_ids}"
        )
    band_col = _holdout_band_col_sql(mw_expr, cutpoints, strict_bands)
    return (
        f"{cte}SELECT l.uid_l, l.uid_r, l.src_l, l.src_r, CAST(l.clerical_match_score AS DOUBLE) AS clerical_match_score, "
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


def _resolve_version_clusters_table(con: Any, mv_version: str | None) -> str | None:
    if not mv_version:
        return resolve_active_clusters_table(con)
    for ver in _model_version_variants(mv_version):
        cand = f"clusters_{ver}"
        if SAFE_IDENTIFIER_REGEX.match(cand) and table_exists(con, cand):
            return cand
    return None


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
        return con.execute(f"SELECT 1 FROM {q_sp} WHERE {cond} LIMIT 1", [t_list, t_list]).fetchone() is not None
    return con.execute(f"SELECT 1 FROM {q_sp} WHERE {sl_c} IS NOT NULL AND {sr_c} IS NOT NULL AND {sl_c} != {sr_c} LIMIT 1").fetchone() is not None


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


def _cfg_truth_link_type(con: Any, cfg: Mapping[str, Any] | None, *, fallback_tables: int = 0) -> str | None:
    if not cfg or not cfg.get("link_mode"):
        return None
    n_tbls = len(resolve_input_tables(con, dict(cfg))) or len(cfg.get("sources") or ()) or fallback_tables or 2
    return resolve_link_type(dict(cfg), max(1, n_tbls))


def _truth_table_src_info(con: Any, tbl: str, u_col: str, t_col: str, *, link_type: str | None = None) -> tuple[str, str, str, list[str], bool]:
    verify_truth_cluster_cardinality(con, tbl, truth_col=t_col, link_type=link_type)
    t_cols = {c.lower(): c for c in describe_cols(con, tbl)}
    src_lit = tbl.replace("'", "''")
    tbl_src_sql = f"regexp_replace(LOWER('{src_lit}'), '^(src_|norm_)', '')"
    if "source_dataset" not in t_cols:
        return tbl_src_sql, u_col, t_col, [canonical_source_name(tbl.lower())], False
    q_sd = escape_identifier(t_cols["source_dataset"])
    sd_clean = f"NULLIF(regexp_replace(LOWER(TRIM(CAST({q_sd} AS VARCHAR))), '^(src_|norm_)', ''), '')"
    src_expr = f"COALESCE({sd_clean}, {tbl_src_sql})"
    distinct_srcs = [str(r[0]) for r in con.execute(f"SELECT DISTINCT {src_expr} FROM {escape_identifier(tbl)}").fetchall() if r[0]]
    return src_expr, u_col, t_col, (distinct_srcs or [canonical_source_name(tbl.lower())]), len(distinct_srcs) > 1


def _is_dedupe_only_cfg(cfg: Mapping[str, Any] | None, cfg_srcs_len: int) -> bool:
    if not cfg:
        return False
    if normalize_link_mode(cfg.get("link_mode"), default="") in ("dedupe", "dedupe_only"):
        return True
    return cfg_srcs_len > 1 and resolve_link_type(dict(cfg), cfg_srcs_len) == "dedupe_only"


def _build_benchmark_errors_sql(con: Any, tbl_list: list[tuple[str, str, str]], scored_table: str, cfg: Mapping[str, Any] | None) -> str:
    sp_col_list = describe_cols(con, scored_table)
    has_sources = {"source_dataset_l", "source_dataset_r"} <= {c.lower() for c in sp_col_list}
    cfg_srcs = [s for s in ((cfg or {}).get("sources") or ()) if isinstance(s, Mapping)] if cfg else []
    eff_lt = _cfg_truth_link_type(con, cfg, fallback_tables=len(tbl_list))
    infos = [_truth_table_src_info(con, tbl, u_col, t_col, link_type=eff_lt) for tbl, u_col, t_col in tbl_list]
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
        union_parts.append(f"SELECT {src_expr} AS src_key, CAST({escape_identifier(u_col)} AS VARCHAR) AS uid, {cid_sql} AS raw_cid FROM {escape_identifier(tbl)} WHERE {escape_identifier(u_col)} IS NOT NULL")
    part_cols = "src_key, uid" if use_src_join else "uid"
    join_l = f"CAST({q_uid_l} AS VARCHAR) = tl.uid AND regexp_replace(LOWER(CAST(s.source_dataset_l AS VARCHAR)), '^(src_|norm_)', '') = tl.src_key" if use_src_join else f"CAST({q_uid_l} AS VARCHAR) = tl.uid"
    join_r = f"CAST({q_uid_r} AS VARCHAR) = tr.uid AND regexp_replace(LOWER(CAST(s.source_dataset_r AS VARCHAR)), '^(src_|norm_)', '') = tr.src_key" if use_src_join else f"CAST({q_uid_r} AS VARCHAR) = tr.uid"
    not_self = "NOT (tl.src_key = tr.src_key AND tl.uid = tr.uid)" if use_src_join else "tl.uid != tr.uid"
    src_cols = "CAST(s.source_dataset_l AS VARCHAR), CAST(s.source_dataset_r AS VARCHAR)" if has_sources else "'', ''"
    return (
        f"WITH raw_truth AS ({' UNION ALL '.join(union_parts)}), "
        f"dedup_truth AS (SELECT src_key, uid, raw_cid FROM raw_truth QUALIFY ROW_NUMBER() OVER (PARTITION BY {part_cols} ORDER BY raw_cid) = 1), "
        f"truth_nodes AS (SELECT src_key, uid, COALESCE(raw_cid, '__singleton_truth__' || src_key || ':' || uid) AS truth_cid FROM dedup_truth) "
        f"SELECT CAST({q_uid_l} AS VARCHAR), CAST({q_uid_r} AS VARCHAR), COALESCE(s.match_weight, 0.0)::DOUBLE, (tl.truth_cid = tr.truth_cid) AS is_tm, {src_cols}, COUNT(*) OVER () "
        f"FROM {escape_identifier(scored_table)} s INNER JOIN truth_nodes tl ON {join_l} INNER JOIN truth_nodes tr ON {join_r} "
        f"WHERE {not_self} AND ((s.match_weight >= ? AND tl.truth_cid != tr.truth_cid) OR (s.match_weight < ? AND tl.truth_cid = tr.truth_cid)) "
        f"ORDER BY ABS(COALESCE(s.match_weight, 0.0) - ?) ASC LIMIT 100"
    )


def query_benchmark_errors(con: Any, truth_tables: Sequence[tuple[str, str, str]] | None = None, threshold_w: float = 0.0, *, scored_table: str = "scored_pairs", cfg: Mapping[str, Any] | None = None) -> tuple[list[BenchmarkErrorPair], int]:
    if not truth_tables:
        return [], 0
    sql = _build_benchmark_errors_sql(con, list(truth_tables), scored_table, cfg)
    rows = con.execute(sql, [threshold_w, threshold_w, threshold_w]).fetchall()
    error_pairs = [_canon_error_pair(u_l, u_r, s_l, s_r, mw, is_fn=bool(is_tm)) for u_l, u_r, mw, is_tm, s_l, s_r, _ in rows]
    return error_pairs, (int(rows[0][6]) if rows else 0)


def _collect_cluster_kpis(con: Any, input_tables: dict[str, str], mv_version: str | None = None, mv_snap: ClusterModelSnapshot | None = None) -> tuple[int, int, float, dict[str, int]]:
    total_records, clusters_count, dup_rate, dist = 0, 0, 0.0, dict[str, int]()
    if clusters_tbl := _resolve_version_clusters_table(con, mv_version):
        cached = _read_valid_cached_cluster_metrics(con, clusters_tbl, mv_snap)
        if cached is not None:
            hist = {str(k): int(v) for k, v in cached["size_histogram"].items()}
            total_records = sum(int(k) * v for k, v in hist.items() if k.isdigit())
            clusters_count = int(cached["total_clusters"])
        else:
            sz = summarize_cluster_sizes(con, clusters_tbl)
            hist = dict(sz["size_histogram"])
            total_records, clusters_count = int(sz["total_records"]), int(sz["total_clusters"])
        if total_records > 0:
            dup_rate = max(0.0, float(total_records - clusters_count) / float(total_records))
        dist = dict(list(hist.items())[:10])
    if total_records == 0:
        for tbl in input_tables.values():
            with contextlib.suppress(Exception):
                r_cnt = con.execute(f"SELECT count(*) FROM {escape_identifier(tbl)}").fetchone()
                total_records += int(r_cnt[0]) if r_cnt and r_cnt[0] is not None else 0
    return total_records, clusters_count, dup_rate, dist


def _resolve_single_holdout_src(con: Any, cfg: Mapping[str, Any]) -> str | None:
    input_tables = resolve_input_tables(con, dict(cfg))
    if len(input_tables) == 1:
        return canonical_source_name(next(iter(input_tables)).lower())
    srcs = [s for s in (cfg.get("sources") or ()) if isinstance(s, Mapping) and s.get("name")]
    return canonical_source_name(str(srcs[0]["name"]).lower()) if len(srcs) == 1 else None


def _store_single_holdout_src(store: ProjectStore) -> str | None:
    with contextlib.suppress(Exception), contextlib.closing(store.get_duckdb_cursor()) as con:
        return _resolve_single_holdout_src(con, store.read_config())
    return None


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


_HOLDOUT_CACHE_LOCK = threading.Lock()
_HOLDOUT_SCORED_CACHE: dict[tuple[Any, ...], list[dict[str, Any]]] = {}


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


def _build_source_alias_map(target_tables: Mapping[str, str]) -> dict[str, str]:
    alias_map: dict[str, str] = {}
    for alias, tbl in target_tables.items():
        ca = canonical_source_name(alias.lower())
        ct = canonical_source_name(tbl.lower())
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


_UNSURE_SCORE_SENTINEL = -1.0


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
        con.execute(f"CREATE OR REPLACE TEMP VIEW {escape_identifier(vn)} AS {sel} WHERE CAST({q_uid} AS VARCHAR) IN (SELECT uid FROM {q_ep})")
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


def _tally_ht_band_confusion(scored_rows: Sequence[Mapping[str, Any]], threshold_w: float) -> dict[int, list[int]]:
    counts: dict[int, list[int]] = {}
    for r in scored_rows:
        sc, mw = r.get("clerical_match_score"), r.get("match_weight")
        if sc is None or mw is None or float(sc) < 0.0:
            continue
        cell = counts.setdefault(int(r.get("band_id", 0)), [0, 0, 0, 0])
        cell[0] += 1
        y_pos = float(sc) >= 0.5
        p_pos = bool(r.get("found_by_blocking_rules", True)) and float(mw) >= threshold_w
        if y_pos and p_pos:
            cell[1] += 1
        elif p_pos:
            cell[2] += 1
        elif y_pos:
            cell[3] += 1
    return counts


def _tally_ht_band_outcomes(scored_rows: Sequence[Mapping[str, Any]], threshold_w: float) -> dict[int, list[int]]:
    return {b: [c[0], c[1], c[2] + c[3]] for b, c in _tally_ht_band_confusion(scored_rows, threshold_w).items()}


def _has_valid_ht_strata(pops: Mapping[int, float], counts: Mapping[int, list[int]]) -> bool:
    if not pops or not counts or not any(v > 0.0 for v in pops.values()) or any(pops.get(b, 0.0) <= 0.0 for b in counts):
        return False
    return not any(n_pop > 0.0 and (counts.get(b, [0])[0] == 0 or (n_pop > counts[b][0] and counts[b][0] < 2)) for b, n_pop in pops.items())


def _ht_weighted_totals(pops: Mapping[int, float], counts: Mapping[int, list[int]]) -> tuple[float, float, bool]:
    tp_hat = 0.0
    err_hat = 0.0
    incomplete = False
    for b, (n_h, a_h, m_h) in counts.items():
        n_pop = pops.get(b, 0.0)
        if n_pop > n_h:
            incomplete = True
        w = max(n_pop, float(n_h)) / n_h
        tp_hat += w * a_h
        err_hat += w * m_h
    return tp_hat, err_hat, incomplete


def _ht_confusion_totals(pops: Mapping[int, float], counts: Mapping[int, list[int]]) -> tuple[float, float, float, bool]:
    tp_hat, fp_hat, fn_hat, incomplete = 0.0, 0.0, 0.0, False
    for b, (n_h, tp_h, fp_h, fn_h) in counts.items():
        n_pop = pops.get(b, 0.0)
        if n_pop > n_h:
            incomplete = True
        w = max(n_pop, float(n_h)) / n_h
        tp_hat += w * tp_h
        fp_hat += w * fp_h
        fn_hat += w * fn_h
    return tp_hat, fp_hat, fn_hat, incomplete


def _ht_two_group_variance(pops: Mapping[int, float], counts_2g: Mapping[int, tuple[int, int, int]], g1: float, g2: float) -> float:
    var = 0.0
    for b, (n_h, c1, c2) in counts_2g.items():
        n_pop = max(pops[b], float(n_h))
        if n_pop > n_h:
            mean_z = (c1 * g1 + c2 * g2) / n_h
            c0 = n_h - c1 - c2
            s2_z = (c1 * (g1 - mean_z) ** 2 + c2 * (g2 - mean_z) ** 2 + c0 * (mean_z * mean_z)) / (n_h - 1)
            var += (n_pop * n_pop) * (1.0 - (n_h / n_pop)) * (s2_z / n_h)
    return var


def ht_linearized_f1_variance(pops: Mapping[int, float], counts: Mapping[int, Sequence[int]], tp_hat: float, err_hat: float, denom: float) -> float:
    denom_sq = denom * denom
    return _ht_two_group_variance(pops, {b: (c[0], c[1], c[2]) for b, c in counts.items()}, (2.0 * err_hat) / denom_sq, (-2.0 * tp_hat) / denom_sq)


def ht_linearized_precision_variance(pops: Mapping[int, float], counts: Mapping[int, Sequence[int]], tp_hat: float, fp_hat: float) -> float:
    """Woodruff linearized stratified SRS variance for Precision over (n_h, tp_h, fp_h[, fn_h]) stratum tallies."""
    denom = tp_hat + fp_hat
    if denom <= 0.0:
        return 0.0
    denom_sq = denom * denom
    return _ht_two_group_variance(pops, {b: (c[0], c[1], c[2]) for b, c in counts.items()}, fp_hat / denom_sq, -tp_hat / denom_sq)


def ht_linearized_recall_variance(pops: Mapping[int, float], counts: Mapping[int, Sequence[int]], tp_hat: float, fn_hat: float) -> float:
    """Woodruff linearized stratified SRS variance for Recall over (n_h, tp_h, fp_h, fn_h) stratum tallies."""
    denom = tp_hat + fn_hat
    if denom <= 0.0:
        return 0.0
    denom_sq = denom * denom
    return _ht_two_group_variance(pops, {b: (c[0], c[1], c[3]) for b, c in counts.items()}, fn_hat / denom_sq, -tp_hat / denom_sq)


_Z_975 = 1.959963984540054


def _betacf(x: float, a: float, b: float) -> float:
    """Lentz continued fraction for regularized incomplete beta I_x(a, b)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - (qab * x / qap)
    d = 1e-30 if abs(d) < 1e-30 else d
    d = 1.0 / d
    h = d
    for m in range(1, 200):
        m2 = 2 * m
        aa = (m * (b - m) * x) / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        c = 1e-30 if abs(c) < 1e-30 else c
        d = 1.0 / (1e-30 if abs(d) < 1e-30 else d)
        h *= d * c
        aa = -((a + m) * (qab + m) * x) / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        c = 1e-30 if abs(c) < 1e-30 else c
        d = 1.0 / (1e-30 if abs(d) < 1e-30 else d)
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-12:
            break
    return h


def _betainc(x: float, a: float, b: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(x, a, b) / a
    return 1.0 - bt * _betacf(1.0 - x, b, a) / b


def _beta_ppf(q: float, a: float, b: float) -> float:
    if q <= 0.0:
        return 0.0
    if q >= 1.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(52):
        mid = 0.5 * (lo + hi)
        if _betainc(mid, a, b) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _student_t_975(df: int) -> float:
    if df <= 0:
        return _Z_975
    x = _beta_ppf(0.05, 0.5 * df, 0.5)
    return _Z_975 if x <= 0.0 else math.sqrt(df * ((1.0 / x) - 1.0))


def _korn_graubard_ci95(est: float, var_val: float, n_tot: int, n_strata: int) -> tuple[float, float] | None:
    """Kish-FPC Korn-Graubard (1998) exact Beta CI for stratified survey proportions/ratios."""
    if var_val <= 0.0 or n_tot <= 0:
        return None
    p = max(0.0, min(1.0, est))
    if p <= 0.0 or p >= 1.0:
        return None
    n_eff = min(float(n_tot), (p * (1.0 - p)) / var_val)
    df = max(1, n_tot - n_strata)
    t_crit = _student_t_975(df)
    n_adj = max(1.0, n_eff * ((_Z_975 / t_crit) ** 2))
    x_eff = p * n_adj
    lo = _beta_ppf(0.025, x_eff, n_adj - x_eff + 1.0)
    hi = _beta_ppf(0.975, x_eff + 1.0, n_adj - x_eff)
    return max(0.0, min(1.0, lo)), max(0.0, min(1.0, hi))


def _wendell_schmee_zero_hit_upper_95(n_pop: float, n_h: int) -> float:
    """Exact Wendell-Schmee (1996) finite-population hypergeometric 95% upper bound on unseen errors."""
    if n_h <= 0 or n_pop <= n_h:
        return 0.0
    n_int = round(n_pop)
    if abs(n_pop - n_int) > 1e-6 or n_int <= n_h:
        return (n_pop - n_h) * (-math.expm1(math.log(0.05) / n_h))
    log_alpha = math.log(0.05)
    log_denom = math.lgamma(n_int + 1) - math.lgamma(n_int - n_h + 1)
    lo, hi = 0, n_int - n_h
    while lo < hi:
        mid = (lo + hi + 1) // 2
        log_p0 = (math.lgamma(n_int - mid + 1) - math.lgamma(n_int - mid - n_h + 1)) - log_denom
        if log_p0 >= log_alpha:
            lo = mid
        else:
            hi = mid - 1
    return float(lo)


def _ht_zero_hit_fn_upper_95(pops: Mapping[int, float], counts: Mapping[int, list[int]]) -> float:
    total = 0.0
    for b, (n_h, a_h, m_h) in counts.items():
        n_pop = pops.get(b, 0.0)
        if n_pop > n_h and a_h == 0 and m_h == 0 and n_h > 0:
            total += _wendell_schmee_zero_hit_upper_95(n_pop, n_h)
    return total


def _combine_kg_and_ws_bounds(est: float, tp_hat: float, denom: float, kg_bounds: tuple[float, float] | None, e_zero: float, has_inc_err: bool, *, is_f1: bool) -> tuple[float | None, tuple[float, float, float] | None]:
    if e_zero <= 0.0:
        if kg_bounds is None:
            return None, None
        lo, hi = round(kg_bounds[0], 4), round(kg_bounds[1], 4)
        hw = round(max(0.0, hi - lo) / 2.0, 4)
        return hw, (lo, hi, hw)
    if tp_hat <= 0.0:
        return None, None
    ws_lo = ((2.0 * tp_hat) / (denom + e_zero)) if is_f1 else (tp_hat / (denom + e_zero))
    if kg_bounds is not None and ws_lo >= kg_bounds[0]:
        lo, hi = round(kg_bounds[0], 4), round(kg_bounds[1], 4)
        hw = round(max(0.0, hi - lo) / 2.0, 4)
        return hw, (lo, hi, hw)
    lo = round(max(0.0, ws_lo), 4)
    hi = round(min(1.0, kg_bounds[1]), 4) if kg_bounds is not None else (1.0 if has_inc_err else round(min(1.0, est), 4))
    return None, (lo, hi, round(max(0.0, hi - lo) / 2.0, 4))


def compute_ht_f1_ci95_bounds(scored_rows: Sequence[Mapping[str, Any]], band_populations: Sequence[float], threshold_w: float) -> tuple[float | None, tuple[float, float, float] | None]:
    pops = {i: float(v) for i, v in enumerate(band_populations)}
    counts = _tally_ht_band_outcomes(scored_rows, threshold_w)
    if not _has_valid_ht_strata(pops, counts):
        return None, None
    tp_hat, err_hat, incomplete = _ht_weighted_totals(pops, counts)
    denom = 2.0 * tp_hat + err_hat
    if denom <= 0.0:
        return (None, None) if incomplete else (0.0, (0.0, 0.0, 0.0))
    f1_hat = (2.0 * tp_hat) / denom
    if not incomplete:
        v = round(max(0.0, min(1.0, f1_hat)), 4)
        return 0.0, (v, v, 0.0)
    n_tot = sum(c[0] for c in counts.values())
    var_f1 = ht_linearized_f1_variance(pops, counts, tp_hat, err_hat, denom) if (tp_hat > 0.0 and err_hat > 0.0) else 0.0
    kg_bounds = _korn_graubard_ci95(f1_hat, var_f1, n_tot, len(counts))
    e_zero = _ht_zero_hit_fn_upper_95(pops, counts)
    has_inc_err = any(pops.get(b, 0.0) > n_h and m_h > 0 for b, (n_h, _, m_h) in counts.items())
    return _combine_kg_and_ws_bounds(f1_hat, tp_hat, denom, kg_bounds, e_zero, has_inc_err, is_f1=True)


def compute_ht_f1_ci95(scored_rows: Sequence[Mapping[str, Any]], band_populations: Sequence[float], threshold_w: float) -> float | None:
    return compute_ht_f1_ci95_bounds(scored_rows, band_populations, threshold_w)[0]


def _ratio_kg_ci95(est: float, denom: float, incomplete: bool, var_val: float, n_tot: int, n_strata: int) -> tuple[float, float, float] | None:
    if denom <= 0.0:
        return None if incomplete else (0.0, 0.0, 0.0)
    if not incomplete:
        v = round(max(0.0, min(1.0, est)), 4)
        return (v, v, 0.0)
    kg_bounds = _korn_graubard_ci95(est, var_val, n_tot, n_strata)
    if kg_bounds is None:
        return None
    lo, hi = round(kg_bounds[0], 4), round(kg_bounds[1], 4)
    return (lo, hi, round(max(0.0, hi - lo) / 2.0, 4))


def _compute_recall_ci95(pops: Mapping[int, float], counts: Mapping[int, list[int]], tp_hat: float, fn_hat: float, incomplete: bool) -> tuple[float, float, float] | None:
    denom_r = tp_hat + fn_hat
    if denom_r <= 0.0:
        return None if incomplete else (0.0, 0.0, 0.0)
    r_hat = tp_hat / denom_r
    if not incomplete:
        v = round(max(0.0, min(1.0, r_hat)), 4)
        return (v, v, 0.0)
    n_tot = sum(c[0] for c in counts.values())
    var_r = ht_linearized_recall_variance(pops, counts, tp_hat, fn_hat) if (tp_hat > 0.0 and fn_hat > 0.0) else 0.0
    kg_bounds = _korn_graubard_ci95(r_hat, var_r, n_tot, len(counts))
    e_zero = _ht_zero_hit_fn_upper_95(pops, {b: [c[0], c[1], c[3]] for b, c in counts.items() if (c[0] - c[1] - c[2] - c[3]) > 0})
    has_inc_fn = any(pops.get(b, 0.0) > c[0] and c[3] > 0 for b, c in counts.items())
    return _combine_kg_and_ws_bounds(r_hat, tp_hat, denom_r, kg_bounds, e_zero, has_inc_fn, is_f1=False)[1]


def compute_ht_precision_recall_ci95(scored_rows: Sequence[Mapping[str, Any]], band_populations: Sequence[float], threshold_w: float) -> tuple[tuple[float, float, float] | None, tuple[float, float, float] | None]:
    pops = {i: float(v) for i, v in enumerate(band_populations)}
    counts = _tally_ht_band_confusion(scored_rows, threshold_w)
    if not _has_valid_ht_strata(pops, counts):
        return None, None
    tp_hat, fp_hat, fn_hat, incomplete = _ht_confusion_totals(pops, counts)
    denom_p = tp_hat + fp_hat
    p_hat = tp_hat / denom_p if denom_p > 0.0 else 0.0
    n_tot = sum(c[0] for c in counts.values())
    var_p = ht_linearized_precision_variance(pops, counts, tp_hat, fp_hat) if (incomplete and tp_hat > 0.0 and fp_hat > 0.0) else 0.0
    prec_ci = _ratio_kg_ci95(p_hat, denom_p, incomplete, var_p, n_tot, len(counts))
    rec_ci = _compute_recall_ci95(pops, counts, tp_hat, fn_hat, incomplete)
    return prec_ci, rec_ci


def _tally_unsure_by_band(unsure_rows: Sequence[Mapping[str, Any]], threshold_w: float, missing_unsure_by_band: Mapping[int, int] | None = None) -> dict[int, list[int]]:
    uns: dict[int, list[int]] = {}
    for r in unsure_rows:
        cell = uns.setdefault(int(r.get("band_id", 0)), [0, 0])
        mw = r.get("match_weight")
        if mw is not None and bool(r.get("found_by_blocking_rules", True)) and float(mw) >= threshold_w:
            cell[0] += 1
        else:
            cell[1] += 1
    for b, cnt in (missing_unsure_by_band or {}).items():
        if cnt > 0:
            uns.setdefault(int(b), [0, 0])[1] += int(cnt)
    return uns


def _has_valid_manski_strata(pops: Mapping[int, float], dec_counts: Mapping[int, list[int]], uns_counts: Mapping[int, list[int]]) -> bool:
    all_bands = set(dec_counts) | set(uns_counts)
    if any(pops.get(b, 0.0) <= 0.0 for b in all_bands):
        return False
    return not any(n_pop > 0.0 and (dec_counts.get(b, [0])[0] + sum(uns_counts.get(b, [0, 0]))) == 0 for b, n_pop in pops.items())


def _manski_weighted_totals(pops: Mapping[int, float], is_strat: bool, dec_counts: Mapping[int, list[int]], uns_counts: Mapping[int, list[int]]) -> tuple[float, float, float, float]:
    tp_d, err_d, w_u1, w_u0 = 0.0, 0.0, 0.0, 0.0
    for b in set(dec_counts) | set(uns_counts):
        n_dec, tp_h, fp_h, fn_h = dec_counts.get(b, [0, 0, 0, 0])
        u1_h, u0_h = uns_counts.get(b, [0, 0])
        n_tot = n_dec + u1_h + u0_h
        if n_tot <= 0:
            continue
        w = (max(pops[b], float(n_tot)) / float(n_tot)) if is_strat else 1.0
        tp_d += w * tp_h
        err_d += w * (fp_h + fn_h)
        w_u1 += w * u1_h
        w_u0 += w * u0_h
    return tp_d, err_d, w_u1, w_u0


def compute_ht_manski_f1_bounds(
    decided_rows: Sequence[Mapping[str, Any]], unsure_rows: Sequence[Mapping[str, Any]], band_populations: Sequence[float], threshold_w: float, *, missing_unsure_by_band: Mapping[int, int] | None = None
) -> tuple[float | None, float | None]:
    uns_counts = _tally_unsure_by_band(unsure_rows, threshold_w, missing_unsure_by_band)
    if sum(u1 + u0 for u1, u0 in uns_counts.values()) <= 0:
        return None, None
    dec_counts = _tally_ht_band_confusion(decided_rows, threshold_w)
    pops = {i: float(v) for i, v in enumerate(band_populations)}
    is_strat = any(v > 0.0 for v in pops.values())
    if is_strat and not _has_valid_manski_strata(pops, dec_counts, uns_counts):
        return None, None
    tp_d, err_d, w_u1, w_u0 = _manski_weighted_totals(pops, is_strat, dec_counts, uns_counts)
    denom_lo = 2.0 * tp_d + err_d + w_u1 + w_u0
    f1_lo = max(0.0, min(1.0, (2.0 * tp_d) / denom_lo)) if denom_lo > 0.0 else 0.0
    tp_hi = tp_d + w_u1
    denom_hi = 2.0 * tp_hi + err_d
    f1_hi = max(0.0, min(1.0, (2.0 * tp_hi) / denom_hi)) if denom_hi > 0.0 else 0.0
    return f1_lo, f1_hi


def _expected_unsure_by_band(holdout_ctx: HoldoutEvalContext, single_src: str | None) -> dict[int, int]:
    out: dict[int, int] = {}
    for u_l, u_r, s_l, s_r in holdout_ctx.unsure_rows:
        b = _lookup_holdout_band(holdout_ctx.pair_band_ci, s_l, u_l, s_r, u_r, single_src)
        bk = b if b >= 0 else 0
        out[bk] = out.get(bk, 0) + 1
    return out


def _missing_unsure_counts(expected: Mapping[int, int] | None, scored_unsure: Sequence[Mapping[str, Any]], *, stratified_bands: bool = True) -> dict[int, int]:
    if not expected:
        return {}
    if not stratified_bands:
        rem = sum(expected.values()) - len(scored_unsure)
        return {0: rem} if rem > 0 else {}
    seen: dict[int, int] = {}
    for r in scored_unsure:
        bk = int(r.get("band_id", 0))
        seen[bk] = seen.get(bk, 0) + 1
    return {b: cnt - seen.get(b, 0) for b, cnt in expected.items() if cnt > seen.get(b, 0)}


def _attach_holdout_intervals(
    metrics: dict[str, float],
    decided_rows: Sequence[Mapping[str, Any]],
    unsure_rows: Sequence[Mapping[str, Any]],
    band_populations: Sequence[float],
    threshold_w: float,
    *,
    has_recs: bool,
    n_unsure: int,
    expected_unsure_by_band: Mapping[int, int] | None,
    stratified_bands: bool = True,
) -> None:
    if has_recs:
        ci95, ci_bounds = compute_ht_f1_ci95_bounds(decided_rows, band_populations, threshold_w)
        if ci95 is not None:
            metrics["f1_ci95"] = ci95
        if ci_bounds is not None:
            metrics["ci_95_lower"], metrics["ci_95_upper"], metrics["ci_95_half_width"] = ci_bounds
        p_ci, r_ci = compute_ht_precision_recall_ci95(decided_rows, band_populations, threshold_w)
        if p_ci is not None:
            metrics["precision_ci_95_lower"], metrics["precision_ci_95_upper"], metrics["precision_ci_95_half_width"] = p_ci
        if r_ci is not None:
            metrics["recall_ci_95_lower"], metrics["recall_ci_95_upper"], metrics["recall_ci_95_half_width"] = r_ci
    if n_unsure > 0:
        missing = _missing_unsure_counts(expected_unsure_by_band, unsure_rows, stratified_bands=stratified_bands)
        m_lo, m_hi = compute_ht_manski_f1_bounds(decided_rows, unsure_rows, band_populations, threshold_w, missing_unsure_by_band=missing)
        if m_lo is not None and m_hi is not None:
            metrics["f1_manski_lower"], metrics["f1_manski_upper"] = m_lo, m_hi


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
        recs = compute_horvitz_thompson_truth_space_from_scored(con, f"SELECT clerical_match_score, found_by_blocking_rules, match_weight, band_id FROM {q_sc}", band_populations)
        metrics = extract_truth_space_metrics_at_threshold(recs, threshold_weight=threshold_w)
        _attach_holdout_intervals(metrics, decided_rows, unsure_rows, band_populations, threshold_w, has_recs=bool(recs), n_unsure=n_unsure, expected_unsure_by_band=expected_unsure_by_band, stratified_bands=stratified_bands)
    finally:
        with contextlib.suppress(Exception):
            con.unregister(tbl_alias)
    if not include_errors or not recs:
        return recs, metrics, [], 0
    err_pairs, err_total = _format_holdout_error_pairs(_extract_error_rows_from_scored(decided_rows, threshold_w), threshold_w)
    return recs, metrics, err_pairs, err_total


def _is_holdout_band_error(exc: ValueError) -> bool:
    msg = str(exc)
    return "HOLDOUT_INVALID_BANDS" in msg or ("holdout" in msg.lower() and ("band_id" in msg or "non-positive population" in msg))


def _rethrow_if_holdout_band_error(exc: Exception) -> None:
    if isinstance(exc, ValueError) and _is_holdout_band_error(exc):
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
    single_src = canonical_source_name(next(iter(input_tables)).lower()) if len(input_tables) == 1 else None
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


def _apply_ground_truth_kpis(con: Any, cfg: dict[str, Any], metrics: dict[str, Any], truth_tbl: str, truth_col: str, clusters_tbl: str | None, scored_tbl: str | None, threshold_w: float, has_saved_tw: bool) -> dict[str, Any]:
    verify_truth_cluster_cardinality(con, truth_tbl, truth_col=truth_col, link_type=_cfg_truth_link_type(con, cfg))
    if clusters_tbl:
        metrics.update(compute_bcubed_metrics(con=con, clustered_table=clusters_tbl, truth_table=truth_tbl, truth_col=truth_col, cfg=cfg))
    if scored_tbl:
        metrics.update(compute_pairwise_truth_metrics(con=con, scored_table=scored_tbl, truth_table=truth_tbl, truth_col=truth_col, threshold_weight=threshold_w if has_saved_tw else None, cfg=cfg))
    return metrics


def _effective_clerical_lsid(session: Any, mv: ModelVersion | None, label_set_id: str | None) -> str | None:
    if label_set_id is not None:
        return label_set_id
    if mv is not None and mv.label_set_id:
        return mv.label_set_id
    applied = session.scalar(select(ModelVersion).where(ModelVersion.applied.is_(True)))
    return applied.label_set_id if applied and applied.label_set_id else None


def _truth_space_from_scored_rows(con: Any, scored_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if not scored_rows:
        return []
    tbl_alias = f"_fuse_cl_sc_{uuid.uuid4().hex[:8]}"
    schema = pa.schema([("clerical_match_score", pa.float64()), ("found_by_blocking_rules", pa.bool_()), ("match_weight", pa.float64())])
    con.register(tbl_alias, pa.Table.from_pylist([{k: r[k] for k in schema.names} for r in scored_rows], schema=schema))
    try:
        q_sc = escape_identifier(tbl_alias)
        return compute_splink_truth_space_from_scored(con, f"SELECT clerical_match_score, found_by_blocking_rules, match_weight FROM {q_sc}", total_labels=None, match_weight_round_to_nearest=None)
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
    single_src = canonical_source_name(next(iter(input_tables)).lower()) if len(input_tables) == 1 else None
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


def _score_clerical_labels_unfloored(con: Any, store: ProjectStore, session: Any, mv: ModelVersion | None, cfg: Mapping[str, Any], label_set_id: str | None, *, require_positive: bool = False) -> list[dict[str, Any]] | None:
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


def _evaluate_clerical_kpis(
    con: Any, store: ProjectStore, session: Any, mv: ModelVersion | None, cfg: Mapping[str, Any], mv_version: str | None, label_set_id: str | None, threshold_w: float, full_scored_src: str | None
) -> dict[str, float] | None:
    if (unfl := _score_clerical_labels_unfloored(con, store, session, mv, cfg, label_set_id, require_positive=True)) is not None:
        return extract_truth_space_metrics_at_threshold(_truth_space_from_scored_rows(con, unfl), threshold_weight=threshold_w)
    lbl_src = full_scored_src or find_scored_source(store, mv_version, fallback_any=mv_version is None, include_pool=True)
    if not lbl_src:
        return None
    return compute_metrics_from_sqlite_labels(con, session, threshold_w, label_set_id=label_set_id, scored_src=lbl_src, preferred_uid=preferred_uid_from_cfg(cfg))


def _should_clear_training_metrics(mode: str, truth_info: Any, cfg: Mapping[str, Any]) -> bool:
    if mode == "training" or truth_info is not None:
        return True
    return any(isinstance(s, dict) and s.get("truth_col") == "__none__" for s in cfg.get("sources", []))


def _enrich_truth_or_label_kpis(
    con: Any,
    store: ProjectStore,
    session: Any,
    cfg: dict[str, Any],
    mv: ModelVersion | None,
    metrics: dict[str, Any],
    label_count: int,
    threshold_w: float,
    has_saved_tw: bool,
    mv_version: str | None = None,
    label_set_id: str | None = None,
    *,
    mode: str = "auto",
    holdout_ctx: HoldoutEvalContext | None = None,
) -> tuple[dict[str, Any], str | None, int, EvaluationSourceKind]:
    truth_info = resolve_truth_table_and_col(con, store, cfg=cfg)
    truth_col_name = truth_info[2] if truth_info is not None else None
    if mode == "holdout":
        if holdout_ctx is None or not holdout_ctx.rows:
            return {}, truth_col_name, 0, "none"
        _, ho_metrics, _, _ = compute_holdout_evaluation(con, store, mv, cfg, holdout_ctx, threshold_w=threshold_w)
        return ho_metrics, truth_col_name, len(holdout_ctx.rows), "holdout"
    clusters_tbl = _resolve_version_clusters_table(con, mv_version)
    with mount_scored_table(con, store, mv_version) as (scored_tbl, scored_src):
        if mode != "training" and truth_info is not None and (clusters_tbl or scored_tbl):
            return _apply_ground_truth_kpis(con, cfg, metrics, truth_info[0], truth_info[2], clusters_tbl, scored_tbl, threshold_w, has_saved_tw), truth_info[2], label_count, "ground_truth"
        if mode == "auto" and holdout_ctx is not None and holdout_ctx.rows:
            _, ho_metrics, _, _ = compute_holdout_evaluation(con, store, mv, cfg, holdout_ctx, threshold_w=threshold_w)
            return ho_metrics, None, len(holdout_ctx.rows), "holdout"
        if _should_clear_training_metrics(mode, truth_info, cfg):
            metrics = {}
        if label_count > 0 and (cler_metrics := _evaluate_clerical_kpis(con, store, session, mv, cfg, mv_version, label_set_id, threshold_w, scored_src)) is not None:
            metrics.update(cler_metrics)
            return metrics, None, label_count, "clerical_labels"
    return metrics, None, label_count, ("model_metrics" if metrics else "none")


def _compute_kish_effective_n(holdout_ctx: HoldoutEvalContext | None, single_src: str | None = None) -> float | None:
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
    return round((sum_w * sum_w) / sum_w2, 2) if sum_w2 > 0.0 else float(len(holdout_ctx.rows))


def _build_ci95_from_prefix(metrics: Mapping[str, Any] | None, prefix: str) -> ConfidenceInterval95 | None:
    if metrics is None:
        return None
    lo_raw, hi_raw = metrics.get(f"{prefix}_lower"), metrics.get(f"{prefix}_upper")
    if isinstance(lo_raw, (int, float)) and isinstance(hi_raw, (int, float)) and math.isfinite(float(lo_raw)) and math.isfinite(float(hi_raw)):
        lo = round(_safe_float(lo_raw), 4)
        hi = round(max(lo, _safe_float(hi_raw)), 4)
        hw_raw = metrics.get(f"{prefix}_half_width")
        hw = round(_safe_float(hw_raw), 4) if isinstance(hw_raw, (int, float)) and math.isfinite(float(hw_raw)) else round((hi - lo) / 2.0, 4)
        return ConfidenceInterval95(lower=lo, upper=hi, half_width=hw)
    return None


def _build_ci95(f1_val: float, f1_ci: float | None, metrics: Mapping[str, Any] | None = None) -> ConfidenceInterval95 | None:
    if (ci := _build_ci95_from_prefix(metrics, "ci_95")) is not None:
        return ci
    if f1_ci is None:
        return None
    return ConfidenceInterval95(lower=round(max(0.0, f1_val - f1_ci), 4), upper=round(min(1.0, f1_val + f1_ci), 4), half_width=round(f1_ci, 4))


def _extract_holdout_bounds_and_cis(metrics: Mapping[str, Any], is_holdout: bool, n_unsure: int) -> tuple[float | None, float | None, ConfidenceInterval95 | None, ConfidenceInterval95 | None]:
    if not is_holdout:
        return None, None, None, None
    m_lo = _finite_metric(metrics.get("f1_manski_lower")) if n_unsure > 0 else None
    m_hi = _finite_metric(metrics.get("f1_manski_upper")) if n_unsure > 0 else None
    if m_lo is None or m_hi is None:
        m_lo, m_hi = None, None
    return m_lo, m_hi, _build_ci95_from_prefix(metrics, "precision_ci_95"), _build_ci95_from_prefix(metrics, "recall_ci_95")


_UNSUPERVISED_KINDS = frozenset({"em", "u", "prior"})
_COMPARE_METRIC_KEYS: tuple[str, ...] = ("f1", "precision", "recall", "f0_5", "f2", "b3_f1", "pr_auc", "mcc")


def _finite_metric(raw: Any, *, min_val: float = 0.0, max_val: float = 1.0) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    val = float(raw)
    return max(min_val, min(max_val, val)) if math.isfinite(val) else None


def _present_metric_values(m: Mapping[str, Any]) -> list[float]:
    out: list[float] = []
    for k in _COMPARE_METRIC_KEYS:
        val = _finite_metric(m.get(k), min_val=-1.0 if k == "mcc" else 0.0)
        if val is not None:
            out.append(val)
    return out


def _is_uncalibrated_unsupervised(mv: ModelVersion) -> bool:
    if str(mv.kind or "").strip().lower() not in _UNSUPERVISED_KINDS:
        return False
    if mv.label_set_id or int(mv.label_count or 0) > 0:
        return False
    m = mv.metrics_json or {}
    if "optimal_threshold_weight" in m or "curves" in m or _finite_metric(m.get("baseline_f1")) is not None:
        return False
    vals = _present_metric_values(m)
    return not vals or all(v == 0.0 for v in vals)


def _evaluated_metric(mv: ModelVersion | None, key: str) -> float | None:
    if mv is None or _is_uncalibrated_unsupervised(mv):
        return None
    m = mv.metrics_json or {}
    return _finite_metric(m.get(key), min_val=-1.0 if key == "mcc" else 0.0)


def _model_version_lookup(session: Any) -> dict[str, ModelVersion]:
    out: dict[str, ModelVersion] = {}
    for m in session.scalars(select(ModelVersion)).all():
        for v in _model_version_variants(str(m.version)):
            out.setdefault(v, m)
    return out


def _round_f1_and_delta(in_mv: ModelVersion | None, out_mv: ModelVersion | None, has_out_ver: bool) -> tuple[float | None, float | None]:
    in_f1 = _evaluated_metric(in_mv, "f1")
    if not has_out_ver:
        return in_f1, None
    out_f1 = _evaluated_metric(out_mv, "f1")
    if out_f1 is None:
        return None, None
    base_f1 = _finite_metric((out_mv.metrics_json or {}).get("baseline_f1")) if out_mv is not None else None
    ref_f1 = base_f1 if base_f1 is not None else in_f1
    return out_f1, (round(out_f1 - ref_f1, 4) if ref_f1 is not None else None)


def _build_round_history(session: Any) -> list[ReviewRoundHistoryItem]:
    rounds = list(session.scalars(select(ReviewRound).order_by(ReviewRound.started_at.asc())).all())
    if not rounds:
        return []
    ls_kinds = {str(s.id): str(s.kind) for s in session.scalars(select(LabelSet)).all()}
    lbl_counts = {str(rid): int(cnt) for rid, cnt in session.execute(select(Label.round_id, func.count(Label.id)).where(Label.round_id.is_not(None), Label.clerical_match_score.is_not(None)).group_by(Label.round_id)).all() if rid}
    mv_map = _model_version_lookup(session)
    items: list[ReviewRoundHistoryItem] = []
    for idx, rr in enumerate(rounds, start=1):
        kind = ls_kinds.get(rr.label_set_id)
        is_ho = kind == "holdout" or bool(isinstance(rr.metrics_delta_json, Mapping) and rr.metrics_delta_json.get("kind") == "holdout_4band")
        out_ver = str(rr.model_out_version) if rr.model_out_version else None
        out_f1, delta_f1 = _round_f1_and_delta(mv_map.get(str(rr.model_in_version)), mv_map.get(out_ver) if out_ver else None, out_ver is not None)
        items.append(
            ReviewRoundHistoryItem(
                round_id=str(rr.id),
                round_number=idx,
                label_set_id=str(rr.label_set_id),
                label_set_kind=kind or ("holdout" if is_ho else None),
                is_holdout=is_ho,
                status=str(rr.status or "in_progress"),
                model_in_version=str(rr.model_in_version),
                model_out_version=out_ver,
                labeled_count=lbl_counts.get(str(rr.id), 0),
                pool_pair_flips=rr.pool_pair_flips,
                pool_flip_rate=rr.pool_flip_rate,
                f1=out_f1,
                delta_f1=delta_f1,
                started_at=rr.started_at.isoformat(),
                finished_at=rr.finished_at.isoformat() if rr.finished_at else None,
            )
        )
    return items


def _resolve_opt_threshold(metrics: Mapping[str, Any], threshold_w: float, has_saved_tw: bool) -> tuple[float | None, float | None]:
    raw_opt = metrics.get("optimal_threshold_weight")
    opt_tw = float(raw_opt) if isinstance(raw_opt, (int, float)) and math.isfinite(float(raw_opt)) else (threshold_w if has_saved_tw else None)
    if opt_tw is None:
        return None, None
    prob_val = 1.0 / (1.0 + math.pow(2.0, -max(-60.0, min(60.0, opt_tw))))
    return round(opt_tw, 4), round(_safe_float(prob_val), 6)


def _raise_known_truth_error(exc: ValueError) -> None:
    msg = str(exc)
    if "TRUTH_CLUSTER_EXPLOSION" in msg:
        raise prob(status.HTTP_422_UNPROCESSABLE_CONTENT, "TRUTH_CLUSTER_EXPLOSION", msg, "Sanitize placeholder values or choose a higher-cardinality ground-truth entity column.") from exc
    if "BCUBED_INVALID_UIDS" in msg:
        raise prob(status.HTTP_422_UNPROCESSABLE_CONTENT, "BCUBED_INVALID_UIDS", msg, "Ensure unique_id values are non-null and unique across clustered and ground-truth tables.") from exc
    if _is_holdout_band_error(exc):
        raise prob(
            status.HTTP_422_UNPROCESSABLE_CONTENT, "HOLDOUT_INVALID_BANDS", msg, "Re-sample the stratified holdout round so every decided pair carries its original sampling stratum (band_id) and positive stratum population (N_h)."
        ) from exc


def _query_kpis_duckdb(
    store: ProjectStore, session: Any, mv: ModelVersion | None, metrics: dict[str, Any], label_count: int, threshold_w: float, has_saved_tw: bool, mode: str, holdout_ctx: HoldoutEvalContext | None
) -> tuple[dict[str, Any], int, int, float, dict[str, int], str | None, str | None, list[str], int, EvaluationSourceKind]:
    mv_ver = mv.version if mv else None
    mv_lsid = mv.label_set_id if mv else None
    total_records, clusters_count, dup_rate = 0, 0, 0.0
    clusters_distribution: dict[str, int] = {}
    active_truth_col: str | None = None
    first_src_name: str | None = None
    first_src_cols: list[str] = []
    eval_source: EvaluationSourceKind = "model_metrics" if metrics else "none"
    try:
        with contextlib.closing(store.get_duckdb_cursor()) as con:
            cfg = store.read_config()
            input_tables = resolve_input_tables(con, cfg)
            if input_tables:
                first_src_name, first_tbl = next(iter(input_tables.items()))
                first_src_cols = [c for c in describe_cols(con, first_tbl) if c != "__row"]
            total_records, clusters_count, dup_rate, clusters_distribution = _collect_cluster_kpis(con, input_tables, mv_ver, snapshot_model_for_cluster_cache(mv))
            metrics, active_truth_col, label_count, eval_source = _enrich_truth_or_label_kpis(con, store, session, cfg, mv, metrics, label_count, threshold_w, has_saved_tw, mv_ver, mv_lsid, mode=mode, holdout_ctx=holdout_ctx)
    except (FuseProblemError, HTTPException):
        raise
    except ValueError as e:
        _raise_known_truth_error(e)
        logger.debug("Failed computing cluster/ground-truth metrics for dashboard: %s", e)
    except Exception as e:
        logger.debug("Failed computing cluster/ground-truth metrics for dashboard: %s", e)
    return metrics, total_records, clusters_count, dup_rate, clusters_distribution, active_truth_col, first_src_name, first_src_cols, label_count, eval_source


def _holdout_meta_for_kpis(mode: str, eval_source: EvaluationSourceKind, holdout_ctx: HoldoutEvalContext | None) -> tuple[float | None, int, bool, str | None]:
    if holdout_ctx is None or (eval_source != "holdout" and mode != "holdout"):
        return None, 0, False, None
    return holdout_ctx.response_rate, holdout_ctx.n_unsure, holdout_ctx.stale, holdout_ctx.stale_reason


@router.get("/kpis", response_model=DashboardKpisResponse)
def get_dashboard_kpis(
    model_version: Annotated[str | None, Query()] = None, store: ProjectStore = Depends(get_current_store), *, evaluation_mode: Annotated[EvalModeParam | None, Query()] = None, holdout_round_id: Annotated[str | None, Query()] = None
) -> DashboardKpisResponse:
    mode, rid = normalize_eval_mode(evaluation_mode, holdout_round_id)
    with store.get_sqlite_session() as session:
        mv = get_model_version(session, model_version)
        cur_rc = _store_source_row_counts(store) if mode in ("holdout", "auto") else None
        mv_bhash = mv.blocking_hash if mv else None
        holdout_ctx = resolve_holdout_evaluation_context(session, holdout_round_id=rid, mv_blocking_hash=mv_bhash, cur_row_counts=cur_rc, skip_stale=(mode == "auto")) if mode in ("holdout", "auto") else None
        base_metrics: dict[str, Any] = dict(mv.metrics_json) if mv and mv.metrics_json else {}
        has_saved_tw = bool(mv and mv.threshold_weight is not None)
        threshold_w = float(mv.threshold_weight) if has_saved_tw and mv else 0.0
        metrics, total_records, clusters_count, dup_rate, clusters_distribution, active_truth_col, first_src_name, first_src_cols, label_count, eval_source = _query_kpis_duckdb(
            store, session, mv, base_metrics, _count_non_holdout_labels(session), threshold_w, has_saved_tw, mode, holdout_ctx
        )
        prec = _safe_float(metrics.get("precision", 0.0))
        rec = _safe_float(metrics.get("recall", 0.0))
        f1_val = _safe_float(metrics.get("f1", 0.0))
        raw_ci = metrics.get("f1_ci95")
        f1_ci = _safe_float(raw_ci) if isinstance(raw_ci, (int, float)) and math.isfinite(float(raw_ci)) else None
        eff_n = _compute_kish_effective_n(holdout_ctx, _store_single_holdout_src(store)) if eval_source == "holdout" else (float(label_count) if label_count > 0 else None)
        ls_obj = session.get(LabelSet, mv.label_set_id) if (mv and mv.label_set_id) else None
        ls_kind = "holdout" if eval_source == "holdout" else (str(ls_obj.kind) if ls_obj is not None else None)
        opt_tw, opt_prob = _resolve_opt_threshold(metrics, threshold_w, has_saved_tw)
        resp_rate, n_unsure, ho_stale, ho_stale_reason = _holdout_meta_for_kpis(mode, eval_source, holdout_ctx)
        m_lo, m_hi, prec_ci, rec_ci = _extract_holdout_bounds_and_cis(metrics, eval_source == "holdout", n_unsure)
        return DashboardKpisResponse(
            precision=prec,
            recall=rec,
            f1=f1_val,
            f1_ci95=f1_ci,
            f0_5=_safe_float(metrics.get("f0_5", 0.0)) or _safe_float(fbeta(prec, rec, 0.5)),
            f2=_safe_float(metrics.get("f2", 0.0)) or _safe_float(fbeta(prec, rec, 2.0)),
            mcc=_safe_float(metrics.get("mcc", 0.0), min_val=-1.0, max_val=1.0),
            pr_auc=_safe_float(metrics.get("pr_auc", 0.0)),
            b3_precision=_safe_float(metrics.get("b3_precision", 0.0)),
            b3_recall=_safe_float(metrics.get("b3_recall", 0.0)),
            b3_f1=_safe_float(metrics.get("b3_f1", 0.0)),
            total_records=total_records,
            clusters_count=clusters_count,
            estimated_duplicate_rate=round(_safe_float(dup_rate), 4),
            labels_count=label_count,
            active_model_version=mv.version if mv else None,
            truth_col=active_truth_col,
            source_name=first_src_name,
            source_columns=first_src_cols,
            clusters_distribution=clusters_distribution,
            evaluation_source=eval_source,
            label_set_kind=ls_kind,
            effective_sample_size=eff_n,
            ci_95=_build_ci95(f1_val, f1_ci, metrics),
            optimal_threshold_weight=opt_tw,
            optimal_threshold_probability=opt_prob,
            round_history=_build_round_history(session),
            response_rate=resp_rate,
            n_unsure=n_unsure,
            f1_manski_lower=m_lo,
            f1_manski_upper=m_hi,
            precision_ci_95=prec_ci,
            recall_ci_95=rec_ci,
            holdout_stale=ho_stale,
            holdout_stale_reason=ho_stale_reason,
        )


def _parse_curve_points(raw_pts: Any, *, clamp_x: bool = True) -> list[CurvePoint]:
    out: list[CurvePoint] = []
    for p in raw_pts if isinstance(raw_pts, list) else ():
        try:
            x_raw = float(p.get("x", 0.0))
            if not math.isfinite(x_raw):
                if not clamp_x:
                    continue
                x_val = 0.0
            else:
                x_val = max(0.0, min(1.0, x_raw)) if clamp_x else x_raw
            th = p.get("threshold")
            out.append(CurvePoint(x=x_val, y=_safe_float(p.get("y", 0.0)), threshold=None if th is None or not math.isfinite(th_f := float(th)) else th_f))
        except (ValueError, TypeError, AttributeError):
            continue
    return out


def _curves_from_truth_space_records(recs: Sequence[Mapping[str, Any]]) -> DashboardCurvesResponse:
    pr_pts: list[CurvePoint] = []
    roc_pts: list[CurvePoint] = []
    thr_pts: list[CurvePoint] = []
    for r in recs:
        raw_th = r.get("truth_threshold")
        if raw_th is None or not math.isfinite(th := float(raw_th)):
            continue
        pr_pts.append(CurvePoint(x=_safe_float(r.get("recall")), y=_safe_float(r.get("precision")), threshold=th))
        roc_pts.append(CurvePoint(x=_safe_float(r.get("fp_rate")), y=_safe_float(r.get("tp_rate")), threshold=th))
        thr_pts.append(CurvePoint(x=th, y=_safe_float(r.get("f1")), threshold=th))
    return DashboardCurvesResponse(precision_recall=pr_pts, roc=roc_pts, threshold_selection=thr_pts)


def _run_holdout_eval_or_422(con: Any, store: ProjectStore, mv: ModelVersion | None, cfg: Mapping[str, Any], holdout_ctx: HoldoutEvalContext, threshold_w: float) -> list[dict[str, Any]]:
    try:
        recs, _, _, _ = compute_holdout_evaluation(con, store, mv, cfg, holdout_ctx, threshold_w=threshold_w)
        return recs
    except ValueError as e:
        _raise_known_truth_error(e)
        raise


def _holdout_curves(store: ProjectStore, mv: ModelVersion | None, holdout_ctx: HoldoutEvalContext | None, mode: str) -> DashboardCurvesResponse | None:
    if holdout_ctx is None or not holdout_ctx.rows:
        return DashboardCurvesResponse() if mode == "holdout" else None
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        cfg = store.read_config()
        if mode != "holdout" and resolve_truth_table_and_col(con, store, cfg=cfg) is not None:
            return None
        tw = float(mv.threshold_weight) if mv and mv.threshold_weight is not None else 0.0
        recs = _run_holdout_eval_or_422(con, store, mv, cfg, holdout_ctx, tw)
        return _curves_from_truth_space_records(recs)


def _truth_curves_fallback(store: ProjectStore, mv_version: str | None) -> DashboardCurvesResponse | None:
    try:
        with contextlib.closing(store.get_duckdb_cursor()) as con:
            cfg = store.read_config()
            if (truth_info := resolve_truth_table_and_col(con, store, cfg=cfg)) is None:
                return None
            with mount_scored_table(con, store, mv_version) as (scored_tbl, _):
                if not scored_tbl:
                    return None
                recs = compute_pairwise_truth_space(con=con, scored_table=scored_tbl, truth_table=truth_info[0], truth_col=truth_info[2], cfg=cfg)
                return _curves_from_truth_space_records(recs)
    except (FuseProblemError, HTTPException):
        raise
    except ValueError as e:
        if "TRUTH_CLUSTER_EXPLOSION" in str(e):
            raise prob(status.HTTP_422_UNPROCESSABLE_CONTENT, "TRUTH_CLUSTER_EXPLOSION", str(e), "Sanitize placeholder values or choose a higher-cardinality ground-truth entity column.") from e
        logger.debug("Failed computing ground-truth curves: %s", e)
    except Exception as e:
        logger.debug("Failed computing ground-truth curves: %s", e)
    return None


def _nonempty_curves(recs: Sequence[Mapping[str, Any]]) -> DashboardCurvesResponse | None:
    curves = _curves_from_truth_space_records(recs)
    return curves if (curves.precision_recall or curves.roc or curves.threshold_selection) else None


def _curves_from_clerical_sql(con: Any, session: Any, scored_src: str, label_set_id: str | None, cfg: Mapping[str, Any]) -> DashboardCurvesResponse | None:
    with sqlite_labels_predictions_sql(con, session, scored_src, label_set_id=label_set_id, preferred_uid=preferred_uid_from_cfg(cfg)) as sql:
        if not sql or con.execute(f"SELECT 1 FROM ({sql}) WHERE found_by_blocking_rules LIMIT 1").fetchone() is None:
            return None
        return _nonempty_curves(compute_splink_truth_space_from_scored(con, sql, total_labels=None))


def _training_label_curves(store: ProjectStore, session: Any, mv: ModelVersion | None, mv_version: str | None, label_set_id: str | None) -> DashboardCurvesResponse | None:
    try:
        with contextlib.closing(store.get_duckdb_cursor()) as con:
            cfg = store.read_config()
            if (unfl := _score_clerical_labels_unfloored(con, store, session, mv, cfg, label_set_id)) is not None:
                if not any(bool(r.get("found_by_blocking_rules")) for r in unfl):
                    return None
                return _nonempty_curves(_truth_space_from_scored_rows(con, unfl))
            scored_src = find_scored_source(store, mv_version, fallback_any=mv_version is None, include_pool=False) or find_scored_source(store, mv_version, fallback_any=mv_version is None, include_pool=True)
            return _curves_from_clerical_sql(con, session, scored_src, label_set_id, cfg) if scored_src else None
    except Exception as e:
        logger.debug("Failed computing clerical label curves: %s", e)
        return None


def _parse_saved_curves(mv: ModelVersion | None) -> DashboardCurvesResponse | None:
    if mv is None or not mv.metrics_json or not isinstance(curves := mv.metrics_json.get("curves"), Mapping):
        return None
    parsed = DashboardCurvesResponse(
        precision_recall=_parse_curve_points(curves.get("precision_recall", [])), roc=_parse_curve_points(curves.get("roc", [])), threshold_selection=_parse_curve_points(curves.get("threshold_selection", []), clamp_x=False)
    )
    return parsed if (parsed.precision_recall or parsed.roc or parsed.threshold_selection) else None


@router.get("/curves", response_model=DashboardCurvesResponse)
def get_dashboard_curves(
    model_version: Annotated[str | None, Query()] = None, store: ProjectStore = Depends(get_current_store), *, evaluation_mode: Annotated[EvalModeParam | None, Query()] = None, holdout_round_id: Annotated[str | None, Query()] = None
) -> DashboardCurvesResponse:
    mode, rid = normalize_eval_mode(evaluation_mode, holdout_round_id)
    with store.get_sqlite_session() as session:
        mv = get_model_version(session, model_version)
        cur_rc = _store_source_row_counts(store) if mode in ("holdout", "auto") else None
        holdout_ctx = resolve_holdout_evaluation_context(session, holdout_round_id=rid, mv_blocking_hash=mv.blocking_hash if mv else None, cur_row_counts=cur_rc, skip_stale=(mode == "auto")) if mode in ("holdout", "auto") else None
        if mode in ("holdout", "auto") and (ho_resp := _holdout_curves(store, mv, holdout_ctx, mode)) is not None:
            return ho_resp
        mv_ver, mv_lsid = (mv.version, mv.label_set_id) if mv else (None, None)
        if mode != "training" and (saved := _parse_saved_curves(mv)) is not None:
            return saved
        if mode != "training" and (truth_curves := _truth_curves_fallback(store, mv_ver)) is not None:
            return truth_curves
        if (lbl_curves := _training_label_curves(store, session, mv, mv_ver, mv_lsid)) is not None:
            return lbl_curves
    return DashboardCurvesResponse()


def _filter_live_suspicious(con: Any, tbl_name: str, suspicious: list[Any]) -> list[dict[str, Any]]:
    cids = [str(sc["cluster_id"]) for sc in suspicious if isinstance(sc, Mapping) and sc.get("cluster_id") is not None]
    if not cids:
        return []
    rows = con.execute(
        f"SELECT CAST(cluster_id AS VARCHAR), COUNT(*)::BIGINT FROM {escape_identifier(tbl_name)} WHERE CAST(cluster_id AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[])) GROUP BY cluster_id HAVING COUNT(*) >= 2", [cids]
    ).fetchall()
    live_sizes = {str(r[0]): int(r[1]) for r in rows}
    out: list[dict[str, Any]] = []
    for sc in suspicious:
        if isinstance(sc, Mapping) and (cid := sc.get("cluster_id")) is not None and (sz := live_sizes.get(str(cid))) is not None:
            out.append({**sc, "size": sz})
    return out


def _parse_density_summary(cm: Mapping[str, Any]) -> ClusterDensitySummary:
    raw = cm.get("density_summary")
    if isinstance(raw, Mapping):
        return ClusterDensitySummary(mean_density=_safe_float(raw.get("mean_density", 1.0), default=1.0), min_density=_safe_float(raw.get("min_density", 1.0), default=1.0), max_density=_safe_float(raw.get("max_density", 1.0), default=1.0))
    return ClusterDensitySummary()


_READ_PARQUET_RE = re.compile(r"read_parquet\(\s*'((?:''|[^'])+)'", re.IGNORECASE)
_VIEW_FROM_RE = re.compile(r'\bFROM\s+(?:"?main"?\.)?"?([A-Za-z_][A-Za-z0-9_]*)"?', re.IGNORECASE)
_REQUIRED_CLUSTER_METRIC_KEYS = ("total_clusters", "singletons", "multi_record_clusters", "max_cluster_size", "size_histogram")


@dataclass(frozen=True, slots=True)
class ClusterModelSnapshot:
    version: str
    threshold_weight: float
    metrics_json: dict[str, Any]


def snapshot_model_for_cluster_cache(mv: ModelVersion | None) -> ClusterModelSnapshot | None:
    if mv is None:
        return None
    return ClusterModelSnapshot(version=str(mv.version), threshold_weight=float(mv.threshold_weight), metrics_json=dict(mv.metrics_json or {}))


def _parquet_artifact_sig(pq_path: Path) -> dict[str, Any] | None:
    if not pq_path.is_file():
        return None
    with contextlib.suppress(Exception):
        st = pq_path.stat()
        rows = int(pq.read_metadata(pq_path).num_rows)
        return {"kind": "parquet", "name": pq_path.name, "ino": int(st.st_ino), "mtime_ns": int(st.st_mtime_ns), "size": int(st.st_size), "rows": rows}
    return None


def _table_artifact_sig(con: Any, tbl_name: str) -> dict[str, Any] | None:
    with contextlib.suppress(Exception):
        t_row = con.execute("SELECT table_oid FROM duckdb_tables() WHERE table_name = ? AND schema_name = 'main'", [tbl_name]).fetchone()
        if t_row is None:
            return None
        c_row = con.execute(f"SELECT COUNT(*) FROM {escape_identifier(tbl_name)}").fetchone()
        return {"kind": "table", "name": tbl_name, "oid": int(t_row[0]), "rows": int(c_row[0]) if c_row and c_row[0] else 0}
    return None


def _cluster_artifact_signature(con: Any, tbl_name: str) -> dict[str, Any] | None:
    cur, visited = tbl_name, set[str]()
    for _ in range(4):
        if cur in visited:
            return None
        visited.add(cur)
        v_row = con.execute("SELECT sql FROM duckdb_views() WHERE view_name = ? AND schema_name = 'main'", [cur]).fetchone()
        if v_row is None or not v_row[0]:
            return _table_artifact_sig(con, cur)
        sql = str(v_row[0])
        if m_pq := _READ_PARQUET_RE.search(sql):
            return _parquet_artifact_sig(Path(m_pq.group(1).replace("''", "'")))
        m_from = _VIEW_FROM_RE.search(sql)
        if m_from is None or m_from.group(1).lower() == "read_parquet":
            return None
        cur = m_from.group(1)
    return None


def _cluster_cache_key(con: Any, tbl_name: str, mv_snap: ClusterModelSnapshot | None) -> dict[str, Any] | None:
    if mv_snap is None or (art := _cluster_artifact_signature(con, tbl_name)) is None:
        return None
    return {"version": canonical_model_version_id(mv_snap.version), "threshold_weight": mv_snap.threshold_weight, "artifact": art}


def _is_valid_cached_cluster_metrics(cm: Mapping[str, Any], cache_key: Mapping[str, Any] | None) -> bool:
    if cache_key is None or cm.get("_cache") != cache_key:
        return False
    return all(k in cm for k in _REQUIRED_CLUSTER_METRIC_KEYS) and isinstance(cm.get("size_histogram"), Mapping)


def _read_valid_cached_cluster_metrics(con: Any, tbl_name: str, mv_snap: ClusterModelSnapshot | None) -> dict[str, Any] | None:
    if mv_snap is None:
        return None
    raw_cm = mv_snap.metrics_json.get("cluster_metrics")
    if not isinstance(raw_cm, Mapping):
        return None
    cache_key = _cluster_cache_key(con, tbl_name, mv_snap)
    return dict(raw_cm) if _is_valid_cached_cluster_metrics(raw_cm, cache_key) else None


@with_db_retry()
def _persist_cluster_metrics_cache(store: ProjectStore, mv_version: str, updated_cm: dict[str, Any]) -> None:
    with store.uow() as session:
        if (mv_row := session.get(ModelVersion, mv_version)) is not None:
            mv_row.metrics_json = {**(mv_row.metrics_json or {}), "cluster_metrics": updated_cm}
            session.add(mv_row)


def resolve_cached_cluster_metrics(store: ProjectStore, con: Any, tbl_name: str, mv_snap: ClusterModelSnapshot | None) -> dict[str, Any]:
    raw_cm = mv_snap.metrics_json.get("cluster_metrics") if mv_snap is not None else None
    cm = dict(raw_cm) if isinstance(raw_cm, Mapping) else {}
    cache_key = _cluster_cache_key(con, tbl_name, mv_snap)
    if _is_valid_cached_cluster_metrics(cm, cache_key):
        return cm
    s = summarize_cluster_sizes(con, tbl_name)
    live_susp = _filter_live_suspicious(con, tbl_name, list(cm.get("suspicious_clusters", [])))
    updated: dict[str, Any] = {
        **cm,
        "total_clusters": int(s["total_clusters"]),
        "singletons": int(s["singletons"]),
        "multi_record_clusters": int(s["multi_record_clusters"]),
        "max_cluster_size": int(s["max_cluster_size"]),
        "size_histogram": dict(s["size_histogram"]),
        "suspicious_clusters": live_susp,
    }
    if mv_snap is not None and cache_key is not None:
        updated["_cache"] = cache_key
        with contextlib.suppress(Exception):
            _persist_cluster_metrics_cache(store, mv_snap.version, updated)
    else:
        updated.pop("_cache", None)
    return updated


def _build_cluster_metrics_response(cm: Mapping[str, Any]) -> ClusterMetricsDetailResponse:
    return ClusterMetricsDetailResponse(
        total_clusters=int(cm.get("total_clusters", 0)),
        singletons=int(cm.get("singletons", 0)),
        multi_record_clusters=int(cm.get("multi_record_clusters", 0)),
        max_cluster_size=int(cm.get("max_cluster_size", 0)),
        size_histogram=dict(cm.get("size_histogram", {})),
        suspicious_clusters=list(cm.get("suspicious_clusters", [])),
        density_summary=_parse_density_summary(cm),
    )


@router.get("/cluster-metrics", response_model=ClusterMetricsDetailResponse)
def get_cluster_metrics(model_version: str | None = Query(None), store: ProjectStore = Depends(get_current_store)) -> ClusterMetricsDetailResponse:
    with store.get_sqlite_session() as session:
        mv = get_model_version(session, model_version)
        mv_snap = snapshot_model_for_cluster_cache(mv)
        mv_ver = mv.version if mv else model_version
    raw_cm = mv_snap.metrics_json.get("cluster_metrics") if mv_snap is not None else None
    cm = dict(raw_cm) if isinstance(raw_cm, Mapping) else {}
    try:
        with contextlib.closing(store.get_duckdb_cursor()) as con:
            if tbl_name := _resolve_version_clusters_table(con, mv_ver):
                return _build_cluster_metrics_response(resolve_cached_cluster_metrics(store, con, tbl_name, mv_snap))
    except Exception:
        logger.debug("Failed to query cluster metrics from DuckDB", exc_info=True)
    return _build_cluster_metrics_response(cm)


def _paired_f1_override(left: ModelVersion, right: ModelVersion) -> tuple[float | None, float | None]:
    if right.parent_version and str(right.parent_version) in set(_model_version_variants(str(left.version))):
        base_r = _finite_metric((right.metrics_json or {}).get("baseline_f1"))
        if base_r is not None:
            return base_r, _evaluated_metric(right, "f1")
    if left.parent_version and str(left.parent_version) in set(_model_version_variants(str(right.version))):
        base_l = _finite_metric((left.metrics_json or {}).get("baseline_f1"))
        if base_l is not None:
            return _evaluated_metric(left, "f1"), base_l
    return _evaluated_metric(left, "f1"), _evaluated_metric(right, "f1")


def _compute_model_metric_deltas(left: ModelVersion, right: ModelVersion) -> dict[str, float]:
    deltas: dict[str, float] = {}
    for k in _COMPARE_METRIC_KEYS:
        l_val, r_val = _paired_f1_override(left, right) if k == "f1" else (_evaluated_metric(left, k), _evaluated_metric(right, k))
        if l_val is not None and r_val is not None:
            deltas[k] = round(r_val - l_val, 4)
    return deltas


@router.get("/compare-models", response_model=ModelComparisonResponse)
def compare_models(left_version: str = Query(...), right_version: str = Query(...), store: ProjectStore = Depends(get_current_store)) -> ModelComparisonResponse:
    with store.get_sqlite_session() as session:
        left = lookup_model_version(session, left_version)
        right = lookup_model_version(session, right_version)
        if left is None or right is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Model version not found")
        deltas = _compute_model_metric_deltas(left, right)
        return ModelComparisonResponse(left_version=left.version, right_version=right.version, metric_deltas=deltas, parameter_diffs=compute_model_parameter_diffs(left.settings_json, right.settings_json))


def _holdout_errors(con: Any, store: ProjectStore, mv: ModelVersion | None, cfg: Mapping[str, Any], holdout_ctx: HoldoutEvalContext | None, threshold_w: float) -> tuple[list[BenchmarkErrorPair], int]:
    if holdout_ctx is None or not holdout_ctx.rows:
        return [], 0
    _, _, err_pairs, err_total = compute_holdout_evaluation(con, store, mv, cfg, holdout_ctx, threshold_w=threshold_w, include_errors=True)
    return err_pairs, err_total


def _scored_rows_from_sql_source(con: Any, session: Any, scored_src: str | None, mv_lsid: str | None, cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    if not scored_src:
        return []
    with sqlite_labels_predictions_sql(con, session, scored_src, label_set_id=mv_lsid, preferred_uid=preferred_uid_from_cfg(cfg), include_ids=True) as sql:
        return con.sql(sql).to_arrow_table().to_pylist() if sql else []


def _query_clerical_label_errors(con: Any, store: ProjectStore, session: Any, mv: ModelVersion | None, mv_ver: str | None, threshold_w: float, cfg: Mapping[str, Any]) -> tuple[list[BenchmarkErrorPair], int]:
    mv_lsid = mv.label_set_id if mv else None
    scored_rows = _score_clerical_labels_unfloored(con, store, session, mv, cfg, mv_lsid)
    if scored_rows is None:
        scored_src = find_scored_source(store, mv_ver, fallback_any=mv_ver is None, include_pool=False) or find_scored_source(store, mv_ver, fallback_any=mv_ver is None, include_pool=True)
        scored_rows = _scored_rows_from_sql_source(con, session, scored_src, mv_lsid, cfg)
    err_rows = _extract_error_rows_from_scored(scored_rows, threshold_w)
    return _format_holdout_error_pairs(err_rows, threshold_w) if err_rows else ([], 0)


def _collect_dashboard_errors(con: Any, store: ProjectStore, session: Any, mv: ModelVersion | None, mv_ver: str | None, threshold_w: float, mode: str, holdout_ctx: HoldoutEvalContext | None) -> tuple[list[BenchmarkErrorPair], int]:
    cfg = store.read_config()
    if mode == "holdout":
        return _holdout_errors(con, store, mv, cfg, holdout_ctx, threshold_w)
    if mode != "training":
        with mount_scored_table(con, store, mv_ver) as (scored_tbl, _):
            if scored_tbl and (truth_tables := resolve_all_truth_tables(con, store, cfg=cfg)):
                return query_benchmark_errors(con, truth_tables=truth_tables, threshold_w=threshold_w, scored_table=scored_tbl, cfg=cfg)
    if mode == "auto" and (ho_errs := _holdout_errors(con, store, mv, cfg, holdout_ctx, threshold_w)) != ([], 0):
        return ho_errs
    return _query_clerical_label_errors(con, store, session, mv, mv_ver, threshold_w, cfg)


@router.get("/errors", response_model=BenchmarkErrorsResponse)
def get_dashboard_errors(
    model_version: Annotated[str | None, Query()] = None, store: ProjectStore = Depends(get_current_store), *, evaluation_mode: Annotated[EvalModeParam | None, Query()] = None, holdout_round_id: Annotated[str | None, Query()] = None
) -> BenchmarkErrorsResponse:
    mode, rid = normalize_eval_mode(evaluation_mode, holdout_round_id)
    error_pairs: list[BenchmarkErrorPair] = []
    total_errors = 0
    with store.get_sqlite_session() as session:
        mv = get_model_version(session, model_version)
        mv_ver = mv.version if mv else None
        ver_id = mv_ver or "active"
        if has_blind_locked_holdout_round(session):
            raise prob(status.HTTP_409_CONFLICT, "HOLDOUT_BLIND_LOCKED", "Error drill-down is locked while a blind holdout round is in progress.", "Complete or abort the active holdout review round first.")
        cur_rc = _store_source_row_counts(store) if mode in ("holdout", "auto") else None
        holdout_ctx = resolve_holdout_evaluation_context(session, holdout_round_id=rid, mv_blocking_hash=mv.blocking_hash if mv else None, cur_row_counts=cur_rc, skip_stale=(mode == "auto")) if mode in ("holdout", "auto") else None
        threshold_w = float(mv.threshold_weight) if mv and mv.threshold_weight is not None else 0.0
        try:
            with contextlib.closing(store.get_duckdb_cursor()) as con:
                error_pairs, total_errors = _collect_dashboard_errors(con, store, session, mv, mv_ver, threshold_w, mode, holdout_ctx)
        except (FuseProblemError, HTTPException):
            raise
        except ValueError as e:
            _raise_known_truth_error(e)
            logger.debug("Failed computing ground-truth error pairs: %s", e)
        except Exception as e:
            logger.debug("Failed computing ground-truth error pairs: %s", e)
    return BenchmarkErrorsResponse(run_id=ver_id, total_errors=total_errors, errors=error_pairs)


def _build_holdout_summary(store: ProjectStore, mv: ModelVersion | None, cfg: Mapping[str, Any], holdout_ctx: HoldoutEvalContext | None, threshold_w: float) -> HoldoutMetricsSummary | None:
    if holdout_ctx is None or not holdout_ctx.rows:
        return None
    with contextlib.suppress(Exception), contextlib.closing(store.get_duckdb_cursor()) as con:
        _, ho_m, _, _ = compute_holdout_evaluation(con, store, mv, cfg, holdout_ctx, threshold_w=threshold_w)
        f1_v = _safe_float(ho_m.get("f1", 0.0))
        raw_ci = ho_m.get("f1_ci95")
        ci_v = _safe_float(raw_ci) if isinstance(raw_ci, (int, float)) and math.isfinite(float(raw_ci)) else None
        m_lo, m_hi, prec_ci, rec_ci = _extract_holdout_bounds_and_cis(ho_m, True, holdout_ctx.n_unsure)
        return HoldoutMetricsSummary(
            round_id=holdout_ctx.round_id,
            label_set_id=holdout_ctx.label_set_id,
            sample_size=len(holdout_ctx.rows),
            effective_sample_size=_compute_kish_effective_n(holdout_ctx, _resolve_single_holdout_src(con, cfg)),
            precision=_safe_float(ho_m.get("precision", 0.0)),
            recall=_safe_float(ho_m.get("recall", 0.0)),
            f1=f1_v,
            f1_ci95=ci_v,
            ci_95=_build_ci95(f1_v, ci_v, ho_m),
            cutpoints=[float(c) for c in holdout_ctx.cutpoints],
            band_populations=[int(p) for p in holdout_ctx.band_populations],
            response_rate=holdout_ctx.response_rate,
            n_unsure=holdout_ctx.n_unsure,
            f1_manski_lower=m_lo,
            f1_manski_upper=m_hi,
            precision_ci_95=prec_ci,
            recall_ci_95=rec_ci,
            holdout_stale=holdout_ctx.stale,
            holdout_stale_reason=holdout_ctx.stale_reason,
        )
    return None


def _build_report_lineage(cfg: Mapping[str, Any], mv: ModelVersion | None, threshold_w: float) -> EvaluationLineageSummary:
    prov = build_uk_rap_provenance(dict(cfg), seed=mv.seed if mv is not None else None)
    prob_val = 1.0 / (1.0 + math.pow(2.0, -max(-60.0, min(60.0, threshold_w))))
    return EvaluationLineageSummary(
        standard="GUILD",
        uk_rap_standard=str(prov["standard"]),
        model_version=mv.version if mv else None,
        model_kind=mv.kind if mv else None,
        is_applied=bool(mv.applied) if mv else False,
        threshold_weight=round(threshold_w, 4),
        threshold_probability=round(_safe_float(prob_val), 6),
        settings_hash16=str(prov["settings_hash16"]),
        seed=int(prov["seed"]),
        splink_version=str(prov["splink_version"]),
        duckdb_version=str(prov["duckdb_version"]),
    )


def _render_markdown_report(
    generated_at: str, project_name: str, link_mode: str, kpis: DashboardKpisResponse, cm: ClusterMetricsDetailResponse, ho: HoldoutMetricsSummary | None, lineage: EvaluationLineageSummary, total_errors: int, blind_locked: bool
) -> str:
    lines = [
        f"# FUSE Evaluation Report — {project_name}",
        "",
        f"- **Generated (UTC):** `{generated_at}`",
        f"- **Link Mode:** `{link_mode}`",
        f"- **Model Version:** `{lineage.model_version or 'none'}` (`hash16={lineage.settings_hash16}`, `seed={lineage.seed}`)",
        f"- **Decision Threshold:** `{lineage.threshold_weight:+.2f}` (`p={lineage.threshold_probability:.4f}`)",
        f"- **Evaluation Source:** `{kpis.evaluation_source}`",
        "",
        "## Pairwise & B-Cubed Accuracy KPIs",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Pairwise Precision | {kpis.precision:.4f} |",
        f"| Pairwise Recall | {kpis.recall:.4f} |",
        f"| Pairwise F1 | {kpis.f1:.4f} |",
        f"| Pairwise F0.5 / F2 | {kpis.f0_5:.4f} / {kpis.f2:.4f} |",
        f"| MCC / PR-AUC | {kpis.mcc:.4f} / {kpis.pr_auc:.4f} |",
        f"| Extended B-Cubed P / R / F1 | {kpis.b3_precision:.4f} / {kpis.b3_recall:.4f} / {kpis.b3_f1:.4f} |",
        "",
        "## Cluster & Graph Summary",
        "",
        f"- **Total Records:** {kpis.total_records:,}",
        f"- **Resolved Clusters:** {cm.total_clusters:,} (Singletons: {cm.singletons:,}, Max Size: {cm.max_cluster_size:,})",
        f"- **Mean Cluster Density:** {cm.density_summary.mean_density:.4f}",
    ]
    if ho is not None:
        ci_txt = f" ±{ho.f1_ci95:.4f}" if ho.f1_ci95 is not None else (f" [{ho.ci_95.lower:.4f}, {ho.ci_95.upper:.4f}]" if ho.ci_95 is not None else "")
        lines.extend(["", "## Horvitz-Thompson Stratified Holdout", "", f"- **Holdout F1:** {ho.f1:.4f}{ci_txt} (`n={ho.sample_size}`, `n_eff={ho.effective_sample_size}`)"])
    if blind_locked:
        lines.extend(["", "> **Blind Holdout Lock Active:** Pairwise error drill-down is omitted until holdout annotation completes."])
    else:
        lines.extend(["", f"- **Total Benchmark Discrepancy Pairs:** {total_errors:,}"])
    return "\n".join(lines) + "\n"


def _render_offline_html_report(
    generated_at: str,
    project_name: str,
    link_mode: str,
    kpis: DashboardKpisResponse,
    cm: ClusterMetricsDetailResponse,
    ho: HoldoutMetricsSummary | None,
    lineage: EvaluationLineageSummary,
    errors: Sequence[BenchmarkErrorPair],
    blind_locked: bool,
) -> str:
    esc = html.escape
    ho_block = ""
    if ho is not None:
        ci_str = f" &plusmn; {ho.f1_ci95:.4f}" if ho.f1_ci95 is not None else (f" [{ho.ci_95.lower:.4f}, {ho.ci_95.upper:.4f}]" if ho.ci_95 is not None else "")
        ho_block = f"<section><h2>Horvitz-Thompson Holdout</h2><p>F1: <strong>{ho.f1:.4f}{ci_str}</strong> (P={ho.precision:.4f}, R={ho.recall:.4f}, n={ho.sample_size})</p></section>"
    err_rows = "".join(f"<tr><td>{esc(e.src_l)}:{esc(e.left_id)}</td><td>{esc(e.src_r)}:{esc(e.right_id)}</td><td>{esc(e.error_type)}</td><td>{e.match_weight:.2f}</td></tr>" for e in errors[:25])
    err_block = (
        "<p class='notice'>Blind holdout lock active: pairwise error records hidden.</p>"
        if blind_locked
        else (f"<section><h2>Top Discrepancy Pairs</h2><table><thead><tr><th>Left</th><th>Right</th><th>Type</th><th>Weight</th></tr></thead><tbody>{err_rows}</tbody></table></section>" if err_rows else "")
    )
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>FUSE Evaluation Report - {esc(project_name)}</title>"
        "<style>body{font-family:system-ui,-apple-system,sans-serif;margin:2rem;color:#0f172a;background:#fff;line-height:1.5}"
        "table{border-collapse:collapse;width:100%;margin-top:.5rem}th,td{border:1px solid #cbd5e1;padding:.4rem .6rem;text-align:left;font-size:.875rem}"
        "th{background:#f8fafc}.meta{color:#475569;font-size:.875rem}.notice{color:#c2410c;font-weight:600}</style></head><body>"
        f"<h1>FUSE Evaluation Report &mdash; {esc(project_name)}</h1>"
        f"<p class='meta'>Generated {esc(generated_at)} &middot; Mode: {esc(link_mode)} &middot; Model: {esc(lineage.model_version or 'none')} &middot; UK RAP {esc(lineage.uk_rap_standard)} ({esc(lineage.settings_hash16)})</p>"
        "<section><h2>Accuracy KPIs</h2><table><thead><tr><th>Metric</th><th>Score</th></tr></thead><tbody>"
        f"<tr><td>Pairwise Precision / Recall / F1</td><td>{kpis.precision:.4f} / {kpis.recall:.4f} / {kpis.f1:.4f}</td></tr>"
        f"<tr><td>Extended B-Cubed P / R / F1</td><td>{kpis.b3_precision:.4f} / {kpis.b3_recall:.4f} / {kpis.b3_f1:.4f}</td></tr>"
        f"<tr><td>MCC / PR-AUC</td><td>{kpis.mcc:.4f} / {kpis.pr_auc:.4f}</td></tr>"
        f"<tr><td>Clusters / Records / Mean Density</td><td>{cm.total_clusters:,} / {kpis.total_records:,} / {cm.density_summary.mean_density:.4f}</td></tr>"
        f"</tbody></table></section>{ho_block}{err_block}</body></html>"
    )


def _maybe_write_report_dest(destination_path: str | None, report_format: Literal["html", "md"] | None, html_rep: str, md_rep: str, store: ProjectStore) -> None:
    if destination_path is None:
        return
    eff_fmt: Literal["html", "md"] = report_format or ("md" if destination_path.strip().lower().endswith(".md") else "html")
    allowed = (".md",) if eff_fmt == "md" else (".html", ".htm")
    write_safe_text_export(destination_path, allowed, md_rep if eff_fmt == "md" else html_rep, store, error_code="INVALID_REPORT_DESTINATION")


def _resolve_report_holdout_contexts(session: Any, mode: str, rid: str | None, mv_blocking_hash: str | None, cur_row_counts: Mapping[str, int] | None) -> tuple[HoldoutEvalContext | None, HoldoutEvalContext | None]:
    if mode == "auto" and rid is None:
        fresh_ctx = resolve_holdout_evaluation_context(session, holdout_round_id=None, mv_blocking_hash=mv_blocking_hash, cur_row_counts=cur_row_counts, skip_stale=True)
        ho_ctx = fresh_ctx or resolve_holdout_evaluation_context(session, holdout_round_id=None, mv_blocking_hash=mv_blocking_hash, cur_row_counts=cur_row_counts, skip_stale=False)
        return ho_ctx, fresh_ctx
    ho_ctx = resolve_holdout_evaluation_context(session, holdout_round_id=rid, mv_blocking_hash=mv_blocking_hash, cur_row_counts=cur_row_counts, skip_stale=False)
    err_ctx = ho_ctx if (mode == "holdout" or (ho_ctx is not None and not ho_ctx.stale)) else None
    return ho_ctx, err_ctx


@router.get("/report", response_model=EvaluationReportResponse)
def get_evaluation_report(
    model_version: Annotated[str | None, Query()] = None,
    store: ProjectStore = Depends(get_current_store),
    *,
    evaluation_mode: Annotated[EvalModeParam | None, Query()] = None,
    holdout_round_id: Annotated[str | None, Query()] = None,
    include_error_pairs: Annotated[bool | None, Query()] = None,
    destination_path: Annotated[str | None, Query()] = None,
    format: Annotated[Literal["html", "md"] | None, Query()] = None,
) -> EvaluationReportResponse:
    mode, rid = normalize_eval_mode(evaluation_mode, holdout_round_id)
    with store.get_sqlite_session() as session:
        mv = get_model_version(session, model_version)
        blind_locked = has_blind_locked_holdout_round(session)
        if blind_locked and include_error_pairs is True:
            raise prob(
                status.HTTP_409_CONFLICT,
                "HOLDOUT_BLIND_LOCKED",
                "Evaluation error pairs are locked while a blind holdout round is in progress.",
                "Complete or abort the active holdout review round, or request aggregate metrics without include_error_pairs.",
            )
        cur_rc = _store_source_row_counts(store)
        holdout_ctx, err_ho_ctx = _resolve_report_holdout_contexts(session, mode, rid, mv.blocking_hash if mv else None, cur_rc)
        cfg = store.read_config()
        threshold_w = float(mv.threshold_weight) if mv and mv.threshold_weight is not None else 0.0
        mv_ver = mv.version if mv else None
        error_pairs: list[BenchmarkErrorPair] = []
        total_errors = 0
        if not blind_locked and include_error_pairs is not False:
            with contextlib.suppress(Exception), contextlib.closing(store.get_duckdb_cursor()) as con:
                error_pairs, total_errors = _collect_dashboard_errors(con, store, session, mv, mv_ver, threshold_w, mode, err_ho_ctx)
    kpis = get_dashboard_kpis(model_version=model_version, store=store, evaluation_mode=evaluation_mode, holdout_round_id=holdout_round_id)
    cm = get_cluster_metrics(model_version=model_version, store=store)
    ho_summary = None if blind_locked else _build_holdout_summary(store, mv, cfg, holdout_ctx, threshold_w)
    lineage = _build_report_lineage(cfg, mv, threshold_w)
    generated_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    project_name = str(cfg.get("name") or "FUSE Project")
    link_mode = resolve_link_type(dict(cfg), len(cfg.get("sources") or ()))
    md_rep = _render_markdown_report(generated_at, project_name, link_mode, kpis, cm, ho_summary, lineage, total_errors, blind_locked)
    html_rep = _render_offline_html_report(generated_at, project_name, link_mode, kpis, cm, ho_summary, lineage, error_pairs, blind_locked)
    _maybe_write_report_dest(destination_path, format, html_rep, md_rep, store)
    return EvaluationReportResponse(
        generated_at=generated_at,
        project_name=project_name,
        link_mode=link_mode,
        active_model_version=kpis.active_model_version,
        evaluation_source=kpis.evaluation_source,
        blind_holdout_locked=blind_locked,
        kpis=kpis,
        cluster_metrics=cm,
        holdout_metrics=ho_summary,
        lineage=lineage,
        total_errors=total_errors,
        error_pairs=error_pairs,
        markdown_report=md_rep,
        html_report=html_rep,
    )
