"""Review router endpoints for submitting and importing clerical labels."""

from __future__ import annotations

import contextlib
import math
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import duckdb
import pyarrow as pa
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import insert, select, text
from sqlalchemy.orm.attributes import flag_modified

from fused_engine.api.deps import (
    count_decided_labels,
    find_scored_source,
    get_current_store,
    get_model_version,
    preferred_uid_from_cfg,
    prob,
    verify_token,
)
from fused_engine.api.routers.dashboard import has_blind_locked_holdout_round
from fused_engine.api.routers.review_common import (
    invalidate_label_stages,
    is_holdout_round,
    known_sources_from_cfg,
    split_pair_id,
    strip_src_norm_ci,
    uid_sort_key,
)
from fused_engine.cache import invalidate_cache_sync
from fused_engine.ingest import (
    CorruptedFileError,
    EmptyFileError,
    _validate_source_file,
    open_source_sql,
    validate_local_file_path,
)
from fused_engine.review import (
    apply_beta_calibration,
    canonical_holdout_pair_key,
    certify_ltt_3zone_thresholds,
    detect_noisy_labels_confident_learning,
    fit_noise_aware_beta_calibration,
)
from fused_engine.schemas import (
    BetaCalibrationRequest,
    BetaCalibrationResponse,
    CalibrationReliabilityBin,
    LabelImportRequest,
    LabelImportResponse,
    LabelNoiseItem,
    LabelNoiseResponse,
    LabelSubmitResponse,
    LttConfig,
    LttThresholdsRequest,
    LttThresholdsResponse,
)
from fused_engine.schemas.review_outputs import ReviewLabelSubmitRequest
from fused_engine.sqlutil import (
    canonical_source_name,
    escape_identifier,
    resolve_link_type,
    resolve_pair_id_col,
    sql_str,
)
from fused_engine.storage.database import with_db_retry
from fused_engine.storage.models import Label, LabelSet, ModelVersion, ReviewRound, _uuid7_str, resolve_model_version
from fused_engine.storage.store import ProjectStore

if TYPE_CHECKING:
    from pathlib import Path

    from sqlalchemy.orm import Session

router = APIRouter(tags=["Review"])


@router.post("/review/labels", response_model=LabelSubmitResponse, dependencies=[Depends(verify_token)])
def submit_label(
    req: ReviewLabelSubmitRequest, store: ProjectStore = Depends(get_current_store)
) -> LabelSubmitResponse:
    canon_l = strip_src_norm_ci(canonical_source_name(req.src_l, lower=True)) or "default"
    canon_r = strip_src_norm_ci(canonical_source_name(req.src_r, lower=True)) or "default"
    if str(req.uid_l) == str(req.uid_r) and canon_l == canon_r:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Cannot label a record against itself")

    @with_db_retry()
    def _submit() -> LabelSubmitResponse:
        with store.get_sqlite_session() as session:
            ls = session.get(LabelSet, req.label_set_id) if req.label_set_id else None
            if req.label_set_id and ls is None:
                raise prob(
                    status.HTTP_404_NOT_FOUND,
                    "LABEL_SET_NOT_FOUND",
                    f"Label set '{req.label_set_id}' not found",
                    "Create or select an existing label set before submitting labels.",
                )
            rr = session.get(ReviewRound, req.round_id) if req.round_id is not None else None
            if req.round_id is not None and rr is None:
                raise prob(
                    status.HTTP_404_NOT_FOUND,
                    "ROUND_NOT_FOUND",
                    f"Review round '{req.round_id}' not found",
                    "Start or select an existing review round before submitting labels.",
                )
            canon_mv: str | None = None
            if req.model_version and (mv_raw := req.model_version.strip()):
                canon_mv = mv.version if (mv := resolve_model_version(session, mv_raw)) is not None else None
            blind_locked = (
                (ls is not None and ls.kind == "holdout")
                or is_holdout_round(rr, ls.kind if ls is not None else None)
                or has_blind_locked_holdout_round(session)
            )
            eff_scores_visible = False if blind_locked else bool(req.scores_visible)
            uid_l, src_l, uid_r, src_r = req.uid_l, canon_l, req.uid_r, canon_r
            if (src_l, uid_sort_key(uid_l)) > (src_r, uid_sort_key(uid_r)):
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
            invalidate_label_stages(session, "Clerical label submitted")
            session.commit()
            store.set_table_count("labels", count_decided_labels(session))
            invalidate_cache_sync("charts")
            return LabelSubmitResponse(status="saved", label_id=lbl.id)

    return _submit()


def _canon_cfg_src_sql(raw: Any) -> str:
    clean = strip_src_norm_ci(str(raw)) if raw else ""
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


def _resolve_import_source_and_note_exprs(
    col_map: dict[str, str], req: LabelImportRequest, store: ProjectStore
) -> tuple[str, str, str]:
    def_sl_sql, def_sr_sql = _default_import_source_sqls(store.read_config())
    sl_col = _pick_import_src_col(col_map, req.src_l_col, "l")
    sr_col = _pick_import_src_col(col_map, req.src_r_col, "r")
    sl_expr = (
        f"COALESCE(NULLIF(TRIM(CAST({escape_identifier(sl_col)} AS VARCHAR)), ''), {def_sl_sql})"
        if sl_col
        else def_sl_sql
    )
    sr_expr = (
        f"COALESCE(NULLIF(TRIM(CAST({escape_identifier(sr_col)} AS VARCHAR)), ''), {def_sr_sql})"
        if sr_col
        else def_sr_sql
    )
    norm_sl = f"COALESCE(NULLIF(regexp_replace(regexp_replace(LOWER(TRIM({sl_expr})), '^norm_', ''), '^src_', ''), ''), {def_sl_sql})"
    norm_sr = f"COALESCE(NULLIF(regexp_replace(regexp_replace(LOWER(TRIM({sr_expr})), '^norm_', ''), '^src_', ''), ''), {def_sr_sql})"
    note_col = col_map.get("note")
    note_expr = f"NULLIF(TRIM(CAST({escape_identifier(note_col)} AS VARCHAR)), '')" if note_col else "NULL::VARCHAR"
    return norm_sl, norm_sr, note_expr


def _resolve_import_score_expr(con: Any, reader_sql: str, col_map: dict[str, str], req: LabelImportRequest) -> str:
    if req.positive_only:
        return "1.0::DOUBLE"
    score_col = col_map.get(req.score_col.lower()) if req.score_col else None
    if not score_col:
        raise prob(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "INVALID_LABEL_SCHEMA",
            f"Score column '{req.score_col}' not found in {list(col_map.values())}. Enable positive_only if file only contains true matches.",
            f"Ensure score column '{req.score_col}' exists or set positive_only=True.",
        )
    q_sc = escape_identifier(score_col)
    if bad := con.execute(
        f"SELECT {q_sc} FROM {reader_sql} WHERE {q_sc} IS NOT NULL AND TRY_CAST({q_sc} AS DOUBLE) IS NOT NULL AND (TRY_CAST({q_sc} AS DOUBLE) < 0.0 OR TRY_CAST({q_sc} AS DOUBLE) > 1.0 OR NOT isfinite(TRY_CAST({q_sc} AS DOUBLE))) LIMIT 1"  # noqa: S608
    ).fetchone():
        raise prob(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "INVALID_LABEL_SCORE",
            f"Invalid clerical_match_score '{bad[0]}': values must be between 0.0 and 1.0.",
            "Ensure all clerical_match_score values are within [0.0, 1.0].",
        )
    return (
        f"CASE WHEN {q_sc} IS NULL THEN NULL "
        f"WHEN isfinite(TRY_CAST({q_sc} AS DOUBLE)) THEN GREATEST(0.0::DOUBLE, LEAST(1.0::DOUBLE, TRY_CAST({q_sc} AS DOUBLE))) "
        f"WHEN LOWER(TRIM(CAST({q_sc} AS VARCHAR))) IN ('1','1.0','true','t','yes','y','match','matched','positive','pos') THEN 1.0::DOUBLE "
        f"WHEN LOWER(TRIM(CAST({q_sc} AS VARCHAR))) IN ('0','0.0','false','f','no','n','non_match','non-match','nonmatch','unmatched','negative','neg') THEN 0.0::DOUBLE "
        f"WHEN TRY_CAST({q_sc} AS BOOLEAN) IS TRUE THEN 1.0::DOUBLE "
        f"WHEN TRY_CAST({q_sc} AS BOOLEAN) IS FALSE THEN 0.0::DOUBLE ELSE NULL END"
    )


def _prepare_deduped_import(con: Any, req: LabelImportRequest, path: Path, store: ProjectStore) -> int:
    is_json = path.suffix.lower() in {".json", ".jsonl", ".ndjson"}
    src_ctx = (
        contextlib.nullcontext((None, f"read_json_auto({sql_str(path.as_posix())})"))
        if is_json
        else open_source_sql(con, path, store)
    )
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
        coerced_score = _resolve_import_score_expr(con, reader_sql, col_map, req)
        norm_sl, norm_sr, note_expr = _resolve_import_source_and_note_exprs(col_map, req, store)
        total_raw = int((con.execute(f"SELECT COUNT(*) FROM {reader_sql}").fetchone() or (0,))[0])  # noqa: S608
        q_ul, q_ur = escape_identifier(uid_l_col), escape_identifier(uid_r_col)
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE _fused_raw_labels AS "  # noqa: S608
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
        if conflict := con.execute(
            "SELECT src_l, uid_l, src_r, uid_r, MIN(score), MAX(score) FROM _fused_canon_labels GROUP BY 1,2,3,4 HAVING MIN(score) != MAX(score) LIMIT 1"
        ).fetchone():
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Conflicting clerical_match_score for pair {conflict[0]}:{conflict[1]} - {conflict[2]}:{conflict[3]}: {conflict[4]} vs {conflict[5]}",
            )
        con.execute(
            "CREATE OR REPLACE TEMP TABLE _fused_deduped_labels AS SELECT src_l, uid_l, src_r, uid_r, score, MAX(raw_note) AS note FROM _fused_canon_labels GROUP BY 1,2,3,4,5"
        )
        return total_raw - int((con.execute("SELECT COUNT(*) FROM _fused_deduped_labels").fetchone() or (0,))[0])


def _validate_import_file(file_path: str) -> Path:
    path = validate_local_file_path(file_path)
    if path.suffix.lower() in {".json", ".jsonl", ".ndjson"}:
        if path.stat().st_size == 0:
            raise EmptyFileError(f"Source file is empty: {path.name}")
        return path
    return _validate_source_file(file_path)


def _find_latest_holdout_set_and_round(
    session: Session, label_set_name: str | None = None
) -> tuple[LabelSet | None, ReviewRound | None]:
    ho_q = select(LabelSet).where(LabelSet.kind == "holdout")
    if label_set_name:
        ho_q = ho_q.where(LabelSet.name == label_set_name)
    ho_sets = list(session.scalars(ho_q.order_by(LabelSet.created_at.desc())))
    for cand in ho_sets:
        rr = session.scalar(
            select(ReviewRound)
            .where(ReviewRound.label_set_id == cand.id, ReviewRound.status != "aborted")
            .order_by(ReviewRound.started_at.desc())
        )
        if rr is not None:
            return cand, rr
    return (ho_sets[0], None) if ho_sets else (None, None)


def _find_or_create_holdout_import_target(
    session: Session, req: LabelImportRequest
) -> tuple[LabelSet, ReviewRound | None]:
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
        raise prob(
            status.HTTP_404_NOT_FOUND,
            "ROUND_NOT_FOUND",
            f"Review round '{req.round_id}' not found.",
            "Specify an existing review round ID or omit round_id.",
        )
    ls = session.get(LabelSet, rr.label_set_id)
    if ls is None:
        raise prob(
            status.HTTP_404_NOT_FOUND,
            "LABEL_SET_NOT_FOUND",
            f"Label set '{rr.label_set_id}' not found.",
            "Ensure the round's label set exists.",
        )
    if ls.kind != req.kind:
        raise prob(
            status.HTTP_409_CONFLICT,
            "LABEL_SET_KIND_CONFLICT",
            f"Label set '{ls.name}' already exists with kind '{ls.kind}'.",
            "Choose a different target round or matching import kind.",
        )
    return ls, rr


def _resolve_import_target_set_and_round(
    session: Session, req: LabelImportRequest
) -> tuple[LabelSet, ReviewRound | None]:
    if req.round_id:
        return _resolve_import_round_target(session, req)
    if req.kind == "holdout":
        return _find_or_create_holdout_import_target(session, req)
    ls = session.scalar(
        select(LabelSet).where(LabelSet.name == req.label_set_name).order_by(LabelSet.created_at.desc())
    )
    if ls is None:
        ls = LabelSet(id=_uuid7_str(), name=req.label_set_name, kind="imported", created_at=datetime.now(UTC))
        session.add(ls)
        session.flush()
        return ls, None
    if ls.kind != req.kind:
        raise prob(
            status.HTTP_409_CONFLICT,
            "LABEL_SET_KIND_CONFLICT",
            f"Label set '{req.label_set_name}' already exists with kind '{ls.kind}'.",
            "Choose a different label_set_name for imported labels.",
        )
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


def _register_pair_align_variants(
    out: dict[tuple[str, str, str, str], tuple[str, str, str, str]], sl: str, ul: str, sr: str, ur: str
) -> None:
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


def _bulk_insert_imported_labels(
    con: Any, session: Session, ls: LabelSet, rr: ReviewRound | None, mv_ver: str | None, file_name: str
) -> tuple[int, int, int]:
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


def _canon_round_pair_key(
    sl: str, ul: str, sr: str, ur: str, def_src: str, *, single_src: bool
) -> tuple[tuple[str, str], tuple[str, str]]:
    s_a = (
        def_src
        if single_src and (not sl or sl.strip().lower() == "default")
        else (canonical_source_name(sl.strip().lower()) or "default")
    )
    s_b = (
        def_src
        if single_src and (not sr or sr.strip().lower() == "default")
        else (canonical_source_name(sr.strip().lower()) or "default")
    )
    ka, kb = (s_a, ul), (s_b, ur)
    return (ka, kb) if ka <= kb else (kb, ka)


def _parse_record_id_to_canon_key(
    rec_id: str, def_src: str, known_sources: set[str], *, single_src: bool
) -> tuple[tuple[str, str], tuple[str, str]] | None:
    if parsed := _parse_pair_band_key(rec_id):
        return _canon_round_pair_key(*parsed, def_src, single_src=single_src)
    if pair := split_pair_id(rec_id, known_sources=known_sources, single_source=single_src):
        return _canon_round_pair_key(
            str(pair[0] or def_src), str(pair[1]), str(pair[2] or def_src), str(pair[3]), def_src, single_src=single_src
        )
    return None


def _sync_imported_holdout_round(session: Session, rr: ReviewRound | None, store: ProjectStore) -> bool:
    if rr is None:
        return False
    prev_status = rr.status
    cfg = store.read_config()
    srcs = [s for s in (cfg.get("sources") or ()) if isinstance(s, Mapping)]
    single_src = len(srcs) <= 1 and resolve_link_type(dict(cfg), max(1, len(srcs))) == "dedupe_only"
    def_src = canonical_source_name(str(srcs[0].get("name") or "default")).lower() if single_src and srcs else "default"
    known_sources = known_sources_from_cfg(cfg)
    rows = session.execute(
        text(
            "SELECT src_l, uid_l, src_r, uid_r FROM labels_current WHERE label_set_id = :lsid AND round_id = :rid AND clerical_match_score IS NOT NULL"
        ),
        {"lsid": rr.label_set_id, "rid": rr.id},
    ).all()
    decided_keys = {
        _canon_round_pair_key(str(sl or ""), str(ul), str(sr or ""), str(ur), def_src, single_src=single_src)
        for sl, ul, sr, ur in rows
    }
    record_ids = [str(x) for x in (rr.record_ids_json or [])]
    first_unlabeled, decided_indices = len(record_ids), list[int]()
    for idx, rec_id in enumerate(record_ids):
        key = _parse_record_id_to_canon_key(rec_id, def_src, known_sources, single_src=single_src)
        if key is not None and key in decided_keys:
            decided_indices.append(idx)
        elif first_unlabeled == len(record_ids):
            first_unlabeled = idx
    rr.current_index = first_unlabeled
    rr.metrics_delta_json = {
        **(dict(rr.metrics_delta_json) if isinstance(rr.metrics_delta_json, Mapping) else {}),
        "decided_indices": decided_indices,
    }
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
                invalidate_label_stages(session, "Labels imported")
                session.commit()
                store.set_table_count("labels", count_decided_labels(session))
                invalidate_cache_sync("charts")
                return LabelImportResponse(
                    status="imported",
                    label_set_id=str(ls.id),
                    imported_count=total_imported,
                    skipped_count=skipped_count,
                    positive_count=pos_cnt,
                    negative_count=neg_cnt,
                ), ho_completed

        resp, should_backup = _save()
        if should_backup:
            store.backup_sqlite()
        return resp
    finally:
        with contextlib.suppress(Exception):
            con.execute(
                "DROP TABLE IF EXISTS _fused_raw_labels; DROP TABLE IF EXISTS _fused_canon_labels; DROP TABLE IF EXISTS _fused_deduped_labels"
            )
        con.close()


_INT_SQL_TYPES = frozenset(
    {
        "TINYINT",
        "SMALLINT",
        "INTEGER",
        "BIGINT",
        "HUGEINT",
        "UTINYINT",
        "USMALLINT",
        "UINTEGER",
        "UBIGINT",
        "INT",
        "INT4",
        "INT8",
    }
)


@dataclass(frozen=True, slots=True)
class _LabeledScoredPair:
    uid_l: str
    src_l: str
    uid_r: str
    src_r: str
    clerical_match_score: float
    binary_label: int
    predicted_probability: float
    features: tuple[float, ...]
    label_set_id: str | None
    round_id: str | None


def _cast_scored_uid(expr: str, col_type: str) -> str:
    return f"TRY_CAST({expr} AS {col_type})" if col_type in _INT_SQL_TYPES else expr


def _scored_src_match_clause(has_src: bool) -> str:
    if not has_src:
        return ""
    ns = "LOWER(regexp_replace(TRIM({s}), '^(src_|norm_)', '', 'i'))"
    nl = "LOWER(regexp_replace(TRIM({l}), '^(src_|norm_)', '', 'i'))"
    eq = f"({ns} IN ('', 'default') OR {nl} IN ('', 'default') OR {ns} = {nl})"
    s_l = "COALESCE(CAST(s.source_dataset_l AS VARCHAR), '')"
    s_r = "COALESCE(CAST(s.source_dataset_r AS VARCHAR), '')"
    return f" AND {eq.format(s=s_l, l='e.src_l')} AND {eq.format(s=s_r, l='e.src_r')}"


def _to_prob_and_weight(raw_prob: object, raw_weight: object) -> tuple[float, float]:
    prob_v = float(raw_prob) if isinstance(raw_prob, (int, float)) and math.isfinite(float(raw_prob)) else None
    mw_v = float(raw_weight) if isinstance(raw_weight, (int, float)) and math.isfinite(float(raw_weight)) else None
    if prob_v is None and mw_v is not None:
        prob_v = 1.0 / (1.0 + 2.0 ** (-max(-60.0, min(60.0, mw_v))))
    p_clean = min(1.0 - 1e-6, max(1e-6, 0.5 if prob_v is None else prob_v))
    w_clean = mw_v if mw_v is not None else math.log2(p_clean / (1.0 - p_clean))
    return p_clean, w_clean


def _infer_single_label_src(cfg: Mapping[str, Any] | None, raw_rows: Sequence[Any]) -> str | None:
    if cfg is not None:
        srcs = known_sources_from_cfg(dict(cfg))
        if len(srcs) == 1 and resolve_link_type(dict(cfg), 1) == "dedupe_only":
            return strip_src_norm_ci(next(iter(srcs))) or None
    non_def = {
        s for r in raw_rows for raw_s in (r[1], r[3]) if (s := strip_src_norm_ci(str(raw_s or ""))) and s != "default"
    }
    return next(iter(non_def)) if len(non_def) == 1 else None


def _canon_label_dedup_key(
    uid_l: str, src_l: str, uid_r: str, src_r: str, single_src: str | None
) -> tuple[str, str, str, str]:
    sl = strip_src_norm_ci(src_l)
    sr = strip_src_norm_ci(src_r)
    fb = single_src or "default"
    sl = fb if sl in ("", "default") else sl
    sr = fb if sr in ("", "default") else sr
    return (sl, uid_l, sr, uid_r) if (sl, uid_l) <= (sr, uid_r) else (sr, uid_r, sl, uid_l)


def _query_non_holdout_label_rows(session: Session, label_set_id: str | None) -> list[Any]:
    if label_set_id:
        ls = session.get(LabelSet, label_set_id)
        if ls is not None and ls.kind == "holdout":
            raise prob(
                status.HTTP_409_CONFLICT,
                "HOLDOUT_QUARANTINE_FORBIDDEN",
                "Holdout evaluation label sets cannot be used for calibration, LTT certification, or label-noise analysis.",
                "Select a non-holdout ('human' or 'imported') label set or omit label_set_id.",
            )
        sql = (
            "SELECT lc.uid_l, lc.src_l, lc.uid_r, lc.src_r, lc.clerical_match_score, lc.label_set_id, lc.round_id, lc.created_at, lc.id "
            "FROM labels_current lc JOIN label_sets ls ON ls.id = lc.label_set_id "
            "WHERE ls.kind != 'holdout' AND lc.label_set_id = :lsid "
            "ORDER BY lc.created_at DESC, lc.id DESC"
        )
        return list(session.execute(text(sql), {"lsid": label_set_id}).all())
    sql = (
        "SELECT lc.uid_l, lc.src_l, lc.uid_r, lc.src_r, lc.clerical_match_score, lc.label_set_id, lc.round_id, lc.created_at, lc.id "
        "FROM labels_current lc JOIN label_sets ls ON ls.id = lc.label_set_id "
        "WHERE ls.kind != 'holdout' "
        "ORDER BY CASE WHEN ls.kind = 'imported' THEN 1 ELSE 0 END ASC, lc.created_at DESC, lc.id DESC"
    )
    return list(session.execute(text(sql)).all())


def _fetch_decided_labels(
    session: Session, label_set_id: str | None, *, cfg: Mapping[str, Any] | None = None
) -> list[tuple[str, str, str, str, float, str | None, str | None]]:
    raw_rows = _query_non_holdout_label_rows(session, label_set_id)
    if not raw_rows:
        return []
    single_src = _infer_single_label_src(cfg, raw_rows)
    seen: set[tuple[str, str, str, str]] = set()
    kept: list[tuple[str, str, tuple[str, str, str, str, float, str | None, str | None]]] = []
    for r in raw_rows:
        ul, sl, ur, sr = str(r[0]), str(r[1] or "default"), str(r[2]), str(r[3] or "default")
        key = _canon_label_dedup_key(ul, sl, ur, sr, single_src)
        if key in seen:
            continue
        seen.add(key)
        if r[4] is not None:
            ls_v = None if r[5] is None else str(r[5])
            rr_v = None if r[6] is None else str(r[6])
            kept.append((str(r[7] or ""), str(r[8] or ""), (ul, sl, ur, sr, float(r[4]), ls_v, rr_v)))
    kept.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in kept]


def _query_scored_features(
    con: Any,
    scored_src: str,
    lbl_rows: list[tuple[str, str, str, str, float, str | None, str | None]],
    preferred_uid: str | None,
) -> dict[int, tuple[float, tuple[float, ...]]]:
    is_tbl = not scored_src.lstrip().lower().startswith("read_parquet")
    desc_rows = con.execute(
        f"DESCRIBE {escape_identifier(scored_src.strip(chr(34)))}" if is_tbl else f"DESCRIBE FROM {scored_src}"
    ).fetchall()
    cols = [str(r[0]) for r in desc_rows]
    col_types = {str(r[0]).lower(): str(r[1]).strip().upper() for r in desc_rows}
    ul_col = resolve_pair_id_col(cols, "l", preferred_uid=preferred_uid, default="unique_id_l") or "unique_id_l"
    ur_col = resolve_pair_id_col(cols, "r", preferred_uid=preferred_uid, default="unique_id_r") or "unique_id_r"
    prob_col = next((c for c in cols if c.lower() == "match_probability"), None)
    mw_col = next((c for c in cols if c.lower() == "match_weight"), None)
    gamma_cols = sorted(c for c in cols if c.lower().startswith("gamma_"))
    alias = f"_fuse_stack_c_{uuid.uuid4().hex[:8]}"
    con.register(
        alias,
        pa.table(
            {
                "_idx": list(range(len(lbl_rows))),
                "uid_l": [r[0] for r in lbl_rows],
                "src_l": [r[1] for r in lbl_rows],
                "uid_r": [r[2] for r in lbl_rows],
                "src_r": [r[3] for r in lbl_rows],
            }
        ),
    )
    try:
        q_a = escape_identifier(alias)
        t_l, t_r = col_types.get(ul_col.lower(), ""), col_types.get(ur_col.lower(), "")
        w_src = _scored_src_match_clause("source_dataset_l" in col_types and "source_dataset_r" in col_types)
        p_sql = f"MAX(CAST(s.{escape_identifier(prob_col)} AS DOUBLE))" if prob_col else "NULL::DOUBLE"
        w_sql = f"MAX(CAST(s.{escape_identifier(mw_col)} AS DOUBLE))" if mw_col else "NULL::DOUBLE"
        g_sql = "".join(f", COALESCE(MAX(CAST(s.{escape_identifier(gc)} AS DOUBLE)), 0.0::DOUBLE)" for gc in gamma_cols)
        sql = (
            f"WITH exp AS ("  # noqa: S608
            f"SELECT _idx, {_cast_scored_uid('uid_l', t_l)} AS ul, {_cast_scored_uid('uid_r', t_r)} AS ur, src_l, src_r FROM {q_a} "
            f"UNION ALL SELECT _idx, {_cast_scored_uid('uid_r', t_l)} AS ul, {_cast_scored_uid('uid_l', t_r)} AS ur, src_r AS src_l, src_l AS src_r FROM {q_a}"
            f") SELECT e._idx, {p_sql}, {w_sql}{g_sql} FROM exp e INNER JOIN {scored_src} s "
            f"ON s.{escape_identifier(ul_col)} = e.ul AND s.{escape_identifier(ur_col)} = e.ur{w_src} GROUP BY e._idx"
        )
        out: dict[int, tuple[float, tuple[float, ...]]] = {}
        for row in con.execute(sql).fetchall():
            p_clean, w_clean = _to_prob_and_weight(row[1], row[2])
            gammas = tuple(
                float(v) if isinstance(v, (int, float)) and math.isfinite(float(v)) else 0.0 for v in row[3:]
            )
            out[int(row[0])] = (p_clean, (w_clean, *gammas))
        return out
    finally:
        with contextlib.suppress(Exception):
            con.unregister(alias)


def _load_labeled_scored_pairs(
    store: ProjectStore, session: Session, *, label_set_id: str | None, model_version: str | None
) -> tuple[ModelVersion | None, list[_LabeledScoredPair]]:
    mv = get_model_version(session, model_version)
    mv_ver = mv.version if mv is not None else None
    cfg = store.read_config()
    lbl_rows = _fetch_decided_labels(session, label_set_id, cfg=cfg)
    if not lbl_rows:
        return mv, []
    scored_src = find_scored_source(store, mv_ver, fallback_any=(mv_ver is None), include_pool=True)
    if scored_src is None:
        return mv, []
    pref_uid = preferred_uid_from_cfg(cfg)
    con = store.get_duckdb_cursor()
    try:
        matched = _query_scored_features(con, scored_src, lbl_rows, pref_uid)
    finally:
        con.close()
    pairs = [
        _LabeledScoredPair(
            uid_l=r[0],
            src_l=r[1],
            uid_r=r[2],
            src_r=r[3],
            clerical_match_score=r[4],
            binary_label=1 if r[4] >= 0.5 else 0,
            predicted_probability=matched[i][0],
            features=matched[i][1],
            label_set_id=r[5],
            round_id=r[6],
        )
        for i, r in enumerate(lbl_rows)
        if i in matched
    ]
    return mv, pairs


def _calibration_reliability(
    probs: Sequence[float], ys: Sequence[int], bins: int
) -> tuple[float, float, list[CalibrationReliabilityBin]]:
    n = len(probs)
    brier = sum((p - float(y)) ** 2 for p, y in zip(probs, ys, strict=True)) / n
    buckets: list[list[tuple[float, int]]] = [[] for _ in range(bins)]
    for p, y in zip(probs, ys, strict=True):
        idx = min(bins - 1, max(0, int(p * bins)))
        buckets[idx].append((p, y))
    ece = 0.0
    rel_bins: list[CalibrationReliabilityBin] = []
    for i, bkt in enumerate(buckets):
        if not bkt:
            continue
        cnt = len(bkt)
        mean_p = sum(p for p, _ in bkt) / cnt
        emp_r = sum(y for _, y in bkt) / cnt
        ece += (cnt / n) * abs(mean_p - emp_r)
        rel_bins.append(
            CalibrationReliabilityBin(
                bin_lower=round(i / bins, 6),
                bin_upper=round((i + 1) / bins, 6),
                count=cnt,
                mean_predicted=round(mean_p, 6),
                empirical_positive_rate=round(emp_r, 6),
            )
        )
    return round(min(1.0, ece), 6), round(min(1.0, brier), 6), rel_bins


def _zone_empirical_stats(
    probs: Sequence[float], ys: Sequence[int], weights: Sequence[float] | None, tau_lo: float, tau_hi: float
) -> tuple[int, int, int, float | None, float | None]:
    ws = [1.0] * len(probs) if weights is None else list(weights)
    n_rej = n_clr = n_acc = 0
    w_acc = w_fp = w_rej = w_fn = 0.0
    for p, y, w in zip(probs, ys, ws, strict=True):
        if p >= tau_hi:
            n_acc += 1
            w_acc += w
            w_fp += w * (1 - y)
        elif p <= tau_lo:
            n_rej += 1
            w_rej += w
            w_fn += w * y
        else:
            n_clr += 1
    emp_fdr = round(w_fp / w_acc, 6) if w_acc > 0.0 else None
    emp_fnr = round(w_fn / w_rej, 6) if w_rej > 0.0 else None
    return n_rej, n_clr, n_acc, emp_fdr, emp_fnr


def _apply_saved_beta(mv: ModelVersion | None, raw_probs: Sequence[float]) -> list[float]:
    if mv is None or not mv.metrics_json:
        return list(raw_probs)
    bc = mv.metrics_json.get("beta_calibration")
    if not isinstance(bc, Mapping) or not all(isinstance(bc.get(k), (int, float)) for k in ("a", "b", "c")):
        return list(raw_probs)
    return apply_beta_calibration(raw_probs, float(bc["a"]), float(bc["b"]), float(bc["c"]))


@router.get("/review/label-noise", response_model=LabelNoiseResponse, dependencies=[Depends(verify_token)])
def get_label_noise(
    label_set_id: str | None = None,
    model_version: str | None = None,
    folds: int = Query(default=5, ge=2, le=20),
    l2: float = Query(default=2.0, ge=0.0, le=1000.0),
    store: ProjectStore = Depends(get_current_store),
) -> LabelNoiseResponse:
    with store.get_sqlite_session() as session:
        mv, rows = _load_labeled_scored_pairs(store, session, label_set_id=label_set_id, model_version=model_version)
        mv_ver = mv.version if mv is not None else model_version
        if not rows:
            return LabelNoiseResponse(model_version=mv_ver, total_labeled=0, suspected_count=0, items=[])
        keep_mask, self_conf = detect_noisy_labels_confident_learning(
            [r.features for r in rows], [r.binary_label for r in rows], folds=folds, l2=l2
        )
        items = [
            LabelNoiseItem(
                uid_l=r.uid_l,
                src_l=r.src_l,
                uid_r=r.uid_r,
                src_r=r.src_r,
                clerical_match_score=r.clerical_match_score,
                predicted_probability=round(r.predicted_probability, 6),
                self_confidence=round(conf, 6),
                suspected_mislabel=not keep,
                label_set_id=r.label_set_id,
                round_id=r.round_id,
            )
            for r, keep, conf in zip(rows, keep_mask, self_conf, strict=True)
        ]
        items.sort(key=lambda it: (not it.suspected_mislabel, it.self_confidence))
        return LabelNoiseResponse(
            model_version=mv_ver,
            total_labeled=len(items),
            suspected_count=sum(1 for it in items if it.suspected_mislabel),
            items=items,
        )


@router.post("/review/calibrate-beta", response_model=BetaCalibrationResponse, dependencies=[Depends(verify_token)])
def calibrate_beta(
    req: BetaCalibrationRequest, store: ProjectStore = Depends(get_current_store)
) -> BetaCalibrationResponse:
    @with_db_retry()
    def _run() -> BetaCalibrationResponse:
        with store.get_sqlite_session() as session:
            mv, rows = _load_labeled_scored_pairs(
                store, session, label_set_id=req.label_set_id, model_version=req.model_version
            )
            if req.exclude_suspected_mislabels and rows:
                keep_mask, _ = detect_noisy_labels_confident_learning(
                    [r.features for r in rows], [r.binary_label for r in rows]
                )
                rows = [r for r, keep in zip(rows, keep_mask, strict=True) if keep]
            if not rows:
                raise prob(
                    status.HTTP_422_UNPROCESSABLE_CONTENT,
                    "INSUFFICIENT_LABELS",
                    "No scored clerical labels available for Beta calibration.",
                    "Label candidate pairs and run predictions before calibrating.",
                )
            raw_probs = [r.predicted_probability for r in rows]
            ys = [r.binary_label for r in rows]
            a, b, c, eta = fit_noise_aware_beta_calibration(raw_probs, ys, max_eta=req.max_eta)
            cal_probs = apply_beta_calibration(raw_probs, a, b, c)
            ece_before, brier_before, _ = _calibration_reliability(raw_probs, ys, req.bins)
            ece_after, brier_after, rel_bins = _calibration_reliability(cal_probs, ys, req.bins)
            eta_out = min(0.499999, round(eta, 6))
            persisted = False
            if mv is not None:
                summary: dict[str, object] = {
                    "a": round(a, 6),
                    "b": round(b, 6),
                    "c": round(c, 6),
                    "eta": eta_out,
                    "ece_before": ece_before,
                    "ece_after": ece_after,
                    "brier_before": brier_before,
                    "brier_after": brier_after,
                    "sample_count": len(rows),
                    "excluded_suspected_mislabels": req.exclude_suspected_mislabels,
                    "updated_at": datetime.now(UTC).isoformat(),
                }
                mv.metrics_json = {**(dict(mv.metrics_json or {})), "beta_calibration": summary}
                flag_modified(mv, "metrics_json")
                session.add(mv)
                session.commit()
                persisted = True
            return BetaCalibrationResponse(
                model_version=mv.version if mv is not None else req.model_version,
                sample_count=len(rows),
                a=round(a, 6),
                b=round(b, 6),
                c=round(c, 6),
                eta=eta_out,
                ece_before=ece_before,
                ece_after=ece_after,
                brier_before=brier_before,
                brier_after=brier_after,
                reliability_bins=rel_bins,
                persisted=persisted,
            )

    return _run()


@router.post("/review/ltt-thresholds", response_model=LttThresholdsResponse, dependencies=[Depends(verify_token)])
def certify_ltt_thresholds_endpoint(
    req: LttThresholdsRequest, store: ProjectStore = Depends(get_current_store)
) -> LttThresholdsResponse:
    @with_db_retry()
    def _run() -> LttThresholdsResponse:
        with store.get_sqlite_session() as session:
            mv, rows = _load_labeled_scored_pairs(
                store, session, label_set_id=req.label_set_id, model_version=req.model_version
            )
            if not rows:
                raise prob(
                    status.HTTP_422_UNPROCESSABLE_CONTENT,
                    "INSUFFICIENT_LABELS",
                    "No scored clerical labels available for LTT certification.",
                    "Label candidate pairs and run predictions before certifying LTT thresholds.",
                )
            raw_probs = [r.predicted_probability for r in rows]
            ys = [r.binary_label for r in rows]
            cal_probs = _apply_saved_beta(mv, raw_probs) if req.use_beta_calibration else raw_probs
            try:
                certified = certify_ltt_3zone_thresholds(
                    cal_probs,
                    ys,
                    alpha_fdr=req.alpha_fdr,
                    alpha_fnr=req.alpha_fnr,
                    delta=req.delta,
                    grid_steps=req.grid_steps,
                    upper_grid=req.upper_grid,
                    lower_grid=req.lower_grid,
                    weights=req.weights,
                )
            except ValueError as exc:
                raise prob(
                    status.HTTP_422_UNPROCESSABLE_CONTENT,
                    "INVALID_LTT_PARAMS",
                    str(exc),
                    "Verify LTT grid, alpha/delta, and weights parameters.",
                ) from exc
            alpha = max(req.alpha_fdr, req.alpha_fnr)
            mv_ver = mv.version if mv is not None else req.model_version
            if certified is None:
                return LttThresholdsResponse(
                    model_version=mv_ver,
                    certified=False,
                    sample_count=len(rows),
                    alpha=alpha,
                    alpha_fdr=req.alpha_fdr,
                    alpha_fnr=req.alpha_fnr,
                    delta=req.delta,
                    clerical_count=len(rows),
                    persisted=False,
                )
            tau_lo, tau_hi = certified
            n_rej, n_clr, n_acc, emp_fdr, emp_fnr = _zone_empirical_stats(cal_probs, ys, req.weights, tau_lo, tau_hi)
            now = datetime.now(UTC)
            if mv is not None:
                ltt_metrics: dict[str, object] = {
                    "tau_lo": tau_lo,
                    "tau_hi": tau_hi,
                    "alpha": alpha,
                    "alpha_fdr": req.alpha_fdr,
                    "alpha_fnr": req.alpha_fnr,
                    "delta": req.delta,
                    "empirical_fdr": emp_fdr,
                    "empirical_fnr": emp_fnr,
                    "auto_reject_count": n_rej,
                    "clerical_count": n_clr,
                    "auto_accept_count": n_acc,
                    "sample_count": len(rows),
                    "updated_at": now.isoformat(),
                }
                mv.metrics_json = {**(dict(mv.metrics_json or {})), "ltt_thresholds": ltt_metrics}
                flag_modified(mv, "metrics_json")
                session.add(mv)
                session.commit()
        ltt_cfg = LttConfig(enabled=True, lower_threshold=tau_lo, upper_threshold=tau_hi, alpha=alpha).model_dump()

        def _set_ltt(cfg: dict[str, Any]) -> None:
            cfg["ltt"] = ltt_cfg

        store.update_config(_set_ltt)
        return LttThresholdsResponse(
            model_version=mv_ver,
            certified=True,
            sample_count=len(rows),
            tau_lo=tau_lo,
            tau_hi=tau_hi,
            alpha=alpha,
            alpha_fdr=req.alpha_fdr,
            alpha_fnr=req.alpha_fnr,
            delta=req.delta,
            empirical_fdr=emp_fdr,
            empirical_fnr=emp_fnr,
            auto_reject_count=n_rej,
            clerical_count=n_clr,
            auto_accept_count=n_acc,
            persisted=True,
        )

    return _run()
