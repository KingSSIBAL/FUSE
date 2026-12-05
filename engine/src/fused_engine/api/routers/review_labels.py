"""Review router endpoints for submitting and importing clerical labels."""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import duckdb
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import insert, select, text
from sqlalchemy.orm.attributes import flag_modified

from fused_engine.api.deps import count_decided_labels, get_current_store, prob, verify_token
from fused_engine.api.routers.dashboard import has_blind_locked_holdout_round
from fused_engine.api.routers.review_common import invalidate_label_stages, is_holdout_round, known_sources_from_cfg, split_pair_id, strip_src_norm_ci, uid_sort_key
from fused_engine.cache import invalidate_cache_sync
from fused_engine.cluster.runner import _model_version_variants
from fused_engine.ingest import CorruptedFileError, EmptyFileError, _validate_source_file, open_source_sql, validate_local_file_path
from fused_engine.review import canonical_holdout_pair_key
from fused_engine.schemas import LabelImportRequest, LabelImportResponse, LabelSubmitResponse
from fused_engine.schemas.review_outputs import ReviewLabelSubmitRequest
from fused_engine.sqlutil import canonical_source_name, escape_identifier, resolve_link_type, sql_str
from fused_engine.storage.database import with_db_retry
from fused_engine.storage.models import Label, LabelSet, ModelVersion, ReviewRound, _uuid7_str
from fused_engine.storage.store import ProjectStore

if TYPE_CHECKING:
    from pathlib import Path

    from sqlalchemy.orm import Session

router = APIRouter(tags=["Review"])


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
            blind_locked = (ls is not None and ls.kind == "holdout") or is_holdout_round(rr, ls.kind if ls is not None else None) or has_blind_locked_holdout_round(session)
            eff_scores_visible = False if blind_locked else bool(req.scores_visible)
            uid_l, src_l, uid_r, src_r = req.uid_l, req.src_l, req.uid_r, req.src_r
            if (src_l or "", uid_sort_key(uid_l)) > (src_r or "", uid_sort_key(uid_r)):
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
        raise prob(status.HTTP_422_UNPROCESSABLE_CONTENT, "INVALID_LABEL_SCORE", f"Invalid clerical_match_score '{bad[0]}': values must be between 0.0 and 1.0.", "Ensure all clerical_match_score values are within [0.0, 1.0].")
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
    known_sources = known_sources_from_cfg(cfg)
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
                invalidate_label_stages(session, "Labels imported")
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
