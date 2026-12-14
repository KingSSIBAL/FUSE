"""Label file ingestion, canonical deduplication, bulk insert, and holdout sync helpers."""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from fastapi import HTTPException, status
from sqlalchemy import insert, select, text
from sqlalchemy.orm.attributes import flag_modified

from fused_engine.api.deps import prob
from fused_engine.api.routers.review_common import known_sources_from_cfg, split_pair_id
from fused_engine.ingest import EmptyFileError, _validate_source_file, open_source_sql, validate_local_file_path
from fused_engine.review import canonical_holdout_pair_key
from fused_engine.sqlutil import canon_src_sql, canonical_source_name, escape_identifier, resolve_link_type, sql_str
from fused_engine.storage.models import Label, LabelSet, ReviewRound, _uuid7_str

if TYPE_CHECKING:
    from pathlib import Path

    from sqlalchemy.orm import Session

    from fused_engine.api.deps import DuckCon
    from fused_engine.schemas import LabelImportRequest
    from fused_engine.storage.store import ProjectStore


def _canon_cfg_src_sql(raw: Any) -> str:
    clean = canonical_source_name(raw, lower=True) if raw else ""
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
    norm_sl = f"COALESCE(NULLIF({canon_src_sql(sl_expr, default_empty=None)}, ''), {def_sl_sql})"
    norm_sr = f"COALESCE(NULLIF({canon_src_sql(sr_expr, default_empty=None)}, ''), {def_sr_sql})"
    note_col = col_map.get("note")
    note_expr = f"NULLIF(TRIM(CAST({escape_identifier(note_col)} AS VARCHAR)), '')" if note_col else "NULL::VARCHAR"
    return norm_sl, norm_sr, note_expr


def _resolve_import_score_expr(con: DuckCon, reader_sql: str, col_map: dict[str, str], req: LabelImportRequest) -> str:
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


def _with_csv_all_varchar(reader_sql: str) -> str:
    if reader_sql.startswith("read_csv(") and reader_sql.endswith(")") and "all_varchar" not in reader_sql:
        return f"{reader_sql[:-1]}, all_varchar=true)"
    return reader_sql


def _uid_gt_sql(lhs: str, rhs: str) -> str:
    l_int = f"regexp_matches({lhs}, '^-?[0-9]+$')"
    r_int = f"regexp_matches({rhs}, '^-?[0-9]+$')"
    l_mag = (
        f"COALESCE(NULLIF(ltrim(CASE WHEN starts_with({lhs}, '-') THEN substr({lhs}, 2) ELSE {lhs} END, '0'), ''), '0')"
    )
    r_mag = (
        f"COALESCE(NULLIF(ltrim(CASE WHEN starts_with({rhs}, '-') THEN substr({rhs}, 2) ELSE {rhs} END, '0'), ''), '0')"
    )
    l_neg = f"(starts_with({lhs}, '-') AND {l_mag} != '0')"
    r_neg = f"(starts_with({rhs}, '-') AND {r_mag} != '0')"
    mag_gt = f"(length({l_mag}) > length({r_mag}) OR (length({l_mag}) = length({r_mag}) AND {l_mag} > {r_mag}))"
    mag_lt = f"(length({l_mag}) < length({r_mag}) OR (length({l_mag}) = length({r_mag}) AND {l_mag} < {r_mag}))"
    return (
        f"CASE WHEN raw_src_l > raw_src_r THEN TRUE WHEN raw_src_l < raw_src_r THEN FALSE "
        f"WHEN {l_int} AND {r_int} THEN "
        f"CASE WHEN {l_neg} AND NOT {r_neg} THEN FALSE WHEN NOT {l_neg} AND {r_neg} THEN TRUE "
        f"WHEN {l_neg} AND {r_neg} THEN {mag_lt} ELSE {mag_gt} END "
        f"WHEN {l_int} AND NOT {r_int} THEN FALSE WHEN NOT {l_int} AND {r_int} THEN TRUE "
        f"ELSE {lhs} > {rhs} END"
    )


def _prepare_deduped_import(con: DuckCon, req: LabelImportRequest, path: Path, store: ProjectStore) -> int:
    is_json = path.suffix.lower() in {".json", ".jsonl", ".ndjson"}
    src_ctx = (
        contextlib.nullcontext((None, f"read_json_auto({sql_str(path.as_posix())})"))
        if is_json
        else open_source_sql(con, path, store)
    )
    with src_ctx as (_, raw_reader_sql):
        reader_sql = _with_csv_all_varchar(raw_reader_sql)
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
        sw_expr = _uid_gt_sql("raw_uid_l", "raw_uid_r")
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
            f"FROM (SELECT raw_src_l, raw_uid_l, raw_src_r, raw_uid_r, raw_score, raw_note, {sw_expr} AS sw "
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
    con: DuckCon, session: Session, ls: LabelSet, rr: ReviewRound | None, mv_ver: str | None, file_name: str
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
