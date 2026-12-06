"""Review router endpoints for worksheet export and simulation-oracle auto-labeling."""

from __future__ import annotations

import contextlib
import re
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Annotated, Any, Literal

import pyarrow as pa
from fastapi import APIRouter, Body, Depends, status
from sqlalchemy import select, text

from fused_engine.api.deps import (
    count_decided_labels,
    fetch_records_by_uids,
    get_current_store,
    preferred_uid_from_cfg,
    prob,
    verify_token,
)
from fused_engine.api.routers.review_common import (
    candidate_uid_fragments,
    invalidate_label_stages,
    is_holdout_round,
    is_single_source_cfg,
    known_sources_from_cfg,
    load_round_candidate_pairs,
    lookup_hydrated_record,
    query_matching_uids,
    resolve_source_pk_map,
    review_hook,
    round_to_response,
    source_variants,
    split_anchor_source_uid,
    split_pair_id,
    uid_sort_key,
)
from fused_engine.cache import invalidate_cache_sync
from fused_engine.cluster.runner import clean_truth_expr, verify_truth_cluster_cardinality
from fused_engine.export import export_to_csv, export_to_excel, resolve_export_destination
from fused_engine.schemas import WorksheetExportRequest, WorksheetExportResponse
from fused_engine.schemas.review_outputs import ReviewRoundDetailResponse
from fused_engine.sqlutil import (
    TRUTH_COL_CANDIDATES,
    canonical_source_name,
    describe_cols,
    drop_rel,
    escape_identifier,
    resolve_input_tables,
    resolve_link_type,
    resolve_pair_id_col,
    resolve_unique_id_col,
    table_exists,
)
from fused_engine.storage.database import with_db_retry
from fused_engine.storage.models import Label, LabelSet, Meta, ReviewRound, _uuid7_str
from fused_engine.storage.store import ProjectStore

if TYPE_CHECKING:
    from pathlib import Path

    import duckdb
    from sqlalchemy.orm import Session

router = APIRouter(tags=["Review"])


@with_db_retry()
def _load_worksheet_round_context(
    store: ProjectStore, round_id: str
) -> tuple[list[str], dict[tuple[str, str, str, str], tuple[float | None, str | None]], str | None]:
    with store.get_sqlite_session() as session:
        rr = session.get(ReviewRound, round_id)
        if rr is None:
            raise prob(
                status.HTTP_404_NOT_FOUND,
                "ROUND_NOT_FOUND",
                f"Review round '{round_id}' not found.",
                "Provide a valid existing review round ID.",
            )
        ls = session.get(LabelSet, rr.label_set_id)
        is_ho = is_holdout_round(rr, ls.kind if ls is not None else None)
        record_ids = [str(x) for x in (rr.record_ids_json or [])]
        existing: dict[tuple[str, str, str, str], tuple[float | None, str | None]] = {}
        where_rid = " AND round_id = :rid" if is_ho else ""
        q_params: dict[str, Any] = {"lsid": rr.label_set_id, **({"rid": rr.id} if is_ho else {})}
        rows = session.execute(
            text(
                f"SELECT src_l, uid_l, src_r, uid_r, clerical_match_score, note FROM labels_current WHERE label_set_id = :lsid{where_rid}"  # noqa: S608
            ),
            q_params,
        ).all()
        for sl, ul, sr, ur, sc, nt in rows:
            nsl = canonical_source_name(str(sl or "default").lower()) or "default"
            nsr = canonical_source_name(str(sr or "default").lower()) or "default"
            u_l, u_r = str(ul), str(ur)
            key = (nsl, u_l, nsr, u_r) if (nsl, u_l) <= (nsr, u_r) else (nsr, u_r, nsl, u_l)
            existing[key] = (None if sc is None else float(sc), str(nt) if nt is not None else None)
        meta_row = session.get(Meta, 1)
        meta_draft = (
            meta_row.draft_config_json if meta_row is not None and isinstance(meta_row.draft_config_json, dict) else {}
        )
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
    for raw_tc in (
        cfg.get("truth_col"),
        meta_truth,
        *(s.get("truth_col") for s in (cfg.get("sources") or ()) if isinstance(s, Mapping)),
    ):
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


def _resolve_worksheet_pairs(
    con: Any,
    store: ProjectStore,
    round_id: str,
    record_ids: list[str],
    cfg: dict[str, Any],
    input_tables: dict[str, str],
) -> list[tuple[str, str, str, str]]:
    pref_uid = preferred_uid_from_cfg(cfg)
    known_sources = known_sources_from_cfg(cfg, input_tables)
    single_source = is_single_source_cfg(cfg, input_tables)
    known_pairs = load_round_candidate_pairs(con, store, round_id, preferred_uid=pref_uid)
    frags = [f for item in record_ids for f in candidate_uid_fragments(item, known_sources)]
    known_uids = query_matching_uids(con, input_tables, list(dict.fromkeys(frags)), cfg=cfg) if frags else set()
    def_src = next(iter(input_tables.keys()), "default") if single_source else "default"
    pairs: list[tuple[str, str, str, str]] = []
    for rec_id in record_ids:
        if pair := split_pair_id(
            rec_id,
            known_sources=known_sources,
            known_uids=known_uids,
            known_pairs=known_pairs,
            single_source=single_source,
        ):
            sl = str(pair[0] or def_src)
            sr = str(pair[2] or def_src)
            pairs.append((sl, str(pair[1]), sr, str(pair[3])))
    return pairs


def _build_worksheet_arrow_table(
    con: Any,
    store: ProjectStore,
    round_id: str,
    record_ids: list[str],
    existing_labels: Mapping[tuple[str, str, str, str], tuple[float | None, str | None]],
    meta_truth: str | None,
) -> tuple[pa.Table, list[str]]:
    cfg = store.read_config()
    input_tables = resolve_input_tables(con, cfg)
    pairs = _resolve_worksheet_pairs(con, store, round_id, record_ids, cfg, input_tables)
    all_uids = sorted({u for _, ul, _, ur in pairs for u in (ul, ur)})
    recs_by_key, recs_by_uid, fb_ucol = (
        fetch_records_by_uids(con, input_tables, all_uids, cfg=cfg)
        if (input_tables and all_uids)
        else ({}, {}, "unique_id")
    )
    recs_by_key_ci = {(str(sk).lower(), su_id): v for (sk, su_id), v in recs_by_key.items()}
    src_pks = resolve_source_pk_map(con, input_tables, cfg)
    uc = preferred_uid_from_cfg(cfg) or fb_ucol
    feat_cols = _collect_worksheet_feature_cols(con, input_tables, _worksheet_excluded_cols(cfg, meta_truth, src_pks))
    col_lists: dict[str, list[Any]] = {
        "source_dataset_l": [],
        "unique_id_l": [],
        "source_dataset_r": [],
        "unique_id_r": [],
        **{f"{fc}_{side}": [] for fc in feat_cols for side in ("l", "r")},
        "clerical_match_score": [],
        "note": [],
    }
    for sl, ul, sr, ur in pairs:
        rec_l = lookup_hydrated_record(
            ul, sl, recs_by_key, recs_by_key_ci, recs_by_uid, src_pks, uc, fb_ucol, len(input_tables)
        )
        rec_r = lookup_hydrated_record(
            ur, sr, recs_by_key, recs_by_key_ci, recs_by_uid, src_pks, uc, fb_ucol, len(input_tables)
        )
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


def _resolve_worksheet_dest_and_format(
    round_id: str, req: WorksheetExportRequest | None, store: ProjectStore
) -> tuple[Path, Literal["xlsx", "csv"]]:
    raw_dest = (req.destination_path or "").strip() if req else ""
    req_fmt = req.format if req else None
    fmt: Literal["xlsx", "csv"] = (
        req_fmt if req_fmt is not None else ("csv" if raw_dest.lower().endswith(".csv") else "xlsx")
    )
    safe_rid = re.sub(r"[^A-Za-z0-9_-]", "_", round_id)[:24] or "round"
    dest_str = raw_dest or f"holdout_worksheet_{safe_rid}.{fmt}"
    return resolve_export_destination(dest_str, store, allowed_suffixes=(f".{fmt}",)), fmt


def _write_worksheet_export(
    con: Any,
    store: ProjectStore,
    arrow_tbl: pa.Table,
    col_names: list[str],
    dest_path: Path,
    fmt: Literal["xlsx", "csv"],
) -> Path:
    tok = uuid.uuid4().hex[:8]
    av_name, tmp_tbl = f"_fuse_ws_av_{tok}", f"_fuse_ws_{tok}"
    con.register(av_name, arrow_tbl)
    try:
        proj = ", ".join(escape_identifier(c) for c in col_names)
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE {escape_identifier(tmp_tbl)} AS SELECT {proj} FROM {escape_identifier(av_name)}"  # noqa: S608
        )
        common = {
            "store": store,
            "con": con,
            "table_name": tmp_tbl,
            "columns": col_names,
            "sanitize_formulas": True,
            "prevalidated_dest": True,
        }
        if fmt == "csv":
            return export_to_csv(dest_path, **common)
        return export_to_excel(dest_path, sheet_name="Review Worksheet", **common)
    except ValueError as exc:
        raise prob(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "INVALID_WORKSHEET_EXPORT",
            str(exc),
            "Provide a valid worksheet export destination path and format.",
        ) from exc
    finally:
        with contextlib.suppress(Exception):
            con.unregister(av_name)
        drop_rel(con, tmp_tbl)


@router.post(
    "/review/rounds/{round_id}/export-worksheet",
    response_model=WorksheetExportResponse,
    dependencies=[Depends(verify_token)],
)
def export_round_worksheet(
    round_id: str,
    req: Annotated[WorksheetExportRequest | None, Body()] = None,
    store: ProjectStore = Depends(get_current_store),
) -> WorksheetExportResponse:
    try:
        dest_path, fmt = _resolve_worksheet_dest_and_format(round_id, req, store)
    except (ValueError, OSError) as exc:
        raise prob(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "INVALID_WORKSHEET_EXPORT",
            str(exc),
            "Provide a valid .xlsx or .csv worksheet export destination path.",
        ) from exc
    record_ids, existing_labels, meta_truth = _load_worksheet_round_context(store, round_id)
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        arrow_tbl, col_names = _build_worksheet_arrow_table(
            con, store, round_id, record_ids, existing_labels, meta_truth
        )
        out_path = _write_worksheet_export(con, store, arrow_tbl, col_names, dest_path, fmt)
    return WorksheetExportResponse(
        status="exported",
        round_id=round_id,
        path=str(out_path),
        format=fmt,
        row_count=arrow_tbl.num_rows,
        columns=col_names,
    )


def _find_truth_column(
    con: Any,
    table_name: str,
    configured_truth_col: str | None = None,
    *,
    cfg: dict[str, Any] | None = None,
    source_name: str | None = None,
) -> tuple[str, str] | None:
    cols = describe_cols(con, table_name)
    lower_map = {c.lower(): c for c in cols}
    uid_col = resolve_unique_id_col(con, table_name, cfg=cfg, source_name=source_name)
    if configured_truth_col is not None:
        if configured_truth_col == "__none__":
            return None
        if configured_truth_col.lower() in lower_map:
            return uid_col, lower_map[configured_truth_col.lower()]
    return next(((uid_col, lower_map[cand]) for cand in TRUTH_COL_CANDIDATES if cand in lower_map), None)


def _batch_scored_candidates_with_sources(
    con: Any, anchors: Iterable[tuple[str, Iterable[str]]], *, preferred_uid: str | None = None, top_k: int = 3
) -> dict[str, list[tuple[str | None, str, str | None, str]]]:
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
        id_l = escape_identifier(
            resolve_pair_id_col(sp_cols, "l", preferred_uid=preferred_uid, default="unique_id_l") or "unique_id_l"
        )
        id_r = escape_identifier(
            resolve_pair_id_col(sp_cols, "r", preferred_uid=preferred_uid, default="unique_id_r") or "unique_id_r"
        )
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

        probe_anchor_ids, probe_uids, probe_srcs, probe_prios = (
            list[str](),
            list[str](),
            list[list[str] | None](),
            list[int](),
        )
        for rec_id, rec_sources in anchor_list:
            probe_anchor_ids.append(rec_id)
            probe_uids.append(rec_id)
            probe_srcs.append(None)
            probe_prios.append(0)
            if rec_sources and (anc := split_anchor_source_uid(rec_id, rec_sources)):
                src, uid = anc
                probe_anchor_ids.append(rec_id)
                probe_uids.append(uid)
                probe_srcs.append(source_variants(src) if src.lower() != "default" else None)
                probe_prios.append(1)

        l_src_pred = "(p.srcs IS NULL OR list_contains(p.srcs, c.sl_norm))" if q_sl else "TRUE"
        r_src_pred = "(p.srcs IS NULL OR list_contains(p.srcs, c.sr_norm))" if q_sr else "TRUE"
        # shortcut: single-pass UNNEST + QUALIFY assumes round anchor batch fits in memory, upgrade to temp table join if rounds exceed 10k anchors.
        q = (
            "WITH probes AS ("  # noqa: S608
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


def _resolve_verified_truth_tables(
    con: Any, cfg: dict[str, Any], session: Any, input_tables: dict[str, str]
) -> list[tuple[str, str, str, str]]:
    meta_row = session.get(Meta, 1)
    meta_draft = (
        meta_row.draft_config_json if meta_row is not None and isinstance(meta_row.draft_config_json, dict) else {}
    )
    global_truth = (
        str(cfg["truth_col"])
        if cfg.get("truth_col")
        else (str(meta_draft["truth_col"]) if meta_draft.get("truth_col") else None)
    )
    src_truth = {
        str(s["name"]): str(s["truth_col"])
        for s in (cfg.get("sources") or [])
        if isinstance(s, dict) and s.get("name") and s.get("truth_col")
    }
    eff_lt = (
        resolve_link_type(cfg, max(1, len(input_tables) or len(cfg.get("sources") or ()) or 2))
        if cfg.get("link_mode")
        else None
    )
    verifier = review_hook("verify_truth_cluster_cardinality", verify_truth_cluster_cardinality)
    truth_tables: list[tuple[str, str, str, str]] = []
    for src_name, tbl_name in input_tables.items():
        if not (
            found := _find_truth_column(
                con, tbl_name, configured_truth_col=src_truth.get(src_name, global_truth), cfg=cfg, source_name=src_name
            )
        ):
            continue
        uid_col, truth_col = found
        try:
            verifier(con, tbl_name, truth_col=truth_col, link_type=eff_lt)
        except ValueError as exc:
            if "TRUTH_CLUSTER_EXPLOSION" in str(exc):
                raise prob(
                    status.HTTP_422_UNPROCESSABLE_CONTENT,
                    "TRUTH_CLUSTER_EXPLOSION",
                    str(exc),
                    "Sanitize placeholder values or choose a higher-cardinality ground-truth entity column.",
                ) from exc
            raise prob(
                status.HTTP_400_BAD_REQUEST,
                "INVALID_ORACLE",
                str(exc),
                "Sanitize ground-truth cluster placeholder values or choose a true entity ID column.",
            ) from exc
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
    con: Any,
    truth_tables: list[tuple[str, str, str, str]],
    uids: set[str],
    truth_by_uid: dict[str, tuple[str, str | None]],
    truth_by_src_uid: dict[tuple[str, str], tuple[str, str | None]],
    raw_uids: set[str],
) -> None:
    if not uids:
        return
    uid_list = list(uids)
    for src_name, tbl_name, uid_col, truth_col in truth_tables:
        q_uid = escape_identifier(uid_col)
        q_truth = clean_truth_expr(escape_identifier(truth_col))
        rows = con.execute(
            f"SELECT CAST({q_uid} AS VARCHAR), {q_truth} FROM {escape_identifier(tbl_name)} WHERE CAST({q_uid} AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[]))",  # noqa: S608
            [uid_list],
        ).fetchall()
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
    known_sources = known_sources_from_cfg(cfg, input_tables)
    single_source = is_single_source_cfg(cfg, input_tables)
    truth_by_uid, truth_by_src_uid, raw_uids = (
        dict[str, tuple[str, str | None]](),
        dict[tuple[str, str], tuple[str, str | None]](),
        set[str](),
    )

    initial_uids: set[str] = set()
    for rec_id in record_ids:
        initial_uids.update(candidate_uid_fragments(rec_id, known_sources))
        if known_pairs and (
            kp := split_pair_id(
                rec_id, known_sources=known_sources, known_pairs=known_pairs, single_source=single_source
            )
        ):
            initial_uids.update((kp[1], kp[3]))
    _fetch_truth_rows_for_uids(con, truth_tables, initial_uids, truth_by_uid, truth_by_src_uid, raw_uids)

    anchor_reqs = [
        (rec_id, () if rec_id in raw_uids else known_sources)
        for rec_id in record_ids
        if not (
            rec_id not in raw_uids
            and split_pair_id(
                rec_id,
                known_sources=known_sources,
                known_uids=raw_uids,
                known_pairs=known_pairs,
                single_source=single_source,
            )
        )
    ]
    if anchor_reqs:
        cand_map = _batch_scored_candidates_with_sources(con, anchor_reqs, preferred_uid=pref_uid)
        if anchor_candidates_out is not None:
            anchor_candidates_out.update(cand_map)
        extra_uids = {u for rows in cand_map.values() for _, u_l, _, u_r in rows for u in (u_l, u_r)} - initial_uids
        _fetch_truth_rows_for_uids(con, truth_tables, extra_uids, truth_by_uid, truth_by_src_uid, raw_uids)
    return truth_by_uid, truth_by_src_uid, raw_uids


def _normalize_pair_source(src: str, default_src: str, *, single_source: bool) -> str:
    effective = default_src if single_source and (not src or src.lower() == "default") else src
    return canonical_source_name(effective).lower()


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
        if (nsl, uid_sort_key(ul)) <= (nsr, uid_sort_key(ur)):
            return (nsl, ul, nsr, ur)
        return (nsr, ur, nsl, ul)

    def lookup_truth(self, src: str, uid: str) -> tuple[str, str | None]:
        cs = canonical_source_name(src)
        exact_hit = self.truth_by_src_uid.get((src, uid)) or self.truth_by_src_uid.get((cs, uid))
        if exact_hit is not None:
            return exact_hit
        src_low = src.lower()
        ci_hit = (
            self.truth_by_src_uid_ci.get((src_low, uid))
            or self.truth_by_src_uid_ci.get((cs.lower(), uid))
            or self.truth_by_src_uid_ci.get((canonical_source_name(src_low), uid))
        )
        if ci_hit is not None:
            return ci_hit
        if not self.single_source or (src and src_low != "default"):
            return (src, None)
        return self.truth_by_uid.get(uid, (src, None))


def _resolve_endpoint_source(
    raw_src: str | None, uid: str, truth_by_uid: Mapping[str, tuple[str, str | None]], default_src: str
) -> str:
    if raw_src and raw_src.lower() != "default":
        return raw_src
    return truth_by_uid.get(uid, (default_src, None))[0]


def _resolve_pair_sources(
    sl_raw: str | None,
    ul: str,
    sr_raw: str | None,
    ur: str,
    truth_by_uid: Mapping[str, tuple[str, str | None]],
    default_src: str,
) -> tuple[str, str, str, str]:
    return (
        _resolve_endpoint_source(sl_raw, ul, truth_by_uid, default_src),
        ul,
        _resolve_endpoint_source(sr_raw, ur, truth_by_uid, default_src),
        ur,
    )


def _order_pair_endpoints(src_l: str, uid_l: str, src_r: str, uid_r: str) -> tuple[str, str, str, str]:
    if (src_l or "", uid_sort_key(uid_l)) > (src_r or "", uid_sort_key(uid_r)):
        return (src_r, uid_r, src_l, uid_l)
    return (src_l, uid_l, src_r, uid_r)


def _get_in_progress_round(session: Session, round_id: str) -> ReviewRound:
    rr = session.get(ReviewRound, round_id)
    if rr is None:
        raise prob(
            status.HTTP_404_NOT_FOUND,
            "ROUND_NOT_FOUND",
            f"Review round '{round_id}' not found",
            "Provide a valid existing review round ID.",
        )
    if rr.status in ("ready_to_retrain", "completed", "aborted"):
        raise prob(
            status.HTTP_400_BAD_REQUEST,
            "INVALID_ROUND_STATE",
            f"Cannot auto-label review round in '{rr.status}' state. Round must be 'in_progress'.",
            "Create a new review round or resume an in-progress round.",
        )
    return rr


def _build_round_oracle_lookup(
    con: duckdb.DuckDBPyConnection, store: ProjectStore, session: Session, round_id: str, record_ids: list[str]
) -> _RoundOracleLookup:
    cfg = store.read_config()
    pref_uid = preferred_uid_from_cfg(cfg)
    input_tables = resolve_input_tables(con, cfg)
    known_sources = known_sources_from_cfg(cfg, input_tables)
    single_source = is_single_source_cfg(cfg, input_tables)
    known_pairs = load_round_candidate_pairs(con, store, round_id, preferred_uid=pref_uid)
    anchor_cands: dict[str, list[tuple[str | None, str, str | None, str]]] = {}
    truth_by_uid, truth_by_src_uid, known_uids = _load_truth_lookup(
        con, cfg, session, record_ids, input_tables, known_pairs=known_pairs, anchor_candidates_out=anchor_cands
    )
    default_src = next(iter(input_tables.keys()), "default")
    pairs_to_label: list[tuple[str, str, str, str]] = []
    for rec_id in record_ids:
        if rec_id not in known_uids and (
            pair := split_pair_id(
                rec_id,
                known_sources=known_sources,
                known_uids=known_uids,
                known_pairs=known_pairs,
                single_source=single_source,
            )
        ):
            pairs_to_label.append(_resolve_pair_sources(*pair, truth_by_uid, default_src))
        else:
            cands = anchor_cands.get(rec_id, [])
            pairs_to_label.extend(
                _resolve_pair_sources(sl_raw, u_l, sr_raw, u_r, truth_by_uid, default_src)
                for sl_raw, u_l, sr_raw, u_r in cands
            )
    truth_by_src_uid_ci = {(str(s).lower(), u): v for (s, u), v in truth_by_src_uid.items()}
    return _RoundOracleLookup(
        pairs_to_label=pairs_to_label,
        truth_by_uid=truth_by_uid,
        truth_by_src_uid=truth_by_src_uid,
        truth_by_src_uid_ci=truth_by_src_uid_ci,
        default_src=default_src,
        single_source=single_source,
    )


def _load_seen_round_pairs(
    session: Session, round_id: str, oracle: _RoundOracleLookup
) -> set[tuple[str, str, str, str]]:
    rows = session.execute(
        select(Label.src_l, Label.uid_l, Label.src_r, Label.uid_r).where(
            Label.round_id == round_id, Label.clerical_match_score.is_not(None)
        )
    ).all()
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
        is_holdout = is_holdout_round(rr, ls.kind if ls is not None else None)
        record_ids = [str(x) for x in (rr.record_ids_json or [])]
        with contextlib.closing(store.get_duckdb_cursor()) as con:
            oracle = _build_round_oracle_lookup(con, store, session, round_id, record_ids)
        labeled_count = _insert_oracle_labels(session, rr, oracle)
        if record_ids and not oracle.has_truth and labeled_count == 0:
            raise prob(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "NO_TRUTH_LABELS_MATCHED",
                "No ground-truth cluster values matched the pairs in this review round.",
                "Select a populated ground-truth column or label pairs manually.",
            )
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
        invalidate_label_stages(session, "Simulation oracle auto-labeled pairs")
        session.commit()
        store.set_table_count("labels", count_decided_labels(session))
        invalidate_cache_sync("charts")
        return round_to_response(rr, labeled_count=labeled_count, label_set_kind=ls.kind if ls is not None else None)


@router.post(
    "/review/rounds/{round_id}/auto-label",
    response_model=ReviewRoundDetailResponse,
    dependencies=[Depends(verify_token)],
)
def auto_label_round(round_id: str, store: ProjectStore = Depends(get_current_store)) -> ReviewRoundDetailResponse:
    resp = _commit_auto_label_round(round_id, store)
    store.backup_sqlite()
    return resp
