"""Review worksheet context loading, Arrow table hydration, and CSV/Excel export helpers."""

from __future__ import annotations

import contextlib
import re
import uuid
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal

import pyarrow as pa
from fastapi import status
from sqlalchemy import text

from fused_engine.api.deps import fetch_records_by_uids, prob
from fused_engine.api.routers.review_common import (
    candidate_uid_fragments,
    is_holdout_round,
    is_single_source_cfg,
    known_sources_from_cfg,
    load_round_candidate_pairs,
    lookup_hydrated_record,
    query_matching_uids,
    resolve_source_pk_map,
    split_pair_id,
)
from fused_engine.export import export_to_csv, export_to_excel, resolve_export_destination
from fused_engine.sqlutil import (
    TRUTH_COL_CANDIDATES,
    canonical_source_name,
    describe_cols,
    drop_rel,
    escape_identifier,
    preferred_uid_from_cfg,
    resolve_input_tables,
)
from fused_engine.storage.database import retriable_uow
from fused_engine.storage.models import LabelSet, Meta, ReviewRound

if TYPE_CHECKING:
    from pathlib import Path

    from fused_engine.api.deps import DuckCon
    from fused_engine.schemas import WorksheetExportRequest
    from fused_engine.storage.store import ProjectStore


@retriable_uow()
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


def _collect_worksheet_feature_cols(con: DuckCon, input_tables: Mapping[str, str], excluded: set[str]) -> list[str]:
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
    con: DuckCon,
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
    con: DuckCon,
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
    con: DuckCon,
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
