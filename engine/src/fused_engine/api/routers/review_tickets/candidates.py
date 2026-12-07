"""Candidate comparison query and review settings resolution helpers for SLT tickets."""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from fastapi import status

from fused_engine.api.deps import prob
from fused_engine.api.routers.review_common import (
    candidate_uid_fragments,
    is_single_source_cfg,
    known_sources_from_cfg,
    load_round_candidate_pairs,
    query_matching_uids,
    source_variants,
    split_anchor_source_uid,
    split_pair_id,
)
from fused_engine.sqlutil import (
    canonical_source_name,
    describe_cols,
    escape_identifier,
    is_valid_parquet,
    preferred_uid_from_cfg,
    reconcile_link_type,
    resolve_input_tables,
    resolve_link_type,
    resolve_pair_id_col,
    table_exists,
)

if TYPE_CHECKING:
    from pathlib import Path

    from fused_engine.api.deps import DuckCon
    from fused_engine.storage.store import ProjectStore


def _matches_target_pair(
    rec: dict[str, Any], s_l: str | None, u_l: str, s_r: str | None, u_r: str, *, preferred_uid: str | None = None
) -> bool:
    cols = list(rec.keys())
    col_l = resolve_pair_id_col(cols, "l", preferred_uid=preferred_uid, default="unique_id_l") or "unique_id_l"
    col_r = resolve_pair_id_col(cols, "r", preferred_uid=preferred_uid, default="unique_id_r") or "unique_id_r"
    ru_l, ru_r = str(rec.get(col_l, "")), str(rec.get(col_r, ""))
    lmap = {c.lower(): c for c in cols}
    sl_k, sr_k = (
        lmap.get("source_dataset_l") or lmap.get("src_l") or "source_dataset_l",
        lmap.get("source_dataset_r") or lmap.get("src_r") or "source_dataset_r",
    )
    rs_l, rs_r = str(rec.get(sl_k) or "default"), str(rec.get(sr_k) or "default")

    def _eq(req_s: str | None, req_u: str, row_s: str, row_u: str) -> bool:
        req_sl, row_sl = (req_s or "").lower(), row_s.lower()
        return req_u == row_u and (
            not req_sl
            or req_sl == "default"
            or row_sl == "default"
            or req_sl == row_sl
            or canonical_source_name(req_sl) == canonical_source_name(row_sl)
        )

    return (_eq(s_l, str(u_l), rs_l, ru_l) and _eq(s_r, str(u_r), rs_r, ru_r)) or (
        _eq(s_l, str(u_l), rs_r, ru_r) and _eq(s_r, str(u_r), rs_l, ru_l)
    )


def _load_active_review_settings(store: ProjectStore, cfg: dict[str, Any], requested_mv: Any) -> dict[str, Any]:
    srcs = [s for s in (cfg.get("sources") or ()) if isinstance(s, dict)]
    uid_col = preferred_uid_from_cfg(cfg) or "unique_id"
    settings: dict[str, Any] = {
        "unique_id_column_name": uid_col,
        "link_type": resolve_link_type(cfg, len(srcs)),
        "comparisons": cfg.get("comparisons") or [],
        "blocking_rules_to_generate_predictions": cfg.get("blocking") or [],
    }
    req_mv = str(requested_mv).strip() if requested_mv is not None else ""
    mv = store.get_active_or_latest_model(req_mv or None)
    if req_mv and mv is None:
        raise prob(
            status.HTTP_404_NOT_FOUND,
            "MODEL_NOT_FOUND",
            f"Model version '{req_mv}' not found.",
            "Specify an existing model version or omit model_version.",
        )
    if mv is not None and mv.settings_json:
        cleaned_mv = {k: v for k, v in mv.settings_json.items() if not str(k).startswith("__fuse_")}
        settings = {**settings, **cleaned_mv}
        mv_uid = str(cleaned_mv.get("unique_id_column_name") or "").strip()
        if not mv_uid or (mv_uid == "unique_id" and uid_col != "unique_id"):
            settings["unique_id_column_name"] = uid_col
        settings["link_type"] = reconcile_link_type(settings.get("link_type"), cfg, len(srcs))
    return settings


def _side_sql(id_col: str, src_col: str | None, uids: list[str], src: str | None) -> tuple[str, list[Any]]:
    sql = f"CAST({id_col} AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[]))"
    params: list[Any] = [uids]
    if src_col and src and src.lower() != "default":
        sql = f"({sql} AND LOWER(COALESCE(NULLIF(CAST({escape_identifier(src_col)} AS VARCHAR), ''), 'default')) IN (SELECT UNNEST(?::VARCHAR[])))"
        params.append(source_variants(src))
    return sql, params


def _target_pair_where(
    id_l: str,
    id_r: str,
    sl_col: str | None,
    sr_col: str | None,
    lookup_ids: list[str],
    target_pair: tuple[str | None, str, str | None, str],
) -> tuple[str, list[Any], list[str]]:
    s_l, u_l, s_r, u_r = target_pair
    l_uids = list(
        dict.fromkeys(
            [
                u_l,
                *([f"{s_l}:{u_l}", *(f"{sv}:{u_l}" for sv in source_variants(s_l) if sv != "default")] if s_l else []),
            ]
        )
    )
    r_uids = list(
        dict.fromkeys(
            [
                u_r,
                *([f"{s_r}:{u_r}", *(f"{sv}:{u_r}" for sv in source_variants(s_r) if sv != "default")] if s_r else []),
            ]
        )
    )
    l1, p1 = _side_sql(id_l, sl_col, l_uids, s_l)
    r1, p2 = _side_sql(id_r, sr_col, r_uids, s_r)
    l2, p3 = _side_sql(id_l, sl_col, r_uids, s_r)
    r2, p4 = _side_sql(id_r, sr_col, l_uids, s_l)
    return (
        f"(({l1} AND {r1}) OR ({l2} AND {r2}))",
        [*p1, *p2, *p3, *p4],
        list(dict.fromkeys([*lookup_ids, *l_uids, *r_uids])),
    )


def _anchor_where(
    id_l: str, id_r: str, sl_col: str | None, sr_col: str | None, anc_col: str | None, anchor: tuple[str, str]
) -> tuple[str, list[Any], list[str]]:
    anc_src, anc_uid = anchor
    anc_pref = [f"{anc_src}:{anc_uid}", *(f"{sv}:{anc_uid}" for sv in source_variants(anc_src) if sv != "default")]
    anc_uids = list(dict.fromkeys([anc_uid, *anc_pref]))
    lsql, lp = _side_sql(id_l, sl_col, anc_uids, anc_src)
    rsql, rp = _side_sql(id_r, sr_col, anc_uids, anc_src)
    parts, params = [lsql, rsql], [*lp, *rp]
    anc_match_ids = (
        list(dict.fromkeys(anc_pref)) if (sl_col or sr_col) and anc_pref and anc_src.lower() != "default" else anc_uids
    )
    if anc_col:
        parts.insert(0, f"CAST({escape_identifier(anc_col)} AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[]))")
        params.insert(0, anc_match_ids)
    return "(" + " OR ".join(parts) + ")", params, anc_match_ids


def _build_candidate_order_sql(
    id_l: str,
    id_r: str,
    sl_col: str | None,
    sr_col: str | None,
    anc_col: str | None,
    mw_col: str | None,
    anc_match_ids: list[str],
) -> tuple[str, list[Any]]:
    order_parts, order_params = list[str](), list[Any]()
    if anc_col:
        order_parts.append(
            f"(CASE WHEN CAST({escape_identifier(anc_col)} AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[])) THEN 0 ELSE 1 END) ASC"
        )
        order_params.append(anc_match_ids)
    if mw_col:
        order_parts.append(f"{escape_identifier(mw_col)} DESC NULLS LAST")
    for col_expr in (
        id_l,
        id_r,
        escape_identifier(sl_col) if sl_col else None,
        escape_identifier(sr_col) if sr_col else None,
    ):
        if col_expr is not None:
            order_parts.append(f"CAST({col_expr} AS VARCHAR) ASC NULLS FIRST")
    return f" ORDER BY {', '.join(order_parts)}", order_params


def _build_candidate_query_clauses(
    raw_cols: list[str],
    lookup_ids: list[str],
    *,
    preferred_uid: str | None = None,
    target_pair: tuple[str | None, str, str | None, str] | None = None,
    anchor: tuple[str, str] | None = None,
) -> tuple[str, list[Any], str, list[Any]]:
    lmap = {c.lower(): c for c in raw_cols}
    id_l = escape_identifier(
        resolve_pair_id_col(raw_cols, "l", preferred_uid=preferred_uid, default="unique_id_l") or "unique_id_l"
    )
    id_r = escape_identifier(
        resolve_pair_id_col(raw_cols, "r", preferred_uid=preferred_uid, default="unique_id_r") or "unique_id_r"
    )
    sl_col, sr_col = (
        lmap.get("source_dataset_l") or lmap.get("src_l"),
        lmap.get("source_dataset_r") or lmap.get("src_r"),
    )
    anc_col, mw_col = lmap.get("anchor_uid"), lmap.get("match_weight")
    if target_pair is not None:
        where_sql, where_params, anc_match_ids = _target_pair_where(id_l, id_r, sl_col, sr_col, lookup_ids, target_pair)
    elif anchor is not None:
        where_sql, where_params, anc_match_ids = _anchor_where(id_l, id_r, sl_col, sr_col, anc_col, anchor)
    else:
        parts = [
            f"CAST({id_l} AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[]))",
            f"CAST({id_r} AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[]))",
        ]
        where_params, anc_match_ids = [lookup_ids, lookup_ids], lookup_ids
        if anc_col:
            parts.insert(0, f"CAST({escape_identifier(anc_col)} AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[]))")
            where_params.insert(0, anc_match_ids)
        where_sql = "(" + " OR ".join(parts) + ")"
    order_sql, order_params = _build_candidate_order_sql(id_l, id_r, sl_col, sr_col, anc_col, mw_col, anc_match_ids)
    return where_sql, where_params, order_sql, order_params


def _candidate_parquet_files(store: ProjectStore, round_id: Any) -> list[Path]:
    if store.in_memory or not (rdir := store.project_dir / "review").is_dir():
        return []
    if round_id and (exact := rdir / f"round_{round_id}_candidates.parquet").is_file() and is_valid_parquet(exact):
        return [exact]
    return sorted(
        (p for p in rdir.glob("round_*_candidates.parquet") if p.is_file() and is_valid_parquet(p)),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )[:2]


def _load_candidate_comparisons(
    con: DuckCon,
    store: ProjectStore,
    ticket_info: dict[str, Any],
    lookup_ids: list[str],
    *,
    preferred_uid: str | None = None,
    target_pair: tuple[str | None, str, str | None, str] | None = None,
    anchor: tuple[str, str] | None = None,
) -> list[dict[str, Any]]:
    if not lookup_ids and target_pair is None and anchor is None:
        return []
    for cf in _candidate_parquet_files(store, ticket_info.get("round_id")):
        with contextlib.suppress(Exception):
            cf_posix = cf.resolve().as_posix()
            raw_pq_cols = list(con.read_parquet(cf_posix).columns)
            pq_cols = ", ".join(escape_identifier(c) for c in raw_pq_cols)
            where_sql, w_params, order_sql, o_params = _build_candidate_query_clauses(
                raw_pq_cols, lookup_ids, preferred_uid=preferred_uid, target_pair=target_pair, anchor=anchor
            )
            res = con.execute(
                f"SELECT {pq_cols} FROM read_parquet(?) WHERE {where_sql}{order_sql} LIMIT 100",  # noqa: S608
                [cf_posix, *w_params, *o_params],
            )
            cols = [d[0] for d in res.description] if res.description else []
            if rows := res.fetchall():
                return [dict(zip(cols, r, strict=False)) for r in rows]
    if table_exists(con, "scored_pairs"):
        raw_sp_cols = describe_cols(con, "scored_pairs")
        sp_cols = ", ".join(escape_identifier(c) for c in raw_sp_cols)
        where_sql, w_params, order_sql, o_params = _build_candidate_query_clauses(
            raw_sp_cols, lookup_ids, preferred_uid=preferred_uid, target_pair=target_pair, anchor=anchor
        )
        res = con.execute(
            f'SELECT {sp_cols} FROM "scored_pairs" WHERE {where_sql}{order_sql} LIMIT 100',  # noqa: S608
            [*w_params, *o_params],
        )
        cols = [d[0] for d in res.description] if res.description else []
        return [dict(zip(cols, r, strict=False)) for r in res.fetchall()]
    return []


def _comp_pair_cols(comp: dict[str, Any], preferred_uid: str | None) -> tuple[str, str]:
    keys = list(comp.keys())
    return (
        resolve_pair_id_col(keys, "l", preferred_uid=preferred_uid, default="unique_id_l") or "unique_id_l",
        resolve_pair_id_col(keys, "r", preferred_uid=preferred_uid, default="unique_id_r") or "unique_id_r",
    )


def _resolve_all_review_tables(
    con: DuckCon, cfg: Mapping[str, Any], *, include_all_sources: bool = False
) -> dict[str, str]:
    eff_cfg = {**cfg, "link_mode": "link_and_dedupe"} if include_all_sources else dict(cfg)
    input_tables = resolve_input_tables(con, eff_cfg)
    if not include_all_sources:
        return input_tables
    for s in cfg.get("sources") or ():
        if isinstance(s, Mapping) and (sn := str(s.get("name") or "").strip()) and sn not in input_tables:
            raw_t = str(s.get("table") or "").strip()
            if hit := next((c for c in (f"norm_{sn}", f"src_{sn}", raw_t, sn) if c and table_exists(con, c)), None):
                input_tables[sn] = hit
    return input_tables


def _matches_anchor_side(rec: dict[str, Any], anc_src: str, anc_uid: str, *, preferred_uid: str | None = None) -> bool:
    kl, kr = _comp_pair_cols(rec, preferred_uid)
    lmap = {c.lower(): c for c in rec}
    sl_k = lmap.get("source_dataset_l") or lmap.get("src_l") or "source_dataset_l"
    sr_k = lmap.get("source_dataset_r") or lmap.get("src_r") or "source_dataset_r"
    canon_anc = canonical_source_name(anc_src.lower())
    for uk, sk in ((kl, sl_k), (kr, sr_k)):
        row_uid = str(rec.get(uk, ""))
        row_src = str(rec.get(sk) or "default").lower()
        if row_uid == anc_uid and (row_src == "default" or canonical_source_name(row_src) == canon_anc):
            return True
    return False


def _seed_known_pairs_from_candidates(
    con: DuckCon, store: ProjectStore, ticket_info: dict[str, Any], frags: list[str], pref_uid: str | None
) -> set[tuple[str | None, str, str | None, str]]:
    seeded: set[tuple[str | None, str, str | None, str]] = set()
    for row in _load_candidate_comparisons(con, store, ticket_info, frags, preferred_uid=pref_uid):
        kl, kr = _comp_pair_cols(row, pref_uid)
        ul, ur = str(row.get(kl, "")), str(row.get(kr, ""))
        sl = str(row.get("source_dataset_l") or row.get("src_l") or "default")
        sr = str(row.get("source_dataset_r") or row.get("src_r") or "default")
        if ul and ur:
            seeded.update(((sl, ul, sr, ur), (sr, ur, sl, ul)))
            if sl == "default" and sr == "default":
                seeded.update(((None, ul, None, ur), (None, ur, None, ul)))
    return seeded


def _build_tool_lookup_ids(
    record_id: str, target_pair: tuple[str | None, str, str | None, str] | None, anc: tuple[str, str] | None
) -> list[str]:
    if target_pair is not None:
        s_l, u_l, s_r, u_r = target_pair
        return list(dict.fromkeys([record_id, u_l, u_r, *([f"{s_l}:{u_l}", f"{s_r}:{u_r}"] if s_l and s_r else [])]))
    if anc is not None:
        cs = canonical_source_name(anc[0])
        return list(
            dict.fromkeys(
                [record_id, anc[1], f"{anc[0]}:{anc[1]}", f"{cs}:{anc[1]}", f"src_{cs}:{anc[1]}", f"norm_{cs}:{anc[1]}"]
            )
        )
    return [record_id]


def _resolve_tool_comparisons(
    con: DuckCon,
    store: ProjectStore,
    cfg: dict[str, Any],
    ticket_info: dict[str, Any],
    record_id: str,
    pref_uid: str | None,
    *,
    is_bridge: bool = False,
) -> list[dict[str, Any]]:
    input_tables = _resolve_all_review_tables(con, cfg, include_all_sources=is_bridge)
    known_sources = known_sources_from_cfg(cfg, input_tables)
    single_source = False if is_bridge and len(input_tables) >= 2 else is_single_source_cfg(cfg, input_tables)
    round_id = ticket_info.get("round_id")
    known_pairs = load_round_candidate_pairs(con, store, str(round_id) if round_id else None, preferred_uid=pref_uid)
    frags = candidate_uid_fragments(record_id, known_sources)
    known_uids = query_matching_uids(con, input_tables, frags, cfg=cfg)
    if not known_pairs and not known_uids:
        known_pairs = _seed_known_pairs_from_candidates(con, store, ticket_info, frags, pref_uid)
    target_pair = split_pair_id(
        record_id,
        known_sources=known_sources,
        known_uids=known_uids,
        known_pairs=known_pairs,
        single_source=single_source,
    )
    anc = (
        split_anchor_source_uid(record_id, known_sources)
        if target_pair is None and record_id not in known_uids
        else None
    )
    lookup_ids = _build_tool_lookup_ids(record_id, target_pair, anc)
    comps = _load_candidate_comparisons(
        con, store, ticket_info, lookup_ids, preferred_uid=pref_uid, target_pair=target_pair, anchor=anc
    )
    if target_pair is not None:
        s_l, u_l, s_r, u_r = target_pair
        exact = [r for r in comps if _matches_target_pair(r, s_l, u_l, s_r, u_r, preferred_uid=pref_uid)]
        uid_k = pref_uid or "unique_id"
        return (
            [exact[0]]
            if exact
            else (
                [{f"{uid_k}_l": u_l, "source_dataset_l": s_l, f"{uid_k}_r": u_r, "source_dataset_r": s_r}]
                if s_l and s_r
                else [{f"{uid_k}_l": u_l, f"{uid_k}_r": u_r}]
            )
        )
    if anc is not None:
        comps = [r for r in comps if _matches_anchor_side(r, anc[0], anc[1], preferred_uid=pref_uid)]
    return comps if is_bridge else comps[:1]
