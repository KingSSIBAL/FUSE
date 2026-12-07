"""Wide pair hydration, bridge synthesis, and Splink SLT comparison scoring helpers."""

from __future__ import annotations

import contextlib
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sqlalchemy import select

from fused_engine.api.deps import fetch_records_by_uids
from fused_engine.api.routers.review_common import (
    is_known_source_prefix,
    known_sources_from_cfg,
    lookup_hydrated_record,
    resolve_source_pk_map,
    review_hook,
    strip_redundant_src_prefix,
    strip_src_norm_ci,
)
from fused_engine.api.routers.review_tickets.candidates import (
    _comp_pair_cols,
    _resolve_all_review_tables,
    _resolve_tool_comparisons,
)
from fused_engine.cluster.incremental import _parse_bridge_candidates
from fused_engine.cluster.runner import resolve_clusters_uid_col
from fused_engine.splink_layer.slt_scoring import score_pairs_wide
from fused_engine.sqlutil import (
    canonical_source_name,
    describe_cols,
    escape_identifier,
    preferred_uid_from_cfg,
    reconcile_link_type,
    resolve_active_clusters_table,
)
from fused_engine.storage.models import BridgeResolution

if TYPE_CHECKING:
    from fused_engine.api.deps import DuckCon
    from fused_engine.storage.store import ProjectStore


def _comp_side_src(row: Mapping[str, Any], side: str) -> str | None:
    return str(row.get(f"source_dataset_{side}") or row.get(f"src_{side}") or "") or None


def _collect_hydration_uids(comps: list[dict[str, Any]], comp_cols: list[tuple[str, str]]) -> list[str]:
    uids: set[str] = set()
    for r, (kl, kr) in zip(comps, comp_cols, strict=True):
        for k, side in ((kl, "l"), (kr, "r")):
            if (val := r.get(k)) is not None:
                raw_u, side_src = str(val), _comp_side_src(r, side)
                uids.update((raw_u, strip_redundant_src_prefix(side_src, raw_u)))
                if side_src and side_src.lower() != "default":
                    uids.add(f"{canonical_source_name(side_src)}:{raw_u}")
    return sorted(uids)


def _has_src_uid_ci(src: str, cand: str, recs_by_key_ci: Mapping[tuple[str, str], dict[str, Any]]) -> bool:
    s_low = strip_src_norm_ci(src)
    return any((k, cand) in recs_by_key_ci for k in (src.lower(), s_low, f"src_{s_low}", f"norm_{s_low}"))


def _resolve_hydration_uid(
    uid: str,
    src: str | None,
    recs_by_key_ci: Mapping[tuple[str, str], dict[str, Any]],
    recs_by_uid: Mapping[str, dict[str, Any]],
) -> str:
    stripped = strip_redundant_src_prefix(src, uid)
    if src and src.lower() != "default":
        if _has_src_uid_ci(src, uid, recs_by_key_ci):
            return uid
        if stripped != uid and _has_src_uid_ci(src, stripped, recs_by_key_ci):
            return stripped
        pref = f"{canonical_source_name(src)}:{uid}"
        return pref if _has_src_uid_ci(src, pref, recs_by_key_ci) else stripped
    return uid if (stripped == uid or uid in recs_by_uid) else stripped


def _hydrate_and_score_wide(
    con: DuckCon,
    store: ProjectStore,
    cfg: dict[str, Any],
    settings: dict[str, Any],
    comps: list[dict[str, Any]],
    *,
    is_bridge: bool = False,
) -> list[dict[str, Any]]:
    has_multi_src = (
        is_bridge
        or len(
            {str(r.get("source_dataset_l") or r.get("src_l") or "default").lower() for r in comps}
            | {str(r.get("source_dataset_r") or r.get("src_r") or "default").lower() for r in comps} - {"default", ""}
        )
        > 1
    )
    input_tables = _resolve_all_review_tables(con, cfg, include_all_sources=has_multi_src)
    pref_uid = str(settings.get("unique_id_column_name") or "").strip() or preferred_uid_from_cfg(cfg)
    comp_cols = [_comp_pair_cols(r, pref_uid) for r in comps]
    pair_uids = _collect_hydration_uids(comps, comp_cols)
    if not input_tables or not pair_uids:
        return comps
    recs_by_key, recs_by_uid, fallback_ucol = fetch_records_by_uids(con, input_tables, pair_uids, cfg=cfg)
    recs_by_key_ci = {(str(sk).lower(), su): v for (sk, su), v in recs_by_key.items()}
    src_pks = resolve_source_pk_map(con, input_tables, cfg)
    uc = str(settings.get("unique_id_column_name") or "").strip() or fallback_ucol
    if fallback_ucol and (
        uc.lower() == fallback_ucol.lower()
        or (len(input_tables) == 1 and uc == "unique_id" and fallback_ucol != "__row")
    ):
        uc = fallback_ucol
        settings["unique_id_column_name"] = uc

    def _hydrate(uid: str, src: str | None) -> dict[str, Any]:
        eff_u = _resolve_hydration_uid(uid, src, recs_by_key_ci, recs_by_uid)
        return lookup_hydrated_record(
            eff_u, src, recs_by_key, recs_by_key_ci, recs_by_uid, src_pks, uc, fallback_ucol, len(input_tables)
        )

    pairs = [
        (_hydrate(str(r.get(kl, "")), _comp_side_src(r, "l")), _hydrate(str(r.get(kr, "")), _comp_side_src(r, "r")))
        for r, (kl, kr) in zip(comps, comp_cols, strict=True)
    ]
    eff_cfg = {**cfg, "link_mode": "link_and_dedupe"} if len(input_tables) >= 2 and has_multi_src else cfg
    settings["link_type"] = reconcile_link_type(settings.get("link_type"), eff_cfg, len(input_tables))
    temp_dir = store.project_dir / "temp" if not store.in_memory else Path(tempfile.gettempdir())
    scorer = review_hook("score_pairs_wide", score_pairs_wide)
    try:
        wide: list[dict[str, Any]] = scorer(
            con=con, settings=settings, temp_dir=temp_dir, pairs=pairs, input_tables=input_tables, cfg=eff_cfg
        )
        for idx, comp_row in enumerate(comps[: len(wide)]):
            for mk in ("source_dataset_l", "source_dataset_r", "match_weight", "match_probability"):
                if wide[idx].get(mk) is None and comp_row.get(mk) is not None:
                    wide[idx][mk] = comp_row[mk]
        return wide or comps
    except Exception:
        return comps


def _load_bridge_ticket_item(
    store: ProjectStore, bridge_id: str | None, record_id: str
) -> tuple[str, str, list[str], dict[str, float]] | None:
    with contextlib.suppress(Exception), store.get_sqlite_session() as session:
        br = session.get(BridgeResolution, bridge_id) if bridge_id else None
        if br is None and record_id:
            bare = record_id.split(":", 1)[1] if ":" in record_id else record_id
            br = session.scalar(
                select(BridgeResolution)
                .where(BridgeResolution.uid.in_([record_id, bare]), BridgeResolution.status == "pending")
                .order_by(BridgeResolution.id.asc())
            )
        if br is not None:
            cids, weights = _parse_bridge_candidates(br.candidate_cluster_ids_json)
            return str(br.src or "default"), str(br.uid), cids, weights
    return None


def _synthesize_bridge_cluster_pairs(
    con: DuckCon,
    cfg: Mapping[str, Any],
    br_src: str,
    br_uid: str,
    cand_cids: list[str],
    weights: Mapping[str, float],
    pref_uid: str | None,
) -> list[dict[str, Any]]:
    cl_tbl = resolve_active_clusters_table(con)
    if not cl_tbl or not cand_cids:
        return []
    c_uid_col = resolve_clusters_uid_col(con, cl_tbl, cfg)
    cl_cols = {c.lower(): c for c in describe_cols(con, cl_tbl)}
    src_expr = (
        f"CAST({escape_identifier(cl_cols['source_dataset'])} AS VARCHAR)" if "source_dataset" in cl_cols else "NULL"
    )
    rows = con.execute(
        f"SELECT CAST(cluster_id AS VARCHAR), CAST({escape_identifier(c_uid_col)} AS VARCHAR), {src_expr} FROM {escape_identifier(cl_tbl)} WHERE CAST(cluster_id AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[])) LIMIT 50",  # noqa: S608
        [cand_cids],
    ).fetchall()
    srcs = [s for s in (cfg.get("sources") or ()) if isinstance(s, Mapping)]
    def_src = str(srcs[0].get("name") or "default") if srcs else "default"
    uid_k = pref_uid or "unique_id"
    bare_br = (
        br_uid.split(":", 1)[1]
        if ":" in br_uid
        and canonical_source_name(br_uid.split(":", 1)[0].lower()) == canonical_source_name(br_src.lower())
        else br_uid
    )
    out: list[dict[str, Any]] = []
    for cid, m_uid, m_src in rows:
        t_src = str(m_src).strip() if m_src else def_src
        t_uid = str(m_uid)
        if ":" in t_uid and not m_src:
            pfx, rest = t_uid.split(":", 1)
            if is_known_source_prefix(pfx, known_sources_from_cfg(cfg)):
                t_src, t_uid = pfx, rest
        if t_uid == bare_br and canonical_source_name(t_src.lower()) == canonical_source_name(br_src.lower()):
            continue
        mw = weights.get(str(cid))
        out.append(
            {
                f"{uid_k}_l": bare_br,
                "source_dataset_l": br_src,
                f"{uid_k}_r": t_uid,
                "source_dataset_r": t_src,
                **({"match_weight": mw} if mw is not None else {}),
            }
        )
    return out


def _bridge_fallback_record_id(br_info: tuple[str, str, list[str], dict[str, float]] | None) -> str:
    if br_info is None:
        return ""
    bare_u = strip_redundant_src_prefix(br_info[0], br_info[1])
    return f"{br_info[0]}:{bare_u}" if br_info[0] != "default" else bare_u


def _collect_tool_wide_recs(
    store: ProjectStore,
    cfg: dict[str, Any],
    settings: dict[str, Any],
    ticket_info: dict[str, Any],
    record_id: str,
    pref_uid: str | None,
) -> list[dict[str, Any]]:
    bridge_id = str(ticket_info.get("bridge_id") or "").strip() or None
    is_bridge = bool(bridge_id or ticket_info.get("queue_source") == "bridge")
    br_info = _load_bridge_ticket_item(store, bridge_id, record_id) if is_bridge else None
    eff_record_id = record_id or _bridge_fallback_record_id(br_info)
    if not eff_record_id:
        return []
    with contextlib.suppress(Exception), contextlib.closing(store.get_duckdb_cursor()) as con:
        comps = _resolve_tool_comparisons(con, store, cfg, ticket_info, eff_record_id, pref_uid, is_bridge=is_bridge)
        if not comps and br_info is not None:
            comps = _synthesize_bridge_cluster_pairs(con, cfg, br_info[0], br_info[1], br_info[2], br_info[3], pref_uid)
        if comps:
            return _hydrate_and_score_wide(con, store, cfg, settings, comps, is_bridge=is_bridge)
    return []
