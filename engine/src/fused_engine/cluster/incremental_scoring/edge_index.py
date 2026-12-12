"""O(1) edge bucket indexing and existing/overlay scored-edge lookup for incremental matching."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from fused_engine import sqlutil as su
from fused_engine.cluster.incremental_common import (
    _bare_from_qualified,
    _bridge_src_and_bare_uid,
    _ci_get,
    _extract_uid,
    _finite_match_weight,
    _lower_pfx,
    _match_weight_to_prob,
    _normalize_uid_col_sql,
    _qualify_uid,
    _qualify_uid_sql,
    _resolved_target_uid,
    _strip_src_pfx,
    _table_exists,
    _uid_cmp_key,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from collections.abc import Set as AbstractSet

    import duckdb


def _owner_edge_index(
    edges_by_uid: dict[str, list[dict[str, Any]]],
    owner_uid: str,
    src_canon_map: Mapping[str, str],
    *,
    use_cmp: bool,
    is_ms: bool,
    edge_idx: dict[str, dict[str, dict[str, Any]]] | None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    bucket = edges_by_uid.setdefault(owner_uid, [])
    if edge_idx is not None and owner_uid in edge_idx and len(edge_idx[owner_uid]) == len(bucket):
        return bucket, edge_idx[owner_uid]
    omap = {
        (_lower_pfx(ct, is_ms=is_ms, source_canon_map=src_canon_map) if use_cmp else ct): it
        for it in bucket
        for ct in (str(it.get("target_uid") or ""),)
    }
    if edge_idx is not None:
        edge_idx[owner_uid] = omap
    return bucket, omap


def _upsert_edge_link(
    edges_by_uid: dict[str, list[dict[str, Any]]],
    owner_uid: str,
    target_uid: str,
    mw_f: float,
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    keep_max: bool = False,
    edge_idx: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> None:
    if not math.isfinite(mw_f):
        return
    use_cmp = is_ms or bool(src_canon_map)
    t_cmp = _lower_pfx(target_uid, is_ms=is_ms, source_canon_map=src_canon_map) if use_cmp else target_uid
    bucket, omap = _owner_edge_index(
        edges_by_uid, owner_uid, src_canon_map, use_cmp=use_cmp, is_ms=is_ms, edge_idx=edge_idx
    )
    if (item := omap.get(t_cmp)) is not None:
        prev = _finite_match_weight(item.get("match_weight"))
        item["match_weight"] = max(prev, mw_f) if (keep_max and prev is not None) else mw_f
        return
    new_item: dict[str, Any] = {"target_uid": target_uid, "match_weight": mw_f}
    bucket.append(new_item)
    omap[t_cmp] = new_item


def _record_pair_in_edges_by_uid(
    edges_by_uid: dict[str, list[dict[str, Any]]],
    q_to_raw: Mapping[str, str],
    ul: str,
    ul_cmp: str,
    ur: str,
    ur_cmp: str,
    mw_f: float,
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    within: bool,
    edge_idx: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> None:
    if within:
        _upsert_edge_link(
            edges_by_uid,
            q_to_raw.get(ur_cmp, q_to_raw.get(ur, ur)),
            ul,
            mw_f,
            src_canon_map,
            is_ms=is_ms,
            keep_max=True,
            edge_idx=edge_idx,
        )
        _upsert_edge_link(
            edges_by_uid,
            q_to_raw.get(ul_cmp, q_to_raw.get(ul, ul)),
            ur,
            mw_f,
            src_canon_map,
            is_ms=is_ms,
            keep_max=True,
            edge_idx=edge_idx,
        )
        return
    r_new = ur_cmp in q_to_raw or ur in q_to_raw
    l_new = ul_cmp in q_to_raw or ul in q_to_raw
    if r_new or not l_new:
        _upsert_edge_link(
            edges_by_uid,
            q_to_raw.get(ur_cmp, q_to_raw.get(ur, ur)),
            ul,
            mw_f,
            src_canon_map,
            is_ms=is_ms,
            keep_max=True,
            edge_idx=edge_idx,
        )
    elif l_new:
        _upsert_edge_link(
            edges_by_uid,
            q_to_raw.get(ul_cmp, q_to_raw.get(ul, ul)),
            ur,
            mw_f,
            src_canon_map,
            is_ms=is_ms,
            keep_max=True,
            edge_idx=edge_idx,
        )


def _fetch_sdf_edge_rows(con: duckdb.DuckDBPyConnection, sdf: Any, uid_col: str) -> list[tuple[Any, ...]]:
    if sdf is None:
        return []
    pt = su.escape_identifier(sdf.physical_name)
    cols = {c.lower(): c for c in su.describe_cols(con, sdf.physical_name)}
    ul_c = cols.get(f"{uid_col.lower()}_l") or cols.get("unique_id_l")
    ur_c = cols.get(f"{uid_col.lower()}_r") or cols.get("unique_id_r")
    if not ul_c or not ur_c:
        return []
    sl_c, sr_c, mp_c = cols.get("source_dataset_l"), cols.get("source_dataset_r"), cols.get("match_probability")
    sl_sql = f"CAST({su.escape_identifier(sl_c)} AS VARCHAR)" if sl_c else "NULL::VARCHAR"
    sr_sql = f"CAST({su.escape_identifier(sr_c)} AS VARCHAR)" if sr_c else "NULL::VARCHAR"
    mp_sql = f"CAST({su.escape_identifier(mp_c)} AS DOUBLE)" if mp_c else "NULL::DOUBLE"
    return con.execute(
        f"SELECT CAST({su.escape_identifier(ul_c)} AS VARCHAR), CAST({su.escape_identifier(ur_c)} AS VARCHAR), {sl_sql}, {sr_sql}, CAST(match_weight AS DOUBLE), {mp_sql} "  # noqa: S608
        f"FROM {pt} WHERE match_weight IS NOT NULL AND isfinite(CAST(match_weight AS DOUBLE))"
    ).fetchall()


def _canon_sdf_src(raw_src: Any, src_canon_map: Mapping[str, str], default_src: str) -> str:
    s = _strip_src_pfx(str(raw_src).strip()) if raw_src is not None and str(raw_src).strip() else default_src
    return src_canon_map.get(s.lower(), s)


def _is_stale_batch_self_cross_pair(
    within: bool, ul: str, ul_cmp: str, ur: str, ur_cmp: str, q_to_raw: Mapping[str, str]
) -> bool:
    if within:
        return False
    return (ul_cmp in q_to_raw or ul in q_to_raw) and (ur_cmp in q_to_raw or ur in q_to_raw)


def _record_scored_sdf_edges(
    con: duckdb.DuckDBPyConnection,
    sdf: Any,
    *,
    uid_col: str,
    is_ms: bool,
    is_link_only: bool = False,
    src_canon_map: Mapping[str, str],
    q_to_raw: Mapping[str, str],
    edges_by_uid: dict[str, list[dict[str, Any]]],
    within: bool,
    persisted_rows: list[tuple[str, str, str, str, str, str, float, float]],
    default_src: str = "default",
    edge_idx: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> None:
    for ul_raw, ur_raw, sl_raw, sr_raw, mw, mp in _fetch_sdf_edge_rows(con, sdf, uid_col):
        sl_can = _canon_sdf_src(sl_raw, src_canon_map, default_src)
        sr_can = _canon_sdf_src(sr_raw, src_canon_map, default_src)
        ul = _qualify_uid(str(ul_raw), sl_can, is_ms, src_canon_map) if is_ms else str(ul_raw)
        ur = _qualify_uid(str(ur_raw), sr_can, is_ms, src_canon_map) if is_ms else str(ur_raw)
        ul_cmp = _lower_pfx(ul, is_ms=is_ms, source_canon_map=src_canon_map) if is_ms else ul
        ur_cmp = _lower_pfx(ur, is_ms=is_ms, source_canon_map=src_canon_map) if is_ms else ur
        if (
            ul_cmp == ur_cmp
            or (is_link_only and sl_can.lower() == sr_can.lower())
            or _is_stale_batch_self_cross_pair(within, ul, ul_cmp, ur, ur_cmp, q_to_raw)
        ):
            continue
        if (mw_f := _finite_match_weight(mw)) is None:
            continue
        mp_cand = _finite_match_weight(mp)
        mp_f = min(1.0, max(0.0, mp_cand)) if mp_cand is not None else _match_weight_to_prob(mw_f)
        persisted_rows.append(
            (
                sl_can,
                _bare_from_qualified(ul, sl_can, str(ul_raw), is_ms=is_ms),
                ul,
                sr_can,
                _bare_from_qualified(ur, sr_can, str(ur_raw), is_ms=is_ms),
                ur,
                mw_f,
                mp_f,
            )
        )
        _record_pair_in_edges_by_uid(
            edges_by_uid,
            q_to_raw,
            ul,
            ul_cmp,
            ur,
            ur_cmp,
            mw_f,
            src_canon_map,
            is_ms=is_ms,
            within=within,
            edge_idx=edge_idx,
        )


def _lookup_staged_overlay_edges(
    con: duckdb.DuckDBPyConnection,
    query_cmp: list[str],
    cmp_to_raw: Mapping[str, str],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    edges_by_uid: dict[str, list[dict[str, Any]]],
    edge_idx: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> None:
    if not query_cmp or not _table_exists(con, "_fused_inc_edges_overlay"):
        return
    eff_idx = edge_idx if edge_idx is not None else {}
    use_cmp = is_ms or bool(src_canon_map)
    ul_sql = "qual_uid_l" if is_ms else "unique_id_l"
    ur_sql = "qual_uid_r" if is_ms else "unique_id_r"
    ul_cmp = _normalize_uid_col_sql(ul_sql, src_canon_map, lower_pfx=True, is_ms=is_ms) if use_cmp else ul_sql
    ur_cmp = _normalize_uid_col_sql(ur_sql, src_canon_map, lower_pfx=True, is_ms=is_ms) if use_cmp else ur_sql
    cmp_set = set(query_cmp)
    q = (
        f"SELECT {ul_sql}, {ur_sql}, {ul_cmp}, {ur_cmp}, CAST(match_weight AS DOUBLE) FROM _fused_inc_edges_overlay "  # noqa: S608
        f"WHERE match_weight IS NOT NULL AND isfinite(CAST(match_weight AS DOUBLE)) "
        f"AND ({ul_cmp} IN (SELECT UNNEST(?::VARCHAR[])) OR {ur_cmp} IN (SELECT UNNEST(?::VARCHAR[])))"
    )
    for ul, ur, ul_c, ur_c, mw in con.execute(q, [query_cmp, query_cmp]).fetchall():
        if (mw_f := _finite_match_weight(mw)) is None:
            continue
        ul_s, ur_s, ul_cs, ur_cs = str(ul), str(ur), str(ul_c), str(ur_c)
        if ul_cs in cmp_set:
            _upsert_edge_link(
                edges_by_uid, cmp_to_raw.get(ul_cs, ul_s), ur_s, mw_f, src_canon_map, is_ms=is_ms, edge_idx=eff_idx
            )
        if ur_cs in cmp_set:
            _upsert_edge_link(
                edges_by_uid, cmp_to_raw.get(ur_cs, ur_s), ul_s, mw_f, src_canon_map, is_ms=is_ms, edge_idx=eff_idx
            )


def _load_staged_rescored_cmp(
    con: duckdb.DuckDBPyConnection, src_canon_map: Mapping[str, str], *, is_ms: bool
) -> set[str]:
    if not _table_exists(con, "_fused_inc_rescored_uids"):
        return set()
    col = "qual_uid" if (is_ms or src_canon_map) else "bare_uid"
    return {
        _uid_cmp_key(str(r[0]), is_ms=is_ms, src_canon_map=src_canon_map)
        for r in con.execute(f"SELECT {col} FROM _fused_inc_rescored_uids").fetchall()  # noqa: S608
        if r[0] is not None
    }


def _scored_edge_uid_exprs(
    edge_cols: AbstractSet[str], q_el: str, q_er: str, src_canon_map: Mapping[str, str], *, is_ms: bool
) -> tuple[str, str, str, str]:
    if is_ms and {"source_dataset_l", "source_dataset_r"} <= edge_cols:
        return (
            _qualify_uid_sql(q_el, "source_dataset_l", src_canon_map),
            _qualify_uid_sql(q_er, "source_dataset_r", src_canon_map),
            _qualify_uid_sql(q_el, "source_dataset_l", src_canon_map, lower_pfx=True),
            _qualify_uid_sql(q_er, "source_dataset_r", src_canon_map, lower_pfx=True),
        )
    if is_ms or src_canon_map:
        return (
            _normalize_uid_col_sql(q_el, src_canon_map, is_ms=is_ms),
            _normalize_uid_col_sql(q_er, src_canon_map, is_ms=is_ms),
            _normalize_uid_col_sql(q_el, src_canon_map, lower_pfx=True, is_ms=is_ms),
            _normalize_uid_col_sql(q_er, src_canon_map, lower_pfx=True, is_ms=is_ms),
        )
    return (
        f"CAST({q_el} AS VARCHAR)",
        f"CAST({q_er} AS VARCHAR)",
        f"CAST({q_el} AS VARCHAR)",
        f"CAST({q_er} AS VARCHAR)",
    )


def _lookup_existing_scored_edges(
    con: duckdb.DuckDBPyConnection,
    existing_edges_table: str,
    query_cmp: list[str],
    cmp_to_raw: Mapping[str, str],
    eff_uid_cols: Sequence[str],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    edges_by_uid: dict[str, list[dict[str, Any]]],
    edge_idx: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> None:
    eff_idx = edge_idx if edge_idx is not None else {}
    if _table_exists(con, existing_edges_table):
        edge_cols_raw = su.describe_cols(con, existing_edges_table)
        edge_cols = {c.lower() for c in edge_cols_raw}
        pref_uid = next(
            (u for u in eff_uid_cols if f"{u.lower()}_l" in edge_cols and f"{u.lower()}_r" in edge_cols), None
        )
        el_col, er_col = (
            su.resolve_pair_id_col(edge_cols_raw, "l", preferred_uid=pref_uid),
            su.resolve_pair_id_col(edge_cols_raw, "r", preferred_uid=pref_uid),
        )
        if el_col and er_col:
            cmp_set = set(query_cmp)
            rescored_cmp = _load_staged_rescored_cmp(con, src_canon_map, is_ms=is_ms)
            ul_sql, ur_sql, ul_cmp, ur_cmp = _scored_edge_uid_exprs(
                edge_cols, su.escape_identifier(el_col), su.escape_identifier(er_col), src_canon_map, is_ms=is_ms
            )
            has_mw = "match_weight" in edge_cols
            mw_sql = "CAST(match_weight AS DOUBLE)" if has_mw else "0.0::DOUBLE"
            mw_guard = "match_weight IS NOT NULL AND isfinite(CAST(match_weight AS DOUBLE)) AND " if has_mw else ""
            q = (
                f"SELECT {ul_sql}, {ur_sql}, {ul_cmp}, {ur_cmp}, {mw_sql} FROM {su.escape_identifier(existing_edges_table)} "  # noqa: S608
                f"WHERE {mw_guard}({ul_cmp} IN (SELECT UNNEST(?::VARCHAR[])) OR {ur_cmp} IN (SELECT UNNEST(?::VARCHAR[])))"
            )
            for ul, ur, ul_c, ur_c, mw in con.execute(q, [query_cmp, query_cmp]).fetchall():
                if (mw_f := _finite_match_weight(mw)) is None:
                    continue
                ul_s, ur_s, ul_cs, ur_cs = str(ul), str(ur), str(ul_c), str(ur_c)
                if rescored_cmp and (ul_cs in rescored_cmp or ur_cs in rescored_cmp):
                    continue
                if ul_cs in cmp_set:
                    _upsert_edge_link(
                        edges_by_uid,
                        cmp_to_raw.get(ul_cs, ul_s),
                        ur_s,
                        mw_f,
                        src_canon_map,
                        is_ms=is_ms,
                        keep_max=True,
                        edge_idx=eff_idx,
                    )
                if ur_cs in cmp_set:
                    _upsert_edge_link(
                        edges_by_uid,
                        cmp_to_raw.get(ur_cs, ur_s),
                        ul_s,
                        mw_f,
                        src_canon_map,
                        is_ms=is_ms,
                        keep_max=True,
                        edge_idx=eff_idx,
                    )
    _lookup_staged_overlay_edges(
        con, query_cmp, cmp_to_raw, src_canon_map, is_ms=is_ms, edges_by_uid=edges_by_uid, edge_idx=eff_idx
    )


def _collect_explicit_rescored_links(
    new_records: Sequence[dict[str, Any]],
    eff_uid_cols: Sequence[str],
    src_uid_map: Mapping[str, str],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    scored_rows_out: list[tuple[str, str, str, str, str, str, float, float]] | None,
    rescored_uids_out: list[tuple[str, str]] | None,
) -> None:
    for r in new_records:
        if (
            not isinstance(r.get("candidate_links"), list)
            or (u := _extract_uid(r, eff_uid_cols, source_uid_map=src_uid_map, source_canon_map=src_canon_map)) is None
        ):
            continue
        r_u = str(u)
        src_u, bare_u = _bridge_src_and_bare_uid(r_u, r, src_canon_map, is_ms=is_ms)
        q_u = _qualify_uid(r_u, _ci_get(r, "source_dataset"), is_ms, src_canon_map)
        if rescored_uids_out is not None:
            rescored_uids_out.append((q_u, bare_u))
        if scored_rows_out is None:
            continue
        for lnk in r.get("candidate_links") or ():
            if (t_norm := _resolved_target_uid(lnk, is_ms, src_canon_map)) is None or _uid_cmp_key(
                t_norm, is_ms=is_ms, src_canon_map=src_canon_map
            ) == _uid_cmp_key(q_u, is_ms=is_ms, src_canon_map=src_canon_map):
                continue
            if (mw_f := _finite_match_weight(lnk.get("match_weight"))) is None:
                continue
            mp_f = _match_weight_to_prob(mw_f)
            t_src = _strip_src_pfx(
                str(
                    _ci_get(lnk, "target_source_dataset", "source_dataset")
                    or (t_norm.split(":", 1)[0] if is_ms and ":" in t_norm else src_u)
                )
            )
            t_can = src_canon_map.get(t_src.lower(), t_src)
            t_bare = _bare_from_qualified(t_norm, t_can, t_norm, is_ms=is_ms)
            scored_rows_out.append((src_u, bare_u, q_u, t_can, t_bare, t_norm, mw_f, mp_f))


def _record_needs_splink_scoring(
    rec: dict[str, Any],
    eff_uid_cols: Sequence[str],
    src_uid_map: Mapping[str, str],
    src_canon_map: Mapping[str, str],
    edges_by_uid: Mapping[str, Any],
    skip_cols: AbstractSet[str],
    *,
    force_rescore: bool,
) -> bool:
    if isinstance(rec.get("candidate_links"), list):
        return False
    if (u := _extract_uid(rec, eff_uid_cols, source_uid_map=src_uid_map, source_canon_map=src_canon_map)) is None:
        return False
    if not force_rescore and str(u) in edges_by_uid:
        return False
    return any(k.lower() not in skip_cols and v is not None and str(v).strip() != "" for k, v in rec.items())
