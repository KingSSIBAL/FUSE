"""Outputs cluster listing and detail routes."""

from __future__ import annotations

import contextlib
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Annotated, Any, Literal, cast

import pyarrow as pa
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select

from fused_engine.api.deps import (
    fetch_records_by_uids,
    find_scored_source,
    get_current_store,
    preferred_uid_from_cfg,
    prob,
    verify_token,
)
from fused_engine.api.routers.outputs_export import _resolve_model_and_clusters_table
from fused_engine.cluster.correlation import MAX_KTRUSS_EDGES, MAX_KTRUSS_NODES, compute_cluster_topology_diagnostics
from fused_engine.cluster.incremental import _clusters_uid_sql, _configured_source_canon_map
from fused_engine.cluster.runner import resolve_clusters_uid_col
from fused_engine.export import execute_clusters_export_job as execute_clusters_export_job
from fused_engine.export import intra_cluster_weights_cte_sql, is_multisource_clusters, scored_pair_info
from fused_engine.schemas.review_outputs import (
    ClusterDetailResponse,
    ClusterSummaryItem,
    ClusterTombstoneItem,
    DriftTelemetrySummary,
    TombstonesResponse,
)
from fused_engine.sqlutil import (
    canonical_source_name,
    describe_cols,
    escape_identifier,
    project_select_sql,
    resolve_input_tables,
    resolve_link_type,
    resolve_pair_id_col,
    table_exists,
)
from fused_engine.storage.models import ClusterTombstone
from fused_engine.storage.store import ProjectStore

router = APIRouter(tags=["Outputs"], dependencies=[Depends(verify_token)])
_resolve_clusters_uid_col = resolve_clusters_uid_col
_is_multisource_clusters = is_multisource_clusters
_scored_pair_info = scored_pair_info
_intra_cluster_weights_cte_sql = intra_cluster_weights_cte_sql


def _resolve_clusters_context(
    con: Any, store: ProjectStore, model_version: str | None = None
) -> tuple[str | None, float, str | None, dict[str, Any], int]:
    cfg = store.read_config()
    found_ver, threshold, tbl, clean_req, hb_cutoff = _resolve_model_and_clusters_table(con, store, cfg, model_version)
    eff_ver = found_ver or clean_req
    return tbl, threshold, find_scored_source(store, eff_ver, fallback_any=clean_req is None), cfg, hb_cutoff


def _build_scored_clusters_query(
    q_tbl: str,
    q_c_uid: str,
    m_uid: str,
    weights_cte: str,
    *,
    hb_cutoff: int,
    threshold: float,
    limit: int,
    offset: int,
    min_density: float | None,
) -> tuple[str, list[float]]:
    hb_edge_cutoff = max(5000, hb_cutoff * 10)
    filter_density = min_density is not None and min_density > 0.0
    cte_limit = "" if filter_density else f" ORDER BY size DESC, cluster_id LIMIT {int(limit)} OFFSET {int(offset)}"
    density_expr = "CASE WHEN tc.size <= 1 THEN 1.0::DOUBLE ELSE LEAST(1.0::DOUBLE, (2.0 * COALESCE(ec.edge_cnt, 0.0)) / (tc.size::DOUBLE * (tc.size - 1)::DOUBLE)) END"
    base_ctes = (
        f"WITH top_clusters AS (SELECT CAST(cluster_id AS VARCHAR) AS cluster_id, COUNT(*)::INT AS size, CAST(MIN({q_c_uid}) AS VARCHAR) AS canonical_label FROM {q_tbl} GROUP BY cluster_id{cte_limit}), "  # noqa: S608
        f"members AS (SELECT CAST(c.cluster_id AS VARCHAR) AS cluster_id, {m_uid} AS uid FROM {q_tbl} c JOIN top_clusters tc ON CAST(c.cluster_id AS VARCHAR) = tc.cluster_id WHERE tc.size > 1), "
        f"{weights_cte}"
    )
    select_body = (
        f"SELECT tc.cluster_id, tc.size, {density_expr} AS density, "  # noqa: S608
        f"(tc.size > {hb_cutoff} OR COALESCE(ec.edge_cnt, 0) > {hb_edge_cutoff}) AS is_oversized_hairball, "
        f"tc.canonical_label, ec.min_weight, ec.max_weight, ec.mean_weight "
        f"FROM top_clusters tc LEFT JOIN edge_counts ec ON tc.cluster_id = ec.cluster_id"
    )
    if min_density is not None and min_density > 0.0:
        sql = f"{base_ctes}, scored_clusters AS ({select_body}) SELECT cluster_id, size, density, is_oversized_hairball, canonical_label, min_weight, max_weight, mean_weight FROM scored_clusters WHERE density >= ? ORDER BY size DESC, cluster_id LIMIT {int(limit)} OFFSET {int(offset)}"  # noqa: S608
        return sql, [threshold, float(min_density)]
    return f"{base_ctes} {select_body} ORDER BY tc.size DESC, tc.cluster_id", [threshold]


def _page_edge_prob_sql(p_cols: Sequence[str]) -> tuple[str | None, str]:
    col_low = {c.lower(): c for c in p_cols}
    mw_col, mp_col = col_low.get("match_weight"), col_low.get("match_probability")
    if mp_col and mw_col:
        return (
            mw_col,
            f"LEAST(1.0, GREATEST(0.0, COALESCE(CAST(s.{escape_identifier(mp_col)} AS DOUBLE), 1.0 / (1.0 + POW(2.0, -COALESCE(CAST(s.{escape_identifier(mw_col)} AS DOUBLE), 0.0))))))",
        )
    if mp_col:
        return None, f"LEAST(1.0, GREATEST(0.0, COALESCE(CAST(s.{escape_identifier(mp_col)} AS DOUBLE), 0.5)))"
    if mw_col:
        return mw_col, f"1.0 / (1.0 + POW(2.0, -COALESCE(CAST(s.{escape_identifier(mw_col)} AS DOUBLE), 0.0)))"
    return None, "1.0::DOUBLE"


def _classify_page_topology_rows(rows: list[dict[str, Any]]) -> dict[str, int]:
    elig_sizes: dict[str, int] = {}
    for r in rows:
        sz = int(r.get("size") or 0)
        if sz <= 1:
            r["is_ktruss_hairball"], r["maxst_bottleneck_confidence"] = False, 1.0
        elif bool(r.get("is_oversized_hairball")) or sz > MAX_KTRUSS_NODES:
            r["is_ktruss_hairball"], r["maxst_bottleneck_confidence"] = True, 0.0
        else:
            elig_sizes[str(r["cluster_id"])] = sz
    return elig_sizes


def _enrich_page_cluster_topology(
    con: Any,
    rows: list[dict[str, Any]],
    q_tbl: str,
    m_uid: str,
    sp_info: tuple[list[str], str, str, str],
    threshold: float,
) -> None:
    elig_sizes = _classify_page_topology_rows(rows)
    if not elig_sizes:
        return
    p_cols, sp_ref, sp_l, sp_r = sp_info
    mw_col, mp_sql = _page_edge_prob_sql(p_cols)
    mw_where = f"COALESCE(CAST(s.{escape_identifier(mw_col)} AS DOUBLE), 0.0) >= ? AND " if mw_col else ""
    q = (
        f"WITH page_members AS (SELECT CAST(c.cluster_id AS VARCHAR) AS cid, {m_uid} AS uid FROM {q_tbl} c WHERE CAST(c.cluster_id AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[]))) "  # noqa: S608
        f"SELECT m1.cid, CAST({sp_l} AS VARCHAR), CAST({sp_r} AS VARCHAR), {mp_sql}::DOUBLE "
        f"FROM {sp_ref} s JOIN page_members m1 ON {sp_l} = m1.uid JOIN page_members m2 ON {sp_r} = m2.uid AND m1.cid = m2.cid "
        f"WHERE {mw_where}{sp_l} != {sp_r}"
    )
    params: list[Any] = [list(elig_sizes), threshold] if mw_col else [list(elig_sizes)]
    edges_by_cid: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
    for cid_r, ul, ur, mp in con.execute(q, params).fetchall():
        edges_by_cid[str(cid_r)].append((str(ul), str(ur), float(mp) if mp is not None else 0.0))
    for r in rows:
        if (cid := str(r["cluster_id"])) in elig_sizes:
            r["is_ktruss_hairball"], r["maxst_bottleneck_confidence"] = compute_cluster_topology_diagnostics(
                elig_sizes[cid], edges_by_cid.get(cid, [])
            )


@router.get("/outputs/clusters", response_model=list[ClusterSummaryItem])
def list_clusters(
    limit: Annotated[int, Query(ge=1, le=5000)] = 500,
    model_version: Annotated[str | None, Query()] = None,
    offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0,
    min_density: Annotated[float | None, Query(ge=0.0, le=1.0)] = None,
    store: ProjectStore = Depends(get_current_store),
) -> list[ClusterSummaryItem]:
    try:
        with contextlib.closing(store.get_duckdb_cursor()) as con:
            tbl, threshold, scored_src, cfg, hb_cutoff = _resolve_clusters_context(con, store, model_version)
            if tbl is None:
                return []
            q_tbl = escape_identifier(tbl)
            c_uid_col = _resolve_clusters_uid_col(con, tbl, cfg)
            q_c_uid = escape_identifier(c_uid_col)
            use_comp = _is_multisource_clusters(con, tbl, cfg, scored_src=scored_src)
            src_canon_map = _configured_source_canon_map(cfg) if use_comp else None
            pref_uid = preferred_uid_from_cfg(cfg) or c_uid_col
            if (
                sp_info := _scored_pair_info(
                    con, use_comp, scored_src=scored_src, preferred_uid=pref_uid, source_canon_map=src_canon_map
                )
            ) is None:
                raw_unscored = (
                    con.sql(
                        f"SELECT CAST(cluster_id AS VARCHAR) AS cluster_id, COUNT(*)::INT AS size, 1.0::DOUBLE AS density, (COUNT(*) > {hb_cutoff}) AS is_oversized_hairball, CAST(MIN({q_c_uid}) AS VARCHAR) AS canonical_label, NULL::DOUBLE AS min_weight, NULL::DOUBLE AS max_weight, NULL::DOUBLE AS mean_weight FROM {q_tbl} GROUP BY cluster_id ORDER BY size DESC, cluster_id LIMIT {int(limit)} OFFSET {int(offset)}"  # noqa: S608
                    )
                    .to_arrow_table()
                    .to_pylist()
                )
                return [ClusterSummaryItem.model_validate(r) for r in raw_unscored]
            m_uid = _clusters_uid_sql(
                {c.lower() for c in describe_cols(con, tbl)},
                alias="c",
                is_ms=use_comp,
                source_canon_map=src_canon_map,
                lower_pfx=True,
                uid_col=c_uid_col,
            )
            sql, params = _build_scored_clusters_query(
                q_tbl,
                q_c_uid,
                m_uid,
                _intra_cluster_weights_cte_sql(sp_info, "?"),
                hb_cutoff=hb_cutoff,
                threshold=threshold,
                limit=limit,
                offset=offset,
                min_density=min_density,
            )
            rows_out = con.execute(sql, params).to_arrow_table().to_pylist()
            _enrich_page_cluster_topology(con, rows_out, q_tbl, m_uid, sp_info, threshold)
            return [ClusterSummaryItem.model_validate(r) for r in rows_out]
    except HTTPException:
        raise
    except Exception as exc:
        raise prob(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "CLUSTER_QUERY_FAILED",
            f"Failed to list clusters: {exc}",
            "Verify that DuckDB cluster and scored pairs tables are intact.",
        ) from exc


def _split_cluster_rec_uid(
    raw_u: str, raw_src: Any, *, is_multisource: bool, src_canon_map: Mapping[str, str]
) -> tuple[str, str]:
    canon_vals = {v.lower() for v in src_canon_map.values()}
    if raw_src is not None and (rs := str(raw_src).strip()):
        stripped = canonical_source_name(rs.lower())
        cs = src_canon_map.get(stripped, stripped)
        if ":" in raw_u:
            pfx, rest = raw_u.split(":", 1)
            p_strip = canonical_source_name(pfx.strip().lower())
            if src_canon_map.get(p_strip, p_strip).lower() == cs.lower():
                return cs, rest
        return cs, raw_u
    if is_multisource and ":" in raw_u:
        pfx, rest = raw_u.split(":", 1)
        canon_pfx = canonical_source_name(pfx.strip().lower())
        if not src_canon_map or canon_pfx in src_canon_map or canon_pfx in canon_vals:
            return src_canon_map.get(canon_pfx, canon_pfx), rest
    return "", raw_u


def _resolve_enrich_tables(con: Any, eff_cfg: Mapping[str, Any], eff_srcs: Sequence[Any]) -> dict[str, str]:
    input_tables = resolve_input_tables(con, {**eff_cfg, "link_mode": "link_and_dedupe"})
    for s in eff_srcs:
        if not isinstance(s, Mapping) or not (sn := str(s.get("name") or "").strip()) or sn in input_tables:
            continue
        raw_t = str(s.get("table") or "").strip()
        cands = [c for c in (f"norm_{sn}", f"src_{sn}", raw_t, sn) if c]
        if hit := next((c for c in cands if table_exists(con, c)), None):
            input_tables[sn] = hit
            if raw_t and raw_t != sn and input_tables.get(raw_t) == hit:
                input_tables.pop(raw_t, None)
    return input_tables


def _merge_shadowed_enrich_records(
    con: Any,
    input_tables: Mapping[str, str],
    lookup_uids: list[str],
    eff_cfg: Mapping[str, Any],
    by_key: dict[tuple[str, str], dict[str, Any]],
    by_uid: dict[str, dict[str, Any]],
) -> None:
    shadowed = {
        sk: f"src_{sk}" for sk, sv in input_tables.items() if sv.startswith("norm_") and table_exists(con, f"src_{sk}")
    }
    if not shadowed:
        return
    sb_key, sb_uid, _ = fetch_records_by_uids(con, shadowed, lookup_uids, skip_internal_cols=True, cfg=eff_cfg)
    for sk_pair, sv_row in sb_key.items():
        by_key.setdefault(sk_pair, sv_row)
    for su_key, su_row in sb_uid.items():
        by_uid.setdefault(su_key, su_row)


def _resolve_enriched_source(
    src: str,
    matched: Mapping[str, Any] | None,
    raw_u: str,
    bare_u: str,
    input_tables: Mapping[str, str],
    by_key: Mapping[tuple[str, str], dict[str, Any]],
    src_canon_map: Mapping[str, str],
) -> str:
    if src:
        return src
    if matched is None:
        return ""
    if raw_ms := str(matched.get("source_dataset") or "").strip():
        cs = canonical_source_name(raw_ms.lower())
        return src_canon_map.get(cs, raw_ms)
    for tbl_src in input_tables:
        if by_key.get((tbl_src, raw_u)) is matched or by_key.get((tbl_src, bare_u)) is matched:
            cs = canonical_source_name(tbl_src.strip().lower())
            return src_canon_map.get(cs, tbl_src)
    return next(iter(input_tables), "") if len(input_tables) == 1 else ""


def _enrich_cluster_records(
    con: Any,
    store: ProjectStore,
    records: list[dict[str, Any]],
    *,
    uid_col: str = "unique_id",
    cfg: Mapping[str, Any] | None = None,
    is_multisource: bool | None = None,
) -> list[dict[str, Any]]:
    if not records or len(records[0]) > 3 or not any(r.get(uid_col) is not None for r in records):
        return records
    eff_cfg = dict(cfg if cfg is not None else store.read_config())
    src_canon_map = _configured_source_canon_map(eff_cfg)
    eff_srcs = eff_cfg.get("sources") or ()
    eff_ms = (
        (
            any(bool(r.get("source_dataset")) for r in records)
            or (bool(eff_srcs) and resolve_link_type(eff_cfg, len(eff_srcs)) != "dedupe_only")
        )
        if is_multisource is None
        else is_multisource
    )
    parsed = [
        _split_cluster_rec_uid(
            str(r.get(uid_col, "")), r.get("source_dataset"), is_multisource=eff_ms, src_canon_map=src_canon_map
        )
        for r in records
    ]
    lookup_uids = list(
        dict.fromkeys(
            u
            for r, (src, bare_u) in zip(records, parsed, strict=True)
            if r.get(uid_col) is not None
            for u in (
                (str(r[uid_col]), bare_u, f"{src}:{bare_u}")
                if src and bare_u != str(r[uid_col])
                else (str(r[uid_col]), bare_u)
            )
        )
    )
    input_tables = _resolve_enrich_tables(con, eff_cfg, eff_srcs)
    by_key, by_uid, _ = fetch_records_by_uids(con, input_tables, lookup_uids, skip_internal_cols=True, cfg=eff_cfg)
    _merge_shadowed_enrich_records(con, input_tables, lookup_uids, eff_cfg, by_key, by_uid)
    if not by_uid:
        return records
    by_key_ci: dict[tuple[str, str], dict[str, Any]] = {}
    for (k_src, k_uid), v in by_key.items():
        by_key_ci.setdefault((k_src.lower(), k_uid), v)
        cs = canonical_source_name(str(k_src or "").strip().lower())
        by_key_ci.setdefault((src_canon_map.get(cs, cs).lower(), k_uid), v)
    out: list[dict[str, Any]] = []
    for rec, (src, bare_u) in zip(records, parsed, strict=True):
        raw_u = str(rec.get(uid_col, ""))
        matched = (
            (
                by_key.get((src, bare_u))
                or by_key.get((src, raw_u))
                or by_key_ci.get((src.lower(), bare_u))
                or by_key_ci.get((src.lower(), raw_u))
                or by_uid.get(bare_u)
                or by_uid.get(raw_u)
            )
            if src
            else (by_uid.get(raw_u) or by_uid.get(bare_u))
        )
        extra = {k: v for k, v in (matched or {}).items() if k not in (uid_col, "unique_id", "source_dataset")}
        resolved_src = _resolve_enriched_source(src, matched, raw_u, bare_u, input_tables, by_key, src_canon_map)
        norm_rec = {**rec, **({"source_dataset": resolved_src} if resolved_src else {})}
        out.append({**extra, **norm_rec})
    return out


def _build_cluster_edges_cte(
    con: Any,
    tbl: str,
    cluster_id: str,
    c_uid_col: str,
    *,
    use_comp: bool,
    src_canon_map: Mapping[str, str],
    sp_info: tuple[list[str], str, str, str],
    threshold: float,
) -> tuple[str, list[Any], str | None, str, str, str]:
    p_cols, sp_ref, sp_l, sp_r = sp_info
    q_tbl = escape_identifier(tbl)
    m_uid = _clusters_uid_sql(
        {c.lower() for c in describe_cols(con, tbl)},
        alias="c",
        is_ms=use_comp,
        source_canon_map=src_canon_map,
        lower_pfx=True,
        uid_col=c_uid_col,
    )
    s_proj = ", ".join(f"s.{escape_identifier(c)}" for c in p_cols)
    e_proj = ", ".join(escape_identifier(c) for c in p_cols)
    mw_col = next((c for c in p_cols if c.lower() == "match_weight"), None)
    if mw_col is not None:
        q_mw = escape_identifier(mw_col)
        mw_ord = f"COALESCE(CAST(s.{q_mw} AS DOUBLE), 0.0) DESC, "
        mw_where = f"COALESCE(CAST(s.{q_mw} AS DOUBLE), 0.0) >= ? AND "
        params: list[Any] = [cluster_id, threshold]
        win_sql = f"COUNT(*) OVER ()::INT AS __fuse_cnt, ROUND(MIN(CAST({q_mw} AS DOUBLE)) OVER (), 4) AS __fuse_min_w, ROUND(MAX(CAST({q_mw} AS DOUBLE)) OVER (), 4) AS __fuse_max_w, ROUND(AVG(CAST({q_mw} AS DOUBLE)) OVER (), 4) AS __fuse_mean_w"
        ord_sql = f" ORDER BY COALESCE(CAST({q_mw} AS DOUBLE), 0.0) ASC"
    else:
        mw_ord, mw_where, params = "", "", [cluster_id]
        win_sql = "COUNT(*) OVER ()::INT AS __fuse_cnt, NULL::DOUBLE AS __fuse_min_w, NULL::DOUBLE AS __fuse_max_w, NULL::DOUBLE AS __fuse_mean_w"
        ord_sql = ""
    cte_sql = (
        f"WITH uid_set AS (SELECT DISTINCT {m_uid} AS uid FROM {q_tbl} c WHERE CAST(c.cluster_id AS VARCHAR) = ?), "  # noqa: S608
        f"cluster_edges AS (SELECT {s_proj} FROM {sp_ref} s JOIN uid_set u1 ON {sp_l} = u1.uid JOIN uid_set u2 ON {sp_r} = u2.uid "
        f"WHERE {mw_where}{sp_l} != {sp_r} "
        f"QUALIFY ROW_NUMBER() OVER (PARTITION BY LEAST({sp_l}, {sp_r}), GREATEST({sp_l}, {sp_r}) ORDER BY {mw_ord}{sp_l} ASC, {sp_r} ASC) = 1) "
    )
    return cte_sql, params, mw_col, e_proj, win_sql, ord_sql


def _query_cluster_edges_and_stats(
    con: Any,
    tbl: str,
    cluster_id: str,
    c_uid_col: str,
    *,
    use_comp: bool,
    src_canon_map: Mapping[str, str],
    sp_info: tuple[list[str], str, str, str] | None,
    threshold: float,
) -> tuple[list[dict[str, Any]], int, bool, float | None, float | None, float | None]:
    if sp_info is None:
        return [], 0, False, None, None, None
    p_cols = sp_info[0]
    cte_sql, params, _, e_proj, win_sql, ord_sql = _build_cluster_edges_cte(
        con,
        tbl,
        cluster_id,
        c_uid_col,
        use_comp=use_comp,
        src_canon_map=src_canon_map,
        sp_info=sp_info,
        threshold=threshold,
    )
    arrow_tbl = con.execute(
        f"{cte_sql}SELECT {e_proj}, {win_sql} FROM cluster_edges{ord_sql} LIMIT 1000",  # noqa: S608
        params,
    ).to_arrow_table()
    if arrow_tbl.num_rows == 0:
        return [], 0, False, None, None, None
    n_p = len(p_cols)
    total_edges = int(arrow_tbl.column(n_p)[0].as_py() or 0)
    min_raw, max_raw, mean_raw = (arrow_tbl.column(n_p + i)[0].as_py() for i in (1, 2, 3))
    min_w = float(min_raw) if min_raw is not None else None
    max_w = float(max_raw) if max_raw is not None else None
    mean_w = float(mean_raw) if mean_raw is not None else None
    edges = pa.Table.from_arrays(arrow_tbl.columns[:n_p], schema=pa.schema(list(arrow_tbl.schema)[:n_p])).to_pylist()
    return edges, total_edges, total_edges > 1000, min_w, max_w, mean_w


def _query_cluster_topology_edges(
    con: Any,
    tbl: str,
    cluster_id: str,
    c_uid_col: str,
    *,
    use_comp: bool,
    src_canon_map: Mapping[str, str],
    sp_info: tuple[list[str], str, str, str],
    threshold: float,
) -> list[tuple[str, str, float]]:
    p_cols, sp_ref, sp_l, sp_r = sp_info
    q_tbl = escape_identifier(tbl)
    m_uid = _clusters_uid_sql(
        {c.lower() for c in describe_cols(con, tbl)},
        alias="c",
        is_ms=use_comp,
        source_canon_map=src_canon_map,
        lower_pfx=True,
        uid_col=c_uid_col,
    )
    mw_col, mp_sql = _page_edge_prob_sql(p_cols)
    mw_ord = f"COALESCE(CAST(s.{escape_identifier(mw_col)} AS DOUBLE), 0.0) DESC, " if mw_col else ""
    mw_where = f"COALESCE(CAST(s.{escape_identifier(mw_col)} AS DOUBLE), 0.0) >= ? AND " if mw_col else ""
    params: list[Any] = [cluster_id, threshold] if mw_col else [cluster_id]
    q = (
        f"WITH uid_set AS (SELECT DISTINCT {m_uid} AS uid FROM {q_tbl} c WHERE CAST(c.cluster_id AS VARCHAR) = ?) "  # noqa: S608
        f"SELECT CAST({sp_l} AS VARCHAR), CAST({sp_r} AS VARCHAR), {mp_sql}::DOUBLE "
        f"FROM {sp_ref} s JOIN uid_set u1 ON {sp_l} = u1.uid JOIN uid_set u2 ON {sp_r} = u2.uid "
        f"WHERE {mw_where}{sp_l} != {sp_r} "
        f"QUALIFY ROW_NUMBER() OVER (PARTITION BY LEAST({sp_l}, {sp_r}), GREATEST({sp_l}, {sp_r}) ORDER BY {mw_ord}{sp_l} ASC, {sp_r} ASC) = 1"
    )
    return [
        (str(ul), str(ur), float(mp) if mp is not None else 0.0) for ul, ur, mp in con.execute(q, params).fetchall()
    ]


def _detail_edge_prob(edge: Mapping[str, Any]) -> float:
    raw_mp = edge.get("match_probability")
    if isinstance(raw_mp, (int, float)) and not isinstance(raw_mp, bool):
        mp_f = float(raw_mp)
        if math.isfinite(mp_f):
            return min(1.0, max(0.0, mp_f))
    raw_mw = edge.get("match_weight")
    if isinstance(raw_mw, (int, float)) and not isinstance(raw_mw, bool):
        mw_f = float(raw_mw)
        if math.isfinite(mw_f):
            w = max(-60.0, min(60.0, mw_f))
            return float(1.0 / (1.0 + (2.0 ** (-w))))
    return 0.0


def _canon_detail_src(raw_src: str, src_canon_map: Mapping[str, str] | None) -> str:
    canon = canonical_source_name(raw_src)
    if src_canon_map:
        canon = src_canon_map.get(canon.lower(), canon)
    return canon.lower()


def _qualify_detail_endpoint(
    edge: Mapping[str, Any], side: str, *, uid_col: str | None = None, src_canon_map: Mapping[str, str] | None = None
) -> str:
    raw_uid = edge.get(uid_col) if uid_col else None
    if raw_uid is None or str(raw_uid) == "":
        raw_uid = edge.get(f"unique_id_{side}") or edge.get(f"join_key_{side}")
    uid = str(raw_uid) if raw_uid is not None else ""
    if not uid:
        return ""
    if ":" in uid:
        pfx, rest = uid.split(":", 1)
        return f"{_canon_detail_src(pfx, src_canon_map)}:{rest}"
    src = str(edge.get(f"source_dataset_{side}") or "").strip()
    return f"{_canon_detail_src(src, src_canon_map)}:{uid}" if src else uid


def _compute_detail_topology(
    total_records: int,
    total_edges: int,
    edges: Sequence[Mapping[str, Any]],
    *,
    topo_edges: Sequence[tuple[str, str, float]] | None = None,
    uid_l_col: str | None = None,
    uid_r_col: str | None = None,
    src_canon_map: Mapping[str, str] | None = None,
) -> tuple[bool, float | None]:
    if total_records <= 1:
        return False, 1.0
    if total_records > MAX_KTRUSS_NODES or total_edges > MAX_KTRUSS_EDGES:
        return True, 0.0
    if topo_edges is not None:
        return (False, None) if not topo_edges else compute_cluster_topology_diagnostics(total_records, topo_edges)
    if not edges:
        return False, None
    w_edges: list[tuple[str, str, float]] = []
    for e in edges:
        ul = _qualify_detail_endpoint(e, "l", uid_col=uid_l_col, src_canon_map=src_canon_map)
        ur = _qualify_detail_endpoint(e, "r", uid_col=uid_r_col, src_canon_map=src_canon_map)
        if ul and ur:
            w_edges.append((ul, ur, _detail_edge_prob(e)))
    return compute_cluster_topology_diagnostics(total_records, w_edges)


@router.get("/outputs/clusters/{cluster_id}", response_model=ClusterDetailResponse)
def get_cluster_detail(
    cluster_id: str,
    model_version: Annotated[str | None, Query()] = None,
    store: ProjectStore = Depends(get_current_store),
) -> ClusterDetailResponse:
    try:
        with contextlib.closing(store.get_duckdb_cursor()) as con:
            tbl, threshold, scored_src, cfg, hb_cutoff = _resolve_clusters_context(con, store, model_version)
            if tbl is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Cluster '{cluster_id}' not found.")
            q_tbl = escape_identifier(tbl)
            cnt_row = con.execute(
                f"SELECT COUNT(*)::INT FROM {q_tbl} WHERE CAST(cluster_id AS VARCHAR) = ?",  # noqa: S608
                [cluster_id],
            ).fetchone()
            total_records = int(cnt_row[0]) if cnt_row and cnt_row[0] is not None else 0
            if total_records == 0:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Cluster '{cluster_id}' not found.")
            c_uid_col = _resolve_clusters_uid_col(con, tbl, cfg)
            raw_rows = (
                con.execute(
                    f"{project_select_sql(con, tbl)} WHERE CAST(cluster_id AS VARCHAR) = ? ORDER BY CAST({escape_identifier(c_uid_col)} AS VARCHAR) ASC LIMIT {int(hb_cutoff)}",
                    [cluster_id],
                )
                .to_arrow_table()
                .to_pylist()
            )
            use_comp = _is_multisource_clusters(con, tbl, cfg, scored_src=scored_src)
            src_canon_map = _configured_source_canon_map(cfg) if use_comp else {}
            records = _enrich_cluster_records(con, store, raw_rows, uid_col=c_uid_col, cfg=cfg, is_multisource=use_comp)
            pref_uid = preferred_uid_from_cfg(cfg) or c_uid_col
            sp_info = _scored_pair_info(
                con, use_comp, scored_src=scored_src, preferred_uid=pref_uid, source_canon_map=src_canon_map
            )
            edges, total_edges, edges_trunc, min_w, max_w, mean_w = _query_cluster_edges_and_stats(
                con,
                tbl,
                cluster_id,
                c_uid_col,
                use_comp=use_comp,
                src_canon_map=src_canon_map,
                sp_info=sp_info,
                threshold=threshold,
            )
            uid_l_col = resolve_pair_id_col(sp_info[0], "l", preferred_uid=pref_uid) if sp_info is not None else None
            uid_r_col = resolve_pair_id_col(sp_info[0], "r", preferred_uid=pref_uid) if sp_info is not None else None
            topo_edges = (
                _query_cluster_topology_edges(
                    con,
                    tbl,
                    cluster_id,
                    c_uid_col,
                    use_comp=use_comp,
                    src_canon_map=src_canon_map,
                    sp_info=sp_info,
                    threshold=threshold,
                )
                if (
                    edges_trunc
                    and sp_info is not None
                    and 1 < total_records <= MAX_KTRUSS_NODES
                    and total_edges <= MAX_KTRUSS_EDGES
                )
                else None
            )
            is_khb, maxst_conf = _compute_detail_topology(
                total_records,
                total_edges,
                edges,
                topo_edges=topo_edges,
                uid_l_col=uid_l_col,
                uid_r_col=uid_r_col,
                src_canon_map=src_canon_map,
            )
            return ClusterDetailResponse(
                cluster_id=cluster_id,
                records=records,
                edges=edges,
                total_records=total_records,
                total_edges=total_edges,
                records_truncated=total_records > hb_cutoff,
                edges_truncated=edges_trunc,
                is_ktruss_hairball=is_khb,
                maxst_bottleneck_confidence=maxst_conf,
                min_weight=min_w,
                max_weight=max_w,
                mean_weight=mean_w,
            )
    except HTTPException:
        raise
    except Exception as exc:
        raise prob(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "CLUSTER_QUERY_FAILED",
            f"Failed to retrieve cluster '{cluster_id}': {exc}",
            "Verify that DuckDB cluster and scored pairs tables are intact.",
        ) from exc


def _load_active_drift_telemetry(store: ProjectStore) -> DriftTelemetrySummary | None:
    mv = store.get_active_or_latest_model()
    if mv is None or not isinstance(mv.metrics_json, Mapping):
        return None
    raw = mv.metrics_json.get("drift_telemetry")
    if not isinstance(raw, Mapping):
        return None
    return DriftTelemetrySummary.model_validate(raw)


@router.get("/outputs/tombstones", response_model=TombstonesResponse)
def list_tombstones(
    batch_id: Annotated[str | None, Query()] = None,
    event_type: Annotated[Literal["merge", "split", "retire"] | None, Query()] = None,
    old_cluster_id: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=2000)] = 200,
    offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0,
    store: ProjectStore = Depends(get_current_store),
) -> TombstonesResponse:
    with store.get_sqlite_session() as session:
        stmt = select(ClusterTombstone)
        cnt_stmt = select(func.count(ClusterTombstone.id))
        if batch_id:
            stmt = stmt.where(ClusterTombstone.batch_id == batch_id)
            cnt_stmt = cnt_stmt.where(ClusterTombstone.batch_id == batch_id)
        if event_type:
            stmt = stmt.where(ClusterTombstone.event_type == event_type)
            cnt_stmt = cnt_stmt.where(ClusterTombstone.event_type == event_type)
        if old_cluster_id:
            stmt = stmt.where(ClusterTombstone.old_cluster_id == old_cluster_id)
            cnt_stmt = cnt_stmt.where(ClusterTombstone.old_cluster_id == old_cluster_id)
        total = int(session.scalar(cnt_stmt) or 0)
        rows = session.scalars(stmt.order_by(ClusterTombstone.id.desc()).limit(limit).offset(offset)).all()
        items = [
            ClusterTombstoneItem(
                id=int(r.id),
                old_cluster_id=str(r.old_cluster_id),
                new_cluster_id=str(r.new_cluster_id) if r.new_cluster_id is not None else None,
                event_type=cast("Literal['merge', 'split', 'retire']", str(r.event_type)),
                batch_id=str(r.batch_id),
                created_at=(
                    dt.isoformat()
                    if (dt := cast("datetime | None", r.created_at)) is not None
                    else datetime.now(UTC).isoformat()
                ),
            )
            for r in rows
        ]
    return TombstonesResponse(items=items, total=total, drift_telemetry=_load_active_drift_telemetry(store))
