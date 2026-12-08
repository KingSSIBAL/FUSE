"""Outputs cluster listing, detail, and tombstone routes."""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Annotated, Literal, cast

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select

from fused_engine.api.deps import get_current_store, prob, verify_token
from fused_engine.api.routers.outputs_clusters.enrich import _enrich_cluster_records
from fused_engine.api.routers.outputs_clusters.queries import (
    _build_scored_clusters_query,
    _compute_detail_topology,
    _enrich_page_cluster_topology,
    _query_cluster_edges_and_stats,
    _query_cluster_topology_edges,
    _resolve_clusters_context,
)
from fused_engine.cluster.correlation import MAX_KTRUSS_EDGES, MAX_KTRUSS_NODES
from fused_engine.cluster.incremental import _clusters_uid_sql, _configured_source_canon_map
from fused_engine.cluster.runner import resolve_clusters_uid_col
from fused_engine.export import intra_cluster_weights_cte_sql, is_multisource_clusters, scored_pair_info
from fused_engine.schemas.review_outputs import (
    ClusterDetailResponse,
    ClusterSummaryItem,
    ClusterTombstoneItem,
    DriftTelemetrySummary,
    TombstonesResponse,
)
from fused_engine.sqlutil import (
    describe_cols,
    escape_identifier,
    preferred_uid_from_cfg,
    project_select_sql,
    resolve_pair_id_col,
    resolve_project_seed,
)
from fused_engine.storage.models import ClusterTombstone
from fused_engine.storage.store import ProjectStore

router = APIRouter(tags=["Outputs"], dependencies=[Depends(verify_token)])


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
            c_uid_col = resolve_clusters_uid_col(con, tbl, cfg)
            q_c_uid = escape_identifier(c_uid_col)
            use_comp = is_multisource_clusters(con, tbl, cfg, scored_src=scored_src)
            src_canon_map = _configured_source_canon_map(cfg) if use_comp else None
            pref_uid = preferred_uid_from_cfg(cfg) or c_uid_col
            if (
                sp_info := scored_pair_info(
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
                intra_cluster_weights_cte_sql(sp_info, "?"),
                hb_cutoff=hb_cutoff,
                threshold=threshold,
                limit=limit,
                offset=offset,
                min_density=min_density,
            )
            rows_out = con.execute(sql, params).to_arrow_table().to_pylist()
            _enrich_page_cluster_topology(
                con, rows_out, q_tbl, m_uid, sp_info, threshold, seed=resolve_project_seed(cfg)
            )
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
            c_uid_col = resolve_clusters_uid_col(con, tbl, cfg)
            raw_rows = (
                con.execute(
                    f"{project_select_sql(con, tbl)} WHERE CAST(cluster_id AS VARCHAR) = ? ORDER BY CAST({escape_identifier(c_uid_col)} AS VARCHAR) ASC LIMIT {int(hb_cutoff)}",
                    [cluster_id],
                )
                .to_arrow_table()
                .to_pylist()
            )
            use_comp = is_multisource_clusters(con, tbl, cfg, scored_src=scored_src)
            src_canon_map = _configured_source_canon_map(cfg) if use_comp else {}
            records = _enrich_cluster_records(con, store, raw_rows, uid_col=c_uid_col, cfg=cfg, is_multisource=use_comp)
            pref_uid = preferred_uid_from_cfg(cfg) or c_uid_col
            sp_info = scored_pair_info(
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
                preferred_uid=pref_uid,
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
                seed=resolve_project_seed(cfg),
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
    # Strip internal E-C2ST monitor continuation state (theta/bias/means/scales/ref_offset) before public schema validation.
    summary = {k: v for k, v in raw.items() if k in DriftTelemetrySummary.model_fields}
    return DriftTelemetrySummary.model_validate(summary)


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
