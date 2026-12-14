"""Incremental match model resolution, batch execution, and job telemetry helpers."""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from fastapi import status
from sqlalchemy.orm.attributes import flag_modified

from fused_engine.api.deps import prob
from fused_engine.api.routers.outputs_export.delta_stage import DeltaSourceSession, open_delta_relation
from fused_engine.cluster.incremental import _should_mount_active_clusters
from fused_engine.cluster.runner import (
    match_incremental_subgraph,
    persist_incremental_results,
    rollback_incremental_staging,
)
from fused_engine.logging import _format_utc_z
from fused_engine.sqlutil import (
    SAFE_IDENTIFIER_REGEX,
    canonical_source_name,
    describe_cols,
    escape_identifier,
    project_select_sql,
    resolve_active_clusters_table,
    sql_str,
    table_exists,
)
from fused_engine.storage.database import retriable_uow
from fused_engine.storage.models import (
    Job,
    Meta,
    ModelVersion,
    canonical_model_version_id,
    resolve_model_version,
    version_variants,
)
from fused_engine.storage.store import ProjectStore, find_scored_parquets

if TYPE_CHECKING:
    from fused_engine.api.deps import DuckCon
    from fused_engine.schemas import IncrementalMatchRequest
    from fused_engine.schemas.common import JobContext


INCREMENTAL_BATCH_SIZE = 10_000


def _pkg_attr(name: str, default: Any) -> Any:
    pkg = sys.modules.get("fused_engine.api.routers.outputs_export")
    return getattr(pkg, name, default) if pkg is not None else default


def _parse_cutoff(val: Any) -> int | None:
    if isinstance(val, int) and not isinstance(val, bool) and val >= 1:
        return val
    if isinstance(val, str) and (s := val.strip()).isascii() and s.isdigit() and int(s) >= 1:
        return int(s)
    return None


def _mv_cutoff(mv: ModelVersion | None) -> int | None:
    if mv is None or not isinstance(mj := mv.metrics_json, Mapping):
        return None
    cm = mj.get("cluster_metrics")
    return _parse_cutoff(mj.get("hairball_node_cutoff")) or (
        _parse_cutoff(cm.get("hairball_node_cutoff")) if isinstance(cm, Mapping) else None
    )


def _tally_incremental_batch(inc_res: Mapping[str, Any], all_bridges: list[dict[str, Any]]) -> tuple[int, int, int]:
    statuses = [r.get("status") for r in inc_res.get("assigned", ())]
    bridges = inc_res.get("bridges_queued", [])
    all_bridges.extend(bridges)
    return sum(s == "joined" for s in statuses), sum(s == "singleton" for s in statuses), len(bridges)


def _resolve_incremental_uid_col(cols: list[str], cfg: dict[str, Any], source_name: str) -> str:
    cm = {c.lower(): c for c in cols}
    srcs = [s for s in (cfg.get("sources") or ()) if isinstance(s, dict)]
    canon = canonical_source_name(source_name)
    src_u = next(
        (
            s.get("unique_id_col")
            for s in srcs
            if s.get("unique_id_col")
            and canon in {canonical_source_name(str(s[k])) for k in ("name", "alias") if s.get(k)}
        ),
        None,
    )
    uids = {str(s["unique_id_col"]).strip() for s in srcs if s.get("unique_id_col") and str(s["unique_id_col"]).strip()}
    shared_u = next(iter(uids)) if len(uids) == 1 else None
    for cand in (src_u, shared_u, cfg.get("unique_id_column_name")):
        if cand and (hit := cm.get(str(cand).strip().lower())):
            return hit
    return cm.get("unique_id") or cm.get("id") or "unique_id"


@retriable_uow()
def _lookup_model_version(
    store: ProjectStore, target_mv: str, req_mv: str | None
) -> tuple[str | None, float, int | None]:
    with store.get_sqlite_session() as s:
        mv = resolve_model_version(s, target_mv) if target_mv else None
        if mv is None and not req_mv:
            mv = resolve_model_version(s, None, fallback_active=True)
        if mv is not None:
            return mv.version, float(mv.threshold_weight), _mv_cutoff(mv)
    return None, 0.0, None


def _has_versioned_clusters(con: DuckCon) -> bool:
    return (
        con.execute(
            "SELECT 1 FROM information_schema.tables WHERE table_schema = 'main' AND regexp_matches(table_name, '^clusters_v[0-9]+$') LIMIT 1"
        ).fetchone()
        is not None
    )


def _find_versioned_clusters_table(con: DuckCon, ver: str) -> str | None:
    return next(
        (
            t
            for v in version_variants(ver)
            if SAFE_IDENTIFIER_REGEX.match(t := f"clusters_{v}") and table_exists(con, t)
        ),
        None,
    )


def _resolve_model_and_clusters_table(
    con: DuckCon, store: ProjectStore, cfg: Mapping[str, Any], model_version: str | None, *, require_fresh: bool = False
) -> tuple[str | None, float, str | None, str | None, int]:
    req_mv = model_version.strip() or None if isinstance(model_version, str) else None
    target_mv = req_mv or str(cfg.get("active_model_version") or "").strip()
    found_ver, threshold, mv_cut = _lookup_model_version(store, target_mv, req_mv)
    hb_cutoff = mv_cut or _parse_cutoff(cfg.get("hairball_node_cutoff")) or 500
    eff_ver = found_ver or target_mv or None
    ver_tbl = _find_versioned_clusters_table(con, eff_ver) if eff_ver else None
    if require_fresh and eff_ver and ver_tbl is None and _has_versioned_clusters(con):
        raise prob(
            status.HTTP_409_CONFLICT,
            "CLUSTERS_STALE_FOR_MODEL",
            f"Clusters for model version '{eff_ver}' have not been generated yet.",
            "Run clustering for the active model version before incremental matching.",
        )
    if req_mv:
        tbl = (
            ver_tbl
            if ver_tbl is not None
            else (None if _has_versioned_clusters(con) else resolve_active_clusters_table(con))
        )
    else:
        tbl = resolve_active_clusters_table(con)
        if tbl != "clusters" and ver_tbl is not None:
            tbl = ver_tbl
    return found_ver, threshold, tbl, req_mv, hb_cutoff


def _resolve_incremental_model(
    con: DuckCon, store: ProjectStore, cfg: Mapping[str, Any], req_mv: str
) -> tuple[str, float, str]:
    found_ver, threshold_w, tbl, clean_req, _ = _resolve_model_and_clusters_table(
        con, store, cfg, req_mv, require_fresh=True
    )
    if clean_req and found_ver is None and store.get_active_or_latest_model() is not None:
        raise prob(
            status.HTTP_404_NOT_FOUND,
            "MODEL_NOT_FOUND",
            f"Model version '{clean_req}' not found.",
            "Specify an existing model version or omit model_version.",
        )
    model_ver = found_ver or canonical_model_version_id(
        clean_req or str(cfg.get("active_model_version") or "").strip() or "v0001"
    )
    fallback_tbl = (
        (cand if SAFE_IDENTIFIER_REGEX.match(cand := f"clusters_{model_ver}") else "clusters")
        if clean_req
        else "clusters"
    )
    return model_ver, threshold_w, tbl or fallback_tbl


def _resolve_incremental_edges_table(con: DuckCon, store: ProjectStore, clusters_tbl: str, model_ver: str) -> str:
    for v in version_variants(model_ver):
        if SAFE_IDENTIFIER_REGEX.match(cand := f"scored_{v}") and table_exists(con, cand):
            return cand
    if _should_mount_active_clusters(store, clusters_tbl, model_ver):
        return "scored_pairs"
    cand_ver = f"scored_{canonical_model_version_id(model_ver)}"
    if not SAFE_IDENTIFIER_REGEX.match(cand_ver):
        return "scored_pairs"
    if pqs := find_scored_parquets(store, model_ver, fallback_any=False):
        con.execute(
            f"CREATE OR REPLACE VIEW {escape_identifier(cand_ver)} AS SELECT * FROM read_parquet([{', '.join(sql_str(p.resolve()) for p in pqs)}], union_by_name=true)"  # noqa: S608
        )
    return cand_ver


def _mark_stages_stale(session: Any, stages: Sequence[str], reason: str) -> None:
    if (meta := session.get(Meta, 1)) is None:
        return
    state = dict(meta.stage_state_json or {})
    now_iso = _format_utc_z()
    mutated = False
    for st_name in stages:
        if isinstance(cur := state.get(st_name), Mapping) and cur.get("status") == "done":
            state[st_name] = {**cur, "status": "stale", "stale_reason": reason, "stale_since": now_iso}
            mutated = True
    if mutated:
        meta.stage_state_json = state
        meta.updated_at = datetime.now(UTC)
        flag_modified(meta, "stage_state_json")
        session.add(meta)


@retriable_uow()
def _save_incremental_job_stats(
    store: ProjectStore,
    job_id: str,
    total_ingested: int,
    directly_attached: int,
    new_singletons: int,
    bridge_items_queued: int,
    *,
    model_version: str | None = None,
) -> None:
    with store.get_sqlite_session() as sess:
        if (job_obj := sess.get(Job, job_id)) is not None:
            extra = {"model_version": model_version} if model_version else {}
            job_obj.params_json = {
                **(job_obj.params_json or {}),
                **extra,
                "new_records_ingested": total_ingested,
                "directly_attached": directly_attached,
                "new_singletons": new_singletons,
                "bridge_items_queued": bridge_items_queued,
            }
            sess.add(job_obj)
        _mark_stages_stale(sess, ("export", "dashboard"), "Cluster assignments updated by incremental matching")
        sess.commit()


def _normalize_chunk_records(
    chunk: Sequence[Any], cols: list[str], uid_col: str, source_name: str, offset: int
) -> list[dict[str, Any]]:
    records = [dict(zip(cols, r, strict=False)) for r in chunk]
    for idx, rec in enumerate(records, start=offset):
        if "unique_id" not in rec or rec["unique_id"] is None:
            uid_val = rec.get(uid_col)
            if uid_val is None:
                uid_val = rec.get("id", rec.get("__row"))
            rec["unique_id"] = uid_val if uid_val is not None else f"inc_{source_name}_{idx + 1}"
        if uid_col in rec and rec[uid_col] is None:
            rec[uid_col] = rec["unique_id"]
        rec.setdefault("source_dataset", source_name)
    return records


def _existing_stage_row_offset(con: DuckCon, stage: DeltaSourceSession | None) -> int:
    if stage is None or not stage.bak_ref or not table_exists(con, stage.bak_ref):
        return 0
    row = con.execute(f"SELECT COUNT(*) FROM {escape_identifier(stage.bak_ref)}").fetchone()  # noqa: S608
    return int(row[0]) if row and row[0] else 0


def _run_incremental_batches(
    ctx: JobContext,
    con: DuckCon,
    store: ProjectStore,
    rel: Any,
    cols: list[str],
    uid_col: str,
    req: IncrementalMatchRequest,
    *,
    clusters_tbl: str,
    threshold_w: float,
    model_ver: str,
    stage: DeltaSourceSession | None,
    force_rescore: bool = False,
) -> tuple[int, int, int, int]:
    match_fn = _pkg_attr("match_incremental_subgraph", match_incremental_subgraph)
    persist_fn = _pkg_attr("persist_incremental_results", persist_incremental_results)
    total_ingested = 0
    directly_attached = 0
    new_singletons = 0
    bridge_items_queued = 0
    all_bridges: list[dict[str, Any]] = []
    has_records = False
    base_offset = _existing_stage_row_offset(con, stage)
    edges_tbl = _resolve_incremental_edges_table(con, store, clusters_tbl, model_ver)
    while rel is not None and (chunk := rel.fetchmany(INCREMENTAL_BATCH_SIZE)):
        ctx.check_cancelled()
        has_records = True
        chunk_records = _normalize_chunk_records(chunk, cols, uid_col, req.source_name, base_offset + total_ingested)
        total_ingested += len(chunk_records)
        inc_out = match_fn(
            con,
            store,
            chunk_records,
            clusters_table=clusters_tbl,
            existing_edges_table=edges_tbl,
            threshold_weight=threshold_w,
            model_version=model_ver,
            persist=False,
            job_id=ctx.job_id,
            force_rescore=force_rescore,
        )
        att, sng, br_cnt = _tally_incremental_batch(inc_out, all_bridges)
        directly_attached += att
        new_singletons += sng
        bridge_items_queued += br_cnt
        if stage is not None:
            stage.append_chunk(con, chunk_records)
    ctx.check_cancelled()
    if not has_records:
        att, sng, br_cnt = _tally_incremental_batch(
            match_fn(
                con,
                store,
                [],
                clusters_table=clusters_tbl,
                existing_edges_table=edges_tbl,
                threshold_weight=threshold_w,
                model_version=model_ver,
                persist=False,
                job_id=ctx.job_id,
            ),
            all_bridges,
        )
        directly_attached += att
        new_singletons += sng
        bridge_items_queued += br_cnt
    on_commit = (lambda: stage.commit(con)) if (stage is not None and has_records) else None
    persist_fn(
        con,
        store,
        [],
        all_bridges,
        clusters_table=clusters_tbl,
        existing_edges_table=edges_tbl,
        model_version=model_ver,
        total_records=total_ingested,
        job_id=ctx.job_id,
        on_commit=on_commit,
    )
    return total_ingested, directly_attached, new_singletons, bridge_items_queued


def _execute_incremental_job(ctx: JobContext, store: ProjectStore, req: IncrementalMatchRequest) -> None:
    ctx.report_progress(0, 100)
    con = ctx.get_duckdb_cursor()
    read_con = ctx.get_duckdb_cursor()
    tbl = f"src_{req.source_name}"
    clusters_tbl = "clusters"
    model_ver = "v0001"
    stage: DeltaSourceSession | None = None
    with contextlib.ExitStack() as stack:
        try:
            ctx.check_cancelled()
            cfg = store.read_config()
            model_ver, threshold_w, clusters_tbl = _resolve_incremental_model(
                con, store, cfg, (req.model_version or "").strip()
            )
            has_file = bool(req.file_path.strip())
            if has_file or not table_exists(read_con, tbl):
                rel = stack.enter_context(open_delta_relation(read_con, store, req.file_path))
                cols = list(rel.columns) if rel is not None else []
                uid_col = _resolve_incremental_uid_col(cols, cfg, req.source_name)
                if has_file and rel is not None:
                    stage = DeltaSourceSession(
                        store,
                        req.source_name,
                        uid_col,
                        req.file_path,
                        [(str(c), str(t)) for c, t in zip(cols, rel.types, strict=False)],
                    )
                    stage.snapshot(con)
            else:
                cols = describe_cols(read_con, tbl)
                rel = read_con.sql(project_select_sql(read_con, tbl))
                uid_col = _resolve_incremental_uid_col(cols, cfg, req.source_name)
            total_ingested, directly_attached, new_singletons, bridge_items_queued = _run_incremental_batches(
                ctx,
                con,
                store,
                rel,
                cols,
                uid_col,
                req,
                clusters_tbl=clusters_tbl,
                threshold_w=threshold_w,
                model_ver=model_ver,
                stage=stage,
                force_rescore=has_file,
            )
        except Exception:
            with contextlib.suppress(Exception):
                rollback_incremental_staging(con, store, clusters_table=clusters_tbl)
            if stage is not None:
                with contextlib.suppress(Exception):
                    stage.rollback(con)
            raise
        finally:
            rel = None
            if stage is not None:
                with contextlib.suppress(Exception):
                    stage.cleanup_temp(con) if stage.committed else stage.rollback(con)
            with contextlib.suppress(Exception):
                read_con.close()
            with contextlib.suppress(Exception):
                con.close()
    _save_incremental_job_stats(
        store,
        ctx.job_id,
        total_ingested,
        directly_attached,
        new_singletons,
        bridge_items_queued,
        model_version=model_ver,
    )
    ctx.report_progress(100, 100, rows_out=total_ingested)
