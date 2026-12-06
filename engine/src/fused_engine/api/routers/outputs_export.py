"""Outputs export, model-package, and incremental matching routes."""

from __future__ import annotations

import contextlib
import json
import re
import shutil
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import pyarrow as pa
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm.attributes import flag_modified

from fused_engine.api.deps import (
    find_scored_parquets,
    get_current_store,
    prob,
    require_ident,
    verify_token,
    write_safe_text_export,
)
from fused_engine.cluster.incremental import _should_mount_active_clusters
from fused_engine.cluster.runner import (
    match_incremental_subgraph,
    persist_incremental_results,
    rollback_incremental_staging,
)
from fused_engine.export import (
    collect_lineage_libraries,
    parse_survivorship_config,
    preview_golden_records,
    resolve_export_destination,
    run_export_job,
)
from fused_engine.export import execute_clusters_export_job as execute_clusters_export_job
from fused_engine.ingest import _validate_source_file, get_effective_sources_dir, open_source_sql
from fused_engine.jobs.manager import job_manager
from fused_engine.libraries import SynonymStore
from fused_engine.logging import _format_utc_z
from fused_engine.normalize import materialize_source_norm
from fused_engine.profile import invalidate_profile_cache
from fused_engine.schemas import (
    ExportRequest,
    IncrementalMatchRequest,
    JobSubmitResponse,
    MacroDefinition,
    ModelPackageResponse,
    SurvivorshipConfig,
    SurvivorshipConfigResponse,
)
from fused_engine.sqlutil import (
    SAFE_IDENTIFIER_REGEX,
    ReadOnlySQLViolationError,
    build_uk_rap_provenance,
    canonical_source_name,
    describe_cols,
    drop_rel,
    escape_identifier,
    invalidate_tf_cache,
    project_select_sql,
    replace_atomic,
    resolve_active_clusters_table,
    resolve_link_type,
    resolve_unique_id_col,
    sql_str,
    table_exists,
    validate_where_clause,
)
from fused_engine.storage.database import with_db_retry
from fused_engine.storage.models import (
    Job,
    Meta,
    ModelVersion,
    canonical_model_version_id,
    resolve_model_version,
    version_variants,
)
from fused_engine.storage.store import ProjectStore

if TYPE_CHECKING:
    from fused_engine.jobs.context import JobContext


router = APIRouter(tags=["Outputs"], dependencies=[Depends(verify_token)])


@router.post("/outputs/export", response_model=JobSubmitResponse, status_code=status.HTTP_202_ACCEPTED)
def submit_export(req: ExportRequest, store: ProjectStore = Depends(get_current_store)) -> JobSubmitResponse:
    target_table = req.table_name or (
        "scored_pairs"
        if req.export_type == "pairs"
        else ("clusters" if req.export_type == "clusters" else req.export_type or "clusters")
    )
    require_ident(target_table, "table name")
    if req.where_clause:
        try:
            validate_where_clause(req.where_clause)
        except ReadOnlySQLViolationError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    fmt_key = "xlsx" if str(req.export_type or "").strip().lower() == "excel" else (req.format or "csv").strip().lower()
    allowed_suffixes = {
        "xlsx": (".xlsx",),
        "csv": (".csv",),
        "tsv": (".tsv", ".csv"),
        "parquet": (".parquet", ".pq"),
    }.get(fmt_key, ())
    try:
        resolve_export_destination(req.destination_path, store, allowed_suffixes=allowed_suffixes, mkdir=False)
    except (ValueError, OSError) as exc:
        raise prob(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "INVALID_EXPORT_DESTINATION",
            str(exc),
            "Provide a valid writable export destination path.",
        ) from exc
    use_weighted_clusters = req.table_name is None and req.export_type in (
        None,
        "clusters",
        "excel",
        "golden_records",
        "posterior_mi",
    )
    runner = execute_clusters_export_job if use_weighted_clusters else run_export_job
    return JobSubmitResponse(
        job_id=job_manager.submit_job(store=store, kind="export", params=req.model_dump(), runner=runner),
        message=f"Export job ({req.export_type}) queued",
    )


@router.post("/outputs/export/excel", response_model=JobSubmitResponse, status_code=status.HTTP_202_ACCEPTED)
def submit_excel_export(req: ExportRequest, store: ProjectStore = Depends(get_current_store)) -> JobSubmitResponse:
    req.format = "xlsx"
    return submit_export(req=req, store=store)


def _build_survivorship_response(
    store: ProjectStore, surv_cfg: SurvivorshipConfig, model_version: str | None, preview_limit: int
) -> SurvivorshipConfigResponse:
    con = store.get_duckdb_cursor()
    try:
        preview_data = preview_golden_records(con, store, surv_cfg, model_version=model_version, limit=preview_limit)
    finally:
        con.close()
    return SurvivorshipConfigResponse.model_validate({"config": surv_cfg, **preview_data})


@router.get("/outputs/survivorship", response_model=SurvivorshipConfigResponse)
def get_survivorship_config(
    model_version: str | None = Query(None),
    preview_limit: int = Query(default=10, ge=1, le=50),
    store: ProjectStore = Depends(get_current_store),
) -> SurvivorshipConfigResponse:
    return _build_survivorship_response(
        store, parse_survivorship_config(store.read_config()), model_version, preview_limit
    )


@router.put("/outputs/survivorship", response_model=SurvivorshipConfigResponse)
def update_survivorship_config(
    req: SurvivorshipConfig,
    model_version: str | None = Query(None),
    preview_limit: int = Query(default=10, ge=1, le=50),
    store: ProjectStore = Depends(get_current_store),
) -> SurvivorshipConfigResponse:
    surv_payload = req.model_dump(mode="json")

    def _set_survivorship(cfg: dict[str, Any]) -> None:
        cfg["survivorship"] = surv_payload

    store.update_config(_set_survivorship)
    return _build_survivorship_response(store, req, model_version, preview_limit)


@router.get("/outputs/model-package", response_model=ModelPackageResponse)
def get_model_package(
    model_version: str | None = Query(None),
    destination_path: Annotated[str | None, Query()] = None,
    store: ProjectStore = Depends(get_current_store),
) -> ModelPackageResponse:
    cfg = store.read_config()
    req_mv = model_version.strip() if isinstance(model_version, str) and model_version.strip() else None
    mv = store.get_active_or_latest_model(req_mv)
    if req_mv is not None and mv is None:
        default_ver = canonical_model_version_id(str(cfg.get("active_model_version") or "v0001"))
        if store.get_active_or_latest_model() is not None or canonical_model_version_id(req_mv) not in set(
            version_variants(default_ver)
        ):
            raise prob(
                status.HTTP_404_NOT_FOUND,
                "MODEL_NOT_FOUND",
                f"Model version '{req_mv}' not found.",
                "Specify an existing model version or omit model_version.",
            )
    prov = build_uk_rap_provenance(cfg, seed=mv.seed if mv is not None else None)
    target_version = (mv.version if mv else None) or req_mv or str(cfg.get("active_model_version", "v0001"))
    splink_settings = (
        {k: v for k, v in mv.settings_json.items() if not str(k).startswith("__fuse_")}
        if (mv and mv.settings_json)
        else {
            "link_type": resolve_link_type(cfg, len(cfg.get("sources") or ())),
            "comparisons": cfg.get("comparisons") or [],
            "blocking_rules_to_generate_predictions": cfg.get("blocking") or [],
        }
    )
    pkg = ModelPackageResponse(
        model_version=target_version,
        splink_settings=splink_settings,
        macros_config=cfg.get("macros") or [],
        libraries_snapshot=collect_lineage_libraries(store, cfg),
        exported_at=datetime.now(UTC).isoformat(),
        seed=int(prov["seed"]),
        settings_hash16=str(prov["settings_hash16"]),
        splink_version=str(prov["splink_version"]),
        duckdb_version=str(prov["duckdb_version"]),
    )
    if destination_path is not None:
        write_safe_text_export(
            destination_path,
            (".json",),
            json.dumps(pkg.model_dump(mode="json"), indent=2),
            store,
            error_code="INVALID_PACKAGE_DESTINATION",
        )
    return pkg


@contextlib.contextmanager
def open_delta_relation(con: Any, store: ProjectStore, file_path: str | None) -> Any:
    if not file_path:
        raise FileNotFoundError("Incremental delta file_path is required when source table is absent")
    raw_p = Path(file_path)
    cand_paths = [
        raw_p,
        *(
            [store.project_dir / raw_p, store.sources_dir / raw_p.name]
            if not store.in_memory and not raw_p.is_absolute()
            else []
        ),
    ]
    resolved = _validate_source_file(str(next((p for p in cand_paths if p.exists()), raw_p)))
    with open_source_sql(con, resolved, store) as (_, read_sql):
        yield con.sql(project_select_sql(con, read_sql, is_table=False))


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


@with_db_retry()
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


def _has_versioned_clusters(con: Any) -> bool:
    return (
        con.execute(
            "SELECT 1 FROM information_schema.tables WHERE table_schema = 'main' AND regexp_matches(table_name, '^clusters_v[0-9]+$') LIMIT 1"
        ).fetchone()
        is not None
    )


def _find_versioned_clusters_table(con: Any, ver: str) -> str | None:
    return next(
        (
            t
            for v in version_variants(ver)
            if SAFE_IDENTIFIER_REGEX.match(t := f"clusters_{v}") and table_exists(con, t)
        ),
        None,
    )


def _resolve_model_and_clusters_table(
    con: Any, store: ProjectStore, cfg: Mapping[str, Any], model_version: str | None, *, require_fresh: bool = False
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
    con: Any, store: ProjectStore, cfg: Mapping[str, Any], req_mv: str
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


def _resolve_incremental_edges_table(con: Any, store: ProjectStore, clusters_tbl: str, model_ver: str) -> str:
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


@with_db_retry()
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


def _coerce_pa_col(vals: list[Any]) -> list[Any]:
    types = {type(v) for v in vals if v is not None}
    if len(types) > 1 and not types <= {int, float}:
        return [None if v is None else str(v) for v in vals]
    return vals


class _DeltaSourceStage:
    def __init__(
        self, store: ProjectStore, source_name: str, uid_col: str, file_path: str, col_types: list[tuple[str, str]]
    ) -> None:
        self.store = store
        self.source_name = source_name
        self.tbl = f"src_{source_name}"
        self.uid_col = uid_col
        self.file_path = file_path
        self.tok = uuid.uuid4().hex[:8]
        self.delta_stg = f"_fused_inc_src_delta_{self.tok}"
        self.bak_tbl = f"_fused_inc_src_bak_{self.tok}"
        self.bak_view = f"_fused_inc_src_bakv_{self.tok}"
        self.bak_ref: str | None = None
        self.orig_view_sql: str | None = None
        self.orig_cfg: dict[str, Any] = store.read_config()
        self.orig_counts: dict[str, int | None] = {k: store.get_table_count(k) for k in (source_name, self.tbl)}
        has_uid = "unique_id" in {c.lower() for c, _ in col_types}
        self.stage_cols = list(col_types) if has_uid else [*col_types, ("unique_id", "VARCHAR")]
        self.d_uid = uid_col if uid_col in {c for c, _ in self.stage_cols} else "unique_id"
        self.target_pq: Path | None = None
        self.pq_bak: Path | None = None
        self.pq_existed = False
        self.cfg_written = False
        self.prev_source_entry: dict[str, Any] | None = None
        self.committed = False
        self.has_delta = False

    def snapshot(self, con: Any) -> None:
        v_row = con.execute(
            "SELECT sql FROM duckdb_views() WHERE schema_name = 'main' AND view_name = ?", [self.tbl]
        ).fetchone()
        if v_row and v_row[0]:
            self.orig_view_sql = str(v_row[0])
            if m := re.search(r"\bAS\b\s*", self.orig_view_sql.strip().rstrip(";"), re.IGNORECASE):
                con.execute(
                    f"CREATE OR REPLACE VIEW {escape_identifier(self.bak_view)} AS {self.orig_view_sql.strip().rstrip(';')[m.end() :].strip()}"
                )
                self.bak_ref = self.bak_view
        elif (
            t_row := con.execute(
                "SELECT COUNT(*) FROM duckdb_tables() WHERE schema_name = 'main' AND table_name = ?", [self.tbl]
            ).fetchone()
        ) and int(t_row[0]) > 0:
            con.execute(f"ALTER TABLE {escape_identifier(self.tbl)} RENAME TO {escape_identifier(self.bak_tbl)}")
            con.execute(
                f"CREATE OR REPLACE VIEW {escape_identifier(self.tbl)} AS {project_select_sql(con, self.bak_tbl)}"
            )
            self.bak_ref = self.bak_tbl
        if not getattr(self.store, "in_memory", True):
            s_dir = get_effective_sources_dir(self.store)
            safe_stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", self.source_name)
            cand_src = s_dir / f"src_{safe_stem}.parquet"
            cand_plain = s_dir / f"{safe_stem}.parquet"
            self.target_pq = cand_src if cand_src.is_file() and not cand_plain.is_file() else cand_plain
            self.pq_existed = self.target_pq.is_file()

    def _combined_sql(self, con: Any) -> str:
        q_delta = escape_identifier(self.delta_stg)
        q_duid = escape_identifier(self.d_uid)
        d_cols = ", ".join(escape_identifier(c) for c in describe_cols(con, self.delta_stg))
        dedup = f"SELECT {d_cols} FROM {q_delta} QUALIFY row_number() OVER (PARTITION BY CAST({q_duid} AS VARCHAR) ORDER BY rowid DESC) = 1"  # noqa: S608
        if not self.bak_ref:
            return dedup
        bak_cols = ", ".join(f"b.{escape_identifier(c)}" for c in describe_cols(con, self.bak_ref))
        bak_uid = resolve_unique_id_col(con, self.bak_ref, cfg=self.orig_cfg, source_name=self.source_name)
        q_buid = escape_identifier(bak_uid)
        return f"WITH dedup_delta AS ({dedup}) SELECT {bak_cols} FROM {escape_identifier(self.bak_ref)} b ANTI JOIN dedup_delta d ON CAST(b.{q_buid} AS VARCHAR) = CAST(d.{q_duid} AS VARCHAR) UNION ALL BY NAME SELECT {d_cols} FROM dedup_delta"  # noqa: S608

    def append_chunk(self, con: Any, chunk_records: Sequence[Mapping[str, Any]]) -> None:
        if not chunk_records:
            return
        av = f"_fused_inc_src_av_{self.tok}"
        pa_tbl = pa.Table.from_pydict(
            {c: _coerce_pa_col([r.get(c) for r in chunk_records]) for c, _ in self.stage_cols}
        )
        con.register(av, pa_tbl)
        try:
            projs = ", ".join(
                f"TRY_CAST({escape_identifier(c)} AS {t}) AS {escape_identifier(c)}" for c, t in self.stage_cols
            )
            if not self.has_delta:
                con.execute(
                    f"CREATE OR REPLACE TABLE {escape_identifier(self.delta_stg)} AS SELECT {projs} FROM {escape_identifier(av)}"  # noqa: S608
                )
                self.has_delta = True
            else:
                con.execute(
                    f"INSERT INTO {escape_identifier(self.delta_stg)} BY NAME SELECT {projs} FROM {escape_identifier(av)}"  # noqa: S608
                )
        finally:
            with contextlib.suppress(Exception):
                con.unregister(av)
        con.execute(f"CREATE OR REPLACE VIEW {escape_identifier(self.tbl)} AS {self._combined_sql(con)}")

    def _find_source_idx(self, sources: Sequence[Any], canon_src: str) -> int | None:
        idx = next(
            (
                i
                for i, s in enumerate(sources)
                if isinstance(s, Mapping) and str(s.get("name") or "") == self.source_name
            ),
            None,
        )
        if idx is None:
            idx = next(
                (
                    i
                    for i, s in enumerate(sources)
                    if isinstance(s, Mapping) and canonical_source_name(str(s.get("name") or "")) == canon_src
                ),
                None,
            )
        return idx

    def _update_cfg_sources(self, con: Any, pq_target: Path, rows: int) -> None:
        schema = {str(r[0]): str(r[1]) for r in con.execute(f"DESCRIBE {escape_identifier(self.tbl)}").fetchall()}
        cols = list(schema)
        in_mem = getattr(self.store, "in_memory", True)
        rel_pq = str(
            pq_target.relative_to(self.store.project_dir)
            if not in_mem and pq_target.is_relative_to(self.store.project_dir)
            else pq_target
        ).replace("\\", "/")
        canon_src = canonical_source_name(self.source_name)
        now_iso = datetime.now(UTC).isoformat()

        def _apply_source(cfg: dict[str, Any]) -> None:
            sources = [dict(s) if isinstance(s, Mapping) else s for s in (cfg.get("sources") or ())]
            idx = self._find_source_idx(sources, canon_src)
            self.prev_source_entry = dict(sources[idx]) if idx is not None else None
            base = (
                dict(sources[idx])
                if idx is not None
                else {
                    "name": self.source_name,
                    "file_path": self.file_path,
                    "unique_id_col": self.d_uid,
                    "incremental_delta": True,
                }
            )
            entry = {
                **base,
                "parquet_path": rel_pq,
                "row_count": rows,
                "column_count": len(cols),
                "columns": cols,
                "schema": schema,
                "ingested_at": now_iso,
                "status": "ready",
            }
            if not entry.get("unique_id_col"):
                entry["unique_id_col"] = self.d_uid
            if idx is not None:
                sources[idx] = entry
            else:
                sources.append(entry)
            cfg["sources"] = sources

        self.store.update_config(_apply_source)
        self.cfg_written = True
        self.store.set_table_count(self.source_name, rows)
        self.store.set_table_count(self.tbl, rows)

    def _sync_norm_and_caches(self, con: Any) -> None:
        invalidate_profile_cache(con, self.source_name, project_store=self.store)
        invalidate_profile_cache(con, self.tbl, project_store=self.store)
        in_mem = getattr(self.store, "in_memory", True)
        invalidate_tf_cache(con, None if in_mem else getattr(self.store, "cache_dir", None))
        norm_tbl = f"norm_{self.source_name}"
        raw_macros = self.store.read_config().get("macros")
        if isinstance(raw_macros, list) and raw_macros:
            try:
                macros = [MacroDefinition.model_validate(m) for m in raw_macros]
                materialize_source_norm(self.store, con, self.source_name, macros, SynonymStore(self.store))
            except Exception:
                self._drop_norm_cache(con, norm_tbl, in_mem)
        elif table_exists(con, norm_tbl):
            self._drop_norm_cache(con, norm_tbl, in_mem)

    def _drop_norm_cache(self, con: Any, norm_tbl: str, in_mem: bool) -> None:
        drop_rel(con, norm_tbl)
        if not in_mem and (cdir := getattr(self.store, "cache_dir", None)) is not None:
            with contextlib.suppress(OSError):
                (Path(cdir) / f"{norm_tbl}.parquet").unlink(missing_ok=True)

    def commit(self, con: Any) -> None:
        if not self.has_delta:
            return
        if self.bak_ref == self.bak_view and not getattr(self.store, "in_memory", True):
            con.execute(
                f"CREATE OR REPLACE TABLE {escape_identifier(self.bak_tbl)} AS {project_select_sql(con, self.bak_view)}"
            )
            self.bak_ref = self.bak_tbl
        if self.target_pq is not None and self.pq_existed:
            self.pq_bak = self.target_pq.with_name(f".{self.target_pq.name}.{self.tok}.bak")
            shutil.copyfile(self.target_pq, self.pq_bak)
        pq_target = self.target_pq or Path(f"{self.source_name}.parquet")
        rows = self.store.write_parquet_atomic(self._combined_sql(con), pq_target, con=con, mount_view_as=self.tbl)
        self._update_cfg_sources(con, pq_target, rows)
        self._sync_norm_and_caches(con)
        self.committed = True

    def cleanup_temp(self, con: Any) -> None:
        for obj in (self.delta_stg, self.bak_tbl, self.bak_view):
            drop_rel(con, obj)
        if self.pq_bak is not None:
            with contextlib.suppress(OSError):
                self.pq_bak.unlink(missing_ok=True)

    def _restore_orig_counts(self) -> None:
        for k, old_cnt in self.orig_counts.items():
            with contextlib.suppress(Exception):
                if old_cnt is not None:
                    self.store.set_table_count(k, old_cnt)
                else:
                    self.store.clear_table_counts(k)

    def _rollback_cfg_source(self) -> None:
        canon_src = canonical_source_name(self.source_name)

        def _revert_source(cfg: dict[str, Any]) -> None:
            sources = [dict(s) if isinstance(s, Mapping) else s for s in (cfg.get("sources") or ())]
            idx = self._find_source_idx(sources, canon_src)
            if self.prev_source_entry is not None:
                if idx is not None:
                    sources[idx] = dict(self.prev_source_entry)
                else:
                    sources.append(dict(self.prev_source_entry))
            elif idx is not None:
                sources.pop(idx)
            cfg["sources"] = sources

        self.store.update_config(_revert_source)

    def rollback(self, con: Any) -> None:
        if self.committed:
            self.cleanup_temp(con)
            return
        if self.cfg_written:
            with contextlib.suppress(Exception):
                self._rollback_cfg_source()
            self._restore_orig_counts()
        if self.target_pq is not None:
            if self.pq_bak is not None and self.pq_bak.is_file():
                with contextlib.suppress(Exception):
                    replace_atomic(self.pq_bak, self.target_pq)
            elif not self.pq_existed:
                with contextlib.suppress(OSError):
                    self.target_pq.unlink(missing_ok=True)
        drop_rel(con, self.tbl)
        if self.orig_view_sql:
            con.execute(self.orig_view_sql)
        elif self.bak_ref == self.bak_tbl and table_exists(con, self.bak_tbl):
            con.execute(f"ALTER TABLE {escape_identifier(self.bak_tbl)} RENAME TO {escape_identifier(self.tbl)}")
        self.cleanup_temp(con)


def _existing_stage_row_offset(con: Any, stage: _DeltaSourceStage | None) -> int:
    if stage is None or not stage.bak_ref or not table_exists(con, stage.bak_ref):
        return 0
    row = con.execute(f"SELECT COUNT(*) FROM {escape_identifier(stage.bak_ref)}").fetchone()  # noqa: S608
    return int(row[0]) if row and row[0] else 0


def _run_incremental_batches(
    ctx: JobContext,
    con: Any,
    store: ProjectStore,
    rel: Any,
    cols: list[str],
    uid_col: str,
    req: IncrementalMatchRequest,
    *,
    clusters_tbl: str,
    threshold_w: float,
    model_ver: str,
    stage: _DeltaSourceStage | None,
    force_rescore: bool = False,
) -> tuple[int, int, int, int]:
    total_ingested = 0
    directly_attached = 0
    new_singletons = 0
    bridge_items_queued = 0
    all_bridges: list[dict[str, Any]] = []
    has_records = False
    base_offset = _existing_stage_row_offset(con, stage)
    edges_tbl = _resolve_incremental_edges_table(con, store, clusters_tbl, model_ver)
    while rel is not None and (chunk := rel.fetchmany(10_000)):
        ctx.check_cancelled()
        has_records = True
        chunk_records = _normalize_chunk_records(chunk, cols, uid_col, req.source_name, base_offset + total_ingested)
        total_ingested += len(chunk_records)
        inc_out = match_incremental_subgraph(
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
            match_incremental_subgraph(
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
    persist_incremental_results(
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
    stage: _DeltaSourceStage | None = None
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
                    stage = _DeltaSourceStage(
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


@router.post("/outputs/incremental", response_model=JobSubmitResponse, status_code=status.HTTP_202_ACCEPTED)
def submit_incremental_match(
    req: IncrementalMatchRequest, store: ProjectStore = Depends(get_current_store)
) -> JobSubmitResponse:
    req.source_name = require_ident(req.source_name.strip(), "source_name")
    con = store.get_duckdb_cursor()
    try:
        _resolve_incremental_model(con, store, store.read_config(), (req.model_version or "").strip())
    finally:
        con.close()
    job_id = job_manager.submit_job(
        store=store,
        kind="incremental_match",
        params=req.model_dump(),
        runner=lambda ctx: _execute_incremental_job(ctx, store, req),
    )
    return JobSubmitResponse(job_id=job_id, message=f"Incremental match job for '{req.source_name}' queued")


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
