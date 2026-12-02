"""Outputs router: Data export, Excel, model packages, clusters, bridges, and incremental matching."""

from __future__ import annotations

import contextlib
import json
import math
import re
import shutil
import uuid
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, cast

import pyarrow as pa
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm.attributes import flag_modified

from fused_engine.api.deps import fetch_records_by_uids, find_scored_source, get_current_store, preferred_uid_from_cfg, prob, require_ident, verify_token, write_safe_text_export
from fused_engine.cache import invalidate_cache_sync
from fused_engine.cluster.incremental import _clusters_uid_sql, _configured_source_canon_map, _parse_bridge_candidates, _qualify_uid_sql
from fused_engine.cluster.runner import _model_version_variants, apply_bridge_resolution_to_clusters, match_incremental_subgraph, persist_incremental_results, resolve_clusters_uid_col, rollback_incremental_staging
from fused_engine.export import EXCEL_MAX_DATA_ROWS, run_export_job
from fused_engine.ingest import _validate_source_file, get_effective_sources_dir, open_source_sql
from fused_engine.jobs.manager import job_manager
from fused_engine.libraries import SynonymStore
from fused_engine.logging import _format_utc_z
from fused_engine.normalize import materialize_source_norm
from fused_engine.profile import invalidate_profile_cache
from fused_engine.schemas import BridgeItemResponse, BridgeResolveRequest, BridgeResolveResponse, ExportRequest, IncrementalMatchRequest, JobSubmitResponse, MacroDefinition, ModelPackageResponse
from fused_engine.schemas.review_outputs import ClusterDetailResponse, ClusterSummaryItem
from fused_engine.sqlutil import (
    SAFE_IDENTIFIER_REGEX,
    ReadOnlySQLViolationError,
    build_uk_rap_provenance,
    canonical_source_name,
    describe_cols,
    drop_rel,
    escape_identifier,
    invalidate_tf_cache,
    normalize_link_mode,
    project_select_sql,
    replace_atomic,
    resolve_active_clusters_table,
    resolve_input_tables,
    resolve_link_type,
    resolve_pair_id_col,
    resolve_unique_id_col,
    table_exists,
    validate_where_clause,
)
from fused_engine.storage.database import with_db_retry
from fused_engine.storage.models import BridgeResolution, Job, Meta, ModelVersion, canonical_model_version_id
from fused_engine.storage.store import ProjectStore

if TYPE_CHECKING:
    from fused_engine.jobs.context import JobContext

router = APIRouter(tags=["Outputs"], dependencies=[Depends(verify_token)])
_resolve_clusters_uid_col = resolve_clusters_uid_col


@router.post("/outputs/export", response_model=JobSubmitResponse, status_code=status.HTTP_202_ACCEPTED)
def submit_export(req: ExportRequest, store: ProjectStore = Depends(get_current_store)) -> JobSubmitResponse:
    target_table = req.table_name or ("scored_pairs" if req.export_type == "pairs" else ("clusters" if req.export_type == "clusters" else req.export_type or "clusters"))
    require_ident(target_table, "table name")
    if req.where_clause:
        try:
            validate_where_clause(req.where_clause)
        except ReadOnlySQLViolationError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    use_weighted_clusters = req.table_name is None and req.export_type in (None, "clusters", "excel")
    runner = execute_clusters_export_job if use_weighted_clusters else run_export_job
    return JobSubmitResponse(job_id=job_manager.submit_job(store=store, kind="export", params=req.model_dump(), runner=runner), message=f"Export job ({req.export_type}) queued")


@router.post("/outputs/export/excel", response_model=JobSubmitResponse, status_code=status.HTTP_202_ACCEPTED)
def submit_excel_export(req: ExportRequest, store: ProjectStore = Depends(get_current_store)) -> JobSubmitResponse:
    req.format = "xlsx"
    return submit_export(req=req, store=store)


def _collect_libraries_snapshot(store: ProjectStore, cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    snapshot: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    with contextlib.suppress(Exception):
        proj_syns, _ = SynonymStore(store).list_synonyms(scope="project", unconstrained_export=True)
        for syn in proj_syns:
            key = (str(syn.category), str(syn.term))
            seen_keys.add(key)
            snapshot.append({"id": str(syn.id), "category": str(syn.category), "term": str(syn.term), "canonical": str(syn.canonical), "variants": [str(v) for v in (syn.variants_json or [])], "scope": str(syn.scope)})
    for entry in cfg.get("libraries") or ():
        if isinstance(entry, Mapping):
            key = (str(entry.get("category", "")), str(entry.get("term", "")))
            if key not in seen_keys:
                snapshot.append(dict(entry))
    return snapshot


@router.get("/outputs/model-package", response_model=ModelPackageResponse)
def get_model_package(model_version: str | None = Query(None), destination_path: Annotated[str | None, Query()] = None, store: ProjectStore = Depends(get_current_store)) -> ModelPackageResponse:
    cfg = store.read_config()
    mv = store.get_active_or_latest_model(model_version)
    prov = build_uk_rap_provenance(cfg, seed=mv.seed if mv is not None else None)
    target_version = (mv.version if mv else None) or model_version or str(cfg.get("active_model_version", "v0001"))
    splink_settings = (
        {k: v for k, v in mv.settings_json.items() if not str(k).startswith("__fuse_")}
        if (mv and mv.settings_json)
        else {"link_type": resolve_link_type(cfg, len(cfg.get("sources") or ())), "comparisons": cfg.get("comparisons") or [], "blocking_rules_to_generate_predictions": cfg.get("blocking") or []}
    )
    pkg = ModelPackageResponse(
        model_version=target_version,
        splink_settings=splink_settings,
        macros_config=cfg.get("macros") or [],
        libraries_snapshot=_collect_libraries_snapshot(store, cfg),
        exported_at=datetime.now(UTC).isoformat(),
        seed=int(prov["seed"]),
        settings_hash16=str(prov["settings_hash16"]),
        splink_version=str(prov["splink_version"]),
        duckdb_version=str(prov["duckdb_version"]),
    )
    if destination_path is not None:
        write_safe_text_export(destination_path, (".json",), json.dumps(pkg.model_dump(mode="json"), indent=2), store, error_code="INVALID_PACKAGE_DESTINATION")
    return pkg


@contextlib.contextmanager
def open_delta_relation(con: Any, store: ProjectStore, file_path: str | None) -> Any:
    if not file_path:
        raise FileNotFoundError("Incremental delta file_path is required when source table is absent")
    raw_p = Path(file_path)
    cand_paths = [raw_p, *([store.project_dir / raw_p, store.sources_dir / raw_p.name] if not store.in_memory and not raw_p.is_absolute() else [])]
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
    src_u = next((s.get("unique_id_col") for s in srcs if s.get("unique_id_col") and canon in {canonical_source_name(str(s[k])) for k in ("name", "alias") if s.get(k)}), None)
    uids = {str(s["unique_id_col"]).strip() for s in srcs if s.get("unique_id_col") and str(s["unique_id_col"]).strip()}
    shared_u = next(iter(uids)) if len(uids) == 1 else None
    for cand in (src_u, shared_u, cfg.get("unique_id_column_name")):
        if cand and (hit := cm.get(str(cand).strip().lower())):
            return hit
    return cm.get("unique_id") or cm.get("id") or "unique_id"


@with_db_retry()
def _lookup_model_version(store: ProjectStore, target_mv: str, req_mv: str | None) -> tuple[str | None, float, int | None]:
    with store.get_sqlite_session() as s:
        mv = next((m for ver in _model_version_variants(target_mv) if (m := s.get(ModelVersion, ver)) is not None), None) if target_mv else None
        if mv is None and not req_mv:
            mv = s.scalar(select(ModelVersion).where(ModelVersion.applied.is_(True))) or s.scalar(select(ModelVersion).order_by(ModelVersion.created_at.desc()))
        if mv is not None:
            return mv.version, float(mv.threshold_weight), _mv_cutoff(mv)
    return None, 0.0, None


def _has_versioned_clusters(con: Any) -> bool:
    return con.execute("SELECT 1 FROM information_schema.tables WHERE table_schema = 'main' AND regexp_matches(table_name, '^clusters_v[0-9]+$') LIMIT 1").fetchone() is not None


def _find_versioned_clusters_table(con: Any, ver: str) -> str | None:
    return next((t for v in _model_version_variants(ver) if SAFE_IDENTIFIER_REGEX.match(t := f"clusters_{v}") and table_exists(con, t)), None)


def _resolve_model_and_clusters_table(con: Any, store: ProjectStore, cfg: Mapping[str, Any], model_version: str | None, *, require_fresh: bool = False) -> tuple[str | None, float, str | None, str | None, int]:
    req_mv = model_version.strip() or None if isinstance(model_version, str) else None
    target_mv = req_mv or str(cfg.get("active_model_version") or "").strip()
    found_ver, threshold, mv_cut = _lookup_model_version(store, target_mv, req_mv)
    hb_cutoff = mv_cut or _parse_cutoff(cfg.get("hairball_node_cutoff")) or 500
    eff_ver = found_ver or target_mv or None
    ver_tbl = _find_versioned_clusters_table(con, eff_ver) if eff_ver else None
    if require_fresh and eff_ver and ver_tbl is None and _has_versioned_clusters(con):
        raise prob(status.HTTP_409_CONFLICT, "CLUSTERS_STALE_FOR_MODEL", f"Clusters for model version '{eff_ver}' have not been generated yet.", "Run clustering for the active model version before incremental matching.")
    if req_mv:
        tbl = ver_tbl if ver_tbl is not None else (None if _has_versioned_clusters(con) else resolve_active_clusters_table(con))
    else:
        tbl = resolve_active_clusters_table(con)
        if tbl != "clusters" and ver_tbl is not None:
            tbl = ver_tbl
    return found_ver, threshold, tbl, req_mv, hb_cutoff


def _resolve_incremental_model(con: Any, store: ProjectStore, cfg: Mapping[str, Any], req_mv: str) -> tuple[str, float, str]:
    found_ver, threshold_w, tbl, clean_req, _ = _resolve_model_and_clusters_table(con, store, cfg, req_mv, require_fresh=True)
    model_ver = found_ver or canonical_model_version_id(clean_req or str(cfg.get("active_model_version") or "").strip() or "v0001")
    fallback_tbl = (cand if SAFE_IDENTIFIER_REGEX.match(cand := f"clusters_{model_ver}") else "clusters") if clean_req else "clusters"
    return model_ver, threshold_w, tbl or fallback_tbl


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
def _save_incremental_job_stats(store: ProjectStore, job_id: str, total_ingested: int, directly_attached: int, new_singletons: int, bridge_items_queued: int, *, model_version: str | None = None) -> None:
    with store.get_sqlite_session() as sess:
        if (job_obj := sess.get(Job, job_id)) is not None:
            extra = {"model_version": model_version} if model_version else {}
            job_obj.params_json = {**(job_obj.params_json or {}), **extra, "new_records_ingested": total_ingested, "directly_attached": directly_attached, "new_singletons": new_singletons, "bridge_items_queued": bridge_items_queued}
            sess.add(job_obj)
        _mark_stages_stale(sess, ("export", "dashboard"), "Cluster assignments updated by incremental matching")
        sess.commit()


def _normalize_chunk_records(chunk: Sequence[Any], cols: list[str], uid_col: str, source_name: str, offset: int) -> list[dict[str, Any]]:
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
    def __init__(self, store: ProjectStore, source_name: str, uid_col: str, file_path: str, col_types: list[tuple[str, str]]) -> None:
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
        self.committed = False
        self.has_delta = False

    def snapshot(self, con: Any) -> None:
        v_row = con.execute("SELECT sql FROM duckdb_views() WHERE schema_name = 'main' AND view_name = ?", [self.tbl]).fetchone()
        if v_row and v_row[0]:
            self.orig_view_sql = str(v_row[0])
            if m := re.search(r"\bAS\b\s*", self.orig_view_sql.strip().rstrip(";"), re.IGNORECASE):
                con.execute(f"CREATE OR REPLACE VIEW {escape_identifier(self.bak_view)} AS {self.orig_view_sql.strip().rstrip(';')[m.end() :].strip()}")
                self.bak_ref = self.bak_view
        elif (t_row := con.execute("SELECT COUNT(*) FROM duckdb_tables() WHERE schema_name = 'main' AND table_name = ?", [self.tbl]).fetchone()) and int(t_row[0]) > 0:
            con.execute(f"ALTER TABLE {escape_identifier(self.tbl)} RENAME TO {escape_identifier(self.bak_tbl)}")
            con.execute(f"CREATE OR REPLACE VIEW {escape_identifier(self.tbl)} AS {project_select_sql(con, self.bak_tbl)}")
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
        dedup = f"SELECT {d_cols} FROM {q_delta} QUALIFY row_number() OVER (PARTITION BY CAST({q_duid} AS VARCHAR) ORDER BY rowid DESC) = 1"
        if not self.bak_ref:
            return dedup
        bak_cols = ", ".join(f"b.{escape_identifier(c)}" for c in describe_cols(con, self.bak_ref))
        bak_uid = resolve_unique_id_col(con, self.bak_ref, cfg=self.orig_cfg, source_name=self.source_name)
        q_buid = escape_identifier(bak_uid)
        return (
            f"WITH dedup_delta AS ({dedup}) SELECT {bak_cols} FROM {escape_identifier(self.bak_ref)} b ANTI JOIN dedup_delta d ON CAST(b.{q_buid} AS VARCHAR) = CAST(d.{q_duid} AS VARCHAR) UNION ALL BY NAME SELECT {d_cols} FROM dedup_delta"
        )

    def append_chunk(self, con: Any, chunk_records: Sequence[Mapping[str, Any]]) -> None:
        if not chunk_records:
            return
        av = f"_fused_inc_src_av_{self.tok}"
        pa_tbl = pa.Table.from_pydict({c: _coerce_pa_col([r.get(c) for r in chunk_records]) for c, _ in self.stage_cols})
        con.register(av, pa_tbl)
        try:
            projs = ", ".join(f"TRY_CAST({escape_identifier(c)} AS {t}) AS {escape_identifier(c)}" for c, t in self.stage_cols)
            if not self.has_delta:
                con.execute(f"CREATE OR REPLACE TABLE {escape_identifier(self.delta_stg)} AS SELECT {projs} FROM {escape_identifier(av)}")
                self.has_delta = True
            else:
                con.execute(f"INSERT INTO {escape_identifier(self.delta_stg)} BY NAME SELECT {projs} FROM {escape_identifier(av)}")
        finally:
            with contextlib.suppress(Exception):
                con.unregister(av)
        con.execute(f"CREATE OR REPLACE VIEW {escape_identifier(self.tbl)} AS {self._combined_sql(con)}")

    def _update_cfg_sources(self, con: Any, pq_target: Path, rows: int) -> None:
        cfg = self.store.read_config()
        sources = [dict(s) if isinstance(s, Mapping) else s for s in (cfg.get("sources") or ())]
        schema = {str(r[0]): str(r[1]) for r in con.execute(f"DESCRIBE {escape_identifier(self.tbl)}").fetchall()}
        cols = list(schema)
        in_mem = getattr(self.store, "in_memory", True)
        rel_pq = str(pq_target.relative_to(self.store.project_dir) if not in_mem and pq_target.is_relative_to(self.store.project_dir) else pq_target).replace("\\", "/")
        canon_src = canonical_source_name(self.source_name)
        idx = next((i for i, s in enumerate(sources) if isinstance(s, Mapping) and str(s.get("name") or "") == self.source_name), None)
        if idx is None:
            idx = next((i for i, s in enumerate(sources) if isinstance(s, Mapping) and canonical_source_name(str(s.get("name") or "")) == canon_src), None)
        base = dict(sources[idx]) if idx is not None else {"name": self.source_name, "file_path": self.file_path, "unique_id_col": self.d_uid, "incremental_delta": True}
        entry = {**base, "parquet_path": rel_pq, "row_count": rows, "column_count": len(cols), "columns": cols, "schema": schema, "ingested_at": datetime.now(UTC).isoformat(), "status": "ready"}
        if not entry.get("unique_id_col"):
            entry["unique_id_col"] = self.d_uid
        if idx is not None:
            sources[idx] = entry
        else:
            sources.append(entry)
        self.store.write_config({**cfg, "sources": sources})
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
            con.execute(f"CREATE OR REPLACE TABLE {escape_identifier(self.bak_tbl)} AS {project_select_sql(con, self.bak_view)}")
            self.bak_ref = self.bak_tbl
        if self.target_pq is not None and self.pq_existed:
            self.pq_bak = self.target_pq.with_name(f".{self.target_pq.name}.{self.tok}.bak")
            shutil.copyfile(self.target_pq, self.pq_bak)
        pq_target = self.target_pq or Path(f"{self.source_name}.parquet")
        drop_rel(con, self.tbl)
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

    def rollback(self, con: Any) -> None:
        if self.committed:
            self.cleanup_temp(con)
            return
        if self.cfg_written:
            with contextlib.suppress(Exception):
                self.store.write_config(self.orig_cfg)
            self._restore_orig_counts()
        if self.target_pq is not None:
            if self.pq_bak is not None and self.pq_bak.is_file():
                with contextlib.suppress(Exception):
                    replace_atomic(self.pq_bak, self.target_pq)
            elif not self.pq_existed:
                with contextlib.suppress(OSError):
                    self.target_pq.unlink(missing_ok=True)
        drop_rel(con, self.tbl)
        if self.bak_ref == self.bak_tbl and table_exists(con, self.bak_tbl):
            con.execute(f"ALTER TABLE {escape_identifier(self.bak_tbl)} RENAME TO {escape_identifier(self.tbl)}")
        elif self.orig_view_sql:
            con.execute(self.orig_view_sql)
        self.cleanup_temp(con)


def _existing_stage_row_offset(con: Any, stage: _DeltaSourceStage | None) -> int:
    if stage is None or not stage.bak_ref or not table_exists(con, stage.bak_ref):
        return 0
    row = con.execute(f"SELECT COUNT(*) FROM {escape_identifier(stage.bak_ref)}").fetchone()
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
    while rel is not None and (chunk := rel.fetchmany(10_000)):
        ctx.check_cancelled()
        has_records = True
        chunk_records = _normalize_chunk_records(chunk, cols, uid_col, req.source_name, base_offset + total_ingested)
        total_ingested += len(chunk_records)
        inc_out = match_incremental_subgraph(con, store, chunk_records, clusters_table=clusters_tbl, threshold_weight=threshold_w, model_version=model_ver, persist=False, job_id=ctx.job_id, force_rescore=force_rescore)
        att, sng, br_cnt = _tally_incremental_batch(inc_out, all_bridges)
        directly_attached += att
        new_singletons += sng
        bridge_items_queued += br_cnt
        if stage is not None:
            stage.append_chunk(con, chunk_records)
    ctx.check_cancelled()
    if not has_records:
        att, sng, br_cnt = _tally_incremental_batch(match_incremental_subgraph(con, store, [], clusters_table=clusters_tbl, threshold_weight=threshold_w, model_version=model_ver, persist=False, job_id=ctx.job_id), all_bridges)
        directly_attached += att
        new_singletons += sng
        bridge_items_queued += br_cnt
    on_commit = (lambda: stage.commit(con)) if (stage is not None and has_records) else None
    persist_incremental_results(con, store, [], all_bridges, clusters_table=clusters_tbl, model_version=model_ver, total_records=total_ingested, job_id=ctx.job_id, on_commit=on_commit)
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
            model_ver, threshold_w, clusters_tbl = _resolve_incremental_model(con, store, cfg, (req.model_version or "").strip())
            has_file = bool(req.file_path.strip())
            if has_file or not table_exists(read_con, tbl):
                rel = stack.enter_context(open_delta_relation(read_con, store, req.file_path))
                cols = list(rel.columns) if rel is not None else []
                uid_col = _resolve_incremental_uid_col(cols, cfg, req.source_name)
                if has_file and rel is not None:
                    stage = _DeltaSourceStage(store, req.source_name, uid_col, req.file_path, [(str(c), str(t)) for c, t in zip(cols, rel.types, strict=False)])
                    stage.snapshot(con)
            else:
                cols = describe_cols(read_con, tbl)
                rel = read_con.sql(project_select_sql(read_con, tbl))
                uid_col = _resolve_incremental_uid_col(cols, cfg, req.source_name)
            total_ingested, directly_attached, new_singletons, bridge_items_queued = _run_incremental_batches(
                ctx, con, store, rel, cols, uid_col, req, clusters_tbl=clusters_tbl, threshold_w=threshold_w, model_ver=model_ver, stage=stage, force_rescore=has_file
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
    _save_incremental_job_stats(store, ctx.job_id, total_ingested, directly_attached, new_singletons, bridge_items_queued, model_version=model_ver)
    ctx.report_progress(100, 100, rows_out=total_ingested)


@router.post("/outputs/incremental", response_model=JobSubmitResponse, status_code=status.HTTP_202_ACCEPTED)
def submit_incremental_match(req: IncrementalMatchRequest, store: ProjectStore = Depends(get_current_store)) -> JobSubmitResponse:
    req.source_name = require_ident(req.source_name.strip(), "source_name")
    con = store.get_duckdb_cursor()
    try:
        _resolve_incremental_model(con, store, store.read_config(), (req.model_version or "").strip())
    finally:
        con.close()
    job_id = job_manager.submit_job(store=store, kind="incremental_match", params=req.model_dump(), runner=lambda ctx: _execute_incremental_job(ctx, store, req))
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
    return _parse_cutoff(mj.get("hairball_node_cutoff")) or (_parse_cutoff(cm.get("hairball_node_cutoff")) if isinstance(cm, Mapping) else None)


def _resolve_clusters_context(con: Any, store: ProjectStore, model_version: str | None = None) -> tuple[str | None, float, str | None, dict[str, Any], int]:
    cfg = store.read_config()
    found_ver, threshold, tbl, clean_req, hb_cutoff = _resolve_model_and_clusters_table(con, store, cfg, model_version)
    eff_ver = found_ver or clean_req
    return tbl, threshold, find_scored_source(store, eff_ver, fallback_any=clean_req is None), cfg, hb_cutoff


def _is_multisource_clusters(con: Any, clusters_tbl: str, cfg: Mapping[str, Any] | None, *, scored_src: str | None = '"scored_pairs"') -> bool:  # noqa: C901  # ponytail: split when next touched
    cl_cols = {c.lower() for c in describe_cols(con, clusters_tbl)}
    if "source_dataset" in cl_cols:
        return True
    eff_cfg = dict(cfg) if cfg else {}
    sources = eff_cfg.get("sources") or []
    if sources:
        return resolve_link_type(eff_cfg, len(sources)) != "dedupe_only"
    if eff_cfg and normalize_link_mode(eff_cfg.get("link_mode")) in ("dedupe", "dedupe_only"):
        return False
    if scored_src:
        is_tbl = not scored_src.lstrip().lower().startswith("read_parquet")
        if not is_tbl or table_exists(con, scored_src):
            sp_cols = {c.lower() for c in describe_cols(con, scored_src, is_table=is_tbl)}
            if {"source_dataset_l", "source_dataset_r"} <= sp_cols:
                sl_c = "LOWER(regexp_replace(TRIM(CAST(source_dataset_l AS VARCHAR)), '^(norm_|src_)', '', 'i'))"
                sr_c = "LOWER(regexp_replace(TRIM(CAST(source_dataset_r AS VARCHAR)), '^(norm_|src_)', '', 'i'))"
                if con.execute(f"SELECT 1 FROM {scored_src} WHERE {sl_c} != {sr_c} LIMIT 1").fetchone() is not None:
                    return True
                if con.execute(f"SELECT 1 FROM {scored_src} WHERE {sl_c} != (SELECT {sl_c} FROM {scored_src} LIMIT 1) LIMIT 1").fetchone() is not None:
                    return True
    return False


def _scored_pair_info(con: Any, use_composite: bool, *, scored_src: str | None = '"scored_pairs"', preferred_uid: str | None = None, source_canon_map: Mapping[str, str] | None = None) -> tuple[list[str], str, str, str] | None:
    if not scored_src:
        return None
    is_tbl = not scored_src.lstrip().lower().startswith("read_parquet")
    if is_tbl and not table_exists(con, scored_src):
        return None
    p_cols = describe_cols(con, scored_src, is_table=is_tbl)
    lmap = {c.lower(): c for c in p_cols}
    uid_l = resolve_pair_id_col(p_cols, "l", preferred_uid=preferred_uid, default="unique_id_l") or "unique_id_l"
    uid_r = resolve_pair_id_col(p_cols, "r", preferred_uid=preferred_uid, default="unique_id_r") or "unique_id_r"
    ql, qr = f"s.{escape_identifier(uid_l)}", f"s.{escape_identifier(uid_r)}"
    if use_composite and "source_dataset_l" in lmap and "source_dataset_r" in lmap:
        sl, sr = f"s.{escape_identifier(lmap['source_dataset_l'])}", f"s.{escape_identifier(lmap['source_dataset_r'])}"
        return p_cols, scored_src, _qualify_uid_sql(ql, sl, source_canon_map, lower_pfx=True), _qualify_uid_sql(qr, sr, source_canon_map, lower_pfx=True)
    return p_cols, scored_src, f"CAST({ql} AS VARCHAR)", f"CAST({qr} AS VARCHAR)"


def _intra_cluster_weights_cte_sql(sp_info: tuple[list[str], str, str, str], threshold_sql: str) -> str:
    _, sp_ref, sp_l, sp_r = sp_info
    return (
        f"intra_edges AS (SELECT m1.cluster_id, LEAST({sp_l}, {sp_r}) AS u_a, GREATEST({sp_l}, {sp_r}) AS u_b, MAX(COALESCE(s.match_weight, 0.0))::DOUBLE AS edge_weight "
        f"FROM {sp_ref} s JOIN members m1 ON {sp_l} = m1.uid JOIN members m2 ON {sp_r} = m2.uid AND m1.cluster_id = m2.cluster_id "
        f"WHERE COALESCE(s.match_weight, 0.0) >= {threshold_sql} AND {sp_l} != {sp_r} GROUP BY 1, 2, 3), "
        f"edge_counts AS (SELECT cluster_id, COUNT(*)::DOUBLE AS edge_cnt, ROUND(MIN(edge_weight), 4)::DOUBLE AS min_weight, ROUND(MAX(edge_weight), 4)::DOUBLE AS max_weight, ROUND(AVG(edge_weight), 4)::DOUBLE AS mean_weight FROM intra_edges GROUP BY cluster_id)"
    )


def _resolve_export_clusters_table(con: Any, raw_mv: str | None) -> str | None:
    if raw_mv:
        cands = [f"clusters_{v}" for v in _model_version_variants(raw_mv)]
        return next((t for t in cands if SAFE_IDENTIFIER_REGEX.match(t) and table_exists(con, t)), None)
    return resolve_active_clusters_table(con)


def _create_weighted_clusters_export_view(con: Any, store: ProjectStore, tbl: str, raw_mv: str | None) -> str | None:
    cl_cols = describe_cols(con, tbl)
    if {"min_weight", "max_weight", "mean_weight"} <= {c.lower() for c in cl_cols}:
        return None
    _, threshold, scored_src, cfg, _ = _resolve_clusters_context(con, store, raw_mv)
    q_tbl = escape_identifier(tbl)
    c_uid_col = _resolve_clusters_uid_col(con, tbl, cfg)
    use_comp = _is_multisource_clusters(con, tbl, cfg, scored_src=scored_src)
    src_canon_map = _configured_source_canon_map(cfg) if use_comp else None
    pref_uid = preferred_uid_from_cfg(cfg) or c_uid_col
    sp_info = _scored_pair_info(con, use_comp, scored_src=scored_src, preferred_uid=pref_uid, source_canon_map=src_canon_map)
    proj_cols = ", ".join(f"c.{escape_identifier(c)}" for c in cl_cols)
    view_name = f"_fused_exp_clusters_{uuid.uuid4().hex[:8]}"
    q_view = escape_identifier(view_name)
    if sp_info is None:
        con.execute(f"CREATE OR REPLACE VIEW {q_view} AS SELECT {proj_cols}, NULL::DOUBLE AS min_weight, NULL::DOUBLE AS max_weight, NULL::DOUBLE AS mean_weight FROM {q_tbl} c")
        return view_name
    m_uid = _clusters_uid_sql({c.lower() for c in cl_cols}, alias="c", is_ms=use_comp, source_canon_map=src_canon_map, lower_pfx=True, uid_col=c_uid_col)
    sizes_cte = f"cluster_sizes AS (SELECT CAST(cluster_id AS VARCHAR) AS cluster_id, COUNT(*)::INT AS size FROM {q_tbl} GROUP BY cluster_id)"
    members_cte = f"members AS (SELECT CAST(c.cluster_id AS VARCHAR) AS cluster_id, {m_uid} AS uid FROM {q_tbl} c JOIN cluster_sizes cs ON CAST(c.cluster_id AS VARCHAR) = cs.cluster_id WHERE cs.size > 1)"
    weights_cte = _intra_cluster_weights_cte_sql(sp_info, repr(float(threshold)))
    con.execute(
        f"CREATE OR REPLACE VIEW {q_view} AS WITH {sizes_cte}, {members_cte}, {weights_cte} "
        f"SELECT {proj_cols}, ec.min_weight, ec.max_weight, ec.mean_weight FROM {q_tbl} c LEFT JOIN edge_counts ec ON CAST(c.cluster_id AS VARCHAR) = ec.cluster_id"
    )
    return view_name


def _check_excel_cluster_row_limit(con: Any, tbl: str, orig_params: Mapping[str, Any]) -> bool:
    fmt = str(orig_params.get("format") or "parquet").lower()
    exp_type = str(orig_params.get("export_type") or "").lower()
    if fmt not in ("excel", "xlsx") and exp_type != "excel":
        return False
    where = orig_params.get("where_clause")
    if where:
        validate_where_clause(str(where))
    w_sql = f" WHERE {where}" if where else ""
    cnt_row = con.execute(f"SELECT COUNT(*) FROM {escape_identifier(tbl)}{w_sql}").fetchone()
    if (n := int((cnt_row or [0])[0] or 0)) > EXCEL_MAX_DATA_ROWS:
        raise ValueError(f"EXCEL_ROW_LIMIT_EXCEEDED: {n:,} > {EXCEL_MAX_DATA_ROWS:,}")
    return True


def execute_clusters_export_job(ctx: JobContext) -> Path:
    view_name: str | None = None
    orig_params = dict(ctx.params or {})
    raw_mv = str(orig_params["model_version"]) if orig_params.get("model_version") else None
    excel_checked = False
    with contextlib.closing(ctx.get_duckdb_cursor()) as con:
        if (tbl := _resolve_export_clusters_table(con, raw_mv)) is not None:
            excel_checked = _check_excel_cluster_row_limit(con, tbl, orig_params)
            view_name = _create_weighted_clusters_export_view(con, ctx.store, tbl, raw_mv)
    if view_name is not None or excel_checked:
        ctx.params = {**orig_params, **({"table_name": view_name} if view_name is not None else {}), **({"_excel_count_checked": True} if excel_checked else {})}
    try:
        return run_export_job(ctx)
    finally:
        ctx.params = orig_params
        if view_name is not None:
            with contextlib.closing(ctx.store.get_duckdb_cursor()) as dcon:
                drop_rel(dcon, view_name)


def _build_scored_clusters_query(q_tbl: str, q_c_uid: str, m_uid: str, weights_cte: str, *, hb_cutoff: int, threshold: float, limit: int, offset: int, min_density: float | None) -> tuple[str, list[float]]:
    hb_edge_cutoff = max(5000, hb_cutoff * 10)
    filter_density = min_density is not None and min_density > 0.0
    cte_limit = "" if filter_density else f" ORDER BY size DESC, cluster_id LIMIT {int(limit)} OFFSET {int(offset)}"
    density_expr = "CASE WHEN tc.size <= 1 THEN 1.0::DOUBLE ELSE LEAST(1.0::DOUBLE, (2.0 * COALESCE(ec.edge_cnt, 0.0)) / (tc.size::DOUBLE * (tc.size - 1)::DOUBLE)) END"
    base_ctes = (
        f"WITH top_clusters AS (SELECT CAST(cluster_id AS VARCHAR) AS cluster_id, COUNT(*)::INT AS size, CAST(MIN({q_c_uid}) AS VARCHAR) AS canonical_label FROM {q_tbl} GROUP BY cluster_id{cte_limit}), "
        f"members AS (SELECT CAST(c.cluster_id AS VARCHAR) AS cluster_id, {m_uid} AS uid FROM {q_tbl} c JOIN top_clusters tc ON CAST(c.cluster_id AS VARCHAR) = tc.cluster_id WHERE tc.size > 1), "
        f"{weights_cte}"
    )
    select_body = (
        f"SELECT tc.cluster_id, tc.size, {density_expr} AS density, "
        f"(tc.size > {hb_cutoff} OR COALESCE(ec.edge_cnt, 0) > {hb_edge_cutoff}) AS is_oversized_hairball, "
        f"tc.canonical_label, ec.min_weight, ec.max_weight, ec.mean_weight "
        f"FROM top_clusters tc LEFT JOIN edge_counts ec ON tc.cluster_id = ec.cluster_id"
    )
    if min_density is not None and min_density > 0.0:
        sql = f"{base_ctes}, scored_clusters AS ({select_body}) SELECT cluster_id, size, density, is_oversized_hairball, canonical_label, min_weight, max_weight, mean_weight FROM scored_clusters WHERE density >= ? ORDER BY size DESC, cluster_id LIMIT {int(limit)} OFFSET {int(offset)}"
        return sql, [threshold, float(min_density)]
    return f"{base_ctes} {select_body} ORDER BY tc.size DESC, tc.cluster_id", [threshold]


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
            if (sp_info := _scored_pair_info(con, use_comp, scored_src=scored_src, preferred_uid=pref_uid, source_canon_map=src_canon_map)) is None:
                raw_unscored = (
                    con.sql(
                        f"SELECT CAST(cluster_id AS VARCHAR) AS cluster_id, COUNT(*)::INT AS size, 1.0::DOUBLE AS density, (COUNT(*) > {hb_cutoff}) AS is_oversized_hairball, CAST(MIN({q_c_uid}) AS VARCHAR) AS canonical_label, NULL::DOUBLE AS min_weight, NULL::DOUBLE AS max_weight, NULL::DOUBLE AS mean_weight FROM {q_tbl} GROUP BY cluster_id ORDER BY size DESC, cluster_id LIMIT {int(limit)} OFFSET {int(offset)}"
                    )
                    .to_arrow_table()
                    .to_pylist()
                )
                return [ClusterSummaryItem.model_validate(r) for r in raw_unscored]
            m_uid = _clusters_uid_sql({c.lower() for c in describe_cols(con, tbl)}, alias="c", is_ms=use_comp, source_canon_map=src_canon_map, lower_pfx=True, uid_col=c_uid_col)
            sql, params = _build_scored_clusters_query(q_tbl, q_c_uid, m_uid, _intra_cluster_weights_cte_sql(sp_info, "?"), hb_cutoff=hb_cutoff, threshold=threshold, limit=limit, offset=offset, min_density=min_density)
            return [ClusterSummaryItem.model_validate(r) for r in con.execute(sql, params).to_arrow_table().to_pylist()]
    except HTTPException:
        raise
    except Exception as exc:
        raise prob(status.HTTP_500_INTERNAL_SERVER_ERROR, "CLUSTER_QUERY_FAILED", f"Failed to list clusters: {exc}", "Verify that DuckDB cluster and scored pairs tables are intact.") from exc


def _split_cluster_rec_uid(raw_u: str, raw_src: Any, *, is_multisource: bool, src_canon_map: Mapping[str, str]) -> tuple[str, str]:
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


def _merge_shadowed_enrich_records(con: Any, input_tables: Mapping[str, str], lookup_uids: list[str], eff_cfg: Mapping[str, Any], by_key: dict[tuple[str, str], dict[str, Any]], by_uid: dict[str, dict[str, Any]]) -> None:
    shadowed = {sk: f"src_{sk}" for sk, sv in input_tables.items() if sv.startswith("norm_") and table_exists(con, f"src_{sk}")}
    if not shadowed:
        return
    sb_key, sb_uid, _ = fetch_records_by_uids(con, shadowed, lookup_uids, skip_internal_cols=True, cfg=eff_cfg)
    for sk_pair, sv_row in sb_key.items():
        by_key.setdefault(sk_pair, sv_row)
    for su_key, su_row in sb_uid.items():
        by_uid.setdefault(su_key, su_row)


def _resolve_enriched_source(src: str, matched: Mapping[str, Any] | None, raw_u: str, bare_u: str, input_tables: Mapping[str, str], by_key: Mapping[tuple[str, str], dict[str, Any]], src_canon_map: Mapping[str, str]) -> str:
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


def _enrich_cluster_records(con: Any, store: ProjectStore, records: list[dict[str, Any]], *, uid_col: str = "unique_id", cfg: Mapping[str, Any] | None = None, is_multisource: bool | None = None) -> list[dict[str, Any]]:
    if not records or len(records[0]) > 3 or not any(r.get(uid_col) is not None for r in records):
        return records
    eff_cfg = dict(cfg if cfg is not None else store.read_config())
    src_canon_map = _configured_source_canon_map(eff_cfg)
    eff_srcs = eff_cfg.get("sources") or ()
    eff_ms = (any(bool(r.get("source_dataset")) for r in records) or (bool(eff_srcs) and resolve_link_type(eff_cfg, len(eff_srcs)) != "dedupe_only")) if is_multisource is None else is_multisource
    parsed = [_split_cluster_rec_uid(str(r.get(uid_col, "")), r.get("source_dataset"), is_multisource=eff_ms, src_canon_map=src_canon_map) for r in records]
    lookup_uids = list(
        dict.fromkeys(u for r, (src, bare_u) in zip(records, parsed, strict=True) if r.get(uid_col) is not None for u in ((str(r[uid_col]), bare_u, f"{src}:{bare_u}") if src and bare_u != str(r[uid_col]) else (str(r[uid_col]), bare_u)))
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
            (by_key.get((src, bare_u)) or by_key.get((src, raw_u)) or by_key_ci.get((src.lower(), bare_u)) or by_key_ci.get((src.lower(), raw_u)) or by_uid.get(bare_u) or by_uid.get(raw_u))
            if src
            else (by_uid.get(raw_u) or by_uid.get(bare_u))
        )
        extra = {k: v for k, v in (matched or {}).items() if k not in (uid_col, "unique_id", "source_dataset")}
        resolved_src = _resolve_enriched_source(src, matched, raw_u, bare_u, input_tables, by_key, src_canon_map)
        norm_rec = {**rec, **({"source_dataset": resolved_src} if resolved_src else {})}
        out.append({**extra, **norm_rec})
    return out


def _query_cluster_edges_and_stats(
    con: Any, tbl: str, cluster_id: str, c_uid_col: str, *, use_comp: bool, src_canon_map: Mapping[str, str], sp_info: tuple[list[str], str, str, str] | None, threshold: float
) -> tuple[list[dict[str, Any]], int, bool, float | None, float | None, float | None]:
    if sp_info is None:
        return [], 0, False, None, None, None
    p_cols, sp_ref, sp_l, sp_r = sp_info
    q_tbl = escape_identifier(tbl)
    m_uid = _clusters_uid_sql({c.lower() for c in describe_cols(con, tbl)}, alias="c", is_ms=use_comp, source_canon_map=src_canon_map, lower_pfx=True, uid_col=c_uid_col)
    s_proj = ", ".join(f"s.{escape_identifier(c)}" for c in p_cols)
    e_proj = ", ".join(escape_identifier(c) for c in p_cols)
    mw_col = next((c for c in p_cols if c.lower() == "match_weight"), None)
    mw_ord = f"COALESCE(CAST(s.{escape_identifier(mw_col)} AS DOUBLE), 0.0) DESC, " if mw_col is not None else ""
    cte_sql = (
        f"WITH uid_set AS (SELECT DISTINCT {m_uid} AS uid FROM {q_tbl} c WHERE CAST(c.cluster_id AS VARCHAR) = ?), "
        f"cluster_edges AS (SELECT {s_proj} FROM {sp_ref} s JOIN uid_set u1 ON {sp_l} = u1.uid JOIN uid_set u2 ON {sp_r} = u2.uid "
        f"WHERE COALESCE(s.match_weight, 0.0) >= ? AND {sp_l} != {sp_r} "
        f"QUALIFY ROW_NUMBER() OVER (PARTITION BY LEAST({sp_l}, {sp_r}), GREATEST({sp_l}, {sp_r}) ORDER BY {mw_ord}{sp_l} ASC, {sp_r} ASC) = 1) "
    )
    if mw_col is not None:
        q_mw = escape_identifier(mw_col)
        agg_sql = f"{cte_sql}SELECT COUNT(*)::INT, ROUND(MIN(CAST({q_mw} AS DOUBLE)), 4), ROUND(MAX(CAST({q_mw} AS DOUBLE)), 4), ROUND(AVG(CAST({q_mw} AS DOUBLE)), 4) FROM cluster_edges"
        ord_sql = f" ORDER BY COALESCE(CAST({q_mw} AS DOUBLE), 0.0) ASC"
    else:
        agg_sql = f"{cte_sql}SELECT COUNT(*)::INT, NULL::DOUBLE, NULL::DOUBLE, NULL::DOUBLE FROM cluster_edges"
        ord_sql = ""
    agg_row = con.execute(agg_sql, [cluster_id, threshold]).fetchone() or (0, None, None, None)
    total_edges = int(agg_row[0] or 0)
    if total_edges == 0:
        return [], 0, False, None, None, None
    min_w = float(agg_row[1]) if agg_row[1] is not None else None
    max_w = float(agg_row[2]) if agg_row[2] is not None else None
    mean_w = float(agg_row[3]) if agg_row[3] is not None else None
    edges = con.execute(f"{cte_sql}SELECT {e_proj} FROM cluster_edges{ord_sql} LIMIT 1000", [cluster_id, threshold]).to_arrow_table().to_pylist()
    return edges, total_edges, total_edges > 1000, min_w, max_w, mean_w


@router.get("/outputs/clusters/{cluster_id}", response_model=ClusterDetailResponse)
def get_cluster_detail(cluster_id: str, model_version: Annotated[str | None, Query()] = None, store: ProjectStore = Depends(get_current_store)) -> ClusterDetailResponse:
    try:
        with contextlib.closing(store.get_duckdb_cursor()) as con:
            tbl, threshold, scored_src, cfg, hb_cutoff = _resolve_clusters_context(con, store, model_version)
            if tbl is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Cluster '{cluster_id}' not found.")
            q_tbl = escape_identifier(tbl)
            cnt_row = con.execute(f"SELECT COUNT(*)::INT FROM {q_tbl} WHERE CAST(cluster_id AS VARCHAR) = ?", [cluster_id]).fetchone()
            total_records = int(cnt_row[0]) if cnt_row and cnt_row[0] is not None else 0
            if total_records == 0:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Cluster '{cluster_id}' not found.")
            c_uid_col = _resolve_clusters_uid_col(con, tbl, cfg)
            raw_rows = con.execute(f"{project_select_sql(con, tbl)} WHERE CAST(cluster_id AS VARCHAR) = ? ORDER BY CAST({escape_identifier(c_uid_col)} AS VARCHAR) ASC LIMIT {int(hb_cutoff)}", [cluster_id]).to_arrow_table().to_pylist()
            use_comp = _is_multisource_clusters(con, tbl, cfg, scored_src=scored_src)
            src_canon_map = _configured_source_canon_map(cfg) if use_comp else {}
            records = _enrich_cluster_records(con, store, raw_rows, uid_col=c_uid_col, cfg=cfg, is_multisource=use_comp)
            pref_uid = preferred_uid_from_cfg(cfg) or c_uid_col
            sp_info = _scored_pair_info(con, use_comp, scored_src=scored_src, preferred_uid=pref_uid, source_canon_map=src_canon_map)
            edges, total_edges, edges_trunc, min_w, max_w, mean_w = _query_cluster_edges_and_stats(con, tbl, cluster_id, c_uid_col, use_comp=use_comp, src_canon_map=src_canon_map, sp_info=sp_info, threshold=threshold)
            return ClusterDetailResponse(
                cluster_id=cluster_id,
                records=records,
                edges=edges,
                total_records=total_records,
                total_edges=total_edges,
                records_truncated=total_records > hb_cutoff,
                edges_truncated=edges_trunc,
                min_weight=min_w,
                max_weight=max_w,
                mean_weight=mean_w,
            )
    except HTTPException:
        raise
    except Exception as exc:
        raise prob(status.HTTP_500_INTERNAL_SERVER_ERROR, "CLUSTER_QUERY_FAILED", f"Failed to retrieve cluster '{cluster_id}': {exc}", "Verify that DuckDB cluster and scored pairs tables are intact.") from exc


def _extract_job_model_version(job_params: Any) -> str | None:
    if isinstance(job_params, Mapping) and isinstance(raw := job_params.get("model_version"), str) and raw.strip():
        return canonical_model_version_id(raw.strip())
    return None


def _bridge_matches_version_filter(job_mv: str | None, req_ver: str | None, active_ver: str | None) -> bool:
    if not req_ver:
        return True
    target = canonical_model_version_id(req_ver)
    if job_mv is not None:
        return job_mv == target
    return active_ver is None or canonical_model_version_id(active_ver) == target


@router.get("/outputs/bridges", response_model=list[BridgeItemResponse])
def list_bridge_items(model_version: Annotated[str | None, Query()] = None, store: ProjectStore = Depends(get_current_store)) -> list[BridgeItemResponse]:
    clean_mv = model_version.strip() or None if isinstance(model_version, str) else None
    active_mv_obj = store.get_active_or_latest_model()
    active_ver = str(active_mv_obj.version) if active_mv_obj and active_mv_obj.version else None
    eff_filter = clean_mv or active_ver
    with store.get_sqlite_session() as session:
        rows = session.execute(select(BridgeResolution, Job.created_at, Job.params_json).outerjoin(Job, BridgeResolution.incremental_job_id == Job.id).where(BridgeResolution.status == "pending")).all()
        items: list[BridgeItemResponse] = []
        for r, job_created, job_params in rows:
            job_mv = _extract_job_model_version(job_params)
            if not _bridge_matches_version_filter(job_mv, eff_filter, active_ver):
                continue
            cids, weights = _parse_bridge_candidates(r.candidate_cluster_ids_json)
            items.append(
                BridgeItemResponse(
                    id=str(r.id),
                    record_id=str(r.uid),
                    source_dataset=str(r.src or ""),
                    candidate_cluster_ids=cids,
                    match_weights=weights,
                    model_version=job_mv,
                    created_at=(jc.isoformat() if (jc := cast("datetime | None", job_created)) is not None else datetime.now(UTC).isoformat()),
                )
            )
        return items


def _apply_bridge_resolution_to_clusters(store: ProjectStore, br_uid: str, cand_cids: list[str], action: str, target_cid: str, *, br_src: str | None = None, model_version: str | None = None) -> Callable[[bool], None] | None:
    try:
        return apply_bridge_resolution_to_clusters(store, br_uid, cand_cids, action, target_cid, br_src=br_src, model_version=model_version)
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Failed to persist bridge resolution to cluster store: {exc}") from exc


def _default_bridge_target_cid(br_id: str, action: str, cands: list[str], weights: Mapping[str, float]) -> str:
    if action == "new_cluster" or not cands:
        return f"bridge_{br_id}"
    if action == "attach" and weights:
        return max(cands, key=lambda cid: weights.get(cid, float("-inf")))
    return cands[0]


@with_db_retry()
def _load_pending_bridge(store: ProjectStore, bridge_id: str, req: BridgeResolveRequest) -> tuple[str, str, list[str], str, str | None]:
    with store.get_sqlite_session() as session:
        if (br := session.get(BridgeResolution, bridge_id)) is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Bridge item '{bridge_id}' not found")
        if br.status == "resolved":
            raise prob(status.HTTP_409_CONFLICT, "BRIDGE_ALREADY_RESOLVED", f"Bridge item '{bridge_id}' has already been resolved.", "Refresh the pending bridge items list before resolving.")
        cands, weights = _parse_bridge_candidates(br.candidate_cluster_ids_json)
        if req.action in ("attach", "merge") and req.target_cluster_id is not None and req.target_cluster_id not in cands:
            raise prob(status.HTTP_422_UNPROCESSABLE_CONTENT, "INVALID_TARGET_CLUSTER_ID", f"target_cluster_id '{req.target_cluster_id}' is not in candidate_cluster_ids {cands}.", "Specify a target_cluster_id from candidate_cluster_ids.")
        tcid = str(req.target_cluster_id if req.target_cluster_id is not None else _default_bridge_target_cid(str(br.id), req.action, cands, weights))
        job_obj = session.get(Job, br.incremental_job_id) if br.incremental_job_id else None
        return str(br.uid), str(br.src or ""), cands, tcid, _extract_job_model_version(job_obj.params_json if job_obj else None)


def _update_parent_bridge_job_and_staleness(session: Any, br_row: BridgeResolution, action: str) -> None:
    if br_row.incremental_job_id and (job_obj := session.get(Job, br_row.incremental_job_id)) is not None:
        params = dict(job_obj.params_json or {})
        stat_key = "new_singletons" if action == "new_cluster" else "directly_attached"
        params[stat_key] = int(params.get(stat_key) or 0) + 1
        if "bridge_items_queued" in params and isinstance(params["bridge_items_queued"], int):
            params["bridge_items_queued"] = max(0, params["bridge_items_queued"] - 1)
        job_obj.params_json = params
        session.add(job_obj)
    _mark_stages_stale(session, ("export", "outputs"), "Cluster assignments updated by bridge resolution")


def _finite_weight(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return round(float(val), 4)
    return None


def _merge_bridge_candidate_entry(out: list[Any], pos: dict[str, int], mapped: str, item: Any) -> bool:
    w_in = _finite_weight(item.get("weight")) if isinstance(item, Mapping) else None
    if mapped not in pos:
        entry: Any = {**item, "id": mapped} if isinstance(item, Mapping) else mapped
        pos[mapped] = len(out)
        out.append(entry)
        return False
    if w_in is not None:
        idx = pos[mapped]
        prev = out[idx]
        prev_w = _finite_weight(prev.get("weight")) if isinstance(prev, Mapping) else None
        best_w = max(prev_w, w_in) if prev_w is not None else w_in
        out[idx] = {**(dict(prev) if isinstance(prev, Mapping) else {}), "id": mapped, "weight": best_w}
    return True


def _rewrite_bridge_candidates(raw: Sequence[Any] | None, old_cids: AbstractSet[str], target_cid: str) -> tuple[list[Any], bool]:
    out: list[Any] = []
    pos: dict[str, int] = {}
    changed = False
    for item in raw or ():
        cid = str(item.get("id", "")).strip() if isinstance(item, Mapping) else str(item).strip()
        if not cid:
            continue
        mapped = target_cid if cid in old_cids else cid
        if mapped != cid:
            changed = True
        if _merge_bridge_candidate_entry(out, pos, mapped, item):
            changed = True
    return out, changed


def _rewrite_pending_bridges_after_merge(session: Any, br_row: BridgeResolution, cand_cids: Sequence[str], target_cid: str) -> None:
    old_cids = {c for c in cand_cids if c != target_cid}
    if not old_cids:
        return
    br_job = session.get(Job, br_row.incremental_job_id) if br_row.incremental_job_id else None
    br_mv = _extract_job_model_version(br_job.params_json if br_job else None)
    active_mv = session.scalar(select(ModelVersion.version).where(ModelVersion.applied.is_(True)))
    active_ver = str(active_mv) if active_mv else None
    eff_filter = br_mv or active_ver
    rows = session.execute(select(BridgeResolution, Job.params_json).outerjoin(Job, BridgeResolution.incremental_job_id == Job.id).where(BridgeResolution.status == "pending", BridgeResolution.id != br_row.id)).all()
    for other_br, other_params in rows:
        if not _bridge_matches_version_filter(_extract_job_model_version(other_params), eff_filter, active_ver):
            continue
        rewritten, changed = _rewrite_bridge_candidates(other_br.candidate_cluster_ids_json, old_cids, target_cid)
        if changed:
            other_br.candidate_cluster_ids_json = rewritten
            flag_modified(other_br, "candidate_cluster_ids_json")
            session.add(other_br)


@with_db_retry()
def _commit_bridge_resolved(store: ProjectStore, bridge_id: str, action: str, target_cid: str, cand_cids: Sequence[str] | None = None) -> None:
    with store.get_sqlite_session() as session:
        if (br_row := session.get(BridgeResolution, bridge_id)) is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Bridge item '{bridge_id}' not found")
        if br_row.status == "resolved":
            raise prob(status.HTTP_409_CONFLICT, "BRIDGE_ALREADY_RESOLVED", f"Bridge item '{bridge_id}' has already been resolved.", "Refresh the pending bridge items list before resolving.")
        br_row.status, br_row.resolution_action, br_row.target_cluster_id, br_row.resolved_at = "resolved", action, target_cid, datetime.now(UTC)
        session.add(br_row)
        if action == "merge":
            eff_cands = list(cand_cids) if cand_cids is not None else _parse_bridge_candidates(br_row.candidate_cluster_ids_json)[0]
            _rewrite_pending_bridges_after_merge(session, br_row, eff_cands, target_cid)
        _update_parent_bridge_job_and_staleness(session, br_row, action)
        session.commit()


@router.post("/outputs/bridges/{bridge_id}/resolve", response_model=BridgeResolveResponse)
def resolve_bridge(bridge_id: str, req: BridgeResolveRequest, store: ProjectStore = Depends(get_current_store)) -> BridgeResolveResponse:
    lock_ctx = getattr(store, "_lock", None) or contextlib.nullcontext()
    with lock_ctx:
        br_uid, br_src, cand_cids, target_cid, br_mv = _load_pending_bridge(store, bridge_id, req)
        finalize_clusters = _apply_bridge_resolution_to_clusters(store, br_uid, cand_cids, req.action, target_cid, br_src=br_src, model_version=br_mv)
        try:
            _commit_bridge_resolved(store, bridge_id, req.action, target_cid, cand_cids=cand_cids)
        except Exception:
            if callable(finalize_clusters):
                finalize_clusters(False)
            raise
        if callable(finalize_clusters):
            finalize_clusters(True)
    for ns in ("tables", "dashboard", "outputs", "charts"):
        invalidate_cache_sync(ns)
    return BridgeResolveResponse(bridge_id=bridge_id, status="resolved")
