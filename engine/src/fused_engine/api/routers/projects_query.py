"""Benchmark dataset loading, table preview, grid query, and read-only SQL routes."""

from __future__ import annotations

import contextlib
import logging
import re
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import text
from sqlglot import exp

from fused_engine.api.deps import get_current_store, get_optional_store, prob, require_col, require_ident, verify_token
from fused_engine.api.responses import CustomORJSONResponse
from fused_engine.cache import cache, invalidate_cache_sync
from fused_engine.presets import _BUNDLED_DATASETS, _PRESET_CONFIGS
from fused_engine.schemas import (
    BenchmarkDatasetInfo,
    ColumnSchema,
    GridQueryRequest,
    LoadDatasetRequest,
    LoadDatasetResponse,
    MacroDefinition,
    QueryExecuteRequest,
    QueryExecuteResponse,
    TablePreviewResponse,
    TableSchemaResponse,
    TableSummary,
)
from fused_engine.sqlutil import (
    ReadOnlySQLViolationError,
    count_table_rows,
    escape_identifier,
    explain_prefix,
    fetch_arrow_page,
    is_explain_analyze,
    resolve_resources_dir,
    sql_str,
    validate_read_only_sql,
)
from fused_engine.storage.store import ProjectStore, StageName, is_path_locked_in_process

if TYPE_CHECKING:
    from collections.abc import Mapping

    from fused_engine.ingest import IngestPipeline

from fused_engine.api.routers.projects_crud import (
    _PROJECT_LIFECYCLE_LOCK,
    _activate_project_store,
    _check_no_active_jobs,
    _preset_base_dir,
    _record_recent_project,
    _resolve_project_path,
    _switch_store,
)

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Projects"], dependencies=[Depends(verify_token)])
SORTED_OFFSET_CAP = 10_000
_DATASET_FILES: dict[str, list[tuple[str, str]]] = {
    "fake_1000": [("fake_1000", "fake_1000.parquet")],
    "historical_50k": [("historical_50k", "historical_50k.parquet")],
    "febrl3": [("febrl3", "febrl3.parquet")],
    "febrl4": [("febrl4a", "febrl4a.parquet"), ("febrl4b", "febrl4b.parquet")],
    "transactions_origin_destination": [
        ("transactions_origin", "transactions_origin.parquet"),
        ("transactions_destination", "transactions_destination.parquet"),
    ],
}
_CANONICAL_DATASET_IDS: dict[str, str] = {
    "fake_1000": "fake_1000",
    "historical_50k": "historical_50k",
    "febrl3": "febrl3",
    "febrl3_link_and_dedupe": "febrl3_link_and_dedupe",
    "febrl4": "febrl4",
    "febrl4a_4b": "febrl4",
    "transactions_origin_destination": "transactions_origin_destination",
}


@router.get("/projects/datasets", response_model=list[BenchmarkDatasetInfo])
def list_project_datasets() -> list[BenchmarkDatasetInfo]:
    return _BUNDLED_DATASETS


def _open_and_activate_preset(target_dir: Path, canonical_id: str) -> ProjectStore:
    return _activate_project_store(target_dir, project_name=canonical_id, force=True)


def _resolve_custom_preset_dir(path: str) -> Path:
    if "\0" in path:
        raise prob(
            status.HTTP_400_BAD_REQUEST,
            "INVALID_PROJECT_PATH",
            "Custom project path contains invalid characters.",
            "Provide a valid filesystem path without null bytes.",
        )
    stripped = path.strip()
    if not stripped:
        raise prob(
            status.HTTP_400_BAD_REQUEST,
            "INVALID_PROJECT_PATH",
            "Custom project path cannot be whitespace.",
            "Provide a valid directory path or omit 'path'.",
        )
    try:
        preset_dir = _resolve_project_path(stripped)
        is_file = preset_dir.exists() and preset_dir.is_file()
        is_non_empty = preset_dir.exists() and not is_file and any(preset_dir.iterdir())
    except HTTPException:
        raise
    except (ValueError, OSError) as exc:
        raise prob(
            status.HTTP_400_BAD_REQUEST,
            "INVALID_PROJECT_PATH",
            f"Invalid project path: {path}",
            "Provide a valid, accessible filesystem path.",
        ) from exc
    if is_file:
        raise prob(
            status.HTTP_400_BAD_REQUEST,
            "INVALID_PROJECT_PATH",
            f"Project path exists and is a file: {path}",
            "Provide a directory path, not an existing file.",
        )
    if is_non_empty:
        raise prob(
            status.HTTP_409_CONFLICT,
            "PROJECT_DIR_NOT_EMPTY",
            f"Target directory already exists and is not empty: {path}",
            "Provide an empty directory path or omit 'path' to use an app-managed preset directory.",
        )
    return preset_dir


def _cleanup_orphan_preset_dirs(base_presets: Path, canonical_id: str) -> None:
    if not base_presets.is_dir():
        return
    orphan_re = re.compile(rf"^preset_{re.escape(canonical_id)}_[0-9a-f]{{6}}$")
    for orphan in base_presets.iterdir():
        if orphan_re.match(orphan.name) and orphan.is_dir() and not is_path_locked_in_process(orphan / ".fuse.lock"):
            shutil.rmtree(orphan, ignore_errors=True)


def _ensure_preset_store(canonical_id: str, path: str | None = None) -> ProjectStore:
    with _PROJECT_LIFECYCLE_LOCK:
        if path is not None:
            custom_dir = _resolve_custom_preset_dir(path)
            _check_no_active_jobs(force=True)
            return _open_and_activate_preset(custom_dir, canonical_id)
        _check_no_active_jobs(force=True)
        base_presets = _preset_base_dir()
        default_dir = base_presets / f"preset_{canonical_id}"
        prev = get_optional_store()
        if prev is not None and not prev.in_memory and prev.project_dir.resolve() == default_dir.resolve():
            _switch_store(None, force=True)
        _cleanup_orphan_preset_dirs(base_presets, canonical_id)
        if default_dir.exists():
            shutil.rmtree(default_dir, ignore_errors=True)
        target = (
            default_dir if not default_dir.exists() else base_presets / f"preset_{canonical_id}_{uuid.uuid4().hex[:6]}"
        )
        return _open_and_activate_preset(target, canonical_id)


def _materialize_preset_norm_tables(
    store: ProjectStore, loaded_sources: list[str], preset_cfg: Mapping[str, object]
) -> bool:
    from fused_engine.libraries import SynonymStore
    from fused_engine.normalize import materialize_source_norm

    if not loaded_sources or not isinstance(raw_macros := preset_cfg.get("macros"), list):
        return False
    ok = True
    with contextlib.closing(store.get_duckdb_cursor()) as cur:
        syn_store = SynonymStore(store)
        macros_objs = [MacroDefinition.model_validate(m) for m in raw_macros]
        for src_name in loaded_sources:
            try:
                materialize_source_norm(store, cur, src_name, macros_objs, syn_store)
            except Exception:
                ok = False
                logger.debug("Failed to materialize normalized table for %s", src_name, exc_info=True)
    return ok


def _ingest_febrl3_split(store: ProjectStore, pipeline: IngestPipeline, datasets_dir: Path) -> tuple[list[str], int]:
    base_pq = datasets_dir / "febrl3.parquet"
    if not base_pq.is_file():
        raise prob(
            status.HTTP_404_NOT_FOUND,
            "DATASET_FILE_NOT_FOUND",
            f"Bundled dataset file 'febrl3.parquet' not found at {datasets_dir}",
            "Ensure the FUSE resources directory is installed or set FUSE_RESOURCES_DIR.",
        )
    temp_dir = Path(tempfile.gettempdir()) if store.in_memory else store.temp_dir
    temp_dir.mkdir(parents=True, exist_ok=True)
    split_id = uuid.uuid4().hex
    pq_a, pq_b = temp_dir / f"febrl3_a_{split_id}.parquet", temp_dir / f"febrl3_b_{split_id}.parquet"
    loaded_sources, total_rows = list[str](), 0
    try:
        with contextlib.closing(store.get_duckdb_cursor()) as split_cur:
            base_pq_sql = sql_str(base_pq.as_posix())
            cols_sql = ", ".join(
                escape_identifier(str(r[0]))
                for r in split_cur.execute(f"DESCRIBE SELECT * FROM read_parquet({base_pq_sql})").fetchall()  # noqa: S608
            )
            for mod_val, out_pq in ((1, pq_a), (0, pq_b)):
                split_cur.execute(
                    f"COPY (SELECT {cols_sql} FROM (SELECT {cols_sql}, ROW_NUMBER() OVER (ORDER BY unique_id) AS _rn FROM read_parquet({base_pq_sql})) WHERE _rn % 2 = {mod_val}) TO {sql_str(out_pq.as_posix())} (FORMAT PARQUET, COMPRESSION ZSTD)"  # noqa: S608
                )
        for src_name, split_pq in (("febrl3_a", pq_a), ("febrl3_b", pq_b)):
            res = pipeline.ingest_source(source_name=src_name, file_path=split_pq, unique_id_col="unique_id")
            loaded_sources.append(res.source_name)
            total_rows += res.row_count
    finally:
        for tmp_pq in (pq_a, pq_b):
            with contextlib.suppress(OSError):
                tmp_pq.unlink(missing_ok=True)
    return loaded_sources, total_rows


def _ingest_standard_dataset(canonical_id: str, pipeline: IngestPipeline, datasets_dir: Path) -> tuple[list[str], int]:
    loaded_sources, total_rows = list[str](), 0
    for src_name, filename in _DATASET_FILES.get(canonical_id, [(canonical_id, f"{canonical_id}.parquet")]):
        pq_path = datasets_dir / filename
        if not pq_path.is_file():
            raise prob(
                status.HTTP_404_NOT_FOUND,
                "DATASET_FILE_NOT_FOUND",
                f"Bundled dataset file '{filename}' not found at {datasets_dir}",
                "Ensure the FUSE resources directory is installed or set FUSE_RESOURCES_DIR.",
            )
        res = pipeline.ingest_source(source_name=src_name, file_path=pq_path, unique_id_col="unique_id")
        loaded_sources.append(res.source_name)
        total_rows += res.row_count
    return loaded_sources, total_rows


def _format_project_rel_path(project_dir: Path, target: Path) -> str:
    resolved = target.resolve()
    try:
        return resolved.relative_to(project_dir.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def _apply_preset_config(
    store: ProjectStore, canonical_id: str, loaded_sources: list[str], preset_cfg: Mapping[str, object] | None
) -> None:
    from fused_engine.ingest import get_effective_sources_dir

    eff_sources_dir = get_effective_sources_dir(store) if canonical_id == "febrl3_link_and_dedupe" else None

    def _mutate(cfg: dict[str, Any]) -> None:
        for src in cfg.get("sources") or []:
            if isinstance(src, dict) and src.get("name") in loaded_sources:
                src["truth_col"] = "cluster"
                if eff_sources_dir is not None:
                    src["file_path"] = _format_project_rel_path(
                        store.project_dir, eff_sources_dir / f"{src['name']}.parquet"
                    )
        if preset_cfg:
            for k in (
                "link_mode",
                "semantic_types",
                "macros",
                "blocking",
                "comparisons",
                "training_rules",
                "deterministic_matching_rules",
                "deterministic_recall",
            ):
                if k in preset_cfg:
                    cfg[k] = preset_cfg[k]

    store.update_config(_mutate)


def _finalize_preset_stages(
    store: ProjectStore, canonical_id: str, loaded_sources: list[str], preset_cfg: Mapping[str, object] | None
) -> list[str]:
    from fused_engine.profile import submit_profile_job

    with contextlib.suppress(Exception):
        store.mark_stage_done("ingest", invalidate_downstream=True, reason=f"Preset '{canonical_id}' loaded")
    if preset_cfg:
        norm_ok = _materialize_preset_norm_tables(store, loaded_sources, preset_cfg)
        stages_to_mark: tuple[StageName, ...] = (
            ("normalize", "blocking", "comparisons") if norm_ok else ("blocking", "comparisons")
        )
        for stage_name in stages_to_mark:
            with contextlib.suppress(Exception):
                store.mark_stage_done(
                    stage_name, invalidate_downstream=False, reason=f"Preset '{canonical_id}' applied"
                )
    profile_job_ids: list[str] = []
    for src_name in loaded_sources:
        with contextlib.suppress(Exception):
            profile_job_ids.append(submit_profile_job(store, src_name))
    return profile_job_ids


@router.post("/projects/datasets/{dataset_id}/load", response_model=LoadDatasetResponse)
def load_project_dataset(
    dataset_id: str,
    create_or_switch: bool = False,
    body: LoadDatasetRequest | None = None,
    store: ProjectStore | None = Depends(get_optional_store),
) -> LoadDatasetResponse:
    from fused_engine.ingest import IngestPipeline

    canonical_id = _CANONICAL_DATASET_IDS.get(dataset_id)
    if canonical_id is None:
        known_ids = {d.name for d in _BUNDLED_DATASETS} | set(_DATASET_FILES)
        raise prob(
            status.HTTP_404_NOT_FOUND,
            "DATASET_NOT_FOUND",
            f"Bundled dataset '{dataset_id}' not found",
            f"Choose from available bundled datasets: {', '.join(sorted(known_ids))}.",
        )
    with _PROJECT_LIFECYCLE_LOCK:
        if (
            store is None
            or create_or_switch
            or (body.create_or_switch if body else False)
            or bool(body and body.path is not None)
        ):
            active_store = _ensure_preset_store(canonical_id, path=body.path if body else None)
        else:
            _check_no_active_jobs(store=store)
            active_store = store
    res_dir = resolve_resources_dir()
    datasets_dir = (res_dir / "datasets") if (res_dir / "datasets").is_dir() or not res_dir.is_dir() else res_dir
    pipeline = IngestPipeline(active_store)
    if canonical_id == "febrl3_link_and_dedupe":
        loaded_sources, total_rows = _ingest_febrl3_split(active_store, pipeline, datasets_dir)
    else:
        loaded_sources, total_rows = _ingest_standard_dataset(canonical_id, pipeline, datasets_dir)
    preset_cfg = _PRESET_CONFIGS.get(canonical_id)
    _apply_preset_config(active_store, canonical_id, loaded_sources, preset_cfg)
    profile_job_ids = _finalize_preset_stages(active_store, canonical_id, loaded_sources, preset_cfg)
    _record_recent_project(active_store)
    invalidate_cache_sync()
    return LoadDatasetResponse(
        status="loaded",
        dataset=canonical_id,
        path=str(active_store.project_dir),
        sources=loaded_sources,
        row_count=total_rows,
        preset_applied=bool(preset_cfg),
        profile_job_ids=profile_job_ids,
    )


@router.get("/tables", response_model=list[TableSummary], tags=["Tables"])
@cache(expire=60, namespace="tables")
def list_tables(
    backend: str = Query("duckdb", pattern="^(duckdb|sqlite|all)$"),
    table_type: Literal["table", "view"] | None = Query(None, description="'table' | 'view'"),
    store: ProjectStore = Depends(get_current_store),
) -> list[TableSummary]:
    summaries: list[TableSummary] = []
    if backend in ("duckdb", "all"):
        with contextlib.closing(store.get_duckdb_cursor()) as con:
            rows = (
                con.execute(
                    "SELECT table_name, table_type FROM information_schema.tables WHERE table_schema = 'main' AND lower(table_type) IN (?, ?)",
                    [table_type.lower(), "view" if table_type == "view" else "base table"],
                ).fetchall()
                if table_type
                else con.execute(
                    "SELECT table_name, table_type FROM information_schema.tables WHERE table_schema = 'main'"
                ).fetchall()
            )
            summaries.extend(
                TableSummary(
                    name=str(r[0]),
                    type="view" if "view" in str(r[1]).lower() else "table",
                    backend="duckdb",
                    approx_row_count=store.get_table_count(str(r[0])),
                )
                for r in rows
            )
    if backend in ("sqlite", "all"):
        with store.get_sqlite_session() as session:
            sqlite_rows = (
                session.execute(
                    text(
                        "SELECT name, type FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' AND type = :ttype"
                    ),
                    {"ttype": table_type.lower()},
                ).fetchall()
                if table_type
                else session.execute(
                    text(
                        "SELECT name, type FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%'"
                    )
                ).fetchall()
            )
            summaries.extend(TableSummary(name=str(sr[0]), type=str(sr[1]), backend="sqlite") for sr in sqlite_rows)
    return summaries


def _fetch_table_schema(table_name: str, store: ProjectStore) -> TableSchemaResponse:
    with contextlib.suppress(Exception), contextlib.closing(store.get_duckdb_cursor()) as cur:
        q = "SELECT column_name, data_type, is_nullable FROM information_schema.columns WHERE table_schema = 'main' AND table_name = ?"
        for cand in (table_name, f"src_{table_name}"):
            if duck_rows := cur.execute(q, [cand]).fetchall():
                return TableSchemaResponse(
                    table_name=cand,
                    backend="duckdb",
                    columns=[
                        ColumnSchema(
                            name=str(r[0]), type=str(r[1]), nullable=str(r[2]).upper() == "YES", primary_key=False
                        )
                        for r in duck_rows
                    ],
                )
    with contextlib.suppress(Exception), store.get_sqlite_session() as session:
        sql_rows = session.execute(text(f"PRAGMA table_info({escape_identifier(table_name)})")).fetchall()
        if sql_rows:
            return TableSchemaResponse(
                table_name=table_name,
                backend="sqlite",
                columns=[
                    ColumnSchema(name=str(r[1]), type=str(r[2]), nullable=not bool(r[3]), primary_key=bool(r[5]))
                    for r in sql_rows
                ],
            )
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND, detail=f"Table or view '{table_name}' not found in DuckDB or SQLite"
    )


@router.get("/tables/{table_name}/schema", response_model=TableSchemaResponse, tags=["Tables"])
@cache(expire=120, namespace="tables")
def get_table_schema(table_name: str, store: ProjectStore = Depends(get_current_store)) -> TableSchemaResponse:
    require_ident(table_name, "table name")
    return _fetch_table_schema(table_name, store)


def _resolve_table_query_clauses(
    col_names: list[str],
    sort_col: str | None,
    sort_dir: str,
    filter_col: str | None,
    filter_val: str | None,
    offset: int,
) -> tuple[str, bool, str | None]:
    col_lookup = {c: c for c in col_names}
    safe_sort_col = col_lookup.get(sort_col) if sort_col else None
    if sort_col and safe_sort_col is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid sort column '{sort_col}'. Available columns: {col_names}",
        )
    safe_filter_col = col_lookup.get(filter_col) if filter_col else None
    if filter_col and safe_filter_col is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid filter column '{filter_col}'. Available columns: {col_names}",
        )
    order_sql = ""
    if safe_sort_col:
        if offset > SORTED_OFFSET_CAP:
            raise prob(
                status.HTTP_400_BAD_REQUEST,
                "SORTED_OFFSET_CAP_EXCEEDED",
                f"Sorted pagination offset ({offset}) cannot exceed {SORTED_OFFSET_CAP} rows (P-08).",
                "Filter the dataset or use an unsorted preview for offsets > 10,000.",
            )
        dir_norm = sort_dir.strip().lower()
        if dir_norm not in ("asc", "desc"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid sort direction '{sort_dir}'. Expected 'asc' or 'desc'.",
            )
        sort_kw = "ASC" if dir_norm == "asc" else "DESC"
        order_sql = f" ORDER BY {escape_identifier(safe_sort_col)} {sort_kw}"
    return order_sql, bool(safe_filter_col and filter_val is not None and filter_val != ""), safe_filter_col


def _query_table_page(
    table_name: str,
    limit: int,
    offset: int,
    sort_col: str | None,
    sort_dir: str,
    store: ProjectStore,
    filter_col: str | None = None,
    filter_val: str | None = None,
) -> TablePreviewResponse:
    require_ident(table_name, "table name")
    for col_arg, label in ((sort_col, "sort_col"), (filter_col, "filter_col")):
        if col_arg:
            require_col(col_arg, label)
    schema = _fetch_table_schema(table_name, store)
    resolved = schema.table_name
    col_names = [c.name for c in schema.columns]
    order_sql, has_filter, safe_filter_col = _resolve_table_query_clauses(
        col_names, sort_col, sort_dir, filter_col, filter_val, offset
    )
    esc_table, col_proj = escape_identifier(resolved), ", ".join(escape_identifier(c) for c in col_names)
    if schema.backend == "duckdb":
        with contextlib.closing(store.get_duckdb_cursor()) as cur:
            where_sql = (
                f" WHERE contains(lower(CAST({escape_identifier(safe_filter_col)} AS VARCHAR)), lower(?))"
                if has_filter and safe_filter_col
                else ""
            )
            params = [filter_val] if has_filter else None
            total_rows = (
                int((cur.execute(f"SELECT COUNT(*) FROM {esc_table}{where_sql}", params).fetchone() or (0,))[0])  # noqa: S608
                if has_filter
                else count_table_rows(cur, resolved, store)
            )
            _, rows = fetch_arrow_page(
                cur,
                f"SELECT {col_proj} FROM {esc_table}{where_sql}{order_sql} LIMIT {int(limit)} OFFSET {int(offset)}",  # noqa: S608
                params,
            )
            return TablePreviewResponse(
                table_name=resolved, columns=col_names, rows=rows, total_rows=total_rows, offset=offset, limit=limit
            )
    with store.get_sqlite_session() as session:
        where_sql = (
            f" WHERE instr(lower(CAST({escape_identifier(safe_filter_col)} AS TEXT)), lower(:fval)) > 0"
            if has_filter and safe_filter_col
            else ""
        )
        bind = {"fval": filter_val} if has_filter else {}
        total_rows = int(
            (session.execute(text(f"SELECT COUNT(*) FROM {esc_table}{where_sql}"), bind).fetchone() or (0,))[0]  # noqa: S608
        )
        res = session.execute(
            text(f"SELECT {col_proj} FROM {esc_table}{where_sql}{order_sql} LIMIT {int(limit)} OFFSET {int(offset)}"),  # noqa: S608
            bind,
        )
        return TablePreviewResponse(
            table_name=resolved,
            columns=col_names,
            rows=[dict(r._mapping) for r in res],
            total_rows=total_rows,
            offset=offset,
            limit=limit,
        )


@router.post("/grid/query", response_model=TablePreviewResponse, response_class=CustomORJSONResponse, tags=["Tables"])
def query_grid(req: GridQueryRequest, store: ProjectStore = Depends(get_current_store)) -> TablePreviewResponse:
    return _query_table_page(
        req.table_name,
        req.limit,
        req.offset,
        req.sort_col,
        req.sort_dir,
        store,
        filter_col=req.filter_col,
        filter_val=req.filter_val,
    )


def _interrupt_until_done(
    cur: Any, cur_lock: threading.Lock, done: threading.Event, state: dict[str, bool], timeout_s: float
) -> None:
    if done.wait(timeout_s):
        return
    state["timed_out"] = True
    while True:
        with cur_lock:
            if state["closed"]:
                return
            with contextlib.suppress(Exception):
                cur.interrupt()
        done.wait(0.01)


def _run_duckdb_query_with_timeout(
    cur: Any, exec_sql: str, timeout_s: float
) -> tuple[list[str], list[dict[str, Any]], float]:
    cur_lock = threading.Lock()
    done = threading.Event()
    state = {"closed": False, "timed_out": False}
    start_time = time.perf_counter()
    watchdog = threading.Thread(target=_interrupt_until_done, args=(cur, cur_lock, done, state, timeout_s), daemon=True)
    watchdog.start()
    try:
        columns, rows = fetch_arrow_page(cur, exec_sql)
        duration_ms = (time.perf_counter() - start_time) * 1000.0
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Query execution error: {exc}") from exc
    finally:
        with cur_lock:
            state["closed"] = True
            done.set()
            cur.close()
        watchdog.join(timeout=0.05)
    if state["timed_out"]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=f"Query execution error: Query timed out after {timeout_s}s"
        )
    return columns, rows, duration_ms


def _build_bounded_query_sql(clean_sql: str, st: exp.Expression, limit: int, offset: int) -> str:
    ex_end = explain_prefix(clean_sql)
    if ex_end is None:
        return f"SELECT * FROM ({clean_sql}\n) AS _user_query LIMIT {limit} OFFSET {offset}"  # noqa: S608
    if is_explain_analyze(clean_sql):
        if not isinstance(st, (exp.Select, exp.SetOperation)):
            raise ReadOnlySQLViolationError("EXPLAIN ANALYZE is only permitted on SELECT queries")
        return (
            f"{clean_sql[:ex_end]}SELECT * FROM ({clean_sql[ex_end:]}\n) AS _user_query LIMIT {limit} OFFSET {offset}"  # noqa: S608
        )
    return clean_sql


@router.post(
    "/queries/execute", response_model=QueryExecuteResponse, response_class=CustomORJSONResponse, tags=["Queries"]
)
def execute_query(req: QueryExecuteRequest, store: ProjectStore = Depends(get_current_store)) -> QueryExecuteResponse:
    clean_sql = req.sql.strip().rstrip(";")
    try:
        st = validate_read_only_sql(clean_sql)
        exec_sql = _build_bounded_query_sql(clean_sql, st, req.limit, req.offset)
    except ReadOnlySQLViolationError as exc:
        raise prob(
            status.HTTP_403_FORBIDDEN,
            "SQL_READ_ONLY_VIOLATION",
            str(exc),
            "Only read-only SELECT expressions and approved macros are permitted.",
        ) from exc
    columns, rows, duration_ms = _run_duckdb_query_with_timeout(store.get_duckdb_cursor(), exec_sql, req.timeout_s)
    return QueryExecuteResponse(columns=columns, rows=rows, row_count=len(rows), duration_ms=round(duration_ms, 2))
