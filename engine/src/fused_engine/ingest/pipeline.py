"""Streaming ingestion pipeline, transactional rollback, cataloging, and job entrypoint."""

from __future__ import annotations

import contextlib
import functools
import logging
import os
import shutil
import threading
import time
import weakref
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import duckdb

from fused_engine import sqlutil as su
from fused_engine.ingest.encoding import (
    _has_utf8_bom,
    _is_utf8_byte_error,
    _needs_csv_transcode,
    _transcode_utf16be_to_utf8,
    sniff_csv_charset,
)
from fused_engine.ingest.formats import (
    CorruptedFileError,
    IngestSourceResult,
    SourceFormat,
    _is_xlsx_cell_error,
    _pkg_attr,
    _pq_sql,
    _unlink,
    build_read_sql,
    detect_file_format,
    inspect_source,
)
from fused_engine.ingest.views import (
    _describe_source_select,
    _resolve_ingest_source_path,
    _resolve_truth_col,
    _to_project_rel_posix,
    get_effective_sources_dir,
    invalidate_source_caches,
    register_source_view,
    resolve_unique_id_col,
    sync_unique_id_column_name,
    validate_unique_id_column,
)
from fused_engine.profile import submit_profile_job

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fused_engine.schemas.common import JobContext

logger = logging.getLogger(__name__)
_LOCKS_GUARD = threading.Lock()
_LOCKS: dict[str, threading.Lock] = {}
_PRESERVE_ORDER_LOCK = threading.Lock()
_PRESERVE_ORDER_WEAK_REFS: weakref.WeakKeyDictionary[Any, int] = weakref.WeakKeyDictionary()
_PRESERVE_ORDER_ID_REFS: dict[int, int] = {}


def _snapshot_existing_parquet(existing: Path, sources_dir: Path, source_name: str) -> Path:
    bak = sources_dir / f".{source_name}_{int(time.monotonic() * 1000)}.parquet.bak"
    os_mod = _pkg_attr("os", os)
    shutil_mod = _pkg_attr("shutil", shutil)
    try:
        bak.unlink(missing_ok=True)
        with contextlib.suppress(OSError, NotImplementedError):
            os_mod.link(existing, bak)
        if not bak.exists():
            shutil_mod.copyfile(existing, bak)
        return bak
    except Exception:
        _unlink(bak)
        raise


def _step_done(ctx: JobContext | None, step: str, key: str, out: str, rows: int, t0: float, done: int) -> None:
    if ctx:
        ctx.record_checkpoint(step, key, out, rows, int((time.monotonic() - t0) * 1000))
        ctx.report_progress(units_done=done, units_total=3, eta_s=0 if done == 3 else None, rows_out=rows)
        if done < 3:
            ctx.check_cancelled()


def _rollback_ingest(
    store: Any, source_name: str, target_pq: Path, backup_pq: Path | None, *, existed: bool, replaced: bool
) -> None:
    reg_view = _pkg_attr("register_source_view", register_source_view)
    if replaced and backup_pq and backup_pq.exists():
        with contextlib.suppress(Exception):
            su.replace_atomic(backup_pq, target_pq)
            reg_view(store, source_name, target_pq, None, invalidate_caches=False)
    elif not existed:
        _unlink(target_pq)
        with contextlib.suppress(Exception), contextlib.closing(store.get_duckdb_cursor()) as rcur:
            su.drop_rel(rcur, f"src_{source_name}")


def _needs_persisted_row_col(clean_cols: Sequence[str]) -> bool:
    low = {c.lower() for c in clean_cols}
    return "file_row_number" in low and "__row" not in low


def _copy_xlsx_to_parquet(
    con: Any, source_path: Path, sel_sheet: str | None, clean_cols: list[str], output_parquet: Path
) -> None:
    stg = f"__xlsx_stg_{int(time.monotonic() * 1_000_000) % 10_000_000}"
    stg_q = su.escape_identifier(stg)
    try:
        for all_vc in (False, True):
            rsql = build_read_sql(source_path, SourceFormat.XLSX, sheet=sel_sheet, all_varchar=all_vc)
            try:
                raws = [str(r[0]) for r in con.execute(f"DESCRIBE FROM {rsql}").fetchall()]
                projs = ", ".join(
                    f"{su.escape_identifier(r)} AS {su.escape_identifier(c)}"
                    for r, c in zip(raws, clean_cols, strict=False)
                )
                con.execute(f"CREATE OR REPLACE TEMP TABLE {stg_q} AS SELECT {projs} FROM {rsql}")  # noqa: S608
                break
            except duckdb.Error as exc:
                if not all_vc and _is_xlsx_cell_error(exc):
                    continue
                raise
        desc = [(str(r[0]), str(r[1]).upper()) for r in con.execute(f"DESCRIBE {stg_q}").fetchall()]
        dbls = [c for c, dt in desc if dt in ("DOUBLE", "FLOAT")]
        int_cols: set[str] = set()
        if dbls:
            checks = ", ".join(
                f"count({su.escape_identifier(c)}) > 0 AND bool_and({su.escape_identifier(c)} IS NULL OR (isfinite({su.escape_identifier(c)}) AND floor({su.escape_identifier(c)}) = {su.escape_identifier(c)} AND abs({su.escape_identifier(c)}) <= 9007199254740991))"
                for c in dbls
            )
            if chk_row := con.execute(f"SELECT {checks} FROM {stg_q}").fetchone():  # noqa: S608
                int_cols = {c for i, c in enumerate(dbls) if bool(chk_row[i])}
        row_pfx = 'rowid + 1 AS "__row", ' if _needs_persisted_row_col(clean_cols) else ""
        out_projs = ", ".join(
            f"CAST({su.escape_identifier(c)} AS BIGINT) AS {su.escape_identifier(c)}"
            if c in int_cols
            else su.escape_identifier(c)
            for c, _ in desc
        )
        con.execute(
            f"COPY (SELECT {row_pfx}{out_projs} FROM {stg_q}) TO {_pq_sql(output_parquet)} (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 122880);"  # noqa: S608
        )
    finally:
        su.drop_rel(con, stg)


def _preserve_order_inc(target: Any, con: Any) -> tuple[bool, Any]:
    try:
        weakref.ref(target)
        use_weak = True
    except TypeError:
        use_weak = False
    key: Any = target if use_weak else id(target)
    table: Any = _PRESERVE_ORDER_WEAK_REFS if use_weak else _PRESERVE_ORDER_ID_REFS
    prev = table.get(key, 0)
    if prev == 0:
        con.execute("SET preserve_insertion_order = true")
    table[key] = prev + 1
    return use_weak, key


@contextlib.contextmanager
def _preserve_insertion_order(con: Any, *, scope_key: Any = None) -> Any:
    target = scope_key if scope_key is not None else con
    with _PRESERVE_ORDER_LOCK:
        use_weak, key = _preserve_order_inc(target, con)
    try:
        yield
    finally:
        with _PRESERVE_ORDER_LOCK:
            table: Any = _PRESERVE_ORDER_WEAK_REFS if use_weak else _PRESERVE_ORDER_ID_REFS
            rem = table.get(key, 0) - 1
            if rem <= 0:
                table.pop(key, None)
                with contextlib.suppress(Exception):
                    con.execute("SET preserve_insertion_order = false")
            else:
                table[key] = rem


def _copy_tabular_to_parquet(
    con: Any,
    eff: Path,
    fmt: SourceFormat,
    sel_sheet: str | None,
    delim: str | None,
    enc: str | None,
    clean_cols: list[str],
    output_parquet: Path,
    job_ctx: JobContext | None = None,
    *,
    scope_key: Any = None,
    full_type_scan: bool = False,
) -> None:
    if fmt == SourceFormat.XLSX:
        _copy_xlsx_to_parquet(con, eff, sel_sheet, clean_cols, output_parquet)
        return
    need_row = _needs_persisted_row_col(clean_cols)
    row_pfx = 'row_number() OVER () AS "__row", ' if need_row else ""
    with _preserve_insertion_order(con, scope_key=scope_key) if need_row else contextlib.nullcontext():
        for parallel in (False,) if need_row else (True, False):
            rsql = build_read_sql(
                eff, fmt, sel_sheet, delim, parallel=parallel, encoding=enc, full_type_scan=full_type_scan
            )
            try:
                raws = [str(r[0]) for r in con.execute(f"DESCRIBE FROM {rsql}").fetchall()]
                projs = ", ".join(
                    f"{su.escape_identifier(r)} AS {su.escape_identifier(c)}"
                    for r, c in zip(raws, clean_cols, strict=False)
                )
                con.execute(
                    f"COPY (SELECT {row_pfx}{projs} FROM {rsql}) TO {_pq_sql(output_parquet)} (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 122880);"  # noqa: S608
                )
                return
            except duckdb.InterruptException:
                raise
            except duckdb.Error as exc:
                if job_ctx and (job_ctx.is_cancelled() or "interrupt" in str(exc).lower()):
                    raise
                msg = str(exc).lower()
                if parallel and ("parallel" in msg or "quoted" in msg) and ("new lines" in msg or "newline" in msg):
                    continue
                raise


def _commit_ingested_source(
    pipe: IngestPipeline,
    cur: Any,
    job_ctx: JobContext | None,
    source_name: str,
    src_path: Path,
    target_pq: Path,
    resolved_uid: str | None,
    resolved_tc: str | None,
    total_rows: int,
    raw_cols: list[str],
    schema: dict[str, str],
    t0: float,
) -> None:
    if job_ctx:
        job_ctx.check_cancelled()
    pipe._catalog_source(
        source_name, src_path, target_pq, resolved_uid, total_rows, raw_cols, schema, truth_col=resolved_tc
    )
    with contextlib.suppress(Exception):
        invalidate_source_caches(pipe.store, cur, source_name)
    reg_out = _to_project_rel_posix(pipe.store, pipe.store.sqlite_path if not pipe.store.in_memory else target_pq)
    with contextlib.suppress(Exception):
        _step_done(job_ctx, "register", source_name, reg_out, total_rows, t0, 3)


class IngestPipeline:
    def __init__(self, store: Any) -> None:
        self.store = store

    def ingest_source(
        self,
        source_name: str,
        file_path: Path | str,
        unique_id_col: str | None = None,
        job_ctx: JobContext | None = None,
        truth_col: str | None = None,
    ) -> IngestSourceResult:
        with _LOCKS_GUARD:
            lock = _LOCKS.setdefault(source_name, threading.Lock())
        with lock:
            t0 = time.monotonic()
            src_path = _resolve_ingest_source_path(source_name, file_path)
            s_dir = get_effective_sources_dir(self.store)
            target_pq, temp_pq = s_dir / f"{source_name}.parquet", s_dir / f"{source_name}.parquet.tmp"
            existed, replaced, committed, backup_pq = target_pq.exists(), False, False, None
            cur = job_ctx.get_duckdb_cursor() if job_ctx else self.store.get_duckdb_cursor()
            reg_view = _pkg_attr("register_source_view", register_source_view)
            res_cls = _pkg_attr("IngestSourceResult", IngestSourceResult)
            try:
                if job_ctx:
                    job_ctx.check_cancelled()
                    job_ctx.register_temp_file(temp_pq)
                self._convert_to_parquet(src_path, temp_pq, job_ctx=job_ctx, cur=cur)
                raw_cols = [c for c in cur.read_parquet(str(temp_pq)).columns if c != "__row"]
                select_sql, col_map, schema = _describe_source_select(self.store, cur, source_name, temp_pq)
                columns = list(schema)
                mapped_uid = col_map.get(unique_id_col, unique_id_col) if unique_id_col else unique_id_col
                resolved_uid = resolve_unique_id_col(mapped_uid, columns)
                validate_unique_id_column(cur, f"({select_sql})", resolved_uid)
                resolved_tc = _resolve_truth_col(truth_col, col_map, columns)
                if existed:
                    backup_pq = _snapshot_existing_parquet(target_pq, s_dir, source_name)
                su.replace_atomic(temp_pq, target_pq)
                replaced = True
                cnt = cur.execute(f"SELECT count(*) FROM read_parquet({_pq_sql(target_pq)})").fetchone()  # noqa: S608
                total_rows = int(cnt[0]) if cnt else 0
                _step_done(
                    job_ctx, "convert", source_name, _to_project_rel_posix(self.store, target_pq), total_rows, t0, 1
                )
                view_name = reg_view(self.store, source_name, target_pq, mapped_uid, con=cur, invalidate_caches=False)
                _step_done(job_ctx, "synthesize_view", source_name, view_name, total_rows, t0, 2)
                _commit_ingested_source(
                    self,
                    cur,
                    job_ctx,
                    source_name,
                    src_path,
                    target_pq,
                    resolved_uid,
                    resolved_tc,
                    total_rows,
                    raw_cols,
                    schema,
                    t0,
                )
                committed = True
                result: IngestSourceResult = res_cls(
                    source_name,
                    target_pq,
                    view_name,
                    total_rows,
                    len(columns),
                    columns,
                    schema,
                    resolved_uid,
                    int((time.monotonic() - t0) * 1000),
                )
                return result
            except Exception:
                if not committed:
                    _rollback_ingest(self.store, source_name, target_pq, backup_pq, existed=existed, replaced=replaced)
                raise
            finally:
                _unlink(temp_pq, backup_pq)
                cur.close()

    def _transcode_to_temp(
        self, source_path: Path, output_parquet: Path, encoding: str, job_ctx: JobContext | None = None
    ) -> Path:
        tmp = output_parquet.with_name(f"{output_parquet.stem}.utf8{source_path.suffix}")
        if job_ctx:
            job_ctx.register_temp_file(tmp)
        _transcode_utf16be_to_utf8(
            source_path, tmp, encoding=encoding, check_cancelled=job_ctx.check_cancelled if job_ctx else None
        )
        return tmp

    def _convert_once(
        self, con: Any, eff: Path, enc_hint: str | None, output_parquet: Path, job_ctx: JobContext | None = None
    ) -> None:
        fmt, clean_cols, sel_sheet, delim, enc = inspect_source(con, eff, encoding=enc_hint)
        if not clean_cols:
            raise CorruptedFileError("Source contains no columns.")
        copy = functools.partial(
            _copy_tabular_to_parquet,
            con,
            eff,
            fmt,
            sel_sheet,
            delim,
            enc,
            clean_cols,
            output_parquet,
            job_ctx=job_ctx,
            scope_key=self.store,
        )
        try:
            try:
                copy()
            except duckdb.Error as exc:
                # DuckDB sniffs CSV types from the first 20,480 rows; a later value can contradict them.
                if fmt not in (SourceFormat.CSV, SourceFormat.TSV) or "could not convert" not in str(exc).lower():
                    raise
                copy(full_type_scan=True)
        except duckdb.InterruptException:
            raise
        except duckdb.Error as exc:
            if job_ctx and (job_ctx.is_cancelled() or "interrupt" in str(exc).lower()):
                raise
            raise CorruptedFileError(f"Parquet conversion failed: {exc}") from exc

    def _convert_to_parquet(
        self, source_path: Path, output_parquet: Path, job_ctx: JobContext | None = None, cur: Any = None
    ) -> None:
        owns, con = cur is None, cur or (job_ctx.get_duckdb_cursor() if job_ctx else self.store.get_duckdb_cursor())
        u16_tmp: Path | None = None
        try:
            fmt0 = detect_file_format(source_path)
            raw_enc = sniff_csv_charset(source_path) if fmt0 in (SourceFormat.CSV, SourceFormat.TSV) else None
            eff = (
                self._transcode_to_temp(source_path, output_parquet, raw_enc or "utf-8", job_ctx)
                if _needs_csv_transcode(fmt0, raw_enc)
                else source_path
            )
            u16_tmp = eff if eff != source_path else None
            try:
                self._convert_once(
                    con, eff, "utf-8" if eff != source_path else raw_enc, output_parquet, job_ctx=job_ctx
                )
            except CorruptedFileError as exc:
                if (
                    fmt0 not in (SourceFormat.CSV, SourceFormat.TSV)
                    or eff != source_path
                    or raw_enc != "utf-8"
                    or _has_utf8_bom(source_path)
                    or not _is_utf8_byte_error(exc)
                ):
                    raise
                _unlink(output_parquet)
                u16_tmp = self._transcode_to_temp(source_path, output_parquet, "cp1252", job_ctx)
                self._convert_once(con, u16_tmp, "utf-8", output_parquet, job_ctx=job_ctx)
        except Exception:
            _unlink(output_parquet)
            raise
        finally:
            _unlink(u16_tmp)
            if owns:
                con.close()

    def _catalog_source(
        self,
        source_name: str,
        original_path: Path,
        parquet_path: Path,
        unique_id_col: str | None,
        row_count: int,
        raw_columns: list[str],
        schema: dict[str, str],
        truth_col: str | None = None,
    ) -> None:
        view_cols = list(schema)
        rel_pq = _to_project_rel_posix(self.store, parquet_path)
        rel_src = _to_project_rel_posix(self.store, original_path)
        gt_prio = {"cluster": 0, "ground_truth": 1, "__fuse_truth_cluster": 2}
        gt_cols = sorted([c for c in view_cols if c.lower() in gt_prio], key=lambda c: gt_prio[c.lower()])
        file_sz = parquet_path.stat().st_size if parquet_path.exists() else 0
        ingested_at = datetime.now(UTC).isoformat()

        def _mutate_catalog(cfg: dict[str, Any]) -> None:
            sources = list(cfg.get("sources") or ())
            entry: dict[str, Any] = {
                "name": source_name,
                "file_path": rel_src,
                "parquet_path": rel_pq,
                "unique_id_col": resolve_unique_id_col(unique_id_col, view_cols),
                "row_count": row_count,
                "column_count": len(raw_columns),
                "columns": raw_columns,
                "schema": schema,
                "ground_truth_columns": gt_cols,
                "truth_col": truth_col if truth_col is not None else (gt_cols[0] if gt_cols else None),
                "file_size_bytes": file_sz,
                "ingested_at": ingested_at,
                "status": "ready",
            }
            if (
                idx := next(
                    (i for i, s in enumerate(sources) if isinstance(s, dict) and s.get("name") == source_name), None
                )
            ) is not None:
                prev = sources[idx]
                if truth_col is None and ((pt := prev.get("truth_col")) == "__none__" or (pt and pt in view_cols)):
                    entry["truth_col"] = pt
                if (
                    isinstance(pm := prev.get("mapping"), dict)
                    and pm
                    and (kept := {str(k): str(v) for k, v in pm.items() if str(k) in raw_columns})
                ):
                    entry["mapping"] = kept
            sources = (
                [entry if i == idx else s for i, s in enumerate(sources)] if idx is not None else [*sources, entry]
            )
            sync_unique_id_column_name(cfg, sources)
            cfg["sources"] = sources

        self.store.update_config(_mutate_catalog)
        self.store.update_table_count(source_name, row_count)
        self.store.update_table_count(f"src_{source_name}", row_count)
        with contextlib.suppress(Exception):
            self.store.mark_stage_done("ingest", invalidate_downstream=True, reason=f"Source '{source_name}' ingested")


def run_ingest_job(ctx: JobContext) -> None:
    store, params = ctx.store, ctx.params
    if not su.SAFE_IDENTIFIER_REGEX.match(name := params["name"]):
        raise ValueError(f"Invalid source identifier: '{name}'")
    pipe_cls = _pkg_attr("IngestPipeline", IngestPipeline)
    res = pipe_cls(store).ingest_source(
        name,
        Path(params["file_path"]),
        params.get("unique_id_col", "id"),
        job_ctx=ctx,
        truth_col=params.get("truth_col"),
    )
    with contextlib.suppress(Exception):
        _pkg_attr("submit_profile_job", submit_profile_job)(store, res.source_name)
