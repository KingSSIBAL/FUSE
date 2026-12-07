"""Source preview queries for raw files and ingested project views."""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any

import duckdb

from fused_engine import sqlutil as su
from fused_engine.ingest.encoding import _has_utf8_bom, _is_utf8_byte_error, maybe_transcode_csv, sniff_csv_charset
from fused_engine.ingest.formats import (
    _STR_TYPES,
    SourceFormat,
    _is_xlsx_cell_error,
    _pkg_attr,
    _pq_sql,
    _store_temp_dir,
    _unlink,
    build_read_sql,
    detect_file_format,
    ensure_excel_extension,
    get_xlsx_sheets,
    open_source_sql,
    sanitize_column_names,
)
from fused_engine.ingest.views import _validate_source_file, get_effective_sources_dir
from fused_engine.schemas import SourcePreviewResponse


def _resolve_catalog_file_path(store: Any, raw_path: str) -> Path:
    raw_p = Path(raw_path)
    return raw_p if raw_p.is_absolute() or getattr(store, "in_memory", True) else store.project_dir / raw_p


def _resolve_preview_ref(store: Any, cur: Any, source_name: str, *, temp_files: list[Path] | None = None) -> str | None:
    pq_path = get_effective_sources_dir(store) / f"{source_name}.parquet"
    try:
        cur.execute(f'SELECT 1 FROM "src_{source_name}" LIMIT 0')  # noqa: S608
        return f'"src_{source_name}"'
    except Exception:
        if pq_path.exists():
            return f"read_parquet({_pq_sql(pq_path)})"
    with contextlib.suppress(Exception):
        m = next((s for s in store.read_config().get("sources", []) if s.get("name") == source_name), None)
        if m and m.get("file_path") and (raw := _resolve_catalog_file_path(store, str(m["file_path"]))).exists():
            fmt = detect_file_format(raw)
            sel_sheet: str | None = None
            if fmt == SourceFormat.XLSX:
                _pkg_attr("ensure_excel_extension", ensure_excel_extension)(cur)
                with contextlib.suppress(Exception):
                    if sheets := get_xlsx_sheets(raw):
                        sel_sheet = sheets[0]
            enc = sniff_csv_charset(raw) if fmt in (SourceFormat.CSV, SourceFormat.TSV) else None
            eff, eff_enc, tmp = maybe_transcode_csv(
                raw, fmt, enc, max_bytes=4 * 1024 * 1024, temp_dir=_store_temp_dir(store)
            )
            if tmp is not None and temp_files is not None:
                temp_files.append(tmp)
            return build_read_sql(eff, fmt, sheet=sel_sheet, encoding=eff_enc)
    return None


def _proj_expr(raw_col: str, dtype: str, clean_col: str) -> str:
    rq, cq = su.escape_identifier(raw_col), su.escape_identifier(clean_col)
    return (
        f"SUBSTR(CAST({rq} AS VARCHAR), 1, 1000) AS {cq}"
        if any(t in dtype.upper() for t in _STR_TYPES)
        else (f"{rq} AS {cq}" if raw_col != clean_col else cq)
    )


def _fetch_preview_rows(
    cur: Any, table_ref: str, limit: int, offset: int
) -> tuple[list[str], dict[str, str], list[dict[str, Any]]]:
    desc = cur.execute(f"DESCRIBE FROM {table_ref}").fetchall()
    clean_cols = sanitize_column_names([str(r[0]) for r in desc])
    types = {c: str(r[1]) for c, r in zip(clean_cols, desc, strict=False)}
    if not (projs := [_proj_expr(str(r[0]), str(r[1]), c) for c, r in zip(clean_cols, desc, strict=False)]):
        return [], {}, []
    rel = cur.query(f"SELECT {', '.join(projs)} FROM {table_ref} LIMIT {limit} OFFSET {offset}")  # noqa: S608
    tbl = rel.to_arrow_table() if hasattr(rel, "to_arrow_table") else rel.fetch_arrow_table()
    rows = [{k: (v.lstrip("\ufeff") if isinstance(v, str) else v) for k, v in r.items()} for r in tbl.to_pylist()]
    return clean_cols, types, rows


def _preview_file_once(
    store: Any, p: Path, limit: int, offset: int, sheet_name: str | None, delimiter: str | None, encoding: str | None
) -> SourcePreviewResponse:
    with contextlib.ExitStack() as stack:
        cur = store.get_duckdb_cursor()
        stack.callback(cur.close)
        fmt, table_ref = stack.enter_context(
            open_source_sql(
                cur, p, store, sheet=sheet_name, delimiter=delimiter, encoding=encoding, max_bytes=4 * 1024 * 1024
            )
        )
        try:
            clean_cols, types, rows = _fetch_preview_rows(cur, table_ref, limit, offset)
        except duckdb.Error as exc:
            if fmt != SourceFormat.XLSX or not _is_xlsx_cell_error(exc):
                raise
            sel_sh = sheet_name or (sh[0] if (sh := get_xlsx_sheets(p)) else None)
            table_ref = build_read_sql(p, fmt, sheet=sel_sh, all_varchar=True)
            clean_cols, types, rows = _fetch_preview_rows(cur, table_ref, limit, offset)
        total = len(rows)
        cnt_q = (
            f"SELECT COUNT(*) FROM (SELECT 1 FROM {table_ref} LIMIT 10001)"  # noqa: S608
            if fmt in (SourceFormat.CSV, SourceFormat.TSV) and len(rows) >= limit
            else (
                f"SELECT COUNT(*) FROM {table_ref}"  # noqa: S608
                if fmt not in (SourceFormat.CSV, SourceFormat.TSV) or offset > 0
                else None
            )
        )
        if cnt_q:
            with contextlib.suppress(Exception):
                cnt = cur.execute(cnt_q).fetchone()
                total = int(cnt[0]) if cnt and cnt[0] is not None else total
        return SourcePreviewResponse(name=p.stem, columns=clean_cols, types=types, rows=rows, total_rows=total)


def _preview_file_source(
    store: Any,
    file_path: str | Path,
    limit: int,
    offset: int,
    sheet_name: str | None,
    delimiter: str | None,
    encoding: str | None,
) -> SourcePreviewResponse:
    p = _validate_source_file(str(file_path))
    try:
        return _preview_file_once(store, p, limit, offset, sheet_name, delimiter, encoding)
    except duckdb.Error as exc:
        if (
            encoding is None
            and p.suffix.lower() in (".csv", ".tsv", ".tab")
            and not _has_utf8_bom(p)
            and _is_utf8_byte_error(exc)
        ):
            return _preview_file_once(store, p, limit, offset, sheet_name, delimiter, "cp1252")
        raise


def get_source_preview(
    store: Any,
    source_name: str = "default",
    limit: int = 50,
    offset: int = 0,
    *,
    file_path: str | Path | None = None,
    sheet_name: str | None = None,
    delimiter: str | None = None,
    encoding: str | None = None,
) -> SourcePreviewResponse:
    offset, limit = max(0, int(offset)), max(1, min(int(limit), 1_000))
    if file_path is not None:
        return _preview_file_source(store, file_path, limit, offset, sheet_name, delimiter, encoding)
    if not su.SAFE_IDENTIFIER_REGEX.match(source_name):
        raise ValueError(f"Invalid source name identifier: '{source_name}'")
    tmp_files: list[Path] = []
    try:
        with contextlib.closing(store.get_duckdb_cursor()) as cur:
            resolve_ref = _pkg_attr("_resolve_preview_ref", _resolve_preview_ref)
            if (tref := resolve_ref(store, cur, source_name, temp_files=tmp_files)) is None:
                return SourcePreviewResponse(
                    name=source_name, columns=["id"], types={"id": "BIGINT"}, rows=[], total_rows=0
                )
            clean_cols, types, rows = _fetch_preview_rows(cur, tref, limit, offset)
            if not clean_cols:
                return SourcePreviewResponse(name=source_name, columns=[], types={}, rows=[], total_rows=0)
            total_opt = (
                c1
                if (c1 := store.get_table_count(source_name)) is not None
                else store.get_table_count(f"src_{source_name}")
            )
            if total_opt is None:
                total_opt = len(rows)
                with contextlib.suppress(Exception):
                    cnt = cur.execute(f"SELECT count(*) FROM {tref}").fetchone()  # noqa: S608
                    if cnt and cnt[0] is not None:
                        total_opt = int(cnt[0])
                        if not tmp_files and callable(upd_cnt := getattr(store, "update_table_count", None)):
                            upd_cnt(source_name, total_opt)
            return SourcePreviewResponse(
                name=source_name, columns=clean_cols, types=types, rows=rows, total_rows=total_opt
            )
    finally:
        _unlink(*tmp_files)
