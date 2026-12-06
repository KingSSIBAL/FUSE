"""Zero-staging streaming ingestion pipeline, charset sniffing, preview, and view hydration."""

from __future__ import annotations

import codecs
import contextlib
import enum
import logging
import os
import re
import shutil
import tempfile
import threading
import time
import zipfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple, NoReturn
from xml.parsers import expat

import charset_normalizer
import duckdb

from fused_engine import sqlutil as su
from fused_engine.errors import FuseProblemError
from fused_engine.profile import invalidate_profile_cache, submit_profile_job
from fused_engine.schemas import SourcePreviewResponse
from fused_engine.storage.store import _find_bundled_extension_dir

logger = logging.getLogger(__name__)
OLE2_MAGIC, PARQUET_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1", b"PAR1"
ALLOWED_EXTENSIONS = {".csv", ".tsv", ".tab", ".xlsx", ".parquet", ".pq"}
_LEGACY_XLS_MSG = (
    "Legacy Excel format (.xls) is not supported. Please open the file in Excel and Save As .xlsx before importing."
)
_DUCKDB_ENC = {
    "ascii": "utf-8",
    "utf_8": "utf-8",
    "utf-8-sig": "utf-8",
    "utf-16le": "utf-16",
    "utf_16_le": "utf-16",
    "utf-16-le": "utf-16",
    "iso8859_1": "latin-1",
    "iso-8859-1": "latin-1",
    "latin_1": "latin-1",
}
_DUCKDB_NATIVE_ENC = ("utf-8", "latin-1")
_ALIASES = {
    "ascii": "utf-8",
    "utf_8": "utf-8",
    "utf-8": "utf-8",
    "utf_16_le": "utf-16le",
    "utf-16-le": "utf-16le",
    "utf-16le": "utf-16le",
    "utf_16_be": "utf-16be",
    "utf-16-be": "utf-16be",
    "utf-16be": "utf-16be",
    "utf_32_le": "utf-32le",
    "utf-32-le": "utf-32le",
    "utf-32le": "utf-32le",
    "utf_32_be": "utf-32be",
    "utf-32-be": "utf-32be",
    "utf-32be": "utf-32be",
}
_BOM_ENCODINGS: tuple[tuple[bytes, str], ...] = (
    (b"\xef\xbb\xbf", "utf-8-sig"),
    (b"\xff\xfe\x00\x00", "utf-32le"),
    (b"\x00\x00\xfe\xff", "utf-32be"),
    (b"\xff\xfe", "utf-16le"),
    (b"\xfe\xff", "utf-16be"),
)
_LATIN = (
    "cp1250",
    "cp1252",
    "cp1254",
    "cp1257",
    "cp1258",
    "cp775",
    "cp85",
    "iso8859_1",
    "iso8859_2",
    "iso8859_3",
    "iso8859_4",
    "iso8859_9",
    "latin",
    "mac_roman",
    "mac_latin2",
    "mac_iceland",
    "hp_roman8",
)
_MULTIBYTE = (
    "utf_16",
    "utf-16",
    "utf_32",
    "utf-32",
    "gb",
    "big5",
    "shift_jis",
    "cp932",
    "cp949",
    "cp950",
    "euc_",
    "iso2022",
    "hz",
)
_STR_TYPES = ("VARCHAR", "TEXT", "STRING", "BLOB", "BYTEA", "JSON")
_LOCKS_GUARD = threading.Lock()
_LOCKS: dict[str, threading.Lock] = {}


class SourceFormat(enum.StrEnum):
    CSV = "csv"
    TSV = "tsv"
    XLSX = "xlsx"
    PARQUET = "parquet"


class IngestReaderError(Exception): ...


class UnsupportedFormatError(IngestReaderError): ...


class LegacyExcelFormatError(IngestReaderError): ...


class EmptyFileError(IngestReaderError): ...


class SheetNotFoundError(IngestReaderError): ...


class CorruptedFileError(IngestReaderError): ...


class IngestSourceResult(NamedTuple):
    source_name: str
    parquet_path: Path
    view_name: str
    row_count: int
    column_count: int
    columns: list[str]
    schema: dict[str, str]
    unique_id_col: str | None
    duration_ms: int


def _pq_sql(path: Path | str) -> str:
    return su.sql_str(Path(path).resolve().as_posix())


def _prob(code: str, detail: str, rem: str, exc: Exception | None = None) -> NoReturn:
    err = FuseProblemError(status_code=400, detail=detail, code=code, remediation=rem)
    if exc is not None:
        raise err from exc
    raise err


def sanitize_column_name(col: str, index: int = 0) -> str:
    c = col.strip().lstrip("\ufeff").strip()
    if len(c) >= 2 and c[0] == c[-1] and c[0] in ('"', "'"):
        c = c[1:-1].strip()
    return c.lstrip("\ufeff").strip() or f"column_{index}"


def sanitize_column_names(cols: Sequence[str]) -> list[str]:
    used, out = {"__row"}, list[str]()
    for i, raw in enumerate(cols):
        base = c = sanitize_column_name(str(raw), i)
        n = 2
        while c.lower() in used:
            c, n = f"{base}_{n}", n + 1
        used.add(c.lower())
        out.append(c)
    return out


def detect_file_format(path: Path) -> SourceFormat:
    if not path.exists():
        raise FileNotFoundError(f"Source file not found: {path}")
    if path.stat().st_size == 0:
        raise EmptyFileError(f"Source file is empty: {path.name}")
    with path.open("rb") as f:
        magic = f.read(8)
    if (ext := path.suffix.lower()) == ".xls" or magic == OLE2_MAGIC:
        raise LegacyExcelFormatError(f"Legacy Excel unsupported: '{path.name}'.")
    fmt_map = {
        ".csv": SourceFormat.CSV,
        ".tsv": SourceFormat.TSV,
        ".tab": SourceFormat.TSV,
        ".xlsx": SourceFormat.XLSX,
        ".parquet": SourceFormat.PARQUET,
        ".pq": SourceFormat.PARQUET,
    }
    if (fmt := fmt_map.get(ext)) is None:
        raise UnsupportedFormatError(f"Unsupported file format '{ext}'.")
    return fmt


_MAX_WORKBOOK_XML_BYTES = 16 * 1024 * 1024
_XLSX_NS_SHEET = "http://schemas.openxmlformats.org/spreadsheetml/2006/main sheet"


def _parse_workbook_sheets_xml(raw_xml: bytes, file_name: str) -> list[str]:
    ns_sheets: list[str] = []
    plain_sheets: list[str] = []

    def _forbid_dtd(*_args: object) -> NoReturn:
        raise CorruptedFileError(
            f"XLSX workbook metadata contains forbidden DTD or entity declaration in '{file_name}'"
        )

    def _on_start(name: str, attrs: dict[str, str]) -> None:
        sheet_name = attrs.get("name")
        if sheet_name is None or attrs.get("state") in ("hidden", "veryHidden"):
            return
        if name == _XLSX_NS_SHEET:
            ns_sheets.append(sheet_name)
        elif name == "sheet":
            plain_sheets.append(sheet_name)

    parser = expat.ParserCreate(namespace_separator=" ")
    parser.StartDoctypeDeclHandler = _forbid_dtd
    parser.EntityDeclHandler = _forbid_dtd
    parser.UnparsedEntityDeclHandler = _forbid_dtd
    parser.NotationDeclHandler = _forbid_dtd
    parser.ExternalEntityRefHandler = _forbid_dtd
    parser.StartElementHandler = _on_start
    parser.Parse(raw_xml, True)
    return ns_sheets or plain_sheets


def get_xlsx_sheets(path: Path) -> list[str]:
    try:
        with zipfile.ZipFile(path, "r") as z:
            if z.getinfo("xl/workbook.xml").file_size > _MAX_WORKBOOK_XML_BYTES:
                raise CorruptedFileError(f"XLSX workbook metadata exceeds 16 MiB limit in '{path.name}'")
            with z.open("xl/workbook.xml") as f:
                raw_xml = f.read(_MAX_WORKBOOK_XML_BYTES + 1)
            if len(raw_xml) > _MAX_WORKBOOK_XML_BYTES:
                raise CorruptedFileError(f"XLSX workbook metadata exceeds 16 MiB limit in '{path.name}'")
            return _parse_workbook_sheets_xml(raw_xml, path.name)
    except CorruptedFileError:
        raise
    except Exception as e:
        raise CorruptedFileError(f"Failed to inspect XLSX '{path.name}': {e}") from e


def ensure_excel_extension(con: duckdb.DuckDBPyConnection, ext: str = "excel") -> None:
    try:
        con.execute(f"LOAD {ext};")
    except Exception:
        if not (d := _find_bundled_extension_dir()) or not (ef := d / f"{ext}.duckdb_extension").is_file():
            raise CorruptedFileError(f"Bundled {ext}.duckdb_extension not found") from None
        try:
            con.execute(f"LOAD {_pq_sql(ef)};")
        except Exception as e:
            raise CorruptedFileError(f"DuckDB {ext} extension load failed: {e}") from e


def build_read_sql(
    path: Path,
    fmt: SourceFormat,
    sheet: str | None = None,
    delimiter: str | None = None,
    header: bool = True,
    null_padding: bool = True,
    parallel: bool = False,
    encoding: str | None = None,
    *,
    all_varchar: bool = False,
) -> str:
    ps = _pq_sql(path)
    if fmt in (SourceFormat.CSV, SourceFormat.TSV):
        d_part = (
            f", delim={su.sql_str(delimiter)}" if delimiter else (", delim='\\t'" if fmt == SourceFormat.TSV else "")
        )
        el = (encoding or "").lower()
        de = _DUCKDB_ENC.get(el, el)
        e_part = f", encoding={su.sql_str(de)}" if de and de != "utf-8" else ""
        return f"read_csv({ps}, header={str(header).lower()}, auto_detect=true, null_padding={str(null_padding).lower()}, parallel={str(parallel).lower()}{d_part}{e_part})"
    if fmt == SourceFormat.XLSX:
        av_part = ", all_varchar=true" if all_varchar else ""
        return (
            f"read_xlsx({ps}, header={str(header).lower()}{f', sheet={su.sql_str(sheet)}' if sheet else ''}{av_part})"
        )
    if fmt == SourceFormat.PARQUET:
        return f"read_parquet({ps})"
    raise UnsupportedFormatError(f"Unsupported format: {fmt}")


def _has_utf8_bom(path: Path) -> bool:
    with contextlib.suppress(OSError), path.open("rb") as f:
        return f.read(3) == b"\xef\xbb\xbf"
    return False


def _is_utf8_byte_error(exc: BaseException) -> bool:
    msg = f"{exc} {exc.__cause__ or ''}".lower()
    return any(tok in msg for tok in ("invalid unicode", "byte sequence", "not utf-8"))


def _is_xlsx_cell_error(exc: BaseException) -> bool:
    msg = f"{exc} {exc.__cause__ or ''}".lower()
    return any(tok in msg for tok in ("could not convert", "failed to parse cell", "conversion error"))


def _decode_utf8_prefix(header: bytes) -> bool:
    try:
        header.decode("utf-8")
    except UnicodeDecodeError as e:
        if e.reason != "unexpected end of data":
            return False
        with contextlib.suppress(UnicodeDecodeError):
            header[: e.start].decode("utf-8")
            return True
        return False
    return True


def _sniff_with_normalizer(header: bytes, *, has_nul: bool) -> str | None:
    if (best := (matches := charset_normalizer.from_bytes(header)).best()) is None:
        return None
    enc = best.encoding.lower()
    if not has_nul and enc.startswith(("utf_16", "utf-16", "utf_32", "utf-32")):
        return None
    if enc in _ALIASES or enc.startswith(_MULTIBYTE):
        return _ALIASES.get(enc, enc)
    if (
        not has_nul
        and not enc.startswith(_LATIN)
        and len(header) >= 64
        and best.coherence > 0
        and not any(m.encoding.lower() in ("cp1252", "latin_1", "iso8859_1") for m in matches)
    ):
        return enc
    return None


def sniff_csv_charset(path: Path) -> str:
    with path.open("rb") as f:
        header = f.read(65536)
    if not header or header.startswith((OLE2_MAGIC, PARQUET_MAGIC)):
        return "utf-8"
    if b_enc := next((n for b, n in _BOM_ENCODINGS if header.startswith(b)), None):
        return b_enc
    has_nul = b"\x00" in header
    if not has_nul and _decode_utf8_prefix(header):
        return "utf-8"
    if norm_enc := _sniff_with_normalizer(header, has_nul=has_nul):
        return norm_enc
    if not has_nul:
        with contextlib.suppress(UnicodeDecodeError):
            header.decode("cp1252")
            return "cp1252"
    return "utf-8" if has_nul else "latin-1"


def _needs_csv_transcode(fmt: SourceFormat, enc: str | None) -> bool:
    el = (enc or "").lower()
    return (
        fmt in (SourceFormat.CSV, SourceFormat.TSV) and bool(el) and _DUCKDB_ENC.get(el, el) not in _DUCKDB_NATIVE_ENC
    )


def _describe_read_cols(
    con: duckdb.DuckDBPyConnection,
    eff_path: Path,
    fmt: SourceFormat,
    sel_sheet: str | None,
    delimiter: str | None,
    eff_enc: str | None,
) -> list[str]:
    read_sql = build_read_sql(eff_path, fmt, sheet=sel_sheet, delimiter=delimiter, encoding=eff_enc)
    try:
        raw_desc = con.execute(f"DESCRIBE FROM {read_sql}").fetchall()
    except duckdb.Error as exc:
        if fmt != SourceFormat.XLSX or not _is_xlsx_cell_error(exc):
            raise
        raw_desc = con.execute(
            f"DESCRIBE FROM {build_read_sql(eff_path, fmt, sheet=sel_sheet, delimiter=delimiter, all_varchar=True)}"
        ).fetchall()
    return sanitize_column_names([str(r[0]) for r in raw_desc])


def inspect_source(
    con: duckdb.DuckDBPyConnection,
    path: Path,
    sheet: str | None = None,
    delimiter: str | None = None,
    encoding: str | None = None,
) -> tuple[SourceFormat, list[str], str | None, str | None, str | None]:
    fmt, sel_sheet, enc, tmp = detect_file_format(path), None, None, None
    try:
        if fmt == SourceFormat.XLSX:
            ensure_excel_extension(con)
            if not (sheets := get_xlsx_sheets(path)):
                raise EmptyFileError(f"Excel file '{path.name}' contains no visible sheets")
            if sheet and sheet not in sheets:
                raise SheetNotFoundError(f"Sheet '{sheet}' not found in '{path.name}'.")
            sel_sheet, eff_path, eff_enc = sheet or sheets[0], path, None
        elif fmt in (SourceFormat.CSV, SourceFormat.TSV):
            enc = encoding or sniff_csv_charset(path)
            eff_path, eff_enc, tmp = maybe_transcode_csv(path, fmt, enc, max_bytes=262_144)
        else:
            eff_path, eff_enc = path, None
        cols = _describe_read_cols(con, eff_path, fmt, sel_sheet, delimiter, eff_enc)
        return fmt, cols, sel_sheet, delimiter or ("\t" if fmt == SourceFormat.TSV else None), enc
    except duckdb.InterruptException:
        raise
    except duckdb.Error as e:
        raise CorruptedFileError(f"Error inspecting '{path.name}': {e}") from e
    finally:
        _unlink(tmp)


_WIN_DEV_RE = re.compile(r"^(?:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])(?:\..*)?$", re.IGNORECASE)


def _check_local_file_lexical(s: str, label: str) -> Path:
    if not s or not (stripped := s.strip()):
        _prob(
            "INVALID_FILE_PATH",
            f"{label} path cannot be empty.",
            f"Provide an absolute or relative path to a valid {label.lower()}.",
        )
    if "\0" in s:
        _prob(
            "PATH_TRAVERSAL_DETECTED",
            f"{label} path contains invalid null bytes.",
            "Provide a clean filesystem path without null bytes.",
        )
    if su.is_unc_or_device_path(stripped):
        _prob(
            "INVALID_FILE_PATH",
            f"{label} path cannot use UNC or Windows device prefixes: {s}",
            f"Provide a local filesystem path to a valid {label.lower()}.",
        )
    raw_p = Path(stripped)
    if _WIN_DEV_RE.match(raw_p.name):
        _prob(
            "INVALID_FILE_PATH",
            f"Reserved Windows device name is not allowed: {s}",
            "Provide a regular file path without reserved Windows device names.",
        )
    return raw_p


def validate_local_file_path(file_path: str | Path, *, label: str = "Source file") -> Path:
    s = str(file_path)
    raw_p = _check_local_file_lexical(s, label)
    try:
        path = raw_p.expanduser().resolve()
        if su.is_unc_or_device_path(path):
            _prob(
                "INVALID_FILE_PATH",
                f"{label} path must reside on a local filesystem: {s}",
                f"Provide a local filesystem path to a valid {label.lower()}.",
            )
        path_exists = path.exists()
        path_is_file = path_exists and path.is_file()
    except (ValueError, OSError) as exc:
        _prob("INVALID_FILE_PATH", f"Invalid file path: {s}", "Provide a valid, accessible filesystem path.", exc)
    if _WIN_DEV_RE.match(path.name):
        _prob(
            "INVALID_FILE_PATH",
            f"Reserved Windows device name is not allowed: {s}",
            "Provide a regular file path without reserved Windows device names.",
        )
    if not path_exists:
        _prob(
            "FILE_NOT_FOUND",
            f"{label} not found: {s}",
            f"Verify that the {label.lower()} path exists and is accessible.",
        )
    if not path_is_file:
        _prob(
            "INVALID_FILE_TYPE",
            f"{label} path is a directory or special file: {s}",
            f"Provide a path to a regular {label.lower()}.",
        )
    return path


def _validate_source_file(file_path_str: str) -> Path:
    path = validate_local_file_path(file_path_str)
    if path.stat().st_size == 0:
        raise EmptyFileError(f"Source file is empty: {path.name}")
    if (ext := path.suffix.lower()) == ".xls":
        raise LegacyExcelFormatError(_LEGACY_XLS_MSG)
    with contextlib.suppress(OSError), path.open("rb") as f:
        if f.read(8) == OLE2_MAGIC:
            raise LegacyExcelFormatError(_LEGACY_XLS_MSG)
    if ext not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        _prob(
            "UNSUPPORTED_FORMAT",
            f"Unsupported file format '{ext}'. Allowed formats: {allowed}",
            f"Provide a supported file format ({allowed}).",
        )
    return path


def get_effective_sources_dir(store: Any) -> Path:
    d = (
        Path(tempfile.gettempdir()) / "fused_in_memory" / "sources"
        if store.in_memory or str(store.sources_dir) == ":memory:"
        else Path(store.sources_dir)
    )
    d.mkdir(parents=True, exist_ok=True)
    return d


def sync_unique_id_column_name(cfg: dict[str, Any], sources: Sequence[Any]) -> None:
    uids = {str(u).strip() for s in sources if isinstance(s, dict) and (u := s.get("unique_id_col")) and str(u).strip()}
    if len(uids) == 1:
        cfg["unique_id_column_name"] = next(iter(uids))
    else:
        cfg.pop("unique_id_column_name", None)


def _single_disk_source(store: Any, *, include_profile_cache: bool) -> str | None:
    pdir = Path(store.project_dir)
    scans = (
        ((pdir / "cache", "profile_*.parquet", "profile_"), (pdir / "sources", "*.parquet", ""))
        if include_profile_cache
        else ((pdir / "sources", "*.parquet", ""),)
    )
    for d, pat, pfx in scans:
        if d.is_dir():
            matches = [
                s
                for f in sorted(d.glob(pat))
                if f.is_file()
                and su.is_valid_parquet(f)
                and su.SAFE_IDENTIFIER_REGEX.match(s := f.stem.removeprefix(pfx))
                and s != "default"
            ]
            if len(matches) == 1:
                return matches[0]
    return None


def resolve_target_source(
    store: Any, source_name: str, *, cfg: Mapping[str, Any | None] | None = None, include_profile_cache: bool = False
) -> str:
    if source_name != "default":
        return source_name
    eff_cfg = cfg if cfg is not None else (store.read_config() if hasattr(store, "read_config") else {})
    raw_sources = (eff_cfg.get("sources") or []) if isinstance(eff_cfg, Mapping) else []
    named = [
        str(s["name"])
        for s in raw_sources
        if isinstance(s, Mapping) and isinstance(s.get("name"), str) and s["name"].strip()
    ]
    if len(named) == 1:
        return named[0]
    if len(named) > 1 or getattr(store, "in_memory", True):
        return source_name
    with contextlib.suppress(Exception), contextlib.closing(store.get_duckdb_cursor()) as cur:
        if su.table_exists(cur, "src_default") or (include_profile_cache and su.table_exists(cur, "profile_default")):
            return source_name
    return _single_disk_source(store, include_profile_cache=include_profile_cache) or source_name


def resolve_unique_id_col(uid: str | None, cols: list[str]) -> str:
    if uid and uid not in ("__row", "id") and uid not in cols:
        raise ValueError(f"Configured unique_id_col '{uid}' missing from {cols}")
    return uid if uid and uid != "__row" and uid in cols else "__row"


def validate_unique_id_column(cur: Any, relation_sql: str, uid_col: str) -> None:
    if not uid_col or uid_col == "__row":
        return
    q_col = su.escape_identifier(uid_col)
    row = cur.execute(f"SELECT COUNT(*), COUNT({q_col}), COUNT(DISTINCT {q_col}) FROM {relation_sql}").fetchone()  # noqa: S608
    tot, nn, dist = (int(row[0] or 0), int(row[1] or 0), int(row[2] or 0)) if row else (0, 0, 0)
    if nn < tot or dist < nn:
        raise FuseProblemError(
            status_code=422,
            detail=f"Column '{uid_col}' cannot be used as unique_id_col ({tot - nn} NULL and {nn - dist} duplicate values across {tot} rows).",
            code="DUPLICATE_UNIQUE_ID",
            remediation="Select '__row' (auto-generated row number) or choose a column with unique, non-null values.",
        )


def build_source_view_select_sql(
    parquet_path: Path | str, existing_cols: Sequence[str], col_map: Mapping[str, str]
) -> str:
    other_cols = [c for c in existing_cols if c != "__row"]
    cols_sql = ", ".join(su.format_mapped_select_cols(other_cols, col_map))
    pq_ref = _pq_sql(parquet_path)
    if "__row" in existing_cols:
        return f'SELECT "__row", {cols_sql} FROM read_parquet({pq_ref})'  # noqa: S608
    if any(c.lower() == "file_row_number" for c in existing_cols):
        # shortcut: uningested raw Parquets with a user file_row_number column lack persisted __row, re-ingest via IngestPipeline to persist __row.
        ord_sql = f"ORDER BY {', '.join(su.escape_identifier(c) for c in other_cols)}" if other_cols else ""
        return f"SELECT row_number() OVER ({ord_sql}) AS __row, {cols_sql} FROM read_parquet({pq_ref})"  # noqa: S608
    return f"SELECT file_row_number + 1 AS __row, {cols_sql} FROM read_parquet({pq_ref}, file_row_number=true)"  # noqa: S608


def _describe_source_select(
    store: Any, cur: Any, source_name: str, p_path: Path
) -> tuple[str, dict[str, str], dict[str, str]]:
    try:
        existing_cols = cur.read_parquet(str(p_path)).columns
        if not [c for c in existing_cols if c != "__row"]:
            raise ValueError(f"Cannot build view 'src_{source_name}': no columns (C-07).")
        raw_s = store.read_config().get("sources", []) if hasattr(store, "read_config") else []
        cfg_s = [s for s in raw_s if isinstance(s, dict)] if isinstance(raw_s, list) else []
        col_map = su.resolve_source_column_mapping(cfg_s, source_name, existing_cols)
        select_sql = build_source_view_select_sql(p_path, existing_cols, col_map)
        schema = {str(r[0]): str(r[1]) for r in cur.execute(f"DESCRIBE {select_sql}").fetchall()}
        return select_sql, col_map, schema
    except duckdb.InterruptException:
        raise
    except duckdb.Error as e:
        raise CorruptedFileError(f"Failed to register view 'src_{source_name}': {e}") from e


def _resolve_truth_col(truth_col: str | None, col_map: dict[str, str], columns: list[str]) -> str | None:
    if not truth_col:
        return None
    tc = str(truth_col)
    if tc != "__none__":
        tc = col_map.get(tc, tc)
        if tc not in columns:
            raise ValueError(f"Configured truth_col '{tc}' missing from {columns}")
    return tc


def invalidate_source_caches(store: Any, cur: Any, source_name: str) -> None:
    raw = r if isinstance(r := getattr(cur, "_raw", None), duckdb.DuckDBPyConnection) else cur
    invalidate_profile_cache(raw, source_name, project_store=store)
    invalidate_profile_cache(raw, f"src_{source_name}", project_store=store)
    norm_name = f"norm_{source_name}"
    su.drop_rel(raw, norm_name)
    c_dir = Path(store.cache_dir) if not getattr(store, "in_memory", True) and hasattr(store, "cache_dir") else None
    su.invalidate_tf_cache(raw, c_dir)
    if c_dir is not None:
        with contextlib.suppress(OSError, TypeError):
            (c_dir / f"{norm_name}.parquet").unlink(missing_ok=True)
    stale_views = (norm_name, f"profile_{source_name}", f"profile_src_{source_name}")
    if isinstance(hv := getattr(store, "_hydrated_views", None), set):
        lock = getattr(store, "_lock", None)
        with lock if lock is not None else contextlib.nullcontext():
            hv.difference_update(stale_views)
    if callable(clear_counts := getattr(store, "clear_table_counts", None)):
        clear_counts(*stale_views)


_invalidate_source_caches = invalidate_source_caches


def register_source_view(
    store: Any,
    source_name: str,
    parquet_path: Path | str,
    unique_id_col: str | None = None,
    *,
    con: Any = None,
    invalidate_caches: bool = True,
) -> str:
    if not su.SAFE_IDENTIFIER_REGEX.match(source_name):
        raise ValueError(f"Invalid source identifier: '{source_name}'")
    cur, owns, p_path, view_name = (
        (con, False, Path(parquet_path), f"src_{source_name}")
        if con is not None
        else (store.get_duckdb_cursor(), True, Path(parquet_path), f"src_{source_name}")
    )
    try:
        select_sql, _, schema = _describe_source_select(store, cur, source_name, p_path)
        resolve_unique_id_col(unique_id_col, list(schema))
        cur.execute(f'CREATE OR REPLACE VIEW "{view_name}" AS {select_sql};')
        cur.execute(f'SELECT 1 FROM "{view_name}" LIMIT 0').fetchone()  # noqa: S608
        if invalidate_caches:
            invalidate_source_caches(store, cur, source_name)
        return view_name
    except duckdb.InterruptException:
        raise
    except duckdb.Error as e:
        raise CorruptedFileError(f"Failed to register view '{view_name}': {e}") from e
    finally:
        if owns:
            cur.close()


def _store_temp_dir(store: Any) -> Path | None:
    if store is not None and not getattr(store, "in_memory", True) and (td := getattr(store, "temp_dir", None)):
        p = Path(td)
        p.mkdir(parents=True, exist_ok=True)
        return p
    return None


def maybe_transcode_csv(
    path: Path, fmt: SourceFormat, enc: str | None, *, max_bytes: int | None = None, temp_dir: Path | None = None
) -> tuple[Path, str | None, Path | None]:
    if _needs_csv_transcode(fmt, enc):
        with tempfile.NamedTemporaryFile(prefix="fused_enc_", suffix=path.suffix, dir=temp_dir, delete=False) as tf:
            tmp = Path(tf.name)
        try:
            _transcode_utf16be_to_utf8(path, tmp, max_bytes=max_bytes, encoding=enc or "utf-8")
        except Exception:
            _unlink(tmp)
            raise
        return tmp, "utf-8", tmp
    return path, enc, None


@contextlib.contextmanager
def open_source_sql(
    con: duckdb.DuckDBPyConnection,
    path: Path,
    store: Any = None,
    *,
    sheet: str | None = None,
    delimiter: str | None = None,
    encoding: str | None = None,
    max_bytes: int | None = None,
) -> Iterator[tuple[SourceFormat, str]]:
    fmt0 = detect_file_format(path)
    raw_enc = (encoding or sniff_csv_charset(path)) if fmt0 in (SourceFormat.CSV, SourceFormat.TSV) else None
    tdir = _store_temp_dir(store)
    eff_p, eff_enc_ov, tmp = maybe_transcode_csv(path, fmt0, raw_enc, max_bytes=max_bytes, temp_dir=tdir)
    try:
        try:
            fmt, _, sel_sheet, delim, sniff_enc = inspect_source(
                con, eff_p, sheet=sheet, delimiter=delimiter, encoding=eff_enc_ov
            )
        except CorruptedFileError as exc:
            if (
                fmt0 not in (SourceFormat.CSV, SourceFormat.TSV)
                or encoding is not None
                or raw_enc != "utf-8"
                or _has_utf8_bom(path)
                or not _is_utf8_byte_error(exc)
            ):
                raise
            _unlink(tmp)
            eff_p, eff_enc_ov, tmp = maybe_transcode_csv(path, fmt0, "cp1252", max_bytes=max_bytes, temp_dir=tdir)
            fmt, _, sel_sheet, delim, sniff_enc = inspect_source(
                con, eff_p, sheet=sheet, delimiter=delimiter, encoding=eff_enc_ov
            )
        yield fmt, build_read_sql(eff_p, fmt, sheet=sel_sheet, delimiter=delim, encoding=eff_enc_ov or sniff_enc)
    finally:
        _unlink(tmp)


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
                ensure_excel_extension(cur)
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
            if (tref := _resolve_preview_ref(store, cur, source_name, temp_files=tmp_files)) is None:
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
                        if not tmp_files and callable(set_cnt := getattr(store, "set_table_count", None)):
                            set_cnt(source_name, total_opt)
            return SourcePreviewResponse(
                name=source_name, columns=clean_cols, types=types, rows=rows, total_rows=total_opt
            )
    finally:
        _unlink(*tmp_files)


def _transcode_utf16be_to_utf8(  # noqa: C901
    src: Path,
    dst: Path,
    max_bytes: int | None = None,
    *,
    encoding: str = "utf-16-be",
    check_cancelled: Callable[[], None] | None = None,
) -> None:  # ponytail: split when next touched
    py_enc = "utf-16-be" if encoding.lower() in ("utf-16be", "utf_16_be") else encoding
    try:
        dec = codecs.getincrementaldecoder(py_enc)(errors="replace")
    except LookupError as exc:
        raise CorruptedFileError(f"Unsupported CSV encoding '{encoding}'") from exc
    first, remaining, truncated = True, max_bytes, False
    with src.open("rb") as fin, dst.open("w", encoding="utf-8", newline="") as fout:
        while chunk := fin.read(min(1 << 20, remaining) if remaining is not None else (1 << 20)):
            if check_cancelled is not None:
                check_cancelled()
            if remaining is not None:
                remaining -= len(chunk)
            truncated = remaining is not None and remaining <= 0 and bool(fin.read(1))
            txt = dec.decode(chunk, final=truncated)
            if first and txt:
                txt, first = txt.lstrip("\ufeff"), False
            if truncated and (nl := txt.rfind("\n")) != -1:
                txt = txt[: nl + 1]
            fout.write(txt)
            if truncated:
                break
        if not truncated and (tail := dec.decode(b"", final=True)):
            fout.write(tail.lstrip("\ufeff") if first else tail)


def _unlink(*paths: Path | None) -> None:
    for p in paths:
        if p:
            with contextlib.suppress(OSError):
                p.unlink(missing_ok=True)


def _snapshot_existing_parquet(existing: Path, sources_dir: Path, source_name: str) -> Path:
    bak = sources_dir / f".{source_name}_{int(time.monotonic() * 1000)}.parquet.bak"
    try:
        bak.unlink(missing_ok=True)
        with contextlib.suppress(OSError, NotImplementedError):
            os.link(existing, bak)
        if not bak.exists():
            shutil.copyfile(existing, bak)
        return bak
    except Exception:
        _unlink(bak)
        raise


def _step_done(ctx: Any, step: str, key: str, out: str, rows: int, t0: float, done: int) -> None:
    if ctx:
        ctx.record_checkpoint(step, key, out, rows, int((time.monotonic() - t0) * 1000))
        ctx.report_progress(units_done=done, units_total=3, eta_s=0 if done == 3 else None, rows_out=rows)
        if done < 3:
            ctx.check_cancelled()


def _rollback_ingest(
    store: Any, source_name: str, target_pq: Path, backup_pq: Path | None, *, existed: bool, replaced: bool
) -> None:
    if replaced and backup_pq and backup_pq.exists():
        with contextlib.suppress(Exception):
            su.replace_atomic(backup_pq, target_pq)
            register_source_view(store, source_name, target_pq, None, invalidate_caches=False)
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


_PRESERVE_ORDER_LOCK = threading.Lock()
_PRESERVE_ORDER_REFS = [0]


@contextlib.contextmanager
def _preserve_insertion_order(con: Any) -> Any:
    with _PRESERVE_ORDER_LOCK:
        if _PRESERVE_ORDER_REFS[0] == 0:
            con.execute("SET preserve_insertion_order = true")
        _PRESERVE_ORDER_REFS[0] += 1
    try:
        yield
    finally:
        with _PRESERVE_ORDER_LOCK:
            _PRESERVE_ORDER_REFS[0] = max(0, _PRESERVE_ORDER_REFS[0] - 1)
            if _PRESERVE_ORDER_REFS[0] == 0:
                with contextlib.suppress(Exception):
                    con.execute("SET preserve_insertion_order = false")


def _copy_tabular_to_parquet(
    con: Any,
    eff: Path,
    fmt: SourceFormat,
    sel_sheet: str | None,
    delim: str | None,
    enc: str | None,
    clean_cols: list[str],
    output_parquet: Path,
    job_ctx: Any = None,
) -> None:
    if fmt == SourceFormat.XLSX:
        _copy_xlsx_to_parquet(con, eff, sel_sheet, clean_cols, output_parquet)
        return
    need_row = _needs_persisted_row_col(clean_cols)
    row_pfx = 'row_number() OVER () AS "__row", ' if need_row else ""
    with _preserve_insertion_order(con) if need_row else contextlib.nullcontext():
        for parallel in (False,) if need_row else (True, False):
            rsql = build_read_sql(eff, fmt, sel_sheet, delim, parallel=parallel, encoding=enc)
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


def _resolve_ingest_source_path(source_name: str, file_path: Path | str) -> Path:
    if not su.SAFE_IDENTIFIER_REGEX.match(source_name):
        raise ValueError(f"Invalid source name: {source_name}")
    raw_s = str(file_path).strip()
    if su.is_unc_or_device_path(raw_s):
        raise ValueError(f"Source file path cannot use UNC or Windows device prefixes: {raw_s}")
    src_path = Path(raw_s).expanduser().resolve()
    if su.is_unc_or_device_path(src_path):
        raise ValueError(f"Source file path must reside on a local filesystem: {raw_s}")
    if not src_path.is_file():
        raise FileNotFoundError(f"Source file not found: {src_path}")
    return src_path


def _to_project_rel_posix(store: Any, path: Path) -> str:
    if not getattr(store, "in_memory", True):
        try:
            return path.resolve().relative_to(store.project_dir.resolve()).as_posix()
        except ValueError:
            pass
    return str(path).replace("\\", "/")


def _commit_ingested_source(
    pipe: IngestPipeline,
    cur: Any,
    job_ctx: Any,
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
        job_ctx: Any = None,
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
                view_name = register_source_view(
                    self.store, source_name, target_pq, mapped_uid, con=cur, invalidate_caches=False
                )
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
                return IngestSourceResult(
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
            except Exception:
                if not committed:
                    _rollback_ingest(self.store, source_name, target_pq, backup_pq, existed=existed, replaced=replaced)
                raise
            finally:
                _unlink(temp_pq, backup_pq)
                cur.close()

    def _transcode_to_temp(self, source_path: Path, output_parquet: Path, encoding: str, job_ctx: Any = None) -> Path:
        tmp = output_parquet.with_name(f"{output_parquet.stem}.utf8{source_path.suffix}")
        if job_ctx:
            job_ctx.register_temp_file(tmp)
        _transcode_utf16be_to_utf8(
            source_path, tmp, encoding=encoding, check_cancelled=job_ctx.check_cancelled if job_ctx else None
        )
        return tmp

    def _convert_once(
        self, con: Any, eff: Path, enc_hint: str | None, output_parquet: Path, job_ctx: Any = None
    ) -> None:
        fmt, clean_cols, sel_sheet, delim, enc = inspect_source(con, eff, encoding=enc_hint)
        if not clean_cols:
            raise CorruptedFileError("Source contains no columns.")
        try:
            _copy_tabular_to_parquet(con, eff, fmt, sel_sheet, delim, enc, clean_cols, output_parquet, job_ctx=job_ctx)
        except duckdb.InterruptException:
            raise
        except duckdb.Error as exc:
            if job_ctx and (job_ctx.is_cancelled() or "interrupt" in str(exc).lower()):
                raise
            raise CorruptedFileError(f"Parquet conversion failed: {exc}") from exc

    def _convert_to_parquet(
        self, source_path: Path, output_parquet: Path, job_ctx: Any = None, cur: Any = None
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
        self.store.set_table_count(source_name, row_count)
        self.store.set_table_count(f"src_{source_name}", row_count)
        with contextlib.suppress(Exception):
            self.store.mark_stage_done("ingest", invalidate_downstream=True, reason=f"Source '{source_name}' ingested")


def run_ingest_job(ctx: Any) -> None:
    store, params = ctx.store, ctx.params
    if not su.SAFE_IDENTIFIER_REGEX.match(name := params["name"]):
        raise ValueError(f"Invalid source identifier: '{name}'")
    res = IngestPipeline(store).ingest_source(
        name,
        Path(params["file_path"]),
        params.get("unique_id_col", "id"),
        job_ctx=ctx,
        truth_col=params.get("truth_col"),
    )
    with contextlib.suppress(Exception):
        submit_profile_job(store, res.source_name)
