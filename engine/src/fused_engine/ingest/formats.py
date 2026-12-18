"""Format detection, XLSX inspection, read SQL building, and source opening for ingestion."""

from __future__ import annotations

import contextlib
import enum
import sys
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, NoReturn
from xml.parsers import expat

import duckdb

from fused_engine import sqlutil as su
from fused_engine.errors import FuseProblemError
from fused_engine.storage import duckdb_runtime as _duckdb_rt
from fused_engine.storage.store import _find_bundled_extension_dir

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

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
_STR_TYPES = ("VARCHAR", "TEXT", "STRING", "BLOB", "BYTEA", "JSON")
_MAX_WORKBOOK_XML_BYTES = 16 * 1024 * 1024
_XLSX_NS_SHEET = "http://schemas.openxmlformats.org/spreadsheetml/2006/main sheet"


def _pkg_attr(name: str, default: Any) -> Any:
    return getattr(sys.modules.get("fused_engine.ingest"), name, default)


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


def _unlink(*paths: Path | None) -> None:
    for p in paths:
        if p:
            with contextlib.suppress(OSError):
                p.unlink(missing_ok=True)


def _store_temp_dir(store: Any) -> Path | None:
    if store is not None and not getattr(store, "in_memory", True) and (td := getattr(store, "temp_dir", None)):
        p = Path(td)
        p.mkdir(parents=True, exist_ok=True)
        return p
    return None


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
    max_bytes = int(_pkg_attr("_MAX_WORKBOOK_XML_BYTES", _MAX_WORKBOOK_XML_BYTES))
    try:
        with zipfile.ZipFile(path, "r") as z:
            if z.getinfo("xl/workbook.xml").file_size > max_bytes:
                raise CorruptedFileError(f"XLSX workbook metadata exceeds 16 MiB limit in '{path.name}'")
            with z.open("xl/workbook.xml") as f:
                raw_xml = f.read(max_bytes + 1)
            if len(raw_xml) > max_bytes:
                raise CorruptedFileError(f"XLSX workbook metadata exceeds 16 MiB limit in '{path.name}'")
            return _parse_workbook_sheets_xml(raw_xml, path.name)
    except CorruptedFileError:
        raise
    except Exception as e:
        raise CorruptedFileError(f"Failed to inspect XLSX '{path.name}': {e}") from e


def _extension_already_loaded(con: duckdb.DuckDBPyConnection, ext: str) -> bool:
    try:
        row = con.execute("SELECT loaded FROM duckdb_extensions() WHERE extension_name = ?", [ext]).fetchone()
    except Exception:
        return False
    return bool(row and row[0] is True)


def ensure_excel_extension(con: duckdb.DuckDBPyConnection, ext: str = "excel") -> None:
    if _extension_already_loaded(con, ext):
        return
    find_ext_dir = _pkg_attr("_find_bundled_extension_dir", _find_bundled_extension_dir)
    if not (d := find_ext_dir()) or not (ef := d / f"{ext}.duckdb_extension").is_file():
        raise CorruptedFileError(f"Bundled {ext}.duckdb_extension not found") from None
    ver, plat_dir = duckdb.__version__, _duckdb_rt.duckdb_platform_dir()
    _duckdb_rt.verify_bundled_extension_sha256(
        ef,
        ver=ver,
        plat_dir=plat_dir,
        app_dir=_duckdb_rt._fused_appdir(),
        from_env=_duckdb_rt.is_env_extension_dir(d, ver, plat_dir),
    )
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
    full_type_scan: bool = False,
) -> str:
    ps = _pq_sql(path)
    if fmt in (SourceFormat.CSV, SourceFormat.TSV):
        d_part = (
            f", delim={su.sql_str(delimiter)}" if delimiter else (", delim='\\t'" if fmt == SourceFormat.TSV else "")
        )
        el = (encoding or "").lower()
        de = _DUCKDB_ENC.get(el, el)
        e_part = f", encoding={su.sql_str(de)}" if de and de != "utf-8" else ""
        s_part = ", sample_size=-1" if full_type_scan else ""
        return f"read_csv({ps}, header={str(header).lower()}, auto_detect=true, null_padding={str(null_padding).lower()}, parallel={str(parallel).lower()}{d_part}{e_part}{s_part})"
    if fmt == SourceFormat.XLSX:
        av_part = ", all_varchar=true" if all_varchar else ""
        return (
            f"read_xlsx({ps}, header={str(header).lower()}{f', sheet={su.sql_str(sheet)}' if sheet else ''}{av_part})"
        )
    if fmt == SourceFormat.PARQUET:
        return f"read_parquet({ps})"
    raise UnsupportedFormatError(f"Unsupported format: {fmt}")


def _is_xlsx_cell_error(exc: BaseException) -> bool:
    msg = f"{exc} {exc.__cause__ or ''}".lower()
    return any(tok in msg for tok in ("could not convert", "failed to parse cell", "conversion error"))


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
            _pkg_attr("ensure_excel_extension", ensure_excel_extension)(con)
            if not (sheets := get_xlsx_sheets(path)):
                raise EmptyFileError(f"Excel file '{path.name}' contains no visible sheets")
            if sheet and sheet not in sheets:
                raise SheetNotFoundError(f"Sheet '{sheet}' not found in '{path.name}'.")
            sel_sheet, eff_path, eff_enc = sheet or sheets[0], path, None
        elif fmt in (SourceFormat.CSV, SourceFormat.TSV):
            from fused_engine.ingest.encoding import maybe_transcode_csv, sniff_csv_charset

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
    from fused_engine.ingest.encoding import _has_utf8_bom, _is_utf8_byte_error, maybe_transcode_csv, sniff_csv_charset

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
