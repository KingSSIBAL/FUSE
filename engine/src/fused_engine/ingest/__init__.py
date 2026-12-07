"""Zero-staging streaming ingestion pipeline, charset sniffing, preview, and view hydration."""

from __future__ import annotations

import os as os
import shutil as shutil

import charset_normalizer as charset_normalizer

from fused_engine.ingest.encoding import _transcode_utf16be_to_utf8 as _transcode_utf16be_to_utf8
from fused_engine.ingest.encoding import maybe_transcode_csv as maybe_transcode_csv
from fused_engine.ingest.encoding import sniff_csv_charset as sniff_csv_charset
from fused_engine.ingest.formats import _LEGACY_XLS_MSG as _LEGACY_XLS_MSG
from fused_engine.ingest.formats import _MAX_WORKBOOK_XML_BYTES as _MAX_WORKBOOK_XML_BYTES
from fused_engine.ingest.formats import ALLOWED_EXTENSIONS as ALLOWED_EXTENSIONS
from fused_engine.ingest.formats import OLE2_MAGIC as OLE2_MAGIC
from fused_engine.ingest.formats import PARQUET_MAGIC as PARQUET_MAGIC
from fused_engine.ingest.formats import CorruptedFileError as CorruptedFileError
from fused_engine.ingest.formats import EmptyFileError as EmptyFileError
from fused_engine.ingest.formats import IngestReaderError as IngestReaderError
from fused_engine.ingest.formats import IngestSourceResult as IngestSourceResult
from fused_engine.ingest.formats import LegacyExcelFormatError as LegacyExcelFormatError
from fused_engine.ingest.formats import SheetNotFoundError as SheetNotFoundError
from fused_engine.ingest.formats import SourceFormat as SourceFormat
from fused_engine.ingest.formats import UnsupportedFormatError as UnsupportedFormatError
from fused_engine.ingest.formats import build_read_sql as build_read_sql
from fused_engine.ingest.formats import detect_file_format as detect_file_format
from fused_engine.ingest.formats import ensure_excel_extension as ensure_excel_extension
from fused_engine.ingest.formats import get_xlsx_sheets as get_xlsx_sheets
from fused_engine.ingest.formats import inspect_source as inspect_source
from fused_engine.ingest.formats import open_source_sql as open_source_sql
from fused_engine.ingest.formats import sanitize_column_name as sanitize_column_name
from fused_engine.ingest.formats import sanitize_column_names as sanitize_column_names
from fused_engine.ingest.pipeline import IngestPipeline as IngestPipeline
from fused_engine.ingest.pipeline import _copy_tabular_to_parquet as _copy_tabular_to_parquet
from fused_engine.ingest.pipeline import _preserve_insertion_order as _preserve_insertion_order
from fused_engine.ingest.pipeline import _snapshot_existing_parquet as _snapshot_existing_parquet
from fused_engine.ingest.pipeline import run_ingest_job as run_ingest_job
from fused_engine.ingest.preview import _resolve_preview_ref as _resolve_preview_ref
from fused_engine.ingest.preview import get_source_preview as get_source_preview
from fused_engine.ingest.views import _WIN_DEV_RE as _WIN_DEV_RE
from fused_engine.ingest.views import _invalidate_source_caches as _invalidate_source_caches
from fused_engine.ingest.views import _resolve_ingest_source_path as _resolve_ingest_source_path
from fused_engine.ingest.views import _validate_source_file as _validate_source_file
from fused_engine.ingest.views import build_source_view_select_sql as build_source_view_select_sql
from fused_engine.ingest.views import get_effective_sources_dir as get_effective_sources_dir
from fused_engine.ingest.views import invalidate_source_caches as invalidate_source_caches
from fused_engine.ingest.views import register_source_view as register_source_view
from fused_engine.ingest.views import resolve_target_source as resolve_target_source
from fused_engine.ingest.views import resolve_unique_id_col as resolve_unique_id_col
from fused_engine.ingest.views import sync_unique_id_column_name as sync_unique_id_column_name
from fused_engine.ingest.views import validate_local_file_path as validate_local_file_path
from fused_engine.ingest.views import validate_unique_id_column as validate_unique_id_column
from fused_engine.profile import invalidate_profile_cache as invalidate_profile_cache
from fused_engine.profile import submit_profile_job as submit_profile_job
from fused_engine.storage.store import _find_bundled_extension_dir as _find_bundled_extension_dir

__all__ = [
    "ALLOWED_EXTENSIONS",
    "OLE2_MAGIC",
    "PARQUET_MAGIC",
    "CorruptedFileError",
    "EmptyFileError",
    "IngestPipeline",
    "IngestReaderError",
    "IngestSourceResult",
    "LegacyExcelFormatError",
    "SheetNotFoundError",
    "SourceFormat",
    "UnsupportedFormatError",
    "build_read_sql",
    "build_source_view_select_sql",
    "detect_file_format",
    "ensure_excel_extension",
    "get_effective_sources_dir",
    "get_source_preview",
    "get_xlsx_sheets",
    "inspect_source",
    "invalidate_source_caches",
    "maybe_transcode_csv",
    "open_source_sql",
    "register_source_view",
    "resolve_target_source",
    "resolve_unique_id_col",
    "run_ingest_job",
    "sanitize_column_name",
    "sanitize_column_names",
    "sniff_csv_charset",
    "sync_unique_id_column_name",
    "validate_local_file_path",
    "validate_unique_id_column",
]
