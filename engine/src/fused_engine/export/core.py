"""Core streaming DuckDB export helpers (Excel, CSV/TSV, Parquet, lineage, path validation)."""

from __future__ import annotations

import json
import ntpath
import os
import re
import sys
import uuid
from collections.abc import Mapping
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING, Any

import pyarrow as pa
from sqlalchemy import select, text
from sqlglot import exp

from fused_engine import sqlutil as su
from fused_engine.ingest import ensure_excel_extension as ensure_excel_extension
from fused_engine.storage.models import Synonym

if TYPE_CHECKING:
    from fused_engine.storage.store import ProjectStore

type P = Path | str
EXCEL_MAX_DATA_ROWS = 1_048_575
_SP = "('=','+','-','@',CHR(9),CHR(10),CHR(11),CHR(12),CHR(13))"
_OPS = "('=','+','-','@')"
_WS_CHARS = (
    "' ' || CHR(9) || CHR(10) || CHR(11) || CHR(12) || CHR(13) || CHR(160) || CHR(8203) || CHR(12288) || CHR(65279)"
)
_HEADER_FORMULA_RE = re.compile(r"^(?:[=+\-@\t\r\n\x0b\x0c]|[\s\u200b\ufeff]*[=+\-@])")
_BAD_SHEET_RE, _BAD_FILE_RE = re.compile(r"[\\/?*:\[\]]"), re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_BAD_EXPORT_PART_RE = re.compile(r'[<>:"|?*\x00-\x1f]')
_VALID_PARQUET_COMPRESSIONS = frozenset({"ZSTD", "SNAPPY", "GZIP", "UNCOMPRESSED", "BROTLI", "LZ4"})
_SAFE_NON_FORMULA_TYPE_RE = re.compile(
    r"^(?:U?(?:TINY|SMALL|BIG|HUGE)?INT(?:\d+)?|FLOAT\d*|DOUBLE|REAL|DECIMAL\(.*\)|NUMERIC\(.*\)|BOOLEAN|BOOL|DATE|TIME(?:STAMP)?(?:\s+WITH(?:OUT)?\s+TIME\s+ZONE|_S|_MS|_NS|_TZ)?|INTERVAL|UUID|BLOB|BYTEA)$"
)
_SCALAR_STR_RE = re.compile(r"(?:N?VAR)?CHAR(?:\(\d+\))?|BPCHAR|TEXT|STRING")

_LABELS_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("label_set_id", pa.string()),
        ("unique_id_l", pa.string()),
        ("source_dataset_l", pa.string()),
        ("unique_id_r", pa.string()),
        ("source_dataset_r", pa.string()),
        ("clerical_match_score", pa.float64()),
        ("round_id", pa.string()),
        ("reviewer", pa.string()),
        ("model_version", pa.string()),
        ("queue_source", pa.string()),
        ("scores_visible", pa.bool_()),
        ("note", pa.string()),
        ("created_at", pa.string()),
    ]
)
_LABELS_COLS = tuple(f.name for f in _LABELS_SCHEMA)
_LABELS_SELECT_SQL = f"SELECT {', '.join(_LABELS_COLS)} FROM labels_current"  # noqa: S608


def _exp_attr(name: str, default: Any) -> Any:
    pkg = sys.modules.get("fused_engine.export")
    return getattr(pkg, name, default) if pkg is not None else default


def sanitize_sheet_name(name: str) -> str:
    return _BAD_SHEET_RE.sub("_", name).strip("'")[:31].strip("'") or "Sheet"


def _sanitize_header_name(col: str) -> str:
    return f"'{col}" if col and _HEADER_FORMULA_RE.match(col) else col


def _quote_export_ident(col: str) -> str:
    if "\x00" in col or not col:
        raise ValueError("Invalid SQL identifier")
    return exp.to_identifier(col).sql(dialect="duckdb", identify=True)


def _export_col_alias(col: str, san_header: bool, fmt: str) -> str:
    return _quote_export_ident(_sanitize_header_name(col) if san_header and fmt != "parquet" else col)


def _col_sql(col: str, ctype: str, san: bool, fmt: str = "csv", *, san_header: bool | None = None) -> str:
    e, ct = _quote_export_ident(col), ctype.strip().upper()
    out_e = _export_col_alias(col, san if san_header is None else san_header, fmt)
    if not san or (ct and _SAFE_NON_FORMULA_TYPE_RE.fullmatch(ct)):
        return f"{e} AS {out_e}" if out_e != e else e
    if fmt == "parquet" and (ct.endswith("]") or ct.startswith(("STRUCT(", "MAP(", "LIST("))):
        return e
    s = f"({e}::VARCHAR)"
    cond = f"{e} IS NOT NULL AND (SUBSTR({s},1,1) IN {_SP} OR SUBSTR(LTRIM({s}, {_WS_CHARS}),1,1) IN {_OPS})"
    val_expr = e if (not ct or _SCALAR_STR_RE.fullmatch(ct)) else s
    return f"CASE WHEN {cond} THEN ''''||{val_expr} ELSE {val_expr} END AS {out_e}"


def _resolve_local_export_abs(dest: Path) -> Path:
    return su.resolve_local_abs_path(dest, subject="Export destination")


def _check_export_traversal(raw: str, dest: Path) -> None:
    if su.is_unc_or_device_path(raw):
        raise ValueError("Destination path cannot use UNC or Windows device prefixes.")
    win_p = PureWindowsPath(raw)
    if ".." in dest.parts or ".." in win_p.parts or su.has_relative_drive(raw):
        raise ValueError("Destination path cannot contain '..' traversal or drive-relative segments.")


def _validate_export_parts(raw: str, dest: Path, allowed_suffixes: tuple[str, ...]) -> None:
    leaf = dest.name
    if not leaf or leaf in (".", "..") or _BAD_FILE_RE.search(leaf):
        raise ValueError(f"Invalid export filename: {leaf!r}")
    non_anchors = [pt for pt in dest.parts if pt not in (dest.anchor, os.sep, "/")]
    if any(_BAD_EXPORT_PART_RE.search(pt) for pt in non_anchors):
        raise ValueError(f"Destination path contains invalid characters: {raw}")
    if any(su.is_reserved_windows_device_name(pt) for pt in non_anchors):
        raise ValueError(f"Reserved Windows device name is not allowed: {raw}")
    if allowed_suffixes and dest.suffix.lower() not in {sx.lower() for sx in allowed_suffixes}:
        raise ValueError(f"Destination path '{raw}' must end with {' or '.join(allowed_suffixes)}.")


def _resolve_disk_store_export(raw: str, dest: Path, store: Any) -> Path:
    proj_root = os.path.normpath(os.path.realpath(store.project_dir))
    exp_root = os.path.normpath(os.path.realpath(Path(proj_root) / "exports"))
    if dest.is_absolute() or (os.name == "nt" and ntpath.isabs(raw)):
        resolved = _resolve_local_export_abs(dest)
        if su.is_within_dir(resolved, proj_root) and not su.is_within_dir(resolved, exp_root, strict_inside=True):
            raise ValueError("In-project exports must be saved inside the project exports/ directory.")
        return resolved
    rel_sub = Path(*dest.parts[1:]) if len(dest.parts) > 1 and dest.parts[0].lower() == "exports" else dest
    return su.confine_path_to_root(
        Path(exp_root) / rel_sub,
        exp_root,
        subject="Export destination",
        root_label="project exports/ directory",
        strict_inside=True,
    )


def resolve_export_destination(
    destination_path: P, store: ProjectStore | None, *, allowed_suffixes: tuple[str, ...] = (), mkdir: bool = True
) -> Path:
    s = str(destination_path)
    if "\x00" in s:
        raise ValueError("Destination path cannot contain null bytes.")
    if not (raw := s.strip()):
        raise ValueError("Destination path cannot be empty.")
    dest = Path(raw)
    _check_export_traversal(raw, dest)
    _validate_export_parts(raw, dest, allowed_suffixes)
    has_proj = store is not None and hasattr(store, "project_dir") and not getattr(store, "in_memory", False)
    resolved = _resolve_disk_store_export(raw, dest, store) if has_proj else _resolve_local_export_abs(dest)
    if su.is_reserved_windows_device_name(resolved.name):
        raise ValueError(f"Reserved Windows device name is not allowed: {raw}")
    if mkdir:
        resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def _synonym_to_snapshot_dict(syn: Synonym) -> dict[str, Any]:
    return {
        "id": str(syn.id),
        "category": str(syn.category),
        "term": str(syn.term),
        "canonical": str(syn.canonical),
        "variants": [str(v) for v in (syn.variants_json or [])],
        "scope": str(syn.scope),
    }


def collect_lineage_libraries(store: Any, cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    snapshot: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    if store is not None:
        with suppress(Exception), store.get_sqlite_session() as session:
            rows = sorted(
                session.scalars(select(Synonym).where(Synonym.scope == "project")),
                key=lambda x: (str(x.category), str(x.term).casefold()),
            )
            for syn in rows:
                seen_keys.add((str(syn.category), str(syn.term)))
                snapshot.append(_synonym_to_snapshot_dict(syn))
    for entry in cfg.get("libraries") or ():
        if isinstance(entry, Mapping):
            key = (str(entry.get("category", "")), str(entry.get("term", "")))
            if key not in seen_keys:
                snapshot.append(dict(entry))
    return snapshot


_collect_lineage_libraries = collect_lineage_libraries


def _resolve_lineage_model(store: Any, model_version: Any = None) -> tuple[int | None, str | None]:
    if store is None or not callable(get_mv := getattr(store, "get_active_or_latest_model", None)):
        return None, None
    with suppress(Exception):
        mv = get_mv(str(model_version)) if model_version else get_mv()
        if mv is not None:
            s = getattr(mv, "seed", None)
            ver = getattr(mv, "version", None)
            valid_seed = s if isinstance(s, int) and not isinstance(s, bool) else None
            return valid_seed, (str(ver) if ver else None)
    return None, None


def write_guild_lineage_json(
    destination_path: P, store: Any = None, metadata: Any = None, *, model_version: Any = None
) -> Path:
    dest, cfg = Path(destination_path).resolve(), dict[str, Any]()
    with suppress(Exception):
        if store is not None:
            cfg = store.read_config()
    mv_seed, mv_ver = _resolve_lineage_model(store, model_version)
    pr = su.build_uk_rap_provenance(cfg, seed=mv_seed)
    ts = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    d: dict[str, Any] = {
        "schema_version": "1.1.0",
        "standard": "GUILD",
        "exported_at": ts,
        "uk_rap_standard": pr["standard"],
        "export_file": dest.name,
        "project_name": cfg.get("name", "FUSE Project"),
        "link_mode": cfg.get("link_mode", "dedupe_only"),
        "active_model_version": mv_ver or cfg.get("active_model_version", "v0001"),
        "libraries_snapshot": collect_lineage_libraries(store, cfg),
        "survivorship_rules": dict(surv) if isinstance((surv := cfg.get("survivorship")), Mapping) else None,
        **{k: pr.get(k) for k in ("settings_hash16", "seed", "splink_version", "duckdb_version")},
    }
    sidecar = dest.with_name(f"{dest.name}.lineage.json")
    tmp = sidecar.with_name(f".{sidecar.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(d | (metadata or {}), indent=2), encoding="utf-8")
        su.replace_atomic(tmp, sidecar)
        return sidecar
    except Exception:
        with suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise


def _materialize_sqlite_labels_temp(cur: Any, store: Any) -> str:
    tmp_lbl = f"_fuse_export_labels_{uuid.uuid4().hex[:8]}"
    cols_data: dict[str, list[Any]] = {name: [] for name in _LABELS_COLS}
    with store.get_sqlite_session() as session:
        res = session.execute(text(_LABELS_SELECT_SQL))
        for part in res.partitions(2000):
            for row in part:
                for name, val in zip(_LABELS_COLS, row, strict=True):
                    if val is None:
                        cols_data[name].append(None)
                    elif name == "clerical_match_score":
                        cols_data[name].append(float(val))
                    elif name == "scores_visible":
                        cols_data[name].append(bool(val))
                    else:
                        cols_data[name].append(str(val))
    av = f"{tmp_lbl}_arrow"
    cur.register(av, pa.Table.from_pydict(cols_data, schema=_LABELS_SCHEMA))
    try:
        cols = ", ".join(su.escape_identifier(c) for c in _LABELS_COLS)
        cur.execute(
            f"CREATE OR REPLACE TEMP TABLE {su.escape_identifier(tmp_lbl)} AS SELECT {cols} FROM {su.escape_identifier(av)}"  # noqa: S608
        )
    finally:
        with suppress(Exception):
            cur.unregister(av)
    return tmp_lbl


def _build_export_select_sql(
    cur: Any,
    tbl: str,
    fmt: str,
    cols: Any,
    where: str | None,
    san: bool,
    raw_columns: Any,
    *,
    skip_excel_count_check: bool = False,
) -> str:
    res_t = su.resolve_active_clusters_table(cur, tbl)
    if res_t is None and tbl == "clusters":
        fb = [f"NULL::VARCHAR AS {_export_col_alias(str(c), san, fmt)}" for c in (cols or ["cluster_id", "unique_id"])]
        return f"SELECT {', '.join(fb)} WHERE FALSE"
    esc_t = su.escape_identifier(res_t or tbl)
    w_sql = f" WHERE {where}" if where else ""
    max_excel_rows = int(_exp_attr("EXCEL_MAX_DATA_ROWS", EXCEL_MAX_DATA_ROWS))
    if fmt == "xlsx" and not skip_excel_count_check:
        cnt_row = cur.execute(f"SELECT COUNT(*) FROM {esc_t}{w_sql}").fetchone()  # noqa: S608
        n = int((cnt_row or [0])[0] or 0)
        if n > max_excel_rows:
            raise ValueError(f"EXCEL_ROW_LIMIT_EXCEEDED: {n:,} > {max_excel_rows:,}")
    raw_low = {str(c).lower() for c in (raw_columns or ())}
    tps = {str(r[0]).lower(): (str(r[0]), str(r[1])) for r in cur.execute(f"DESCRIBE {esc_t}").fetchall()}
    req_cols = [tps.get(str(c).lower(), (str(c), "")) for c in cols] if cols else list(tps.values())
    proj = [
        _col_sql(canon_c, ctype, san and canon_c.lower() not in raw_low, fmt, san_header=san)
        for canon_c, ctype in req_cols
    ]
    return f"SELECT {', '.join(proj)} FROM {esc_t}{w_sql}"  # noqa: S608


def _write_atomic_export(
    cur: Any,
    sql: str,
    dest: Path,
    fmt: str,
    opts: str,
    store: Any,
    *,
    model_version: Any = None,
    lineage_metadata: Mapping[str, Any] | None = None,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "xlsx":
        _exp_attr("ensure_excel_extension", ensure_excel_extension)(cur)
    part = dest.with_name(f"{dest.name}.{uuid.uuid4().hex[:8]}.part")
    try:
        cur.execute(f"COPY ({sql}) TO {su.sql_str(part.as_posix())} ({opts})")
        su.replace_atomic(part, dest)
    except Exception:
        with suppress(Exception):
            part.unlink(missing_ok=True)
        raise
    if store is not None:
        _exp_attr("write_guild_lineage_json", write_guild_lineage_json)(
            dest, store=store, metadata={"export_format": fmt, **(lineage_metadata or {})}, model_version=model_version
        )
    return dest


def _run_export(dest_in: P, fmt: str, opts: str, **kw: Any) -> Path:
    con: Any = kw.get("con")
    store: Any = kw.get("store")
    if con is not None:
        cur, owns = con, False
    elif store is not None:
        cur, owns = store.get_duckdb_cursor(), True
    else:
        raise ValueError(f"Either store or con must be provided for export ({fmt})")
    tbl = str(kw.get("table_name", "clusters"))
    where = kw.get("where_clause")
    tmp_lbl: str | None = None
    try:
        if not su.SAFE_IDENTIFIER_REGEX.match(tbl):
            raise ValueError(f"Invalid table name identifier: '{tbl}'")
        if where:
            su.validate_where_clause(where)
        if tbl == "labels" and store is not None and not su.table_exists(cur, "labels"):
            tbl = tmp_lbl = _materialize_sqlite_labels_temp(cur, store)
        sql = _build_export_select_sql(
            cur,
            tbl,
            fmt,
            kw.get("columns"),
            where,
            bool(kw.get("sanitize_formulas", False)),
            kw.get("raw_columns"),
            skip_excel_count_check=bool(kw.get("skip_excel_count_check", False)),
        )
        dest = Path(dest_in).resolve() if kw.get("prevalidated_dest") else resolve_export_destination(dest_in, store)
        write_fn = _exp_attr("_write_atomic_export", _write_atomic_export)
        out_path: Path = write_fn(
            cur,
            sql,
            dest,
            fmt,
            opts,
            store,
            model_version=kw.get("model_version"),
            lineage_metadata=kw.get("lineage_metadata"),
        )
        return out_path
    finally:
        if tmp_lbl is not None:
            su.drop_rel(cur, tmp_lbl)
        if owns:
            cur.close()


def export_to_excel(destination_path: P, **kw: Any) -> Path:
    sh = sanitize_sheet_name(str(kw.pop("sheet_name", "Clusters"))).replace("'", "''")
    kw.setdefault("sanitize_formulas", True)
    return _run_export(destination_path, "xlsx", f"FORMAT xlsx, HEADER true, SHEET '{sh}'", **kw)


def export_to_csv(destination_path: P, **kw: Any) -> Path:
    dlm = str(kw.pop("delimiter", ",")).replace("'", "''")
    d_sql = f", DELIMITER '{dlm}'" if dlm != "," else ""
    kw.setdefault("sanitize_formulas", True)
    return _run_export(destination_path, "csv", f"FORMAT CSV, HEADER{d_sql}", **kw)


def export_to_parquet(destination_path: P, **kw: Any) -> Path:
    raw_c = kw.pop("compression", "ZSTD")
    c = str(raw_c).strip().upper() if isinstance(raw_c, str) else ""
    if c not in _VALID_PARQUET_COMPRESSIONS:
        raise ValueError(f"Unsupported Parquet compression: {raw_c!r}")
    raw_rgs = kw.pop("row_group_size", 122880)
    if isinstance(raw_rgs, bool) or not isinstance(raw_rgs, (int, str)):
        raise ValueError(f"Invalid Parquet row_group_size: {raw_rgs!r}")
    rgs = max(1, int(raw_rgs))
    return _run_export(destination_path, "parquet", f"FORMAT PARQUET, COMPRESSION {c}, ROW_GROUP_SIZE {rgs}", **kw)
